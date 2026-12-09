"""Package B's stages: the buildings, what they are used for, and what their
walls and roofs wear.

The BAG's building function, the buildings from 3DBAG with their passages,
landmarks, doors and solar panels, the roofs' own photo, the walls the street
photos reached, the walls drawn for themselves, and the facade textures.
`pipeline.py` calls each function as its stage comes up, with the run
(`src/stages/__init__.py` says how they share it).

Set on the run here, for the stages after these and the checks: `usage`,
`buildings`, `landmarks`, `roof_atlas`, `observed_plan` and `photo_textures`
(the walls that wear a page of their own: photographed or drawn). The rest
is what these stages hand each other.
"""

from __future__ import annotations

import logging
from pathlib import Path

from ..bgt import fetch_current as bgt_fetch
from ..buildings import build_buildings
from ..config import PipelineConfig
from ..doors import door_meshes
from ..facade import GROUND_STYLES, LookPlan, generate_facade_textures
from ..landmarks import fetch_landmarks, landmark_meshes, save_landmarks
from ..passages import fetch_passage_areas
from ..roofs import RoofAtlas, build_roof_atlas
from ..solar import solar_meshes
from ..usage import UsageSet, fetch_usage
from .structures import concrete_texture

LOG = logging.getLogger(__name__)


def start(run) -> None:
    """What the stages here set, empty: what a run with them off has."""
    run.usage = UsageSet()
    run.buildings = None
    run.landmarks = None
    run.landmark_file = None
    run.roof_atlas = RoofAtlas(None, note="switched off (buildings.roof_cm is 0)")
    run.observed_plan = None
    run.photo_textures = None
    run.passage_texture = None
    run.facade_paths = []
    run.ground_variants = 0


# ---------------------------------------------------------------------------
# The stages
# ---------------------------------------------------------------------------


def building_function(run) -> None:
    """The building function stage: the BAG's use of each building. Sets
    `usage`."""
    config = run.config
    run.usage = fetch_usage(config.bbox, usage_cfg=config.usage)


def from_3dbag(run) -> None:
    """The buildings stage, after the pipeline has read OpenStreetMap
    (`street_osm`). Sets `buildings`, `landmarks`, and the meshes of the
    sails, turbines, doors and solar panels Blender reads."""
    config, work_dir, terrain, usage = run.config, run.work_dir, run.terrain, run.usage
    street_osm, want_solar = run.street_osm, run.want.solar
    # The roads, water and platforms at ground level, for a tunnel through
    # every building standing over one. The surfaces stage has read most
    # of them already, so they come back from the run's cache.
    passage_areas = None
    if bool((config.buildings.get("passages") or {}).get("enabled", True)):
        passage_areas = fetch_passage_areas(
            config.bbox,
            bgt_fetch,
            {
                "page_limit": int(config.surfaces["page_limit"]),
                "timeout": float(config.surfaces["timeout_s"]),
                "max_retries": int(config.surfaces["max_retries"]),
                "max_pages": int(config.surfaces["max_pages"]),
            },
        )
    landmarks = (
        fetch_landmarks(config.bbox, cache_dir=work_dir / "_bgt")
        if bool(config.facade.get("landmarks", True)) else None
    )
    buildings = build_buildings(
        config.bbox,
        work_dir,
        buildings_cfg=config.buildings,
        terrain_sampler=terrain.sample,
        facade_variants=int(config.facade["variants"]),
        ground_floor_height_m=(
            float(config.facade["ground_floor_height_m"])
            if config.facade["ground_floor"]
            else None
        ),
        usage=usage if len(usage) else None,
        facade_cfg=config.facade,
        passage_areas=passage_areas,
        # Churches, towers and rijksmonumenten, from TOP10NL and the
        # monument register; a failure costs only the improvement.
        landmarks=landmarks,
        osm=street_osm if bool(config.facade.get("landmarks", True)) else None,
    )
    # Sails on the windmills the register names, and the wind turbines;
    # a door in the closed walls of every shed, barn and kiosk.
    landmark_file = None
    shapes = landmark_meshes(buildings, landmarks, terrain)
    shapes.update(door_meshes(buildings, osm=street_osm, terrain=terrain))
    # The solar panels OpenStreetMap maps, in the parks and on the roofs.
    if want_solar and street_osm:
        solar, buildings.solar_stats = solar_meshes(street_osm, buildings, terrain, config.bbox)
        shapes.update(solar)
    if shapes:
        landmark_file = save_landmarks(shapes, work_dir / "landmarks.npz")
    run.buildings, run.landmarks, run.landmark_file = buildings, landmarks, landmark_file


def roof_textures(run) -> None:
    """The roof textures stage: the roofs' own photo. Sets `roof_atlas`."""
    config, work_dir, aerial, buildings = run.config, run.work_dir, run.aerial, run.buildings
    # Only where the roofs are, finer than the ground.
    run.roof_atlas = build_roof_atlas(
        config.bbox,
        work_dir,
        roofs=[b.roof_tris for b in buildings.buildings],
        buildings_cfg=config.buildings,
        aerial_cfg=config.aerial,
        ground_m_per_px=aerial.resolution_m,
        layer_name=aerial.layer_name,
    )


def apply_street_photos(
    buildings, street_photos, config: PipelineConfig, work_dir: Path, out_dir: Path,
    *, terrain=None, trees=None, surfaces=None,
):
    """Draw the buildings the photos reached from what the photos gave.

    The buildings file was written before any photo was looked at, so it is
    written again, once, with everything: the storeys the photos counted,
    the bay widths they measured, each read wall pointed at its observed
    style, and the walls that wear their photos pointed at the atlas.
    Returns ``(observed plan or None, photo textures)``.
    """
    from ..buildings import assign_facade_slots, save_buildings
    from ..facade_observed import apply_floors, plan_observed
    from ..street_photos import bake_photo_textures

    variants = int(config.facade["variants"])
    faces = street_photos.coverage.faces if street_photos.coverage else []
    observed = None
    changed = 0
    if street_photos.facades:
        observed = plan_observed(
            street_photos.facades,
            buildings,
            n_variants=variants,
            max_styles=int(config.photos.get("observed_styles_max", 24)),
            face_keys={i: face.key for i, face in enumerate(faces)},
        )
        changed = apply_floors(buildings, observed)

    textures = bake_photo_textures(
        street_photos, buildings, work_dir, out_dir,
        photos_cfg=config.photos, terrain=terrain, trees=trees, surfaces=surfaces,
        observed=observed, n_variants=variants,
    )
    if config.facade.get("drawn_walls", True):
        # Every exposed wall drawn for itself, as the photos measured it where
        # they read it well; a photo texture, where asked for, keeps its wall.
        from ..wall_atlas import combine, draw_walls

        drawn = draw_walls(
            buildings, faces, work_dir, out_dir, facade_cfg=config.facade,
            layouts=street_photos.layouts, facades=street_photos.facades,
            skip_keys=textures.placements.keys(),
        )
        textures = combine(textures, drawn)
    if observed is None and not len(textures):
        return None, textures

    style_index, plan = assign_facade_slots(buildings, variants, config.facade)
    # The era allocation must not move: the facade stage generates exactly
    # the looks the buildings were first numbered against.
    if buildings.facade_looks and tuple(plan.per_era) != tuple(buildings.facade_looks):
        plan = LookPlan(buildings.facade_looks)
    face_style = {}
    if observed is not None:
        for index, look in observed.look_of.items():
            style_index[index] = plan.total_slots + look
        face_style = {key: plan.total_slots + look for key, look in observed.face_look.items()}
    save_buildings(
        buildings,
        work_dir / "buildings.npz",
        style_index=style_index,
        facade_cfg=config.facade,
        face_style=face_style,
        face_tile_width=observed.face_tile_m if observed is not None else None,
        photo_textures=textures,
    )
    if observed is not None:
        LOG.info(
            "facades from photos: %d walls of %d buildings drawn from %d measured "
            "styles, %d with measured bays, %d storey counts changed",
            len(observed.face_look), len(observed.look_of), len(observed.styles),
            len(observed.face_tile_m), changed,
        )
    return observed, textures


def photo_walls(run) -> None:
    """In the street photos stage, once the photos are read: the buildings
    they reached, drawn from what they gave (`apply_street_photos`). Sets
    `observed_plan` and `photo_textures`."""
    trees = run.trees
    run.observed_plan, run.photo_textures = apply_street_photos(
        run.buildings, run.street_photos, run.config, run.work_dir, run.out_dir,
        terrain=run.terrain, trees=trees if len(trees) else None, surfaces=run.surfaces,
    )


def draw_walls_without_photos(buildings, config: PipelineConfig, work_dir: Path, out_dir: Path):
    """The drawn walls for a run without street photos: every exposed wall
    laid out from the registers. Rewrites the buildings file to wear them.
    Returns the texture set, empty when there is nothing to draw."""
    from ..buildings import assign_facade_slots, save_buildings
    from ..photo_coverage import _SegmentIndex, mark_exposed, wall_faces
    from ..photo_textures import PhotoTextureSet
    from ..wall_atlas import draw_walls

    if not config.facade.get("drawn_walls", True):
        return PhotoTextureSet()
    faces = wall_faces(buildings)
    mark_exposed(faces, _SegmentIndex(faces))
    textures = draw_walls(buildings, faces, work_dir, out_dir, facade_cfg=config.facade)
    if not len(textures):
        return textures
    variants = int(config.facade["variants"])
    style_index, plan = assign_facade_slots(buildings, variants, config.facade)
    if buildings.facade_looks and tuple(plan.per_era) != tuple(buildings.facade_looks):
        plan = LookPlan(buildings.facade_looks)
    save_buildings(
        buildings, work_dir / "buildings.npz", style_index=style_index,
        facade_cfg=config.facade, photo_textures=textures,
    )
    return textures


def drawn_walls(run) -> None:
    """Between the stages that read the area and the facade textures: the
    walls drawn from the registers where no street photo came (sets
    `photo_textures`), and the concrete the passages are lined in."""
    if run.photo_textures is None:
        # No street photos: the walls are still drawn, from the registers.
        run.photo_textures = draw_walls_without_photos(
            run.buildings, run.config, run.work_dir, run.out_dir
        )

    # The passages cut under buildings are lined in the bridges' and the
    # tunnels' concrete, which a run without any has not made yet.
    if any(len(b.passage_tris) for b in run.buildings.buildings):
        run.passage_texture = concrete_texture(run)


def facade_textures(run) -> None:
    """The facade textures stage, its part for the walls: one texture per
    era and look, and the ground storeys'."""
    config, work_dir, usage, buildings = run.config, run.work_dir, run.usage, run.buildings
    observed_plan = run.observed_plan
    facade_cfg = dict(config.facade)
    facade_cfg["ground_by_function"] = bool(len(usage))
    # The look allocation the buildings were numbered against. Generating
    # a different set here would put the wrong wall on every building
    # after the first era whose count changed.
    plan = (
        LookPlan(buildings.facade_looks) if buildings.facade_looks else None
    )
    run.facade_paths = generate_facade_textures(
        work_dir, facade_cfg=facade_cfg, plan=plan,
        observed=observed_plan.styles if observed_plan else None,
    )
    run.ground_variants = (
        (len(GROUND_STYLES) if len(usage) else 1) if config.facade["ground_floor"] else 0
    )


# ---------------------------------------------------------------------------
# What the pipeline writes: scene.json, metadata.json, the credits
# ---------------------------------------------------------------------------


def roof_material_name(page: int, pages: int) -> str:
    """`M_roof` for one page, `M_roof_00` and up for several, as the facades."""
    return "M_roof" if pages == 1 else f"M_roof_{page:02d}"


def scene(run) -> dict:
    """The buildings' blocks of scene.json. The pipeline puts `buildings`,
    `roofs` and `facade` where Blender has always found them, and the rest
    (the landmarks) after the street detail."""
    facade_cfg = run.config.facade
    facade_paths, ground_variants = run.facade_paths, run.ground_variants
    passage_texture, landmark_file = run.passage_texture, run.landmark_file
    roof_atlas = run.roof_atlas if run.roof_atlas.ok else None
    textures = run.photo_textures
    photo_textures = textures.pages if textures is not None else None
    photo_normals = textures.normal_pages if textures is not None else None
    return {
        "buildings": {
            "file": "buildings.npz",
            # Concrete for the lining of the passages cut under buildings.
            **({"passage_texture": passage_texture.name} if passage_texture is not None else {}),
        },
        # The roofs' own photo: the pages, and the UVs per roof triangle in
        # buildings.npz order. Empty when the roofs are on the aerial.
        "roofs": (
            {
                "file": "roofs.npz",
                "textures": list(roof_atlas.files),
                "materials": [
                    roof_material_name(i, len(roof_atlas.files))
                    for i in range(len(roof_atlas.files))
                ],
            }
            if roof_atlas is not None and roof_atlas.ok
            else {}
        ),
        "facade": {
            "files": [colour.name for colour, _ in facade_paths],
            "normal_files": [
                normal.name if normal else None for _, normal in facade_paths
            ],
            "tile_width_m": float(facade_cfg["tile_width_m"]),
            "floor_height_m": float(facade_cfg["floor_height_m"]),
            "variants": len(facade_paths),
            "ground_floor": bool(facade_cfg.get("ground_floor", False)),
            "ground_variants": int(ground_variants),
            # Atlas pages of walls that wear their own street photos, read by
            # the buildings' per-triangle photo page and UVs.
            "photo_files": [path.name for path in (photo_textures or [])],
            # A normal map per page, or "" for a page of photographs.
            "photo_normal_files": [
                path.name if path else "" for path in (photo_normals or [None] * len(photo_textures or []))
            ],
            "ground_floor_height_m": float(
                facade_cfg.get("ground_floor_height_m", 3.6)
            ),
            "monumental_tile_m": float(facade_cfg.get("monumental_tile_m", 7.0)),
            "monumental_bay_m": float(facade_cfg.get("monumental_bay_m", 9.0)),
            "industrial_tile_m": float(facade_cfg.get("industrial_tile_m", 9.0)),
            "industrial_bay_m": float(facade_cfg.get("industrial_bay_m", 6.0)),
        },
        # Windmill sails, wind turbines, doors and solar panels, as triangles.
        "landmarks": {"file": landmark_file.name} if landmark_file is not None else {},
    }


def metadata(run) -> dict:
    """The buildings' blocks of metadata.json. The pipeline puts `buildings`
    and `materials` (what the photo, the roof pages and the facades are for)
    among the model's own, `landmarks` and `building_function` with the
    street detail, and the rest, in this order, after the street photos.

    The roof atlas pages, when the roofs have their own photo, change what
    the materials are for.
    """
    config, buildings, usage = run.config, run.buildings, run.usage
    roof_atlas, photo_textures = run.roof_atlas, run.photo_textures
    facade_cfg = config.facade
    lod = str(config.buildings["lod"])
    roof_files = roof_atlas.files if roof_atlas.ok else None
    return {
        "buildings": {
            **buildings.stats(),
            "lod": lod,
            "ground_surfaces": "dropped (hidden under the terrain)",
        },
        "materials": {
            "M_aerial": (
                "aerial ortho, top-down planar UV; used on the terrain"
                if roof_files
                else "aerial ortho, top-down planar UV; used on terrain and roofs"
            ),
            **(
                {
                    roof_material_name(i, len(roof_files)): (
                        f"roof atlas {name}: the ortho over each roof at a finer "
                        "resolution than the ground, one rectangle per building "
                        "or terrace, top-down UV into it"
                    )
                    for i, name in enumerate(roof_files)
                }
                if roof_files
                else {}
            ),
            "M_facade": (
                "generated facade, UV in metres: "
                f"{facade_cfg['tile_width_m']} m per tile across, "
                f"one storey up (nominal {facade_cfg['floor_height_m']} m)"
            ),
            **(
                {
                    "M_facade_ground": (
                        "ground storey, one tile over "
                        f"{facade_cfg['ground_floor_height_m']} m"
                    )
                }
                if facade_cfg.get("ground_floor")
                else {}
            ),
        },
        "landmarks": dict(getattr(buildings, "landmark_stats", {}) or {}),
        "building_function": usage.stats(),
        # Every wall drawn for itself, and from what.
        **(
            {"drawn_walls": dict(photo_textures.drawn)}
            if photo_textures is not None and getattr(photo_textures, "drawn", None) else {}
        ),
        # The roofs' own photo: what was asked, what the budget
        # allowed, and what fetching it cost. Absent when off.
        **(
            {"roof_atlas": roof_atlas.to_dict()}
            if run.want.roofs and roof_atlas.to_dict()
            else {}
        ),
    }


def credits(run) -> set[str]:
    """The sources the stages here drew from, beyond the ones every model
    credits: `src.export.ATTRIBUTION` keys."""
    stats = getattr(run.buildings, "landmark_stats", {}) or {}
    landmarks = run.landmarks
    used = set()
    # The buildings' kinds and ground floors read OpenStreetMap too.
    if stats.get("from_osm") or stats.get("ground_floors"):
        used.add("osm")
    if stats.get("typed"):
        used.add("top10nl")
    if stats.get("monuments"):
        used.add("monuments")
    if landmarks and landmarks.turbines:
        used.add("turbines")
    return used


__all__ = [
    "apply_street_photos",
    "building_function",
    "credits",
    "draw_walls_without_photos",
    "drawn_walls",
    "facade_textures",
    "from_3dbag",
    "metadata",
    "photo_walls",
    "roof_material_name",
    "roof_textures",
    "scene",
    "start",
]
