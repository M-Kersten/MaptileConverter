"""Package B's stages: the buildings, what they are used for, and what their
walls and roofs wear.

The BAG's building function, the buildings from 3DBAG with their passages,
landmarks and solar panels, the roofs' own photo and its colours, the walls
the street photos reached, and the walls, their openings and parts and the
roofs on table materials (`src/facades/`). `pipeline.py` calls each function as its stage comes up,
with the run (`src/stages/__init__.py` says how they share it).

Set on the run here, for the stages after these and the checks: `usage`,
`buildings`, `landmarks`, `roof_atlas`, `observed_plan`, `photo_textures`
(the walls that wear their photos), `facades` (what the walls and roofs
wear), and for the checks `wall_plan`, `walls`, `parts` and `wall_faces`
(the walls laid out, as built, what stands on them, and their faces). The
rest is what these stages hand each other.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..buildings import build_buildings
from ..config import PipelineConfig
from ..facade import STYLES
from ..landmarks import fetch_landmarks, landmark_meshes, save_landmarks
from ..passages import passage_areas as plan_passage_areas
from ..roofs import build_roof_atlas
from ..solar import solar_meshes
from ..usage import fetch_usage
from .structures import concrete_texture

LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The stages
# ---------------------------------------------------------------------------


def building_function(run) -> None:
    """The building function stage: the BAG's use of each building. Sets
    `usage`."""
    config = run.config
    run.layout.usage = fetch_usage(config.bbox, usage_cfg=config.usage)


def from_3dbag(run) -> None:
    """The buildings stage, after the pipeline has read OpenStreetMap
    (`street_osm`). Sets `buildings`, `landmarks`, and the meshes of the
    sails, turbines and solar panels (`landmark_shapes`)."""
    config, work_dir, terrain, usage = run.config, run.work_dir, run.survey.terrain, run.layout.usage
    street_osm, want_solar = run.survey.street_osm, run.want.solar
    # The roads, water and platforms at ground level, for a tunnel through
    # every building standing over one.
    passage_areas = None
    if bool((config.buildings.get("passages") or {}).get("enabled", True)):
        passage_areas = plan_passage_areas(run.layout.bgt)
    landmarks = (
        fetch_landmarks(config.bbox, cache_dir=work_dir / "_bgt")
        if bool(config.facade.get("landmarks", True)) else None
    )
    buildings = build_buildings(
        config.bbox,
        work_dir,
        buildings_cfg=config.buildings,
        terrain_sampler=terrain.sample,
        usage=usage if len(usage) else None,
        passage_areas=passage_areas,
        # The frames over public flights of steps the BAG registers: the
        # steps are drawn as steps (`plan.RULES`).
        not_buildings=run.layout.bgt.bag_ids("stairs"),
        # Churches, towers and rijksmonumenten, from TOP10NL and the
        # monument register; a failure costs only the improvement.
        landmarks=landmarks,
        osm=street_osm if bool(config.facade.get("landmarks", True)) else None,
    )
    # Sails on the windmills the register names, and the wind turbines.
    shapes = landmark_meshes(buildings, landmarks, terrain)
    # The solar panels OpenStreetMap maps, in the parks and on the roofs.
    if want_solar and street_osm:
        solar, buildings.solar_stats = solar_meshes(street_osm, buildings, terrain, config.bbox)
        shapes.update(solar)
    run.objects.buildings, run.objects.landmarks, run.objects.landmark_shapes = buildings, landmarks, shapes
    run.objects.landmark_file = save_landmarks(shapes, work_dir / "landmarks.npz") if shapes else None


def roof_textures(run) -> None:
    """The roof textures stage: the roofs' own photo, and the colour of each
    building's pitched roof in it. Sets `roof_atlas` and `roof_colours`."""
    config, work_dir, aerial, buildings = run.config, run.work_dir, run.survey.aerial, run.objects.buildings
    roofs = [b.roof_tris for b in buildings.buildings]
    # Only where the roofs are, finer than the ground.
    run.objects.roof_atlas = build_roof_atlas(
        config.bbox,
        work_dir,
        roofs=roofs,
        buildings_cfg=config.buildings,
        aerial_cfg=config.aerial,
        ground_m_per_px=aerial.resolution_m,
        layer_name=aerial.layer_name,
    )
    run.objects.roof_colours = run.objects.roof_atlas.colours or aerial_roof_colours(roofs, aerial.path)


def aerial_roof_colours(roofs, path) -> list:
    """The pitched roofs' colours from the aerial, for a run whose roofs have
    no photo of their own; empty when it cannot be read."""
    from PIL import Image

    from ..facades.roofs import image_colours

    try:
        world = [float(v) for v in Path(path).with_suffix(".pgw").read_text().split()[:6]]
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"))
    except (OSError, ValueError, TypeError):
        return []
    return image_colours(roofs, pixels, world)


def apply_street_photos(
    buildings, street_photos, config: PipelineConfig, work_dir: Path, out_dir: Path,
    *, terrain=None, trees=None, surfaces=None,
):
    """What the photos gave the buildings: the storeys they counted, and the
    walls that wear their photos (`photos.textures`). The layouts and
    colours they measured are read by the walls (`facade_textures`).
    Returns ``(observed plan or None, photo textures)``.
    """
    from ..facade_observed import apply_floors, plan_observed
    from ..street_photos import bake_photo_textures

    variants = len(STYLES)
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
        LOG.info(
            "facades from photos: %d buildings measured, %d storey counts changed",
            len(street_photos.facades), changed,
        )
    textures = bake_photo_textures(
        street_photos, buildings, work_dir, out_dir,
        photos_cfg=config.photos, terrain=terrain, trees=trees, surfaces=surfaces,
        observed=observed, n_variants=variants,
    )
    return observed, textures


def photo_walls(run) -> None:
    """In the street photos stage, once the photos are read: the buildings
    they reached (`apply_street_photos`). Sets `observed_plan` and
    `photo_textures`."""
    trees = run.objects.trees
    run.objects.observed_plan, run.objects.photo_textures = apply_street_photos(
        run.objects.buildings, run.survey.street_photos, run.config, run.work_dir, run.out_dir,
        terrain=run.survey.terrain, trees=trees if len(trees) else None, surfaces=run.ground.surfaces,
    )


def passage_lining(run) -> None:
    """Between the stages that read the area and the facade textures: the
    concrete the passages under buildings are lined in."""
    # The passages cut under buildings are lined in the bridges' and the
    # tunnels' concrete, which a run without any has not made yet.
    if any(len(b.passage_tris) for b in run.objects.buildings.buildings):
        run.objects.passage_texture = concrete_texture(run)


def wall_faces_of(run):
    """The wall faces, exposure marked: the street photos' when they ran,
    else made here; and the layouts and readings the photos measured."""
    from ..photo_coverage import _SegmentIndex, mark_exposed, wall_faces

    photos = run.survey.street_photos
    if photos is not None and photos.coverage is not None:
        return photos.coverage.faces, dict(photos.layouts or {}), dict(photos.facades or {})
    faces = wall_faces(run.objects.buildings)
    mark_exposed(faces, _SegmentIndex(faces))
    return faces, {}, {}


def facade_textures(run) -> None:
    """The facade textures stage: every wall cut along its openings on its
    table material, each opening set back by its reveal and closed by its
    glass, the parts standing on them (frames, sills, door leaves, shop
    fronts, gutters, roof trims, plinths), the shops' names on their sign
    boards and signs, every pitched roof on its tiles, their texture sets,
    and the files Blender reads. Sets `facades`, `wall_plan`, `walls` and
    `parts`, and the furniture's `name_uv`."""
    from ..buildings import save_buildings
    from ..doors import road_index
    from ..facades.parts import build_parts
    from ..facades.roofs import plan_roofs
    from ..facades.sets import write_sets
    from ..facades.walls import cut_walls, plan_walls
    from ..furniture import save_furniture
    from ..shop_names import NAMES_FILE, name_shops

    config, work_dir, buildings = run.config, run.work_dir, run.objects.buildings
    origin = (float(config.geo.origin_x), float(config.geo.origin_y))
    faces, layouts, readings = wall_faces_of(run)
    textures = run.objects.photo_textures
    terrain = run.survey.terrain
    plan = plan_walls(
        buildings, faces, layouts=layouts, facades=readings,
        min_quality=float(config.facade.get("drawn_min_quality", 0.5)),
        skip_keys=textures.placements.keys() if textures is not None else (),
        roads=road_index(run.survey.street_osm), ground_at=terrain.sample if terrain is not None else None,
    )
    walls = cut_walls(buildings, plan, origin=origin)
    parts = build_parts(buildings, plan, walls, faces, origin=origin,
                        ground_at=terrain.sample if terrain is not None else None)
    furniture = run.objects.furniture
    names = name_shops(run.survey.street_osm, buildings, walls, parts, furniture, work_dir)
    parts = names.parts
    run.objects.wall_plan, run.objects.walls, run.objects.parts, run.objects.wall_faces = plan, walls, parts, faces
    roof_rows, roof_material, roof_uv, roof_stats = plan_roofs(
        buildings, run.objects.roof_colours, origin=origin)
    entries = write_sets(
        work_dir, walls.materials, roof_rows,
        size_px=int(config.facade.get("texture_px", 512)),
        photo=bool(config.facade.get("photo_textures", True)),
    )
    if names.material is not None:
        # The names' sheet is the map of their material's plain row.
        entries[walls.materials.index(names.material)]["colour"] = NAMES_FILE
    save_buildings(
        buildings, work_dir / "buildings.npz", walls=walls, parts=parts,
        roofs=(roof_material, roof_uv), photo_textures=textures,
    )
    if names.stats["signs_named"]:
        furniture.name_uv = names.sign_uv
        save_furniture(furniture, work_dir / "furniture.npz")
    n_walls = len(walls.materials)
    run.objects.facades = {
        "walls": entries[:n_walls],
        "roofs": entries[n_walls:],
        "names": names.material.name if names.material is not None else None,
        "stats": {
            "walls": dict(plan.counts),
            "wall_m2": {k: round(v, 1) for k, v in sorted(walls.area_m2.items())},
            "wall_triangles": int(len(walls.tris)),
            **opening_stats(plan, walls, buildings, faces),
            "part_triangles": parts.counts,
            "roofs": roof_stats,
            "shop_names": names.stats,
        },
    }
    LOG.info(
        "walls on %d materials, %d triangles, %d openings set back (%d left as wall); "
        "%d part triangles (%s); pitched roofs on %s",
        n_walls, len(walls.tris), len(walls.openings), sum(walls.dropped.values()), len(parts.tris),
        ", ".join(f"{k} {v}" for k, v in parts.counts.items()),
        ", ".join(f"{k} {v['roofs']}" for k, v in roof_stats.items() if k != "photo") or "none",
    )


def opening_stats(plan, walls, buildings, faces) -> dict:
    """What the openings came to: how many of each kind were built, how many
    the walls could not hold whole, the exposed walls of the kinds meant to
    have openings that have none (by kind), the gable ends with none over
    the eaves, and the houses with a street side that have a door on it
    (`checks.facades`)."""
    from collections import Counter

    from ..buildings import ARCHETYPE_NAMES
    from ..facades.layouts import shoulders
    from ..facades.walls import OPEN_KINDS

    kinds = Counter(r.kind for r in walls.openings)
    blank = Counter(ARCHETYPE_NAMES[buildings.buildings[key[0]].archetype] for key in plan.chosen
                    if not walls.built.get(key) and buildings.buildings[key[0]].archetype in OPEN_KINDS)
    # A gable end: a wall rising 2.4 m and more over its shoulders.
    tops = {tuple(f.key): shoulders(f) for f in faces if tuple(f.key) in plan.chosen}
    gables = [(f.building, tuple(f.key)) for f in faces if tuple(f.key) in tops
              and f.z_max > tops[tuple(f.key)] + 2.4]
    above = {(r.building, tuple(r.key)) for r in walls.openings
             if tuple(r.key) in tops and r.origin[2] >= tops[tuple(r.key)]}
    houses = houses_with_street_side(plan, walls, buildings, faces)
    return {
        "openings": dict(sorted(kinds.items())),
        "openings_left_as_wall": dict(sorted(walls.dropped.items())),
        "openings_against_a_neighbour_left_out": int(plan.counts.get("blind_dropped", 0)),
        "walls_facing_a_street": len(plan.street),
        "walls_without_openings": sum(blank.values()),
        "walls_without_openings_by_kind": dict(sorted(blank.items())),
        "gable_ends": len(gables),
        "gable_ends_bare_over_the_eaves": sum(1 for g in gables if g not in above),
        "houses_with_a_street_side": houses["houses"],
        "houses_with_a_door_on_it": houses["with_door"],
    }


def houses_with_street_side(plan, walls, buildings, faces) -> dict:
    """The houses (`facades.walls.is_house`) with a street side, a wall at
    ground level facing a street (`plan.street`) big enough to hold an
    opening (`plan.chosen`), and how many of them have a door built on one
    of those walls. Lists the ids of the ones without."""
    from ..facades.walls import is_house

    street = {}
    for face in faces:
        key = tuple(face.key)
        building = buildings.buildings[face.building]
        if key in plan.street and key in plan.chosen and face.z_min <= building.ground_z_nap + 1.0 \
                and is_house(building):
            street.setdefault(face.building, set()).add(key)
    doors = {(r.building, r.key) for r in walls.openings if r.kind == "door"}
    without = [buildings.buildings[b].identifier for b, keys in sorted(street.items())
               if not any((b, k) in doors for k in keys)]
    return {"houses": len(street), "with_door": len(street) - len(without), "without": without}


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
    passage_texture, landmark_file = run.objects.passage_texture, run.objects.landmark_file
    roof_atlas = run.objects.roof_atlas if run.objects.roof_atlas.ok else None
    textures = run.objects.photo_textures
    photo_textures = textures.pages if textures is not None else None
    photo_normals = textures.normal_pages if textures is not None else None
    facades = run.objects.facades or {}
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
            # The walls', the parts' and the pitched roofs' table materials,
            # in the order buildings.npz numbers them.
            "walls": list(facades.get("walls") or []),
            "roof_tiles": list(facades.get("roofs") or []),
            # Atlas pages of walls that wear their own street photos, read by
            # the buildings' per-triangle photo page and UVs.
            "photo_files": [path.name for path in (photo_textures or [])],
            # A normal map per page, or "" for a page of photographs.
            "photo_normal_files": [
                path.name if path else "" for path in (photo_normals or [None] * len(photo_textures or []))
            ],
        },
        # Windmill sails, wind turbines and solar panels, as triangles.
        "landmarks": {"file": landmark_file.name} if landmark_file is not None else {},
        # The material the shops' names wear, one of the walls', which the
        # shop signs' named faces wear too (`src/shop_names.py`).
        "shop_names": {"material": facades["names"]} if facades.get("names") else {},
    }


def metadata(run) -> dict:
    """The buildings' blocks of metadata.json. The pipeline puts `buildings`
    and `materials` (what the photo, the roof pages and the facades are for)
    among the model's own, `landmarks` and `building_function` with the
    street detail, and the rest, in this order, after the street photos.

    The roof atlas pages, when the roofs have their own photo, change what
    the materials are for.
    """
    config, buildings, usage = run.config, run.objects.buildings, run.layout.usage
    roof_atlas = run.objects.roof_atlas
    lod = str(config.buildings["lod"])
    roof_files = roof_atlas.files if roof_atlas.ok else None
    facades = run.objects.facades or {}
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
                else "aerial ortho, top-down planar UV; used on the terrain and flat roofs"
            ),
            **(
                {
                    roof_material_name(i, len(roof_files)): (
                        f"roof atlas {name}: the ortho over each roof at a finer "
                        "resolution than the ground, one rectangle per building "
                        "or terrace, top-down UV into it; worn by the flat roofs"
                    )
                    for i, name in enumerate(roof_files)
                }
                if roof_files
                else {}
            ),
            "walls": (
                "Gevel_* rows of the material table, tinted to the wall's colour "
                "(<row>_<rrggbb>), UV in metres along the wall and up over the "
                "photograph's size"
            ),
            "pitched roofs": (
                "Dak_* rows, chosen by the colour of the roof photo, UV in metres "
                "along the eaves and up the slope over the photograph's size"
            ),
            "openings and parts": (
                "each opening set back in its wall by its reveal and closed by Glas "
                "(Roldeur on a roller door); frames (Kozijn), sills and steps "
                "(Dorpel), door leaves (Deur, Staaldeur, or the wall's boards), shop "
                "fronts' piers, stall risers and sign boards (Pui_Bord), gutters "
                "(Goot_Zink), roof trims (Daktrim) and plinths (Plint), tinted to the "
                "layout's colours, UV in metres"
            ),
            "shop names": (
                "M_shop_names: the names OpenStreetMap gives the shops, each drawn once "
                "on shop_names.png; on a sign board a quad 5 mm in front of it, on a "
                "shop sign its face, UV into the name's cell"
            ),
        },
        "landmarks": dict(getattr(buildings, "landmark_stats", {}) or {}),
        "building_function": usage.stats(),
        # What the walls and the roofs wear, and how much of each.
        **({"facades": dict(facades["stats"])} if facades.get("stats") else {}),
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
    stats = getattr(run.objects.buildings, "landmark_stats", {}) or {}
    landmarks = run.objects.landmarks
    used = set()
    # The buildings' kinds and ground floors read OpenStreetMap too, and the
    # shops' names are its.
    named = (run.objects.facades or {}).get("names")
    if stats.get("from_osm") or stats.get("ground_floors") or named:
        used.add("osm")
    if stats.get("typed"):
        used.add("top10nl")
    if stats.get("monuments"):
        used.add("monuments")
    if landmarks and landmarks.turbines:
        used.add("turbines")
    return used


__all__ = [
    "aerial_roof_colours",
    "apply_street_photos",
    "building_function",
    "credits",
    "facade_textures",
    "from_3dbag",
    "metadata",
    "passage_lining",
    "photo_walls",
    "roof_material_name",
    "roof_textures",
    "scene",
    "start",
    "wall_faces_of",
]
