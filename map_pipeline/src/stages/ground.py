"""Package A's stages: the ground, and what is built on it and along it.

Here the BGT's ground surfaces, the layered ground on the terrain with its
werven, harbour and guardrails, and the photographed paving; the decks,
walls and fences, bridges and tunnels, railways and platforms are in
`structures.py`. `pipeline.py` calls each function as its stage comes up,
with the run (`src/stages/__init__.py` lists what each layer's record
holds), and the package's `scene`, `metadata` and `credits`, here, once.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from ..config import PipelineConfig
from ..elevation import ensure_dsm, mesh_survey_error, raster_sampler
from ..guardrails import GuardrailSet, build_guardrails
from ..harbour import HarbourSet, build_harbour
from ..layered import MOTORWAY, build_layered_ground, flush_walkways
from ..profiles import holding_walls, laid_ground
from ..plan import Plan
from ..railings import guarded_area
from ..rails import KIND_NAMES as RAIL_KIND_NAMES
from ..structures import KIND_NAMES as STRUCTURE_KIND_NAMES
from ..track_profile import split_on_beds
from ..street_sheet import lay_grid
from ..structures import bridge_parts, deck_outlines, decks_on_the_ground, fill_under_decks
from ..surfaces import build_surfaces, write_land_cover
from ..tunnel_ground import dig_approaches, lift_area_tunnels, plan_area_tunnels
from ..tunnels import hole_lid, mouth_holes, mouths, seat_mouths
from .streets import street_heights, under_buildings

LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The stages
# ---------------------------------------------------------------------------


def bgt_surfaces(run) -> None:
    """The ground surfaces stage: the BGT's roads, paving, green and water.

    Sets `layout.bgt`, the BGT read once with the role of each part (`plan.Plan`),
    which every later stage builds on; `surfaces`; and for the ground stage
    the surface model the water levels were read from and the outlines of
    the canal bridges' decks.
    """
    config, work_dir, out_dir, terrain = run.config, run.work_dir, run.out_dir, run.survey.terrain
    want_structures = run.want.structures
    run.layout.bgt = Plan.read(config.bbox, {
        "page_limit": int(config.surfaces["page_limit"]),
        "timeout": float(config.surfaces["timeout_s"]),
        "max_retries": int(config.surfaces["max_retries"]),
        "max_pages": int(config.surfaces["max_pages"]),
    })
    # The surface model reads the water levels: the bare-earth model has
    # next to nothing over water, and what it has is ships.
    level_dsm = None
    if bool(config.surfaces.get("water", True)):
        level_dsm = ensure_dsm(
            terrain.bbox,
            work_dir,
            wcs_url=str(config.terrain["wcs_url"]),
            resolution_m=float(config.terrain["resolution_m"]),
            timeout=float(config.terrain["timeout_s"]),
            max_retries=int(config.terrain["max_retries"]),
        )
    # A tunnel's approaches the survey was flown before are drawn from the
    # BGT into it and into the grid, before anything reads them: the mouths,
    # the walls, the kerbs. Under the bridges over them, as high as the
    # surface model has those.
    if want_structures and config.structures.get("tunnels", True):
        run.works.approaches = dig_approaches(run.layout.bgt, terrain, surface=level_dsm)

    # Under a viaduct the ground is the road that runs under it, not the
    # embankment either side nor the deck the survey read as ground.
    approaches = {}

    def mend_approaches(water):
        approaches["decks"] = deck_outlines(run.layout.bgt, water=water)
        if config.structures.get("ground_under_decks", True):
            approaches["under"] = fill_under_decks(
                terrain, run.layout.bgt, water=water,
                dsm_at=raster_sampler(level_dsm) if level_dsm else None,
            )

    surfaces = build_surfaces(
        run.layout.bgt,
        work_dir,
        surfaces_cfg=config.surfaces,
        terrain=terrain,
        level_raster=level_dsm,
        with_water=(
            mend_approaches
            if want_structures and config.structures.get("bridges", True)
            else None
        ),
    )
    run.ground.canal_decks = approaches.get("decks", ())
    if surfaces.class_grid is not None:
        write_land_cover(surfaces, config.bbox, out_dir)
    run.ground.surfaces, run.survey.level_dsm = surfaces, level_dsm


def _laid_at(run, laid):
    """The ground as it is laid where the survey saw none, as a sampler: the
    streets on their sheet, then the ground on the tracks' beds, the yard's
    margins at their own outline rather than the grid's nodes."""
    streets, profiles = run.ground.streets, run.layout.track_profiles
    on_grid = laid_ground(run.survey.terrain, laid)
    yard = profiles.margins if profiles is not None else None

    def laid_at(x, y):
        x, y = (np.asarray(v, dtype=np.float64) for v in (x, y))
        out = np.full(x.shape, np.nan)
        if streets is not None:
            out = streets.top(x.ravel(), y.ravel(), reach=0.0).reshape(x.shape)
        if yard is not None:
            out = np.where(np.isfinite(out), out, profiles.margin_at(x, y))
        return np.where(np.isfinite(out), out, on_grid(x, y)) if on_grid is not None else out

    return laid_at


def terrain_and_layers(run) -> None:
    """The terrain and ground layers stage.

    Sets `ground_layers` (and `terrain.mesh` and `terrain.layers` to it),
    `harbour` and `guardrails`, and for the bridges stage the tunnels planned
    before the ground and what cutting their mouths did.
    """
    config, work_dir, terrain, surfaces = run.config, run.work_dir, run.survey.terrain, run.ground.surfaces
    want_structures = run.want.structures
    canal_decks, level_dsm = run.ground.canal_decks, run.survey.level_dsm
    harbour = HarbourSet()
    werf = None
    guardrails = GuardrailSet()
    # The tunnels, when the layered ground has to know their mouths first.
    early_tunnels = None
    mouth_list = []
    mouths_cut = None
    # The modellers' ground: a coarse terrain within tolerance of the
    # survey, the roads, walkways and grass lying on it as objects of
    # their own. Built before anything is placed, which then stands on
    # whichever layer is under it.
    settings = config.layered
    curb = settings["curb"]
    # The bare-earth survey as fetched, before any smoothing: only the
    # DTM is bare earth, a DSM would read every parked car as a kerb.
    dtm_tif = work_dir / f"ahn_{str(config.terrain['ahn_model']).lower()}.tif"
    if str(config.terrain["ahn_model"]).upper() != "DTM":
        dtm_tif = work_dir / "ahn_dtm.tif"
    # The tracks' beds, before the tunnels under them and the ground:
    # the railway's own ground is laid to them.
    laid = None
    if run.want.rails:
        from .structures import rail_beds

        laid = rail_beds(run)
    # The tunnels' mouths, before the ground: it is cut away behind
    # each as it is built (`tunnels.mouth_holes`), not bent into
    # shape afterwards. Read off the survey, so the same mouths the
    # structures stage would find.
    if want_structures and config.structures["tunnels"]:
        import shapely

        early_tunnels = plan_area_tunnels(
            run.layout.bgt, config.structures, terrain,
            water=surfaces.water,
            # A tunnel under the tracks stays a deck under their beds.
            beds=run.layout.track_profiles.beds() if run.layout.track_profiles is not None else (),
        )
        mouth_list = mouths(early_tunnels, area=shapely.box(*config.bbox.as_list()))
        # Over an underpass the survey saw a deck, not ground, and
        # the grid filled the gap from the cutting floors: through
        # the tunnel's roof. Up to what stands on it, first.
        lifted = lift_area_tunnels(
            terrain, early_tunnels, water=surfaces.water, laid=laid,
        )
        if lifted["nodes_lifted"]:
            LOG.info(
                "ground over the tunnels: %d grid nodes lifted to what stands on them "
                "(median %.2f m, at most %.2f m)",
                lifted["nodes_lifted"], lifted["median_lift_m"], lifted["largest_lift_m"],
            )
    survey = raster_sampler(dtm_tif) if dtm_tif.is_file() else None
    profiles = run.layout.track_profiles
    # The decks, first: one the ground carries is ground like the rest of it.
    if want_structures and config.structures.get("bridges", True):
        run.works.bridge_parts, surfaces.areas, slabs = decks_on_the_ground(
            bridge_parts(run.layout.bgt), surfaces.areas, water=surfaces.water, ground_at=survey,
            surface_at=raster_sampler(level_dsm) if level_dsm else None, tracks=profiles,
        )
        if slabs:
            LOG.info("bridges: %d decks at ground level left to the ground that carries them", slabs)
    # Cut along the tracks' beds, so the ground under them lies on them.
    areas = split_on_beds(surfaces.areas, profiles.footprint()) if profiles is not None else surfaces.areas
    kerbed = survey is not None and settings.get("kerbs", True) and settings.get("flush_walkways", True)
    kerbs = flush_walkways(areas, survey) if kerbed else None
    # The streets' heights, with the decks they run over, before the ground:
    # the grid, the ground, the bridges and the quays are all laid to them.
    streets, street_stats = None, {}
    if survey is not None:
        streets, keep, wet = street_heights(
            run, areas, survey_at=survey, mouth_list=mouth_list, tunnels=early_tunnels, laid=laid,
        )
    built = None
    if streets is not None:
        built = under_buildings(run.layout.bgt)
        street_stats = {**streets.stats, **lay_grid(
            terrain, streets, survey_at=survey, laid=laid, keep=keep, wet=wet, built=built,
        )}
    run.ground.streets = streets
    # The walls between a canal street and its wharf, every other wall the
    # survey falls across (down a ramp), and where two streets border each
    # other at two heights without one: the ground drops at them rather than
    # down a bank.
    run.ground.laid_at = _laid_at(run, laid)
    run.ground.held = holding_walls(
        run.layout.bgt, survey, run.ground.laid_at, yard=profiles.margins if profiles is not None else None,
    ) if survey is not None else []
    walls = [*(surfaces.walls if settings.get("werven", True) else ()), *run.ground.held]
    if streets is not None:
        drops = streets.drops(walls)
        street_stats["drops_without_a_wall"] = len(drops)
        walls += drops
    ground_layers = build_layered_ground(
        terrain,
        areas,
        prefix=str(settings["prefix"]),
        tolerance_m=float(settings["tolerance_m"]),
        outline_m=float(settings["outline_m"]),
        walkway_raise_m=(
            float(curb["height_m"]) - float(curb["height_offset_curb_m"])
            if settings.get("kerbs", True)
            else 0.0
        ),
        # Carved in as ditches and canals; no water surface is drawn.
        water=surfaces.water,
        laid=laid,
        margins=profiles if profiles is not None and profiles.margins is not None else None,
        quays=surfaces.quays,
        ditch_depth_m=float(settings["ditch_depth_m"]),
        square_m=float(settings["square_m"]),
        # The survey at its own half metre: a kerb of 6 cm is a step
        # there and a slope on the terrain's grid.
        ground_at=survey if kerbed else None,
        streets=streets,
        walls=walls,
        # The ground under a canal bridge is the ground beside it.
        under_decks=canal_decks,
        # No ground just behind a tunnel's mouth: its cap is there.
        holes=mouth_holes(mouth_list),
    )
    ground_layers.stats.update({"streets": street_stats, **({"kerbs": kerbs} if kerbs is not None else {})})
    if mouth_list:
        # The road in the cutting meets the tunnel's floor exactly.
        seated = seat_mouths(ground_layers.mesh, mouth_list, ground_at=terrain.sample)
        # A track or a street crossing over the hole stands on its lid.
        ground_layers.mesh.lid = hole_lid(mouth_list, ground_at=terrain.sample)
        ground_layers.mesh.mouths = [m.line for m in mouth_list]
        early_tunnels.ground_cut = True
        mouths_cut = {
            "mouths_opened": len(mouth_list),
            "ground_faces_cut": int(ground_layers.stats.get("holes_faces_left_out", 0)),
            "mouth_points_seated": seated["points_seated"],
            "mouth_points_left_at_survey": seated["points_left"],
            "mouth_seat_largest_m": seated["largest_move_m"],
            "grid_nodes_lifted_over_tunnels": lifted["nodes_lifted"],
            "grid_nodes_lifted_to_a_rail_deck": lifted["nodes_lifted_to_a_deck"],
            "grid_lift_over_tunnels_largest_m": lifted["largest_lift_m"],
        }
        LOG.info(
            "tunnel mouths: %d cut into the ground, %d faces left out; "
            "%d points on the mouth lines set on the floor (at most %.2f m), "
            "%d beside the cutting left as surveyed",
            len(mouth_list), mouths_cut["ground_faces_cut"],
            seated["points_seated"], seated["largest_move_m"], seated["points_left"],
        )
    terrain.mesh = ground_layers.mesh
    terrain.layers = ground_layers
    ground_layers.save(work_dir)
    error = mesh_survey_error(terrain, tolerance_m=float(settings["tolerance_m"]), leave_out=built)
    if error:
        terrain.survey_error = error
        LOG.info(
            "terrain within %.3f m of the survey on 95%% of the ground, "
            "%.3f m on 99%%",
            error["p95_m"],
            error["p99_m"],
        )
    if surfaces.walls and settings.get("werven", True):
        # A brick wall on each, from the wharf to the street, with
        # the cellars' doors in it; the quays along them their brick too.
        from ..werf import build_werf_walls, save_werf
        from .structures import table_set

        werf = build_werf_walls(surfaces.walls, ground_layers.surface_at)
        if len(werf):
            save_werf(werf, work_dir / "werf.npz")
            table_set(run, "M_werfmuur")
            table_set(run, "M_werf_brick")
        else:
            werf = None
    if surfaces.water and bool(settings.get("harbour", True)):
        # Quay faces, jetties, pontoons and mooring posts, at the
        # water levels just read and the ground just built; and the
        # cranes and containers the surface model saw.
        harbour = build_harbour(
            run.layout.bgt,
            work_dir,
            water=surfaces.water,
            quays=surfaces.quays,
            surface_at=ground_layers.surface_at,
            dsm_path=level_dsm,
            fittings=bool(settings.get("harbour_fittings", True)),
            cranes=bool(settings.get("harbour_cranes", True)),
            containers=bool(settings.get("harbour_containers", True)),
        )
    if bool(settings.get("guardrails", True)) and (
        ground_layers.mesh.face_kind == MOTORWAY
    ).any():
        # Steel guardrails along the motorway, standing on the ground
        # just built, and not where the BGT has a wall or fence.
        guardrails = build_guardrails(
            ground_layers,
            surfaces.areas,
            bbox=config.bbox,
            guarded=guarded_area(run.layout.bgt),
            collision_thickness_m=(
                float(config.barriers.get("collision_thickness_m", 0.30))
                if config.export.get("collision", False)
                else None
            ),
            work_dir=work_dir,
        )
    run.ground.ground_layers, run.ground.harbour, run.ground.werf, run.ground.guardrails = (
        ground_layers, harbour, werf, guardrails,
    )
    run.works.early_tunnels, run.ground.mouths_cut = early_tunnels, mouths_cut


def paving_from_photos(run) -> None:
    """In the street photos stage: the paving's colour as the street sees
    it, where the photos read it. Sets `paving_seen`."""
    config, terrain, surfaces = run.config, run.survey.terrain, run.ground.surfaces
    street_photos, trees = run.survey.street_photos, run.objects.trees
    if config.layered.get("paving", True) and street_photos.coverage is not None:
        # The paving's colour as the street sees it: the aerial makes
        # red-brown brick grey.
        from ..facade_capture import PhotoPixels, crowns_from_trees
        from ..paving import photo_colours
        from ..photo_coverage import _SegmentIndex

        run.ground.paving_seen = photo_colours(
            street_photos.photos, surfaces.areas, terrain.sample, PhotoPixels(max_cached=2),
            faces_index=_SegmentIndex(street_photos.coverage.faces),
            crowns=crowns_from_trees(trees) if len(trees) else [],
        )


def paving_textures(run) -> None:
    """In the facade textures stage: the photographed paving of every
    material the ground wears, coloured from the street photos where they
    read it and from the aerial elsewhere. Sets what `scene` hands Blender."""
    config, work_dir, aerial = run.config, run.work_dir, run.survey.aerial
    surfaces, ground_layers, paving_seen = run.ground.surfaces, run.ground.ground_layers, run.ground.paving_seen
    paving_entry: dict = {}
    if config.layered.get("paving", True):
        from ..layered import MATERIAL_NAMES
        from ..paving import aerial_colours, build_paving_textures, scene_entry, target_colours

        # And the decks' streets: on the ground's layers, and on the decks'
        # tops (`decks.deck_paving`).
        storey = getattr(ground_layers.storey, "material", ())
        decks = getattr(run.works.structures, "tri_paving", None)
        decks = () if decks is None else decks
        used = [
            MATERIAL_NAMES[m]
            for m in sorted({int(v) for v in [*ground_layers.face_material, *storey, *decks] if v >= 0})
        ]
        targets = target_colours(
            used,
            photo=paving_seen,
            aerial=aerial_colours(surfaces.areas, aerial.path, aerial.path.with_suffix(".pgw")),
        )
        paving_entry = scene_entry(build_paving_textures(used, work_dir, targets=targets))
    run.ground.paving_entry = paving_entry


# ---------------------------------------------------------------------------
# What the pipeline writes: scene.json, metadata.json, the credits
# ---------------------------------------------------------------------------


def layered_scene(
    config: PipelineConfig, ground, harbour=None, guardrails=None, paving=None, werf=None,
) -> dict:
    """What the Blender stage needs to build the modellers' ground."""
    settings = config.layered
    curb = settings["curb"]
    return {
        "file": "layered_ground.npz",
        "prefix": str(settings["prefix"]),
        "kerbs": bool(settings.get("kerbs", True)),
        # The curb generator's own inputs, by the names its interface uses.
        "curb": {
            "Width": float(curb["width_m"]),
            "Height": float(curb["height_m"]),
            "Height Offset Curb": float(curb["height_offset_curb_m"]),
            "Curb Slant": float(curb["slant"]),
            "Bevel": float(curb["bevel_m"]),
            "Bevel Inner": float(curb["bevel_inner_m"]),
            "Walkway Height Offset": float(curb["walkway_height_offset_m"]),
            "Bevel Curb Outer": bool(curb["bevel_curb_outer"]),
            "Bevel Curb Inner": bool(curb["bevel_curb_inner"]),
            "Smooth by Angle": math.radians(float(curb["smooth_angle_deg"])),
        },
        "water_surface": bool(settings.get("water_surface", True)),
        "harbour": "harbour.npz" if harbour is not None and len(harbour) else "",
        "guardrails": "guardrails.npz" if guardrails is not None and len(guardrails) else "",
        "water_level_offset_m": float(settings.get("water_level_offset_m", 0.0)),
        "walkway_material": str(curb.get("walkway_material") or ""),
        "curb_material": str(curb.get("curb_material") or "Beton"),
        # Photographed paving per material (`src/paving.py`); a material not
        # here keeps its flat colour.
        "paving": dict(paving or {}),
        # Beside photographed paving the hand-made file's white kerb glares:
        # grey concrete, as kerbs are.
        "curb_rgb": [0.3, 0.3, 0.29] if paving else None,
        # The walls between canal streets and their wharves (`src/werf.py`),
        # in M_werfmuur, and the quays along them in M_werf_brick
        # (`table_sets`).
        "werf": {"file": "werf.npz"} if werf is not None and len(werf) else {},
        "stats": {
            k: v for k, v in ground.stats.items()
            if k in ("faces", "vertices", "quad_share", "grid_error_max_m")
        },
    }


def scene(run) -> dict:
    """The ground's blocks of scene.json: the walls, fences and hedges, the
    railways, the platforms, the bridges and tunnels, and the ground itself
    (`layered`), which goes last."""
    barriers_cfg = run.config.barriers
    fence_texture, rail_texture = run.works.fence_texture, run.works.rail_texture
    return {
        # Barriers share the furniture atlas, so they are gated on the same
        # texture existing rather than on one of their own.
        "barriers": (
            {
                "file": "barriers.npz",
                # The alpha-clipped fence texture, not the furniture atlas:
                # a fence is mostly holes and the atlas has none.
                "texture": fence_texture.name,
                "fence_tile_m": float(
                    (barriers_cfg or {}).get("fence_tile_m", 2.5)
                ),
            }
            if fence_texture is not None
            else {}
        ),
        "rails": (
            {
                "file": "rails.npz",
                "texture": rail_texture.name,
                "kind_names": {str(k): v for k, v in RAIL_KIND_NAMES.items()},
                # Metres of track one tile of the atlas covers, which is what
                # puts the sleepers at roughly their real spacing.
                "tile_length_m": 2.0,
            }
            if rail_texture is not None
            else {}
        ),
        # Station platforms (`src/platforms.py`): one object each, in plain
        # materials by name, so a photographed paving of the same name wins.
        "platforms": {"file": "platforms.npz"} if len(run.works.platforms) else {},
        # Cast concrete, M_structure; the sides and arches of bridge bodies
        # in M_bridge_brick (`table_sets`). The roads and paths on the decks
        # are the ground's own layers (`deck_storey`).
        "structures": (
            {
                "file": "structures.npz",
                "kind_names": {str(k): v for k, v in STRUCTURE_KIND_NAMES.items()},
            }
            if len(run.works.structures.tris)
            else {}
        ),
        # The rows of the material table the structures wear photographed:
        # each row's colour, normal and mask maps (`structures.table_set`).
        "table_sets": dict(run.table_sets),
        # The modellers' ground: the coarse terrain with roads, walkways and
        # grass as their own objects in it, and the walkways carry the curb
        # generator.
        "layered": layered_scene(
            run.config, run.ground.ground_layers, run.ground.harbour, guardrails=run.ground.guardrails,
            paving=run.ground.paving_entry, werf=run.ground.werf,
        ),
    }


def metadata(run) -> dict:
    """The ground's blocks of metadata.json. The pipeline puts `surfaces`
    with the surface model's other numbers, and the rest, in this order,
    after the traffic."""
    surfaces, barriers, guardrails = run.ground.surfaces, run.works.barriers, run.ground.guardrails
    rails, platforms, structures = run.works.rails, run.works.platforms, run.works.structures
    return {
        "surfaces": surfaces.stats(),
        "barriers": barriers.stats(),
        **({"guardrails": guardrails.stats()} if len(guardrails) else {}),
        "railways": {
            **rails.stats(),
            # How the beds were read and laid (`track_profile`).
            **({"profiles": run.layout.track_profiles.counts} if run.layout.track_profiles is not None else {}),
        },
        **({"platforms": platforms.stats()} if len(platforms) else {}),
        "structures": {
            **structures.stats(),
            "deck_heights_from": "AHN DSM, median over each deck",
            "deck_thickness": "chosen (structures.deck_thickness_m), not measured",
            "tunnel_depth": (
                "measured at the mouths, from the AHN DTM over the cutting "
                "in front of each; drawn between them, under the ground or "
                "water over the tunnel: no open dataset carries Dutch "
                "tunnel depths"
            ),
            **({"tunnel_approaches": (
                "drawn from the BGT, not measured: the AHN was flown before "
                "they were dug, and read the ground they were dug from "
                "(approaches_drawn)"
            )} if run.works.approaches else {}),
            "tunnels": structures.tunnels.stats() if len(structures.tunnels) else [],
        },
    }


def credits(run) -> set[str]:
    """The sources the stages here drew from, beyond the ones every model
    credits: `src.export.ATTRIBUTION` keys."""
    structures = run.works.structures
    used = set()
    if run.works.barriers.counts.get("flights_from_osm"):
        used.add("osm")
    if bool(structures.bridges and any(
        b.get("source") == "water board" for b in structures.bridges
    )) or bool(structures.locks or structures.weirs):
        used.add("waterworks")
    return used


__all__ = [
    "bgt_surfaces",
    "credits",
    "layered_scene",
    "metadata",
    "paving_from_photos",
    "paving_textures",
    "scene",
    "start",
    "terrain_and_layers",
]
