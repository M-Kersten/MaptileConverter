"""Package A's stages: the ground, and what is built on it and along it.

Here the BGT's ground surfaces, the layered ground on the terrain with its
werven, harbour and guardrails, and the photographed paving; the decks,
walls and fences, bridges and tunnels, railways and platforms are in
`structures.py`. `pipeline.py` calls each function as its stage comes up,
with the run (`src/stages/__init__.py` says how they share it), and the
package's `start`, `scene`, `metadata` and `credits`, here, once.

Set on the run by the package, for the stages after these and the checks:
`surfaces`, `ground_layers` (the ground as built, also `terrain.layers`,
with `terrain.mesh` its mesh), `harbour`, `guardrails`, `deck_plan` and
`deck_at` (the top of a bridge deck at a point, or None), `paving_seen`,
`barriers`, `structures`, `rails` and `platforms`, and `table_sets`, the
photographed sets of the table's rows its structures wear
(`structures.table_set`). The rest is what its stages hand each other;
`structures.concrete_texture` is the concrete the passages under buildings
are lined in.
"""

from __future__ import annotations

import logging
import math

from ..barriers import BarrierSet
from ..bgt import fetch_current
from ..config import PipelineConfig
from ..elevation import ensure_dsm, mesh_survey_error, raster_sampler
from ..guardrails import GuardrailSet, build_guardrails
from ..harbour import HarbourSet, build_harbour
from ..layered import MOTORWAY, build_layered_ground
from ..platforms import PlatformSet, StationPlan
from ..railings import guarded_area
from ..rails import KIND_NAMES as RAIL_KIND_NAMES
from ..rails import RailSet
from ..structures import KIND_NAMES as STRUCTURE_KIND_NAMES
from ..structures import (
    StructureSet,
    deck_outlines,
    fill_approaches,
    fill_under_decks,
)
from ..surfaces import build_surfaces, write_land_cover
from ..tunnel_ground import lift_area_tunnels, plan_area_tunnels
from ..tunnels import hole_lid, mouth_holes, mouths, seat_mouths

LOG = logging.getLogger(__name__)


def start(run) -> None:
    """What the package's stages set, here and in `structures.py`, empty:
    what a run with them off has."""
    run.surfaces = None
    run.level_dsm = None
    run.canal_decks = ()
    run.ground_layers = None
    run.harbour = HarbourSet()
    run.werf = None
    run.guardrails = GuardrailSet()
    # The tunnels, when the layered ground has to know their mouths first.
    run.early_tunnels = None
    run.mouths_cut = None
    run.deck_plan = None
    run.deck_at = None
    run.paving_seen = {}
    run.barriers = BarrierSet()
    run.fence_texture = None
    run.structures = StructureSet()
    run.table_sets = {}
    run.rails = RailSet()
    # The tracks' beds, planned with the ground (`structures.rail_beds`).
    run.track_profiles = None
    run.rail_texture = None
    run.station = StationPlan()
    run.platforms = PlatformSet()
    run.paving_entry = {}


# ---------------------------------------------------------------------------
# The stages
# ---------------------------------------------------------------------------


def bgt_surfaces(run) -> None:
    """The ground surfaces stage: the BGT's roads, paving, green and water.

    Sets `surfaces`, and for the ground stage the surface model the water
    levels were read from and the outlines of the canal bridges' decks.
    """
    config, work_dir, out_dir, terrain = run.config, run.work_dir, run.out_dir, run.terrain
    want_structures = run.want.structures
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

    # The survey has no ground on a canal bridge's ramps: AHN files
    # them with the bridge, and the hole, filled in from all round,
    # sank every street into the canal at the bridge. Filled from the
    # street side instead, once the water is known and before the
    # ground is built on it. And under a viaduct the ground is the road
    # that runs under it, not the embankment either side nor the deck
    # the survey read as ground.
    approaches = {}

    def mend_approaches(water):
        approaches["decks"] = deck_outlines(
            config.bbox, structures_cfg=config.structures, water=water,
        )
        filled = fill_approaches(terrain, approaches["decks"], water=water)
        if filled:
            LOG.info("%d terrain nodes on the streets up to bridges filled "
                     "from the street", filled)
        if config.structures.get("ground_under_decks", True):
            approaches["under"] = fill_under_decks(
                terrain, config.bbox, structures_cfg=config.structures, water=water,
                dsm_at=raster_sampler(level_dsm) if level_dsm else None,
            )

    surfaces = build_surfaces(
        config.bbox,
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
    run.canal_decks = approaches.get("decks", ())
    if surfaces.class_grid is not None:
        write_land_cover(surfaces, config.bbox, out_dir)
    run.surfaces, run.level_dsm = surfaces, level_dsm


def terrain_and_layers(run) -> None:
    """The terrain and ground layers stage.

    Sets `ground_layers` (and `terrain.mesh` and `terrain.layers` to it),
    `harbour` and `guardrails`, and for the bridges stage the tunnels planned
    before the ground and what cutting their mouths did.
    """
    config, work_dir, terrain, surfaces = run.config, run.work_dir, run.terrain, run.surfaces
    want_structures = run.want.structures
    canal_decks, level_dsm = run.canal_decks, run.level_dsm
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
            config.bbox, config.structures, terrain,
            water=surfaces.water,
            # A tunnel under the tracks stays a deck under their beds.
            beds=run.track_profiles.beds() if run.track_profiles is not None else (),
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
    ground_layers = build_layered_ground(
        terrain,
        surfaces.areas,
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
        quays=surfaces.quays,
        ditch_depth_m=float(settings["ditch_depth_m"]),
        square_m=float(settings["square_m"]),
        # The survey at its own half metre: a kerb of 6 cm is a step
        # there and a slope on the terrain's grid.
        ground_at=(
            raster_sampler(dtm_tif)
            if settings.get("kerbs", True) and settings.get("flush_walkways", True)
            and dtm_tif.is_file()
            else None
        ),
        # The walls between a canal street and its wharf: the ground
        # drops at them rather than down a bank.
        walls=surfaces.walls if settings.get("werven", True) else (),
        # The ground under a canal bridge is the ground beside it.
        under_decks=canal_decks,
        # No ground just behind a tunnel's mouth: its cap is there.
        holes=mouth_holes(mouth_list),
    )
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
    error = mesh_survey_error(terrain, tolerance_m=float(settings["tolerance_m"]))
    if error:
        terrain.survey_error = error
        LOG.info(
            "terrain within %.3f m of the survey on 95%% of the ground, "
            "%.3f m on 99%%",
            error["p95_m"],
            error["p99_m"],
        )
    bgt_kwargs = {
        "page_limit": int(config.surfaces["page_limit"]),
        "timeout": float(config.surfaces["timeout_s"]),
        "max_retries": int(config.surfaces["max_retries"]),
        "max_pages": int(config.surfaces["max_pages"]),
    }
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
            config.bbox,
            work_dir,
            water=surfaces.water,
            quays=surfaces.quays,
            surface_at=ground_layers.surface_at,
            dsm_path=level_dsm,
            fittings=bool(settings.get("harbour_fittings", True)),
            cranes=bool(settings.get("harbour_cranes", True)),
            containers=bool(settings.get("harbour_containers", True)),
            fetch_kwargs=bgt_kwargs,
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
            guarded=guarded_area(config.bbox, fetch_current, bgt_kwargs),
            collision_thickness_m=(
                float(config.barriers.get("collision_thickness_m", 0.30))
                if config.export.get("collision", False)
                else None
            ),
            work_dir=work_dir,
        )
    run.ground_layers, run.harbour, run.werf, run.guardrails = (
        ground_layers, harbour, werf, guardrails,
    )
    run.early_tunnels, run.mouths_cut = early_tunnels, mouths_cut


def paving_from_photos(run) -> None:
    """In the street photos stage: the paving's colour as the street sees
    it, where the photos read it. Sets `paving_seen`."""
    config, terrain, surfaces = run.config, run.terrain, run.surfaces
    street_photos, trees = run.street_photos, run.trees
    if config.layered.get("paving", True) and street_photos.coverage is not None:
        # The paving's colour as the street sees it: the aerial makes
        # red-brown brick grey.
        from ..facade_capture import PhotoPixels, crowns_from_trees
        from ..paving import photo_colours
        from ..photo_coverage import _SegmentIndex

        run.paving_seen = photo_colours(
            street_photos.photos, surfaces.areas, terrain.sample, PhotoPixels(max_cached=2),
            faces_index=_SegmentIndex(street_photos.coverage.faces),
            crowns=crowns_from_trees(trees) if len(trees) else [],
        )


def paving_textures(run) -> None:
    """In the facade textures stage: the photographed paving of every
    material the ground wears, coloured from the street photos where they
    read it and from the aerial elsewhere. Sets what `scene` hands Blender."""
    config, work_dir, aerial = run.config, run.work_dir, run.aerial
    surfaces, ground_layers, paving_seen = run.surfaces, run.ground_layers, run.paving_seen
    paving_entry: dict = {}
    if config.layered.get("paving", True):
        from ..layered import MATERIAL_NAMES
        from ..paving import aerial_colours, build_paving_textures, scene_entry, target_colours

        # And the decks' streets: on the ground's layers, and on the decks'
        # tops (`decks.deck_paving`).
        storey = getattr(ground_layers.storey, "material", ())
        decks = getattr(run.structures, "tri_paving", None)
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
    run.paving_entry = paving_entry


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
    fence_texture, rail_texture = run.fence_texture, run.rail_texture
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
        "platforms": {"file": "platforms.npz"} if len(run.platforms) else {},
        # Cast concrete, M_structure; the sides and arches of bridge bodies
        # in M_bridge_brick (`table_sets`). The roads and paths on the decks
        # are the ground's own layers (`deck_storey`).
        "structures": (
            {
                "file": "structures.npz",
                "kind_names": {str(k): v for k, v in STRUCTURE_KIND_NAMES.items()},
            }
            if len(run.structures.tris)
            else {}
        ),
        # The rows of the material table the structures wear photographed:
        # each row's colour, normal and mask maps (`structures.table_set`).
        "table_sets": dict(run.table_sets),
        # The modellers' ground: the coarse terrain with roads, walkways and
        # grass as their own objects in it, and the walkways carry the curb
        # generator.
        "layered": layered_scene(
            run.config, run.ground_layers, run.harbour, guardrails=run.guardrails,
            paving=run.paving_entry, werf=run.werf,
        ),
    }


def metadata(run) -> dict:
    """The ground's blocks of metadata.json. The pipeline puts `surfaces`
    with the surface model's other numbers, and the rest, in this order,
    after the traffic."""
    surfaces, barriers, guardrails = run.surfaces, run.barriers, run.guardrails
    rails, platforms, structures = run.rails, run.platforms, run.structures
    return {
        "surfaces": surfaces.stats(),
        "barriers": barriers.stats(),
        **({"guardrails": guardrails.stats()} if len(guardrails) else {}),
        "railways": {
            **rails.stats(),
            # How the beds were read and laid (`track_profile`).
            **({"profiles": run.track_profiles.counts} if run.track_profiles is not None else {}),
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
            "tunnels": structures.tunnels.stats() if len(structures.tunnels) else [],
        },
    }


def credits(run) -> set[str]:
    """The sources the stages here drew from, beyond the ones every model
    credits: `src.export.ATTRIBUTION` keys."""
    structures = run.structures
    used = set()
    if run.barriers.counts.get("flights_from_osm"):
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
