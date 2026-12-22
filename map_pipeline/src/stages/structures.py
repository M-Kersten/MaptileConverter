"""Package A's stages for its structures: the bridge decks as planned for what
stands on them, the walls, fences and hedges, the bridges and tunnels, the
railways and the station platforms. `pipeline.py` calls each as its stage
comes up, with the run; `ground.py` holds the package's other stages and
their blocks of the files the pipeline writes.
"""

from __future__ import annotations

import functools
import logging
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..barriers import build_barriers
from ..deck_storey import build_storeys
from ..elevation import ensure_dsm, raster_sampler
from ..atlases import (
    generate_fence_texture,
    generate_furniture_texture,
    generate_rail_texture,
)
from ..furniture import save_furniture
from ..layered import GRASS, area_shape
from ..platforms import (
    StationPlan,
    build_platforms,
    no_trees as railway_without_trees,
    plan_stations,
    platform_outlines,
    save_platforms,
    station_layout,
    write_station_list,
)
from ..rails import build_rails, draw_rails, save_rails
from ..structures import build_structures, plan_decks, save_structures, write_bridge_list
from ..track_profile import RAIL_AREA_FUNCTIONS, lay_rail_beds, plan_profiles, rail_areas, yard_margins
from ..waterworks import fetch_waterworks

LOG = logging.getLogger(__name__)


def decks(run) -> None:
    """The bridge decks as the bridges stage will build them, for the things
    that stand on one, and for the bridges themselves, built at the heights
    planned here. Run between the ground and the trees, with the surface
    model's sampler on the run; sets `deck_plan` and `deck_at`. The roads and
    walkways on the decks go into the layered ground (`deck_storey`), which
    is changed to meet them and saved again."""
    config, terrain, surfaces, buildings = run.config, run.survey.terrain, run.ground.surfaces, run.objects.buildings
    surface_at, ground_layers = run.survey.surface_at, run.ground.ground_layers
    if run.want.structures and config.structures.get("bridges", True):
        try:
            deck_plan = plan_decks(
                config.bbox,
                structures_cfg=config.structures,
                terrain=terrain,
                dsm_sampler=surface_at,
                # The same water the bridges stage reads: a deck over it
                # is a hump, and what stands on it follows.
                water=surfaces.water,
                # Where the roofs are: the survey saw them and not the
                # deck under them, and a deck under a roof is the
                # building's.
                buildings=buildings,
                # A deck that carries track is built to the beds, planned
                # along the rails by the ground stage.
                tracks=run.layout.track_profiles,
                bgt=run.layout.bgt,
                # The decks over water lie on the streets' own sheet.
                parts=run.works.bridge_parts, streets=run.ground.streets,
            )
            run.works.deck_plan, run.works.deck_at = deck_plan, deck_plan.at
        except Exception as exc:  # noqa: BLE001 - what stands on a deck stays on the ground
            LOG.warning("could not plan the bridge decks (%s); they are read again "
                        "when the bridges are built", exc)
            return
        if ground_layers is not None:
            build_storeys(deck_plan, surfaces.areas, ground_layers,
                          beds=run.layout.bgt.union("track_bed_on_deck"),
                          through=run.layout.bgt.union("underpass"))
            ground_layers.save(run.work_dir)


def tree_free_railway(run) -> list:
    """Where the tree detector keeps off the railway (`platforms.no_trees`).

    Off the plan, before the railway is built, and whether or not it is: a
    roof edge taken for a tree is no tree with the tracks left out either.
    """
    return railway_without_trees(run.layout.bgt, build_rails(run.layout.bgt))


def stair_outlines(surfaces) -> list:
    """The BGT's flights of public steps ("voetpad op trap"), as polygons."""
    import numpy as np
    import shapely

    from ..layered import is_stair
    from ..terrain_mesh import _polygonal

    out = []
    for area in getattr(surfaces, "areas", None) or ():
        if area.level != 0 or not is_stair(area.functie):
            continue
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in area.rings]
        rings = [r for r in rings if len(r) >= 4]
        if rings:
            polygon = _polygonal(shapely.make_valid(shapely.Polygon(rings[0], rings[1:])))
            if not polygon.is_empty:
                out.append(polygon)
    return out


def wall_footprints(surfaces):
    """The cellar walls' footprints, as the werf walls stand on them."""
    import numpy as np
    import shapely

    from ..werf import wall_band

    bands = [wall_band(w) for w in getattr(surfaces, "walls", None) or ()]
    bands = [b for b in bands if not b.is_empty]
    return shapely.union_all(np.array(bands, dtype=object)) if bands else None


def walls_and_fences(run) -> None:
    """The walls, fences and hedges stage. Sets `barriers`, and makes the
    furniture atlas they share when the furniture stage made none
    (`furniture_texture`)."""
    config, work_dir, terrain, surfaces = run.config, run.work_dir, run.survey.terrain, run.ground.surfaces
    harbour, buildings, osm = run.ground.harbour, run.objects.buildings, run.survey.osm
    deck_at, surface_at = run.works.deck_at, run.survey.surface_at
    # A parapet on a bridge stands on its deck, not on the ground (or
    # canal bed) under it: `deck_at`, read above.
    barriers = build_barriers(
        run.layout.bgt,
        work_dir,
        barriers_cfg=config.barriers,
        terrain=terrain,
        # Sweeping every thin run a second time, and carrying the
        # result in barriers.npz, is pure waste on a run that is not
        # going to export it.
        collision=bool(config.export.get("collision", False)),
        # The harbour builds quay walls as the face of the quay.
        skip_styles=("quay_wall",) if len(harbour) else (),
        deck_at=deck_at,
        decks=run.works.deck_plan.outline() if run.works.deck_plan is not None else None,
        # A canopy's roof, where the survey can see it and no
        # building's roof is.
        surface_at=surface_at,
        buildings=buildings,
        # Flights of steps, cut into treads the way the bare earth
        # climbs: the BGT's, and OpenStreetMap's it lacks.
        stair_outlines=stair_outlines(surfaces),
        osm=osm if config.furniture.get("osm") else None,
        blocked=wall_footprints(surfaces) if config.layered.get("werven", True) else None,
        held=run.ground.held,
        laid_at=run.ground.laid_at,
        survey_at=(
            raster_sampler(work_dir / "ahn_dtm.tif")
            if (work_dir / "ahn_dtm.tif").is_file() else None
        ),
        # A wall's top is read clear of the crowns, and its kind told by
        # the water and the sunken roads beside it.
        trees=run.objects.trees,
        surfaces=surfaces,
    )
    # Shares the furniture atlas: the same eight flat patches cover a
    # brick wall and a wooden bench, and one texture is one material.
    if len(barriers):
        if run.objects.furniture_texture is None:
            run.objects.furniture_texture = generate_furniture_texture(work_dir)
        # Its own texture, with real holes in it: a fence drawn on the
        # opaque atlas is a hoarding.
        run.works.fence_texture = generate_fence_texture(work_dir)
    run.works.barriers = barriers


def bridges_and_tunnels(run) -> None:
    """The bridges and tunnels stage. Sets `structures`."""
    config, work_dir, out_dir, terrain = run.config, run.work_dir, run.out_dir, run.survey.terrain
    surfaces, buildings, ground_layers = run.ground.surfaces, run.objects.buildings, run.ground.ground_layers
    early_tunnels, deck_plan, mouths_cut = run.works.early_tunnels, run.works.deck_plan, run.ground.mouths_cut
    # A bridge deck is a hard surface the surface model sees, so its
    # height is measured rather than guessed. Fetched here only if the
    # trees stage has not already brought it in.
    dsm_path = ensure_dsm(
        terrain.bbox,
        work_dir,
        wcs_url=str(config.terrain["wcs_url"]),
        resolution_m=float(config.terrain["resolution_m"]),
        timeout=float(config.terrain["timeout_s"]),
        max_retries=int(config.terrain["max_retries"]),
    )
    waterworks = (
        fetch_waterworks(config.bbox, cache_dir=work_dir / "_bgt")
        if bool(config.structures.get("water_boards", True)) else None
    )
    structures = build_structures(
        config.bbox,
        work_dir,
        bgt=run.layout.bgt,
        structures_cfg=config.structures,
        terrain=terrain,
        waterworks=waterworks,
        dsm_sampler=raster_sampler(dsm_path),
        # The ground cuts canal beds below the water; a pier
        # stands on the bed, not on the surveyed ground above it.
        ground_at=ground_layers.surface_at,
        # Railings along the sides of decks over water.
        water=surfaces.water,
        # Planned before the layered ground, which was cut round
        # their mouths; None plans them here.
        tunnels=early_tunnels,
        # The decks as planned for what stands on them; None plans
        # them here, with the roofs over them.
        decks=deck_plan,
        buildings=buildings,
    )
    if len(structures.tris):
        import numpy as np

        from ..decks import deck_paving
        from ..structures import KIND_DECK

        # The decks' tops in the paving of the streets they carry.
        structures.tri_paving = np.full(len(structures.tris), -1, dtype=np.int64)
        on_deck = np.flatnonzero(structures.tri_kind == KIND_DECK)
        structures.tri_paving[on_deck] = deck_paving(
            structures.tris[on_deck], surfaces.areas, ground_layers,
        )
        structures.counts["deck_paved_triangles"] = int((structures.tri_paving >= 0).sum())
        save_structures(structures, work_dir / "structures.npz")
        table_set(run, "M_structure")
        if structures.counts.get("bridge_bodies"):
            table_set(run, "M_bridge_brick")
    if structures.bridges or structures.locks or structures.weirs:
        write_bridge_list(structures, config.geo, out_dir)

    structures.counts.update(run.works.approaches)
    if mouths_cut is not None:
        # The ground was built with a hole behind each mouth.
        structures.counts.update(mouths_cut)
    elif len(structures.tunnels):
        # Tunnels, but no mouth of one in the area: nothing was cut.
        structures.counts["mouths_opened"] = 0
    run.works.structures = structures


def table_set(run, name: str) -> Path:
    """The photographed set of row `name` of the material table: colour,
    normal and mask maps at `export.pbr_texture_px` (`polyhaven.texture_set`),
    the colour scaled to the row's `hue` where it has one. Written once a run,
    under its photograph's name, so rows sharing one share its files (and
    their hue), and listed for scene.json in `run.table_sets`, by which the
    Blender stage makes the row's material. Returns the colour map."""
    from .. import polyhaven
    from ..materials import material

    sets = run.table_sets
    if name not in sets:
        row = material(name)
        stem = "set_" + polyhaven.stem(row.texture)
        shared = next((e for e in sets.values() if e["colour"] == stem + ".png"), None)
        if shared is None:
            export = run.config.export
            shared, missed = polyhaven.texture_set(
                row, run.work_dir, stem,
                size_px=int(export.get("pbr_texture_px", 1024)),
                photo=bool(export.get("pbr_photo_textures", True)),
            )
            if missed:
                LOG.warning("%s: no photograph (%s); drawn in its flat colour", name, missed)
            elif row.hue is not None:
                _scale_to_hue(run.work_dir / shared["colour"], row.hue)
        sets[name] = shared
    return run.work_dir / sets[name]["colour"]


def _scale_to_hue(path: Path, hue) -> None:
    """A colour map scaled so its mean is `hue` (linear RGB, as rows hold it),
    every brick and joint where it was (`polyhaven.tint`)."""
    import numpy as np
    from PIL import Image

    from ..materials import srgb8
    from ..polyhaven import tint

    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float64)
    Image.fromarray(tint(pixels, srgb8(hue), 1.0).astype(np.uint8)).save(path)


def concrete_texture(run) -> Path:
    """The concrete the bridges and tunnels are cast in, which the passages
    cut under buildings are lined in too: the colour map of `M_structure`,
    the bridges stage's, or made here for a run without any. The Blender
    stage's `concrete_material` makes the material of it."""
    return table_set(run, "M_structure")


def rail_beds(run):
    """The tracks' beds, ahead of the tunnels and the ground (`track_profile`):
    one smooth profile along every run of track at or above ground, read off
    the survey, and the railway's own ground laid to it.

    Run by the ground stage, before the tunnels under the tracks are planned
    and the ground is built. Sets `rails`, read off the plan and not yet drawn (the
    railways stage draws them), and `track_profiles`. Returns the terrain
    grid's nodes it laid, or None.
    """
    import shapely

    config, work_dir, terrain, surfaces = run.config, run.work_dir, run.survey.terrain, run.ground.surfaces
    try:
        rails = build_rails(run.layout.bgt)
        outlines, _ = platform_outlines(run.layout.bgt)
    except Exception as exc:  # noqa: BLE001 - the railways stage reads them again
        LOG.warning("the railway could not be read for its beds (%s); the ground "
                    "is built as surveyed", exc)
        return None
    run.works.rails = rails
    if not rails.lines:
        return None
    dtm = work_dir / "ahn_dtm.tif"
    dsm = run.survey.level_dsm or ensure_dsm(
        terrain.bbox,
        work_dir,
        wcs_url=str(config.terrain["wcs_url"]),
        resolution_m=float(config.terrain["resolution_m"]),
        timeout=float(config.terrain["timeout_s"]),
        max_retries=int(config.terrain["max_retries"]),
    )
    # Planned again by the railways stage, with the decks.
    run.layout.plan_tracks = functools.partial(
        plan_profiles,
        rails.lines,
        dtm=raster_sampler(dtm) if dtm.is_file() else None,
        dsm=raster_sampler(dsm),
        fallback=terrain.sample,
        platforms=outlines,
    )
    profiles = run.layout.track_profiles = run.layout.plan_tracks()
    rail = rail_areas(surfaces.areas)
    if dtm.is_file():
        _take_margins(run, rail, dtm=raster_sampler(dtm), dsm=raster_sampler(dsm))
        if profiles.margins is not None:
            rail = [*rail, *shapely.get_parts(profiles.margins)]
    # The railway's own areas, and under every bed a grid square beyond
    # it, whatever the BGT calls the ground there: the track owns it.
    # A whole square: the bed's edge is read from all four corners of the one
    # it crosses, and one left on the bank beside it held the edge up.
    square = math.hypot(terrain.xs[1] - terrain.xs[0], terrain.ys[1] - terrain.ys[0])
    laid_stats, laid = lay_rail_beds(
        terrain, profiles, [*rail, profiles.footprint().buffer(max(square, 1.0))])
    profiles.counts.update({f"ground_{key}": value for key, value in laid_stats.items()})
    LOG.info(
        "ground on the tracks' beds: %d grid nodes laid, %d raised (at most %.2f m), "
        "%d lowered (at most %.2f m)",
        laid_stats["nodes_laid"], laid_stats["nodes_raised"], laid_stats["largest_raise_m"],
        laid_stats["nodes_lowered"], laid_stats["largest_drop_m"],
    )
    return laid


def _take_margins(run, rail, *, dtm, dsm) -> None:
    """The ground beside the yard that is the yard's (`yard_margins`): its
    areas are the railway's from here on, not a street's, and with the
    buildings among it they are the profiles' ``margins``."""
    import shapely

    surfaces, profiles = run.ground.surfaces, run.layout.track_profiles
    open_ground = [i for i, a in enumerate(surfaces.areas) if a.level == 0 and not a.functie and a.layer != GRASS]
    houses = [p.shape for p in run.layout.bgt.parts if p.collection == "pand" and p.level == 0]
    shapes = [area_shape(surfaces.areas[i]) for i in open_ground] + houses
    mine = yard_margins(rail, shapes, profiles, dtm=dtm, dsm=dsm)
    if not mine:
        return
    for k in mine:
        if k < len(open_ground):
            i = open_ground[k]
            surfaces.areas[i] = replace(surfaces.areas[i], functie=RAIL_AREA_FUNCTIONS[0])
    profiles.margins = shapely.union_all(np.array([shapes[k] for k in mine], dtype=object))
    profiles.counts["margins"] = len(mine)
    profiles.counts["margins_m2"] = round(float(profiles.margins.area), 1)
    LOG.info("the yard goes on over %d areas and buildings beside it, %.0f m2", len(mine), profiles.margins.area)


def railways(run) -> None:
    """The railways stage: the tracks drawn on their beds (`rail_beds`), the
    decks as built and the tunnels' floors. Sets `rails`, and for the
    platforms stage the stations planned along them."""
    config, work_dir, terrain, structures = run.config, run.work_dir, run.survey.terrain, run.works.structures
    want_platforms, osm, deck_at = run.want.platforms, run.survey.osm, run.works.deck_at
    station = StationPlan()
    # Track below ground runs on its tunnel's floor.
    tunnel_floor = structures.tunnels.floor_at if len(structures.tunnels) else None
    rails = run.works.rails if run.layout.track_profiles is not None else build_rails(run.layout.bgt)
    if want_platforms and rails.lines:
        survey_dtm = work_dir / "ahn_dtm.tif"
        # OpenStreetMap numbers the platforms and says where trains
        # stop: the street details' download where there was one.
        station_osm = osm
        if station_osm is None and config.rails.get("osm", True):
            from ..osm import fetch_osm

            try:
                station_osm = fetch_osm(
                    config.bbox, cache_dir=work_dir / "_osm",
                    api_url=str(config.furniture["osm_url"]),
                )
            except Exception as exc:  # noqa: BLE001 - a soft source
                LOG.warning(
                    "OpenStreetMap could not be read (%s); the platforms are "
                    "numbered in turn and no stops are known", exc,
                )
        station = plan_stations(
            run.layout.bgt,
            rails,
            raster_sampler(survey_dtm) if survey_dtm.is_file() else None,
            osm=station_osm if config.rails.get("osm", True) else None,
        )
    # Track on a viaduct is planned with the deck as it is built, and the run
    # it is part of carries on from it.
    on_deck = (lambda x, y: deck_at(x, y, reach=0.0)) if deck_at is not None else None
    if on_deck is not None and run.layout.track_profiles is not None:
        counts, margins = run.layout.track_profiles.counts, run.layout.track_profiles.margins
        run.layout.track_profiles = run.layout.plan_tracks(deck_at=on_deck)
        run.layout.track_profiles.margins = margins
        run.layout.track_profiles.counts = {**counts, **run.layout.track_profiles.counts}
    rails = draw_rails(
        rails, rails_cfg=config.rails, terrain=terrain, profiles=run.layout.track_profiles,
        tunnel_floor=tunnel_floor,
    )
    if len(rails.ballast_tris) or len(rails.rail_tris):
        save_rails(rails, work_dir / "rails.npz")
        run.works.rail_texture = generate_rail_texture(work_dir)
    run.works.rails, run.works.station = rails, station


def station_platforms(run) -> None:
    """The station platforms stage. Sets `platforms`; sets the furniture
    on them on their top, and saves the ground again."""
    config, out_dir, work_dir, terrain = run.config, run.out_dir, run.work_dir, run.survey.terrain
    station, rails = run.works.station, run.works.rails
    structures, furniture, ground_layers = run.works.structures, run.objects.furniture, run.ground.ground_layers
    # Built up to the rail beside them, not read off the survey: a
    # platform built after the AHN was flown is not in it. After the
    # rails, whose rail tops they stand on; and the ground gives way
    # where the survey's old bump would show, so it is saved again.
    platforms = build_platforms(
        station,
        rails,
        terrain,
        above_rail_m=float(config.rails.get("platform_above_rail_m", 0.76)),
        tram_above_rail_m=float(config.rails.get("tram_platform_above_rail_m", 0.30)),
        # The ground under the ballast stops at a tunnel's ceiling.
        tunnels=structures.tunnels if len(structures.tunnels) else None,
    )
    if len(platforms):
        save_platforms(platforms, work_dir / "platforms.npz")
        # Where a train runs through the station and stops, for an
        # engine to run one.
        write_station_list(station_layout(platforms, station, rails), config.geo, out_dir)
        if len(furniture):
            # Benches, bins and lamps were placed on the survey before
            # the platform was built: on its top now.
            lifted, moved = platforms.lift(furniture.xy, furniture.ground_z_nap)
            platforms.counts["furniture_set_on_the_top"] = moved
            if moved:
                furniture.ground_z_nap = lifted
                save_furniture(furniture, work_dir / "furniture.npz")
        ground_layers.save(work_dir)
    run.works.platforms = platforms


__all__ = [
    "bridges_and_tunnels",
    "concrete_texture",
    "decks",
    "rail_beds",
    "railways",
    "station_platforms",
    "table_set",
    "tree_free_railway",
    "walls_and_fences",
]
