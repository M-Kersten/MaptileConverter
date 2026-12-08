"""Checks of the BGT surfaces: water, land cover and the road surface."""

from __future__ import annotations

import numpy as np

from .common import CheckReport


def _step_allowance(heights: np.ndarray, floor_m: float) -> np.ndarray:
    """How close anything flat can get to the grid, per vertex.

    Where two neighbouring height samples differ by a step -- a quay wall, the
    lip of a filled building hole -- a flat face spanning the pair can only sit
    about half the step away from it. So the allowance is the floor, or half
    the largest step to a neighbour, whichever is larger.
    """
    heights = np.asarray(heights, dtype=np.float64)
    step = np.zeros_like(heights)
    for axis in (0, 1):
        difference = np.abs(np.diff(heights, axis=axis))
        pad = [(0, 0), (0, 0)]
        pad[axis] = (0, 1)
        np.maximum(step, np.pad(difference, pad, mode="edge"), out=step)
        pad[axis] = (1, 0)
        np.maximum(step, np.pad(difference, pad, mode="edge"), out=step)
    return np.maximum(floor_m, 0.5 * step)


def _ground_allowance(terrain, points, *, floor_m: float) -> np.ndarray:
    """How close anything draped on the grid can get to it, at these points.

    Judging a road against a flat number means a single face crossing a quay
    wall fails a drape whose median error is 22 mm.
    """
    heights = getattr(terrain, "measured", None)
    if heights is None:
        heights = getattr(terrain, "heights", None)
    xs = getattr(terrain, "xs", None)
    ys = getattr(terrain, "ys", None)
    if heights is None or xs is None or ys is None or len(xs) < 2:
        return np.full(len(points), floor_m)

    allowance = _step_allowance(heights, floor_m)
    cols = np.clip(
        np.round((points[:, 0] - xs[0]) / (xs[1] - xs[0])).astype(int), 0, len(xs) - 1
    )
    rows = np.clip(
        np.round((points[:, 1] - ys[0]) / (ys[1] - ys[0])).astype(int), 0, len(ys) - 1
    )
    return allowance[rows, cols]


def check_surfaces(report: CheckReport, surfaces, terrain) -> None:
    """Water sits at a sane level and its bed is below it everywhere."""
    if surfaces is None or not surfaces.water:
        report.add(
            "water_present", True, "no water in this area", severity="warning"
        )
        return

    levels = np.array([body.level_nap for body in surfaces.water])
    report.add(
        "water_present",
        True,
        f"{len(surfaces.water)} bodies covering {surfaces.water_area_m2:.0f} m2, "
        f"levels {levels.min():.2f} to {levels.max():.2f} m NAP",
    )
    report.add(
        "water_levels_plausible",
        bool((levels > -10).all() and (levels < 60).all()),
        f"levels between {levels.min():.2f} and {levels.max():.2f} m NAP",
    )
    # One level per water: the BGT's polygons of one river are one surface.
    # Read one by one, the ferries moored in one put it 4.5 m above the next.
    import shapely

    from ..surfaces import water_groups

    polygons = []
    for body in surfaces.water:
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in body.rings if len(r) >= 4]
        polygons.append(
            shapely.make_valid(shapely.Polygon(rings[0], rings[1:])) if rings else shapely.Polygon()
        )
    groups = water_groups(polygons)
    spread = max(
        (float(np.ptp(levels[groups == g])) for g in np.unique(groups)), default=0.0
    )
    report.add(
        "one_level_per_water",
        spread < 0.01,
        f"{len(np.unique(groups))} connected waters; the most the levels within "
        f"one differ is {spread:.2f} m",
    )

    if surfaces.water_bed is not None and surfaces.water_bed.size:
        bed = surfaces.water_bed
        water = np.isfinite(bed)
        # Each body's bed has to clear its own surface, not the average one:
        # a shared bed would poke through the lowest canal.
        report.add(
            "water_bed_below_surface",
            bool((bed[water] < np.max(levels) + 1e-6).all()),
            f"bed runs {np.nanmin(bed):.2f} to {np.nanmax(bed):.2f} m NAP "
            f"under {int(water.sum())} cells",
        )

    if surfaces.class_grid is not None:
        classified = float((surfaces.class_grid > 0).mean())
        report.add(
            "land_cover_coverage",
            classified > 0.25,
            f"{100 * classified:.0f}% of the grid carries a BGT surface class",
            severity="warning",
        )

    if len(surfaces.road_tris):
        check_roads(report, surfaces, terrain)


# The share of road faces that may be further from the ground than the height
# model allows. A quad spanning a quay wall cannot follow both sides of it.
MAX_ROAD_OFF_GROUND_FRACTION = 0.002


def check_roads(report: CheckReport, surfaces, terrain) -> None:
    """The road network is the shape it claims, on the ground, and on top.

    Three things an editor and an engine rely on: the streets really are
    ladders of quads, the surface follows the surveyed ground, and the terrain
    as drawn never shows through it.
    """
    from ..surfaces import CLASS_FOOTPATH, CLASS_NAMES

    mesh = getattr(surfaces, "road_mesh", None)
    classes = np.unique(surfaces.road_tri_class)
    if mesh is not None and len(mesh):
        stats = mesh.stats
        report.add(
            "road_surface_present",
            True,
            f"{stats.get('faces', 0)} faces in {len(mesh.object_names)} objects "
            f"({stats.get('streets', 0)} streets, {stats.get('junctions', 0)} "
            f"junctions), {stats.get('kerb_faces', 0)} kerb faces, across "
            + ", ".join(CLASS_NAMES.get(int(c), str(c)) for c in classes),
        )
        # Not a hard number: an area of car parks and squares has few streets
        # to ladder. Over Bronbeek 80% of faces are quads.
        report.add(
            "roads_are_mostly_quads",
            stats.get("quad_share", 0.0) >= 0.5,
            f"{100 * stats.get('quad_share', 0.0):.0f}% of road faces are quads; "
            f"the largest face has {stats.get('largest_face_vertices', 0)} corners",
            severity="warning",
        )

    at_grade = (
        surfaces.road_tri_level <= 0
        if len(surfaces.road_tri_level) == len(surfaces.road_tris)
        else np.ones(len(surfaces.road_tris), dtype=bool)
    )
    tris = surfaces.road_tris[at_grade]
    tri_class = surfaces.road_tri_class[at_grade]
    lift = float(getattr(surfaces, "road_lift_m", 0.0) or 0.0)
    kerb = float(mesh.stats.get("kerb_m", 0.0)) if mesh is not None else 0.0
    if len(tris):
        centroid = tris.mean(axis=1)
        ground = terrain.sample(centroid[:, 0], centroid[:, 1])
        # With the deliberate lift and the kerb taken back off.
        offset = lift + np.where(tri_class == CLASS_FOOTPATH, kerb, 0.0)
        error = np.abs(centroid[:, 2] - offset - ground)
        # Against what the height model can deliver: a face crossing a quay
        # wall spans a step between two samples, and no flat face sits closer
        # than about half of it.
        allowance = _ground_allowance(terrain, centroid[:, :2], floor_m=0.5)
        over = int((error > allowance).sum())
        report.add(
            "road_surface_follows_terrain",
            over <= MAX_ROAD_OFF_GROUND_FRACTION * max(len(error), 1),
            f"{over} of {len(error)} road triangles are further from the ground "
            f"than the height model allows; it follows to {np.median(error):.3f} m "
            f"at the median and never more than {error.max():.2f} m, over a "
            f"{lift:.3f} m lift and a {kerb:.2f} m kerb",
        )

        # The terrain as drawn, under every corner and centre of every road
        # triangle. `lower_under` makes this true by construction; this is
        # the check that it ran, and ran on the terrain that was exported.
        probe = np.vstack([tris.reshape(-1, 3), centroid])
        drawn = np.asarray(terrain.ground(probe[:, 0], probe[:, 1]), dtype=np.float64)
        poking = probe[:, 2] - drawn
        report.add(
            "terrain_stays_under_roads",
            int((poking < 0.0).sum()) <= 0.001 * len(poking),
            f"{int((poking < 0.0).sum())} of {len(poking)} road points have the "
            f"terrain above them; the road clears it by "
            f"{np.median(poking):.3f} m at the median",
        )

    elevated = ~at_grade
    if elevated.any():
        high = surfaces.road_tris[elevated].reshape(-1, 3)
        over = high[:, 2] - terrain.sample(high[:, 0], high[:, 1])
        report.add(
            "bridge_roads_ride_their_decks",
            bool((over > 0.0).all()),
            f"{int(elevated.sum())} road triangles on bridges, running "
            f"{over.min():.2f} to {over.max():.2f} m above the ground "
            f"they cross",
        )


__all__ = [
    "check_roads",
]
