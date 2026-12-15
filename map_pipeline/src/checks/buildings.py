"""Checks on the buildings, and the passages cut under them."""

from __future__ import annotations

import numpy as np

from .report import CheckReport

# A building this tall that people use and has no window is a mistake to see
# from across the city.
BARE_MIN_HEIGHT_M = 12.0


def check_buildings(report: CheckReport, buildings, *, max_height_m: float) -> None:
    """Buildings exist, and every height is positive and under the ceiling."""
    report.add(
        "buildings_present",
        len(buildings) > 0,
        f"{len(buildings)} buildings",
    )
    if not len(buildings):
        return

    heights = np.array([b.height_m for b in buildings.buildings])
    report.add(
        "building_heights_positive",
        bool((heights > 0).all()),
        f"lowest height {heights.min():.2f} m",
    )
    report.add(
        "building_heights_under_ceiling",
        bool((heights <= max_height_m).all()),
        f"tallest {heights.max():.2f} m (ceiling {max_height_m:.0f} m)",
    )
    missing_walls = sum(1 for b in buildings.buildings if not len(b.all_wall_tris))
    missing_roofs = sum(1 for b in buildings.buildings if not len(b.roof_tris))
    report.add(
        "buildings_have_walls_and_roofs",
        missing_walls == 0 and missing_roofs == 0,
        f"{missing_walls} without walls, {missing_roofs} without roofs",
        severity="warning",
    )
    report.add(
        "building_triangulation",
        buildings.triangulation_failures == 0,
        f"{buildings.triangulation_failures} surfaces failed to triangulate "
        f"({buildings.degenerate_surfaces} zero-area source slivers skipped "
        f"separately)",
        severity="warning",
    )


def check_buildings_on_terrain(
    report: CheckReport, buildings, terrain, *, tolerance_m: float = 0.75
) -> None:
    """No building floats above the ground it stands on.

    The wall base is compared against the lowest terrain sample under the
    footprint. A base above that would leave a visible gap, since the building's
    own GroundSurface is dropped.
    """
    floating = []
    for building in buildings.buildings:
        # After the ground-floor split the base of the building sits in the
        # ground-storey geometry, so both halves have to be considered.
        walls = building.all_wall_tris
        if not len(walls):
            continue
        points = walls.reshape(-1, 3)
        base_z = float(points[:, 2].min())
        xs = np.linspace(points[:, 0].min(), points[:, 0].max(), 3)
        ys = np.linspace(points[:, 1].min(), points[:, 1].max(), 3)
        grid_x, grid_y = np.meshgrid(xs, ys)
        terrain_min = float(np.min(terrain.sample(grid_x, grid_y)))
        if base_z > terrain_min + tolerance_m:
            floating.append((building.identifier, base_z - terrain_min))

    report.add(
        "buildings_meet_terrain",
        not floating,
        (
            f"all {len(buildings)} building bases reach the terrain"
            if not floating
            else f"{len(floating)} buildings float, worst by "
            f"{max(gap for _, gap in floating):.2f} m "
            f"({max(floating, key=lambda f: f[1])[0]})"
        ),
    )


def check_passages(report: CheckReport, buildings) -> None:
    """Where a road or water runs under a building, nothing of the building
    stands in it: no wall across it and no roof over it below the ceiling.

    The passages are cut by construction; this reads the cut geometry back,
    so a change that leaves a facade standing across a tunnel mouth fails here
    rather than in a render.
    """
    from ..passages import blocked

    stats = getattr(buildings, "passages", None)
    if stats is None:
        return
    by_id = {b.identifier: b for b in buildings.buildings}
    walls = roofs = shut = 0
    first = None
    for identifier, region, top, _ground in stats.cut:
        building = by_id.get(identifier)
        if building is None:
            continue
        standing, low = blocked(building, region, top)
        walls += standing
        roofs += low
        if standing or low:
            shut += 1
            spot = region.representative_point()
            first = first or f"{identifier} at RD {spot.x:.0f}, {spot.y:.0f}"
    report.add(
        "passages_under_buildings_open",
        shut == 0,
        (
            f"{stats.passages} passages under {stats.buildings} buildings, "
            f"{stats.area_m2:.0f} m2, none with a wall or roof in the way"
            + (
                f"; {stats.too_low} left shut, too low to pass under"
                if stats.too_low else ""
            )
            if shut == 0
            else f"{shut} of {stats.passages} passages still have {walls} wall "
            f"triangles and {roofs} roof points in them below the ceiling, "
            f"first {first}"
        ),
    )


def check_bare_buildings(report: CheckReport, run) -> None:
    """No tall building that should have windows stands without one.

    `BARE_MIN_HEIGHT_M` and taller, of a kind laid out with openings
    (`facades.walls.OPEN_KINDS`) or with people inside as the BAG has it
    (`kinds.PEOPLE_USES`), with a wall that can hold an opening
    (`facades.walls.plan_walls`), and not one opening built on it: a tower
    taken for a mast, a block of shops taken for a hall.
    """
    from ..facades.walls import OPEN_KINDS
    from ..kinds import PEOPLE_USES

    walls, plan = run.objects.walls, run.objects.wall_plan
    if walls is None or plan is None:
        return
    owners = run.objects.buildings.buildings
    opened = {r.building for r in walls.openings}
    bare = sorted(
        i for i in {key[0] for key in plan.chosen} - opened
        if owners[i].height_m >= BARE_MIN_HEIGHT_M
        and (owners[i].archetype in OPEN_KINDS or owners[i].function in PEOPLE_USES)
    )
    report.add(
        "tall_buildings_have_openings",
        not bare,
        f"{len(bare)} buildings of {BARE_MIN_HEIGHT_M:.0f} m and more that people use without "
        "a window or a door"
        + (f": {', '.join(owners[i].identifier for i in bare[:10])}" + (", ..." if len(bare) > 10 else "")
           if bare else ""),
        severity="warning",
    )


# How the pipeline runs these: (rank in validation.json, call with the run).
CHECKS = (
    (30, lambda report, run: check_buildings(
        report, run.objects.buildings, max_height_m=float(run.config.buildings["max_height_m"])
    )),
    (40, lambda report, run: check_buildings_on_terrain(report, run.objects.buildings, run.survey.terrain)),
    (50, lambda report, run: check_passages(report, run.objects.buildings)),
    (56, check_bare_buildings),
)
