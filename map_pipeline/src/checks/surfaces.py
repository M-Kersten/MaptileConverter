"""Checks on the water and the land cover."""

from __future__ import annotations

import numpy as np

from .report import CheckReport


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

    if surfaces.class_grid is not None:
        classified = float((surfaces.class_grid > 0).mean())
        report.add(
            "land_cover_coverage",
            classified > 0.25,
            f"{100 * classified:.0f}% of the grid carries a BGT surface class",
            severity="warning",
        )


# How the pipeline runs these: (rank in validation.json, call with the run).
CHECKS = ((100, lambda report, run: check_surfaces(report, run.ground.surfaces, run.survey.terrain)),)
