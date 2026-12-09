"""Checks on the trees."""

from __future__ import annotations

import numpy as np

from ..geo import BBox
from .report import CheckReport


def _closest_pair(points: np.ndarray, involving: np.ndarray, *, within: float) -> float:
    """The shortest distance between two points, one of them `involving`.

    Only pairs closer than `within` are looked at, through cells that size;
    with none, infinity.
    """
    n = len(points)
    if n < 2 or not involving.any():
        return np.inf
    cells = np.floor(points / within).astype(np.int64)
    cells -= cells.min(axis=0) - 1  # every cell and its neighbours positive
    width = int(cells[:, 1].max()) + 2
    keys = cells[:, 0] * width + cells[:, 1]
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    best = np.inf
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            wanted = keys + dx * width + dy
            low = np.searchsorted(ordered, wanted, side="left")
            count = np.searchsorted(ordered, wanted, side="right") - low
            first = np.repeat(np.arange(n), count)
            if not len(first):
                continue
            step = np.arange(len(first)) - np.repeat(np.cumsum(count) - count, count)
            second = order[np.repeat(low, count) + step]
            keep = (first < second) & (involving[first] | involving[second])
            if keep.any():
                gaps = np.hypot(*(points[first[keep]] - points[second[keep]]).T)
                best = min(best, float(gaps.min()))
    return best if best < within else np.inf


def check_trees(report: CheckReport, trees, bbox: BBox) -> None:
    """Trees are inside the area, plausibly tall, and not duplicated."""
    if trees is None or not len(trees):
        report.add("trees_present", True, "no trees requested or found", severity="warning")
        return

    xs = np.array([t.x for t in trees.trees])
    ys = np.array([t.y for t in trees.trees])
    heights = np.array([t.height_m for t in trees.trees])

    report.add(
        "trees_present",
        len(trees) > 0,
        f"{len(trees)} trees ({trees.superseded_dropped} superseded BGT "
        f"versions dropped)",
    )
    report.add(
        "trees_inside_bbox",
        bool(
            (xs >= bbox.xmin).all() and (xs <= bbox.xmax).all()
            and (ys >= bbox.ymin).all() and (ys <= bbox.ymax).all()
        ),
        "every tree is inside the bbox",
    )
    report.add(
        "tree_heights_plausible",
        bool((heights > 0).all() and (heights <= 45).all()),
        f"heights {heights.min():.1f} to {heights.max():.1f} m "
        f"(median {np.median(heights):.1f})",
    )

    detected = np.array([getattr(t, "detected", False) for t in trees.trees])
    if not detected.any():
        return

    report.add(
        "trees_found_as_well_as_surveyed",
        True,
        f"{int((~detected).sum())} from the BGT register, "
        f"{int(detected.sum())} found in the canopy model",
    )
    # No found tree on the spot of another. The detector places one seed per
    # crown, and a registered tree reserves its own crown before any seed is
    # taken, so a found tree within a metre of another means that reservation
    # is not working and the model has a tree drawn twice. Two registered
    # trees that close are the register's own: Hazeldonk has clumps planted
    # 0.7 m apart.
    points = np.column_stack([xs, ys])
    closest = _closest_pair(points, detected, within=3.0)
    report.add(
        "no_two_trees_share_a_spot",
        closest >= 1.0,
        f"the closest found tree is {closest:.2f} m from another tree"
        if np.isfinite(closest)
        else "no found tree is within 3 m of another tree",
    )
    # A detected tree taller than anything that grows here is a structure the
    # building footprints did not cover.
    tallest = float(heights[detected].max())
    report.add(
        "found_trees_are_tree_sized",
        tallest <= 32.0,
        f"the tallest found tree is {tallest:.1f} m",
    )

    # Stacked duplicates are what a naive read of the BGT version history gives.
    positions = np.column_stack([np.round(xs, 2), np.round(ys, 2)])
    unique = len(np.unique(positions, axis=0))
    report.add(
        "trees_not_duplicated",
        unique == len(trees),
        f"{unique} distinct positions for {len(trees)} trees",
    )


# How the pipeline runs these: (rank in validation.json, call with the run).
CHECKS = (
    (90, lambda report, run: check_trees(
        report, run.trees if run.want.trees else None, run.config.bbox
    )),
)
