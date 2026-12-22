"""Checks on the harbour: quay faces, decks, cranes and containers."""

from __future__ import annotations

import numpy as np

from .report import CheckReport


def check_harbour(report: CheckReport, harbour) -> None:
    """Quay faces reach under the water, and decks stand above it."""
    if harbour is None or not len(harbour):
        return
    counts = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in harbour.counts.items())
    report.add("harbour_built", True, counts)
    below = np.asarray(harbour.quay_bottom_below_water, dtype=np.float64)
    if len(below):
        report.add(
            "quay_faces_reach_under_water",
            bool((below >= 1.0).all()),
            f"{len(below)} quay stations, faces {below.min():.2f} to {below.max():.2f} m "
            f"below the water",
        )
    tops = np.asarray(harbour.deck_top, dtype=np.float64)
    if len(tops):
        clear = tops - np.asarray(harbour.deck_level, dtype=np.float64)
        report.add(
            "decks_above_water",
            bool((clear >= 0.1).all() and (clear <= 6.0).all()),
            f"{len(tops)} jetty and pontoon decks, {clear.min():.2f} to {clear.max():.2f} m "
            f"above the water",
        )
    cranes = np.asarray(getattr(harbour, "crane_height", ()), dtype=np.float64)
    if len(cranes):
        report.add(
            "cranes_as_high_as_cranes",
            bool((cranes >= 8.0).all() and (cranes <= 160.0).all()),
            f"{len(cranes)} cranes, {cranes.min():.0f} to {cranes.max():.0f} m above the quay",
        )
    tiers = np.asarray(getattr(harbour, "stack_tiers", ()), dtype=np.int64)
    if len(tiers):
        report.add(
            "containers_stacked_no_higher_than_six",
            bool((tiers >= 1).all() and (tiers <= 6).all()),
            f"{int(tiers.sum())} containers in {len(tiers)} stacks, "
            f"{tiers.mean():.1f} high on average and {int(tiers.max())} at most",
        )


# How the pipeline runs these: (rank in validation.json, call with the run).
CHECKS = ((110, lambda report, run: check_harbour(report, run.ground.harbour)),)
