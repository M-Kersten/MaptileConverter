"""Checks of the harbour: quay faces and the decks of jetties and pontoons."""

from __future__ import annotations

import numpy as np

from .common import CheckReport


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


__all__ = [
    "check_harbour",
]
