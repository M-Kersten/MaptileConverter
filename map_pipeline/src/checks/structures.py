"""Checks of the bridges and tunnels."""

from __future__ import annotations

from .common import CheckReport


def check_structures(report: CheckReport, structures, terrain) -> None:
    """Bridges are above what they cross; tunnels are below it."""
    from ..structures import (
        KIND_DECK, KIND_PIER, KIND_TUNNEL_ROAD, KIND_TUNNEL_WALL,
    )

    if structures is None or not len(structures):
        report.add(
            "structures_present", True, "no bridges or tunnels here",
            severity="warning",
        )
        return

    report.add(
        "structures_present",
        True,
        f"{structures.count_of(KIND_DECK)} decks, "
        f"{structures.count_of(KIND_PIER)} piers, "
        f"{structures.count_of(KIND_TUNNEL_ROAD)} tunnel parts",
    )

    measured = int(structures.counts.get("decks_measured_from_dsm", 0))
    guessed = int(structures.counts.get("decks_without_a_reading", 0))
    if measured or guessed:
        report.add(
            "deck_heights_measured",
            guessed == 0,
            f"{measured} decks took their height from the surface model, "
            f"{guessed} fell back to the ordinal level",
            severity="warning",
        )

    if not len(structures.tris):
        return

    decks = structures.tri_kind == KIND_DECK
    if decks.any():
        z = structures.tris[decks][:, :, 2]
        centre = structures.tris[decks].reshape(-1, 3)
        ground = terrain.sample(centre[:, 0], centre[:, 1])
        # The reason this exists: draping a deck on the terrain sank the
        # Erasmusbrug into the Maas.
        above = float((centre[:, 2] >= ground - 0.5).mean())
        report.add(
            "decks_above_the_ground_they_cross",
            above > 0.98,
            f"{100 * above:.1f}% of deck geometry sits at or above the terrain "
            f"under it, spanning {z.min():.2f} to {z.max():.2f} m NAP",
        )

    tunnels = (structures.tri_kind == KIND_TUNNEL_ROAD)
    if tunnels.any():
        corners = structures.tris[tunnels].reshape(-1, 3)
        ground = terrain.sample(corners[:, 0], corners[:, 1])
        below = ground - corners[:, 2]
        report.add(
            "tunnel_runs_below_the_ground",
            bool((below >= -0.5).all()),
            f"tunnel road runs {below.min():.2f} to {below.max():.2f} m below "
            f"the surface (a drawn profile, not a survey)",
        )
        # Portals have to reach daylight, or the tunnel is a sealed box.
        report.add(
            "tunnel_reaches_its_portals",
            float(below.min()) < 1.0,
            f"shallowest tunnel point is {below.min():.2f} m down, so the "
            f"ramps meet the surface",
        )

    walls = structures.tri_kind == KIND_TUNNEL_WALL
    if walls.any() and tunnels.any():
        report.add(
            "tunnel_walls_reach_the_road",
            bool(
                structures.tris[walls][:, :, 2].min()
                <= structures.tris[tunnels][:, :, 2].min() + 0.5
            ),
            "tunnel walls run down to the road they enclose",
        )
