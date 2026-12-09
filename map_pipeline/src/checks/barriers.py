"""Checks on the walls and fences."""

from __future__ import annotations

import numpy as np

from .report import CheckReport


def check_barriers(report: CheckReport, barriers, sampler=None, deck_at=None, mouths=None) -> None:
    """Walls and fences are closed, on the ground, and a believable height.

    `deck_at(x, y)` is the top of a bridge deck, NaN off one: a parapet stands
    on the deck, so each vertex is measured from whichever of the deck and the
    ground it is nearer, not from the canal bed four metres down.

    Height is the one thing the BGT does not survey for these, so it comes
    from a table of assumptions -- which is exactly the sort of number that
    gets edited to 30 in a config file and noticed three models later.
    """
    if barriers is None or not len(barriers):
        report.add("barriers_present", True, "no walls or fences", severity="warning")
        return

    report.add(
        "barriers_present",
        True,
        ", ".join(f"{v} {k}" for k, v in sorted(barriers.counts.items())),
    )

    vertices, triangles = barriers.vertices, barriers.triangles
    edges = np.sort(
        np.concatenate(
            [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
        ),
        axis=1,
    )
    _, counts = np.unique(edges, axis=0, return_counts=True)
    bad_edges = int((counts > 2).sum())
    report.add(
        "barriers_are_manifold",
        bad_edges == 0,
        f"{bad_edges} edges shared by more than two faces",
    )

    corner = vertices[triangles]
    area = np.linalg.norm(
        np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1
    ) / 2
    degenerate = int((area < 1e-9).sum())
    report.add(
        "barriers_have_no_degenerate_faces",
        degenerate == 0,
        f"{degenerate} of {len(triangles)} faces have no area",
    )

    if sampler is not None:
        ground = np.asarray(sampler(vertices[:, 0], vertices[:, 1]), dtype=np.float64)
        above = vertices[:, 2] - ground
        # At a tunnel mouth the ground was cut away behind it and the road
        # in front seated on the floor (`tunnels.seat_mouths`). Those points
        # say nothing.
        unread = ~np.isfinite(above)
        if mouths:
            import shapely

            from ..tunnels import MOUTH_REACH_M

            unread |= shapely.dwithin(
                shapely.union_all(np.array(list(mouths), dtype=object)),
                shapely.points(vertices[:, 0], vertices[:, 1]), MOUTH_REACH_M,
            )
        above = np.where(unread, 0.0, above)
        unread = int(unread.sum())
        if deck_at is not None:
            deck = np.asarray(deck_at(vertices[:, 0], vertices[:, 1]), dtype=np.float64)
            on_deck = vertices[:, 2] - deck
            # On the deck only from its surface up (less the embed allowed
            # below): a wall the BGT puts under a bridge stands in the water
            # beneath the deck, on the bed, and is measured from there.
            nearer = np.isfinite(on_deck) & (on_deck >= -0.30) & (np.abs(on_deck) < np.abs(above))
            above = np.where(nearer, on_deck, above)
        # An awning or a canopy is meant to be up in the air; everything else
        # is meant to be standing on the pavement, and 8 m of garden wall is a
        # mistake. The awnings used to be measured too, and one 8 m up over a
        # station forecourt sat exactly on the limit.
        names = [str(n) for n in getattr(barriers, "kind_names", [])]
        overhead = [i for i, n in enumerate(names) if n in ("awning", "canopy")]
        standing = np.ones(len(vertices), dtype=bool)
        kinds = getattr(barriers, "kind", None)
        if overhead and kinds is not None and len(kinds) == len(triangles):
            standing[:] = False
            standing[triangles[~np.isin(kinds, overhead)].ravel()] = True
        tallest = float(above[standing].max()) if standing.any() else 0.0
        where_tall = vertices[np.flatnonzero(standing)[np.argmax(above[standing])]] if standing.any() else None
        report.add(
            "barriers_are_a_believable_height",
            tallest <= 8.0,
            f"the highest point of anything standing on the ground is "
            f"{tallest:.1f} m above it"
            + (f", at RD {where_tall[0]:.1f}, {where_tall[1]:.1f}" if tallest > 8.0 else ""),
        )
        # Nothing should hang below its own embed depth, or a fence up a bank
        # has sunk out of sight.
        deepest = float(-above.min())
        where_deep = vertices[int(np.argmin(above))]
        report.add(
            "barriers_sit_on_the_ground",
            deepest <= 0.30,
            f"the lowest point is {deepest:.2f} m below the ground"
            + (f", at RD {where_deep[0]:.1f}, {where_deep[1]:.1f}, "
               f"{where_deep[2]:.2f} m NAP" if deepest > 0.30 else "")
            + (f" ({unread} points over a tunnel mouth not measured)" if unread else ""),
        )


# How the pipeline runs these: (rank in validation.json, call with the run).
def _barriers(report: CheckReport, run) -> None:
    # Against what they were placed on: the model's own surface, which
    # is the road where there is one and the terrain as drawn elsewhere.
    check_barriers(
        report, run.barriers if run.want.barriers else None, run.terrain.surface,
        deck_at=run.deck_at,
        # The ground at a tunnel mouth was reshaped after the barriers
        # were stood on it; what stands there says nothing about them.
        mouths=getattr(getattr(run.terrain, "mesh", None), "mouths", None),
    )


CHECKS = ((160, _barriers),)
