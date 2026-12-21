"""Checks on the walls and fences."""

from __future__ import annotations

import numpy as np

from ..walls import WALL_CLASSES
from .report import CheckReport

# A wall's drawn top this near the survey's matches it, and this share of
# the walls measured should match.
WALL_TOP_TOLERANCE_M = 0.3
WALL_TOP_SHARE = 0.9
# A wall the survey could not see is drawn no taller than this.
UNMEASURED_WALL_MAX_M = 1.2
# The walls whose foot goes down past the ground beside them, as it should:
# a retaining wall's to the ramp floor, a pond rim's into the water.
REACHING_DOWN = tuple(
    name for name, row in WALL_CLASSES.items()
    if row.foot_on in ("lower side", "water") or row.top_over == "water"
)
# And those that hold a fall back, as tall as the fall is.
HOLDING_BACK = tuple(name for name, row in WALL_CLASSES.items() if row.foot_on == "lower side")


def check_barriers(report: CheckReport, barriers, sampler=None, deck_at=None, mouths=None) -> None:
    """Walls and fences are closed, on the ground, and a believable height.

    `deck_at(x, y)` is the top of a bridge deck, NaN off one: a parapet stands
    on the deck, so each vertex is measured from whichever of the deck and the
    ground it is nearer, not from the canal bed four metres down.

    The BGT surveys no height for these. A fence's comes from a table of
    assumptions -- exactly the sort of number that gets edited to 30 in a
    config file and noticed three models later. A wall's on the ground is
    read off the AHN (`walls`): its top should be where the survey sees it,
    and one the survey could not see should be low.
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
            from ..barriers import deck_beside

            # As they were stood (`barriers.deck_beside`): at the deck's
            # height a step past its edge as well.
            deck = deck_beside(deck_at)(vertices[:, 0], vertices[:, 1])
            on_deck = vertices[:, 2] - deck
            # On the deck only from its surface up (less the embed allowed
            # below): a wall the BGT puts under a bridge stands in the water
            # beneath the deck, on the bed, and is measured from there.
            nearer = np.isfinite(on_deck) & (on_deck >= -0.30) & (np.abs(on_deck) < np.abs(above))
            above = np.where(nearer, on_deck, above)
        names = [str(n) for n in getattr(barriers, "kind_names", [])]
        kinds = getattr(barriers, "kind", None)

        def all_but(left_out) -> np.ndarray:
            """The vertices of every kind but those named."""
            skip = [i for i, n in enumerate(names) if n in left_out]
            out = np.ones(len(vertices), dtype=bool)
            if skip and kinds is not None and len(kinds) == len(triangles):
                out[:] = False
                out[triangles[~np.isin(kinds, skip)].ravel()] = True
            return out

        # An awning or a canopy is meant to be up in the air; everything else
        # is meant to be standing on the pavement, and 8 m of garden wall is a
        # mistake. The awnings used to be measured too, and one 8 m up over a
        # station forecourt sat exactly on the limit. A retaining wall stands
        # as tall as the fall it holds back: 9 m beside the Maasdeltatunnel's
        # north cutting, and 10 m where the wing walls of the viaduct at
        # Hazeldonk hold its ramp over the A16.
        standing = all_but(("awning", "canopy", *HOLDING_BACK))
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
        # has sunk out of sight; but a retaining wall reaches down to the
        # ramp floor beside it, and a rim into the water.
        sitting = all_but(REACHING_DOWN)
        deepest = float(-above[sitting].min()) if sitting.any() else 0.0
        where_deep = vertices[np.flatnonzero(sitting)[np.argmin(above[sitting])]] if sitting.any() else None
        report.add(
            "barriers_sit_on_the_ground",
            deepest <= 0.30,
            f"the lowest point is {deepest:.2f} m below the ground"
            + (f", at RD {where_deep[0]:.1f}, {where_deep[1]:.1f}, "
               f"{where_deep[2]:.2f} m NAP" if deepest > 0.30 else "")
            + (f" ({unread} points over a tunnel mouth not measured)" if unread else ""),
        )

    walls = getattr(barriers, "walls", None) or []
    if walls:
        _check_walls(report, walls)


def _check_walls(report: CheckReport, walls) -> None:
    """The walls on the ground stand as tall as the survey sees them, and
    none it could not see is drawn tall."""
    measured = [
        w for w in walls
        if w.source == "survey" and np.isfinite(w.survey_top_nap) and np.isfinite(w.model_top_nap)
    ]
    if measured:
        off = np.array([abs(w.model_top_nap - w.survey_top_nap) for w in measured])
        share = float((off <= WALL_TOP_TOLERANCE_M).mean())
        worst = measured[int(np.argmax(off))]
        report.add(
            "walls_stand_as_tall_as_the_survey_sees_them",
            share >= WALL_TOP_SHARE,
            f"{share:.0%} of {len(measured)} measured walls have their top within "
            f"{WALL_TOP_TOLERANCE_M} m of the survey's; the furthest is {off.max():.2f} m "
            f"off, at RD {worst.x:.1f}, {worst.y:.1f}",
            severity="warning",
        )
    unmeasured = [w for w in walls if w.source == "default"]
    tall = [w for w in unmeasured if w.height_m > UNMEASURED_WALL_MAX_M]
    report.add(
        "unmeasured_walls_are_low",
        not tall,
        f"{len(unmeasured)} walls the survey could not see, "
        + (
            f"{len(tall)} drawn over {UNMEASURED_WALL_MAX_M} m, the first at RD "
            f"{tall[0].x:.1f}, {tall[0].y:.1f}" if tall
            else f"none drawn over {UNMEASURED_WALL_MAX_M} m"
        ),
    )


# How the pipeline runs these: (rank in validation.json, call with the run).
def _barriers(report: CheckReport, run) -> None:
    # Against what they were placed on: the model's own surface, which
    # is the road where there is one and the terrain as drawn elsewhere.
    check_barriers(
        report, run.works.barriers if run.want.barriers else None, run.survey.terrain.surface,
        deck_at=run.works.deck_at,
        # The ground at a tunnel mouth was reshaped after the barriers
        # were stood on it; what stands there says nothing about them.
        mouths=getattr(getattr(run.survey.terrain, "mesh", None), "mouths", None),
    )


CHECKS = ((160, _barriers),)
