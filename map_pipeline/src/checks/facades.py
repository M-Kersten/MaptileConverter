"""Checks on the openings of the walls (`src/facades/`).

* No opening on a blind wall: every opening as built is looked out of, from
  the middle of its rim and just over its sill, square on; a wall within
  `facades.walls.BLIND_REACH_M`, or a face the exposure test calls closed
  (`photo_coverage.mark_exposed`), and the opening is on a wall against a
  neighbour.
* A door on every house with a street side: of the houses
  (`facades.walls.is_house`: laid out storey by storey, lived in, not a
  mast) with a wall at ground level that faces a street (a look out of it
  reaches an OpenStreetMap road within 30 m before any other wall) and can
  hold an opening, the share with a door built on such a wall.
"""

from __future__ import annotations

import numpy as np

from .report import CheckReport

# The share of houses with a street side that have to have a door on it.
DOOR_SHARE = 0.95


def blind_openings(walls, faces) -> list:
    """The openings as built (`reveals.Recess`) that sit on a wall against a
    neighbour."""
    from ..facades.walls import BLIND_REACH_M, _segments

    if not walls.openings or not faces:
        return []
    segments = _segments(faces)
    index = {tuple(face.key): i for i, face in enumerate(faces)}
    found = []
    for recess in walls.openings:
        i = index.get(tuple(recess.key))
        if i is None or not faces[i].exposed:
            found.append(recess)
            continue
        out = -recess.inward
        for up in (0.5 * recess.height, min(0.25, 0.5 * recess.height)):
            look = recess.origin + recess.along * (0.5 * recess.width) + np.array([0, 0, up])
            near = segments.near(look[0], look[1], BLIND_REACH_M + 1.0)
            if segments.blocked(look - out * 0.2, (look + out * BLIND_REACH_M)[None], near, np.array([i]))[0]:
                found.append(recess)
                break
    return found


def check_openings(report: CheckReport, run) -> None:
    """No opening on a blind wall; a door on (nearly) every house with a
    street side."""
    from ..stages.buildings import houses_with_street_side

    walls, plan, faces = getattr(run, "walls", None), getattr(run, "wall_plan", None), \
        getattr(run, "wall_faces", None)
    if walls is None or plan is None or faces is None:
        return
    blind = blind_openings(walls, faces)
    first = ""
    if blind:
        r = blind[0]
        first = f", first a {r.kind} of {run.buildings.buildings[r.building].identifier}"
    report.add(
        "openings_on_open_walls",
        not blind,
        f"{len(walls.openings)} openings, none on a wall against a neighbour" if not blind
        else f"{len(blind)} of {len(walls.openings)} openings on a wall against a neighbour{first}",
    )
    houses = houses_with_street_side(plan, walls, run.buildings, faces)
    share = houses["with_door"] / houses["houses"] if houses["houses"] else 1.0
    report.add(
        "doors_on_houses_with_a_street_side",
        share >= DOOR_SHARE,
        f"{houses['with_door']} of {houses['houses']} houses with a street side have a door on it "
        f"({100 * share:.1f} %, at least {100 * DOOR_SHARE:.0f} % wanted)"
        + (f"; without: {', '.join(houses['without'][:5])}" if houses["without"] else ""),
        severity="warning",
    )


# How the pipeline runs these: (rank in validation.json, call with the run).
CHECKS = (
    (55, check_openings),
)
