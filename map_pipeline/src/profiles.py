"""The walls that hold the ground back: where it falls across one, it drops
there rather than down a slope (`holding_walls`)."""

from __future__ import annotations

import logging

import numpy as np

LOG = logging.getLogger(__name__)

# A wall holds the ground back where the survey either side of it differs by
# more than `FALL_M`, read `ACROSS_M` out from it, along `FALL_SHARE` of it
# and at least `FALL_LENGTH_M`: the walls down a ramp into a car park. A
# garden wall on level ground, and the stub of one beside a flight of steps,
# stay walls standing on the ground (`barriers`).
FALL_M = 0.5
FALL_SHARE = 0.3
FALL_LENGTH_M = 3.0
ACROSS_M = 0.6
# A wall the BGT draws as a line is this wide.
LINE_WALL_M = 0.3


def holding_walls(plan, survey_at, laid_at=None, yard=None) -> list:
    """The BGT's walls (``scheiding`` "muur", at ground level) that hold back a
    fall, as shapely polygons in RD: to the ground, retaining walls like the
    wharves' (`layered.build_layered_ground` ``walls``), with a top edge at
    the ground above and a foot at the ground below. Without them the floor of
    a ramp ran from the street's edge down to the middle of the ramp, and the
    street beside it sagged into it.

    And its quay walls ("kademuur") away from the water: the BGT draws the
    sides of the Maasdeltatunnel's south cutting so, and without them its
    banks were bare earth, sheer on one side and a saw-tooth on the other.
    At the water a quay wall is the harbour's (`harbour.QUAY_REACH_M`).

    `laid_at` gives the ground laid to the tracks (`laid_ground`) and the
    streets on their sheet, read where the survey saw nothing: the yard by
    Utrecht Centraal lies under roofs, and the wall that holds it 4 m over the
    path beside it was a saw-toothed bank; the one along the tram there, a
    metre lower under the station's hall, a slope up over the tram's rails.
    Not the rest of the ground there: filled in from both sides, it slopes
    across any wall that stands on it. And its noise barriers, where one
    stands on the edge of the ground beside the tracks (`yard`, shapely): it
    is on the wall that ends it."""
    import shapely

    if laid_at is not None:
        measured_at = survey_at

        def survey_at(x, y):
            seen = np.asarray(measured_at(x, y), dtype=np.float64)
            return np.where(np.isfinite(seen), seen, laid_at(x, y))

    from .harbour import QUAY_REACH_M

    wet = [p.shape for p in plan.parts if p.collection == "waterdeel"]
    wet = shapely.union_all(np.array(wet, dtype=object)) if wet else None
    out = []
    for part in plan.parts:
        if part.collection not in ("scheiding_vlak", "scheiding_lijn") or part.level != 0:
            continue
        kind = str(part.kind).lower()
        quay = kind == "kademuur"
        on_edge = (kind == "geluidsscherm" and yard is not None
                   and shapely.dwithin(part.shape, yard, LINE_WALL_M))
        if not (kind.startswith("muur") or quay or on_edge):
            continue
        if quay and wet is not None and shapely.dwithin(part.shape, wet, QUAY_REACH_M):
            continue
        wall = part.shape
        if wall.geom_type in ("LineString", "MultiLineString"):
            wall = wall.buffer(LINE_WALL_M / 2.0, cap_style="flat")
        wall = shapely.make_valid(wall)
        if wall.area < 0.05:
            continue
        if _falls(wall, survey_at):
            out.extend(p for p in getattr(wall, "geoms", [wall]) if p.geom_type == "Polygon")
    LOG.info("%d BGT walls hold back a fall and are retaining walls to the ground", len(out))
    return out


def laid_ground(terrain, laid):
    """The heights of the grid's nodes `laid` (a mask, or None) as a sampler
    like the survey's: the nearest node's, NaN where that one is not laid."""
    if laid is None:
        return None
    xs, ys = np.asarray(terrain.xs), np.asarray(terrain.ys)
    z = np.where(np.asarray(laid, dtype=bool), terrain.heights, np.nan)

    def at(x, y):
        col = np.rint((np.asarray(x, dtype=np.float64) - xs[0]) / (xs[1] - xs[0])).astype(np.int64)
        row = np.rint((np.asarray(y, dtype=np.float64) - ys[0]) / (ys[1] - ys[0])).astype(np.int64)
        inside = (col >= 0) & (col < len(xs)) & (row >= 0) & (row < len(ys))
        return np.where(inside, z[np.clip(row, 0, len(ys) - 1), np.clip(col, 0, len(xs) - 1)], np.nan)

    return at


def _falls(wall, survey_at) -> bool:
    """Whether the survey falls more than `FALL_M` across `wall` along
    `FALL_SHARE` of it: rays from a point just outside it, through its
    nearest point on the wall, read again just past the far side."""
    import shapely

    ring = wall.buffer(ACROSS_M).exterior
    a = shapely.get_coordinates(shapely.segmentize(ring, 0.5))[:-1]
    if len(a) < 4:
        return False
    near = shapely.get_coordinates(shapely.shortest_line(shapely.points(a), wall))[1::2]
    d = near - a
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    far_end = near + d * (wall.length / 2.0 + ACROSS_M)
    across = shapely.intersection(shapely.linestrings(np.stack([near - d * 0.01, far_end], 1)), wall)
    exits = []
    for k, piece in enumerate(across):
        first = getattr(piece, "geoms", [piece])[0] if not piece.is_empty else None
        c = shapely.get_coordinates(first) if first is not None else np.zeros((0, 2))
        exits.append(c[-1] + d[k] * ACROSS_M if len(c) else (np.nan, np.nan))
    b = np.asarray(exits, dtype=np.float64)
    ok = np.isfinite(b).all(axis=1)
    if ok.sum() < 4:
        return False
    za = np.asarray(survey_at(a[ok, 0], a[ok, 1]), dtype=np.float64)
    zb = np.asarray(survey_at(b[ok, 0], b[ok, 1]), dtype=np.float64)
    fall = np.abs(za - zb)
    read = np.isfinite(fall)
    falling = fall[read] > FALL_M
    # Rays every half metre round the wall: both its sides.
    return bool(read.sum() >= 4 and falling.mean() >= FALL_SHARE
                and falling.sum() * 0.5 >= 2.0 * FALL_LENGTH_M)


__all__ = ["holding_walls", "laid_ground"]
