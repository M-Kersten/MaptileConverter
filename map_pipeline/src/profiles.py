"""The heights the travelled ground is built at: smooth, from what was measured.

The ground's vertices read the terrain grid (`layered_mesh`), and that grid
is the survey with its holes filled from all round: 41 % of Utrecht centre's
nodes are filled in, not measured. Along a road that gave bumps where a
parked van hid the ground, and at a quay the road's edge was pulled down
towards the water the fill reached across.

Each BGT road, cycle path and walkway part (`GroundArea`, level 0) gets one
smooth surface instead: at every vertex a plane fitted, by distance, to the
survey's own measurements inside that part and away from its edge, the
outliers (a kerb, a car the filter kept) left out in a second pass. A
measurement counts only where the grid agrees with it: under a deck or a
raised square the grid is the ground the model chose to lay there
(`structures`), not the deck the survey saw, and there the grid stays. A vertex
on the border of two parts takes the mean of the two. Where a part has too
few points round a vertex the grid's height stays: points lent by the parts
that touch it brought the wharf 4 m below up into a footpath at a bridge's
corner.

The planes are fitted to that part's points only: a street is not pulled
into the ramp beside it, nor towards the water past its quay.
"""

from __future__ import annotations

import logging

import numpy as np

LOG = logging.getLogger(__name__)

# How far round a vertex the survey counts, and how fast its say falls off.
REACH_M = 6.0
# The survey's points, one per cell of its half-metre grid, kept this far in
# from the part's edge: a cell on the edge reads the kerb or the quay.
SAMPLE_M = 0.5
INSET_M = 0.3
# A point further than this off the first plane is something on the road.
OUTLIER_M = 0.2
# The first plane is of what lies this near the vertex: where a part holds
# two levels (a strip along a ramp's wall, on its top and at its foot), the
# points nearest say which the vertex is on.
SEED_M = 1.5
# Fewer measured points than this round a vertex: the grid's height stays.
LEAST_POINTS = 6
# The survey this far round a vertex, and at it, says whether a fit stands.
AROUND_M = 1.0
# A measurement further than this from the grid is not the ground the
# model lays there (a deck, the roof of a hall), or the grid is filled.
AGREE_M = 0.35
# How much a narrow path's cross-fall is held to level where its points
# hardly span it (a share of the weight; see `_planes`).
LEVEL_PULL = 0.05


def _samples(polygon, survey_at, grid_at) -> np.ndarray:
    """The survey's measured points inside a part, inset from its edge, where
    the grid agrees with them: (n, 3)."""
    import shapely

    inner = polygon.buffer(-INSET_M)
    if inner.is_empty:
        inner = polygon.buffer(-0.2)
    if inner.is_empty:
        return np.zeros((0, 3))
    x0, y0, x1, y1 = inner.bounds
    gx, gy = np.meshgrid(np.arange(x0 + SAMPLE_M / 2, x1, SAMPLE_M),
                         np.arange(y0 + SAMPLE_M / 2, y1, SAMPLE_M))
    gx, gy = gx.ravel(), gy.ravel()
    if not len(gx):
        return np.zeros((0, 3))
    shapely.prepare(inner)
    keep = shapely.contains_xy(inner, gx, gy)
    gx, gy = gx[keep], gy[keep]
    if not len(gx):
        return np.zeros((0, 3))
    z = np.asarray(survey_at(gx, gy), dtype=np.float64).reshape(-1)
    grid = np.asarray(grid_at(gx, gy), dtype=np.float64).reshape(-1)
    ok = np.isfinite(z) & (np.abs(z - grid) <= AGREE_M)
    return np.column_stack([gx[ok], gy[ok], z[ok]])


def _planes(at: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The height at each of `at` (n, 2) of a plane fitted by distance to
    `points` (m, 3): first to those nearest (`SEED_M`), then to all within
    `REACH_M` that lie on that one, and again without that fit's outliers.
    Returns the heights and how many points counted, per row."""
    out = np.full(len(at), np.nan)
    counted = np.zeros(len(at), dtype=np.int64)
    sigma = REACH_M / 2.0
    # In tiles, each against the points round it only: a square of a large
    # forecourt has thousands of points and as many vertices.
    order = np.lexsort((at[:, 1], np.floor(at[:, 0] / (4 * REACH_M))))
    for start in range(0, len(at), 256):
        rows = order[start:start + 256]
        p = at[rows]
        lo, hi = p.min(0) - REACH_M, p.max(0) + REACH_M
        q = points[(points[:, 0] >= lo[0]) & (points[:, 0] <= hi[0])
                   & (points[:, 1] >= lo[1]) & (points[:, 1] <= hi[1])]
        if not len(q):
            continue
        dx = q[None, :, 0] - p[:, None, 0]
        dy = q[None, :, 1] - p[:, None, 1]
        z = np.broadcast_to(q[None, :, 2], dx.shape)
        d2 = dx * dx + dy * dy
        near = d2 <= REACH_M * REACH_M
        wide = np.exp(-d2 / (sigma * sigma)) * near
        w = np.exp(-d2 / (SEED_M * SEED_M)) * near
        for last in (False, False, True):
            sw = w.sum(1)
            # The normal equations of z = a + b dx + c dy, per row; the slopes
            # pulled gently to level so a path one point wide stays solvable.
            pull = LEVEL_PULL * sw
            m = np.empty((len(p), 3, 3))
            m[:, 0, 0] = sw
            m[:, 0, 1] = m[:, 1, 0] = (w * dx).sum(1)
            m[:, 0, 2] = m[:, 2, 0] = (w * dy).sum(1)
            m[:, 1, 1] = (w * dx * dx).sum(1) + pull
            m[:, 1, 2] = m[:, 2, 1] = (w * dx * dy).sum(1)
            m[:, 2, 2] = (w * dy * dy).sum(1) + pull
            v = np.stack([(w * z).sum(1), (w * dx * z).sum(1), (w * dy * z).sum(1)], axis=1)
            fine = sw > 1e-9
            coef = np.zeros((len(p), 3))
            if fine.any():
                coef[fine] = np.linalg.solve(m[fine], v[fine][:, :, None])[:, :, 0]
            if last:
                break
            residual = z - (coef[:, 0:1] + coef[:, 1:2] * dx + coef[:, 2:3] * dy)
            w = wide * (np.abs(residual) <= OUTLIER_M)
        n = (w > 0).sum(1)
        good = fine & (n >= LEAST_POINTS)
        out[rows[good]] = coef[good, 0]
        counted[rows] = n
    return out, counted


def fit_streets(xy: np.ndarray, z: np.ndarray, loops: np.ndarray, sizes: np.ndarray,
                face_layer: np.ndarray, areas, survey_at, grid_at, *,
                travelled: tuple[int, ...], skip=lambda area: False,
                outline_m: float = 0.25, fixed=None) -> tuple[np.ndarray, dict]:
    """The ground's heights `z` (RD vertices `xy`) with every vertex of a
    face on a `travelled` layer set on its parts' fitted surfaces. `areas`
    are the BGT parts (`layered.GroundArea`); those `skip` says no to are
    left as they are. `survey_at` is the survey at its own resolution,
    `grid_at` the grid the ground is built on (`TerrainResult.sample`).
    `outline_m` is how far the mesh's outlines may stray from the BGT's;
    the edges of the water and the streets beside it each stray, so a vertex
    up to twice that from a part is on its edge. A vertex takes its nearest
    part only, or the two whose border it is on: never a part beyond its own,
    such as the ramp beside a street. Where one of those is at another level
    or a flight of steps, the vertex is where two levels meet: the drop's,
    not either surface's, and left as it is. A fit the survey round the
    vertex reads nothing of, where it reads the old height, is undone.
    `fixed` marks the vertices an earlier step set on purpose (the ground
    under a canal bridge): left as they are. Returns the heights and the
    counts."""
    import shapely

    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    on = np.zeros(len(xy), dtype=bool)
    for start, size, layer in zip(starts, sizes, face_layer):
        if layer in travelled:
            on[loops[start:start + size]] = True
    if fixed is not None:
        on &= ~np.asarray(fixed, dtype=bool)
    index = np.flatnonzero(on)
    total = np.zeros(len(xy))
    votes = np.zeros(len(xy), dtype=np.int64)
    if not len(index):
        return z, {"street_vertices": 0}
    polygons, fitted_part = [], []
    for area in areas:
        if area.layer not in travelled:
            continue
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in area.rings if len(r) >= 4]
        if rings:
            polygon = shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))
            if not polygon.is_empty:
                polygons.append(polygon)
                fitted_part.append(area.level == 0 and not skip(area))
    samples = [_samples(polygon, survey_at, grid_at) if fit else None
               for polygon, fit in zip(polygons, fitted_part)]
    points_xy = shapely.points(xy[index])
    tree = shapely.STRtree(points_xy)
    reach = 2.0 * outline_m + 0.1
    nearest = np.full(len(xy), np.inf)
    near_parts = []
    for polygon in polygons:
        rows = tree.query(polygon, predicate="dwithin", distance=reach)
        gap = shapely.distance(polygon, points_xy[rows])
        np.minimum.at(nearest, index[rows], gap)
        near_parts.append((index[rows], gap))
    # The wharf's corner under the Oudegracht's stairs, on the border of the
    # level -1 path at its foot, took the street's plane 4 m above it.
    apart = np.zeros(len(xy), dtype=bool)
    for k, (mine, gap) in enumerate(near_parts):
        if not fitted_part[k]:
            apart[mine[gap <= nearest[mine] + 0.05]] = True
    parts = 0
    for k, polygon in enumerate(polygons):
        if not fitted_part[k]:
            continue
        mine, gap = near_parts[k]
        mine = mine[(gap <= nearest[mine] + 0.05) & ~apart[mine]]
        if not len(mine):
            continue
        if len(samples[k]) < LEAST_POINTS:
            continue
        fitted, _ = _planes(xy[mine], samples[k])
        good = np.isfinite(fitted)
        np.add.at(total, mine[good], fitted[good])
        np.add.at(votes, mine[good], 1)
        parts += 1
    done = votes > 0
    new = z.copy()
    new[done] = total[done] / votes[done]
    # Undone where the survey at the vertex and `AROUND_M` round it reads the
    # old height and nothing at the new: on a square's edge a plane reaching
    # out to its part's points metres away put it 7.7 m under the survey.
    # Where two levels meet the survey reads both, and the fit stands: at the
    # quay's edge the grid had dragged the street down to the water.
    rows = np.flatnonzero(done)
    if len(rows):
        turn = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        ring = np.vstack([[0.0, 0.0], np.column_stack([np.cos(turn), np.sin(turn)]) * AROUND_M])
        at = xy[rows, None, :] + ring[None, :, :]
        read = np.asarray(survey_at(at[..., 0].ravel(), at[..., 1].ravel()),
                          dtype=np.float64).reshape(len(rows), len(ring))
        with np.errstate(invalid="ignore"):
            old = (np.abs(read - z[rows, None]) <= AGREE_M).any(axis=1)
            fresh = (np.abs(read - new[rows, None]) <= AGREE_M).any(axis=1)
        back = rows[old & ~fresh]
        new[back] = z[back]
        done[back] = False
    moved = np.abs(new - z)[done]
    counts = {
        "street_parts_fitted": parts,
        "street_vertices": int(len(index)),
        "street_vertices_fitted": int(done.sum()),
        "street_moved_p95_m": round(float(np.percentile(moved, 95)), 3) if len(moved) else 0.0,
        "street_moved_max_m": round(float(moved.max()), 3) if len(moved) else 0.0,
    }
    LOG.info("streets: %d parts fitted to the survey; %d of %d vertices set, 95%% moved "
             "less than %.2f m", parts, counts["street_vertices_fitted"], len(index),
             counts["street_moved_p95_m"])
    return new, counts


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


def holding_walls(plan, survey_at) -> list:
    """The BGT's walls (``scheiding`` "muur", at ground level) that hold back a
    fall, as shapely polygons in RD: to the ground, retaining walls like the
    wharves' (`layered.build_layered_ground` ``walls``), with a top edge at
    the ground above and a foot at the ground below. Without them the floor of
    a ramp ran from the street's edge down to the middle of the ramp, and the
    street beside it sagged into it.

    And its quay walls ("kademuur") away from the water: the BGT draws the
    sides of the Maasdeltatunnel's south cutting so, and without them its
    banks were bare earth, sheer on one side and a saw-tooth on the other.
    At the water a quay wall is the harbour's (`harbour.QUAY_REACH_M`)."""
    import shapely

    from .harbour import QUAY_REACH_M

    wet = [p.shape for p in plan.parts if p.collection == "waterdeel"]
    wet = shapely.union_all(np.array(wet, dtype=object)) if wet else None
    out = []
    for part in plan.parts:
        if part.collection not in ("scheiding_vlak", "scheiding_lijn") or part.level != 0:
            continue
        kind = str(part.kind).lower()
        quay = kind == "kademuur"
        if not (kind.startswith("muur") or quay):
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


__all__ = ["fit_streets", "holding_walls"]
