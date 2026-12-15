"""Bridge decks the streets run onto: where a deck ends, its top, the ground
under it and the railings along it.

A canal bridge was a slab in one paving end to end, its ends found by a line
fitted through its corners: a step off the street at either end, the street's
asphalt, cycle path and lane markings stopping at its edge, and on four decks
a railing across the road where the water reached its end. Here:

* **Ends** (`deck_ends`): a deck ends where a street runs onto it, the
  stretches of its outline with the ground's paving beyond at about its
  height. Each end is the chain of the ground's own vertices along it, at the
  street's height read out along the span (`street_heights`).
* **Top** (`deck_profile`): from each end, at the street's height there, up
  to the deck's height over the middle of the water.
* **The street on it** (`deck_storey`): the roads, cycle paths and walkways
  the BGT draws on a deck, drawn as the ground's own layers on that top.
* **The ground under it** (`under_decks`): what lies either side of it.
* **Railings** (`deck_railings`): along a side over water or a drop, never
  across a street.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np

LOG = logging.getLogger(__name__)

# The outline of a deck is read every this far.
OUTLINE_STEP_M = 0.25
# A deck ends where the ground's paving is this far out past its outline ...
END_PROBE_M = 0.4
# ... on a side that faces along the span, within 60 degrees of it ...
END_FACING = 0.5
# ... at no more than this above or below the deck: paving further down is the
# wharf under the bridge, three to four metres under an Oudegracht deck ...
END_DROP_M = 2.5
# ... and for at least this long.
MIN_END_M = 1.0
# The ground's vertices this close to an end are on it; past the end of the
# stretch, more than half a reading's step, they are on the deck's side.
END_REACH_M = 0.4
END_PAST_M = 0.15
# The street's height at an end is read out along the span at these
# distances (`street_heights`), on a slope no steeper than this.
STREET_READS_M = np.arange(0.5, 3.01, 0.5)
STREET_GRADE = 0.2
# A vertex of the ground at an end further than this off the street's line
# is a pit in it, and the end takes the line.
END_FIX_M = 0.15
# A railing stands this far in from the edge, where the water is at least
# `RAILING_WATER_M` out past it or the ground there `RAILING_DROP_M` under the
# deck; and none within `RAILING_CLEAR_M` of an end or another deck.
RAILING_INSET_M = 0.1
RAILING_WATER_M = 0.5
RAILING_DROP_M = 1.0
RAILING_CLEAR_M = 0.5
# A deck meets the street at an end when the two are within this of each other.
END_MET_M = 0.05
# The survey's ridge under a bridge spills past the deck's outline: the bare
# earth is drawn in across the gap and read on a half-metre grid. Water points
# this near a deck are put on the bed like those under it (`under_decks`).
NEAR_DECK_M = 3.0


@dataclass
class DeckEnd:
    """Where a street runs onto a deck: points along the end in the order the
    outline runs, and the street's height at each. `vertices` are the ground's
    own vertices there, or -1 where the end was read off the street instead.
    `outward` is the way off the deck, along its span."""

    sign: float
    outward: np.ndarray
    vertices: np.ndarray
    xy: np.ndarray
    z: np.ndarray

    @property
    def welded(self) -> bool:
        return bool(len(self.vertices)) and bool((self.vertices >= 0).all())

    @property
    def length(self) -> float:
        return float(np.hypot(*np.diff(self.xy, axis=0).T).sum()) if len(self.xy) > 1 else 0.0


# ---------------------------------------------------------------------------
# The ground, read for the decks
# ---------------------------------------------------------------------------


class Sheet:
    """The layered ground as built (`layered.LayeredGround`), read for the
    decks: the layer under a point, the ground's own height there, and the
    edges where its paving meets what lies under a deck."""

    def __init__(self, layers):
        self.layers = layers
        self.mesh = layers.mesh
        self.sizes = np.asarray(self.mesh.face_sizes, dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)[:-1]]).astype(np.int64)
        self.loops = np.asarray(self.mesh.face_loops, dtype=np.int64)
        owner = np.repeat(np.arange(len(self.sizes)), self.sizes)
        centre = np.zeros((len(self.sizes), 2))
        np.add.at(centre, owner, self.mesh.vertices[self.loops, :2])
        self.centre = centre / np.maximum(self.sizes, 1)[:, None]

    @property
    def xy(self) -> np.ndarray:
        return self.mesh.vertices[:, :2]

    @property
    def z(self) -> np.ndarray:
        return self.mesh.vertices[:, 2]

    def paved_faces(self) -> np.ndarray:
        from .layered import MOTORWAY, ROAD, WALKWAY

        return np.isin(np.asarray(self.mesh.face_kind), (ROAD, MOTORWAY, WALKWAY))

    def face_at(self, xy) -> np.ndarray:
        """The face under each point, -1 off the ground."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        tri, _ = self.mesh.locator().locate(xy[:, 0], xy[:, 1])
        _, owner = self.mesh.triangles()
        return np.where(tri >= 0, owner[np.maximum(tri, 0)], -1)

    def paved_at(self, xy) -> np.ndarray:
        face = self.face_at(xy)
        return (face >= 0) & self.paved_faces()[np.maximum(face, 0)]

    def z_at(self, xy) -> np.ndarray:
        """The ground's own height, as its vertices have it, no layer's lift."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return self.mesh.locator().interpolate(self.z, xy[:, 0], xy[:, 1])

    def edges(self, faces: np.ndarray):
        """Every edge of `faces`, as wound: its two vertices and its face."""
        sizes, first = self.sizes[faces], self.starts[faces]
        offset = np.arange(int(sizes.sum())) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        size, first = np.repeat(sizes, sizes), np.repeat(first, sizes)
        return (self.loops[first + offset], self.loops[first + (offset + 1) % size],
                np.repeat(faces, sizes))

    def near(self, polygon, reach: float) -> np.ndarray:
        """The faces whose centre is within the bounds of `polygon` and `reach`."""
        x0, y0, x1, y1 = polygon.bounds
        cx, cy = self.centre[:, 0], self.centre[:, 1]
        return np.flatnonzero((cx > x0 - reach) & (cx < x1 + reach)
                              & (cy > y0 - reach) & (cy < y1 + reach))

    def end_edges(self, deck) -> np.ndarray:
        """The ground's edges between its paving outside `deck` and what lies
        under the deck: ``(E, 2)`` vertex pairs."""
        import shapely

        near = self.near(deck, 3.0)
        if not len(near):
            return np.zeros((0, 2), dtype=np.int64)
        inside = np.zeros(len(self.sizes), dtype=bool)
        inside[near] = shapely.contains_xy(deck, self.centre[near, 0], self.centre[near, 1])
        street = self.paved_faces() & ~inside
        a, b, face = self.edges(near)
        key = np.minimum(a, b) * len(self.z) + np.maximum(a, b)
        order = np.argsort(key, kind="stable")
        same = key[order][1:] == key[order][:-1]
        i, j = order[:-1][same], order[1:][same]
        hit = (inside[face[i]] & street[face[j]]) | (inside[face[j]] & street[face[i]])
        return np.column_stack([a[i][hit], b[i][hit]])


def _samples(ring, step: float):
    """Points every `step` or so round a ring wound anticlockwise: each with
    the outward normal of the edge it is on and the length it stands for."""
    points = np.asarray(ring, dtype=np.float64)[:, :2]
    if not np.allclose(points[0], points[-1]):
        points = np.vstack([points, points[:1]])
    a, edge = points[:-1], np.diff(points, axis=0)
    length = np.hypot(edge[:, 0], edge[:, 1])
    real = length > 1e-9
    a, edge, length = a[real], edge[real], length[real]
    count = np.maximum(np.ceil(length / step).astype(np.int64), 1)
    owner = np.repeat(np.arange(len(a)), count)
    k = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    t = (k + 0.5) / count[owner]
    middle = a[owner] + edge[owner] * t[:, None]
    normal = np.column_stack([edge[owner, 1], -edge[owner, 0]]) / length[owner, None]
    return middle, normal, length[owner] / count[owner]


def _runs(mask: np.ndarray) -> list:
    """The runs of True in a mask that goes round, as index arrays."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    if mask.all():
        return [np.arange(len(mask))]
    start = int(np.flatnonzero(~mask)[0])
    order = (np.arange(len(mask)) + start) % len(mask)
    edges = np.diff(np.concatenate([[0], mask[order].astype(np.int8), [0]]))
    return [order[a:b] for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def _chains(edges: np.ndarray, line, xy: np.ndarray) -> list:
    """`edges` along `line`, joined into chains of vertices in the order the
    line runs; broken wherever two in that order share no edge."""
    import shapely

    if not len(edges):
        return []
    vertices = np.unique(edges)
    points = shapely.points(xy[vertices])
    along = shapely.line_locate_point(line, points)
    first, last = shapely.get_point(line, 0), shapely.get_point(line, -1)
    on = shapely.distance(line, points) <= END_REACH_M
    on &= ~((along <= 1e-9) & (shapely.distance(first, points) > END_PAST_M))
    on &= ~((along >= line.length - 1e-9) & (shapely.distance(last, points) > END_PAST_M))
    keep = set(vertices[on].tolist())
    pairs = {(int(min(p, q)), int(max(p, q))) for p, q in edges if p in keep and q in keep}
    order = vertices[on][np.argsort(along[on], kind="stable")].tolist()
    if not order:
        return []
    out = [[order[0]]]
    for v in order[1:]:
        u = out[-1][-1]
        if (min(u, v), max(u, v)) in pairs:
            out[-1].append(v)
        else:
            out.append([v])
    return [np.array(chain, dtype=np.int64) for chain in out if len(chain) >= 2]


def _largest(polygon):
    import shapely

    parts = [p for p in shapely.get_parts(polygon) if p.geom_type == "Polygon" and not p.is_empty]
    return shapely.orient_polygons(max(parts, key=lambda p: p.area)) if parts else None


# ---------------------------------------------------------------------------
# Where a deck ends, and its top
# ---------------------------------------------------------------------------


def street_heights(xy, outward, *, sheet: Sheet | None = None, ground_at=None, wet=None,
                   others=None) -> np.ndarray:
    """The street's height at points of a deck's end.

    The ground is read every half metre out along the span, 0.5 to 3 m past
    the end, on the street only; the line through those readings (the median
    of their slopes, no steeper than `STREET_GRADE`) is taken back to the
    end. A pit in the street at a deck's corner -- the survey reading the
    foot of the quay, 2 m under the road beside it -- is one reading in six,
    and a ramp up to the bridge is a slope, not a step. NaN where fewer than
    three readings are on the street.
    """
    import shapely

    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if not len(xy):
        return np.zeros(0)
    out = np.broadcast_to(np.asarray(outward, dtype=np.float64).reshape(-1, 2), xy.shape)
    d = STREET_READS_M
    flat = (xy[:, None, :] + out[:, None, :] * d[None, :, None]).reshape(-1, 2)
    if sheet is not None:
        z, ok = sheet.z_at(flat), sheet.paved_at(flat)
    elif ground_at is not None:
        z = np.asarray(ground_at(flat[:, 0], flat[:, 1]), dtype=np.float64).reshape(-1)
        ok = np.ones(len(flat), dtype=bool)
    else:
        return np.full(len(xy), np.nan)
    ok &= np.isfinite(z)
    for beyond in (wet, others):
        if beyond is not None and not beyond.is_empty:
            ok &= ~shapely.contains_xy(beyond, flat[:, 0], flat[:, 1])
    z = np.where(ok, z, np.nan).reshape(len(xy), len(d))
    i, j = np.triu_indices(len(d), 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        grade = np.nanmedian((z[:, j] - z[:, i]) / (d[j] - d[i]), axis=1)
        grade = np.clip(np.nan_to_num(grade), -STREET_GRADE, STREET_GRADE)
        at_end = np.nanmedian(z - grade[:, None] * d[None, :], axis=1)
    at_end[np.isfinite(z).sum(axis=1) < 3] = np.nan
    return at_end


def deck_ends(polygon, level: float, *, ground_at=None, sheet: Sheet | None = None, wet=None,
              others=None) -> list[DeckEnd]:
    """Where streets run onto a deck.

    The outline is read every `OUTLINE_STEP_M`, `END_PROBE_M` out past it.
    An end is a stretch, at least `MIN_END_M` long and facing along the span,
    with the ground's paving beyond it (no water, no other deck) within
    `END_DROP_M` of the deck's `level`. With the ground built (`sheet`) each
    end is the chain of its vertices between that paving and what lies under
    the deck, which the street on the deck then shares; without it, the points
    along the stretch. Each takes the street's height (`street_heights`)
    where its own is more than `END_FIX_M` off it, and is left out where it
    is more than `END_DROP_M` off it: another level's.

    The end used to be a line fitted through every corner of the edges facing
    the span, the street read 1 m past it: on the Viebrug the notches pulled
    the line into the canal, all five readings fell on water and the end got
    no ramp, and nine of seventeen decks over water had a step at an end.
    """
    import shapely

    from .structures import _span_axis

    deck = _largest(polygon)
    if deck is None or deck.area < 1.0:
        return []
    span, _ = _span_axis(deck, wet)
    middle, normal, weight = _samples(np.asarray(deck.exterior.coords), OUTLINE_STEP_M)
    probe = middle + normal * END_PROBE_M
    open_ = np.abs(normal @ span) >= END_FACING
    for beyond in (wet, others):
        if beyond is not None and not beyond.is_empty:
            open_ &= ~shapely.contains_xy(beyond, probe[:, 0], probe[:, 1])
    if sheet is not None:
        street = sheet.z_at(probe)
        open_ &= sheet.paved_at(probe)
    elif ground_at is not None:
        street = np.asarray(ground_at(probe[:, 0], probe[:, 1]), dtype=np.float64).reshape(-1)
    else:
        return []
    open_ &= np.isfinite(street) & (np.abs(street - float(level)) <= END_DROP_M)
    edges = sheet.end_edges(deck) if sheet is not None else np.zeros((0, 2), dtype=np.int64)
    ends = []
    for run in _runs(open_):
        if weight[run].sum() < MIN_END_M:
            continue
        sign = 1.0 if float((normal[run] @ span).mean()) > 0 else -1.0
        outward = sign * span
        line = shapely.LineString(middle[run]) if len(run) > 1 else shapely.Point(middle[run[0]])
        chains = _chains(edges, line, sheet.xy) if sheet is not None else []
        found = [(chain, sheet.xy[chain].copy(), sheet.z[chain].copy()) for chain in chains]
        if not found:
            found = [(np.full(len(run), -1), middle[run], street[run])]
        for vertices, xy, z in found:
            line_z = street_heights(xy, outward, sheet=sheet, ground_at=ground_at, wet=wet,
                                    others=others)
            # Only the street's own edge joins it. A vertex the street past it
            # stands `END_DROP_M` over is the wharf at the deck's corner: the
            # end lifted it 4.2 m to the street, and the wharf beside the
            # bridge sloped up to it. It stays at its own level, out of the end.
            mine = ~(np.isfinite(line_z) & (np.abs(z - line_z) > END_DROP_M))
            if not mine.any():
                continue
            vertices, xy, z, line_z = vertices[mine], xy[mine], z[mine], line_z[mine]
            off = np.isfinite(line_z) & (np.abs(z - line_z) > END_FIX_M)
            z = np.where(off, line_z, z)
            # A vertex of the end `END_DROP_M` off the deck's level, with no
            # street read past it, is the path under the deck along the
            # water: at its own height a corner of the deck came down to it.
            # It takes its neighbours' along the end.
            far = ~np.isfinite(z) | (np.abs(z - float(level)) > END_DROP_M)
            if far.all():
                continue
            if far.any():
                k = np.arange(len(z))
                z = np.where(far, np.interp(k, k[~far], z[~far]), z)
            ends.append(DeckEnd(sign, outward, vertices, xy, z))
    return ends


def deck_profile(polygon, level: float, ends: list[DeckEnd], *, wet=None, lift: float = 0.0):
    """`top(x, y)` of one deck, without its lift.

    The span runs across the water (`structures._span_axis`); the crown, at
    `level` or the street at an end where that is higher, over the middle of
    the water. From each end (`deck_ends`) the top eases up to the crown, a
    smoothstep flat at both ends, from the street's height less `lift`:
    lifted, the deck meets the street at its height, so the street carries on
    onto it without a step. Along a skewed end the end and its street's height
    are read off the end where it is across the span. A deck no street runs
    onto is its level throughout. Past an end, the street's height there.
    """
    import shapely

    from .structures import _span_axis

    level = float(level)
    deck = _largest(polygon)
    sides, crown, span = [], 0.0, np.array([1.0, 0.0])
    if deck is not None:
        span, over = _span_axis(deck, wet)
        s_all = np.asarray(deck.exterior.coords)[:, :2] @ span
        wet_xy = [np.asarray(g.exterior.coords)[:, :2] for g in shapely.get_parts(over)
                  if g.geom_type == "Polygon" and not g.is_empty]
        middle = np.vstack(wet_xy) @ span if wet_xy else s_all
        crown = float(np.clip(0.5 * (middle.min() + middle.max()),
                              s_all.min() + 0.5, s_all.max() - 0.5))
    across = np.array([-span[1], span[0]])
    for sign in (-1.0, 1.0):
        mine = [e for e in ends if e.sign == sign and len(e.xy)]
        if not mine:
            continue
        xy = np.vstack([e.xy for e in mine])
        z = np.concatenate([e.z for e in mine]) - float(lift)
        c = xy @ across
        order = np.argsort(c, kind="stable")
        sides.append((sign, c[order], (xy @ span)[order], z[order]))
    top_level = max([level] + [float(np.median(z)) for _, _, _, z in sides])

    def top(x, y):
        shape = np.shape(x)
        xy = np.column_stack([np.ravel(np.asarray(x, dtype=np.float64)),
                              np.ravel(np.asarray(y, dtype=np.float64))])
        out = np.full(len(xy), top_level)
        s, c = xy @ span, xy @ across
        for sign, ck, sk, zk in sides:
            start, low = np.interp(c, ck, sk), np.interp(c, ck, zk)
            reach = crown - start
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(np.abs(reach) > 0.5, (s - start) / reach, 1.0)
            t = np.clip(t, 0.0, 1.0)
            eased = low + (top_level - low) * t * t * (3.0 - 2.0 * t)
            out = np.where((s - crown) * sign > 0, eased, out)
        return out.reshape(shape)

    return top


def end_lines(ends: list[DeckEnd]):
    """The ends of a deck as one shapely line, or None."""
    import shapely

    lines = [shapely.LineString(e.xy) for e in ends if len(e.xy) >= 2]
    return shapely.union_all(np.array(lines, dtype=object)) if lines else None


def footprint(polygon, ends: list[DeckEnd]):
    """The deck, with each end it shares with the ground run along the
    ground's own vertices there instead of the BGT's outline."""
    import shapely

    deck = _largest(polygon)
    chains = [e.xy for e in ends if e.welded and len(e.xy) >= 2]
    if deck is None or not chains:
        return deck
    ring = np.asarray(deck.exterior.coords)[:-1, :2]
    outline = shapely.LinearRing(ring)
    total = outline.length
    at = shapely.line_locate_point(outline, shapely.points(ring))
    spans = []
    for xy in chains:
        a0, a1 = (float(outline.project(shapely.Point(p))) for p in (xy[0], xy[-1]))
        if (a1 - a0) % total < 0.5 * total:
            spans.append((a0, (a1 - a0) % total, xy))
    free = [t for t in at if not any((t - a0) % total <= n for a0, n, _ in spans)]
    if not spans or not free:
        return deck
    start = free[0]
    events = [((t - start) % total, 0, p) for t, p in zip(at, ring)
              if not any((t - a0) % total <= n for a0, n, _ in spans)]
    events += [((a0 - start) % total, 1, xy) for a0, _, xy in spans]
    coords = []
    for _, kind, item in sorted(events, key=lambda e: (e[0], e[1])):
        coords.extend(item if kind == 1 else [item])
    holes = [np.asarray(r.coords)[:, :2] for r in deck.interiors]
    made = shapely.make_valid(shapely.Polygon(np.asarray(coords), holes))
    parts = [p for p in shapely.get_parts(made) if p.geom_type == "Polygon" and p.area > 0.01]
    return shapely.orient_polygons(shapely.union_all(np.array(parts, dtype=object))) if parts else deck


def end_steps(ends: list[DeckEnd], top, z_at) -> tuple[np.ndarray, np.ndarray]:
    """How far a deck's top stands over the street at its ends: the top a
    hair inside each end against the street a hair outside it, every
    `OUTLINE_STEP_M` along it, and the length each stands for."""
    steps, lengths = [], []
    for end in ends:
        if len(end.xy) < 2:
            continue
        a, b = end.xy[:-1], end.xy[1:]
        size = np.hypot(*(b - a).T)
        count = np.maximum(np.ceil(size / OUTLINE_STEP_M).astype(np.int64), 1)
        owner = np.repeat(np.arange(len(a)), count)
        k = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
        p = a[owner] + (b - a)[owner] * ((k + 0.5) / count[owner])[:, None]
        inside, outside = p - end.outward * 0.05, p + end.outward * 0.05
        deck = np.asarray(top(inside[:, 0], inside[:, 1]), dtype=np.float64)
        street = np.asarray(z_at(outside), dtype=np.float64)
        steps.append(deck - street)
        lengths.append(size[owner] / count[owner])
    if not steps:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(steps), np.concatenate(lengths)


# ---------------------------------------------------------------------------
# Railings
# ---------------------------------------------------------------------------


def railing_cover(water, bgt):
    """The wet area, and the area a BGT barrier already guards, for railings."""
    import shapely

    from .railings import guarded_area

    polygons = []
    for body in water:
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in body.rings]
        rings = [r for r in rings if len(r) >= 4]
        if rings:
            valid = shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))
            polygons.extend(p for p in shapely.get_parts(valid) if p.geom_type == "Polygon")
    if not polygons:
        return None
    wet = shapely.union_all(np.array(polygons, dtype=object))
    return wet, guarded_area(bgt)


def deck_railings(polygon, top, cover, *, ends=(), others=None, sheet: Sheet | None = None,
                  ground_at=None) -> list:
    """Railings along a deck's open sides: ``[(points, base)]``, standing
    `RAILING_INSET_M` in from its edge on `top(x, y)`, lift and all.

    A side is open where the water is `RAILING_WATER_M` out past it or the
    ground there `RAILING_DROP_M` under the deck, and not where the ground's
    paving there is at the deck's height: a street. Never within
    `RAILING_CLEAR_M` of an end (`deck_ends`) or of another deck, nor where a
    BGT wall or fence already stands (`cover`). Where the water reached a
    deck's end under the street, the railing used to cross the street: 15 m
    of it over a bus lane, a cycle path and a road on one Utrecht singel.
    """
    import shapely

    wet, guarded = cover
    deck = _largest(polygon)
    if deck is None:
        return []
    inner = deck.buffer(-RAILING_INSET_M, join_style="mitre")
    blocks = []
    lines = end_lines(ends)
    if lines is not None:
        blocks.append(lines.buffer(RAILING_CLEAR_M + RAILING_INSET_M))
    if others is not None and not others.is_empty:
        rest = others.difference(deck.buffer(0.01))
        if not rest.is_empty:
            blocks.append(rest.buffer(RAILING_CLEAR_M + RAILING_INSET_M))
    if guarded is not None and not guarded.is_empty:
        blocks.append(guarded)
    out = []
    for part in shapely.get_parts(inner):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        ring = np.asarray(shapely.orient_polygons(part).exterior.coords)
        middle, normal, weight = _samples(ring, OUTLINE_STEP_M)
        base = np.asarray(top(middle[:, 0], middle[:, 1]), dtype=np.float64)
        probe = middle + normal * RAILING_WATER_M
        open_ = np.zeros(len(middle), dtype=bool)
        if wet is not None and not wet.is_empty:
            open_ = shapely.contains_xy(wet, probe[:, 0], probe[:, 1])
        if sheet is not None:
            z, street = sheet.z_at(probe), sheet.paved_at(probe)
        elif ground_at is not None:
            z = np.asarray(ground_at(probe[:, 0], probe[:, 1]), dtype=np.float64).reshape(-1)
            street = np.zeros(len(middle), dtype=bool)
        else:
            z, street = np.full(len(middle), np.nan), np.zeros(len(middle), dtype=bool)
        with np.errstate(invalid="ignore"):
            low = z < base - RAILING_DROP_M
        open_ = (open_ | low) & ~(street & ~low)
        for block in blocks:
            open_ &= ~shapely.contains_xy(block, middle[:, 0], middle[:, 1])
        for run in _runs(open_):
            if weight[run].sum() < 1.0:
                continue
            ahead = np.column_stack([-normal[run, 1], normal[run, 0]])
            points = np.vstack([
                middle[run[0]] - ahead[0] * 0.5 * weight[run[0]], middle[run],
                middle[run[-1]] + ahead[-1] * 0.5 * weight[run[-1]],
            ])
            out.append((points, np.asarray(top(points[:, 0], points[:, 1]), dtype=np.float64)))
    return out


def across_streets(points, base, sheet: Sheet | None) -> float:
    """How much of a railing stands across a street: metres of it with the
    ground's paving at its foot's height, within a metre, on either side."""
    if sheet is None or len(points) < 2:
        return 0.0
    a, b = points[:-1], points[1:]
    size = np.hypot(*(b - a).T)
    count = np.maximum(np.ceil(size / OUTLINE_STEP_M).astype(np.int64), 1)
    owner = np.repeat(np.arange(len(a)), count)
    k = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    t = ((k + 0.5) / count[owner])[:, None]
    p = a[owner] + (b - a)[owner] * t
    foot = base[:-1][owner] + (base[1:] - base[:-1])[owner] * t[:, 0]
    ahead = (b - a)[owner] / np.maximum(size[owner], 1e-9)[:, None]
    side = np.column_stack([-ahead[:, 1], ahead[:, 0]]) * (RAILING_WATER_M + RAILING_INSET_M)
    across = np.zeros(len(p), dtype=bool)
    for probe in (p + side, p - side):
        z = sheet.z_at(probe)
        with np.errstate(invalid="ignore"):
            across |= sheet.paved_at(probe) & (np.abs(z - foot) < RAILING_CLEAR_M)
    return float((size[owner] / count[owner])[across].sum())


# ---------------------------------------------------------------------------
# The ground under a deck, as the layered ground is built
# ---------------------------------------------------------------------------


def under_decks(xy, z, loops, sizes, wet_face, decks, ground_at, *, beyond_m: float = 0.6,
                water_level_at=None):
    """The ground under bridge decks at its height either side of the bridge.

    Each point under a deck that is not wholly under water is read where a
    line from it along the water leaves the deck, both ways, `beyond_m`
    past its edge: the wharf under a bridge is the wharf beside it, the
    street at an abutment the street beside it. Two readings a path can
    climb between (`tunnels.GRADE`) it climbs between: the cycle path under
    the tracks west of Utrecht Centraal runs 115 m under the deck, a metre
    down from one end to the other. Two it cannot, the lower wins: a wharf
    that goes under the bridge on one side and meets a stair on the other
    still goes under it. Where both are water, the point is under the water
    too, at the depth a canal bed is cut (`water_level_at`). Returns the
    heights and how many points were set.
    """
    import shapely

    from .layered import DITCH_DEPTH_M
    from .tunnels import GRADE

    climb = max(GRADE.values())

    xy = np.asarray(xy, dtype=np.float64)[:, :2]
    z = np.asarray(z, dtype=np.float64).copy()
    sizes = np.asarray(sizes, dtype=np.int64)
    loops = np.asarray(loops, dtype=np.int64)
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    dry = np.zeros(len(xy), dtype=bool)
    dry[loops[~np.asarray(wet_face, dtype=bool)[face_of]]] = True
    centre = np.column_stack([np.bincount(face_of, xy[loops, k], len(sizes)) for k in (0, 1)])
    centre /= np.maximum(sizes, 1)[:, None]
    changed = 0
    for deck, along in decks:
        along = np.asarray(along, dtype=np.float64)
        under = shapely.contains_xy(deck.buffer(-0.05), xy[:, 0], xy[:, 1])
        # Under it alone: a corner of the street a few centimetres inside
        # the outline, at a quay wall's top, took the wharf beside the deck
        # and pulled the footpath 4 m down to it.
        beside = np.zeros(len(xy), dtype=bool)
        beside[loops[~shapely.contains_xy(deck, centre[face_of, 0], centre[face_of, 1])]] = True
        under &= ~beside
        # Under water only: the bed, which easing its banks against the
        # ridge had lifted into a mound across the canal under the bridge.
        # Near the deck too: the ridge spills past its outline, and a water
        # point 0.6 m beside a bridge on the Oudegracht stood at 1.8 m, its
        # faces a shoal across the canal under the arch.
        if water_level_at is not None:
            near = shapely.contains_xy(deck.buffer(NEAR_DECK_M), xy[:, 0], xy[:, 1])
            for point in np.flatnonzero(near & ~dry).tolist():
                level = water_level_at(xy[point])
                if level is not None and z[point] > float(level) - DITCH_DEPTH_M:
                    z[point] = float(level) - DITCH_DEPTH_M
                    changed += 1
        inside = under & dry
        # Far enough to leave the deck from anywhere under it.
        reach = float(np.hypot(*np.subtract(deck.bounds[2:], deck.bounds[:2])))
        for point in np.flatnonzero(inside).tolist():
            readings = []
            for sign in (1.0, -1.0):
                ray = shapely.LineString([xy[point], xy[point] + sign * along * reach])
                inner = ray.intersection(deck)
                if inner.is_empty:
                    continue
                parts = getattr(inner, "geoms", [inner])
                # The stretch of the ray from the point to where it leaves.
                first = min(parts, key=lambda g: g.distance(shapely.Point(xy[point])))
                exit_at = max(np.hypot(*(np.asarray(first.coords) - xy[point]).T))
                at = xy[point] + sign * along * (exit_at + beyond_m)
                value = float(np.asarray(ground_at(np.array([at[0]]), np.array([at[1]])), dtype=np.float64)[0])
                if np.isfinite(value):
                    readings.append((value, exit_at + beyond_m))
            if readings:
                (a, far_a), (b, far_b) = readings[0], readings[-1]
                if len(readings) == 2 and abs(a - b) <= climb * (far_a + far_b):
                    z[point] = (a * far_b + b * far_a) / (far_a + far_b)
                else:
                    z[point] = min(a, b)
                changed += 1
            elif water_level_at is not None:
                level = water_level_at(xy[point])
                if level is not None:
                    z[point] = min(float(z[point]), float(level) - DITCH_DEPTH_M)
                    changed += 1
    return z, changed


# A deck's triangle facing up at least this much is its top, which is paved.
PAVED_FACING = 0.7


def deck_paving(tris, areas, layers=None) -> np.ndarray:
    """The paving of every deck triangle's top: an index into
    `layered.MATERIAL_NAMES`, -1 for the concrete (`M_structure`).

    The BGT road, path or square above the ground the triangle lies in; where
    none does, the ground's paving under it (`layers`), the street the deck
    carries over. A deck over land is built from those areas as its own
    planes (`raised`), and stood in plain concrete since the one paving for
    every deck went.
    """
    import shapely

    from .layered import MATERIAL_NAMES

    tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    out = np.full(len(tris), -1, dtype=np.int64)
    if not len(tris):
        return out
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.maximum(np.linalg.norm(normal, axis=1), 1e-12)
    up = np.flatnonzero(normal[:, 2] / length >= PAVED_FACING)
    if not len(up):
        return out
    centre = tris[up, :, :2].mean(axis=1)
    polygons, materials = [], []
    for area in areas or ():
        if area.level < 1 or area.material not in MATERIAL_NAMES:
            continue
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in area.rings if len(r) >= 4]
        if not rings:
            continue
        polygon = shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))
        if not polygon.is_empty:
            polygons.append(polygon)
            materials.append(MATERIAL_NAMES.index(area.material))
    if polygons:
        tree = shapely.STRtree(np.array(polygons, dtype=object))
        point, area = tree.query(shapely.points(centre), predicate="within")
        found = np.full(len(up), -1, dtype=np.int64)
        found[point] = np.asarray(materials)[area]
        out[up] = found
    if layers is not None:
        missing = np.flatnonzero(out[up] < 0)
        if len(missing):
            sheet = Sheet(layers)
            face = sheet.face_at(centre[missing])
            paved = (face >= 0) & sheet.paved_faces()[np.maximum(face, 0)]
            under = np.asarray(layers.face_material, dtype=np.int64)
            out[up[missing]] = np.where(paved, under[np.maximum(face, 0)], -1)
    return out


__all__ = [
    "DeckEnd",
    "Sheet",
    "across_streets",
    "deck_ends",
    "deck_paving",
    "deck_profile",
    "deck_railings",
    "end_lines",
    "end_steps",
    "footprint",
    "railing_cover",
    "street_heights",
    "under_decks",
]
