"""Decks over land: a plane for every part of one, read off the survey.

A canal bridge is one thing at one height, and that is how every deck was
built: one level per BGT part, a low percentile of what the surface model saw
on it (`structures.deck_height`). A station is not a canal bridge. Round
Utrecht Centraal the BGT's decks are squares of thousands of square metres
with ramps, stairs and a hall on them. One level put the Stationsplein's
slopes and its stairs at one height, read the station hall's floor off its
roof thirteen metres up, and left out every flight of steps up to a deck:
steps above the ground were nobody's to build.

So over land the unit is not the deck but what lies on it: every road, path
and square the BGT draws above the ground (``relatieve_hoogteligging`` 1 or
more), and what is left of the deck between them. Each piece gets

* where it carries track, the plane through the beds under the ballast
  (`track_profile`): the beds are fitted along the rails, and the survey
  over a yard reads rails, trains and wires as much as the deck. A bridge
  that turns as it climbs is no plane, and is cut until each part is one;
* else a plane, level or tilted, fitted to the surface model's readings inside it
  (`fit_plane`), and only to those in the open air: under an awning, a canopy
  or a building's roof the survey saw the roof. The survey errs upwards and
  never downwards -- a tree, a lamp post, a bus -- so the plane is the floor
  under the readings, not their middle;
* or, where the survey saw none of it, the height of the pieces it touches,
  and their slope where it is a strip along them;
* or, for a flight of steps, treads from the piece at its foot to the one at
  its head (`stairs.cut_flight`).

A piece too large and too bent for one plane is cut in two until it fits,
where its readings bend (`_halves`).
Where two pieces meet within a hand of each other the corners they share are
one point; a real step between them keeps its face.

Decks over water are not planes: their tops are the streets' sheet
(`street_sheet`), and the body under them is `structures.bridge_body`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

LOG = logging.getLogger(__name__)

# A reading within this of a plane lies on it. The AHN's half-metre cells are
# good to a few centimetres on paving; a kerb, a tactile strip and a drain are
# more than that and still the same floor.
INLIER_M = 0.12
# On a flight of steps a cell is half one tread and half the next.
STAIR_INLIER_M = 0.25
# A reading this far under a plane counts against it, twice over. The survey
# sees a tree over a deck and never the ground through the deck, so a plane
# with next to nothing under it is the floor, and one with half the readings
# under it is a roof.
UNDER_M = 0.3
UNDER_WEIGHT = 2.0
FIT_TRIES = 300
# Fewer readings in the open air than this and the piece is not measured: it
# takes its height from what it touches.
MIN_READINGS = 12
# A piece with this many points of track bed on it (one a metre) is built to
# the beds, unless they stand `TRAIN_M` over the survey's floor on it.
MIN_BED_POINTS = 3
TRAIN_M = 1.0
# Where the beds leave the plane through them by more than this, the piece is
# cut in two like one the survey fits badly. The tram's bridge beside Utrecht
# Centraal turns as it climbs, 69 m in one piece: its plane stood 0.11 m over
# one track's bed where it meets the street, and the rails stepped there.
BED_OFF_M = 0.05
# With less than this share of a piece in the open air the readings say how
# high it is and not how it tilts: a slope read off one corner of a hall and
# carried across it is a ramp into the roof.
TILT_SHARE = 0.2
# A plane fewer than this share of the readings lie on is no reading of the
# floor: a piece under a roof the registers do not know.
MIN_FIT_SHARE = 0.3
# Under this share a large piece is cut in two across its length and each
# half fitted again, at most `SPLIT_DEPTH` times and not below `SPLIT_MIN_M2`.
GOOD_FIT_SHARE = 0.6
SPLIT_MIN_M2 = 400.0
SPLIT_DEPTH = 3
# A piece no wider than `STRIP_M`, `STRIP_LONG` times as long as wide, that
# touches something along `STRIP_ALONG` of its length is a strip of it, and
# slopes with it. Level, the kerb along that bridge was a metre under its deck
# at one end and a metre over it at the other.
STRIP_M = 5.0
STRIP_LONG = 4.0
STRIP_ALONG = 0.8
# A plane that climbs less than this across its piece is level.
LEVEL_RISE_M = 0.10
# A walking surface is no steeper than this; steps are (`STAIR_GRADE`).
MAX_GRADE = 0.2
STAIR_GRADE = 1.5
# Level pieces that touch and differ by less than this are one level.
SAME_LEVEL_M = 0.08
# The heights along the outline of a piece nothing measured, grouped where
# they differ by less than this: the largest group is its level.
STEP_M = 0.5
# Where pieces meet with their tops within this of each other, the corner
# they share is one point. More is a step, and keeps its face.
WELD_M = 0.25
# Two outlines' corners this close are one corner.
SNAP_M = 0.003
MIN_PIECE_M2 = 1.5
# A strip narrower than twice this between two outlines is how they were
# drawn, not a deck.
SLIVER_M = 0.15
# The survey's cell on a deck's very edge is half deck and half the drop
# beside it: the readings are taken this far inside the outline.
EDGE_M = 0.4
# A raised part with no deck under it is built where its top is this far
# above the ground. Lower, the ground carries it.
OFF_GROUND_M = 0.5
# A face down from a piece's edge reaches a lower piece beside it, so nobody
# looks under the deck through the step: up to this much. Past it the edge is
# a deck's edge, and what is below is below.
SKIRT_MAX_M = 2.0
# Steps. A plane this steep over a flight says which way it climbs; a flight
# climbs no more than `STAIR_MAX_RISE_M` (the stairs to the Moreelsebrug climb
# eight), and is a slab this thick under its treads.
STAIR_MIN_GRADE = 0.12
STAIR_MAX_RISE_M = 12.0
STAIR_SLAB_M = 0.25
# A flight's own reading of its foot or head that is no more than this over
# the ground there is the ground: the flight lands on it.
LANDS_M = 0.6
# A plane over a flight is believed when this share of the readings lie on
# it. Two flights at the Stationsplein read a tower's edge instead, 55 m up.
STAIR_FIT_SHARE = 0.4
# The piece past a flight's end is what it joins if it is within this of the
# flight's own reading there, or within `STAIR_AGREE_SHARE` of its climb on a
# long one: an escalator's plane overshoots its landing by a metre and more.
# Seen from above, the foot of the stairs beside the Moreelsebrug is under
# the bridge, and "the deck past its end" was the bridge nine metres
# overhead: a flight of two steps.
STAIR_AGREE_M = 1.0
STAIR_AGREE_SHARE = 0.2
# A flight nothing measured, with the ground at both ends, is one where it
# climbs at least this steeply: the stairs from a wharf up to the street.
# Gentler, the ground is the slope already.
STAIR_GROUND_GRADE = 0.3
# A piece nothing measured and nothing touches takes the nearest piece's
# height, within this.
NEAR_M = 40.0
# Where the ground at the edge of a deck that carries track is over the beds'
# plane, by more than LIP_OFF_M, the deck comes up to it over its last LIP_M:
# with no corner nearer than 7 m, the deck of the tram's bridge beside Utrecht
# Centraal lay over the ballast that far from the street.
LIP_M = 1.0
LIP_OFF_M = 0.03
# How far past an edge a side looks for the piece beside it.
PROBE_M = 0.05


@dataclass
class Fit:
    """A plane through a piece's readings: ``c + grad . (xy - centre)``."""

    centre: np.ndarray
    grad: np.ndarray
    c: float
    share: float  # of the readings, those on the plane
    count: int

    def at(self, x, y):
        return self.c + self.grad[0] * (np.asarray(x) - self.centre[0]) + self.grad[1] * (
            np.asarray(y) - self.centre[1]
        )


def fit_plane(points, z, *, seed: int = 0, inlier_m: float = INLIER_M,
              max_grade: float = MAX_GRADE, tries: int = FIT_TRIES) -> Fit | None:
    """The floor under a cloud of surface readings, as a plane.

    Planes through three readings picked at random, and level ones through
    one, each scored by how many readings lie within `inlier_m` of it less
    twice those more than `UNDER_M` under it; the best is then fitted to its
    own readings by least squares. `max_grade` 0 asks for a level plane.

    Not a least-squares plane through everything, and not the plane most
    readings lie on. On the Stationsplein a third of the readings are the
    canopy thirty metres up, and under the station's awnings the roof has
    more readings than the floor has: the floor is the plane with readings on
    it and none under it.
    """
    points = np.asarray(points, dtype=np.float64)[:, :2]
    z = np.asarray(z, dtype=np.float64)
    n = len(z)
    if n < 3:
        return None
    rng = np.random.default_rng(int(seed) % (2 ** 32))
    centre = points.mean(axis=0)
    p = points - centre
    span = max(float(np.ptp(p, axis=0).max()), 1.0)

    gx, gy, c0 = np.zeros(0), np.zeros(0), np.zeros(0)
    if max_grade > 0:
        pick = rng.integers(0, n, size=(tries, 3))
        a, b, c = p[pick[:, 0]], p[pick[:, 1]], p[pick[:, 2]]
        u, v = b - a, c - a
        du, dv = z[pick[:, 1]] - z[pick[:, 0]], z[pick[:, 2]] - z[pick[:, 0]]
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        # Three readings in a row, or in one corner, say nothing of the tilt.
        ok = np.abs(det) > 0.02 * span * span
        with np.errstate(divide="ignore", invalid="ignore"):
            gx = (du * v[:, 1] - dv * u[:, 1]) / det
            gy = (dv * u[:, 0] - du * v[:, 0]) / det
        ok &= np.isfinite(gx) & np.isfinite(gy)
        ok[ok] = np.hypot(gx[ok], gy[ok]) <= max_grade
        gx, gy = gx[ok], gy[ok]
        c0 = z[pick[ok, 0]] - gx * a[ok, 0] - gy * a[ok, 1]
    level = z[rng.integers(0, n, size=max(tries // 3, 8))]
    gx = np.concatenate([gx, np.zeros(len(level))])
    gy = np.concatenate([gy, np.zeros(len(level))])
    c0 = np.concatenate([c0, level])

    off = z[None, :] - (c0[:, None] + gx[:, None] * p[None, :, 0] + gy[:, None] * p[None, :, 1])
    on = np.abs(off) <= inlier_m
    score = on.sum(axis=1) - UNDER_WEIGHT * (off < -UNDER_M).sum(axis=1)
    best = int(np.argmax(score))
    grad = np.array([gx[best], gy[best]])
    height = float(c0[best])
    keep = on[best]
    if keep.sum() < 3:
        return None
    if max_grade > 0:
        for _ in range(2):
            matrix = np.column_stack([p[keep], np.ones(int(keep.sum()))])
            found, *_ = np.linalg.lstsq(matrix, z[keep], rcond=None)
            if np.hypot(found[0], found[1]) > max_grade:
                break
            again = np.abs(z - (found[2] + p @ found[:2])) <= inlier_m
            if again.sum() < 3:
                break
            grad, height, keep = found[:2], float(found[2]), again
    if float(np.hypot(*grad)) * span < LEVEL_RISE_M:
        grad = np.zeros(2)
        height = float(np.median(z[keep]))
        keep = np.abs(z - height) <= inlier_m
        if keep.sum() < 3:
            return None
    return Fit(centre, np.asarray(grad, dtype=np.float64), height, float(keep.sum()) / n,
               int(keep.sum()))


@dataclass
class Piece:
    """One part of a deck, or one raised part with no deck under it."""

    polygon: object
    stair: bool = False
    on_deck: bool = True
    depth: int = 0
    # Its top is ``c + grad . (xy - centre)``, NAP; None until something says.
    centre: np.ndarray = field(default_factory=lambda: np.zeros(2))
    grad: np.ndarray = field(default_factory=lambda: np.zeros(2))
    c: float | None = None
    source: str = ""
    fit: Fit | None = None
    # A flight of steps: which way it climbs, from where to where, its treads.
    flight: dict | None = None
    built: bool = True

    @property
    def known(self) -> bool:
        return self.flight is not None or (not self.stair and self.c is not None)

    def level(self, height: float, source: str) -> None:
        self.centre = np.asarray(self.polygon.centroid.coords[0], dtype=np.float64)
        self.grad = np.zeros(2)
        self.c = float(height)
        self.source = source

    def plane(self, x, y):
        """The top, as planned. A flight's is the line through its treads,
        for a railing to run along."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if self.flight is not None:
            f = self.flight
            t = (x * f["direction"][0] + y * f["direction"][1] - f["s0"]) / max(
                f["s1"] - f["s0"], 1e-9
            )
            return f["z_low"] + f["rise"] * np.clip(t + 0.5 / f["risers"], 0.0, 1.0)
        return self.c + self.grad[0] * (x - self.centre[0]) + self.grad[1] * (y - self.centre[1])

    def joins(self, points):
        """The height another piece meets this one at, along the edge they
        share; NaN where this one has none to give. A flight gives its foot
        and its head, and nothing along its sides."""
        points = np.asarray(points, dtype=np.float64)
        if self.flight is not None:
            f = self.flight
            t = (points @ f["direction"] - f["s0"]) / max(f["s1"] - f["s0"], 1e-9)
            z = np.full(len(points), np.nan)
            z[t <= 0.15] = f["z_low"]
            z[t >= 0.85] = f["z_low"] + f["rise"]
            return z
        if self.stair or self.c is None:
            return np.full(len(points), np.nan)
        return self.plane(points[:, 0], points[:, 1])


class Shelter:
    """What stands over the decks: outlines, and what of a piece they hide."""

    def __init__(self, geometries=()):
        import shapely

        parts = [p for geometry in geometries for p in _polygons(geometry)]
        self.parts = np.array(parts, dtype=object)
        self.tree = shapely.STRtree(self.parts) if len(parts) else None

    def __len__(self) -> int:
        return len(self.parts)

    def over(self, geometry):
        """Everything over `geometry`, as one outline; None for nothing."""
        import shapely

        if self.tree is None or geometry is None or geometry.is_empty:
            return None
        hits = self.tree.query(geometry, predicate="intersects")
        if not len(hits):
            return None
        return shapely.union_all(self.parts[np.sort(hits)])

    def hides(self, geometry, x, y) -> np.ndarray:
        import shapely

        over = self.over(geometry)
        if over is None:
            return np.zeros(len(x), dtype=bool)
        return shapely.contains_xy(over, x, y)

    def cut_from(self, geometry):
        """`geometry` less what stands over it."""
        over = self.over(geometry)
        return geometry if over is None else geometry.difference(over)

    def share_of(self, geometry) -> float:
        over = self.over(geometry)
        if over is None or geometry.area <= 0:
            return 0.0
        return float(geometry.intersection(over).area / geometry.area)


def _polygons(geometry, min_area: float = 0.0) -> list:
    """The polygons in any geometry, valid, outlines anticlockwise."""
    import shapely

    if geometry is None or geometry.is_empty:
        return []
    out = []
    for part in shapely.get_parts(shapely.make_valid(geometry)):
        if part.geom_type == "Polygon":
            if part.area > min_area:
                out.append(shapely.orient_polygons(part))
        elif part.geom_type in ("MultiPolygon", "GeometryCollection"):
            out.extend(_polygons(part, min_area))
    return out


def _samples(polygon, spacing: float = 0.5, limit: int = 3000) -> np.ndarray:
    """A grid of points inside a polygon, off its edge (`EDGE_M`)."""
    import shapely

    inner = polygon.buffer(-EDGE_M)
    if inner.is_empty or inner.area < 0.25 * polygon.area:
        inner = polygon
    step = max(spacing, float(np.sqrt(inner.area / limit)))
    x0, y0, x1, y1 = inner.bounds
    gx, gy = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    gx, gy = gx.ravel(), gy.ravel()
    if not len(gx):
        return np.zeros((0, 2))
    inside = shapely.contains_xy(inner, gx, gy)
    return np.column_stack([gx[inside], gy[inside]])


def _readings(polygon, dsm_at, shelter):
    """Where the surface model saw a piece in the open air: the points, what
    it read there, and the share of the piece that is."""
    from .structures import MAX_DECK_NAP, MIN_DECK_NAP

    points = _samples(polygon)
    if not len(points):
        return points, np.zeros(0), 0.0
    keep = np.ones(len(points), dtype=bool)
    if shelter is not None and len(shelter):
        keep &= ~shelter.hides(polygon, points[:, 0], points[:, 1])
    z = np.full(len(points), np.nan)
    if keep.any():
        z[keep] = np.asarray(dsm_at(points[keep, 0], points[keep, 1]), dtype=np.float64)
    ok = np.isfinite(z) & (z > MIN_DECK_NAP) & (z < MAX_DECK_NAP)
    return points[ok], z[ok], float(ok.sum()) / len(points)


def _seed(polygon) -> int:
    """The same picks for the same piece, run after run."""
    centre = polygon.centroid
    return int(abs(centre.x) * 10.0 + abs(centre.y) * 1000.0) % (2 ** 32)


def _plane_misfit(points, z) -> float:
    """How far readings lie from the one plane through them, all told."""
    design = np.column_stack([points, np.ones(len(z))])
    coefficients, *_ = np.linalg.lstsq(design, z, rcond=None)
    return float(np.abs(design @ coefficients - z).sum())


def _halves(polygon, points=None, z=None) -> list:
    """A polygon cut in two where its readings (`points`, `z`) bend: along
    the straight line that leaves each side best fitted by one plane. The
    Jaarbeursplein, a square and a ramp down to the street in one BGT
    footpath, cut at its middle, took a plane under the square in the half
    with the ramp. With too few readings, across its long side at its middle.
    """
    import shapely

    from .stairs import long_axis

    axis, _ = long_axis(polygon)
    centre = np.asarray(polygon.centroid.coords[0])
    normal, at = axis, 0.0
    if points is not None and len(z) >= 2 * MIN_READINGS:
        points = np.asarray(points, dtype=np.float64)[:, :2] - centre
        z = np.asarray(z, dtype=np.float64)
        best = None
        for angle in np.radians(np.arange(0.0, 180.0, 22.5)):
            direction = np.array([np.cos(angle), np.sin(angle)])
            s = points @ direction
            for t in np.quantile(s, np.arange(0.1, 0.91, 0.1)):
                side = s < t
                if min(side.sum(), (~side).sum()) < MIN_READINGS:
                    continue
                misfit = _plane_misfit(points[side], z[side]) + _plane_misfit(points[~side], z[~side])
                if best is None or misfit < best[0]:
                    # Halfway between the readings either side of it.
                    best = (misfit, direction, 0.5 * float(s[side].max() + s[~side].min()))
        if best is not None:
            _, normal, at = best
    along = np.array([-normal[1], normal[0]])
    x0, y0, x1, y1 = polygon.bounds
    far = float(np.hypot(x1 - x0, y1 - y0)) + 10.0
    start = centre + normal * at
    one = shapely.Polygon([
        start - along * far, start + along * far,
        start + along * far + normal * far, start - along * far + normal * far,
    ])
    return _polygons(polygon.intersection(one), MIN_PIECE_M2) + _polygons(
        polygon.difference(one), MIN_PIECE_M2
    )


def _links(pieces, reach: float = 0.05, min_m: float = 0.4) -> dict:
    """Which pieces touch: ``{i: [(j, points along the edge they share)]}``.

    Not two that lie over one another, a footbridge and the square under it.
    """
    import shapely

    links: dict[int, list] = {i: [] for i in range(len(pieces))}
    if len(pieces) < 2:
        return links
    outlines = np.array([p.polygon for p in pieces], dtype=object)
    tree = shapely.STRtree(outlines)
    first, second = tree.query(outlines, predicate="dwithin", distance=reach)
    for i, j in zip(first.tolist(), second.tolist()):
        if i >= j:
            continue
        a, b = outlines[i], outlines[j]
        if a.intersection(b).area > 0.2 * min(a.area, b.area):
            continue
        shared = a.boundary.intersection(b.buffer(reach))
        if shared.is_empty or shared.length < min_m:
            continue
        points = shapely.get_coordinates(shapely.segmentize(shared, 1.0))
        if len(points):
            links[i].append((j, points))
            links[j].append((i, points))
    return links


def _beside(index: int, pieces, links) -> np.ndarray | None:
    """What a piece touches, ``(n, 3)`` along the edges they share: the
    largest stretch of its outline that is at one height. A piece between the
    hall's floor and the street takes the one it lies along, not the middle
    of the two."""
    seen = []
    for other, points in links[index]:
        z = pieces[other].joins(points)
        there = np.isfinite(z)
        seen.append(np.column_stack([points[there], z[there]]))
    if not seen:
        return None
    seen = np.concatenate(seen)
    if not len(seen):
        return None
    seen = seen[np.argsort(seen[:, 2], kind="stable")]
    groups = np.split(seen, np.flatnonzero(np.diff(seen[:, 2]) > STEP_M) + 1)
    return max(groups, key=len)


def _lies_along(polygon, beside: np.ndarray) -> bool:
    """Whether a piece is a strip along what it touches (`STRIP_M`)."""
    import shapely

    from .stairs import long_axis

    axis, _ = long_axis(polygon)
    length = float(np.ptp(shapely.get_coordinates(polygon) @ axis))
    width = polygon.area / max(length, 1e-9)
    return (
        width <= STRIP_M and length >= STRIP_LONG * width
        and float(np.ptp(beside[:, :2] @ axis)) >= STRIP_ALONG * length
    )


def _settle(pieces, links) -> int:
    """Every piece nothing measured, from what it touches; and on from those."""
    done = 0
    changed = True
    while changed:
        changed = False
        for index, piece in enumerate(pieces):
            if piece.stair or piece.c is not None:
                continue
            beside = _beside(index, pieces, links)
            if beside is None:
                continue
            piece.level(float(beside[:, 2].mean()), "neighbours")
            if _lies_along(piece.polygon, beside):
                piece.centre, piece.grad, piece.c = _plane_through(beside)
            changed = True
            done += 1
    return done


def _one_level(pieces, links) -> int:
    """Level pieces that touch and are within `SAME_LEVEL_M`: one level, the
    mean by area. Each was read on its own, and two halves of one square a
    centimetre apart are a hairline step right across it."""
    level = [
        i for i, p in enumerate(pieces)
        if p.built and not p.stair and p.c is not None and not p.grad.any()
    ]
    if len(level) < 2:
        return 0
    parent = {i: i for i in level}
    area = {i: float(pieces[i].polygon.area) for i in level}
    mean = {i: float(pieces[i].c) for i in level}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = sorted(
        (abs(mean[i] - mean[j]), i, j)
        for i in level for j, _ in links[i] if j in parent and i < j
    )
    for _, i, j in pairs:
        a, b = root(i), root(j)
        if a == b or abs(mean[a] - mean[b]) >= SAME_LEVEL_M:
            continue
        mean[a] = (mean[a] * area[a] + mean[b] * area[b]) / (area[a] + area[b])
        area[a] += area[b]
        parent[b] = a
    moved = 0
    for i in level:
        height = mean[root(i)]
        if abs(height - pieces[i].c) > 1e-9:
            pieces[i].c = height
            moved += 1
    return moved


def _stair_ends(polygon, direction, walk_at, ground_at, fit):
    """A flight's height at its foot and at its head, going `direction`, and
    what each was read off: ``((low, kind), (high, kind))``.

    `fit` is the flight's own plane where the survey read one. An end is the
    deck or landing just past it ("piece"), if that agrees with the flight's
    own reading (`STAIR_AGREE_M`); else the ground there, if the flight comes
    down to it (`LANDS_M`); else the flight's own reading ("own"): a landing
    in the air that is no piece here. With no reading of its own it takes
    the piece or the ground as they come.
    """
    coords = np.asarray(polygon.exterior.coords)[:, :2]
    s = coords @ direction
    agree = STAIR_AGREE_M
    if fit is not None:
        agree = max(agree, STAIR_AGREE_SHARE * abs(float(fit.grad @ direction)) * float(np.ptp(s)))

    def read(points, outward):
        middle = points.mean(axis=0)
        own = float(fit.at(middle[0], middle[1])) if fit is not None else None
        for reach in (0.7, 0.3):
            at = points + outward * reach
            z = np.asarray(walk_at(at[:, 0], at[:, 1]), dtype=np.float64)
            if np.isfinite(z).any():
                beside = float(np.nanmedian(z))
                if own is None or abs(beside - own) <= agree:
                    return beside, "piece"
                break
        at = points + outward * 0.7
        ground = np.asarray(ground_at(at[:, 0], at[:, 1]), dtype=np.float64)
        ground = float(np.nanmedian(ground)) if np.isfinite(ground).any() else None
        if own is None:
            return None if ground is None else (ground, "ground")
        if ground is not None and own <= ground + LANDS_M:
            return ground, "ground"
        return own, "own"

    low = read(coords[s <= s.min() + 0.6], -direction)
    high = read(coords[s >= s.max() - 0.6], direction)
    if low is None or high is None:
        return None
    return low, high


def _plan_flight(piece: Piece, walk_at, ground_at) -> str:
    """Cut one flight of steps into treads; says what became of it."""
    from .stairs import MAX_STEEPNESS, MIN_RISE_M, MIN_RUN_M, cut_flight, long_axis

    polygon = piece.polygon
    axis, _ = long_axis(polygon)
    across = np.array([-axis[1], axis[0]])
    squared = (axis, -axis, across, -across)
    fit = piece.fit
    if not (
        fit is not None and fit.share >= STAIR_FIT_SHARE and fit.count >= MIN_READINGS
        and float(np.hypot(*fit.grad)) >= STAIR_MIN_GRADE
    ):
        fit = None
    if fit is not None:
        # The survey says which way it climbs; the outline says exactly. A
        # flight's treads are square to its sides, and a plane through a few
        # dozen cells is a few degrees off.
        uphill = fit.grad / np.hypot(*fit.grad)
        nearest = max(squared, key=lambda d: float(d @ uphill))
        options = [nearest if float(nearest @ uphill) >= 0.8 else uphill]
    else:
        options = list(squared)
    best = None
    for direction in options:
        ends = _stair_ends(polygon, direction, walk_at, ground_at, fit)
        if ends is None:
            continue
        if best is None or ends[1][0] - ends[0][0] > best[1][0] - best[0][0]:
            best = (ends[0], ends[1], direction)
    if best is None:
        return "left out"
    (z_low, foot), (z_high, head), direction = best
    rise = z_high - z_low
    if rise < MIN_RISE_M:
        # Drawn as steps, and level between what it joins: a landing.
        piece.stair = False
        piece.level(0.5 * (z_low + z_high), "landing")
        return "landing"
    s = np.asarray(polygon.exterior.coords)[:, :2] @ direction
    run = float(s.max() - s.min())
    if rise > STAIR_MAX_RISE_M or run < MIN_RUN_M or rise > MAX_STEEPNESS * run:
        return "left out"
    if fit is None and "piece" not in (foot, head) and rise < STAIR_GROUND_GRADE * run:
        return "left out"
    treads, risers = cut_flight(polygon, direction, z_low, rise)
    if not treads:
        return "left out"
    piece.flight = {
        "direction": np.asarray(direction, dtype=np.float64),
        "s0": float(s.min()), "s1": float(s.max()),
        "z_low": float(z_low), "rise": float(rise), "risers": int(risers), "treads": treads,
    }
    piece.source = "stairs"
    return "flight"


class _Lookup:
    """The tops of some pieces at any point; NaN off them all."""

    def __init__(self, pieces, top_of):
        import shapely

        self.pieces = list(pieces)
        self.top_of = top_of
        self.tree = (
            shapely.STRtree(np.array([p.polygon for p in self.pieces], dtype=object))
            if self.pieces else None
        )

    def at(self, x, y, reach: float = 0.0):
        import shapely

        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        shape = x.shape
        x, y = x.ravel(), y.ravel()
        out = np.full(len(x), np.nan)
        if self.tree is None or not len(x):
            return out.reshape(shape)
        points = shapely.points(x, y)

        def fill(which, hit_point, hit_piece):
            for index in np.unique(hit_piece):
                mine = which[hit_point[hit_piece == index]]
                np.fmax.at(out, mine, self.top_of(self.pieces[int(index)], x[mine], y[mine]))

        hit_point, hit_piece = self.tree.query(points, predicate="intersects")
        fill(np.arange(len(x)), hit_point, hit_piece)
        if reach > 0:
            # Only a point on no piece looks beside it: a railing along the
            # lower of two decks does not step up onto the higher.
            off = np.flatnonzero(~np.isfinite(out))
            if len(off):
                hit_point, hit_piece = self.tree.query(
                    points[off], predicate="dwithin", distance=reach
                )
                fill(off, hit_point, hit_piece)
        return out.reshape(shape)


class RaisedPlan:
    """Every piece's top, and the slabs and steps they make (`plan_raised`)."""

    def __init__(self, ground_at=None):
        self.pieces: list[Piece] = []
        self.ground_at = ground_at
        self.counts: dict[str, int] = {}
        self._built: list[Piece] = []
        self._lookup = _Lookup([], self.top_of)

    def __len__(self) -> int:
        return len(self._built)

    def seal(self) -> None:
        self._built = [p for p in self.pieces if p.built and p.known]
        self._lookup = _Lookup(self._built, self.top_of)

    @property
    def built(self) -> list[Piece]:
        return self._built

    def top_of(self, piece: Piece, x, y):
        """One piece's top: its plane, or the ground where that is higher.

        A part of a deck is often a whole approach, and the ground climbs to
        meet the deck at its abutment (`structures.deck_corner_heights`).
        """
        z = np.asarray(piece.plane(x, y), dtype=np.float64)
        if piece.flight is None and self.ground_at is not None:
            ground = np.asarray(self.ground_at(x, y), dtype=np.float64).reshape(np.shape(z))
            z = np.where(np.isfinite(ground), np.fmax(z, ground), z)
        return z

    def _lipped(self, piece: Piece) -> list:
        """A piece's outline, as one polygon or, where the ground holds up the
        edge of one that carries track, cut `LIP_M` in from there."""
        import shapely

        if piece.source != "track" or self.ground_at is None:
            return [piece.polygon]
        held = []
        for polygon in _polygons(piece.polygon):
            for ring in (polygon.exterior, *polygon.interiors):
                xy = shapely.get_coordinates(shapely.segmentize(ring, LIP_M))
                up = self.top_of(piece, *xy.T) > piece.plane(*xy.T) + LIP_OFF_M
                edges = np.stack([xy[:-1], xy[1:]], axis=1)[up[:-1] & up[1:]]
                held.extend(shapely.linestrings(edges))
        if not held:
            return [piece.polygon]
        lip = shapely.line_merge(shapely.union_all(held)).buffer(LIP_M, cap_style="square", join_style="mitre")
        parts = [*_polygons(piece.polygon.intersection(lip)), *_polygons(piece.polygon.difference(lip))]
        return [p for p in parts if p.area > 1e-4] or [piece.polygon]

    def top(self, x, y, reach: float = 0.0):
        """The top of whatever is built at each point, NaN where nothing is;
        the highest where two lie over each other. `reach`: how far outside
        every outline still counts as on one."""
        return self._lookup.at(x, y, reach)

    def outline(self):
        """Everything built, as one geometry; None for nothing."""
        import shapely

        if not self._built:
            return None
        return shapely.union_all(np.array([p.polygon for p in self._built], dtype=object))

    def stats(self) -> dict:
        return {key: int(value) for key, value in sorted(self.counts.items()) if value}

    # ---- geometry ---------------------------------------------------------
    def geometry(self, thickness: float, lift: float, beyond=None) -> list:
        """``[(triangles, "deck" | "stairs")]``: every piece as a slab
        `thickness` deep with its top `lift` up, every flight as its treads.

        The corners two pieces share are one point where their tops are
        within `WELD_M` (they are fitted apart, and two planes do not meet
        along a line by themselves); the side between two pieces welded at
        both ends of it is left out, a wall inside the deck. Any other side
        is a face: the deck's edge, or a step, and at a step it reaches down
        to the lower piece. `beyond(x, y)` is the top of what else is there,
        the decks over water, NaN off them.
        """
        import mapbox_earcut
        import shapely

        from .structures import _facing_up, extrude_ring

        built = self._built
        decks: list[np.ndarray] = []
        steps: list[np.ndarray] = []
        slabs = [(i, p) for i, p in enumerate(built) if p.flight is None]
        if slabs:
            # Every corner on a millimetre grid, and every outline snapped to
            # them: a corner of one piece on the side of another becomes a
            # corner of both, or the side would cut straight under it.
            shapes = {index: self._lipped(piece) for index, piece in slabs}
            nodes = np.unique(np.round(np.vstack([
                shapely.get_coordinates(shapes.get(i, p.polygon)) for i, p in enumerate(built)
            ]), 3), axis=0)
            table: dict[tuple, dict[int, float]] = {}
            outlines = []
            for index, piece in slabs:
                x0, y0, x1, y1 = piece.polygon.bounds
                near = nodes[
                    (nodes[:, 0] >= x0 - 1.0) & (nodes[:, 0] <= x1 + 1.0)
                    & (nodes[:, 1] >= y0 - 1.0) & (nodes[:, 1] <= y1 + 1.0)
                ]
                near = shapely.multipoints(near)
                snapped = [q for p in shapes[index] for q in _polygons(shapely.snap(p, near, SNAP_M))]
                mine = []
                for polygon in snapped or [piece.polygon]:
                    rings = [np.asarray(polygon.exterior.coords)[:-1, :2]]
                    rings += [np.asarray(r.coords)[:-1, :2] for r in polygon.interiors]
                    rings = [r for r in rings if len(r) >= 3]
                    if not rings:
                        continue
                    flat = np.round(np.vstack(rings), 3)
                    z = np.asarray(self.top_of(piece, flat[:, 0], flat[:, 1]), dtype=np.float64)
                    keys = [(float(x), float(y)) for x, y in flat]
                    for key, height in zip(keys, z):
                        table.setdefault(key, {})[index] = float(height)
                    mine.append((rings, flat, keys))
                outlines.append(mine)
            welded = 0
            for heights in table.values():
                if len(heights) < 2:
                    continue
                read = dict(heights)
                order = sorted(read, key=read.get)
                groups = [[order[0]]]
                for name in order[1:]:
                    if read[name] - read[groups[-1][-1]] <= WELD_M:
                        groups[-1].append(name)
                    else:
                        groups.append([name])
                for group in groups:
                    if len(group) > 1:
                        height = float(np.mean([read[name] for name in group]))
                        for name in group:
                            heights[name] = height
                        welded += 1
            self.counts["corners_welded"] = welded

            for (index, _piece), mine in zip(slabs, outlines):
                for rings, flat, keys in mine:
                    z = np.array([table[key][index] for key in keys])
                    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
                    try:
                        corners = np.asarray(
                            mapbox_earcut.triangulate_float64(flat, ends), dtype=np.int64
                        ).reshape(-1, 3)
                    except Exception:  # noqa: BLE001 - one bad outline is not fatal
                        continue
                    if not len(corners):
                        continue
                    top = _facing_up(np.dstack([flat[corners], z[corners][:, :, None]]))
                    top[:, :, 2] += lift
                    decks.append(top)
                    if thickness <= 0:
                        continue
                    under = top[:, ::-1].copy()
                    under[:, :, 2] -= thickness
                    decks.append(under)
                    start = 0
                    for ring in rings:
                        n = len(ring)
                        here = np.arange(start, start + n)
                        there = np.roll(here, -1)
                        start += n
                        a, b = flat[here], flat[there]
                        step = b - a
                        length = np.hypot(step[:, 0], step[:, 1])
                        real = length > 1e-6
                        outward = np.column_stack([step[:, 1], -step[:, 0]]) / np.maximum(
                            length, 1e-9
                        )[:, None]
                        probe = 0.5 * (a + b) + outward * PROBE_M
                        closed = np.zeros(n, dtype=bool)
                        hit_edge, hit_piece = self._lookup.tree.query(
                            shapely.points(probe), predicate="intersects"
                        )
                        for edge, other in zip(hit_edge.tolist(), hit_piece.tolist()):
                            if other == index:
                                # Where a lip is cut off, inside the deck.
                                closed[edge] |= len(shapes[index]) > 1
                                continue
                            za = table[keys[here[edge]]].get(other)
                            zb = table[keys[there[edge]]].get(other)
                            if (
                                za is not None and zb is not None
                                and abs(za - z[here[edge]]) < 1e-6
                                and abs(zb - z[there[edge]]) < 1e-6
                            ):
                                closed[edge] = True
                        beside = np.asarray(self.top(probe[:, 0], probe[:, 1]), dtype=np.float64)
                        if beyond is not None:
                            beside = np.fmax(
                                beside,
                                np.asarray(beyond(probe[:, 0], probe[:, 1]), dtype=np.float64),
                            )
                        za, zb = z[here], z[there]
                        low_a, low_b = za - thickness, zb - thickness
                        floor = np.minimum(low_a, low_b)
                        step_down = np.isfinite(beside) & (beside < floor) & (
                            beside >= floor - SKIRT_MAX_M
                        )
                        low_a = np.where(step_down, beside, low_a)
                        low_b = np.where(step_down, beside, low_b)
                        keep = real & ~closed
                        if keep.any():
                            decks.append(_faces(
                                a[keep], b[keep], za[keep] + lift, zb[keep] + lift,
                                low_a[keep] + lift, low_b[keep] + lift,
                            ))

        for piece in built:
            flight = piece.flight
            if flight is None:
                continue
            riser = flight["rise"] / flight["risers"]
            for rings, height in flight["treads"]:
                # Each tread a block down past the one below it: together a
                # slab on the slope, stepped on top and underneath.
                top_z = float(height) + lift
                low_z = float(height) - riser - STAIR_SLAB_M
                open_rings = [np.asarray(r, dtype=np.float64)[:-1, :2] for r in rings]
                open_rings = [r for r in open_rings if len(r) >= 3]
                if not open_rings:
                    continue
                flat = np.vstack(open_rings)
                ends = np.cumsum([len(r) for r in open_rings]).astype(np.uint32)
                try:
                    corners = np.asarray(
                        mapbox_earcut.triangulate_float64(flat, ends), dtype=np.int64
                    ).reshape(-1, 3)
                except Exception:  # noqa: BLE001
                    continue
                if not len(corners):
                    continue
                top = _facing_up(np.dstack([flat[corners], np.full((len(corners), 3, 1), top_z)]))
                under = top[:, ::-1].copy()
                under[:, :, 2] = low_z
                steps.extend([top, under])
                for ring in rings:
                    steps.append(extrude_ring(np.asarray(ring, dtype=np.float64), top_z, low_z))

        out = []
        if decks:
            out.append((np.concatenate(decks), "deck"))
        if steps:
            out.append((np.concatenate(steps), "stairs"))
        return out


def _faces(a, b, top_a, top_b, low_a, low_b) -> np.ndarray:
    """Upright faces from edge a-b, each looking to the right of a to b:
    outwards, for an outline wound anticlockwise."""
    lower_a = np.column_stack([a, low_a])
    lower_b = np.column_stack([b, low_b])
    upper_a = np.column_stack([a, top_a])
    upper_b = np.column_stack([b, top_b])
    return np.concatenate([
        np.stack([lower_a, lower_b, upper_b], axis=1),
        np.stack([lower_a, upper_b, upper_a], axis=1),
    ])


def _plane_through(points: np.ndarray):
    """The plane through the beds of the track on a piece, or through what a
    strip lies along, ``(centre, grad, c)``: a least-squares fit, held level
    across where the points hardly span it (one track)."""
    centre = points[:, :2].mean(axis=0)
    d = points[:, :2] - centre
    a = d.T @ d + np.eye(2) * 1e-2 * len(points)
    mean = float(points[:, 2].mean())
    grad = np.linalg.solve(a, d.T @ (points[:, 2] - mean))
    return centre, grad, mean


def plan_raised(decks, parts, *, ground_at, dsm_at, shelter: Shelter | None = None,
                fallback=None, beds=None) -> RaisedPlan:
    """The top of every deck over land and of everything raised on or beside
    one (see the module).

    `decks`: the decks' outlines. `parts`: ``(outline, functie)`` of every
    road, path and square the BGT has above the ground; a `functie` with
    "trap" in it is a flight of steps. Both with whatever a building's roof
    covers already cut away. `dsm_at(x, y)` is the surface model, `ground_at`
    the ground as drawn. `shelter` is what stands over the decks that is not
    a building: awnings and canopies, under which the survey saw them and not
    the deck.

    `fallback(outline, last)` gives ``(height, source)`` for a piece on a
    deck that nothing here could read, or None: the deck's own reading as a
    whole, and with `last` a guess. `beds(outline)` gives the ground under
    the ballast of the track across a piece, ``(n, 3)``
    (`TrackProfiles.bed_points`).
    """
    import shapely

    from .layered import is_stair

    plan = RaisedPlan(ground_at)
    counts = plan.counts

    def count(name: str, by: int = 1) -> None:
        counts[name] = counts.get(name, 0) + by

    deck_outlines = [p for deck in decks for p in _polygons(deck, MIN_PIECE_M2)]
    on_decks = (
        shapely.union_all(np.array(deck_outlines, dtype=object)) if deck_outlines else None
    )
    todo: list[Piece] = []
    walked = []
    for geometry, functie in parts:
        for polygon in _polygons(geometry, MIN_PIECE_M2):
            share = 0.0
            if on_decks is not None:
                share = float(polygon.intersection(on_decks).area / polygon.area)
            todo.append(Piece(polygon, stair=is_stair(functie), on_deck=share >= 0.5))
            walked.append(polygon)
    if on_decks is not None:
        bare = on_decks
        if walked:
            bare = on_decks.difference(shapely.union_all(np.array(walked, dtype=object)))
        for polygon in _polygons(bare, MIN_PIECE_M2):
            if not polygon.buffer(-SLIVER_M).is_empty:
                todo.append(Piece(polygon, on_deck=True))
    if not todo:
        plan.seal()
        return plan

    # ---- each piece's own reading -----------------------------------------
    pieces: list[Piece] = []
    todo.reverse()
    while todo:
        piece = todo.pop()
        points, z, seen = _readings(piece.polygon, dsm_at, shelter)
        carried = beds(piece.polygon) if beds is not None else ()
        if len(carried) >= MIN_BED_POINTS:
            centre, grad, c = _plane_through(carried)
            # Beds a metre over the lowest the survey saw on the piece were
            # read off a train standing on it: the floor under it is the deck.
            if len(z) < MIN_READINGS or c - float(np.percentile(z, 5)) < TRAIN_M:
                off = carried[:, 2] - (c + (carried[:, :2] - centre) @ grad)
                if (
                    float(np.abs(off).max()) > BED_OFF_M
                    and piece.depth < SPLIT_DEPTH and piece.polygon.area >= SPLIT_MIN_M2
                ):
                    halves = _halves(piece.polygon, carried[:, :2], carried[:, 2])
                    if len(halves) >= 2:
                        count("cut_at_the_beds")
                        todo.extend(
                            Piece(half, on_deck=piece.on_deck, depth=piece.depth + 1)
                            for half in reversed(halves)
                        )
                        continue
                piece.centre, piece.grad, piece.c = centre, grad, c
                piece.source = "track"
                count("on_the_tracks")
                pieces.append(piece)
                continue
            count("beds_read_a_train")
        fit = None
        if len(z) >= MIN_READINGS:
            grade = STAIR_GRADE if piece.stair else (MAX_GRADE if seen >= TILT_SHARE else 0.0)
            fit = fit_plane(
                points, z, seed=_seed(piece.polygon), max_grade=grade,
                inlier_m=STAIR_INLIER_M if piece.stair else INLIER_M,
            )
        if (
            fit is not None and not piece.stair and fit.share < GOOD_FIT_SHARE
            and piece.depth < SPLIT_DEPTH and piece.polygon.area >= SPLIT_MIN_M2
        ):
            halves = _halves(piece.polygon, points, z)
            if len(halves) >= 2:
                count("cut_in_two")
                todo.extend(
                    Piece(half, on_deck=piece.on_deck, depth=piece.depth + 1)
                    for half in reversed(halves)
                )
                continue
        piece.fit = fit
        if fit is not None and not piece.stair and fit.share >= MIN_FIT_SHARE:
            piece.centre, piece.grad, piece.c = fit.centre, fit.grad, fit.c
            piece.source = "measured"
        pieces.append(piece)
    plan.pieces = pieces
    links = _links(pieces)
    _settle(pieces, links)

    # ---- flights of steps, between what they join --------------------------
    walk = _Lookup(
        [p for p in pieces if not p.stair and p.c is not None], lambda p, x, y: p.plane(x, y)
    )
    for piece in pieces:
        if piece.stair:
            what = _plan_flight(piece, walk.at, ground_at)
            if what == "left out":
                piece.built = False
            count({"flight": "flights", "landing": "steps_that_are_level",
                   "left out": "flights_left_out"}[what])
    _settle(pieces, links)

    # ---- what nothing here could read --------------------------------------
    def unread():
        return [p for p in pieces if not p.stair and p.c is None]

    if fallback is not None:
        for piece in unread():
            got = fallback(piece.polygon, False) if piece.on_deck else None
            if got is not None:
                piece.level(got[0], got[1])
        _settle(pieces, links)
    known = [p for p in pieces if not p.stair and p.c is not None]
    if known and unread():
        tree = shapely.STRtree(np.array([p.polygon for p in known], dtype=object))
        for piece in unread():
            nearest = tree.query_nearest(piece.polygon, max_distance=NEAR_M)
            if len(nearest):
                other = known[int(nearest[0])]
                at = shapely.shortest_line(piece.polygon, other.polygon).coords[-1]
                piece.level(float(other.plane(at[0], at[1])), "nearest")
    for piece in unread():
        got = fallback(piece.polygon, True) if (fallback is not None and piece.on_deck) else None
        if got is not None:
            piece.level(got[0], got[1])
        else:
            piece.built = False
            count("without_a_height")

    # ---- a raised part with no deck under it, on the ground -----------------
    for piece in pieces:
        if piece.on_deck or not piece.built or piece.stair or piece.c is None:
            continue
        points = _samples(piece.polygon, limit=200)
        if not len(points):
            points = np.asarray(piece.polygon.representative_point().coords)
        ground = np.asarray(ground_at(points[:, 0], points[:, 1]), dtype=np.float64)
        gap = piece.plane(points[:, 0], points[:, 1]) - ground
        if not np.isfinite(gap).any() or float(np.nanmedian(gap)) < OFF_GROUND_M:
            piece.built = False
            count("left_to_the_ground")

    count("made_one_level", _one_level(pieces, links))
    plan.seal()
    for piece in plan.built:
        if piece.flight is None:
            count({"measured": "measured", "neighbours": "from_what_they_touch",
                   "landing": "from_what_they_touch", "nearest": "from_the_nearest",
                   "part": "from_the_deck_as_a_whole", "guess": "guessed"}.get(
                       piece.source, "measured"))
    counts["pieces"] = len(plan.built)
    LOG.info(
        "decks over land: %d pieces -- %d measured, %d from what they touch, %d from their "
        "deck as a whole, %d from the nearest, %d guessed; %d flights of steps; %d cut in two",
        len(plan.built), counts.get("measured", 0), counts.get("from_what_they_touch", 0),
        counts.get("from_the_deck_as_a_whole", 0), counts.get("from_the_nearest", 0),
        counts.get("guessed", 0), counts.get("flights", 0),
        counts.get("cut_in_two", 0) + counts.get("cut_at_the_beds", 0),
    )
    return plan


__all__ = ["Fit", "Piece", "RaisedPlan", "Shelter", "fit_plane", "plan_raised"]
