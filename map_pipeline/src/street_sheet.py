"""The streets' heights: one springy sheet over every street, path and bridge.

The streets carry the model: a bridge, a quay, a flight of steps and the
ground beside all meet a street, so the streets' heights are settled first
and the rest is built to them. They used to come last, each BGT part fitted
for itself on ground already cut for the water, and the bridges read that
ground back, pits and all.

A spline is a thin ruler bent past the readings along a line. This is the
same in two dimensions: a thin sheet, laid on the BGT's travelled parts and
the bridges' decks, pulled to what the survey read and held back by how it
bends.

* **The plan says what is joined.** A node for every `CELL_M` square of every
  part, linked to the nodes beside it on the same part and on the parts it
  borders; a deck to the streets that run onto its ends. A street and the path
  under its bridge are two sheets, one over the other. Two parts whose heights
  disagree at their border (a street and the wharf below) are not linked.
* **Readings pull it**: the terrain model on the ground, the surface model's
  low end on a deck. One that stands off the sheet (a parked van) loses its
  say.
* **Fixed heights hold it** (`Fixed`): a tunnel's floor at its mouth, the
  tracks' bed at a level crossing. And a street over a tunnel keeps off its
  roof.
* **Where nothing was read it runs straight** from what was read on one side
  to the other (`STRAIGHT_M`), never down to the canal beside it.

Every later step asks this one sheet: the grid (`lay_grid`), the ground's mesh
(`seat_ground`) and the decks (`StreetSheet.top`), so a deck and the street
that meets it cannot disagree. Flights of steps are not on it: they run from
one street to another, and take their foot and head from those.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

LOG = logging.getLogger(__name__)

# The sheet's nodes are this far apart, and what lies beside what is read off
# a raster this fine: a retaining wall 0.3 m wide between two parts parts them.
CELL_M = 2.0
FINE_M = 0.25
# A wave in the readings this long is halved, a shorter one smoothed away. A
# speed hump is 5 to 8 m long and goes; the hump of a canal bridge stays.
SMOOTH_M = 14.0
# Where nothing was read the sheet pulls itself straight over this length.
STRAIGHT_M = 20.0
# How stiff the sheet's slopes are held to its heights; only large enough
# that the bending, not this, shapes the sheet.
SHEAR = 60.0
# The survey's points are this far apart, and kept this far in from a part's
# edge: a cell on the edge reads the kerb or the quay.
SAMPLE_M = 0.5
INSET_M = 0.3
# A node with fewer of them has not been read. And where the survey read less
# than this share of its square and those beside it on the same part, they are
# strays and pull at nothing: under the hall of Utrecht Centraal three points
# on the edge of the tram's lane read the ditch beside it, and with nothing
# else read there for 30 m they took the street down 2.5 m.
LEAST_POINTS = 3
STRAY_SHARE = 0.25
# On a deck the edge is half deck and half water.
DECK_INSET_M = 0.6
# Readings are weighed against the sheet at this scale (Cauchy). A van is 2 m
# off; the crest of a dike 0.3 m, which a finer scale threw out with the vans.
ROBUST_M = 0.25
PASSES = 5
# The net is cut in two until this few nodes are left (`_dissect`).
LEAF_NODES = 100
# What a square metre of readings counts for: the terrain model's, the
# surface model's on a deck, a fixed height, and the grid's own height where
# a piece of street has nothing else.
WEIGHT_GROUND = 1.0
WEIGHT_DECK = 0.4
WEIGHT_FIXED = 40.0
WEIGHT_FILL = 0.02
# A deck's reading: this percentile of the surface model in a node's square,
# as the rails read it, and none this far off the deck's level as a whole: a
# tree or a roof over it.
DECK_PERCENTILE = 25.0
DECK_OFF_M = 1.3
# Two nodes side by side that read more apart than this, and this much more
# for each metre between them, are two levels: not linked. Parts nothing read
# at their border are linked when the sheets fitted to each, carried on to
# the border, meet within `MEET_M`; a deck and its street within `END_MEET_M`,
# or `UNREAD_END_M` where one of the two has only the grid's height: a roof read
# for a deck is further over the street than that.
STEP_M = 0.25
STEP_GRADE = 0.25
# Between two parts less makes a step: the terraces at the water by the
# station, 0.4 m each, took the street above them down with them.
PART_STEP_M = 0.1
PART_STEP_GRADE = 0.15
# A patch of a street at another level than the rest is something standing on
# it when it is smaller than this: a lorry is 2.5 by 12 m.
PATCH_M2 = 35.0
# A road is drawn as one part because one can drive along it: inside it the
# survey's cliffs are another year's, the trench or the heap of the works it
# was built in. What it reads in a small patch beyond one is left out, and the
# road runs on over it; not where that would leave out this much of the part.
ROAD_LOST_SHARE = 0.5
# ... and the ground this near it, where the survey has it this far off the
# road: the verge and the grass between two lanes had the trench still.
WORKS_REACH_M = 8.0
WORKS_OFF_M = 0.5
# The ground nobody saw is stretched between what was seen until no node moves
# more than this in a pass, or this many passes (`_stretched`).
STRETCH_DONE_M = 0.0005
STRETCH_PASSES = 2000
MEET_M = 0.4
# ... and this where the two parts are apart along most of what was read.
MEET_APART_M = 0.12
# A piece with nothing read on it that comes out steeper than this between its
# neighbours is the bank between two levels, not a street from one to the
# other: it follows both and pulls at neither.
BANK_GRADE = 0.25
# A square this far off the middle of what was read on it has strayed.
STRAY_M = 0.25
END_MEET_M = 1.6
UNREAD_END_M = 2.5
# A point this far outside a part still reads its sheet: the ground's mesh
# may stray this far from the BGT's outline.
REACH_M = 0.9
# A deck is asked for further out: for what hangs on its side.
DECK_REACH_M = 2.5
# The height at a point is blended from the nodes within this of it.
BLEND_M = 3.2
# A corner of the ground where two sheets differ by more than this is where two
# levels meet, and what the survey reads this far round it says which is there.
DROP_M = 0.3
AROUND_M = 0.5
# Along a border this long where two parts lie this far apart in height the
# ground drops at a strip this wide, if no wall is drawn this near (`drops`).
# More than a step to sit on: at half a metre the terrace on the canal at
# Utrecht Centraal, five of those, dropped along a part of one and of another.
WALL_FALL_M = 0.75
WALL_LEAST_M = 0.5
WALL_WIDE_M = 0.3
WALL_NEAR_M = 0.3
# A flight of steps meets the street at a corner they share where the survey
# reads the flight this near the street's height.
STAIR_MEETS_M = 0.2


@dataclass
class Surface:
    """One part the sheet lies on: a BGT street part, or a deck."""

    shape: object  # shapely, RD
    level: int = 0  # 0 the ground's, 1 and up the decks'
    key: object = None  # the deck's, for `StreetSheet.has`
    # The kerb the survey read along a walkway: its readings are taken down by
    # it, for the kerb is drawn on the sheet afterwards.
    kerb_m: float = 0.0
    # Driven or cycled along from end to end: there is no cliff inside it.
    road: bool = False


@dataclass
class Fixed:
    """Heights known at points on the ground, never outvoted: of the street
    each point is on, not of one beside it. A rail bed behind its wall brought
    the path through the Noordertunnel up to the tracks."""

    xy: np.ndarray
    z: np.ndarray


def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A label per node: the same for two that links ``a[i]-b[i]`` join."""
    label = np.arange(n)
    while True:
        low = np.minimum(label[a], label[b])
        new = label.copy()
        np.minimum.at(new, label[a], low)
        np.minimum.at(new, label[b], low)
        while True:
            jump = new[new]
            if np.array_equal(jump, new):
                break
            new = jump
        if np.array_equal(new, label):
            return label
        label = new


def _group_median(values: np.ndarray, group: np.ndarray, n: int, share: float = 50.0) -> np.ndarray:
    """The percentile `share` of `values` in each of `n` groups; NaN for none."""
    out = np.full(n, np.nan)
    if not len(values):
        return out
    order = np.lexsort((values, group))
    g, v = group[order], values[order]
    first = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    count = np.diff(np.r_[first, len(g)])
    out[g[first]] = v[first + np.floor((count - 1) * share / 100.0 + 0.5).astype(np.int64)]
    return out


def _pits(patch, area, low, high, small):
    """Which patches are a pit: those with ground over them along every step
    round them, and then those that only looked down on such a one. `low` and
    `high` are the two nodes of each step, and only a `small` patch goes."""
    n = len(patch)
    low, high = patch[low], patch[high]
    gone = np.zeros(n, dtype=bool)
    while True:
        here = ~gone[low] & ~gone[high]
        under = np.bincount(low[here], minlength=n) > 0
        over = np.bincount(high[here], minlength=n) > 0
        new = small & under & ~over & ~gone
        if not new.any():
            return gone
        gone |= new


class _Net:
    """The sheet's nodes and links, and the equations of its shape.

    A node has a height and two slopes. Along each link the heights differ by
    the slopes' mean (`SHEAR`), the slopes by as little as may be (the
    bending), and each slope costs a little in itself (the straightening).
    """

    def __init__(self, xy, area, a, b, border):
        self.xy, self.area, self.a, self.b = xy, area, a, b
        self.d = xy[b] - xy[a]
        self.gap = np.maximum(np.hypot(*self.d.T), 0.25)
        self.conduct = np.clip(border / self.gap, 0.05, 4.0)
        self.bend = (SMOOTH_M / (2.0 * np.pi)) ** 4
        self.pull = self.bend / STRAIGHT_M ** 2

    def solve(self, on, readings) -> np.ndarray:
        """Heights and slopes ``(n, 3)`` with the links `on`, pulled to the
        readings ``(node, offset xy, z, weight)``."""
        n, size = len(self.xy), CELL_M
        a, b, d = self.a[on], self.b[on], self.d[on] / size
        shear, bend = SHEAR * self.conduct[on], self.bend * self.conduct[on] / size ** 2
        node, off, z, w = readings
        base = float(np.median(z))
        row = np.column_stack([np.ones(len(node)), off / size])
        own = np.zeros((n, 3, 3))
        right = np.zeros((n, 3))
        for i in range(3):
            right[:, i] = np.bincount(node, w * row[:, i] * (z - base), n)
            for j in range(i, 3):
                own[:, i, j] = own[:, j, i] = np.bincount(node, w * row[:, i] * row[:, j], n)
        pull = self.pull * self.area / size ** 2
        own[:, 1, 1] += pull
        own[:, 2, 2] += pull
        # A link's shear is (z_b - z_a - d . (g_a + g_b) / 2): its row on each end.
        half = 0.5 * d
        ra = np.column_stack([-np.ones(len(a)), -half])
        rb = np.column_stack([np.ones(len(a)), -half])
        for ends, r in ((a, ra), (b, rb)):
            for i in range(3):
                for j in range(3):
                    own[:, i, j] += np.bincount(ends, shear * r[:, i] * r[:, j], n)
                if i:
                    own[:, i, i] += np.bincount(ends, bend, n)
        own += 1e-9 * np.eye(3)
        # What an end does to the other: one 3 by 3 block a link.
        between = shear[:, None, None] * ra[:, :, None] * rb[:, None, :]
        between[:, 1, 1] -= bend
        between[:, 2, 2] -= bend
        u = _dissect(self.xy, own, right, a, b, between)
        return u / [1.0, size, size] + [base, 0.0, 0.0]


def _dissect(xy, own, right, a, b, between) -> np.ndarray:
    """The ``(n, 3)`` that solves the net's equations, exactly: `own` blocks on
    the nodes, `between` those of the links ``a[i]-b[i]``, `right` the
    readings' side.

    By cutting the net in two, and each half in two, down to `LEAF_NODES`: a
    street is a few nodes wide, so a cut leaves few with links across it. Each
    half is solved for those few, the halves joined, and so on up; then back
    down. A solver going round until it is near enough took hundreds of rounds
    to pass a height on along a street, and where to stop was a guess.
    """
    n = len(xy)
    outside = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    place, side = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    solved = []

    def wide(nodes):
        return (3 * nodes[:, None] + np.arange(3)).ravel()

    def part(nodes, links):
        """The equations left on the nodes of `nodes` with links out of it."""
        if len(nodes) <= LEAF_NODES:
            keep, inner = nodes, links
            matrix = np.zeros((3 * len(nodes), 3 * len(nodes)))
            k = wide(np.arange(len(nodes))).reshape(-1, 3)
            matrix[k[:, :, None], k[:, None, :]] = own[nodes]
            known = right[nodes].ravel()
        else:
            at = xy[nodes]
            order = nodes[np.argsort(at[:, int(np.argmax(np.ptp(at, axis=0)))], kind="stable")]
            low, high = order[:len(order) // 2], order[len(order) // 2:]
            side[low], side[high] = False, True
            one, two = side[a[links]], side[b[links]]
            inner = links[one != two]
            low, high = links[~one & ~two], links[one & two]
            first = part(order[:len(order) // 2], low)
            second = part(order[len(order) // 2:], high)
            keep = np.concatenate([first[0], second[0]])
            cut = len(first[2])
            matrix = np.zeros((cut + len(second[2]),) * 2)
            matrix[:cut, :cut], matrix[cut:, cut:] = first[1], second[1]
            known = np.concatenate([first[2], second[2]])
        place[keep] = np.arange(len(keep))
        i, j = wide(place[a[inner]]).reshape(-1, 3), wide(place[b[inner]]).reshape(-1, 3)
        matrix[i[:, :, None], j[:, None, :]] += between[inner]
        matrix[j[:, :, None], i[:, None, :]] += between[inner].transpose(0, 2, 1)
        np.subtract.at(outside, a[inner], 1)
        np.subtract.at(outside, b[inner], 1)
        open_ = outside[keep] > 0
        ready, rest = wide(np.flatnonzero(~open_)), wide(np.flatnonzero(open_))
        if len(ready):
            answer = np.linalg.solve(matrix[np.ix_(ready, ready)],
                                     np.column_stack([matrix[np.ix_(ready, rest)], known[ready]]))
            solved.append((keep[~open_], keep[open_], answer))
            across = matrix[np.ix_(rest, ready)]
            matrix = matrix[np.ix_(rest, rest)] - across @ answer[:, :-1]
            known = known[rest] - across @ answer[:, -1]
        return keep[open_], matrix, known

    part(np.arange(n), np.arange(len(a)))
    u = np.zeros((n, 3))
    for nodes, rest, answer in reversed(solved):
        u[nodes] = (answer[:, -1] - answer[:, :-1] @ u[rest].ravel()).reshape(-1, 3)
    return u


@dataclass
class StreetSheet:
    """The sheet as laid (`lay_streets`): ask it with `top`."""

    origin: tuple[float, float]
    nodes: dict  # level to the raster of node numbers, -1 off the sheet
    xy: np.ndarray
    shape: np.ndarray  # (n, 3): height and slopes
    area: np.ndarray
    part: np.ndarray  # (n,) index into `surfaces`
    surfaces: list
    read: np.ndarray  # (n,) whether the survey read anything on it
    works: np.ndarray | None = None  # (n,) whether what it read was left out as a trench or a heap
    apart: list = field(default_factory=list)  # pairs of `surfaces` on the ground not linked somewhere
    _first: np.ndarray = None
    _other: np.ndarray = None
    stats: dict = field(default_factory=dict)

    def has(self, key) -> bool:
        """Whether the deck `key` is part of the sheet."""
        return key in {s.key for s in self.surfaces if s.key is not None}

    def node_at(self, x, y, level: int = 0, reach: float = REACH_M, part: int | None = None) -> np.ndarray:
        """The node whose square each point is in, or the nearest within
        `reach`; -1 off the sheet. With `part` (an index into `surfaces`)
        only that part's."""
        raster = self.nodes.get(level)
        x, y = (np.asarray(v, dtype=np.float64).ravel() for v in (x, y))
        out = np.full(len(x), -1, dtype=np.int64)
        if raster is None or not len(x):
            return out
        rows, cols = raster.shape
        fx, fy = (x - self.origin[0]) / FINE_M, (y - self.origin[1]) / FINE_M
        col, row = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
        # On the frame's own far edge is inside it.
        col = np.where(np.abs(fx - cols) < 1e-6, cols - 1, col)
        row = np.where(np.abs(fy - rows) < 1e-6, rows - 1, row)
        ring = int(np.ceil(max(reach, 0.0) / FINE_M))
        steps = [(dy, dx) for dy in range(-ring, ring + 1) for dx in range(-ring, ring + 1)]
        steps.sort(key=lambda s: s[0] ** 2 + s[1] ** 2)
        left = np.arange(len(x))
        for dy, dx in steps:
            if np.hypot(dy, dx) * FINE_M > reach + 1e-9 or not len(left):
                break
            r, c = row[left] + dy, col[left] + dx
            ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
            found = np.full(len(left), -1, dtype=np.int64)
            found[ok] = raster[r[ok], c[ok]]
            if part is not None:
                found = np.where((found >= 0) & (self.part[found] == part), found, -1)
            out[left] = found
            left = left[found < 0]
        return out

    def _near(self, node: np.ndarray):
        """The nodes within two links of each `node`, itself with them, as
        ``(row, node)`` pairs, each once."""
        rows, nodes = np.arange(len(node)), node
        all_rows, all_nodes = [rows], [nodes]
        for _ in range(2):
            count = self._first[nodes + 1] - self._first[nodes]
            at = np.repeat(self._first[nodes], count) + (
                np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count))
            rows, nodes = np.repeat(rows, count), self._other[at]
            all_rows.append(rows)
            all_nodes.append(nodes)
            key = np.unique(rows * len(self.xy) + nodes)
            rows, nodes = key // len(self.xy), key % len(self.xy)
        key = np.unique(np.concatenate(all_rows) * len(self.xy) + np.concatenate(all_nodes))
        return key // len(self.xy), key % len(self.xy)

    def _blend(self, x, y, node) -> np.ndarray:
        out = np.full(len(x), np.nan)
        on = np.flatnonzero(node >= 0)
        for start in range(0, len(on), 60000):
            mine = on[start:start + 60000]
            row, near = self._near(node[mine])
            px, py = x[mine][row] - self.xy[near, 0], y[mine][row] - self.xy[near, 1]
            weight = np.clip(1.0 - (px * px + py * py) / BLEND_M ** 2, 1e-6, None) ** 2 * self.area[near]
            z = self.shape[near, 0] + self.shape[near, 1] * px + self.shape[near, 2] * py
            out[mine] = np.bincount(row, weight * z, len(mine)) / np.bincount(row, weight, len(mine))
        return out

    def top(self, x, y, level: int = 0, reach: float = REACH_M, part: int | None = None) -> np.ndarray:
        """The sheet's height at RD points on `level`; NaN off it."""
        shape = np.broadcast(np.asarray(x), np.asarray(y)).shape
        x = np.broadcast_to(np.asarray(x, dtype=np.float64), shape).ravel()
        y = np.broadcast_to(np.asarray(y, dtype=np.float64), shape).ravel()
        return self._blend(x, y, self.node_at(x, y, level, reach, part)).reshape(shape)

    def deck_top(self, key, other: float = np.nan):
        """`top(x, y)` of the deck `key` alone, at any point near it: past its
        edge the nearest of it, and `other` further off."""
        index = next(i for i, s in enumerate(self.surfaces) if s.key == key)
        level = self.surfaces[index].level

        def top(x, y):
            z = self.top(x, y, level, DECK_REACH_M, index)
            return np.where(np.isfinite(z), z, other)

        return top

    def slopes(self) -> np.ndarray:
        return np.hypot(self.shape[:, 1], self.shape[:, 2])

    def drops(self, besides=()) -> list:
        """Where two parts on the ground border each other more than
        `WALL_FALL_M` apart in height: a strip along each, shapely in RD, for
        the ground to drop at (`layered.build_layered_ground` ``walls``). The
        path through the Noordertunnel has the tracks' bank 3 m over it on
        both sides and no wall in the BGT: one corner for the two brought
        either the path up or the bank down. Not along the walls `besides`,
        which the ground drops at already."""
        import shapely

        besides = shapely.union_all(np.array(list(besides), dtype=object)) if len(besides) else None
        out = []
        for i, j in self.apart:
            one, two = self.surfaces[i].shape, self.surfaces[j].shape
            line = shapely.intersection(one.boundary, two.buffer(0.01))
            if besides is not None:
                line = line.difference(besides.buffer(WALL_NEAR_M))
            pieces = [shapely.get_coordinates(shapely.segmentize(g, SAMPLE_M))
                      for g in shapely.get_parts(line) if g.geom_type == "LineString"]
            if not pieces:
                continue
            ends = np.vstack([np.stack([c[:-1], c[1:]], axis=1) for c in pieces])
            x, y = ends.mean(axis=1).T
            p, q = (self.node_at(x, y, part=k) for k in (i, j))
            ok = (p >= 0) & (q >= 0) & self.read[p] & self.read[q]
            fall = np.abs(self._blend(x, y, p) - self._blend(x, y, q))
            with np.errstate(invalid="ignore"):
                ok &= fall > WALL_FALL_M
            if not ok.any():
                continue
            along = shapely.line_merge(shapely.multilinestrings(ends[ok]))
            out += [strip for g in shapely.get_parts(along) if g.length >= WALL_LEAST_M
                    for strip in shapely.get_parts(g.simplify(0.1).buffer(WALL_WIDE_M / 2.0, cap_style="flat"))]
        return out


# ---------------------------------------------------------------------------
# Laying it
# ---------------------------------------------------------------------------


def _raster(shapes, values, origin, size):
    """`shapes` drawn on the fine raster, row 0 south; 0 off them."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    rows, cols = size
    drawn = rasterize(
        list(zip(shapes, values)), out_shape=(rows, cols), fill=0, dtype="int32",
        transform=Affine(FINE_M, 0.0, origin[0], 0.0, FINE_M, origin[1]),
    )
    return drawn


def _edges(rasters: dict, total: int) -> np.ndarray:
    """The length of each node's outline, metres."""
    out = np.zeros(total)
    for raster in rasters.values():
        framed = np.pad(raster, 1, constant_values=-1)
        own = framed[1:-1, 1:-1]
        for beside in (framed[1:-1, :-2], framed[1:-1, 2:], framed[:-2, 1:-1], framed[2:, 1:-1]):
            edge = own[(own >= 0) & (own != beside)]
            out += np.bincount(edge, minlength=total) * FINE_M
    return out


def _points_in(node_raster, part_raster, origin, inset_m: float):
    """The survey's points on one level, `SAMPLE_M` apart and `inset_m` in
    from their part's edge: where they are and their node. A strip too narrow
    for that keeps the points it has: with none at all, one along the
    Oudegracht ran on from its far end and came out 4 m under the street."""
    every = int(round(SAMPLE_M / FINE_M))
    rows, cols = node_raster.shape
    r, c = np.meshgrid(np.arange(0, rows - 1, every), np.arange(0, cols - 1, every), indexing="ij")
    r, c = r.ravel(), c.ravel()
    on = node_raster[r, c] >= 0
    r, c = r[on], c[on]
    own, step = part_raster[r, c], int(np.ceil(inset_m / FINE_M))
    keep = np.ones(len(r), dtype=bool)
    for dr, dc in ((-step, 0), (step + 1, 0), (0, -step), (0, step + 1)):
        rr, cc = r + dr, c + dc
        out = (rr < 0) | (rr >= rows) | (cc < 0) | (cc >= cols)
        keep &= out | (part_raster[np.clip(rr, 0, rows - 1), np.clip(cc, 0, cols - 1)] == own)
    node = node_raster[r, c]
    keep |= np.bincount(node[keep], minlength=int(node_raster.max()) + 1)[node] < LEAST_POINTS
    r, c = r[keep], c[keep]
    # A survey cell's middle is the corner four fine squares share.
    xy = np.column_stack([origin[0] + (c + 1) * FINE_M, origin[1] + (r + 1) * FINE_M])
    return xy, node_raster[r, c].astype(np.int64)


def lay_streets(bounds, surfaces: list[Surface], *, ground_at, grid_at, deck_at=None,
                ends=(), fixed=(), least=None) -> StreetSheet | None:
    """Lay the sheet on `surfaces` within `bounds` ``(x0, y0, x1, y1)``, RD.

    `ground_at(x, y)` is the terrain model at its own resolution, NaN where it
    saw no ground; `deck_at` the surface model; `grid_at` the grid filled from
    round about, which a piece of street with no reading of its own falls back
    on. `ends` says where a street runs onto a deck: ``(points on the deck's
    side, points on the street's, the deck's level, metres each stands for)``
    (`decks.end_joins`). `fixed` are `Fixed` heights, and `least(x, y)` what a
    street on the ground stays over (a tunnel's roof), NaN for nothing.
    """
    began = time.time()
    surfaces = [s for s in surfaces if s.shape is not None and not s.shape.is_empty]
    if not surfaces:
        return None
    x0, y0, x1, y1 = (float(v) for v in bounds)
    origin = (x0, y0)
    size = (int(round((y1 - y0) / FINE_M)), int(round((x1 - x0) / FINE_M)))
    per = int(round(CELL_M / FINE_M))
    cells = (size[0] // per + 1, size[1] // per + 1)

    # ---- nodes: a square of a part -----------------------------------------
    nodes, parts_at, xy, area, part, level_of = {}, {}, [], [], [], []
    total = 0
    for level in sorted({s.level for s in surfaces}):
        mine = [i for i, s in enumerate(surfaces) if s.level == level]
        drawn = _raster([surfaces[i].shape for i in mine], [i + 1 for i in mine], origin, size)
        r, c = np.nonzero(drawn)
        if not len(r):
            continue
        key = (drawn[r, c].astype(np.int64) * cells[0] + r // per) * cells[1] + c // per
        unique, number = np.unique(key, return_inverse=True)
        count = np.bincount(number)
        raster = np.full(size, -1, dtype=np.int32)
        raster[r, c] = number + total
        nodes[level], parts_at[level] = raster, drawn
        xy.append(np.column_stack([x0 + (np.bincount(number, c) / count + 0.5) * FINE_M,
                                   y0 + (np.bincount(number, r) / count + 0.5) * FINE_M]))
        area.append(count * FINE_M ** 2)
        part.append(unique // (cells[0] * cells[1]) - 1)
        level_of.append(np.full(len(unique), level))
        total += len(unique)
    if not total:
        return None
    xy, area = np.vstack(xy), np.concatenate(area)
    part, level_of = np.concatenate(part).astype(np.int64), np.concatenate(level_of)

    # ---- links: squares that share a border --------------------------------
    pairs = []
    for raster in nodes.values():
        for p, q in ((raster[:, :-1], raster[:, 1:]), (raster[:-1], raster[1:])):
            hit = (p != q) & (p >= 0) & (q >= 0)
            p, q = p[hit].astype(np.int64), q[hit].astype(np.int64)
            pairs.append(np.minimum(p, q) * total + np.maximum(p, q))
    key, count = np.unique(np.concatenate(pairs), return_counts=True)
    a, b, border = key // total, key % total, count * FINE_M
    at_end = np.zeros(len(a), dtype=bool)
    sheet = StreetSheet(origin, nodes, xy, np.zeros((total, 3)), area, part, surfaces,
                        np.zeros(total, dtype=bool))
    joined = []
    for deck_side, street_side, level, metres in ends:
        p = sheet.node_at(*np.asarray(deck_side, dtype=np.float64).T, level)
        q = sheet.node_at(*np.asarray(street_side, dtype=np.float64).T, 0)
        hit = (p >= 0) & (q >= 0)
        joined.append(np.column_stack([np.minimum(p, q)[hit] * total + np.maximum(p, q)[hit],
                                       np.broadcast_to(metres, len(p))[hit]]))
    if joined and len(np.concatenate(joined)):
        rows = np.concatenate(joined)
        key, number = np.unique(rows[:, 0].astype(np.int64), return_inverse=True)
        a, b = np.concatenate([a, key // total]), np.concatenate([b, key % total])
        border = np.concatenate([border, np.bincount(number, rows[:, 1])])
        at_end = np.concatenate([at_end, np.ones(len(key), dtype=bool)])
    net = _Net(xy, area, a, b, border)

    # ---- readings -----------------------------------------------------------
    kerb = np.array([s.kerb_m for s in surfaces])
    points, heights, owner, weight, firm = [], [], [], [], []
    for level, raster in nodes.items():
        at, own = _points_in(raster, parts_at[level], origin, INSET_M if level == 0 else DECK_INSET_M)
        if not len(at):
            continue
        if level == 0:
            z = np.asarray(ground_at(at[:, 0], at[:, 1]), dtype=np.float64)
            ok = np.isfinite(z)
            count, most = np.bincount(own, ok, total), np.bincount(own, minlength=total)
            one, two = (np.concatenate(v)[np.tile(part[a] == part[b], 2)] for v in ((a, b), (b, a)))
            round_it = [v + np.bincount(one, v[two], total) for v in (count, most)]
            ok &= ~((count < LEAST_POINTS) & (round_it[0] < STRAY_SHARE * round_it[1]))[own]
            at, own, z = at[ok], own[ok], z[ok] - kerb[part[own[ok]]]
            w = np.full(len(z), WEIGHT_GROUND * SAMPLE_M ** 2)
        elif deck_at is not None:
            z = np.asarray(deck_at(at[:, 0], at[:, 1]), dtype=np.float64)
            ok = np.isfinite(z)
            at, own, z = at[ok], own[ok], z[ok]
            # The deck as a whole first: a tree over it is not the deck.
            whole = _group_median(z, part[own], len(surfaces), DECK_PERCENTILE)
            low = _group_median(z, own, total, DECK_PERCENTILE)
            here = np.flatnonzero(np.isfinite(low))
            here = here[np.abs(low[here] - whole[part[here]]) <= DECK_OFF_M]
            n_here = np.bincount(own, minlength=total)[here]
            at, own, z = xy[here], here, low[here]
            w = WEIGHT_DECK * n_here * SAMPLE_M ** 2
        else:
            continue
        points.append(at)
        heights.append(z)
        owner.append(own)
        weight.append(w)
        firm.append(np.zeros(len(z), dtype=bool))
    for reading in fixed:
        own = sheet.node_at(reading.xy[:, 0], reading.xy[:, 1], 0, reach=0.0)
        ok = (own >= 0) & np.isfinite(reading.z)
        points.append(reading.xy[ok])
        heights.append(reading.z[ok])
        owner.append(own[ok])
        weight.append(np.full(int(ok.sum()), WEIGHT_FIXED))
        firm.append(np.ones(int(ok.sum()), dtype=bool))
    points = np.vstack([np.zeros((0, 2)), *points])
    heights, weight = np.concatenate([[], *heights]), np.concatenate([[], *weight])
    owner = np.concatenate([np.zeros(0, np.int64), *owner]).astype(np.int64)
    firm = np.concatenate([np.zeros(0, bool), *firm]).astype(bool)
    off = points - xy[owner]

    # ---- which neighbours are one street ------------------------------------
    middle = _group_median(heights, owner, total)
    seen = np.bincount(owner, minlength=total) >= LEAST_POINTS
    seen |= np.bincount(owner, firm, total) > 0
    seen |= (level_of > 0) & np.isfinite(middle)
    fallback = np.asarray(grid_at(xy[:, 0], xy[:, 1]), dtype=np.float64)
    same = part[a] == part[b]
    with np.errstate(invalid="ignore"):
        near = np.abs(middle[a] - middle[b]) <= np.where(
            same, STEP_M + STEP_GRADE * net.gap, PART_STEP_M + PART_STEP_GRADE * net.gap)
    both = seen[a] & seen[b]
    # A van fills its squares whole: with a step all round it is a level of
    # its own, and stood in the street as a block. A small patch over the rest
    # of its own part along most of its edge is not read at all; a strip as
    # wide as its part has that only at its ends.
    level = same & both & near
    patch = _components(total, a[level], b[level])
    inside = patch[a] == patch[b]
    edge = np.bincount(patch, _edges(nodes, total), total) - 2.0 * np.bincount(patch[a[inside]], border[inside], total)
    over = np.zeros(total)
    for one, other in ((a, b), (b, a)):
        above = same & both & ~inside & ~near & (middle[one] > middle[other])
        over += np.bincount(patch[one[above]], border[above], total)
    stands = seen & (level_of == 0) & (over[patch] > 0.5 * edge[patch])
    stands &= np.bincount(patch, area, total)[patch] < PATCH_M2
    stands &= np.bincount(patch, np.bincount(owner, firm, total), total)[patch] == 0
    # A trench across a road, or the bank of one: the same, and deeper.
    road = np.array([s.road for s in surfaces])[part] & (level_of == 0)
    with np.errstate(invalid="ignore"):
        slack = np.abs(middle[a] - middle[b]) <= PART_STEP_M + PART_STEP_GRADE * net.gap
    flat = level & (slack | ~road[a])
    flat &= ~stands[a] & ~stands[b]
    patch = _components(total, a[flat], b[flat])
    of_patch = np.bincount(patch, area * (seen & ~stands), total)
    most = np.zeros(len(surfaces))
    np.maximum.at(most, part, of_patch[patch])
    small = (of_patch < PATCH_M2) & (np.bincount(patch, np.bincount(owner, firm, total), total) == 0)
    small[patch] &= of_patch[patch] < most[part]
    step = same & both & ~flat & ~stands[a] & ~stands[b] & (level_of[a] == 0) & (patch[a] != patch[b])
    down = middle[a] < middle[b]
    pit = _pits(patch, area, np.where(down, a, b)[step], np.where(down, b, a)[step], small)[patch]
    broken = np.zeros(total, dtype=bool)
    broken[patch[a[step]]] = broken[patch[b[step]]] = True
    broken = broken[patch] & small[patch] & road
    lost = np.bincount(part, area * broken, len(surfaces)) / np.maximum(
        np.bincount(part, area * (seen & ~stands), len(surfaces)), 1e-9)
    broken &= lost[part] < ROAD_LOST_SHARE
    works = seen & ~stands & (pit | broken)
    # A square on its rim is half road and half the way down.
    rim = np.zeros(total, dtype=bool)
    beside = same & (works[a] | works[b])
    rim[a[beside]] = rim[b[beside]] = True
    works |= rim & seen & ~stands & (np.bincount(owner, firm, total) == 0)
    seen &= ~stands & ~works
    keep = ~(stands | works)[owner]
    off, heights, owner, weight, firm = off[keep], heights[keep], owner[keep], weight[keep], firm[keep]
    both = seen[a] & seen[b]
    on = np.where(both, near | (same & road[a]), same) & ~at_end

    # The first say: each reading against its own node's middle.
    agree = np.where(firm, 1.0, 1.0 / (1.0 + ((heights - middle[owner]) / (2.0 * ROBUST_M)) ** 2))

    def solve(on, agree, extra=None):
        # A piece with nothing read on it keeps to the grid, lightly.
        label = _components(total, a[on], b[on])
        has = np.zeros(total, dtype=bool)
        has[label[seen]] = True
        lone = np.flatnonzero(~has[label] & np.isfinite(fallback))
        rows = [(owner, off, heights, weight * agree),
                (lone, np.zeros((len(lone), 2)), fallback[lone], WEIGHT_FILL * area[lone])]
        rows += [extra] if extra is not None else []
        out = net.solve(on, tuple(np.concatenate([r[k] for r in rows]) for k in range(4)))
        return out, has[label]

    def weigh(shape):
        residual = heights - (shape[owner, 0] + (shape[owner, 1:] * off).sum(axis=1))
        return np.where(firm, 1.0, 1.0 / (1.0 + (residual / ROBUST_M) ** 2))

    shape, read = solve(on, agree)
    # What the first links left apart, carried on to the border between them.
    half = 0.5 * net.d
    gap = np.abs((shape[a, 0] + (shape[a, 1:] * half).sum(axis=1))
                 - (shape[b, 0] - (shape[b, 1:] * half).sum(axis=1)))
    unread = ~read[a] | ~read[b]
    two = part[a] * len(surfaces) + part[b]
    known = both & ~same & ~at_end
    _, of = np.unique(two, return_inverse=True)
    apart = (np.bincount(of, border * (known & ~near)) > 0.5 * np.bincount(of, border * known))[of]
    piece = _components(total, a[on], b[on])
    on |= ~at_end & ~both & (unread | (gap <= np.where(apart & ~same, MEET_APART_M, MEET_M)))
    on |= at_end & (gap <= np.where(unread, UNREAD_END_M, END_MEET_M))
    unread_node, bank = ~read & (level_of == 0), np.zeros(total, dtype=bool)
    on_ground, held = np.flatnonzero(level_of == 0), np.zeros(0, dtype=np.int64)
    above_tunnel, beside_bank, follows = None, None, np.zeros(0, dtype=np.int64)
    for k in range(PASSES):
        extra = [e for e in (above_tunnel, beside_bank) if e is not None]
        shape, read = solve(on, weigh(shape), tuple(map(np.concatenate, zip(*extra))) if extra else None)
        if k == 0 and unread_node.any():
            steep = unread_node & (np.hypot(shape[:, 1], shape[:, 2]) > BANK_GRADE)
            share = np.bincount(piece, area * steep, total) / np.maximum(np.bincount(piece, area, total), 1e-9)
            bank = unread_node & (share[piece] > 0.2)
            follows = np.flatnonzero(on & (bank[a] != bank[b]))
            on[follows] = False
        if len(follows):
            # Each bank on its neighbours' edges, as they came out just now.
            turn = bank[b[follows]]
            mine = np.where(turn, b[follows], a[follows])
            other = np.where(turn, a[follows], b[follows])
            arm = half[follows] * np.where(turn, 1.0, -1.0)[:, None]
            beside_bank = (mine, -arm, shape[other, 0] + (shape[other, 1:] * arm).sum(axis=1),
                           WEIGHT_GROUND * border[follows] * CELL_M)
        if least is not None:
            low = np.asarray(least(xy[on_ground, 0], xy[on_ground, 1]), dtype=np.float64)
            with np.errstate(invalid="ignore"):
                under = shape[on_ground, 0] < low - 0.02
            under |= np.isin(on_ground, held)
            held = on_ground[under]
            above_tunnel = (held, np.zeros((len(held), 2)), low[under], WEIGHT_GROUND * 3.0 * area[held])
    sheet.shape, sheet.read, sheet.works = shape, read, works
    drop = ~on & ~at_end & (part[a] != part[b]) & (level_of[a] == 0)
    sheet.apart = np.unique(np.sort(np.column_stack([part[a], part[b]])[drop], axis=1), axis=0).tolist()
    one, two = np.concatenate([a[on], b[on]]), np.concatenate([b[on], a[on]])
    order = np.argsort(one, kind="stable")
    sheet._other = two[order]
    sheet._first = np.concatenate([[0], np.cumsum(np.bincount(one, minlength=total))]).astype(np.int64)
    slope = sheet.slopes()
    ground = level_of == 0
    with np.errstate(invalid="ignore"):
        off_by = _group_median(heights - (shape[owner, 0] + (shape[owner, 1:] * off).sum(axis=1)), owner, total)
        strays = ground & seen & (np.bincount(owner, firm, total) == 0) & (np.abs(off_by) > STRAY_M)
    if len(held):
        strays[held] = False
    sheet.stats = {
        "nodes": int(total),
        "nodes_read": int(seen.sum()),
        "nodes_under_something_standing": int(stands.sum()),
        "m2_read_as_a_trench_or_a_heap": round(float(area[works].sum()), 1),
        "nodes_on_a_bank": int(bank.sum()),
        "m2_read": round(float(area[ground & seen].sum()), 1),
        "m2_strayed": round(float(area[strays].sum()), 1),
        "pieces": int(len(np.unique(_components(total, a[on], b[on])))),
        "deck_ends_joined": int(on[at_end].sum()),
        "deck_ends_left_apart": int((~on[at_end]).sum()),
        "links_at_a_drop": int((~on & ~at_end).sum()),
        "held_over_a_tunnel": int(len(held)),
        "fixed_heights": int(firm.sum()),
        "readings_outvoted_share": round(float((weigh(shape)[~firm] < 0.2).mean()), 4) if (~firm).any() else 0.0,
        "steeper_than_10_percent_share": round(
            float(area[ground & (slope > 0.10)].sum() / max(area[ground].sum(), 1e-9)), 4),
        "seconds": round(time.time() - began, 1),
    }
    LOG.info(
        "streets: %d nodes, %d read by the survey, in %d pieces; %d links across decks' ends; "
        "%d held over a tunnel, %d fixed heights; %.1f s",
        total, sheet.stats["nodes_read"], sheet.stats["pieces"], sheet.stats["deck_ends_joined"],
        sheet.stats["held_over_a_tunnel"], sheet.stats["fixed_heights"], sheet.stats["seconds"],
    )
    return sheet


# ---------------------------------------------------------------------------
# The ground, laid to it
# ---------------------------------------------------------------------------


def lay_grid(terrain, sheet: StreetSheet, *, survey_at, laid=None, keep=None, wet=None, built=None) -> dict:
    """The terrain grid on the streets, and what the survey saw nothing at
    filled again between them, in place (`heights` and `measured`).

    The grid's holes had been filled from all round: between a bridge and the
    corner of the quay from the canal's bed as well, 2 m down. Filled from the
    streets and the ground the survey saw, never from the water (`wet`); and
    so is a trench beside a road that runs on over it (`_beside_works`), and
    the ground under a building (`built`, shapely), whatever the survey read
    there: beside Utrecht Centraal it read the pit dug for the building and
    the heaps of earth round it, 5 m from top to bottom. A building beside a
    railway's bank stands at its foot: it is not filled from the bank. Not the
    nodes `laid` on the tracks' beds, and not those in `keep` (under the
    decks, over the tunnels), which steps before this one set.
    """
    import shapely

    measured = terrain.measured if terrain.measured is not None else terrain.heights
    gx, gy = np.meshgrid(np.asarray(terrain.xs, dtype=np.float64), np.asarray(terrain.ys, dtype=np.float64))
    new = np.asarray(measured, dtype=np.float64).copy()
    held = np.zeros(new.shape, dtype=bool) if laid is None else np.asarray(laid, dtype=bool)
    street = (sheet.node_at(gx, gy, reach=0.0) >= 0).reshape(new.shape) & ~held
    new[street] = sheet.top(gx[street], gy[street], reach=0.0)
    survey = np.asarray(survey_at(gx.ravel(), gy.ravel()), dtype=np.float64)
    works = _beside_works(sheet, gx.ravel(), gy.ravel(), survey).reshape(new.shape)
    unseen = works | ~np.isfinite(survey).reshape(new.shape)
    roofed = np.zeros(new.shape, dtype=bool)
    if built is not None and not built.is_empty:
        roofed = shapely.contains_xy(built, gx, gy)
    read = roofed & ~unseen
    unseen |= roofed
    todo = unseen & ~street & ~held
    if keep is not None and not keep.is_empty:
        todo &= ~shapely.contains_xy(keep, gx, gy)
    water = np.zeros(new.shape, dtype=bool)
    if wet is not None and not wet.is_empty:
        water = shapely.contains_xy(wet, gx, gy)
    todo &= ~water
    seed = ~todo & ~water
    for mine, source in ((todo & ~roofed, seed), (todo & roofed, (seed | todo & ~roofed) & ~held)):
        if mine.any() and (source.any() or seed.any()):
            new[mine] = _stretched(new, mine, source if source.any() else seed)[mine]
    moved = np.abs(new - measured)
    for grid in {id(terrain.heights): terrain.heights, id(measured): measured}.values():
        grid[...] = new.astype(grid.dtype)
    return {
        "grid_nodes_on_streets": int(street.sum()),
        "grid_nodes_filled_between": int(todo.sum()),
        "grid_nodes_in_a_trench_or_a_heap": int((todo & works).sum()),
        "grid_nodes_seen_under_a_building": int((todo & read).sum()),
        "grid_moved_on_streets_p95_m": round(float(np.percentile(moved[street], 95)), 3) if street.any() else 0.0,
        "grid_moved_between_p95_m": round(float(np.percentile(moved[todo], 95)), 3) if todo.any() else 0.0,
    }


def _stretched(z, todo, seed) -> np.ndarray:
    """`z` with its nodes `todo` on a sheet stretched between those in `seed`.

    Filled in from the edges first (`elevation._fill_holes`), which leaves a
    ridge where the fills of two sides meet; then every node is the mean of
    its neighbours, over and over, until it is. Nodes that are neither are
    left out of it.
    """
    from .elevation import _fill_holes

    out, _ = _fill_holes(np.where(seed, z, np.nan))
    row, col = np.nonzero(todo)
    r0, r1 = max(row.min() - 1, 0), row.max() + 2
    c0, c1 = max(col.min() - 1, 0), col.max() + 2
    part, mine = out[r0:r1, c0:c1], todo[r0:r1, c0:c1]
    weight = np.pad((mine | seed[r0:r1, c0:c1]).astype(np.float64), 1)
    sides = ((slice(None, -2), slice(1, -1)), (slice(2, None), slice(1, -1)),
             (slice(1, -1), slice(None, -2)), (slice(1, -1), slice(2, None)))
    count = sum(weight[s] for s in sides)
    mine = mine & (count > 0)
    for _ in range(STRETCH_PASSES):
        padded = np.pad(part, 1) * weight
        mean = sum(padded[s] for s in sides)[mine] / count[mine]
        moved = np.abs(mean - part[mine]).max() if mine.any() else 0.0
        part[mine] = mean
        if moved < STRETCH_DONE_M:
            break
    return out


def _beside_works(sheet: StreetSheet, x, y, z) -> np.ndarray:
    """Which points off the streets, at the survey's heights `z`, are the same
    trench or heap the sheet runs on over (`StreetSheet.works`)."""
    out = np.zeros(len(x), dtype=bool)
    if sheet.works is None or not sheet.works.any():
        return out
    at, height = sheet.xy[sheet.works], sheet.shape[sheet.works, 0]
    low, high = at.min(axis=0) - WORKS_REACH_M, at.max(axis=0) + WORKS_REACH_M
    rows = np.flatnonzero((x >= low[0]) & (x <= high[0]) & (y >= low[1]) & (y <= high[1]) & np.isfinite(z))
    for start in range(0, len(rows), 4000):
        mine = rows[start:start + 4000]
        away = np.hypot(x[mine, None] - at[None, :, 0], y[mine, None] - at[None, :, 1])
        near = np.argmin(away, axis=1)
        out[mine] = (away[np.arange(len(mine)), near] <= WORKS_REACH_M) & (
            np.abs(z[mine] - height[near]) > WORKS_OFF_M)
    return out


def _survey_round(survey_at, xy, inside=None) -> np.ndarray:
    """The survey at each corner's `AROUND_M` ring, ``(n, 8)``; NaN where
    `inside(x, y)` says no."""
    turn = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    at = (xy[:, None, :] + np.column_stack([np.cos(turn), np.sin(turn)])[None] * AROUND_M).reshape(-1, 2)
    z = np.array(survey_at(at[:, 0], at[:, 1]), dtype=np.float64)
    if inside is not None:
        z[~inside(at[:, 0], at[:, 1])] = np.nan
    return z.reshape(len(xy), -1)


def seat_ground(sheet: StreetSheet, xy, z, loops, sizes, street, *, road=None, stairs=None,
                survey_at=None, fixed=None) -> tuple[np.ndarray, dict]:
    """The ground's heights `z` (RD vertices `xy`) with every corner of a
    `street` face on the sheet that face lies on.

    Each face reads the sheet under itself, so a corner between a street and
    the wharf below it is asked of both. Where they differ by more than
    `DROP_M` two levels meet there without a wall to part them: it is the
    upper one's edge, unless the survey reads only the lower there, and the
    larger part's where it reads neither. Halfway, as the grid has it, dented
    the street along every such edge. Between a path and a `road` (the faces of
    one) it is the road's: at the end of the wall beside the tram at Utrecht
    Centraal the path over it took a corner of the lane up 1.4 m, and the
    rails with it. The corners `fixed` marks stay as they are. `stairs`
    (shapely) are the flights of steps: a street's corner on one is where the
    flight starts or ends if the survey reads the flight at the street's
    height there, and else its side, at what the survey reads of the flight.
    Returns the heights and the counts.
    """
    import shapely

    xy = np.asarray(xy, dtype=np.float64)[:, :2]
    z = np.asarray(z, dtype=np.float64).copy()
    sizes, loops = np.asarray(sizes, dtype=np.int64), np.asarray(loops, dtype=np.int64)
    street = np.asarray(street, dtype=bool)
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    centre = np.column_stack([np.bincount(face_of, xy[loops, k], len(sizes)) for k in (0, 1)])
    centre /= np.maximum(sizes, 1)[:, None]
    on_steps = np.zeros(len(sizes), dtype=bool)
    if stairs is not None and not stairs.is_empty:
        shapely.prepare(stairs)
        on_steps = street & shapely.contains_xy(stairs, centre[:, 0], centre[:, 1])
    loop = np.flatnonzero((street & ~on_steps)[face_of])
    corner, middle = loops[loop], centre[face_of[loop]]
    driven = np.zeros(len(loop), dtype=bool) if road is None else np.asarray(road, dtype=bool)[face_of[loop]]
    inward = middle - xy[corner]
    inward *= np.minimum(1.0, 0.5 / np.maximum(np.hypot(*inward.T), 1e-9))[:, None]
    node = sheet.node_at(*(xy[corner] + inward).T)
    key, which = np.unique(corner[node >= 0] * len(sheet.xy) + node[node >= 0], return_inverse=True)
    driven = np.bincount(which.ravel(), driven[node >= 0], len(key)) > 0
    corner, node = key // len(sheet.xy), key % len(sheet.xy)
    read = sheet._blend(xy[corner, 0], xy[corner, 1], node)
    low, high = np.full(len(xy), np.inf), np.full(len(xy), -np.inf)
    np.minimum.at(low, corner, read)
    np.maximum.at(high, corner, read)
    count = np.bincount(corner, minlength=len(xy))
    on = count > 0
    drop = on & (high - low > DROP_M)
    new = np.bincount(corner, read, len(xy)) / np.maximum(count, 1)
    rows = np.flatnonzero(drop)
    if len(rows):
        new[rows] = high[rows]
        if survey_at is not None:
            around = _survey_round(survey_at, xy[rows])
            with np.errstate(invalid="ignore"):
                upper = (np.abs(around - high[rows, None]) <= DROP_M).any(axis=1)
                lower = (np.abs(around - low[rows, None]) <= DROP_M).any(axis=1)
            new[rows[lower & ~upper]] = low[rows[lower & ~upper]]
            # Neither: under the tracks, where the path is and not the sliver
            # of bank beside it.
            whole = np.bincount(sheet.part, sheet.area)[sheet.part[node]]
            order = np.argsort(whole, kind="stable")
            largest = np.zeros(len(xy))
            largest[corner[order]] = read[order]
            new[rows[~lower & ~upper]] = largest[rows[~lower & ~upper]]
        # A road at one height there, beside a path at another.
        under, over = np.full(len(xy), np.inf), np.full(len(xy), -np.inf)
        np.minimum.at(under, corner[driven], read[driven])
        np.maximum.at(over, corner[driven], read[driven])
        one = drop & (over >= under) & (over - under <= DROP_M)
        new[one] = 0.5 * (under[one] + over[one])
    side = np.zeros(len(xy), dtype=bool)
    if on_steps.any():
        side[loops[on_steps[face_of]]] = True
        side &= on & ~drop
        rows = np.flatnonzero(side)
        if len(rows) and survey_at is not None:
            flight = _survey_round(survey_at, xy[rows], lambda x, y: shapely.contains_xy(stairs, x, y))
            with np.errstate(invalid="ignore"):
                meets = (np.abs(flight - new[rows, None]) <= STAIR_MEETS_M).any(axis=1)
            side[rows[meets]] = False
            own = ~meets & (np.isfinite(flight).sum(axis=1) >= 2)
            z[rows[own]] = np.nanmedian(flight[own], axis=1)
    done = on & ~side
    if fixed is not None:
        done &= ~np.asarray(fixed, dtype=bool)
    moved = np.abs(new - z)[done]
    z[done] = new[done]
    return z, {
        "street_vertices": int(on.sum()),
        "street_vertices_on_the_sheet": int(done.sum()),
        "street_vertices_at_a_drop": int(drop.sum()),
        "street_vertices_beside_steps": int(side.sum()),
        "street_moved_p95_m": round(float(np.percentile(moved, 95)), 3) if len(moved) else 0.0,
        "street_moved_max_m": round(float(moved.max()), 3) if len(moved) else 0.0,
    }


__all__ = ["Fixed", "StreetSheet", "Surface", "lay_grid", "lay_streets", "seat_ground"]
