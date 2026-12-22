"""Track profiles: one smooth line of heights along each run of track.

The BGT gives a railway as one centreline per track, cut at every switch, at
every deck outline and at the edge of the area. Drawn vertex by vertex on the
ground, each piece followed whatever the ground did under it. Under the roof
over Utrecht Centraal the bare-earth survey sees nothing, and the grid filled
the hole from the bus station beyond a retaining wall: the yard came out a
basin at +0.6 m with ridges at +5 m along the platforms, and the tracks ran
down into it and up again, 3 m in 12 m. At a viaduct's end the last vertex
read the trench cut under the deck for the road beneath, 2 m under the rest.
A track does neither: its bed rises and falls a few per mille, in long curves.

So the pieces are joined end to end into runs (`runs`), where the line runs on
straightest through a switch, and each run gets one profile:

* **Read along the centreline**, every `STEP_M`. The terrain model where it
  saw the ground: on a railway that is the top of the ballast. Where it saw
  nothing -- under a roof, a canopy, a deck -- the surface model's low end in
  a window round the centreline (`DSM_PERCENTILE` within `WINDOW_M`), which is
  the ballast too wherever the sky is open over it: trains, masts and wires
  stand above it. Over Utrecht's open track the two agree to a centimetre.
  On a viaduct only the surface model reads the deck.
* **Fitted, not followed.** A curve through the readings that bends no more
  than `SMOOTH_M` lets it and climbs no steeper than `GRADE` (along a platform
  `PLATFORM_GRADE`). A reading under a roof `REJECT_M` off the run of the
  others is the roof or a train, and is left out; the rest are weighed by how
  well they agree (`ROBUST_M`), and a gap is bridged by the curve.
* **Joined at the switches.** Longest run first; a run that starts on one
  already fitted starts at its height there (`PIN_M`).

The ground in the railway's own areas is then laid to the beds, raised or
lowered (`lay_rail_beds`), before the ground is built; the rails stage draws
every track at grade on its profile (`rails.build_track_geometry`), and a
tunnel under the tracks keeps a deck under their beds (`TrackProfiles.beds`).
A street tram is set in the paving and follows the street as built instead.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from .rails import KIND_METRO, KIND_TRAIN, KIND_TRAM, PROFILES

LOG = logging.getLogger(__name__)

# The runs are read every STEP_M along the centreline and fitted on knots
# KNOT_M apart.
STEP_M = 1.0
KNOT_M = 2.0
# How long a bend the profile makes: a wave in the readings this long is
# halved, a shorter one smoothed away. Track bends vertically over radii of
# kilometres; the survey's own noise is a few centimetres.
SMOOTH_M = 30.0
# The steepest a bed climbs, by the kind of track ...
GRADE = {KIND_TRAIN: 0.025, KIND_METRO: 0.04}
# ... and within PLATFORM_ZONE_M of a platform. Along Utrecht Centraal's
# platforms the survey climbs no more than 1% over 20 m anywhere.
PLATFORM_GRADE = 0.01
PLATFORM_ZONE_M = 6.0
# The surface model's reading of the ballast: this percentile of its cells
# within WINDOW_M of a point on the centreline, along and across.
DSM_PERCENTILE = 20.0
WINDOW_M = 1.0
WINDOW_STEP_M = 0.5
# A surface-model reading this far off the first fit is a roof, a canopy or a
# train over the track, not the track.
REJECT_M = 1.0
# The readings are weighed against each other at this scale (Cauchy).
ROBUST_M = 0.15
ROBUST_PASSES = 6
# What a reading counts for: the terrain model's, the surface model's, the
# gridded terrain's for a run nothing else read, and the height a run takes
# from the one it leaves at a switch.
WEIGHT_DTM = 1.0
WEIGHT_DSM = 0.5
WEIGHT_FILL = 0.1
WEIGHT_PIN = 100.0
# On a viaduct the deck as planned (`structures.DeckPlan.at`) outweighs what
# the surface model reads there; not within DECK_EDGE_M of a track's ends, on
# the outline, where the next deck begins ...
WEIGHT_DECK = 10.0
DECK_EDGE_M = 1.0
# ... and not where it is further than this off what the survey reads on it:
# a deck eased down to the street at its end (`decks.deck_profile`) where the
# railway runs on level.
DECK_OFF_M = 0.2
# The street such a track runs on into is held to its rails this far past its
# end.
STREET_END_M = 0.3
# Pieces whose ends are this close, and that turn no more than this there, are
# one run: through a switch, the line that runs on straightest.
JOIN_M = 1.0
JOIN_ANGLE_DEG = 25.0
# The way a piece leaves its end is read over this much of it.
END_M = 2.0
# A run's end this close to a fitted run starts at its height there.
PIN_M = 1.0
# The railway's own ground: the BGT's areas at ground level with these words
# in their function. It takes the beds of the tracks within BED_REACH_M.
RAIL_AREA_FUNCTIONS = ("spoorbaan", "overweg")
BED_REACH_M = 12.0
# Ground beside it that is the yard as well (`yard_margins`): within
# `MARGIN_NEAR_M` of it, the bare-earth model with a reading over no more than
# `MARGIN_SEEN` of it, and the surface model's `DSM_PERCENTILE` within
# `MARGIN_LEVEL_M` of the beds. A platform stands higher.
MARGIN_NEAR_M = 0.3
MARGIN_SEEN = 0.25
MARGIN_LEVEL_M = 0.6
MARGIN_STEP_M = 0.5


def _ends(points: np.ndarray):
    """A line's two ends, each with the way the line leaves it, outwards,
    read over its last `END_M`."""
    import shapely

    line = shapely.LineString(points)
    length = float(line.length)
    reach = min(END_M, 0.5 * length)
    first = np.asarray(line.interpolate(reach).coords[0])
    last = np.asarray(line.interpolate(length - reach).coords[0])

    def away(a, b):
        d = a - b
        return d / max(float(np.linalg.norm(d)), 1e-12)

    return ((points[0], away(points[0], first)), (points[-1], away(points[-1], last)))


def runs(lines) -> list[list[tuple[int, bool]]]:
    """The tracks at or above ground joined end to end into runs.

    `lines` are `rails.RailLine`s. Each run is a list of ``(index, reversed)``
    in order along it. Two ends join where they are within `JOIN_M` and the
    track runs on through them within `JOIN_ANGLE_DEG`, each the other's
    straightest way on: at a switch the through line, not the turnout. Only
    track of one kind joins. Below ground a track runs on a tunnel's floor,
    and a street tram on the street.
    """
    use = [
        i for i, line in enumerate(lines)
        if line.level >= 0 and line.kind != KIND_TRAM and len(line.points) >= 2
    ]
    if not use:
        return []
    ends = []  # (line, which end, point, leaving)
    for i in use:
        for which, (point, leave) in enumerate(_ends(np.asarray(lines[i].points, dtype=np.float64)[:, :2])):
            ends.append((i, which, point, leave))
    points = np.array([e[2] for e in ends])
    leaving = np.array([e[3] for e in ends])
    owner = np.array([e[0] for e in ends])
    kind = np.array([lines[e[0]].kind for e in ends])
    near = np.hypot(*(points[:, None, :] - points[None, :, :]).transpose(2, 0, 1)) <= JOIN_M
    # Running on through the join: one end leaves the way the other comes in.
    straight = -(leaving @ leaving.T)
    allowed = near & (owner[:, None] != owner[None, :]) & (kind[:, None] == kind[None, :])
    allowed &= straight >= math.cos(math.radians(JOIN_ANGLE_DEG))
    score = np.where(allowed, straight, -np.inf)
    best = np.argmax(score, axis=1)
    partner = {}
    for e in range(len(ends)):
        f = int(best[e])
        if np.isfinite(score[e, f]) and int(best[f]) == e:
            partner[(ends[e][0], ends[e][1])] = (ends[f][0], ends[f][1])

    out, done = [], set()

    def walk(start: int, entry: int):
        run, line, enter = [], start, entry
        while line not in done:
            done.add(line)
            run.append((line, enter == 1))
            nxt = partner.get((line, 1 - enter))
            if nxt is None:
                break
            line, enter = nxt
        return run

    # From a free end first; what is left over is a loop.
    for i in use:
        if i in done:
            continue
        for which in (0, 1):
            if (i, which) not in partner:
                out.append(walk(i, which))
                break
    for i in use:
        if i not in done:
            out.append(walk(i, 0))
    return out


class TrackProfiles:
    """The bed under every track at or above ground (`plan_profiles`).

    Per line of the RailSet it was made from: the line, distances along it
    every `STEP_M`, the ground under the ballast there and what was read
    there (NaN where nothing was), for the checks.
    """

    def __init__(self, lines):
        self.levels = [int(line.level) for line in lines]
        self.kinds = [int(line.kind) for line in lines]
        # A track set in a road on its viaduct, with no bed (`rails.RailLine.flush`).
        self.flush = [bool(getattr(line, "flush", False)) for line in lines]
        self.lines = [None] * len(lines)
        # The street trams' ends and the point next to each: they have no bed.
        self.tram_ends = [
            (np.asarray(line.points[a])[:2], np.asarray(line.points[b])[:2])
            for line in lines if line.level == 0 and line.kind == KIND_TRAM and len(line.points) > 1
            for a, b in ((0, 1), (-1, -2))
        ]
        self.along = [None] * len(lines)
        self.ground = [None] * len(lines)
        self.read = [None] * len(lines)
        self.counts: dict = {}
        # The ground beside the railway's own that is the yard's too, shapely
        # (`yard_margins`), or None.
        self.margins = None
        self._tree = None
        self._bedded = []
        self._all = None
        self._all_tree = None

    def __len__(self) -> int:
        return sum(1 for line in self.lines if line is not None)

    def has(self, index: int) -> bool:
        return 0 <= index < len(self.lines) and self.lines[index] is not None

    def _locate(self, index: int, points) -> np.ndarray:
        import shapely

        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return shapely.line_locate_point(self.lines[index], shapely.points(points))

    def ground_on(self, index: int, points) -> np.ndarray:
        """The ground under the ballast of line `index` at `points` on it."""
        return np.interp(self._locate(index, points), self.along[index], self.ground[index])

    def read_on(self, index: int, points) -> np.ndarray:
        """What the survey read under line `index` nearest each point; NaN
        where it read nothing within a step."""
        at = self._locate(index, points)
        k = np.clip(np.searchsorted(self.along[index], at), 1, len(self.along[index]) - 1)
        k = np.where(np.abs(self.along[index][k - 1] - at) < np.abs(self.along[index][k] - at), k - 1, k)
        out = self.read[index][k]
        return np.where(np.abs(self.along[index][k] - at) <= STEP_M, out, np.nan)

    def _beds(self):
        """The tracks at grade on a ballast bed, and a tree over them."""
        import shapely

        if self._tree is None:
            self._bedded = [
                i for i, line in enumerate(self.lines)
                if line is not None and self.levels[i] == 0
                and PROFILES[self.kinds[i]].ballast_half_width > 0.0
            ]
            self._tree = shapely.STRtree(np.array([self.lines[i] for i in self._bedded], dtype=object))
        return self._bedded, self._tree

    def bed_at(self, x, y, reach: float = BED_REACH_M) -> np.ndarray:
        """The ground under the beds of the tracks at grade within `reach`,
        each weighed by how near it is; NaN with none that near."""
        import shapely

        x = np.atleast_1d(np.asarray(x, dtype=np.float64)).ravel()
        y = np.atleast_1d(np.asarray(y, dtype=np.float64)).ravel()
        out = np.full(x.shape, np.nan)
        bedded, tree = self._beds()
        if not bedded or not len(x):
            return out
        points = shapely.points(x, y)
        found = tree.query(points, predicate="dwithin", distance=reach)
        if not found.shape[1]:
            return out
        at_point, at_line = found
        lines = np.array([self.lines[i] for i in bedded], dtype=object)[at_line]
        distance = shapely.distance(lines, points[at_point])
        along = shapely.line_locate_point(lines, points[at_point])
        z = np.empty(len(at_point))
        for k in np.unique(at_line):
            mine = at_line == k
            i = bedded[int(k)]
            z[mine] = np.interp(along[mine], self.along[i], self.ground[i])
        weight = 1.0 / np.maximum(distance, 0.5) ** 2
        total = np.bincount(at_point, weights=weight, minlength=len(x))
        value = np.bincount(at_point, weights=weight * z, minlength=len(x))
        has = total > 0
        out[has] = value[has] / total[has]
        return out

    def margin_at(self, x, y) -> np.ndarray:
        """The ground under the beds on the yard's `margins` and their
        outline, and NaN off them."""
        import shapely

        x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        out = np.full(x.shape, np.nan)
        if self.margins is None or self.margins.is_empty:
            return out
        on = shapely.dwithin(self.margins, shapely.points(x, y), 0.05)
        out[on] = self.bed_at(x[on], y[on])
        return out

    def bed_points(self, outline) -> np.ndarray:
        """The ground under the ballast of every raised track across `outline`
        (a shapely polygon, RD), a point every `STEP_M` along each: ``(n, 3)``.
        What a deck that carries track is built to (`raised.plan_raised`).
        Track at grade is never on a deck: the tram under the viaduct by
        Utrecht Centraal brought a piece of the deck down to the road. Nor is
        a tram, set in the paving with no bed: its profile is not drawn, and
        a canal bridge it crosses came down 2.5 m to it."""
        import shapely

        if self._all is None:
            self._all = [
                i for i, line in enumerate(self.lines)
                if line is not None and self.levels[i] > 0
                and PROFILES[self.kinds[i]].ballast_half_width > 0.0
            ]
            self._all_tree = shapely.STRtree(np.array([self.lines[i] for i in self._all], dtype=object))
        out = []
        for k in self._all_tree.query(outline, predicate="intersects") if self._all else ():
            i = self._all[int(k)]
            xy = shapely.get_coordinates(shapely.line_interpolate_point(self.lines[i], self.along[i]))
            inside = shapely.contains_xy(outline, xy[:, 0], xy[:, 1])
            if inside.any():
                out.append(np.column_stack([xy[inside], self.ground[i][inside]]))
        return np.concatenate(out) if out else np.zeros((0, 3))

    def street_ends(self) -> np.ndarray:
        """Where a raised track comes off its bridge and runs on as a tram in
        the street: the height of the street at which the rails run on level,
        ``(n, 3)``, at points `STREET_END_M` into the street, across the bed.
        The street's sheet is held to it. Beside Utrecht Centraal the survey
        saw nothing of the last 35 m of the tram's lanes, and their rails met
        the bridge's 0.4 m and 3 m too low."""
        import shapely

        set_in = PROFILES[KIND_TRAM].ballast_lift + PROFILES[KIND_TRAM].rail_height
        out = []
        for i, line in enumerate(self.lines):
            kind = PROFILES[self.kinds[i]]
            half, over = kind.ballast_half_width, kind.ballast_lift + kind.rail_height - set_in
            if self.flush[i]:
                # Set in the road on the bridge as well: level with it.
                over = 0.0
            if line is None or self.levels[i] <= 0 or half <= 0.0:
                continue
            xy = shapely.get_coordinates(line)
            for end in (0, -1):
                on = [there - here for here, there in self.tram_ends
                      if np.hypot(*(here - xy[end])) <= STREET_END_M]
                if not on:
                    continue
                way = on[0] / max(float(np.hypot(*on[0])), 1e-9)
                side = np.linspace(-half, half, 5)[:, None] * [-way[1], way[0]]
                out.append(np.column_stack([xy[end] + STREET_END_M * way + side, np.full(5, self.ground[i][end] + over)]))
        return np.concatenate(out) if out else np.zeros((0, 3))

    def beds(self, near=None) -> list:
        """The tracks at grade on a ballast bed as `tunnels.TrackBed`s, the top
        of the bed along each; only those within their bed of `near` (a
        shapely geometry) where given."""
        import shapely

        from .tunnels import TrackBed

        bedded, _ = self._beds()
        out = []
        for i in bedded:
            half = PROFILES[self.kinds[i]].ballast_half_width
            if near is not None and not shapely.dwithin(near, self.lines[i], half):
                continue
            top = self.ground[i] + PROFILES[self.kinds[i]].ballast_lift
            out.append(TrackBed(self.lines[i], self.along[i], top, half))
        return out


    def footprint(self):
        """What the ballast of the tracks at grade covers, as one shapely
        shape: the track's own ground (`split_on_beds`)."""
        import shapely

        bedded, _ = self._beds()
        strips = [shapely.buffer(self.lines[i], PROFILES[self.kinds[i]].ballast_half_width, cap_style="flat")
                  for i in bedded]
        return shapely.union_all(strips) if strips else shapely.Polygon()


def split_on_beds(areas, footprint, step_m: float = 1.0) -> list:
    """The ground's areas (`layered.GroundArea`) cut along the edge of the
    tracks' ballast (`TrackProfiles.footprint`), each piece the area it was.

    The ground is laid out in squares of several metres between the outlines
    of its areas, and a square across a 3.9 m bed is one plane from its
    corners: wherever those stood on the platform or the bus lane beside the
    track, the ground came up through the ballast, 15% of Utrecht Centraal's.
    Cut there, the ground has an outline along each edge of the bed, laid on
    the bed with the grid under it (`lay_rail_beds`). A piece thinner than
    `step_m` goes with the one beside it: a corner of bed with the ground, a
    strip between two beds with them. One such piece used to keep the whole
    area whole, and the yard on the Maas came up over the harbour's track.

    A bed through grass or a yard is the railway's gravel from then on. The
    ground joins areas of one layer and material before it is laid out
    (`layered.build_layered_ground`), and a bed still called yard was joined
    to the yard again, the cut along it gone.
    """
    import shapely
    from dataclasses import replace

    from .layered import GRASS, ROAD, TERRAIN

    if footprint is None or footprint.is_empty:
        return list(areas)

    def pieces(shape):
        return [(p, p.buffer(-0.5 * step_m).is_empty) for p in shapely.get_parts(shape)
                if p.geom_type == "Polygon" and p.area > 1e-4]

    out = []
    for area in areas:
        if area.level != 0:
            out.append(area)
            continue
        rings = [np.asarray(ring, dtype=np.float64)[:, :2] for ring in area.rings]
        polygon = shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))
        if not polygon.intersects(footprint):
            out.append(area)
            continue
        bed = [p for p, thin in pieces(polygon.intersection(footprint)) if not thin]
        if not bed:
            out.append(area)
            continue
        bed = shapely.union_all(np.array(bed, dtype=object))
        strips = [p for p, thin in pieces(polygon.difference(bed)) if thin and shapely.dwithin(p, bed, 1e-6)]
        if strips:
            bed = shapely.union_all(np.array([bed, *strips], dtype=object))
        own = replace(area, layer=ROAD, material="Grind", functie="spoorbaan") if area.layer in (TERRAIN, GRASS) else area
        for piece, kept in [(p, own) for p, _ in pieces(bed)] + [(p, area) for p, _ in pieces(polygon.difference(bed))]:
            # Closed rings, as the BGT's are (`surfaces`).
            out.append(replace(kept, rings=[np.asarray(piece.exterior.coords)]
                               + [np.asarray(hole.coords) for hole in piece.interiors]))
    return out


def _window_low(dsm, xy: np.ndarray, tangent: np.ndarray) -> np.ndarray:
    """The surface model's low end round each point: `DSM_PERCENTILE` of its
    cells within `WINDOW_M`, along the track and across it."""
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    steps = np.arange(-WINDOW_M, WINDOW_M + 1e-9, WINDOW_STEP_M)
    cells = []
    for u in steps:
        for v in steps:
            probe = xy + u * normal + v * tangent
            cells.append(np.asarray(dsm(probe[:, 0], probe[:, 1]), dtype=np.float64))
    cells = np.column_stack(cells)
    out = np.full(len(xy), np.nan)
    enough = np.isfinite(cells).sum(axis=1) >= max(3, cells.shape[1] // 4)
    if enough.any():
        out[enough] = np.nanpercentile(cells[enough], DSM_PERCENTILE, axis=1)
    return out


def _lipschitz(z: np.ndarray, rise: np.ndarray) -> np.ndarray:
    """The nearest profile to `z` that climbs no more than `rise` between
    neighbouring knots: halfway between the highest and the lowest such
    profile under and over it (McShane and Whitney)."""
    tau = np.concatenate([[0.0], np.cumsum(rise)])
    upper = np.minimum(
        np.minimum.accumulate(z - tau) + tau,
        np.minimum.accumulate((z + tau)[::-1])[::-1] - tau,
    )
    lower = np.maximum(
        np.maximum.accumulate(z + tau) - tau,
        np.maximum.accumulate((z - tau)[::-1])[::-1] + tau,
    )
    return 0.5 * (upper + lower)


def _banded_solve(d0, d1, d2, b) -> np.ndarray:
    """Solve a symmetric positive definite system given by its diagonal and
    the two bands beside it (`d1[i]` is row i, column i + 1; `d2[i]` column
    i + 2), by Cholesky: a run is thousands of knots, and every one of them
    talks to two neighbours either way only."""
    n = len(d0)
    d0, d1, d2, b = d0.tolist(), d1.tolist(), d2.tolist(), b.tolist()
    l0, l1, l2 = [0.0] * n, [0.0] * n, [0.0] * n  # L[i][i], L[i][i-1], L[i][i-2]
    for i in range(n):
        x2 = d2[i - 2] / l0[i - 2] if i >= 2 else 0.0
        x1 = (d1[i - 1] - x2 * l1[i - 1]) / l0[i - 1] if i >= 1 else 0.0
        l2[i], l1[i] = x2, x1
        l0[i] = math.sqrt(max(d0[i] - x1 * x1 - x2 * x2, 1e-300))
    y = [0.0] * n
    for i in range(n):
        v = b[i]
        if i >= 1:
            v -= l1[i] * y[i - 1]
        if i >= 2:
            v -= l2[i] * y[i - 2]
        y[i] = v / l0[i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        v = y[i]
        if i + 1 < n:
            v -= l1[i + 1] * x[i + 1]
        if i + 2 < n:
            v -= l2[i + 2] * x[i + 2]
        x[i] = v / l0[i]
    return np.asarray(x)


def fit_profile(s: np.ndarray, y: np.ndarray, w: np.ndarray, length: float, grade,
                *, fixed=None) -> tuple[np.ndarray, np.ndarray]:
    """A smooth profile through readings `y` at `s` along a run `length`
    long, weighed `w`, as knots and the heights at them.

    `grade` is the steepest climb, one value or one per knot. `fixed` marks
    the readings that are not weighed again by how well they fit: the heights
    taken from another run at a switch.
    """
    n = max(2, int(math.ceil(length / KNOT_M)) + 1)
    t = np.linspace(0.0, max(length, 1e-6), n)
    h = float(t[1] - t[0])
    s = np.clip(np.asarray(s, dtype=np.float64), 0.0, t[-1])
    y = np.asarray(y, dtype=np.float64)
    base = np.asarray(w, dtype=np.float64)
    fixed = np.zeros(len(s), dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool)
    k = np.clip((s / h).astype(np.int64), 0, n - 2)
    f = (s - t[k]) / h

    # Bending, integrated along the run; and a trace of climbing, so a run
    # read at one point only comes out level rather than undetermined. Kept
    # as bands: the diagonal and the two beside it.
    smooth = WEIGHT_DTM / STEP_M * (SMOOTH_M / (2.0 * math.pi)) ** 4 / h ** 3
    p0, p1, p2 = np.zeros(n), np.zeros(n - 1), np.zeros(max(n - 2, 0))
    rows = np.arange(n - 2)
    coef = (1.0, -2.0, 1.0)
    for a in range(3):
        for c in range(a, 3):
            band = (p0, p1, p2)[c - a]
            np.add.at(band, rows + a, smooth * coef[a] * coef[c])
    p0 += 1e-6 * np.bincount(np.r_[np.arange(n - 1), np.arange(1, n)], minlength=n)
    p1 -= 1e-6

    def solve(weight, pulls=None):
        a, c = 1.0 - f, f
        d0 = p0 + np.bincount(k, weight * a * a, n) + np.bincount(k + 1, weight * c * c, n)
        d1 = p1 + np.bincount(k, weight * a * c, n - 1)[: n - 1]
        b = np.bincount(k, weight * a * y, n) + np.bincount(k + 1, weight * c * y, n)
        if pulls:
            stiff = 1e3 * float(d0.max())
            for j, target in pulls.items():
                d0[j] += stiff
                d0[j + 1] += stiff
                d1[j] -= stiff
                b[j] -= stiff * target
                b[j + 1] += stiff * target
        return _banded_solve(d0, d1, p2, b)

    weight = base.copy()
    z = solve(weight)
    for _ in range(ROBUST_PASSES):
        residual = y - ((1.0 - f) * z[k] + f * z[k + 1])
        weight = np.where(fixed, base, base / (1.0 + (residual / ROBUST_M) ** 2))
        z = solve(weight)

    # No steeper than the grade: where it is, the climb is held at it and the
    # rest fitted round that, until nothing more is too steep.
    limit = np.broadcast_to(np.asarray(grade, dtype=np.float64), (n,))
    rise = np.minimum(limit[:-1], limit[1:]) * h
    pulls = {}
    for _ in range(20):
        step = np.diff(z)
        steep = np.flatnonzero(np.abs(step) > rise + 1e-6)
        fresh = [int(j) for j in steep if int(j) not in pulls]
        if not fresh:
            break
        for j in fresh:
            pulls[j] = float(np.sign(step[j]) * rise[j])
        z = solve(weight, pulls)
    return t, _lipschitz(z, rise)


def _bed_lift(line) -> float:
    """How far the top of a track's bed is over the ground it lies on: none
    for one set in a road on its viaduct (`rails.RailLine.flush`), whose bed
    the survey reads as the road."""
    kind = KIND_TRAM if getattr(line, "flush", False) else line.kind
    return PROFILES[kind].ballast_lift


def plan_profiles(lines, *, dtm=None, dsm=None, fallback=None, platforms=(), deck_at=None) -> TrackProfiles:
    """The bed of every track at or above ground in `lines` (`rails.RailLine`s,
    as `RailSet.lines`), one run at a time (`runs`).

    `dtm(x, y)` and `dsm(x, y)` are the raw terrain and surface models, NaN
    where they saw nothing; `fallback(x, y)` the gridded terrain, read only
    along a run neither of them saw. `platforms` are outlines (shapely), along
    which the bed keeps to `PLATFORM_GRADE`. `deck_at(x, y)` is the top of
    the decks as planned, NaN off them: a track on a viaduct lies on it, and
    the run carries on from it without a step. The ground stage plans the
    profiles before the decks are; the rails stage again with them.
    """
    import shapely

    out = TrackProfiles(lines)
    zone = None
    if platforms:
        zone = shapely.union_all(np.array(list(platforms), dtype=object)).buffer(PLATFORM_ZONE_M)
        shapely.prepare(zone)
    done = []  # (LineString of a fitted run, along it, top)
    counts = {"runs": 0, "readings_terrain": 0, "readings_surface": 0, "readings_deck": 0,
              "readings_left_out": 0, "readings_deck_off_the_survey": 0, "runs_on_the_grid": 0, "runs_joined_at_a_switch": 0}

    pieces = runs(lines)
    geometry = []
    for run in pieces:
        xy, starts = [], []
        offset = 0.0
        for index, backwards in run:
            points = np.asarray(lines[index].points, dtype=np.float64)[:, :2]
            points = points[::-1] if backwards else points
            if xy:
                offset += float(np.linalg.norm(points[0] - xy[-1][-1]))
            starts.append(offset)
            offset += float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
            xy.append(points)
        geometry.append((run, xy, starts, offset))
    geometry.sort(key=lambda g: -g[3])

    for run, xy, starts, length in geometry:
        if length < 1e-6:
            continue
        points = np.concatenate(xy)
        along = np.concatenate([
            start + np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
            for start, p in zip(starts, xy)
        ])
        keep = np.concatenate([[True], np.diff(along) > 1e-9])
        points, along = points[keep], along[keep]
        s = np.append(np.arange(0.0, length, STEP_M), length)
        at = np.column_stack([np.interp(s, along, points[:, 0]), np.interp(s, along, points[:, 1])])
        ahead = np.column_stack([np.interp(s + 0.5, along, points[:, 0]), np.interp(s + 0.5, along, points[:, 1])])
        behind = np.column_stack([np.interp(s - 0.5, along, points[:, 0]), np.interp(s - 0.5, along, points[:, 1])])
        tangent = ahead - behind
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-9)[:, None]
        piece = np.clip(np.searchsorted(np.asarray(starts), s, side="right") - 1, 0, len(run) - 1)
        level = np.array([lines[run[p][0]].level for p in piece])
        kind = lines[run[0][0]].kind

        read = np.full(len(s), np.nan)
        source = np.zeros(len(s), dtype=np.int8)  # 1 terrain, 2 surface under a hole, 3 surface on a deck, 4 the deck as planned, -1 a deck off the survey
        if dtm is not None:
            ground = level == 0
            read[ground] = np.asarray(dtm(at[ground, 0], at[ground, 1]), dtype=np.float64)
            source[ground & np.isfinite(read)] = 1
        if deck_at is not None and (level > 0).any():
            lengths = np.array([float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in xy])
            inner = s - np.asarray(starts)[piece]
            deck = (level > 0) & (inner > DECK_EDGE_M) & (inner < lengths[piece] - DECK_EDGE_M)
            planned = np.full(len(s), np.nan)
            planned[deck] = np.asarray(deck_at(at[deck, 0], at[deck, 1]), dtype=np.float64)
            on = np.isfinite(planned)
            read[on] = planned[on] + np.array([_bed_lift(lines[run[p][0]]) for p in piece[on]])
            source[on] = 4
            if dsm is not None and on.any():
                seen = np.full(len(s), np.nan)
                seen[on] = _window_low(dsm, at[on], tangent[on])
                off = on & np.isfinite(seen) & (np.abs(read - seen) > DECK_OFF_M)
                read[off], source[off] = np.nan, -1
                counts["readings_deck_off_the_survey"] += int(off.sum())
        if dsm is not None:
            want = ~np.isfinite(read) & (source == 0)
            if want.any():
                read[want] = _window_low(dsm, at[want], tangent[want])
                source[want & np.isfinite(read)] = np.where(level[want & np.isfinite(read)] > 0, 3, 2)

        # Where the run starts on a fitted one, it starts at its height there.
        pin_s, pin_z = [], []
        for end_s, end_xy in ((0.0, at[0]), (length, at[-1])):
            point = shapely.Point(end_xy)
            best = None
            for line, run_along, run_top in done:
                d = float(line.distance(point))
                if d <= PIN_M and (best is None or d < best[0]):
                    best = (d, float(np.interp(line.project(point), run_along, run_top)))
            if best is not None:
                pin_s.append(end_s)
                pin_z.append(best[1])
        if pin_s:
            counts["runs_joined_at_a_switch"] += 1

        grade = GRADE.get(kind, GRADE[KIND_TRAIN])
        n_knots = max(2, int(math.ceil(length / KNOT_M)) + 1)
        knots_s = np.linspace(0.0, length, n_knots)
        knot_grade = np.full(n_knots, grade)
        if zone is not None:
            knot_xy = np.column_stack([np.interp(knots_s, along, points[:, 0]), np.interp(knots_s, along, points[:, 1])])
            knot_grade[shapely.contains_xy(zone, knot_xy[:, 0], knot_xy[:, 1])] = min(PLATFORM_GRADE, grade)

        # The first fit, on what is read where nothing stands over the track:
        # the terrain model, a deck, the switches.
        firm = (source == 1) | (source >= 3)
        hole = source == 2
        weight = np.select([source == 1, source == 4], [WEIGHT_DTM, WEIGHT_DECK], WEIGHT_DSM)

        def fit(use):
            fs = np.concatenate([s[use], pin_s])
            fy = np.concatenate([read[use], pin_z])
            fw = np.concatenate([weight[use], np.full(len(pin_s), WEIGHT_PIN)])
            fixed = np.concatenate([source[use] == 4, np.ones(len(pin_s), dtype=bool)])
            return fit_profile(fs, fy, fw, length, knot_grade, fixed=fixed)

        if (firm.sum() + len(pin_s)) >= 2:
            t, z = fit(firm)
            guess = np.interp(s, t, z)
            far = hole & (np.abs(read - guess) > REJECT_M)
            counts["readings_left_out"] += int(far.sum())
            hole &= ~far
        use = firm | hole
        if use.sum() + len(pin_s) < 2:
            if fallback is None:
                continue
            read = np.asarray(fallback(at[:, 0], at[:, 1]), dtype=np.float64)
            weight = np.full(len(s), WEIGHT_FILL)
            use = np.isfinite(read)
            source[:] = 0
            counts["runs_on_the_grid"] += 1
            if use.sum() + len(pin_s) < 2:
                continue
        t, z = fit(use)
        counts["runs"] += 1
        counts["readings_terrain"] += int((use & (source == 1)).sum())
        counts["readings_surface"] += int((use & ((source == 2) | (source == 3))).sum())
        counts["readings_deck"] += int((use & (source == 4)).sum())
        read = np.where(use & (source > 0), read, np.nan)

        done.append((shapely.LineString(points), t, z))
        for (index, backwards), start, p in zip(run, starts, xy):
            total = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            mine = np.append(np.arange(0.0, total, STEP_M), total)
            run_s = start + (total - mine if backwards else mine)
            lift = _bed_lift(lines[index])
            out.lines[index] = shapely.LineString(np.asarray(lines[index].points, dtype=np.float64)[:, :2])
            out.along[index] = mine
            out.ground[index] = np.interp(run_s, t, z) - lift
            # NaN next to a step nothing was read at.
            out.read[index] = np.interp(run_s, s, read)
    counts["tracks"] = len(out)
    out.counts = counts
    LOG.info(
        "track profiles: %d tracks in %d runs, %d joined at a switch; %d readings of the "
        "terrain model, %d of the surface model, %d left out (a roof or a train over the track); "
        "%d of the decks, %d left out (off the survey)",
        counts["tracks"], counts["runs"], counts["runs_joined_at_a_switch"],
        counts["readings_terrain"], counts["readings_surface"], counts["readings_left_out"],
        counts["readings_deck"], counts["readings_deck_off_the_survey"],
    )
    return out


def rail_areas(areas) -> list:
    """The railway's own ground, as shapely polygons: of the layered ground's
    `areas` (`layered.GroundArea`), those at ground level that are a track
    bed or a level crossing (`RAIL_AREA_FUNCTIONS`). Not the platforms: the
    survey reads their tops, and the ground under them is their own body's
    business (`platforms.build_platforms`)."""
    import shapely

    out = []
    for area in areas or ():
        function = str(area.functie or "").lower()
        if area.level != 0 or not any(word in function for word in RAIL_AREA_FUNCTIONS):
            continue
        rings = [np.asarray(ring, dtype=np.float64)[:, :2] for ring in area.rings]
        polygon = shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))
        if not polygon.is_empty:
            out.append(polygon)
    return out


def yard_margins(rail, shapes, profiles: TrackProfiles, *, dtm, dsm) -> list[int]:
    """Which of `shapes` (shapely) are the yard's own ground beside `rail`, the
    railway's areas (`rail_areas`): paving the BGT gives no track, or a
    building, at the height of the beds where the bare-earth model saw nothing.

    Along the yard of Utrecht Centraal a strip 1.6 m wide runs between the
    tracks and the noise barrier on the edge of the wall over the path below.
    Taken for a street, it sloped from the one to the other, 3.5 m, and the
    barrier stood on the slope. Out from the railway, so one beside a margin
    is a margin too. Returns their places in `shapes`.
    """
    import shapely

    found: list[int] = []
    if not len(profiles) or not len(rail):
        return found
    yard = shapely.union_all(np.array(list(rail), dtype=object))
    left = dict(enumerate(shapes))
    while True:
        near = [i for i, shape in left.items() if shape.dwithin(yard, MARGIN_NEAR_M)]
        new = []
        for i in near:
            shape = left.pop(i)
            x0, y0, x1, y1 = shape.bounds
            x, y = np.meshgrid(np.arange(x0, x1, MARGIN_STEP_M) + MARGIN_STEP_M / 2.0,
                               np.arange(y0, y1, MARGIN_STEP_M) + MARGIN_STEP_M / 2.0)
            on = shapely.contains_xy(shape, x, y)
            x, y = x[on], y[on]
            if not len(x) or np.isfinite(dtm(x, y)).mean() > MARGIN_SEEN:
                continue
            over = np.asarray(dsm(x, y), dtype=np.float64) - profiles.bed_at(x, y)
            known = np.isfinite(over)
            if known.mean() > 0.5 and abs(np.percentile(over[known], DSM_PERCENTILE)) <= MARGIN_LEVEL_M:
                new.append(i)
        if not new:
            return sorted(found)
        found += new
        yard = shapely.union_all(np.array([yard, *(shapes[i] for i in new)], dtype=object))


def lay_rail_beds(terrain, profiles: TrackProfiles, areas) -> tuple[dict, np.ndarray]:
    """Lay the terrain grid in the railway's own areas on the beds, in place.

    `areas` are shapely polygons (`rail_areas`). Every node of the grid in
    one, and within `BED_REACH_M` of a track at grade, takes the ground under
    the beds round it (`TrackProfiles.bed_at`), raised or lowered: under the
    roof over Utrecht Centraal the survey saw nothing there, and the grid had
    filled the hole from the bus station beyond a retaining wall and the
    platforms: a basin with ridges along it. `heights` and `measured` both
    change: the ground is built from them. Returns what moved, and a mask of
    the nodes laid.
    """
    import shapely

    xs = np.asarray(terrain.xs, dtype=np.float64)
    ys = np.asarray(terrain.ys, dtype=np.float64)
    laid = np.zeros(terrain.heights.shape, dtype=bool)
    stats = {"nodes_laid": 0, "nodes_raised": 0, "nodes_lowered": 0,
             "largest_raise_m": 0.0, "largest_drop_m": 0.0}
    if not len(profiles) or not areas:
        return stats, laid
    inside = np.zeros(terrain.heights.shape, dtype=bool)
    for polygon in areas:
        if polygon is None or polygon.is_empty:
            continue
        x0, y0, x1, y1 = polygon.bounds
        cols = np.flatnonzero((xs >= x0) & (xs <= x1))
        rows = np.flatnonzero((ys >= y0) & (ys <= y1))
        if not len(cols) or not len(rows):
            continue
        gx, gy = np.meshgrid(xs[cols], ys[rows])
        hit = shapely.contains_xy(polygon, gx, gy)
        inside[np.ix_(rows, cols)] |= hit
    r, c = np.nonzero(inside)
    if not len(r):
        return stats, laid
    bed = profiles.bed_at(xs[c], ys[r])
    known = np.isfinite(bed)
    r, c, bed = r[known], c[known], bed[known]
    if not len(r):
        return stats, laid
    measured = terrain.measured if terrain.measured is not None else terrain.heights
    move = bed - measured[r, c].astype(np.float64)
    for grid in {id(terrain.heights): terrain.heights, id(measured): measured}.values():
        grid[r, c] = bed.astype(grid.dtype)
    laid[r, c] = True
    up, down = move > 0.01, move < -0.01
    stats = {
        "nodes_laid": int(len(r)),
        "nodes_raised": int(up.sum()),
        "nodes_lowered": int(down.sum()),
        "largest_raise_m": round(float(move.max()), 2) if up.any() else 0.0,
        "largest_drop_m": round(float(-move.min()), 2) if down.any() else 0.0,
    }
    return stats, laid


__all__ = [
    "BED_REACH_M",
    "GRADE",
    "JOIN_ANGLE_DEG",
    "JOIN_M",
    "PLATFORM_GRADE",
    "PLATFORM_ZONE_M",
    "RAIL_AREA_FUNCTIONS",
    "SMOOTH_M",
    "TrackProfiles",
    "fit_profile",
    "lay_rail_beds",
    "plan_profiles",
    "rail_areas",
    "runs",
    "split_on_beds",
    "yard_margins",
]
