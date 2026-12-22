"""Where a traffic sign's pole stands.

The register has each sign where the survey car saw its plate, and a plate
is not always over ground a pole can stand on. Over Utrecht centre 41 of 751
poles stood wrong: the bike-parking bans on two canal bridges are recorded
on the parapets' very edge, and one stood in the canal and four on the
wharf under a deck; others stood in a garden wall, in the crown of a
retaining wall or inside a shop. The records are joined into poles (`group_poles`), and
each pole is stood one of three ways (`place_poles`):

- **Mounted** (`Site.mount`). Within `MOUNT_M` of a wall, fence, railing,
  quay wall, retaining wall or a deck's edge, a pole is fixed to it. It
  stands `CLEAR_M` off the face on the side it serves -- a street, a path or
  a deck, never the water, and where the two sides are a step apart the
  upper one -- its foot on that side's surface.
- **Moved.** In the water, in a building or in a wall with nothing to mount
  on, it goes to the nearest free ground within `MOVE_M`; on a carriageway
  (`KEEP_OFF`), within `MOVE_OUT`. With none it is left out, and counted.
- **Left** where the register has it, on the deck or on the ground under it
  as the BGT has the ground there (`Site.on_deck`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .layered import MOTORWAY, ROAD, WALKWAY
from .plan import DRIVEN
from .street_objects import MOVE_OUT_M, Footprints, water_lookup
from .structures import DECK_EDGE_M, KIND_DECK

# A pole stands this far off the face it is fixed to, and as far clear of the
# water, the buildings and every other wall.
CLEAR_M = 0.15
# A sign recorded this close to a barrier is on it.
MOUNT_M = 0.5
# The two sides of a barrier further apart in height than this are a step,
# and a sign on it serves the upper one: the deck over the wharf, the street
# over the canal bank. A kerb, a planter's edge or a low garden wall is not.
STEP_M = 1.0
# As far as a pole is moved to stand free: as far as a lamp post is moved out
# of a building.
MOVE_M = MOVE_OUT_M
# A pole this far off a face is free of it: a hair inside `CLEAR_M`, so one
# set exactly `CLEAR_M` off is.
FREE_M = CLEAR_M - 0.01
# The ground a pole keeps off, by the start of the BGT's word for it
# (`GroundArea.functie`): where anything drives, rides, parks or runs on
# rails. The register has a sign where the survey car saw its plate, and over
# Utrecht centre 61 poles stood in a lane, the no-entry sign on a car park's
# ramp among them. Against a building or a wall (`AGAINST_M`) a pole is fixed
# to it, on whatever is there: a street with no pavement, a bridge whose road
# runs to the parapet.
KEEP_OFF = DRIVEN + ("fietspad", "parkeervlak", "inrit", "spoorbaan", "overweg")
# How far a pole is moved to stand free of each thing it may not stand in
# (`Site.conflicts`): off a carriageway across two lanes, as a car in one
# records a sign at the far kerb.
MOVE_OUT = {"water": MOVE_M, "building": MOVE_M, "wall": MOVE_M, "carriageway": 6.0}
# The search step, along a side and round a pole.
PROBE_M = 0.05
# As close to a building or a wall as a pole fixed to it stands, give or take
# a step of the search. Half a metre off the ramp's wall was still in its lane.
AGAINST_M = CLEAR_M + PROBE_M
# Beside a pole, for what its foot is weighed against (`Site.step_below`).
BESIDE_M = 0.3
# Within this of the nearest road surface, the road settles whether a pole
# where the BGT has ground both on a deck and under it stands on the bridge.
ROAD_VOTE_M = 8.0
# The barrier styles a sign is fixed to, by `barriers.LINE_STYLES` and
# `AREA_STYLES` name. Not a hedge: a pole stands in the hedge it pokes out of.
MOUNTS = frozenset({
    "fence", "wall", "quay_wall", "bank_protection", "noise_barrier", "sheet_pile",
})
# The ground layers (`layered`) that are a street or a path: what a sign
# serves, and what a pole stands on under a viaduct. Earth and grass under a
# bridge are its banks.
PAVED = frozenset({ROAD, MOTORWAY, WALKWAY})
# Eight directions, for what is within a distance of a point.
_RING = np.array([[math.cos(a), math.sin(a)] for a in np.radians(np.arange(0.0, 360.0, 45.0))])


# ---------------------------------------------------------------------------
# Poles from records
# ---------------------------------------------------------------------------


def group_poles(signs: list, merge_m: float) -> np.ndarray:
    """Join signs closer than `merge_m` into one pole. Returns pole centres.

    Single linkage over a grid, so a pole of five signs spread a metre along
    the kerb is one pole however its records happen to be ordered. Overhead
    signs hang on their own and get no pole.
    """
    standing = [i for i, s in enumerate(signs) if not s.overhead]
    parent = {i: i for i in standing}

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cell = max(merge_m, 1e-3)
    grid: dict[tuple[int, int], list[int]] = {}
    for i in standing:
        key = (int(math.floor(signs[i].x / cell)), int(math.floor(signs[i].y / cell)))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((key[0] + dx, key[1] + dy), ()):
                    if math.hypot(signs[i].x - signs[j].x, signs[i].y - signs[j].y) <= merge_m:
                        parent[root(i)] = root(j)
        grid.setdefault(key, []).append(i)

    poles: dict[int, int] = {}
    centres: list[list[float]] = []
    members: list[list[int]] = []
    for i in standing:
        r = root(i)
        if r not in poles:
            poles[r] = len(centres)
            centres.append([0.0, 0.0])
            members.append([])
        members[poles[r]].append(i)
        signs[i].pole = poles[r]
    for p, group in enumerate(members):
        centres[p] = [
            float(np.mean([signs[i].x for i in group])),
            float(np.mean([signs[i].y for i in group])),
        ]
    return np.asarray(centres, dtype=np.float64).reshape(-1, 2)


# ---------------------------------------------------------------------------
# What a pole stands among
# ---------------------------------------------------------------------------


@dataclass
class Barrier:
    """A wall, fence or deck edge a pole may be fixed to, in RD."""

    shape: object
    # Half a line's thickness; an outline's own edge is its face.
    half: float = 0.0
    # A deck's outline: stood on inside, not a wall to keep out of.
    deck: bool = False
    # Up on a deck (the BGT's level 1 and up): a parapet over the road.
    raised: bool = False


class _Side(NamedTuple):
    """One place beside a barrier a pole could stand (`Site.mount`)."""

    at: np.ndarray
    height: float
    deck: bool
    walkable: bool
    distance: float
    own: bool


def bgt_barriers(plan) -> list[Barrier]:
    """The BGT's walls, fences, railings and quay walls that signs are fixed
    to, as the plan read them (`plan.Plan.features`); none without one."""
    import shapely
    from shapely.geometry import shape

    from .barriers import AREA_STYLES, LINE_STYLES, feature_type

    tables = {**LINE_STYLES, **AREA_STYLES}
    collections = sorted({c for (c, _), style in tables.items() if style.name in MOUNTS})
    out: list[Barrier] = []
    for collection in collections if plan is not None else ():
        for feature in plan.features(collection):
            properties = feature.get("properties") or {}
            style = tables.get((collection, feature_type(properties)))
            if style is None or style.name not in MOUNTS:
                continue
            try:
                level = int(properties.get("relatieve_hoogteligging") or 0)
                geometry = shapely.force_2d(shape(feature.get("geometry")))
            except Exception:  # noqa: BLE001 - one broken record
                continue
            if level < 0:  # in a tunnel, where the barriers stage leaves it out
                continue
            for part in getattr(geometry, "geoms", [geometry]):
                if not part.is_empty:
                    out.append(Barrier(part, half=0.5 * style.thickness_m, raised=level > 0))
    return out


def _polygons(parts) -> tuple[list, list]:
    """Shapely polygons of BGT parts with ``rings``, and the parts kept."""
    import shapely

    polygons, kept = [], []
    for part in parts or ():
        try:
            rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in part.rings]
            polygons.append(shapely.Polygon(rings[0], rings[1:]))
        except Exception:  # noqa: BLE001 - one bad ring is not a reason to stop
            continue
        kept.append(part)
    return polygons, kept


class Site:
    """What a pole may stand on and what it may not, over one area.

    `surface_at(x, y)` is the ground as drawn (`terrain.surface`) and
    `deck_at(x, y, reach)` the top of a deck (`DeckPlan.at`), NaN off one.
    `barriers` are what a sign is fixed to, the decks' outlines among them.
    `water_at(x, y)` is True in the water (`street_objects.water_lookup`);
    `footprints` the buildings seen from above, less the `passages` cut
    under them for the roads and the water that run through
    (`passages.cut_passages`). `roads` are the BGT road surfaces and `areas`
    every BGT ground polygon (`surfaces.SurfaceSet`), each with its
    ``level``, and with its ``functie`` the ones a pole keeps off
    (`KEEP_OFF`). Past the `bounds` (a `BBox`) nothing is known, and no pole
    goes there.
    """

    def __init__(self, *, surface_at, deck_at=None, barriers=(), water_at=None,
                 footprints: Footprints | None = None, passages=(), roads=(), areas=(), bounds=None) -> None:
        import shapely

        self.surface_at = surface_at
        self.deck_at = deck_at
        self.water_at = water_at
        self.solid = footprints.union if footprints is not None else None
        if self.solid is not None and len(passages):
            self.solid = self.solid.difference(shapely.union_all(np.array(list(passages), dtype=object)))
        if self.solid is not None:
            shapely.prepare(self.solid)
        self.barriers = list(barriers)
        self._edges = shapely.STRtree([b.shape for b in self.barriers]) if self.barriers else None
        self._reach = MOUNT_M + max((b.half for b in self.barriers), default=0.0)
        walls = [b for b in self.barriers if not b.deck]
        self._walls = shapely.STRtree([b.shape.buffer(b.half) if b.half > 0 else b.shape
                                       for b in walls]) if walls else None
        self._wall_raised = np.array([b.raised for b in walls], dtype=bool)
        polygons, kept = _polygons(roads)
        self._roads = shapely.STRtree(polygons) if polygons else None
        self._road_levels = np.array([int(getattr(p, "level", 0)) for p in kept], dtype=np.int64)
        polygons, kept = _polygons(areas)
        self._areas = shapely.STRtree(polygons) if polygons else None
        self._area_levels = np.array([int(getattr(a, "level", 0)) for a in kept], dtype=np.int64)
        self._area_paved = np.array([getattr(a, "layer", None) in PAVED for a in kept], dtype=bool)
        self._area_off = np.array([str(getattr(a, "functie", "") or "").strip().lower().startswith(KEEP_OFF)
                                   for a in kept], dtype=bool)
        self.bounds = bounds

    # -- what is where ------------------------------------------------------

    def deck(self, x, y, reach: float = 0.0) -> np.ndarray:
        x, y = _xy(x, y)
        if self.deck_at is None:
            return np.full(len(x), np.nan)
        return np.asarray(self.deck_at(x, y, reach=reach), dtype=np.float64).reshape(len(x))

    def ground(self, x, y) -> np.ndarray:
        x, y = _xy(x, y)
        return np.asarray(self.surface_at(x, y), dtype=np.float64).reshape(len(x))

    def raised(self, x, y) -> np.ndarray:
        """Whether the road surface nearest each point is above the ground.
        With no road surfaces to ask, a deck too low to drive under is."""
        import shapely

        x, y = _xy(x, y)
        if self._roads is None:
            return (self.deck(x, y) - self.ground(x, y)) < 4.0
        out = np.zeros(len(x), dtype=bool)
        for i in range(len(x)):
            hit = self._roads.query_nearest(
                shapely.Point(x[i], y[i]), max_distance=ROAD_VOTE_M, all_matches=False
            )
            out[i] = bool(len(hit)) and self._road_levels[int(hit[0])] > 0
        return out

    def on_deck(self, x, y, inside=True) -> np.ndarray:
        """Whether a pole at each point, on a deck's outline or `inside` it,
        stands on the deck rather than on the ground under it or beside it.

        The BGT draws the ground at both: the footpath at level 0 under a
        tram viaduct, the road at level 1 on a canal bridge. Ground above
        and none below, and the pole is on the deck; a road or a path below
        (`PAVED`) and none above, under it. With no ground to stand on under
        the deck -- the canal, a bridge's abutment, the earth of the bank --
        it is on the deck; just outside the outline any ground at level 0 is
        the ground beside the bridge. Where the BGT has ground both above and
        below, the nearest road settles it (`raised`), as it does with no
        ground polygons to ask.
        """
        import shapely

        x, y = _xy(x, y)
        if self._areas is None:
            return self.raised(x, y)
        inside = np.broadcast_to(np.asarray(inside, dtype=bool), x.shape)
        above = np.zeros(len(x), dtype=bool)
        below = np.zeros(len(x), dtype=bool)
        paved = np.zeros(len(x), dtype=bool)
        hit, area = self._areas.query(shapely.points(x, y), predicate="intersects")
        levels = self._area_levels[area]
        above[hit[levels > 0]] = True
        below[hit[levels <= 0]] = True
        paved[hit[(levels <= 0) & (self._area_paved[area] | ~inside[hit])]] = True
        out = np.where(above, ~below, ~paved)
        both = above & below
        if both.any():
            out[both] = self.raised(x[both], y[both])
        return out

    def stand(self, x, y, reach: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """The surface a pole stands on at each point, and whether it is a
        deck's: the deck where it is on one (`on_deck`), else the ground as
        drawn."""
        x, y = _xy(x, y)
        deck = self.deck(x, y, reach)
        on = np.isfinite(deck)
        if on.any():
            inside = np.isfinite(self.deck(x[on], y[on])) if reach > 0 else True
            on[on] = self.on_deck(x[on], y[on], inside)
        return np.where(on, deck, self.ground(x, y)), on

    def conflicts(self, x, y, clear: float = CLEAR_M) -> dict[str, np.ndarray]:
        """Which points are within `clear` of the water (and not on a deck
        over it), of a building, of a wall's body, or of a carriageway at
        their own level (`KEEP_OFF`) and not against a building or a wall."""
        import shapely

        x, y = _xy(x, y)
        points = shapely.points(x, y)
        out = {name: np.zeros(len(x), dtype=bool) for name in MOVE_OUT}
        if self.water_at is not None and len(x):
            probes = [np.zeros(2)] + ([d * clear for d in _RING] if clear > 0 else [])
            wet = np.array([
                any(bool(self.water_at(x[i] + d[0], y[i] + d[1])) for d in probes)
                for i in range(len(x))
            ])
            if wet.any():
                deck = self.deck(x[wet], y[wet])
                over = np.isfinite(deck)
                over[over] = self.on_deck(x[wet][over], y[wet][over])
                wet[wet] = ~over
            out["water"] = wet
        if self.solid is not None:
            out["building"] = np.asarray(shapely.dwithin(self.solid, points, clear), dtype=bool)
        if self._walls is not None and len(x):
            hit, _ = self._walls.query(points, predicate="dwithin", distance=clear)
            out["wall"][hit] = True
        if self._areas is not None and len(x):
            hit, area = self._areas.query(points, predicate="dwithin", distance=clear)
            hit, area = hit[self._area_off[area]], area[self._area_off[area]]
            near = np.unique(hit)
            raised = np.zeros(len(x), dtype=bool)
            raised[near] = self.stand(x[near], y[near])[1]
            road = out["carriageway"]
            road[hit[(self._area_levels[area] > 0) == raised[hit]]] = True
            if road.any():
                against = np.zeros(int(road.sum()), dtype=bool)
                if self.solid is not None:
                    against |= np.asarray(shapely.dwithin(self.solid, points[road], AGAINST_M), dtype=bool)
                if self._walls is not None:
                    # A parapet up on a deck holds no pole on the road under it.
                    i, wall = self._walls.query(points[road], predicate="dwithin", distance=AGAINST_M)
                    against[i[self._wall_raised[wall] == raised[road][i]]] = True
                road[road] = ~against
        return out

    def blocked(self, x, y, *, traffic: bool = True) -> np.ndarray:
        """Where a pole may not stand: in the water, a building or a wall,
        with `traffic` on a carriageway, or past the `bounds`."""
        x, y = _xy(x, y)
        found = self.conflicts(x, y, FREE_M)
        out = found["water"] | found["building"] | found["wall"] | (found["carriageway"] & traffic)
        if self.bounds is not None:
            b = self.bounds
            out |= (x < b.xmin) | (x > b.xmax) | (y < b.ymin) | (y > b.ymax)
        return out

    def step_below(self, x, y, foot) -> np.ndarray:
        """How far each pole off the streets, the paths and the decks stands
        below one of them `BESIDE_M` away: well over nothing, and it stands
        at the foot of a step whose top it serves -- on the wharf under the
        bridge, in the bank under the quay. Nought for a pole on a street,
        a path or a deck: the one under a viaduct is where it belongs."""
        x, y = _xy(x, y)
        foot = np.asarray(foot, dtype=np.float64).reshape(-1)
        out = np.zeros(len(x))
        off = ~self.walkable(x, y)
        if not off.any():
            return out
        rx = (x[off, None] + BESIDE_M * _RING[None, :, 0]).ravel()
        ry = (y[off, None] + BESIDE_M * _RING[None, :, 1]).ravel()
        height = self.stand(rx, ry)[0]
        # A carriageway a step up is a street the pole serves all the same.
        usable = self.walkable(rx, ry) & ~self.blocked(rx, ry, traffic=False) & np.isfinite(height)
        top = np.where(usable, height, -np.inf).reshape(int(off.sum()), -1).max(axis=1)
        out[off] = np.where(np.isfinite(top), np.maximum(top - foot[off], 0.0), 0.0)
        return out

    def walkable(self, x, y) -> np.ndarray:
        """On a deck, or on a street or a path (`PAVED`) -- under a deck, one
        the BGT has under it: where a sign's pole belongs."""
        import shapely

        x, y = _xy(x, y)
        under = np.isfinite(self.deck(x, y))
        out = under.copy()
        if out.any():
            out[out] = self.on_deck(x[out], y[out])
        under &= ~out
        points = shapely.points(x, y)
        for tree, levels, paved in ((self._roads, self._road_levels, None),
                                    (self._areas, self._area_levels, self._area_paved)):
            if tree is None or not len(x):
                continue
            hit, part = tree.query(points, predicate="intersects")
            keep = (levels[part] <= 0) | ~under[hit]
            if paved is not None:
                keep &= paved[part]
            out[hit[keep]] = True
        return out

    # -- mounting -----------------------------------------------------------

    def nearest_barrier(self, x: float, y: float) -> Barrier | None:
        """The barrier whose face is nearest (x, y), within `MOUNT_M`: a wall
        or a fence before a deck's edge."""
        import shapely

        if self._edges is None:
            return None
        point = shapely.Point(x, y)
        best, best_key = None, None
        for k in self._edges.query(point, predicate="dwithin", distance=self._reach):
            barrier = self.barriers[int(k)]
            # A deck is stood on: its face is its edge, wherever the point is.
            shape = barrier.shape.boundary if barrier.deck else barrier.shape
            face = max(shape.distance(point) - barrier.half, 0.0)
            if face > MOUNT_M:
                continue
            key = (barrier.deck, round(face, 3))
            if best_key is None or key < best_key:
                best, best_key = barrier, key
        return best

    def sides(self, barrier: Barrier, x: float, y: float) -> list[tuple[np.ndarray, np.ndarray, bool]]:
        """The places a pole fixed to `barrier` near (x, y) could stand,
        `CLEAR_M` off either face: each with the way out from the barrier,
        and whether it is the side (x, y) is on -- neither, for a point in a
        wall's body."""
        import shapely

        point = shapely.Point(x, y)
        if barrier.shape.geom_type in ("LineString", "LinearRing"):
            line, polygon = barrier.shape, None
        else:
            polygon = barrier.shape
            line = min(_rings(polygon), key=lambda ring: ring.distance(point))
        at = line.project(point)
        a = np.asarray(line.interpolate(max(at - 0.3, 0.0)).coords[0])[:2]
        b = np.asarray(line.interpolate(min(at + 0.3, line.length)).coords[0])[:2]
        q = np.asarray(line.interpolate(at).coords[0])[:2]
        along = b - a
        if np.hypot(*along) < 1e-6:
            return []
        along /= np.hypot(*along)
        normal = np.array([-along[1], along[0]])
        if polygon is None:
            off = barrier.half + CLEAR_M
            if line.distance(point) <= barrier.half:
                return [(q + normal * off, normal, False), (q - normal * off, -normal, False)]
            mine = float(np.dot([x - q[0], y - q[1]], normal)) > 0
            return [(q + normal * off, normal, mine), (q - normal * off, -normal, not mine)]
        if polygon.contains(shapely.Point(*(q + normal * 0.02))):
            normal = -normal  # outward
        inside = polygon.contains(point)
        out = [(q + normal * CLEAR_M, normal, not inside)]
        if barrier.deck:
            out.append((q - normal * CLEAR_M, -normal, inside))
            return out
        # Through the wall to its far face.
        steps = np.arange(PROBE_M, 2.0 * MOVE_M, PROBE_M)
        probe = q[None, :] - normal[None, :] * steps[:, None]
        within = shapely.contains_xy(polygon, probe[:, 0], probe[:, 1])
        if not within.all():
            through = float(steps[int(np.argmin(within))])
            out.append((q - normal * (through + CLEAR_M), -normal, False))
        return out

    def free_along(self, start, way, x: float, y: float):
        """The first free point from `start` out along `way`, no further than
        `MOVE_M` from (x, y); None if there is none."""
        steps = start[None, :] + way[None, :] * np.arange(0.0, MOVE_M + CLEAR_M, PROBE_M)[:, None]
        steps = steps[np.hypot(steps[:, 0] - x, steps[:, 1] - y) <= MOVE_M]
        if not len(steps):
            return None
        blocked = self.blocked(steps[:, 0], steps[:, 1])
        if blocked.all():
            return None
        return steps[int(np.argmin(blocked))]

    def mount(self, x: float, y: float):
        """``(point, foot)`` for a pole fixed to the barrier nearest (x, y),
        or None: no barrier in reach, or no side free.

        The side is the one the sign serves. First the level: on a deck or
        under one, as the BGT has the ground where the sign was recorded
        (`on_deck`) -- a parapet's deck side for a ban recorded on the
        parapet, the footpath under the station deck for a sign at the
        parapet's foot. A pole standing free beside the barrier keeps its
        own side, unless a street or a path a step up is across it: the
        quay over the wharf. With no room on its own side it stays where it
        is. One in the barrier's body goes to a street or a path over
        anything else, the upper of two a step apart, and the nearer of two
        that are not. A deck's edge holds only a pole that cannot stand
        where it is: any other stands on the deck or under it as it is.
        """
        free = not self.blocked(x, y)[0]
        barrier = self.nearest_barrier(x, y)
        if barrier is None or (barrier.deck and free):
            return None
        options = []
        for start, way, own in self.sides(barrier, x, y):
            at = self.free_along(start, way, x, y)
            if at is None:
                continue
            height, deck = self.stand(*at)
            options.append(_Side(at, float(height[0]), bool(deck[0]), bool(self.walkable(*at)[0]),
                                 float(np.hypot(at[0] - x, at[1] - y)), own))
        if not options:
            return None
        on_deck = bool(self.stand(x, y, DECK_EDGE_M)[1][0])
        level = [o for o in options if o.deck == on_deck] or options
        if free:
            mine = next((o for o in options if o.own), None)
            if mine is None:
                return None
            up = [o for o in level if o.walkable and o.height > mine.height + STEP_M]
            pick = max(up, key=lambda o: o.height) if up else mine
        else:
            serving = [o for o in level if o.walkable] or level
            if len(serving) == 2 and abs(serving[0].height - serving[1].height) > STEP_M:
                pick = max(serving, key=lambda o: o.height)
            else:
                pick = min(serving, key=lambda o: o.distance)
        return pick.at, pick.height

    def nearest_free(self, x: float, y: float, reach: float = MOVE_M):
        """The nearest free point within `reach`, on a road where two are as
        near; None if there is none."""
        radii = np.arange(PROBE_M, reach + 1e-9, PROBE_M)
        angles = np.radians(np.arange(0.0, 360.0, 7.5))
        for r in radii:
            ring = np.column_stack([x + r * np.cos(angles), y + r * np.sin(angles)])
            free = ~self.blocked(ring[:, 0], ring[:, 1])
            if free.any():
                ring = ring[free]
                return ring[int(np.argmax(self.walkable(ring[:, 0], ring[:, 1])))]
        return None


def _xy(x, y) -> tuple[np.ndarray, np.ndarray]:
    return (np.atleast_1d(np.asarray(x, dtype=np.float64)).reshape(-1),
            np.atleast_1d(np.asarray(y, dtype=np.float64)).reshape(-1))


def _rings(polygon) -> list:
    out = []
    for part in getattr(polygon, "geoms", [polygon]):
        out.append(part.exterior)
        out.extend(part.interiors)
    return out


def site_of(plan, *, terrain, deck_plan=None, surfaces=None, buildings=None) -> Site:
    """Everything a pole stands among in an area, from what the stages
    before the signs have read: the decks and their outlines, the water, the
    retaining walls, the roads and the ground (`surfaces`), the buildings
    and their passages; and the BGT's walls and fences (`bgt_barriers`)."""
    import shapely

    barriers = bgt_barriers(plan)
    for wall in getattr(surfaces, "walls", None) or ():
        barriers.append(Barrier(wall))
    if deck_plan is not None:
        decks = []
        for part in deck_plan.parts:
            if part.kind != KIND_DECK or id(part) in deck_plan.left_out:
                continue
            polygons, _ = _polygons([part])
            decks.extend(shapely.make_valid(p) for p in polygons)
        if decks:
            # One outline over decks that meet: where two parts of one bridge
            # touch is no edge.
            merged = shapely.union_all(np.array(decks, dtype=object))
            for part in getattr(merged, "geoms", [merged]):
                if part.geom_type == "Polygon" and part.area > 0.5:
                    barriers.append(Barrier(part, deck=True))
    cut = getattr(getattr(buildings, "passages", None), "cut", None) or ()
    return Site(
        surface_at=terrain.surface,
        deck_at=deck_plan.at if deck_plan is not None else None,
        barriers=barriers,
        water_at=water_lookup(getattr(surfaces, "water", None)),
        footprints=Footprints(buildings) if buildings is not None else None,
        passages=[region for _, region, _, _ in cut],
        roads=getattr(surfaces, "roads", None) or (),
        areas=getattr(surfaces, "areas", None) or (),
        bounds=getattr(plan, "bbox", None),
    )


@dataclass
class Placement:
    """Where each pole ended up: its point, its foot, and how many of each."""

    xy: np.ndarray
    foot: np.ndarray
    keep: np.ndarray
    mounted: int = 0
    moved: int = 0
    dropped: int = 0
    on_deck: int = 0


# What lies flat, hangs on a wall or stands where a pole may not: a bollard
# in a cycle path's mouth, a catenary mast in the track bed. Everything else
# that stands goes where a pole may (`stand_free`).
LIES_FLAT = ("bollard", "manhole", "wall lantern", "terrace table",
             "parasol", "catenary mast", "mooring bollard", "hectometre post")


def stand_free(furniture, site: Site) -> dict:
    """Every standing piece of street furniture (`furniture.FurnitureSet`)
    where a pole may stand (`place_poles`): moved off a lane, out of the
    water or a wall, or left out; in place. The BGT's, OpenStreetMap's and
    Mapillary's alike: a lamppost in the cycle path is in it whoever
    reported it."""
    from .street_objects import ALL_KIND_NAMES

    if furniture is None or not len(furniture.xy):
        return {"moved": 0, "mounted": 0, "dropped": 0}
    standing = np.array([ALL_KIND_NAMES.get(int(k), "") not in LIES_FLAT for k in furniture.kind])
    index = np.flatnonzero(standing)
    placed = place_poles(furniture.xy[index], site)
    furniture.xy[index] = placed.xy
    foot = np.isfinite(placed.foot)
    furniture.ground_z_nap[index[foot]] = placed.foot[foot]
    keep = np.ones(len(furniture.xy), dtype=bool)
    keep[index[~placed.keep]] = False
    for name in ("xy", "kind", "ground_z_nap", "spin", "size", "height_m", "z_m", "source"):
        column = getattr(furniture, name, None)
        if column is not None and len(column) == len(keep):
            setattr(furniture, name, column[keep])
    return {"moved": placed.moved, "mounted": placed.mounted, "dropped": placed.dropped}


def place_poles(pole_xy: np.ndarray, site: Site) -> Placement:
    """Stand every pole: mounted, moved, or where the register has it."""
    xy = np.asarray(pole_xy, dtype=np.float64).reshape(-1, 2).copy()
    n = len(xy)
    out = Placement(xy, np.full(n, np.nan), np.ones(n, dtype=bool))
    if not n:
        return out
    found = site.conflicts(xy[:, 0], xy[:, 1], FREE_M)
    reach = np.max([np.where(hit, MOVE_OUT[name], 0.0) for name, hit in found.items()], axis=0)
    for i in range(n):
        mounted = site.mount(*xy[i])
        if mounted is not None:
            xy[i], out.foot[i] = mounted
            out.mounted += 1
        elif reach[i] > 0:
            free = site.nearest_free(*xy[i], reach[i])
            if free is None:
                out.keep[i] = False
                out.dropped += 1
            else:
                xy[i] = free
                out.moved += 1
    rest = out.keep & ~np.isfinite(out.foot)
    if rest.any():
        out.foot[rest] = site.stand(xy[rest, 0], xy[rest, 1], DECK_EDGE_M)[0]
    deck = site.deck(xy[:, 0], xy[:, 1], DECK_EDGE_M)
    out.on_deck = int((out.keep & np.isfinite(deck) & (np.abs(out.foot - deck) < 0.01)).sum())
    return out


def keep_placed(signs: list, pole_xy: np.ndarray, placed: Placement):
    """``(signs, pole_xy, foot)`` once the poles stand: each sign moved with
    its pole, so the sign list says where it is drawn; the signs on a pole
    left out dropped; the poles numbered again."""
    number = np.cumsum(placed.keep) - 1
    kept = []
    for sign in signs:
        if sign.pole >= 0:
            if not placed.keep[sign.pole]:
                continue
            shift = placed.xy[sign.pole] - pole_xy[sign.pole]
            sign.x, sign.y = sign.x + float(shift[0]), sign.y + float(shift[1])
            sign.pole = int(number[sign.pole])
        kept.append(sign)
    return kept, placed.xy[placed.keep], placed.foot[placed.keep]


__all__ = [
    "CLEAR_M",
    "KEEP_OFF",
    "MOUNT_M",
    "MOUNTS",
    "MOVE_M",
    "MOVE_OUT",
    "STEP_M",
    "Barrier",
    "Placement",
    "Site",
    "bgt_barriers",
    "group_poles",
    "keep_placed",
    "place_poles",
    "site_of",
]
