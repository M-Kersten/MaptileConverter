"""What a wall stands on, and how tall it is.

The BGT draws where a wall is and never how tall. Every wall on the ground
used to be the table's two metres of brick, and over Utrecht centre most of
them are nothing of the kind: the rims round tree beds, benches, kerbs, the
edge of a pond, all drawn as garden walls a head taller than the people
beside them. Of 685 the survey can see, half are under 0.8 m and seven in
ten under 1.2 m.

So a wall on the ground is measured off the AHN (`WallSurvey.stand`). Its top
is the upper quartile of the surface model over the wall's own footprint --
the polygon, or the line as wide as the wall -- read on a lattice finer than
the survey's half-metre cells, since a wall is narrower than one. Its ground
is the bare-earth model 0.5 to 2 m round it: the median, or for a line the
median of its higher side, which is the side `barriers._sweep_line` levels
its top over. Its height is the one less the other. Readings of something
other than the wall are left out: under a tree's crown the survey sees the
crown, within half a metre of a building the roof, under a bridge the deck,
and anything higher over the ground than a wall can be is a canopy or an
eave. Where too little is left, the wall gets its class's unmeasured height,
which is low. Where the bare-earth model covers most of a wide wall, the
survey's ground filter took its top for the ground: it is low as well.

Its shape says what some walls are, and each class is a row of
`WALL_CLASSES`:

* a ring round a tree, or round the planting bed one grows in, is a stone
  bench;
* a wall along or in the water is its rim, a hand over the higher side, and
  a thin strip between two pools lies flush with the water; neither stands
  on the bed the ground is cut to under the water;
* a wall along a sunken road part -- a ramp down to a garage -- holds the
  street up: its top over the street, its foot on the ramp floor beside it;
* a wall the ground drops at holds the higher side up: the drop is its
  face, so its foot is on the lower side and it is as wide as the drop;
* any other wall at a step in the ground stands over its higher side, its
  foot on the ground under it, and a post there stands on the higher side.

Below a metre a wall is stone, from a metre up brick (`MATERIAL_BY_HEIGHT`).

Up on a bridge deck a wall is its parapet (`PARAPET_M`), and beside a
bridge's end a wing wall (`WallSurvey.is_wing`). The config's
`barriers.heights` sets any class's height by its name, over the survey.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import shapely

# A wall on a bridge deck (relatieve_hoogteligging above 0) is a parapet this
# tall: the BGT gives no height, and a wall's two metres boxed the bridges in.
PARAPET_M = 1.0

# A wall on the ground within this of a bridge deck, on ground no more than
# `WING_STEP_M` below the deck there, is a wing wall: the parapet along the
# bridge's ramp. The BGT puts it at level 0, so it got a garden wall's two
# metres, and where the bank drops into the canal beside the abutment its top
# dropped with it: a brown wedge either side of every Utrecht singel bridge.
WING_REACH_M = 3.0
WING_STEP_M = 0.5
# ... along this much of it: the last 3 m of the wall between the tracks and
# the tram at Utrecht Centraal, 78 m long, meet a bridge, and all of it was
# the bridge's parapet, up to the hall's floor 6 m over it.
WING_SHARE = 0.1
# Its outline is read this often for that: the BGT draws a wall by its
# corners, and a wall's two ends say nothing about the deck beside its middle.
WING_SAMPLE_M = 1.0

# The top: this percentile of the surface model over the wall's footprint.
# The cells along a wall's edge are part wall and part pavement; the upper
# quartile reads the stone benches at Vredenburg at 0.41 and 0.46 m, which
# the survey's own profile across them puts at 0.40 to 0.47.
TOP_PERCENTILE = 75.0
# The ground: the bare-earth model in a band this far out from the wall, its
# median, or this percentile for a polygon whose top stands over its higher
# side.
BAND_M = (0.5, 2.0)
HIGHER_SIDE_PERCENTILE = 75.0
# The footprint is read on a lattice this fine, each point the survey cell it
# falls in: a wall is 0.2 to 0.3 m wide, and the cell centres inside it miss
# most walls. The band is wide enough for a coarser one.
LATTICE_M = 0.1
BAND_LATTICE_M = 0.25
SURVEY_CELL_M = 0.5
# Readings left out: within this of a building, where the survey reads the
# roof; under a tree's crown or a bridge deck; and any this far over the
# ground, which is no wall but a canopy, a bus or an eave.
CLEAR_OF_BUILDINGS_M = 0.5
READING_MAX_M = 4.5
# Enough left to measure: this much of the footprint, and this share of it.
MIN_CLEAN_M2 = 0.25
MIN_CLEAN_SHARE = 0.25
# And this much ground on a side.
MIN_GROUND_M2 = 0.5
# Where the bare-earth model covers more than this share of the cells wholly
# inside a wall, its ground filter took the wall's top for the ground: a
# wall no taller than this. Read where there are two such cells or more; the
# cells across a thin wall are half pavement, and the filter keeps those.
LOW_WALL_SHARE = 0.5
LOW_WALL_M = 0.5


# A wall is one of those the ground drops at where this share of it lies
# within `HELD_REACH_M` of one, and none of the wharves' walls is that near:
# the wall on a wharf's coping stands on the wharf's own wall (`werf`).
HELD_SHARE = 0.5
HELD_REACH_M = 0.25
# The ground drops at a wall across the strip it cuts for it
# (`werf.wall_band` of `profiles.holding_walls`): a line's 0.3 m and 0.16 m
# either side.
HELD_WIDTH_M = 0.62


@dataclass(frozen=True)
class WallClass:
    """How one kind of wall on the ground is drawn.

    Its measured height is held between `lowest_m` and `highest_m`, and is
    `unmeasured_m` where the survey cannot see the wall. `material` is an
    atlas patch, or empty to go by the height (`MATERIAL_BY_HEIGHT`). Its top
    stands over `top_over` -- the "ground" under it, its "higher side", or
    the "water" -- and its foot under its top unless `foot_on` names the
    "ground" under it, the "lower side" or the "water".
    """

    lowest_m: float
    highest_m: float
    unmeasured_m: float
    material: str = ""
    top_over: str = "ground"
    foot_on: str = ""


WALL_CLASSES: dict[str, WallClass] = {
    # Its measured height, and 0.8 m where the survey cannot see it.
    "wall": WallClass(0.1, 3.5, 0.8),
    # A ring round a tree: the round stone benches at Vredenburg, which
    # stood as two-metre brick drums.
    "tree_bench": WallClass(0.1, 0.45, 0.45, "concrete"),
    # Along or in the water: its rim, a hand over the higher side, its foot
    # in the water. Stood on the cut bed, the pond at Jaarbeursplein had
    # walls three metres tall in it.
    "water_rim": WallClass(0.1, 0.3, 0.2, "concrete", "higher side", "water"),
    # A strip between two pools, flush with the water.
    "water_strip": WallClass(0.05, 0.05, 0.05, "concrete", "water"),
    # Along a sunken road part: the street held up. Its top over the street,
    # its foot on the ramp floor beside it.
    "retaining_wall": WallClass(0.1, 3.5, 1.0, "concrete", "higher side", "lower side"),
    # At a step in the ground -- along a terrace's edge, on the coping of a
    # wharf's wall: its top over the higher side, its foot on the ground
    # under it. Its top over the ground under it followed the slope the
    # drawn ground makes across the step: of the walls the survey sees where
    # the ground falls a metre or more, 37 in 100 had their top within 0.3 m
    # of it.
    "step_wall": WallClass(0.1, 3.5, 0.8, "", "higher side", "ground"),
    # A wall the ground drops at (`WallSurvey.held`): the drop is its face.
    # Its foot is on the lower side, and a line is as wide as the drop is in
    # the ground (`HELD_WIDTH_M`). Stood as a step wall, the one that holds the
    # yard of Utrecht Centraal 3.6 m over the path beside it had its foot
    # halfway up the drop, on a metre of bare earth.
    "holding_wall": WallClass(0.1, 3.5, 0.8, "", "higher side", "lower side"),
    # A post at a step -- on the coping of a wharf's wall, at a ramp's
    # edge: on the higher side, its foot under its top, no taller than a
    # railing's post. The survey's few cells over it read the crown or the
    # sign beside it: one on the Oudegracht stood 3.5 m of brick from the
    # wharf to over the street, with a no-parking sign on it.
    "post": WallClass(0.1, 1.2, 0.6, "", "higher side"),
}

# Below a metre a wall is stone; from a metre up, brick. Read top down.
MATERIAL_BY_HEIGHT = ((1.0, "brick"), (0.0, "stone"))

# A ring round a tree: a closed outline at most this big outside and this
# wide, whose hole holds one of the run's trees or is this much planting bed.
RING_AREA_M2 = 60.0
RING_WIDTH_M = 0.8
RING_BED_SHARE = 0.5
# Along the water: this share of the ground within `WATER_REACH_M` of the
# wall is water. A strip this narrow with water nearly all round it lies
# between two pools. Canal walls stand behind the quay wall, out of reach.
WATER_REACH_M = 0.5
RIM_WET_SHARE = 0.25
STRIP_WET_SHARE = 0.75
STRIP_WIDTH_M = 0.25
# Along a sunken road part: within this of one the BGT puts below the
# ground (relatieve_hoogteligging under 0), with the ground round the wall
# falling this far between its 10th and 90th percentiles. A wall over a
# tunnel has no fall beside it and stays a wall.
SUNKEN_REACH_M = 1.0
RETAINING_DROP_M = 1.0
# At a step: the ground round a wall falling this far, the same way. Of the
# walls the survey sees on ground falling less, 96 in 100 have their top
# within 0.3 m of it stood on the ground under them.
STEP_M = 0.5
# A post: a wall smaller than this, an outline or a line.
POST_M2 = 1.0
POST_LENGTH_M = 1.5
# A side of a wall: the highest or the lowest ground this far round a point,
# read for this many points at a time.
SIDE_REACH_M = 1.5
SIDE_CHUNK = 2000


@dataclass
class WallRecord:
    """One wall on the ground as drawn: its class, its height over what its
    class stands it on, where that came from ("survey", "default" or
    "config"), the survey's top of it and the drawn top (NaN unmeasured),
    and a point on it."""

    name: str
    height_m: float
    source: str
    survey_top_nap: float
    model_top_nap: float
    x: float
    y: float


class Stand(NamedTuple):
    """How to draw one wall: its style, what its top stands over (`ground`),
    and the ground its foot goes down to when not under its top (`base`, or
    None)."""

    style: object
    ground: object
    base: object


def side_ground(sampler, pick):
    """f(x, y): the ground `sampler` gives, `pick`ed (np.fmax, np.fmin) over
    each point and the ground round it to `SIDE_REACH_M`. The higher side of
    a wall is the street it holds up; the lower, the floor beside it.

    The points in few calls: each call of the ground as drawn costs 20 ms
    however few points it reads, and one call per offset made this half the
    walls stage. Not all in one, though: a wide wall is 14,000 points, and
    25 readings round each ran a build out of memory."""
    angles = np.radians(np.arange(0.0, 360.0, 45.0))
    radii = np.arange(0.5, SIDE_REACH_M + 1e-9, 0.5)
    dx = np.concatenate([[0.0], np.outer(radii, np.cos(angles)).ravel()])
    dy = np.concatenate([[0.0], np.outer(radii, np.sin(angles)).ravel()])

    def at(x, y):
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        out = np.empty(x.size)
        for i in range(0, x.size, SIDE_CHUNK):
            cx, cy = x.ravel()[i:i + SIDE_CHUNK, None], y.ravel()[i:i + SIDE_CHUNK, None]
            z = np.asarray(sampler((cx + dx).ravel(), (cy + dy).ravel()), dtype=np.float64)
            out[i:i + SIDE_CHUNK] = pick.reduce(z.reshape(len(cx), len(dx)), axis=1)
        return out.reshape(x.shape)

    return at


def outline(rings):
    """A polygon from rings in RD, the first the outline and the rest holes;
    None where nothing with an area is left."""
    rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in rings]
    rings = [r for r in rings if len(r) >= 3]
    if not rings:
        return None
    polygon = shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))
    parts = [p for p in shapely.get_parts(polygon) if p.geom_type == "Polygon" and p.area > 0]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else shapely.union_all(np.array(parts, dtype=object))


def _union(polygons):
    polygons = [p for p in polygons if p is not None and not p.is_empty]
    if not polygons:
        return None
    union = shapely.union_all(np.array(polygons, dtype=object))
    shapely.prepare(union)
    return union


def _lattice(geometry, step: float):
    """Points on a `step` lattice inside `geometry`, as (x, y); its
    representative point where none falls inside."""
    x0, y0, x1, y1 = geometry.bounds
    xs = np.arange(x0 + step / 2, x1, step)
    ys = np.arange(y0 + step / 2, y1, step)
    if len(xs) and len(ys):
        gx, gy = np.meshgrid(xs, ys)
        inside = shapely.contains_xy(geometry, gx, gy)
        if inside.any():
            return gx[inside], gy[inside]
    point = geometry.representative_point()
    return np.array([point.x]), np.array([point.y])


def is_post(shape) -> bool:
    """A wall too small to be anything but a post (`POST_M2`)."""
    if shape.geom_type in ("LineString", "MultiLineString"):
        return shape.length < POST_LENGTH_M
    return shape.area < POST_M2


def material_for(row: WallClass, height_m: float) -> str:
    """A class's own material, or the one its height calls for."""
    if row.material:
        return row.material
    return next(name for least, name in MATERIAL_BY_HEIGHT if height_m >= least)


class WallSurvey:
    """Stands each wall: on a bridge, beside one, or measured off the AHN.

    `terrain.surface` is the ground as drawn. `surface_at` and `survey_at`
    are the AHN's surface and bare-earth models, f(x, y) with NaN where they
    have no reading; without them every wall on the ground is unmeasured.
    `deck_at` is the bridge decks' top (`structures.DeckPlan.at`),
    `footprints_under(polygon)` the buildings under a polygon
    (`barriers._footprint_lookup`), `trees` the run's trees, `water` its
    water bodies and `areas` the BGT's ground (`surfaces.SurfaceSet`), and
    `heights` the config's `barriers.heights`. `held` (shapely) are the walls
    the ground drops at (`profiles.holding_walls`) and `wharves` the wharves'
    walls (`werf.retaining_walls`). `records` holds a `WallRecord` for each
    wall stood on the ground.
    """

    def __init__(self, terrain, *, surface_at=None, survey_at=None, deck_at=None,
                 footprints_under=None, trees=None, water=None, areas=None, heights=None, laid_at=None,
                 held=None, wharves=None):
        from .layered import GRASS

        self.terrain = terrain
        self.held = None if held is None or held.is_empty else held.buffer(HELD_REACH_M)
        self.wharves = _union(list(wharves or ()))
        self.surface_at, self.survey_at, self.laid_at = surface_at, survey_at, laid_at
        self.deck_at, self.footprints_under = deck_at, footprints_under
        self.heights = heights or {}
        self.records: list[WallRecord] = []
        self.higher = side_ground(terrain.surface, np.fmax)
        self.lower = side_ground(terrain.surface, np.fmin)

        trees = list(getattr(trees, "trees", trees) or ())
        self.tree_points = shapely.points([(t.x, t.y) for t in trees]) if trees else None
        self.crowns = np.array(
            [shapely.Point(t.x, t.y).buffer(t.crown_radius_m, quad_segs=4) for t in trees],
            dtype=object,
        )
        self.crown_index = shapely.STRtree(self.crowns) if trees else None

        bodies = [(outline(b.rings), float(b.level_nap)) for b in water or ()]
        self.water_bodies = [(p, level) for p, level in bodies if p is not None]
        self.water = _union([p for p, _ in self.water_bodies])
        areas = list(areas or ())
        self.beds = _union([outline(a.rings) for a in areas if a.level == 0 and a.layer == GRASS])
        self.sunken = _union([outline(a.rings) for a in areas if a.level < 0])

    # ---- beside a bridge --------------------------------------------------

    def deck_near(self, x, y):
        """The deck within `WING_REACH_M`; past its end, the street its hump
        comes down to (`decks.deck_profile`). NaN off every deck."""
        try:
            return self.deck_at(x, y, reach=WING_REACH_M)
        except TypeError:  # a plain f(x, y), as in the tests
            return self.deck_at(x, y)

    def wing_top(self, x, y):
        """What a wing wall's top stands over: the street or the deck."""
        below = np.asarray(self.terrain.surface(x, y), dtype=np.float64)
        deck = np.asarray(self.deck_near(x, y), dtype=np.float64).reshape(below.shape)
        return np.where(np.isfinite(deck), np.fmax(deck, below), below)

    def is_wing(self, geometry) -> bool:
        """A wall beside a bridge's end, on the street the deck meets.

        Not a wall down on a wharf under the bridge: its ground is metres
        below the deck over it. Each point on the wall is weighed against
        the deck beside that point, not the wall's highest ground against its
        lowest deck: a wall 155 m along the bus lane at Utrecht Centraal had
        a low deck piece by one end, ground in its middle as high as that
        piece less half a metre, and the station square's deck 6.8 m up by
        the other end; the whole wall went up to the square, 8 m of brick.
        """
        if self.deck_at is None:
            return False
        try:
            line = shapely.segmentize(shapely.geometry.shape(geometry), WING_SAMPLE_M)
            xy = shapely.get_coordinates(line)
        except Exception:  # noqa: BLE001 - a broken outline is just a wall
            return False
        if not len(xy):
            return False
        deck = np.asarray(self.deck_near(xy[:, 0], xy[:, 1]), dtype=np.float64).reshape(len(xy))
        near = np.isfinite(deck)
        if not near.any():
            return False
        ground = np.asarray(self.terrain.surface(xy[:, 0], xy[:, 1]), dtype=np.float64).reshape(len(xy))
        meets = near & np.isfinite(ground) & (ground >= deck - WING_STEP_M)
        return bool(meets.mean() >= WING_SHARE)

    # ---- on the ground ----------------------------------------------------

    def stand(self, shape, style) -> Stand:
        """How to draw one wall on the ground: `shape` is its piece of line,
        as wide as `style` says, or its polygon (`outline`); `style` its row
        of the barrier tables."""
        line = shape.geom_type == "LineString"
        footprint = (
            shape.buffer(max(style.thickness_m, 0.02) / 2, cap_style="flat") if line else shape
        )
        sides = self._sides(shape, footprint, line)
        name, level = self._class_of(shape, footprint, line, sides)
        row = WALL_CLASSES[name]
        if name == "holding_wall" and line:
            style = replace(style, thickness_m=max(style.thickness_m, HELD_WIDTH_M))
        ground = {
            "ground": self.terrain.surface,
            "higher side": self.higher,
            "water": lambda x, y: np.full(np.shape(np.atleast_1d(x)), level),
        }[row.top_over]
        base = {
            "ground": self.terrain.surface,
            "lower side": self.lower,
            "water": lambda x, y: np.full(np.shape(np.atleast_1d(x)), level),
        }.get(row.foot_on)

        height, source, top, drawn_top = row.unmeasured_m, "default", np.nan, np.nan
        under = level if row.top_over == "water" else self._under(sides, line, row)
        seen = self._seen(footprint, under)
        if seen is not None:
            top, low, x, y = seen
            height = top - under
            if low:
                height = min(height, LOW_WALL_M)
            height, source = float(np.clip(height, row.lowest_m, row.highest_m)), "survey"
        from .barriers import apply_height_override

        drawn = replace(style, name=name, height_m=height)
        fixed = apply_height_override(drawn, self.heights)
        if fixed is not drawn:
            height, source = fixed.height_m, "config"
        if seen is not None:
            drawn_top = float(np.nanpercentile(ground(x, y), TOP_PERCENTILE)) + height
        point = footprint.representative_point()
        self.records.append(
            WallRecord(name, float(height), source, float(top), drawn_top, point.x, point.y)
        )
        return Stand(replace(fixed, material=material_for(row, height)), ground, base)

    def _sides(self, shape, footprint, line: bool) -> list[np.ndarray]:
        """The bare earth 0.5 to 2 m from a wall: either side of a line, all
        round a polygon; where the survey has none, the ground as laid to the
        streets and the tracks (`laid_at`). A side with too little of it read is
        empty."""
        if self.survey_at is None:
            return []
        near = footprint.buffer(BAND_M[0])
        if line:
            bands = [shape.buffer(d, single_sided=True).difference(near) for d in (BAND_M[1], -BAND_M[1])]
        else:
            bands = [footprint.buffer(BAND_M[1]).difference(near)]
        out = []
        for band in bands:
            bare = np.zeros(0)
            if not band.is_empty:
                x, y = _lattice(band, BAND_LATTICE_M)
                bare = np.asarray(self.survey_at(x, y), dtype=np.float64).reshape(len(x))
                if self.laid_at is not None:
                    bare = np.where(np.isfinite(bare), bare, self.laid_at(x, y))
                bare = bare[np.isfinite(bare)]
            out.append(bare if len(bare) * BAND_LATTICE_M ** 2 >= MIN_GROUND_M2 else np.zeros(0))
        return out

    @staticmethod
    def _under(sides, line: bool, row: WallClass) -> float:
        """The ground a wall's height is measured from: the higher of a
        line's two sides, or round a polygon the median, or the upper
        quartile for one whose top stands over its higher side. NaN where
        the survey has no ground beside it."""
        sides = [s for s in sides if len(s)]
        if not sides:
            return np.nan
        if line:
            return max(float(np.median(s)) for s in sides)
        higher = row.top_over == "higher side"
        return float(np.percentile(sides[0], HIGHER_SIDE_PERCENTILE if higher else 50.0))

    def _seen(self, footprint, under: float):
        """The survey's top of a wall, whether its bare earth says the wall
        is low, and the lattice it was read on; None where the survey cannot
        see the wall."""
        if self.surface_at is None or self.survey_at is None or not np.isfinite(under):
            return None
        x, y = _lattice(footprint, LATTICE_M)
        top = np.asarray(self.surface_at(x, y), dtype=np.float64).reshape(len(x))
        clean = np.isfinite(top) & (top <= under + READING_MAX_M) & ~self._hidden(footprint, x, y)
        if clean.sum() < max(MIN_CLEAN_M2 / LATTICE_M ** 2, MIN_CLEAN_SHARE * len(x)):
            return None
        # The cells wholly inside the wall: a point this far in lies in one.
        deep = shapely.contains_xy(footprint.buffer(-SURVEY_CELL_M / np.sqrt(2.0)), x, y)
        low = False
        if deep.sum() * LATTICE_M ** 2 >= 2 * SURVEY_CELL_M ** 2:
            bare = np.asarray(self.survey_at(x[deep], y[deep]), dtype=np.float64)
            low = bool(np.isfinite(bare).mean() > LOW_WALL_SHARE)
        return float(np.percentile(top[clean], TOP_PERCENTILE)), low, x, y

    def _hidden(self, footprint, x, y) -> np.ndarray:
        """Where the survey sees something over the wall: a tree's crown, a
        building's roof or a bridge deck."""
        hidden = np.zeros(len(x), dtype=bool)
        if self.crown_index is not None:
            near = self.crown_index.query(footprint)
            if len(near):
                hidden |= shapely.contains_xy(shapely.union_all(self.crowns[near]), x, y)
        if self.footprints_under is not None:
            roofs = self.footprints_under(footprint.buffer(CLEAR_OF_BUILDINGS_M))
            if roofs is not None and not roofs.is_empty:
                hidden |= shapely.dwithin(roofs, shapely.points(x, y), CLEAR_OF_BUILDINGS_M)
        if self.deck_at is not None:
            try:
                deck = self.deck_at(x, y, reach=0.0)
            except TypeError:  # a plain f(x, y), as in the tests
                deck = self.deck_at(x, y)
            hidden |= np.isfinite(np.asarray(deck, dtype=np.float64).reshape(len(x)))
        return hidden

    def _class_of(self, shape, footprint, line: bool, sides):
        """Which row of `WALL_CLASSES` a wall is, and the level of the water
        it stands in (NaN out of it)."""
        if self._is_ring(shape, footprint, line):
            return "tree_bench", np.nan
        if self.water is not None and shapely.dwithin(self.water, footprint, WATER_REACH_M):
            around = footprint.buffer(WATER_REACH_M).difference(footprint)
            wet = around.intersection(self.water).area / max(around.area, 1e-9)
            width = 2.0 * footprint.area / max(footprint.length, 1e-9)
            level = min(self.water_bodies, key=lambda body: body[0].distance(footprint))[1]
            if width < STRIP_WIDTH_M and wet >= STRIP_WET_SHARE:
                return "water_strip", level
            if wet >= RIM_WET_SHARE:
                return "water_rim", level
        bare = np.concatenate(sides) if sides else np.zeros(0)
        fall = float(np.percentile(bare, 90) - np.percentile(bare, 10)) if len(bare) else 0.0
        if fall >= STEP_M and is_post(shape):
            return "post", np.nan
        if (
            self.sunken is not None and fall >= RETAINING_DROP_M
            and shapely.dwithin(self.sunken, footprint, SUNKEN_REACH_M)
        ):
            return "retaining_wall", np.nan
        if self._holds(footprint):
            return "holding_wall", np.nan
        if fall >= STEP_M:
            return "step_wall", np.nan
        return "wall", np.nan

    def _holds(self, footprint) -> bool:
        """Whether a wall is one the ground drops at, and not on a wharf's."""
        if self.held is None:
            return False
        if footprint.intersection(self.held).area < HELD_SHARE * footprint.area:
            return False
        return self.wharves is None or not shapely.dwithin(self.wharves, footprint, HELD_REACH_M)

    def _is_ring(self, shape, footprint, line: bool) -> bool:
        """A closed ring round a tree or a planting bed (`RING_AREA_M2`)."""
        if line:
            coords = np.asarray(shape.coords)
            if len(coords) < 4 or not np.allclose(coords[0], coords[-1], rtol=0.0, atol=1e-6):
                return False
            holes = [shapely.Polygon(coords)]
        else:
            if shape.geom_type != "Polygon" or not len(shape.interiors):
                return False
            holes = [shapely.Polygon(ring) for ring in shape.interiors]
        filled = shapely.union_all(np.array([footprint, *holes], dtype=object))
        width = 2.0 * footprint.area / max(footprint.length, 1e-9)
        if filled.area > RING_AREA_M2 or width > RING_WIDTH_M:
            return False
        for hole in holes:
            if self.tree_points is not None and shapely.contains(hole, self.tree_points).any():
                return True
            if self.beds is not None and hole.intersection(self.beds).area >= RING_BED_SHARE * hole.area:
                return True
        return False


def summary(records) -> dict:
    """The walls on the ground in numbers: how many of each class, where
    their heights came from, and the heights."""
    if not records:
        return {}
    heights = np.array([r.height_m for r in records])
    out = {"count": len(records)}
    for name in WALL_CLASSES:
        out[name] = sum(1 for r in records if r.name == name)
    for source in ("survey", "default", "config"):
        out[f"height_from_{source}"] = sum(1 for r in records if r.source == source)
    out["height_m"] = {
        "min": round(float(heights.min()), 2),
        "median": round(float(np.median(heights)), 2),
        "p90": round(float(np.percentile(heights, 90)), 2),
        "max": round(float(heights.max()), 2),
    }
    return out


__all__ = [
    "MATERIAL_BY_HEIGHT",
    "PARAPET_M",
    "WALL_CLASSES",
    "Stand",
    "WallClass",
    "WallRecord",
    "WallSurvey",
    "is_post",
    "material_for",
    "outline",
    "side_ground",
    "summary",
]
