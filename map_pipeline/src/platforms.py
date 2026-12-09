"""Station platforms: the BGT's ``perron`` outlines, built up to the train.

The BGT draws a platform as a structure (``kunstwerkdeel_vlak``, type
``perron``), not as paving, so until now it was whatever the survey made of
it: a bump in the terrain whose sides sloped into the ballast, and at a
platform built after the AHN was flown not even that. At Oldenzaal two of the
three platforms stand 0.95 to 1.0 m over the track in the DTM; the third,
280 m east of the station, is level with it.

So the platform's height is not read off the survey; the track's is.

**The station track profile.** Beside a platform the ground the model draws
is no measure of the track: on the layered ground's 2 m squares the survey's
platform bump spills into the bed, and over Oldenzaal the rail heads beside
the platforms stood a median 0.37 m over the DTM, against 0.32 m of bed and
rail, and up to 0.87 m; where the passenger tunnel's stairs open the ground
between the tracks they dipped by 2 m. The survey along the track's own
centreline has neither fault. What it sees there is the top of the ballast,
so within `ZONE_M` of a platform the bed's top is laid on it: the median of
the DTM along the centrelines within `SURVEY_R_M`, bridged across a gap (a
bridge over the tunnel, which the DTM leaves out) from within `SURVEY_GAP_M`.
Over the next `RAMP_M` the track eases back onto the ground as drawn.
`plan_stations` finds the platforms and makes the profile before the rails
are drawn; the rails stage takes it as `ground_at`.

**The platform** stands `ABOVE_RAIL_M` over the top of the rail beside it, the
Dutch standard: every vertex takes the rail top of the nearest of its own
tracks there, so on a gradient the step into the train is the same along the
whole platform. With the bed's top on the survey the rail top is 0.20 m over
it and the platform 0.96 m, which is where the survey has the old platforms.

* The **edge** is the stretch of outline that runs along a train track within
  `REACH_M` and roughly parallel to it. Along it lie edge stones
  `EDGE_STONE_M` wide and, `TACTILE_FROM_M` in from the edge, a tactile strip
  `TACTILE_M` wide, each in its own material.
* The **body** is closed: the top, sides down past the track bed and the
  ground, and a bottom.
* The **ground** gives way only where it would show: under the platform where
  the survey's bump rises through the top, between the edge and the track,
  and under the ballast of every track the profile moved, where the ground
  as drawn rose through the bed. Behind the platform the forecourt is at
  platform height already, and stays.

A platform with no train track at grade along it is left out and counted:
one beside a tram or metro track is built to another height, and one on a
viaduct stands on a deck this stage does not know.

**Numbers and stops** come from OpenStreetMap, which the BGT has neither of.
A ``railway=platform`` drawn over a BGT outline gives it its number, the
track it serves (``ref=1a``): the platform is named ``Perron_1a``, or
``Perron_2_3`` for an island between two tracks, and keeps ``Perron_01`` and
so on where nobody mapped one. A ``railway=stop`` node is where on the track
a train stops. `station_layout` writes them to ``station.json`` with the
track through each stop as drawn, from one side of the area to the other: a
path for a train to run along, and where to halt on it.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bgt import fetch_current
from .geo import BBox

LOG = logging.getLogger(__name__)

PAVING, EDGE_STONES, TACTILE, SIDES = 0, 1, 2, 3
KIND_NAMES = {
    PAVING: "paving", EDGE_STONES: "edge_stones", TACTILE: "tactile_strip", SIDES: "sides",
}

# The Dutch platform height: the top of the platform over the top of the rail.
ABOVE_RAIL_M = 0.76
# A stretch of outline is the platform's edge where a train track's centreline
# runs this close to it (a Dutch edge stands about 1.65 m off it) and no more
# than `EDGE_ANGLE_DEG` off parallel: the short end of a platform is near the
# track too, but runs across it.
REACH_M = 2.5
EDGE_ANGLE_DEG = 30.0
# The bands along the edge, measured in from it.
EDGE_STONE_M = 0.30
TACTILE_FROM_M = 0.60
TACTILE_M = 0.30
# The outline is cut at least this fine, so the top follows the track's
# gradient rather than spanning it.
STEP_M = 2.0
# The edge is looked for along the outline in steps this long.
EDGE_STEP_M = 0.5
# The sides run this far below the lower of the track bed and the ground.
BURY_M = 0.3
# The ground is pushed this far under the top, and this far under the ballast.
TOP_CLEAR_M = 0.05
BED_CLEAR_M = 0.03
# Between the edge and the track, the ground gives way this far out from the edge.
STRIP_M = 1.5
# The ground is tested on a grid this fine.
PROBE_M = 0.5
# Smaller than this is a sliver where two surveys disagree, not a platform.
MIN_AREA_M2 = 5.0

# The station track profile: the bed's top on the survey within `ZONE_M` of a
# platform, easing back onto the ground as drawn over the next `RAMP_M`. The
# survey is read every `SURVEY_STEP_M` along the centrelines, and a point of
# the profile is the median of what was read within `SURVEY_R_M` of it, or
# failing any, within `SURVEY_GAP_M`.
ZONE_M = 6.0
RAMP_M = 40.0
SURVEY_STEP_M = 1.0
SURVEY_R_M = 3.0
SURVEY_GAP_M = 15.0
# OpenStreetMap's platforms belong to the outline they cover this share of,
# or run this far along; a stop or a station counts this far from a platform.
OSM_MATCH_SHARE = 0.3
OSM_MATCH_M = 3.0
STOP_REACH_M = 8.0
STATION_REACH_M = 300.0
# A track joins the next where their ends are this close and turn no more
# than this: through a switch, the line that runs on straightest.
JOIN_M = 1.0
JOIN_ANGLE_DEG = 25.0
# The path a train runs along is written at this spacing.
PATH_STEP_M = 2.0


class _Tracks:
    """Train track at grade, and the rail top it was drawn at where known."""

    def __init__(self, lines: list, along: list, tops: list | None = None):
        import shapely

        self.lines = lines
        self.along = along
        self.tops = tops
        self.tree = shapely.STRtree(np.array(lines, dtype=object)) if lines else None

    def __len__(self) -> int:
        return len(self.lines)

    def subset(self, keep) -> "_Tracks":
        keep = sorted(int(k) for k in keep)
        return _Tracks(
            [self.lines[k] for k in keep], [self.along[k] for k in keep],
            [self.tops[k] for k in keep] if self.tops is not None else None,
        )

    def nearest(self, xy: np.ndarray, max_m: float | None = None):
        """The nearest track to each point (-1 for none within `max_m`), and how far."""
        import shapely

        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        idx = np.full(len(xy), -1, dtype=np.int64)
        dist = np.full(len(xy), np.inf)
        if self.tree is None or not len(xy):
            return idx, dist
        pairs, found = self.tree.query_nearest(
            shapely.points(xy), max_distance=max_m, return_distance=True, all_matches=False,
        )
        idx[pairs[0]] = pairs[1]
        dist[pairs[0]] = found
        return idx, dist

    def _along(self, xy: np.ndarray, idx: np.ndarray) -> np.ndarray:
        import shapely

        out = np.full(len(xy), np.nan)
        points = shapely.points(xy)
        for k in np.unique(idx[idx >= 0]):
            sel = idx == k
            out[sel] = shapely.line_locate_point(self.lines[k], points[sel])
        return out

    def rail_top(self, xy: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        """The rail top of the nearest track, where the point is beside it."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if idx is None:
            idx, _ = self.nearest(xy)
        along = self._along(xy, idx)
        out = np.full(len(xy), np.nan)
        for k in np.unique(idx[idx >= 0]):
            sel = idx == k
            out[sel] = np.interp(along[sel], self.along[k], self.tops[k])
        return out

    def direction(self, xy: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Which way the nearest track runs beside each point, as unit vectors."""
        import shapely

        along = self._along(xy, idx)
        out = np.full((len(xy), 2), np.nan)
        for k in np.unique(idx[idx >= 0]):
            sel = idx == k
            line = self.lines[k]
            a = shapely.get_coordinates(shapely.line_interpolate_point(line, along[sel] - 0.5))
            b = shapely.get_coordinates(shapely.line_interpolate_point(line, along[sel] + 0.5))
            d = b - a
            out[sel] = d / np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
        return out


def _train_lines(rails):
    """The train tracks at grade, as the rails stage has them."""
    from .rails import KIND_TRAIN

    return [line for line in rails.lines if line.kind == KIND_TRAIN and line.level == 0]


def _train_tracks(rails, ground_at, step_m: float) -> _Tracks:
    """Every train track at grade, cut where the rails stage cut it, with the
    rail top it was drawn at: the ground it was laid on there, plus the bed
    and the rail. `ground_at` is the same ground the rails stage used."""
    import shapely

    from .rails import KIND_TRAIN, PROFILES, densify, simplify

    profile = PROFILES[KIND_TRAIN]
    lines, along, tops = [], [], []
    for line in _train_lines(rails):
        points = densify(simplify(line.points), step_m)
        if len(points) < 2:
            continue
        ground = np.asarray(ground_at(points[:, 0], points[:, 1]), dtype=np.float64)
        known = np.isfinite(ground)
        if not known.any():
            continue
        distance = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        if not known.all():
            ground = np.interp(distance, distance[known], ground[known])
        lines.append(shapely.LineString(points))
        along.append(distance)
        tops.append(ground + profile.ballast_lift + profile.rail_height)
    return _Tracks(lines, along, tops)


def _polygons(geometry) -> list:
    """The polygons in whatever an overlay returned, however nested."""
    import shapely

    out = []
    for part in shapely.get_parts(geometry):
        if part.geom_type == "Polygon":
            if not part.is_empty:
                out.append(part)
        elif part.geom_type in ("MultiPolygon", "GeometryCollection"):
            out.extend(_polygons(part))
    return out


def fetch_outlines(
    bbox: BBox, fetch_kwargs: dict | None = None, *, at_grade_only: bool = True,
) -> tuple[list, dict]:
    """Every platform outline at ground level over `bbox`, clipped to it.

    Without `at_grade_only`, those on a viaduct or below ground as well: not
    built, but no place for a tree either (`no_trees`).
    """
    import shapely
    from shapely.geometry import shape

    features, _ = fetch_current("kunstwerkdeel_vlak", bbox, **dict(fetch_kwargs or {}))
    box = shapely.box(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)
    outlines, counts = [], {"outlines": 0, "skipped_not_at_grade": 0}
    for feature in features:
        properties = feature.get("properties") or {}
        if str(properties.get("type") or "").strip().lower() != "perron":
            continue
        counts["outlines"] += 1
        try:
            level = int(properties.get("relatieve_hoogteligging") or 0)
        except (TypeError, ValueError):
            level = 0
        if level != 0 and at_grade_only:
            counts["skipped_not_at_grade"] += 1
            continue
        try:
            geometry = shapely.make_valid(shapely.force_2d(shape(feature.get("geometry"))))
        except Exception:  # noqa: BLE001 - one bad outline is no reason to stop
            continue
        for polygon in _polygons(geometry.intersection(box)):
            if polygon.area >= MIN_AREA_M2:
                outlines.append(polygon)
    return outlines, counts


# The canopy model finds its trees by their rough tops, and a station is all
# rough tops: the ragged edge of a platform roof, a departure board, a signal
# gantry, the masts of the overhead line. 277 of them stood in rows on the
# platforms of Utrecht Centraal. No tree stands on a train platform, nor this
# near the centreline of a train track: that is the bed, with the wire over it.
TREE_FREE_TRACK_M = 2.0


def no_trees(bbox: BBox, rails, fetch_kwargs: dict | None = None) -> list:
    """Where the canopy detector is to find no tree on a railway: the train
    platforms and the beds of the train tracks, as shapely outlines (RD).

    A platform at any level, so long as a train track runs along it. A tram
    stop in a street is left alone: the trees round it are real, and their
    crowns hang over it. `rails` is the rails stage's set, drawn or not
    (`rails.build_rails` without a terrain).

    For the detector's finds only (`trees.build_trees`, `keep_off`). A tree
    the BGT registers over a platform is a real one, in a planter on the
    footbridge that crosses the station: the Moreelsebrug carries six.
    """
    import shapely

    from .rails import KIND_TRAIN

    lines = []
    for line in (rails.lines if rails is not None else ()):
        if line.kind != KIND_TRAIN or line.level < 0:
            continue
        points = np.asarray(line.points, dtype=np.float64)[:, :2]
        if len(points) >= 2:
            lines.append(shapely.LineString(points))
    if not lines:
        return []
    beds = shapely.union_all(np.array(lines, dtype=object)).buffer(
        TREE_FREE_TRACK_M, cap_style="flat",
    )
    out = [beds]
    tracks = _Tracks(lines, [np.zeros(1)] * len(lines))
    outlines, _ = fetch_outlines(bbox, fetch_kwargs, at_grade_only=False)
    for polygon in outlines:
        edge, _ = _edge(shapely.segmentize(polygon, STEP_M), tracks)
        if edge is not None:
            out.append(polygon)
    return out


def _edge(polygon, tracks: _Tracks):
    """The stretches of outline a train track runs along, and those tracks."""
    import shapely

    cos_limit = math.cos(math.radians(EDGE_ANGLE_DEG))
    segments, used = [], set()
    for ring in [polygon.exterior, *polygon.interiors]:
        coords = shapely.get_coordinates(shapely.segmentize(ring, EDGE_STEP_M))
        a, b = coords[:-1], coords[1:]
        d = b - a
        length = np.linalg.norm(d, axis=1)
        ok = length > 1e-6
        a, b, d, length = a[ok], b[ok], d[ok], length[ok]
        if not len(a):
            continue
        mid = 0.5 * (a + b)
        idx, _ = tracks.nearest(mid, max_m=REACH_M)
        near = idx >= 0
        along_track = np.zeros(len(mid))
        if near.any():
            t = tracks.direction(mid[near], idx[near])
            along_track[near] = np.abs((d[near] / length[near, None] * t).sum(axis=1))
        edge = near & (along_track >= cos_limit)
        used.update(int(k) for k in idx[edge])
        segments.extend(shapely.LineString([p, q]) for p, q in zip(a[edge], b[edge]))
    if not segments:
        return None, set()
    return shapely.line_merge(shapely.union_all(np.array(segments, dtype=object))), used


def _group_median(query: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """The median of `values` per index in `query`, NaN where there are none."""
    out = np.full(n, np.nan)
    if not len(query):
        return out
    order = np.lexsort((values, query))
    query, values = query[order], values[order]
    count = np.bincount(query, minlength=n)
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    has = count > 0
    low = start[has] + (count[has] - 1) // 2
    high = start[has] + count[has] // 2
    out[has] = 0.5 * (values[low] + values[high])
    return out


@dataclass
class StationPlan:
    """The platforms with a train track along them, and the survey along the
    tracks near them: what the rails need before they are drawn."""

    outlines: list = field(default_factory=list)  # cut every STEP_M
    counts: dict = field(default_factory=dict)
    survey_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    survey_z: np.ndarray = field(default_factory=lambda: np.zeros(0))
    survey: object = None  # the DTM sampler, for the checks
    # From OpenStreetMap: each outline's numbers (the tracks it serves), the
    # points trains stop at, (ref, x, y), and the station's name and code.
    refs: list = field(default_factory=list)
    stops: list = field(default_factory=list)
    station: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.outlines)

    def weight(self, x, y) -> np.ndarray:
        """1 within ZONE_M of a platform, 0 from ZONE_M + RAMP_M, straight between."""
        import shapely

        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        if not self.outlines:
            return np.zeros(len(x))
        zone = shapely.union_all(np.array(self.outlines, dtype=object))
        d = shapely.distance(shapely.points(np.column_stack([x, y])), zone)
        return np.clip((ZONE_M + RAMP_M - d) / RAMP_M, 0.0, 1.0)

    def survey_at(self, x, y) -> np.ndarray:
        """The survey along the track centrelines near each point: the top of
        the ballast there, or NaN with none read near enough."""
        import shapely

        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        out = np.full(len(x), np.nan)
        if not len(self.survey_z) or not len(x):
            return out
        tree = shapely.STRtree(shapely.points(self.survey_xy))
        points = shapely.points(np.column_stack([x, y]))
        for radius in (SURVEY_R_M, SURVEY_GAP_M):
            todo = np.flatnonzero(~np.isfinite(out))
            if not len(todo):
                break
            pairs = tree.query(points[todo], predicate="dwithin", distance=radius)
            found = _group_median(pairs[0], self.survey_z[pairs[1]], len(todo))
            out[todo] = found
        return out

    def ground_at(self, sampler):
        """What the rails lay the bed on: the station profile where there is
        one, eased onto `sampler` (the ground as drawn) towards its ends;
        NaN elsewhere, for the rails to read the ground as before."""
        from .rails import KIND_TRAIN, PROFILES

        lift = PROFILES[KIND_TRAIN].ballast_lift

        def ground(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=np.float64))
            y = np.atleast_1d(np.asarray(y, dtype=np.float64))
            out = np.full(len(x), np.nan)
            w = self.weight(x, y)
            near = w > 0.0
            if not near.any():
                return out
            bed_top = self.survey_at(x[near], y[near])
            base = np.asarray(sampler(x[near], y[near]), dtype=np.float64)
            known = np.isfinite(bed_top) & np.isfinite(base)
            wn = w[near][known]
            value = np.full(int(near.sum()), np.nan)
            value[known] = wn * (bed_top[known] - lift) + (1.0 - wn) * base[known]
            out[near] = value
            return out

        return ground


def _natural(ref: str):
    """1a, 1b, 2, 10 in that order."""
    import re

    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", ref.lower())]


def _refs_of(tags: dict) -> list[str]:
    raw = str(tags.get("ref") or tags.get("local_ref") or "")
    return [r.strip() for r in raw.replace(",", ";").split(";") if r.strip()]


def _osm_shape(feature):
    import shapely

    xy = np.asarray(feature.xy, dtype=np.float64)
    if feature.closed and len(xy) >= 4:
        polygon = shapely.make_valid(shapely.Polygon(xy))
        if polygon.area > 0:
            return polygon
    return shapely.LineString(xy) if len(xy) >= 2 else shapely.Point(xy[0])


def _number_outlines(outlines: list, osm) -> list[list[str]]:
    """Each outline's numbers: the refs of OpenStreetMap's platforms over it.

    A mapped platform belongs to the outline it overlaps most, by area (an
    area drawn over it) or by length within `OSM_MATCH_M` (a line along it);
    it has to cover `OSM_MATCH_SHARE` of the smaller of the two, or run
    `OSM_MATCH_M` metres of the outline, so a neighbour's corner does not
    count."""
    refs: list[list[str]] = [[] for _ in outlines]
    if osm is None or not outlines:
        return refs
    for feature in osm.of_kind("rail_platform"):
        numbers = _refs_of(feature.tags)
        if not numbers:
            continue
        shape = _osm_shape(feature)
        best, best_score = -1, 0.0
        for k, outline in enumerate(outlines):
            if shape.geom_type == "Polygon" or shape.geom_type == "MultiPolygon":
                share = shape.intersection(outline).area / max(min(shape.area, outline.area), 1e-9)
                score = share if share >= OSM_MATCH_SHARE else 0.0
            else:
                run = shape.intersection(outline.buffer(OSM_MATCH_M)).length
                score = run / max(shape.length, 1e-9) if run >= OSM_MATCH_M else 0.0
            if score > best_score:
                best, best_score = k, score
        if best >= 0:
            refs[best].extend(r for r in numbers if r not in refs[best])
    return [sorted(r, key=_natural) for r in refs]


def _osm_stops(osm, outlines: list) -> list[tuple[str, float, float]]:
    """Where trains stop, near a platform: (ref, x, y)."""
    import shapely

    if osm is None or not outlines:
        return []
    zone = shapely.union_all(np.array(outlines, dtype=object))
    out = []
    for feature in osm.of_kind("rail_stop"):
        x, y = (float(v) for v in feature.centroid)
        if shapely.distance(shapely.Point(x, y), zone) > STOP_REACH_M:
            continue
        numbers = _refs_of(feature.tags)
        out.append((numbers[0] if numbers else "", x, y))
    return sorted(out, key=lambda s: (_natural(s[0]), s[1], s[2]))


def _osm_station(osm, outlines: list) -> dict:
    """The nearest station's name and code, within `STATION_REACH_M`."""
    import shapely

    if osm is None or not outlines:
        return {}
    zone = shapely.union_all(np.array(outlines, dtype=object))
    best, best_d = {}, STATION_REACH_M
    for feature in osm.of_kind("rail_station"):
        x, y = (float(v) for v in feature.centroid)
        d = shapely.distance(shapely.Point(x, y), zone)
        if d <= best_d and feature.tags.get("name"):
            best_d = d
            best = {"name": feature.tags["name"], "code": feature.tags.get("railway:ref")}
    return best


def plan_stations(
    bbox: BBox,
    rails,
    survey=None,
    *,
    fetch_kwargs: dict | None = None,
    osm=None,
) -> StationPlan:
    """Which platforms have a train track along them, and the survey along
    the tracks near them, from the rails' centrelines before they are drawn.

    `survey(x, y)` reads the AHN DTM at its own half metre; without one the
    plan has no profile and the rails lie on the ground as drawn. `osm` (an
    `osm.OsmSet`) gives the platforms their numbers and the trains their
    stops; without it they are numbered in turn and nobody stops.
    """
    import shapely

    from .rails import densify

    plan = StationPlan(survey=survey)
    lines = _train_lines(rails) if rails is not None else []
    if not lines:
        return plan
    shapes = [shapely.LineString(line.points) for line in lines]
    tracks = _Tracks(shapes, [np.zeros(1)] * len(shapes))
    outlines, counts = fetch_outlines(bbox, fetch_kwargs)
    plan.counts.update(counts)
    plan.counts["skipped_no_train_track"] = 0
    # West to east, so the names read along the station the way a map does.
    outlines.sort(key=lambda p: (round(p.centroid.x, 1), round(p.centroid.y, 1)))
    for polygon in outlines:
        # Cut once, before the bands are split off: the bands then share the
        # outline's vertices with the sides.
        polygon = shapely.segmentize(polygon, STEP_M)
        edge, _ = _edge(polygon, tracks)
        if edge is None:
            plan.counts["skipped_no_train_track"] += 1
            continue
        plan.outlines.append(polygon)
    plan.refs = _number_outlines(plan.outlines, osm)
    plan.stops = _osm_stops(osm, plan.outlines)
    plan.station = _osm_station(osm, plan.outlines)
    plan.counts["numbered_from_osm"] = sum(1 for r in plan.refs if r)
    plan.counts["stops_from_osm"] = len(plan.stops)
    if not plan.outlines or survey is None:
        return plan

    reach = ZONE_M + RAMP_M + SURVEY_GAP_M
    zone = shapely.union_all(np.array(plan.outlines, dtype=object))
    xy = []
    for line in lines:
        points = densify(np.asarray(line.points, dtype=np.float64), SURVEY_STEP_M)
        near = shapely.distance(shapely.points(points), zone) <= reach
        xy.append(points[near])
    xy = np.concatenate(xy) if xy else np.zeros((0, 2))
    z = np.asarray(survey(xy[:, 0], xy[:, 1]), dtype=np.float64) if len(xy) else np.zeros(0)
    known = np.isfinite(z)
    plan.survey_xy, plan.survey_z = xy[known], z[known]
    plan.counts["survey_points"] = int(known.sum())
    plan.counts["survey_points_missing"] = int((~known).sum())
    return plan


@dataclass
class PlatformSet:
    tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))  # RD + NAP
    tri_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    tri_platform: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    names: list[str] = field(default_factory=list)
    # Each platform's numbers from OpenStreetMap, empty where none was mapped.
    refs: list = field(default_factory=list)
    # Each platform's outline and the stretches of it along a track, for
    # `station_layout`.
    outlines: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    # Points along every edge, the platform's top there and the rail top of
    # the track beside it: the checks hold the one to the other.
    edge_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    edge_top: np.ndarray = field(default_factory=lambda: np.zeros(0))
    edge_rail_top: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # Where the ground was made to give way, and how high it may be there.
    probe_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    probe_limit: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # The probes over a tunnel asking for the ground lower than its ceiling,
    # where the ground was held up instead (`_give_way`).
    probe_held: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    # Along the tracks beside the platforms: the rail top as drawn and the
    # survey under it, read afresh, for the checks.
    track_rail_top: np.ndarray = field(default_factory=lambda: np.zeros(0))
    track_survey: np.ndarray = field(default_factory=lambda: np.zeros(0))
    above_rail_m: float = ABOVE_RAIL_M
    counts: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.names)

    def stats(self) -> dict:
        return {"platforms": len(self.names), "above_rail_m": self.above_rail_m, **self.counts}

    def top_at(self, x, y) -> np.ndarray:
        """The platform's top over each point, NaN off every platform."""
        import shapely

        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        out = np.full(len(x), np.nan)
        top = self.tris[self.tri_kind != SIDES] if len(self.tris) else np.zeros((0, 3, 3))
        if not len(top) or not len(x):
            return out
        tree = shapely.STRtree(shapely.polygons(top[:, :, :2]))
        point, tri = tree.query(shapely.points(np.column_stack([x, y])), predicate="intersects")
        # One triangle per point: on a shared edge either gives the same height.
        point, first = np.unique(point, return_index=True)
        a, b, c = (top[tri[first], k] for k in range(3))
        d1, d2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
        q = np.column_stack([x[point], y[point]]) - a[:, :2]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        u = (q[:, 0] * d2[:, 1] - q[:, 1] * d2[:, 0]) / det
        v = (d1[:, 0] * q[:, 1] - d1[:, 1] * q[:, 0]) / det
        out[point] = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
        return out

    def lift(self, xy: np.ndarray, ground_z: np.ndarray) -> tuple[np.ndarray, int]:
        """What stands on a platform, set on its top: it was placed on the
        survey before the platform was built, a metre down where the platform
        is newer than the survey. The new heights, and how many moved."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        ground_z = np.asarray(ground_z, dtype=np.float64)
        top = self.top_at(xy[:, 0], xy[:, 1])
        on = np.isfinite(top)
        moved = on & ~(np.abs(ground_z - top) <= 0.005)
        return np.where(on, top, ground_z), int(moved.sum())

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            tris=self.tris.astype(np.float64),
            tri_kind=self.tri_kind.astype(np.int8),
            tri_platform=self.tri_platform.astype(np.int32),
            # Plain unicode arrays: Blender reads these without pickle.
            platform_names=np.array(self.names or [""], dtype=str),
            platform_refs=np.array([";".join(r) for r in self.refs] or [""], dtype=str),
            kind_names=np.array([KIND_NAMES[k] for k in sorted(KIND_NAMES)], dtype=str),
        )
        LOG.info("wrote %s (%d platforms)", path, len(self.names))
        return path


def _flat_triangles(region) -> np.ndarray:
    """A region as triangles in plan, counter-clockwise, (n, 3, 2)."""
    import shapely

    out = []
    for polygon in _polygons(region):
        if polygon.area < 0.01:
            continue
        pieces = shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
        if not len(pieces):
            continue
        out.append(shapely.get_coordinates(shapely.get_exterior_ring(pieces)).reshape(-1, 4, 2)[:, :3])
    if not out:
        return np.zeros((0, 3, 2))
    tris = np.concatenate(out)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    cross = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    keep = np.abs(cross) > 1e-9
    tris, cross = tris[keep], cross[keep]
    clockwise = cross < 0
    tris[clockwise] = tris[clockwise][:, [0, 2, 1]]
    return tris


def _lifted(flat: np.ndarray, z_at) -> np.ndarray:
    """Plan triangles at the height `z_at` gives each corner."""
    if not len(flat):
        return np.zeros((0, 3, 3))
    z = np.asarray(z_at(flat.reshape(-1, 2)), dtype=np.float64).reshape(-1, 3, 1)
    return np.concatenate([flat, z], axis=2)


def _sides(polygon, top_at, bottom_at) -> np.ndarray:
    """Walls round every ring of the outline, facing out."""
    import shapely
    from shapely.geometry.polygon import orient

    tris = []
    # Exterior counter-clockwise, holes clockwise: the body is on the left of
    # every ring, so a wall from a to b faces to its right, out of it.
    shaped = orient(polygon, sign=1.0)
    for ring in [shaped.exterior, *shaped.interiors]:
        c = shapely.get_coordinates(ring)
        top = np.asarray(top_at(c), dtype=np.float64)
        bottom = np.asarray(bottom_at(c), dtype=np.float64)
        for i in range(len(c) - 1):
            a_b = np.r_[c[i], bottom[i]]
            b_b = np.r_[c[i + 1], bottom[i + 1]]
            a_t = np.r_[c[i], top[i]]
            b_t = np.r_[c[i + 1], top[i + 1]]
            tris.append([a_b, b_b, b_t])
            tris.append([a_b, b_t, a_t])
    return np.array(tris, dtype=np.float64).reshape(-1, 3, 3)


def _grid_inside(region, spacing: float) -> np.ndarray:
    """Points on a grid inside a region, and along its outline."""
    import shapely

    out = []
    for polygon in _polygons(region):
        xmin, ymin, xmax, ymax = polygon.bounds
        xs = np.arange(xmin + spacing / 2.0, xmax, spacing)
        ys = np.arange(ymin + spacing / 2.0, ymax, spacing)
        if len(xs) and len(ys):
            gx, gy = np.meshgrid(xs, ys)
            gx, gy = gx.ravel(), gy.ravel()
            inside = shapely.contains_xy(polygon, gx, gy)
            out.append(np.column_stack([gx[inside], gy[inside]]))
        for ring in [polygon.exterior, *polygon.interiors]:
            out.append(shapely.get_coordinates(shapely.segmentize(ring, spacing)))
    return np.concatenate(out) if out else np.zeros((0, 2))


def _under_the_ballast(tracks: _Tracks, plan: StationPlan, bed_below_top: float):
    """Points across the ballast of every track the profile moved, and the
    top of the ballast there: the ground as drawn rose through it."""
    import shapely

    from .rails import KIND_TRAIN, PROFILES

    half = PROFILES[KIND_TRAIN].ballast_half_width
    across = np.arange(-half, half + 1e-9, PROBE_M)
    xy, limit = [], []
    for k, line in enumerate(tracks.lines):
        steps = np.arange(0.0, line.length + 1e-9, 1.0)
        centre = shapely.get_coordinates(shapely.line_interpolate_point(line, steps))
        moved = plan.weight(centre[:, 0], centre[:, 1]) > 0.0
        if not moved.any():
            continue
        centre, steps = centre[moved], steps[moved]
        ahead = shapely.get_coordinates(shapely.line_interpolate_point(line, steps + 0.5))
        behind = shapely.get_coordinates(shapely.line_interpolate_point(line, steps - 0.5))
        d = ahead - behind
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
        normal = np.column_stack([-d[:, 1], d[:, 0]])
        top = np.interp(steps, tracks.along[k], tracks.tops[k]) - bed_below_top
        points = centre[:, None, :] + across[None, :, None] * normal[:, None, :]
        xy.append(points.reshape(-1, 2))
        limit.append(np.repeat(top, len(across)))
    if not xy:
        return np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(xy), np.concatenate(limit)


def _give_way(terrain, xy: np.ndarray, limit: np.ndarray, tunnels=None) -> dict:
    """Push the ground down to under `limit` at every point, as little as that
    takes. `limit` is for what the model shows, layer and all, so the layer's
    own lift there comes off it first.

    Never into a tunnel (`tunnels`, a TunnelPlan): over one the ground stays
    `OVER_CEILING_M` over its ceiling. Under Utrecht Centraal the ground under
    the ballast came down two metres, a metre through the ceiling of the
    passage beneath, when the passage was planned under the platforms rather
    than the tracks. Where a track is lower than that still, the ground shows
    through its bed rather than inside the tube."""
    from .elevation import lower_under

    keep = np.isfinite(limit)
    xy, limit = xy[keep], limit[keep]
    if not len(xy):
        return {"vertices": 0, "max_m": 0.0}
    lift = np.asarray(terrain.surface(xy[:, 0], xy[:, 1]), dtype=np.float64) - np.asarray(
        terrain.ground(xy[:, 0], xy[:, 1]), dtype=np.float64
    )
    lift = np.where(np.isfinite(lift), lift, 0.0)
    points = np.column_stack([xy, limit - lift])
    keep_above = None
    if tunnels is not None and len(tunnels):
        from .tunnels import OVER_CEILING_M

        def keep_above(x, y):
            return tunnels.ceiling_at(x, y) + OVER_CEILING_M

    return lower_under(
        terrain, points, clearance_m=0.0, under="the platforms", record=False,
        keep_above=keep_above,
    )


def build_platforms(
    plan: StationPlan,
    rails,
    terrain,
    *,
    ground_at=None,
    above_rail_m: float = ABOVE_RAIL_M,
    rail_step_m: float = 4.0,
    lower_ground: bool = True,
    tunnels=None,
) -> PlatformSet:
    """Every platform in `plan` as a body, beside the rails as drawn.

    `rails` is the rails stage's RailSet, drawn on `terrain` as it stands
    with `ground_at` (the plan's `ground_at(terrain.surface)`) as the ground
    beside the platforms; `rail_step_m` the step it cut the tracks at. So the
    rail tops read here are the ones it drew. The ground is lowered where
    the platforms and the moved track need it, in `terrain` itself: save it
    again afterwards. Not into a tunnel under them (`tunnels`, the
    TunnelPlan; see `_give_way`).
    """
    import shapely

    from .rails import KIND_TRAIN, PROFILES

    result = PlatformSet(above_rail_m=float(above_rail_m))
    result.counts.update(plan.counts if plan is not None else {})
    if plan is None or not len(plan) or rails is None or not len(rails.lines):
        return result

    def drawn(x, y):
        base = np.asarray(terrain.surface(x, y), dtype=np.float64)
        if ground_at is None:
            return base
        moved = np.asarray(ground_at(x, y), dtype=np.float64)
        return np.where(np.isfinite(moved), moved, base)

    tracks = _train_tracks(rails, drawn, rail_step_m)
    if not len(tracks):
        return result
    profile = PROFILES[KIND_TRAIN]
    bed_below_rail = profile.rail_height + profile.ballast_lift

    plans, plan_refs = [], []
    refs = plan.refs if len(plan.refs) == len(plan.outlines) else [[] for _ in plan.outlines]
    for polygon, numbers in zip(plan.outlines, refs):
        edge, used = _edge(polygon, tracks)
        if edge is None:
            result.counts["skipped_no_train_track"] = result.counts.get("skipped_no_train_track", 0) + 1
            continue
        plans.append((polygon, edge, tracks.subset(used)))
        plan_refs.append(list(numbers))

    # The ground first, everywhere: one platform's strip can lie under the
    # next one's ballast.
    probe_xy, probe_limit = [], []
    for polygon, edge, own in plans:
        inside = _grid_inside(polygon, PROBE_M)
        probe_xy.append(inside)
        probe_limit.append(own.rail_top(inside) + above_rail_m - TOP_CLEAR_M)
        strip = edge.buffer(STRIP_M, cap_style="flat", join_style="mitre").difference(polygon)
        beside = _grid_inside(strip, PROBE_M)
        probe_xy.append(beside)
        probe_limit.append(own.rail_top(beside) - profile.rail_height - BED_CLEAR_M)
    if ground_at is not None:
        bed_xy, bed_top = _under_the_ballast(tracks, plan, profile.rail_height)
        # Not under a platform: a track's ballast runs a little way under the
        # platform's edge, and the platform's own limit holds there.
        if len(bed_xy):
            under = shapely.union_all(np.array([p for p, _, _ in plans], dtype=object))
            outside = ~shapely.contains_xy(under, bed_xy[:, 0], bed_xy[:, 1])
            probe_xy.append(bed_xy[outside])
            probe_limit.append(bed_top[outside] - BED_CLEAR_M)
    if probe_xy:
        result.probe_xy = np.concatenate(probe_xy)
        result.probe_limit = np.concatenate(probe_limit)
    if lower_ground and len(result.probe_xy):
        if tunnels is not None and len(tunnels):
            from .tunnels import OVER_CEILING_M

            guard = tunnels.ceiling_at(result.probe_xy[:, 0], result.probe_xy[:, 1]) + OVER_CEILING_M
            result.probe_held = np.isfinite(guard) & (result.probe_limit < guard)
        lowered = _give_way(terrain, result.probe_xy, result.probe_limit, tunnels=tunnels)
        result.counts["ground_vertices_lowered"] = int(lowered.get("vertices", 0))
        result.counts["ground_lowered_max_m"] = float(lowered.get("max_m", 0.0))
        if "held_up" in lowered:
            result.counts["ground_vertices_held_over_a_tunnel"] = int(lowered["held_up"])

    chunks, kinds, owners = [], [], []
    edge_xy, edge_top, edge_rail = [], [], []
    track_top, track_survey = [], []
    area = edge_m = 0.0
    for (polygon, edge, own), numbers in zip(plans, plan_refs):
        n = len(result.names)

        def top_at(xy, own=own):
            return own.rail_top(np.asarray(xy, dtype=np.float64).reshape(-1, 2)) + above_rail_m

        def bottom_at(xy, own=own):
            xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
            bed = own.rail_top(xy) - bed_below_rail
            ground = np.asarray(terrain.surface(xy[:, 0], xy[:, 1]), dtype=np.float64)
            ground = np.where(np.isfinite(ground), ground, bed)
            return np.minimum(bed, ground) - BURY_M

        bands = edge.buffer(EDGE_STONE_M, cap_style="flat", join_style="mitre")
        outer = edge.buffer(TACTILE_FROM_M + TACTILE_M, cap_style="flat", join_style="mitre")
        inner = edge.buffer(TACTILE_FROM_M, cap_style="flat", join_style="mitre")
        stones = polygon.intersection(bands)
        tactile = polygon.intersection(outer.difference(inner)).difference(stones)
        paving = polygon.difference(stones).difference(tactile)
        parts = [
            (PAVING, _lifted(_flat_triangles(paving), top_at)),
            (EDGE_STONES, _lifted(_flat_triangles(stones), top_at)),
            (TACTILE, _lifted(_flat_triangles(tactile), top_at)),
            (SIDES, _sides(polygon, top_at, bottom_at)),
            # The bottom, facing down: the body is closed for whatever is
            # made of it downstream, a collider or a NavMesh.
            (SIDES, _lifted(_flat_triangles(polygon), bottom_at)[:, [0, 2, 1]]),
        ]
        for kind, tris in parts:
            if len(tris):
                chunks.append(tris)
                kinds.append(np.full(len(tris), kind, dtype=np.int8))
                owners.append(np.full(len(tris), n, dtype=np.int32))
        name = "Perron_" + ("_".join(numbers) if numbers else f"{n + 1:02d}")
        if name in result.names:
            name += f"_{sum(1 for other in result.names if other.startswith(name)) + 1}"
        result.names.append(name)
        result.refs.append(numbers)
        result.outlines.append(polygon)
        result.edges.append(edge)
        area += polygon.area
        edge_m += edge.length
        for line in shapely.get_parts(edge):
            steps = np.arange(0.0, line.length + 1e-9, 1.0)
            xy = shapely.get_coordinates(shapely.line_interpolate_point(line, steps))
            edge_xy.append(xy)
            edge_top.append(top_at(xy))
            edge_rail.append(own.rail_top(xy))
            # The track beside this stretch of edge, read against the survey
            # itself rather than the profile made from it.
            if plan.survey is not None:
                idx, _ = own.nearest(xy)
                on_track = np.full_like(xy, np.nan)
                along = own._along(xy, idx)
                for k in np.unique(idx[idx >= 0]):
                    sel = idx == k
                    on_track[sel] = shapely.get_coordinates(
                        shapely.line_interpolate_point(own.lines[k], along[sel])
                    )
                track_top.append(own.rail_top(on_track, idx))
                track_survey.append(np.asarray(plan.survey(on_track[:, 0], on_track[:, 1]), dtype=np.float64))

    if chunks:
        result.tris = np.concatenate(chunks)
        result.tri_kind = np.concatenate(kinds)
        result.tri_platform = np.concatenate(owners)
        result.edge_xy = np.concatenate(edge_xy)
        result.edge_top = np.concatenate(edge_top)
        result.edge_rail_top = np.concatenate(edge_rail)
    if track_top:
        result.track_rail_top = np.concatenate(track_top)
        result.track_survey = np.concatenate(track_survey)
    result.counts["area_m2"] = round(area, 1)
    result.counts["edge_m"] = round(edge_m, 1)
    LOG.info(
        "platforms: %d built (%.0f m2, %.0f m of edge), %d with no train track at grade, "
        "%d vertices of ground lowered",
        len(result.names), area, edge_m, result.counts.get("skipped_no_train_track", 0),
        result.counts.get("ground_vertices_lowered", 0),
    )
    return result


def _ends(points: np.ndarray):
    """A line's two ends, each with the way the line leaves it, outwards."""
    def away(a, b):
        d = a - b
        return d / max(float(np.linalg.norm(d)), 1e-12)

    return (points[0], away(points[0], points[1])), (points[-1], away(points[-1], points[-2]))


def _chain(drawn: list, start: int) -> tuple[np.ndarray, np.ndarray]:
    """The track through line `start`, joined to the line that runs on
    straightest at each end, as far as the drawn lines go: points and the
    rail top at each.

    `drawn` is `RailSet.drawn` cut to the train lines: (index, points,
    rail_top). A line is used once, so a loop ends where it closes."""
    cos_limit = math.cos(math.radians(JOIN_ANGLE_DEG))
    by_index = {index: (points, top) for index, points, top in drawn}
    points, top = by_index[start]
    path_xy, path_z = [np.asarray(points)], [np.asarray(top)]
    used = {start}

    def extend(xy: np.ndarray, forward: bool):
        pieces_xy, pieces_z = [], []
        end_xy = xy[-1] if forward else xy[0]
        end_dir = _ends(xy)[1 if forward else 0][1]
        while True:
            best, best_cos = None, cos_limit
            for index, (pts, z) in by_index.items():
                if index in used:
                    continue
                for which, (point, leave) in enumerate(_ends(pts)):
                    if np.linalg.norm(point - end_xy) > JOIN_M:
                        continue
                    # Joining here, the line runs on the opposite way it
                    # leaves its end.
                    c = float(np.dot(-leave, end_dir))
                    if c > best_cos:
                        best, best_cos = (index, which), c
            if best is None:
                break
            index, which = best
            pts, z = by_index[index]
            pts, z = (pts, z) if which == 0 else (pts[::-1], z[::-1])
            used.add(index)
            pieces_xy.append(pts[1:])
            pieces_z.append(z[1:])
            end_xy, end_dir = pts[-1], _ends(pts)[1][1]
        return pieces_xy, pieces_z

    ahead_xy, ahead_z = extend(path_xy[0], True)
    behind_xy, behind_z = extend(path_xy[0][::-1], True)
    xy = np.concatenate([*(p[::-1] for p in reversed(behind_xy)), path_xy[0], *ahead_xy])
    z = np.concatenate([*(q[::-1] for q in reversed(behind_z)), path_z[0], *ahead_z])
    return xy, z


def _resample(xy: np.ndarray, z: np.ndarray, step: float):
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    keep = np.concatenate([[True], np.diff(along) > 1e-6])
    xy, z, along = xy[keep], z[keep], along[keep]
    at = np.linspace(0.0, along[-1], max(2, int(math.ceil(along[-1] / step)) + 1))
    return (
        np.column_stack([np.interp(at, along, xy[:, 0]), np.interp(at, along, xy[:, 1])]),
        np.interp(at, along, z),
        at,
    )


def station_layout(platforms: PlatformSet, plan: StationPlan, rails) -> dict:
    """Where a train runs through the station and where it stops.

    One stop per OpenStreetMap ``railway=stop`` near a platform, or, where
    nobody mapped one, one at the middle of every platform edge's track. Each
    stop is on a path: the track through it as drawn (`RailSet.drawn`), joined
    on across the area, with the rail top along it. Paths are shared by the
    stops on the same track. Heights are NAP, positions RD.
    """
    import shapely

    from .rails import KIND_TRAIN

    out = {"station": dict(plan.station) if plan is not None else {}, "platforms": [], "tracks": [], "stops": []}
    if not len(platforms) or rails is None or not rails.drawn:
        return out
    drawn = [d for d in rails.drawn if rails.lines[d[0]].kind == KIND_TRAIN]
    if not drawn:
        return out
    lines = [shapely.LineString(points) for _, points, _ in drawn]
    tree = shapely.STRtree(np.array(lines, dtype=object))

    for name, numbers, polygon, edge in zip(platforms.names, platforms.refs, platforms.outlines, platforms.edges):
        out["platforms"].append({
            "name": name, "refs": list(numbers),
            "rd_centre": [round(polygon.centroid.x, 3), round(polygon.centroid.y, 3)],
            "area_m2": round(polygon.area, 1), "edge_m": round(edge.length, 1),
        })

    # The stops: OpenStreetMap's, else the middle of each edge.
    stops = []
    for ref, x, y in (plan.stops if plan is not None else []):
        stops.append({"ref": ref, "xy": np.array([x, y]), "source": "openstreetmap"})
    if not stops:
        for name, numbers, edge in zip(platforms.names, platforms.refs, platforms.edges):
            for part in shapely.get_parts(edge):
                if part.length < 10.0:
                    continue
                mid = shapely.get_coordinates(part.interpolate(0.5, normalized=True))[0]
                stops.append({"ref": numbers[0] if len(numbers) == 1 else "", "xy": mid,
                              "source": "platform_middle", "platform": name})

    paths = {}  # start line index -> track record
    for stop in stops:
        hit, dist = tree.query_nearest(shapely.Point(stop["xy"]), return_distance=True, all_matches=False)
        if not len(hit) or dist[0] > STOP_REACH_M:
            continue
        k = int(hit[0])
        index = drawn[k][0]
        # A track already walked through this line: the same path.
        track = next((rec for rec in paths.values() if index in rec["_lines"]), None)
        if track is None:
            xy, z = _chain(drawn, index)
            xy, z, along = _resample(xy, z, PATH_STEP_M)
            track = {"id": len(paths), "_lines": set(), "_line": shapely.LineString(xy), "_z": z,
                     "_along": along, "rd": xy, "rail_top_nap": z}
            # Which drawn lines the path runs along, so a second stop on
            # it finds it.
            for j, line in enumerate(lines):
                if track["_line"].buffer(0.5).contains(line.interpolate(0.5, normalized=True)):
                    track["_lines"].add(drawn[j][0])
            track["_lines"].add(index)
            paths[track["id"]] = track
        along = float(track["_line"].project(shapely.Point(stop["xy"])))
        on = shapely.get_coordinates(track["_line"].interpolate(along))[0]
        ahead = shapely.get_coordinates(track["_line"].interpolate(min(along + 1.0, track["_line"].length)))[0]
        behind = shapely.get_coordinates(track["_line"].interpolate(max(along - 1.0, 0.0)))[0]
        d = ahead - behind
        heading = (90.0 - math.degrees(math.atan2(d[1], d[0]))) % 360.0
        # The platform this stop serves: its number, else the nearest.
        platform, side = stop.get("platform"), None
        if platform is None:
            named = [n for n, numbers in zip(platforms.names, platforms.refs) if stop["ref"] in numbers]
            if named:
                platform = named[0]
            else:
                dists = [shapely.distance(shapely.Point(on), p) for p in platforms.outlines]
                platform = platforms.names[int(np.argmin(dists))]
        polygon = platforms.outlines[platforms.names.index(platform)]
        # Which side the platform is on, facing along the path.
        to_platform = shapely.get_coordinates(shapely.shortest_line(polygon, shapely.Point(on)))[0] - on
        cross = d[0] * to_platform[1] - d[1] * to_platform[0]
        side = "left" if cross > 0 else "right"
        out["stops"].append({
            "ref": stop["ref"] or None, "platform": platform, "track": track["id"],
            "along_m": round(along, 2),
            "rd": [round(float(on[0]), 3), round(float(on[1]), 3)],
            "rail_top_nap": round(float(np.interp(along, track["_along"], track["_z"])), 3),
            "heading_deg": round(heading, 1), "platform_side": side, "source": stop["source"],
        })

    for track in sorted(paths.values(), key=lambda r: r["id"]):
        refs = sorted({s["ref"] for s in out["stops"] if s["track"] == track["id"] and s["ref"]}, key=_natural)
        out["tracks"].append({
            "id": track["id"], "refs": refs, "length_m": round(float(track["_along"][-1]), 1),
            "rd": track["rd"], "rail_top_nap": track["rail_top_nap"],
        })
    return out


def write_station_list(layout: dict, geo, out_dir: Path, filename: str = "station.json") -> Path | None:
    """`station_layout` for an engine: the platforms, the paths a train runs
    along and the stops on them. Same frame and conventions as ``signs.json``."""
    import json

    if not layout.get("platforms"):
        return None

    def local(x, y):
        lx, lz = geo.rd_to_local(x, y)
        return {"x": round(float(lx), 3), "z": round(float(lz), 3)}

    tracks = []
    for track in layout["tracks"]:
        xy = np.asarray(track["rd"], dtype=np.float64)
        lx, lz = geo.rd_to_local(xy[:, 0], xy[:, 1])
        tracks.append({
            "id": track["id"], "refs": track["refs"], "length_m": track["length_m"],
            "step_m": PATH_STEP_M,
            "rd": [[round(float(x), 3), round(float(y), 3)] for x, y in xy],
            "local": [[round(float(x), 3), round(float(z), 3)] for x, z in zip(lx, lz)],
            "rail_top_nap": [round(float(v), 3) for v in track["rail_top_nap"]],
        })
    payload = {
        "crs": "EPSG:28992",
        "note": (
            "local.x / local.z are metres in the model frame; heights are NAP, subtract "
            "metadata.ground_z_offset_nap for local Y. A track is the path a train runs "
            "along, its points every step_m with the rail top at each; a stop is a point on "
            "one, along_m from its first point. heading_deg is the direction of increasing "
            "along_m as a Unity Y rotation (clockwise from north); platform_side is the "
            "platform's side, facing that way."
        ),
        "source": (
            "Platforms and tracks from the BGT (PDOK); platform numbers, stops and the "
            "station's name from OpenStreetMap (ODbL), where mapped."
        ),
        "station": layout.get("station") or {},
        "platforms": [
            {**p, "local_centre": local(*p["rd_centre"])} for p in layout["platforms"]
        ],
        "tracks": tracks,
        "stops": [{**s, "local": local(*s["rd"])} for s in layout["stops"]],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    LOG.info("wrote %s (%d tracks, %d stops)", path, len(tracks), len(payload["stops"]))
    return path


def save_platforms(platforms: PlatformSet, path: Path) -> Path:
    return platforms.save(path)


__all__ = [
    "ABOVE_RAIL_M",
    "KIND_NAMES",
    "PlatformSet",
    "station_layout",
    "write_station_list",
    "StationPlan",
    "build_platforms",
    "fetch_outlines",
    "plan_stations",
    "save_platforms",
]
