"""Railways, trams and metro from the BGT.

The first linear dataset in the pipeline. Everything else arrives as polygons
to fill or points to stand something on; ``spoor`` arrives as one centreline
per track, so the geometry has to be built out sideways from a line rather than
filled in from an outline.

What comes back is one line per running track, not one per route, so a station
throat resolves into individual tracks through the points. ``functie`` separates
heavy rail from tram and light rail, which matters because they are built
differently: a railway sits on a raised ballast bed and a city tram is set flush
into the street, and drawing a gravel bed down a shopping street would be worse
than drawing nothing.

Sleepers are in the ballast texture rather than in the geometry. There are
38 km of track within a kilometre of Utrecht Centraal, which at a sleeper every
600 mm is 63,000 of them; as a texture repeating along the track they are free.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geo import BBox

LOG = logging.getLogger(__name__)

KIND_TRAIN = 0
KIND_TRAM = 1
KIND_METRO = 2

KIND_NAMES = {KIND_TRAIN: "train", KIND_TRAM: "tram", KIND_METRO: "metro"}

# BGT `functie` on a spoor, mapped to how the track is built.
RAIL_FUNCTIONS: dict[str, int] = {
    "trein": KIND_TRAIN,
    "tram": KIND_TRAM,
    "sneltram": KIND_METRO,
    "metro": KIND_METRO,
}


@dataclass(frozen=True)
class TrackProfile:
    """How wide the bed is and how the rails sit on it, in metres."""

    ballast_half_width: float
    ballast_lift: float
    rail_height: float
    rail_half_width: float
    # Standard gauge, which every one of these uses in the Netherlands.
    gauge: float = 1.435


PROFILES: dict[int, TrackProfile] = {
    # A railway sits on a ballast shoulder well wider than the sleepers.
    KIND_TRAIN: TrackProfile(
        ballast_half_width=1.95, ballast_lift=0.12, rail_height=0.20,
        rail_half_width=0.04,
    ),
    # A street tram has no bed at all: the rails are set into the paving, so
    # the road surface underneath is what shows between them.
    KIND_TRAM: TrackProfile(
        ballast_half_width=0.0, ballast_lift=0.0, rail_height=0.03,
        rail_half_width=0.035,
    ),
    KIND_METRO: TrackProfile(
        ballast_half_width=1.65, ballast_lift=0.10, rail_height=0.16,
        rail_half_width=0.04,
    ),
}

# How far apart points along a track may be, so the track as drawn follows the
# curves of its bed (`track_profile`) rather than cutting across them.
DEFAULT_STEP_M = 4.0

# A street tram's rails each follow the ground under themselves, read every
# `STREET_STEP_M` along it, to within `STREET_OFF_M`: they stand 3 cm over it.
STREET_STEP_M = 0.25
STREET_OFF_M = 0.005

# A miter join at a sharp vertex would run away to infinity, so the widening is
# capped. Rail curves are gentle, so this almost never binds.
MAX_MITER = 2.5


@dataclass
class RailLine:
    """One running track."""

    points: np.ndarray  # (n, 2) in RD
    kind: int
    # BGT relatieve_hoogteligging: 0 at grade, above zero on a viaduct, below
    # in a tunnel.
    level: int
    # The BGT's lokaal_id, to find a track again by.
    ident: str = ""
    # Set in a road on a viaduct (`plan` rule "raised_street_track"): planned
    # with the deck like any track on a bridge, but drawn with no bed, its
    # rails in the road as a street tram's are.
    flush: bool = False

    @property
    def length_m(self) -> float:
        if len(self.points) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())


@dataclass
class RailSet:
    lines: list[RailLine] = field(default_factory=list)
    # Drawn once the beds, the decks and the tunnels are known.
    ballast_tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))
    ballast_kind: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int32)
    )
    ballast_uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    rail_tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))
    rail_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    rail_uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    # Every line as drawn: (index into `lines`, its points, the rail top at
    # each), for what runs along the track afterwards, a train among them.
    drawn: list = field(default_factory=list)
    # Beside each of those, what the survey read under the track at each
    # point (the deck as built, on one), NaN where it read nothing: how
    # steep the ground really is there, for the checks.
    read: list = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.lines)

    def length_m(self, kind: int | None = None) -> float:
        return float(
            sum(
                line.length_m
                for line in self.lines
                if kind is None or line.kind == kind
            )
        )

    def stats(self) -> dict:
        out: dict = {
            "tracks": len(self.lines),
            "track_length_m": round(self.length_m(), 1),
        }
        for kind, name in KIND_NAMES.items():
            length = self.length_m(kind)
            if length:
                out[f"{name}_length_m"] = round(length, 1)
        out.update(self.counts)
        return out


def clip_line_to_bbox(points: np.ndarray, bbox: BBox) -> list[np.ndarray]:
    """Trim a polyline to the bbox, returning the pieces that survive.

    A railway does not stop at the edge of the area, and the BGT returns any
    track that touches it in full: one line out of Utrecht Centraal stretched
    the model to 1592 m across an 800 m box. Water had the same problem and the
    same answer — a building is kept whole because cutting one opens it up, but
    a line has no inside to expose.

    Several pieces come back when a track leaves the area and returns, which
    happens wherever a curve clips a corner.
    """
    points = np.asarray(points, dtype=np.float64)[:, :2]
    if len(points) < 2:
        return []

    pieces: list[list[np.ndarray]] = []
    current: list[np.ndarray] = []

    for start, end in zip(points[:-1], points[1:]):
        span = _clip_segment(start, end, bbox)
        if span is None:
            # Outside: whatever run was open has ended.
            if len(current) >= 2:
                pieces.append(current)
            current = []
            continue

        t0, t1 = span
        delta = end - start
        entry = start + delta * t0
        exit_ = start + delta * t1

        if current and np.allclose(current[-1], entry, rtol=0.0, atol=1e-9):
            current.append(exit_)
        else:
            if len(current) >= 2:
                pieces.append(current)
            current = [entry, exit_]

        # A segment that leaves the box early ends the run.
        if t1 < 1.0 - 1e-12:
            if len(current) >= 2:
                pieces.append(current)
            current = []

    if len(current) >= 2:
        pieces.append(current)

    return [np.asarray(piece) for piece in pieces if len(piece) >= 2]


def _clip_segment(start: np.ndarray, end: np.ndarray, bbox: BBox):
    """Liang-Barsky: the parameter range of a segment inside the box."""
    delta = end - start
    t0, t1 = 0.0, 1.0

    for numerator, denominator in (
        (start[0] - bbox.xmin, -delta[0]),
        (bbox.xmax - start[0], delta[0]),
        (start[1] - bbox.ymin, -delta[1]),
        (bbox.ymax - start[1], delta[1]),
    ):
        if abs(denominator) < 1e-12:
            # Parallel to this edge: either wholly inside it or wholly out.
            if numerator < 0:
                return None
            continue
        ratio = numerator / denominator
        if denominator < 0:
            if ratio > t1:
                return None
            t0 = max(t0, ratio)
        else:
            if ratio < t0:
                return None
            t1 = min(t1, ratio)

    return (t0, t1) if t1 > t0 else None


# How far a track's drawn line may stray from the BGT's. The BGT draws a curve
# as a vertex every few centimetres, which drawn as is made a curve a comb of
# hundreds of cross-edges beside straights cut every 4 m. Simplified to this
# first, a 300 m curve keeps a vertex every 8 m or so, and `densify` fills
# that in to the same spacing as the straights.
SIMPLIFY_M = 0.03


def simplify(points: np.ndarray, tolerance_m: float = SIMPLIFY_M) -> np.ndarray:
    """The line with every vertex dropped that it can lose within `tolerance_m`."""
    import shapely

    points = np.asarray(points, dtype=np.float64)[:, :2]
    if len(points) < 3 or tolerance_m <= 0:
        return points
    line = shapely.LineString(points).simplify(tolerance_m, preserve_topology=False)
    out = np.asarray(line.coords)[:, :2] if not line.is_empty else points
    return out if len(out) >= 2 else points[[0, -1]]


def densify(points: np.ndarray, max_step: float = DEFAULT_STEP_M) -> np.ndarray:
    """Insert points so no gap exceeds ``max_step``, keeping the originals.

    Resampling at a fixed interval instead would round off the curves: the BGT
    puts vertices where a track actually bends, so those are the points worth
    keeping. This only fills the long straights, where the ground underneath
    still has to be followed.
    """
    points = np.asarray(points, dtype=np.float64)[:, :2]
    if len(points) < 2:
        return points

    out = [points[0]]
    for start, end in zip(points[:-1], points[1:]):
        span = float(np.linalg.norm(end - start))
        if span <= 1e-9:
            continue
        steps = max(1, int(np.ceil(span / max_step)))
        for step in range(1, steps + 1):
            out.append(start + (end - start) * (step / steps))
    return np.asarray(out)


def offset_normals(points: np.ndarray) -> np.ndarray:
    """Per-vertex sideways direction, mitred so the ribbon has no gaps.

    Using each segment's own normal would leave a notch on the outside of every
    bend. Averaging the two adjacent normals and lengthening by ``1/cos`` keeps
    the edge continuous, which is what a mitre join is.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return np.zeros((len(points), 2))

    deltas = np.diff(points, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    lengths[lengths < 1e-12] = 1.0
    tangents = deltas / lengths[:, None]
    segment_normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])

    normals = np.empty_like(points)
    normals[0] = segment_normals[0]
    normals[-1] = segment_normals[-1]
    if len(points) > 2:
        normals[1:-1] = segment_normals[:-1] + segment_normals[1:]

    norms = np.linalg.norm(normals, axis=1)
    norms[norms < 1e-12] = 1.0
    normals /= norms[:, None]

    # 1/cos(half the turn) widens the join by exactly what the corner needs.
    cosines = np.ones(len(points))
    if len(points) > 2:
        cosines[1:-1] = np.einsum("ij,ij->i", normals[1:-1], segment_normals[:-1])
    cosines = np.clip(np.abs(cosines), 1.0 / MAX_MITER, 1.0)
    return normals / cosines[:, None]


def _ribbon(
    points: np.ndarray,
    z: np.ndarray,
    normals: np.ndarray,
    centre_offset: float,
    half_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """A flat strip along a line, as ``(triangles, uv)``.

    ``centre_offset`` shifts the whole strip sideways, which is how the two
    rails are placed either side of the track's centre.
    """
    if len(points) < 2 or half_width <= 0.0:
        return np.zeros((0, 3, 3)), np.zeros((0, 2))

    centre = points + normals * centre_offset
    left = centre + normals * half_width
    right = centre - normals * half_width

    left_3d = np.column_stack([left, z])
    right_3d = np.column_stack([right, z])

    # Distance along the track, so a tiling texture keeps its scale through
    # curves and the sleepers stay evenly spaced.
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(steps)])

    triangles = []
    uvs = []
    for i in range(len(points) - 1):
        a, b = left_3d[i], right_3d[i]
        c, d = left_3d[i + 1], right_3d[i + 1]
        triangles.append([a, b, d])
        triangles.append([a, d, c])
        v0, v1 = along[i], along[i + 1]
        uvs.extend([[0.0, v0], [1.0, v0], [1.0, v1]])
        uvs.extend([[0.0, v0], [1.0, v1], [0.0, v1]])

    return np.asarray(triangles), np.asarray(uvs)


def _rails_in_the_street(points: np.ndarray, street, gauge: float):
    """A track set in the paving: its points, their normals and the ground
    under each of its two rails, ``(n,)`` apiece.

    Read once every 4 m, midway between the rails, the ground bent up between
    two readings or to one side of them, and beside Utrecht Centraal one rail
    of the tram went in and out of the street. Only the points the ground or
    the curve needs are kept.
    """
    import shapely

    close = densify(points, STREET_STEP_M)
    normals = offset_normals(close)
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(close, axis=0).T))])
    # The curve's own points: those of `points` on `close`.
    ends = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    keep = np.zeros(len(close), dtype=bool)
    keep[np.searchsorted(along, ends - 1e-6).clip(0, len(close) - 1)] = True
    ground = []
    for side in (-0.5, 0.5):
        at = close + normals * side * gauge
        z = np.asarray(street(at[:, 0], at[:, 1]), dtype=np.float64)
        profile = shapely.LineString(np.column_stack([along, z])).simplify(STREET_OFF_M, preserve_topology=False)
        keep[np.searchsorted(along, shapely.get_coordinates(profile)[:, 0] - 1e-6).clip(0, len(close) - 1)] = True
        ground.append(z)
    return close[keep], normals[keep], ground[0][keep], ground[1][keep]


def _count(rails: RailSet, key: str) -> None:
    rails.counts[key] = rails.counts.get(key, 0) + 1


def build_track_geometry(
    rails: RailSet,
    profiles=None,
    *,
    street=None,
    step_m: float = DEFAULT_STEP_M,
    tunnel_floor=None,
) -> None:
    """Turn centrelines into ballast and rail geometry, each on its bed.

    `profiles` (`track_profile.TrackProfiles`) is the ground under the
    ballast of every track at or above ground, one smooth line along each run
    of track: drawn vertex by vertex on the ground, a track went down into
    every hole the survey had and up every step.

    On a viaduct too the profile alone: it was planned with the deck
    (`track_profile`), and drawn on the deck point by point a track stepped
    where the deck eases down to the street at its end. Below ground a track runs on
    its tunnel's floor (`tunnel_floor(x, y)`), and without one is left out.

    `street(x, y)` is the ground as built. A street tram is set in the paving
    and follows it, each rail the ground under itself (`_rails_in_the_street`),
    and so does a track no profile reached.
    """
    ballast_tris, ballast_kind, ballast_uv = [], [], []
    rail_tris, rail_kind, rail_uv = [], [], []
    rails.drawn = []
    rails.read = []

    for index, line in enumerate(rails.lines):
        points = densify(simplify(line.points), step_m)
        if len(points) < 2:
            continue

        profile = PROFILES.get(line.kind, PROFILES[KIND_TRAIN])
        # On its deck's profile, but set in the road there: no bed, and the
        # rails a street tram's height over it.
        drawn_as = PROFILES[KIND_TRAM] if line.flush else profile
        normals = offset_normals(points)
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])

        # One height across the track's width, because a track bed is level
        # across it. Sampling each edge separately would twist the rails. A
        # street is not level, and the tram's rails lie in it.
        rail_ground = None
        read = np.full(len(points), np.nan)
        if line.level < 0:
            if tunnel_floor is None:
                continue
            floor = np.asarray(tunnel_floor(points[:, 0], points[:, 1]), dtype=np.float64)
            known = np.isfinite(floor)
            if not known.any():
                # Below ground, but in no tunnel the BGT draws: under a station
                # building, say. Left out rather than laid through the street.
                continue
            ground = np.interp(along, along[known], floor[known])
            _count(rails, "tracks_on_a_tunnel_floor")
        elif line.kind == KIND_TRAM:
            if street is None:
                continue
            points, normals, *rail_ground = _rails_in_the_street(simplify(line.points), street, profile.gauge)
            ground, read = np.mean(rail_ground, axis=0), np.full(len(points), np.nan)
            _count(rails, "tracks_in_the_street")
        elif profiles is None or not profiles.has(index):
            if street is None:
                continue
            ground = np.asarray(street(points[:, 0], points[:, 1]), dtype=np.float64)
            _count(rails, "tracks_on_the_ground")
        else:
            ground = profiles.ground_on(index, points)
            read = profiles.read_on(index, points)
            _count(rails, "tracks_on_a_profile")

        if drawn_as.ballast_half_width > 0.0:
            tris, uv = _ribbon(
                points,
                ground + profile.ballast_lift,
                normals,
                0.0,
                profile.ballast_half_width,
            )
            if len(tris):
                ballast_tris.append(tris)
                ballast_uv.append(uv)
                ballast_kind.append(np.full(len(tris), line.kind, dtype=np.int32))

        height = drawn_as.ballast_lift + drawn_as.rail_height
        rails.drawn.append((index, points, ground + height))
        rails.read.append(read)
        for side, under in zip((-0.5, 0.5), rail_ground or (ground, ground)):
            tris, uv = _ribbon(
                points,
                under + height,
                normals,
                side * profile.gauge,
                profile.rail_half_width,
            )
            if len(tris):
                rail_tris.append(tris)
                rail_uv.append(uv)
                rail_kind.append(np.full(len(tris), line.kind, dtype=np.int32))

    def stack(chunks, width):
        if not chunks:
            return np.zeros((0, 3, 3)) if width == 3 else np.zeros((0, 2))
        return np.concatenate(chunks)

    rails.ballast_tris = stack(ballast_tris, 3)
    rails.ballast_uv = stack(ballast_uv, 2)
    rails.ballast_kind = (
        np.concatenate(ballast_kind) if ballast_kind else np.zeros(0, dtype=np.int32)
    )
    rails.rail_tris = stack(rail_tris, 3)
    rails.rail_uv = stack(rail_uv, 2)
    rails.rail_kind = (
        np.concatenate(rail_kind) if rail_kind else np.zeros(0, dtype=np.int32)
    )


def build_rails(bgt) -> RailSet:
    """The plan's tracks (`plan.Plan`): one centreline each, not yet drawn
    (`draw_rails`).

    Between the two the tracks' beds are planned (`track_profile`), before
    the ground is built: the ground in the railway's own areas is laid to
    them, and a tunnel under the tracks keeps a deck under them.
    """
    from .plan import ident_of

    result = RailSet()

    features = bgt.features("spoor")
    in_street = bgt.idents("street_track")
    in_raised_street = bgt.idents("raised_street_track")

    skipped_kind = 0
    tunnels = 0
    street = 0
    for feature in features:
        properties = feature.get("properties") or {}
        function = str(properties.get("functie") or "").strip().lower()
        kind = RAIL_FUNCTIONS.get(function)
        if kind is None:
            # Harbour crane rails and the like come through as "niet-bgt".
            skipped_kind += 1
            continue

        try:
            level = int(properties.get("relatieve_hoogteligging") or 0)
        except (TypeError, ValueError):
            level = 0
        if level < 0:
            tunnels += 1
        if ident_of(feature) in in_street:
            # In a road it is a street tram, whatever runs on it: set in
            # the road and following it (`plan` rule "street_track").
            kind, street = KIND_TRAM, street + 1
        flush = ident_of(feature) in in_raised_street
        if flush and kind == KIND_TRAM:
            # A tram is drawn on the ground under it, which under a viaduct
            # is the street below: planned with the deck as light rail.
            kind = KIND_METRO

        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "LineString":
            continue
        points = np.asarray(geometry.get("coordinates") or [], dtype=np.float64)
        if points.ndim != 2 or len(points) < 2:
            continue

        ident = str(properties.get("lokaal_id") or "")
        for piece in clip_line_to_bbox(points, bgt.bbox):
            result.lines.append(RailLine(piece, kind, level, ident, flush=flush))

    result.counts["tracks_skipped_not_rail"] = skipped_kind
    result.counts["tracks_in_tunnel"] = tunnels
    result.counts["tracks_in_the_street"] = street
    elevated = sum(1 for line in result.lines if line.level > 0)
    result.counts["tracks_elevated"] = elevated
    result.counts["tracks_in_a_road_on_a_viaduct"] = sum(1 for line in result.lines if line.flush)

    if not result.lines:
        LOG.info("no railway in this area")
    return result


def draw_rails(
    result: RailSet,
    *,
    rails_cfg: dict,
    terrain,
    profiles=None,
    tunnel_floor=None,
) -> RailSet:
    """Draw the tracks `build_rails` fetched: on their `profiles`, on the
    tunnels' floors (`tunnel_floor`), a street tram on `terrain` as built (`build_track_geometry`)."""
    if not result.lines:
        return result
    build_track_geometry(
        result,
        profiles,
        street=terrain.surface,
        step_m=float(rails_cfg.get("step_m", DEFAULT_STEP_M)),
        tunnel_floor=tunnel_floor,
    )

    LOG.info(
        "railways: %d tracks, %.2f km (%s), %d ballast and %d rail triangles",
        len(result.lines),
        result.length_m() / 1000.0,
        ", ".join(
            f"{KIND_NAMES[k]} {result.length_m(k) / 1000.0:.2f} km"
            for k in KIND_NAMES
            if result.length_m(k) > 0
        ),
        len(result.ballast_tris),
        len(result.rail_tris),
    )
    return result


def save_rails(rails: RailSet, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ballast_tris=rails.ballast_tris,
        ballast_kind=rails.ballast_kind,
        ballast_uv=rails.ballast_uv,
        rail_tris=rails.rail_tris,
        rail_kind=rails.rail_kind,
        rail_uv=rails.rail_uv,
    )
    LOG.info("wrote %s (%d tracks)", path, len(rails.lines))
    return path


__all__ = [
    "DEFAULT_STEP_M",
    "KIND_METRO",
    "KIND_NAMES",
    "KIND_TRAIN",
    "KIND_TRAM",
    "PROFILES",
    "RAIL_FUNCTIONS",
    "RailLine",
    "RailSet",
    "TrackProfile",
    "build_rails",
    "build_track_geometry",
    "clip_line_to_bbox",
    "densify",
    "draw_rails",
    "offset_normals",
    "save_rails",
]
