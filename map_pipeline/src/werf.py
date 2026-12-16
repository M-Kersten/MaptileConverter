"""Werven: the wharves of Utrecht's canals and the cellar walls behind them.

Along the Oudegracht the street runs four metres above the water, the houses
on one side and an iron railing on the other, and below the railing a second
street: the wharf, a few metres wide at the waterline, with the cellars under
the street opening onto it, a door and a window each. The survey has all of
it, a sharp step of 4.0 m from the street (5.1 m NAP round the Ganzenmarkt)
down to the wharf (1.2 m). The layered ground read it off a 4 m grid and made
a bank of it: a slope from the street down to the water, with the wharf gone.

The BGT draws the wall that holds the street up: ``kunstwerkdeel``, plus-type
``keermuur``, a strip 0.29 m wide (the median of 49 round the Ganzenmarkt) in
pieces of about six metres, one per cellar. That strip is

* a region of its own in the ground (`layered`), widened to `WALL_PAD_M` either
  side so the mesher keeps it, whose edge on the street side is at the
  street's height and on the wharf side at the wharf's: the drop is the strip;
* a wall standing on it (`build_werf_walls`), from just under the wharf to the
  street, in old brick (`M_werfmuur`, UVs in metres), with a cellar door and a
  window to every six metres of the side the wharf sees, as geometry. Its top
  is flush with the street and covers the steep strip; its face is the wall
  the wharf sees.

Strips at ``relatieve_hoogteligging`` -1 are the walls of the passages under
the bridges and the cellar walls carried on into them: walls too, inside the
bridge's abutment or along its passage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)

# How far each side of the BGT strip the wall and its ground region reach:
# a 0.29 m strip is too thin for the mesher, which folds anything under half
# a metre into its neighbour.
WALL_PAD_M = 0.16
# A wall whose street is less than this above its wharf is no werf wall.
MIN_DROP_M = 0.6
# How far beyond the wall the ground is read on either side.
READ_M = (0.35, 0.8)
# The wall's foot this far under the wharf, its top this far over the street.
FOOT_SINK_M = 0.25
TOP_LIFT_M = 0.02
VERTEX_EVERY_M = 1.0
# The foot is the lowest of the wharf this near by, and a notch in the top no
# wider than twice `NOTCH_M` is closed (`_even`).
FOOT_REACH_M = 3.0
NOTCH_M = 1.6

# One cellar front to every `CELLAR_M` of the wall the wharf sees: an arched
# plank door and an arched window, each a panel standing `PROUD_M` off the
# brick. Each is (from the cellar's start along the wall, width, sill over
# the wharf, height to the crown of its arch), in metres. Under a lower
# street it is lower, to keep `HEADROOM_M` of brick over its crown, down to
# `LOWEST_SHARE` of its height; under a lower one still there is none.
CELLAR_M = 6.0
DOOR = (1.2, 1.4, 0.0, 2.4)
WINDOW = (3.9, 0.95, 1.0, 1.2)
PROUD_M = 0.03
HEADROOM_M = 0.25
LOWEST_SHARE = 0.75
ARCH_STEPS = 8
# A side of the wall faces the wharf where the ground beyond it lies this far
# under the wall's top.
WHARF_BELOW_M = 1.0
# The wall, the doors and the windows: their rows in the material table, by
# the kind each triangle has.
WALL, DOOR_KIND, WINDOW_KIND = 0, 1, 2
WERF_MATERIALS = ("M_werfmuur", "Deur", "Kelderraam")


def retaining_walls(features, bbox) -> list:
    """The BGT's retaining walls on the ground, as shapely polygons in RD."""
    import shapely
    from shapely.geometry import shape

    box = shapely.box(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)
    out = []
    for feature in features:
        props = feature.get("properties") or {}
        kind = str(props.get("plus_type") or props.get("type") or "").lower()
        if "keermuur" not in kind:
            continue
        try:
            level = int(props.get("relatieve_hoogteligging") or 0)
        except (TypeError, ValueError):
            level = 0
        # Under the ground (-1) is under a bridge: the walls of the wharf's
        # passage through it, and the cellar wall carried on into it. Left
        # out, the street sloped down to the wharf beside every bridge.
        if level > 0:
            continue
        try:
            geometry = shapely.make_valid(shapely.force_2d(shape(feature.get("geometry")))).intersection(box)
        except Exception:  # noqa: BLE001 - one broken outline
            continue
        for part in getattr(geometry, "geoms", [geometry]):
            if part.geom_type == "Polygon" and part.area > 0.05:
                out.append(part)
    return out


def wall_band(polygon):
    """The strip as the wall and the ground take it: padded, simplified."""
    band = polygon.buffer(WALL_PAD_M, join_style="mitre", mitre_limit=2.0).simplify(0.05)
    if band.geom_type == "MultiPolygon":
        band = max(band.geoms, key=lambda g: g.area)
    return band


@dataclass
class WerfSet:
    """Cellar walls: triangles in RD and NAP, their UVs in metres (along the
    wall and up from the wharf, or across the coping), and what each is
    (`WALL`, `DOOR_KIND`, `WINDOW_KIND`, by `WERF_MATERIALS`)."""

    tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))
    uvs: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 2)))
    kinds: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    counts: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(len(self.tris))

    def stats(self) -> dict:
        return {"triangles": len(self), **self.counts}


def _levels(points: np.ndarray, band, ground_at) -> tuple[np.ndarray, np.ndarray]:
    """The street over and the wharf under each point of a wall's outline.

    Read just beyond the band all round each point, leaving out what falls
    inside it: the highest is the street, the lowest the wharf.
    """
    import shapely

    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    offsets = np.concatenate([
        np.column_stack([np.cos(angles), np.sin(angles)]) * r for r in READ_M
    ])
    tops, feet = [], []
    for p in points:
        around = p + offsets
        outside = ~shapely.contains_xy(band, around[:, 0], around[:, 1])
        if not outside.any():
            tops.append(np.nan)
            feet.append(np.nan)
            continue
        z = np.asarray(ground_at(around[outside, 0], around[outside, 1]), dtype=np.float64)
        z = z[np.isfinite(z)]
        tops.append(float(z.max()) if len(z) else np.nan)
        feet.append(float(z.min()) if len(z) else np.nan)
    return np.asarray(tops), np.asarray(feet)


def _even(points: np.ndarray, tops: np.ndarray, feet: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The tops without their notches and the feet without their teeth.

    Each point reads for itself, and round a corner one reads the street on
    both sides and the next the canal: beside a bridge in the old town of
    Utrecht the foot went from the water to the street and back every metre,
    and the wall hung there in spikes. A foot too deep is in the ground and
    seen by nobody, so it is the lowest near by.
    """
    apart = np.hypot(*(points[:, None, :] - points[None, :, :]).transpose(2, 0, 1))
    steps = np.hypot(*(np.roll(points, -1, axis=0) - points).T)
    at = np.concatenate([[0.0], np.cumsum(steps)[:-1]])
    round_it = np.abs(at[:, None] - at[None, :])
    beside = np.minimum(round_it, steps.sum() - round_it) <= NOTCH_M
    highest = np.where(beside, tops[None, :], -np.inf).max(axis=1)
    return (np.where(beside, highest[None, :], np.inf).min(axis=1),
            np.where(apart <= FOOT_REACH_M, feet[None, :], np.inf).min(axis=1))


def _densify(ring: np.ndarray, every: float) -> np.ndarray:
    out = []
    for a, b in zip(ring[:-1], ring[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / every)))
        for t in np.arange(n) / n:
            out.append(a + (b - a) * t)
    return np.asarray(out)


def _arched(x0: float, width: float, sill: float, height: float) -> np.ndarray:
    """An arched opening's outline in the wall's plane, (along, up),
    anticlockwise seen from in front: a rectangle under a half circle."""
    r = 0.5 * width
    spring = sill + height - r
    angles = np.linspace(0.0, np.pi, ARCH_STEPS + 1)
    arch = np.column_stack([x0 + r + r * np.cos(angles), spring + r * np.sin(angles)])
    return np.vstack([[x0, sill], [x0 + width, sill], arch])


def _cellar_fronts(a, b, top: float, wharf_at, *, out: list) -> int:
    """The doors and windows along one side of a wall the wharf sees, from
    `a` to `b` (RD, the wall's outline anticlockwise, so the side looks to the
    right of a to b), as ``(triangles, uvs, kind)`` added to `out`. `wharf_at`
    is the wharf's height at a point in front of the side. Returns how many
    cellars got a front."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    length = float(np.hypot(*(b - a)))
    along = (b - a) / max(length, 1e-9)
    facing = np.array([along[1], -along[0]])
    fronts = 0
    for start in np.arange(0.0, length - DOOR[0] - DOOR[1] + 1e-9, CELLAR_M):
        made = False
        for kind, (x0, width, sill, height) in ((DOOR_KIND, DOOR), (WINDOW_KIND, WINDOW)):
            x0 = start + x0
            if x0 + width > length - 0.2:
                continue
            middle = a + along * (x0 + 0.5 * width)
            base = float(wharf_at(middle + facing * READ_M[1]))
            if not np.isfinite(base):
                continue
            height = min(height, top - HEADROOM_M - base - sill)
            if height < LOWEST_SHARE * (DOOR if kind == DOOR_KIND else WINDOW)[3]:
                continue
            outline = _arched(x0, width, base + sill, height)
            fan = np.array([[0, i, i + 1] for i in range(1, len(outline) - 1)])
            points = (a[None, :] + outline[:, :1] * along[None, :] + facing * PROUD_M)
            corners = np.column_stack([points, outline[:, 1]])
            for tri in fan:
                out.append((corners[tri], outline[tri], kind))
            made = True
        fronts += int(made)
    return fronts


def build_werf_walls(walls, ground_at, *, min_drop_m: float = MIN_DROP_M) -> WerfSet:
    """A brick wall on every retaining strip, from its wharf to its street,
    with a cellar front to every `CELLAR_M` of the side the wharf sees.

    `ground_at(x, y)` is the ground as drawn: the walls meet it at its own
    heights, so the street runs onto their tops and the wharf to their feet.
    """
    import mapbox_earcut

    result = WerfSet()
    tris: list[np.ndarray] = []
    uvs: list[np.ndarray] = []
    kinds: list[int] = []
    openings: list = []
    built, low, metres, fronts = 0, 0, 0.0, 0
    for polygon in walls:
        band = wall_band(polygon)
        if band.is_empty or band.geom_type != "Polygon":
            continue
        ring = np.asarray(band.exterior.coords)[:, :2]
        if len(ring) < 4:
            continue
        # Counter-clockwise, so every side faces out.
        if np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]) < 0:
            ring = ring[::-1]
        points = _densify(ring, VERTEX_EVERY_M)
        tops, feet = _levels(points, band, ground_at)
        ok = np.isfinite(tops) & np.isfinite(feet)
        if ok.sum() < 3:
            continue
        # A point whose reading failed takes its neighbours'.
        index = np.arange(len(points))
        tops = np.interp(index, index[ok], tops[ok])
        feet = np.interp(index, index[ok], feet[ok])
        if float(np.median(tops - feet)) < min_drop_m:
            low += 1
            continue
        tops, feet = _even(points, tops, feet)
        # One street and one wharf along each wall: the top flat across it, so
        # its coping is level where the street is.
        top = tops + TOP_LIFT_M
        foot = feet - FOOT_SINK_M
        base = float(np.median(feet))
        n = len(points)
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
        closing = float(np.hypot(*(points[0] - points[-1])))
        for i in range(n):
            j = (i + 1) % n
            u0 = along[i]
            u1 = along[i] + (np.hypot(*(points[j] - points[i])) if j else closing)
            a_lo = [*points[i], foot[i]]
            b_lo = [*points[j], foot[j]]
            b_hi = [*points[j], top[j]]
            a_hi = [*points[i], top[i]]
            # Metres up from the wharf, one level along the wall, so the
            # courses run level wherever the wharf slopes.
            tris.append(np.array([a_lo, b_lo, b_hi]))
            uvs.append(np.array([[u0, foot[i] - base], [u1, foot[j] - base], [u1, top[j] - base]]))
            tris.append(np.array([a_lo, b_hi, a_hi]))
            uvs.append(np.array([[u0, foot[i] - base], [u1, top[j] - base], [u0, top[i] - base]]))
            kinds.extend((WALL, WALL))
        # The top, the coping, flush with the street.
        try:
            caps = np.asarray(
                mapbox_earcut.triangulate_float64(points, np.array([n], dtype=np.uint32)), dtype=np.int64
            ).reshape(-1, 3)
        except Exception:  # noqa: BLE001 - a wall without a lid is still a wall
            caps = np.zeros((0, 3), dtype=np.int64)
        for a, b, c in caps:
            tri = np.array([[*points[k], top[k]] for k in (a, b, c)])
            # Up, whatever earcut wound.
            if np.cross(tri[1] - tri[0], tri[2] - tri[0])[2] < 0:
                tri = tri[[0, 2, 1]]
            tris.append(tri)
            # The coping, in metres across it.
            uvs.append(tri[:, :2] - points[0])
            kinds.append(WALL)
        # The cellars open onto the wharf: along each side of the outline
        # whose ground beyond lies well under the wall's top.
        corners = np.asarray(band.exterior.coords)[:, :2]
        if np.sum(corners[:-1, 0] * corners[1:, 1] - corners[1:, 0] * corners[:-1, 1]) < 0:
            corners = corners[::-1]
        street = float(np.median(top))

        def wharf_at(point):
            return float(np.asarray(ground_at(np.array([point[0]]), np.array([point[1]])), dtype=np.float64)[0])

        for a, b in zip(corners[:-1], corners[1:]):
            side = b - a
            middle = 0.5 * (a + b) + np.array([side[1], -side[0]]) / max(np.hypot(*side), 1e-9) * READ_M[1]
            if wharf_at(middle) <= street - WHARF_BELOW_M:
                fronts += _cellar_fronts(a, b, street - TOP_LIFT_M, wharf_at, out=openings)
        built += 1
        metres += 0.5 * float(band.length)
    for tri, uv, kind in openings:
        tris.append(tri)
        uvs.append(uv)
        kinds.append(kind)
    if tris:
        result.tris = np.asarray(tris, dtype=np.float64)
        result.uvs = np.asarray(uvs, dtype=np.float64)
        result.kinds = np.asarray(kinds, dtype=np.int8)
    result.counts = {
        "walls": built, "walls_too_low": low, "wall_length_m": round(metres, 1),
        "cellar_fronts": fronts,
    }
    if built:
        LOG.info(
            "werven: %d cellar walls, %.0f m along the wharves, %d cellar fronts; "
            "%d retaining walls too low for one",
            built, metres, fronts, low,
        )
    return result


def save_werf(werf: WerfSet, path: Path) -> Path:
    np.savez_compressed(
        path, tris=werf.tris, uvs=werf.uvs, kinds=werf.kinds,
        material_names=np.array(WERF_MATERIALS, dtype=str),
    )
    return path


__all__ = [
    "CELLAR_M",
    "MIN_DROP_M",
    "WALL_PAD_M",
    "WERF_MATERIALS",
    "WerfSet",
    "build_werf_walls",
    "retaining_walls",
    "save_werf",
    "wall_band",
]
