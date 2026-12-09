"""The placement manifest: what repeats in an area, by key (contract 4.5), and
the spots the area is reviewed from (contract 4.6).

`output/<area>/placements.json` lists every tree, piece of street furniture
and landmark as a key that names what to put there (`tree.deciduous.l`,
`furniture.lamppost`, `landmark.<BAG id>`), an id that stays the same between
runs of the area, a position, a heading and a size. Unity swaps the stand-in
for a prefab named after the key. The keys are listed here and in
`docs/ASSETS.md`; `tests/test_placements.py` checks that the two agree. The
Blender stage builds the furniture stand-ins from this file, so the model
holds exactly what it lists.

Every field of an item is a string or a number, so Unity's `JsonUtility`
reads the file without a library.

Coordinates are Unity's: x east, y up, z north, in metres from the model
origin. The origin is the one the whole model uses: `origin_rd`, the middle of
the area's bbox (`GeoContext.origin`), and `ground_z_offset_nap`, the NAP
height of the terrain there. Both are written into the manifest as
`metadata.json` has them. So

    x = rd_x - origin_rd[0]    y = nap - ground_z_offset_nap    z = rd_y - origin_rd[1]

A stand-in in `model.blend` stands at the Blender location (x, z, y):
Blender is Z up, and `blender/scene/placed.py` puts a tree at
(rd_x - origin_x, rd_y - origin_y, nap - offset).

`yaw` is the way an item's front (a prefab's +Z) faces, in degrees clockwise
from north seen from above. A tree faces the way its stand-in is turned
(`tree_yaw`), so a prefab stands as the stand-in did and two trees of one
prefab are not turned alike. Street furniture faces the nearest road
(`road_bearings`): a lamppost's arm reaches over it, a bench and a cabinet
face it, a bus shelter is open to it and stands along it. A landmark is built
in place and faces north.

The FBX (`FBX_SETTINGS` in `blender/scene/export.py`) declares itself Y up,
front +Z, coord +X, which is the axis system Unity reads without converting.
It keeps the vertices in Blender's frame and puts a -90 degree X rotation on
every root object, so in the FBX's right-handed world a stand-in is at
(x, y, -z). Unity changes handedness on import by negating X (its FBX
exporter negates it back), which puts the stand-in at (-x, y, -z): the model
arrives turned 180 degrees about Y against this manifest. "Bake Axis
Conversion" moves a root rotation into the vertices and leaves positions where
they are, so it does not change that. The importer turns the model back.
"""

from __future__ import annotations

import json
import logging
import math
import re
import zlib
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

LOG = logging.getLogger(__name__)

FILE_NAME = "placements.json"
VERSION = 1

# ---------------------------------------------------------------------------
# The key list (docs/ASSETS.md, sections 4 to 6)
# ---------------------------------------------------------------------------

TREE_FORMS = ("deciduous", "conifer")
# Each size holds the heights from the bound of the size before it up to, not
# including, its own bound, in metres of measured height.
TREE_SIZES = (("s", 8.0), ("m", 14.0), ("l", 22.0), ("xl", math.inf))
# The kinds of `furniture.WANTED`.
FURNITURE_KINDS = (
    "lamppost", "bollard", "bench", "waste_point", "cabinet", "playground",
    "catenary_mast", "pylon", "bus_shelter", "ad_column", "art_object",
    "monument", "sign", "flagpole", "picnic_table",
)
KEYS = tuple(
    f"tree.{form}.{size}" for form in TREE_FORMS for size, _ in TREE_SIZES
) + tuple(f"furniture.{kind}" for kind in FURNITURE_KINDS)
# A building that stays a plain block and is replaced whole: its BAG pand id.
LANDMARK_KEY = re.compile(r"landmark\.\d{16}")

# The letter in front of an item's id, by the family of its key.
ID_PREFIXES = {"tree": "t", "furniture": "f", "landmark": "l"}
ID_DIGITS = 6

# ---------------------------------------------------------------------------
# The schema (contract 4.5)
# ---------------------------------------------------------------------------

HEADER_FIELDS = {
    "version": int, "origin_rd": list, "ground_z_offset_nap": float, "items": list,
}
ITEM_FIELDS = {
    "key": str, "id": str, "x": float, "y": float, "z": float,
    "yaw": float, "h": float, "w": float, "species": str,
}
ID_PATTERN = re.compile(rf"[a-z]\d{{{ID_DIGITS}}}")


def tree_size(height_m: float) -> str:
    """The size of a tree of this height: `s`, `m`, `l` or `xl`."""
    return next(size for size, bound in TREE_SIZES if height_m < bound)


def tree_key(height_m: float, form: str = "deciduous") -> str:
    return f"tree.{form}.{tree_size(height_m)}"


def known_key(key: str) -> bool:
    return key in KEYS or LANDMARK_KEY.fullmatch(key) is not None


def position_source(x: float, y: float) -> str:
    """What identifies an item that has no id of its own: its RD position to
    the decimetre."""
    return f"{round(x * 10)}:{round(y * 10)}"


def stable_ids(prefix: str, sources: Sequence[str]) -> list[str]:
    """One id per item, from what identifies it in the data.

    `sources` is a string per item: a source id where the data has one, else
    something as lasting, such as the position. The number is a hash of it,
    so an item keeps its id when others come or go. Two items that hash to the
    same number take the next free one, in the order of their sources, so the
    ids do not depend on the order the items came in. Items with equal
    sources keep the order they came in.
    """
    space = 10 ** ID_DIGITS
    if len(sources) > space // 2:
        raise ValueError(f"{len(sources)} items is too many for {ID_DIGITS}-digit ids")
    taken: set[int] = set()
    ids = [""] * len(sources)
    for index in sorted(range(len(sources)), key=sources.__getitem__):
        number = zlib.crc32(sources[index].encode()) % space
        while number in taken:
            number = (number + 1) % space
        taken.add(number)
        ids[index] = f"{prefix}{number:0{ID_DIGITS}d}"
    return ids


def unity_position(geo, ground_z_offset_nap: float, rd_x, rd_y, nap):
    """A point in RD and NAP as Unity's (x, y, z): east, up, north."""
    east, north = geo.rd_to_local(rd_x, rd_y)
    return east, nap - ground_z_offset_nap, north


def item(key: str, id_: str, position, *, yaw=0.0, h=0.0, w=0.0, species="") -> dict:
    """One entry of `items`: flat, with every number a float."""
    x, y, z = position
    return {
        "key": key, "id": id_,
        "x": round(float(x), 3), "y": round(float(y), 3), "z": round(float(z), 3),
        "yaw": round(float(yaw), 2) % 360.0,
        "h": round(float(h), 2), "w": round(float(w), 2),
        "species": species,
    }


# ---------------------------------------------------------------------------
# Trees, street furniture and landmarks
# ---------------------------------------------------------------------------


def tree_yaw(x: float, y: float) -> float:
    """The turn of a tree's stand-in, as a yaw.

    `_tree_dice` in `blender/scene/placed.py` turns the stand-in anticlockwise
    by its first roll of a full turn, from the RD position; a yaw is clockwise.
    Same numbers, same operations: `tests/test_placements.py` holds the two
    equal.
    """
    seed = np.float64(x) * 73856093.0 + np.float64(y) * 19349663.0
    value = np.sin(seed * 0.0001 + 0.0) * 43758.5453
    return float(-360.0 * (value - np.floor(value))) % 360.0


def tree_items(trees: Iterable, geo, ground_z_offset_nap: float) -> list[dict]:
    """One item per tree, ordered by position.

    The id comes from the RD position to the decimetre: neither the BGT
    register nor the canopy model gives a tree an id that lasts.
    """
    ordered = sorted(
        trees,
        key=lambda t: (t.x, t.y, t.ground_z_nap, t.height_m, t.crown_radius_m),
    )
    ids = stable_ids(ID_PREFIXES["tree"], [position_source(t.x, t.y) for t in ordered])
    return [
        item(
            tree_key(t.height_m, t.form),
            id_,
            unity_position(geo, ground_z_offset_nap, t.x, t.y, t.ground_z_nap),
            yaw=tree_yaw(t.x, t.y),
            h=t.height_m,
            w=2.0 * t.crown_radius_m,
        )
        for t, id_ in zip(ordered, ids)
    ]


# Street furniture faces a road within this distance; without one, a
# footpath within it.
FACING_REACH_M = 10.0


def road_bearings(xy: np.ndarray, roads) -> np.ndarray:
    """The way each RD point faces the nearest road, in degrees clockwise from
    north; 0 where the area has no road.

    A road is any surface traffic uses: a carriageway, a cycle path, a bus
    lane, a parking bay, which lies along the road it opens onto. Beside a
    road a point faces the road's nearest edge; on one, it faces away from
    that edge, into the road. Where no road is within 10 m, a footpath within
    10 m counts as the road: the lampposts along a path through a park.
    """
    import shapely

    from .surfaces import (
        CLASS_CYCLE, CLASS_FOOTPATH, CLASS_PARKING, CLASS_ROAD, CLASS_ROAD_BRICK, CLASS_TRANSIT,
    )

    traffic = {CLASS_ROAD, CLASS_ROAD_BRICK, CLASS_CYCLE, CLASS_TRANSIT, CLASS_PARKING}
    points = shapely.points(np.asarray(xy, dtype=np.float64).reshape(-1, 2))
    bearings, gaps = np.zeros(len(points)), np.full(len(points), np.inf)
    for classes in (traffic, {CLASS_FOOTPATH}):
        areas = np.asarray(
            [shapely.Polygon(p.rings[0], p.rings[1:]) for p in roads if p.surface_class in classes],
            dtype=object,
        )
        open_ = np.flatnonzero(gaps > FACING_REACH_M)
        if not len(areas) or not len(open_):
            continue
        found, nearest = shapely.STRtree(areas).query_nearest(points[open_], all_matches=False)
        index, area = open_[found], areas[nearest]
        gap = shapely.distance(points[index], area)
        ends = shapely.get_coordinates(shapely.shortest_line(points[index], shapely.boundary(area)))
        east, north = (ends[1::2] - ends[0::2]).T
        bearing = np.degrees(np.arctan2(east, north)) + np.where(gap > 0, 0.0, 180.0)
        take = np.isinf(gaps[index]) | (gap <= FACING_REACH_M)
        bearings[index[take]] = bearing[take] % 360.0
        gaps[index[take]] = gap[take]
    return bearings


def furniture_items(furniture, geo, ground_z_offset_nap: float, roads) -> list[dict]:
    """One item per piece of street furniture, ordered by position, facing the
    nearest road. The id comes from the BGT's own id of the piece."""
    from .furniture import HEIGHTS_M

    yaws = road_bearings(furniture.xy, roads)
    order = sorted(
        range(len(furniture)),
        key=lambda i: (furniture.xy[i, 0], furniture.xy[i, 1], furniture.kind[i]),
    )
    ids = stable_ids(ID_PREFIXES["furniture"], [
        furniture.source_id[i] or position_source(*furniture.xy[i]) for i in order
    ])
    return [
        item(
            f"furniture.{furniture.kind[i]}",
            id_,
            unity_position(
                geo, ground_z_offset_nap, furniture.xy[i, 0], furniture.xy[i, 1],
                furniture.ground_z_nap[i],
            ),
            yaw=yaws[i],
            h=HEIGHTS_M[furniture.kind[i]],
        )
        for i, id_ in zip(order, ids)
    ]


def landmark_items(buildings, landmarks: Sequence[str], geo, ground_z_offset_nap: float) -> list[dict]:
    """One item per listed building in the area (docs/ASSETS.md, section 6):
    on the ground the building stands on, in the middle of its outline's
    bounding box, facing north, with the building's height."""
    parts: dict[str, list] = {}
    for building in buildings.buildings:
        bag_id = building.identifier.rsplit(".", 1)[-1]
        if bag_id in landmarks:
            parts.setdefault(bag_id, []).append(building)
    missing = sorted(set(landmarks) - set(parts))
    if missing:
        LOG.info("landmarks not in this area: %s", ", ".join(missing))
    found = sorted(parts)
    ids = stable_ids(ID_PREFIXES["landmark"], found)
    out = []
    for bag_id, id_ in zip(found, ids):
        corners = np.concatenate([
            np.concatenate([b.roof_tris.reshape(-1, 3), b.all_wall_tris.reshape(-1, 3)])
            for b in parts[bag_id]
        ])
        (x0, y0), (x1, y1) = corners[:, :2].min(axis=0), corners[:, :2].max(axis=0)
        ground = min(b.ground_z_nap for b in parts[bag_id])
        out.append(item(
            f"landmark.{bag_id}", id_,
            unity_position(geo, ground_z_offset_nap, (x0 + x1) / 2, (y0 + y1) / 2, ground),
            h=max(b.roof_max_nap for b in parts[bag_id]) - ground,
        ))
    return out


# ---------------------------------------------------------------------------
# Review spots (contract 4.6)
# ---------------------------------------------------------------------------

SPOTS = 6
EYE_M = 1.7
SPOT_DIRECTIONS = 24
# Candidates stand on a lattice of this step, this far inside the area so the
# view is of the model rather than past its edge.
SPOT_STEP_M = 4.0
SPOT_MARGIN_M = 25.0
# A view is followed this far along the road; a building this close beside
# the road is a street wall.
SPOT_VIEW_M = 120.0
SPOT_WALL_M = 25.0


def review_spots(geo, terrain, roads, buildings) -> list[dict]:
    """Six eye-level spots on streets, spread over the area, each looking
    along its street, as `{x, y, z, yaw}` in Unity's frame with y the camera's
    own height, 1.7 m above the road. Fewer where the area has fewer streets.

    Pure geometry, on a raster of one metre over the area: the carriageways at
    ground level, without the building footprints. From each candidate the
    run along the road is measured in 24 directions. The road runs the way of
    the longest run through the candidate, and the camera looks down the
    longer of its two ends. A spot scores for a building within 25 m on either
    side, for a long view and for standing in the middle of the road. The
    best spots are taken in turn, each at least a set distance from the ones
    before, and the distance shrinks until there are six: from the streets
    with buildings on both sides first, then from any street.
    """
    from .bgt import rasterize_rings
    from .surfaces import CLASS_ROAD, CLASS_ROAD_BRICK
    from .trees import _rasterize_buildings

    streets = [
        [np.vstack([ring, ring[:1]]) for ring in part.rings]
        for part in roads
        if part.surface_class in (CLASS_ROAD, CLASS_ROAD_BRICK) and part.level == 0
    ]
    if not streets:
        return []
    bbox = geo.bbox
    rows, cols = max(1, round(bbox.height)), max(1, round(bbox.width))
    bounds = (bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)
    built = _rasterize_buildings(buildings, bounds, (rows, cols))
    road = rasterize_rings(streets, bounds, (rows, cols)) & ~built

    step, margin = round(SPOT_STEP_M), round(SPOT_MARGIN_M)
    r0, c0 = (a.ravel() for a in np.meshgrid(
        np.arange(margin, rows - margin, step), np.arange(margin, cols - margin, step),
        indexing="ij",
    ))
    on_road = road[r0, c0]
    r0, c0 = r0[on_road], c0[on_road]
    if not len(r0):
        return []

    def along(mask, angle, cells):
        """Whether `mask` holds at each metre from each candidate, out to `cells`."""
        steps = np.arange(1, cells + 1)
        rr = np.rint(r0[:, None] - np.sin(angle)[:, None] * steps).astype(np.int64)
        cc = np.rint(c0[:, None] + np.cos(angle)[:, None] * steps).astype(np.int64)
        inside = (rr >= 0) & (rr < rows) & (cc >= 0) & (cc < cols)
        return inside & mask[rr.clip(0, rows - 1), cc.clip(0, cols - 1)]

    def run(held):
        return np.where(held.all(axis=1), held.shape[1], held.argmin(axis=1))

    n, half, quarter = len(r0), SPOT_DIRECTIONS // 2, SPOT_DIRECTIONS // 4
    angles = 2 * np.pi * np.arange(SPOT_DIRECTIONS) / SPOT_DIRECTIONS  # from east, anticlockwise
    runs = np.stack(
        [run(along(road, np.full(n, a), round(SPOT_VIEW_M))) for a in angles], axis=1
    )
    axis = (runs[:, :half] + runs[:, half:]).argmax(axis=1)
    every = np.arange(n)
    ahead = np.where(runs[every, axis] >= runs[every, axis + half], axis, axis + half)
    view = runs[every, ahead]
    left, right = runs[every, (ahead + quarter) % SPOT_DIRECTIONS], runs[every, ahead - quarter]
    walls = sum(
        along(built, angles[side], round(SPOT_WALL_M)).any(axis=1).astype(int)
        for side in ((ahead + quarter) % SPOT_DIRECTIONS, ahead - quarter)
    )
    score = 40.0 * walls + 0.3 * np.minimum(view, 100) - 2.0 * np.abs(left - right)
    usable = (view >= 30) & (left + right >= 5)
    order = np.flatnonzero(usable)[np.argsort(-score[usable], kind="stable")]

    xs = bbox.xmin + (c0 + 0.5) * bbox.width / cols
    ys = bbox.ymax - (r0 + 0.5) * bbox.height / rows
    # Streets with buildings on both sides first, down to spots 0.2 of the
    # area apart; then any street, down to 10 m apart.
    side = min(bbox.width, bbox.height)
    chosen: list[int] = []
    for pool, closest in ((order[walls[order] == 2], 0.2 * side), (order, 10.0)):
        spacing = 0.3 * side
        while len(chosen) < SPOTS and spacing >= closest:
            for i in pool:
                if len(chosen) < SPOTS and all(
                    math.hypot(xs[i] - xs[j], ys[i] - ys[j]) >= spacing for j in chosen
                ):
                    chosen.append(int(i))
            spacing *= 0.8
    if not chosen:
        return []

    ground = np.asarray(terrain.surface(xs[chosen], ys[chosen]), dtype=np.float64)
    spots = []
    for i, nap in zip(chosen, ground):
        x, y, z = unity_position(geo, terrain.center_z_nap, xs[i], ys[i], nap + EYE_M)
        yaw = (90.0 - math.degrees(angles[ahead[i]])) % 360.0
        spots.append({"x": round(float(x), 3), "y": round(float(y), 3),
                      "z": round(float(z), 3), "yaw": round(yaw, 2)})
    LOG.info("%d review spots, %d with buildings on both sides",
             len(spots), int((walls[chosen] == 2).sum()))
    return spots


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


def manifest(geo, ground_z_offset_nap: float, items: list[dict]) -> dict:
    return {
        "version": VERSION,
        "origin_rd": [round(float(geo.origin_x), 3), round(float(geo.origin_y), 3)],
        "ground_z_offset_nap": round(float(ground_z_offset_nap), 4),
        "items": items,
    }


def write_placements(out_dir: Path, geo, ground_z_offset_nap: float, items: list[dict]) -> Path:
    """Write `placements.json` for the area."""
    data = manifest(geo, ground_z_offset_nap, items)
    # One item per line: a diff between two runs reads item by item.
    head = json.dumps({k: v for k, v in data.items() if k != "items"}, allow_nan=False)
    lines = ",\n".join(json.dumps(i, allow_nan=False) for i in data["items"])
    body = f"\n{lines}\n" if lines else ""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / FILE_NAME
    path.write_text(f'{head[:-1]}, "items": [{body}]}}\n', encoding="utf-8")
    LOG.info(
        "wrote %s: %s", path,
        ", ".join(f"{n} {k}" for k, n in sorted(Counter(i["key"] for i in items).items()))
        or "no items",
    )
    return path


def build_placements(
    out_dir: Path,
    geo,
    *,
    terrain,
    trees,
    furniture,
    buildings,
    surfaces,
    landmarks: Sequence[str] = (),
) -> list[dict]:
    """The placements stage: write `placements.json`, and return the review
    spots for `metadata.json` (contract 4.6).

    Runs after the trees and the street furniture, whether or not the area
    has any. `terrain` is the `TerrainResult` (`center_z_nap` is the model's
    vertical origin, `surface` the top of the ground as built), `trees` the
    `TreeSet`, `furniture` the `FurnitureSet`, `buildings` the `BuildingSet`,
    `surfaces` the `SurfaceSet` (its `roads` are the BGT road polygons), and
    `landmarks` the BAG ids of `buildings.landmarks`.
    """
    offset = float(terrain.center_z_nap)
    write_placements(out_dir, geo, offset, (
        tree_items(trees.trees, geo, offset)
        + furniture_items(furniture, geo, offset, surfaces.roads)
        + landmark_items(buildings, landmarks, geo, offset)
    ))
    return review_spots(geo, terrain, surfaces.roads, buildings)


def _is(value, kind) -> bool:
    if kind is float:
        return isinstance(value, float) and math.isfinite(value)
    if kind is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, kind)


def problems(data: dict) -> list[str]:
    """What keeps a read manifest from contract 4.5; empty when nothing does."""
    found = []
    if set(data) != set(HEADER_FIELDS):
        found.append(f"fields {sorted(data)}, not {sorted(HEADER_FIELDS)}")
    found += [
        f"{name} is not {kind.__name__}"
        for name, kind in HEADER_FIELDS.items() if name in data and not _is(data[name], kind)
    ]
    if data.get("version") != VERSION:
        found.append(f"version {data.get('version')!r}, not {VERSION}")
    origin = data.get("origin_rd")
    if not (isinstance(origin, list) and len(origin) == 2 and all(_is(v, float) for v in origin)):
        found.append(f"origin_rd {origin!r} is not two numbers")
    items = data.get("items") if isinstance(data.get("items"), list) else []
    for index, entry in enumerate(items):
        if not isinstance(entry, dict) or set(entry) != set(ITEM_FIELDS):
            found.append(f"item {index} does not have the fields {sorted(ITEM_FIELDS)}")
            continue
        found += [
            f"item {index}: {name} {entry[name]!r} is not {kind.__name__}"
            for name, kind in ITEM_FIELDS.items() if not _is(entry[name], kind)
        ]
        if isinstance(entry["key"], str) and not known_key(entry["key"]):
            found.append(f"item {index}: unknown key {entry['key']!r}")
        if isinstance(entry["id"], str) and not ID_PATTERN.fullmatch(entry["id"]):
            found.append(f"item {index}: id {entry['id']!r} is not a letter and {ID_DIGITS} digits")
        if _is(entry["yaw"], float) and not 0.0 <= entry["yaw"] < 360.0:
            found.append(f"item {index}: yaw {entry['yaw']} is outside 0 to 360")
    counts = Counter(entry.get("id") for entry in items if isinstance(entry, dict))
    found += [f"id {id_!r} is used {n} times" for id_, n in counts.items() if n > 1]
    return found
