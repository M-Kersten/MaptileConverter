"""The placement manifest: what repeats in an area, by key (contract 4.5).

`output/<area>/placements.json` lists every tree, piece of street furniture
and landmark as a key that names what to put there (`tree.deciduous.l`,
`furniture.lamppost`, `landmark.<BAG id>`), an id that stays the same between
runs of the area, a position, a heading and a size. Unity swaps the stand-in
for a prefab named after the key. The keys are listed here and in
`docs/ASSETS.md`; `tests/test_placements.py` checks that the two agree.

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

The FBX (`FBX_SETTINGS` in `blender/scene/export.py`) declares itself Y up,
front +Z, coord +X, which is the axis system Unity reads without converting.
It keeps the vertices in Blender's frame and puts a -90 degree X rotation on
every root object, so in the FBX's right-handed world a stand-in is at
(x, y, -z). Unity changes handedness on import by negating X (its FBX
exporter negates it back), which puts the stand-in at (-x, y, -z): the model
arrives turned 180 degrees about Y against this manifest. "Bake Axis
Conversion" moves a root rotation into the vertices and leaves positions where
they are, so it does not change that. The importer turns the model back.

The standard library only, so the Blender stage can import this module.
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
ID_PREFIXES = {"tree": "t", "furniture": "f"}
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
    """The key of a tree. Every tree is deciduous until the forest type is read."""
    return f"tree.{form}.{tree_size(height_m)}"


def known_key(key: str) -> bool:
    return key in KEYS or LANDMARK_KEY.fullmatch(key) is not None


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


def tree_items(trees: Iterable, geo, ground_z_offset_nap: float) -> list[dict]:
    """One item per tree, ordered by position.

    The id comes from the RD position to the decimetre: neither the BGT
    register nor the canopy model gives a tree an id that lasts.
    """
    ordered = sorted(
        trees,
        key=lambda t: (t.x, t.y, t.ground_z_nap, t.height_m, t.crown_radius_m),
    )
    ids = stable_ids(
        ID_PREFIXES["tree"], [f"{round(t.x * 10)}:{round(t.y * 10)}" for t in ordered]
    )
    return [
        item(
            tree_key(t.height_m),
            id_,
            unity_position(geo, ground_z_offset_nap, t.x, t.y, t.ground_z_nap),
            h=t.height_m,
            w=2.0 * t.crown_radius_m,
        )
        for t, id_ in zip(ordered, ids)
    ]


def manifest(geo, ground_z_offset_nap: float, items: list[dict]) -> dict:
    return {
        "version": VERSION,
        "origin_rd": [round(float(geo.origin_x), 3), round(float(geo.origin_y), 3)],
        "ground_z_offset_nap": round(float(ground_z_offset_nap), 4),
        "items": items,
    }


def write_placements(out_dir: Path, geo, ground_z_offset_nap: float, *, trees=()) -> Path:
    """Write `placements.json` for the area."""
    data = manifest(geo, ground_z_offset_nap, tree_items(trees, geo, ground_z_offset_nap))
    # One item per line: a diff between two runs reads item by item.
    head = json.dumps({k: v for k, v in data.items() if k != "items"}, allow_nan=False)
    lines = ",\n".join(json.dumps(i, allow_nan=False) for i in data["items"])
    body = f"\n{lines}\n" if lines else ""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / FILE_NAME
    path.write_text(f'{head[:-1]}, "items": [{body}]}}\n', encoding="utf-8")
    LOG.info("wrote %s (%d items)", path, len(data["items"]))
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
    vertical origin, `layers` the ground as built), `trees` the `TreeSet`,
    `furniture` the `FurnitureSet`, `buildings` the `BuildingSet` (footprints
    and BAG ids), `surfaces` the `SurfaceSet` (the BGT road polygons in
    `roads` and `areas`), and `landmarks` the BAG ids of
    `buildings.landmarks`. Writes `trees.json` beside it while that file
    lasts. Today the manifest holds the trees and there are no review spots.
    """
    if len(trees):
        from .trees import write_tree_list

        write_tree_list(trees, geo, out_dir)
    write_placements(out_dir, geo, terrain.center_z_nap, trees=trees.trees)
    return []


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

