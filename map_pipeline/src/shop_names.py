"""The shops' names, over the shop fronts and on the shop signs.

OpenStreetMap names the shops, cafes, offices and hotels in a building
(`landmarks.named_places`). The sign board over each shop front (a `fascia`
opening, `facades.parts`) and each flat or hanging shop sign on a wall
(`street_objects`) take the name of the one nearest them in their own
building within `REACH_M`: one on the street's floor where there is one, else
one below it, never one upstairs. A board or a sign with none keeps its plain
look.

Each name is drawn once for each cell it needs, wide for a board or a flat
sign and near square for a hanging sign's panel: in white or near-black
letters, whichever stands out from its board's colour (white for a sign
alone), as large as they fit on one line or two. The cells are packed into
one sheet, `shop_names.png`, worn by one material, `M_shop_names`. A board's
name is a decal, a quad just in front of the board, in its building; a
sign's is its face's UVs into the sheet (`name_uv` in furniture.npz, read by
`blender/scene/furniture.py`).
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from .facades.materials import FASCIA_MATERIAL, WallMaterial, lab, row_rgb
from .facades.parts import FASCIA_DEPTH_M, PART_KINDS, PartMesh
from .landmarks import BuildingIndex, named_places
from .sign_faces import BLACK, PAD_PX, SUPERSAMPLE, WHITE, _fit_text, _wrap, paste, shelf
from .street_objects import KIND_HANGING_SIGN, KIND_SHOP_SIGN

LOG = logging.getLogger(__name__)

NAME_MATERIAL = "M_shop_names"
NAMES_FILE = "shop_names.png"
# Who has a name over the door; and what those keys also tag that has none.
PLACE_KEYS = ("shop", "amenity", "office", "tourism")
NOT_SIGNED = {
    "amenity": frozenset({
        "atm", "bench", "bicycle_parking", "bicycle_rental", "charging_station", "clock",
        "drinking_water", "fountain", "motorcycle_parking", "parcel_locker", "parking",
        "parking_entrance", "post_box", "recycling", "shelter", "taxi", "telephone", "toilets",
        "vending_machine", "waste_basket",
    }),
    "tourism": frozenset({"artwork", "attraction", "information", "picnic_site", "viewpoint"}),
}
# A point this far outside a footprint is still its building's (OpenStreetMap
# often puts a shop on its front wall); a sign stands this far from its wall
# at most (a hanging sign 0.7 m). A board or a sign takes a name from this
# near: nine in ten boards in a building with one place and one shop front
# are, and past it a big building's one restaurant named 67 boards.
PLACE_WITHIN_M, SIGN_WITHIN_M, REACH_M = 1.0, 1.0, 8.0
# The cells a name is drawn in, px: wide for a board or a flat sign (1.8 by
# 0.45 m), near square for a hanging sign's panel (0.6 by 0.7 m); and which a
# sign of each kind wears.
CELLS = {"long": (320, 80), "panel": (168, 196)}
SIGN_CELLS = {KIND_SHOP_SIGN: "long", KIND_HANGING_SIGN: "panel"}
# A board's decal stands this far in front of it, this far in from its edges.
DECAL_OUT_M, DECAL_MARGIN_M = 0.005, 0.05
# The sheet is no wider than this; above this CIE lightness a board takes
# near-black letters.
MAX_SHEET_PX, PALE_L = 4096, 55.0


@dataclass
class ShopNames:
    """What naming came to: the parts with the boards' names added; per
    furniture object the cell of the sheet its sign wears, NaN for none; the
    material the names wear, None where none was drawn; and the counts."""

    parts: PartMesh
    sign_uv: np.ndarray
    material: WallMaterial | None
    stats: dict


def floor_rank(place) -> int | None:
    """0 for a place on the street's floor or untagged, 1 below it, None upstairs."""
    if place.level is None or place.level == 0:
        return 0
    return 1 if place.level < 0 else None


def choose(places, distance, reach: float = math.inf):
    """Of `places`, the one on the lowest rank (`floor_rank`), then the
    nearest by `distance(xy)`, within `reach`; None for none."""
    best = None
    for place in places:
        rank, d = floor_rank(place), distance(place.xy)
        if rank is None or d > reach:
            continue
        if best is None or (rank, d, place.name) < best[0]:
            best = ((rank, d, place.name), place)
    return best[1] if best else None


def segment_distance(xy, a, b) -> float:
    """From `xy` to the segment from `a` to `b`, level."""
    p, a, b = (np.asarray(v, dtype=np.float64)[:2] for v in (xy, a, b))
    ab = b - a
    t = float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0)) if ab @ ab > 1e-12 else 0.0
    return float(np.hypot(*(p - a - t * ab)))


def board_colours(walls, parts) -> dict[int, tuple]:
    """Each fascia opening's board colour (sRGB) as its part wears it, tints merged."""
    is_board = np.array([m.row == FASCIA_MATERIAL for m in walls.materials] or [False])
    pick = (parts.kind == PART_KINDS.index("fascia")) & is_board[parts.material.astype(np.int64)]
    out: dict[int, tuple] = {}
    for opening, slot in zip(parts.opening[pick], parts.material[pick]):
        m = walls.materials[int(slot)]
        rgb = m.tint if m.tint is not None else row_rgb(m.row)
        out.setdefault(int(opening), tuple(int(c) for c in rgb))
    return out


def ink_on(background) -> tuple:
    """White letters on a dark board, near-black on a pale one."""
    return BLACK if float(lab(np.asarray(background, dtype=np.float64))[0]) > PALE_L else WHITE


def draw_name(name: str, size, background):
    """`name` on `background`, `size` px, centred and as large as it fits on
    one line or, split where that gives larger letters, two."""
    from PIL import Image, ImageDraw

    w, h = (int(v) * SUPERSAMPLE for v in size)
    image = Image.new("RGB", (w, h), tuple(int(c) for c in background))
    draw = ImageDraw.Draw(image)
    layouts = [[name]]
    width = (len(name) + 1) // 2
    while len(_wrap(name, width)) > 2:
        width += 1
    if len(_wrap(name, width)) == 2:
        layouts.append(_wrap(name, width))
    best = None
    for lines in layouts:
        line_h = h * 0.8 / len(lines)
        font = min((_fit_text(draw, line, w * 0.9, line_h * 0.9, int(line_h)) for line in lines),
                   key=lambda f: f.size)
        if best is None or font.size > best[2].size:
            best = (lines, line_h, font)
    lines, line_h, font = best
    ink = ink_on(background)
    for i, line in enumerate(lines):
        left, top, right, bottom = draw.textbbox((0, 0), line, font=font)
        cy = h / 2 + (i - (len(lines) - 1) / 2) * line_h
        draw.text((w / 2 - (left + right) / 2, cy - (top + bottom) / 2), line, fill=ink, font=font)
    return image.resize(tuple(int(v) for v in size), Image.LANCZOS)


def draw_sheet(cells: dict, path: Path) -> tuple[dict, tuple]:
    """Every cell, (name, shape): background, drawn and packed into one sheet
    at `path`, about square; each cell's UVs (u0, v0, u1, v1), and the size."""
    from PIL import Image

    keys = sorted(cells, key=lambda k: (-CELLS[k[1]][1], k[1], k[0]))
    sizes = [CELLS[shape] for _, shape in keys]
    area = sum((w + 2 * PAD_PX) * (h + 2 * PAD_PX) for w, h in sizes)
    width = int(min(MAX_SHEET_PX, max(512, math.ceil(math.sqrt(area) * 1.05 / 64.0) * 64)))
    corners, height = shelf(sizes, width)
    canvas = np.zeros((height, width, 4), np.uint8)
    images = [draw_name(name, CELLS[shape], cells[name, shape]) for name, shape in keys]
    uvs = paste(canvas, images, corners)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas[:, :, :3]).save(path)
    return dict(zip(keys, uvs)), (width, height)


def board_decal(recess, uv, aspect: float):
    """Two triangles (RD, NAP) just in front of a fascia's board, as wide as
    `aspect` makes them within its margins and centred on it, read from the
    street; and their UVs into `uv`. None for a board too small."""
    w, h = float(recess.width), float(recess.height)
    tall = min(h - 2 * DECAL_MARGIN_M, (w - 2 * DECAL_MARGIN_M) / aspect)
    if tall < 0.05:
        return None
    up = np.array([0.0, 0.0, 1.0])
    inward = np.asarray(recess.inward, dtype=np.float64)
    right = np.cross(inward, up)  # seen from the street
    right /= np.linalg.norm(right)
    centre = (np.asarray(recess.origin, dtype=np.float64) + np.asarray(recess.along) * (w / 2)
              - inward * (FASCIA_DEPTH_M + DECAL_OUT_M) + up * (h / 2))
    x, y = right * (tall * aspect / 2), up * (tall / 2)
    bl, br, tr, tl = centre - x - y, centre + x - y, centre + x + y, centre - x + y
    u0, v0, u1, v1 = uv
    return (np.array([[bl, br, tr], [bl, tr, tl]]),
            np.array([[(u0, v0), (u1, v0), (u1, v1)], [(u0, v0), (u1, v1), (u0, v1)]]))


def name_shops(osm, buildings, walls, parts: PartMesh, furniture, work_dir: Path) -> ShopNames:
    """Name the boards of `walls`' fascia openings and the shop signs of
    `furniture` (see the module); draw the sheet into `work_dir`, and add
    the boards' decals to `parts` on a material added to `walls.materials`."""
    n = len(furniture) if furniture is not None else 0
    sign_uv = np.full((n, 4), np.nan)
    footprints = BuildingIndex(list(getattr(buildings, "buildings", None) or []))
    places = named_places(osm, footprints, PLACE_KEYS, PLACE_WITHIN_M, NOT_SIGNED)
    by_building: dict[int, list] = {}
    for place in places:
        by_building.setdefault(place.building, []).append(place)

    fascias = [i for i, r in enumerate(walls.openings) if r.kind == "fascia"]
    on_boards: dict[int, str] = {}
    for i in fascias:
        r = walls.openings[i]
        a, b = r.origin, r.origin + r.along * r.width
        place = choose(by_building.get(int(r.building), ()),
                       lambda xy, a=a, b=b: segment_distance(xy, a, b), REACH_M)
        if place is not None:
            on_boards[i] = place.name
    signs = np.flatnonzero(np.isin(furniture.kind, list(SIGN_CELLS))) if n else np.zeros(0, np.int64)
    on_signs: dict[int, str] = {}
    for j in signs:
        xy = furniture.xy[j]
        place = choose(by_building.get(footprints.nearest(xy, SIGN_WITHIN_M), ()),
                       lambda p, xy=xy: math.dist(p, xy[:2]), REACH_M)
        if place is not None:
            on_signs[int(j)] = place.name

    # A name wears the colour of the boards it is on most; white on a sign alone.
    colours = board_colours(walls, parts)
    worn: dict[str, Counter] = {}
    for i, name in on_boards.items():
        worn.setdefault(name, Counter())[colours.get(i, WHITE)] += 1
    cells = {(name, "long"): worn[name].most_common(1)[0][0] for name in worn}
    for j, name in on_signs.items():
        cells.setdefault((name, SIGN_CELLS[int(furniture.kind[j])]), WHITE)
    stats = {"places": len(places), "signs": int(len(signs)), "signs_named": len(on_signs),
             "fascias": len(fascias), "fascias_named": len(on_boards),
             "names": len({name for name, _ in cells}), "cells": len(cells)}
    if not cells:
        return ShopNames(parts, sign_uv, None, stats)
    sheet, size = draw_sheet(cells, Path(work_dir) / NAMES_FILE)
    for j, name in on_signs.items():
        sign_uv[j] = sheet[name, SIGN_CELLS[int(furniture.kind[j])]]

    material = WallMaterial(NAME_MATERIAL, None)
    if material not in walls.materials:
        walls.materials.append(material)
    aspect = CELLS["long"][0] / CELLS["long"][1]
    tris, uvs, owner, opening = [], [], [], []
    for i, name in on_boards.items():
        decal = board_decal(walls.openings[i], sheet[name, "long"], aspect)
        if decal is not None:
            tris.append(decal[0])
            uvs.append(decal[1])
            owner += [int(walls.openings[i].building)] * 2
            opening += [i] * 2
    if tris:
        k = len(owner)
        decals = PartMesh(np.concatenate(tris), np.asarray(owner, np.int32),
                          np.full(k, walls.materials.index(material), np.int16),
                          np.concatenate(uvs).astype(np.float32),
                          np.full(k, PART_KINDS.index("name"), np.int8), np.asarray(opening, np.int32))
        parts = PartMesh(*(np.concatenate([getattr(parts, f.name), getattr(decals, f.name)])
                           for f in fields(PartMesh)))
    stats.update(sheet_px=list(size), decal_triangles=2 * len(tris))
    LOG.info("shop names: %d of %d sign boards and %d of %d shop signs named, %d names in %d cells "
             "on a %dx%d sheet, from %d named places", len(on_boards), len(fascias), len(on_signs),
             len(signs), stats["names"], len(cells), size[0], size[1], len(places))
    return ShopNames(parts, sign_uv, material, stats)


__all__ = [
    "CELLS", "NAMES_FILE", "NAME_MATERIAL", "NOT_SIGNED", "PLACE_KEYS", "REACH_M", "SIGN_CELLS",
    "ShopNames", "board_colours", "board_decal", "choose", "draw_name", "draw_sheet", "floor_rank",
    "ink_on", "name_shops", "segment_distance",
]
