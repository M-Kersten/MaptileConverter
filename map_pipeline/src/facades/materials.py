"""Which row of the material table a wall or a roof wears.

A wall wears a row by its building's kind, its era and what the layout says
it is built of (brick, plaster, stone); the layout's wall colour picks among
the era's bricks of its family (red, orange, yellow, dark, grey) the one
nearest it, and tints it (`wall_material`). A pitched
roof wears tiles, slates or thatch by the median colour of its own photo,
corrugated steel on a shed (`roof_row`).

A tinted wall is a material of its own, named after its row and the colour:
``Gevel_Baksteen_Rood_9a4e3c`` is the row `Gevel_Baksteen_Rood` tinted to
sRGB #9a4e3c (`tinted_name`, `row_of`). The colour is rounded to steps of
`TINT_STEP`, so a street of one palette shares a few materials, and a wall
already near its row's own colour wears the row itself.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..buildings import (
    ARCH_BARN as BARN, ARCH_GLASSHOUSE as GLASSHOUSE, ARCH_HALL as HALL, ARCH_HOUSE as HOUSE,
    ARCH_INDUSTRIAL as INDUSTRIAL, ARCH_MOSQUE as MOSQUE, ARCH_OUTBUILDING as OUTBUILDING,
    ARCH_PARKING as PARKING, ARCH_TECHNICAL as TECHNICAL,
)
from ..materials import material, srgb8

# The bricks of each era, in order: the wall colour's family (`family`)
# picks the first of its family, or the first of all, and tints it.
ERA_BRICK_MATERIALS: dict[str, tuple[str, ...]] = {
    "historic": ("Gevel_Baksteen_Historisch", "Gevel_Baksteen_Paars",
                 "Gevel_Baksteen_Geel", "Gevel_Baksteen_Oranje"),
    "interbellum": ("Gevel_Baksteen_Roodbruin", "Gevel_Baksteen_Rood",
                    "Gevel_Baksteen_Paars", "Gevel_Baksteen_Oranje"),
    "postwar": ("Gevel_Baksteen_Rood", "Gevel_Baksteen_Geel", "Gevel_Baksteen_Roodbruin"),
    "modern": ("Gevel_Baksteen_Roodbruin", "Gevel_Baksteen_Rood",
               "Gevel_Baksteen_Grijs", "Gevel_Baksteen_Modern"),
    "contemporary": ("Gevel_Baksteen_Grijs", "Gevel_Baksteen_Paars",
                     "Gevel_Baksteen_Roodbruin", "Gevel_Baksteen_Geel"),
}
# What each brick is, by the look of its photograph.
BRICK_FAMILY = {
    "Gevel_Baksteen_Historisch": "red", "Gevel_Baksteen_Rood": "red",
    "Gevel_Baksteen_Roodbruin": "red", "Gevel_Baksteen_Modern": "red",
    "Gevel_Baksteen_Oranje": "orange", "Gevel_Baksteen_Geel": "yellow",
    "Gevel_Baksteen_Paars": "dark", "Gevel_Baksteen_Grijs": "grey",
}


def family(rgb) -> str:
    """What a wall colour is, in brick: dark (CIE L* under 38), grey (chroma
    under 15), yellow (hue past 65 degrees, light), orange (hue past 47,
    strong), else red."""
    L, a, b = (float(v) for v in lab(np.asarray(rgb, dtype=np.float64)))
    chroma, hue = float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)))
    if L < 38.0:
        return "dark"
    if chroma < 15.0:
        return "grey"
    if hue > 65.0 and L > 55.0:
        return "yellow"
    if hue > 47.0 and chroma > 25.0:
        return "orange"
    return "red"


# What the layout says a wall is built of, where that is one row.
LAYOUT_MATERIALS: dict[str, str] = {
    "plaster": "Gevel_Stuc",
    "stone": "Gevel_Natuursteen",
}
# Kinds of building with a wall of their own, whatever their era: the row
# and the colours it comes in, one picked per building by its id.
KIND_MATERIALS: dict[int, tuple[str, tuple[tuple[int, int, int], ...]]] = {
    # Profiled steel: light grey, anthracite, grey-white.
    INDUSTRIAL: ("Gevel_Staalplaat", ((150, 156, 158), (78, 82, 86), (196, 198, 196))),
    HALL: ("Gevel_Staalplaat", ((150, 156, 158), (196, 198, 196), (96, 110, 104))),
    TECHNICAL: ("Gevel_Beton_Glad", ((168, 168, 164),)),
    PARKING: ("Gevel_Beton_Bekisting", ((172, 170, 164),)),
    GLASSHOUSE: ("Gevel_Staalplaat", ((206, 208, 206),)),
    MOSQUE: ("Gevel_Stuc", ((222, 214, 196),)),
    OUTBUILDING: ("Gevel_Hout", ((88, 70, 54), (52, 46, 42), (112, 92, 70))),
}
# A barn after the war is a steel shed; before it, brick of its era.
MODERN_BARN_MATERIAL = ("Gevel_Staalplaat", ((96, 110, 104), (150, 156, 158), (78, 82, 86)))
MODERN_BARN_FROM = 1950
# A mast, a chimney, a turbine (`buildings.is_slender`): white-grey concrete
# or steel when new, brick when old.
SLENDER_MATERIAL = ("Gevel_Beton_Glad", ((226, 226, 222),))
SLENDER_OLD_UNTIL = 1940

# The sign board over a shop front, in one of the colours shops paint it:
# a measured colour takes the nearest.
FASCIA_MATERIAL = "Pui_Bord"
FASCIA_RGB = ((38, 40, 44), (64, 32, 30), (30, 52, 44), (196, 190, 176), (44, 56, 82))
FASCIA_CONTRAST = 25.0

# The colour of a tint is rounded to this many sRGB steps a channel.
TINT_STEP = 8
# A wall this near (sRGB distance) its row's own colour wears the row itself.
SAME_AS_ROW = 18.0
# How far a photographed row is pulled to its wall colour (`polyhaven.tint`).
TINT_STRENGTH = 0.65


class WallMaterial(NamedTuple):
    """One material walls wear: a row, and the colour it is tinted to or None."""

    row: str
    tint: tuple[int, int, int] | None

    @property
    def name(self) -> str:
        return tinted_name(self.row, self.tint)


def tinted_name(row: str, tint) -> str:
    """The material name of `row` tinted to `tint` (sRGB), or the row's own."""
    if tint is None:
        return row
    r, g, b = (int(v) for v in tint)
    return f"{row}_{r:02x}{g:02x}{b:02x}"


def row_of(name: str) -> str:
    """The table row a wall or roof material name is: the name less a tint."""
    head, _, tail = name.rpartition("_")
    if head and len(tail) == 6 and all(c in "0123456789abcdef" for c in tail):
        return head
    return name


def row_rgb(row: str) -> np.ndarray:
    """A row's flat colour, sRGB 0 to 255."""
    return np.asarray(srgb8(material(row).rgb), dtype=np.float64)


def _quantised(rgb) -> tuple[int, int, int]:
    """Each channel to the nearest step, halves up: rounding halves to even
    turned the warm grey (158, 148, 140) mauve, (160, 144, 144)."""
    return tuple(int(np.clip(np.floor(float(v) / TINT_STEP + 0.5) * TINT_STEP, 0, 255)) for v in rgb)


def wall_material(row: str, rgb) -> WallMaterial:
    """`row` tinted to the wall colour `rgb`; the row itself where the colour
    is its own, or for no colour at all."""
    if rgb is None:
        return WallMaterial(row, None)
    tint = _quantised(rgb)
    if float(np.linalg.norm(np.asarray(tint, float) - row_rgb(row))) < SAME_AS_ROW:
        return WallMaterial(row, None)
    return WallMaterial(row, tint)


def fascia_material(rgb, wall=None) -> WallMaterial:
    """The sign board's material: `FASCIA_MATERIAL` in the shop colour
    nearest `rgb`, the first for none; and of those that stand out from the
    `wall` colour by `FASCIA_CONTRAST` (CIE lightness), a pale board on pale
    plaster barely showed."""
    palette = np.asarray(FASCIA_RGB, dtype=np.float64)
    shades = lab(palette)
    choices = np.arange(len(palette))
    if wall is not None:
        apart = np.abs(shades[:, 0] - float(lab(np.asarray(wall, float))[0])) >= FASCIA_CONTRAST
        choices = choices[apart] if apart.any() else choices
    k = 0 if rgb is None and 0 in choices else int(choices[np.argmin(
        ((shades[choices] - lab(np.asarray(rgb if rgb is not None else FASCIA_RGB[0], float))) ** 2).sum(axis=1))])
    return wall_material(FASCIA_MATERIAL, FASCIA_RGB[k])


def pick(choices, identifier: str):
    """One of `choices`, the same one for a building in every run."""
    digest = 2166136261
    for byte in str(identifier).encode("utf-8"):
        digest = ((digest ^ byte) * 16777619) & 0xFFFFFFFF
    return choices[digest % len(choices)]


def kind_material(archetype: int, year: int | None, identifier: str, *, slender: bool = False):
    """``(row, colour)`` for a building whose kind decides its wall, or None
    for one whose era and layout do."""
    if slender:
        if year and year < SLENDER_OLD_UNTIL:
            return None
        row, colours = SLENDER_MATERIAL
    elif archetype == BARN:
        if not year or year < MODERN_BARN_FROM:
            return None
        row, colours = MODERN_BARN_MATERIAL
    elif archetype in KIND_MATERIALS:
        row, colours = KIND_MATERIALS[archetype]
    else:
        return None
    return row, tuple(pick(colours, identifier))


def layout_row(era: str, layout_material: str, rgb) -> str:
    """The row of a wall the layout describes: its era's brick of its
    colour's family nearest its colour, or its plaster or stone."""
    if layout_material in LAYOUT_MATERIALS:
        return LAYOUT_MATERIALS[layout_material]
    rows = ERA_BRICK_MATERIALS.get(era, ERA_BRICK_MATERIALS["historic"])
    kind = family(rgb)
    # Of its family, the brick nearest the colour: a dark brick tinted far
    # lighter turned pastel, the offices of Hazeldonk pink.
    found = [r for r in rows if BRICK_FAMILY[r] == kind]
    if not found:
        return rows[0]
    target = lab(np.asarray(rgb, dtype=np.float64))
    return min(found, key=lambda r: float(((lab(row_rgb(r)) - target) ** 2).sum()))


def merge_tints(chosen: list[WallMaterial], cap: int) -> dict[WallMaterial, WallMaterial]:
    """At most `cap` tints of each row: the commonest kept, every other
    taking the nearest kept one. Measured walls come in any colour; a
    material each would be a draw call each."""
    out: dict[WallMaterial, WallMaterial] = {}
    by_row: dict[str, dict[tuple, int]] = {}
    for m in chosen:
        if m.tint is not None:
            counts = by_row.setdefault(m.row, {})
            counts[m.tint] = counts.get(m.tint, 0) + 1
    for row, counts in by_row.items():
        kept = sorted(counts, key=lambda t: (-counts[t], t))[: max(1, int(cap))]
        kept_lab = lab(np.asarray(kept, dtype=np.float64))
        for tint in counts:
            if tint in kept:
                continue
            k = int(np.argmin(((kept_lab - lab(np.asarray(tint, float))) ** 2).sum(axis=1)))
            out[WallMaterial(row, tint)] = WallMaterial(row, kept[k])
    return out


# --------------------------------------------------------------------------
# Roofs
# --------------------------------------------------------------------------

# Steeper than this a roof is pitched and wears tiles; flatter, its photo.
PITCHED_DEG = 10.0
# Kinds whose pitched roof is corrugated steel.
STEEL_ROOF_KINDS = frozenset({INDUSTRIAL, HALL, TECHNICAL})
STEEL_ROOF_MATERIAL = "Dak_Golfplaat"
# Where nothing says better: dark tiles, the commonest Dutch roof.
DEFAULT_ROOF_MATERIAL = "Dak_Pannen_Antraciet"
# A roof this much of whose photo is warm is red clay.
RED_SHARE = 0.25
# Darker than this (CIE L*) a roof of no colour is dark tiles; lighter,
# slates on a building from before `SLATE_UNTIL`, dark tiles in the sun
# after it. A Dutch slate roof is a church's, a mansion's or a mansard's.
DARK_L = 55.0
SLATE_UNTIL = 1940
# Thatch reads as a dull brown from the air, near weathered tiles: only on a
# steep roof of an old house, barn or shed, and only that brown.
THATCH_MIN_DEG = 40.0
THATCH_UNTIL = 1950
THATCH_KINDS = frozenset({HOUSE, BARN, OUTBUILDING})
THATCH_LAB = ((30.0, 50.0), (2.0, 6.0), (6.0, 18.0))
THATCH_MAX_WARM = 0.1
ROOF_MATERIALS = ("Dak_Pannen_Rood", "Dak_Pannen_Antraciet", "Dak_Leien", "Dak_Riet")


def roof_row(found, archetype: int, slope_deg: float, year: int | None = None) -> str:
    """The row a pitched roof wears, by what its photo says (`roofs.reading`:
    median colour and share of warm pixels).

    Corrugated steel on a shed or a hall, or a modern barn, whatever its
    colour. Red clay where the photo is warm; thatch where it is thatch's
    brown on a roof that can be thatched; else dark tiles, or slates on an
    old building whose roof reads light grey. No photo over it: the default.
    """
    if archetype in STEEL_ROOF_KINDS or (archetype == BARN and year and year >= MODERN_BARN_FROM):
        return STEEL_ROOF_MATERIAL
    if found is None:
        return DEFAULT_ROOF_MATERIAL
    rgb, warm = found
    L, a, b = (float(v) for v in lab(np.asarray(rgb, dtype=np.float64)))
    (l0, l1), (a0, a1), (b0, b1) = THATCH_LAB
    if (slope_deg >= THATCH_MIN_DEG and archetype in THATCH_KINDS and year and year < THATCH_UNTIL
            and warm < THATCH_MAX_WARM and l0 <= L <= l1 and a0 <= a <= a1 and b0 <= b <= b1):
        return ROOF_MATERIALS[3]
    if warm >= RED_SHARE:
        return ROOF_MATERIALS[0]
    if L >= DARK_L and (not year or year < SLATE_UNTIL):
        return ROOF_MATERIALS[2]
    return ROOF_MATERIALS[1]


# --------------------------------------------------------------------------


def lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0 to 255 (any shape ending in 3) as CIE Lab, D65."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]),
                     200.0 * (f[..., 1] - f[..., 2])], axis=-1)


__all__ = [
    "ERA_BRICK_MATERIALS", "FASCIA_MATERIAL", "KIND_MATERIALS", "LAYOUT_MATERIALS", "PITCHED_DEG",
    "ROOF_MATERIALS", "WallMaterial", "fascia_material", "family", "kind_material", "lab", "layout_row", "merge_tints", "pick",
    "roof_row", "row_of", "tinted_name", "wall_material",
]
