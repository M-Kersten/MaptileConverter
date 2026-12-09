"""The material table: every material the model carries, by name (contract 4.1).

A face's material name is the contract between the pipeline and its two
looks. In Blender a name is a flat colour, as the modellers have it; in Unity
the same name is a material from the shared library, put on by the importer.
One row per name. A material is added by adding a row, and code never names
a material that is not here. The one exception is `M_aerial`, the photo, one
per area. `tests/test_materials.py` checks the names code spells out in a call
that makes or looks up a material, or in a module-level table
`MATERIAL_NAMES` or `<THING>_MATERIALS`; keep names in one of those places.

Fields of a row:

* `rgb`, `roughness`: the flat look in Blender. Linear RGB.
* `texture`: the library set (a Poly Haven id), or None for a plain material.
* `size_m`: the real size of one repeat of that set; Unity tiles `1 / size_m`.
* `tint`: multiplies the texture in Unity, linear. Above 1 lightens.
* `kind`: `opaque`, `cutout` (mesh fences, railings: half see-through in
  Blender, the pattern only in the library), `glass` or `water`.
* `metallic`, `smoothness`: for Unity where the set has no mask map, and for
  a plain material. Smoothness is one minus the roughness.

The standard library only: the Blender stage imports this module too.
"""

from __future__ import annotations

from typing import NamedTuple

KINDS = ("opaque", "cutout", "glass", "water")


class Material(NamedTuple):
    name: str
    rgb: tuple[float, float, float]
    roughness: float
    texture: str | None
    size_m: float
    tint: tuple[float, float, float]
    kind: str
    metallic: float
    smoothness: float


def _row(name, rgb, roughness, texture=None, size_m=0.0, *, tint=(1.0, 1.0, 1.0),
         kind="opaque", metallic=0.0) -> Material:
    return Material(name, rgb, roughness, texture, size_m, tint, kind, metallic,
                    round(1.0 - roughness, 3))


_DARKER = (0.6, 0.6, 0.6)
_LIGHTER = (1.3, 1.3, 1.3)

ROWS: tuple[Material, ...] = (
    # ---- ground. The first seven are the modellers' own, with their colours.
    _row("Asfalt", (0.0496, 0.0496, 0.0496), 0.5, "clean_asphalt", 2.1),
    _row("Bakstenen", (0.1414, 0.0969, 0.0822), 0.5, "herringbone_brick_03", 1.98),
    # Red asphalt: the asphalt's set, tinted by the flat colours' ratio.
    _row("Fietspad", (0.2, 0.045, 0.035), 0.6, "clean_asphalt", 2.1,
         tint=(1.0, 0.23, 0.18)),
    _row("Verharding", (0.25, 0.25, 0.24), 0.7, "asphalt_04", 4.04),
    _row("Beton_Geel", (0.6146, 0.4983, 0.1433), 0.5, "concrete_pavement", 1.8),
    # 2500 mm square, from api.polyhaven.com/info/brushed_concrete.
    _row("Beton", (0.8, 0.8, 0.8), 0.5, "brushed_concrete", 2.5),
    _row("Gras", (0.0697, 0.1031, 0.0007), 1.0, "leafy_grass", 2.0),
    _row("Klinkers_Grijs", (0.18, 0.18, 0.17), 0.8, "herringbone_brick_02", 1.84),
    _row("Grind", (0.25, 0.22, 0.18), 0.9, "gravel_ground_01", 3.0),
    _row("Aarde", (0.1, 0.065, 0.04), 0.95, "farm_soil", 2.0),
    _row("Bosgrond", (0.06, 0.045, 0.025), 0.95, "forrest_ground_01", 2.0),
    _row("Zand", (0.45, 0.37, 0.24), 0.9, "coast_sand_01", 15.0),
    _row("Beplanting", (0.04, 0.07, 0.02), 0.9),
    _row("Water", (0.018, 0.045, 0.05), 0.08, kind="water"),
    _row("Markering_Wit", (0.8, 0.8, 0.78), 0.6),
    # ---- walls
    _row("Gevel_Baksteen_Rood", (0.25, 0.06, 0.035), 0.85, "brick_wall_09", 2.01),
    _row("Gevel_Baksteen_Bruin", (0.17, 0.07, 0.04), 0.85, "brick_wall_001", 3.0),
    _row("Gevel_Baksteen_Paars", (0.08, 0.035, 0.03), 0.85, "brick_wall_10", 1.9),
    _row("Gevel_Baksteen_Geel", (0.45, 0.3, 0.12), 0.85, "brick_wall_12", 1.9),
    _row("Gevel_Baksteen_Grijs", (0.3, 0.27, 0.22), 0.85, "brick_wall_003", 4.0),
    _row("Gevel_Baksteen_Oud", (0.33, 0.12, 0.05), 0.85, "brick_wall_07", 1.7),
    _row("Gevel_Stuc", (0.7, 0.68, 0.62), 0.9, "white_plaster_02", 1.0),
    _row("Gevel_Beton", (0.4, 0.39, 0.37), 0.85, "concrete_slab_wall", 2.3),
    _row("Gevel_Damwand", (0.25, 0.27, 0.28), 0.5, "box_profile_metal_sheet", 2.0),
    _row("Gevel_Natuursteen", (0.45, 0.4, 0.32), 0.85, "sandstone_blocks_04", 3.0),
    _row("Plint", (0.05, 0.025, 0.02), 0.85, "brick_wall_10", 1.9, tint=_DARKER),
    _row("Landmark", (0.5, 0.5, 0.5), 0.8),
    # ---- openings and trim
    _row("Kozijn_Wit", (0.8, 0.8, 0.78), 0.4),
    _row("Kozijn_Donker", (0.03, 0.035, 0.04), 0.4),
    _row("Kozijn_Hout", (0.08, 0.04, 0.02), 0.6),
    _row("Glas", (0.05, 0.07, 0.08), 0.05, kind="glass"),
    _row("Deur_Groen", (0.02, 0.08, 0.04), 0.4),
    _row("Deur_Zwart", (0.02, 0.02, 0.02), 0.4),
    _row("Deur_Hout", (0.15, 0.07, 0.03), 0.6),
    _row("Roldeur", (0.3, 0.32, 0.33), 0.5, "box_profile_metal_sheet", 2.0),
    _row("Hardsteen", (0.12, 0.12, 0.13), 0.6),
    _row("Lijst_Wit", (0.8, 0.8, 0.78), 0.5),
    _row("Zink", (0.35, 0.37, 0.38), 0.45, metallic=1.0),
    # ---- roofs
    _row("Dak_Pannen_Oranje", (0.35, 0.1, 0.04), 0.8, "clay_roof_tiles_02", 2.5),
    _row("Dak_Pannen_Antraciet", (0.04, 0.04, 0.045), 0.7, "grey_roof_01", 8.0),
    _row("Dak_Leien", (0.06, 0.065, 0.075), 0.6, "roof_slates_03", 3.0),
    _row("Dak_Bitumen", (0.05, 0.05, 0.05), 0.9, "bitumen", 20.0),
    _row("Dak_Grind", (0.35, 0.33, 0.3), 0.9, "gravel_ground_01", 3.0, tint=_LIGHTER),
    _row("Dak_Sedum", (0.12, 0.13, 0.04), 0.9),
    _row("Dak_Staal", (0.3, 0.32, 0.33), 0.5, "corrugated_iron_02", 2.7),
    _row("Dak_Riet", (0.25, 0.18, 0.09), 0.95, "riet_01", 2.5),
    # ---- barriers, structures, stand-ins
    _row("Tuinmuur", (0.17, 0.07, 0.04), 0.85, "brick_wall_001", 3.0),
    _row("Schutting", (0.12, 0.08, 0.05), 0.8),
    _row("Haag", (0.03, 0.07, 0.02), 0.9),
    _row("Hek_Gaas", (0.02, 0.06, 0.03), 0.5, kind="cutout"),
    _row("Hek_Spijlen", (0.02, 0.02, 0.025), 0.5, kind="cutout"),
    _row("Geluidsscherm", (0.15, 0.12, 0.08), 0.85),
    _row("Hout", (0.16, 0.1, 0.055), 0.8),
    _row("Staal", (0.2, 0.22, 0.24), 0.4),
    _row("Meerpaal", (0.06, 0.05, 0.04), 0.7),
    _row("Ponton", (0.12, 0.12, 0.13), 0.6),
    _row("Boomstam", (0.06, 0.04, 0.025), 0.9),
    _row("Blad", (0.04, 0.09, 0.02), 0.8),
)
_BY_NAME = {row.name: row for row in ROWS}


def material(name: str) -> Material:
    """The row called `name`; a name not in the table is an error."""
    try:
        return _BY_NAME[name]
    except KeyError:
        raise KeyError(
            f"material {name!r} is not in the material table, src/materials.py"
        ) from None
