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

* `rgb`, `roughness`: the flat look in Blender. Linear RGB. A textured row
  has its set's mean albedo times the tint, and its mean roughness, as
  `tools/build_library.py --print-colours` gives them; the modellers' seven
  and the harbour's `Hout` keep their own.
* `texture`: the library set (a Poly Haven id, or a pattern that
  `tools/build_library.py` draws), or None for a plain material.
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
    # Tints that are not 1 were chosen on eye-level swatches (P1.3); the mean
    # each gives in Unity is in its comment.
    _row("Asfalt", (0.0496, 0.0496, 0.0496), 0.5, "clean_asphalt", 2.1),
    _row("Bakstenen", (0.1414, 0.0969, 0.0822), 0.5, "herringbone_brick_03", 1.98),
    # Red asphalt: the asphalt's set tinted to an oxide red, mean (0.15, 0.04, 0.03).
    _row("Fietspad", (0.2, 0.045, 0.035), 0.6, "clean_asphalt", 2.1,
         tint=(2.5, 0.6, 0.5)),
    _row("Verharding", (0.25, 0.25, 0.24), 0.7, "asphalt_04", 4.04),
    # Beige-yellow tiles from a grey-beige set, mean (0.35, 0.29, 0.12).
    _row("Beton_Geel", (0.6146, 0.4983, 0.1433), 0.5, "concrete_pavement", 1.8,
         tint=(1.6, 1.6, 0.85)),
    # Light grey kerb concrete from a warm grey set, mean 0.25. 2500 mm
    # square, from api.polyhaven.com/info/brushed_concrete.
    _row("Beton", (0.8, 0.8, 0.8), 0.5, "brushed_concrete", 2.5, tint=(1.7, 2.0, 2.5)),
    # A green lawn from straw-coloured grass with leaves, mean (0.08, 0.13, 0.03).
    _row("Gras", (0.0697, 0.1031, 0.0007), 1.0, "leafy_grass", 2.0,
         tint=(0.24, 0.55, 0.24)),
    # Grey concrete pavers from a beige set, mean 0.22.
    _row("Klinkers_Grijs", (0.22, 0.219, 0.211), 0.94, "herringbone_brick_02", 1.84,
         tint=(0.95, 1.25, 1.9)),
    _row("Grind", (0.314, 0.254, 0.164), 0.9, "floor_pebbles_01", 3.0),
    _row("Aarde", (0.099, 0.051, 0.022), 0.98, "farm_soil", 2.0),
    # Darker than the set, a grassy floor: a forest's is shade and litter. Mean 0.1.
    _row("Bosgrond", (0.131, 0.112, 0.054), 0.94, "forrest_ground_01", 2.0,
         tint=(0.45, 0.45, 0.45)),
    # Light dry sand, mean (0.32, 0.24, 0.14).
    _row("Zand", (0.318, 0.243, 0.143), 0.96, "coast_sand_01", 15.0, tint=(1.4, 1.4, 1.3)),
    _row("Beplanting", (0.091, 0.045, 0.013), 0.88, "wood_chips", 2.0),
    _row("Water", (0.018, 0.045, 0.05), 0.08, kind="water"),
    _row("Markering_Wit", (0.8, 0.8, 0.78), 0.6),
    # ---- walls. A brick course with its joint is 0.0625 to 0.08 m; the
    # sizes of five sets are set to give 0.07 m (B1, counted on the albedos:
    # Poly Haven's sizes gave 0.21 m for brick_wall_001, 0.25 m for
    # brick_wall_003 and 0.085 m for the other three).
    _row("Gevel_Baksteen_Rood", (0.358, 0.235, 0.167), 0.93, "brick_wall_09", 2.01),
    _row("Gevel_Baksteen_Bruin", (0.14, 0.077, 0.051), 0.91, "brick_wall_001", 0.98),
    _row("Gevel_Baksteen_Paars", (0.068, 0.041, 0.031), 0.79, "brick_wall_10", 1.56),
    _row("Gevel_Baksteen_Geel", (0.283, 0.143, 0.053), 0.94, "brick_wall_12", 1.56),
    _row("Gevel_Baksteen_Grijs", (0.315, 0.213, 0.141), 0.7, "brick_wall_003", 1.12),
    _row("Gevel_Baksteen_Oud", (0.337, 0.183, 0.087), 0.69, "brick_wall_07", 1.41),
    _row("Gevel_Stuc", (0.272, 0.246, 0.199), 0.91, "white_plaster_02", 1.0),
    _row("Gevel_Beton", (0.404, 0.368, 0.33), 0.87, "concrete_slab_wall", 2.3),
    _row("Gevel_Damwand", (0.152, 0.182, 0.182), 0.76, "corrugated_iron_03", 2.0),
    _row("Gevel_Natuursteen", (0.563, 0.378, 0.217), 0.88, "sandstone_blocks_04", 3.0),
    _row("Plint", (0.041, 0.025, 0.019), 0.79, "brick_wall_10", 1.56, tint=_DARKER),
    _row("Landmark", (0.5, 0.5, 0.5), 0.8),
    # ---- openings and trim
    _row("Kozijn_Wit", (0.8, 0.8, 0.78), 0.4),
    _row("Kozijn_Donker", (0.03, 0.035, 0.04), 0.4),
    _row("Kozijn_Hout", (0.08, 0.04, 0.02), 0.6),
    _row("Glas", (0.05, 0.07, 0.08), 0.05, kind="glass"),
    _row("Deur_Groen", (0.02, 0.08, 0.04), 0.4),
    _row("Deur_Zwart", (0.02, 0.02, 0.02), 0.4),
    _row("Deur_Hout", (0.15, 0.07, 0.03), 0.6),
    _row("Roldeur", (0.152, 0.182, 0.182), 0.76, "corrugated_iron_03", 2.0),
    _row("Hardsteen", (0.12, 0.12, 0.13), 0.6),
    _row("Lijst_Wit", (0.8, 0.8, 0.78), 0.5),
    _row("Zink", (0.35, 0.37, 0.38), 0.45, metallic=1.0),
    # ---- roofs
    _row("Dak_Pannen_Oranje", (0.311, 0.086, 0.027), 0.92, "clay_roof_tiles_02", 2.5),
    _row("Dak_Pannen_Antraciet", (0.109, 0.106, 0.097), 0.86, "grey_roof_01", 8.0),
    _row("Dak_Leien", (0.17, 0.163, 0.144), 0.5, "roof_slates_03", 3.0),
    _row("Dak_Bitumen", (0.043, 0.038, 0.035), 0.94, "bitumen", 20.0),
    _row("Dak_Grind", (0.408, 0.33, 0.213), 0.9, "floor_pebbles_01", 3.0, tint=_LIGHTER),
    _row("Dak_Sedum", (0.099, 0.097, 0.014), 0.94, "concrete_moss", 3.0),
    _row("Dak_Staal", (0.1, 0.098, 0.083), 0.52, "corrugated_iron_02", 2.7),
    _row("Dak_Riet", (0.132, 0.118, 0.101), 0.85, "riet_01", 2.5),
    # ---- barriers, structures, stand-ins
    _row("Tuinmuur", (0.14, 0.077, 0.051), 0.91, "brick_wall_001", 3.0),
    _row("Schutting", (0.082, 0.058, 0.044), 0.74, "weathered_planks", 2.0),
    # Poly Haven has no hedge: fallen leaves of hedge size, tinted green.
    _row("Haag", (0.035, 0.07, 0.02), 0.79, "forest_leaves_03", 2.3,
         tint=(0.49, 1.5, 1.06)),
    # The two cutout patterns are drawn by the library tool.
    _row("Hek_Gaas", (0.028, 0.06, 0.04), 0.5, "drawn_chain_link", 1.0, kind="cutout"),
    _row("Hek_Spijlen", (0.021, 0.022, 0.026), 0.5, "drawn_railing", 0.96, kind="cutout"),
    _row("Geluidsscherm", (0.174, 0.15, 0.108), 0.51, "concrete", 4.0),
    _row("Hout", (0.16, 0.1, 0.055), 0.8, "weathered_brown_planks", 1.8),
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
