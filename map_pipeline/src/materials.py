"""The material table: every name a face of the model may carry.

The name is the contract (docs/PLAN.md, section 4.1). In Blender a name is a
flat colour, `rgb` and `roughness`, as the modellers work. In Unity the same
name is the library's PBR material: the Poly Haven set `texture`, repeated
every `size_m` metres and multiplied by `tint`, with `metallic` and
`smoothness` for when there is no mask map. A material is added by adding a
row; no code names a material that is not here, and a test checks it.

The one name outside the table is the photo, `AERIAL`: one per area, on the
ground no layer covers and, until package B, on the roofs.

The rows that take their look from a set were measured on the set's 1k maps
on 2026-12-09: `rgb` is the mean of the albedo in linear RGB times the tint,
`roughness` the mean of the arm map's green channel, `metallic` the mean of
its blue one where the set gives one (corrugated_iron_02 holds about 0.2
throughout; the other sets read 0.001 to 0.021, the noise of a JPEG round a
black channel, and are 0). The first seven rows are the modellers' names with
today's colours; their sets are the library's, so the two looks differ there
until the library is tuned. Plain rows are coloured by what they are. The
sets were picked by looking at them (tools/build_library.py --list); a tint
turns a set the colour its row stands for, such as brown leaves green.

Nothing here comes from outside the standard library: the Blender stage,
which may run in Blender's own Python, and the tools read this file as it is.
"""

from __future__ import annotations

from typing import NamedTuple

KINDS = ("opaque", "cutout", "glass", "water")

# The aerial photo as a material: the exception of 4.1.
AERIAL = "M_aerial"


class Material(NamedTuple):
    name: str
    rgb: tuple[float, float, float]  # the flat look in Blender, linear RGB
    roughness: float
    texture: str  # the library set, a Poly Haven id; empty for a plain material
    size_m: float  # metres one repeat of the set covers; 0 without a set
    tint: tuple[float, float, float]  # multiplies the texture in Unity
    kind: str  # one of KINDS; a cutout shows half seen-through in Blender
    metallic: float  # metallic and smoothness: Unity's look without a mask map
    smoothness: float


def _row(name, rgb, roughness, texture="", size_m=0.0, *, tint=(1.0, 1.0, 1.0),
         kind="opaque", metallic=0.0) -> Material:
    """A row. Smoothness is 1 - roughness: without a mask map Unity shows
    what Blender does."""
    return Material(name, rgb, roughness, texture, size_m, tint, kind, metallic,
                    round(1.0 - roughness, 4))


TABLE = (
    # Ground. Fietspad's tint is today's colour over the set's mean, so the
    # red asphalt averages to the colour Blender shows. Gras's takes the
    # brown of its lawn to the modellers' green, but for a blue of 0.025:
    # their 0.0007 turned it an unreal yellow-green. Klinkers_Grijs's takes
    # dark warm pavers to a mid grey.
    _row("Asfalt", (0.0496, 0.0496, 0.0496), 0.5, "clean_asphalt", 2.1),
    _row("Bakstenen", (0.1414, 0.0969, 0.0822), 0.5, "herringbone_brick_03", 1.98),
    _row("Fietspad", (0.2, 0.045, 0.035), 0.6, "clean_asphalt", 2.1,
         tint=(3.3624, 0.7285, 0.5637)),
    _row("Verharding", (0.25, 0.25, 0.24), 0.7, "asphalt_04", 4.04),
    _row("Beton_Geel", (0.6146, 0.4983, 0.1433), 0.5, "concrete_pavement_02", 1.8),
    _row("Beton", (0.8, 0.8, 0.8), 0.5, "brushed_concrete", 2.5),
    _row("Gras", (0.0697, 0.1031, 0.0007), 1.0, "leafy_grass", 2.0,
         tint=(0.22, 0.44, 0.24)),
    _row("Klinkers_Grijs", (0.12, 0.1178, 0.1121), 0.8674, "herringbone_pavement_03", 2.4,
         tint=(2.1, 2.64, 3.51)),
    _row("Grind", (0.298, 0.2361, 0.151), 0.8689, "gravel_ground_01", 3.0),
    _row("Aarde", (0.0985, 0.0514, 0.0217), 0.9754, "farm_soil", 2.0),
    _row("Bosgrond", (0.2918, 0.2482, 0.1198), 0.9359, "forrest_ground_01", 2.0),
    _row("Zand", (0.2271, 0.1739, 0.1098), 0.963, "coast_sand_01", 15.0),
    # Planting and hedges are the same small leaves, tinted green.
    _row("Beplanting", (0.0378, 0.061, 0.021), 0.7856, "forest_leaves_03", 2.3,
         tint=(0.53, 1.31, 1.11)),
    _row("Water", (0.018, 0.045, 0.05), 0.08, kind="water"),
    _row("Markering_Wit", (0.8, 0.8, 0.78), 0.6),
    # Walls.
    _row("Gevel_Baksteen_Rood", (0.3583, 0.2349, 0.1674), 0.9321, "brick_wall_09", 2.01),
    _row("Gevel_Baksteen_Bruin", (0.1398, 0.0772, 0.0513), 0.9106, "brick_wall_001", 3.0),
    _row("Gevel_Baksteen_Paars", (0.0678, 0.0413, 0.0311), 0.7868, "brick_wall_10", 1.9),
    _row("Gevel_Baksteen_Geel", (0.2827, 0.1434, 0.0528), 0.9436, "brick_wall_12", 1.9),
    _row("Gevel_Baksteen_Grijs", (0.3151, 0.2127, 0.1412), 0.6982, "brick_wall_003", 4.0),
    _row("Gevel_Baksteen_Oud", (0.3367, 0.1829, 0.0873), 0.6936, "brick_wall_07", 1.7),
    _row("Gevel_Stuc", (0.272, 0.2461, 0.1985), 0.9072, "white_plaster_02", 1.0),
    _row("Gevel_Beton", (0.4038, 0.368, 0.3297), 0.8661, "concrete_slab_wall", 2.3),
    _row("Gevel_Damwand", (0.1521, 0.1825, 0.1816), 0.7573, "corrugated_iron_03", 2.0),
    _row("Gevel_Natuursteen", (0.5627, 0.3781, 0.2174), 0.879, "sandstone_blocks_04", 3.0),
    _row("Plint", (0.0407, 0.0248, 0.0187), 0.7868, "brick_wall_10", 1.9,
         tint=(0.6, 0.6, 0.6)),
    _row("Landmark", (0.5, 0.5, 0.5), 0.9),
    # Openings and trim.
    _row("Kozijn_Wit", (0.8, 0.8, 0.77), 0.4),
    _row("Kozijn_Donker", (0.03, 0.033, 0.036), 0.4),
    _row("Kozijn_Hout", (0.061, 0.026, 0.013), 0.5),
    _row("Glas", (0.03, 0.04, 0.05), 0.05, kind="glass"),
    _row("Deur_Groen", (0.013, 0.031, 0.021), 0.35),
    _row("Deur_Zwart", (0.012, 0.012, 0.012), 0.35),
    _row("Deur_Hout", (0.188, 0.071, 0.021), 0.45),
    _row("Roldeur", (0.2175, 0.2312, 0.2421), 0.6327, "painted_metal_shutter", 2.0),
    _row("Hardsteen", (0.102, 0.115, 0.127), 0.7),
    _row("Lijst_Wit", (0.8, 0.8, 0.77), 0.5),
    _row("Zink", (0.42, 0.44, 0.45), 0.5, metallic=1.0),
    # Roofs.
    _row("Dak_Pannen_Oranje", (0.3108, 0.0864, 0.0269), 0.915, "clay_roof_tiles_02", 2.5),
    _row("Dak_Pannen_Antraciet", (0.1095, 0.1061, 0.0973), 0.8568, "grey_roof_01", 8.0),
    _row("Dak_Leien", (0.1933, 0.2001, 0.1983), 0.5704, "grey_roof_tiles_02", 1.5),
    _row("Dak_Bitumen", (0.0435, 0.0377, 0.0349), 0.9381, "bitumen", 20.0),
    _row("Dak_Grind", (0.447, 0.3541, 0.2265), 0.8689, "gravel_ground_01", 3.0,
         tint=(1.5, 1.5, 1.5)),
    _row("Dak_Sedum", (0.1143, 0.1548, 0.038), 0.8088, "aerial_grass_rock", 15.0,
         tint=(0.67, 1.26, 1.35)),
    _row("Dak_Staal", (0.0997, 0.098, 0.083), 0.5213, "corrugated_iron_02", 2.7,
         metallic=0.1987),
    _row("Dak_Riet", (0.1325, 0.1181, 0.101), 0.8504, "riet_01", 2.5),
    # Barriers, structures, stand-ins. The two cutout sets, hek_gaas and
    # hek_spijlen, are not Poly Haven's: tools/build_library.py draws them in
    # the row's colour, a tile of size_m holding whole repeats (8 diamonds of
    # 3 mm wire 50 mm apart; 8 bars of 20 mm every 120 mm). Ponton is the
    # harbour's. Staal, Meerpaal and Ponton stay plain: painted steel shows
    # no grain, a post 0.4 m across would wear a plank set's seams round it,
    # and a pontoon's deck is now wood, now steel, now concrete.
    _row("Tuinmuur", (0.1398, 0.0772, 0.0513), 0.9106, "brick_wall_001", 3.0),
    _row("Schutting", (0.2102, 0.1334, 0.0823), 0.7008, "wooden_planks", 2.0),
    _row("Haag", (0.0264, 0.061, 0.017), 0.7856, "forest_leaves_03", 2.3,
         tint=(0.37, 1.31, 0.9)),
    _row("Hek_Gaas", (0.01, 0.05, 0.03), 0.5, "hek_gaas", 0.5657, kind="cutout"),
    _row("Hek_Spijlen", (0.03, 0.033, 0.036), 0.5, "hek_spijlen", 0.96, kind="cutout"),
    _row("Geluidsscherm", (0.2043, 0.186, 0.1608), 0.8622, "concrete_slab_wall_02", 2.1023),
    # Hout keeps the flat colour the harbour had before its set was chosen,
    # so the jetties look the same in Blender; the set is for Unity.
    _row("Hout", (0.16, 0.1, 0.055), 0.8, "old_wood_floor", 3.0),
    _row("Staal", (0.2, 0.22, 0.24), 0.4),  # painted, so not a metal to the light
    _row("Meerpaal", (0.06, 0.05, 0.04), 0.7),
    _row("Ponton", (0.12, 0.12, 0.13), 0.6),
    _row("Boomstam", (0.08, 0.053, 0.032), 0.9),
    _row("Blad", (0.045, 0.102, 0.021), 0.8),
)

MATERIALS: dict[str, Material] = {row.name: row for row in TABLE}

__all__ = ["AERIAL", "KINDS", "MATERIALS", "Material", "TABLE"]
