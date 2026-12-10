"""The material table: every material the model carries, one row by name (contract 4.1).

A face's material name is the contract between the pipeline, the Blender
file and Unity. Each name has one row here, and the code makes no material
that is not a row, except the photographs (`PHOTOS`) and what is still drawn
on an atlas of its own (`ATLASES`, each with why). `tests/test_materials.py`
holds the code to that: it reads every material name spelled out in a call
that makes or looks one up, and in a module-level table whose name ends in
`MATERIAL`, `MATERIALS` or `MATERIAL_NAMES`; keep names in one of those.

Fields of a row:

* `rgb`, `roughness`: the flat look, linear RGB. What Blender shows with
  `layered.paving: false` and wherever no texture set loads; what a drawn set
  is drawn in.
* `texture`: a Poly Haven slug, ``drawn:<name>`` for a set drawn here
  (`polyhaven.DRAWN`), or None for a plain material. `src/polyhaven.py`
  fetches it.
* `size_m`: the real size of one repeat, as Poly Haven publishes it
  (checked against the catalogue by `tests/test_live_services.py`).
* `neutral`: the photograph is reduced to a light grey grain and `rgb` gives
  the hue, so one photograph serves every paint colour. Otherwise the
  photograph keeps its own colour.
* `metallic`, `smoothness`: where the set has no map for them, and for a
  plain material. A set's metal map is read only when `metallic` is above 0.
* `kind`: `opaque`, `cutout`, `glass` or `water`.
* `hue`, `aerial_share`: for a photograph coloured before it is written (the
  paving): the colour it is given where nothing measured says better, and
  how far the aerial's colour wins over it.

The standard library only: the Blender stage imports this module too.
"""

from __future__ import annotations

from typing import NamedTuple

KINDS = ("opaque", "cutout", "glass", "water")


def srgb_to_linear(value: float) -> float:
    """One sRGB channel, 0 to 1, as the linear value Blender's colours take."""
    value = float(value)
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def linear_to_srgb(value: float) -> float:
    value = max(0.0, float(value))
    return value * 12.92 if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055


def srgb(r: int, g: int, b: int) -> tuple[float, float, float]:
    """An sRGB colour, 0 to 255 a channel, as the linear one a row holds."""
    return tuple(srgb_to_linear(c / 255.0) for c in (r, g, b))


def srgb8(rgb) -> tuple[int, int, int]:
    """A row's linear colour as 0 to 255 sRGB."""
    return tuple(int(round(255.0 * linear_to_srgb(c))) for c in rgb)


class Material(NamedTuple):
    name: str
    rgb: tuple[float, float, float]
    roughness: float
    texture: str | None
    size_m: float
    neutral: bool
    metallic: float
    smoothness: float
    kind: str
    hue: tuple[float, float, float] | None
    aerial_share: float


def _row(name, rgb, roughness, texture=None, size_m=0.0, *, neutral=False, metallic=0.0,
         smoothness=None, kind="opaque", hue=None, aerial_share=0.6) -> Material:
    if smoothness is None:
        smoothness = round(1.0 - roughness, 3)
    return Material(name, tuple(rgb), roughness, texture, size_m, neutral, metallic,
                    smoothness, kind, hue, aerial_share)


def _paint(name, rgb) -> Material:
    """A kit surface in one paint colour: the paint set's grain, tinted."""
    return _row(name, rgb, 0.5, "green_metal_rust", 1.0, neutral=True, smoothness=0.5)


ROWS: tuple[Material, ...] = (
    # ---- The layered ground. The flat colours are the modellers' own where
    # their hand-made file has one (Asfalt, Bakstenen, Beton, Beton_Geel,
    # Gras); the textured look is the photographed paving (`src/paving.py`),
    # its smoothness what the photograph is worn at, its hue a typical colour
    # for the material, scaled onto the photograph where the street photos
    # and the aerial say nothing better.
    _row("Asfalt", (0.0496, 0.0496, 0.0496), 0.5, "clean_asphalt", 2.1,
         smoothness=0.1, hue=srgb(72, 72, 74)),
    # Gebakken klinkers in a herringbone, 21 x 10 cm: the Dutch street.
    _row("Bakstenen", (0.1414, 0.0969, 0.0822), 0.5, "herringbone_pavement_03", 2.4,
         smoothness=0.15, hue=srgb(122, 78, 62)),
    # Red asphalt, and only the cycle path is.
    _row("Fietspad", (0.2, 0.045, 0.035), 0.6, "clean_asphalt", 2.1,
         smoothness=0.1, hue=srgb(142, 66, 54), aerial_share=0.4),
    _row("Verharding", (0.25, 0.25, 0.24), 0.7, "concrete_floor_01", 2.0,
         smoothness=0.15, hue=srgb(138, 136, 130)),
    # The modellers' walkway; a walkway the BGT gives no paving for is most
    # likely 30 cm tiles.
    _row("Beton_Geel", (0.6146, 0.4983, 0.1433), 0.5, "concrete_tiles", 1.85,
         smoothness=0.2, hue=srgb(150, 148, 142)),
    # The kerb. The curb generator builds it and lays its own UVs: plain.
    _row("Beton", (0.8, 0.8, 0.8), 0.5),
    # Lawn. The aerial is flown in late winter, when grass is brown: a third.
    _row("Gras", (0.0697, 0.1031, 0.0007), 1.0, "grass_ground", 2.51,
         smoothness=0.0, hue=srgb(84, 104, 52), aerial_share=0.3),
    # Setts. "Sierbestrating" is anything ornamental, mostly natural stone.
    _row("Sierbestrating", (0.2159, 0.1878, 0.15), 0.7, "square_cobblestone", 2.0,
         smoothness=0.15, hue=srgb(124, 116, 104)),
    # The 30 x 30 cm stoeptegel.
    _row("Tegels", (0.305, 0.2961, 0.2705), 0.6, "concrete_tiles", 1.85,
         smoothness=0.2, hue=srgb(150, 148, 142)),
    # Betonstraatstenen, 21 x 10.5 cm, in half bond.
    _row("Betonstenen", (0.2307, 0.2159, 0.1878), 0.65, "concrete_pavers_02", 2.0,
         smoothness=0.15, hue=srgb(130, 126, 118)),
    _row("Grind", (0.3515, 0.2961, 0.2016), 0.9, "gravel_floor", 2.25,
         smoothness=0.05, hue=srgb(160, 148, 124)),
    # The ground the BGT names but does not pave (`ground_words.GREEN_WORDS`,
    # `UNPAVED_WORDS`). Flat colours, roughness and hues are the photographs'
    # means. Bare soil, sand and yards take much of the aerial's colour, which
    # tells pale construction sand from dark ploughed land and an industrial
    # yard from a garden; under planting and trees the aerial sees the plants.
    _row("Aarde", (0.099, 0.051, 0.022), 0.98, "farm_soil", 2.0,
         smoothness=0.02, hue=srgb(88, 63, 40)),
    _row("Bosgrond", (0.292, 0.248, 0.12), 0.94, "forrest_ground_01", 2.0,
         smoothness=0.06, hue=srgb(145, 135, 93), aerial_share=0.3),
    _row("Zand", (0.227, 0.174, 0.11), 0.96, "coast_sand_01", 15.0,
         smoothness=0.04, hue=srgb(130, 114, 91)),
    _row("Beplanting", (0.091, 0.045, 0.013), 0.88, "wood_chips", 2.0,
         smoothness=0.12, hue=srgb(80, 56, 27), aerial_share=0.3),
    # The BGT's yards ("erf"): round every house, shed and works, and nothing
    # says what they are. Grey 60 cm garden tiles, the commonest answer, and
    # apart from the street's own paving.
    _row("Erf", (0.179, 0.182, 0.171), 0.84, "large_floor_tiles_02", 3.0,
         smoothness=0.16, hue=srgb(117, 118, 115), aerial_share=0.5),
    _row("Water", (0.018, 0.045, 0.05), 0.08, kind="water"),

    # ---- The street furniture (`src/kit_materials.py`): one row per patch of
    # the furniture atlas, `M_kit_<patch>`. Rows sharing a texture share its
    # files, so they agree on `neutral`, `roughness` and `metallic`. Chosen by
    # looking at them on a sphere: smooth enough at the size of a lamp post
    # that the pattern does not read as a pattern. metal_plate_02, the obvious
    # name, has panel seams every half metre, which on a bollard look like a
    # fault.
    # Galvanised and stainless: lamp posts, bollards, sign posts.
    _row("M_kit_metal", srgb(168, 170, 174), 0.42, "blue_metal_plate", 2.5,
         neutral=True, metallic=1.0, smoothness=0.55),
    _row("M_kit_wood", srgb(124, 92, 58), 0.8, "weathered_brown_planks", 1.8, smoothness=0.2),
    _row("M_kit_brick", srgb(146, 96, 78), 0.85, "brick_wall_10", 1.9, smoothness=0.15),
    _row("M_kit_concrete", srgb(166, 164, 158), 0.9, "brushed_concrete", 2.5, smoothness=0.1),
    # A clipped hedge is leaves at a size no photograph of one leaf describes;
    # drawn blotches with real relief read better from the pavement.
    _row("M_kit_hedge", srgb(74, 102, 54), 0.75, "drawn:leaf", 1.2, smoothness=0.25),
    # Railings: the dark grey-green of most Dutch street steelwork.
    _paint("M_kit_paint", srgb(70, 84, 78)),
    _row("M_kit_stone", srgb(150, 146, 138), 0.6, "granite_tile", 2.3, smoothness=0.4),
    # Shelter and kiosk glass: dark, and nearly a mirror.
    _row("M_kit_glass", srgb(40, 52, 58), 0.06, kind="glass"),
    _row("M_kit_bronze", srgb(150, 112, 64), 0.42, "blue_metal_plate", 2.5,
         neutral=True, metallic=1.0, smoothness=0.5),
    _row("M_kit_canvas", srgb(222, 216, 200), 0.95, "rough_linen", 0.2707,
         neutral=True, smoothness=0.05),
    _row("M_kit_rattan", srgb(166, 126, 80), 0.9, "hessian_230", 0.2688,
         neutral=True, smoothness=0.1),
    _row("M_kit_terracotta", srgb(182, 102, 70), 0.9, "clay_plaster", 2.0,
         neutral=True, smoothness=0.1),
    _paint("M_kit_red", srgb(178, 42, 38)),
    _paint("M_kit_white", srgb(226, 226, 222)),
    _paint("M_kit_black", srgb(34, 35, 37)),
    _row("M_kit_water", srgb(40, 66, 74), 0.08, kind="water"),
    _paint("M_kit_green", srgb(32, 84, 58)),
    _paint("M_kit_blue", srgb(30, 70, 140)),
    _paint("M_kit_yellow", srgb(226, 182, 40)),
    _paint("M_kit_grey", srgb(120, 124, 126)),
    _paint("M_kit_orange", srgb(238, 112, 22)),

    # ---- Walls (package B, `src/facades/materials.py`): the bricks of each
    # era, render, panels, cladding, stone and boarding. Flat colours and
    # roughness are the photographs' means; a neutral row's colour is a
    # typical one for the material.
    _row("Gevel_Baksteen_Historisch", (0.228, 0.133, 0.088), 0.94, "medieval_red_brick", 2.0),
    _row("Gevel_Baksteen_Modern", (0.434, 0.193, 0.101), 0.79, "brick_wall_006", 3.0),
    _row("Gevel_Baksteen_Rood", (0.358, 0.235, 0.167), 0.93, "brick_wall_09", 2.01),
    # Measured from the photograph: 13.5 courses, 7.4 cm each. The catalogue
    # gives 3 m, which would lay a course 22 cm high.
    _row("Gevel_Baksteen_Roodbruin", (0.14, 0.077, 0.051), 0.91, "brick_wall_001", 1.0),
    _row("Gevel_Baksteen_Paars", (0.068, 0.041, 0.031), 0.79, "brick_wall_10", 1.9),
    _row("Gevel_Baksteen_Geel", (0.283, 0.143, 0.053), 0.94, "brick_wall_12", 1.9),
    # Pale grey-beige: the modern brick of the 1990s and after.
    # Measured: 16 courses of 6.6 cm; the catalogue's 4 m would make them 25 cm.
    _row("Gevel_Baksteen_Grijs", (0.315, 0.213, 0.141), 0.7, "brick_wall_003", 1.05),
    _row("Gevel_Baksteen_Oranje", (0.337, 0.183, 0.087), 0.69, "brick_wall_07", 1.7),
    # Render: a fine, even stucco grain. `white_plaster_02` (1 m) carried
    # blotches of 0.25 to 0.33 m at 4 % of its brightness, which the neutral
    # grain lifts to read as a blurred, stained photo across a whole house.
    _row("Gevel_Stuc", srgb(228, 224, 214), 0.88, "white_stucco", 2.0, neutral=True),
    _row("Gevel_Betonpanelen", (0.404, 0.368, 0.33), 0.87, "concrete_slab_wall", 2.3),
    _row("Gevel_Beton_Glad", (0.266, 0.237, 0.162), 0.74, "concrete_wall_008", 2.71),
    # Cast against boards, the shutter lines left in it.
    _row("Gevel_Beton_Bekisting", (0.257, 0.225, 0.157), 0.77, "concrete_wall_007", 2.16),
    # The photograph is red sheet; the light grey of most Dutch sheds instead.
    _row("Gevel_Staalplaat", srgb(150, 156, 158), 0.45, "box_profile_metal_sheet", 2.0,
         neutral=True),
    _row("Gevel_Natuursteen", (0.563, 0.378, 0.217), 0.88, "sandstone_blocks_04", 3.0),
    # Weatherboarding: the garden shed, the stable. The kit's wood photograph,
    # its boards level along the wall.
    _row("Gevel_Hout", srgb(124, 92, 58), 0.8, "weathered_brown_planks", 1.8, smoothness=0.2),

    # The sign board over a shop front: painted steel or board, its colour
    # the shop's (`facades.materials.FASCIA_RGB`); the paint set's grain.
    _row("Pui_Bord", srgb(38, 40, 44), 0.5, "green_metal_rust", 1.0, neutral=True, smoothness=0.5),
    # The shops' names on those boards and on the shop signs, drawn once each
    # on their own sheet (`src/shop_names.py`), which shows as drawn.
    _row("M_shop_names", (1.0, 1.0, 1.0), 0.5),

    # ---- Pitched roofs (package B).
    _row("Dak_Pannen_Rood", (0.311, 0.086, 0.027), 0.92, "clay_roof_tiles_02", 2.5),
    _row("Dak_Pannen_Antraciet", (0.109, 0.106, 0.097), 0.86, "grey_roof_01", 8.0),
    # Slate is matte: the photograph's own roughness map says 0.5, which lit
    # the roofs silver-white at a grazing sun. Worn at the row's
    # (`facades.sets`).
    _row("Dak_Leien", (0.17, 0.163, 0.144), 0.78, "roof_slates_03", 3.0),
    _row("Dak_Riet", (0.132, 0.118, 0.101), 0.85, "riet_01", 2.5),
    # Galvanised: its metal map is read.
    _row("Dak_Golfplaat", (0.1, 0.098, 0.083), 0.52, "corrugated_iron_02", 2.7, metallic=1.0),

    # ---- The structures: the cast concrete of bridges, tunnels and passages,
    # and the old brick of bridges, quays and the cellar walls of the werven
    # (their doors and windows are geometry, `src/werf.py`). Photographed sets
    # (`stages.structures.table_set`), the brick scaled to `hue`; rows sharing
    # a photograph share its files, so they agree on `hue`.
    _row("M_structure", (0.3, 0.3, 0.29), 0.8, "concrete_wall_007", 2.16),
    _row("M_bridge_brick", (0.2, 0.09, 0.06), 0.85, "medieval_red_brick", 2.0,
         hue=srgb(122, 70, 54)),
    _row("M_werf_brick", (0.2, 0.09, 0.06), 0.85, "medieval_red_brick", 2.0,
         hue=srgb(122, 70, 54)),
    _row("M_werfmuur", (0.2, 0.09, 0.06), 0.85, "medieval_red_brick", 2.0,
         hue=srgb(122, 70, 54)),

    # ---- What fills the openings and finishes the walls and roofs (package
    # B3, `src/facades/parts.py`, `edges.py`). Frames, doors and sign boards
    # are tinted to the layout's colours. The buildings are hollow shells, so
    # the glass is opaque: dark, and smooth enough to mirror the street and
    # the sky.
    _row("Glas", srgb(30, 38, 46), 0.06),
    # Painted timber or aluminium frames; painted doors; steel doors.
    _row("Kozijn", (0.82, 0.81, 0.77), 0.45),
    _row("Deur", (0.16, 0.13, 0.1), 0.45),
    _row("Staaldeur", (0.3, 0.32, 0.31), 0.45, metallic=0.3),
    # Sills, steps and a church window's tracery: pale natural stone.
    _row("Dorpel", srgb(176, 174, 168), 0.8),
    # A roller door's slats: the profiled steel's ribs, turned level.
    _row("Roldeur", srgb(178, 182, 184), 0.45, "box_profile_metal_sheet", 2.0, neutral=True),
    # The zinc gutter along a pitched roof's eaves; the aluminium trim along
    # a flat roof's edge; the plinth along a wall's foot, dark cement.
    _row("Goot_Zink", srgb(136, 142, 146), 0.5, metallic=0.6),
    _row("Daktrim", srgb(92, 94, 96), 0.45, metallic=0.5),
    _row("Plint", srgb(98, 96, 92), 0.74, "concrete_wall_008", 2.71, neutral=True),
    # The cellar windows of the werven (`src/werf.py`): old dark glass.
    _row("Kelderraam", (0.02, 0.025, 0.03), 0.12, kind="glass"),

    # ---- Landmarks: windmill sails, wind turbines, solar panels.
    _row("Wieken", (0.12, 0.09, 0.07), 0.8),
    _row("Windturbine", (0.86, 0.87, 0.88), 0.4),
    # Dark glass, and galvanised posts.
    _row("Zonnepaneel", (0.025, 0.035, 0.07), 0.15),
    _row("Zonnepaneelpaal", (0.55, 0.57, 0.58), 0.5),

    # ---- The harbour, locks and weirs, station platforms. Painted steel is
    # also the railings along bridges and the motorway's guardrails.
    _row("Hout", (0.16, 0.1, 0.055), 0.8),
    _row("Ponton", (0.12, 0.12, 0.13), 0.6),
    _row("Meerpaal", (0.06, 0.05, 0.04), 0.7),
    _row("Staal", (0.2, 0.22, 0.24), 0.4),
    _row("Gietijzer", (0.03, 0.03, 0.035), 0.5),
    # Tarred timber, balance beams painted white, and the steel of a weir.
    _row("Sluisdeur", (0.07, 0.05, 0.035), 0.8),
    _row("Balans", (0.82, 0.82, 0.8), 0.6),
    _row("Stuw", (0.23, 0.25, 0.26), 0.5),
    _row("Perronrand", (0.42, 0.42, 0.4), 0.7),
    _row("Geleidelijn", (0.72, 0.72, 0.68), 0.7),
    # Each container and crane one paint (`src/harbour_kit.py`).
    _row("Container_Rood", (0.42, 0.06, 0.04), 0.6),
    _row("Container_Blauw", (0.04, 0.12, 0.3), 0.6),
    _row("Container_Groen", (0.05, 0.22, 0.12), 0.6),
    _row("Container_Oranje", (0.65, 0.2, 0.03), 0.6),
    _row("Container_Grijs", (0.35, 0.36, 0.37), 0.6),
    _row("Container_Wit", (0.75, 0.75, 0.72), 0.6),
    _row("Container_Geel", (0.7, 0.5, 0.05), 0.6),
    _row("Container_Bruin", (0.2, 0.08, 0.05), 0.6),
    _row("Kraan_Blauw", (0.03, 0.1, 0.32), 0.5),
    _row("Kraan_Oranje", (0.75, 0.22, 0.03), 0.5),
    _row("Kraan_Groen", (0.06, 0.28, 0.14), 0.5),
    _row("Kraan_Geel", (0.8, 0.58, 0.04), 0.5),
    _row("Kraan_Rood", (0.5, 0.05, 0.04), 0.5),
    _row("Kraan_Huis", (0.72, 0.73, 0.74), 0.5),
    _row("Kraan_Kabel", (0.05, 0.05, 0.06), 0.5),
)
_BY_NAME = {row.name: row for row in ROWS}


def material(name: str) -> Material:
    """The row called `name`; a name not in the table is an error."""
    try:
        return _BY_NAME[name]
    except KeyError:
        raise KeyError(f"material {name!r} is not in the material table, src/materials.py") from None


# The photographs: the aerial, the 8 cm roof photo pages and the street photo
# wall pages. They show the place itself, so no row describes them. A `*`
# ends the fixed start of a name.
PHOTOS = ("M_aerial", "M_roof", "M_roof_*", "M_photo_wall_*")

# What is still drawn on an atlas of its own, and why it stays one. (Water
# has no atlas on this base: it is `Water`, a row.)
ATLASES: dict[str, str] = {
    "M_furniture": "the builders' patch atlas: Blender swaps every patch for its M_kit_ row",
    "M_fence": "a palisade from top rail to bottom rail, scaled to each fence: no true size",
    "M_signs": "sign faces are artwork, one face per sign",
    "M_traffic": "traffic-light heads, sign plates and road paint are artwork",
    "M_traffic_symbols": "road symbols are artwork, cut out",
    "M_rail": "ballast with the sleepers drawn in, and rail steel: 63,000 sleepers cost nothing",
    "M_tree": "stand-in crowns and trunks: Unity places the owner's trees",
}


__all__ = [
    "ATLASES", "KINDS", "Material", "PHOTOS", "ROWS", "linear_to_srgb", "material",
    "srgb", "srgb8", "srgb_to_linear",
]
