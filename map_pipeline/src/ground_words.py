"""What the layered ground draws each BGT polygon as: its layer and its material.

The BGT says what a surface is for (`functie`) and what it is made of
(`fysiek_voorkomen`, and finer `plus_fysiek_voorkomen`); these tables and
`classify` turn that into one of the layered ground's layers
(`src/layered.py`) and a row of the material table. Every word the golden
areas hold maps to a photographed material: paving to what it is paved with,
green ground to what grows there, unpaved ground to what it is. Only where the
BGT names nothing does the terrain keep the aerial.
"""

from __future__ import annotations

from .layered import GRASS, MOTORWAY, ROAD, TERRAIN, WALKWAY, is_stair


# What a BGT surface is paved with, by its `plus_fysiek_voorkomen` (matched by
# substring: "gebakken klinkers", "betonstraatstenen") and failing that its
# `fysiek_voorkomen`. Over the Ganzenmarkt in Utrecht 116 of 153 road parts
# say which; in Bourtange 73 of 73.
PAVING_WORDS: tuple[tuple[str, str], ...] = (
    ("klinker", "Bakstenen"),
    ("sierbestrating", "Sierbestrating"),
    ("natuursteen", "Sierbestrating"),
    ("betonstraatst", "Betonstenen"),  # -steen, -stenen
    ("grasbeton", "Betonstenen"),
    ("tegel", "Tegels"),
    ("asfalt", "Asfalt"),
    ("beton", "Verharding"),
    ("grind", "Grind"),
    ("schelpen", "Grind"),
    ("puin", "Grind"),
    ("half verhard", "Grind"),
)

# What the BGT's green ground is (`begroeidterreindeel`, and a green verge or
# island), by its `plus_fysiek_voorkomen` and failing that its
# `fysiek_voorkomen`, matched by substring: a wood is its forest floor, a bed
# of shrubs or plants its mulch, ploughed land its soil, a dune its sand.
# Anything else -- "groenvoorziening", "grasland", "gras- en kruidachtigen" --
# is lawn.
GREEN_WORDS: tuple[tuple[str, str], ...] = (
    ("gras", "Gras"),
    ("bos", "Bosgrond"),  # loofbos, naaldbos, gemengd bos, bosplantsoen
    ("houtwal", "Bosgrond"),
    ("heester", "Beplanting"),
    ("planten", "Beplanting"),
    ("struik", "Beplanting"),  # struiken, struikrozen
    ("bodembedekker", "Beplanting"),
    ("bouwland", "Aarde"),
    ("duin", "Zand"),
)

# What the BGT's unpaved ground is (`onbegroeidterreindeel` and the rest that
# is neither paved nor green), by the same words: the yards it draws round
# every house and shed ("erf") are their own material, since nothing says
# what they are paved with; anything else unpaved is bare soil.
UNPAVED_WORDS: tuple[tuple[str, str], ...] = (
    ("zand", "Zand"),
    ("boomschors", "Beplanting"),
    ("erf", "Erf"),
)


def paving_material(physical: str, plus: str, default: str) -> str:
    """What a surface is paved with, from the BGT's words for it."""
    for token, material in PAVING_WORDS:
        if token in plus:
            return material
    if "half verhard" in physical:
        return "Grind"
    return default


def _by_words(words: tuple[tuple[str, str], ...], physical: str, plus: str, default: str) -> str:
    """The material of the first of `words` in `plus`, else in `physical`."""
    for said in (plus, physical):
        for token, material in words:
            if token in said:
                return material
    return default


def green_material(physical: str, plus: str) -> str:
    """What grows on a stretch of the BGT's green ground (`GREEN_WORDS`)."""
    return _by_words(GREEN_WORDS, physical, plus, "Gras")


def unpaved_material(physical: str, plus: str) -> str:
    """What a stretch of the BGT's unpaved ground is (`UNPAVED_WORDS`)."""
    return _by_words(UNPAVED_WORDS, physical, plus, "Aarde")


def classify(collection: str, properties: dict) -> tuple[int, str] | None:
    """``(layer, material)`` for one BGT polygon; None leaves it to the terrain.

    The motorway is apart because the modellers keep it apart. Footpaths and
    paved traffic islands are walkways: the curb generator raises them. Green
    traffic islands start as grass and become islands when paving surrounds
    them (`layered.ISLAND_SHARE`). Paving that is no road -- a forecourt, a hard verge
    -- is laid flat without kerbs. Each takes the material the BGT says it is
    paved with (`paving_material`). Green ground is the grass layer, in what
    grows there (`green_material`). Yards, bare soil and sand are terrain, in
    what they are (`unpaved_material`); only what the BGT names nothing is
    left to the terrain and its aerial.

    A flight of steps ("voetpad op trap") is laid flat as road, under the
    steps the barriers stage stands on it: a kerb round a stair is no kerb.
    """
    from .surfaces import CLASS_CYCLE, CLASS_FOOTPATH, road_class

    functie = str(properties.get("functie") or "").strip().lower()
    physical = str(properties.get("fysiek_voorkomen") or "").strip().lower()
    plus = str(properties.get("plus_fysiek_voorkomen") or "").strip().lower()
    paved = "verhard" in physical and "onverhard" not in physical
    green = "groen" in physical or "gras" in plus or "begroeid" in physical

    if collection == "wegdeel":
        if "rijbaan" in functie and ("autosnelweg" in functie or "autoweg" in functie):
            return MOTORWAY, "Asfalt"
        if is_stair(functie):
            return ROAD, paving_material(physical, plus, "Verharding")
        if "onverhard" in physical:
            # A path or a track in the sand or the mud: no kerb, no paving.
            return TERRAIN, unpaved_material(physical, plus)
        code = road_class(functie, plus or physical)
        if code == CLASS_FOOTPATH:
            closed = "gesloten" in physical
            return WALKWAY, paving_material(physical, plus, "Verharding" if closed else "Beton_Geel")
        if code == CLASS_CYCLE:
            material = paving_material(physical, plus, "Fietspad")
            # A cycle path in brick is brick; in asphalt it is red asphalt.
            return ROAD, ("Fietspad" if material in ("Asfalt", "Verharding") else material)
        # Open paving is laid in elements, and asphalt is closed paving by
        # definition: an open carriageway the BGT says no more of is brick,
        # which is what most of them are.
        material = paving_material(physical, plus, "Bakstenen" if "open" in physical else "Asfalt")
        if material in ("Verharding", "Beton_Geel"):
            material = "Asfalt"
        return ROAD, material
    if collection == "ondersteunendwegdeel":
        if "verkeerseiland" in functie:
            return (
                (WALKWAY, paving_material(physical, plus, "Beton_Geel")) if paved
                else (GRASS, green_material(physical, plus))
            )
        if green:
            return GRASS, green_material(physical, plus)
        if paved:
            return ROAD, paving_material(physical, plus, "Verharding")
        return TERRAIN, unpaved_material(physical, plus)
    if collection == "begroeidterreindeel":
        return GRASS, green_material(physical, plus)
    if collection == "ondersteunendwaterdeel":
        # The banks of ditches and canals ("oever, slootkant"), grown over; a
        # mud flat ("slik") is bare.
        kind = str(properties.get("type") or "").lower()
        return (TERRAIN, "Aarde") if "slik" in kind else (GRASS, "Gras")
    if collection == "onbegroeidterreindeel":
        if not paved:
            return TERRAIN, unpaved_material(physical, plus)
        # A forecourt in open paving is pavers; in closed paving, concrete.
        return ROAD, paving_material(physical, plus, "Betonstenen" if "open" in physical else "Verharding")
    return None


__all__ = [
    "GREEN_WORDS",
    "PAVING_WORDS",
    "UNPAVED_WORDS",
    "classify",
    "green_material",
    "paving_material",
    "unpaved_material",
]
