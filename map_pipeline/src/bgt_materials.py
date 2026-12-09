"""What the BGT's surfaces are drawn in: a layer of the ground and a material
of the table for every road, verge, island, lawn, yard and bank polygon.

The BGT says what a surface is for (`functie`) and what it is made of
(`fysiek_voorkomen`, finer in `plus_fysiek_voorkomen`). The finest word
decides the material (`WORD_MATERIALS`), the use the layer the modellers
grab it by (`layered`). Where it says only that a surface is paved, the use
decides which paving (`COLLECTIONS`). A yard it leaves open: the photo
tells a garden from a paved one (`yards`).
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np

from .layered import GRASS, GREEN, MOTORWAY, ROAD, TERRAIN, WALKWAY, GroundArea

LOG = logging.getLogger(__name__)

# What the BGT's words for a surface are drawn in. The finest word decides:
# plus_fysiek_voorkomen, then fysiek_voorkomen (a water part's type). Read
# off the four golden areas and the BGT's lists.
WORD_MATERIALS = {
    "asfalt": "Asfalt", "cementbeton": "Beton", "kunststof": "Verharding",
    "gebakken klinkers": "Bakstenen", "sierbestrating": "Bakstenen",
    "betonstraatstenen": "Klinkers_Grijs", "tegels": "Beton_Geel",
    "beton element": "Beton_Geel",
    "half verhard": "Grind", "grasklinkers": "Grind", "grind": "Grind", "gravel": "Grind",
    "puin": "Grind", "schelpen": "Grind",
    "onverhard": "Aarde", "zand": "Zand", "boomschors": "Beplanting",
    "erf": None,  # a yard: garden or paving, as the photo has it (`YARD_MATERIAL_NAMES`)
    "groenvoorziening": "Gras", "gras- en kruidachtigen": "Gras", "grasland overig": "Gras",
    "grasland agrarisch": "Gras", "fruitteelt": "Gras", "moeras": "Gras",
    "rietland": "Gras", "kwelder": "Gras", "oever, slootkant": "Gras",
    "planten": "Beplanting", "heesters": "Beplanting", "bodembedekkers": "Beplanting",
    "struikrozen": "Beplanting", "struiken": "Beplanting",
    "bosplantsoen": "Bosgrond", "loofbos": "Bosgrond", "naaldbos": "Bosgrond",
    "gemengd bos": "Bosgrond", "houtwal": "Bosgrond", "heide": "Bosgrond",
    "bouwland": "Aarde", "boomteelt": "Aarde", "slik": "Aarde", "duin": "Zand",
}
# What each collection's paved polygons are drawn on, and the paving where
# the BGT says only closed or open: a street asphalt or concrete pavers, a
# forecourt or a hard verge other paving or pavers, a footpath or a traffic
# island (`WALKWAY_WORDS`) asphalt or tiles.
COLLECTIONS = {
    "wegdeel": (ROAD, "Asfalt", "Klinkers_Grijs"),
    "ondersteunendwegdeel": (ROAD, "Verharding", "Klinkers_Grijs"),
    "onbegroeidterreindeel": (ROAD, "Verharding", "Klinkers_Grijs"),
    "begroeidterreindeel": (GRASS, "Verharding", "Klinkers_Grijs"),
    "ondersteunendwaterdeel": (GRASS, "Verharding", "Klinkers_Grijs"),
}
WALKWAY_WORDS = ("voetpad", "voetgangersgebied", "verkeerseiland")
# A yard is a garden or paved, which the BGT does not say, and the photo was
# flown before the leaves: no greener than paving. A garden is darker than
# the streets round it -- soil, shrubs, shade -- where a paved yard is as
# light; the golden areas' yards read 0.6 to 0.75 of their streets'
# brightness in the housing, 0.9 and up at the industrial estate.
YARD_MATERIAL_NAMES = ("Gras", "Klinkers_Grijs")  # garden, paved
GARDEN_BRIGHTNESS = 0.8


def classify(collection: str, properties: dict, unknown=None) -> tuple[int, str] | None:
    """``(layer, material)`` for one BGT polygon; None leaves it to the terrain.

    The motorway is apart because the modellers keep it apart. Footpaths and
    paved traffic islands are walkways: the curb generator raises them. Green
    traffic islands start as grass and become islands when paving surrounds
    them (`ISLAND_SHARE`). Paving that is no road -- a forecourt, a hard verge
    -- is laid flat with the roads, without kerbs. What is not paved -- a
    yard, gravel, sand, a track -- is the terrain's, in its own material.
    The material is the finest word the BGT gives (`WORD_MATERIALS`); a word
    it has not got is counted into `unknown` and drawn as the use's paving.
    """
    functie = str(properties.get("functie") or "").strip().lower()
    physical = str(properties.get("fysiek_voorkomen") or properties.get("type") or "")
    physical = physical.strip().lower()
    plus = str(properties.get("plus_fysiek_voorkomen") or "").strip().lower()
    if collection not in COLLECTIONS:
        return None
    layer, closed, open_ = COLLECTIONS[collection]
    if any(word in functie for word in WALKWAY_WORDS):
        layer, closed, open_ = WALKWAY, "Asfalt", "Beton_Geel"
    elif "autosnelweg" in functie or "autoweg" in functie:
        layer = MOTORWAY
    if physical in ("gesloten verharding", "open verharding"):
        default = closed if physical == "gesloten verharding" else open_
    elif physical in WORD_MATERIALS:
        default = WORD_MATERIALS[physical]
        # Not paving: green is grass, anything else the terrain's own.
        if collection != "wegdeel" and default in GREEN:
            layer = GRASS
        elif layer != GRASS:
            layer = TERRAIN
    else:
        default = closed
        if unknown is not None:
            unknown[(collection, physical)] += 1
    material = WORD_MATERIALS.get(plus, default) if plus else default
    if plus and plus not in WORD_MATERIALS and unknown is not None:
        unknown[(collection, plus)] += 1
    if "fietspad" in functie and layer == ROAD:
        material = "Fietspad"  # a cycle path is red, whatever it is made of
    return layer, material


def yards(areas: list[GroundArea], bbox, photo_path: Path) -> list[GroundArea]:
    """The areas with each yard a garden or paved, as the photo has it: its
    median brightness against the streets' (`GARDEN_BRIGHTNESS`)."""
    import shapely
    from PIL import Image

    garden, paved = YARD_MATERIAL_NAMES
    if not Path(photo_path).is_file():
        LOG.warning("yards: no photo to tell gardens from paving; all paved")
        return [replace(a, material=a.material or paved) for a in areas]
    photo = np.asarray(Image.open(photo_path).convert("RGB")).max(axis=-1)
    step = (bbox.xmax - bbox.xmin) / photo.shape[1]

    def light(area, every):
        polygon = shapely.Polygon(area.rings[0], area.rings[1:])
        x0, y0, x1, y1 = polygon.bounds
        x, y = np.meshgrid(np.arange(x0, x1, every * step), np.arange(y0, y1, every * step))
        inside = shapely.contains_xy(polygon, x, y)
        col = np.clip(((x[inside] - bbox.xmin) / step).astype(int), 0, photo.shape[1] - 1)
        row = np.clip(((bbox.ymax - y[inside]) / step).astype(int), 0, photo.shape[0] - 1)
        return photo[row, col]

    streets = [light(a, 4) for a in areas if a.layer in (ROAD, MOTORWAY) and a.level == 0]
    street = float(np.median(np.concatenate(streets))) if streets else 255.0
    out, gardens = [], 0
    for area in areas:
        if area.material is None:
            seen = light(area, 2)
            dark = bool(len(seen)) and float(np.median(seen)) < GARDEN_BRIGHTNESS * street
            gardens += dark
            area = replace(area, material=garden if dark else paved)
        out.append(area)
    LOG.info("yards: %d gardens and %d paved, from the photo", gardens,
             sum(a.material is None for a in areas) - gardens)
    return out
