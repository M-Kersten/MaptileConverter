"""Tests for src/bgt_materials.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np


class TestBgtMaterials(unittest.TestCase):
    """Every BGT surface in a layer and a material of the table."""

    def test_the_bgt_is_read_the_way_the_modellers_draw_it(self):
        """Every surface in a material of its own, read from the finest word
        the BGT gives; what is not paved is the terrain's, not kerbed."""
        from src.bgt_materials import classify
        from src.layered import GRASS, MOTORWAY, ROAD, TERRAIN, WALKWAY

        road, path = {"functie": "rijbaan lokale weg"}, {"functie": "voetpad"}
        closed, open_ = {"fysiek_voorkomen": "gesloten verharding"}, {"fysiek_voorkomen": "open verharding"}
        cases = [
            ("wegdeel", {"functie": "rijbaan autosnelweg", **closed}, (MOTORWAY, "Asfalt")),
            ("wegdeel", {**road, **closed}, (ROAD, "Asfalt")),
            ("wegdeel", {**road, **open_}, (ROAD, "Klinkers_Grijs")),
            ("wegdeel", {**road, **open_, "plus_fysiek_voorkomen": "gebakken klinkers"},
             (ROAD, "Bakstenen")),
            ("wegdeel", {"functie": "parkeervlak", **open_,
                         "plus_fysiek_voorkomen": "betonstraatstenen"}, (ROAD, "Klinkers_Grijs")),
            ("wegdeel", {"functie": "fietspad", **open_,
                         "plus_fysiek_voorkomen": "gebakken klinkers"}, (ROAD, "Fietspad")),
            ("wegdeel", {**path, **open_}, (WALKWAY, "Beton_Geel")),
            ("wegdeel", {**path, **open_, "plus_fysiek_voorkomen": "tegels"},
             (WALKWAY, "Beton_Geel")),
            ("wegdeel", {"functie": "voetgangersgebied", **closed}, (WALKWAY, "Asfalt")),
            ("wegdeel", {**path, "fysiek_voorkomen": "half verhard"}, (TERRAIN, "Grind")),
            ("wegdeel", {"functie": "ruiterpad", "fysiek_voorkomen": "onverhard"},
             (TERRAIN, "Aarde")),
            ("ondersteunendwegdeel", {"functie": "verkeerseiland", **open_},
             (WALKWAY, "Beton_Geel")),
            ("ondersteunendwegdeel", {"functie": "verkeerseiland",
                                      "fysiek_voorkomen": "groenvoorziening"}, (GRASS, "Gras")),
            ("ondersteunendwegdeel", {"functie": "berm", "fysiek_voorkomen": "groenvoorziening",
                                      "plus_fysiek_voorkomen": "planten"}, (GRASS, "Beplanting")),
            ("ondersteunendwegdeel", {"functie": "berm", "fysiek_voorkomen": "half verhard"},
             (TERRAIN, "Grind")),
            ("begroeidterreindeel", {"fysiek_voorkomen": "grasland overig"}, (GRASS, "Gras")),
            ("begroeidterreindeel", {"fysiek_voorkomen": "loofbos"}, (GRASS, "Bosgrond")),
            ("onbegroeidterreindeel", closed, (ROAD, "Verharding")),
            ("onbegroeidterreindeel", {"fysiek_voorkomen": "erf"}, (TERRAIN, None)),
            ("onbegroeidterreindeel", {"fysiek_voorkomen": "onverhard",
                                       "plus_fysiek_voorkomen": "zand"}, (TERRAIN, "Zand")),
            ("ondersteunendwaterdeel", {"type": "oever, slootkant"}, (GRASS, "Gras")),
            ("waterdeel", {"type": "watergang"}, None),
        ]
        for collection, properties, want in cases:
            with self.subTest(collection=collection, properties=properties):
                self.assertEqual(classify(collection, properties), want)

    def test_a_word_the_table_has_not_got_is_counted(self):
        """Nothing falls through to a default unsaid: the stage logs these."""
        from collections import Counter

        from src.bgt_materials import COLLECTIONS, WORD_MATERIALS, classify
        from src.layered import MATERIAL_NAMES, ROAD
        from src.materials import material

        unknown = Counter()
        got = classify("wegdeel", {"functie": "rijbaan lokale weg",
                                   "fysiek_voorkomen": "open verharding",
                                   "plus_fysiek_voorkomen": "glas"}, unknown)
        self.assertEqual(got, (ROAD, "Klinkers_Grijs"))
        self.assertEqual(unknown, Counter({("wegdeel", "glas"): 1}))
        # And whatever it can say is a ground material of the table.
        named = {m for m in WORD_MATERIALS.values() if m} | {
            m for row in COLLECTIONS.values() for m in row[1:]}
        self.assertLessEqual(named, set(MATERIAL_NAMES))
        for name in MATERIAL_NAMES:
            material(name)

    def test_the_photo_tells_a_garden_from_a_paved_yard(self):
        """A yard as dark as soil and shrubs against the street beside it is
        a garden; one as light as the street is paved. No photo: paved."""
        from PIL import Image

        from src.geo import BBox
        from src.bgt_materials import yards
        from src.layered import GRASS, ROAD, TERRAIN, GroundArea
        from tests.helpers import _rect_ring

        bbox = BBox(0.0, 0.0, 40.0, 40.0)
        photo = np.full((160, 160, 3), 150, dtype=np.uint8)  # the street, 0.25 m a pixel
        photo[:80, :80] = 90  # north-west: dark
        areas = [
            GroundArea([_rect_ring(0, 0, 40, 10)], ROAD, "Asfalt"),
            GroundArea([_rect_ring(2, 22, 18, 38)], TERRAIN, None),
            GroundArea([_rect_ring(22, 22, 38, 38)], TERRAIN, None),
            GroundArea([_rect_ring(0, 12, 40, 20)], GRASS, "Gras"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aerial.png"
            Image.fromarray(photo).save(path)
            got = [a.material for a in yards(areas, bbox, path)]
            self.assertEqual(got, ["Asfalt", "Gras", "Klinkers_Grijs", "Gras"])
            missing = [a.material for a in yards(areas, bbox, Path(tmp) / "none.png")]
        self.assertEqual(missing, ["Asfalt", "Klinkers_Grijs", "Klinkers_Grijs", "Gras"])
        self.assertEqual([a.material for a in areas][1:3], [None, None], "the input is kept")


if __name__ == "__main__":
    unittest.main()
