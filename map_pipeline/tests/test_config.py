"""Tests of src/config.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.config import load_config
from tests.helpers import REPO_ROOT


class TestConfig(unittest.TestCase):
    def test_shipped_config_loads(self):
        config = load_config(REPO_ROOT / "config.json")
        self.assertEqual(config.bbox.width, 1000.0)
        self.assertEqual(config.geo.origin, (136500.0, 455500.0))
        self.assertEqual(config.warnings, [])
        self.assertEqual(config.terrain["grid_m"], 2.0)

    def test_an_old_config_still_loads_and_says_what_changed(self):
        """A config written for the adaptive terrain and the old road mesher
        loads, and every setting that now does nothing is named, with what
        took its place, rather than being ignored without a word."""
        old = {
            "name": "old",
            "bbox": {"crs": "EPSG:28992", "xmin": 136000, "ymin": 455000,
                     "xmax": 137000, "ymax": 456000},
            "terrain": {"mesh_vertices_per_side": 513, "quads": True,
                        "breaklines": ["roads"]},
            "surfaces": {"road_max_edge_m": 8.0},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.json"
            path.write_text(json.dumps(old))
            with self.assertLogs("src.config", level="WARNING"):
                config = load_config(path)
        said = " ".join(config.warnings)
        for key in ("terrain.mesh_vertices_per_side", "terrain.quads",
                    "terrain.breaklines", "surfaces.road_max_edge_m"):
            self.assertIn(key, said)
        self.assertIn("grid_m", said)
        self.assertEqual(config.terrain["grid_m"], 2.0)

    def test_a_detail_level_in_a_config_file_and_an_explicit_setting(self):
        """The level fills in; whatever the file also sets wins."""
        raw = {
            "name": "lvl",
            "bbox": {"crs": "EPSG:28992", "xmin": 136000, "ymin": 455000,
                     "xmax": 137000, "ymax": 456000},
            "detail": "draft",
            "terrain": {"grid_m": 3.0},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(raw))
            config = load_config(path)
        self.assertEqual(config.terrain["grid_m"], 3.0)
        self.assertEqual(config.aerial["size_px"], 2000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(dict(raw, detail="extreme")))
            with self.assertRaises(ValueError):
                load_config(path)

    def _load(self, raw: dict):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(raw))
            return load_config(path)

    BBOX = {"crs": "EPSG:28992", "xmin": 136000, "ymin": 455000,
            "xmax": 137000, "ymax": 456000}

    def test_the_default_style_is_the_modellers(self):
        """Layered unless asked: water fetched (for the ditches), no
        street-by-street road meshes, no parked cars, and object names
        prefixed after the area."""
        config = self._load({"name": "hazeldonk_west", "bbox": self.BBOX})
        self.assertEqual(config.style, "layered")
        self.assertTrue(config.surfaces["water"])
        self.assertFalse(config.surfaces["road_geometry"])
        self.assertEqual(config.terrain["feature_edges"], [])
        self.assertFalse(config.vehicles["cars"])
        self.assertEqual(config.layered["prefix"], "Hazeldonk_West")
        self.assertEqual(config.as_dict()["style"], "layered")
        survey = self._load({"name": "x", "bbox": self.BBOX, "style": "Survey"})
        self.assertEqual(survey.style, "survey")
        self.assertTrue(survey.surfaces["water"])
        self.assertTrue(survey.surfaces["road_geometry"])

    def test_a_style_preset_gives_way_except_where_it_cannot(self):
        """Cars can be asked for in the layered style; the survey style's road
        meshes cannot, since the layered ground makes its own roads, and the
        file is told so."""
        raw = {"name": "x", "bbox": self.BBOX, "vehicles": {"cars": True},
               "surfaces": {"road_geometry": True}}
        with self.assertLogs("src.config", level="WARNING") as logs:
            config = self._load(raw)
        self.assertTrue(config.vehicles["cars"])
        self.assertFalse(config.surfaces["road_geometry"])
        self.assertIn("surfaces.road_geometry", " ".join(logs.output))
        self.assertTrue(
            self._load({**raw, "style": "survey"}).surfaces["road_geometry"]
        )

    def test_the_layered_settings_are_checked(self):
        base = {"name": "x", "bbox": self.BBOX}
        with self.assertRaises(ValueError):
            self._load({**base, "style": "handmade"})
        for bad in ({"tolerance_m": 0}, {"outline_m": -0.1}, {"square_m": 0},
                    {"curb": {"height_offset_curb_m": 0.2}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self._load({**base, "layered": bad})
        # The zones and the lifts went with the terrain under the layers: a
        # file that still sets them loads, and says so.
        with self.assertLogs("src.config", level="WARNING") as logs:
            config = self._load({**base, "layered": {"focus_m": 100.0, "road_lift_m": 0.05}})
        said = " ".join(logs.output)
        self.assertIn("layered.focus_m no longer does anything", said)
        self.assertIn("layered.road_lift_m no longer does anything", said)
        config = self._load({**base, "layered": {"prefix": " Tankstation ",
                                                 "tolerance_m": "0.25"}})
        self.assertEqual(config.layered["prefix"], "Tankstation")
        self.assertEqual(config.layered["tolerance_m"], 0.25)
        self.assertEqual(config.layered["curb"]["height_m"], 0.15)

    def test_the_kerb_and_walkway_materials_are_rows_of_the_table(self):
        """A name src/materials.py does not hold stops the run as the config
        is read, with the key and the name, not halfway through Blender."""
        base = {"name": "x", "bbox": self.BBOX}
        config = self._load({**base, "layered": {"curb": {"walkway_material": "Klinkers_Grijs"}}})
        self.assertEqual(config.name, "x")
        self.assertEqual(config.layered["curb"]["walkway_material"], "Klinkers_Grijs")
        self.assertEqual(config.layered["curb"]["curb_material"], "Beton")
        for key, bad in (("curb_material", "Graniet"), ("curb_material", ""),
                         ("walkway_material", "M_aerial")):
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError) as caught:
                self._load({**base, "layered": {"curb": {key: bad}}})
            self.assertIn(f"layered.curb.{key} is {bad!r}", str(caught.exception))

    def test_an_area_name_makes_a_clean_prefix(self):
        from src.config import default_prefix

        self.assertEqual(default_prefix("hazeldonk_west"), "Hazeldonk_West")
        self.assertEqual(default_prefix("A12 knooppunt-Gouwe"), "A12_Knooppunt_Gouwe")
        self.assertEqual(default_prefix("café de Ĳssel/2"), "Cafe_De_IJssel2")
        self.assertEqual(default_prefix("__"), "Area")

    def test_defaults_fill_in_missing_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "minimal.json"
            path.write_text(
                json.dumps(
                    {
                        "name": "minimal",
                        "bbox": {
                            "crs": "EPSG:28992",
                            "xmin": 136000,
                            "ymin": 455000,
                            "xmax": 137000,
                            "ymax": 456000,
                        },
                    }
                )
            )
            config = load_config(path)
            self.assertEqual(config.aerial["size_px"], 4096)
            self.assertEqual(config.buildings["lod"], "2.2")
            self.assertEqual(config.terrain["ahn_model"], "DTM")

    def test_bad_ahn_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(
                json.dumps(
                    {
                        "name": "bad",
                        "bbox": {
                            "xmin": 136000,
                            "ymin": 455000,
                            "xmax": 137000,
                            "ymax": 456000,
                        },
                        "terrain": {"ahn_model": "LIDAR"},
                    }
                )
            )
            with self.assertRaises(ValueError):
                load_config(path)
