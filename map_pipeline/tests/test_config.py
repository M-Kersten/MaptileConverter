"""Tests for src/config.py."""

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

    def test_a_curb_material_outside_the_table_is_refused_before_the_build(self):
        area = {
            "name": "curb",
            "bbox": {"crs": "EPSG:28992", "xmin": 136000, "ymin": 455000,
                     "xmax": 137000, "ymax": 456000},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curb.json"
            path.write_text(json.dumps({**area, "layered": {"curb": {"curb_material": "Graniet"}}}))
            with self.assertRaisesRegex(ValueError, "curb_material.*Graniet"):
                load_config(path)
            path.write_text(json.dumps({**area, "layered": {"curb": {"walkway_material": "Klinkers_Grijs"}}}))
            self.assertEqual(load_config(path).layered["curb"]["walkway_material"], "Klinkers_Grijs")

    def test_a_landmark_must_be_a_bag_pand_id(self):
        """Sixteen digits, as a string: a number loses the leading zero of
        every Amsterdam id, and a short one matches no building."""
        area = {
            "name": "landmarks",
            "bbox": {"crs": "EPSG:28992", "xmin": 136000, "ymin": 455000,
                     "xmax": 137000, "ymax": 456000},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "landmarks.json"
            for bad in (["0344100000021385", "034410000002138"], [344100000021385],
                        "0344100000021385", ["NL.IMBAG.Pand.0344100000021385"]):
                path.write_text(json.dumps({**area, "buildings": {"landmarks": bad}}))
                with self.subTest(landmarks=bad), self.assertRaisesRegex(ValueError, "landmarks"):
                    load_config(path)
            path.write_text(json.dumps({**area, "buildings": {"landmarks": ["0344100000021385"]}}))
            self.assertEqual(load_config(path).buildings["landmarks"], ["0344100000021385"])
        self.assertEqual(load_config(REPO_ROOT / "config.json").buildings["landmarks"], [])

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

    def test_the_ground_is_the_modellers(self):
        """Water fetched (for the ditches) and object names prefixed after
        the area."""
        config = self._load({"name": "hazeldonk_west", "bbox": self.BBOX})
        self.assertTrue(config.surfaces["water"])
        self.assertEqual(config.layered["prefix"], "Hazeldonk_West")
        self.assertNotIn("style", config.as_dict())

    def test_a_survey_config_loads_and_builds_the_layered_ground(self):
        """The survey style and the other ground layouts are retired. A file
        that still asks for them loads, says what replaced each setting, and
        gets the one ground there is."""
        raw = {"name": "x", "bbox": self.BBOX, "style": "survey",
               "layered": {"mesher": "triangles"},
               "terrain": {"feature_edges": ["water"]},
               "surfaces": {"road_geometry": True, "water_depth_m": 2.0}}
        with self.assertLogs("src.config", level="WARNING") as logs:
            config = self._load(raw)
        said = " ".join(logs.output)
        for key in ("style", "layered.mesher", "terrain.feature_edges",
                    "surfaces.road_geometry", "surfaces.water_depth_m"):
            self.assertIn(f"{key} no longer does anything", said)
        plain = self._load({"name": "x", "bbox": self.BBOX})
        self.assertNotIn("style", config.as_dict())
        self.assertEqual(
            {k: v for k, v in config.layered.items() if k != "mesher"}, plain.layered
        )

    def test_the_layered_settings_are_checked(self):
        base = {"name": "x", "bbox": self.BBOX}
        for bad in ({"tolerance_m": 0}, {"outline_m": -0.1}, {"square_m": 0},
                    {"curb": {"height_offset_curb_m": 0.2}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self._load({**base, "layered": bad})
        # The zones and the lifts went with the terrain under the layers, and
        # the cars and boats with the whole of their section: a file that
        # still sets them loads, and says so.
        with self.assertLogs("src.config", level="WARNING") as logs:
            config = self._load({**base, "layered": {"focus_m": 100.0, "road_lift_m": 0.05},
                                 "vehicles": {"cars": True}})
        said = " ".join(logs.output)
        self.assertIn("layered.focus_m no longer does anything", said)
        self.assertIn("layered.road_lift_m no longer does anything", said)
        self.assertIn("vehicles no longer does anything", said)
        config = self._load({**base, "layered": {"prefix": " Tankstation ",
                                                 "tolerance_m": "0.25"}})
        self.assertEqual(config.layered["prefix"], "Tankstation")
        self.assertEqual(config.layered["tolerance_m"], 0.25)
        self.assertEqual(config.layered["curb"]["height_m"], 0.15)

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
