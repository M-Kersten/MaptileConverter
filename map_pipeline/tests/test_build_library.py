"""Tests of tools/build_library.py: the material library, built offline from a
cache of tiny maps."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from src import http_util
from src.materials import TABLE
from tests.helpers import REPO_ROOT

_SPEC = importlib.util.spec_from_file_location("build_library", REPO_ROOT / "tools" / "build_library.py")
TOOL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(TOOL)

# The Poly Haven sets of the table, in the order the table names them.
FETCHED = list(dict.fromkeys(r.texture for r in TABLE if r.texture and r.texture not in TOOL.DRAWN))
# An arm map with every channel different, so a swap shows.
ARM = np.array([[[10, 200, 0], [60, 120, 255]], [[255, 0, 30], [128, 64, 7]]], dtype=np.uint8)


def _fill_cache(cache: Path) -> dict:
    """Every Poly Haven set of the table as 2 px maps under the names the
    fetcher keeps, and a catalogue that lists them at the table's sizes. The
    arm maps are PNG, so their values come through exactly."""
    index = {}
    for n, set_id in enumerate(FETCHED):
        size_m = next(r.size_m for r in TABLE if r.texture == set_id)
        Image.new("RGB", (2, 2), (n, 100, 80)).save(cache / f"{set_id}_1k.jpg")
        Image.new("RGB", (2, 2), (128, 128, 255)).save(cache / f"{set_id}_nor_gl_1k.jpg")
        Image.fromarray(ARM, "RGB").save(cache / f"{set_id}_arm_1k.png")
        index[set_id] = {"name": f"Set {n}", "authors": {f"Author {n}": "All"},
                         "dimensions": [size_m * 1000.0] * 2, "categories": [], "tags": []}
    (cache / "assets.json").write_text(json.dumps(index), encoding="utf-8")
    return index


@contextlib.contextmanager
def _offline():
    with mock.patch.object(http_util, "OFFLINE", True):
        yield


class TestMask(unittest.TestCase):
    def test_arm_is_repacked_as_unitys_mask(self):
        """arm is occlusion, roughness, metallic; the mask is metallic,
        occlusion, nothing, smoothness."""
        mask = TOOL.mask_from_arm(ARM)
        self.assertEqual(mask.shape, (2, 2, 4))
        self.assertEqual(mask.dtype, np.uint8)
        np.testing.assert_array_equal(mask[..., 0], ARM[..., 2])
        np.testing.assert_array_equal(mask[..., 1], ARM[..., 0])
        np.testing.assert_array_equal(mask[..., 2], 0)
        np.testing.assert_array_equal(mask[..., 3], 255 - ARM[..., 1])


class TestBuild(unittest.TestCase):
    """The whole table built offline from the tiny cache: nothing is fetched."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.cache, cls.out = root / "cache", root / "library"
        cls.cache.mkdir()
        cls.index = _fill_cache(cls.cache)
        (cls.out / "textures").mkdir(parents=True)
        (cls.out / "textures" / "dropped_set_albedo.jpg").write_bytes(b"old")
        with _offline():
            cls.summary = TOOL.build(cls.out, cls.cache, "1k")
        cls.document = json.loads((cls.out / "materials.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_materials_json_is_the_table(self):
        self.assertEqual(self.document["contract"], 1)
        self.assertEqual(self.document["resolution"], "1k")
        entries = self.document["materials"]
        self.assertEqual([e["name"] for e in entries], [row.name for row in TABLE])
        for row, entry in zip(TABLE, entries):
            with self.subTest(row.name):
                for field, value in row._asdict().items():
                    self.assertEqual(entry[field], list(value) if isinstance(value, tuple) else value)

    def test_every_set_has_its_three_files_and_a_plain_row_none(self):
        for entry in self.document["materials"]:
            with self.subTest(entry["name"]):
                files = [entry[k] for k in ("albedo", "normal", "mask")]
                if not entry["texture"]:
                    self.assertEqual(files, ["", "", ""])
                    continue
                for name in files:
                    self.assertTrue((self.out / name).is_file(), name)
                self.assertTrue(entry["normal"].endswith("_normal.png"))
                with Image.open(self.out / entry["mask"]) as mask:
                    self.assertEqual(mask.mode, "RGBA")
        sets = {e["texture"] for e in self.document["materials"] if e["texture"]}
        self.assertEqual(self.summary["sets"], len(sets))
        self.assertEqual(self.summary["files"], 3 * len(sets) + 2)
        self.assertEqual(len(list((self.out / "textures").iterdir())), 3 * len(sets))

    def test_a_poly_haven_set_keeps_its_albedo_and_repacks_its_arm(self):
        """The albedo as served, tint left to materials.json; the mask from arm."""
        set_id = FETCHED[0]
        self.assertEqual((self.out / "textures" / f"{set_id}_albedo.jpg").read_bytes(),
                         (self.cache / f"{set_id}_1k.jpg").read_bytes())
        with Image.open(self.out / "textures" / f"{set_id}_mask.png") as mask:
            np.testing.assert_array_equal(np.asarray(mask), TOOL.mask_from_arm(ARM))
        with Image.open(self.out / "textures" / f"{set_id}_normal.png") as normal:
            self.assertEqual((normal.mode, normal.size), ("RGB", (2, 2)))

    def test_a_drawn_set_wears_its_rows_look(self):
        def everywhere(name, value):
            with Image.open(self.out / "textures" / name) as image:
                pixels = np.asarray(image)
            self.assertEqual(pixels.shape[:2], (1024, 1024))
            self.assertTrue((pixels[..., :len(value)] == value).all(), name)
            return pixels

        for set_id in TOOL.DRAWN:
            row = next(r for r in TABLE if r.texture == set_id)
            with self.subTest(set_id):
                # The colour fills the holes too: one colour, the row's.
                albedo = everywhere(f"{set_id}_albedo.png", [TOOL._srgb8(c) for c in row.rgb])
                self.assertEqual(albedo.shape[2], 4)
                np.testing.assert_array_equal(
                    albedo[..., 3], np.round(TOOL.draw_pattern(set_id, 1024, row.size_m) * 255))
                everywhere(f"{set_id}_mask.png",
                           [round(row.metallic * 255), 255, 0, round(row.smoothness * 255)])
                everywhere(f"{set_id}_normal.png", [128, 128, 255])

    def test_a_set_the_table_no_longer_names_is_removed(self):
        self.assertFalse((self.out / "textures" / "dropped_set_albedo.jpg").exists())

    def test_the_attribution_names_each_set_and_its_authors(self):
        text = (self.out / "ATTRIBUTION.txt").read_text(encoding="utf-8")
        for set_id in FETCHED:
            self.assertIn(f"{set_id}: {self.index[set_id]['name']}, by "
                          f"{next(iter(self.index[set_id]['authors']))}.", text)
        for set_id in TOOL.DRAWN:
            self.assertIn(set_id, text)

    def test_sizes_that_agree_with_the_catalogue_pass_and_others_are_named(self):
        self.assertEqual(self.summary["warnings"], [])
        index = json.loads(json.dumps(self.index))
        row = next(r for r in TABLE if r.texture == FETCHED[1])
        index[FETCHED[1]]["dimensions"] = [row.size_m * 1100.0] * 2
        del index[FETCHED[2]]
        warnings = TOOL._size_warnings(index)
        self.assertTrue(any(w.startswith(f"{row.name}: size_m") for w in warnings), warnings)
        self.assertTrue(any(FETCHED[2] in w and "not in the catalogue" in w for w in warnings))


class TestOffline(unittest.TestCase):
    def test_offline_stops_at_the_first_missing_file_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache, out = Path(tmp) / "cache", Path(tmp) / "library"
            cache.mkdir()
            with _offline(), self.assertRaises(SystemExit) as stop:
                TOOL.build(out, cache, "1k")
            self.assertIn("assets.json", str(stop.exception))
            _fill_cache(cache)
            (cache / f"{FETCHED[0]}_nor_gl_1k.jpg").unlink()
            with _offline(), self.assertRaises(SystemExit) as stop:
                TOOL.build(out, cache, "1k")
            self.assertIn(f"{FETCHED[0]}_nor_gl_1k.jpg is not there", str(stop.exception))
            self.assertFalse(out.exists())


class TestList(unittest.TestCase):
    INDEX = {
        "wild_grass": {"name": "Wild Grass", "categories": ["terrain", "natural"],
                       "tags": ["green", "Lawn"], "dimensions": [2500.0, 1250.0]},
        "red_brick": {"name": "Red Brick", "categories": ["brick", "wall"],
                      "tags": ["red"], "dimensions": [1999.99, 1999.99]},
        "clean_asphalt": {"name": "Clean Asphalt", "categories": ["asphalt"],
                          "tags": ["road"], "dimensions": [2100.0, 2100.0]},
    }

    def test_a_word_is_found_in_id_name_categories_or_tags(self):
        self.assertEqual(TOOL.list_sets("nothing", self.INDEX), [])
        for word, found in (("brick", "red_brick"), ("lawn", "wild_grass"), ("WALL", "red_brick"),
                            ("clean asph", "clean_asphalt"), ("_grass", "wild_grass")):
            with self.subTest(word):
                lines = TOOL.list_sets(word, self.INDEX)
                self.assertEqual([line.split()[0] for line in lines], [found])

    def test_a_line_gives_id_size_in_metres_and_categories(self):
        lines = TOOL.list_sets("a", self.INDEX)
        self.assertEqual([line.split()[0] for line in lines], sorted(self.INDEX))
        self.assertRegex(lines[1], r"^red_brick\s+2 m  brick, wall$")
        self.assertRegex(lines[2], r"^wild_grass\s+2.5 x 1.25 m  terrain, natural$")

    def test_the_command_reads_the_cached_catalogue(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "assets.json").write_text(json.dumps(self.INDEX), encoding="utf-8")
            printed = io.StringIO()
            # basicConfig would leave a handler on the root logger for every later test.
            with mock.patch.object(TOOL, "CACHE", Path(tmp)), _offline(), \
                    mock.patch("logging.basicConfig"), contextlib.redirect_stdout(printed):
                self.assertEqual(TOOL.main(["--list", "brick", "--offline"]), 0)
        self.assertEqual(printed.getvalue().split()[0], "red_brick")


class TestDrawn(unittest.TestCase):
    """The two cutouts at the table's sizes."""

    def _alpha(self, set_id, px=1024):
        return TOOL.draw_pattern(set_id, px, next(r.size_m for r in TABLE if r.texture == set_id))

    def test_the_mesh_and_the_bars_leave_most_of_the_tile_open(self):
        # 3 mm wire 50 mm apart both ways covers 1 - (47/50)^2 = 11.6 %; 20 mm
        # bars every 120 mm cover 16.7 %.
        for set_id, expected in (("hek_gaas", 0.116), ("hek_spijlen", 0.167)):
            with self.subTest(set_id):
                alpha = self._alpha(set_id)
                self.assertTrue(0.05 < alpha.mean() < 0.3, alpha.mean())
                self.assertAlmostEqual(alpha.mean(), expected, delta=0.01)
                self.assertGreater(np.mean((alpha == 0.0) | (alpha == 1.0)), 0.9)

    def test_wires_and_bars_stand_at_their_real_spacing(self):
        """Counted along a row the pattern crosses: wires 50 mm apart cross
        a row every sqrt(2) * 50 mm per family, bars every 120 mm."""
        for set_id, spacing_m in (("hek_gaas", 0.05 * np.sqrt(2.0) / 2.0), ("hek_spijlen", 0.12)):
            size_m = next(r.size_m for r in TABLE if r.texture == set_id)
            row = self._alpha(set_id)[50] > 0.5
            crossings = np.count_nonzero(row & ~np.roll(row, 1))
            with self.subTest(set_id):
                self.assertAlmostEqual(size_m / crossings, spacing_m, delta=0.03 * spacing_m)

    def test_a_tile_meets_the_next_without_a_seam(self):
        """Two tiles side by side are the pattern drawn over twice the area."""
        for set_id in TOOL.DRAWN:
            size_m = next(r.size_m for r in TABLE if r.texture == set_id)
            with self.subTest(set_id):
                tile = TOOL.draw_pattern(set_id, 256, size_m)
                twice = TOOL.draw_pattern(set_id, 512, 2.0 * size_m)
                np.testing.assert_allclose(np.tile(tile, (2, 2)), twice, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
