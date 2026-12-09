"""Tests for tools/build_library.py: the material library Unity dresses the model with."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from src.materials import ROWS
from tests.helpers import REPO_ROOT, RUN_NETWORK


def _tool():
    spec = importlib.util.spec_from_file_location(
        "build_library", REPO_ROOT / "tools" / "build_library.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _tool()


class TestMaps(unittest.TestCase):

    def test_the_mask_puts_each_value_where_unity_reads_it(self):
        """Poly Haven's arm is occlusion, roughness, metallic; Unity's mask is
        metallic, occlusion, free, smoothness."""
        arm = np.zeros((2, 2, 3), dtype=np.uint8)
        arm[...] = (10, 200, 30)
        mask = tool.mask_from_arm(arm)
        self.assertEqual(mask.shape, (2, 2, 4))
        np.testing.assert_array_equal(mask[0, 0], (30, 10, 0, 55))

    def test_a_drawn_normal_map_has_green_up(self):
        """OpenGL convention: a surface rising towards the top of the picture
        faces down, so its green is below the middle."""
        rising = np.repeat(np.linspace(1.0, 0.0, 8)[:, None], 8, axis=1)  # row 0 on top
        normal = tool._normal_from_height(rising, 1.0)
        self.assertLess(int(normal[4, 4, 1]), 128)
        self.assertEqual(int(normal[4, 4, 0]), 128)

    def test_a_drawn_cutout_has_holes_and_repeats(self):
        for slug, draw in tool.DRAWN.items():
            size_m = next(row.size_m for row in ROWS if row.texture == slug)
            with self.subTest(set=slug):
                albedo, normal, mask = draw(512, size_m)
                alpha = albedo[..., 3]
                self.assertEqual(alpha.min(), 0, "no hole to see through")
                self.assertEqual(alpha.max(), 255, "nothing solid")
                self.assertEqual(normal.shape, (512, 512, 3))
                self.assertEqual(mask.shape, (512, 512, 4))
                # Twice the size at twice the pixels: its corner is the tile,
                # which is what a tile that repeats without a seam means.
                double, _, _ = draw(1024, 2 * size_m)
                difference = np.abs(double[:512, :512, 3].astype(int) - alpha)
                self.assertLessEqual(difference.max(), 1)


class TestLibrary(unittest.TestCase):

    def test_the_library_holds_every_row_and_every_file_it_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / "source"
            source.mkdir()
            maps = {}
            for map_name, colour in (("Diffuse", (120, 80, 60)), ("nor_gl", (128, 128, 255)),
                                     ("arm", (255, 180, 0))):
                maps[map_name] = source / f"{map_name}.jpg"
                Image.new("RGB", (8, 8), colour).save(maps[map_name])

            def fetch(slug, map_name, resolution, cache):
                return maps[map_name]

            with mock.patch.object(tool.polyhaven, "fetch_map", fetch), \
                    mock.patch.object(tool.polyhaven, "catalogue", lambda cache: {}):
                tool.build(tmp / "library", tmp / "cache", "1k")

            library = tmp / "library"
            data = json.loads((library / "materials.json").read_text(encoding="utf-8"))
            self.assertEqual([entry["name"] for entry in data["materials"]],
                             [row.name for row in ROWS])
            for row, entry in zip(ROWS, data["materials"]):
                with self.subTest(material=row.name):
                    self.assertEqual(entry["rgb"], list(row.rgb))
                    self.assertEqual(entry["size_m"], row.size_m)
                    self.assertEqual(entry["kind"], row.kind)
                    names = [entry[key] for key in ("albedo", "normal", "mask")]
                    if row.texture is None:
                        self.assertEqual(names, [None, None, None])
                        continue
                    for name in names:
                        self.assertTrue((library / name).is_file(), name)
                    # A cutout needs its alpha, which a jpg cannot hold.
                    self.assertEqual(entry["albedo"].endswith(".png"), row.kind == "cutout")
            # The published jpg, not a copy saved again.
            self.assertEqual((library / "textures" / "bitumen_albedo.jpg").read_bytes(),
                             maps["Diffuse"].read_bytes())
            self.assertIn("https://polyhaven.com/a/bitumen",
                          (library / "ATTRIBUTION.txt").read_text(encoding="utf-8"))


@unittest.skipUnless(RUN_NETWORK, "network tests disabled with TERREINLAB_OFFLINE=1")
class TestLiveCatalogue(unittest.TestCase):

    def test_every_set_is_on_poly_haven_at_the_size_in_the_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalogue = tool.polyhaven.catalogue(Path(tmp))
        for row in ROWS:
            if row.texture is None or row.texture in tool.DRAWN:
                continue
            with self.subTest(material=row.name):
                self.assertIn(row.texture, catalogue)
                width, _ = tool.polyhaven.dimensions_m(catalogue[row.texture])
                self.assertAlmostEqual(row.size_m, width, delta=0.01 * width)


if __name__ == "__main__":
    unittest.main()
