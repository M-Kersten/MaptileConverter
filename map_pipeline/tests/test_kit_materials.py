"""Tests for src/kit_materials.py."""

import tempfile
import unittest
from pathlib import Path

import numpy as np


class TestKitMaterials(unittest.TestCase):
    """The furniture atlas as physical surfaces (src/kit_materials.py)."""

    def _build(self, tmp):
        from src.kit_materials import build_kit_materials

        return build_kit_materials(Path(tmp), size_px=32, photo=False)

    def test_every_atlas_patch_has_a_surface(self):
        from src.facade import FURNITURE_PATCHES

        with tempfile.TemporaryDirectory() as tmp:
            kit = self._build(tmp)
        patches = {name for name, *_rest in FURNITURE_PATCHES}
        self.assertEqual(set(kit["atlases"]["M_furniture"]), patches)
        # A patch without a surface would keep its one flat colour.
        for table in kit["atlases"].values():
            for surface in table:
                self.assertIn(surface, kit["surfaces"], surface)
        for name, surface in kit["surfaces"].items():
            self.assertTrue(surface["set"] is None or surface["set"] in kit["sets"], name)
            self.assertTrue(0.0 <= surface["metallic"] <= 1.0, name)
            self.assertTrue(0.0 <= surface["smoothness"] <= 1.0, name)

    def test_the_maps_are_laid_out_as_urp_reads_them(self):
        from PIL import Image

        from src.kit_materials import KIT_MASK_SUFFIX, KIT_NORMAL_SUFFIX, TEXTURE_SETS

        with tempfile.TemporaryDirectory() as tmp:
            kit = self._build(tmp)
            for name, entry in kit["sets"].items():
                self.assertTrue(entry["normal"].endswith(KIT_NORMAL_SUFFIX))
                self.assertTrue(entry["mask"].endswith(KIT_MASK_SUFFIX))
                with Image.open(Path(tmp) / entry["mask"]) as mask:
                    # Metal in RGB, smoothness in A.
                    self.assertEqual(mask.mode, "RGBA")
                    pixels = np.asarray(mask, dtype=np.float64) / 255.0
                spec = TEXTURE_SETS[name]
                self.assertAlmostEqual(float(pixels[..., 0].mean()), spec.metallic, delta=0.02)
                self.assertAlmostEqual(
                    float(pixels[..., 3].mean()), 1.0 - spec.roughness, delta=0.1
                )
                with Image.open(Path(tmp) / entry["normal"]) as normal:
                    n = np.asarray(normal, dtype=np.float64) / 255.0 * 2 - 1
                # Pointing out of the surface: a normal map read the wrong way
                # round has its blue near zero.
                self.assertGreater(float(n[..., 2].mean()), 0.8)
                if spec.neutral:
                    with Image.open(Path(tmp) / entry["colour"]) as colour:
                        rgb = np.asarray(colour, dtype=np.float64)
                    # Light and grey, so the material's colour decides the hue.
                    self.assertGreater(rgb.mean(), 190)
                    self.assertLess(np.abs(rgb[..., 0] - rgb[..., 2]).mean(), 2.0)
