"""Tests for src/kit_materials.py."""

import tempfile
import unittest
from pathlib import Path

import numpy as np


def _kit_rows():
    from src.kit_materials import KIT_MATERIAL_PREFIX
    from src.materials import ROWS

    return [row for row in ROWS if row.name.startswith(KIT_MATERIAL_PREFIX)]


class TestKitMaterials(unittest.TestCase):
    """The furniture atlas as physical surfaces (src/kit_materials.py)."""

    def _build(self, tmp):
        from src.kit_materials import build_kit_materials

        return build_kit_materials(Path(tmp), size_px=32, photo=False)

    def test_every_atlas_patch_has_a_row(self):
        from src.atlases import FURNITURE_PATCHES
        from src.kit_materials import KIT_MATERIAL_PREFIX
        from src.materials import material

        with tempfile.TemporaryDirectory() as tmp:
            kit = self._build(tmp)
        patches = {name for name, *_rest in FURNITURE_PATCHES}
        self.assertEqual(set(kit["atlases"]["M_furniture"]), patches)
        # A patch without a row would keep its one flat colour.
        for patch in patches:
            row = material(f"{KIT_MATERIAL_PREFIX}{patch}")
            self.assertTrue(row.texture is None or row.texture in kit["sets"], patch)

    def test_rows_sharing_a_set_agree_on_what_its_files_hold(self):
        """A set is written once, from the first row wearing it: a second row
        with another roughness or metalness would silently get the first's."""
        first = {}
        for row in _kit_rows():
            if row.texture is None:
                continue
            held = (row.neutral, row.roughness, row.metallic > 0, None if row.neutral else row.rgb)
            self.assertEqual(first.setdefault(row.texture, held), held, row.name)

    def test_the_maps_are_laid_out_as_urp_reads_them(self):
        from PIL import Image

        from src.polyhaven import MASK_SUFFIX, NORMAL_SUFFIX

        rows = {}
        for row in _kit_rows():
            rows.setdefault(row.texture, row)
        with tempfile.TemporaryDirectory() as tmp:
            kit = self._build(tmp)
            for texture, entry in kit["sets"].items():
                row = rows[texture]
                self.assertTrue(entry["normal"].endswith(NORMAL_SUFFIX))
                self.assertTrue(entry["mask"].endswith(MASK_SUFFIX))
                self.assertAlmostEqual(entry["tile_m"], row.size_m, places=3)
                with Image.open(Path(tmp) / entry["mask"]) as mask:
                    # Metal in RGB, smoothness in A.
                    self.assertEqual(mask.mode, "RGBA")
                    pixels = np.asarray(mask, dtype=np.float64) / 255.0
                self.assertAlmostEqual(float(pixels[..., 0].mean()), row.metallic, delta=0.02)
                self.assertAlmostEqual(float(pixels[..., 3].mean()), 1.0 - row.roughness, delta=0.1)
                with Image.open(Path(tmp) / entry["normal"]) as normal:
                    n = np.asarray(normal, dtype=np.float64) / 255.0 * 2 - 1
                # Pointing out of the surface: a normal map read the wrong way
                # round has its blue near zero.
                self.assertGreater(float(n[..., 2].mean()), 0.8)
                if row.neutral:
                    with Image.open(Path(tmp) / entry["colour"]) as colour:
                        rgb = np.asarray(colour, dtype=np.float64)
                    # Light and grey, so the material's colour decides the hue.
                    self.assertGreater(rgb.mean(), 190)
                    self.assertLess(np.abs(rgb[..., 0] - rgb[..., 2]).mean(), 2.0)
