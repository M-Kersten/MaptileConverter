"""Tests for src/textures.py."""

import unittest
from pathlib import Path

import numpy as np


class TestPhotoTextures(unittest.TestCase):
    """Photographed masonry under the generated windows."""

    def test_every_style_has_a_wall_material_with_a_photograph(self):
        from src.facade import GROUND_STYLES, STYLES, wall_styles
        from src.materials import material
        from src.textures import DRAWN_STYLES, STYLE_MATERIALS

        for style in wall_styles(len(STYLES)) + list(GROUND_STYLES):
            if style.name in DRAWN_STYLES:
                continue
            self.assertIn(style.name, STYLE_MATERIALS, f"{style.name} has no surface")
            row = material(STYLE_MATERIALS[style.name])
            self.assertTrue(row.texture and row.size_m > 0, row.name)

    def test_a_missing_style_falls_back_rather_than_failing(self):
        from src.facade import FacadeStyle
        from src.polyhaven import TextureUnavailable
        from src.textures import wall_base

        unknown = FacadeStyle(
            name="not_a_real_style",
            wall_rgb=(1, 2, 3), trim_rgb=(1, 2, 3), glass_rgb=(1, 2, 3),
            windows_across=1, window_width_frac=0.2, window_height_frac=0.5,
            sill_frac=0.2, grain=0.1,
        )
        with self.assertRaises(TextureUnavailable):
            wall_base(unknown, 64, Path("/nonexistent/work/area"),
                      tile_width_m=4.0, tile_height_m=3.0)

    def test_a_base_replaces_the_wall_but_not_the_windows(self):
        from src.facade import STYLES, render_facade_layers

        style = STYLES[0]
        base = np.zeros((64, 64, 3), dtype=np.float64)
        base[:, :] = (10, 200, 10)  # unmistakable green

        pixels, _ = render_facade_layers(style, 64, seed=1, base=base)
        greenest = pixels[:, :, 1].astype(int) - pixels[:, :, 0].astype(int)
        self.assertGreater(greenest.max(), 100, "the photograph is not showing")
        # The glass is still drawn on top, so not everything is green.
        self.assertLess(greenest.min(), 20)

    def test_photo_textures_can_be_turned_off(self):
        from src.facade import _wall_bases, wall_styles

        self.assertEqual(
            _wall_bases(wall_styles(1), 64, Path("/tmp"), {"photo_textures": False}),
            {},
        )
