"""Tests for src/facade.py: the painted era walls a photo texture is filled in with."""

import unittest

import numpy as np

from src.facade import GROUND_STYLES, STYLES, render_facade_layers, style_for_building


class TestEraStyles(unittest.TestCase):
    def test_build_year_picks_the_era(self):
        n = len(STYLES)
        self.assertEqual(style_for_building(12.0, 1890, n), 0)   # historic
        self.assertEqual(style_for_building(12.0, 1935, n), 1)   # interbellum
        self.assertEqual(style_for_building(12.0, 1960, n), 2)   # postwar
        self.assertEqual(style_for_building(12.0, 1985, n), 3)   # modern
        self.assertEqual(style_for_building(12.0, 2015, n), 4)   # contemporary

    def test_missing_year_falls_back_to_height(self):
        n = len(STYLES)
        self.assertEqual(style_for_building(4.0, None, n), 0)
        self.assertGreater(style_for_building(40.0, None, n), 0)


class TestFacade(unittest.TestCase):
    def test_tile_wraps_seamlessly(self):
        """A wall repeats the tile, so opposite edges have to match."""
        tile = render_facade_layers(STYLES[0], 128, seed=7)[0].astype(int)
        self.assertLess(np.abs(tile[:, 0] - tile[:, -1]).mean(), 12.0)

    def test_relief_and_colour_stay_in_register(self):
        for style in (*STYLES, *GROUND_STYLES):
            with self.subTest(style=style.name):
                rgb, relief = render_facade_layers(style, 128, seed=9)
                self.assertEqual(rgb.shape[:2], relief.shape)
                if style.windows_across:
                    # The recessed glass is the deepest thing in the tile, and darker.
                    self.assertLess(relief.min(), 0.4)
                    self.assertLess(rgb.min(), rgb.mean())


if __name__ == "__main__":
    unittest.main()
