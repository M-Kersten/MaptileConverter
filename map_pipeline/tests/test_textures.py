"""Tests of src/textures.py."""

from __future__ import annotations

import hashlib
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


class TestPhotoTextures(unittest.TestCase):
    """Photographed masonry under the generated windows."""

    def test_every_style_has_a_texture_mapped(self):
        from src.facade import GROUND_STYLES, STYLES, wall_styles
        from src.textures import WALL_TEXTURES

        for style in wall_styles(len(STYLES)) + list(GROUND_STYLES):
            self.assertIn(style.name, WALL_TEXTURES, f"{style.name} has no surface")

    def test_a_texture_is_tiled_to_its_real_world_size(self):
        """Bricks at the wrong scale are the first thing the eye catches."""
        from src.textures import _tile_to

        # A photograph with one white row, so repeats are countable.
        photo = np.zeros((100, 100, 3), dtype=np.float64)
        photo[0, :] = 255

        # A 3 m photograph over a 6 m tile has to repeat twice.
        tiled = _tile_to(photo, 200, repeats_x=1.0, repeats_y=2.0)
        white_rows = np.flatnonzero(tiled[:, 0, 0] > 128)
        self.assertEqual(len(white_rows), 2)

    def test_tinting_moves_the_colour_but_keeps_the_grain(self):
        from src.textures import _tint

        rng = np.random.default_rng(3)
        photo = rng.uniform(40, 210, (64, 64, 3))
        tinted = _tint(photo, (150, 90, 70), strength=1.0)

        np.testing.assert_allclose(
            tinted.reshape(-1, 3).mean(axis=0), (150, 90, 70), atol=6.0
        )
        # Detail survives exactly: each channel is only rescaled, so every
        # brick, joint and stain stays where it was.
        for channel in range(3):
            self.assertGreater(
                np.corrcoef(
                    photo[:, :, channel].ravel(), tinted[:, :, channel].ravel()
                )[0, 1],
                0.9999,
            )

    def test_no_tint_leaves_the_photograph_alone(self):
        from src.textures import _tint

        photo = np.full((8, 8, 3), 120.0)
        np.testing.assert_array_equal(_tint(photo, (10, 200, 30), 0.0), photo)

    def test_a_missing_style_falls_back_rather_than_failing(self):
        from src.facade import FacadeStyle
        from src.textures import TextureUnavailable, wall_base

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


class TestFetcher(unittest.TestCase):
    """One fetcher for any map at any resolution; the network is faked."""

    SET = "test_set"
    BODIES = {
        "diff_1k.jpg": b"albedo 1k",
        "diff_2k.jpg": b"albedo 2k",
        "nor_gl_2k.png": b"normal 2k",
        "arm_1k.jpg": b"arm 1k",
    }

    def setUp(self):
        from src import http_util

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name) / "_textures"
        online = mock.patch.object(http_util, "OFFLINE", False)
        online.start()
        self.addCleanup(online.stop)

        def spec(name, body=None):
            body = self.BODIES[name] if body is None else body
            return {"url": f"https://dl.example/{self.SET}_{name}",
                    "md5": hashlib.md5(body).hexdigest(), "size": len(body)}

        # The shape of a `/files/<id>` answer: map, resolution, format.
        files = {
            "Diffuse": {"1k": {"jpg": spec("diff_1k.jpg")},
                        "2k": {"png": spec("diff_1k.jpg"), "jpg": spec("diff_2k.jpg")}},
            "nor_gl": {"2k": {"exr": spec("nor_gl_2k.png", b"exr"), "png": spec("nor_gl_2k.png")}},
            "arm": {"1k": {"jpg": spec("arm_1k.jpg")}},
        }
        self.served = {f"https://dl.example/{self.SET}_{k}": v for k, v in self.BODIES.items()}
        self.served[f"https://api.polyhaven.com/files/{self.SET}"] = files
        self.served["https://api.polyhaven.com/assets?t=textures"] = {
            self.SET: {"name": "Test Set", "dimensions": [2400.0, 1200.0]}}
        self.asked = []

        def fake_get(url, **kwargs):
            self.asked.append(url)
            body = self.served[url]
            return types.SimpleNamespace(content=body, json=lambda: body)

        fetch = mock.patch("src.textures.get_with_retry", fake_get)
        fetch.start()
        self.addCleanup(fetch.stop)

    def test_each_map_is_kept_under_its_own_name(self):
        from src.textures import fetch_texture

        for map_name, resolution, name, body in (
            ("Diffuse", "2k", f"{self.SET}_2k.jpg", b"albedo 2k"),
            ("nor_gl", "2k", f"{self.SET}_nor_gl_2k.png", b"normal 2k"),
            ("arm", "1k", f"{self.SET}_arm_1k.jpg", b"arm 1k"),
        ):
            with self.subTest(map_name):
                path = fetch_texture(self.SET, self.cache, map_name=map_name, resolution=resolution)
                self.assertEqual(path, self.cache / name)
                self.assertEqual(path.read_bytes(), body)
        # The answer about the set is asked once and kept beside its maps.
        self.assertEqual(self.asked.count(f"https://api.polyhaven.com/files/{self.SET}"), 1)
        self.assertTrue((self.cache / f"{self.SET}.json").is_file())
        self.assertEqual(len(self.asked), 4)

    def test_a_map_in_the_cache_is_not_asked_for_again(self):
        from src.textures import fetch_texture

        first = fetch_texture(self.SET, self.cache, map_name="arm")
        self.asked.clear()
        self.assertEqual(fetch_texture(self.SET, self.cache, map_name="arm"), first)
        self.assertEqual(self.asked, [])

    def test_no_other_resolution_stands_in(self):
        """A 1k map kept under a 2k name would make the library lie about its size."""
        from src.textures import TextureUnavailable, fetch_texture

        with self.assertRaises(TextureUnavailable):
            fetch_texture(self.SET, self.cache, map_name="arm", resolution="2k")
        with self.assertRaises(TextureUnavailable):
            fetch_texture(self.SET, self.cache, map_name="Rough")
        self.assertEqual(sorted(p.name for p in self.cache.iterdir()), [f"{self.SET}.json"])

    def test_a_damaged_download_is_not_kept(self):
        from src.http_util import ServiceError
        from src.textures import fetch_texture

        self.served[f"https://dl.example/{self.SET}_diff_1k.jpg"] = b"albedo 1k, cut sho"
        with self.assertRaises(ServiceError):
            fetch_texture(self.SET, self.cache)
        self.assertEqual(list(self.cache.glob(f"{self.SET}_1k.*")), [])

    def test_offline_a_missing_map_ends_the_run_naming_it(self):
        from src import http_util
        from src.textures import fetch_texture

        with mock.patch.object(http_util, "OFFLINE", True), self.assertRaises(SystemExit) as stop:
            fetch_texture(self.SET, self.cache, map_name="nor_gl", resolution="2k")
        self.assertIn(f"{self.SET}_nor_gl_2k.jpg is not there", str(stop.exception))
        self.assertEqual(self.asked, [])

    def test_the_catalogue_is_asked_once_and_gives_the_size(self):
        from src.textures import catalogue, texture_size_m

        self.assertEqual(catalogue(self.cache)[self.SET]["name"], "Test Set")
        self.assertEqual(texture_size_m(self.SET, self.cache), (2.4, 1.2))
        self.assertEqual(texture_size_m("not_listed", self.cache), (2.0, 2.0))
        self.assertEqual(self.asked, ["https://api.polyhaven.com/assets?t=textures"])
