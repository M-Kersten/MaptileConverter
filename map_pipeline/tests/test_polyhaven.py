"""Tests for src/polyhaven.py: the one Poly Haven fetcher."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


class _Response:
    def __init__(self, content: bytes):
        self.content = content

    def json(self):
        return json.loads(self.content)


class TestFetch(unittest.TestCase):
    """Downloaded once into work/_textures, read from there ever after."""

    def test_a_map_is_downloaded_once_and_then_read_from_the_cache(self):
        import src.polyhaven as polyhaven

        files = {"Diffuse": {"1k": {"jpg": {"url": "https://dl.example/brick_diff_1k.jpg"}}},
                 "nor_gl": {"1k": {"jpg": {"url": "https://dl.example/brick_nor_gl_1k.jpg"}}}}
        asked = []

        def fake_get(url, **kwargs):
            asked.append(url)
            if url.endswith("/files/brick"):
                return _Response(json.dumps(files).encode())
            return _Response(b"jpeg bytes of " + url.encode())

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "area"
            with mock.patch.object(polyhaven, "get_with_retry", fake_get):
                first = polyhaven.fetch_map("brick", work)
                again = polyhaven.fetch_map("brick", work)
                normal = polyhaven.fetch_map("brick", work, kind="normal")
            # Shared by every area, above the area's own folder.
            self.assertEqual(first.parent, Path(tmp) / "_textures")
            self.assertEqual(first, again)
            self.assertEqual(normal.name, "brick_normal_1k.jpg")
        # The file list once, each map once.
        self.assertEqual(asked, [
            "https://api.polyhaven.com/files/brick",
            "https://dl.example/brick_diff_1k.jpg",
            "https://dl.example/brick_nor_gl_1k.jpg",
        ])

    def test_a_set_that_cannot_be_had_is_drawn_and_says_why(self):
        import src.polyhaven as polyhaven
        from src.materials import material

        def unreachable(*args, **kwargs):
            raise polyhaven.TextureUnavailable("no network")

        row = material("M_kit_wood")
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(polyhaven, "fetch_map", unreachable):
            entry, missed = polyhaven.texture_set(row, Path(tmp), "kit_wood", size_px=16)
            self.assertTrue(all((Path(tmp) / entry[k]).is_file() for k in ("colour", "normal", "mask")))
        self.assertEqual(missed, "no network")
        # The credits name no asset the files do not hold.
        self.assertIsNone(entry["slug"])
        self.assertEqual(entry["tile_m"], row.size_m)


class TestPhotographs(unittest.TestCase):
    def test_a_texture_is_tiled_to_its_real_world_size(self):
        """Bricks at the wrong scale are the first thing the eye catches."""
        from src.polyhaven import tile

        # A photograph with one white row, so repeats are countable.
        photo = np.zeros((100, 100, 3), dtype=np.float64)
        photo[0, :] = 255

        # A 3 m photograph over a 6 m tile has to repeat twice.
        tiled = tile(photo, 200, repeats_x=1.0, repeats_y=2.0)
        white_rows = np.flatnonzero(tiled[:, 0, 0] > 128)
        self.assertEqual(len(white_rows), 2)

    def test_tinting_moves_the_colour_but_keeps_the_grain(self):
        from src.polyhaven import tint

        rng = np.random.default_rng(3)
        photo = rng.uniform(40, 210, (64, 64, 3))
        tinted = tint(photo, (150, 90, 70), strength=1.0)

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
        from src.polyhaven import tint

        photo = np.full((8, 8, 3), 120.0)
        np.testing.assert_array_equal(tint(photo, (10, 200, 30), 0.0), photo)


if __name__ == "__main__":
    unittest.main()
