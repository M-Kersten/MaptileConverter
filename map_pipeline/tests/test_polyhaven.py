"""Tests for src/polyhaven.py: which file is fetched, and that it is fetched once."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import polyhaven

FILES = {
    "Diffuse": {
        resolution: {
            fmt: {"url": f"https://dl.polyhaven.org/{fmt}/{resolution}/brick_diff_{resolution}.{fmt}"}
            for fmt in ("png", "jpg", "exr")
        }
        for resolution in ("1k", "2k")
    }
}


class _Response:
    def __init__(self, content: bytes):
        self.content = content


class TestFetchMap(unittest.TestCase):

    def test_the_jpg_at_the_asked_resolution_is_fetched_once(self):
        asked = []

        def get(url, **kwargs):
            asked.append(url)
            return _Response(json.dumps(FILES).encode() if "/files/" in url else b"jpeg")

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(polyhaven, "get_with_retry", get):
            cache = Path(tmp)
            path = polyhaven.fetch_map("brick", "Diffuse", "2k", cache)
            self.assertEqual(path, cache / "brick_diff_2k.jpg")
            self.assertEqual(path.read_bytes(), b"jpeg")
            self.assertEqual(asked, ["https://api.polyhaven.com/files/brick",
                                     "https://dl.polyhaven.org/jpg/2k/brick_diff_2k.jpg"])
            # The second time everything is on disk: nothing is asked.
            self.assertEqual(polyhaven.fetch_map("brick", "Diffuse", "2k", cache), path)
            self.assertEqual(len(asked), 2)
            self.assertEqual(sorted(p.name for p in cache.iterdir()),
                             ["brick.json", "brick_diff_2k.jpg"])

    def test_a_map_that_is_not_published_names_the_texture(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / "brick.json").write_text(json.dumps(FILES), encoding="utf-8")
            with self.assertRaisesRegex(LookupError, "nor_gl map of brick at 1k"):
                polyhaven.fetch_map("brick", "nor_gl", "1k", cache)


if __name__ == "__main__":
    unittest.main()
