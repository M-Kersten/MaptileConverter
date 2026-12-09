"""Tests for src/furniture.py: which BGT objects are street furniture, as what."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from src import furniture as furniture_module
from src.furniture import HEIGHTS_M, WANTED, build_furniture, furniture_scene
from src.geo import BBox
from src.placements import FURNITURE_KINDS


class TestKinds(unittest.TestCase):
    def test_every_kind_is_a_key_with_a_height(self):
        kinds = {kind for mapping in WANTED.values() for kind in mapping.values()}
        self.assertEqual(kinds, set(FURNITURE_KINDS))
        self.assertEqual(set(HEIGHTS_M), set(FURNITURE_KINDS))

    def test_a_pylon_is_not_a_catenary_mast(self):
        self.assertEqual(WANTED["mast"]["hoogspanningsmast"], "pylon")
        self.assertEqual(WANTED["mast"]["bovenleidingmast"], "catenary_mast")

    def test_only_known_points_inside_the_area_are_kept(self):
        """The BGT is full of "niet-bgt". Drawing something specific for
        "unknown" is how a model ends up with seventy identical sheds."""
        def point(plus_type, x, y=50.0, lokaal_id="", kind="Point"):
            return {"properties": {"plus_type": plus_type, "lokaal_id": lokaal_id},
                    "geometry": {"type": kind, "coordinates": [x, y]}}

        rows = {"paal": [
            point("lichtmast", 10.0, lokaal_id="G1"), point("niet-bgt", 20.0),
            point(None, 30.0), point("lichtmast", 500.0), point("afsluitpaal", 40.0),
            point("lichtmast", 50.0, kind="LineString"),
        ]}
        cfg = {"page_limit": 10, "timeout_s": 1, "max_retries": 0, "max_pages": 1}
        terrain = SimpleNamespace(surface=lambda x, y: np.full(np.shape(x), 2.5))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            furniture_module, "fetch_current", lambda name, *a, **k: (rows.get(name, []), None)
        ):
            found = build_furniture(BBox(0, 0, 100, 100), Path(tmp), furniture_cfg=cfg, terrain=terrain)
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertEqual(found.kind, ["lamppost", "bollard"])
        self.assertEqual(found.source_id, ["G1", ""])
        self.assertEqual(found.xy.tolist(), [[10.0, 50.0], [40.0, 50.0]])
        self.assertEqual(found.ground_z_nap.tolist(), [2.5, 2.5])
        self.assertEqual(found.stats(), {"count": 2, "lamppost": 1, "bollard": 1})
        self.assertEqual(furniture_scene(found, Path("."), cfg), {"placements": "placements.json"})


if __name__ == "__main__":
    unittest.main()
