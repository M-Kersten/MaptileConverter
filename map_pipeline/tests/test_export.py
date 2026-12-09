"""Tests for src/export.py: metadata.json and the scene description."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from src.buildings import BuildingSet
from src.config import DEFAULTS
from src.elevation import TerrainResult
from src.export import CONTRACT, build_metadata
from src.geo import BBox, GeoContext
from src.imagery import AerialResult

BBOX = BBox(136500.0, 455700.0, 136900.0, 456100.0)


def _metadata(**extra) -> dict:
    xs = np.linspace(BBOX.xmin, BBOX.xmax, 9)
    ys = np.linspace(BBOX.ymin, BBOX.ymax, 9)
    terrain = TerrainResult(
        heights=np.full((9, 9), 3.0, dtype=np.float32), xs=xs, ys=ys,
        bbox=BBOX, center_z_nap=3.0, nodata_fraction_raw=0.0,
        filled_fraction=0.0, geotiff_path=None, coverage_id="dtm_05m",
        resolution_m=0.5,
    )
    aerial = AerialResult(
        path=Path("aerial.png"), bbox=BBOX, size_px=256,
        layer_name="Actueel_ortho25", layer_title="Luchtfoto", source="wms",
    )
    metadata = build_metadata(
        name="test", geo=GeoContext.from_bbox(BBOX), terrain=terrain, aerial=aerial,
        buildings=BuildingSet(), facade_cfg=DEFAULTS["facade"], lod="2.2",
        ahn_model="DTM", **extra,
    )
    # As written: through JSON, which is what Unity reads.
    return json.loads(json.dumps(metadata))


class TestMetadata(unittest.TestCase):
    def test_the_contract_fields_are_there(self):
        """Contract 4.6: the version, every material in the model and the
        review spots, empty lists when there are none rather than absent."""
        bare = _metadata()
        self.assertEqual(bare["contract"], CONTRACT)
        self.assertEqual(CONTRACT, 1)
        self.assertEqual(bare["materials_used"], [])
        self.assertEqual(bare["review_spots"], [])

        spot = {"x": 12.5, "y": 1.7, "z": -40.0, "yaw": 90.0}
        filled = _metadata(materials_used=["Asfalt", "M_aerial"], review_spots=[spot])
        self.assertEqual(filled["materials_used"], ["Asfalt", "M_aerial"])
        self.assertEqual(filled["review_spots"], [spot])
        # The atlas descriptions went with the atlases: the names are the list.
        self.assertNotIn("materials", filled)


if __name__ == "__main__":
    unittest.main()
