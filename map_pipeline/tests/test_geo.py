"""Tests for src/geo.py."""

from __future__ import annotations

import unittest

from src.geo import (
    BBox,
    GeoContext,
    build_grid_coords,
    parse_bbox,
    validate_bbox,
    wgs84_bbox_to_rd,
)


class TestGeo(unittest.TestCase):
    def test_bbox_rejects_inverted(self):
        with self.assertRaises(ValueError):
            BBox(10, 10, 0, 20)

    def test_local_frame_round_trips(self):
        bbox = BBox(136000, 455000, 137000, 456000)
        geo = GeoContext.from_bbox(bbox)
        self.assertEqual(geo.origin, (136500.0, 455500.0))

        local = geo.rd_to_local(136000.0, 456000.0)
        self.assertAlmostEqual(local[0], -500.0)
        self.assertAlmostEqual(local[1], 500.0)

        back = geo.local_to_rd(*local)
        self.assertAlmostEqual(back[0], 136000.0)
        self.assertAlmostEqual(back[1], 456000.0)

    def test_wgs84_bbox_converts_to_utrecht(self):
        # A box over Utrecht city centre in lon/lat.
        bbox = parse_bbox(
            {
                "crs": "EPSG:4326",
                "xmin": 5.108,
                "ymin": 52.086,
                "xmax": 5.123,
                "ymax": 52.096,
            }
        )
        # Utrecht sits near RD 136000, 455000.
        self.assertTrue(133000 < bbox.xmin < 139000, bbox)
        self.assertTrue(453000 < bbox.ymin < 458000, bbox)

    def test_wgs84_envelope_is_a_superset(self):
        """Edge sampling must not clip the box the way four corners can."""
        wgs = BBox(5.10, 52.08, 5.14, 52.11)
        rd = wgs84_bbox_to_rd(wgs)
        corners_only = wgs84_bbox_to_rd(wgs, edge_samples=1)
        self.assertLessEqual(rd.xmin, corners_only.xmin + 1e-9)
        self.assertGreaterEqual(rd.xmax, corners_only.xmax - 1e-9)

    def test_lonlat_without_crs_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_bbox(BBox(5.10, 52.08, 5.14, 52.11))

    def test_non_square_bbox_warns(self):
        warnings = validate_bbox(BBox(136000, 455000, 137000, 455400))
        self.assertTrue(any("not square" in w for w in warnings), warnings)

    def test_grid_spans_bbox_inclusively(self):
        bbox = BBox(0, 0, 1000, 1000)
        xs, ys = build_grid_coords(bbox, 257)
        self.assertEqual(xs[0], 0.0)
        self.assertEqual(xs[-1], 1000.0)
        self.assertAlmostEqual(float(xs[1] - xs[0]), 1000.0 / 256)
