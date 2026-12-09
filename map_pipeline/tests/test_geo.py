"""Tests of src/geo.py."""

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


class TestCoverageTiling(unittest.TestCase):
    """The AHN WCS caps a coverage at 4000 px, so a large area needs tiles."""

    def test_a_small_area_is_one_request(self):
        from src.elevation import MAX_COVERAGE_PX
        from src.geo import tile_edges

        # 1 km at 0.5 m is 2000 px, well inside the cap.
        self.assertEqual(tile_edges(2000, MAX_COVERAGE_PX), [(0, 2000)])

    def test_the_reported_three_kilometre_area_splits_two_by_two(self):
        from src.elevation import MAX_COVERAGE_PX
        from src.geo import tile_edges

        # 3 km at 0.5 m is 6000 px, which is what the service refused.
        spans = tile_edges(6000, MAX_COVERAGE_PX)
        self.assertEqual(spans, [(0, 3000), (3000, 6000)])

    def test_tiles_are_contiguous_and_cover_everything(self):
        from src.geo import tile_edges

        for total in (1, 999, 4000, 4001, 6000, 25000):
            spans = tile_edges(total, 4000)
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[-1][1], total)
            for (_, end), (start, _) in zip(spans, spans[1:]):
                self.assertEqual(end, start, "a gap or an overlap between tiles")
            for start, end in spans:
                self.assertLessEqual(end - start, 4000)

    def test_the_split_is_even_rather_than_leaving_a_sliver(self):
        from src.geo import tile_edges

        spans = tile_edges(4100, 4000)
        widths = [end - start for start, end in spans]
        self.assertEqual(widths, [2050, 2050])

    def test_tile_bounds_land_on_whole_pixels(self):
        """A boundary mid-pixel would be rounded differently either side."""
        from src.geo import BBox, tile_edges

        bbox = BBox(77632.59, 433641.39, 80632.59, 436641.39)
        resolution = 0.5
        columns = int(round(bbox.width / resolution))

        edges = []
        for start, end in tile_edges(columns, 4000):
            left = bbox.xmin + start * resolution
            right = bbox.xmin + end * resolution
            # Each tile spans a whole number of source cells.
            self.assertAlmostEqual((right - left) / resolution % 1.0, 0.0, places=9)
            edges.append((left, right))

        # And they join exactly, with no gap for a seam to appear in.
        self.assertAlmostEqual(edges[0][1], edges[1][0], places=9)
        self.assertAlmostEqual(edges[-1][1], bbox.xmax, places=9)
