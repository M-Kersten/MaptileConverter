"""Tests for src/solar.py."""

import math
import unittest

import numpy as np


class TestSolarPanels(unittest.TestCase):
    """Solar parks as tables on posts, and arrays lying on the roofs."""

    @staticmethod
    def _flat(z):
        return lambda x, y: np.full(np.size(x), float(z))

    @staticmethod
    def _way(ring, **tags):
        from src.osm_ways import OsmWay

        points = np.asarray(list(ring) + [ring[0]], dtype=np.float64)
        return OsmWay(id=1, points=points, node_ids=(), tags=tags)

    def test_the_cache_keeps_solar_and_only_solar(self):
        from src.osm_ways import keep_way
        from src.solar import is_solar

        self.assertTrue(keep_way({"power": "generator", "generator:source": "solar"}))
        self.assertTrue(keep_way({"power": "plant", "plant:source": "solar"}))
        self.assertFalse(is_solar({"power": "generator", "generator:source": "wind"}))
        self.assertFalse(keep_way({"power": "substation"}))

    def test_a_row_east_west_faces_south_and_north_south_is_a_tent(self):
        from shapely.geometry import Polygon

        from src.solar import row_frame, row_kind

        east_west = row_frame(Polygon([(0, 0), (50, 0), (50, 4), (0, 4)]))
        north_south = row_frame(Polygon([(0, 0), (6, 0), (6, 60), (0, 60)]))
        self.assertAlmostEqual(east_west[2], 50.0, places=6)
        self.assertAlmostEqual(east_west[3], 4.0, places=6)
        self.assertEqual(row_kind(east_west[1]), "south")
        self.assertEqual(row_kind(north_south[1]), "tent")

    def test_a_south_table_is_low_to_the_south(self):
        from src.solar import SOUTH_LOW_M, SOUTH_TILT_DEG, table_mesh

        panels, posts = table_mesh(
            np.array([0.0, 0.0]), np.array([1.0, 0.0]), 30.0, 4.0, "south", self._flat(2.0)
        )
        points = panels.reshape(-1, 3)
        south = points[points[:, 1] < -1.9]
        north = points[points[:, 1] > 1.9]
        self.assertAlmostEqual(float(south[:, 2].max()), 2.0 + SOUTH_LOW_M, places=6)
        self.assertAlmostEqual(
            float(north[:, 2].max()), 2.0 + SOUTH_LOW_M + 4.0 * math.tan(math.radians(SOUTH_TILT_DEG)), places=6
        )
        # Posts stand on the ground and reach the panel's underside.
        self.assertAlmostEqual(float(posts[:, :, 2].min()), 2.0, places=6)
        self.assertLess(float(posts[:, :, 2].max()), float(north[:, 2].max()))
        normals = np.cross(panels[:, 1] - panels[:, 0], panels[:, 2] - panels[:, 0])
        self.assertTrue((np.linalg.norm(normals, axis=1) > 0).all())

    def test_a_wide_table_keeps_its_top_down(self):
        from src.solar import SOUTH_MAX_TOP_M, table_mesh

        panels, _ = table_mesh(np.array([0.0, 0.0]), np.array([1.0, 0.0]), 20.0, 11.0, "south", self._flat(0.0))
        self.assertAlmostEqual(float(panels[:, :, 2].max()), SOUTH_MAX_TOP_M, places=6)

    def test_a_tent_has_its_ridge_in_the_middle(self):
        from src.solar import TENT_LOW_M, table_mesh

        panels, _ = table_mesh(np.array([0.0, 0.0]), np.array([0.0, 1.0]), 30.0, 6.0, "tent", self._flat(0.0))
        points = panels.reshape(-1, 3)
        edges = points[np.abs(points[:, 0]) > 2.9]
        ridge = points[np.abs(points[:, 0]) < 0.1]
        self.assertAlmostEqual(float(edges[:, 2].max()), TENT_LOW_M, places=6)
        self.assertGreater(float(ridge[:, 2].max()), TENT_LOW_M + 0.4)

    def test_a_park_is_filled_inside_its_fence(self):
        from shapely.geometry import Point, Polygon

        from src.solar import FILL_INSET_M, fill_rows

        park = Polygon([(0, 0), (100, 0), (100, 50), (0, 50)])
        rows = fill_rows(park)
        self.assertEqual(len(rows), 7)
        inner = park.buffer(-FILL_INSET_M + 1e-6)
        for centre, along, length, width in rows:
            self.assertAlmostEqual(length, 100.0 - 2 * FILL_INSET_M, places=6)
            for end in (centre - along * length / 2, centre + along * length / 2):
                self.assertTrue(inner.contains(Point(end)))
        # A slanting fence shortens the rows rather than cutting through them.
        wedge = Polygon([(0, 0), (100, 0), (0, 60)])
        for centre, along, length, width in fill_rows(wedge):
            for v in (-width / 2, width / 2):
                for end in (centre + np.array([-length / 2, v]), centre + np.array([length / 2, v])):
                    self.assertTrue(wedge.buffer(1e-6).contains(Point(end)))

    def test_an_array_lies_on_the_roof_and_bends_over_the_ridge(self):
        from shapely.geometry import Polygon

        from src.solar import ROOF_GAP_M, ROOF_THICKNESS_M, roof_array_mesh, roof_heights

        # A gable roof 10 m deep, eaves at 6 m, ridge along y = 5 at 9 m.
        eave, ridge = 6.0, 9.0
        roof = np.array([
            [[0, 0, eave], [20, 0, eave], [20, 5, ridge]], [[0, 0, eave], [20, 5, ridge], [0, 5, ridge]],
            [[0, 5, ridge], [20, 5, ridge], [20, 10, eave]], [[0, 5, ridge], [20, 10, eave], [0, 10, eave]],
        ], dtype=np.float64)
        self.assertAlmostEqual(float(roof_heights(roof, np.array([[10.0, 2.5]]))[0]), 7.5, places=6)
        self.assertTrue(np.isnan(roof_heights(roof, np.array([[30.0, 2.5]]))[0]))
        mesh = roof_array_mesh(Polygon([(2, 1), (18, 1), (18, 9), (2, 9)]), roof)
        self.assertGreater(len(mesh), 0)
        tops = mesh.reshape(-1, 3)
        expected = roof_heights(roof, tops[:, :2]) + ROOF_GAP_M + ROOF_THICKNESS_M
        on_top = np.isclose(tops[:, 2], expected, atol=1e-6)
        under = np.isclose(tops[:, 2], expected - ROOF_THICKNESS_M, atol=1e-6)
        self.assertTrue((on_top | under).all())
        self.assertAlmostEqual(float(tops[:, 2].max()), ridge + ROOF_GAP_M + ROOF_THICKNESS_M, places=6)

    def test_mapped_rows_win_over_the_fence_and_roofs_get_their_array(self):
        from types import SimpleNamespace

        from src.geo import BBox
        from src.osm_ways import OsmData
        from src.solar import solar_meshes

        row = dict(power="generator", **{"generator:source": "solar"})
        plant = dict(power="plant", **{"plant:source": "solar"})
        roof = np.array([[[200, 0, 8], [220, 0, 8], [220, 10, 8]], [[200, 0, 8], [220, 10, 8], [200, 10, 8]]], float)
        osm = OsmData(areas=[
            # A park with its rows mapped: two rows, no fill.
            self._way([(0, 0), (80, 0), (80, 40), (0, 40)], **plant),
            self._way([(5, 10), (75, 10), (75, 14), (5, 14)], **row),
            self._way([(5, 20), (75, 20), (75, 24), (5, 24)], **row),
            # A park with only its fence: filled.
            self._way([(0, 100), (60, 100), (60, 140), (0, 140)], **plant),
            # On the roof of the one building.
            self._way([(202, 2), (218, 2), (218, 8), (202, 8)], **row),
            # Not solar.
            self._way([(300, 0), (310, 0), (310, 5), (300, 5)], power="generator", **{"generator:source": "wind"}),
        ])
        buildings = SimpleNamespace(buildings=[SimpleNamespace(roof_tris=roof)])
        shapes, stats = solar_meshes(osm, buildings, SimpleNamespace(sample=self._flat(1.0)), BBox(-50, -50, 400, 400))
        self.assertEqual(stats["rows_mapped"], 2)
        self.assertEqual(stats["parks_filled"], 1)
        self.assertGreater(stats["rows_laid"], 3)
        self.assertEqual(stats["roof_arrays"], 1)
        panels = shapes["solar_panels"].reshape(-1, 3)
        # In the mapped park, only the two mapped rows.
        first = panels[(panels[:, 0] < 150) & (panels[:, 1] < 50)]
        in_rows = ((first[:, 1] >= 10 - 1e-6) & (first[:, 1] <= 14 + 1e-6)) | \
            ((first[:, 1] >= 20 - 1e-6) & (first[:, 1] <= 24 + 1e-6))
        self.assertTrue(in_rows.all())
        on_roof = panels[panels[:, 0] > 150]
        self.assertGreater(float(on_roof[:, 2].min()), 8.0)
        self.assertIn("solar_posts", shapes)
