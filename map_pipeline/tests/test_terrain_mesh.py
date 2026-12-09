"""Tests for src/terrain_mesh.py."""

from __future__ import annotations

import unittest

import numpy as np


class TestTerrainMeshHelpers(unittest.TestCase):
    """Each of these made a crack, an overlap or a hole over Bronbeek once.

    The small test area never trips them, so each is pinned down here with
    the shape that did.
    """

    def test_a_shared_edge_gets_identical_stations_from_both_sides(self):
        import shapely

        from src.terrain_mesh import _with_stations

        rng = np.random.default_rng(5)
        for _ in range(50):
            a = rng.uniform(0, 500, 2).round(1)
            b = a + rng.uniform(5, 30, 2).round(1)
            c = a + np.array([0.0, -40.0])
            d = a + np.array([0.0, 40.0])
            left = _with_stations(shapely.Polygon([a, b, d]), 3.2)
            right = _with_stations(shapely.Polygon([b, a, c]), 3.2)
            ab = b - a

            def on_ab(poly):
                return {
                    tuple(p) for p in np.asarray(poly.exterior.coords)
                    if abs(ab[0] * (p - a)[1] - ab[1] * (p - a)[0]) < 1e-6 * np.hypot(*ab)
                }

            self.assertEqual(on_ab(left), on_ab(right))
            self.assertGreater(len(on_ab(left)), 2)

    def test_a_flat_triangle_keeps_its_middle_vertex(self):
        from src.terrain_mesh import _without_flat_triangles

        a, m, b, c = np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([2.0, 0.0]), np.array([1.0, 1.0])
        out = _without_flat_triangles(np.array([[a, m, b], [a, b, c]]))
        self.assertEqual(len(out), 2)
        used = {tuple(p) for t in out for p in t}
        self.assertIn(tuple(m), used)
        area = 0.5 * np.abs((out[:, 1, 0] - out[:, 0, 0]) * (out[:, 2, 1] - out[:, 0, 1])
                            - (out[:, 2, 0] - out[:, 0, 0]) * (out[:, 1, 1] - out[:, 0, 1]))
        self.assertAlmostEqual(float(area.sum()), 1.0)

    def test_a_square_a_pointed_outline_slips_into_is_not_grid(self):
        import shapely

        from src.terrain_mesh import _core_cells

        axis = np.arange(0.0, 12.01, 2.0)
        notch = shapely.Polygon([(3.45, 12.0), (3.55, 12.0), (3.5, 4.5)])
        area = shapely.box(0.0, 0.0, 12.0, 12.0).difference(notch)
        taken = np.zeros((len(axis) - 1, len(axis) - 1), dtype=bool)
        cells = {tuple(c) for c in _core_cells(area, axis, axis, taken)}
        # The square from (2, 4) to (4, 6): its nine samples miss the notch.
        self.assertNotIn((1, 2), cells)
        self.assertIn((3, 2), cells)

    def test_a_gap_left_at_the_bbox_edge_is_given_away(self):
        import shapely

        from src.terrain_mesh import _fill_gaps

        frame = shapely.box(0.0, 0.0, 10.0, 10.0)
        left = shapely.Polygon([(0, 0), (5, 0), (5, 10), (0.3, 10), (0, 9)])
        right = shapely.box(5.0, 0.0, 10.0, 10.0)
        filled = _fill_gaps([left, right], frame)
        self.assertAlmostEqual(shapely.union_all(filled).area, 100.0, places=6)

    def test_a_rung_grazing_the_outline_is_flagged(self):
        import shapely

        from src.terrain_mesh import _grazes

        # An L-shaped region: a rung from one arm to the other can pass a
        # hair's breadth from the inner corner at (5, 5).
        outline = shapely.Polygon([(0, 0), (10, 0), (10, 10), (5, 10), (5, 5), (0, 5)]).boundary
        clear = shapely.LineString([(0.0, 2.0), (10.0, 2.0)])
        grazing = shapely.LineString([(0.0, 4.895), (10.0, 5.095)])  # 5 mm below the corner
        self.assertEqual(list(_grazes([clear, grazing], outline)), [False, True])

    def test_a_rung_middle_goes_into_the_hole_of_a_face_too(self):
        import shapely

        from src.terrain_mesh import _key, _with_middles

        hole = [(4.0, 4.0), (6.0, 4.0), (6.0, 6.0), (4.0, 6.0)]
        face = shapely.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [hole])
        middle = np.array([5.0, 4.0])
        middles = {tuple(sorted((_key((4.0, 4.0)), _key((6.0, 4.0))))): middle}
        withd = _with_middles(face, middles)
        self.assertIn(tuple(middle), {tuple(p) for p in np.asarray(withd.interiors[0].coords)})

    def test_a_strip_too_narrow_for_rows_gets_no_grid_square(self):
        """4.5 m of ground between two outlines: a 2 m square fits in it, a
        row along each side does not. A lone square would only break up the
        ladder straight across it."""
        import shapely

        from src.terrain_mesh import LAND, ROW, _mesh_region

        axis = np.arange(0.0, 60.01, 2.0)
        frame = shapely.segmentize(shapely.box(0.0, 0.0, 60.0, 60.0), 2.0001)
        outer = shapely.difference(frame.buffer(8.0, join_style="mitre"), frame)
        strip = shapely.box(10.0, 9.3, 40.0, 13.8)
        taken = np.zeros((len(axis) - 1, len(axis) - 1), dtype=bool)
        faces, cells, inset, _ = _mesh_region(
            strip, LAND, frame, outer, axis, axis, taken, row_m=2.0, margin_m=0.7,
        )
        self.assertTrue(inset.is_empty)
        self.assertEqual(len(cells), 0)
        self.assertFalse(taken.any())
        self.assertTrue(faces)
        self.assertTrue(all(part == ROW for _, part in faces))

    def test_nested_polygons_are_all_found(self):
        import shapely

        from src.terrain_mesh import _parts

        nested = shapely.GeometryCollection([
            shapely.MultiPolygon([shapely.box(0, 0, 1, 1), shapely.box(2, 0, 3, 1)]),
            shapely.LineString([(0, 0), (5, 5)]),
        ])
        self.assertEqual(len(_parts(nested)), 2)
