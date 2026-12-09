"""Tests for src/facades/facets.py: walls grouped per plane, and classed."""

from __future__ import annotations

import unittest

import numpy as np
import shapely

from src.facades.facets import classify, wall_facets, wrap_round
from tests.test_buildings import box_feature


def box(identifier="0001", size=(10.0, 6.0, 9.0), at=(0.0, 0.0)):
    """A made-up building read as 3DBAG's would be."""
    from src.buildings import BuildingSet, _extract_feature

    transform = {"scale": [1.0, 1.0, 1.0], "translate": [0.0, 0.0, 0.0]}
    return _extract_feature(box_feature(identifier, size, at), transform, "2.2", BuildingSet())


def _area(tris):
    return float(0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum())


def _side(facet) -> tuple[int, int]:
    return tuple(int(v) for v in np.round(facet.normal[:2]))


class TestFacets(unittest.TestCase):
    """A facet is one plane of wall, whole, facing out."""

    def test_a_box_has_one_facet_per_side(self):
        """The south wall comes in two surfaces and makes one facet."""
        building = box()
        facets = wall_facets(building.wall_tris, building.wall_face)
        self.assertEqual(sorted(map(_side, facets)), [(-1, 0), (0, -1), (0, 1), (1, 0)])
        for facet in facets:
            with self.subTest(side=_side(facet)):
                width = 10.0 if _side(facet)[0] == 0 else 6.0
                self.assertAlmostEqual(facet.width, width)
                self.assertAlmostEqual(facet.outline.area, width * 9.0)

    def test_triangles_face_out_and_cover_the_facet(self):
        building = box()
        for facet in wall_facets(building.wall_tris, building.wall_face):
            tris, uv = facet.triangles()
            normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            self.assertTrue((normals @ facet.normal > 0).all(), _side(facet))
            self.assertAlmostEqual(_area(tris), facet.outline.area)
            self.assertEqual(uv.shape, (len(tris), 3, 2))

    def test_corners_are_the_source_vertices(self):
        """Walls have to meet the roof exactly: no point of a facet moves."""
        building = box()
        source = {tuple(p) for p in building.wall_tris.reshape(-1, 3)}
        for facet in wall_facets(building.wall_tris, building.wall_face):
            tris, _ = facet.triangles()
            self.assertTrue({tuple(p) for p in tris.reshape(-1, 3)} <= source)

    def test_walls_and_roof_close_up_apart_from_the_foot(self):
        """Each edge above the ground is shared by two faces: no crack
        between the facets, nor between a facet and the roof."""
        building = box()
        walls = [f.triangles()[0] for f in wall_facets(building.wall_tris, building.wall_face)]
        tris = np.concatenate(walls + [building.roof_tris])
        corners = {tuple(p): i for i, p in enumerate(np.unique(tris.reshape(-1, 3), axis=0))}
        edges: dict = {}
        for t in tris:
            ids = [corners[tuple(p)] for p in t]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                key = tuple(sorted((ids[a], ids[b])))
                edges[key] = edges.get(key, 0) + 1
        z = {i: p[2] for p, i in corners.items()}
        open_above = [k for k, n in edges.items() if n == 1 and max(z[k[0]], z[k[1]]) > 0.0]
        self.assertEqual(open_above, [])

    def test_a_hole_in_a_wall_stays_a_hole(self):
        from src.buildings import triangulate_surface

        outer = np.array([[0, 0, 0], [10, 0, 0], [10, 0, 9], [0, 0, 9]], dtype=float)
        hole = np.array([[4, 0, 0.5], [4, 0, 3.5], [6, 0, 3.5], [6, 0, 0.5]], dtype=float)
        tris = triangulate_surface([outer, hole])
        (facet,) = wall_facets(tris, np.zeros(len(tris), dtype=np.int32))
        self.assertEqual(len(facet.outline.interiors), 1)
        self.assertAlmostEqual(_area(facet.triangles()[0]), 90.0 - 6.0)

    def test_wall_u_runs_on_round_the_corner(self):
        """Contract 4.3: u is metres round the footprint, so the bricks of
        one wall carry on round the corner into the next."""
        building = box()
        facets = wall_facets(building.wall_tris, building.wall_face)
        wrap_round(facets, building.footprint)
        spans = sorted(
            (f.outline.bounds[0] + f.u_shift, f.outline.bounds[2] + f.u_shift) for f in facets
        )
        self.assertAlmostEqual(spans[0][0], 0.0)
        for (_, end), (start, _) in zip(spans, spans[1:]):
            self.assertAlmostEqual(end, start)
        self.assertAlmostEqual(spans[-1][1], 32.0)


class TestClasses(unittest.TestCase):
    """What stands in front of a wall decides its class."""

    @staticmethod
    def _facets(buildings, public):
        facets = [wall_facets(b.wall_tris, b.wall_face) for b in buildings]
        classify(facets, np.zeros((len(buildings), 2)), [b.footprint for b in buildings], public)
        return {(i, _side(f)): f for i, mine in enumerate(facets) for f in mine}

    def _kinds(self, buildings, public):
        return {key: f.kind for key, f in self._facets(buildings, public).items()}

    def test_shared_wall_blind_front_on_the_road_street_back_yard(self):
        west, east = box("0001"), box("0002", at=(10.0, 0.0))
        road = shapely.box(-5.0, -12.0, 25.0, -2.0)
        kinds = self._kinds([west, east], [road])
        self.assertEqual(kinds[(0, (1, 0))], "blind")
        self.assertEqual(kinds[(1, (-1, 0))], "blind")
        self.assertEqual(kinds[(0, (0, -1))], "street")
        self.assertEqual(kinds[(0, (0, 1))], "yard")

    def test_a_wall_under_two_and_a_half_metres_is_narrow(self):
        """And still says it faces the street: a porch recess is where the
        front door goes."""
        facets = self._facets([box(size=(2.0, 6.0, 9.0))], [shapely.box(-5, -12, 25, -2)])
        self.assertEqual(facets[(0, (0, -1))].kind, "narrow")
        self.assertEqual(facets[(0, (0, -1))].front, "street")

    def test_a_road_behind_another_building_is_not_in_front(self):
        back, front = box("0001"), box("0002", at=(0.0, -12.0))
        road = shapely.box(-5.0, -30.0, 25.0, -15.0)
        kinds = self._kinds([back, front], [road])
        self.assertEqual(kinds[(0, (0, -1))], "yard")
        self.assertEqual(kinds[(1, (0, -1))], "street")


if __name__ == "__main__":
    unittest.main()
