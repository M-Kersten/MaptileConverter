"""Tests for src/buildings.py."""

from __future__ import annotations

import unittest

import numpy as np

from src.buildings import (
    _newell_normal,
    _plane_basis,
    decode_vertices,
    is_degenerate_surface,
    triangulate_surface,
)


class TestCityJSON(unittest.TestCase):
    def test_transform_is_applied(self):
        """Quantised vertices must come back as real RD coordinates."""
        transform = {"scale": [0.001, 0.001, 0.001], "translate": [136000.0, 455000.0, 0.0]}
        decoded = decode_vertices([[1000, 2000, 3000]], transform)
        np.testing.assert_allclose(decoded[0], [136001.0, 455002.0, 3.0])

    def test_newell_normal_points_up_for_ccw_ring(self):
        ring = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
        np.testing.assert_allclose(_newell_normal(ring), [0, 0, 1], atol=1e-9)

    def test_plane_basis_is_right_handed(self):
        for normal in (
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.3, -0.5, 0.81]) / np.linalg.norm([0.3, -0.5, 0.81]),
        ):
            u, v = _plane_basis(normal)
            np.testing.assert_allclose(np.cross(u, v), normal, atol=1e-9)

    def test_triangulates_square(self):
        ring = np.array([[0, 0, 5], [10, 0, 5], [10, 10, 5], [0, 10, 5]], dtype=float)
        tris = triangulate_surface([ring])
        self.assertEqual(len(tris), 2)
        area = sum(
            0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) for t in tris
        )
        self.assertAlmostEqual(area, 100.0)

    def test_triangulates_ring_with_hole(self):
        outer = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], dtype=float)
        hole = np.array([[3, 3, 0], [3, 7, 0], [7, 7, 0], [7, 3, 0]], dtype=float)
        tris = triangulate_surface([outer, hole])
        area = sum(
            0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) for t in tris
        )
        # 100 for the square minus 16 for the hole.
        self.assertAlmostEqual(area, 84.0, places=6)

    def test_triangulates_vertical_wall(self):
        """Walls are vertical, which is the degenerate case for XY projection."""
        wall = np.array(
            [[0, 0, 0], [0, 0, 10], [10, 0, 10], [10, 0, 0]], dtype=float
        )
        tris = triangulate_surface([wall])
        area = sum(
            0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) for t in tris
        )
        self.assertAlmostEqual(area, 100.0)

    def test_winding_follows_surface_normal(self):
        ring = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], dtype=float)
        expected = _newell_normal(ring)
        for tri in triangulate_surface([ring]):
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            self.assertGreater(float(normal @ expected), 0.0)

    def test_non_planar_surface_still_triangulates(self):
        """LoD2.2 roof faces are not exactly planar."""
        ring = np.array(
            [[0, 0, 0], [10, 0, 0.4], [10, 10, 0], [0, 10, -0.3]], dtype=float
        )
        self.assertEqual(len(triangulate_surface([ring])), 2)

    def test_degenerate_surface_is_detected(self):
        sliver = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=float)
        self.assertTrue(is_degenerate_surface([sliver]))
        self.assertFalse(
            is_degenerate_surface(
                [np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)]
            )
        )


def box_feature(identifier="0001", size=(10.0, 6.0, 9.0), at=(0.0, 0.0), attributes=None):
    """A made-up CityJSONFeature: a box on the ground, its south wall in two
    surfaces, as 3DBAG gives a Building with one BuildingPart."""
    w, d, h = size
    x, y = at
    vertices = [
        [x, y, 0], [x + w, y, 0], [x + w, y + d, 0], [x, y + d, 0],
        [x, y, h], [x + w, y, h], [x + w, y + d, h], [x, y + d, h],
        [x + w / 2, y, 0], [x + w / 2, y, h],
    ]
    shell = [
        [[0, 3, 2, 1]],  # ground, facing down
        [[0, 8, 9, 4]], [[8, 1, 5, 9]],  # south, in two
        [[1, 2, 6, 5]], [[2, 3, 7, 6]], [[3, 0, 4, 7]],
        [[4, 9, 5, 6, 7]],  # roof
    ]
    part = f"NL.IMBAG.Pand.{identifier}-0"
    return {
        "CityObjects": {
            f"NL.IMBAG.Pand.{identifier}": {
                "type": "Building", "children": [part],
                "attributes": {"b3_h_maaiveld": 0.0, "b3_h_dak_max": h,
                               "oorspronkelijkbouwjaar": 1930, **(attributes or {})},
            },
            part: {"type": "BuildingPart", "geometry": [{
                "type": "Solid", "lod": "2.2", "boundaries": [shell],
                "semantics": {
                    "surfaces": [{"type": "GroundSurface"}, {"type": "WallSurface"},
                                 {"type": "RoofSurface"}],
                    "values": [[0, 1, 1, 1, 1, 1, 2]],
                },
            }]},
        },
        "vertices": vertices,
    }


class TestExtraction(unittest.TestCase):
    """What the facades need survives the reading of a feature."""

    def _building(self):
        from src.buildings import BuildingSet, _extract_feature

        transform = {"scale": [1.0, 1.0, 1.0], "translate": [0.0, 0.0, 0.0]}
        return _extract_feature(box_feature(), transform, "2.2", BuildingSet())

    def test_each_wall_triangle_knows_its_surface(self):
        building = self._building()
        self.assertEqual(len(building.wall_face), len(building.wall_tris))
        self.assertEqual(sorted(set(building.wall_face.tolist())), [0, 1, 2, 3, 4])
        self.assertEqual(len(building.roof_face), len(building.roof_tris))

    def test_the_footprint_is_the_ground_surface(self):
        building = self._building()
        self.assertAlmostEqual(building.footprint.area, 60.0)
        self.assertAlmostEqual(building.footprint_m2, 60.0)


class TestArchetypes(unittest.TestCase):
    """What a building is decides its facade, where its era cannot."""

    @staticmethod
    def _building(**kwargs):
        from src.buildings import Building

        defaults = dict(
            identifier="NL.IMBAG.Pand.0001",
            wall_tris=np.zeros((0, 3, 3)),
            roof_tris=np.zeros((0, 3, 3)),
            ground_z_nap=0.0,
            roof_max_nap=10.0,
            wall_top_nap=10.0,
            floors=3,
        )
        defaults.update(kwargs)
        return Building(**defaults)

    def test_a_church_is_monumental(self):
        """The Dom: 104 m, built 1382, and no storey count in the BAG."""
        from src.buildings import ARCH_MONUMENTAL, classify_archetype

        dom = self._building(
            roof_max_nap=104.3,
            wall_top_nap=104.3,
            build_year=1382,
            storeys_known=False,
            footprint_m2=378.0,
        )
        self.assertEqual(classify_archetype(dom), ARCH_MONUMENTAL)

    def test_a_modern_tower_is_not_monumental(self):
        """Height alone must not make something historic."""
        from src.buildings import ARCH_MONUMENTAL, classify_archetype

        tower = self._building(
            roof_max_nap=90.0,
            wall_top_nap=90.0,
            build_year=2017,
            storeys_known=False,
            footprint_m2=900.0,
        )
        self.assertNotEqual(classify_archetype(tower), ARCH_MONUMENTAL)

    def test_a_wide_low_building_is_industrial(self):
        from src.buildings import ARCH_INDUSTRIAL, classify_archetype

        shed = self._building(
            roof_max_nap=8.0,
            wall_top_nap=8.0,
            build_year=1995,
            footprint_m2=4200.0,
        )
        self.assertEqual(classify_archetype(shed), ARCH_INDUSTRIAL)

    def test_a_small_home_is_a_house(self):
        from src.buildings import ARCH_HOUSE, classify_archetype

        house = self._building(
            roof_max_nap=9.0,
            wall_top_nap=7.0,
            build_year=1912,
            function=0,
            footprint_m2=78.0,
        )
        self.assertEqual(classify_archetype(house), ARCH_HOUSE)

    def test_a_large_home_is_an_apartment_block(self):
        from src.buildings import ARCH_APARTMENT, classify_archetype

        block = self._building(
            roof_max_nap=28.0,
            wall_top_nap=28.0,
            build_year=1975,
            function=0,
            footprint_m2=900.0,
        )
        self.assertEqual(classify_archetype(block), ARCH_APARTMENT)

    def test_a_turbine_is_a_structure(self):
        """The Hazeldonk turbine (pand 0879100000024198): 136 m, no storeys,
        no function, classed until now as 45 storeys of flats."""
        from src.buildings import ARCH_STRUCTURE, classify_archetype

        turbine = self._building(
            roof_max_nap=136.0, wall_top_nap=136.0, floors=45, build_year=2014,
            storeys_known=False, footprint_m2=20.0,
        )
        self.assertEqual(classify_archetype(turbine), ARCH_STRUCTURE)

    def test_a_stray_roof_point_does_not_make_a_mast(self):
        """Beside the Dom tower a shed of 83 m2 peaks at 83 m in 3DBAG, from
        one stray point; its 70th percentile is 16 m."""
        from src.buildings import ARCH_STRUCTURE, classify_archetype

        shed = self._building(
            ground_z_nap=5.0, roof_max_nap=82.9, wall_top_nap=82.9, build_year=1450,
            footprint_m2=82.7, roof_70p_nap=16.2,
        )
        self.assertNotEqual(classify_archetype(shed), ARCH_STRUCTURE)
