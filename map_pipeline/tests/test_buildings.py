"""Tests for src/buildings.py: CityJSON, ground floors, archetypes."""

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


class TestGroundFloorSplit(unittest.TestCase):
    """Cutting a wall at the first-floor line must not lose or move any surface."""

    @staticmethod
    def _area(triangles):
        if len(triangles) == 0:
            return 0.0
        return float(
            sum(
                0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0]))
                for t in triangles
            )
        )

    def test_area_is_conserved(self):
        from src.buildings import split_walls_at_height

        rng = np.random.default_rng(11)
        walls = rng.random((500, 3, 3)) * np.array([12.0, 12.0, 9.0])
        lower, upper = split_walls_at_height(walls, np.full(len(walls), 3.6))
        self.assertAlmostEqual(
            self._area(walls), self._area(lower) + self._area(upper), places=6
        )

    def test_nothing_crosses_the_cut(self):
        from src.buildings import split_walls_at_height

        rng = np.random.default_rng(12)
        walls = rng.random((300, 3, 3)) * np.array([10.0, 10.0, 8.0])
        lower, upper = split_walls_at_height(walls, np.full(len(walls), 4.0))
        if len(lower):
            self.assertLessEqual(lower[:, :, 2].max(), 4.0 + 1e-9)
        if len(upper):
            self.assertGreaterEqual(upper[:, :, 2].min(), 4.0 - 1e-9)

    def test_wall_entirely_below_or_above_is_untouched(self):
        from src.buildings import split_walls_at_height

        below = np.array([[[0, 0, 0], [2, 0, 0], [0, 0, 1]]], dtype=float)
        lower, upper = split_walls_at_height(below, np.array([3.0]))
        self.assertEqual(len(lower), 1)
        self.assertEqual(len(upper), 0)

        above = np.array([[[0, 0, 5], [2, 0, 5], [0, 0, 7]]], dtype=float)
        lower, upper = split_walls_at_height(above, np.array([3.0]))
        self.assertEqual(len(lower), 0)
        self.assertEqual(len(upper), 1)

    def test_each_building_is_cut_at_its_own_height(self):
        """The cut follows the terrain, so it cannot be one global plane."""
        from src.buildings import split_walls_at_height

        walls = np.array(
            [
                [[0, 0, 0], [2, 0, 0], [0, 0, 10]],
                [[0, 0, 0], [2, 0, 0], [0, 0, 10]],
            ],
            dtype=float,
        )
        lower, _ = split_walls_at_height(walls, np.array([2.0, 8.0]))
        self.assertLess(self._area(lower[:1]), self._area(lower[1:]))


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
            footprint_m2=1100.0,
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

    def test_a_wind_turbine_is_not_a_block_of_flats(self):
        """Hazeldonk's turbine (pand 0879100000024198): 15.7 m2 of footprint,
        136 m tall, no storey count, no units. With no storeys and that height
        it was a 45-storey apartment block; a mast, a chimney or a turbine is
        closed, so its walls get no windows."""
        from src.buildings import (
            ARCH_APARTMENT, ARCH_CLOSED, ARCH_MONUMENTAL, classify_archetype, is_slender,
        )

        turbine = self._building(
            identifier="NL.IMBAG.Pand.0879100000024198", ground_z_nap=8.56,
            roof_max_nap=144.48, wall_top_nap=144.0, build_year=2023,
            storeys_known=False, footprint_m2=15.68, floors=1,
        )
        self.assertTrue(is_slender(turbine))
        self.assertEqual(classify_archetype(turbine), ARCH_CLOSED)
        # A slim tower of flats is not one: 15 by 15 metres, 60 high.
        tower = self._building(roof_max_nap=60.0, wall_top_nap=60.0, build_year=2005,
                               footprint_m2=225.0, floors=20, function=0)
        self.assertFalse(is_slender(tower))
        self.assertEqual(classify_archetype(tower), ARCH_APARTMENT)
        # A slender tower from 1450 is a church's, with its windows.
        bell = self._building(roof_max_nap=78.0, wall_top_nap=70.0, build_year=1450,
                              storeys_known=False, footprint_m2=80.0)
        self.assertTrue(is_slender(bell))
        self.assertEqual(classify_archetype(bell), ARCH_MONUMENTAL)

    def test_the_footprint_is_what_the_roofs_cover_where_the_register_says_less(self):
        """Rabobank's 106 m office (pand 18495) is registered on 88 m2 under
        roofs that cover 16,989 m2, and was a mast without a window. The
        footprint is the larger of the two, so it is an office again; the
        turbine, whose roof is its own 15.7 m2, stays a mast."""
        from src.building_shape import footprint_area
        from src.buildings import ARCH_CLOSED, ARCH_OFFICE, classify_archetype, is_slender
        from tests.helpers import _building

        office = _building("NL.IMBAG.Pand.0344100000018495", 0, 0, 120, 140, height=106.0,
                           year=1984, floors=37)
        office.function, office.storeys_known = 2, False
        office.footprint_m2 = 87.84
        self.assertEqual(classify_archetype(office), ARCH_CLOSED, "what the register alone made of it")
        office.footprint_m2 = footprint_area(87.84, office.roof_tris)
        self.assertAlmostEqual(office.footprint_m2, 120 * 140)
        self.assertEqual(classify_archetype(office), ARCH_OFFICE)
        turbine = _building("NL.IMBAG.Pand.0879100000024198", 0, 0, 4.0, 3.92, height=136.0, year=2023)
        turbine.footprint_m2 = footprint_area(15.68, turbine.roof_tris)
        self.assertTrue(is_slender(turbine))
        # Where the register has more than the roofs show, the register's.
        self.assertEqual(footprint_area(900.0, turbine.roof_tris), 900.0)
        self.assertEqual(footprint_area(None, np.zeros((0, 3, 3))), 0.0)

    def test_a_tall_building_people_use_without_an_opening_is_listed(self):
        """Of three 20 m buildings with a wall that can hold an opening, the
        office has a window and the block of flats none; a hall nobody is in
        is not asked for one, nor a 6 m house."""
        from types import SimpleNamespace

        from src.buildings import ARCH_APARTMENT, ARCH_INDUSTRIAL, ARCH_OFFICE, BuildingSet
        from src.checks import CheckReport
        from src.checks.buildings import check_bare_buildings
        from tests.helpers import _building

        rows = [("office", 20.0, ARCH_OFFICE, 2), ("flats", 20.0, ARCH_APARTMENT, 0),
                ("hall", 20.0, ARCH_INDUSTRIAL, 3), ("house", 6.0, ARCH_APARTMENT, 0)]
        owners = []
        for i, (name, height, archetype, function) in enumerate(rows):
            building = _building(f"NL.IMBAG.Pand.{name}", 30 * i, 0, 30 * i + 10, 10, height=height)
            building.archetype, building.function = archetype, function
            owners.append(building)
        from src.stages import Objects

        run = SimpleNamespace(objects=Objects(
            buildings=BuildingSet(owners),
            walls=SimpleNamespace(openings=[SimpleNamespace(building=0, kind="window")]),
            wall_plan=SimpleNamespace(chosen={(i, 0) for i in range(4)}),
        ))
        report = CheckReport()
        check_bare_buildings(report, run)
        (check,) = report.checks
        self.assertEqual((check.name, check.passed, check.severity),
                         ("tall_buildings_have_openings", False, "warning"))
        self.assertTrue(check.detail.endswith(": NL.IMBAG.Pand.flats"), check.detail)
