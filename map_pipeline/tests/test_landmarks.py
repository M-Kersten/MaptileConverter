"""Tests for src/landmarks.py."""

import unittest

import numpy as np

from tests.helpers import _building


class TestFacadeRegisters(unittest.TestCase):
    """Churches, monuments and shop boards, from fixtures."""

    _building = staticmethod(_building)

    def test_a_registered_church_gets_the_church_wall(self):
        import shapely

        from src.buildings import (
            ARCH_CHURCH, ARCH_HOUSE, ARCH_PARKING, BuildingSet, classify_archetype,
        )
        from src.landmarks import Landmarks, Monument, TypedArea, apply_landmarks

        church = self._building("church", 0, 0, 20, 12, height=11.0, year=1890, floors=2)
        house = self._building("house", 30, 0, 36, 10, height=9.0, year=1900, floors=3)
        garage = self._building("garage", 50, 0, 90, 30, height=12.0, year=1985, floors=4)
        monument = self._building("monument", 0, 30, 8, 40, height=12.0, year=None, floors=3)
        buildings = BuildingSet(buildings=[church, house, garage, monument])
        self.assertEqual(classify_archetype(church), ARCH_HOUSE, "a low church looks like a house")
        landmarks = Landmarks(
            areas=[
                TypedArea(shapely.box(-1, -1, 21, 13), ("kerk",), "Geertekerk"),
                # A block with a church somewhere in it: the house is not it.
                TypedArea(shapely.box(25, -5, 45, 20), ("huizenblok", "kerk"), ""),
                TypedArea(shapely.box(49, -1, 91, 31), ("parkeerdak, parkeerdek, parkeergarage",), ""),
            ],
            monuments=[Monument((4.0, 35.0), 36000, "Woningen en woningbouwcomplexen", "Woonhuis")],
        )
        stats = apply_landmarks(buildings, landmarks)
        self.assertEqual(stats["typed"], 2)
        self.assertEqual(stats["monuments"], 1)
        self.assertEqual(stats["from_top10nl"], 2)
        self.assertEqual(stats["from_monuments"], 0, "a listed house is still a house")
        self.assertEqual(church.landmark, "kerk")
        self.assertEqual(church.landmark_name, "Geertekerk")
        self.assertEqual((church.kind, garage.kind, house.kind), ("church", "parking", ""))
        self.assertEqual(house.landmark, "")
        self.assertEqual(classify_archetype(church), ARCH_CHURCH)
        self.assertEqual(classify_archetype(garage), ARCH_PARKING)
        self.assertEqual(monument.monument, 36000)
        self.assertEqual(monument.build_year, 1850, "a monument the BAG gives no year is old")

    def test_a_religious_monument_is_a_church(self):
        from src.buildings import ARCH_CHURCH, BuildingSet, classify_archetype
        from src.landmarks import Landmarks, Monument, apply_landmarks

        chapel = self._building("chapel", 0, 0, 10, 8, height=8.0, year=1700, floors=1)
        apply_landmarks(BuildingSet(buildings=[chapel]), Landmarks(monuments=[
            Monument((5.0, 4.0), 123, "Religieuze gebouwen", "Kerk en kerkonderdeel")
        ]))
        self.assertEqual(chapel.kind, "church")
        self.assertEqual(classify_archetype(chapel), ARCH_CHURCH)

    def test_the_registers_are_read(self):
        from src.landmarks import parse_monuments, parse_top10

        areas = parse_top10([
            {"properties": {"typegebouw": "huizenblok|klokkentoren", "naam": "Domtoren"},
             "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]]]}},
            {"properties": {"typegebouw": "huizenblok"},
             "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]]]}},
        ])
        self.assertEqual([(a.types, a.name) for a in areas], [(("huizenblok", "klokkentoren"), "Domtoren")])
        # Every type a kind is read from passes, not only churches and towers.
        mill = parse_top10([
            {"properties": {"typegebouw": "windmolen: korenmolen", "naam": "De Windotter"},
             "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]]]}},
        ])
        self.assertEqual([a.types for a in mill], [("windmolen: korenmolen",)])
        monuments = parse_monuments([{
            "geometry": {"type": "Point", "coordinates": [136941, 455423]},
            "properties": {"rijksmonument_nummer": 36123, "hoofdcategorie": "Religieuze gebouwen",
                           "subcategorie": "Kerk en kerkonderdeel"},
        }])
        self.assertEqual(monuments[0].number, 36123)

    def test_a_registered_windmill_gets_its_sails(self):
        from src.landmarks import windmill_sails

        mill = self._building("mill", 0, 0, 8, 8, height=20.0, year=1780, floors=1)
        mill.monument_subcategory = "Industrie- en poldermolen"
        sails = windmill_sails(mill)
        self.assertEqual(len(sails), 12 * 9, "an axle, four stocks, four lattices")
        points = sails.reshape(-1, 3)
        self.assertGreater(float(points[:, 2].min()), 0.0, "the sails clear the ground")
        self.assertGreater(float(points[:, 2].max()), 20.0, "and reach above the cap")
        # Out on the south-west side of the body, into the wind.
        self.assertLess(float(points[:, 0].mean()), 4.0)
        self.assertLess(float(points[:, 1].mean()), 4.0)
        normals = np.cross(sails[:, 1] - sails[:, 0], sails[:, 2] - sails[:, 0])
        self.assertTrue((np.linalg.norm(normals, axis=1) > 0).all())

    def test_a_turbine_is_as_tall_as_the_register_says(self):
        from src.landmarks import Turbine, parse_turbines, turbine_mesh

        turbines = parse_turbines([
            {"geometry": {"type": "Point", "coordinates": [137521.4, 486910.0]},
             "properties": {"ash": 91, "diam": 117, "wt_type": "Vestas V117"}},
            {"geometry": {"type": "Point", "coordinates": [1, 1]},
             "properties": {"ash": None, "diam": 10}},
        ])
        self.assertEqual(len(turbines), 1)
        mesh = turbine_mesh(Turbine((0.0, 0.0), 91.0, 117.0, ""), -4.0)
        top = float(mesh[:, :, 2].max())
        self.assertAlmostEqual(top, -4.0 + 91.0 + 58.5, delta=1.5)
        self.assertAlmostEqual(float(mesh[:, :, 2].min()), -4.0, places=6)
