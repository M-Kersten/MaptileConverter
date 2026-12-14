"""Tests for src/sign_poles.py: where a traffic sign's pole stands."""

import unittest

import numpy as np

from tests.helpers import _building, _building_over, _rect_ring


def _deck_at(polygon, top):
    """`DeckPlan.at` over one deck: its top inside, and within `reach`."""
    import shapely

    def deck_at(x, y, reach=0.6):
        points = shapely.points(np.atleast_1d(x), np.atleast_1d(y))
        on = shapely.dwithin(polygon, points, reach) if reach > 0 else shapely.contains(polygon, points)
        return np.where(on, top, np.nan)

    return deck_at


class TestSignPoles(unittest.TestCase):
    """A canal 10 m wide runs north under a bridge from y 0 to 6, its top at
    5 m; a parapet 0.3 m thick stands along each side of the deck. Under the
    bridge is either the canal or, for a viaduct, a footpath at 1 m."""

    def _bridge(self, under="water"):
        import shapely

        from src.layered import ROAD, WALKWAY, GroundArea
        from src.sign_poles import Barrier, Site
        from src.surfaces import RoadPart

        deck = shapely.box(-2, 0, 12, 6)
        canal = shapely.box(0, -20, 10, 20)
        on_deck = _rect_ring(-2, 0.3, 12, 5.7)
        areas = [GroundArea([on_deck], ROAD, "asfalt", level=1)]
        roads = [RoadPart([on_deck], 1, level=1)]
        if under == "path":
            path = _rect_ring(0, -3, 10, 0.2)
            areas.append(GroundArea([path], WALKWAY, "tegels", level=0))
            roads.append(RoadPart([path], 8, level=0))
        low = 1.0 if under == "path" else 0.5  # the path, or the canal's water
        return Site(
            surface_at=lambda x, y: np.where((np.asarray(x) > 0) & (np.asarray(x) < 10), low, 4.0),
            deck_at=_deck_at(deck, 5.0),
            barriers=[Barrier(shapely.box(0, 0, 10, 0.3)), Barrier(shapely.box(0, 5.7, 10, 6)),
                      Barrier(deck, deck=True)],
            water_at=(lambda x, y: bool(canal.contains(shapely.Point(x, y)))) if under == "water" else None,
            roads=roads,
            areas=areas,
        )

    def test_a_ban_recorded_over_the_canal_stands_on_the_deck_inside_the_parapet(self):
        """The bike-parking ban on a bridge is recorded on the parapet's
        outer edge, over the water: it goes through the parapet to the deck,
        clear of its inner face, its foot on the deck."""
        from src.sign_poles import CLEAR_M, place_poles

        placed = place_poles(np.array([[5.0, -0.2], [5.0, 0.15]]), self._bridge())
        np.testing.assert_allclose(placed.xy, [[5.0, 0.3 + CLEAR_M]] * 2, atol=0.03)
        np.testing.assert_allclose(placed.foot, [5.0, 5.0])
        self.assertEqual(placed.mounted, 2)

    def test_a_sign_at_the_foot_of_a_viaducts_parapet_stays_on_the_path_under_it(self):
        """The BGT has the footpath under the deck where the sign was
        recorded and nothing above: the sign is for the path, not the deck."""
        from src.sign_poles import CLEAR_M, place_poles

        placed = place_poles(np.array([[5.0, 0.15], [5.0, -2.0]]), self._bridge(under="path"))
        np.testing.assert_allclose(placed.xy[0], [5.0, -CLEAR_M], atol=0.03)
        np.testing.assert_allclose(placed.foot, [1.0, 1.0])
        # Under the deck's edge reach but nowhere near a wall: as it was.
        np.testing.assert_allclose(placed.xy[1], [5.0, -2.0])

    def test_the_road_on_the_bridge_or_the_road_under_it(self):
        """With only road surfaces to ask, the nearest one's level says
        whether a point in a deck's outline is on the deck."""
        import shapely

        from src.sign_poles import Site
        from src.surfaces import RoadPart

        square = [_rect_ring(0, 0, 20, 10)]
        for level, expected in ((1, 6.0), (0, 0.0)):
            site = Site(surface_at=lambda x, y: np.zeros(np.shape(x)),
                        deck_at=_deck_at(shapely.box(0, 0, 20, 10), 6.0),
                        roads=[RoadPart(square, 1, level=level)])
            height, on = site.stand([5.0, 50.0], [5.0, 50.0])
            self.assertEqual(float(height[0]), expected)
            self.assertEqual(bool(on[0]), level == 1)
            self.assertEqual(float(height[1]), 0.0)

    def _quay(self, street_m):
        """A retaining wall from y 0 to 1 between a wharf at 1 m (south) and
        a street (north)."""
        import shapely

        from src.sign_poles import Barrier, Site
        from src.surfaces import RoadPart

        return Site(
            surface_at=lambda x, y: np.where(np.asarray(y) > 0.5, street_m, 1.0),
            barriers=[Barrier(shapely.box(-20, 0, 20, 1))],
            roads=[RoadPart([_rect_ring(-20, 1, 20, 10)], 1), RoadPart([_rect_ring(-20, -10, 20, 0)], 8)],
        )

    def test_a_pole_at_the_foot_of_a_quay_wall_goes_up_to_the_street(self):
        """Recorded on the wharf a step below the street it serves; beside a
        low wall it keeps its own side, fixed to the wall's face."""
        from src.sign_poles import CLEAR_M, place_poles

        high = place_poles(np.array([[0.0, -0.3]]), self._quay(4.0))
        np.testing.assert_allclose(high.xy[0], [0.0, 1.0 + CLEAR_M], atol=0.03)
        self.assertAlmostEqual(float(high.foot[0]), 4.0)
        low = place_poles(np.array([[0.0, -0.3]]), self._quay(1.4))
        np.testing.assert_allclose(low.xy[0], [0.0, -CLEAR_M], atol=0.03)
        self.assertAlmostEqual(float(low.foot[0]), 1.0)

    def test_a_pole_in_a_wall_comes_out_on_the_street(self):
        from src.sign_poles import CLEAR_M, place_poles

        placed = place_poles(np.array([[0.0, 0.4]]), self._quay(1.2))
        self.assertTrue(placed.keep[0])
        self.assertAlmostEqual(abs(float(placed.xy[0, 1]) - 0.5), 0.5 + CLEAR_M, delta=0.03)

    def test_a_pole_in_a_shop_is_moved_out_or_left_out(self):
        """Just inside a facade it is moved out, clear of it; three metres in
        there is no free ground near enough and it is left out."""
        from src.buildings import BuildingSet
        from src.sign_poles import CLEAR_M, Site, place_poles
        from src.street_objects import Footprints

        site = Site(surface_at=lambda x, y: np.full(np.shape(x), 2.0),
                    footprints=Footprints(BuildingSet([_building("NL.IMBAG.Pand.1", 0, 0, 10, 10)])))
        placed = place_poles(np.array([[5.0, 0.3], [5.0, 3.0]]), site)
        self.assertEqual((placed.moved, placed.dropped), (1, 1))
        self.assertLess(float(placed.xy[0, 1]), -CLEAR_M + 0.03)
        self.assertEqual(placed.keep.tolist(), [True, False])

    def test_a_pole_in_a_passage_under_a_building_stands(self):
        """A road through a building's base is ground, not the building."""
        import shapely

        from src.sign_poles import Site, place_poles
        from src.street_objects import Footprints

        _, passages, buildings = _building_over([(shapely.box(8, -5, 12, 15), "road")])
        site = Site(surface_at=lambda x, y: np.zeros(np.shape(x)), footprints=Footprints(buildings),
                    passages=[region for _, region, _, _ in passages.cut])
        placed = place_poles(np.array([[10.0, 5.0], [3.0, 5.0]]), site)
        np.testing.assert_allclose(placed.xy[0], [10.0, 5.0])
        self.assertEqual(placed.keep.tolist(), [True, False])

    def test_the_checks_find_a_pole_in_the_water_and_one_below_its_street(self):
        """A street at 4 m north of y 0.5 over a bank at 1 m, and a canal:
        a pole on the bank at the street's edge stands too low, one in the
        canal in the water, one on the street right."""
        import shapely

        from src.checks import CheckReport, check_signs
        from src.geo import BBox
        from src.sign_poles import Site
        from src.signs import Sign, SignSet
        from src.surfaces import RoadPart

        canal = shapely.box(20, -20, 30, 20)
        site = Site(surface_at=lambda x, y: np.where(np.asarray(y) > 0.5, 4.0, 1.0),
                    water_at=lambda x, y: bool(canal.contains(shapely.Point(x, y))),
                    roads=[RoadPart([_rect_ring(-20, 0.5, 20, 10)], 1)])
        xy = np.array([[0.0, 0.3], [25.0, 5.0], [-10.0, 5.0]])
        signs = SignSet(signs=[Sign(x, y, "C2", pole=i) for i, (x, y) in enumerate(xy)],
                        pole_xy=xy, pole_ground=np.array([1.0, 0.0, 4.0]), pole_top=np.full(3, 3.0),
                        site=site)
        report = CheckReport()
        check_signs(report, signs, BBox(-50, -50, 50, 50))
        found = {c.name: c for c in report.checks}
        self.assertFalse(found["signs_poles_stand_free"].passed)
        self.assertIn("1 poles in the water (poles 1)", found["signs_poles_stand_free"].detail)
        self.assertFalse(found["signs_feet_on_their_street"].passed)
        self.assertIn("(poles 0)", found["signs_feet_on_their_street"].detail)
        self.assertEqual(found["signs_feet_on_their_street"].severity, "warning")

    def test_signs_go_with_their_pole_and_out_with_it(self):
        from src.sign_poles import Placement, keep_placed
        from src.signs import Sign

        signs = [Sign(0.0, 0.0, "C2", pole=0), Sign(0.1, 0.0, "C3", pole=0),
                 Sign(9.0, 0.0, "E3", pole=1), Sign(5.0, 5.0, "C19", overhead=True),
                 Sign(20.0, 0.0, "B6", pole=2)]
        poles = np.array([[0.05, 0.0], [9.0, 0.0], [20.0, 0.0]])
        placed = Placement(np.array([[0.05, 0.5], [9.0, 0.0], [20.0, 0.0]]),
                           np.array([1.0, np.nan, 2.0]), np.array([True, False, True]))
        kept, xy, foot = keep_placed(signs, poles, placed)
        self.assertEqual([s.code for s in kept], ["C2", "C3", "C19", "B6"])
        self.assertEqual([s.pole for s in kept], [0, 0, -1, 1])
        self.assertAlmostEqual(kept[1].y, 0.5)
        self.assertEqual(len(xy), 2)
        np.testing.assert_allclose(foot, [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
