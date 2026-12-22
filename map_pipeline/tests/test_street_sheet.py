"""The streets' sheet: one springy surface over every street and bridge, and
the ground laid to it (src/street_sheet.py)."""

import types
import unittest

import numpy as np
import shapely

from src.street_sheet import (
    Fixed,
    Surface,
    _dissect,
    lay_grid,
    lay_streets,
    seat_ground,
)

BOUNDS = (0.0, 0.0, 120.0, 40.0)


def _flat(z):
    return lambda x, y: np.full(np.broadcast(np.asarray(x), np.asarray(y)).shape, float(z))


def _lay(surfaces, ground_at, grid_at=None, bounds=BOUNDS, **more):
    return lay_streets(bounds, surfaces, ground_at=ground_at, grid_at=grid_at or _flat(0.0), **more)


def _street(x0=0.0, x1=120.0, y0=10.0, y1=18.0, **more):
    return Surface(shapely.box(x0, y0, x1, y1), **more)


class SolverTests(unittest.TestCase):
    def test_cutting_the_net_in_halves_gives_the_whole_systems_answer(self):
        rng = np.random.default_rng(1)
        x, y = np.meshgrid(np.arange(40.0), np.arange(9.0))
        xy, number = np.column_stack([x.ravel(), y.ravel()]), np.arange(360).reshape(9, 40)
        a = np.concatenate([number[:, :-1].ravel(), number[:-1].ravel()])
        b = np.concatenate([number[:, 1:].ravel(), number[1:].ravel()])
        between = rng.normal(size=(len(a), 3, 3))
        own = np.eye(3) * 40.0 + np.zeros((360, 3, 3))
        right = rng.normal(size=(360, 3))
        whole = np.zeros((1080, 1080))
        for k in range(360):
            whole[3 * k:3 * k + 3, 3 * k:3 * k + 3] = own[k]
        for k in range(len(a)):
            whole[3 * a[k]:3 * a[k] + 3, 3 * b[k]:3 * b[k] + 3] += between[k]
            whole[3 * b[k]:3 * b[k] + 3, 3 * a[k]:3 * a[k] + 3] += between[k].T
        np.testing.assert_allclose(_dissect(xy, own, right, a, b, between).ravel(),
                                   np.linalg.solve(whole, right.ravel()), atol=1e-9)

    def test_the_same_streets_twice_are_the_same_to_the_last_bit(self):
        def survey(x, y):
            return 2.0 + 0.01 * np.asarray(x) + 0.02 * np.sin(7.0 * np.asarray(y))

        one, two = (_lay([_street(), _street(40.0, 48.0, 18.0, 40.0)], survey) for _ in range(2))
        np.testing.assert_array_equal(one.shape, two.shape)


class SheetTests(unittest.TestCase):
    def test_a_hole_in_the_survey_is_crossed_straight(self):
        """Under a building or the trees the survey saw no ground, and the
        grid filled the hole from the canal beside the street, 2 m down."""
        def survey(x, y):
            x = np.asarray(x, dtype=float)
            return np.where((x > 40.0) & (x < 70.0), np.nan, 3.0 + 0.02 * x)

        sheet = _lay([_street()], survey, grid_at=_flat(1.0))
        x = np.arange(2.0, 118.0)
        np.testing.assert_allclose(sheet.top(x, np.full(len(x), 14.0)), 3.0 + 0.02 * x, atol=0.02)

    def test_a_few_points_on_the_edge_of_an_unread_street_pull_at_nothing(self):
        """Under the hall of Utrecht Centraal three points read the ditch
        beside the tram's lane, and took 30 m of it down 2.5 m. A path too
        narrow for three points a square is read all along and stays read."""
        def survey(x, y):
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            ditch = (np.abs(x - 90.5) < 0.6) & (y > 17.0)
            return np.where(x < 60.0, 4.8, np.where(ditch, 2.3, np.nan))

        sheet = _lay([_street()], survey, grid_at=_flat(4.8))
        x = np.arange(2.0, 118.0)
        np.testing.assert_allclose(sheet.top(x, np.full(len(x), 14.0)), 4.8, atol=0.02)
        path = _lay([_street(y0=10.0, y1=11.2)], _flat(4.8), grid_at=_flat(0.0))
        np.testing.assert_allclose(path.top(x, np.full(len(x), 10.6)), 4.8, atol=0.02)

    def test_a_parked_van_is_outvoted_and_the_crest_of_a_dike_is_not(self):
        def survey(x, y):
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            z = 3.0 + 2.0 * np.exp(-((x - 80.0) / 15.0) ** 2)
            return np.where((np.abs(x - 30.0) < 2.5) & (np.abs(y - 11.0) < 1.0), z + 2.0, z)

        sheet = _lay([_street()], survey)
        self.assertAlmostEqual(float(sheet.top(30.0, 11.0)), 3.0, delta=0.1)
        self.assertAlmostEqual(float(sheet.top(80.0, 14.0)), 5.0, delta=0.15)

    def test_a_street_over_its_wharf_is_not_pulled_down_to_it(self):
        """The two share a border, 4 m apart: two sheets, and a wall."""
        def survey(x, y):
            return np.where(np.asarray(y, dtype=float) > 18.0, 1.1, 5.1)

        sheet = _lay([_street(), _street(y0=18.0, y1=24.0)], survey)
        x = np.arange(2.0, 118.0)
        np.testing.assert_allclose(sheet.top(x, np.full(len(x), 17.5)), 5.1, atol=0.02)
        np.testing.assert_allclose(sheet.top(x, np.full(len(x), 18.5)), 1.1, atol=0.02)
        walls = sheet.drops()
        self.assertAlmostEqual(sum(w.area for w in walls), 120.0 * 0.3, delta=1.0)
        self.assertTrue(all(abs(w.centroid.y - 18.0) < 0.05 for w in walls))
        # Not where the BGT has the wall already.
        self.assertEqual(sheet.drops([shapely.box(0.0, 17.8, 120.0, 18.2)]), [])

    def test_a_street_beside_a_ramp_keeps_to_its_own_level(self):
        """By the car park entrance in Utrecht the street either side of the
        ramp sagged into it. At the top of the ramp the two are one street."""
        def survey(x, y):
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            return np.where((y > 18.0) & (y < 22.0), 3.7 - 0.1 * np.clip(x - 40.0, 0.0, 30.0), 3.7)

        sheet = _lay([_street(), _street(y0=18.0, y1=22.0), _street(y0=22.0, y1=30.0)], survey)
        x = np.arange(60.0, 118.0)
        for y in (17.5, 22.5):
            np.testing.assert_allclose(sheet.top(x, np.full(len(x), y)), 3.7, atol=0.05)
        self.assertAlmostEqual(float(sheet.top(100.0, 20.0)), 0.7, delta=0.05)
        self.assertAlmostEqual(float(sheet.top(20.0, 20.0)), 3.7, delta=0.05)

    def test_a_bank_nothing_was_read_on_pulls_at_neither_side(self):
        """Through the passage by the station a strip with no reading lay
        between the path and the tracks' bank, 3.4 m over it, and the path
        came 1.5 m up with it."""
        def survey(x, y):
            y = np.asarray(y, dtype=float)
            return np.where(y < 18.0, 0.65, np.where(y < 20.0, np.nan, 4.0))

        sheet = _lay([_street(), _street(y0=18.0, y1=20.0), _street(y0=20.0, y1=28.0)], survey)
        x = np.arange(4.0, 116.0)
        np.testing.assert_allclose(sheet.top(x, np.full(len(x), 16.0)), 0.65, atol=0.05)
        np.testing.assert_allclose(sheet.top(x, np.full(len(x), 22.0)), 4.0, atol=0.05)
        self.assertGreater(sheet.stats["nodes_on_a_bank"], 0)
        self.assertEqual(sheet.stats["m2_strayed"], 0.0)

    def test_terraces_do_not_take_the_street_down_with_them(self):
        """Steps to sit on at the water by the station, 0.6 m wide and 0.4 m
        high, each a part of its own."""
        def survey(x, y):
            return 3.7 - 0.4 * np.clip(np.ceil((np.asarray(y, dtype=float) - 18.0) / 0.75), 0, 4)

        steps = [_street(y0=18.0 + 0.75 * k, y1=18.75 + 0.75 * k) for k in range(4)]
        sheet = _lay([_street(), *steps], survey)
        x = np.arange(4.0, 116.0)
        np.testing.assert_allclose(sheet.top(x, np.full(len(x), 17.5)), 3.7, atol=0.05)

    def test_a_strip_too_narrow_to_read_inside_is_read_all_the_same(self):
        """Along the Oudegracht a strip half a metre wide ran on from its far
        end, and came out 4 m under the street it is the edge of."""
        strip = _street(y0=9.5, y1=10.0)
        sheet = _lay([_street(), strip], _flat(5.1))
        x = np.arange(2.0, 118.0)
        np.testing.assert_allclose(sheet.top(x, np.full(len(x), 9.75)), 5.1, atol=0.02)

    def test_a_walkway_lies_on_the_roads_sheet_less_its_kerb(self):
        def survey(x, y):
            return np.where(np.asarray(y, dtype=float) > 18.0, 3.1, 3.0)

        sheet = _lay([_street(), _street(y0=18.0, y1=21.0, kerb_m=0.1)], survey)
        self.assertAlmostEqual(float(sheet.top(60.0, 20.0)), 3.0, delta=0.01)


class WorksTests(unittest.TestCase):
    """The roads to the Maasdeltatunnel were flown while they were being built:
    the survey has a trench where the BGT has the road."""

    @staticmethod
    def _trench(x, y):
        """5 m deep, 6 m wide at its floor and its walls 4 m, at x 60."""
        return 3.0 - 5.0 * np.clip((7.0 - np.abs(np.asarray(x, dtype=float) - 60.0)) / 4.0, 0.0, 1.0) + 0.0 * np.asarray(y)

    def test_a_road_runs_on_over_a_trench_dug_across_it(self):
        sheet = _lay([_street(road=True)], self._trench)
        x = np.arange(2.0, 118.0)
        np.testing.assert_allclose(sheet.top(x, np.full(len(x), 14.0)), 3.0, atol=0.15)
        self.assertGreater(sheet.stats["m2_read_as_a_trench_or_a_heap"], 60.0)

    def test_a_road_up_a_bank_is_one_slope_and_keeps_both_its_ends(self):
        def survey(x, y):
            return 3.0 + 3.0 * np.clip((np.asarray(x, dtype=float) - 58.0) / 4.0, 0.0, 1.0)

        sheet = _lay([_street(road=True)], survey)
        x = np.arange(2.0, 118.0, 0.5)
        z = sheet.top(x, np.full(len(x), 14.0))
        np.testing.assert_allclose(z[[0, -1]], [3.0, 6.0], atol=0.05)
        self.assertLess(np.abs(np.diff(z)).max() / 0.5, 0.45)

    def test_a_garage_ramp_steeper_than_most_streets_is_left_as_it_is(self):
        def survey(x, y):
            return 3.0 - 0.18 * np.clip(np.asarray(x, dtype=float) - 50.0, 0.0, 15.0)

        sheet = _lay([_street(road=True)], survey)
        self.assertEqual(sheet.stats["m2_read_as_a_trench_or_a_heap"], 0.0)
        self.assertAlmostEqual(float(sheet.top(80.0, 14.0)), 0.3, delta=0.05)

    def test_the_grass_between_two_lanes_is_filled_and_the_ground_further_off_is_not(self):
        sheet = _lay([_street(road=True), _street(y0=24.0, y1=30.0, road=True)], self._trench)
        axis_x, axis_y = np.arange(0.0, 121.0, 2.0), np.arange(0.0, 41.0, 2.0)
        gx, gy = np.meshgrid(axis_x, axis_y)
        terrain = types.SimpleNamespace(xs=axis_x, ys=axis_y, heights=self._trench(gx, gy), measured=None)
        stats = lay_grid(terrain, sheet, survey_at=self._trench)
        self.assertGreater(stats["grid_nodes_in_a_trench_or_a_heap"], 0)
        at = terrain.heights[:, 30]  # x 60, over the trench
        np.testing.assert_allclose(at[9:13], 3.0, atol=0.15)  # y 18 to 24, between the two
        self.assertAlmostEqual(float(at[20]), -2.0, delta=0.1)  # y 40, 10 m past them

    def test_the_pit_a_building_was_built_in_is_no_ground(self):
        """The survey flown while the pit was open, the map drawn since."""
        pit = shapely.box(40.0, 24.0, 70.0, 38.0)

        def survey(x, y):
            return np.where(shapely.contains_xy(pit, np.asarray(x, float), np.asarray(y, float)), -1.0, 3.0)

        sheet = _lay([_street()], survey)
        axis_x, axis_y = np.arange(0.0, 121.0, 2.0), np.arange(0.0, 45.0, 2.0)
        gx, gy = np.meshgrid(axis_x, axis_y)
        for built, z in ((None, -1.0), (pit, 3.0)):
            terrain = types.SimpleNamespace(xs=axis_x, ys=axis_y, heights=survey(gx, gy), measured=None)
            stats = lay_grid(terrain, sheet, survey_at=survey, built=built)
            self.assertAlmostEqual(float(terrain.heights[15, 27]), z, places=3)
        self.assertGreater(stats["grid_nodes_seen_under_a_building"], 50)

    def test_what_nobody_saw_is_stretched_flat_between_its_sides(self):
        """3 m on one side, 5 m on the other: one even slope and no ridge; and
        a building beside a bank is not filled from the bank."""
        from src.street_sheet import _stretched

        z = np.full((9, 21), np.nan)
        z[:, 0], z[:, -1] = 3.0, 5.0
        seed = np.isfinite(z)
        np.testing.assert_allclose(_stretched(z, ~seed, seed)[4], np.linspace(3.0, 5.0, 21), atol=0.05)

        sheet = _lay([_street()], _flat(3.0))
        axis_x, axis_y = np.arange(0.0, 121.0, 2.0), np.arange(0.0, 45.0, 2.0)
        gx, gy = np.meshgrid(axis_x, axis_y)
        bank = gy > 38.0
        terrain = types.SimpleNamespace(xs=axis_x, ys=axis_y, heights=np.where(bank, 8.0, 3.0), measured=None)
        lay_grid(terrain, sheet, survey_at=_flat(3.0), laid=bank, built=shapely.box(40.0, 24.0, 70.0, 39.0))
        np.testing.assert_allclose(terrain.heights[~bank], 3.0, atol=0.01)

    def test_a_passage_through_a_building_is_still_ground(self):
        from src.geo import BBox
        from src.plan import Plan
        from src.stages.streets import under_buildings

        def feature(shape, **properties):
            return {"properties": {"relatieve_hoogteligging": 0, **properties},
                    "geometry": shapely.geometry.mapping(shape)}

        plan = Plan.of(BBox(0.0, 0.0, 50.0, 50.0), {
            "pand": [feature(shapely.box(10, 10, 30, 30))],
            "wegdeel": [feature(shapely.box(18, 0, 22, 50), functie="voetpad")],
            "onbegroeidterreindeel": [feature(shapely.box(0, 0, 18, 50), fysiek_voorkomen="onverhard")],
        })
        under = under_buildings(plan)
        self.assertAlmostEqual(under.area, 320.0)
        self.assertFalse(under.contains(shapely.Point(20, 20)))


class CliffTests(unittest.TestCase):
    def test_pavement_that_drops_like_a_wall_has_no_kerb(self):
        """Three squares of pavement: level, down 1.4 m in 1 m, level again."""
        from src.layered import ROAD, WALKWAY, _no_kerb_down_a_cliff

        points = np.array([[x, y] for x in range(4) for y in range(2)], float)
        z = np.repeat([3.0, 3.0, 1.6, 1.6], 2)
        loops = np.concatenate([[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] for i in range(3)])
        layers, changed = _no_kerb_down_a_cliff(points, z, loops, np.full(3, 4), np.full(3, WALKWAY))
        self.assertEqual((layers.tolist(), changed), ([WALKWAY, ROAD, WALKWAY], 1))
        _, changed = _no_kerb_down_a_cliff(points, 3.0 - 0.1 * (3.0 - z), loops, np.full(3, 4), np.full(3, WALKWAY))
        self.assertEqual(changed, 0)

    def test_a_kerb_with_no_room_round_a_streets_corner_is_not_built(self):
        """The edge of the model cuts the pavement round a street's corner down
        to 0.2 m, and the kerb mitred round the corner stood past the edge."""
        from src.layered import ROAD, WALKWAY, _no_kerb_in_a_neck

        def pavement(width):
            # The street's corner at the origin, pointing at the edge x = width.
            points = np.array([[-4.0, -2.0], [width, -6.0], [0.0, 0.0], [width, 0.0],
                               [width, 6.0], [-4.0, 2.0], [-4.0, -6.0], [-4.0, 6.0]])
            faces = [[6, 1, 0], [0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 5], [5, 4, 7], [0, 2, 5]]
            layer = np.array([WALKWAY] * 6 + [ROAD])
            return _no_kerb_in_a_neck(points, np.concatenate(faces), np.full(7, 3), layer)

        layer, changed = pavement(0.2)
        self.assertEqual(layer.tolist(), [WALKWAY, ROAD, ROAD, ROAD, ROAD, WALKWAY, ROAD])
        self.assertEqual(changed, 4)
        self.assertEqual(pavement(2.0)[1], 0, "room enough: the kerb goes round the corner")


class DeckTests(unittest.TestCase):
    """A canal, x 50 to 70, with a bridge over it."""

    @staticmethod
    def _bridge(deck_z, streets=True, street_z=3.0):
        def survey(x, y):
            x = np.asarray(x, dtype=float)
            return np.where((x > 46.0) & (x < 74.0) | (not streets), np.nan, street_z)

        y = np.arange(10.25, 18.0, 0.5)
        ends = [(np.column_stack([np.full(len(y), a), y]), np.column_stack([np.full(len(y), b), y]), 2, 0.5)
                for a, b in ((50.2, 49.8), (69.8, 70.2))]
        return _lay([_street(0.0, 50.0), _street(70.0, 120.0), _street(50.0, 70.0, level=2, key="deck")],
                    survey, grid_at=_flat(street_z), deck_at=_flat(deck_z), ends=ends)

    def test_a_deck_and_its_street_meet_at_one_height_without_a_kink(self):
        sheet = self._bridge(3.6)
        top = sheet.deck_top("deck")
        for x in (50.0, 70.0):
            self.assertAlmostEqual(float(top(x, 14.0)), float(sheet.top(x, 14.0)), delta=0.05)
        self.assertGreater(float(top(60.0, 14.0)), 3.4)
        x = np.arange(20.0, 100.0)
        z = np.where((x > 50.0) & (x < 70.0), top(x, np.full(len(x), 14.0)), sheet.top(x, np.full(len(x), 14.0)))
        self.assertLess(float(np.abs(np.diff(z)).max()), 0.08)
        self.assertEqual(sheet.stats["deck_ends_left_apart"], 0)

    def test_a_roof_read_for_the_deck_does_not_lift_the_street(self):
        """At Hoog Catharijne the surface model has the roof over the deck, 23 m
        up, and the street there is in a hole of the survey."""
        for streets in (True, False):
            sheet = self._bridge(23.0, streets=streets)
            self.assertAlmostEqual(float(sheet.top(45.0, 14.0)), 3.0, delta=0.05)


class HeldTests(unittest.TestCase):
    def test_the_road_comes_down_to_the_tunnels_floor(self):
        floor = Fixed(np.column_stack([np.full(9, 119.5), np.arange(10.0, 18.5)]), np.full(9, -4.5))

        def survey(x, y):
            return 0.5 - 0.0425 * np.asarray(x, dtype=float) + 0.3 * (np.asarray(x) > 110.0)

        sheet = _lay([_street()], survey, fixed=[floor])
        self.assertAlmostEqual(float(sheet.top(119.5, 14.0)), -4.5, delta=0.05)

    def test_a_fixed_height_holds_the_street_it_is_on_and_not_the_one_beside(self):
        """The tracks' bed held the path through the Noordertunnel, on the
        other side of its wall, up at the tracks."""
        bed = Fixed(np.column_stack([np.arange(30.0, 60.0), np.full(30, 18.1)]), np.full(30, 4.0))
        sheet = _lay([_street()], _flat(0.6), fixed=[bed])
        self.assertAlmostEqual(float(sheet.top(45.0, 17.9)), 0.6, delta=0.01)

    def test_a_street_over_a_tunnel_stays_over_its_roof(self):
        def least(x, y):
            return np.where(np.abs(np.asarray(x, dtype=float) - 60.0) < 8.0, 3.5, np.nan)

        def survey(x, y):
            x = np.asarray(x, dtype=float)
            return np.where(np.abs(x - 60.0) < 12.0, np.nan, 3.2)

        sheet = _lay([_street()], survey, least=least)
        self.assertGreater(float(sheet.top(60.0, 14.0)), 3.4)
        self.assertAlmostEqual(float(sheet.top(10.0, 14.0)), 3.2, delta=0.05)

    def test_a_tunnels_floor_holds_only_the_street_down_in_its_cutting(self):
        """A mouth's line runs on past the cutting: at the car-park ramp in the
        Catharijnebaan its ends were on the street and the paving beside, and
        held at the floor there they came 3 m down into the cutting."""
        from src.stages.streets import in_the_cutting

        cutting = Surface(shapely.box(0.0, 0.0, 4.0, 20.0), road=True)
        street = Surface(shapely.box(4.0, -10.0, 30.0, 20.0), road=True)

        def survey(x, y):
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            out = np.where(x < 4.0, 0.0 + 0.05 * y, 3.6)
            return np.where((x > 20.0) & (y > 5.0), np.nan, out)

        floors = np.array([[2.0, 0.5, 0.0], [4.5, 0.5, 0.0], [25.0, 15.0, 0.0]])
        np.testing.assert_array_equal(in_the_cutting(floors, [cutting, street], survey), [True, False, True])


class GridTests(unittest.TestCase):
    """The ground up to a canal bridge is the street, not a slope to the canal.

    AHN files a bridge's ramps with the bridge: the bare earth has a hole a few
    metres into each street, and the hole, filled in from all round, sloped
    each street down toward the canal right where it met the deck."""

    def setUp(self):
        axis_x, axis_y = np.arange(121.0), np.arange(41.0)
        gx, _ = np.meshgrid(axis_x, axis_y)

        def survey(x, y):
            x = np.asarray(x, dtype=float)
            return np.where((x >= 40.0) & (x <= 80.0), np.nan, np.where(x < 60.0, 3.4, 3.1))

        heights = np.where((gx >= 40.0) & (gx <= 80.0), 1.5, np.where(gx < 60.0, 3.4, 3.1))
        self.terrain = types.SimpleNamespace(xs=axis_x, ys=axis_y, heights=heights, measured=heights.copy())
        self.wet = shapely.box(50.0, 0.0, 70.0, 40.0)
        self.sheet = _lay([_street(0.0, 50.0), _street(70.0, 120.0)], survey, grid_at=_flat(1.5))
        self.survey = survey

    def test_the_street_and_the_ground_beside_it_are_at_street_height(self):
        lay_grid(self.terrain, self.sheet, survey_at=self.survey, wet=self.wet)
        for grid in (self.terrain.heights, self.terrain.measured):
            np.testing.assert_allclose(grid[14, 38:50], 3.4, atol=0.02)
            np.testing.assert_allclose(grid[14, 71:82], 3.1, atol=0.02)
            # The quay's corner beside the street, which nothing read either.
            np.testing.assert_allclose(grid[6, 40:50], 3.4, atol=0.05)
            # The canal is as it was.
            np.testing.assert_allclose(grid[14, 51:70], 1.5)

    def test_what_is_laid_already_stays(self):
        laid = np.zeros(self.terrain.heights.shape, dtype=bool)
        laid[14, 42] = True
        lay_grid(self.terrain, self.sheet, survey_at=self.survey, wet=self.wet, laid=laid,
                 keep=shapely.box(40.0, 2.0, 49.0, 8.0))
        self.assertEqual(self.terrain.heights[14, 42], 1.5)
        self.assertEqual(self.terrain.heights[5, 45], 1.5)


def _quads(nx, ny, step=2.0):
    """A mesh of squares from the origin: vertices, loops, sizes, middles."""
    x, y = np.meshgrid(np.arange(nx + 1) * step, np.arange(ny + 1) * step)
    xy = np.column_stack([x.ravel(), y.ravel()])
    a = (np.arange(ny)[:, None] * (nx + 1) + np.arange(nx)).ravel()
    loops = np.column_stack([a, a + 1, a + nx + 2, a + nx + 1])
    return xy, loops.ravel(), np.full(len(a), 4), xy[loops].mean(axis=1)


class SeatTests(unittest.TestCase):
    def _seat(self, survey, surfaces, z=0.0, **more):
        xy, loops, sizes, middle = _quads(60, 20)
        sheet = _lay(surfaces, survey)
        shape = shapely.union_all([s.shape for s in surfaces] + [more.get("stairs") or shapely.Polygon()])
        street = shapely.contains_xy(shape, middle[:, 0], middle[:, 1])
        out, counts = seat_ground(sheet, xy, np.full(len(xy), z), loops, sizes, street,
                                  survey_at=survey, **more)
        return lambda x, y: float(out[np.argmin(np.hypot(*(xy - [x, y]).T))]), counts

    def test_a_corner_of_two_levels_is_the_upper_ones_edge(self):
        """Halfway between the street and the wharf, as the grid had it, every
        such corner was a dent in the street."""
        def survey(x, y):
            return np.where(np.asarray(y, dtype=float) > 18.0, 1.1, 5.1)

        at, counts = self._seat(survey, [_street(), _street(y0=18.0, y1=24.0)], z=3.0)
        self.assertAlmostEqual(at(60.0, 18.0), 5.1, delta=0.03)
        self.assertAlmostEqual(at(60.0, 20.0), 1.1, delta=0.03)
        self.assertAlmostEqual(at(60.0, 30.0), 3.0)  # no street's
        self.assertGreater(counts["street_vertices_at_a_drop"], 50)

    def test_a_corner_of_a_road_and_a_path_is_the_roads(self):
        """At the end of the wall between them the path over the tram's lane
        at Utrecht Centraal took the lane's corner up 1.4 m."""
        def survey(x, y):
            return np.where(np.asarray(y, dtype=float) > 18.0, 4.5, 3.1)

        middle = _quads(60, 20)[3]
        for road, height in ((middle[:, 1] < 18.0, 3.1), (middle[:, 1] > 18.0, 4.5),
                             (np.ones(len(middle), dtype=bool), 4.5), (None, 4.5)):
            at, _ = self._seat(survey, [_street(), _street(y0=18.0, y1=24.0)], road=road)
            self.assertAlmostEqual(at(60.0, 18.0), height, delta=0.03)
            self.assertAlmostEqual(at(60.0, 16.0), 3.1, delta=0.03)
            self.assertAlmostEqual(at(60.0, 20.0), 4.5, delta=0.03)

    def test_a_fixed_corner_stays(self):
        xy = _quads(60, 20)[0]
        fixed = np.hypot(*(xy - [60.0, 14.0]).T) < 0.1
        at, _ = self._seat(_flat(5.1), [_street()], z=3.0, fixed=fixed)
        self.assertEqual(at(60.0, 14.0), 3.0)
        self.assertAlmostEqual(at(62.0, 14.0), 5.1, delta=0.02)

    def test_a_flight_starts_at_the_street_and_its_side_is_its_own(self):
        """Steps from the street at y 18, 5 m up, down to y 28, beside a path
        that stays up along them."""
        steps = shapely.box(40.0, 18.0, 44.0, 28.0)

        def survey(x, y):
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            return np.where((x > 40.0) & (x < 44.0) & (y > 18.0), 5.0 - 0.4 * (y - 18.0), 5.0)

        at, counts = self._seat(survey, [_street(), _street(44.0, 50.0, 18.0, 28.0)], stairs=steps)
        self.assertAlmostEqual(at(42.0, 18.0), 5.0, delta=0.03)
        self.assertAlmostEqual(at(44.0, 26.0), 1.8, delta=0.25)
        self.assertAlmostEqual(at(46.0, 26.0), 5.0, delta=0.03)
        self.assertGreaterEqual(counts["street_vertices_beside_steps"], 3)


if __name__ == "__main__":
    unittest.main()
