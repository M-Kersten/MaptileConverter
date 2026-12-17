"""The walls the ground drops at (src/profiles.py)."""

import unittest
from types import SimpleNamespace

import numpy as np

from src.geo import BBox
from src.plan import Plan
from src.profiles import holding_walls, laid_ground


def _wall(x0, y0, x1, y1, kind="muur"):
    return {"geometry": {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]},
            "properties": {"type": kind}}


class HoldingWallsTests(unittest.TestCase):
    def test_a_wall_the_ground_falls_across_holds_it_back(self):
        plan = Plan.of(BBox(0.0, 0.0, 100.0, 100.0), {"scheiding_vlak": [
            _wall(0.0, 10.0, 20.0, 10.4),  # a ramp's wall: 3 m down on its north side
            _wall(0.0, 50.0, 20.0, 50.3),  # a garden wall on level ground
        ]})

        def survey(x, y):
            x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
            return np.where((y > 10.4) & (y < 20.0), 0.7, 3.7)

        walls = holding_walls(plan, survey)
        self.assertEqual(len(walls), 1)
        self.assertLess(walls[0].bounds[1], 11.0)

    def test_a_wall_holds_back_the_tracks_the_survey_could_not_see(self):
        """The yard by Utrecht Centraal lies under roofs, 4 m over the path at
        its wall's foot; a wall with nothing laid behind it proves nothing."""
        plan = Plan.of(BBox(0.0, 0.0, 100.0, 100.0), {"scheiding_vlak": [
            _wall(0.0, 10.0, 20.0, 10.4), _wall(0.0, 50.0, 20.0, 50.4),
        ]})
        axis = np.arange(0.0, 101.0, 2.0)
        rows = np.repeat(axis[:, None], len(axis), axis=1)
        terrain = SimpleNamespace(xs=axis, ys=axis, heights=np.where((rows > 10.2) | (rows > 50.2), 4.2, 0.6))

        def survey(x, y):
            x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
            return np.where((y < 10.2) | ((y > 30.0) & (y < 50.2)), 0.6, np.nan)

        self.assertEqual(holding_walls(plan, survey), [])
        self.assertIsNone(laid_ground(terrain, None))
        walls = holding_walls(plan, survey, laid_ground(terrain, (rows > 10.2) & (rows < 30.0)))
        self.assertEqual([w.bounds[1] for w in walls], [10.0])

    def test_a_wall_holds_back_a_yard_over_a_street_neither_of_which_was_seen(self):
        """Under the hall of Utrecht Centraal the survey saw neither the yard
        nor the tram's lane a metre below it, and the yard ran down over the
        rails."""
        import shapely

        from src.stages.ground import _laid_at
        from src.street_sheet import Surface, lay_streets

        plan = Plan.of(BBox(0.0, 0.0, 100.0, 100.0), {"scheiding_vlak": [_wall(20.0, 10.0, 80.0, 10.4)]})
        unseen = lambda x, y: np.full(np.broadcast(x, y).shape, np.nan)  # noqa: E731
        level = lambda x, y: np.full(np.broadcast(x, y).shape, 3.2)  # noqa: E731
        streets = lay_streets((0.0, 0.0, 100.0, 100.0), [Surface(shapely.box(0.0, 2.0, 100.0, 10.0))],
                              ground_at=lambda x, y: np.where(np.asarray(x) < 15.0, 3.2, np.nan), grid_at=level)
        axis = np.arange(0.0, 101.0, 2.0)
        rows = np.repeat(axis[:, None], len(axis), axis=1)
        terrain = SimpleNamespace(xs=axis, ys=axis, heights=np.where(rows > 10.2, 4.2, 3.2))
        run = SimpleNamespace(
            ground=SimpleNamespace(streets=streets), layout=SimpleNamespace(track_profiles=None),
            survey=SimpleNamespace(terrain=terrain),
        )
        yard = rows > 10.2
        self.assertEqual(holding_walls(plan, unseen, laid_ground(terrain, yard)), [])
        self.assertEqual(len(holding_walls(plan, unseen, _laid_at(run, yard))), 1)

    def test_a_noise_barrier_on_the_edge_of_the_yard_holds_it_back(self):
        """Beside Utrecht Centraal the BGT draws no wall under the barrier
        that ends the yard. One beside a road stands on the ground there."""
        import shapely

        plan = Plan.of(BBox(0.0, 0.0, 100.0, 100.0), {"scheiding_vlak": [
            _wall(0.0, 10.0, 20.0, 10.2, "geluidsscherm"), _wall(0.0, 50.0, 20.0, 50.2, "geluidsscherm"),
        ]})

        def survey(x, y):
            x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
            return np.where(((y > 10.1) & (y < 30.0)) | (y > 50.1), 4.2, 0.6)

        self.assertEqual(holding_walls(plan, survey), [])
        walls = holding_walls(plan, survey, yard=shapely.box(0.0, 10.2, 20.0, 30.0))
        self.assertEqual(len(walls), 1)
        self.assertLess(walls[0].bounds[1], 11.0)

    def test_a_quay_wall_away_from_the_water_holds_the_ground_back_too(self):
        """The sides of the Maasdeltatunnel's south cutting are quay walls in
        the BGT. At the water a quay wall is the harbour's."""
        water = {"geometry": {"type": "Polygon", "coordinates": [[[0.0, 60.0], [20.0, 60.0], [20.0, 80.0],
                                                                  [0.0, 80.0], [0.0, 60.0]]]},
                 "properties": {"type": "watergang"}}
        plan = Plan.of(BBox(0.0, 0.0, 100.0, 100.0), {
            "scheiding_vlak": [
                _wall(0.0, 10.0, 20.0, 10.4, "kademuur"),  # beside a cutting
                _wall(0.0, 59.6, 20.0, 60.0, "kademuur"),  # at the water
            ],
            "waterdeel": [water],
        })

        def survey(x, y):
            x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
            return np.where(((y > 10.4) & (y < 20.0)) | (y > 60.0), 0.7, 3.7)

        walls = holding_walls(plan, survey)
        self.assertEqual(len(walls), 1)
        self.assertLess(walls[0].bounds[1], 11.0)


if __name__ == "__main__":
    unittest.main()
