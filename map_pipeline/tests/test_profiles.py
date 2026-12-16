"""The walls the ground drops at (src/profiles.py)."""

import unittest

import numpy as np

from src.geo import BBox
from src.plan import Plan
from src.profiles import holding_walls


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
