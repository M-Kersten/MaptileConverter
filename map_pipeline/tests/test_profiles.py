"""The heights the streets are built at: one smooth surface per part, from
what the survey measured inside it; and the walls the ground drops at."""

import unittest

import numpy as np

from src.geo import BBox
from src.layered import ROAD, GroundArea
from src.plan import Plan
from src.profiles import fit_streets, holding_walls


def _ring(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)


def _street_and_ramp():
    """A street 3.7 m up, x 0..20, with a ramp in its own part along y 8..11
    that falls to 0.7 m at x 20. The survey sees both; the grid the ground
    was built on smoothed the ramp into the street beside it."""

    def survey(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        on_ramp = (y > 8.0) & (y < 11.0)
        return np.where(on_ramp, 3.7 - 3.0 * np.clip(x, 0, 20) / 20.0, 3.7 + 0.01 * np.sin(3 * x))

    def grid(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        # Two metres either side of the ramp dragged half way down to it.
        z = survey(x, y)
        near = (y > 6.0) & (y < 13.0) & ~((y > 8.0) & (y < 11.0))
        return np.where(near, (z + survey(x, np.full_like(y, 9.5))) / 2.0, z)

    areas = [
        GroundArea(rings=[_ring(0, 0, 20, 8)], layer=ROAD, material="Asfalt"),
        GroundArea(rings=[_ring(0, 8, 20, 11)], layer=ROAD, material="Asfalt"),
        GroundArea(rings=[_ring(0, 11, 20, 19)], layer=ROAD, material="Asfalt"),
    ]
    # A mesh of quads a metre square, every face road.
    xs, ys = np.meshgrid(np.arange(0.0, 21.0), np.arange(0.0, 20.0))
    xy = np.column_stack([xs.ravel(), ys.ravel()])
    nx = 21
    loops, sizes = [], []
    for j in range(19):
        for i in range(20):
            a = j * nx + i
            loops += [a, a + 1, a + nx + 1, a + nx]
            sizes.append(4)
    return survey, grid, areas, xy, np.array(loops), np.array(sizes)


class FitStreetsTests(unittest.TestCase):
    def test_a_street_beside_a_ramp_keeps_to_its_own_level(self):
        """By the car park entrance in Utrecht the street either side of the
        ramp sagged into it: each vertex read a grid that had smoothed the
        ramp's fall into its neighbours."""
        survey, grid, areas, xy, loops, sizes = _street_and_ramp()
        z = grid(xy[:, 0], xy[:, 1])
        fitted, counts = fit_streets(
            xy, z, loops, sizes, np.full(len(sizes), ROAD), areas, survey, grid,
            travelled=(ROAD,),
        )
        beside = ((xy[:, 1] == 7.0) | (xy[:, 1] == 12.0)) & (xy[:, 0] >= 10.0)
        self.assertGreater(float((3.7 - z[beside]).max()), 0.5)  # how it was
        np.testing.assert_allclose(fitted[beside], 3.7, atol=0.05)
        # And the ramp is still a ramp.
        floor = (xy[:, 1] == 9.0) | (xy[:, 1] == 10.0)
        np.testing.assert_allclose(fitted[floor], survey(xy[floor, 0], xy[floor, 1]), atol=0.1)
        self.assertGreater(counts["street_vertices_fitted"], 0.9 * len(xy))

    def test_where_levels_meet_or_the_survey_reads_otherwise_the_vertex_stays(self):
        """Under the stairs on the Oudegracht the wharf's corner, on the border
        of the path at its foot a level down, took the street's plane 4 m
        above it; on a square's edge, where the survey all round read the
        ground as it was, a plane reaching out metres put it 7.7 m lower. At
        the quay's edge, where the survey stops, the street is still lifted
        off the water it was dragged down to."""
        survey, grid, areas, xy, loops, sizes = _street_and_ramp()
        areas = areas + [GroundArea(rings=[_ring(8, -2, 12, 0)], layer=ROAD, material="Asfalt",
                                    level=-1)]
        wharf = (xy[:, 0] == 10.0) & (xy[:, 1] == 0.0)  # on the lower path's border
        read_low = (xy[:, 0] == 4.0) & (xy[:, 1] == 0.0)  # the survey all round at 2.0
        quay = (xy[:, 0] == 16.0) & (xy[:, 1] == 0.0)  # unread; the street beside it

        def read(x, y):
            x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
            z = survey(x, y)
            z = np.where(np.hypot(x - 16.0, y) < 0.2, np.nan, z)
            return np.where(np.hypot(x - 4.0, y) < 1.5, 2.0, z)

        z = grid(xy[:, 0], xy[:, 1])
        z[wharf], z[read_low], z[quay] = 1.3, 2.0, 2.0
        fitted, _ = fit_streets(
            xy, z, loops, sizes, np.full(len(sizes), ROAD), areas, read, grid,
            travelled=(ROAD,),
        )
        self.assertEqual(fitted[wharf][0], 1.3)
        self.assertEqual(fitted[read_low][0], 2.0)
        self.assertAlmostEqual(fitted[quay][0], 3.7, delta=0.05)
        # Beside them the street is still fitted.
        np.testing.assert_allclose(fitted[(xy[:, 1] == 0.0) & (xy[:, 0] == 13.0)], 3.7, atol=0.05)

    def test_a_deck_the_grid_was_laid_under_is_left_as_the_grid(self):
        """On the raised square west of Utrecht Centraal the survey reads the
        deck at 10.3 m; the grid is the ground under it, at 3.3 m."""
        survey, grid, areas, xy, loops, sizes = _street_and_ramp()
        z = np.full(len(xy), 3.3)
        fitted, _ = fit_streets(
            xy, z, loops, sizes, np.full(len(sizes), ROAD), areas,
            lambda x, y: np.full(np.shape(x), 10.3), lambda x, y: np.full(np.shape(x), 3.3),
            travelled=(ROAD,),
        )
        np.testing.assert_allclose(fitted, 3.3)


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
