"""Tests for src/facade_uv.py."""

from __future__ import annotations

import unittest

import numpy as np


class TestBayFitting(unittest.TestCase):
    """Every wall face must end on a tile edge, not through a window."""

    @staticmethod
    def _wall(x0, x1, height=9.0, y=0.0):
        """Two triangles making a rectangular wall facing -Y."""
        a, b = [x0, y, 0.0], [x1, y, 0.0]
        c, d = [x1, y, height], [x0, y, height]
        return np.array([[a, b, c], [a, c, d]], dtype=float)

    def test_a_house_front_gets_a_whole_number_of_bays(self):
        from src.facade_uv import fit_wall_u

        # 5.4 m front on a 4 m tile: fixed tiling would cut a window in half.
        walls = self._wall(0.0, 5.4)
        u = fit_wall_u(walls, np.zeros(len(walls), dtype=np.int32), np.array([4.0]))

        self.assertAlmostEqual(u.min(), 0.0, places=9)
        span = u.max() - u.min()
        self.assertAlmostEqual(span, round(span), places=9)
        self.assertGreaterEqual(span, 1.0)

    def test_every_face_of_a_real_range_of_widths_lands_on_an_edge(self):
        from src.facade_uv import fit_wall_u

        rng = np.random.default_rng(4)
        widths = rng.uniform(3.0, 40.0, 60)
        walls, owners = [], []
        for index, width in enumerate(widths):
            # Spread them out so each is its own face.
            walls.append(self._wall(0.0, width, y=index * 20.0))
            owners.append(np.full(2, index, dtype=np.int32))

        u = fit_wall_u(
            np.concatenate(walls), np.concatenate(owners), np.full(len(widths), 4.0)
        )
        per_face = u.reshape(len(widths), -1)
        for index, row in enumerate(per_face):
            span = row.max() - row.min()
            self.assertAlmostEqual(
                span, round(span), places=8, msg=f"wall {widths[index]:.2f} m"
            )

    def test_bays_stay_close_to_the_requested_width(self):
        from src.facade_uv import fit_wall_u

        for width in (4.4, 7.9, 12.3, 25.1):
            walls = self._wall(0.0, width)
            u = fit_wall_u(walls, np.zeros(2, dtype=np.int32), np.array([4.0]))
            bays = u.max() - u.min()
            self.assertAlmostEqual(width / bays, 4.0, delta=1.0)

    def test_a_sliver_shows_wall_rather_than_a_squashed_window(self):
        """A 0.4 m return must not have a whole window stretched over it."""
        from src.facade_uv import fit_wall_u

        walls = self._wall(0.0, 0.4)
        u = fit_wall_u(walls, np.zeros(2, dtype=np.int32), np.array([4.0]))

        # Centred on the tile seam, which is the pier between windows.
        self.assertLess(abs(u.min() + u.max()), 1e-9)
        self.assertLess(u.max() - u.min(), 0.2)

    def test_the_ground_storey_agrees_with_the_wall_above_it(self):
        from src.buildings import split_walls_at_height
        from src.facade_uv import fit_wall_u

        walls = self._wall(0.0, 13.7)
        lower, upper = split_walls_at_height(walls, np.full(len(walls), 3.6))

        combined = np.concatenate([upper, lower])
        owners = np.zeros(len(combined), dtype=np.int32)
        u = fit_wall_u(combined, owners, np.array([4.0]))

        upper_u = u[: len(upper) * 3]
        lower_u = u[len(upper) * 3 :]
        self.assertAlmostEqual(upper_u.min(), lower_u.min(), places=9)
        self.assertAlmostEqual(upper_u.max(), lower_u.max(), places=9)

    def test_the_result_does_not_depend_on_where_the_origin_is(self):
        """It is computed in RD and consumed in local metres."""
        from src.facade_uv import fit_wall_u

        walls = self._wall(0.0, 9.3)
        owners = np.zeros(2, dtype=np.int32)
        tile = np.array([4.0])

        shifted = walls + np.array([136500.0, 455500.0, 12.0])
        np.testing.assert_allclose(
            fit_wall_u(walls, owners, tile), fit_wall_u(shifted, owners, tile), atol=1e-9
        )

    def test_the_sides_of_a_building_are_separate_faces(self):
        from src.facade_uv import wall_face_ids

        front = self._wall(0.0, 8.0, y=0.0)
        back = self._wall(0.0, 8.0, y=6.0)
        side = np.array(
            [[[0, 0, 0], [0, 6, 0], [0, 6, 9]], [[0, 0, 0], [0, 6, 9], [0, 0, 9]]],
            dtype=float,
        )
        walls = np.concatenate([front, back, side])
        _, count = wall_face_ids(walls, np.zeros(len(walls), dtype=np.int32))
        self.assertEqual(count, 3)

    def test_one_wall_stays_one_face_however_it_was_triangulated(self):
        from src.facade_uv import wall_face_ids

        walls = np.concatenate(
            [self._wall(0.0, 4.0), self._wall(4.0, 9.0), self._wall(9.0, 11.0)]
        )
        _, count = wall_face_ids(walls, np.zeros(len(walls), dtype=np.int32))
        self.assertEqual(count, 1)

    def test_the_same_wall_on_two_buildings_stays_two_faces(self):
        """A terrace is a row of houses, not one continuous ribbon."""
        from src.facade_uv import wall_face_ids

        walls = np.concatenate([self._wall(0.0, 5.4), self._wall(5.4, 10.8)])
        owners = np.array([0, 0, 1, 1], dtype=np.int32)
        _, count = wall_face_ids(walls, owners)
        self.assertEqual(count, 2)

    def test_tile_width_follows_the_archetype(self):
        from src.facade_uv import tile_widths

        cfg = {
            "tile_width_m": 4.0,
            "monumental_tile_m": 7.0,
            "industrial_tile_m": 9.0,
        }
        widths = tile_widths(np.array([0, 4, 5]), cfg)
        np.testing.assert_allclose(widths, [4.0, 9.0, 7.0])
