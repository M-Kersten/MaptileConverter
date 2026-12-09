"""Tests for src/facade_uv.py."""

import unittest

import numpy as np


class TestWallFaces(unittest.TestCase):
    """The triangles of one wall are one face, and no more."""

    @staticmethod
    def _wall(x0, x1, height=9.0, y=0.0):
        """Two triangles making a rectangular wall facing -Y."""
        a, b = [x0, y, 0.0], [x1, y, 0.0]
        c, d = [x1, y, height], [x0, y, height]
        return np.array([[a, b, c], [a, c, d]], dtype=float)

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


