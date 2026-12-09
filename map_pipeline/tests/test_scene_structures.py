"""Tests for blender/scene/structures.py: the harbour, the track, the bridges
and tunnels, and the barriers in the Blender stage."""

from __future__ import annotations

import unittest

import numpy as np

from tests.helpers import _process_namespace


def _area(points):
    return 0.5 * np.linalg.norm(
        np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=-1
    )


class TestMetreUV(unittest.TestCase):
    """Loose triangles -- a quay face, a mooring post, a deck -- get UVs in
    metres (contract 4.3): each face true size in its own plane, a level one
    x and y from above."""

    @classmethod
    def setUpClass(cls):
        cls.metre_uv = staticmethod(_process_namespace({"metre_uv", "LEVEL_NZ"})["metre_uv"])

    def _uv_of(self, quad):
        tris = np.array([[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]], dtype=float)
        return tris, self.metre_uv(tris)

    def test_a_wall_at_an_angle_spans_its_metres(self):
        """A quay face 10 m long and 3 m high, running 30 degrees off the
        grid: 10 by 3 of UV within 1 percent, v up the wall."""
        along = np.array([np.cos(np.radians(30.0)), np.sin(np.radians(30.0)), 0.0])
        base = np.array([120.0, -40.0, -1.5])
        quad = [base, base + 10 * along, base + 10 * along + [0, 0, 3], base + [0, 0, 3]]
        tris, uv = self._uv_of(quad)
        np.testing.assert_allclose(np.ptp(uv.reshape(-1, 2), axis=0), [10.0, 3.0], rtol=0.01)
        top = tris[:, :, 2] > 0.0
        self.assertTrue((uv[..., 1][top] > uv[..., 1][~top].max()).all(), "v runs down the wall")
        np.testing.assert_allclose(_area(np.dstack([uv, np.zeros(uv.shape[:2])])), _area(tris),
                                   rtol=1e-9)

    def test_a_deck_is_mapped_from_above(self):
        """A 10 m square deck, level: u, v are its local x and y, so its two
        triangles tile as one."""
        quad = [[0, 0, 4.0], [10, 0, 4.0], [10, 10, 4.0], [0, 10, 4.0]]
        tris, uv = self._uv_of(quad)
        np.testing.assert_allclose(uv, tris[:, :, :2])


class TestKindsWearTheTable(unittest.TestCase):
    def test_every_kind_has_a_row(self):
        from src.materials import material

        tables = _process_namespace(
            {"HARBOUR_MATERIALS", "STRUCTURE_MATERIALS", "RAIL_MATERIALS"}
        )
        for table in ("HARBOUR_MATERIALS", "STRUCTURE_MATERIALS", "RAIL_MATERIALS"):
            for kind, name in tables[table].items():
                with self.subTest(table=table, kind=kind):
                    material(name)
        self.assertEqual(tables["RAIL_MATERIALS"], {"ballast": "Grind", "rail": "Staal"})


if __name__ == "__main__":
    unittest.main()
