"""Tests for src/facades/roofs.py: roof materials by slope and photo, metre UVs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.facades.roofs import (
    Photo,
    face_normals,
    nearest,
    roof_colour,
    roof_materials,
    roof_uvs,
)
from src.geo import BBox

ORANGE = (173, 145, 132)
DARK = (55, 64, 76)


def gable(width=10.0, depth=6.0, eaves=6.0, ridge=8.0):
    """Two roof faces meeting at a ridge along x: south (face 0), north (1)."""
    y0, y1, ym = 0.0, depth, depth / 2
    p = lambda x, y, z: [x, y, z]  # noqa: E731
    south = [[p(0, y0, eaves), p(width, y0, eaves), p(width, ym, ridge)],
             [p(0, y0, eaves), p(width, ym, ridge), p(0, ym, ridge)]]
    north = [[p(width, y1, eaves), p(0, y1, eaves), p(0, ym, ridge)],
             [p(width, y1, eaves), p(0, ym, ridge), p(width, ym, ridge)]]
    return np.array(south + north, dtype=float), np.array([0, 0, 1, 1])


def flat(width=10.0, depth=6.0, z=6.0):
    tris = np.array([[[0, 0, z], [width, 0, z], [width, depth, z]],
                     [[0, 0, z], [width, depth, z], [0, depth, z]]], dtype=float)
    return tris, np.array([0, 0])


class _PhotoCase(unittest.TestCase):
    def photo(self, rgb, shadow=None):
        """A 20 m photo over the roof in one colour; with `shadow`, its
        south half in that colour instead."""
        from PIL import Image

        image = np.zeros((80, 80, 3), dtype=np.uint8)
        image[:] = rgb
        if shadow is not None:
            image[40:] = shadow
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "aerial.png"
        Image.fromarray(image).save(path)
        return Photo(path, BBox(-5.0, -7.0, 15.0, 13.0))


class TestRoofMaterials(_PhotoCase):
    """Slope picks the kind of roof, the photo the material."""

    def test_the_brighter_half_sees_past_a_shadow(self):
        pixels = np.array([ORANGE] * 50 + [(10, 10, 12)] * 50, dtype=float)
        self.assertEqual(nearest(roof_colour(pixels), "pitched"), "Dak_Pannen_Oranje")

    def test_a_pitched_roof_in_orange_is_tiled_orange_on_both_sides(self):
        """The north side is in shadow in the photo and still the same tiles."""
        tris, faces = gable()
        names = roof_materials(tris, faces, face_normals(tris, faces),
                               self.photo(ORANGE, shadow=(20, 20, 22)), industrial=False)
        self.assertEqual(names, ["Dak_Pannen_Oranje", "Dak_Pannen_Oranje"])

    def test_a_flat_dark_roof_is_bitumen_and_a_light_shed_steel(self):
        tris, faces = flat()
        normals = face_normals(tris, faces)
        self.assertEqual(roof_materials(tris, faces, normals, self.photo(DARK), industrial=False),
                         ["Dak_Bitumen"])
        self.assertEqual(
            roof_materials(tris, faces, normals, self.photo((200, 202, 206)), industrial=True),
            ["Dak_Staal"])

    def test_without_a_photo_a_roof_still_gets_a_roof_material(self):
        tris, faces = gable()
        self.assertEqual(roof_materials(tris, faces, face_normals(tris, faces), None,
                                        industrial=False), ["Dak_Pannen_Antraciet"] * 2)

    def test_a_face_looking_down_wears_the_wall(self):
        tris, faces = flat()
        tris = tris[:, ::-1]  # the underside of an overhang
        self.assertEqual(roof_materials(tris, faces, face_normals(tris, faces), None,
                                        industrial=False), [None])


class TestRoofUVs(unittest.TestCase):
    """Contract 4.3: metres along the eaves and up the slope."""

    def test_u_along_the_eaves_v_up_the_slope_from_the_eaves(self):
        tris, faces = gable(width=10.0, depth=6.0, eaves=6.0, ridge=10.0)
        uv = roof_uvs(tris, faces, face_normals(tris, faces), np.array([1.0, 0.0, 0.0]))
        slope = np.hypot(3.0, 4.0)
        for face in (0, 1):
            mine, z = uv[faces == face], tris[faces == face][:, :, 2]
            self.assertAlmostEqual(np.ptp(mine[..., 0]), 10.0)
            self.assertAlmostEqual(mine[..., 1].min(), 0.0)
            self.assertAlmostEqual(mine[..., 1].max(), slope)
            np.testing.assert_allclose(mine[..., 1], (z - 6.0) / 4.0 * slope, atol=1e-9)

    def test_a_flat_roof_runs_along_the_building(self):
        tris, faces = flat(width=10.0, depth=6.0)
        uv = roof_uvs(tris, faces, face_normals(tris, faces), np.array([0.0, 1.0, 0.0]))
        self.assertAlmostEqual(np.ptp(uv[..., 0]), 6.0)
        self.assertAlmostEqual(np.ptp(uv[..., 1]), 10.0)


if __name__ == "__main__":
    unittest.main()
