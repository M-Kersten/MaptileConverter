"""The checks where two layers meet (`checks.conflicts`), on small cases."""

from __future__ import annotations

import unittest

import numpy as np
import shapely

from src.checks import conflicts as C


def _square(x0, y0, size, z, faces_material=0):
    """A ground of one square face at height `z`, as layered_ground.npz has it."""
    return {
        "vertices": np.array([[x0, y0, z], [x0 + size, y0, z], [x0 + size, y0 + size, z], [x0, y0 + size, z]], float),
        "face_sizes": np.array([4]), "face_loops": np.array([0, 1, 2, 3]),
        "face_material": np.array([faces_material]), "material_names": np.array(["Grind"]),
        "face_deck": np.array([-1]),
    }


def _bed(z):
    """A 2 by 4 m strip of ballast at height `z`, as rails.npz has it."""
    tris = np.array([[[1, 1, z], [3, 1, z], [3, 5, z]], [[1, 1, z], [3, 5, z], [1, 5, z]]], float)
    return {"ballast_tris": tris}


class TestConflicts(unittest.TestCase):
    def test_ground_triangles_fan_every_face(self):
        tris, face = C.ground_triangles(_square(0, 0, 10, 1.0))
        self.assertEqual(tris.shape, (2, 3, 3))
        self.assertAlmostEqual(float(shapely.area(shapely.polygons(tris[:, :, :2])).sum()), 100.0)
        self.assertEqual(face.tolist(), [0, 0])

    def test_ground_over_the_ballast_is_measured(self):
        over = C.ground_over_track(_square(0, 0, 10, 1.0), _bed(0.8))
        self.assertAlmostEqual(over["covered_m2"], 8.0)
        self.assertEqual(list(over["by_material"]), ["Grind"])
        under = C.ground_over_track(_square(0, 0, 10, 0.7), _bed(0.8))
        self.assertEqual(under["covered_m2"], 0.0)

    def test_a_lamp_in_the_cycle_path_counts_and_a_bollard_does_not(self):
        lane = shapely.box(0, 0, 10, 3)
        furniture = {"xy": np.array([[5, 1.5], [5, 1.6], [5, 6]]), "kind": np.array([0, 1, 0]),
                     "source": np.array([2, 0, 0])}
        got = C.standing_in_lanes(furniture, {0: "lamppost", 1: "bollard"}, lane)
        self.assertEqual(dict(got), {("lamppost", 2): 1})

    def test_a_raised_wall_on_the_ground_counts_unless_a_deck_carries_it(self):
        wall = shapely.LineString([(0, 0), (10, 0)])
        verts = np.array([[x, 0, z] for x in np.arange(0, 11, 1.0) for z in (0.0, 1.0)])
        tris = np.array([[2 * i, 2 * i + 2, 2 * i + 1] for i in range(10)])
        barriers = {"vertices": verts, "triangles": tris}
        flat = lambda x, y: np.zeros(np.shape(x))
        self.assertGreater(C.raised_walls_on_the_ground(barriers, [wall], np.zeros((0, 3, 3)), flat), 9.0)
        deck = np.array([[[-1, -1, 0], [12, -1, 0], [12, 1, 0]], [[-1, -1, 0], [12, 1, 0], [-1, 1, 0]]], float)
        self.assertEqual(C.raised_walls_on_the_ground(barriers, [wall], deck, flat), 0.0)

    def test_a_needle_of_pavement_counts_and_a_square_does_not(self):
        """The kerb's mitre runs off a walkway tip sharper than the limit."""
        from src.layered import ROAD, WALKWAY

        ground = {
            "vertices": np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0], [20, 0, 0], [40, 0, 0], [40, 1, 0]], float),
            "face_sizes": np.array([4, 3]), "face_loops": np.array([0, 1, 2, 3, 4, 5, 6]),
            "face_layer": np.array([WALKWAY, WALKWAY]),
        }
        self.assertEqual(C.walkway_needles(ground), 1)
        ground["face_layer"] = np.array([WALKWAY, ROAD])
        self.assertEqual(C.walkway_needles(ground), 0)

    def test_a_surface_flush_with_the_ground_counts_and_one_clear_of_it_does_not(self):
        """Two surfaces a hand apart flicker: the ground under the ballast."""
        flush = {"platforms": _bed(1.01)["ballast_tris"], "decks": _bed(1.30)["ballast_tris"]}
        got = C.flush_with_the_ground(_square(0, 0, 10, 1.0), flush)
        self.assertAlmostEqual(got["platforms"], 8.0)
        self.assertEqual(got["decks"], 0.0)

    def test_a_deck_too_low_over_a_way_counts(self):
        """The Jaarbeursplein, a plane under its readings, came down to 5 m
        over the bus lane at 2.4: a deck over a way clears it."""
        way = shapely.box(0, 0, 10, 10)
        low = C.decks_too_low(_bed(2.0)["ballast_tris"], _square(0, 0, 10, 0.0), way)
        self.assertAlmostEqual(low, 8.0)
        self.assertEqual(C.decks_too_low(_bed(5.0)["ballast_tris"], _square(0, 0, 10, 0.0), way), 0.0)
        # The foot of a flight of steps, down at the street: not in the way.
        self.assertEqual(C.decks_too_low(_bed(0.1)["ballast_tris"], _square(0, 0, 10, 0.0), way), 0.0)

    def test_a_deck_dipping_to_the_water_counts(self):
        from src.structures import KIND_DECK

        water = {"water_tris": np.array([[[0, 0, 0.6], [20, 0, 0.6], [0, 20, 0.6]]], float),
                 "water_tri_body": np.array([0]), "water_levels": np.array([0.6])}
        deck = lambda z: {"tris": np.array([[[1, 1, z], [5, 1, z], [1, 5, z]]], float),
                          "tri_kind": np.array([KIND_DECK])}
        area, below = C.decks_into_water(deck(0.4), water)
        self.assertAlmostEqual(area, 8.0)
        self.assertAlmostEqual(below, 0.2)
        self.assertEqual(C.decks_into_water(deck(3.0), water), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
