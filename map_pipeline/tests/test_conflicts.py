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

    def test_a_bridge_over_the_track_is_not_ground_on_the_ballast(self):
        """The street of the viaduct at Hazeldonk (RD 109840, 389430), 8.2 m
        over the track, read as 140 m2 of asphalt on the ballast. A street
        on a deck is ground on the track only where no train passes under it."""
        ground = _square(0, 0, 10, 0.7)
        street = _square(0, 0, 10, 9.0)
        both = {
            "vertices": np.vstack([ground["vertices"], street["vertices"]]),
            "face_sizes": np.array([4, 4]), "face_loops": np.arange(8),
            "face_material": np.array([0, 1]), "material_names": np.array(["Grind", "Asfalt"]),
            "face_deck": np.array([-1, 0]),
        }
        self.assertEqual(C.ground_over_track(both, _bed(0.8))["covered_m2"], 0.0)
        # The same street laid on the track of its own deck does count,
        both["vertices"][4:, 2] = 1.1
        low = C.ground_over_track(both, _bed(0.8))
        self.assertAlmostEqual(low["covered_m2"], 8.0)
        self.assertEqual(list(low["by_material"]), ["Asfalt"])
        # and so does the sheet under the bridge where it comes over the bed.
        both["vertices"][4:, 2] = 9.0
        both["vertices"][:4, 2] = 1.0
        under = C.ground_over_track(both, _bed(0.8))
        self.assertAlmostEqual(under["covered_m2"], 8.0)
        self.assertEqual(list(under["by_material"]), ["Grind"])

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
        # The BGT has the first 6 m of it on the ground as well: those may stand there.
        also = shapely.LineString([(0, 0.1), (6, 0.1)])
        left = C.raised_walls_on_the_ground(barriers, [wall], np.zeros((0, 3, 3)), flat, ground_lines=[also])
        self.assertTrue(3.0 < left < 5.5, left)
        # A deck half a metre beside it, at its foot, carries it; one 5 m up does not.
        aside = deck + np.array([0.0, 1.5, 0.0])
        self.assertEqual(C.raised_walls_on_the_ground(barriers, [wall], aside, flat), 0.0)
        self.assertGreater(C.raised_walls_on_the_ground(barriers, [wall], aside + np.array([0, 0, 5.0]), flat), 9.0)
        # Steps under a raised fence are not the fence.
        steps = {**barriers, "kind": np.zeros(10, int), "kind_names": np.array(["steps"])}
        self.assertEqual(C.raised_walls_on_the_ground(steps, [wall], np.zeros((0, 3, 3)), flat), 0.0)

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

    def test_the_bridges_foot_along_the_waterline_is_no_low_deck(self):
        """The wall of a concrete bridge's foot comes down the bank at the
        water's edge; the same wall out in the water hangs in it."""
        from src.structures import KIND_DECK

        water = {"water_tris": np.array([[[0, 0, 0.6], [10, 0, 0.6], [0, 10, 0.6]]], float),
                 "water_tri_body": np.array([0]), "water_levels": np.array([0.6])}
        wall = lambda y: {"tris": np.array([[[1, y, 0.8], [5, y, 0.8], [5, y, 3.8]]], float),  # noqa: E731
                          "tri_kind": np.array([KIND_DECK])}
        self.assertEqual(C.decks_into_water(wall(0.0), water)[0], 0.0)
        self.assertAlmostEqual(C.decks_into_water(wall(2.0), water)[0], 6.0)


if __name__ == "__main__":
    unittest.main()
