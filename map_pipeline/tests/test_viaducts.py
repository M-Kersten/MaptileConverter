"""Tests for a viaduct over land: its street runs on over it, the slabs at its
ends are ground, and what passes under it stays under it."""

import unittest

import numpy as np
import shapely

from tests.helpers import _rect_ring

# A viaduct along x over a sunken road, the ground at 5 m and the road at 0.
DECK = (20.0, 0.0, 60.0, 10.0)


def _flat(z):
    return lambda x, y: np.full(np.shape(x), float(z))


class SlabsAtTheEndsTests(unittest.TestCase):
    """A strip of bridge at ground level from x = 14 to 24, 4 m of it under
    the viaduct, whose road the BGT draws on over it at level 1."""

    def _run(self, high, water=None):
        from src.layered import ROAD, GroundArea
        from src.structures import KIND_DECK, StructurePart, decks_on_the_ground

        parts = [StructurePart([_rect_ring(*DECK)], KIND_DECK, 1),
                 StructurePart([_rect_ring(14.0, 0.0, 24.0, 10.0)], KIND_DECK, 0)]
        areas = [GroundArea([_rect_ring(0.0, 2.0, 14.0, 8.0)], ROAD, "Asfalt", functie="rijbaan"),
                 GroundArea([_rect_ring(14.0, 2.0, 60.0, 8.0)], ROAD, "Asfalt", level=1, functie="rijbaan")]
        return decks_on_the_ground(parts, areas, ground_at=_flat(5.0), surface_at=_flat(high), water=water)

    def _area(self, areas, level, material):
        return sum(shapely.Polygon(a.rings[0]).area for a in areas if a.level == level and a.material == material)

    def test_a_slab_the_ground_carries_is_ground(self):
        parts, areas, count = self._run(5.05)
        self.assertEqual(count, 1)
        self.assertEqual([p.level for p in parts], [1])
        # The road on it comes down, as far as the viaduct and no further.
        self.assertAlmostEqual(self._area(areas, 0, "Asfalt"), 14 * 6 + 6 * 6)
        self.assertAlmostEqual(self._area(areas, 1, "Asfalt"), 40 * 6)
        # What no road covers is paved.
        self.assertAlmostEqual(self._area(areas, 0, "Verharding"), 6 * 4)

    def test_a_slab_over_the_ground_stays_a_deck(self):
        parts, areas, count = self._run(6.0)
        self.assertEqual((len(parts), len(areas), count), (2, 2, 0))


class StreetOverLandTests(unittest.TestCase):
    """Which deck over land is on the streets' sheet."""

    def _carries(self, *, streets, deck=5.0, stairs=()):
        from src.decks import end_joins
        from src.stages.streets import _carries_a_street

        outline = shapely.box(*DECK)
        deck_at = deck if callable(deck) else _flat(deck)
        return _carries_a_street(outline, end_joins(outline), streets=shapely.union_all(streets),
                                 stairs=stairs, survey_at=_flat(5.0), deck_at=deck_at)

    BOTH = (shapely.box(0.0, 0.0, 20.0, 10.0), shapely.box(60.0, 0.0, 80.0, 10.0))

    def test_a_street_on_at_one_end_and_off_at_the_other(self):
        self.assertTrue(self._carries(streets=self.BOTH))

    def test_a_square_is_not_one(self):
        self.assertFalse(self._carries(streets=self.BOTH[:1]), "a street at one end")
        self.assertFalse(self._carries(streets=self.BOTH, deck=8.0), "3 m over the streets")
        self.assertFalse(self._carries(streets=self.BOTH, stairs=[shapely.box(30.0, 0.0, 34.0, 10.0)]), "with steps")
        roofs = lambda x, y: np.where(np.asarray(x) > 45.0, 12.0, 5.0)  # noqa: E731
        self.assertFalse(self._carries(streets=self.BOTH, deck=roofs), "under a roof")


class WallUnderADeckTests(unittest.TestCase):
    """The retaining wall along the sunken road goes on under the viaduct."""

    def setUp(self):
        from src.barriers import BarrierStyle

        self.style = BarrierStyle("wall", 0.4, 0.3, "Beton")
        self.deck = shapely.box(*DECK)

        def deck_at(x, y):
            return np.where(shapely.contains_xy(self.deck.buffer(0.1), x, y), 5.0, np.nan)

        self.deck_at = deck_at

    def _cut(self, shape):
        from src.barriers import _under_decks

        return _under_decks(shape, _flat(5.0), self.style, self.deck_at, self.deck)

    def test_its_top_stays_in_the_slab(self):
        from src.barriers import UNDER_DECK_M

        for wall in (shapely.LineString([(22.0, -30.0), (22.0, 40.0)]), shapely.box(22.0, -30.0, 22.3, 40.0)):
            pieces = self._cut(wall)
            self.assertEqual(len(pieces), 3)
            for piece, over in pieces:
                x, y = piece.centroid.x, piece.centroid.y
                top = float(over(np.array([x]), np.array([y]))[0]) + self.style.height_m
                self.assertAlmostEqual(top, 5.0 - UNDER_DECK_M if self.deck.contains(piece.centroid) else 5.4)

    def test_a_wall_on_the_deck_is_the_bridge_s_own(self):
        wall = shapely.LineString([(15.0, 5.0), (60.0, 5.0)])
        self.assertEqual([piece for piece, _ in self._cut(wall)], [wall])


class VergeUnderAViaductTests(unittest.TestCase):
    def _kinds(self, depth, viaduct):
        from src.deck_storey import _seat
        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.layered import GRASS, GroundArea, build_layered_ground

        axis = np.linspace(0.0, 80.0, 81)
        heights = np.full((81, 81), 0.0)
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis, ys=axis, bbox=BBox(0.0, 0.0, 80.0, 80.0), center_z_nap=0.0,
            nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="t", resolution_m=0.5, measured=heights.copy(),
        )
        deck = shapely.box(20.0, 30.0, 60.0, 40.0)
        ground = build_layered_ground(terrain, [GroundArea([_rect_ring(36.0, 4.0, 44.0, 76.0)], GRASS, "Gras")], prefix="T")

        def tops(x, y):
            return np.where(shapely.dwithin(deck, shapely.points(x, y), 0.06), depth, np.nan)

        before = int((np.asarray(ground.mesh.face_kind) == GRASS).sum())
        _seat(ground, [deck], tops, None, deck if viaduct else None)
        return before, int((np.asarray(ground.mesh.face_kind) == GRASS).sum())

    def test_grass_far_under_a_viaduct_stays_grass(self):
        before, after = self._kinds(5.0, True)
        self.assertEqual(before, after)

    def test_grass_just_under_one_or_under_a_bridge_does_not(self):
        for depth, viaduct in ((1.0, True), (5.0, False)):
            before, after = self._kinds(depth, viaduct)
            self.assertLess(after, before)


class KerbAtASharpCornerTests(unittest.TestCase):
    """The street's walkway ends on a line and the deck's runs on from it."""

    def _layers(self, deck):
        from types import SimpleNamespace

        from src.deck_storey import Storey
        from src.layered import WALKWAY

        street = np.array([[0.0, 0.0, 1.0], [10.0, 0.0, 1.0], [10.0, 4.0, 1.0], [0.0, 4.0, 1.0]])
        vertices, faces = deck
        return SimpleNamespace(
            mesh=SimpleNamespace(vertices=street, face_loops=np.arange(4), face_sizes=np.array([4]),
                                 face_kind=np.array([WALKWAY])),
            storey=Storey(np.array(vertices, dtype=float), np.array(faces), np.full(len(faces), WALKWAY),
                          np.zeros(len(faces), dtype=int), np.zeros(len(faces), dtype=int)))

    def test_a_slit_between_the_deck_and_the_street_gets_no_kerb(self):
        from src.deck_storey import _flat_at_sharp_corners
        from src.layered import ROAD

        # From the street's corner 1 the deck runs 2 cm beside it.
        layers = self._layers(([[10.02, 4.0, 1.0], [20.0, 0.0, 1.0], [20.0, 4.0, 1.0]], [[1, -2, -1], [-1, -2, -3]]))
        self.assertEqual(_flat_at_sharp_corners(layers), 1)
        self.assertEqual(layers.storey.layer[0], ROAD)

    def test_a_deck_that_shares_the_street_s_edge_keeps_its_kerb(self):
        from src.deck_storey import _flat_at_sharp_corners

        layers = self._layers(([[20.0, 0.0, 1.0], [20.0, 4.0, 1.0]], [[1, -1, -2], [1, -2, 2]]))
        self.assertEqual(_flat_at_sharp_corners(layers), 0)


class WharfWallTests(unittest.TestCase):
    def test_its_foot_and_top_run_even(self):
        from src.werf import _even

        points = np.array([[float(i), 0.0] for i in range(12)] + [[float(i), 0.4] for i in range(11, -1, -1)])
        tops, feet = np.full(24, 5.0), np.where(np.arange(24) % 2, 4.0, 0.0)
        tops[5] = 1.5  # one point that reads the canal on both sides
        tops[12:] = 5.0
        even, deep = _even(points, tops, feet)
        np.testing.assert_array_equal(even, 5.0)
        np.testing.assert_array_equal(deep, 0.0)

    def test_a_top_that_steps_down_still_does(self):
        from src.werf import _even

        points = np.array([[float(i), 0.0] for i in range(12)] + [[float(i), 0.4] for i in range(11, -1, -1)])
        tops = np.where(points[:, 0] < 6.0, 5.0, 3.0)
        even, _ = _even(points, tops, np.zeros(24))
        np.testing.assert_array_equal(even, tops)


class FenceOnAWharfWallTests(unittest.TestCase):
    """The street at 5 m for y > 0, the wharf at 0 m, a wall 0.4 m thick."""

    BAND = shapely.box(0.0, -0.2, 20.0, 0.2)

    @staticmethod
    def _ground(x, y):
        return np.where(np.asarray(y) > 0.0, 5.0, 0.0)

    def test_it_stands_on_the_wall(self):
        from src.barriers import _along_a_wall, _on_the_wall

        line = {"type": "LineString", "coordinates": [(float(x), 0.1 * (-1) ** x) for x in range(21)]}
        self.assertTrue(_along_a_wall(line, self.BAND))
        x, y = np.array(line["coordinates"]).T
        self.assertEqual(set(self._ground(x, y)), {0.0, 5.0})
        np.testing.assert_array_equal(_on_the_wall(self._ground)(x, y), 5.0)

    def test_one_that_only_crosses_it_stands_on_the_ground(self):
        from src.barriers import _along_a_wall

        line = {"type": "LineString", "coordinates": [(10.0, -10.0), (10.0, 10.0)]}
        self.assertFalse(_along_a_wall(line, self.BAND))
        self.assertFalse(_along_a_wall(line, None))


if __name__ == "__main__":
    unittest.main()
