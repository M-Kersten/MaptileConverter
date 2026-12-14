"""Tests for src/decks.py and src/deck_storey.py: the street on a bridge."""

import types
import unittest

import numpy as np

from tests.helpers import _rect_ring


def _canal_street():
    """A street along x at 3.0 m NAP, crossing a canal along y on a bridge.

    The canal is x 1072-1088; the deck x 1070-1090 over the street's width,
    y 2075-2085, its road in its own paving at level 1.
    """
    import shapely

    from src.elevation import TerrainResult
    from src.geo import BBox
    from src.layered import ROAD, WALKWAY, GroundArea, build_layered_ground
    from src.structures import KIND_DECK, StructurePart, plan_decks
    from src.surfaces import WaterBody

    bbox = BBox(1000.0, 2000.0, 1160.0, 2160.0)
    axis_x = np.linspace(bbox.xmin, bbox.xmax, 81)
    axis_y = np.linspace(bbox.ymin, bbox.ymax, 81)
    gx, _ = np.meshgrid(axis_x, axis_y)
    heights = np.where((gx > 1072.0) & (gx < 1088.0), -1.0, 3.0).astype(np.float32)
    terrain = TerrainResult(
        heights=heights.copy(), xs=axis_x, ys=axis_y, bbox=bbox, center_z_nap=3.0,
        nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
        coverage_id="t", resolution_m=0.5, measured=heights.copy(),
    )
    canal = WaterBody(rings=[_rect_ring(1072.0, 2000.0, 1088.0, 2160.0)], level_nap=0.6,
                      area_m2=16.0 * 160.0, measured=True)
    areas = [
        GroundArea([_rect_ring(1000.0, 2075.0, 1070.0, 2085.0)], ROAD, "Asfalt"),
        GroundArea([_rect_ring(1090.0, 2075.0, 1160.0, 2085.0)], ROAD, "Asfalt"),
        GroundArea([_rect_ring(1000.0, 2072.0, 1070.0, 2075.0)], WALKWAY, "Tegels"),
        GroundArea([_rect_ring(1090.0, 2072.0, 1160.0, 2075.0)], WALKWAY, "Tegels"),
        GroundArea([_rect_ring(1070.0, 2075.0, 1090.0, 2085.0)], ROAD, "Bakstenen", level=1),
    ]
    ground = build_layered_ground(terrain, areas, prefix="T", water=[canal])
    deck = StructurePart(rings=[_rect_ring(1070.0, 2075.0, 1090.0, 2085.0)], kind=KIND_DECK, level=1)
    plan = plan_decks(
        bbox, structures_cfg={}, terrain=types.SimpleNamespace(
            layers=ground, sample=terrain.sample, surface=ground.surface_at,
        ),
        dsm_sampler=lambda x, y: np.full(np.shape(np.atleast_1d(x)), 3.6),
        water=[canal], parts=[deck],
    )
    return ground, areas, plan, deck, shapely.box(1072.0, 2000.0, 1088.0, 2160.0)


class StreetOnADeckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.deck_storey import build_storeys

        cls.ground, cls.areas, cls.plan, cls.deck, cls.wet = _canal_street()
        cls.stats = build_storeys(cls.plan, cls.areas, cls.ground)

    def test_the_road_on_the_deck_is_a_road_in_its_own_paving(self):
        """The BGT's road at level 1 is drawn as the road layer over the deck,
        in its bricks, not the deck's concrete in one paving for every deck."""
        from src.layered import MATERIAL_NAMES, ROAD

        storey = self.ground.storey
        self.assertIsNotNone(storey)
        self.assertTrue((storey.layer == ROAD).all())
        self.assertTrue((storey.material == MATERIAL_NAMES.index("Bakstenen")).all())
        self.assertAlmostEqual(self.stats["storey_m2"], 200.0, delta=2.0)
        # Nothing of the deck is left bare for the structures to pave.
        self.assertLess(self.plan.bare[id(self.deck)].area, 2.0)

    def test_the_road_shares_its_corners_with_the_street_at_each_end(self):
        """At each end the road on the deck and the street are one edge: the
        same vertices, so no step and no gap."""
        storey = self.ground.storey
        shared = np.unique(storey.faces[storey.faces >= 0])
        xy = self.ground.mesh.vertices[shared, :2]
        for x in (1070.0, 1090.0):
            at = np.abs(xy[:, 0] - x) < 0.05
            self.assertGreaterEqual(int(at.sum()), 2, f"no shared corner at x={x}")

    def test_each_end_meets_the_street_at_its_height(self):
        self.assertGreater(self.stats["deck_end_m"], 15.0)
        self.assertEqual(self.stats["deck_end_met_m"], self.stats["deck_end_m"])
        self.assertLessEqual(self.stats["deck_end_step_max_m"], 0.05)
        top = self.plan.profiles[id(self.deck)]
        for x in (1070.0, 1090.0):
            self.assertAlmostEqual(float(top(np.array([x]), np.array([2080.0]))[0]), 3.0, delta=0.05)
        # And over the water it stands at its level.
        self.assertAlmostEqual(float(top(np.array([1080.0]), np.array([2080.0]))[0]), 3.6, delta=0.05)

    def test_the_saved_ground_carries_the_road_on_the_deck(self):
        """The road on the deck goes out with the ground, its faces marked
        with their deck so the scene can read them apart from the sheet."""
        from src.layered import ROAD

        fields = self.ground.to_npz_fields()
        deck = np.asarray(fields["face_deck"])
        on = deck >= 0
        self.assertEqual(int(on.sum()), len(self.ground.storey.faces))
        self.assertEqual(len(deck), len(fields["face_sizes"]))
        self.assertTrue((np.asarray(fields["face_kind"])[on] == ROAD).all())
        loops = np.asarray(fields["face_loops"])
        self.assertLess(int(loops.max()), len(fields["vertices"]))

    def test_no_railing_crosses_an_end(self):
        """Along the deck's sides over the canal, never across the street at
        its ends."""
        import shapely

        from src.decks import Sheet, across_streets, deck_railings

        key = id(self.deck)
        sheet = Sheet(self.ground)
        runs = deck_railings(
            shapely.box(1070.0, 2075.0, 1090.0, 2085.0),
            lambda x, y: self.plan.profiles[key](x, y) + self.plan.lift,
            (self.wet, shapely.Polygon()), ends=self.plan.ends[key], sheet=sheet,
            ground_at=self.ground.surface_at,
        )
        self.assertEqual(len(runs), 2)
        for points, base in runs:
            self.assertEqual(across_streets(points, base, sheet), 0.0)
            # Along a long side, not across an end.
            self.assertLess(float(np.ptp(points[:, 1])), 0.5)
            self.assertGreater(float(np.ptp(points[:, 0])), 10.0)
            self.assertGreater(float(points[:, 0].min()), 1070.4)
            self.assertLess(float(points[:, 0].max()), 1089.6)


class RailwayDeckTests(unittest.TestCase):
    def test_a_deck_that_carries_track_stays_level_to_its_ends(self):
        """In the yard at Utrecht a railway deck came down 1.4 m to the paving
        past its end, under rails that stayed level."""
        from src.structures import KIND_DECK, StructurePart, plan_decks

        ground, areas, plan, deck, wet = _canal_street()
        track = np.array([[1060.0, 2080.0], [1100.0, 2080.0]])
        part = StructurePart(rings=[_rect_ring(1070.0, 2075.0, 1090.0, 2085.0)], kind=KIND_DECK, level=1)
        railway = plan_decks(
            _bbox(), structures_cfg={"deck_planes": False}, terrain=types.SimpleNamespace(
                layers=ground, sample=lambda x, y: np.full(np.shape(np.atleast_1d(x)), 3.0),
                surface=ground.surface_at,
            ),
            dsm_sampler=lambda x, y: np.full(np.shape(np.atleast_1d(x)), 3.6),
            water=None, parts=[part], tracks=[track],
        )
        self.assertEqual(railway.ends[id(part)], [])
        top = railway.profiles[id(part)]
        np.testing.assert_allclose(top(np.array([1070.0, 1080.0, 1090.0]), np.full(3, 2080.0)), 3.6, atol=0.05)
        # The same deck without the track comes down to its streets.
        self.assertTrue(plan.ends[id(deck)])


def _bbox():
    from src.geo import BBox

    return BBox(1000.0, 2000.0, 1160.0, 2160.0)


class QuayCornerTests(unittest.TestCase):
    def test_a_quay_corner_stays_down_and_a_pit_comes_up(self):
        """An end's chain 0-1-2-3 at 5.0 m. Vertex 0 is a corner of the quay
        at 0.9 m among ground as low: raised, its footpath face spanned 4.4 m.
        Vertex 3 is a pit in the street at 2.9 m among ground at 5.0 m."""
        from src.decks import _off_the_quay

        z = np.array([0.9, 5.0, 5.0, 2.9, 0.9, 0.86, 5.05, 5.1])
        faces = [[0, 4, 5], [0, 1, 5], [3, 6, 7], [2, 3, 7]]
        sizes = np.array([3, 3, 3, 3])
        sheet = types.SimpleNamespace(
            z=z, loops=np.concatenate(faces), sizes=sizes,
            starts=np.concatenate([[0], np.cumsum(sizes)[:-1]]),
        )
        keep = _off_the_quay(sheet, np.array([0, 1, 2, 3]), np.full(4, 5.0))
        self.assertEqual((keep.start, keep.stop), (1, 4))


class WeldTests(unittest.TestCase):
    def test_corners_millimetres_apart_are_one(self):
        """Two areas on a deck met with corners a few millimetres apart, and on
        either side of a rounding step: Blender took them as one, and the kerbs
        mitred off the hair-thin edge between them reached 0.28 m out."""
        from src.deck_storey import WELD_M, _weld

        points = np.array([
            [0.0, 0.0], [0.003, 0.0],  # within the reach
            [5.0000049, 1.0], [5.0000051, 1.0],  # astride a rounding step
            [9.0, 9.0], [9.0 + 2.5 * WELD_M, 9.0],  # apart
        ])
        number = _weld(points, WELD_M)
        self.assertEqual(number[0], number[1])
        self.assertEqual(number[2], number[3])
        self.assertNotEqual(number[4], number[5])
        self.assertEqual(len(np.unique(number)), 4)


class DeckPavingTests(unittest.TestCase):
    def test_a_deck_over_land_wears_its_streets_paving(self):
        """A deck over land is its BGT areas' planes, and stood in concrete
        once the one paving for every deck went. Its top wears the area it is;
        its sides and underside stay concrete."""
        from src.decks import deck_paving
        from src.layered import MATERIAL_NAMES, ROAD, WALKWAY, GroundArea

        areas = [
            GroundArea([_rect_ring(0.0, 0.0, 10.0, 5.0)], ROAD, "Bakstenen", level=1),
            GroundArea([_rect_ring(0.0, 5.0, 10.0, 8.0)], WALKWAY, "Tegels", level=1),
            GroundArea([_rect_ring(20.0, 0.0, 30.0, 5.0)], ROAD, "Asfalt"),  # on the ground
        ]
        up = np.array([[2, 2, 5.0], [3, 2, 5.0], [2, 3, 5.0]])
        tris = np.array([
            up,  # the road's top
            up + [0, 4, 0],  # the walkway's
            up[[0, 2, 1]] - [0, 0, 0.8],  # its underside, facing down
            up + [20, 0, 0],  # over the street on the ground: no area above it
        ], dtype=float)
        got = deck_paving(tris, areas)
        self.assertEqual(got.tolist(), [MATERIAL_NAMES.index("Bakstenen"), MATERIAL_NAMES.index("Tegels"), -1, -1])


if __name__ == "__main__":
    unittest.main()
