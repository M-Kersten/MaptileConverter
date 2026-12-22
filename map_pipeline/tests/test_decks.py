"""Tests for src/decks.py and src/deck_storey.py: the street on a bridge."""

import types
import unittest

import numpy as np

from tests.helpers import _rect_ring


def _canal_street(on_deck=None):
    """A street along x at 3.0 m NAP, crossing a canal along y on a bridge.

    The canal is x 1072-1088; the deck x 1070-1090 over the street's width,
    y 2075-2085, its road in its own paving at level 1, or the areas
    `on_deck`. The surface model reads the deck at 3.6 m. The streets' sheet
    is laid first and the rest built to it, as the ground stage does.
    """
    import shapely

    from src.decks import end_joins
    from src.elevation import TerrainResult
    from src.geo import BBox
    from src.layered import ROAD, WALKWAY, GroundArea, area_shape, build_layered_ground
    from src.street_sheet import Surface, lay_streets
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
    ] + (on_deck or [GroundArea([_rect_ring(1070.0, 2075.0, 1090.0, 2085.0)], ROAD, "Bakstenen", level=1)])
    deck = StructurePart(rings=[_rect_ring(1070.0, 2075.0, 1090.0, 2085.0)], kind=KIND_DECK, level=1)
    outline, wet = shapely.box(1070.0, 2075.0, 1090.0, 2085.0), shapely.box(1072.0, 2000.0, 1088.0, 2160.0)

    def dsm(x, y):
        return np.full(np.shape(np.atleast_1d(x)), 3.6)

    inside, outside, metres = end_joins(outline, wet=wet)
    streets = lay_streets(
        bbox.as_list(),
        [Surface(area_shape(a)) for a in areas if a.level == 0] + [Surface(outline, 2, key=id(deck))],
        ground_at=terrain.sample, grid_at=terrain.sample, deck_at=dsm, ends=[(inside, outside, 2, metres)],
    )
    ground = build_layered_ground(terrain, areas, prefix="T", water=[canal], streets=streets)
    plan = plan_decks(
        bbox, structures_cfg={}, terrain=types.SimpleNamespace(
            layers=ground, sample=terrain.sample, surface=ground.surface_at,
        ),
        dsm_sampler=dsm, water=[canal], parts=[deck], streets=streets,
    )
    return ground, areas, plan, deck, wet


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
        x = np.arange(1050.0, 1111.0)
        y = np.full(len(x), 2080.0)
        deck = (x >= 1070.0) & (x <= 1090.0)
        street = np.asarray(self.ground.surface_at(x, y))
        for end, beside in ((1070.0, 1069.0), (1090.0, 1091.0)):
            self.assertAlmostEqual(float(top(np.array([end]), np.array([2080.0]))[0]),
                                   float(street[x == beside][0]), delta=0.08)
        # Over the water it stands at its level, the street is at its own a
        # few metres off, and between them it rises 0.6 m without a step.
        self.assertAlmostEqual(float(top(np.array([1080.0]), np.array([2080.0]))[0]), 3.6, delta=0.1)
        np.testing.assert_allclose(street[(x <= 1060.0) | (x >= 1100.0)], 3.0, atol=0.05)
        self.assertLess(float(np.abs(np.diff(np.where(deck, top(x, y), street))).max()), 0.1)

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

    def test_an_end_takes_the_decks_own_top_and_not_the_path_below(self):
        """The corner of an end where the path along the water runs under the
        deck, 2.7 m below it: at its own height a corner of the canal bridge
        by the station came down to it. The end is at the deck's top, which
        the streets' sheet gives, and the path's corner is not in it."""
        import shapely

        from src.decks import Sheet, deck_ends

        ground, _, plan, deck, wet = _canal_street()  # before the storeys share its ends
        sheet, top = Sheet(ground), plan.profiles[id(deck)]
        corner = int(np.flatnonzero(np.hypot(*(sheet.xy - [1070.0, 2075.0]).T) < 1e-6)[0])
        sheet.z_at = Sheet(_canal_street()[0]).z_at  # the street past it as it was
        sheet.mesh.vertices[corner, 2] = 0.3
        ends = deck_ends(shapely.box(1070.0, 2075.0, 1090.0, 2085.0), 3.0, sheet=sheet, wet=wet, top=top)
        self.assertEqual(len(ends), 2)
        for end in ends:
            self.assertNotIn(corner, end.vertices.tolist())
            np.testing.assert_allclose(end.z, top(end.xy[:, 0], end.xy[:, 1]), atol=1e-6)

    def test_an_end_corner_on_the_wharf_under_the_street_stays_out_of_the_end(self):
        """The corner of a bridge's end over the wharf on the Oudegracht, 4.2 m
        under the street past it: the end read the street and lifted the
        wharf's corner to it, and the wharf beside the bridge sloped 4 m up
        in 1.5. A deck's end joins only the street's own edge."""
        import shapely

        from src.decks import Sheet, deck_ends

        ground, _, _, _, wet = _canal_street()
        sheet = Sheet(ground)
        corner = int(np.flatnonzero(np.hypot(*(sheet.xy - [1070.0, 2075.0]).T) < 1e-6)[0])
        # Only the wharf's faces have the corner: the street past it is read
        # as it was.
        sheet.z_at = Sheet(_canal_street()[0]).z_at
        sheet.mesh.vertices[corner, 2] = 0.3
        ends = deck_ends(shapely.box(1070.0, 2075.0, 1090.0, 2085.0), 3.0, sheet=sheet, wet=wet)
        west = [e for e in ends if (np.abs(e.xy[:, 0] - 1070.0) < 0.05).all()]
        self.assertEqual(len(west), 1)
        self.assertNotIn(corner, west[0].vertices.tolist())
        np.testing.assert_allclose(west[0].z, 3.0, atol=0.3)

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


class NeedleOnADeckTests(unittest.TestCase):
    def test_a_needle_of_pavement_on_the_deck_is_blunted_as_on_the_ground(self):
        """The BGT's pavement on the deck ends in a 2.5 degree tip at the
        canal: the kerb's mitre ran 21 m off one over the Catharijnesingel.
        On the deck as on the ground, the tip goes to the road beside it."""
        from src.deck_storey import build_storeys
        from src.layered import HAIRPIN_DEG, ROAD, WALKWAY, GroundArea

        wedge = [(1074.0, 2085.0), (1088.0, 2084.4), (1088.0, 2085.0), (1074.0, 2085.0)]
        road = [(1070.0, 2075.0), (1090.0, 2075.0), (1090.0, 2085.0), (1088.0, 2085.0),
                (1088.0, 2084.4), (1074.0, 2085.0), (1070.0, 2085.0), (1070.0, 2075.0)]
        ground, areas, plan, _, _ = _canal_street(on_deck=[
            GroundArea([road], ROAD, "Bakstenen", level=1),
            GroundArea([wedge], WALKWAY, "Tegels", level=1),
        ])
        build_storeys(plan, areas, ground)
        storey = ground.storey
        xy = np.vstack([ground.mesh.vertices[:, :2], storey.vertices[:, :2]])
        corners = np.where(storey.faces >= 0, storey.faces, len(ground.mesh.vertices) - 1 - storey.faces)
        walk = storey.layer == WALKWAY
        self.assertTrue(walk.any(), "the pavement is on the deck")
        tri = xy[corners[walk]]
        total = np.zeros(len(xy))
        for k in range(3):
            a = tri[:, (k + 1) % 3] - tri[:, k]
            b = tri[:, (k + 2) % 3] - tri[:, k]
            angle = np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))))
            np.add.at(total, corners[walk][:, k], angle)
        used = np.unique(corners[walk])
        self.assertGreaterEqual(total[used].min(), HAIRPIN_DEG)


class PathThroughUnderADeckTests(unittest.TestCase):
    def _path_under_the_deck(self, through):
        """A footpath along the canal's east bank, under the deck's east end:
        the faces of it under the deck, by their layer."""
        import shapely

        from src.deck_storey import build_storeys
        from src.layered import ROAD, WALKWAY, GroundArea

        path = GroundArea([_rect_ring(1088.0, 2060.0, 1090.0, 2100.0)], WALKWAY, "Tegels")
        ground, areas, plan, _, _ = _canal_street(on_deck=[
            GroundArea([_rect_ring(1070.0, 2075.0, 1090.0, 2085.0)], ROAD, "Bakstenen", level=1), path,
        ])
        build_storeys(plan, areas, ground, through=through)
        mesh = ground.mesh
        sizes = np.asarray(mesh.face_sizes)
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        centre = np.array([mesh.vertices[mesh.face_loops[s:s + n], :2].mean(axis=0) for s, n in zip(starts, sizes)])
        under = shapely.contains_xy(shapely.box(1088.0, 2076.0, 1090.0, 2084.0), centre[:, 0], centre[:, 1])
        return np.asarray(mesh.face_kind)[under]

    def test_a_path_through_under_a_deck_stays_a_path(self):
        """The cycle path through the Van Sijpesteijntunnel, under the tracks'
        deck, was made terrain and wore the aerial photo. The plan's
        underpass goes through: it stays the path it is."""
        import shapely

        from src.layered import TERRAIN, WALKWAY

        kept = self._path_under_the_deck(shapely.box(1088.0, 2060.0, 1090.0, 2100.0))
        self.assertTrue(len(kept))
        self.assertTrue((kept == WALKWAY).all())
        hidden = self._path_under_the_deck(None)
        self.assertTrue((hidden == TERRAIN).all())


class RailwayDeckTests(unittest.TestCase):
    def test_a_deck_that_carries_track_is_built_to_its_beds(self):
        """In the yard at Utrecht a railway deck came down 1.4 m to the paving
        past its end, under rails that stayed level; and, read off the survey
        over the rails, its top stood up to 0.2 m into the ballast."""
        import shapely

        from src.structures import KIND_DECK, StructurePart, plan_decks

        ground, areas, plan, deck, wet = _canal_street()
        bed = np.column_stack([np.arange(1060.0, 1101.0), np.full(41, 2080.0), np.full(41, 3.45)])

        class Beds:
            def bed_points(self, outline):
                return bed[shapely.contains_xy(outline, bed[:, 0], bed[:, 1])]

        part = StructurePart(rings=[_rect_ring(1070.0, 2075.0, 1090.0, 2085.0)], kind=KIND_DECK, level=1)
        railway = plan_decks(
            _bbox(), structures_cfg={"deck_planes": False}, terrain=types.SimpleNamespace(
                layers=ground, sample=lambda x, y: np.full(np.shape(np.atleast_1d(x)), 3.0),
                surface=ground.surface_at,
            ),
            dsm_sampler=lambda x, y: np.full(np.shape(np.atleast_1d(x)), 3.6),
            water=None, parts=[part], tracks=Beds(),
        )
        self.assertEqual(railway.ends[id(part)], [])
        top = railway.profiles[id(part)]
        # At the beds, not at the 3.6 m the survey read over the rails.
        np.testing.assert_allclose(top(np.array([1070.0, 1080.0, 1090.0]), np.full(3, 2080.0)), 3.45, atol=0.01)
        # The same deck without the track comes down to its streets.
        self.assertTrue(plan.ends[id(deck)])


def _bbox():
    from src.geo import BBox

    return BBox(1000.0, 2000.0, 1160.0, 2160.0)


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


class GroundUnderANarrowDeckTests(unittest.TestCase):
    """A deck 3 m deep has no corner of the ground under it alone: all are on
    its edge, at the height of the grass beside it."""

    DECK = (1069.0, 2078.5, 1091.0, 2081.5)

    @classmethod
    def setUpClass(cls):
        import shapely

        from src.deck_storey import UNDER_GAP_M, _seat
        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.layered import GRASS, GroundArea, build_layered_ground

        axis_x, axis_y = np.linspace(1000.0, 1160.0, 81), np.linspace(2000.0, 2160.0, 81)
        heights = np.full((81, 81), 3.0)
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis_x, ys=axis_y, bbox=BBox(1000.0, 2000.0, 1160.0, 2160.0),
            center_z_nap=3.0, nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="t", resolution_m=0.5, measured=heights.copy(),
        )
        deck = shapely.box(*cls.DECK)
        around = [_rect_ring(1040.0, 2060.0, 1120.0, 2100.0), _rect_ring(*cls.DECK)]
        cls.ground = build_layered_ground(terrain, [GroundArea(around, GRASS, "Gras")], prefix="T")
        cls.top, cls.gap = 2.95, UNDER_GAP_M

        def tops(x, y):
            return np.where(shapely.dwithin(deck, shapely.points(x, y), 0.06), cls.top, np.nan)

        cls.before = len(cls.ground.mesh.vertices)
        _, cls.lowered = _seat(cls.ground, [deck], tops)

    def _at(self, inset):
        x0, y0, x1, y1 = self.DECK
        gx, gy = np.meshgrid(np.linspace(x0 + inset, x1 - inset, 40), np.linspace(y0 + inset, y1 - inset, 12))
        return np.asarray(self.ground.surface_at(gx, gy))

    def test_the_ground_stays_under_the_deck(self):
        self.assertGreater(self.lowered, 0)
        self.assertLessEqual(float(self._at(0.05).max()), self.top - self.gap + 0.01)

    def test_the_ground_beside_it_is_left(self):
        beside = self._at(-0.01)
        for edge in (beside[0], beside[-1], beside[:, 0], beside[:, -1]):
            np.testing.assert_allclose(edge, 3.0, atol=1e-6)

    def test_the_sheet_stays_closed(self):
        from types import SimpleNamespace

        from src.checks.report import CheckReport
        from src.checks.terrain import check_terrain_mesh

        report = CheckReport()
        check_terrain_mesh(report, SimpleNamespace(mesh=self.ground.mesh))
        self.assertTrue(all(c.passed for c in report.checks), [c.detail for c in report.checks])
        faces = len(self.ground.mesh.face_sizes)
        for array in (self.ground.mesh.face_kind, self.ground.mesh.face_part,
                      self.ground.face_material, self.ground.face_object):
            self.assertEqual(len(array), faces)
        for array in (self.ground.mesh.measured_z, self.ground.mesh.vertex_on):
            self.assertEqual(len(array), len(self.ground.mesh.vertices))
        self.assertEqual(len(self.ground.mesh.vertices), self.before + self.lowered)

    def test_the_check_reads_ground_that_comes_through(self):
        from src.checks.structures import ground_through_decks

        x0, y0, x1, y1 = self.DECK
        x0, y0, x1, y1 = x0 + 0.05, y0 + 0.05, x1 - 0.05, y1 - 0.05
        for top, share in ((self.top, 0.0), (self.top - self.gap - 0.1, 1.0)):
            deck = np.array([[[x0, y0, top], [x1, y0, top], [x1, y1, top]],
                             [[x0, y0, top], [x1, y1, top], [x0, y1, top]]])
            through, whole = ground_through_decks(deck, self.ground)
            self.assertAlmostEqual(whole, (x1 - x0) * (y1 - y0), places=6)
            self.assertAlmostEqual(through, share * whole, places=6)


class AbutmentTests(unittest.TestCase):
    """A quay at 1 m with a footpath on it under a bridge, and the street at
    5.3 m at the bridge's end: between them the one sheet of the ground has
    nothing but a slope."""

    QUAY, STREET = 1.0, 5.3

    def _ground(self, bank):
        """Quay to y = 4, up to the street at y = 4 + `bank`, street beyond."""
        from types import SimpleNamespace

        xs, ys = [0.0, 2.0, 4.0, 6.0], [0.0, 4.0, 4.0 + bank, 8.0 + bank]
        vertices = np.array([[x, y, self.QUAY if y <= 4.0 else self.STREET] for y in ys for x in xs])
        faces = [[4 * r + c, 4 * r + c + 1, 4 * r + c + 5, 4 * r + c + 4] for r in range(3) for c in range(3)]
        mesh = SimpleNamespace(
            vertices=vertices, measured_z=vertices[:, 2].copy(), vertex_on=np.zeros(16, dtype=np.int8),
            face_sizes=np.full(9, 4, dtype=np.int32), face_loops=np.concatenate(faces),
            face_kind=np.zeros(9, dtype=np.int8), face_part=np.zeros(9, dtype=np.int8), _locator=None,
        )
        return SimpleNamespace(mesh=mesh, face_material=np.full(9, -1), face_object=np.full(9, -1))

    def _drop(self, bank=1.4, ways=True, deck_to=None):
        import shapely

        from src.deck_storey import _drop_at_abutments

        layers = self._ground(bank)
        # The path runs along the west side only; the slope is all one.
        path = shapely.box(0.0, 0.0, 1.0, 4.0) if ways else shapely.Polygon()
        end = 4.0 + bank if deck_to is None else deck_to
        return layers, _drop_at_abutments(layers, shapely.box(-1.0, -1.0, 7.0, end), path)

    def test_it_goes_straight_down_to_the_path(self):
        from src.checks.conflicts import ground_triangles, top_at

        layers, lowered = self._drop()
        self.assertEqual(lowered, 4)
        mesh = layers.mesh
        tris, _ = ground_triangles({"vertices": mesh.vertices, "face_sizes": mesh.face_sizes,
                                    "face_loops": mesh.face_loops})
        for y, z in ((4.5, self.QUAY), (5.3, self.QUAY), (5.5, self.STREET)):
            at, _ = top_at(tris, np.array([[0.5, y], [3.1, y], [5.5, y]]))
            np.testing.assert_allclose(at, z, atol=1e-6)
        for array in (mesh.face_kind, mesh.face_part, layers.face_material, layers.face_object):
            self.assertEqual(len(array), len(mesh.face_sizes))

    def test_the_sheet_stays_closed(self):
        """Every side of a face but the area's own edge has a face beside it."""
        layers, _ = self._drop()
        mesh, sides, start = layers.mesh, {}, 0
        for size in mesh.face_sizes:
            face = mesh.face_loops[start: start + size].tolist()
            start += size
            for side in zip(face, face[1:] + face[:1]):
                self.assertNotIn(side, sides)
                sides[side] = True
        for a, b in sides:
            if (b, a) not in sides:
                p, q = mesh.vertices[a], mesh.vertices[b]
                self.assertTrue(any(p[k] == q[k] == edge for k, edge in ((0, 0.0), (0, 6.0), (1, 0.0), (1, 9.4)))
                                or abs(p[0] - q[0]) < 1e-9, (p, q))

    def test_ground_that_goes_on_past_the_deck_is_left(self):
        """Its top lies beside the bridge, not under it: let down, the yard
        at Utrecht Centraal had a notch in its edge."""
        self.assertEqual(self._drop(deck_to=5.0)[1], 0)

    def test_a_gentle_bank_and_a_bridge_over_no_path_are_left(self):
        self.assertEqual(self._drop(bank=8.0)[1], 0)
        self.assertEqual(self._drop(ways=False)[1], 0)


class RoofedDeckOverWaterTests(unittest.TestCase):
    def test_the_open_ends_of_a_deck_under_a_roof_are_kept_at_the_street(self):
        """Hoog Catharijne's deck over the Catharijnesingel is 82% under its
        roof and is the building's; the walkways at either end, out in the
        open, are bridges of their own and were gone with it. They land on
        the streets either side, whatever the survey reads over them: the
        floors overhead."""
        from src.elevation import TerrainResult
        from src.geo import BBox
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
        # Along the canal, bank to bank; a roof over the middle 50 m of its 80.
        deck = StructurePart(rings=[_rect_ring(1066.0, 2040.0, 1094.0, 2120.0)], kind=KIND_DECK, level=1)
        x0, x1, y0, y1 = 1060.0, 1100.0, 2055.0, 2105.0
        roof = np.array([[[x0, y0, 25.0], [x1, y0, 25.0], [x1, y1, 25.0]],
                         [[x0, y0, 25.0], [x1, y1, 25.0], [x0, y1, 25.0]]])
        buildings = types.SimpleNamespace(buildings=[types.SimpleNamespace(roof_tris=roof)])

        def dsm(x, y):  # the floors overhead
            return np.full(np.shape(np.atleast_1d(x)), 20.0)

        parts = [deck]
        plan = plan_decks(bbox, structures_cfg={}, terrain=terrain, dsm_sampler=dsm,
                          water=[canal], buildings=buildings, parts=parts)
        self.assertEqual(plan.left_out, {id(deck)})
        self.assertEqual(plan.open_ends, 2)
        self.assertEqual(len(parts), 1)  # the run's own list is left as it was
        ends = [p for p in plan.parts if p is not deck]
        self.assertEqual(sorted(round(_rings_area(p.rings)) for p in ends), [420, 420])
        on = np.asarray(plan.at(np.array([1080.0, 1080.0, 1080.0]), np.array([2047.0, 2112.0, 2080.0])))
        self.assertTrue(np.isnan(on[2]), on)  # under the roof
        self.assertTrue(np.isfinite(on[:2]).all(), on)
        self.assertTrue((np.abs(on[:2] - 3.0) < 1.0).all(), on)


def _rings_area(rings) -> float:
    import shapely

    return shapely.Polygon(rings[0], rings[1:]).area
