"""Tests for src/track_profile.py: one smooth bed along each run of track."""

import unittest

import numpy as np

from tests.helpers import _rect_ring


def _x(x):
    return np.asarray(x, dtype=float)


class TestTrackProfiles(unittest.TestCase):
    """A yard 200 m long along x. The terrain model sees the ballast at
    4.3 m rising 1 mm a metre, except under a roof from x = 60 to 140, where
    the surface model reads the roof at 12 m over its first half, and the
    ballast, with a train on it, over its second. The grid filled the hole
    from the bus station beyond: a basin at 0.6 m."""

    @staticmethod
    def bed(x):
        return 4.3 + 0.001 * _x(x)

    def dtm(self, x, y):
        return np.where((_x(x) > 60.0) & (_x(x) < 140.0), np.nan, self.bed(x))

    def dsm(self, x, y):
        x = _x(x)
        return np.select([x < 100.0, (x > 110.0) & (x < 120.0)], [12.0, 8.0], self.bed(x))

    @staticmethod
    def basin(x, y):
        return np.where((_x(x) > 60.0) & (_x(x) < 140.0), 0.6, 4.3)

    def test_the_bed_runs_smooth_through_a_hole_in_the_survey(self):
        """Under the roof over Utrecht Centraal the tracks ran down into the
        grid's basin and up again, 3 m in 12 m."""
        from src.rails import KIND_TRAIN, PROFILES, RailLine, RailSet, build_track_geometry
        from src.track_profile import GRADE, plan_profiles

        lines = [RailLine(np.array([[0.0, 0.0], [200.0, 0.0]]), KIND_TRAIN, 0)]
        profiles = plan_profiles(lines, dtm=self.dtm, dsm=self.dsm, fallback=self.basin)
        self.assertGreater(profiles.counts["readings_left_out"], 30)  # the roof and the train
        rails = RailSet(lines=lines)
        build_track_geometry(rails, profiles, street=self.basin)
        _, points, top = rails.drawn[0]
        shape = PROFILES[KIND_TRAIN]
        np.testing.assert_allclose(top - shape.rail_height, self.bed(points[:, 0]), atol=0.03)
        grade = np.abs(np.diff(top) / np.diff(points[:, 0]))
        self.assertLessEqual(float(grade.max()), GRADE[KIND_TRAIN] + 1e-6)
        # Nothing was read under the roof's first half.
        self.assertTrue(np.isnan(profiles.read_on(0, [[80.0, 0.0]])).all())

    def test_a_street_is_held_where_a_bridges_track_runs_on_into_it(self):
        """The tram's lanes beside Utrecht Centraal, unseen by the survey for
        their last 35 m, met the bridge's rails 0.4 m and 3 m too low."""
        from src.rails import KIND_METRO, KIND_TRAM, PROFILES, RailLine
        from src.track_profile import STREET_END_M, plan_profiles

        lines = [
            RailLine(np.array([[0.0, 0.0], [50.0, 0.0]]), KIND_METRO, 1),
            RailLine(np.array([[50.0, 0.0], [90.0, 0.0]]), KIND_TRAM, 0),
            # Off the area's edge, and one over the street with no tram at its end.
            RailLine(np.array([[0.0, 30.0], [50.0, 30.0]]), KIND_METRO, 1),
        ]
        profiles = plan_profiles(lines, dsm=lambda x, y: np.full(np.shape(x), 5.1))
        ends = profiles.street_ends()
        np.testing.assert_allclose(ends[:, 0], 50.0 + STREET_END_M)
        self.assertAlmostEqual(float(np.ptp(ends[:, 1])), 2 * PROFILES[KIND_METRO].ballast_half_width)
        # The tram's rails 3 cm over the street, the bridge's on their ballast.
        on_the_bridge = float(profiles.ground_on(0, [[50.0, 0.0]])[0]) + (
            PROFILES[KIND_METRO].ballast_lift + PROFILES[KIND_METRO].rail_height)
        np.testing.assert_allclose(ends[:, 2] + PROFILES[KIND_TRAM].rail_height, on_the_bridge)
        self.assertEqual(plan_profiles(lines[:1]).street_ends().shape, (0, 3))

    def test_no_steeper_than_a_train_climbs_and_flatter_along_a_platform(self):
        import shapely

        from src.rails import KIND_TRAIN, RailLine
        from src.track_profile import GRADE, PLATFORM_GRADE, STEP_M, plan_profiles

        def dtm(x, y):  # a 1.2 m step at x = 50, a 2% slope from x = 100
            x = _x(x)
            return 4.0 + np.where(x > 50.0, 1.2, 0.0) + 0.02 * np.clip(x - 100.0, 0.0, None)

        lines = [RailLine(np.array([[0.0, 0.0], [200.0, 0.0]]), KIND_TRAIN, 0)]
        platform = shapely.box(120.0, 2.0, 180.0, 10.0)
        profiles = plan_profiles(lines, dtm=dtm, platforms=[platform])
        grade = np.diff(profiles.ground[0]) / STEP_M
        self.assertLessEqual(float(np.abs(grade).max()), GRADE[KIND_TRAIN] + 1e-6)
        along = profiles.along[0][1:]
        beside = (along > 130.0) & (along < 170.0)
        self.assertLessEqual(float(np.abs(grade[beside]).max()), PLATFORM_GRADE + 1e-6)

    def test_a_deck_eased_down_to_the_street_does_not_bend_the_track(self):
        """A short railway deck in the yard, 4.2 m, eased down at its east end
        to the path beyond it at 2.7 m (`decks.deck_profile`), while the survey
        reads the ballast running on level: the rails dipped 1.7 m there and
        climbed 27% back to the next track."""
        from src.rails import KIND_TRAIN, PROFILES, RailLine, RailSet, build_track_geometry
        from src.track_profile import GRADE, plan_profiles

        def deck(x, y):
            x = _x(x)
            eased = 4.2 - 1.5 * np.clip((x - 20.0) / 6.0, 0.0, 1.0)
            return np.where((x > 0.0) & (x < 26.0), eased, np.nan)

        dsm = lambda x, y: np.full(np.shape(x), 4.2 + PROFILES[KIND_TRAIN].ballast_lift)  # noqa: E731
        lines = [RailLine(np.array([[0.0, 0.0], [26.0, 0.0]]), KIND_TRAIN, 1),
                 RailLine(np.array([[26.0, 0.0], [60.0, 0.0]]), KIND_TRAIN, 0)]
        dtm = lambda x, y: np.where(_x(x) < 26.0, np.nan, 4.2 + PROFILES[KIND_TRAIN].ballast_lift)  # noqa: E731
        profiles = plan_profiles(lines, dtm=dtm, dsm=dsm, deck_at=deck)
        self.assertGreater(profiles.counts["readings_deck"], 4)
        self.assertGreater(profiles.counts["readings_deck_off_the_survey"], 0)
        rails = RailSet(lines=lines)
        build_track_geometry(rails, profiles, street=deck)
        for _, points, top in rails.drawn:
            np.testing.assert_allclose(top - PROFILES[KIND_TRAIN].rail_height, 4.2 + 0.12, atol=0.05)
            grade = np.abs(np.diff(top) / np.diff(points[:, 0]))
            self.assertLessEqual(float(grade.max()), GRADE[KIND_TRAIN] + 1e-6)

    def test_a_deck_carries_the_raised_track_and_not_the_tram_under_it(self):
        """Under the viaduct by Utrecht Centraal a tram runs at grade, inside
        the deck's outline: taken for the deck's beds, it brought a piece of
        the deck down to the road."""
        import shapely

        from src.rails import KIND_TRAIN, KIND_TRAM, RailLine
        from src.track_profile import plan_profiles

        on_deck = RailLine(np.array([[0.0, 0.0], [40.0, 0.0]]), KIND_TRAIN, 1)
        under = RailLine(np.array([[0.0, 5.0], [40.0, 5.0]]), KIND_TRAM, 0)
        profiles = plan_profiles(
            [on_deck, under],
            dtm=lambda x, y: np.where(_x(y) > 2.5, 0.3, np.nan),
            dsm=lambda x, y: np.full(np.shape(x), 5.6),
        )
        beds = profiles.bed_points(shapely.box(-1.0, -3.0, 41.0, 8.0))
        self.assertGreater(len(beds), 30)
        # A tram on a deck is set in its paving, with no bed.
        tram = plan_profiles([RailLine(np.array([[0.0, 0.0], [40.0, 0.0]]), KIND_TRAM, 1)],
                             dsm=lambda x, y: np.full(np.shape(x), 5.6))
        self.assertEqual(len(tram.bed_points(shapely.box(-1.0, -3.0, 41.0, 8.0))), 0)
        self.assertTrue((np.abs(beds[:, 1]) < 0.01).all())  # the raised track's only
        self.assertGreater(float(beds[:, 2].min()), 5.0)

    def test_a_run_goes_straight_through_a_switch_and_the_turnout_starts_on_it(self):
        from src.rails import KIND_TRAIN, RailLine
        from src.track_profile import plan_profiles, runs

        a = RailLine(np.array([[0.0, 0.0], [50.0, 0.0]]), KIND_TRAIN, 0)
        b = RailLine(np.array([[100.0, 0.0], [50.0, 0.0]]), KIND_TRAIN, 0)  # drawn the other way
        c = RailLine(np.array([[50.0, 0.0], [93.3, 25.0]]), KIND_TRAIN, 0)  # 30 degrees off
        found = sorted(sorted(i for i, _ in run) for run in runs([a, b, c]))
        self.assertEqual(found, [[0, 1], [2]])

        def dtm(x, y):  # the turnout's own readings are 0.3 m higher
            return 4.0 + np.where(_x(y) > 1.0, 0.3, 0.0)

        profiles = plan_profiles([a, b, c], dtm=dtm)
        switch = [[50.0, 0.0]]
        self.assertAlmostEqual(float(profiles.ground_on(0, switch)[0]), float(profiles.ground_on(1, switch)[0]), places=6)
        self.assertLess(abs(float(profiles.ground_on(2, switch)[0] - profiles.ground_on(0, switch)[0])), 0.02)

    def test_the_railway_ground_is_laid_to_the_beds(self):
        """In the railway's own areas the ground is the ground under the
        ballast, raised out of the basin; outside them, or beyond the beds'
        reach, it stays as it was."""
        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.layered import GroundArea
        from src.rails import KIND_TRAIN, PROFILES, RailLine
        from src.track_profile import BED_REACH_M, lay_rail_beds, plan_profiles, rail_areas

        axis = np.arange(0.0, 200.0 + 1e-9, 1.0)
        ys = np.arange(-30.0, 30.0 + 1e-9, 1.0)
        gx, gy = np.meshgrid(axis, ys)
        heights = self.basin(gx, gy).astype(np.float32)
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis, ys=ys, bbox=BBox(0.0, -30.0, 200.0, 30.0),
            center_z_nap=4.0, nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="t", resolution_m=1.0, measured=heights.copy(),
        )
        lines = [RailLine(np.array([[0.0, 0.0], [200.0, 0.0]]), KIND_TRAIN, 0)]
        profiles = plan_profiles(lines, dtm=self.dtm, dsm=self.dsm)
        areas = rail_areas([
            GroundArea([_rect_ring(0.0, -6.0, 200.0, 25.0)], 0, "Grind", 0, "spoorbaan"),
            GroundArea([_rect_ring(0.0, -30.0, 200.0, -6.0)], 0, "Tegels", 0, "voetpad"),
            GroundArea([_rect_ring(0.0, -6.0, 200.0, 25.0)], 0, "Grind", 1, "spoorbaan"),
        ])
        self.assertEqual(len(areas), 1)
        stats, laid = lay_rail_beds(terrain, profiles, areas)
        self.assertGreater(stats["nodes_raised"], 0)
        lift = PROFILES[KIND_TRAIN].ballast_lift
        row = np.flatnonzero(ys == 2.0)[0]
        # Inside the area: not on its outline, at either end.
        np.testing.assert_allclose(terrain.measured[row, 1:-1], self.bed(axis[1:-1]) - lift, atol=0.03)
        np.testing.assert_array_equal(terrain.heights, terrain.measured)
        self.assertTrue(laid[row, 1:-1].all())
        np.testing.assert_array_equal(terrain.measured[ys < -6.0], heights[ys < -6.0])  # the bus station
        far = ys > BED_REACH_M + 0.5
        np.testing.assert_array_equal(terrain.measured[far], heights[far])
        self.assertFalse(laid[far].any())

    def test_the_yard_goes_on_to_its_edge(self):
        """Under the roof the bare-earth model sees nothing: paving at the
        height of the beds there is the yard's, and so is a hut beyond it.
        Not a platform, 0.9 m higher, paving the survey saw, nor paving at
        the beds' height that touches none of the yard."""
        import shapely

        from src.rails import KIND_TRAIN, PROFILES, RailLine
        from src.track_profile import plan_profiles, yard_margins

        lines = [RailLine(np.array([[0.0, 0.0], [200.0, 0.0]]), KIND_TRAIN, 0)]
        profiles = plan_profiles(lines, dtm=self.dtm, dsm=self.dsm)
        shapes = [
            shapely.box(105.0, 4.0, 135.0, 6.0),    # the hut, first in the list
            shapely.box(105.0, 2.0, 135.0, 4.0),    # the paving between it and the tracks
            shapely.box(105.0, -5.0, 135.0, -2.0),  # a platform
            shapely.box(10.0, 2.0, 40.0, 4.0),      # the survey saw its ground
            shapely.box(105.0, 8.0, 135.0, 9.0),    # a street past a gap
        ]

        def dsm(x, y):
            return self.bed(x) + np.where(_x(y) < -2.0, 0.9, 0.0)

        mine = yard_margins([shapely.box(0.0, -2.0, 200.0, 2.0)], shapes, profiles, dtm=self.dtm, dsm=dsm)
        self.assertEqual(mine, [0, 1])
        self.assertEqual(yard_margins([], shapes, profiles, dtm=self.dtm, dsm=dsm), [])

        # Laid to the beds up to its outline, and nothing past it.
        self.assertTrue(np.isnan(profiles.margin_at([120.0], [3.0])).all())
        profiles.margins = shapely.union_all([shapes[i] for i in mine])
        at = profiles.margin_at(np.full(4, 120.0), np.array([3.0, 6.0, 6.2, -3.0]))
        lift = PROFILES[KIND_TRAIN].ballast_lift
        np.testing.assert_allclose(at[:2], self.bed(120.0) - lift, atol=0.03)
        self.assertTrue(np.isnan(at[2:]).all())

    def test_the_ground_is_cut_along_the_edges_of_the_ballast(self):
        import shapely

        from src.layered import GroundArea
        from src.track_profile import split_on_beds

        yard = GroundArea([np.array([[0, 0], [40, 0], [40, 20], [0, 20], [0, 0]], float)], 1, "Grind")
        raised = GroundArea([np.array([[0, 0], [40, 0], [40, 20], [0, 20], [0, 0]], float)], 1, "Grind", level=1)
        bed = shapely.LineString([(-5, 10), (45, 10)]).buffer(1.95, cap_style="flat")
        pieces = split_on_beds([yard, raised], bed)
        self.assertEqual(len(pieces), 4)
        ground = [p for p in pieces if p.level == 0]
        self.assertEqual({p.material for p in ground}, {"Grind"})
        self.assertAlmostEqual(sum(shapely.Polygon(p.rings[0]).area for p in ground), 800.0, places=3)
        self.assertTrue(any(abs(shapely.Polygon(p.rings[0]).area - 40 * 3.9) < 1e-6 for p in ground))
        for p in ground:
            self.assertTrue(np.allclose(p.rings[0][0], p.rings[0][-1]))
        # A sliver thinner than a grid square leaves the area whole.
        self.assertEqual(len(split_on_beds([yard], shapely.box(-5, 19.6, 45, 30))), 1)

    def test_a_thin_corner_of_bed_does_not_keep_the_whole_yard_whole(self):
        """The yard on the Maas: a track through it, and the corner of another
        one's bed cut by its outline. Nothing was cut, and the yard came up
        through the ballast."""
        import shapely

        from src.layered import ROAD, TERRAIN, GroundArea
        from src.track_profile import split_on_beds

        yard = GroundArea([np.array([[0, 0], [40, 0], [40, 20], [0, 20], [0, 0]], float)], 1, "Grind")
        bed = shapely.union_all([shapely.box(-5, 8, 45, 12), shapely.box(38, 19.7, 45, 24)])
        sizes = sorted(shapely.Polygon(p.rings[0]).area for p in split_on_beds([yard], bed))
        np.testing.assert_allclose(sizes, [160.0, 320.0, 320.0])
        # A strip between two beds lies with them.
        beds = shapely.union_all([shapely.box(-5, 6, 45, 9.7), shapely.box(-5, 10.3, 45, 14)])
        sizes = sorted(shapely.Polygon(p.rings[0]).area for p in split_on_beds([yard], beds))
        np.testing.assert_allclose(sizes, [240.0, 240.0, 320.0])
        # And is gravel in a yard of another kind, or the two are joined again.
        pieces = split_on_beds([GroundArea(yard.rings, TERRAIN, "Erf")], beds)
        self.assertEqual(sorted((p.layer, p.material) for p in pieces),
                         sorted([(ROAD, "Grind"), (TERRAIN, "Erf"), (TERRAIN, "Erf")]))

    def test_track_in_a_road_is_a_street_tram(self):
        from src.geo import BBox
        from src.plan import Plan
        from src.rails import KIND_METRO, KIND_TRAM, build_rails

        def feature(collection, ident, geometry, **props):
            return {"id": ident, "geometry": geometry, "properties": {"lokaal_id": ident, **props}}

        road = feature("wegdeel", "road", {"type": "Polygon", "coordinates": [[[0, 0], [60, 0], [60, 8], [0, 8], [0, 0]]]},
                       functie="ov-baan", relatieve_hoogteligging=0)
        bed = feature("wegdeel", "bed", {"type": "Polygon", "coordinates": [[[0, 20], [60, 20], [60, 28], [0, 28], [0, 20]]]},
                      functie="spoorbaan", relatieve_hoogteligging=0)
        line = lambda ident, y: feature("spoor", ident, {"type": "LineString", "coordinates": [[2, y], [58, y]]},
                                        functie="sneltram", relatieve_hoogteligging=0)
        plan = Plan.of(BBox(0, 0, 60, 30), {"wegdeel": [road, bed], "spoor": [line("in_road", 4), line("on_bed", 24)]})
        rails = build_rails(plan)
        kinds = {l.ident: l.kind for l in rails.lines}
        self.assertEqual(kinds, {"in_road": KIND_TRAM, "on_bed": KIND_METRO})
        self.assertEqual(rails.counts["tracks_in_the_street"], 1)

    def test_a_fast_tram_in_a_bus_lane_on_a_viaduct_is_set_in_it(self):
        """Up on the Westplein viaduct the fast tram runs in the buses' lane:
        planned with its deck, as track on a bridge is, and drawn with no bed."""
        from src.geo import BBox
        from src.plan import Plan
        from src.rails import KIND_METRO, PROFILES, KIND_TRAM, build_rails, build_track_geometry

        lane = {"id": "lane", "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [60, 0], [60, 8], [0, 8], [0, 0]]]},
                "properties": {"lokaal_id": "lane", "functie": "OV-baan", "relatieve_hoogteligging": 1}}
        track = {"id": "up", "geometry": {"type": "LineString", "coordinates": [[2, 4], [58, 4]]},
                 "properties": {"lokaal_id": "up", "functie": "sneltram", "relatieve_hoogteligging": 1}}
        rails = build_rails(Plan.of(BBox(0, 0, 60, 30), {"wegdeel": [lane], "spoor": [track]}))
        self.assertEqual([(l.kind, l.flush) for l in rails.lines], [(KIND_METRO, True)])
        build_track_geometry(rails, street=lambda x, y: np.full(np.shape(x), 5.0))
        self.assertEqual(len(rails.ballast_tris), 0)
        tram = PROFILES[KIND_TRAM]
        self.assertAlmostEqual(float(rails.drawn[0][2].max()), 5.0 + tram.ballast_lift + tram.rail_height)


if __name__ == "__main__":
    unittest.main()


class TestGroundStaysOnTheBeds(unittest.TestCase):
    def _gravel(self, laid):
        """A yard of gravel on ground laid at 2.0 m, where the survey reads
        the ballast's top at 2.15 m, and the streets' sheet with it: the
        gravel's heights."""
        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.layered import ROAD, GroundArea, area_shape, build_layered_ground
        from src.street_sheet import Surface, lay_streets
        from tests.helpers import _rect_ring

        bbox = BBox(0.0, 0.0, 40.0, 40.0)
        axis = np.linspace(0.0, 40.0, 81)
        heights = np.full((81, 81), 2.0, dtype=np.float32)
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis, ys=axis, bbox=bbox, center_z_nap=2.0,
            nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="t", resolution_m=0.5, measured=heights.copy(),
        )
        def survey(x, y):
            return np.full(np.shape(x), 2.15)

        yard = GroundArea([_rect_ring(8.0, 8.0, 32.0, 32.0)], ROAD, "Grind", functie="spoorbaan")
        ground = build_layered_ground(
            terrain, [yard], prefix="T", ground_at=survey, laid=np.full((81, 81), laid),
            streets=lay_streets(bbox.as_list(), [Surface(area_shape(yard))], ground_at=survey, grid_at=survey),
        )
        mesh = ground.mesh
        gravel = np.unique(np.asarray(mesh.face_loops)[np.repeat(np.asarray(mesh.face_kind) == ROAD, mesh.face_sizes)])
        return mesh.vertices[gravel, 2]

    def test_the_ground_laid_on_the_beds_is_not_fitted_to_the_ballast_top(self):
        self.assertLess(float(np.abs(self._gravel(True) - 2.0).max()), 0.01)
        self.assertGreater(float(np.median(self._gravel(False))), 2.1)
