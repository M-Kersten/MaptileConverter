"""Tests for src/raised.py: decks over land."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import _rect_ring


class TestDecksOverLand(unittest.TestCase):
    """A deck over land is a plane for each road, path and square on it, its
    flights of steps treads between them, and the ground under it the road
    that runs under it (`src/raised.py`, `structures.fill_under_decks`)."""

    def test_the_floor_is_read_under_a_roof(self):
        """Under the station's awnings the roof has more readings than the
        floor: the floor is the plane with readings on it and none under it."""
        from src.raised import fit_plane

        rng = np.random.default_rng(1)
        points = rng.uniform(0.0, 20.0, size=(500, 2))
        z = 10.0 + 0.02 * points[:, 0] + rng.normal(0.0, 0.02, len(points))
        roof = rng.random(len(points)) < 0.55
        z[roof] = 16.0 + rng.normal(0.0, 0.05, int(roof.sum()))
        fit = fit_plane(points, z, seed=3)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(float(fit.at(10.0, 10.0)), 10.2, delta=0.05)
        self.assertAlmostEqual(float(fit.grad[0]), 0.02, delta=0.006)

    def _stairway(self):
        """A deck 40 m by 10 m: a square at 4 m, a flight of steps, a square
        at 7 m, the surface model reading each as it is."""
        import shapely

        from src.raised import plan_raised

        def dsm(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            return np.clip(4.0 + 0.3 * (x - 15.0), 4.0, 7.0)

        def ground(x, y):
            return np.zeros(np.shape(np.atleast_1d(x)))

        parts = [
            (shapely.box(0.0, 0.0, 15.0, 10.0), "voetpad"),
            (shapely.box(15.0, 0.0, 25.0, 10.0), "voetpad op trap"),
            (shapely.box(25.0, 0.0, 40.0, 10.0), "voetpad"),
        ]
        return plan_raised([shapely.box(0.0, 0.0, 40.0, 10.0)], parts, ground_at=ground, dsm_at=dsm)

    def test_a_piece_that_carries_track_is_built_to_its_beds(self):
        """In the yard at Utrecht the deck read off the survey over the rails
        stood up to 0.2 m into the ballast; and a train standing on a deck
        when the survey was flown is no bed."""
        import shapely

        from src.raised import plan_raised

        track = shapely.box(0.0, 0.0, 40.0, 6.0)

        def beds_at(level):
            bed = np.column_stack([np.arange(0.5, 40.0), np.full(40, 3.0), np.full(40, level)])
            return lambda outline: bed[shapely.contains_xy(outline, bed[:, 0], bed[:, 1])]

        def dsm(x, y):
            return np.full(np.shape(np.atleast_1d(x)), 4.6)  # rails, sleepers, wires

        def ground(x, y):
            return np.zeros(np.shape(np.atleast_1d(x)))

        plan = plan_raised([track], [(track, "spoorbaan")], ground_at=ground, dsm_at=dsm,
                           beds=beds_at(4.4))
        self.assertAlmostEqual(float(plan.top(20.0, 3.0)[0]), 4.4, delta=0.01)
        self.assertEqual(plan.counts.get("on_the_tracks"), 1)
        on_a_train = plan_raised([track], [(track, "spoorbaan")], ground_at=ground, dsm_at=dsm,
                                 beds=beds_at(8.4))
        self.assertAlmostEqual(float(on_a_train.top(20.0, 3.0)[0]), 4.6, delta=0.05)
        self.assertEqual(on_a_train.counts.get("beds_read_a_train"), 1)

    def test_a_bridge_that_bends_is_cut_where_its_beds_leave_one_plane(self):
        """The tram's bridge beside Utrecht Centraal turns as it climbs, 69 m
        in one piece: its plane stood 0.11 m over one track's bed where it
        meets the street, and the rails stepped there."""
        import shapely

        from src.raised import plan_raised

        deck = shapely.box(0.0, 0.0, 80.0, 6.0)
        along = np.arange(0.5, 80.0)
        # Level, then up three in a hundred.
        bed = np.column_stack([along, np.full(len(along), 3.0),
                               4.0 + 0.03 * np.clip(along - 40.0, 0.0, None)])
        plan = plan_raised(
            [deck], [(deck, "ov-baan")], ground_at=lambda x, y: np.zeros(np.shape(np.atleast_1d(x))),
            dsm_at=lambda x, y: np.full(np.shape(np.atleast_1d(x)), 4.3),
            beds=lambda outline: bed[shapely.contains_xy(outline, bed[:, 0], bed[:, 1])],
        )
        np.testing.assert_allclose(plan.top(bed[:, 0], bed[:, 1]), bed[:, 2], atol=0.02)
        self.assertEqual(plan.counts.get("cut_at_the_beds"), 1)
        self.assertEqual(plan.counts.get("on_the_tracks"), 2)

    def test_a_strip_along_a_sloping_deck_slopes_with_it(self):
        """Level, the kerb along that bridge was a metre under its deck at one
        end and a metre over it at the other. A square beside it stays level:
        what it touches along one side says nothing of its far side."""
        import shapely

        from src.raised import plan_raised

        deck = shapely.box(0.0, 0.0, 60.0, 6.0)
        along = np.arange(0.5, 60.0)
        bed = np.column_stack([along, np.full(len(along), 3.0), 4.0 + 0.03 * along])
        at = np.array([2.0, 30.0, 58.0])
        tops = {}
        for name, beside in (("kerb", shapely.box(0.0, 6.0, 60.0, 6.4)),
                             ("square", shapely.box(0.0, 6.0, 60.0, 30.0))):
            plan = plan_raised(
                [deck.union(beside)], [(deck, "ov-baan"), (beside, "voetpad")],
                ground_at=lambda x, y: np.zeros(np.shape(np.atleast_1d(x))),
                dsm_at=lambda x, y: np.full(np.shape(np.atleast_1d(x)), np.nan),
                beds=lambda outline: bed[shapely.contains_xy(outline, bed[:, 0], bed[:, 1])],
            )
            middle = 0.5 * (beside.bounds[1] + beside.bounds[3])
            tops[name] = plan.top(at, np.full(3, middle))
        np.testing.assert_allclose(tops["kerb"], 4.0 + 0.03 * at, atol=0.02)
        np.testing.assert_allclose(tops["square"], 4.9, atol=0.05)

    def test_a_deck_with_track_comes_up_to_the_street_over_its_last_metre(self):
        """Its nearest corner was 7 m from the street, and that far the deck
        of the tram's bridge beside Utrecht Centraal lay over the ballast."""
        import shapely

        from src.raised import plan_raised

        deck = shapely.Polygon([(0.0, 0.0), (40.0, 0.0), (40.0, 6.0), (1.5, 6.0)])  # a skewed end
        bed = np.column_stack([np.arange(2.0, 40.0), np.full(38, 3.0), np.full(38, 4.0)])

        def ground(x, y):
            # The street, at the deck's own end and no further.
            at_the_end = np.abs(np.asarray(x) - 0.25 * np.asarray(y)) < 0.01
            return np.where(at_the_end, 4.23, 0.0)

        plan = plan_raised([deck], [(deck, "ov-baan")], ground_at=ground,
                           dsm_at=lambda x, y: np.full(np.shape(x), 4.1),
                           beds=lambda outline: bed)
        slab = plan.geometry(0.8, 0.0)[0][0]
        across = np.cross(slab[:, 1] - slab[:, 0], slab[:, 2] - slab[:, 0])
        top = slab[across[:, 2] > 0.5 * np.linalg.norm(across, axis=1)]
        shapes = shapely.polygons(top[:, :, :2])
        self.assertAlmostEqual(float(shapely.area(shapes).sum()), deck.area, delta=0.01)
        raised = shapely.union_all(shapes[(top[:, :, 2] > 4.01).any(axis=1)])
        self.assertAlmostEqual(float(top[:, :, 2].max()), 4.23, places=3)
        self.assertLess(raised.hausdorff_distance(shapely.LineString([(0.0, 0.0), (1.5, 6.0)])), 1.6)
        # No wall inside the deck where the lip is cut off.
        upright = slab[np.abs(across[:, 2]) < 0.01 * np.linalg.norm(across, axis=1)].mean(axis=1)
        self.assertLess(float(shapely.distance(deck.boundary, shapely.points(upright[:, :2])).max()), 0.01)

    def test_each_square_on_a_deck_has_its_own_level(self):
        plan = self._stairway()
        self.assertAlmostEqual(float(plan.top(5.0, 5.0)[0]), 4.0, delta=0.05)
        self.assertAlmostEqual(float(plan.top(35.0, 5.0)[0]), 7.0, delta=0.05)
        self.assertEqual(plan.counts.get("flights"), 1)

    def test_a_flight_of_steps_climbs_from_one_square_to_the_other(self):
        plan = self._stairway()
        # What stands on it walks up its pitch line.
        x = np.linspace(15.5, 24.5, 19)
        z = plan.top(x, np.full_like(x, 5.0))
        self.assertTrue(np.isfinite(z).all())
        self.assertTrue((np.diff(z) >= -1e-6).all())
        self.assertGreater(z[-1] - z[0], 2.0)
        # And it is built as treads: level tops, one riser higher each.
        built = plan.geometry(0.8, 0.05)
        self.assertEqual({kind for _, kind in built}, {"deck", "stairs"})
        stairs = np.concatenate([t for t, kind in built if kind == "stairs"])
        normal = np.cross(stairs[:, 1] - stairs[:, 0], stairs[:, 2] - stairs[:, 0])
        up = normal[:, 2] > 0.99 * np.linalg.norm(normal, axis=1)
        treads = np.unique(np.round(stairs[up][:, :, 2].mean(axis=1), 2))
        self.assertGreater(len(treads), 8)
        self.assertLess(float(np.diff(treads).max()), 0.25)

    def test_a_bridge_part_with_no_type_above_the_ground_is_a_deck(self):
        """The railway's viaducts at Utrecht Centraal are drawn so: left out,
        the track lay on the ground and the road under it ran into a bank."""
        from src.structures import KIND_DECK, KIND_PIER, _bridge_kind

        self.assertEqual(_bridge_kind({"relatieve_hoogteligging": 1}), (KIND_DECK, 1))
        self.assertEqual(
            _bridge_kind({"type_overbruggingsdeel": "waardeOnbekend", "relatieve_hoogteligging": 2}),
            (KIND_DECK, 2),
        )
        self.assertIsNone(_bridge_kind({"relatieve_hoogteligging": 0})[0])
        self.assertEqual(
            _bridge_kind({"type_overbruggingsdeel": "pijler", "relatieve_hoogteligging": 0})[0],
            KIND_PIER,
        )

    def test_track_on_a_viaduct_lies_on_the_deck_as_built(self):
        """The surface model's cell under the track is as often a train as
        the deck: where a deck is planned, the track lies on it, and past its
        end by as much. Neither it nor the track at grade beside it lies on
        the ground under the deck, which is cut for the road beneath: off the
        viaduct's end at Utrecht Centraal the tracks dipped 2 m into it."""
        from src.rails import KIND_TRAIN, RailLine, RailSet, build_track_geometry
        from src.track_profile import plan_profiles

        def east(x):
            return np.asarray(x, dtype=float)

        trench = lambda x, y: np.where(east(x) < 30.0, -1.0, 4.5)  # noqa: E731
        # The terrain model leaves the deck out; the surface model reads it,
        # and a train on it.
        dtm = lambda x, y: np.where(east(x) < 30.0, np.nan, 4.5)  # noqa: E731
        dsm = lambda x, y: np.where((east(x) > 10.0) & (east(x) < 16.0), 9.0, 4.5)  # noqa: E731
        # Where the track starts, on the deck's outline, the next deck begins.
        deck = lambda x, y: np.select([east(x) < 0.3, east(x) < 30.0], [5.2, 4.4], np.nan)  # noqa: E731
        line = np.array([[0.0, 0.0], [40.0, 0.0]])
        lines = [RailLine(line, KIND_TRAIN, 1), RailLine(line + [0.0, 10.0], KIND_TRAIN, 0)]
        rails = RailSet(lines=lines)
        profiles = plan_profiles(lines, dtm=dtm, dsm=dsm, deck_at=deck)
        build_track_geometry(rails, profiles, street=trench)
        self.assertGreater(profiles.counts["readings_deck_off_the_survey"], 4)  # the train
        self.assertLess(abs(float(rails.drawn[0][2][0]) - (4.4 + 0.32)), 0.05)
        tris = rails.ballast_tris
        up = tris[:, :, 1].max(axis=1) < 5.0
        on = up & (tris[:, :, 0].max(axis=1) < 26.0)
        off = up & (tris[:, :, 0].min(axis=1) > 34.0)
        self.assertGreater(tris[on][:, :, 2].min(), 4.4 - 1e-6)
        self.assertLess(tris[on][:, :, 2].max(), 4.53)
        self.assertGreater(tris[off][:, :, 2].min(), 4.3)
        self.assertLess(tris[off][:, :, 2].max(), 4.6)
        self.assertGreater(tris[~up][:, :, 2].min(), 4.3)
        self.assertLess(tris[~up][:, :, 2].max(), 4.6)

    # ---- the ground under a viaduct ---------------------------------------

    def _viaduct(self, dsm=True):
        """A viaduct running east over a road running north: the road at
        -1 m, the banks of grass either side at 4 m, the deck at 5 m. Under
        the deck's west half the survey read the deck as the ground, and a
        tree on it; under its east half it saw nothing. The grid filled the
        hole from all round: 4.5 m, a bank across the road."""
        from types import SimpleNamespace

        import rasterio
        from rasterio.transform import from_origin

        import src.structures as structures
        from src.geo import BBox

        def survey(x, y):
            road = (x > 40.0) & (x < 60.0)
            under = (y > 45.0) & (y < 55.0)
            z = np.where(road, -1.0, 4.0)
            return np.where(under, np.where(x < 50.0, 5.0, np.nan), z)

        def surface(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            y = np.atleast_1d(np.asarray(y, dtype=float))
            under = (y > 45.0) & (y < 55.0)
            z = np.where((x > 40.0) & (x < 60.0), -1.0, 4.0)
            z = np.where(under, 5.0, z)
            return np.where(under & (x > 26.0) & (x < 34.0), 12.0, z)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tif = Path(tmp.name) / "dtm.tif"
        centres = 0.25 + 0.5 * np.arange(200)
        cx, cy = np.meshgrid(centres, 100.0 - centres)
        with rasterio.open(
            tif, "w", driver="GTiff", width=200, height=200, count=1,
            dtype="float32", transform=from_origin(0.0, 100.0, 0.5, 0.5), nodata=None,
        ) as dataset:
            dataset.write(survey(cx, cy).astype(np.float32)[None])

        xs = ys = np.arange(101, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        heights = survey(gx, gy)
        heights = np.where(np.isfinite(heights) & ~((gy > 45.0) & (gy < 55.0)), heights, 4.5)
        terrain = SimpleNamespace(xs=xs, ys=ys, heights=heights.astype(np.float32),
                                  measured=heights.astype(np.float32), geotiff_path=tif)

        def feature(ring, **properties):
            return {"geometry": {"type": "Polygon", "coordinates": [ring.tolist()]},
                    "properties": properties}

        rows = {
            "overbruggingsdeel": [feature(_rect_ring(-5.0, 45.0, 105.0, 55.0),
                                          type_overbruggingsdeel="dek", relatieve_hoogteligging=1)],
            "wegdeel": [feature(_rect_ring(40.0, -5.0, 60.0, 105.0),
                                functie="rijbaan lokale weg", relatieve_hoogteligging=0)],
            "begroeidterreindeel": [
                feature(_rect_ring(-5.0, -5.0, 40.0, 105.0), relatieve_hoogteligging=0),
                feature(_rect_ring(60.0, -5.0, 105.0, 105.0), relatieve_hoogteligging=0),
            ],
        }

        from src.plan import Plan

        stats = structures.fill_under_decks(
            terrain, Plan.of(BBox(0.0, 0.0, 100.0, 100.0), rows), dsm_at=surface if dsm else None,
        )
        return terrain, stats

    def test_the_road_under_a_viaduct_is_at_its_own_height(self):
        terrain, stats = self._viaduct()
        self.assertEqual(stats["decks"], 1)
        for grid in (terrain.heights, terrain.measured):
            # [iy, ix]: the road under the deck, on both halves.
            for ix in (45, 50, 55):
                self.assertAlmostEqual(float(grid[50, ix]), -1.0, delta=0.05)

    def test_the_deck_read_as_ground_is_not_the_ground(self):
        """Under the west half the survey read the deck; under the tree on it
        the surface model stood far over that reading, and it still was."""
        terrain, stats = self._viaduct()
        self.assertGreater(stats["read_the_deck"], 0)
        self.assertEqual(stats["kept_as_ground"], 0)
        # The banks under the deck at the banks' height, the tree's too.
        for ix in (10, 30, 80):
            self.assertAlmostEqual(float(terrain.measured[50, ix]), 4.0, delta=0.05)

    def test_without_the_surface_model_only_the_unseen_ground_is_filled(self):
        terrain, stats = self._viaduct(dsm=False)
        self.assertEqual(stats["read_the_deck"], 0)
        # Read as ground, with nothing to say otherwise: kept as it was.
        self.assertAlmostEqual(float(terrain.measured[50, 45]), 4.5, delta=0.05)
        # The rest from the road's readings, no longer the bank across it.
        self.assertLess(float(terrain.measured[50, 55]), 4.0)

    # ---- a ramp into a car park -------------------------------------------

    @staticmethod
    def _ramp_survey(x, y):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        out = np.full(x.shape, 3.0)
        lane = np.abs(y) < 3.0
        down = lane & (x < 0.0)
        # The open ramp climbs at 10% to the street, 30 m out.
        out[down] = -0.3 + 0.1 * np.minimum(-x[down], 33.0)
        out[lane & (x >= 0.0) & (x <= 20.0)] = np.nan
        return out

    def _ramp_plan(self, survey, polygons=()):
        import shapely

        from src.tunnels import plan_tunnels

        return plan_tunnels(
            list(polygons), ground=lambda x, y: np.full(np.shape(np.atleast_1d(x)), 3.0),
            survey=survey, area=shapely.box(-100.0, -50.0, 100.0, 50.0),
            ramps=[shapely.box(0.0, -3.0, 20.0, 3.0)],
        )

    def test_a_road_below_ground_with_a_mouth_is_a_car_park_ramp(self):
        plan = self._ramp_plan(self._ramp_survey)
        self.assertEqual(len(plan), 1)
        tunnel = plan.tunnels[0]
        self.assertTrue(tunnel.ramp)
        self.assertEqual(len(tunnel.portals), 1)
        self.assertAlmostEqual(tunnel.portals[0].floor_nap, -0.15, delta=0.3)
        self.assertTrue(tunnel.stats["car_park_ramp"])

    def test_a_road_below_ground_with_no_mouth_is_left_alone(self):
        flat = lambda x, y: np.full(np.shape(np.atleast_1d(x)), 3.0)  # noqa: E731
        self.assertEqual(len(self._ramp_plan(flat)), 0)

    def test_a_ramp_in_a_tunnel_is_that_tunnel(self):
        import shapely

        plan = self._ramp_plan(self._ramp_survey, polygons=[shapely.box(-2.0, -3.0, 30.0, 3.0)])
        self.assertEqual(sum(1 for t in plan.tunnels if t.ramp), 0)


class TestCutWhereTheHeightChanges(unittest.TestCase):
    def test_a_square_with_a_ramp_is_cut_at_the_top_of_the_ramp(self):
        """A plaza at 10 m from x 0 to 30 and a ramp down to the street from
        x 30 to 50, as one BGT footpath (the Jaarbeursplein): cut at its
        middle (x 25), the half with the ramp took a plane under the plaza
        too. Cut where the survey bends, each half is one plane."""
        import shapely

        from src.raised import _halves

        polygon = shapely.box(0.0, 0.0, 50.0, 20.0)
        gx, gy = np.meshgrid(np.arange(0.25, 50.0, 0.5), np.arange(0.25, 20.0, 0.5))
        points = np.column_stack([gx.ravel(), gy.ravel()])
        z = np.where(points[:, 0] < 30.0, 10.0, 10.0 - 0.38 * (points[:, 0] - 30.0))
        halves = _halves(polygon, points, z)
        self.assertEqual(len(halves), 2)
        seam = halves[0].intersection(halves[1]).union(halves[0].boundary.intersection(halves[1].boundary))
        self.assertAlmostEqual(float(np.mean(shapely.get_coordinates(seam)[:, 0])), 30.0, delta=2.0)

    def test_with_no_readings_it_is_cut_at_its_middle(self):
        import shapely

        from src.raised import _halves

        halves = _halves(shapely.box(0.0, 0.0, 50.0, 20.0), np.zeros((0, 2)), np.zeros(0))
        self.assertEqual(sorted(round(h.area) for h in halves), [500, 500])
