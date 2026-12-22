"""Tests for src/platforms.py."""

import tempfile
import unittest
from pathlib import Path

import numpy as np


class TestPlatforms(unittest.TestCase):
    """Station platforms: built up to the rail, the rail laid on the survey."""

    # The ground climbs 2 mm a metre eastwards. The survey has the old
    # platform in it as a metre-high bump, 60 m long, north of the track, and
    # sees the top of the ballast along the track, 0.12 m over the ground. The
    # ground as drawn has the bump spilling 0.4 m into the track bed, as the
    # layered ground's squares do.
    GRADE = 0.002
    SPILL = 0.4
    # The track's profile is fitted to the survey read every metre along it
    # (`track_profile`): on a straight gradient, the gradient.
    PROFILE_TOL = 0.0015

    def _survey(self, hole=False):
        def survey(x, y):
            x = np.asarray(x, dtype=np.float64)
            y = np.asarray(y, dtype=np.float64)
            z = 10.0 + self.GRADE * x
            z = z + np.where(np.abs(y - 20.0) <= 1.95, 0.12, 0.0)
            bump = (y >= 21.62) & (y <= 29.5) & (x >= 20.0) & (x <= 80.0)
            z = z + np.where(bump, 1.0, 0.0)
            if hole:
                # A bridge over the passenger tunnel: the DTM leaves it out.
                z = np.where((x >= 45.0) & (x <= 52.0) & (np.abs(y - 20.0) <= 3.0), np.nan, z)
            return z

        return survey

    def _build(self, *, survey=True, hole=False, profile=True, osm=None, tram_stop=False,
               viaduct=False, **kwargs):
        from src.plan import Plan

        import shapely

        import src.platforms as platforms
        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.rails import KIND_TRAIN, KIND_TRAM, RailLine, RailSet, build_track_geometry
        from src.track_profile import plan_profiles

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        axis = np.linspace(0.0, 100.0, 101)
        gx, gy = np.meshgrid(axis, axis)
        heights = 10.0 + self.GRADE * gx
        bump = (gy >= 21.6) & (gy <= 29.5) & (gx >= 20.0) & (gx <= 80.0)
        spill = (gy >= 17.0) & (gy < 21.6) & (gx >= 20.0) & (gx <= 80.0)
        heights = heights + np.where(bump, 1.0, 0.0) + np.where(spill, self.SPILL, 0.0)
        heights = heights.astype(np.float32)
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis, ys=axis.copy(), bbox=bbox,
            center_z_nap=10.0, nodata_fraction_raw=0.0, filled_fraction=0.0,
            geotiff_path=None, coverage_id="t", resolution_m=0.5,
            measured=heights.copy(),
        )
        rails = RailSet(lines=[
            RailLine(np.array([[0.0, 20.0], [100.0, 20.0]]), KIND_TRAIN, 0),
            RailLine(np.array([[0.0, 60.0], [100.0, 60.0]]), KIND_TRAM, 0),
        ])
        if viaduct:
            # A train track on a viaduct, the platform beside it level 1 too.
            rails.lines.append(RailLine(np.array([[0.0, 38.0], [100.0, 38.0]]), KIND_TRAIN, 1))

        def perron(xmin, ymin, xmax, ymax, level=0, kind="perron"):
            return {
                "geometry": shapely.geometry.mapping(shapely.box(xmin, ymin, xmax, ymax)),
                "properties": {"type": kind, "relatieve_hoogteligging": level},
            }

        features = [
            perron(20.0, 21.62, 80.0, 29.5),  # beside the train track
            perron(10.0, 80.0, 20.0, 90.0),  # beside nothing
            perron(40.0, 40.0, 60.0, 45.0, level=1),  # up on a viaduct
            perron(40.0, 6.0, 60.0, 9.0, level=-1),  # below the ground
            perron(85.0, 30.0, 95.0, 35.0, kind="steiger"),
        ]
        if tram_stop:
            features.append(perron(30.0, 61.62, 60.0, 64.0))  # beside the tram

        bgt = Plan.of(BBox(0.0, 0.0, 100.0, 100.0), {"kunstwerkdeel_vlak": features})

        plan = platforms.plan_stations(bgt, rails, self._survey(hole) if survey else None, osm=osm)
        # The beds, read off the survey along the centrelines; then the rails
        # stage. Without them the track lies on the ground as drawn.
        profiles = None
        if profile and survey:
            profiles = plan_profiles(rails.lines, dtm=self._survey(hole), platforms=plan.outlines)
        build_track_geometry(rails, profiles, street=terrain.surface, step_m=4.0)
        built = platforms.build_platforms(plan, rails, terrain, **kwargs)
        self.plan, self.rails, self.profiles = plan, rails, profiles
        return built, terrain

    def _rail_top(self, x):
        return 10.0 + self.GRADE * np.asarray(x) + 0.12 + 0.20

    def _drawn_rail_tops(self, xmin, xmax):
        from src.rails import KIND_TRAIN

        heads = self.rails.rail_tris[self.rails.rail_kind == KIND_TRAIN].reshape(-1, 3)
        return heads[(heads[:, 0] >= xmin) & (heads[:, 0] <= xmax)]

    def test_only_the_platform_beside_a_train_track_is_built(self):
        built, _ = self._build()
        self.assertEqual(built.names, ["Perron_01"])
        self.assertEqual(built.counts["outlines"], 4)
        self.assertEqual(built.counts["skipped_not_at_grade"], 1)
        # Beside nothing, and up on a viaduct with no track along it.
        self.assertEqual(built.counts["skipped_no_train_track"], 2)
        self.assertAlmostEqual(built.counts["edge_m"], 60.0, delta=0.6)

    def test_no_tree_is_found_on_a_train_platform_or_between_the_rails(self):
        """The roof over a platform, a departure board, the masts of the
        overhead line: rough tops, which is what the canopy model takes a tree
        for. The tree detector keeps off every train platform, on a viaduct
        too, and off the track beds. Not off a tram stop, whose trees are
        real, nor off what runs below ground."""
        from src.plan import Plan

        import shapely

        import src.platforms as platforms
        from src.geo import BBox
        from src.rails import KIND_TRAIN, KIND_TRAM, RailLine, RailSet

        rails = RailSet(lines=[
            RailLine(np.array([[0.0, 20.0], [100.0, 20.0]]), KIND_TRAIN, 0),
            RailLine(np.array([[0.0, 38.4], [100.0, 38.4]]), KIND_TRAIN, 1),  # on a viaduct
            RailLine(np.array([[0.0, 60.0], [100.0, 60.0]]), KIND_TRAM, 0),
            RailLine(np.array([[0.0, 95.0], [100.0, 95.0]]), KIND_TRAIN, -1),  # in a tunnel
        ])

        def perron(xmin, ymin, xmax, ymax, level=0, kind="perron"):
            return {
                "geometry": shapely.geometry.mapping(shapely.box(xmin, ymin, xmax, ymax)),
                "properties": {"type": kind, "relatieve_hoogteligging": level},
            }

        features = [
            perron(20.0, 21.62, 80.0, 29.5),  # beside the train track
            perron(30.0, 61.62, 60.0, 64.0),  # beside the tram
            perron(10.0, 80.0, 20.0, 90.0),  # beside nothing
            perron(40.0, 40.0, 60.0, 45.0, level=1),  # up on the viaduct, beside its track
            perron(85.0, 30.0, 95.0, 35.0, kind="steiger"),
        ]

        bgt = Plan.of(BBox(0.0, 0.0, 100.0, 100.0), {"kunstwerkdeel_vlak": features})

        zones = platforms.no_trees(bgt, rails)
        off = shapely.union_all(np.array(zones, dtype=object))

        def kept_off(x, y):
            return bool(shapely.contains_xy(off, x, y))

        self.assertTrue(kept_off(50.0, 25.0))   # the train platform
        self.assertTrue(kept_off(50.0, 43.0))   # the one on the viaduct
        self.assertTrue(kept_off(50.0, 20.0))   # between the rails
        self.assertTrue(kept_off(5.0, 21.5))    # the bed, where no platform is
        self.assertTrue(kept_off(5.0, 38.4))    # and the bed on the viaduct
        self.assertFalse(kept_off(5.0, 23.0))   # the bank beside the bed
        self.assertFalse(kept_off(45.0, 62.5))  # the tram stop
        self.assertFalse(kept_off(5.0, 60.0))   # the tram's track, in a street
        self.assertFalse(kept_off(15.0, 85.0))  # a platform with no track
        self.assertFalse(kept_off(50.0, 95.0))  # over the tunnel
        # Without a train track, nothing: a tram town keeps its trees.
        self.assertEqual(platforms.no_trees(bgt, RailSet(lines=rails.lines[2:3])), [])

    def test_the_track_beside_a_platform_lies_on_the_survey(self):
        self._build()
        # The bed's top on what the survey sees along the track, not on the
        # ground as drawn, which the old platform's bump spilled into.
        heads = self._drawn_rail_tops(20.0, 80.0)
        np.testing.assert_allclose(heads[:, 2], self._rail_top(heads[:, 0]), atol=self.PROFILE_TOL)
        self.assertEqual(self.rails.counts["tracks_on_a_profile"], 1)
        self.assertEqual(self.rails.counts["tracks_in_the_street"], 1)  # the tram

    def test_without_the_profile_the_track_lies_on_the_ground_as_drawn(self):
        self._build(profile=False)
        heads = self._drawn_rail_tops(30.0, 70.0)
        np.testing.assert_allclose(heads[:, 2], self._rail_top(heads[:, 0]) + self.SPILL, atol=1e-5)

    def test_a_gap_in_the_survey_is_bridged(self):
        self._build(hole=True)
        self.assertTrue(np.isnan(self.profiles.read_on(0, [[48.0, 20.0]])).all())
        heads = self._drawn_rail_tops(40.0, 57.0)
        # The curve from either side of the gap: the gradient.
        np.testing.assert_allclose(heads[:, 2], self._rail_top(heads[:, 0]), atol=0.01)

    def test_the_top_stands_076_over_the_rail_all_along_the_gradient(self):
        from src.platforms import EDGE_STONES, PAVING, TACTILE

        built, _ = self._build()
        np.testing.assert_allclose(built.edge_top - built.edge_rail_top, 0.76, atol=1e-6)
        np.testing.assert_allclose(
            built.edge_rail_top, self._rail_top(built.edge_xy[:, 0]), atol=self.PROFILE_TOL
        )
        top = built.tris[np.isin(built.tri_kind, (PAVING, EDGE_STONES, TACTILE))].reshape(-1, 3)
        np.testing.assert_allclose(top[:, 2], self._rail_top(top[:, 0]) + 0.76, atol=self.PROFILE_TOL)
        # 60 m of platform on a 2 mm gradient: 12 cm from end to end, not flat.
        self.assertAlmostEqual(top[:, 2].max() - top[:, 2].min(), 0.12, delta=2 * self.PROFILE_TOL)

    def test_the_platform_stands_on_the_rails_as_drawn(self):
        built, _ = self._build(profile=False)
        # Whatever the track was laid on, the step into the train holds.
        np.testing.assert_allclose(built.edge_top - built.edge_rail_top, 0.76, atol=1e-6)
        np.testing.assert_allclose(
            built.edge_rail_top, self._rail_top(built.edge_xy[:, 0]) + self.SPILL, atol=1e-5
        )

    def test_the_height_is_a_setting(self):
        built, _ = self._build(above_rail_m=0.84)
        np.testing.assert_allclose(built.edge_top - built.edge_rail_top, 0.84, atol=1e-6)

    def test_edge_stones_and_tactile_strip_run_along_the_track_side(self):
        from src.platforms import EDGE_STONES, PAVING, TACTILE

        built, _ = self._build()

        def plan_area(kind):
            t = built.tris[built.tri_kind == kind]
            e1, e2 = t[:, 1, :2] - t[:, 0, :2], t[:, 2, :2] - t[:, 0, :2]
            return float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2.0), t

        stones_area, stones = plan_area(EDGE_STONES)
        tactile_area, tactile = plan_area(TACTILE)
        paving_area, _ = plan_area(PAVING)
        self.assertAlmostEqual(stones_area, 60.0 * 0.30, delta=0.05)
        self.assertAlmostEqual(tactile_area, 60.0 * 0.30, delta=0.05)
        self.assertAlmostEqual(stones_area + tactile_area + paving_area, 60.0 * 7.88, delta=0.1)
        # On the track side, not round the ends or along the back.
        self.assertLessEqual(stones[:, :, 1].max(), 21.62 + 0.30 + 1e-6)
        self.assertGreaterEqual(tactile[:, :, 1].min(), 21.62 + 0.60 - 1e-6)
        self.assertLessEqual(tactile[:, :, 1].max(), 21.62 + 0.90 + 1e-6)

    def test_every_face_looks_out_of_the_body(self):
        from src.platforms import SIDES

        built, _ = self._build()
        t = built.tris
        normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        centre = t.mean(axis=1)
        top = built.tri_kind != SIDES
        self.assertTrue((normal[top, 2] > 0.99).all(), "the top faces up")
        walls = (built.tri_kind == SIDES) & (np.abs(normal[:, 2]) < 0.5)
        # Out of the 60 x 7.88 m box, whichever side the wall is on.
        middle = np.array([50.0, (21.62 + 29.5) / 2.0])
        outward = ((centre[walls, :2] - middle) * normal[walls, :2]).sum(axis=1)
        self.assertTrue((outward > 0).all(), "a wall faces into the platform")
        bottom = (built.tri_kind == SIDES) & (normal[:, 2] < -0.99)
        self.assertGreater(int(bottom.sum()), 0)

    def test_the_sides_reach_under_the_track_bed(self):
        from src.platforms import SIDES

        built, _ = self._build()
        corners = built.tris[built.tri_kind == SIDES].reshape(-1, 3)
        low = corners[corners[:, 2] < self._rail_top(corners[:, 0])]
        bed = self._rail_top(low[:, 0]) - 0.32
        self.assertTrue((low[:, 2] <= bed - 0.3 + self.PROFILE_TOL).all())

    def test_the_ground_gives_way_on_the_track_side_and_nowhere_else(self):
        built, terrain = self._build()
        x = np.array([50.0])
        ground = 10.0 + self.GRADE * 50.0
        bed_top = ground + 0.12
        # The survey's bump sloped into the ballast; it is under the bed now,
        # between the edge and the track and on the far side of the track.
        for y in (21.5, 20.0, 18.0):
            self.assertLessEqual(float(terrain.surface(x, np.array([y]))[0]), bed_top - 0.03 + 1e-6)
        # Under the platform the bump is under the top already, and stays.
        self.assertAlmostEqual(float(terrain.surface(x, np.array([26.0]))[0]), ground + 1.0, places=5)
        # Behind it the ground is not touched.
        self.assertAlmostEqual(float(terrain.surface(x, np.array([35.0]))[0]), ground, places=5)
        self.assertGreater(built.counts["ground_vertices_lowered"], 0)
        shown = terrain.surface(built.probe_xy[:, 0], built.probe_xy[:, 1])
        self.assertTrue((shown <= built.probe_limit + 1e-6).all())

    def test_the_ground_under_the_ballast_stops_at_a_tunnel_ceiling(self):
        """Under Utrecht Centraal the ground under the ballast came down
        through the ceiling of the passage beneath. Over a tunnel it stops
        `OVER_CEILING_M` over the ceiling; where the track is lower still, it
        shows through the bed, and the check says so rather than failing."""
        import shapely

        from src.tunnels import OVER_CEILING_M, Tunnel, TunnelPlan
        from src.checks import CheckReport, check_platforms

        bed_top = 10.0 + self.GRADE * 50.0 + 0.12
        clearance = 2.8
        tunnel = Tunnel(
            polygon=shapely.box(45.0, 12.0, 55.0, 26.0), kinds={"path"}, clearance_m=clearance,
            x0=40.0, y0=8.0, cell=1.0, floor=np.full((24, 20), bed_top - 0.05 - clearance),
        )
        plan = TunnelPlan([tunnel])
        guard = bed_top - 0.05 + OVER_CEILING_M
        _, before = self._build(lower_ground=False)
        built, terrain = self._build(tunnels=plan)
        self.assertGreater(built.counts["ground_vertices_held_over_a_tunnel"], 0)
        self.assertTrue(built.probe_held.any())
        # Every grid node over the tunnel: no lower than the guard, unless it
        # was lower already. (Between them, on the tunnel's edge, a triangle
        # also leans on nodes outside it, which are free to go.)
        gx, gy = np.meshgrid(terrain.xs, terrain.ys)
        over = shapely.contains_xy(tunnel.polygon, gx, gy)
        floor_of = np.minimum(before.heights[over], guard)
        self.assertTrue((terrain.heights[over] >= floor_of - 1e-4).all())
        self.assertTrue((terrain.heights[over] < before.heights[over] - 1e-3).any())  # some did give
        # Away from the tunnel the ground still gives way under the bed.
        self.assertLessEqual(float(terrain.surface(np.array([30.0]), np.array([20.0]))[0]),
                             10.0 + self.GRADE * 30.0 + 0.12 - 0.03 + 1e-6)
        report = CheckReport()
        check_platforms(report, built, terrain)
        verdict = {c.name: c for c in report.checks}["ground_under_platforms"]
        self.assertTrue(verdict.passed, verdict.detail)
        self.assertIn("over a tunnel", verdict.detail)

    def test_the_ground_can_be_left_alone(self):
        built, terrain = self._build(lower_ground=False)
        self.assertNotIn("ground_vertices_lowered", built.counts)
        self.assertGreater(float(terrain.surface(np.array([50.0]), np.array([21.5]))[0]), 10.4)

    def test_the_checks_hold_the_top_to_the_rail_and_the_rail_to_the_survey(self):
        from src.checks import CheckReport, check_platforms

        built, terrain = self._build()
        report = CheckReport()
        check_platforms(report, built, terrain)
        verdicts = {c.name: c for c in report.checks}
        for name in (
            "platforms_built", "platforms_above_rail", "station_track_on_survey",
            "ground_under_platforms",
        ):
            self.assertTrue(verdicts[name].passed, verdicts[name].detail)

        built.edge_top = built.edge_top + 0.10
        report = CheckReport()
        check_platforms(report, built, terrain)
        self.assertFalse({c.name: c for c in report.checks}["platforms_above_rail"].passed)

        # Laid on the ground as drawn, the track floats over the survey.
        built, terrain = self._build(profile=False)
        report = CheckReport()
        check_platforms(report, built, terrain)
        self.assertFalse({c.name: c for c in report.checks}["station_track_on_survey"].passed)

    def test_without_a_survey_the_platforms_still_stand(self):
        built, _ = self._build(survey=False)
        self.assertEqual(built.names, ["Perron_01"])
        self.assertEqual(len(built.track_rail_top), 0)
        np.testing.assert_allclose(built.edge_top - built.edge_rail_top, 0.76, atol=1e-6)

    def test_saved_for_blender(self):
        from src.platforms import KIND_NAMES

        built, _ = self._build()
        with tempfile.TemporaryDirectory() as tmp:
            path = built.save(Path(tmp) / "platforms.npz")
            with np.load(path) as data:
                self.assertEqual([str(n) for n in data["platform_names"]], ["Perron_01"])
                self.assertEqual(
                    [str(n) for n in data["kind_names"]], [KIND_NAMES[k] for k in sorted(KIND_NAMES)]
                )
                self.assertEqual(len(data["tris"]), len(data["tri_kind"]))
                self.assertEqual(len(data["tris"]), len(data["tri_platform"]))

    def test_no_track_no_platforms_and_nothing_read(self):
        import src.platforms as platforms
        from src.geo import BBox
        from src.plan import Plan
        from src.rails import RailSet

        bgt = Plan.of(BBox(0.0, 0.0, 10.0, 10.0), {})
        plan = platforms.plan_stations(bgt, RailSet())
        self.assertEqual(len(plan), 0)
        self.assertNotIn("kunstwerkdeel_vlak", bgt.fetched)
        built = platforms.build_platforms(plan, RailSet(), terrain=None)
        self.assertEqual(len(built), 0)

    @staticmethod
    def _osm(*features):
        from src.osm import OsmFeature, OsmSet

        return OsmSet(features=[
            OsmFeature(f"n{k}", kind, tags, np.asarray(xy, dtype=np.float64), closed)
            for k, (kind, tags, xy, closed) in enumerate(features)
        ])

    def _station_osm(self):
        ring = [[22.0, 22.0], [78.0, 22.0], [78.0, 29.0], [22.0, 29.0], [22.0, 22.0]]
        return self._osm(
            ("rail_platform", {"railway": "platform", "ref": "1a"}, ring, True),
            # Over the tram's platform, which is not built: no number for it.
            ("rail_platform", {"railway": "platform", "ref": "9"},
             [[31, 62], [59, 62], [59, 63], [31, 63], [31, 62]], True),
            ("rail_stop", {"railway": "stop", "ref": "1a"}, [[40.0, 20.0]], False),
            ("rail_station", {"railway": "station", "name": "Teststad", "railway:ref": "Tst"},
             [[50.0, 40.0]], False),
        )

    def test_the_platforms_take_their_numbers_from_openstreetmap(self):
        built, _ = self._build(osm=self._station_osm())
        self.assertEqual(built.names, ["Perron_1a"])
        self.assertEqual(built.refs, [["1a"]])
        self.assertEqual(self.plan.station, {"name": "Teststad", "code": "Tst"})
        with tempfile.TemporaryDirectory() as tmp:
            path = built.save(Path(tmp) / "platforms.npz")
            with np.load(path) as data:
                self.assertEqual([str(r) for r in data["platform_refs"]], ["1a"])

    def test_an_island_takes_both_numbers_in_order(self):
        from src.platforms import _number_outlines

        import shapely

        outline = shapely.box(0.0, 0.0, 100.0, 8.0)
        osm = self._osm(
            ("rail_platform", {"railway": "platform", "ref": "10;2"},
             [[1, 1], [99, 1], [99, 7], [1, 7], [1, 1]], True),
            # A line along it counts as much as an area over it.
            ("rail_platform", {"railway": "platform", "ref": "1b"}, [[5, 4], [90, 4]], False),
            # A neighbour's corner does not.
            ("rail_platform", {"railway": "platform", "ref": "7"},
             [[98, 7], [140, 7], [140, 20], [98, 20], [98, 7]], True),
        )
        self.assertEqual(_number_outlines([outline], osm), [["1b", "2", "10"]])

    def test_a_platform_nobody_numbered_is_numbered_in_turn(self):
        built, _ = self._build()
        self.assertEqual(built.names, ["Perron_01"])
        self.assertEqual(built.refs, [[]])

    def test_the_train_stops_where_openstreetmap_says_on_the_track_as_drawn(self):
        from src.platforms import station_layout

        built, _ = self._build(osm=self._station_osm())
        layout = station_layout(built, self.plan, self.rails)
        self.assertEqual(len(layout["stops"]), 1)
        stop = layout["stops"][0]
        self.assertEqual((stop["ref"], stop["platform"], stop["source"]), ("1a", "Perron_1a", "openstreetmap"))
        self.assertAlmostEqual(stop["along_m"], 40.0, delta=0.01)
        np.testing.assert_allclose(stop["rd"], [40.0, 20.0], atol=1e-6)
        # On the rail top as drawn, east along the track, the platform on the left.
        self.assertAlmostEqual(stop["rail_top_nap"], float(self._rail_top(40.0)), delta=self.PROFILE_TOL)
        self.assertEqual(stop["heading_deg"], 90.0)
        self.assertEqual(stop["platform_side"], "left")
        track = layout["tracks"][stop["track"]]
        self.assertEqual(track["refs"], ["1a"])
        self.assertAlmostEqual(track["length_m"], 100.0, places=3)
        # Every 2 m, the rail top as drawn, which a train's wheels run on.
        self.assertEqual(len(track["rd"]), 51)
        heads = self._drawn_rail_tops(0.0, 100.0)
        for (x, _), z in zip(track["rd"], track["rail_top_nap"]):
            near = np.abs(heads[:, 0] - x) <= 2.01
            self.assertLessEqual(heads[near, 2].min() - 1e-6, z)
            self.assertLessEqual(z, heads[near, 2].max() + 1e-6)

    def test_without_a_mapped_stop_the_train_stops_mid_platform(self):
        from src.platforms import station_layout

        built, _ = self._build()
        layout = station_layout(built, self.plan, self.rails)
        self.assertEqual(len(layout["stops"]), 1)
        stop = layout["stops"][0]
        self.assertEqual((stop["platform"], stop["source"]), ("Perron_01", "platform_middle"))
        self.assertAlmostEqual(stop["along_m"], 50.0, delta=0.5)

    def test_the_path_runs_on_through_the_straightest_switch(self):
        from src.platforms import _chain

        straight = np.array([[0.0, 0.0], [50.0, 0.0]])
        drawn = [
            (0, straight, np.zeros(2)),
            # Drawn the other way round: turned to run on.
            (1, np.array([[100.0, 0.0], [50.0, 0.0]]), np.ones(2)),
            # A branch 31 degrees off: not taken.
            (2, np.array([[50.0, 0.0], [100.0, 30.0]]), np.full(2, 5.0)),
            # Behind the start.
            (3, np.array([[-40.0, 3.0], [0.0, 0.0]]), np.full(2, -1.0)),
        ]
        xy, z = _chain(drawn, 0)
        np.testing.assert_allclose(xy, [[-40.0, 3.0], [0.0, 0.0], [50.0, 0.0], [100.0, 0.0]])
        np.testing.assert_allclose(z, [-1.0, 0.0, 0.0, 1.0])

    def test_the_station_list_is_written_in_the_model_frame(self):
        import json

        from src.geo import BBox, GeoContext
        from src.platforms import station_layout, write_station_list

        built, _ = self._build(osm=self._station_osm())
        geo = GeoContext.from_bbox(BBox(0.0, 0.0, 100.0, 100.0))
        with tempfile.TemporaryDirectory() as tmp:
            path = write_station_list(station_layout(built, self.plan, self.rails), geo, Path(tmp))
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["station"]["name"], "Teststad")
        self.assertEqual(data["platforms"][0]["name"], "Perron_1a")
        self.assertEqual(data["stops"][0]["local"], {"x": -10.0, "z": -30.0})
        self.assertEqual(data["tracks"][0]["local"][0], [-50.0, -30.0])
        self.assertEqual(len(data["tracks"][0]["local"]), len(data["tracks"][0]["rail_top_nap"]))

    def test_openstreetmap_railway_tags_are_read(self):
        from src.osm import classify

        self.assertEqual(classify({"railway": "platform", "ref": "1a"}, True), "rail_platform")
        self.assertEqual(classify({"railway": "stop", "ref": "1a"}, False), "rail_stop")
        self.assertEqual(classify({"public_transport": "stop_position", "train": "yes"}, False), "rail_stop")
        # A bus stop's stop position is not a train's.
        self.assertIsNone(classify({"public_transport": "stop_position", "bus": "yes"}, False))
        self.assertEqual(classify({"railway": "station", "name": "X"}, False), "rail_station")

    def test_what_stands_on_a_platform_is_set_on_its_top(self):
        from src.furniture import FurnitureSet
        from src.checks import CheckReport, check_platforms

        built, terrain = self._build()
        xy = np.array([[50.0, 26.0], [30.0, 25.0], [50.0, 40.0]])
        # Placed on the survey before the platform was built: one under its
        # top, one level with it, one on the forecourt behind it.
        ground = np.array([10.5, float(self._rail_top(30.0)) + 0.76, 10.1])
        lifted, moved = built.lift(xy, ground)
        self.assertEqual(moved, 1)
        np.testing.assert_allclose(lifted[:2], self._rail_top(xy[:2, 0]) + 0.76, atol=self.PROFILE_TOL)
        self.assertEqual(lifted[2], 10.1)
        np.testing.assert_allclose(built.top_at([50.0, 50.0], [26.0, 40.0])[:1], lifted[:1])
        self.assertTrue(np.isnan(built.top_at([50.0], [40.0])[0]))

        def verdict(z):
            report = CheckReport()
            things = FurnitureSet(xy=xy, ground_z_nap=z, kind=np.zeros(len(xy), dtype=np.int32))
            check_platforms(report, built, terrain, furniture=things)
            return {c.name: c for c in report.checks}["furniture_on_platforms"].passed

        self.assertTrue(verdict(lifted))
        self.assertFalse(verdict(ground))

    def test_a_tram_stop_stands_lower_over_its_rail(self):
        """A platform along a tram and no train is a tram stop: built, named
        apart, 30 cm over the rail beside it, and no stop for a train."""
        from src.platforms import TRAM_ABOVE_RAIL_M, station_layout

        built, _ = self._build(tram_stop=True)
        self.assertEqual(sorted(built.names), ["Perron_01", "Tramhalte_01"])
        # The tram's edge runs along y 61.62, the train's along y 21.62.
        tram = built.edge_xy[:, 1] > 50.0
        self.assertTrue(tram.any())
        np.testing.assert_allclose(built.edge_above[tram], TRAM_ABOVE_RAIL_M)
        np.testing.assert_allclose(built.edge_above[~tram], 0.76)
        np.testing.assert_allclose(built.edge_top - built.edge_rail_top, built.edge_above, atol=1e-6)
        layout = station_layout(built, self.plan, self.rails)
        self.assertEqual([p["name"] for p in layout["platforms"]], ["Perron_01"])

    def test_a_platform_on_a_viaduct_stands_on_its_deck(self):
        """Over an underpass the platform is the viaduct's: built to the
        track up there, its body down to that track's bed and no further,
        and the ground under it, the street below, left where it is."""
        built, terrain = self._build(viaduct=True)
        self.assertIn("Perron_02", built.names)
        self.assertEqual(built.counts["built_on_a_viaduct"], 1)
        up = built.tri_platform == built.names.index("Perron_02")
        z = built.tris[up][:, :, 2]
        rail_top = self._rail_top(50.0)
        self.assertAlmostEqual(float(z.max()), rail_top + 0.76, delta=0.1)
        # The bottom is under the bed, a metre and more over the street.
        self.assertGreater(float(z.min()), rail_top - 0.32 - 0.3 - 0.05)
        under = np.array([[50.0, 42.0]])
        np.testing.assert_allclose(
            terrain.surface(under[:, 0], under[:, 1]), 10.0 + self.GRADE * 50.0, atol=1e-6)
