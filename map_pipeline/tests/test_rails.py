"""Tests for src/rails.py."""

import unittest

import numpy as np

from tests.helpers import _process_namespace


class TestRailways(unittest.TestCase):
    """Track built sideways out of a centreline, the first linear dataset."""

    @staticmethod
    def _bbox():
        from src.geo import BBox

        return BBox(0.0, 0.0, 100.0, 100.0)

    def test_a_track_running_out_of_the_area_is_trimmed(self):
        """One line out of Utrecht CS stretched the model to 1592 m."""
        from src.rails import clip_line_to_bbox

        line = np.array([[-500.0, 50.0], [600.0, 50.0]])
        pieces = clip_line_to_bbox(line, self._bbox())

        self.assertEqual(len(pieces), 1)
        np.testing.assert_allclose(pieces[0], [[0.0, 50.0], [100.0, 50.0]])

    def test_a_track_that_leaves_and_returns_comes_back_in_pieces(self):
        from src.rails import clip_line_to_bbox

        line = np.array(
            [[10.0, 50.0], [50.0, 150.0], [90.0, 50.0]]
        )
        pieces = clip_line_to_bbox(line, self._bbox())
        self.assertEqual(len(pieces), 2)
        for piece in pieces:
            self.assertTrue((piece[:, 1] <= 100.0 + 1e-9).all())

    def test_a_track_wholly_inside_is_untouched(self):
        from src.rails import clip_line_to_bbox

        line = np.array([[10.0, 10.0], [40.0, 40.0], [80.0, 20.0]])
        pieces = clip_line_to_bbox(line, self._bbox())
        self.assertEqual(len(pieces), 1)
        np.testing.assert_allclose(pieces[0], line)

    def test_a_track_wholly_outside_disappears(self):
        from src.rails import clip_line_to_bbox

        line = np.array([[200.0, 200.0], [300.0, 300.0]])
        self.assertEqual(clip_line_to_bbox(line, self._bbox()), [])

    def test_densify_keeps_the_original_vertices(self):
        """Resampling at a fixed interval would round off the curves."""
        from src.rails import densify

        line = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 8.0]])
        dense = densify(line, max_step=4.0)

        for vertex in line:
            self.assertTrue(
                np.isclose(dense, vertex).all(axis=1).any(),
                f"{vertex} was dropped",
            )
        steps = np.linalg.norm(np.diff(dense, axis=0), axis=1)
        self.assertLessEqual(steps.max(), 4.0 + 1e-9)

    def test_a_curve_drawn_every_few_centimetres_is_spaced_like_a_straight(self):
        """"Places with a lot of polygons that add no detail": the BGT draws a
        curve as a vertex every few centimetres, and the track was cut at
        every one. Simplified first, it is cut every few metres, and stays
        within a few centimetres of the BGT's line."""
        from src.rails import SIMPLIFY_M, densify, simplify

        angle = np.linspace(0.0, np.pi / 4, 400)  # a 300 m radius, 236 m of arc
        arc = np.column_stack([300.0 * np.sin(angle), 300.0 * (1 - np.cos(angle))])
        drawn = densify(simplify(arc), 4.0)
        steps = np.linalg.norm(np.diff(drawn, axis=0), axis=1)
        self.assertLess(len(drawn), 80)
        self.assertGreater(steps.min(), 1.0)
        self.assertLessEqual(steps.max(), 4.0 + 1e-9)
        # Every drawn point on the curve, to the tolerance.
        off = np.abs(np.hypot(drawn[:, 0], drawn[:, 1] - 300.0) - 300.0)
        self.assertLessEqual(off.max(), SIMPLIFY_M + 1e-6)
        np.testing.assert_allclose(drawn[[0, -1]], arc[[0, -1]])

    def test_the_track_strips_are_quads(self):
        """Each step along a ballast bed or a rail was two loose triangles;
        it is one quad, and the strip one piece."""
        from src.rails import _ribbon, offset_normals

        quads = _process_namespace({"_rail_quads"})["_rail_quads"]
        line = np.array([[0.0, 0.0], [4.0, 0.0], [8.0, 1.0], [12.0, 3.0]])
        tris, uv = _ribbon(line, np.zeros(4), offset_normals(line), 0.0, 1.5)
        corners, corner_uv, sizes = quads(tris, uv.reshape(-1, 3, 2))
        self.assertEqual(sizes.tolist(), [4, 4, 4])
        self.assertEqual(len(corner_uv), len(corners))
        # Each quad is the two triangles' four corners, the right way up.
        for k in range(3):
            q = corners[4 * k: 4 * k + 4, :2]
            area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
            self.assertGreater(area, 0.0)
            halves = 0.0
            for t in tris[2 * k: 2 * k + 2]:
                u, v = t[1, :2] - t[0, :2], t[2, :2] - t[0, :2]
                halves += 0.5 * abs(u[0] * v[1] - u[1] * v[0])
            self.assertAlmostEqual(area, halves, places=9)

    def test_densify_leaves_a_short_line_alone(self):
        from src.rails import densify

        line = np.array([[0.0, 0.0], [2.0, 0.0]])
        np.testing.assert_allclose(densify(line, max_step=4.0), line)

    def test_the_ribbon_edge_is_continuous_round_a_bend(self):
        """Per-segment normals would leave a notch on every curve."""
        from src.rails import offset_normals

        # A right-angle bend, the worst case rails ever present.
        line = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
        normals = offset_normals(line)

        # The corner normal bisects the turn and is lengthened to reach it.
        corner = normals[1]
        self.assertAlmostEqual(
            abs(corner[0]), abs(corner[1]), places=6, msg="not bisecting the turn"
        )
        self.assertGreater(np.linalg.norm(corner), 1.0, "no mitre widening")

    def test_the_mitre_is_capped_at_a_hairpin(self):
        from src.rails import MAX_MITER, offset_normals

        line = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 0.001]])
        normals = offset_normals(line)
        self.assertLessEqual(np.linalg.norm(normals[1]), MAX_MITER + 1e-6)

    def test_a_railway_gets_ballast_and_a_tram_does_not(self):
        """A gravel bed down a shopping street is worse than nothing."""
        from src.rails import (
            KIND_TRAIN, KIND_TRAM, RailLine, RailSet, build_track_geometry,
        )

        line = np.array([[0.0, 0.0], [40.0, 0.0]])
        flat = lambda x, y: np.zeros_like(np.asarray(x, dtype=float))  # noqa: E731

        train = RailSet(lines=[RailLine(line, KIND_TRAIN, 0)])
        build_track_geometry(train, street=flat)
        self.assertGreater(len(train.ballast_tris), 0)
        self.assertGreater(len(train.rail_tris), 0)

        tram = RailSet(lines=[RailLine(line, KIND_TRAM, 0)])
        build_track_geometry(tram, street=flat)
        self.assertEqual(len(tram.ballast_tris), 0)
        self.assertGreater(len(tram.rail_tris), 0)

    def test_the_rails_are_a_standard_gauge_apart(self):
        from src.rails import (
            KIND_TRAIN, PROFILES, RailLine, RailSet, build_track_geometry,
        )

        # Running due east, so the rails separate in Y.
        line = np.array([[0.0, 0.0], [40.0, 0.0]])
        flat = lambda x, y: np.zeros_like(np.asarray(x, dtype=float))  # noqa: E731
        rails = RailSet(lines=[RailLine(line, KIND_TRAIN, 0)])
        build_track_geometry(rails, street=flat)

        ys = rails.rail_tris.reshape(-1, 3)[:, 1]
        gauge = PROFILES[KIND_TRAIN].gauge
        # Two rails centred on ±gauge/2, each a few centimetres wide.
        self.assertAlmostEqual(ys.max() + ys.min(), 0.0, places=6)
        self.assertAlmostEqual(
            ys.max(), gauge / 2 + PROFILES[KIND_TRAIN].rail_half_width, places=6
        )

    def test_the_rail_head_sits_above_the_ballast(self):
        from src.rails import KIND_TRAIN, RailLine, RailSet, build_track_geometry

        line = np.array([[0.0, 0.0], [40.0, 0.0]])
        flat = lambda x, y: np.full_like(np.asarray(x, dtype=float), 5.0)  # noqa: E731
        rails = RailSet(lines=[RailLine(line, KIND_TRAIN, 0)])
        build_track_geometry(rails, street=flat)

        self.assertGreater(
            rails.rail_tris[:, :, 2].min(), rails.ballast_tris[:, :, 2].max()
        )

    def test_the_track_follows_a_slope(self):
        from src.rails import KIND_TRAIN, RailLine, RailSet, build_track_geometry

        line = np.array([[0.0, 0.0], [100.0, 0.0]])
        ramp = lambda x, y: 0.05 * np.asarray(x, dtype=float)  # noqa: E731
        rails = RailSet(lines=[RailLine(line, KIND_TRAIN, 0)])
        build_track_geometry(rails, street=ramp, step_m=4.0)

        z = rails.ballast_tris[:, :, 2]
        self.assertGreater(z.max() - z.min(), 4.0)

    def test_the_uv_runs_in_metres_so_sleepers_stay_evenly_spaced(self):
        from src.rails import KIND_TRAIN, RailLine, RailSet, build_track_geometry

        line = np.array([[0.0, 0.0], [40.0, 0.0]])
        flat = lambda x, y: np.zeros_like(np.asarray(x, dtype=float))  # noqa: E731
        rails = RailSet(lines=[RailLine(line, KIND_TRAIN, 0)])
        build_track_geometry(rails, street=flat)

        # V is distance along the track, so it reaches the track's length.
        self.assertAlmostEqual(rails.ballast_uv[:, 1].max(), 40.0, places=6)
        self.assertAlmostEqual(rails.ballast_uv[:, 0].min(), 0.0, places=6)
        self.assertAlmostEqual(rails.ballast_uv[:, 0].max(), 1.0, places=6)

    def test_the_grade_check_holds_the_track_to_its_survey(self):
        """Drawn on the ground as the grid had it, a track climbed out of a
        basin 3 m in 12 m; on its profile it does not, and a ramp the survey
        climbs as well is steep by right."""
        from src.checks import CheckReport
        from src.checks.rails import check_rails
        from src.rails import KIND_TRAIN, RailLine, RailSet, build_track_geometry
        from src.track_profile import plan_profiles

        line = np.array([[0.0, 0.0], [200.0, 0.0]])

        def verdict(street=None, dtm=None):
            rails = RailSet(lines=[RailLine(line, KIND_TRAIN, 0)])
            profiles = plan_profiles(rails.lines, dtm=dtm) if dtm is not None else None
            build_track_geometry(rails, profiles, street=street)
            report = CheckReport()
            check_rails(report, rails, None)
            return {c.name: c for c in report.checks}["rails_climb_no_steeper_than_the_survey"]

        def basin(x, y):
            x = np.asarray(x, dtype=float)
            return np.where((x > 80.0) & (x < 120.0), 1.0, 4.0)

        self.assertFalse(verdict(street=basin).passed)
        self.assertTrue(verdict(dtm=lambda x, y: np.full(np.shape(x), 4.0)).passed)
        ramp = lambda x, y: 0.02 * np.asarray(x, dtype=float)  # noqa: E731
        self.assertTrue(verdict(dtm=ramp).passed)

    @staticmethod
    def _tram(street, line=((0.0, 0.0), (40.0, 0.0))):
        from src.rails import KIND_TRAM, RailLine, RailSet, build_track_geometry

        rails = RailSet(lines=[RailLine(np.array(line), KIND_TRAM, 0)])
        build_track_geometry(rails, street=street)
        return rails

    def test_each_rail_of_a_tram_follows_the_street_under_itself(self):
        """A street that falls to one side and bends up between two of the
        track's points: read midway between the rails every 4 m, one rail went
        under it."""
        from src.checks.rails import tram_rails_in_the_street

        def street(x, y):
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            return 3.0 - 0.05 * y + 0.2 * np.clip(1.0 - np.abs(x - 18.3) / 3.0, 0.0, 1.0)

        rails = self._tram(street)
        read, under, _, (grade, x, _) = tram_rails_in_the_street(rails, street)
        self.assertGreater(read, 50)
        self.assertEqual(under, 0)
        self.assertAlmostEqual(grade, 0.2 / 3.0, delta=0.005)
        self.assertLess(abs(x - 18.3), 3.1)
        top = rails.rail_tris[:, :, 2].max(axis=1)
        side = rails.rail_tris[:, :, 1].mean(axis=1)
        self.assertAlmostEqual(top[side < 0].max() - top[side > 0].max(), 0.05 * 1.435, delta=0.01)

    def test_a_tram_on_a_level_street_takes_no_more_points(self):
        flat = lambda x, y: np.full(np.shape(x), 3.0)  # noqa: E731
        rails = self._tram(flat, ((0.0, 0.0), (40.0, 0.0), (80.0, 10.0)))
        self.assertEqual(len(rails.drawn[0][1]), 3)

    def test_the_check_finds_a_tram_under_the_street_and_one_up_a_wall(self):
        from types import SimpleNamespace

        from src.checks import CheckReport
        from src.checks.rails import check_rails

        def passed(rails, street):
            report = CheckReport()
            ground = SimpleNamespace(surface=street, sample=street)
            check_rails(report, rails, ground)
            return {c.name: c.passed for c in report.checks}["tram_rails_lie_in_the_street"]

        flat = lambda x, y: np.full(np.shape(x), 3.0)  # noqa: E731
        hump = lambda x, y: 3.0 + 0.1 * (np.abs(np.asarray(x) - 18.0) < 1.5)  # noqa: E731
        wall = lambda x, y: 3.0 + np.clip(np.asarray(x) - 18.0, 0.0, 1.4)  # noqa: E731
        self.assertTrue(passed(self._tram(flat), flat))
        self.assertFalse(passed(self._tram(flat), hump))
        self.assertFalse(passed(self._tram(wall), wall))

    def test_only_rail_functions_are_kept(self):
        from src.rails import RAIL_FUNCTIONS

        self.assertIn("trein", RAIL_FUNCTIONS)
        self.assertIn("tram", RAIL_FUNCTIONS)
        self.assertIn("sneltram", RAIL_FUNCTIONS)
        # Harbour crane rails come through as niet-bgt and are not track.
        self.assertNotIn("niet-bgt", RAIL_FUNCTIONS)
