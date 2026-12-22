"""Tests for src/tunnels.py."""

import unittest

import numpy as np

from tests.helpers import _rect_ring


def _x(values):
    return np.asarray(values, dtype=float)


class TestTunnels(unittest.TestCase):
    """A tunnel's mouths are measured; between them its floor is drawn.

    The ground here: a street level of +4 m, a tunnel 100 m long and 10 m
    wide along x, and a cutting in front of each end, its floor at -3 m in
    the west and -2 m in the east, which the survey sees. Over the tunnel the
    survey sees nothing: the roof is a structure.
    """

    WEST, EAST = -3.0, -2.0

    @classmethod
    def _survey(cls, x, y):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        out = np.full(x.shape, 4.0)
        lane = np.abs(y) < 5.0
        west = lane & (x < 0.0)
        east = lane & (x > 100.0)
        # The ramps climb at 4% away from each mouth.
        out[west] = cls.WEST + 0.04 * np.minimum(-x[west], 150.0)
        out[east] = cls.EAST + 0.04 * np.minimum(x[east] - 100.0, 150.0)
        out[lane & (x >= 0.0) & (x <= 100.0)] = np.nan
        return out

    @classmethod
    def _survey_filled(cls, x, y):
        """The survey as the terrain grid has it: the roof filled in."""
        out = cls._survey(x, y)
        return np.where(np.isfinite(out), out, 4.0)

    @staticmethod
    def _ground(x, y):
        return np.full(np.shape(np.atleast_1d(x)), 4.0)

    @staticmethod
    def _tunnel(x0=0.0, x1=100.0, y0=-5.0, y1=5.0):
        import shapely

        return shapely.box(x0, y0, x1, y1)

    def _plan(self, polygons=None, area=(-200.0, -100.0, 300.0, 100.0), **kwargs):
        import shapely

        from src.tunnels import plan_tunnels

        return plan_tunnels(
            polygons if polygons is not None else [self._tunnel()],
            ground=self._ground, survey=self._survey, area=shapely.box(*area), **kwargs,
        )

    def test_the_mouths_are_read_where_the_ground_drops_away(self):
        plan = self._plan()
        self.assertEqual(len(plan), 1)
        floors = sorted(p.floor_nap for p in plan.tunnels[0].portals)
        self.assertEqual(len(floors), 2)
        self.assertAlmostEqual(floors[0], self.WEST, delta=0.15)
        self.assertAlmostEqual(floors[1], self.EAST, delta=0.15)
        # Each mouth is the whole end, not a piece of it.
        for portal in plan.tunnels[0].portals:
            self.assertGreater(portal.length, 8.0)

    def test_the_floor_starts_at_the_measured_mouths(self):
        """The first version started the road at ground level, eight metres
        above the measured ramp running into it."""
        tunnel = self._plan().tunnels[0]
        self.assertAlmostEqual(float(tunnel.floor_at(0.5, 0.0)[0]), self.WEST, delta=0.2)
        self.assertAlmostEqual(float(tunnel.floor_at(99.5, 0.0)[0]), self.EAST, delta=0.2)

    def test_the_floor_never_climbs_before_its_deepest_point(self):
        tunnel = self._plan().tunnels[0]
        x = np.linspace(0.5, 99.5, 100)
        z = tunnel.floor_at(x, np.zeros_like(x))
        deepest = int(np.argmin(z))
        self.assertTrue((np.diff(z[: deepest + 1]) <= 0.02).all())
        self.assertTrue((np.diff(z[deepest:]) >= -0.02).all())

    def test_a_street_beside_a_tunnel_is_not_a_mouth(self):
        """The ground on a tunnel stands higher than the street beside it, but
        only a mouth has room under the roof for a tunnel."""
        survey = self._survey

        def beside(x, y):
            out = survey(x, y)
            y = np.atleast_1d(np.asarray(y, dtype=float))
            x = np.atleast_1d(np.asarray(x, dtype=float))
            street = (y < -5.0) & (y > -20.0) & (x > 30.0) & (x < 70.0)
            return np.where(street, 2.0, out)

        import shapely

        from src.tunnels import plan_tunnels

        plan = plan_tunnels([self._tunnel()], ground=self._ground, survey=beside,
                            area=shapely.box(-200, -100, 300, 100))
        self.assertEqual(len(plan.tunnels[0].portals), 2)

    def test_a_street_round_the_corner_does_not_join_a_mouth(self):
        """Joined round its corner to the street beside the tunnel, the
        Maastunnel's south mouth was 57 m long, and pressed the roof down to
        the cutting floor along the side."""
        survey = self._survey

        def beside(x, y):
            out = survey(x, y)
            x = np.atleast_1d(np.asarray(x, dtype=float))
            y = np.atleast_1d(np.asarray(y, dtype=float))
            street = (y < -5.0) & (y > -20.0) & (x > -10.0) & (x < 40.0)
            return np.where(street, 1.0, out)

        import shapely

        from src.tunnels import plan_tunnels

        plan = plan_tunnels([self._tunnel()], ground=self._ground, survey=beside,
                            area=shapely.box(-200, -100, 300, 100))
        west = [p for p in plan.tunnels[0].portals if p.points[:, 0].mean() < 50.0]
        self.assertEqual(len(west), 1)
        self.assertAlmostEqual(west[0].floor_nap, self.WEST, delta=0.15)
        self.assertLess(float(west[0].points[:, 0].max()), 1.0)

    def test_each_tunnel_has_its_own_profile(self):
        """One axis through every tunnel in the area put the Maastunnel's
        north mouth 18 m down, because an underpass further north was the end
        of "the tunnel"."""
        far = self._tunnel(0.0, 100.0, 60.0, 70.0)
        plan = self._plan([self._tunnel(), far])
        self.assertEqual(len(plan), 2)
        mine = [t for t in plan.tunnels if t.polygon.bounds[1] < 0][0]
        self.assertAlmostEqual(float(mine.floor_at(0.5, 0.0)[0]), self.WEST, delta=0.2)

    def test_the_edge_of_the_area_is_not_a_mouth(self):
        """Cut by the area, a tunnel carries on underground: its floor at the
        cut is no higher than a roof and a clearance under the ground."""
        tunnel = self._plan(area=(-200.0, -100.0, 60.0, 100.0)).tunnels[0]
        self.assertEqual(len(tunnel.portals), 1)
        self.assertLessEqual(float(tunnel.floor_at(59.0, 0.0)[0]), 4.0 - tunnel.cover_m + 0.1)

    def _river_plan(self, length):
        """A tunnel `length` long under a 40 m river in its middle."""
        import shapely

        from src.surfaces import WaterBody
        from src.tunnels import plan_tunnels

        middle = length / 2.0

        def survey(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            y = np.atleast_1d(np.asarray(y, dtype=float))
            out = np.full(x.shape, 4.0)
            lane = np.abs(y) < 5.0
            out[lane & (x < 0.0)] = self.WEST
            out[lane & (x > length)] = self.EAST
            out[(x >= 0.0) & (x <= length) & lane] = np.nan
            out[np.abs(x - middle) < 20.0] = np.nan
            return out

        river = WaterBody(
            [np.array([[middle - 20, -50], [middle + 20, -50], [middle + 20, 50],
                       [middle - 20, 50], [middle - 20, -50]], float)],
            level_nap=0.5, area_m2=4000.0, measured=True,
        )
        plan = plan_tunnels(
            [self._tunnel(0.0, length)], ground=self._ground, survey=survey,
            area=shapely.box(-200, -100, length + 200, 100), water=[river],
        )
        return plan.tunnels[0], middle

    def test_under_water_the_floor_goes_under_the_bed(self):
        from src.tunnels import BANK_DEPTH_M, BANK_SLOPE

        tunnel, middle = self._river_plan(600.0)
        bed = 0.5 - (BANK_DEPTH_M + BANK_SLOPE * 19.5)
        self.assertLessEqual(float(tunnel.floor_at(middle, 0.0)[0]), bed - tunnel.cover_m + 0.1)
        # And no steeper than a road tunnel is built.
        x = np.linspace(0.5, 599.5, 600)
        z = tunnel.floor_at(x, np.zeros_like(x))
        self.assertLess(float(np.abs(np.diff(z) / np.diff(x)).max()), 0.05)

    def test_a_measured_mouth_beats_a_guessed_river_bed(self):
        """Too short to reach the bed at a tunnel's grade: the mouths hold,
        and the floor goes as deep as the grade lets it."""
        tunnel, middle = self._river_plan(100.0)
        self.assertAlmostEqual(float(tunnel.floor_at(0.5, 0.0)[0]), self.WEST, delta=0.2)
        self.assertAlmostEqual(float(tunnel.floor_at(99.5, 0.0)[0]), self.EAST, delta=0.2)
        x = np.linspace(0.5, 99.5, 100)
        z = tunnel.floor_at(x, np.zeros_like(x))
        self.assertLess(float(np.abs(np.diff(z) / np.diff(x)).max()), 0.06)
        self.assertLess(float(z.min()), self.WEST - 1.0)

    def test_the_tube_looks_inward(self):
        import shapely

        from src.tunnels import tunnel_geometry

        tunnel = self._plan().tunnels[0]
        built = tunnel_geometry(tunnel, area=shapely.box(-200, -100, 300, 100), top=self._ground)
        n = np.cross(built.floor[:, 1] - built.floor[:, 0], built.floor[:, 2] - built.floor[:, 0])
        self.assertTrue((n[:, 2] > 0).all())
        tube = built.tube
        n = np.cross(tube[:, 1] - tube[:, 0], tube[:, 2] - tube[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None]
        centre = tube.mean(axis=1)
        # Clear of the mouths, whose caps stand beside the tunnel.
        inside = (centre[:, 0] > 10.0) & (centre[:, 0] < 90.0)
        # The ceiling over the middle looks down, a clearance over the floor.
        ceiling = inside & (n[:, 2] < -0.9)
        self.assertTrue(ceiling.any())
        floor = tunnel.floor_at(centre[ceiling, 0], centre[ceiling, 1])
        np.testing.assert_allclose(centre[ceiling, 2] - floor, tunnel.clearance_m, atol=0.05)
        # The side walls look into the tunnel.
        side = inside & (np.abs(n[:, 2]) < 0.1) & (np.abs(centre[:, 1]) > 4.9)
        self.assertTrue(side.any())
        self.assertTrue((n[side, 1] * centre[side, 1] < 0).all())
        # Nothing closes the mouths below the ceiling.
        mouth = (np.abs(n[:, 0]) > 0.9) & (np.abs(tube[:, :, 0] - 0.0).max(axis=1) < 0.01)
        across = mouth & (np.abs(centre[:, 1]) < 4.5)
        self.assertTrue((tube[across][:, :, 2].min(axis=1) >= self.WEST + tunnel.clearance_m - 0.05).all())
    def _wide_mouth_ground(self, holes_from=None):
        """The layered ground round the west mouth of a tunnel 16 m wide over
        a 10 m cutting, and its mouth line drawn across the tunnel's whole
        end: at Oldenzaal station the line ran on past the cutting."""
        import shapely

        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.layered import ROAD, GroundArea, build_layered_ground
        from src.tunnels import Mouth, _strip

        axis = np.arange(-40.0, 40.0 + 1e-9, 0.5)
        gx, gy = np.meshgrid(axis, axis)
        heights = self._survey(gx.ravel(), gy.ravel()).reshape(gx.shape)
        heights = np.where(np.isfinite(heights), heights, 4.0).astype(np.float32)
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis, ys=axis, bbox=BBox(-40.0, -40.0, 40.0, 40.0),
            center_z_nap=4.0, nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="t", resolution_m=0.5, measured=heights.copy(),
        )
        tunnel = self._tunnel(0.0, 100.0, -8.0, 8.0)
        line = shapely.LineString([(0.0, -8.0), (0.0, 8.0)])
        points = _strip(np.asarray(line.coords), 1.0)
        mouth = Mouth(line, np.array([-1.0, 0.0]), np.full(len(points), self.WEST), points,
                      4.7, 0.04, tunnel)
        road = GroundArea([_rect_ring(-40.0, -5.0, 0.0, 5.0)], ROAD, "Asfalt")
        holes = holes_from([mouth]) if holes_from is not None else ()
        ground = build_layered_ground(terrain, [road], prefix="T", holes=holes)
        return ground, mouth, holes

    def test_the_layered_ground_is_cut_behind_a_mouth_not_bent_in_front(self):
        """Holding everything in front of a mouth's line down to the cutting
        floor took the street beside the cutting with it: four metres down
        beside the underpass at Oldenzaal station. Cut away behind the line
        instead, the street stays where the survey has it, and only the road
        in the cutting is set on the tunnel's floor."""
        import shapely

        from src.tunnels import ON_LINE_M, mouth_holes, seat_mouths

        ground, mouth, holes = self._wide_mouth_ground(mouth_holes)
        self.assertEqual(len(holes), 1)
        mesh = ground.mesh
        seated = seat_mouths(mesh, [mouth], ground_at=self._survey_filled)
        xy, z = mesh.vertices[:, :2], mesh.vertices[:, 2]

        # No ground left in the hole.
        starts = np.concatenate([[0], np.cumsum(mesh.face_sizes)[:-1]])
        middles = np.array([
            xy[mesh.face_loops[s:s + n]].mean(axis=0) for s, n in zip(starts, mesh.face_sizes)
        ])
        inner = holes[0].buffer(-0.3)
        self.assertFalse(shapely.contains_xy(inner, middles[:, 0], middles[:, 1]).any())
        self.assertGreater(ground.stats["holes_faces_left_out"], 0)
        self.assertAlmostEqual(mesh.mouths_m2, holes[0].area, delta=0.5)

        # The street beside the cutting, in front of the line, as surveyed.
        beside = (xy[:, 0] > -6.0) & (xy[:, 0] <= 0.0) & (np.abs(xy[:, 1]) > 6.0) & (np.abs(xy[:, 1]) < 9.0)
        self.assertTrue(beside.any())
        self.assertGreater(float(z[beside].min()), 4.0 - 0.5)
        # The road in the cutting meets the floor on the line, exactly.
        on = (np.abs(xy[:, 0]) <= ON_LINE_M) & (np.abs(xy[:, 1]) < 4.5)
        self.assertTrue(on.any())
        np.testing.assert_allclose(z[on], self.WEST, atol=1e-9)
        self.assertGreater(seated["points_seated"], 0)
        self.assertGreater(seated["points_left"], 0)  # the street on the line

    def test_what_crosses_over_a_cut_mouth_stands_on_its_lid(self):
        """A track over an underpass, a street over a tunnel: the ground under
        them is cut away behind the mouth, and they read no height there --
        `rails_follow_terrain` read NaN at Oldenzaal station. The lid is the
        survey, and never lower than a roof over the ceiling."""
        from src.tunnels import MIN_ROOF_M, hole_lid, mouth_holes

        ground, mouth, _ = self._wide_mouth_ground(mouth_holes)
        x, y = np.array([2.0, 2.0, -10.0]), np.array([0.0, 7.0, 0.0])
        before = ground.surface_at(x, y)
        self.assertTrue(np.isnan(before[:2]).all())  # in the hole
        ground.mesh.lid = hole_lid([mouth], ground_at=self._survey_filled)
        after = ground.surface_at(x, y)
        heights = ground.mesh.heights_at(x, y)
        self.assertTrue(np.isfinite(after).all())
        np.testing.assert_allclose(after[:2], 4.0)
        np.testing.assert_allclose(heights[:2], 4.0)
        self.assertEqual(after[2], before[2])  # off the hole, as built
        # Where the survey is lower than the roof, the roof.
        low = hole_lid([mouth], ground_at=lambda x, y: np.full(np.shape(x), -10.0))
        roof = self.WEST + mouth.ceiling_m + MIN_ROOF_M
        np.testing.assert_allclose(low(np.array([2.0]), np.array([0.0])), roof)
        self.assertTrue(np.isnan(low(np.array([-10.0]), np.array([0.0]))).all())

    def test_a_cut_mouth_is_not_a_crack_in_the_ground(self):
        from types import SimpleNamespace

        from src.tunnels import mouth_holes
        from src.checks import CheckReport, check_terrain_mesh

        ground, mouth, _ = self._wide_mouth_ground(mouth_holes)
        ground.mesh.mouths = [mouth.line]
        report = CheckReport()
        check_terrain_mesh(report, SimpleNamespace(mesh=ground.mesh))
        sheet = [c for c in report.checks if c.name == "terrain_is_one_closed_sheet"][0]
        self.assertTrue(sheet.passed, sheet.detail)

    def test_the_grid_over_an_underpass_is_lifted_to_what_stands_on_it(self):
        """The survey sees no ground over an underpass, and the grid filled
        the gap from the cutting floors at its mouths: 3.7 m under the roof at
        Oldenzaal station, through the ceiling. Lifted to the street around it
        before the ground is built; never lowered, not under water, and not
        right at a mouth, where the road in front would read it."""
        import shapely

        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.tunnel_ground import lift_over_tunnels
        from src.tunnels import MIN_ROOF_M

        plan = self._plan()
        tunnel = plan.tunnels[0]
        xs = np.arange(-40.0, 140.0 + 1e-9, 2.0)
        ys = np.arange(-40.0, 40.0 + 1e-9, 2.0)
        gx, gy = np.meshgrid(xs, ys)
        heights = self._survey(gx.ravel(), gy.ravel()).reshape(gx.shape)
        # Filled from the floors either end, as `_fill_holes` does.
        heights = np.where(np.isfinite(heights), heights, 0.0).astype(np.float32)
        heights[(gx == 70.0) & (gy == 0.0)] = 8.0  # higher already: kept
        terrain = TerrainResult(
            heights=heights.copy(), xs=xs, ys=ys, bbox=BBox(-40.0, -40.0, 140.0, 40.0),
            center_z_nap=4.0, nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="t", resolution_m=2.0, measured=heights.copy(),
        )
        wet = shapely.box(39.0, -6.0, 51.0, 6.0)
        stats = lift_over_tunnels(terrain, plan, survey=self._survey, wet=wet)
        self.assertGreater(stats["nodes_lifted"], 0)
        np.testing.assert_array_equal(terrain.heights, terrain.measured)

        def at(x, y):
            return float(terrain.measured[np.flatnonzero(ys == y)[0], np.flatnonzero(xs == x)[0]])

        # The middle, away from the water: the street on either side.
        for x in (10.0, 30.0, 60.0, 90.0):
            self.assertAlmostEqual(at(x, 0.0), 4.0, delta=1e-6)
        self.assertEqual(at(70.0, 0.0), 8.0)
        self.assertEqual(at(44.0, 0.0), 0.0)  # under water
        self.assertEqual(at(0.0, 0.0), 0.0)  # on the mouth line
        self.assertEqual(at(-10.0, 0.0), float(heights[np.flatnonzero(ys == 0.0)[0], 15]))

        # With no survey only the roof holds, and nothing is under it.
        terrain.heights[...] = heights
        terrain.measured[...] = heights
        lift_over_tunnels(terrain, plan)
        inside = shapely.contains_xy(tunnel.polygon, gx, gy) & ~shapely.dwithin(
            shapely.MultiLineString([p.points for p in tunnel.portals]), shapely.points(gx, gy), 2.0,
        )
        roof = tunnel.floor_at(gx[inside], gy[inside]) + tunnel.clearance_m + MIN_ROOF_M
        self.assertTrue((terrain.measured[inside] >= roof.astype(np.float32) - 1e-4).all())
        self.assertLess(float(terrain.measured[inside].min()), 4.0)  # the roof, not the street

    def test_a_railway_over_a_tunnel_keeps_a_deck_over_its_ceiling(self):
        """Under Utrecht Centraal the passages were planned under the highest
        ground around them, which at a station is the platforms, a metre over
        the track: the ceiling came out level with the ballast. A track over
        a tunnel lies on its bed as its profile has it (`track_profile`), and
        the ceiling stays a deck under it. The measured mouths still hold."""
        import shapely

        from src.tunnels import RAIL_DECK_M, TrackBed, plan_tunnels

        bed_top = 2.0  # the street round it, the platforms, at +4

        def survey(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            y = np.atleast_1d(np.asarray(y, dtype=float))
            out = self._survey(x, y)
            on_track = (np.abs(x - 50.0) < 2.0) & (np.abs(y) >= 5.0)
            return np.where(on_track, bed_top, out)

        track = shapely.LineString([(50.0, -40.0), (50.0, 40.0)])
        beds = [TrackBed(track, np.array([0.0, 80.0]), np.full(2, bed_top), 1.95)]

        def plan(**kwargs):
            return plan_tunnels([self._tunnel()], ground=self._ground, survey=survey,
                                area=shapely.box(-200.0, -100.0, 300.0, 100.0), **kwargs)

        before = plan().tunnels[0]
        after = plan(beds=beds).tunnels[0]
        deck = bed_top - RAIL_DECK_M
        self.assertGreater(float(before.floor_at(50.0, 0.0)[0]) + before.clearance_m, deck + 0.5)
        ceiling = float(after.floor_at(50.0, 0.0)[0]) + after.clearance_m
        self.assertLessEqual(ceiling, deck + 0.06)  # the smoothing's allowance
        self.assertGreater(after.stats["under_track_m2"], 0.0)
        self.assertEqual(before.stats["under_track_m2"], 0.0)
        # The mouths are measured, and stay.
        self.assertAlmostEqual(float(after.floor_at(0.5, 0.0)[0]), self.WEST, delta=0.2)
        self.assertAlmostEqual(float(after.floor_at(99.5, 0.0)[0]), self.EAST, delta=0.2)
        # The plan's ceiling is the floor and the headroom.
        from src.tunnels import TunnelPlan

        both = TunnelPlan([after])
        np.testing.assert_allclose(both.ceiling_at([50.0], [0.0]), [ceiling])
        self.assertTrue(np.isnan(both.ceiling_at([50.0], [30.0])).all())

    def test_nothing_pushes_the_ground_into_a_tunnel(self):
        """The platforms push the ground down under the ballast; over a
        tunnel, never through its ceiling. A vertex already below it stays."""
        from src.elevation import TerrainResult, lower_under
        from src.geo import BBox

        axis = np.arange(0.0, 20.0 + 1e-9, 2.0)
        heights = np.full((len(axis), len(axis)), 4.0, dtype=np.float32)
        heights[5, 6] = 2.0  # (12, 10): already low
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis, ys=axis, bbox=BBox(0.0, 0.0, 20.0, 20.0),
            center_z_nap=4.0, nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="t", resolution_m=2.0, measured=heights.copy(),
        )

        def keep_above(x, y):  # a tunnel's ceiling under x < 15
            return np.where(np.asarray(x) < 15.0, 2.5, np.nan)

        points = np.array([[10.0, 10.0, 1.0], [12.0, 10.0, 1.0], [18.0, 10.0, 1.0]])
        stats = lower_under(terrain, points, clearance_m=0.0, under="the platforms",
                            keep_above=keep_above)
        z = terrain.heights
        self.assertAlmostEqual(float(z[5, 5]), 2.5, places=5)  # (10, 10): held up
        self.assertAlmostEqual(float(z[5, 6]), 2.0, places=5)  # stayed, not raised
        self.assertAlmostEqual(float(z[5, 9]), 1.0, places=5)  # (18, 10): no tunnel
        self.assertGreater(stats["held_up"], 0)
        # Without one, as before.
        terrain.heights = heights.copy()
        free = lower_under(terrain, points, clearance_m=0.0, under="the platforms")
        self.assertAlmostEqual(float(terrain.heights[5, 5]), 1.0, places=5)
        self.assertNotIn("held_up", free)

    def test_no_apron_over_ground_that_was_cut(self):
        """Left as surveyed, the road in front of a mouth is the ground's own;
        an apron over it would fight it."""
        import shapely

        from src.tunnels import tunnel_geometry

        tunnel = self._plan().tunnels[0]
        area = shapely.box(-200, -100, 300, 100)
        with_apron = tunnel_geometry(tunnel, area=area, top=self._ground)
        without = tunnel_geometry(tunnel, area=area, top=self._ground, apron=False)
        self.assertTrue((with_apron.floor[:, :, 0] < -1.0).any())
        self.assertFalse((without.floor[:, :, 0] < -0.5).any())
        # The headwall, cap and wing walls stay.
        self.assertEqual(len(with_apron.tube), len(without.tube))

    def test_track_below_ground_runs_on_the_tunnel_floor(self):
        from src.rails import KIND_METRO, RailLine, RailSet, build_track_geometry

        tunnel = self._plan().tunnels[0]
        rails = RailSet()
        rails.lines = [RailLine(np.array([[10.0, 0.0], [90.0, 0.0]]), KIND_METRO, -1)]
        build_track_geometry(rails, street=self._ground, tunnel_floor=tunnel.floor_at)
        self.assertTrue(len(rails.rail_tris))
        top = rails.rail_tris[:, :, 2].max()
        self.assertLess(top, 4.0 - tunnel.clearance_m)

    def test_a_ramp_is_covered_from_where_the_survey_steps_up_to_the_street(self):
        """A ramp into a car park in Utrecht's centre: its BGT outline begins
        4 m before the roof, and the headwall stood over the open ramp. The
        survey reads the ramp's floor there, three metres under the street."""
        import shapely

        from src.tunnels import covered_part

        x0, y0 = 136278.0, 455775.0  # in RD, as found

        def survey(x, y):
            return np.where((_x(y) < y0 + 4.0) & (np.abs(_x(x) - x0 - 3.0) < 3.0), 0.4, 3.7)

        ramp = shapely.box(x0, y0, x0 + 6.0, y0 + 12.0)
        covered = covered_part(ramp, survey)
        self.assertAlmostEqual(covered.bounds[1], y0 + 4.0, delta=0.5)
        self.assertAlmostEqual(covered.bounds[3], y0 + 12.0, delta=1e-6)
        # Open all along: no tunnel; nowhere open: as drawn.
        self.assertIsNone(covered_part(ramp, lambda x, y: np.where(ramp.contains(shapely.points(_x(x), _x(y))), 0.4, 3.7)))
        self.assertTrue(covered_part(ramp, lambda x, y: np.full(np.shape(x), 3.7)).equals(ramp))

    def test_over_a_tunnel_under_the_tracks_the_ground_is_their_deck(self):
        """Over the passage under Utrecht Centraal the grid was lifted to the
        highest ground round the hole: the platforms, a metre over the
        tracks, in a strip across the yard. Under a railway the ground the
        survey missed is the deck, `RAIL_DECK_M` over the ceiling; where the
        beds were laid already it stays as laid."""
        import shapely

        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.tunnel_ground import lift_over_tunnels
        from src.tunnels import RAIL_DECK_M, TrackBed, plan_tunnels

        bed_top = 2.0
        track = shapely.LineString([(50.0, -40.0), (50.0, 40.0)])
        beds = [TrackBed(track, np.array([0.0, 80.0]), np.full(2, bed_top), 1.95)]
        xs = np.arange(-40.0, 140.0 + 1e-9, 2.0)
        ys = np.arange(-40.0, 40.0 + 1e-9, 2.0)

        def grid():
            gx, gy = np.meshgrid(xs, ys)
            heights = self._survey(gx.ravel(), gy.ravel()).reshape(gx.shape)
            heights = np.where(np.isfinite(heights), heights, 0.0).astype(np.float32)
            return TerrainResult(
                heights=heights.copy(), xs=xs, ys=ys, bbox=BBox(-40.0, -40.0, 140.0, 40.0),
                center_z_nap=4.0, nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
                coverage_id="t", resolution_m=2.0, measured=heights.copy(),
            )

        def at(terrain, x, y):
            return float(terrain.measured[np.flatnonzero(ys == y)[0], np.flatnonzero(xs == x)[0]])

        plan = plan_tunnels([self._tunnel()], ground=self._ground, survey=self._survey,
                            area=shapely.box(-200.0, -100.0, 300.0, 100.0), beds=beds)
        tunnel = plan.tunnels[0]
        terrain = grid()
        laid = np.zeros(terrain.heights.shape, dtype=bool)
        row, col = np.flatnonzero(ys == 2.0)[0], np.flatnonzero(xs == 50.0)[0]
        terrain.heights[row, col] = terrain.measured[row, col] = bed_top - 0.12
        laid[row, col] = True
        stats = lift_over_tunnels(terrain, plan, survey=self._survey, laid=laid)
        self.assertGreater(stats["nodes_lifted_to_a_deck"], 0)
        deck = float(tunnel.floor_at(50.0, 0.0)[0]) + tunnel.clearance_m + RAIL_DECK_M
        self.assertAlmostEqual(at(terrain, 50.0, 0.0), deck, places=4)
        self.assertLessEqual(at(terrain, 50.0, 0.0), bed_top + 0.06)
        self.assertAlmostEqual(at(terrain, 50.0, 2.0), bed_top - 0.12, places=5)
        # Under no railway, what stands round it: the street.
        terrain = grid()
        lift_over_tunnels(terrain, self._plan(), survey=self._survey)
        self.assertAlmostEqual(at(terrain, 50.0, 0.0), 4.0, delta=1e-6)

    def test_a_ramps_cap_is_the_street_level_with_it(self):
        """The street lies on the roof of the way into a car park: the cap
        over its mouth is level with it, read past the ramp's own low wall.
        With a tunnel's roof and parapet, and at the top of that wall, the
        cap in the Catharijnebaan stood 0.3 to 0.6 m over the street."""
        import shapely

        from src.tunnels import APRON_LIFT_M, MOUTH_REACH_M, PARAPET_M, tunnel_geometry

        def walled(x, y):  # the street at 4 m, a low wall 1 m behind the west mouth
            x = np.atleast_1d(np.asarray(x, dtype=float))
            return np.where(np.abs(x - 1.0) < 0.5, 4.3, 4.0)

        area = shapely.box(-200, -100, 300, 100)

        def cap(ramp):
            tunnel = self._plan().tunnels[0]
            tunnel.ramp = ramp
            tube = tunnel_geometry(tunnel, area=area, top=walled).tube
            n = np.cross(tube[:, 1] - tube[:, 0], tube[:, 2] - tube[:, 0])
            centre = tube.mean(axis=1)
            up = (n[:, 2] > 0.9 * np.linalg.norm(n, axis=1)) & (centre[:, 0] > 0.1) \
                & (centre[:, 0] < MOUTH_REACH_M) & (np.abs(centre[:, 1]) < 5.0)
            self.assertTrue(up.any())
            return tube[up][:, :, 2]

        np.testing.assert_allclose(cap(True), 4.0 + APRON_LIFT_M, atol=1e-6)
        self.assertAlmostEqual(float(cap(False).max()), 4.3 + PARAPET_M, places=6)

    def test_no_wing_wall_where_the_bgt_has_a_wall(self):
        """The barriers stage builds the BGT's walls along a cutting; a wing
        wall there stood beside it, or through it."""
        import shapely

        from src.tunnels import tunnel_geometry

        area = shapely.box(-200, -100, 300, 100)
        wall = shapely.LineString([(-6.0, -5.8), (0.0, -5.8)])

        def front(built, south):
            centre = built.tube.mean(axis=1)
            side = centre[:, 1] < -5.0 if south else centre[:, 1] > 5.0
            return int(((centre[:, 0] < -0.5) & side).sum())

        plain = tunnel_geometry(self._plan().tunnels[0], area=area, top=self._ground)
        walled = tunnel_geometry(self._plan(walls=[wall]).tunnels[0], area=area, top=self._ground)
        self.assertGreater(front(plain, True), 0)
        self.assertEqual(front(walled, True), 0)
        self.assertEqual(front(walled, False), front(plain, False))

    def test_the_old_profile_settings_say_what_replaced_them(self):
        from src.config import _retired_keys

        warnings = _retired_keys({"structures": {"tunnel_depth_m": 18.0, "tunnel_ramp_m": 350.0}})
        self.assertEqual(len(warnings), 2)


class TestApproaches(unittest.TestCase):
    """Approaches the survey was flown before, drawn from the BGT.

    The ground here: an old survey of +1 m everywhere, flown before the
    tunnel was dug. The BGT is newer: a motorway below ground through a
    tunnel 100 m long and 10 m wide along x, and at ground level out of both
    ends, and a cycle path over the tunnel that touches both its sides.
    """

    MOTORWAY, PATH = "rijbaan autosnelweg", "fietspad"

    @staticmethod
    def _old(x, y):
        return np.full(np.shape(np.atleast_1d(x)), 1.0)

    def _parts(self):
        import shapely

        from src.plan import Part

        def part(kind, level, box, ident):
            return Part("wegdeel", kind, level, shapely.box(*box), ident)

        return [
            Part("tunneldeel", "tunnel", -1, shapely.box(0.0, -5.0, 100.0, 5.0), "t"),
            part(self.MOTORWAY, -1, (0.0, -5.0, 100.0, 5.0), "below"),
            part(self.MOTORWAY, 0, (-300.0, -5.0, 0.0, 5.0), "west"),
            part(self.MOTORWAY, 0, (100.0, -5.0, 400.0, 5.0), "east"),
            part(self.PATH, 0, (40.0, -20.0, 60.0, 20.0), "over"),
        ]

    def _approaches(self, survey, decks=()):
        import shapely

        from src.tunnel_ground import plan_approaches
        from src.tunnels import group_parts

        parts = self._parts()
        return plan_approaches(
            group_parts([p.shape for p in parts if p.collection == "tunneldeel"]),
            roads_below=[(p.shape, p.kind) for p in parts if p.level < 0 and p.collection == "wegdeel"],
            at_grade=[(p.shape, p.kind) for p in parts if p.level == 0],
            decks=decks,
            area=shapely.box(-300.0, -60.0, 400.0, 60.0),
            survey=survey,
        )

    def test_an_approach_the_survey_predates_is_drawn_from_the_bgt(self):
        """The Maasdeltatunnel's motorway ran over the old ground into the
        tunnel's roof: the survey had no cutting, so no mouth was read."""
        from src.tunnels import CLEARANCE_M, GRADE, ROOF_M

        approaches = self._approaches(self._old)
        # Both ends; not the cycle path, which crosses over the tunnel.
        self.assertEqual(len(approaches), 2)
        cover, grade = CLEARANCE_M["road"] + ROOF_M, GRADE["road"]
        west = min(approaches, key=lambda a: a.line[:, 0].mean())
        self.assertAlmostEqual(west.floor_nap, 1.0 - cover, delta=1e-6)
        np.testing.assert_allclose(west.outward, [-1.0, 0.0], atol=0.02)
        # Up from the mouth at the tunnel's grade, along the road only.
        self.assertAlmostEqual(float(west.floor_at(-50.0, 0.0)[0]), 1.0 - cover + 50.0 * grade, delta=0.05)
        self.assertTrue(np.isnan(west.floor_at(-50.0, 20.0)[0]))
        self.assertTrue(np.isnan(west.floor_at(50.0, 15.0)[0]))
        # Out to where it meets the ground, not down the whole road.
        meets = cover / grade
        self.assertTrue(np.isnan(west.floor_at(-(meets + 30.0), 0.0)[0]))

    def test_under_a_bridge_over_it_an_approach_keeps_a_tunnels_cover(self):
        """Risen at its grade, the motorway out of the Maasdeltatunnel's
        north mouth came up a metre under the bridge 180 m out."""
        import shapely

        from src.tunnels import CLEARANCE_M, GRADE, ROOF_M

        cover, grade = CLEARANCE_M["road"] + ROOF_M, GRADE["road"]
        bridge = shapely.box(-70.0, -20.0, -60.0, 20.0)
        west = min(self._approaches(self._old, decks=[(bridge, 3.0)]), key=lambda a: a.line[:, 0].mean())
        for x in (-30.0, -50.0, -65.0, -69.5):
            self.assertLessEqual(float(west.floor_at(x, 0.0)[0]), 3.0 - cover + 1e-6)
        # Never down again on the way out, and up at its grade past it.
        z = west.floor_at(np.linspace(-1.0, -150.0, 150), np.zeros(150))
        self.assertTrue((np.diff(z[np.isfinite(z)]) >= -1e-9).all())
        self.assertAlmostEqual(float(west.floor_at(-90.0, 0.0)[0]), 3.0 - cover + 20.0 * grade, delta=0.05)
        # A bridge it passes under anyway changes nothing.
        high = min(self._approaches(self._old, decks=[(bridge, 20.0)]), key=lambda a: a.line[:, 0].mean())
        self.assertAlmostEqual(float(high.floor_at(-65.0, 0.0)[0]), 1.0 - cover + 65.0 * grade, delta=0.05)

    def test_a_mouth_the_survey_reads_is_left_to_it(self):
        self.assertEqual(self._approaches(TestTunnels._survey_filled), [])

        # And one where it saw no ground on the tunnel, but a structure: it
        # was flown after the tunnel was built.
        def after(x, y):
            x, y = np.atleast_1d(x), np.atleast_1d(y)
            return np.where((x > 0.0) & (x < 100.0) & (np.abs(y) < 5.0), np.nan, self._old(x, y))

        self.assertEqual(self._approaches(after), [])

    def test_the_approaches_are_dug_into_the_survey_and_its_grid(self):
        """Into the grid, and into the survey, which the mouths, the walls
        and the kerbs are read from; not into the surface model, which is
        kept between runs."""
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        import rasterio
        from rasterio.transform import from_origin

        from src.elevation import TerrainResult, raster_sampler
        from src.geo import BBox
        from src.tunnel_ground import dig_approaches, plan_area_tunnels
        from src.tunnels import CLEARANCE_M, GRADE, ROOF_M

        floor = 1.0 - CLEARANCE_M["road"] - ROOF_M
        with tempfile.TemporaryDirectory() as folder:
            def tif(name):
                path = Path(folder) / name
                with rasterio.open(path, "w", driver="GTiff", height=120, width=700, count=1,
                                   dtype="float32", crs="EPSG:28992",
                                   transform=from_origin(-300.0, 60.0, 1.0, 1.0)) as out:
                    out.write(np.full((120, 700), 1.0, dtype=np.float32), 1)
                return path

            dtm, dsm = tif("ahn_dtm.tif"), tif("ahn_dsm.tif")
            xs, ys = np.arange(-300.0, 400.0 + 1e-9, 5.0), np.arange(-60.0, 60.0 + 1e-9, 5.0)
            heights = np.full((len(ys), len(xs)), 1.0, dtype=np.float32)
            terrain = TerrainResult(
                heights=heights.copy(), xs=xs, ys=ys, bbox=BBox(-300.0, -60.0, 400.0, 60.0),
                center_z_nap=1.0, nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=dtm,
                coverage_id="t", resolution_m=5.0, measured=heights.copy(),
            )
            plan = SimpleNamespace(parts=self._parts(), bbox=terrain.bbox)
            stats = dig_approaches(plan, terrain, surface=dsm)
            self.assertEqual(stats["approaches_drawn"], 2)

            def node(grid, x, y):
                return float(grid[np.flatnonzero(ys == y)[0], np.flatnonzero(xs == x)[0]])

            ramp = floor + 50.0 * GRADE["road"]
            for grid in (terrain.heights, terrain.measured):
                self.assertAlmostEqual(node(grid, -50.0, 0.0), ramp, delta=0.05)
                self.assertEqual(node(grid, -50.0, 20.0), 1.0)  # off the road
                self.assertEqual(node(grid, 50.0, 0.0), 1.0)  # on the tunnel
                self.assertLessEqual(float(grid.max()), 1.0)  # never raised
            self.assertAlmostEqual(float(raster_sampler(dtm)(-50.0, 0.5)[0]), ramp, delta=0.05)
            self.assertEqual(float(raster_sampler(dsm)(-50.0, 0.5)[0]), 1.0)

            # The mouths are read off the survey as dug, at the drawn floor.
            tunnels = plan_area_tunnels(plan, {}, terrain)
            floors = sorted(p.floor_nap for p in tunnels.tunnels[0].portals)
            np.testing.assert_allclose(floors, [floor, floor], atol=0.3)

            # Dug once is dug: the survey reads the cutting now.
            before = terrain.heights.copy()
            self.assertEqual(dig_approaches(plan, terrain, surface=dsm), {})
            np.testing.assert_array_equal(terrain.heights, before)
