"""Tests of src/elevation.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.elevation import _bilinear_on_grid, _fill_holes, _resample_to_grid
from tests.helpers import REPO_ROOT, types_namespace


class TestElevation(unittest.TestCase):
    def test_nodata_is_masked_not_averaged(self):
        """AHN nodata is ~3.4e38; averaging it in would ruin the whole tile."""
        values = np.array([[1.0, 3.4028235e38], [2.0, 3.0]])
        valid = values < 1e30
        grid, hit = _resample_to_grid(
            values, valid, (0.0, 0.0, 2.0, 2.0), np.array([0.5, 1.5]), np.array([0.5, 1.5])
        )
        self.assertTrue(np.all(np.nan_to_num(grid, nan=0.0) < 10.0))

    def test_holes_are_filled_from_neighbours(self):
        grid = np.full((9, 9), 5.0)
        grid[3:6, 3:6] = np.nan
        filled, missing = _fill_holes(grid)
        self.assertEqual(missing, 9)
        self.assertFalse(np.isnan(filled).any())
        np.testing.assert_allclose(filled, 5.0)

    def test_fill_raises_when_everything_is_nodata(self):
        with self.assertRaises(Exception):
            _fill_holes(np.full((4, 4), np.nan))

    def test_bilinear_sampling(self):
        grid = np.array([[0.0, 10.0], [20.0, 30.0]])
        xs = np.array([0.0, 100.0])
        ys = np.array([0.0, 100.0])
        self.assertAlmostEqual(float(_bilinear_on_grid(grid, xs, ys, 0.0, 0.0)), 0.0)
        self.assertAlmostEqual(float(_bilinear_on_grid(grid, xs, ys, 100.0, 0.0)), 10.0)
        self.assertAlmostEqual(float(_bilinear_on_grid(grid, xs, ys, 50.0, 50.0)), 15.0)
        # Outside the grid clamps rather than extrapolating.
        self.assertAlmostEqual(float(_bilinear_on_grid(grid, xs, ys, -50.0, 0.0)), 0.0)


def _height_by_brute_force(vertices, triangles, query):
    """The height of a triangulation at each query point, found the slow way.

    Every triangle tested against every point, no spatial index, no shared code
    with the sampler under test. It is the reference that makes "the sampler
    picked a triangle the point is not inside" a visible failure rather than a
    plausible-looking height.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    out = np.full(len(query), np.nan)
    for row, (px, py) in enumerate(np.asarray(query, dtype=np.float64)):
        for tri in triangles:
            a, b, c = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
            v0, v1 = b[:2] - a[:2], c[:2] - a[:2]
            cross = v0[0] * v1[1] - v0[1] * v1[0]
            if abs(cross) <= 1e-12:
                continue
            dx, dy = px - a[0], py - a[1]
            u = (dx * v1[1] - dy * v1[0]) / cross
            v = (dy * v0[0] - dx * v0[1]) / cross
            if u >= -1e-9 and v >= -1e-9 and u + v <= 1 + 1e-9:
                out[row] = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
                break
    return out


def _fake_ahn(bbox, raw_fn, *, res=0.5, margin=8.0, holes=None):
    """A stand-in for the AHN GeoTIFF: `raw_fn(x, y)` on a 0.5 m raster.

    `holes` is a function of (x, y) that is True where the survey has no
    return, which is how a building footprint arrives.
    """
    edge = bbox.buffered(margin)
    nx = int(round((edge.xmax - edge.xmin) / res))
    ny = int(round((edge.ymax - edge.ymin) / res))
    rx = edge.xmin + (np.arange(nx) + 0.5) * res
    ry = edge.ymax - (np.arange(ny) + 0.5) * res
    gx, gy = np.meshgrid(rx, ry)
    raw = np.asarray(raw_fn(gx, gy), dtype=np.float64)
    if holes is not None:
        raw = np.where(holes(gx, gy), np.float32(3.4028234663852886e38), raw)

    class FakeDataset:
        def __init__(self):
            self.bounds = type(
                "B", (), {"left": edge.xmin, "bottom": edge.ymin,
                          "right": edge.xmax, "top": edge.ymax},
            )()
            self.crs = None
            self.res = (res, res)

        def read(self, _band):
            return raw

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    return FakeDataset


def _build_fake_terrain(bbox, raw_fn, *, grid_m=2.0, holes=None, smooth=1):
    import unittest.mock as mock

    from src import elevation

    cfg = {
        "grid_m": grid_m, "resolution_m": 0.5, "ahn_model": "DTM",
        "wcs_url": "https://example.invalid/wcs", "timeout_s": 1.0,
        "max_retries": 1, "max_nodata_fraction": 0.9,
        "smooth_iterations": smooth,
    }
    dataset = _fake_ahn(bbox, raw_fn, holes=holes)
    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch.object(elevation, "fetch_dtm_geotiff"), \
            mock.patch("rasterio.open", return_value=dataset()):
        terrain = elevation.build_terrain(bbox, Path(tmp), terrain_cfg=cfg)
        saved = dict(np.load(Path(tmp) / "terrain_grid.npz"))
    return terrain, saved


class TestTerrainGrid(unittest.TestCase):
    """The terrain is a regular grid of quads, because it is edited.

    What is checked here is what an editor and an engine rely on: the spacing
    asked for is the spacing delivered, the surveyed ground is not smoothed
    away, the surface reported to everything placed on it is the surface the
    model draws, and the ground stays out from under the roads.
    """

    def test_the_spacing_asked_for_is_the_spacing_delivered(self):
        from src.elevation import grid_size_for
        from src.geo import BBox

        self.assertEqual(grid_size_for(BBox(0, 0, 1000, 1000), 2.0), 501)
        self.assertEqual(grid_size_for(BBox(0, 0, 1000, 1000), 4.0), 251)
        # Never coarser than asked: 999 m at 2 m is 500 squares, not 499.
        self.assertEqual(grid_size_for(BBox(0, 0, 999, 999), 2.0), 501)
        # An oblong area is sized on its long side.
        self.assertEqual(grid_size_for(BBox(0, 0, 1000, 800), 2.0), 501)
        with self.assertRaises(ValueError):
            grid_size_for(BBox(0, 0, 1000, 1000), 0.0)

    def test_the_surface_is_the_triangles_the_model_draws(self):
        """Each square split south-west to north-east, which is the split
        Blender's fixed quad method and the FBX export make. A bilinear patch
        is no renderer's surface, and the other diagonal is the other one."""
        from src.elevation import _bilinear_on_grid, _triangulated_on_grid

        xs = np.array([0.0, 2.0])
        ys = np.array([0.0, 2.0])
        # A saddle: only the north-east corner is raised.
        grid = np.array([[0.0, 0.0], [0.0, 1.0]])
        # South-east of the diagonal, a quarter of the way up.
        x, y = 1.0, 0.5
        self.assertAlmostEqual(float(_triangulated_on_grid(grid, xs, ys, x, y)), 0.25)
        self.assertAlmostEqual(float(_bilinear_on_grid(grid, xs, ys, x, y)), 0.125)
        # North-west of it, by symmetry.
        self.assertAlmostEqual(float(_triangulated_on_grid(grid, xs, ys, 0.5, 1.0)), 0.25)

        # And against an explicit triangulation of a bumpy grid, point by point.
        n = 9
        axis = np.linspace(0.0, 16.0, n)
        gx, gy = np.meshgrid(axis, axis)
        bumpy = np.sin(gx / 3.0) * np.cos(gy / 4.0) * 2.0
        vertices = np.column_stack([gx.ravel(), gy.ravel(), bumpy.ravel()])
        triangles = []
        for row in range(n - 1):
            for col in range(n - 1):
                bl = row * n + col
                br, tl = bl + 1, bl + n
                tr = tl + 1
                triangles += [[bl, br, tr], [bl, tr, tl]]
        rng = np.random.default_rng(3)
        q = rng.uniform(0.1, 15.9, (300, 2))
        want = _height_by_brute_force(vertices, np.asarray(triangles), q)
        got = _triangulated_on_grid(bumpy, axis, axis, q[:, 0], q[:, 1])
        self.assertLess(float(np.abs(got - want).max()), 1e-9)

    def test_the_last_row_and_column_are_reachable(self):
        from src.elevation import _triangulated_on_grid

        axis = np.array([0.0, 1.0, 2.0])
        grid = np.arange(9.0).reshape(3, 3)
        self.assertAlmostEqual(float(_triangulated_on_grid(grid, axis, axis, 2.0, 2.0)), 8.0)
        self.assertAlmostEqual(float(_triangulated_on_grid(grid, axis, axis, 2.0, 0.0)), 2.0)

    def test_measured_ground_is_not_smoothed(self):
        """Smoothing the survey doubled a 2 m grid's error. Only the ground the
        filler invents under a building is smoothed."""
        from src.geo import BBox

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        # A quay wall: one metre down at x = 50. Smoothing would round it off.
        quay = lambda x, y: np.where(x < 50.0, 3.0, 2.0)
        hole = lambda x, y: (x > 70.0) & (x < 80.0) & (y > 70.0) & (y < 80.0)
        terrain, _ = _build_fake_terrain(bbox, quay, holes=hole, smooth=3)
        col_dry = int(np.searchsorted(terrain.xs, 46.0))
        col_wet = int(np.searchsorted(terrain.xs, 54.0))
        row = int(np.searchsorted(terrain.ys, 20.0))
        self.assertAlmostEqual(float(terrain.heights[row, col_dry]), 3.0, places=5)
        self.assertAlmostEqual(float(terrain.heights[row, col_wet]), 2.0, places=5)
        # The hole was filled and is finite.
        self.assertTrue(np.isfinite(terrain.heights).all())

    def test_a_built_terrain_reports_its_own_accuracy(self):
        from src.geo import BBox

        bbox = BBox(0.0, 0.0, 120.0, 120.0)
        gentle = lambda x, y: 4.0 + 0.01 * x + 0.3 * np.sin(y / 15.0)
        terrain, saved = _build_fake_terrain(bbox, gentle)
        self.assertAlmostEqual(terrain.grid_m, 2.0)
        self.assertEqual(terrain.n, 61)
        self.assertLess(terrain.survey_error["p95_m"], 0.01)
        # Saved for Blender, with the surveyed copy alongside.
        self.assertEqual(saved["heights"].shape, (61, 61))
        self.assertIn("measured", saved)

        # A ground the grid cannot follow says so.
        rough = lambda x, y: 4.0 + 0.6 * np.sin(x * 2.1) * np.cos(y * 1.7)
        coarse, _ = _build_fake_terrain(bbox, rough, grid_m=4.0)
        self.assertGreater(coarse.survey_error["over_25cm"], 0.05)
        from src.checks.common import CheckReport
        from src.checks.terrain import check_terrain

        report = CheckReport()
        check_terrain(report, coarse, bbox)
        verdict = {c.name: c for c in report.checks}["terrain_follows_the_survey"]
        self.assertFalse(verdict.passed)

    @staticmethod
    def _flat_terrain(level=5.0):
        from src.elevation import TerrainResult
        from src.geo import BBox

        bbox = BBox(0.0, 0.0, 40.0, 40.0)
        axis = np.linspace(0.0, 40.0, 21)
        flat = np.full((21, 21), level, dtype=np.float32)
        return TerrainResult(
            heights=flat.copy(), xs=axis, ys=axis, bbox=bbox, center_z_nap=level,
            nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="test", resolution_m=0.5, measured=flat.copy(),
        )

    def test_the_ground_never_shows_through_a_road(self):
        """Every point under a road ends up with the terrain as drawn below it,
        including where the road dips between two grid vertices: testing the
        road height at the vertex alone lets that dip sink into the ground."""
        from src.elevation import lower_under

        terrain = self._flat_terrain()
        # A road strip from x = 11 to 19, sagging to 4.7 m in the middle of a
        # grid square (x = 15) and back up to 5.03 m at its edges.
        rng = np.random.default_rng(5)
        px = rng.uniform(11.0, 19.0, 4000)
        py = rng.uniform(0.0, 40.0, 4000)
        road = lambda x: 4.7 + 0.33 * np.abs(x - 15.0) / 4.0  # noqa: E731
        info = lower_under(terrain, np.column_stack([px, py, road(px)]), clearance_m=0.05)

        q = np.column_stack([rng.uniform(11.2, 18.8, 500), rng.uniform(1.0, 39.0, 500)])
        ground = terrain.surface(q[:, 0], q[:, 1])
        self.assertTrue((ground <= road(q[:, 0]) - 0.05 + 0.01).all(),
                        f"ground above the road by {float((ground - road(q[:, 0])).max()):.3f} m")
        # Only what is near a road moved; the far field is untouched.
        self.assertAlmostEqual(float(terrain.heights[10, 2]), 5.0)
        self.assertAlmostEqual(float(terrain.heights[10, 18]), 5.0)
        self.assertGreater(info["vertices"], 0)
        # The survey is kept, and is what `sample` reports.
        self.assertAlmostEqual(float(np.ravel(terrain.sample(15.0, 20.0))[0]), 5.0)

    def test_a_bank_beside_a_road_gives_up_less_than_the_road_side(self):
        """The vertex under the road takes the correction; the one on the bank
        beside it, which everyone sees, moves much less. Holding every vertex
        below the lowest road in the squares around it pulled embankment tops
        down by metres beside the Europaweg."""
        from src.elevation import lower_under

        terrain = self._flat_terrain(level=6.0)
        # A sunken road from x = 10 to 13 at 5 m, the bank rising to 6 m beside
        # it; the vertex at x = 14 is the bank top, a metre from the road.
        rng = np.random.default_rng(8)
        px = rng.uniform(10.0, 13.0, 6000)
        py = rng.uniform(2.0, 38.0, 6000)
        lower_under(terrain, np.column_stack([px, py, np.full(len(px), 5.0)]), clearance_m=0.05)
        bank_top = 6.0 - float(terrain.heights[10, 7])  # x = 14
        road_side = 6.0 - float(terrain.heights[10, 6])  # x = 12, under the road
        # Holding both below the road would have dropped the bank top by the
        # full 1.05 m, the same as the vertex under the road.
        self.assertGreater(road_side, 1.05)
        self.assertLess(bank_top, 0.7)
        self.assertLess(bank_top, 0.5 * road_side)

    def test_surface_reads_the_road_where_there_is_one(self):
        from src.elevation import HeightRaster, TerrainResult
        from src.geo import BBox

        bbox = BBox(0.0, 0.0, 10.0, 10.0)
        axis = np.linspace(0.0, 10.0, 6)
        terrain = TerrainResult(
            heights=np.full((6, 6), 1.0, dtype=np.float32), xs=axis, ys=axis,
            bbox=bbox, center_z_nap=1.0, nodata_fraction_raw=0.0,
            filled_fraction=0.0, geotiff_path=None, coverage_id="t",
            resolution_m=0.5,
        )
        top = np.full((20, 20), np.nan)
        top[:, :10] = 1.2  # the western half is road, rows run north-down
        terrain.road_top = HeightRaster(top, bbox)
        got = terrain.surface(np.array([2.0, 8.0]), np.array([5.0, 5.0]))
        self.assertAlmostEqual(float(got[0]), 1.2)
        self.assertAlmostEqual(float(got[1]), 1.0)

    def test_everything_placed_on_the_ground_uses_the_drawn_surface(self):
        """A tree, a post, a fence rail, a sleeper, a parked car: placed at a
        height, with no lift to absorb a difference, so it has to be the
        height the model draws -- the road top where there is one."""
        # Barriers pick the drawn surface once per feature, and the deck over
        # it where a barrier stands on a bridge (also on the drawn surface).
        for module, count in (
            ("barriers", 2), ("furniture", 1), ("rails", 1), ("trees", 2),
        ):
            text = (REPO_ROOT / "src" / f"{module}.py").read_text(encoding="utf-8")
            self.assertGreaterEqual(
                text.count("terrain.surface"), count,
                f"src/{module}.py places objects on the survey, not on the model",
            )

    def test_the_built_terrain_is_checked_against_the_grid(self):
        from src.checks.common import CheckReport
        from src.checks.terrain import check_built_terrain

        class Grid:
            n = 5

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for faces, quads, verts, ok in (
                (16, 16, 25, True), (20, 16, 25, False), (16, 16, 24, False),
            ):
                (work / "blender_summary.json").write_text(json.dumps(
                    {"terrain": {"faces": faces, "quads": quads, "vertices": verts}}
                ))
                report = CheckReport()
                check_built_terrain(report, work, Grid())
                verdict = {c.name: c for c in report.checks}["terrain_built_as_planned"]
                self.assertEqual(verdict.passed, ok, (faces, quads, verts))
                self.assertNotIn(
                    "terrain_exported_as_triangles", {c.name for c in report.checks}
                )

    def test_the_exported_terrain_is_checked_for_whole_quads(self):
        """A quad the FBX leaves whole is cut by Unity, not along the
        diagonal everything was placed on."""
        from src.checks.common import CheckReport
        from src.checks.terrain import check_built_terrain

        class Grid:
            n = 5

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for left, ok in ((0, True), (16, False)):
                (work / "blender_summary.json").write_text(json.dumps({"terrain": {
                    "faces": 16, "quads": 16, "vertices": 25,
                    "exported_faces": 32 - left, "exported_non_triangles": left,
                }}))
                report = CheckReport()
                check_built_terrain(report, work, Grid())
                verdict = {c.name: c for c in report.checks}["terrain_exported_as_triangles"]
                self.assertEqual(verdict.passed, ok, left)

    def test_a_coarse_terrain_is_held_to_its_own_tolerance(self):
        from src.checks.common import CheckReport
        from src.checks.terrain import check_terrain

        terrain = self._flat_terrain()
        for p95, ok in ((0.31, True), (0.62, False)):
            terrain.survey_error = {"p50_m": 0.1, "p95_m": p95, "p99_m": 0.7,
                                    "over_25cm": 0.09, "tolerance_m": 0.5,
                                    "over_tolerance": 0.004}
            report = CheckReport()
            check_terrain(report, terrain, terrain.bbox)
            verdict = {c.name: c for c in report.checks}["terrain_follows_the_survey"]
            self.assertEqual(verdict.passed, ok, p95)
            self.assertIn("0.50 m the terrain is built to", verdict.detail)

    def test_the_layered_ground_is_checked_as_blender_built_it(self):
        from src.layered import GRASS, MOTORWAY, ROAD, WALKWAY
        from src.checks.common import CheckReport
        from src.checks.layered import check_layered

        # The layers are the ground: built 0 above it, a walkway up to its kerb.
        ground = types_namespace(
            object_names=["P_Snelweg", "P_Wegen", "P_Voetpaden", "P_Gras"],
            lift={ROAD: 0.0, MOTORWAY: 0.0, WALKWAY: 0.0, GRASS: 0.0},
        )
        good = {
            "objects": list(ground.object_names), "kerbed_objects": 1,
            "curb_generator": True, "walkway_faces": 100, "walkway_faces_evaluated": 700,
            "height_above_terrain": {
                "road": {"min_m": -0.0004, "max_m": 0.0003},
                "walkway": {"min_m": 0.0, "max_m": 0.18},
                "grass": {"min_m": -0.0001, "max_m": 0.0002},
            },
        }

        def run(layered, kerbs=True):
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                summary = {"terrain": {}}
                if layered is not None:
                    summary["layered"] = layered
                (work / "blender_summary.json").write_text(json.dumps(summary))
                report = CheckReport()
                check_layered(report, work, ground, kerbs=kerbs, kerb_top_m=0.18)
                return {c.name: c for c in report.checks}

        verdicts = run(good)
        self.assertEqual([str(v) for v in verdicts.values() if not v.passed], [])
        self.assertEqual(set(verdicts), {"ground_layers_built", "layers_lie_on_the_terrain",
                                         "walkways_have_kerbs"})
        floating = json.loads(json.dumps(good))
        floating["height_above_terrain"]["road"]["max_m"] = 0.05
        self.assertFalse(run(floating)["layers_lie_on_the_terrain"].passed)
        sunk = json.loads(json.dumps(good))
        sunk["height_above_terrain"]["grass"]["min_m"] = -0.02
        self.assertFalse(run(sunk)["layers_lie_on_the_terrain"].passed)
        # What the first Hazeldonk run measured: kerb spikes on outlines that
        # follow the survey.
        spiked = json.loads(json.dumps(good))
        spiked["height_above_terrain"]["walkway"] = {"min_m": -0.383, "max_m": 0.653}
        self.assertFalse(run(spiked)["layers_lie_on_the_terrain"].passed)
        # And the kerb mitre that ran 825 m off a needle tip: right height,
        # wrong place.
        runaway = json.loads(json.dumps(good))
        runaway["height_above_terrain"]["walkway"]["beyond_outline_m"] = 825.0
        verdict = run(runaway)["layers_lie_on_the_terrain"]
        self.assertFalse(verdict.passed)
        self.assertIn("825.00 m past its outline", verdict.detail)
        # A kerb mitred round a sharp corner: two of 120,000 vertices a few
        # centimetres out. Not a layer gone wrong.
        mitre = json.loads(json.dumps(good))
        mitre["height_above_terrain"]["walkway"] = {
            "min_m": -0.03, "max_m": 0.21, "vertices": 120000,
            "lowest_m": [-0.03] + [0.0] * 49, "highest_m": [0.21] + [0.18] * 49,
        }
        verdict = run(mitre)["layers_lie_on_the_terrain"]
        self.assertTrue(verdict.passed, verdict.detail)
        self.assertIn("2 of 120000 vertices outside", verdict.detail)
        # But a walkway sunk by more than the slack anywhere still fails ...
        deep = json.loads(json.dumps(mitre))
        deep["height_above_terrain"]["walkway"]["min_m"] = -0.2
        deep["height_above_terrain"]["walkway"]["lowest_m"][0] = -0.2
        self.assertFalse(run(deep)["layers_lie_on_the_terrain"].passed)
        # ... and so does a share of strays, each only a little out.
        many = json.loads(json.dumps(mitre))
        many["height_above_terrain"]["walkway"]["lowest_m"] = [-0.02] * 50
        many["height_above_terrain"]["walkway"]["vertices"] = 20000
        self.assertFalse(run(many)["layers_lie_on_the_terrain"].passed)
        # A small layer may have its few, as a big one may.
        few = json.loads(json.dumps(good))
        few["height_above_terrain"]["grass"] = {
            "min_m": -0.01, "max_m": 0.012, "vertices": 2008,
            "lowest_m": [-0.01, -0.008] + [0.0] * 48, "highest_m": [0.012] + [0.0] * 49,
        }
        self.assertTrue(run(few)["layers_lie_on_the_terrain"].passed)
        # A kerb a kerb's width past its outline, where two footpaths touch
        # on the edge of the area, passes; more does not.
        edge = json.loads(json.dumps(good))
        edge["height_above_terrain"]["walkway"]["beyond_outline_m"] = 0.3
        verdict = run(edge)["layers_lie_on_the_terrain"]
        self.assertTrue(verdict.passed, verdict.detail)
        self.assertIn("0.30 m past its outline", verdict.detail)
        edge["height_above_terrain"]["walkway"]["beyond_outline_m"] = 0.6
        self.assertFalse(run(edge)["layers_lie_on_the_terrain"].passed)
        flat = dict(good, walkway_faces_evaluated=100)
        self.assertFalse(run(flat)["walkways_have_kerbs"].passed)
        # The water object: wanted over a harbour, missing once by mistake.
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "blender_summary.json").write_text(json.dumps({"layered": good}))
            report = CheckReport()
            check_layered(report, work, ground, kerbs=True, kerb_top_m=0.18, water_expected=True)
            self.assertFalse({c.name: c for c in report.checks}["water_surface_built"].passed)
            (work / "blender_summary.json").write_text(
                json.dumps({"layered": dict(good, water_object="P_Water")}))
            report = CheckReport()
            check_layered(report, work, ground, kerbs=True, kerb_top_m=0.18, water_expected=True)
            self.assertTrue({c.name: c for c in report.checks}["water_surface_built"].passed)
        old_blender = dict(good, curb_generator=False, kerbed_objects=0)
        old_blender["height_above_terrain"] = dict(
            good["height_above_terrain"], walkway={"min_m": 0.0, "max_m": 0.001})
        verdicts = run(old_blender)
        self.assertEqual(verdicts["walkways_have_kerbs"].severity, "warning")
        self.assertFalse(verdicts["walkways_have_kerbs"].passed)
        self.assertTrue(verdicts["layers_lie_on_the_terrain"].passed)
        self.assertNotIn("walkways_have_kerbs", run(good, kerbs=False))
        missing = dict(good, objects=good["objects"][:2])
        self.assertFalse(run(missing)["ground_layers_built"].passed)
        self.assertFalse(run(None)["ground_layers_built"].passed)
