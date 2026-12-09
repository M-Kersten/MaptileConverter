"""Tests for ui/server.py: form to config, place names, the 3D view.

Versions and the build queue are in test_ui_server_builds.py.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from src.config import load_config
from tests.helpers import REPO_ROOT


class TestUIServer(unittest.TestCase):
    """The UI writes a config and shells out to pipeline.py, so the translation
    from form fields to config is the part worth pinning down."""

    def setUp(self):
        sys.path.insert(0, str(REPO_ROOT / "ui"))
        import server

        self.server = server

    def test_an_area_carries_the_settings_it_was_built_with(self):
        """Opnieuw bouwen puts the area back on the map with its detail. A
        model from before build records is known by what work/ says: the
        page's own runs leave work/<name>/ui_config.json, a command-line run
        nothing. A folder with no model in it is the start of one, and is not
        listed."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a", "b", "c"):
                (root / "output" / name).mkdir(parents=True)
                (root / "output" / name / "metadata.json").write_text("{}")
            (root / "work" / "a").mkdir(parents=True)
            (root / "work" / "a" / "ui_config.json").write_text(json.dumps(
                {"detail": "high", "export": {"collision": True}}))
            (root / "work" / "b").mkdir(parents=True)
            (root / "work" / "b" / "scene.json").write_text(json.dumps({"name": "b"}))
            (root / "output" / "half").mkdir(parents=True)
            (root / "output" / "half" / "aerial.png").write_bytes(b"")
            with mock.patch.object(self.server, "REPO_ROOT", root):
                by_name = {a["name"]: a["settings"] for a in self.server.list_areas()}
        self.assertEqual(by_name["a"], {"detail": "high", "collision": True})
        self.assertEqual(by_name["b"], {})
        self.assertEqual(by_name["c"], {})
        self.assertNotIn("half", by_name)

    def test_a_reopened_page_finds_the_running_build(self):
        job = self.server.Job("j1", "somewhere", {}, 60.0)
        job.status = "running"
        job.log("Step 3/15  buildings")
        self.server.register(job)
        try:
            listed = {j["id"]: j for j in self.server.list_jobs()}
        finally:
            with self.server.JOBS_LOCK:
                self.server.JOBS.pop("j1", None)
                self.server.JOBS_ORDER.remove("j1")
        self.assertEqual(listed["j1"]["name"], "somewhere")
        self.assertEqual(listed["j1"]["step"], 3)
        self.assertNotIn("lines", listed["j1"], "the job list should not carry whole logs")

    def test_form_payload_becomes_a_loadable_config(self):
        payload = {
            "name": "somewhere",
            "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
            "size_px": 2048,
            "terrain_grid_m": 4.0,
            "facade_variants": 4,
            "clip_mode": "intersect",
        }
        config = self.server.build_config(payload)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            loaded = load_config(path)

        self.assertEqual(loaded.name, "somewhere")
        self.assertEqual(loaded.bbox.width, 1000.0)
        self.assertEqual(loaded.aerial["size_px"], 2048)
        self.assertEqual(loaded.terrain["grid_m"], 4.0)
        self.assertEqual(loaded.facade["variants"], 4)
        self.assertEqual(loaded.buildings["clip_mode"], "intersect")
    def test_defaults_apply_when_the_form_omits_fields(self):
        config = self.server.build_config(
            {
                "name": "bare",
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
            }
        )
        self.assertEqual(config["detail"], "standard")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            loaded = load_config(path)
        # Standard: 25 cm a pixel over a kilometre, a 2 m ground grid.
        self.assertEqual(loaded.aerial["size_px"], 4000)
        self.assertEqual(loaded.terrain["grid_m"], 2.0)
        self.assertEqual(loaded.terrain["ahn_model"], "DTM")
        self.assertEqual(loaded.buildings["lod"], "2.2")

    def test_the_collision_toggle_reaches_a_loadable_config(self):
        """The checkbox has to survive the whole trip: form payload, config
        file, `load_config`, and on into scene.json."""
        payload = {
            "name": "sim",
            "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
            "collision": True,
            "collision_tree_crowns": False,
            "collision_thickness_m": 0.45,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(self.server.build_config(payload)))
            loaded = load_config(path)
        self.assertTrue(loaded.export["collision"])
        self.assertFalse(loaded.export["collision_tree_crowns"])
        self.assertEqual(loaded.barriers["collision_thickness_m"], 0.45)

    def test_the_facade_variety_picker_reaches_the_config(self):
        """The form asks how many buildings may share a wall, because that is
        the question someone can answer; how many textures that costs depends
        on what is in the area."""
        payload = {
            "name": "street",
            "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
            "facade_variants": 5,
            "facade_buildings_per_look": 40,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(self.server.build_config(payload)))
            loaded = load_config(path)
        self.assertEqual(loaded.facade["buildings_per_look"], 40)
        self.assertEqual(loaded.facade["looks_per_era"], 12)
        self.assertEqual(loaded.facade["variants"], 5)

    def test_turning_the_variety_off_reaches_the_config(self):
        """The one choice a budget-shaped control could silently overrule."""
        config = self.server.build_config(
            {
                "name": "flat",
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
                "facade_buildings_per_look": 0,
            }
        )
        self.assertEqual(config["facade"]["looks_per_era"], 1)

    def test_the_older_form_field_still_works(self):
        config = self.server.build_config(
            {
                "name": "old",
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
                "facade_looks_per_era": 3,
            }
        )
        self.assertEqual(config["facade"]["looks_per_era"], 3)

    def test_collision_is_off_when_the_form_does_not_ask(self):
        config = self.server.build_config(
            {
                "name": "bare",
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
            }
        )
        self.assertFalse(config["export"]["collision"])
        loaded = self._load(config)
        self.assertTrue(loaded.export["collision_tree_crowns"])
        self.assertEqual(loaded.barriers["collision_thickness_m"], 0.30)

    def _load(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            return load_config(path)

    def test_a_detail_level_sets_photo_ground_and_walls(self):
        from src.config import DETAIL_PRESETS

        for level, preset in DETAIL_PRESETS.items():
            loaded = self._load(self.server.build_config({
                "name": "lvl", "detail": level,
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
            }))
            self.assertEqual(loaded.terrain["grid_m"], preset["grid_m"], level)
            self.assertEqual(loaded.facade["texture_px"], preset["facade_px"], level)
            # Ground resolution, so the pixel count follows the area.
            want = int(round(1000 / (preset["aerial_cm"] / 100) / 4)) * 4
            self.assertEqual(loaded.aerial["size_px"], want, level)

    def test_area_summary_is_none_for_unknown_area(self):
        self.assertIsNone(self.server.area_summary("no_such_area_xyz"))

    def test_quality_fields_reach_the_config(self):
        config = self.server.build_config(
            {
                "name": "q",
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
                "size_px": 12288,
                "terrain_grid_m": 1.0,
                "facade_texture_px": 2048,
                "facade_normal_map": False,
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            loaded = load_config(path)

        self.assertEqual(loaded.aerial["size_px"], 12288)
        self.assertEqual(loaded.terrain["grid_m"], 1.0)
        self.assertEqual(loaded.facade["texture_px"], 2048)
        self.assertFalse(loaded.facade["normal_map"])

    def test_estimate_grows_with_area_pixels_and_features(self):
        estimate = self.server.estimate_seconds
        small = {"bbox": {"xmin": 0, "ymin": 0, "xmax": 500, "ymax": 500}, "size_px": 2048}
        large = {"bbox": {"xmin": 0, "ymin": 0, "xmax": 1000, "ymax": 1000}, "size_px": 2048}
        self.assertGreater(estimate(large)["seconds"], estimate(small)["seconds"])

        coarse = dict(large, size_px=2048)
        fine = dict(large, size_px=8192)
        self.assertGreater(estimate(fine)["seconds"], estimate(coarse)["seconds"])

        # Turning a source off has to make the estimate smaller.
        for flag in ("trees", "furniture", "usage", "water"):
            self.assertLess(
                estimate({**large, flag: False, "land_cover": flag != "water"})["seconds"],
                estimate(large)["seconds"],
                f"disabling {flag} did not reduce the estimate",
            )

    def test_estimate_matches_measured_runs(self):
        """Calibrated against real runs over Utrecht; keep it honest."""
        estimate = self.server.estimate_seconds

        def seconds(side, px, **kw):
            payload = {
                "bbox": {"xmin": 0, "ymin": 0, "xmax": side, "ymax": side},
                "size_px": px,
            }
            payload.update(kw)
            return estimate(payload)["seconds"]

        # The Utrecht runs predate the terrain mesh stage, so its own measured
        # cost -- 48 s a square kilometre over Bronbeek -- is added to them.
        mesh = 48.0
        # And the roof page: 16 s measured over the Utrecht Dom quarter square
        # kilometre, 30 s over the square kilometre of config.json, where the
        # 48 Mpx budget caps it; both when the page was still de-shadowed.
        roofs_km, roofs_quarter = 30.0, 16.0
        # And the lights and road markings stage, as the server estimates it
        # (2 s + 8 s a square kilometre): not measured since the signs left it.
        traffic_km, traffic_quarter = 10.0, 4.0
        measured = [
            (seconds(1000, 4096), 218 + mesh + roofs_km + traffic_km),
            (seconds(500, 2048), 75 + mesh / 4 + roofs_quarter + traffic_quarter),
        ]
        for predicted, actual in measured:
            self.assertLess(
                abs(predicted - actual) / actual,
                0.30,
                f"estimate {predicted:.0f}s is more than 30% off the measured {actual}s",
            )

    def test_speed_factor_is_bounded(self):
        speed, samples = self.server.measured_speed_factor()
        self.assertGreaterEqual(speed, 0.25)
        self.assertLessEqual(speed, 4.0)
        self.assertGreaterEqual(samples, 0)

    def test_progress_follows_the_step_headers(self):
        """The pipeline already prints its stages; progress reads those."""
        job = self.server.Job("id", "area", {}, estimate=100.0)
        job.status = "running"

        job.log("12:00:00 INFO pipeline | Step 3/10  ground surfaces (BGT water)")
        # The bar is time spent against time needed, so give it some time.
        job.started -= 5
        snapshot = job.snapshot(0)
        self.assertEqual(snapshot["step"], 3)
        self.assertEqual(snapshot["total_steps"], 10)
        self.assertEqual(snapshot["stage"], "ground surfaces (BGT water)")
        self.assertGreater(snapshot["fraction"], 0.0)
        self.assertLess(snapshot["fraction"], 1.0)

        job.status = "done"
        job.finished = job.started + 42
        self.assertEqual(job.snapshot(0)["fraction"], 1.0)

    def test_progress_is_weighted_by_how_long_stages_take_here(self):
        """A stage that took half of earlier runs fills half the bar; the bar
        moves through a stage with the clock, slows when the stage runs
        over, and never goes back."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(3):
                (root / "work" / f"r{i}").mkdir(parents=True)
                (root / "work" / f"r{i}" / "timings.json").write_text(json.dumps({
                    "total_seconds": 100.0, "completed": True,
                    "stages": [{"name": "terrain", "seconds": 10.0},
                               {"name": "facade textures", "seconds": 50.0},
                               {"name": "railways", "seconds": 1.0},
                               {"name": "Blender", "seconds": 39.0}],
                }))
            with mock.patch.object(self.server, "REPO_ROOT", root):
                history = self.server.stage_history(max_age=0)
                self.assertEqual(history["stages"]["facade textures"], (50.0, 1 / 3))
                self.assertEqual(history["total"], 100.0)

                job = self.server.Job("id", "area", {}, estimate=100.0)
                job.status = "running"
                job.log("Step 2/4  facade textures")
                job.started -= 10  # ten seconds of terrain, say
                self.assertAlmostEqual(job.snapshot(0)["fraction"], 0.1, places=2)
                job.started -= 25
                job.stage_started -= 25  # half way through, by the clock
                snap = job.snapshot(0)
                self.assertAlmostEqual(snap["fraction"], 0.35, places=2)
                self.assertAlmostEqual(snap["remaining"], 65.0, delta=1.0)
                job.started -= 500
                job.stage_started -= 500  # far over: slows, never reaches the end
                late = job.snapshot(0)["fraction"]
                self.assertGreater(late, 0.35)
                self.assertLess(late, 0.99)
                job.log("Step 3/4  railways")
                self.assertGreaterEqual(job.snapshot(0)["fraction"], late)
            self.server.stage_history(max_age=0)

    def test_progress_stays_indeterminate_before_the_first_stage(self):
        job = self.server.Job("id", "area", {}, estimate=100.0)
        job.status = "starting"
        snapshot = job.snapshot(0)
        self.assertEqual(snapshot["total_steps"], 0)
        self.assertEqual(snapshot["fraction"], 0.0)

    def test_oversampling_past_the_source_only_warns(self):
        """Asking for more than the source holds is allowed, but flagged."""
        config = self.server.build_config(
            {
                "name": "q",
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
                "size_px": 16384,     # finer than the 8 cm ortho
                "terrain_grid_m": 0.25,  # finer than the 0.5 m DTM
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            with self.assertLogs("src.config", level="WARNING") as captured:
                loaded = load_config(path)

        messages = " ".join(captured.output)
        self.assertIn("finer than the 8 cm source", messages)
        self.assertIn("finer than the 0.50 m AHN source", messages)
        self.assertEqual(loaded.terrain["grid_m"], 0.25)
        self.assertEqual(loaded.aerial["size_px"], 16384)


class TestGeocodeTerm(unittest.TestCase):
    """What the place search asks PDOK, for what a person types."""

    def test_a_postcode_with_a_space_is_closed_up(self):
        from ui.server import geocode_term

        self.assertEqual(geocode_term("3011 AA"), "3011AA*")
        self.assertEqual(geocode_term("3011 aa Rotterdam"), "3011AA Rotterdam*")

    def test_a_search_box_searches_by_prefix(self):
        from ui.server import geocode_term

        self.assertEqual(geocode_term("Domplein Utrecht"), "Domplein Utrecht*")
        self.assertEqual(geocode_term("Dom*"), "Dom*")
        self.assertEqual(geocode_term('"Domplein"'), '"Domplein"')

    def test_house_numbers_are_left_alone(self):
        from ui.server import geocode_term

        self.assertEqual(geocode_term("Coolsingel 40"), "Coolsingel 40*")


class TestUIViewer(unittest.TestCase):
    """The server's side of the 3D view: when a view shows the saved model,
    when it is written again, and the routes that hand it to the page."""

    def setUp(self):
        from unittest import mock

        sys.path.insert(0, str(REPO_ROOT / "ui"))
        import server

        self.server = server
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patches = [mock.patch.object(server, "REPO_ROOT", self.root),
                        mock.patch.object(server, "prepare_view")]
        for patch in self.patches:
            patch.start()
        self.prepare = server.prepare_view
        with server.VIEWER_LOCK:
            server.VIEWER_PREP.clear()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        with self.server.VIEWER_LOCK:
            self.server.VIEWER_PREP.clear()
        self.tmp.cleanup()

    def _area(self, name="area", *, blend=b"model", view=True, stamp=None):
        out = self.root / "output" / name
        out.mkdir(parents=True)
        if blend is not None:
            (out / "model.blend").write_bytes(blend)
        if view:
            work = self.root / "work" / name
            work.mkdir(parents=True)
            (work / "viewer.glb").write_bytes(b"glTF")
            st = (out / "model.blend").stat() if blend is not None else None
            record = {"format": self.server.VIEWER_FORMAT, "triangles": 12, "objects": 1, "layers": 1}
            if st is not None:
                record.update(source="model.blend", source_size=st.st_size, source_mtime_ns=st.st_mtime_ns)
            record.update(stamp or {})
            (work / "viewer.json").write_text(json.dumps(record))
        return out

    def test_a_view_of_the_saved_model_is_ready(self):
        self._area()
        state = self.server.viewer_state("area")
        self.assertEqual(state["state"], "ready")
        self.assertTrue(state["url"].startswith("/viewer/area/viewer.glb?v="))
        self.assertEqual(state["textures"], "/output/area/")
        self.assertFalse(state["stale"])
        self.prepare.assert_not_called()

    def test_saving_the_model_again_writes_the_view_again(self):
        """An edit saved in Blender is what the next view shows."""
        out = self._area()
        (out / "model.blend").write_bytes(b"edited and saved")
        self.assertEqual(self.server.viewer_state("area", start=False)["state"], "absent")
        self.assertEqual(self.server.viewer_state("area")["state"], "preparing")
        self.assertEqual(self.server.viewer_state("area")["state"], "preparing")

    def test_a_view_in_an_older_layout_is_written_again(self):
        self._area(stamp={"format": self.server.VIEWER_FORMAT - 1})
        self.assertEqual(self.server.viewer_state("area")["state"], "preparing")

    def test_a_model_never_viewed_gets_its_view_written(self):
        self._area(view=False)
        self.assertEqual(self.server.viewer_state("area")["state"], "preparing")

    def test_a_model_without_a_blend_has_no_view(self):
        self._area(blend=None, view=False)
        self.assertEqual(self.server.viewer_state("area")["state"], "unavailable")
        self.assertEqual(self.server.viewer_state("no_such_area")["state"], "unavailable")
        self.prepare.assert_not_called()

    def test_a_failure_stands_until_a_retry(self):
        """Not tried again on every poll: a .blend Blender cannot open would
        start Blender once a second for as long as the page stays open."""
        out = self._area(view=False)
        st = (out / "model.blend").stat()
        with self.server.VIEWER_LOCK:
            self.server.VIEWER_PREP["area"] = {"status": "failed", "error": "RuntimeError: no",
                                               "key": (st.st_size, st.st_mtime_ns)}
        self.assertEqual(self.server.viewer_state("area"), {"state": "failed", "error": "RuntimeError: no"})
        self.assertEqual(self.server.viewer_state("area", retry=True)["state"], "preparing")

    def test_an_area_being_built_waits_for_its_build(self):
        """The build writes the view itself; until then the old one will do."""
        job = self.server.Job("view-test", "area", {}, 60.0)
        job.status = "running"
        self.server.register(job)
        try:
            self._area(view=False)
            self.assertEqual(self.server.viewer_state("area")["state"], "building")
            # A view of an earlier save, which the stamp does not match.
            work = self.root / "work" / "area"
            work.mkdir(parents=True)
            (work / "viewer.glb").write_bytes(b"glTF")
            (work / "viewer.json").write_text(json.dumps({"format": self.server.VIEWER_FORMAT}))
            state = self.server.viewer_state("area")
            self.assertEqual(state["state"], "ready")
            self.assertTrue(state["stale"])
        finally:
            with self.server.JOBS_LOCK:
                self.server.JOBS.pop("view-test", None)
                self.server.JOBS_ORDER.remove("view-test")
        self.prepare.assert_not_called()

    def test_a_name_is_one_folder_and_no_more(self):
        ok = self.server.area_name_ok
        for good in ("utrecht_dom", "a.b-c", "Hoek_van_Holland"):
            self.assertTrue(ok(good), good)
        for bad in ("", ".", "..", "a/b", "../output", "a b", "a\\b"):
            self.assertFalse(ok(bad), bad)

    def test_the_line_shown_is_the_one_saying_what_failed(self):
        stderr = ("[viewer] FAILED\nTraceback (most recent call last):\n  File \"x.py\", line 3\n"
                  "RuntimeError: Error: File format is not supported\n")
        self.assertEqual(self.server._error_line(stderr), "RuntimeError: Error: File format is not supported")
        self.assertEqual(self.server._error_line(""), "")

    def test_the_routes_hand_over_the_view_and_nothing_else(self):
        """The view comes from work/, which holds much more than the view:
        only the one file is served from there."""
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer

        self._area()
        (self.root / "work" / "area" / "ui_config.json").write_text("{}")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), self.server.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def get(path, headers=None):
            request = urllib.request.Request(base + path, headers=headers or {})
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    return response.status, response.headers, response.read()
            except urllib.error.HTTPError as error:
                return error.code, error.headers, error.read()

        try:
            status, headers, body = get("/viewer.js")
            self.assertEqual(status, 200)
            self.assertTrue(headers["Content-Type"].startswith("text/javascript"))
            self.assertIn(b"export class Viewer", body)

            status, headers, body = get("/viewer/area/viewer.glb")
            self.assertEqual((status, body), (200, b"glTF"))
            self.assertEqual(headers["Content-Type"], "model/gltf-binary")
            # Opened again: "not modified" instead of the whole file.
            status, _, _ = get("/viewer/area/viewer.glb", {"If-Modified-Since": headers["Last-Modified"]})
            self.assertEqual(status, 304)

            for path in ("/viewer/area/ui_config.json", "/viewer/area/viewer.json",
                         "/viewer/..%2Foutput%2Farea/viewer.glb", "/viewer/area"):
                self.assertEqual(get(path)[0], 404, path)
            self.assertEqual(get("/api/viewer?name=..")[0], 400)
            status, _, body = get("/api/viewer?name=area")
            self.assertEqual(json.loads(body)["state"], "ready")
        finally:
            httpd.shutdown()
            httpd.server_close()
