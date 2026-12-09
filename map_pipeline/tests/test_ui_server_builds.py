"""Tests for ui/server.py: the versions of a model and the build queue."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

from src.config import load_config
from tests.helpers import REPO_ROOT


class TestUIVersions(unittest.TestCase):
    """output/<name>/ is always the newest build that finished; the ones it
    replaced wait in versies/<name>/, the last three of them."""

    def setUp(self):
        from unittest import mock

        sys.path.insert(0, str(REPO_ROOT / "ui"))
        import server

        self.server = server
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        patch = mock.patch.object(server, "REPO_ROOT", self.root)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)

    def model(self, folder: Path, marker: str, built: str | None = None) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.fbx").write_text(marker)
        (folder / "metadata.json").write_text("{}")
        if built:
            (folder / self.server.BUILD_RECORD).write_text(json.dumps({"built": built}))
        return folder

    def job(self, name: str, returncode: int, status: str = "running"):
        job = self.server.Job("j-" + name, name, {"bbox": {}}, 10.0,
                              payload={"name": name, "title": "Maliebaan, Utrecht",
                                       "bbox": {}, "detail": "standard", "sources": ["trees"]})
        job.status = status
        job.started = time.time() - 5
        job.finished = time.time()
        job.returncode = returncode
        return job

    def test_a_good_build_moves_in_and_the_old_one_is_kept(self):
        self.model(self.root / "output" / "a", "old", built="2026-01-02T10:30:00+00:00")
        self.model(self.server.staging_dir("a"), "new")
        job = self.job("a", 0)
        self.server.finish_staged(job)

        self.assertEqual(job.status, "done")
        out = self.root / "output" / "a"
        self.assertEqual((out / "model.fbx").read_text(), "new")
        record = self.server.read_record(out)
        self.assertEqual(record["title"], "Maliebaan, Utrecht")
        self.assertEqual(record["settings"], {"detail": "standard", "sources": ["trees"]})
        self.assertFalse(self.server.staging_dir("a").exists())
        kept = list((self.root / "versies" / "a").iterdir())
        self.assertEqual(len(kept), 1)
        self.assertEqual((kept[0] / "model.fbx").read_text(), "old")
        # Named for when that build was made, in local time.
        self.assertTrue(kept[0].name.startswith("2026-01-02_"))

    def test_the_first_build_of_a_place_keeps_no_history(self):
        self.model(self.server.staging_dir("a"), "new")
        self.server.finish_staged(self.job("a", 0))
        self.assertEqual((self.root / "output" / "a" / "model.fbx").read_text(), "new")
        self.assertFalse((self.root / "versies" / "a").exists())

    def test_only_the_last_three_builds_are_kept(self):
        for day in range(1, 6):
            self.model(self.root / "versies" / "a" / f"2026-01-0{day}_1200", str(day))
        removed = self.server.prune_versions("a")
        self.assertEqual(removed, ["2026-01-01_1200", "2026-01-02_1200"])
        left = sorted(p.name for p in (self.root / "versies" / "a").iterdir())
        self.assertEqual(left, ["2026-01-03_1200", "2026-01-04_1200", "2026-01-05_1200"])

    def test_a_failed_build_leaves_the_model_alone(self):
        self.model(self.root / "output" / "a", "old")
        staged = self.server.staging_dir("a")
        staged.mkdir(parents=True)
        (staged / "aerial.png").write_bytes(b"")  # got no further
        job = self.job("a", 1)
        self.server.finish_staged(job)
        self.assertEqual(job.status, "failed")
        self.assertEqual((self.root / "output" / "a" / "model.fbx").read_text(), "old")
        self.assertFalse(staged.exists())
        self.assertIsNone(self.server.pending_review("a"))

    def test_a_stopped_build_is_thrown_away(self):
        self.model(self.server.staging_dir("a"), "new")
        self.server.finish_staged(self.job("a", 1, status="cancelled"))
        self.assertFalse(self.server.staging_dir("a").exists())
        self.assertFalse((self.root / "output" / "a").exists())

    def test_a_whole_model_with_failed_checks_waits_to_be_looked_at(self):
        self.model(self.root / "output" / "a", "old")
        self.model(self.server.staging_dir("a"), "new")
        (self.root / "work" / "a" / "validation.json").write_text(json.dumps({
            "ok": False, "passed": 1, "failed": 1, "warned": 0,
            "checks": [{"name": "fbx reimport", "passed": False, "severity": "error",
                        "detail": "3 objects missing"}],
        }))
        job = self.job("a", 1)
        self.server.finish_staged(job)
        self.assertEqual(job.status, "failed")
        review = self.server.pending_review("a")
        self.assertEqual(review["reason"], "checks")
        self.assertEqual(review["failed"], [{"name": "fbx reimport", "detail": "3 objects missing"}])
        # Still the old model, until the user says otherwise.
        self.assertEqual((self.root / "output" / "a" / "model.fbx").read_text(), "old")

        self.assertIsNone(self.server.accept_review("a"))
        self.assertEqual((self.root / "output" / "a" / "model.fbx").read_text(), "new")
        self.assertIsNone(self.server.pending_review("a"))
        self.assertNotIn("review", self.server.read_record(self.root / "output" / "a"))
        self.assertEqual(len(list((self.root / "versies" / "a").iterdir())), 1)

    def test_a_held_build_can_be_thrown_away(self):
        staged = self.model(self.server.staging_dir("a"), "new")
        (staged / self.server.BUILD_RECORD).write_text(json.dumps({"review": {"reason": "checks"}}))
        self.assertIsNotNone(self.server.pending_review("a"))
        self.assertIsNone(self.server.discard_review("a"))
        self.assertFalse(staged.exists())
        self.assertEqual(self.server.discard_review("a")[0], 404)

    def test_an_older_build_can_be_put_back(self):
        self.model(self.root / "output" / "a", "now", built="2026-03-01T12:00:00+00:00")
        self.model(self.root / "versies" / "a" / "2026-02-01_1200", "then")
        self.assertIsNone(self.server.restore_version("a", "2026-02-01_1200"))
        self.assertEqual((self.root / "output" / "a" / "model.fbx").read_text(), "then")
        kept = {p.name: (p / "model.fbx").read_text()
                for p in (self.root / "versies" / "a").iterdir()}
        self.assertEqual(list(kept.values()), ["now"])
        self.assertTrue(next(iter(kept)).startswith("2026-03-01_"))

    def test_versions_are_listed_newest_first_with_their_size(self):
        self.model(self.root / "output" / "a", "now", built="2026-03-01T12:00:00+00:00")
        self.model(self.root / "versies" / "a" / "2026-01-01_1200", "x")
        self.model(self.root / "versies" / "a" / "2026-02-01_1200", "y")
        listed = self.server.list_versions("a")
        self.assertEqual([v["id"] for v in listed["versions"]], ["2026-02-01_1200", "2026-01-01_1200"])
        self.assertEqual(listed["current"]["built"], "2026-03-01T12:00:00+00:00")
        self.assertIn("size_mb", listed["current"])
        self.assertEqual(listed["keep"], 3)

    def test_a_kept_version_without_a_record_is_dated_by_its_folder(self):
        from datetime import datetime

        self.model(self.root / "versies" / "a" / "2026-01-05_0930", "x")
        listed = self.server.list_versions("a")["versions"][0]
        local = datetime.fromisoformat(listed["built"]).astimezone()
        self.assertEqual(local.strftime("%Y-%m-%d %H:%M"), "2026-01-05 09:30")

    def test_the_checks_shown_are_those_of_the_build_in_output(self):
        out = self.model(self.root / "output" / "a", "now")
        (out / self.server.BUILD_RECORD).write_text(json.dumps(
            {"built": "2026-03-01T12:00:00+00:00", "validation": {"ok": True, "checks": []}}))
        (self.root / "work" / "a").mkdir(parents=True)
        (self.root / "work" / "a" / "validation.json").write_text(json.dumps({"ok": False}))
        summary = self.server.area_summary("a")
        self.assertTrue(summary["validation"]["ok"])
        self.assertNotIn(self.server.BUILD_RECORD, [f["name"] for f in summary["files"]])

    def test_names_and_versions_stay_inside_their_folders(self):
        self.assertEqual(self.server.restore_version("a", "..")[0], 400)
        self.assertEqual(self.server.restore_version("..", "x")[0], 400)
        self.assertEqual(self.server.delete_version("a", "../../output")[0], 400)
        self.assertEqual(self.server.open_folder("a", "..")[0], 400)
        self.assertEqual(self.server.open_folder("a")[0], 404)
        self.assertEqual(self.server.restore_version("a", "2026-01-01_1200")[0], 404)

    def test_the_name_check_says_what_a_build_would_do(self):
        self.assertFalse(self.server.name_check("a b")["ok"])
        fresh = self.server.name_check("nieuw")
        self.assertTrue(fresh["ok"])
        self.assertFalse(fresh["exists"])
        out = self.model(self.root / "output" / "a", "now")
        (out / self.server.BUILD_RECORD).write_text(json.dumps({"title": "Maliebaan, Utrecht"}))
        self.model(self.root / "versies" / "a" / "2026-01-01_1200", "x")
        known = self.server.name_check("a")
        self.assertTrue(known["exists"])
        self.assertEqual(known["title"], "Maliebaan, Utrecht")
        self.assertEqual(known["versions"], 1)

    def test_a_model_from_before_records_keeps_its_settings_into_the_history(self):
        """submit() notes what the model in output/ was built with before the
        new run's config overwrites work/ui_config.json."""
        self.model(self.root / "output" / "a", "old")
        (self.root / "work" / "a").mkdir(parents=True)
        (self.root / "work" / "a" / "ui_config.json").write_text(json.dumps({"detail": "high"}))
        self.server.remember_current_build("a")
        record = self.server.read_record(self.root / "output" / "a")
        self.assertEqual(record["settings"], {"detail": "high"})

    def test_deleting_a_place_removes_its_history_too(self):
        self.model(self.root / "output" / "a", "now")
        self.model(self.root / "versies" / "a" / "2026-01-01_1200", "x")
        self.assertIsNone(self.server.delete_area("a"))
        self.assertFalse((self.root / "versies" / "a").exists())


class TestBuildQueue(unittest.TestCase):
    """Runs wait their turn, survive the server stopping, and models can be
    removed and handed over whole. The pipeline itself is stood in for."""

    def setUp(self):
        import threading
        from unittest import mock

        sys.path.insert(0, str(REPO_ROOT / "ui"))
        import server

        self.server = server
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ran: list[str] = []
        self.busy = 0
        self.most = 0
        self.gate = threading.Event()
        self.gate.set()
        lock = threading.Lock()

        def fake_run(job):
            with lock:
                self.busy += 1
                self.most = max(self.most, self.busy)
            job.status = "running"
            self.gate.wait(10)
            time.sleep(0.05)
            with lock:
                self.ran.append(job.name)
                self.busy -= 1
            job.status = "done"
            job.finished = time.time()
            job.save()

        self.patches = [mock.patch.object(server, "REPO_ROOT", self.root),
                        mock.patch.object(server, "run_job", fake_run)]
        for patch in self.patches:
            patch.start()
        self.before = set(server.JOBS)

    def tearDown(self):
        self.gate.set()
        for job_id in set(self.server.JOBS) - self.before:
            job = self.server.JOBS[job_id]
            self._wait(lambda j=job: j.status in self.server.FINISHED)
        for patch in self.patches:
            patch.stop()
        with self.server.JOBS_LOCK:
            for job_id in set(self.server.JOBS) - self.before:
                self.server.JOBS.pop(job_id, None)
                if job_id in self.server.JOBS_ORDER:
                    self.server.JOBS_ORDER.remove(job_id)
        self.tmp.cleanup()

    @staticmethod
    def _wait(condition, seconds=10.0):
        end = time.time() + seconds
        while time.time() < end:
            if condition():
                return True
            time.sleep(0.02)
        return False

    def _job(self, name):
        bbox = {"xmin": 136000, "ymin": 455000, "xmax": 136500, "ymax": 455500}
        return self.server.Job(f"q-{name}", name, {"name": name, "bbox": bbox}, 60.0)

    def test_runs_wait_their_turn_one_at_a_time(self):
        jobs = [self._job(n) for n in ("first", "second", "third")]
        for job in jobs:
            self.server.submit(job)
        self.assertTrue(self._wait(lambda: len(self.ran) == 3))
        self.assertEqual(self.ran, ["first", "second", "third"])
        self.assertEqual(self.most, 1, "two builds ran at once")
        # Each kept its record beside its work files.
        record = json.loads((self.root / "work" / "second" / "run.json").read_text())
        self.assertEqual(record["status"], "done")

    def test_a_waiting_run_can_be_taken_out(self):
        self.gate.clear()
        running, waiting = self._job("running"), self._job("waiting")
        self.server.submit(running)
        self.assertTrue(self._wait(lambda: running.status == "running"))
        self.server.submit(waiting)
        self.assertEqual(self.server.active_job("waiting"), waiting)
        self.server.cancel(waiting)
        self.gate.set()
        self.assertTrue(self._wait(lambda: running.status == "done"))
        time.sleep(0.2)
        self.assertEqual(self.ran, ["running"])
        self.assertEqual(waiting.status, "cancelled")

    def test_a_restarted_server_finds_its_runs(self):
        """What was running is shown as interrupted, with its log; what was
        waiting is built."""
        for name, status in (("cut_off", "running"), ("next_up", "queued")):
            folder = self.root / "work" / name
            folder.mkdir(parents=True)
            (folder / "ui_config.json").write_text(json.dumps({"name": name, "bbox": {"xmin": 1}}))
            (folder / "run.json").write_text(json.dumps({
                "id": f"r-{name}", "name": name, "status": status, "queued_at": time.time(),
                "estimate": 60, "step": 4, "total_steps": 15}))
        (self.root / "work" / "cut_off" / "run.log").write_text("Step 4/15  buildings\n")
        self.assertEqual(self.server.restore_jobs(), 1)
        cut = self.server.JOBS["r-cut_off"]
        self.assertEqual(cut.status, "interrupted")
        self.assertIn("Step 4/15  buildings", cut.lines)
        self.assertEqual(cut.snapshot(0)["fraction"], 1.0)
        self.assertTrue(self._wait(lambda: self.ran == ["next_up"]))
        saved = json.loads((self.root / "work" / "cut_off" / "run.json").read_text())
        self.assertEqual(saved["status"], "interrupted")

    @unittest.skipUnless(os.name == "posix", "process groups are POSIX")
    def test_stopping_a_run_stops_what_it_started(self):
        """Blender runs as the pipeline's child: stopping the pipeline alone
        left Blender building on."""
        import subprocess

        pid_file = self.root / "grandchild.pid"
        script = (
            "import subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
            "time.sleep(60)\n"
        )
        process = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
        self.assertTrue(self._wait(lambda: pid_file.is_file() and pid_file.read_text().strip()))
        grandchild = int(pid_file.read_text())
        self.server.stop_process(process)
        self.assertIsNotNone(process.poll())

        def gone():
            try:
                os.kill(grandchild, 0)
            except ProcessLookupError:
                return True
            # Still a zombie until init reaps it: dead all the same.
            try:
                with open(f"/proc/{grandchild}/stat") as stat:
                    return stat.read().split(") ")[1].startswith("Z")
            except OSError:
                return True
            return False

        self.assertTrue(self._wait(gone, 5), "the grandchild outlived the stop")

    def test_a_server_that_stops_marks_its_run_interrupted(self):
        self.gate.clear()
        job = self._job("cut_short")
        self.server.submit(job)
        self.assertTrue(self._wait(lambda: job.status == "running"))
        self.server.stop_running()
        self.assertEqual(job.status, "interrupted")
        record = json.loads((self.root / "work" / "cut_short" / "run.json").read_text())
        self.assertEqual(record["status"], "interrupted")
        # The stand-in finishes by itself; give the record back its end.
        self.gate.set()

    def test_a_model_is_removed_with_its_work_files(self):
        for root in ("output", "work"):
            (self.root / root / "old_area").mkdir(parents=True)
            (self.root / root / "old_area" / "file.txt").write_text("x")
        self.assertIsNone(self.server.delete_area("old_area"))
        self.assertFalse((self.root / "output" / "old_area").exists())
        self.assertFalse((self.root / "work" / "old_area").exists())
        self.assertEqual(self.server.delete_area("old_area")[0], 404)
        self.assertEqual(self.server.delete_area("..")[0], 400)

    def test_a_model_being_built_is_not_removed(self):
        self.gate.clear()
        job = self._job("busy_area")
        (self.root / "output" / "busy_area").mkdir(parents=True)
        self.server.submit(job)
        self.assertEqual(self.server.delete_area("busy_area")[0], 409)
        self.assertTrue((self.root / "output" / "busy_area").is_dir())

    def test_a_model_zips_whole_with_pictures_stored(self):
        import io
        import zipfile

        folder = self.root / "output" / "zipped"
        (folder / "photo_checks").mkdir(parents=True)
        (folder / "model.fbx").write_bytes(b"FBX " * 1000)
        (folder / "aerial.png").write_bytes(b"\x89PNG" + bytes(500))
        (folder / "photo_checks" / "wall_1.png").write_bytes(b"\x89PNG")
        buffer = io.BytesIO()
        self.assertEqual(self.server.write_zip(folder, "zipped", buffer), 3)
        with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as archive:
            info = {i.filename: i for i in archive.infolist()}
            self.assertEqual(set(info), {"zipped/model.fbx", "zipped/aerial.png",
                                         "zipped/photo_checks/wall_1.png"})
            self.assertEqual(info["zipped/aerial.png"].compress_type, zipfile.ZIP_STORED)
            self.assertEqual(info["zipped/model.fbx"].compress_type, zipfile.ZIP_DEFLATED)
            self.assertEqual(archive.read("zipped/model.fbx"), b"FBX " * 1000)

    def test_the_unity_package_downloads_whole(self):
        """The ? dialog hands out the package as a zip: every script with its
        .meta, or Unity gives the components new ids on each machine."""
        import io
        import zipfile

        folder = REPO_ROOT / "unity" / self.server.UNITY_PACKAGE
        on_disk = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        buffer = io.BytesIO()
        self.assertEqual(self.server.write_zip(folder, self.server.UNITY_PACKAGE, buffer), len(on_disk))
        with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as archive:
            names = archive.namelist()
        self.assertTrue(all(n.startswith(f"{self.server.UNITY_PACKAGE}/") for n in names))
        inside = {n.split("/", 1)[1] for n in names}
        self.assertEqual(inside, on_disk)
        self.assertIn("package.json", inside)
        self.assertIn("Editor.meta", inside)
        for name in inside:
            if name.endswith(".cs"):
                self.assertIn(f"{name}.meta", inside)

    def test_a_name_of_dots_or_slashes_builds_nowhere(self):
        """".." passed the old character check and put a build in the project
        folder itself."""
        for name in ("..", ".", "a/b"):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "c.json"
                path.write_text(json.dumps({"name": name, "bbox": {
                    "crs": "EPSG:28992", "xmin": 136000, "ymin": 455000,
                    "xmax": 137000, "ymax": 456000}}))
                with self.assertRaises(ValueError, msg=name):
                    load_config(path)
