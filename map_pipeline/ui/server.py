#!/usr/bin/env python3
"""A small local web UI for the pipeline.

    python ui/server.py

Then open http://127.0.0.1:8765. Pick an area on the map, press Build, watch the
log, and collect the files.

Standard library only. The pipeline itself is run as a subprocess exactly the
way you would run it by hand, so the UI cannot drift away from the CLI: it
writes a config file and calls ``pipeline.py --config``.
"""

from __future__ import annotations

import argparse
import email.utils
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_DIR = REPO_ROOT / "ui"
sys.path.insert(0, str(REPO_ROOT))

GEOCODER = "https://api.pdok.nl/bzk/locatieserver/search/v3_1/free"


def geocode_term(term: str) -> str:
    """What to ask PDOK for what was typed.

    A postcode is written "3011 AA", but the locatieserver only knows
    "3011AA": with the space it matches "Aa en Hunze" instead. And a trailing
    wildcard turns its exact-match search into the prefix search a search box
    needs: plain "Domplein" matches less than "Domplein*". The dedicated
    suggest endpoint does prefix matching too but returns nothing for
    multi-word queries, and needs a second call to get coordinates.
    """
    term = re.sub(r"\b(\d{4})\s+([A-Za-z]{2})\b", lambda m: m[1] + m[2].upper(), term.strip())
    if term and not term.endswith(("*", '"')):
        term += "*"
    return term
TILE_BASE = (
    "https://service.pdok.nl/hwh/luchtfotorgb/wmts/v1_0/"
    "Actueel_orthoHR/EPSG:28992"
)

# Keep finished jobs around so a page reload can still show the result.
MAX_JOBS = 24

# The 3D view. Its file is written by blender/web_export.py into the area's
# work folder; FORMAT there and this number are held equal by a test, so a
# view written for an older page is written again rather than misread.
VIEWER_FORMAT = 3
VIEWER_FILE = "viewer.glb"
VIEWER_STAMP = "viewer.json"
# Writing a view from a saved model takes seconds; this only stops a Blender
# that hangs from holding the queue for ever.
VIEWER_TIMEOUT_S = 30 * 60

# Small in-memory tile cache for the fallback route, so panning back over
# somewhere you have already been costs nothing.
TILE_CACHE: dict[str, bytes] = {}
TILE_CACHE_MAX = 400
TILE_CACHE_LOCK = threading.Lock()


# Cost model for the run-time estimate. Each stage costs a constant, plus a
# rate per square kilometre, plus a rate per aerial megapixel. The numbers come
# from measured runs over Utrecht: a 1 km area at 4096 px takes about 220 s.
#
# These are only the starting point. `speed_factor` rescales the whole model
# from the timings of previous runs, so the estimate adapts to the machine it is
# actually on rather than to the one it was calibrated on.
STAGE_COSTS: dict[str, dict[str, float]] = {
    #                      constant  per km2  per megapixel
    "terrain":            {"c": 1.0, "a": 8.0,  "m": 0.0},
    # The ground's photo, plus the roofs' own (the "roof textures" stage).
    # Kept on this line because estimate_seconds only counts the stages it
    # lists as enabled, and the roofs are the same PDOK imagery. Measured over
    # the Utrecht Dom quarter square kilometre at Standard: 16 s for a 28.6 Mpx
    # roof page; over the square kilometre of config.json, capped at 48 Mpx,
    # 30 s. Both runs also took the shadows out of the page, which is gone, so
    # this errs long. Draft has no roof page, so this overestimates Draft by a
    # few per cent.
    "aerial":             {"c": 4.0, "a": 12.0, "m": 1.5},
    "surfaces":           {"c": 1.0, "a": 30.0, "m": 2.5},
    "usage":              {"c": 0.5, "a": 5.0,  "m": 0.0},
    "buildings":          {"c": 2.0, "a": 75.0, "m": 0.0},
    # The ground and its layers: measured for the terrain mesh it replaced,
    # 48 s over the built-up Bronbeek square kilometre.
    "terrain_mesh":       {"c": 1.0, "a": 48.0, "m": 0.0},
    # The canopy model was always fetched; finding trees in it rather than only
    # sampling it at the registered points costs about three seconds a square
    # kilometre, measured.
    "trees":              {"c": 1.0, "a": 26.0, "m": 0.0},
    # Seven BGT collections, and the national charging point file, five
    # megabytes whatever the area. 4 s over a 300 m square, measured.
    "furniture":          {"c": 3.0, "a": 6.0,  "m": 0.0},
    # One download per municipality a month (Utrecht is 18 MB), then the
    # faces: drawn in a second, or fetched from Commons at one a second the
    # first time an area needs them and from the cache after that.
    "signs":              {"c": 8.0, "a": 4.0,  "m": 0.0},
    # Lights, road paint and covers: BGT reads and the OpenStreetMap tiles
    # the street objects share. Not measured since the signs left it.
    "traffic":            {"c": 2.0, "a": 8.0,  "m": 0.0},
    # Five collections, and more features than any other BGT stage: 3013
    # separations over one square kilometre of Utrecht. Cheaper than that
    # sounds -- measured at 7.4 s for the demo square, fetch included -- because
    # a swept prism is a handful of quads and none of it needs triangulating.
    "barriers":           {"c": 0.5, "a": 7.0,  "m": 0.0},
    # One collection, and empty over most of a city.
    "rails":              {"c": 0.3, "a": 4.0,  "m": 0.0},
    # Two collections, plus the surface model when trees are off.
    "structures":         {"c": 0.5, "a": 6.0,  "m": 0.0},
    # Mapillary's search, then checking each photo against the model (at
    # most 250, a third of a second each), reading the walls, and baking the
    # textures. Over 300 m of central Arnhem the whole stage took about two
    # minutes with its photos cached; fetching full-size 360 photos for
    # textures the first time adds minutes on top, which no area can predict.
    "photos":             {"c": 60.0, "a": 240.0, "m": 0.0},
    "facade":             {"c": 1.0, "a": 0.0,  "m": 0.0},
    "scene":              {"c": 0.3, "a": 0.0,  "m": 0.0},
    "blender":            {"c": 2.0, "a": 8.0,  "m": 0.0},
    "validation":         {"c": 3.0, "a": 2.0,  "m": 0.3},
}

# Fixed overhead per run: interpreter start, capability documents, TLS setup.
BASE_OVERHEAD_S = 12.0


def estimate_seconds(payload: dict, speed: float = 1.0) -> dict:
    """Predict how long a run with these settings will take."""
    bbox = payload.get("bbox") or {}
    try:
        width = abs(float(bbox["xmax"]) - float(bbox["xmin"]))
        height = abs(float(bbox["ymax"]) - float(bbox["ymin"]))
    except (KeyError, TypeError, ValueError):
        width = height = 1000.0
    area_km2 = max(width * height / 1e6, 1e-6)
    megapixels = int(payload.get("size_px", 4096)) ** 2 / 1e6

    # Either a list of selected source ids, or one flag per source.
    if "sources" in payload:
        chosen = set(payload["sources"] or [])

        def on(source_id: str) -> bool:
            return source_id in chosen
    else:

        from src.sources import BY_ID

        def on(source_id: str) -> bool:
            source = BY_ID.get(source_id)
            return bool(payload.get(source_id, source.default_on if source else True))

    enabled = {
        "terrain": True,
        "aerial": True,
        "buildings": True,
        "terrain_mesh": True,
        "surfaces": on("water") or on("land_cover"),
        "usage": on("usage"),
        "trees": on("trees"),
        "furniture": on("furniture"),
        "signs": on("signs"),
        "traffic": (
            any(on(i) for i in ("markings", "signals", "covers"))
            if "sources" in payload
            else on("traffic")
        ),
        "barriers": on("barriers"),
        "rails": on("rails"),
        "structures": on("structures"),
        "photos": on("mapillary"),
        "facade": True,
        "scene": True,
        "blender": True,
        "validation": True,
    }

    breakdown: dict[str, float] = {}
    for stage, cost in STAGE_COSTS.items():
        if not enabled.get(stage):
            continue
        seconds = cost["c"] + cost["a"] * area_km2 + cost["m"] * megapixels
        breakdown[stage] = round(seconds * speed, 1)

    total = BASE_OVERHEAD_S * speed + sum(breakdown.values())
    return {
        "seconds": round(total, 1),
        "breakdown": breakdown,
        "area_km2": round(area_km2, 4),
        "megapixels": round(megapixels, 2),
        "speed_factor": round(speed, 3),
    }


def measured_speed_factor() -> tuple[float, int]:
    """Scale the model by how past runs on this machine actually went.

    One factor over the whole model rather than refitting every coefficient:
    with a handful of runs that is all the data supports, and it captures what
    actually differs between machines, which is how fast they are.
    """
    root = REPO_ROOT / "work"
    if not root.is_dir():
        return 1.0, 0

    ratios: list[float] = []
    for path in sorted(root.glob("*/timings.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            drivers = record["drivers"]
            actual = float(record["total_seconds"])
        except (OSError, ValueError, KeyError):
            continue
        if actual <= 0 or any(stage.get("failed") for stage in record.get("stages", [])):
            continue
        if drivers.get("skip_blender") or drivers.get("offline"):
            continue  # not a comparable run
        # Older records predate the flag; a run with no stages did no work,
        # which is what a preflight abort looks like.
        if not record.get("completed", bool(record.get("stages"))):
            continue

        # Rebuild the settings the model takes, from what the run recorded.
        side = (drivers["area_km2"] * 1e6) ** 0.5
        predicted = estimate_seconds(
            {
                "bbox": {"xmin": 0, "ymin": 0, "xmax": side, "ymax": side},
                "size_px": int(
                    drivers.get("aerial_size_px")
                    or round(drivers["aerial_megapixels"] ** 0.5 * 1000)
                ),
                "trees": drivers.get("trees", True),
                "water": drivers.get("surfaces", True),
                "land_cover": drivers.get("surfaces", True),
                "furniture": drivers.get("furniture", True),
                "signs": drivers.get("signs", True),
                # Runs from before this stage existed did not do it.
                "traffic": drivers.get("traffic", False),
                "barriers": drivers.get("barriers", True),
                "usage": drivers.get("usage", True),
            }
        )["seconds"]
        if predicted > 0:
            ratios.append(actual / predicted)

    if not ratios:
        return 1.0, 0
    ratios.sort()
    median = ratios[len(ratios) // 2]
    # Bounded so one odd run cannot make every estimate nonsense.
    return max(0.25, min(4.0, median)), len(ratios)


FINISHED = ("done", "failed", "cancelled", "interrupted")

# What earlier runs on this machine say about each stage, read again now and
# then, since every finished run adds to it.
_HISTORY: dict = {}
_HISTORY_READ = 0.0
_HISTORY_LOCK = threading.Lock()


def stage_history(max_age: float = 300.0) -> dict:
    """How long each stage took in the runs this machine finished, and where
    in a run it falls (0 first, 1 last); and how long a whole run took.

    The stages differ in cost by a factor of hundreds -- the street photos
    take minutes, the railways a second -- so counting steps makes a bar
    that races and then stalls. Durations carry over between runs where
    positions do not: which stages run, and their order, change with the
    layers chosen and with the pipeline itself. Medians, so one odd run does
    not move them.
    """
    global _HISTORY, _HISTORY_READ
    with _HISTORY_LOCK:
        if _HISTORY_READ and time.time() - _HISTORY_READ < max_age:
            return _HISTORY
        seconds: dict[str, list[float]] = {}
        ranks: dict[str, list[float]] = {}
        totals: list[float] = []
        for path in (REPO_ROOT / "work").glob("*/timings.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                total = float(record.get("total_seconds") or 0)
                stages = record.get("stages") or []
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            if not record.get("completed") or total <= 0 or not stages:
                continue
            if (record.get("drivers") or {}).get("offline"):
                continue
            if any(stage.get("failed") for stage in stages):
                continue
            totals.append(total)
            last = max(1, len(stages) - 1)
            for index, stage in enumerate(stages):
                secs = float(stage.get("seconds") or 0)
                name = str(stage.get("name"))
                seconds.setdefault(name, []).append(secs)
                ranks.setdefault(name, []).append(index / last)

        def median(values: list[float]) -> float:
            values = sorted(values)
            return values[len(values) // 2] if values else 0.0

        stages = {name: (median(seconds[name]), median(ranks[name])) for name in seconds}
        _HISTORY = {
            "stages": stages,
            "total": median(totals),
            "typical": median([secs for secs, _ in stages.values()]),
        }
        _HISTORY_READ = time.time()
        return _HISTORY


# How much of a run's log a restarted server reads back.
RESTORED_LOG_LINES = 5000


class Job:
    """One pipeline run.

    A run the page started is also kept on disk, in work/<name>/run.json and
    run.log, so a server started again finds it: one that was running is
    marked interrupted, one that was waiting in the queue is run.
    """

    def __init__(
        self, job_id: str, name: str, config: dict, estimate: float, *,
        payload: dict | None = None,
    ) -> None:
        self.id = job_id
        self.name = name
        self.config = config
        # What the page asked for, kept with the build it makes so the page
        # can show those settings again and build the same thing once more.
        self.payload = payload or {}
        self.estimate = estimate
        self.lines: list[str] = []
        # queued | starting | running | done | failed | cancelled | interrupted
        self.status = "starting"
        self.returncode: int | None = None
        self.queued_at = time.time()
        self.started = time.time()
        self.finished: float | None = None
        self.process: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.step = 0
        self.total_steps = 0
        self.stage = "starting"
        self.stage_started = time.time()
        # The stages finished so far, and how long each took.
        self.done_stages: list[tuple[str, float]] = []
        # The furthest the bar has gone: it never moves back.
        self.shown_fraction = 0.0
        # Set for runs the page started; a Job made in a test stays in memory.
        self.persist = False
        self._log_file = None

    @property
    def folder(self) -> Path:
        return REPO_ROOT / "work" / self.name

    def save(self) -> None:
        """Write the run's record beside its work files."""
        if not self.persist:
            return
        with self.lock:
            record = {
                "id": self.id, "name": self.name, "status": self.status,
                "returncode": self.returncode, "estimate": self.estimate,
                "queued_at": self.queued_at,
                "started": self.started, "finished": self.finished,
                "step": self.step, "total_steps": self.total_steps, "stage": self.stage,
            }
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            partial = self.folder / "run.json.part"
            partial.write_text(json.dumps(record, indent=2), encoding="utf-8")
            partial.replace(self.folder / "run.json")
        except OSError:
            pass

    def open_log(self) -> None:
        if self.persist:
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                self._log_file = (self.folder / "run.log").open("w", encoding="utf-8")
            except OSError:
                self._log_file = None

    def close_log(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def log(self, line: str) -> None:
        with self.lock:
            self.lines.append(line)
            step = self.step
            self._track_progress(line)
            changed = self.step != step
            if self._log_file is not None:
                try:
                    self._log_file.write(line + "\n")
                    self._log_file.flush()
                except OSError:
                    pass
        if changed:
            self.save()

    def _track_progress(self, line: str) -> None:
        """Follow the run by the step headers it already prints.

        The pipeline announces every stage as "Step N/M  name", so progress
        needs no extra protocol between the two.
        """
        match = re.search(r"Step (\d+)/(\d+)\s+(.+?)\s*$", line)
        if match:
            self._stage_done()
            self.step = int(match.group(1))
            self.total_steps = int(match.group(2))
            self.stage = match.group(3)
            self.stage_started = time.time()

    def _stage_done(self) -> None:
        if self.step:
            self.done_stages.append((self.stage, time.time() - self.stage_started))

    def _time_left(self, now: float, step: int, total_steps: int, stage: str,
                   stage_started: float, done: list[tuple[str, float]]) -> float | None:
        """Seconds this run still needs, by how long its stages take here.

        The stages ahead are the ones that come after this one in earlier
        runs, as many as the run still has. Their time is scaled to this run:
        a small square on draft goes faster than the big squares most of the
        history is, so the estimate's guess comes first, and what the stages
        done so far actually took takes over as they finish.
        """
        history = stage_history()
        stages = history.get("stages") or {}
        if not stages or not total_steps:
            return None
        typical = history["typical"] or 10.0
        prior = 1.0
        if self.estimate > 0 and history.get("total"):
            prior = min(4.0, max(0.05, self.estimate / history["total"]))
        measured = sum(secs for label, secs in done if label in stages)
        expected = sum(stages[label][0] for label, _ in done if label in stages)
        weight = 60.0  # seconds of history the guess counts as
        pace = (measured + prior * weight) / (expected + weight)

        known = stages.get(stage)
        current = (known[0] if known else typical) * pace
        rank = known[1] if known else step / total_steps
        seen = {label for label, _ in done} | {stage}
        ahead = sorted((r, secs) for label, (secs, r) in stages.items()
                       if label not in seen and r > rank)
        count = max(0, total_steps - step)
        later = sum(secs for _, secs in ahead[:count]) + max(0, count - len(ahead)) * typical
        # A stage running over its time still has a little left, so the bar
        # slows rather than stops.
        inside = now - stage_started
        return max(current - inside, 0.1 * current) + later * pace

    def snapshot(self, offset: int) -> dict:
        with self.lock:
            lines = self.lines[offset:]
            total = len(self.lines)
            step, total_steps, stage = self.step, self.total_steps, self.stage
            stage_started = self.stage_started
            done = list(self.done_stages)

        now = time.time()
        elapsed = (self.finished or now) - self.started
        if self.status == "queued":
            elapsed = 0.0
        left = None
        if self.status in FINISHED:
            fraction = 1.0
        elif total_steps:
            # Time spent against time spent plus time still needed: the bar
            # moves with the clock, at the pace this run's stages set.
            left = self._time_left(now, step, total_steps, stage, stage_started, done)
            fraction = (min(0.99, elapsed / (elapsed + left)) if left is not None and elapsed > 0
                        else min(0.99, step / (total_steps + 1)))
            fraction = self.shown_fraction = max(self.shown_fraction, fraction)
        else:
            fraction = 0.0

        remaining = None
        if self.status in ("running", "starting"):
            if left is not None:
                remaining = left
            elif self.estimate > 0:
                remaining = max(0.0, self.estimate - elapsed)

        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "title": self.payload.get("title") or None,
            "detail": self.config.get("detail"),
            "queued_at": self.queued_at,
            "returncode": self.returncode,
            "lines": lines,
            "offset": total,
            "elapsed": round(elapsed, 1),
            "step": step,
            "total_steps": total_steps,
            "stage": stage,
            "fraction": round(fraction, 4),
            "estimate": round(self.estimate, 1),
            "remaining": None if remaining is None else round(remaining, 1),
        }


JOBS: dict[str, Job] = {}
JOBS_ORDER: list[str] = []
JOBS_LOCK = threading.Lock()


def register(job: Job) -> None:
    with JOBS_LOCK:
        JOBS[job.id] = job
        JOBS_ORDER.append(job.id)
        # Forget the oldest finished runs; a waiting or running one stays.
        while len(JOBS_ORDER) > MAX_JOBS:
            old = next(
                (i for i in JOBS_ORDER if JOBS.get(i) is None or JOBS[i].status in FINISHED),
                None,
            )
            if old is None:
                break
            JOBS_ORDER.remove(old)
            JOBS.pop(old, None)


# The build queue: one run at a time, in the order they were asked for. Each
# build loads a whole model into memory and Blender, and two at once would
# only both go slower.
QUEUE: list[str] = []
QUEUE_LOCK = threading.Condition()
_WORKER: threading.Thread | None = None


def active_job(name: str) -> Job | None:
    """A run of this area that is waiting or going, if there is one."""
    with JOBS_LOCK:
        jobs = list(JOBS.values())
    return next(
        (j for j in jobs if j.name == name and j.status in ("queued", "starting", "running")), None
    )


def submit(job: Job) -> None:
    """Put a run in the queue; the worker starts it when its turn comes."""
    job.persist = True
    job.status = "queued"
    job.queued_at = time.time()
    job.folder.mkdir(parents=True, exist_ok=True)
    # The model in output/ may predate build records; note what it was built
    # with while work/ still says so, before this run's config replaces it.
    remember_current_build(job.name)
    (job.folder / "ui_config.json").write_text(json.dumps(job.config, indent=2), encoding="utf-8")
    (job.folder / "ui_payload.json").write_text(json.dumps(job.payload, indent=2), encoding="utf-8")
    register(job)
    job.save()
    with QUEUE_LOCK:
        QUEUE.append(job.id)
        QUEUE_LOCK.notify()
    ensure_worker()


def ensure_worker() -> None:
    global _WORKER
    with QUEUE_LOCK:
        if _WORKER is not None and _WORKER.is_alive():
            return
        _WORKER = threading.Thread(target=_work, name="build-queue", daemon=True)
        _WORKER.start()


def _work() -> None:
    while True:
        with QUEUE_LOCK:
            while not QUEUE:
                QUEUE_LOCK.wait()
            job_id = QUEUE.pop(0)
        job = JOBS.get(job_id)
        if job is None or job.status != "queued":
            continue
        try:
            run_job(job)
        except Exception as exc:  # noqa: BLE001 - one bad run must not stop the queue
            job.log(f"the run stopped: {type(exc).__name__}: {exc}")
            job.status = "failed"
            job.finished = time.time()
            job.save()


def cancel(job: Job) -> None:
    """Stop a run, or take it out of the queue before it starts."""
    with QUEUE_LOCK:
        waiting = job.id in QUEUE
        if waiting:
            QUEUE.remove(job.id)
    previous = job.status
    job.status = "cancelled"
    if waiting or previous == "queued":
        job.finished = time.time()
        job.save()
        return
    if job.process:
        stop_process(job.process)


def stop_process(process: subprocess.Popen) -> None:
    """Stop a pipeline and what it started.

    Blender runs as the pipeline's child, so stopping the pipeline alone
    would leave Blender building on, into the folder the next run of that
    area writes to. The pipeline runs in a process group of its own (see
    run_job), and the whole group is stopped.
    """
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False
            )
    except (ProcessLookupError, PermissionError, OSError):
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        process.kill()


def stop_running() -> None:
    """On the way out: stop the run that is building and mark it interrupted.

    The next server offers it again with *Opnieuw starten*; runs still
    waiting stay queued on disk and start by themselves.
    """
    with JOBS_LOCK:
        running = [job for job in JOBS.values() if job.status == "running"]
    for job in running:
        job.status = "interrupted"
        job.finished = time.time()
        job.save()
        if job.process:
            stop_process(job.process)


def restore_jobs() -> int:
    """Pick up the runs a previous server left on disk.

    A run that was going when the server stopped did not finish: its
    pipeline was the server's child and lost its output, so it is marked
    interrupted, with its log kept. A run still waiting is queued again.
    Returns how many were queued again.
    """
    records = []
    for path in sorted((REPO_ROOT / "work").glob("*/run.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and record.get("id") and record.get("name") == path.parent.name:
            records.append(record)
    records.sort(key=lambda r: r.get("queued_at") or 0)

    requeued = 0
    for record in records[-MAX_JOBS:]:
        if record["id"] in JOBS:
            continue
        folder = REPO_ROOT / "work" / record["name"]
        try:
            config = json.loads((folder / "ui_config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config = {}
        payload = _read_json(folder / "ui_payload.json") or {}
        job = Job(record["id"], record["name"], config, float(record.get("estimate") or 0),
                  payload=payload)
        job.persist = True
        for key in ("returncode", "queued_at", "started", "finished", "step", "total_steps", "stage"):
            if record.get(key) is not None:
                setattr(job, key, record[key])
        try:
            with (folder / "run.log").open(encoding="utf-8", errors="replace") as handle:
                job.lines = [line.rstrip("\n") for line in handle][-RESTORED_LOG_LINES:]
        except OSError:
            pass
        status = record.get("status", "failed")
        if status in ("starting", "running"):
            job.status = "interrupted"
            job.finished = job.finished or time.time()
            job.lines.append("interrupted: the server stopped while this model was being built")
        else:
            job.status = status
        register(job)
        if job.status == "queued":
            with QUEUE_LOCK:
                QUEUE.append(job.id)
                QUEUE_LOCK.notify()
            requeued += 1
        else:
            job.save()
    if requeued:
        ensure_worker()
    return requeued


# Payload keys a caller may still set one by one, and where each goes. The
# form sends a detail level instead; these are for scripts and older callers,
# and win over the level when present.
_OVERRIDES = {
    "size_px": ("aerial", "size_px", int),
    "terrain_grid_m": ("terrain", "grid_m", float),
    "facade_texture_px": ("facade", "texture_px", int),
    "facade_photo_textures": ("facade", "photo_textures", bool),
    "clip_mode": ("buildings", "clip_mode", str),
    "collision_tree_crowns": ("export", "collision_tree_crowns", bool),
    "collision_thickness_m": ("barriers", "collision_thickness_m", float),
}


def build_config(payload: dict) -> dict:
    """Turn the form payload into a pipeline config.

    The form sends an area, a detail level, the layers wanted and
    whether to add collision shapes. Everything else is the pipeline's default, which is
    the point: the settings that used to be sliders either follow from the
    detail level or have one right answer.
    """
    bbox = payload["bbox"]
    config: dict = {
        "name": payload["name"],
        "bbox": {
            "crs": "EPSG:28992",
            "xmin": float(bbox["xmin"]),
            "ymin": float(bbox["ymin"]),
            "xmax": float(bbox["xmax"]),
            "ymax": float(bbox["ymax"]),
        },
        # Resolved by load_config against DETAIL_PRESETS.
        "detail": str(payload.get("detail", "standard")),
        "export": {
            # Physics proxies for a simulation. Off by default: they add to the
            # FBX and most people want a picture.
            "collision": bool(payload.get("collision", False)),
        },
    }
    for key, (section, field, kind) in _OVERRIDES.items():
        if key in payload and payload[key] is not None:
            config.setdefault(section, {})[field] = kind(payload[key])

    # Optional sources come as a list of ids from the sources panel. Older
    # callers passing one flag per source still work.
    sys.path.insert(0, str(REPO_ROOT))
    from src.sources import SOURCES, apply_selection

    if "sources" in payload:
        selected = set(payload["sources"] or [])
    else:
        selected = {
            source.id
            for source in SOURCES
            if source.required or payload.get(source.id, source.default_on)
        }

    apply_selection(config, selected)

    # Photos dropped on the page for this area are used whenever there are
    # any; the Mapillary layer is a source of its own.
    from src.photo_folder import folder_for, photos_in

    name = str(payload.get("name", ""))
    if name and area_name_ok(name) and photos_in(folder_for(REPO_ROOT, name)):
        config.setdefault("photos", {})["folder"] = str(folder_for(REPO_ROOT, name))
    if payload.get("photo_textures") in ("own", "all", "off"):
        config.setdefault("photos", {})["textures"] = payload["photo_textures"]
    return config


def run_job(job: Job) -> None:
    """Write the config and drive pipeline.py, streaming its output."""
    work_root = REPO_ROOT / "work" / job.name
    work_root.mkdir(parents=True, exist_ok=True)
    config_path = work_root / "ui_config.json"
    config_path.write_text(json.dumps(job.config, indent=2), encoding="utf-8")

    # A clean folder for this build: it moves into output/ only if it succeeds.
    staged = staging_dir(job.name)
    if staged.exists():
        shutil.rmtree(staged, ignore_errors=True)
    command = [
        sys.executable, str(REPO_ROOT / "pipeline.py"), "--config", str(config_path),
        "--out", str(staged),
        # With street photos, the model beside a few of them in photo_checks/;
        # without, nothing.
        "--photo-checks",
    ]

    job.started = time.time()
    job.status = "running"
    job.open_log()
    job.log(f"$ {' '.join(command)}")
    job.save()

    try:
        process = subprocess.Popen(
            command,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            # A group of its own, so stopping the run stops Blender too, and
            # Ctrl+C on the server reaches the run only through stop_running.
            **({"start_new_session": True} if os.name == "posix"
               else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}),
        )
    except Exception as exc:  # noqa: BLE001 - surfaced in the UI
        job.log(f"failed to start pipeline: {exc}")
        job.status = "failed"
        job.finished = time.time()
        job.close_log()
        job.save()
        return

    job.process = process
    assert process.stdout is not None
    for line in process.stdout:
        job.log(line.rstrip("\n"))

    process.wait()
    job.returncode = process.returncode
    job.finished = time.time()

    if job.status in ("cancelled", "interrupted"):
        job.log(job.status)
    # Sets done or failed, and moves the build where it belongs.
    finish_staged(job)
    job.close_log()
    job.save()


def area_summary(name: str) -> dict | None:
    """Describe a finished area from what is on disk."""
    out_dir = REPO_ROOT / "output" / name
    if not is_model(out_dir):
        return None
    record = read_record(out_dir) or {}

    metadata = None
    metadata_path = out_dir / "metadata.json"
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metadata = None

    # The record holds the checks of this very build; work/ holds those of
    # the last run, which may be a newer one that was not used.
    validation = record.get("validation")
    validation_path = REPO_ROOT / "work" / name / "validation.json"
    if validation is None and not record and validation_path.is_file():
        try:
            validation = json.loads(validation_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            validation = None

    files = []
    for path in sorted(out_dir.iterdir()):
        if path.is_file() and not path.name.startswith("."):
            files.append(
                {
                    "name": path.name,
                    "size_mb": round(path.stat().st_size / 1e6, 2),
                    "url": f"/output/{name}/{path.name}",
                }
            )

    photo_checks = []
    checks_dir = out_dir / "photo_checks"
    if checks_dir.is_dir():
        for path in sorted(checks_dir.glob("*.jpg")):
            photo_checks.append(
                {"name": path.stem, "url": f"/output/{name}/photo_checks/{path.name}"}
            )

    root = versions_dir(name)
    return {
        "name": name,
        # The place as it was searched for; the name is a folder.
        "title": record.get("title"),
        # Where it is on this machine, to paste into Blender, Unity or Explorer.
        "path": str(out_dir.resolve()),
        "modified": datetime.fromtimestamp(
            out_dir.stat().st_mtime, tz=timezone.utc
        ).isoformat(timespec="seconds"),
        "built": _built_at(out_dir, record).isoformat(timespec="seconds"),
        "versions": sum(1 for p in root.iterdir() if p.is_dir()) if root.is_dir() else 0,
        "review": pending_review(name),
        "metadata": metadata,
        "validation": validation,
        "files": files,
        "photo_checks": photo_checks,
        "settings": area_settings(name),
        # Whether the 3D view can be opened, asked without starting anything:
        # "unavailable" is the one state where it cannot.
        "view": viewer_state(name, start=False)["state"],
    }


def area_settings(name: str) -> dict:
    """What an area was built with, so the page can build it again.

    A build the page made carries everything the form asked for in its
    record. Older ones are known only by what work/ says about the last run:
    the page's config. Whatever is not known is left out.
    """
    record = read_record(output_dir(name))
    if record and record.get("settings"):
        return dict(record["settings"])
    return legacy_settings(name)


def _settings_from(data: dict) -> dict:
    """The form's settings, read back from a pipeline config or scene."""
    settings: dict = {}
    if isinstance(data.get("detail"), str):
        settings["detail"] = data["detail"]
    export = data.get("export")
    if isinstance(export, dict) and "collision" in export:
        settings["collision"] = bool(export["collision"])
    return settings


def legacy_settings(name: str) -> dict:
    work = REPO_ROOT / "work" / name
    settings: dict = {}
    for source in ("ui_config.json",):
        data = _read_json(work / source)
        for key, value in _settings_from(data or {}).items():
            settings.setdefault(key, value)
    return settings


def list_jobs() -> list[dict]:
    """Every run this server knows of, newest first, without their logs.

    For a page opened, or reloaded, while a build is running: it picks the run
    up from here and follows it with `/api/job`.
    """
    with JOBS_LOCK:
        jobs = [JOBS[i] for i in reversed(JOBS_ORDER) if i in JOBS]
    out = []
    for job in jobs:
        snap = job.snapshot(10**9)
        snap.pop("lines", None)
        out.append(snap)
    return out


def list_areas() -> list[dict]:
    root = REPO_ROOT / "output"
    if not root.is_dir():
        return []
    areas = []
    for path in sorted(root.iterdir(), key=lambda p: -p.stat().st_mtime):
        if path.is_dir() and area_name_ok(path.name):
            summary = area_summary(path.name)
            if summary:
                areas.append(summary)
    return areas


# ---------------------------------------------------------------------------
# Versions.
#
# output/<name>/ always holds the newest build that finished. A run builds
# into work/<name>/_nieuw/ and is moved in only when it succeeds, so a build
# that fails or is stopped never leaves half a model where Blender and Unity
# look. The build it replaces moves to versies/<name>/<when it was built>/,
# outside output/, and the last KEEP_VERSIONS of those stay.
#
# Every build carries a record, a hidden file in its folder: when it was
# built, what with, and what the checks said. Hidden, so Unity does not
# import it and the file list does not show it.
# ---------------------------------------------------------------------------

VERSIONS = "versies"
KEEP_VERSIONS = 3
BUILD_RECORD = ".terreinlab-build.json"
STAGING = "_nieuw"
# Moves, restores and deletes of one area's builds, one at a time.
VERSIONS_LOCK = threading.Lock()
# Payload keys that say where and what, not how: kept beside the settings.
_NOT_SETTINGS = ("name", "bbox", "title")


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, data: dict) -> None:
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(data, indent=2), encoding="utf-8")
    partial.replace(path)


def output_dir(name: str) -> Path:
    return REPO_ROOT / "output" / name


def staging_dir(name: str) -> Path:
    return REPO_ROOT / "work" / name / STAGING


def versions_dir(name: str) -> Path:
    return REPO_ROOT / VERSIONS / name


def read_record(folder: Path) -> dict | None:
    return _read_json(folder / BUILD_RECORD)


def is_model(folder: Path) -> bool:
    """Whether a folder holds a model, not the start of one."""
    if not folder.is_dir():
        return False
    if (folder / BUILD_RECORD).is_file() or (folder / "metadata.json").is_file():
        return True
    return any(folder.glob("*.fbx")) or any(folder.glob("*.blend"))


def version_id_ok(version: str) -> bool:
    return area_name_ok(version) and not version.startswith(".")


def settings_from_payload(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if k not in _NOT_SETTINGS}


def _built_at(folder: Path, record: dict | None) -> datetime:
    """When the build in a folder was made: its record, else the name a kept
    version was given for it, else its files."""
    stamp = (record or {}).get("built")
    if isinstance(stamp, str):
        try:
            return datetime.fromisoformat(stamp)
        except ValueError:
            pass
    if folder.parent.parent.name == VERSIONS:
        try:
            named = datetime.strptime(folder.name[:15], "%Y-%m-%d_%H%M")
            return named.astimezone().astimezone(timezone.utc)
        except ValueError:
            pass
    probe = folder / "metadata.json"
    mtime = (probe if probe.is_file() else folder).stat().st_mtime
    return datetime.fromtimestamp(mtime, tz=timezone.utc)


def version_id(folder: Path) -> str:
    """A build's name in the history: the local time it was built."""
    return _built_at(folder, read_record(folder)).astimezone().strftime("%Y-%m-%d_%H%M")


def _free_slot(root: Path, wanted: str) -> Path:
    target, n = root / wanted, 2
    while target.exists():
        target, n = root / f"{wanted}-{n}", n + 1
    return target


def _move(source: Path, target: Path, tries: int = 8) -> None:
    """Rename a folder, waiting out the moment a file in it is open.

    On Windows a folder cannot be renamed while anything holds a file in it
    open: a virus scanner, the search indexer, or this server sending a
    texture to the 3D view. Those let go within a second or two.
    """
    for attempt in range(tries):
        try:
            os.rename(source, target)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.25 * (attempt + 1))


def _folder_bytes(folder: Path) -> int:
    total = 0
    for path in folder.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            pass
    return total


def remember_current_build(name: str, *, with_settings: bool = True) -> None:
    """Give the model in output/ a record if it was built without one.

    Models from before records existed are known only by what work/ still
    says about the last run, which is true only until the next run starts:
    `with_settings` is for the moment before that.
    """
    out = output_dir(name)
    if not is_model(out) or read_record(out):
        return
    validation = _read_json(REPO_ROOT / "work" / name / "validation.json")
    record = {
        "format": 1,
        "title": None,
        "built": _built_at(out, None).isoformat(timespec="seconds"),
        "settings": legacy_settings(name) if with_settings else {},
        "validation": validation if with_settings else None,
    }
    try:
        _write_json(out / BUILD_RECORD, record)
    except OSError:
        pass


def build_record(job: Job, **extra) -> dict:
    finished = job.finished or time.time()
    record = {
        "format": 1,
        "title": job.payload.get("title") or None,
        "built": datetime.fromtimestamp(finished, tz=timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(finished - job.started, 1),
        "job": job.id,
        "bbox": job.config.get("bbox"),
        "settings": settings_from_payload(job.payload) or _settings_from(job.config),
        "validation": _read_json(job.folder / "validation.json"),
    }
    record.update(extra)
    return record


def place_build(name: str, record: dict) -> Path | None:
    """Move the staged build into output/, and the one it replaces aside.

    Returns where the replaced build went, if there was one. If the new one
    cannot be moved in, the old one is put back and the error raised: the
    staged build stays where it was, to be placed again.
    """
    staged = staging_dir(name)
    record = {k: v for k, v in record.items() if k != "review"}
    with VERSIONS_LOCK, VIEWER_QUEUE:
        _write_json(staged / BUILD_RECORD, record)
        out = output_dir(name)
        out.parent.mkdir(parents=True, exist_ok=True)
        retired = None
        if out.is_dir():
            remember_current_build(name, with_settings=False)
            retired = _free_slot(versions_dir(name), version_id(out))
            retired.parent.mkdir(parents=True, exist_ok=True)
            _move(out, retired)
        try:
            _move(staged, out)
        except OSError:
            if retired is not None:
                _move(retired, out)
            raise
    prune_versions(name)
    return retired


def prune_versions(name: str, keep: int = KEEP_VERSIONS) -> list[str]:
    """Remove all but the newest `keep` old builds of an area."""
    root = versions_dir(name)
    if not root.is_dir():
        return []
    with VERSIONS_LOCK:
        old = sorted(p for p in root.iterdir() if p.is_dir())
        removed = []
        for folder in old[: max(0, len(old) - keep)]:
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(folder.name)
    return removed


def finish_staged(job: Job) -> None:
    """After a run: place its build, hold it for a look, or clear it away."""
    staged = staging_dir(job.name)
    if job.status == "cancelled":
        shutil.rmtree(staged, ignore_errors=True)
        return
    if job.status != "running" or not staged.is_dir():
        return  # interrupted: the next run starts the folder afresh

    complete = (
        is_model(staged)
        and (staged / str(job.config.get("export", {}).get("fbx_name", "model.fbx"))).is_file()
        and (staged / "metadata.json").is_file()
    )
    if job.returncode == 0:
        try:
            retired = place_build(job.name, build_record(job))
        except OSError as exc:
            job.status = "failed"
            job.log(f"the model was built but output/{job.name} is in use: {exc}")
            _hold(job, {"reason": "busy", "detail": str(exc)})
            return
        job.status = "done"
        if retired is not None:
            job.log(f"the previous model moved to versies/{job.name}/{retired.name}")
        job.log("finished")
        return

    job.status = "failed"
    job.log(f"pipeline exited with code {job.returncode}")
    validated = (job.folder / "validation.json").is_file() and (
        (job.folder / "validation.json").stat().st_mtime >= job.started
    )
    if complete and validated:
        # A whole model whose checks did not all pass: worth a look before
        # it is thrown away, and the user's call whether to use it.
        _hold(job, {"reason": "checks"})
        job.log("the model was built but not every check passed; it waits to be looked at")
    else:
        shutil.rmtree(staged, ignore_errors=True)


def _hold(job: Job, review: dict) -> None:
    try:
        _write_json(staging_dir(job.name) / BUILD_RECORD, build_record(job, review=review))
    except OSError:
        pass


def pending_review(name: str) -> dict | None:
    """A finished build waiting for the user to use it or throw it away."""
    staged = staging_dir(name)
    record = read_record(staged) if staged.is_dir() else None
    if not record or not record.get("review") or active_job(name):
        return None
    validation = record.get("validation") or {}
    failed = [
        {"name": c.get("name"), "detail": c.get("detail")}
        for c in validation.get("checks", [])
        if not c.get("passed") and c.get("severity") != "warning"
    ]
    return {
        "reason": record["review"].get("reason"),
        "built": record.get("built"),
        "title": record.get("title"),
        "settings": record.get("settings") or {},
        "failed": failed,
    }


def accept_review(name: str) -> tuple[int, str] | None:
    if not area_name_ok(name):
        return 400, "ongeldige naam"
    if active_job(name):
        return 409, "dit gebied wordt nu gebouwd"
    record = read_record(staging_dir(name))
    if not record or not record.get("review"):
        return 404, "er wacht geen nieuwe bouw"
    try:
        place_build(name, record)
    except OSError as exc:
        return 409, f"output/{name} is nog in gebruik. Sluit wat die map openhoudt en probeer opnieuw. ({exc})"
    return None


def discard_review(name: str) -> tuple[int, str] | None:
    if not area_name_ok(name):
        return 400, "ongeldige naam"
    if active_job(name):
        return 409, "dit gebied wordt nu gebouwd"
    staged = staging_dir(name)
    if not staged.is_dir():
        return 404, "er wacht geen nieuwe bouw"
    shutil.rmtree(staged, ignore_errors=True)
    return None


def describe_build(folder: Path, version: str | None = None) -> dict:
    record = read_record(folder) or {}
    validation = record.get("validation") or None
    checks = None
    if validation:
        checks = {k: validation.get(k) for k in ("ok", "passed", "failed", "warned")}
    return {
        "id": version,
        "title": record.get("title"),
        "built": _built_at(folder, record).isoformat(timespec="seconds"),
        "seconds": record.get("seconds"),
        "settings": record.get("settings") or {},
        "checks": checks,
        "size_mb": round(_folder_bytes(folder) / 1e6, 1),
    }


def list_versions(name: str) -> dict:
    """The model in output/ and the builds kept before it, newest first."""
    out = output_dir(name)
    current = describe_build(out) if is_model(out) else None
    older = []
    root = versions_dir(name)
    if root.is_dir():
        for folder in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
            older.append(describe_build(folder, folder.name))
    return {"name": name, "current": current, "versions": older, "keep": KEEP_VERSIONS}


def restore_version(name: str, version: str) -> tuple[int, str] | None:
    """Make an older build the current one; the current one joins the history."""
    if not area_name_ok(name) or not version_id_ok(version):
        return 400, "ongeldige naam"
    if active_job(name):
        return 409, "dit gebied wordt nu gebouwd; wacht tot het klaar is"
    source = versions_dir(name) / version
    if not source.is_dir():
        return 404, "die versie bestaat niet (meer)"
    if not VIEWER_QUEUE.acquire(timeout=2):
        return 409, "de 3D-weergave wordt net geschreven; probeer het zo opnieuw"
    try:
        with VERSIONS_LOCK:
            out = output_dir(name)
            retired = None
            if out.is_dir():
                remember_current_build(name, with_settings=False)
                retired = _free_slot(versions_dir(name), version_id(out))
                _move(out, retired)
            try:
                _move(source, out)
            except OSError:
                if retired is not None:
                    _move(retired, out)
                raise
    except OSError as exc:
        return 409, f"output/{name} is in gebruik. Sluit wat die map openhoudt en probeer opnieuw. ({exc})"
    finally:
        VIEWER_QUEUE.release()
    return None


def delete_version(name: str, version: str) -> tuple[int, str] | None:
    if not area_name_ok(name) or not version_id_ok(version):
        return 400, "ongeldige naam"
    folder = versions_dir(name) / version
    if folder.resolve().parent != versions_dir(name).resolve() or not folder.is_dir():
        return 404, "die versie bestaat niet (meer)"
    with VERSIONS_LOCK:
        shutil.rmtree(folder)
    return None


def open_folder(name: str, version: str | None = None) -> tuple[int, str] | None:
    """Show a model's folder in the file manager of the machine it is on.

    Only ever a model folder: output/<name>, or one kept version of it.
    """
    if not area_name_ok(name) or (version is not None and not version_id_ok(version)):
        return 400, "ongeldige naam"
    folder = versions_dir(name) / version if version else output_dir(name)
    if not folder.is_dir():
        return 404, "die map bestaat niet (meer)"
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(folder))  # noqa: S606 - a folder we named ourselves
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            subprocess.Popen(["xdg-open", str(folder)])
    except OSError as exc:
        return 500, f"kon de map niet openen: {exc}"
    return None


def name_check(name: str) -> dict:
    """What building under this name would do, asked while typing it."""
    if not area_name_ok(name):
        return {"ok": False, "reason": "alleen letters, cijfers, punt, streepje en liggend streepje"}
    out = output_dir(name)
    exists = is_model(out)
    record = read_record(out) if exists else None
    root = versions_dir(name)
    kept = sum(1 for p in root.iterdir() if p.is_dir()) if root.is_dir() else 0
    return {
        "ok": True,
        "exists": exists,
        "building": active_job(name) is not None,
        "title": (record or {}).get("title"),
        "versions": kept,
        "keep": KEEP_VERSIONS,
    }


# ---------------------------------------------------------------------------
# Removing a model, and handing one over whole.
# ---------------------------------------------------------------------------

# Already compressed: deflating them again costs time and saves nothing.
STORED_SUFFIXES = {".png", ".jpg", ".jpeg", ".blend", ".zip", ".glb"}
UNITY_PACKAGE = "com.terreinlab.importer"


def delete_area(name: str) -> tuple[int, str] | None:
    """Remove an area's model and its work files.

    Returns the HTTP status and why not, or None when it is gone.
    """
    if not area_name_ok(name):
        return 400, "ongeldige naam"
    if active_job(name):
        return 409, "dit model wordt gebouwd of staat in de wachtrij"
    with VIEWER_LOCK:
        if VIEWER_PREP.get(name, {}).get("status") == "running":
            return 409, "de 3D-weergave wordt net geschreven; probeer het zo opnieuw"
    removed = False
    for root in ("output", "work", VERSIONS):
        base = (REPO_ROOT / root).resolve()
        folder = (REPO_ROOT / root / name).resolve()
        if folder.parent != base or not folder.is_dir():
            continue
        shutil.rmtree(folder)
        removed = True
    with JOBS_LOCK:
        for job_id in [i for i in JOBS_ORDER if JOBS.get(i) and JOBS[i].name == name]:
            JOBS_ORDER.remove(job_id)
            JOBS.pop(job_id, None)
    with VIEWER_LOCK:
        VIEWER_PREP.pop(name, None)
    return None if removed else (404, f"er is geen model dat {name} heet")


def write_zip(folder: Path, top: str, handle) -> int:
    """Every file under `folder` into a zip on `handle`, under `top/`."""
    count = 0
    with zipfile.ZipFile(handle, "w") as archive:
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            stored = path.suffix.lower() in STORED_SUFFIXES
            archive.write(
                path,
                f"{top}/{path.relative_to(folder).as_posix()}",
                compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED,
                compresslevel=None if stored else 6,
            )
            count += 1
    return count


# ---------------------------------------------------------------------------
# The 3D view.
#
# A build writes it as it finishes. A model built before there was a view, or
# edited and saved in Blender since, gets one written from its .blend the
# first time it is opened: the stamp beside the view says which save of the
# .blend it shows, so an edit is noticed without anyone having to say so.
# ---------------------------------------------------------------------------

# Per area: a view being written, or the last attempt that failed and why.
VIEWER_PREP: dict[str, dict] = {}
VIEWER_LOCK = threading.Lock()
# One Blender at a time: each loads a whole model.
VIEWER_QUEUE = threading.Lock()


def area_name_ok(name: str) -> bool:
    """A name that can only ever be one folder inside output/ and work/."""
    return (
        bool(name)
        and name not in (".", "..")
        and all(c.isalnum() or c in "._-" for c in name)
    )


def model_blend(name: str) -> Path | None:
    """The saved model of an area: model.blend, or else the newest .blend."""
    out_dir = REPO_ROOT / "output" / name
    preferred = out_dir / "model.blend"
    if preferred.is_file():
        return preferred
    found = sorted(out_dir.glob("*.blend"), key=lambda p: p.stat().st_mtime, reverse=True)
    return found[0] if found else None


def _read_stamp(path: Path) -> dict | None:
    try:
        stamp = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return stamp if isinstance(stamp, dict) else None


def _blend_key(blend: Path) -> tuple[int, int] | None:
    try:
        stat = blend.stat()
    except OSError:
        return None
    return int(stat.st_size), int(stat.st_mtime_ns)


def view_is_current(stamp: dict | None, blend: Path | None) -> bool:
    """Whether a view shows the saved model as it is now, in today's layout."""
    if not stamp or stamp.get("format") != VIEWER_FORMAT:
        return False
    if blend is None:
        # Nothing to write a newer one from, so this is the model.
        return True
    return (
        stamp.get("source") == blend.name
        and (stamp.get("source_size"), stamp.get("source_mtime_ns")) == _blend_key(blend)
    )


def area_is_building(name: str) -> bool:
    with JOBS_LOCK:
        jobs = list(JOBS.values())
    return any(j.name == name and j.status in ("starting", "running") for j in jobs)


def _error_line(stderr: str) -> str:
    """The line of a Blender traceback that says what went wrong."""
    lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
    for line in reversed(lines):
        if re.match(r"^[A-Za-z_][\w.]*(Error|Exception|Exit)\b", line):
            return line[:300]
    return lines[-1][:300] if lines else ""


def prepare_view(name: str, blend: Path, key: tuple[int, int] | None) -> None:
    """Write an area's 3D view from its .blend, in a Blender of its own."""
    glb = REPO_ROOT / "work" / name / VIEWER_FILE
    error = ""
    with VIEWER_QUEUE:
        try:
            from pipeline import blender_command

            _, command = blender_command(
                "web_export.py", ["--blend", str(blend), "--out", str(glb)], None
            )
            result = subprocess.run(
                command, cwd=str(REPO_ROOT), capture_output=True, text=True,
                timeout=VIEWER_TIMEOUT_S,
            )
            stamp = _read_stamp(glb.with_name(VIEWER_STAMP))
            # Blender in background mode exits 0 when its script raises, so
            # the file and its stamp are what count.
            if result.returncode != 0 or not glb.is_file() or not stamp or (
                stamp.get("format") != VIEWER_FORMAT
            ):
                error = _error_line(result.stderr) or (
                    f"Blender stopte met code {result.returncode} zonder de weergave te schrijven"
                )
        except subprocess.TimeoutExpired:
            error = f"Blender deed er langer over dan {VIEWER_TIMEOUT_S // 60} minuten"
        except SystemExit as exc:
            # find_blender's way of saying there is no Blender at all.
            error = str(exc).splitlines()[0] if str(exc) else "geen Blender gevonden"
        except Exception as exc:  # noqa: BLE001 - shown on the page
            error = f"{type(exc).__name__}: {exc}"

    with VIEWER_LOCK:
        VIEWER_PREP[name] = {
            "status": "failed" if error else "done",
            "error": error,
            "key": key,
            "finished": time.time(),
        }


def viewer_state(name: str, *, retry: bool = False, start: bool = True) -> dict:
    """Where an area's 3D view stands, starting to write it when it is due.

    `ready` comes with the file's address and where its textures are;
    `preparing` while Blender writes it; `building` while the area itself is
    being built and has no view yet; `failed` with the reason, until asked
    to `retry`; `unavailable` when there is no saved model to write one from.
    """
    out_dir = REPO_ROOT / "output" / name
    if not out_dir.is_dir():
        return {"state": "unavailable", "error": f"er is geen model dat {name} heet"}

    glb = REPO_ROOT / "work" / name / VIEWER_FILE
    blend = model_blend(name)
    stamp = _read_stamp(glb.with_name(VIEWER_STAMP)) if glb.is_file() else None
    current = glb.is_file() and view_is_current(stamp, blend)
    readable = glb.is_file() and bool(stamp) and stamp.get("format") == VIEWER_FORMAT
    building = area_is_building(name)

    if current or (readable and building):
        quoted = urllib.parse.quote(name)
        return {
            "state": "ready",
            "url": f"/viewer/{quoted}/{VIEWER_FILE}?v={glb.stat().st_mtime_ns}",
            "textures": f"/output/{quoted}/",
            "bytes": glb.stat().st_size,
            # Shown while the area is rebuilt: the view of the model before.
            "stale": not current,
            "stats": {k: stamp.get(k) for k in ("triangles", "objects", "layers")},
        }
    if building:
        return {"state": "building"}
    if blend is None:
        return {
            "state": "unavailable",
            "error": "dit model heeft geen .blend om een 3D-weergave van te maken",
        }

    key = _blend_key(blend)
    with VIEWER_LOCK:
        prep = VIEWER_PREP.get(name)
        if prep and prep["status"] == "running":
            return {"state": "preparing", "elapsed": round(time.time() - prep["started"], 1)}
        if prep and prep["key"] == key and not retry:
            if prep["status"] == "failed":
                return {"state": "failed", "error": prep["error"]}
            # Written for this very save and still not current: writing it
            # again would only go round in a circle.
            return {
                "state": "failed",
                "error": "de geschreven weergave past niet bij het opgeslagen model; probeer het opnieuw",
            }
        if not start:
            return {"state": "absent"}
        VIEWER_PREP[name] = {"status": "running", "started": time.time(), "key": key}
    threading.Thread(target=prepare_view, args=(name, blend, key), daemon=True).start()
    return {"state": "preparing", "elapsed": 0.0}


# ---------------------------------------------------------------------------
# Hotspots: the places to look at after every build (src/hotspots.py). The
# spots live in golden/hotspots/<place>.json in RD; the pictures the 3D view
# takes of them are a cache in work/_hotspots/<id>/.
# ---------------------------------------------------------------------------

HOTSPOT_DIR = REPO_ROOT / "golden" / "hotspots"
HOTSPOT_SHOTS = REPO_ROOT / "work" / "_hotspots"
# A picture is a JPEG of a few hundred kB; this only refuses nonsense.
MAX_SHOT_BYTES = 8 * 1024 * 1024
HOTSPOT_LOCK = threading.Lock()


def area_frame(name: str) -> dict | None:
    """An area's square and origin, as its metadata.json has them."""
    meta = _read_json(output_dir(name) / "metadata.json") or {}
    try:
        origin = [float(meta["origin_rd"][0]), float(meta["origin_rd"][1]),
                  float(meta.get("ground_z_offset_nap") or 0.0)]
        bbox = [float(v) for v in meta["bbox_rd"]][:4]
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    return {"origin": origin, "bbox": bbox} if len(bbox) == 4 else None


def view_built_ns(name: str) -> int:
    """Which save of the model the 3D view shows: its model.blend's time."""
    stamp = _read_stamp(REPO_ROOT / "work" / name / VIEWER_STAMP) or {}
    try:
        return int(stamp.get("source_mtime_ns") or 0)
    except (TypeError, ValueError):
        return 0


def _shot_entry(spot_id: str, shot: dict | None) -> dict | None:
    if not shot:
        return None
    built = datetime.fromtimestamp(shot["built_ns"] / 1e9, tz=timezone.utc)
    return {
        "url": f"/hotspot-shots/{spot_id}/{urllib.parse.quote(shot['file'])}",
        "area": shot["area"],
        "built": built.isoformat(timespec="seconds"),
    }


def hotspots_for(name: str) -> dict:
    """The spots on an area's square, with the camera on each in the model's
    own metres, and this build's picture and the one before."""
    from src import hotspots

    frame = area_frame(name)
    if frame is None:
        return {"spots": [], "places": hotspots.places(HOTSPOT_DIR), "built_ns": 0}
    built = view_built_ns(name)
    out = []
    for spot in hotspots.load_spots(HOTSPOT_DIR):
        if not spot.inside(frame["bbox"]):
            continue
        now, before = hotspots.this_and_before(
            hotspots.shots_of(HOTSPOT_SHOTS, spot.id), built, name,
        )
        out.append({
            **spot.to_json(),
            "place": spot.place,
            "camera": spot.camera(frame["origin"]),
            "shot": _shot_entry(spot.id, now),
            "before": _shot_entry(spot.id, before),
        })
    return {"spots": out, "places": hotspots.places(HOTSPOT_DIR), "built_ns": built}


def add_hotspot(payload: dict) -> dict:
    """Keep where the 3D view of an area looks as a new spot."""
    from src import hotspots

    name = str(payload.get("name") or "")
    if not area_name_ok(name):
        raise ValueError("ongeldige naam")
    frame = area_frame(name)
    if frame is None:
        raise ValueError("dit model heeft geen metadata.json met zijn oorsprong")
    camera = payload.get("camera") or {}
    if len(camera.get("target") or []) != 3:
        raise ValueError("geen camera meegegeven")
    place = hotspots.slug(str(payload.get("place") or "")).replace("-", "_") or name.lower()
    spot = hotspots.spot_from_camera(
        camera, frame["origin"], title=str(payload.get("title") or ""),
        note=str(payload.get("note") or ""), hide=payload.get("hide") or [], place=place,
    )
    with HOTSPOT_LOCK:
        spot = hotspots.add_spot(HOTSPOT_DIR, spot)
    return {**spot.to_json(), "place": spot.place, "camera": spot.camera(frame["origin"])}


def save_hotspot_shot(payload: dict) -> dict:
    """Keep the 3D view's picture of a spot, for the build it shows now."""
    import base64

    from src import hotspots

    name, spot_id = str(payload.get("name") or ""), str(payload.get("id") or "")
    if not area_name_ok(name) or not hotspots.id_ok(spot_id):
        raise ValueError("ongeldige naam")
    image = str(payload.get("image") or "")
    head, _, data = image.partition(",")
    if head != "data:image/jpeg;base64" or not data:
        raise ValueError("geen JPEG meegegeven")
    body = base64.b64decode(data, validate=True)
    if len(body) > MAX_SHOT_BYTES:
        raise ValueError("de foto is te groot")
    built = view_built_ns(name)
    folder = HOTSPOT_SHOTS / spot_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / hotspots.shot_name(built, name)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(body)
    partial.replace(path)
    shot = {"file": path.name, "built_ns": built, "area": name}
    return {"shot": _shot_entry(spot_id, shot)}


class Handler(BaseHTTPRequestHandler):
    server_version = "MapPipelineUI/1.0"

    def log_message(self, fmt: str, *args) -> None:
        # The pipeline's own logging is the interesting output; per-request
        # noise just buries it.
        pass

    # -- helpers ---------------------------------------------------------

    def send_json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def serve_file(self, path: Path, root: Path) -> None:
        """Serve a file, refusing anything that escapes `root`.

        Streamed rather than read whole: the 3D view and the aerial are tens
        of megabytes. Every response carries its modification time and asks
        the browser to check back, so opening a model again costs a "not
        modified" per file instead of the whole download.
        """
        try:
            resolved = path.resolve()
            resolved.relative_to(root.resolve())
        except (ValueError, OSError):
            self.send_json({"error": "geen toegang"}, status=403)
            return
        if not resolved.is_file():
            self.send_json({"error": "niet gevonden"}, status=404)
            return

        types = {
            ".html": "text/html; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".fbx": "application/octet-stream",
            ".glb": "model/gltf-binary",
            ".txt": "text/plain; charset=utf-8",
            ".pgw": "text/plain; charset=utf-8",
            ".tif": "image/tiff",
            ".svg": "image/svg+xml",
        }
        content_type = types.get(resolved.suffix.lower(), "application/octet-stream")
        stat = resolved.stat()
        modified = email.utils.formatdate(stat.st_mtime, usegmt=True)

        since = self.headers.get("If-Modified-Since")
        if since:
            try:
                unchanged = int(stat.st_mtime) <= email.utils.parsedate_to_datetime(since).timestamp()
            except (TypeError, ValueError, IndexError):
                unchanged = False
            if unchanged:
                self.send_response(304)
                self.send_header("Last-Modified", modified)
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(stat.st_size))
        self.send_header("Last-Modified", modified)
        self.send_header("Cache-Control", "no-cache")
        if resolved.suffix.lower() in (".fbx", ".tif"):
            self.send_header(
                "Content-Disposition", f'attachment; filename="{resolved.name}"'
            )
        self.end_headers()
        try:
            with resolved.open("rb") as handle:
                shutil.copyfileobj(handle, self.wfile, 1 << 20)
        except (BrokenPipeError, ConnectionResetError):
            # The page went elsewhere mid-download, which is allowed.
            pass

    # -- routes ----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if route in ("/", "/index.html"):
            self.serve_file(UI_DIR / "index.html", UI_DIR)
            return
        if route in ("/icon.svg", "/logo-dark.svg", "/logo-light.svg", "/contours.svg", "/viewer.js"):
            self.serve_file(UI_DIR / route.lstrip("/"), UI_DIR)
            return

        if route.startswith("/api/photos") or route == "/api/mapillary":
            self.photos_get(route, query)
            return

        if route == "/api/viewer":
            # Where an area's 3D view stands; asking starts writing it when
            # the model has none, or only one of an older save.
            name = (query.get("name") or [""])[0]
            if not area_name_ok(name):
                self.send_json({"error": "ongeldige naam"}, status=400)
                return
            retry = (query.get("retry") or ["0"])[0] not in ("", "0", "false", "no")
            self.send_json(viewer_state(name, retry=retry))
            return

        if route == "/api/hotspots":
            name = (query.get("name") or [""])[0]
            if not area_name_ok(name):
                self.send_json({"error": "ongeldige naam"}, status=400)
                return
            self.send_json(hotspots_for(name))
            return

        if route.startswith("/hotspot-shots/"):
            # A picture of a spot: <id>/<file>, nothing else from that folder.
            from src.hotspots import id_ok

            parts = urllib.parse.unquote(route[len("/hotspot-shots/") :]).split("/")
            if len(parts) == 2 and id_ok(parts[0]) and area_name_ok(parts[1]):
                self.serve_file(HOTSPOT_SHOTS / parts[0] / parts[1], HOTSPOT_SHOTS)
                return
            self.send_json({"error": "niet gevonden"}, status=404)
            return

        if route.startswith("/viewer/"):
            # The view itself, from the work folder: only that one file.
            parts = urllib.parse.unquote(route[len("/viewer/") :]).split("/")
            if len(parts) == 2 and parts[1] == VIEWER_FILE and area_name_ok(parts[0]):
                self.serve_file(
                    REPO_ROOT / "work" / parts[0] / VIEWER_FILE, REPO_ROOT / "work"
                )
                return
            self.send_json({"error": "niet gevonden"}, status=404)
            return

        if route == "/api/geocode":
            # Proxied rather than called from the page, so the browser never
            # needs a CORS grant from PDOK.
            term = (query.get("q") or [""])[0].strip()
            if not term:
                self.send_json({"results": []})
                return
            term = geocode_term(term)
            url = (
                GEOCODER
                + "?"
                + urllib.parse.urlencode(
                    {
                        "q": term,
                        "rows": 8,
                        "fl": "weergavenaam,type,centroide_rd",
                    }
                )
            )
            try:
                with urllib.request.urlopen(url, timeout=20) as response:
                    data = json.loads(response.read().decode("utf-8"))
            except Exception as exc:  # noqa: BLE001 - reported to the page
                self.send_json({"error": str(exc), "results": []}, status=502)
                return

            results = []
            for doc in data.get("response", {}).get("docs", []):
                point = doc.get("centroide_rd", "")
                if not point.startswith("POINT("):
                    continue
                try:
                    x, y = (float(v) for v in point[6:-1].split())
                except ValueError:
                    continue
                results.append(
                    {"label": doc.get("weergavenaam", ""), "type": doc.get("type", ""), "x": x, "y": y}
                )
            self.send_json({"results": results})
            return

        if route == "/api/job":
            job_id = (query.get("id") or [""])[0]
            offset = int((query.get("offset") or ["0"])[0])
            job = JOBS.get(job_id)
            if job is None:
                self.send_json({"error": "die bouw is onbekend"}, status=404)
                return
            payload = job.snapshot(offset)
            if job.status in FINISHED:
                payload["area"] = area_summary(job.name)
                payload["review"] = pending_review(job.name)
            self.send_json(payload)
            return

        if route == "/api/tile":
            # Fallback for when the browser cannot reach PDOK directly but this
            # process can: behind a corporate proxy, or on a machine where only
            # the pipeline has network access. The page tries the real tile
            # server first and only falls back here.
            try:
                z = int((query.get("z") or ["0"])[0])
                col = int((query.get("col") or ["0"])[0])
                row = int((query.get("row") or ["0"])[0])
            except ValueError:
                self.send_json({"error": "ongeldige tegelvraag"}, status=400)
                return
            if not (0 <= z <= 19 and 0 <= col < 2**z and 0 <= row < 2**z):
                self.send_json({"error": "tegel buiten bereik"}, status=400)
                return

            key = f"{z}/{col}/{row}"
            with TILE_CACHE_LOCK:
                cached = TILE_CACHE.get(key)
            if cached is not None:
                self.send_bytes(cached, "image/jpeg")
                return

            url = f"{TILE_BASE}/{z:02d}/{col}/{row}.jpeg"
            try:
                request = urllib.request.Request(
                    url, headers={"User-Agent": "TerreinLab-UI/1.0"}
                )
                with urllib.request.urlopen(request, timeout=30) as response:
                    body = response.read()
            except Exception as exc:  # noqa: BLE001 - reported as a failed tile
                self.send_json({"error": str(exc)}, status=502)
                return

            with TILE_CACHE_LOCK:
                if len(TILE_CACHE) >= TILE_CACHE_MAX:
                    TILE_CACHE.clear()
                TILE_CACHE[key] = body
            self.send_bytes(body, "image/jpeg")
            return

        if route == "/api/areas":
            self.send_json({"areas": list_areas()})
            return

        if route == "/api/versions":
            name = (query.get("name") or [""])[0]
            if not area_name_ok(name):
                self.send_json({"error": "ongeldige naam"}, status=400)
                return
            self.send_json(list_versions(name))
            return

        if route == "/api/name-check":
            self.send_json(name_check((query.get("name") or [""])[0].strip()))
            return

        if route == "/api/jobs":
            self.send_json({"jobs": list_jobs()})
            return

        if route == "/api/zip":
            # A whole model as one download, folder and all, to pass on.
            name = (query.get("name") or [""])[0]
            folder = REPO_ROOT / "output" / name
            if not area_name_ok(name) or not folder.is_dir():
                self.send_json({"error": "dat model bestaat niet"}, status=404)
                return
            self.send_zip(folder, name, f"{name}.zip")
            return

        if route == "/api/unity-package.zip":
            folder = REPO_ROOT / "unity" / UNITY_PACKAGE
            if not (folder / "package.json").is_file():
                self.send_json({"error": "het Unity-package zit niet in deze kopie"}, status=404)
                return
            self.send_zip(folder, UNITY_PACKAGE, f"{UNITY_PACKAGE}.zip")
            return

        if route in ("/api/sources", "/api/health"):
            # The registry decides what a model can be built from; this adds
            # whether each one is answering right now, so an outage is visible
            # before committing to a run rather than after minutes of work.
            sys.path.insert(0, str(REPO_ROOT))
            from src.config import DEFAULTS
            from src.http_util import check_reachable, host_of
            from src.sources import SOURCES, health_targets

            targets = health_targets(DEFAULTS)
            health: dict[str, dict] = {}
            lock = threading.Lock()

            def probe(url: str) -> None:
                ok, detail = check_reachable(url, timeout=6.0)
                with lock:
                    health[url] = {"ok": ok, "detail": detail, "host": host_of(url)}

            # Several sources share a host, so each distinct URL is asked once.
            threads = [
                threading.Thread(target=probe, args=(url,), daemon=True)
                for url in targets
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=12.0)

            listed = []
            for source in SOURCES:
                # A source can have a second service carrying the same data, so
                # it is only down when none of them answers. Reporting the first
                # one as decisive would show a blocking outage for a run that
                # would have finished on the fallback.
                urls = source.probes(DEFAULTS)
                answering = next(
                    (u for u in urls if health.get(u, {}).get("ok")), None
                )
                chosen = answering or (urls[0] if urls else "")
                status = health.get(
                    chosen, {"ok": None, "detail": "not checked", "host": ""}
                )
                detail = status.get("detail", "")
                if answering and len(urls) > 1 and answering != urls[0]:
                    detail = f"{detail} (via the backup service)"
                # A service can answer and still be unusable to us: Mapillary
                # without a token is that, and it is something the person can
                # fix, unlike an outage.
                missing = ""
                if source.id == "mapillary":
                    from src.mapillary import MissingToken, find_token

                    try:
                        find_token()
                    except MissingToken:
                        missing = "token"
                listed.append(
                    {
                        "id": source.id,
                        "label": source.label,
                        "provider": source.provider,
                        "contributes": source.contributes,
                        "required": source.required,
                        "note": source.note,
                        "default_on": source.default_on,
                        "missing": missing,
                        "host": status.get("host", ""),
                        "ok": status.get("ok"),
                        "detail": detail,
                        "degraded": bool(
                            answering and len(urls) > 1 and answering != urls[0]
                        ),
                    }
                )

            self.send_json(
                {
                    "sources": listed,
                    "down": sorted(s["id"] for s in listed if s["ok"] is False),
                    "blocking": sorted(
                        s["id"] for s in listed if s["ok"] is False and s["required"]
                    ),
                }
            )
            return

        if route == "/api/estimate":
            def flag(name: str, default: bool = True) -> bool:
                raw = (query.get(name) or [str(default).lower()])[0]
                return raw not in ("0", "false", "no")

            try:
                payload = {
                    "bbox": {
                        "xmin": float((query.get("xmin") or ["0"])[0]),
                        "ymin": float((query.get("ymin") or ["0"])[0]),
                        "xmax": float((query.get("xmax") or ["1000"])[0]),
                        "ymax": float((query.get("ymax") or ["1000"])[0]),
                    },
                    "size_px": int((query.get("size_px") or ["4096"])[0]),
                    "trees": flag("trees"),
                    "water": flag("water"),
                    "land_cover": flag("land_cover"),
                    "furniture": flag("furniture"),
                    "signs": flag("signs"),
                    "traffic": flag("traffic"),
                    "barriers": flag("barriers"),
                    "usage": flag("usage"),
                    # The page sends these too; leaving them out here counted
                    # every one of them in, switched off or not.
                    "rails": flag("rails"),
                    "structures": flag("structures"),
                    "mapillary": flag("mapillary", False),
                }
            except ValueError:
                self.send_json({"error": "ongeldige vraag om een schatting"}, status=400)
                return

            speed, samples = measured_speed_factor()
            result = estimate_seconds(payload, speed)
            result["calibrated_from_runs"] = samples
            self.send_json(result)
            return

        if route.startswith("/output/"):
            relative = urllib.parse.unquote(route[len("/output/") :])
            self.serve_file(REPO_ROOT / "output" / relative, REPO_ROOT / "output")
            return

        if route.startswith("/versies/"):
            relative = urllib.parse.unquote(route[len("/versies/") :])
            self.serve_file(REPO_ROOT / VERSIONS / relative, REPO_ROOT / VERSIONS)
            return

        self.send_json({"error": "niet gevonden"}, status=404)

    # -- photos ----------------------------------------------------------

    def _photo_folder(self, area: str):
        from src.photo_folder import folder_for

        if not area_name_ok(area):
            raise ValueError("geef het gebied een naam van letters, cijfers, punten, streepjes of lage streepjes")
        return folder_for(REPO_ROOT, area)

    def photos_get(self, route: str, query: dict) -> None:
        from src import photo_folder

        try:
            if route == "/api/mapillary":
                sys.path.insert(0, str(REPO_ROOT))
                from src.geo import BBox

                box = BBox(*(float((query.get(k) or ["0"])[0]) for k in ("xmin", "ymin", "xmax", "ymax")))
                if box.width > 2500 or box.height > 2500:
                    self.send_json({"error": "zoom in: hooguit 2,5 km breed"}, status=400)
                    return
                found = photo_folder.mapillary_points(box, REPO_ROOT / "work" / "_mapillary_preview")
                self.send_json({**found, "count": found["total"]})
                return
            folder = self._photo_folder((query.get("area") or [""])[0])
            name = (query.get("name") or [""])[0]
            if route == "/api/photos":
                self.send_json({"photos": photo_folder.describe(folder)})
            elif route == "/api/photos/thumb":
                self.send_bytes(photo_folder.thumbnail(folder, name), "image/jpeg")
            elif route == "/api/photos/file":
                self.serve_file(folder / photo_folder.safe_name(name), folder)
            else:
                self.send_json({"error": "niet gevonden"}, status=404)
        except FileNotFoundError:
            self.send_json({"error": "die foto bestaat niet"}, status=404)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, status=400)
        except Exception as exc:  # noqa: BLE001 - reported to the page, not swallowed
            self.send_json({"error": str(exc)}, status=502)

    def photos_post(self, route: str, query: dict) -> None:
        from src import photo_folder

        try:
            if route == "/api/photos/upload":
                folder = self._photo_folder((query.get("area") or [""])[0])
                length = int(self.headers.get("Content-Length", 0))
                if length > photo_folder.MAX_UPLOAD_BYTES:
                    raise ValueError("een foto mag hooguit 80 MB zijn")
                data = self.rfile.read(length)
                stored = photo_folder.save_upload(folder, (query.get("name") or ["photo.jpg"])[0], data)
                self.send_json({"ok": True, "name": stored})
                return
            payload = self.read_json()
            folder = self._photo_folder(str(payload.get("area", "")))
            name = str(payload.get("name", ""))
            if route == "/api/photos/pose":
                heading = payload.get("heading")
                side = photo_folder.set_pose(
                    folder, name, x=float(payload["x"]), y=float(payload["y"]),
                    heading=None if heading is None else float(heading),
                )
            elif route == "/api/photos/pin":
                if payload.get("clear"):
                    side = photo_folder.clear_pin(folder, name)
                else:
                    side = photo_folder.set_pin(
                        folder, name, corners=payload["corners"],
                        x=float(payload["x"]), y=float(payload["y"]),
                    )
            elif route == "/api/photos/delete":
                photo_folder.delete_photo(folder, name)
                side = {}
            else:
                self.send_json({"error": "niet gevonden"}, status=404)
                return
            self.send_json({"ok": True, "sidecar": side})
        except FileNotFoundError:
            self.send_json({"error": "die foto bestaat niet"}, status=404)
        except (ValueError, KeyError, TypeError) as exc:
            self.send_json({"error": str(exc)}, status=400)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path
        if route.startswith("/api/photos/"):
            self.photos_post(route, urllib.parse.parse_qs(parsed.query))
            return

        if route == "/api/run":
            try:
                payload = self.read_json()
                name = str(payload.get("name", "")).strip()
                if not name:
                    raise ValueError("geef het gebied een naam")
                # Keep the name safe as a directory component: one folder in
                # output/ and work/, never ".." or "." either.
                if not area_name_ok(name):
                    raise ValueError(
                        "de naam mag alleen letters, cijfers, punten, streepjes en "
                        "lage streepjes bevatten, en niet alleen uit punten bestaan"
                    )
                config = build_config(payload)
            except (ValueError, KeyError, TypeError) as exc:
                self.send_json({"error": str(exc)}, status=400)
                return
            if active_job(name):
                self.send_json(
                    {"error": f"{name} wordt al gebouwd of staat in de wachtrij"}, status=409
                )
                return

            speed, _ = measured_speed_factor()
            job = Job(
                uuid.uuid4().hex[:12],
                name,
                config,
                estimate_seconds(payload, speed)["seconds"],
                payload=payload,
            )
            submit(job)
            self.send_json({"id": job.id, "name": job.name, "status": job.status})
            return

        if route == "/api/rerun":
            # A run again with what it was asked for: after an interruption,
            # or a failure worth another go.
            payload = self.read_json()
            old = JOBS.get(str(payload.get("id", "")))
            if old is None or not old.config.get("bbox"):
                self.send_json({"error": "die bouw is onbekend"}, status=404)
                return
            if active_job(old.name):
                self.send_json(
                    {"error": f"{old.name} wordt al gebouwd of staat in de wachtrij"}, status=409
                )
                return
            job = Job(uuid.uuid4().hex[:12], old.name, old.config, old.estimate,
                      payload=old.payload)
            submit(job)
            self.send_json({"id": job.id, "name": job.name, "status": job.status})
            return

        if route == "/api/cancel":
            payload = self.read_json()
            job = JOBS.get(str(payload.get("id", "")))
            if job is None:
                self.send_json({"error": "die bouw is onbekend"}, status=404)
                return
            cancel(job)
            self.send_json({"ok": True})
            return

        if route == "/api/delete":
            payload = self.read_json()
            refused = delete_area(str(payload.get("name", "")))
            if refused:
                self.send_json({"error": refused[1]}, status=refused[0])
                return
            self.send_json({"ok": True})
            return

        if route in ("/api/hotspots/add", "/api/hotspots/shot"):
            try:
                payload = self.read_json()
                if route == "/api/hotspots/add":
                    answer = add_hotspot(payload)
                else:
                    answer = save_hotspot_shot(payload)
            except (ValueError, KeyError, TypeError) as exc:
                self.send_json({"error": str(exc)}, status=400)
                return
            except OSError as exc:
                self.send_json({"error": f"kon niet bewaren: {exc}"}, status=500)
                return
            self.send_json(answer)
            return

        # One build of a place: put an older one back, remove one, take or
        # throw away one that waits to be looked at, show one's folder.
        actions = {
            "/api/versions/restore": lambda p: restore_version(p["name"], p["id"]),
            "/api/versions/delete": lambda p: delete_version(p["name"], p["id"]),
            "/api/review/accept": lambda p: accept_review(p["name"]),
            "/api/review/discard": lambda p: discard_review(p["name"]),
            "/api/open-folder": lambda p: open_folder(p["name"], p.get("id") or None),
        }
        if route in actions:
            try:
                payload = self.read_json()
                refused = actions[route]({k: str(v) for k, v in payload.items() if v is not None})
            except (KeyError, ValueError, TypeError, AttributeError):
                self.send_json({"error": "onvolledige vraag"}, status=400)
                return
            if refused:
                self.send_json({"error": refused[1]}, status=refused[0])
                return
            self.send_json({"ok": True})
            return

        self.send_json({"error": "niet gevonden"}, status=404)

    def send_zip(self, folder: Path, top: str, filename: str) -> None:
        """A folder as one zip download, written aside first so the browser
        knows its size and can show how far it is."""
        with tempfile.TemporaryFile() as handle:
            write_zip(folder, top, handle)
            size = handle.tell()
            handle.seek(0)
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            try:
                shutil.copyfileobj(handle, self.wfile, 1 << 20)
            except (BrokenPipeError, ConnectionResetError):
                pass


def check_environment() -> list[str]:
    """Report anything that would make a run fail, before the user tries."""
    from src.dependencies import install_command, missing_dependencies

    missing = missing_dependencies()
    if missing:
        # pipeline.py imports these, so the Blender search below cannot run.
        return [*missing, f"install them with: {install_command()}"]
    notes = []

    # Not shutil.which: on macOS Blender is an .app bundle, so its executable
    # is never on PATH however it was installed.
    from pipeline import pip_bpy_version, search_for_blender

    # The pip module by its package record: importing it here would load all
    # of Blender into the web server.
    if not search_for_blender() and pip_bpy_version() is None:
        notes.append(
            "no Blender found: install Blender 5 from blender.org, or "
            "pip install -r requirements.txt (CPython 3.13)"
        )
    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TerreinLab: the local web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--open",
        action="store_true",
        help="open the page in a browser once the server is listening",
    )
    args = parser.parse_args(argv)

    for note in check_environment():
        print(f"warning: {note}", file=sys.stderr)
    requeued = restore_jobs()
    if requeued:
        print(f"{requeued} model(s) still in the queue from before; building them now")

    # Bind before opening the browser, or the page races the socket and the
    # first thing a new user sees is a connection error.
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    if args.open:
        import threading
        import webbrowser

        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    print(f"TerreinLab on {url}")
    print("press Ctrl+C to stop")

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    # A plain `kill` stops the server the way Ctrl+C does, run included.
    signal.signal(signal.SIGTERM, stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        stop_running()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
