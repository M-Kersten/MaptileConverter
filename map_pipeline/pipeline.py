#!/usr/bin/env python3
"""Orchestrator: bbox in, textured FBX plus aerial plus metadata out.

    python pipeline.py --config config.json

The Python stages fetch and prepare everything into ``work/<area>/``, then the
Blender stage builds the scene and exports:

    blender --background --python blender/scene/main.py -- --work work/<area> --out output/<area>

Blender is found in this order: an explicit ``--blender`` path, then a
``blender`` executable on PATH, then the pip ``bpy`` module driven through this
interpreter. Any of the three produces the same output.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

# Before NumPy is imported. The streets' sheet is thousands of small systems of
# equations (`src/street_sheet.py`), over which a thread a core spends four
# times as long waiting on each other as solving; and one thread adds in the
# same order every run, so a rebuild is the same to the last bit.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

if __name__ == "__main__":
    # Before the imports below, which need these packages: a missing one is
    # then a clear message in the first second rather than a traceback from
    # whichever stage first reaches for it.
    from src.dependencies import report_missing

    if report_missing():
        raise SystemExit(2)

from src.bgt import use_cache as bgt_cache  # noqa: E402
from src.config import PipelineConfig, load_config  # noqa: E402
from src.elevation import build_terrain, ensure_dsm, raster_sampler  # noqa: E402
from src.nwb import NWB_URL, fetch_centrelines  # noqa: E402
from src.export import (  # noqa: E402
    build_metadata,
    write_attribution,
    write_metadata,
    write_scene_description,
)
from src.http_util import ServiceError, host_of, keep_downloads, probe_targets  # noqa: E402
from src.sources import (  # noqa: E402
    BY_ID,
    down_sources,
    enabled_sources,
    health_targets,
)
from src.atlases import generate_furniture_texture, generate_tree_texture  # noqa: E402
from src.kit_materials import build_kit_materials  # noqa: E402
from src.kit_models import write_kit_models  # noqa: E402
from src.furniture import KIND_NAMES as FURNITURE_KINDS  # noqa: E402
from src.furniture import KIND_SIGN, FurnitureSet, build_furniture, save_furniture  # noqa: E402
from src.sign_poles import site_of, stand_free  # noqa: E402
from src.signs import build_signs, drop_covered_posts, save_signs, write_sign_list  # noqa: E402
from src.furniture import KIND_CHARGER, fetch_chargers  # noqa: E402
from src.osm_ways import fetch_osm_ways  # noqa: E402
from src.traffic import (  # noqa: E402
    build_traffic,
    generate_traffic_texture,
    road_index,
    write_traffic_list,
)
from src.imagery import build_aerial  # noqa: E402
from src.roofs import roof_settings  # noqa: E402
from src.stages import Run, buildings, ground, structures  # noqa: E402
from src.trees import build_trees, write_tree_list  # noqa: E402
from src.street_photos import build_street_photos  # noqa: E402
from src.checks import CheckReport, run_checks, write_report  # noqa: E402

LOG = logging.getLogger("pipeline")


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


# Filled in as the run goes, and written out at the end. The UI reads these
# back to calibrate its estimates against the machine it is actually running on.
STAGE_TIMINGS: list[dict] = []


class Stage:
    """Times a stage and labels its log output."""

    def __init__(self, name: str, index: int, total: int) -> None:
        self.name = name
        self.index = index
        self.total = total

    def __enter__(self) -> "Stage":
        LOG.info("=" * 72)
        LOG.info("Step %d/%d  %s", self.index, self.total, self.name)
        LOG.info("=" * 72)
        self.started = time.time()
        return self

    def __exit__(self, *exc_info) -> None:
        elapsed = time.time() - self.started
        LOG.info("  %s finished in %.1fs", self.name, elapsed)
        STAGE_TIMINGS.append(
            {
                "step": self.index,
                "name": self.name,
                "seconds": round(elapsed, 2),
                "failed": exc_info[0] is not None,
            }
        )


def write_timings(
    config: PipelineConfig,
    work_dir: Path,
    total_seconds: float,
    args: argparse.Namespace | None = None,
    completed: bool = False,
) -> None:
    """Record what the run cost, alongside the settings that drove it."""
    payload = {
        "name": config.name,
        "total_seconds": round(total_seconds, 2),
        "stages": STAGE_TIMINGS,
        "drivers": {
            # What the estimate scales on: area and aerial pixel count.
            "area_km2": round(config.bbox.width * config.bbox.height / 1e6, 5),
            "aerial_size_px": int(config.aerial["size_px"]),
            "aerial_megapixels": round(int(config.aerial["size_px"]) ** 2 / 1e6, 3),
            "terrain_grid_m": float(config.terrain["grid_m"]),
            "trees": bool(config.trees["enabled"]),
            "surfaces": bool(config.surfaces["water"] or config.surfaces["land_cover"]),
            "furniture": bool(config.furniture["enabled"]),
            "signs": bool(config.signs["enabled"]),
            "traffic": any(
                bool(config.traffic.get(key))
                for key in ("signals", "markings", "covers")
            ),
            "barriers": bool(config.barriers["enabled"]),
            "usage": bool(config.usage["enabled"]),
            # Read back from disk, so no guide to how long a build takes.
            "offline": bool(args.offline) if args is not None else False,
            # The photo and model side by side render after the timed stages,
            # so calibration needs to know whether they ran.
            "photo_checks": bool(args.photo_checks) if args is not None else False,
            "skip_blender": bool(args.skip_blender) if args is not None else False,
        },
        # A run that stopped at the preflight took seconds and did no work.
        # Calibrating the estimate on it would drag every prediction down.
        "completed": completed,
    }
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "timings.json").write_text(
            json.dumps(payload, indent=1) + "\n", encoding="utf-8"
        )
    except OSError as exc:  # noqa: BLE001 - timings are a convenience
        LOG.debug("could not write timings: %s", exc)


# Where Blender installs itself when nobody puts it on PATH, which is the
# normal case on macOS and Windows. A macOS .app is a directory, so the
# executable inside it can never be found by a PATH lookup however the user
# installed it -- "I have Blender installed" and "shutil.which finds blender"
# are simply different statements there.
BLENDER_GLOBS = (
    # macOS, including the versioned bundle names the installer leaves behind.
    "/Applications/Blender.app/Contents/MacOS/Blender",
    "/Applications/Blender*.app/Contents/MacOS/Blender",
    "~/Applications/Blender.app/Contents/MacOS/Blender",
    "~/Applications/Blender*.app/Contents/MacOS/Blender",
    # Windows.
    "C:/Program Files/Blender Foundation/Blender*/blender.exe",
    "C:/Program Files (x86)/Steam/steamapps/common/Blender/blender.exe",
    # Linux, for the packages that do not link into /usr/bin.
    "/usr/share/blender/blender",
    "/snap/bin/blender",
    "/var/lib/flatpak/exports/bin/org.blender.Blender",
)


def blender_in_bundle(path: Path) -> Path | None:
    """The executable inside a macOS .app, given the bundle.

    Worth handling because ``--blender /Applications/Blender.app`` is the
    obvious thing to pass on a Mac and is a directory, not a program.
    """
    if path.suffix == ".app" and path.is_dir():
        inner = path / "Contents" / "MacOS" / "Blender"
        return inner if inner.is_file() else None
    return None


def search_for_blender() -> list[str]:
    """Every Blender this machine appears to have, best first."""
    import glob as _glob

    found: list[str] = []
    for name in ("blender", "Blender", "blender.exe"):
        hit = shutil.which(name)
        if hit and hit not in found:
            found.append(hit)
    for pattern in BLENDER_GLOBS:
        for hit in sorted(_glob.glob(str(Path(pattern).expanduser())), reverse=True):
            if os.access(hit, os.X_OK) and hit not in found:
                found.append(hit)
    return found


# The Blender the pipeline is built for: the curb generator needs the Bevel
# geometry node, which Blender 5 brought. An older one still builds the
# model, with the walkways flat.
BLENDER_WANTED = (5, 0)


def blender_version(executable: str) -> tuple[int, ...] | None:
    """The version an installed Blender reports, or None if it will not say."""
    import re

    try:
        result = subprocess.run(
            [executable, "--version"], capture_output=True, text=True, timeout=120
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"Blender (\d+)\.(\d+)(?:\.(\d+))?", result.stdout or "")
    return tuple(int(g) for g in match.groups() if g is not None) if match else None


def pip_bpy_version() -> tuple[int, ...] | None:
    """The pip `bpy` module's version, read without importing Blender."""
    from importlib import metadata

    try:
        text = metadata.version("bpy")
    except metadata.PackageNotFoundError:
        return None
    parts = []
    for piece in text.split(".")[:3]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) or None


def _named(version: tuple[int, ...] | None) -> str:
    return ".".join(str(v) for v in version) if version else "of unknown version"


def find_blender(explicit: str | None) -> tuple[str, list[str]]:
    """Work out how to run the Blender stage.

    Returns the mode ("executable" or "bpy") and the command prefix. An
    explicit `--blender` is used as given. Otherwise a Blender 5 installed on
    this machine, then the pip module if it is Blender 5 -- which is what the
    launchers install -- and only then an older Blender, saying what that
    costs: a machine with Blender 4.2 still installed would otherwise go on
    using it and lose the kerbs without a word.
    """
    if explicit:
        path = Path(explicit).expanduser()
        inner = blender_in_bundle(path)
        if inner is not None:
            return "executable", [str(inner)]
        if not path.is_file() and shutil.which(explicit) is None:
            raise SystemExit(f"--blender {explicit!r} is not an executable")
        return "executable", [str(path) if path.is_file() else explicit]

    found = search_for_blender()
    versions: dict[str, tuple[int, ...] | None] = {}
    for executable in found:
        versions[executable] = blender_version(executable)
        if (versions[executable] or (0,)) >= BLENDER_WANTED:
            LOG.info("using Blender %s at %s", _named(versions[executable]), executable)
            return "executable", [executable]

    module = pip_bpy_version()
    if module is not None and module >= BLENDER_WANTED:
        LOG.info("using the pip bpy module, Blender %s", _named(module))
        return "bpy", [sys.executable]

    older = "the walkways will have no kerbs: the curb generator needs Blender 5"
    if found:
        LOG.warning(
            "using Blender %s at %s; %s", _named(versions[found[0]]), found[0], older
        )
        return "executable", [found[0]]
    if module is not None:
        LOG.warning("using the pip bpy module, Blender %s; %s", _named(module), older)
        return "bpy", [sys.executable]

    looked = "\n  ".join(
        [shutil.which("blender") or "PATH (blender, Blender, blender.exe)"]
        + [str(Path(p).expanduser()) for p in BLENDER_GLOBS]
    )
    raise SystemExit(
        "no Blender available. Looked in:\n  "
        + looked
        + "\n\nIf Blender is installed somewhere else, pass it directly -- "
        "on a Mac the app bundle itself is fine:\n"
        "  python pipeline.py --config config.json "
        "--blender /Applications/Blender.app\n"
        "Otherwise install Blender 5 from blender.org, or the pip module with "
        "`pip install -r requirements.txt`, which needs CPython 3.13."
    )


def blender_command(
    script_name: str, script_args: list[str], blender: str | None
) -> tuple[str, list[str]]:
    """How to run a script in blender/: the mode, and the command line.

    Also what the UI uses to write a 3D view from a saved model.
    """
    script = REPO_ROOT / "blender" / script_name
    mode, prefix = find_blender(blender)

    if mode == "executable":
        return mode, prefix + [
            "--background",
            "--factory-startup",
            "--python",
            str(script),
            "--",
            *script_args,
        ]
    # The pip module runs the same script directly. A subprocess keeps
    # Blender's global state out of this process.
    return mode, prefix + [str(script), *script_args]


def run_blender_script(
    script_name: str, script_args: list[str], blender: str | None
) -> subprocess.CompletedProcess:
    """Run a script in blender/, through whichever Blender is available."""
    mode, command = blender_command(script_name, script_args, blender)

    LOG.info("running %s via %s", script_name, mode)
    LOG.debug("command: %s", " ".join(command))
    result = subprocess.run(command, cwd=str(REPO_ROOT), text=True, capture_output=True)

    for line in result.stdout.splitlines():
        if line.strip():
            LOG.info("  %s", line.rstrip())

    # Blender reports success even after the script it was given raises, so a
    # zero exit code is not proof. Flag it here; whoever called this decides
    # whether the run is salvageable and prints the detail.
    stderr = result.stderr or ""
    if any(
        marker in stderr for marker in ("Traceback", "[blender] FAILED")
    ):
        last = [line for line in stderr.splitlines() if line.strip()]
        LOG.warning(
            "%s raised inside Blender: %s", script_name, last[-1] if last else "?"
        )

    if result.returncode != 0:
        for line in stderr.splitlines()[-40:]:
            LOG.error("  %s", line.rstrip())
        raise SystemExit(f"{script_name} failed with exit code {result.returncode}")
    return result


def run_blender_stage(
    work_dir: Path, out_dir: Path, blender: str | None, fbx_name: str
) -> None:
    """Run the scene build, and verify it actually produced the FBX.

    Blender in background mode exits 0 even when the script it was given raises,
    so the exit code alone does not prove anything. The file it was supposed to
    write is the real test.
    """
    error_file = work_dir / "blender_error.txt"
    # The checks read Blender's summary back; one left by an earlier run would
    # vouch for a model this run did not build.
    for stale in (error_file, work_dir / "blender_summary.json"):
        if stale.exists():
            stale.unlink()

    result = run_blender_script(
        "scene/main.py",
        ["--work", str(work_dir), "--out", str(out_dir)],
        blender,
    )

    if (out_dir / fbx_name).is_file():
        return

    LOG.error("Blender exited %s but wrote no %s", result.returncode, fbx_name)
    if error_file.is_file():
        LOG.error("Blender reported:")
        for line in error_file.read_text(encoding="utf-8").splitlines():
            LOG.error("  %s", line)
    else:
        # No traceback file means it died before it could write one, so fall
        # back to whatever the process printed.
        for stream, label in ((result.stderr, "stderr"), (result.stdout, "stdout")):
            tail = [line for line in (stream or "").splitlines() if line.strip()][-30:]
            if tail:
                LOG.error("Blender %s tail:", label)
                for line in tail:
                    LOG.error("  %s", line)

    raise SystemExit(
        f"the Blender stage did not produce {fbx_name}. The traceback above is "
        f"from Blender itself; {error_file} has the full copy."
    )


def _blender_metadata(work_dir: Path) -> dict:
    """The blocks of metadata.json read back from Blender's summary: what to
    collide with, and the review spots (contract 4.3).

    Read back rather than rebuilt from the config, so it reports what the FBX
    actually holds. A run with `--skip-blender`, or one where the proxies were
    off or no spot was found, contributes nothing and the key stays out of
    the metadata entirely rather than appearing empty.
    """
    path = work_dir / "blender_summary.json"
    if not path.is_file():
        return {}
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    collision = summary.get("collision") or {}
    spots = summary.get("review_spots") or []
    return {
        **({"collision": collision} if collision.get("objects") else {}),
        **({"review_spots": spots} if spots else {}),
    }


def street_details(config, work_dir, furniture, *, buildings, surfaces, terrain, surface_at,
                   street_photos):
    """OpenStreetMap and Mapillary's objects on top of the BGT's furniture.

    Returns ``(osm, furniture)``: the OpenStreetMap features, for the steps
    the barriers stage builds, and the merged furniture, or None when there
    was nothing to add. Either source failing costs only what it adds.
    """
    from src.elevation import raster_sampler
    from src.street_objects import add_street_objects

    cfg = config.furniture
    osm = None
    if cfg.get("osm"):
        from src.osm import fetch_osm

        try:
            osm = fetch_osm(config.bbox, cache_dir=work_dir / "_osm", api_url=str(cfg["osm_url"]))
            LOG.info("OpenStreetMap: %s", osm.stats())
        except Exception as exc:  # noqa: BLE001 - a soft source
            LOG.warning("OpenStreetMap could not be read (%s); its details are left out", exc)
            osm = None
    features = None
    if cfg.get("mapillary_objects") and config.photos.get("mapillary") and street_photos.uses_mapillary:
        from src.mapillary import fetch_map_features, find_token, session_for

        try:
            token = find_token()
            if token:
                features = fetch_map_features(
                    config.bbox, session=session_for(token),
                    cache_dir=work_dir / "_mapillary" / "features",
                    api_url=str(config.photos.get("mapillary_url") or "https://graph.mapillary.com"),
                )
        except Exception as exc:  # noqa: BLE001 - a soft source
            LOG.warning("Mapillary's map features could not be read (%s)", exc)
            features = None
    if osm is None and not features:
        return osm, None
    dtm_tif = work_dir / "ahn_dtm.tif"
    found, _ = add_street_objects(
        furniture,
        osm=osm,
        mapillary_features=features,
        buildings=buildings,
        areas=getattr(surfaces, "areas", None),
        water=getattr(surfaces, "water", None),
        surface_at=terrain.surface,
        survey_top=surface_at,
        survey_ground=raster_sampler(dtm_tif) if dtm_tif.is_file() else terrain.sample,
        terraces=bool(cfg.get("terraces", True)),
        bbox=config.bbox,
    )
    return osm, found


def run(config: PipelineConfig, args: argparse.Namespace) -> int:
    work_dir = config.work_dir(REPO_ROOT)
    # The page builds into a folder of its own and moves it into output/ only
    # when the run succeeds, so a failed run never leaves half a model there.
    out_dir = Path(args.out) if getattr(args, "out", None) else config.out_dir(REPO_ROOT)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    LOG.info("area %r", config.name)
    LOG.info("  bbox RD      %s", config.bbox)
    LOG.info("  origin RD    %.2f, %.2f", *config.geo.origin)
    LOG.info("  work dir     %s", work_dir)
    LOG.info("  output dir   %s", out_dir)
    for warning in config.warnings:
        LOG.warning("  %s", warning)

    active = enabled_sources(config.as_dict())
    LOG.info("sources: %s", ", ".join(source.label for source in active))

    # Keep every download, so a later --offline run can build from them.
    keep_downloads(work_dir, offline=args.offline)
    if args.offline:
        LOG.info("offline: every download is read back from %s", work_dir / "_downloads")
    # The surface model is fetched once per run by whoever needs it first,
    # and the trees stage fetches it again over the terrain's wider window.
    # Left from an earlier run, that wider one would reach the water levels
    # first, and a rebuild would not repeat the build it rebuilds.
    (work_dir / "ahn_dsm.tif").unlink(missing_ok=True)

    if not args.skip_preflight and not args.offline:
        # Cheaper to ask now than to find out at stage five. Only the sources
        # this run actually uses are checked, and only once per host.
        LOG.info("checking the services this run needs")
        settings = config.as_dict()
        targets = health_targets(settings, active)
        backups = {
            url
            for source in active
            for url in source.probes(settings)[1:]
        }
        labels = {
            url: ", ".join(BY_ID[i].label for i in ids.split(",") if i in BY_ID)
            + (" [backup]" if url in backups else "")
            for url, ids in targets.items()
        }
        results = probe_targets(labels)
        reachable = {url: ok for url, (ok, _) in results.items()}
        # A source with a second service behind it is not down until both are.
        # Aborting on the first would stop runs that the fallback would have
        # finished, which is most of what 3DBAG's API outages used to cost.
        blocked = down_sources(settings, reachable, active)
        for source in [s for s in blocked if s.soft]:
            LOG.warning(
                "%s is not answering; the run carries on without it", source.label
            )
        blocked = [s for s in blocked if not s.soft]
        for source in active:
            urls = source.probes(settings)
            if (
                len(urls) > 1
                and source not in blocked
                and not reachable.get(urls[0], False)
            ):
                LOG.warning(
                    "%s: %s is not answering, so this run will use %s instead",
                    source.label,
                    host_of(urls[0]),
                    host_of(urls[1]),
                )
                # Already established, so do not make the stage rediscover it.
                # The stage keeps its own probe for --skip-preflight runs.
                if source.id == "buildings":
                    config.buildings["sources"] = [
                        s for s in config.buildings["sources"] if s != "api"
                    ] or ["tiles"]
        if blocked:
            raise SystemExit(
                "cannot start: "
                + "; ".join(f"{s.label} has no service answering" for s in blocked)
                + ". These are national open-data services, so this is normally "
                "an outage at their end. Check https://www.pdok.nl and "
                "https://3dbag.nl, and try again later. Turn the affected "
                "source off if it is optional, or use --skip-preflight to "
                "attempt it anyway."
            )

    want_trees = bool(config.trees["enabled"])
    want_furniture = bool(config.furniture["enabled"] or config.furniture.get("osm"))
    want_signs = bool(config.signs["enabled"])
    # Lights and road paint; the signs are the signs stage's.
    want_traffic = any(
        bool(config.traffic.get(key)) for key in ("signals", "markings", "covers")
    )
    want_barriers = bool(config.barriers["enabled"])
    want_usage = bool(config.usage["enabled"])
    want_rails = bool(config.rails["enabled"])
    want_platforms = want_rails and bool(config.rails.get("platforms", True))
    want_solar = bool(config.structures.get("solar_panels", True))
    want_structures = bool(
        config.structures["bridges"] or config.structures["tunnels"]
    )
    want_photos = bool(
        config.photos.get("mapillary") or config.photos.get("folder")
    )
    # The roofs' own photo, finer than the ground's; off puts them on the
    # aerial as before.
    want_roofs = roof_settings(config.buildings)["metres_per_px"] > 0

    # Five fixed stages, plus the ground surfaces and the ground, plus the
    # optional sources, plus Blender.
    total = 7 + sum(
        (
            want_trees, want_furniture, want_signs, want_barriers,
            want_usage, want_roofs, want_traffic,
            want_rails, want_platforms, want_structures, want_photos,
        )
    ) + (0 if args.skip_blender else 1)
    step = 0

    def next_step() -> int:
        nonlocal step
        step += 1
        return step

    # What the stages share, set on it as they make it. The stages of the
    # ground and its structures and of the buildings are calls into their
    # packages' modules (`src/stages/`), which set what they make on it too.
    run = Run(
        config=config, args=args, work_dir=work_dir, out_dir=out_dir,
        want=SimpleNamespace(
            trees=want_trees, furniture=want_furniture, signs=want_signs,
            traffic=want_traffic, barriers=want_barriers, usage=want_usage,
            rails=want_rails, platforms=want_platforms, solar=want_solar,
            structures=want_structures, photos=want_photos, roofs=want_roofs,
        ),
    )

    with Stage("terrain (AHN DTM)", next_step(), total):
        # Cache BGT responses under this run, so a re-run over the same area
        # starts without waiting on the slowest service it uses.
        bgt_cache(work_dir)
        run.survey.terrain = build_terrain(config.bbox, work_dir, terrain_cfg=config.terrain)

    with Stage("aerial imagery (PDOK)", next_step(), total):
        run.survey.aerial = build_aerial(config.bbox, work_dir, aerial_cfg=config.aerial)

    with Stage("ground surfaces (BGT roads, paving and green)", next_step(), total):
        ground.bgt_surfaces(run)

    # Before the buildings, whose walls run down to it: the streets first, and
    # the ground between them.
    with Stage("terrain and ground layers", next_step(), total):
        ground.terrain_and_layers(run)

    if want_usage:
        with Stage("building function (BAG)", next_step(), total):
            buildings.building_function(run)

    with Stage("buildings (3DBAG LoD2.2)", next_step(), total):
        # OpenStreetMap, read once for everything here that needs its roads,
        # nodes and buildings: what the buildings are and what their ground
        # floors are, and later the road paint and the lights. The same cached
        # tiles the street objects read. A failed read is empty.
        if bool(config.facade.get("landmarks", True)) or want_traffic or want_solar:
            run.survey.street_osm = fetch_osm_ways(config.bbox.buffered(30.0), cache_dir=work_dir / "_osm")
        buildings.from_3dbag(run)

    if want_roofs:
        with Stage("roof textures (PDOK aerial)", next_step(), total):
            buildings.roof_textures(run)

    # The top of every bridge deck, for the things that stand on one: a tree in
    # a planter on a station deck, a parapet along a canal bridge. Read once,
    # as the bridges stage will build the decks.
    # A sign post on a bridge stands on it too; and the bridges themselves are
    # built at the heights planned here, so nothing stands beside its deck.
    if want_trees or want_barriers or want_signs or want_structures:
        surface_dsm = ensure_dsm(
            run.survey.terrain.bbox,
            work_dir,
            wcs_url=str(config.terrain["wcs_url"]),
            resolution_m=float(config.terrain["resolution_m"]),
            timeout=float(config.terrain["timeout_s"]),
            max_retries=int(config.terrain["max_retries"]),
        )
        run.survey.surface_at = raster_sampler(surface_dsm)
        structures.decks(run)

    tree_texture = None
    if want_trees:
        with Stage("trees (BGT points, AHN heights)", next_step(), total):
            run.objects.trees = build_trees(
                run.layout.bgt,
                work_dir,
                trees_cfg=config.trees,
                terrain=run.survey.terrain,
                buildings=run.objects.buildings,
                # For the water mask: lidar scatter over a canal is six metres
                # of noise, which any height threshold reads as forest.
                surfaces=run.ground.surfaces,
                # Inside the outline: a tree beside a bridge is on the bank.
                deck_at=(
                    (lambda x, y: run.works.deck_at(x, y, reach=0.0)) if run.works.deck_at is not None else None
                ),
                # A crane is not a clump of tall trees, nor a stack a hedge;
                # nor the roof over a platform, or a mast between the rails.
                keep_off=[
                    *run.ground.harbour.no_trees,
                    *(structures.tree_free_railway(run)
                      if bool(config.trees.get("detect", True)) else []),
                ],
            )
            if len(run.objects.trees):
                write_tree_list(
                    run.objects.trees, config.geo, out_dir,
                    # What each tree stands in -- street, park, water's
                    # edge, wood, garden -- for Unity's species palette.
                    class_grid=run.ground.surfaces.class_grid,
                    bbox=config.bbox,
                )
                if bool(config.trees["geometry"]):
                    tree_texture = generate_tree_texture(
                        work_dir, size_px=int(config.trees["texture_px"])
                    )

    # After the trees, whose crowns hide walls.
    if want_photos:
        with Stage("street photos (Mapillary and your own)", next_step(), total):
            run.survey.street_photos = build_street_photos(
                config.bbox,
                work_dir,
                out_dir,
                photos_cfg=config.photos,
                buildings=run.objects.buildings,
                terrain=run.survey.terrain,
                base_dir=REPO_ROOT,
                aerial_path=run.survey.aerial.path,
                trees=run.objects.trees if len(run.objects.trees) else None,
                # A photo taken on a bridge stands on its deck.
                deck_at=run.works.deck_at,
            )
            # The walls the photos reached, and the paving as they see it.
            buildings.photo_walls(run)
            ground.paving_from_photos(run)

    sign_texture = None
    if want_signs:
        with Stage("traffic signs (NDW)", next_step(), total):
            run.objects.signs = build_signs(
                config.bbox,
                work_dir,
                signs_cfg=config.signs,
                terrain=run.survey.terrain,
                # Each sign is turned to its own road section. Cached by the
                # surfaces stage when it read them; read here when it did not.
                network=fetch_centrelines(
                    config.bbox,
                    url=str(config.surfaces.get("nwb_url", NWB_URL)),
                    timeout=float(config.surfaces["timeout_s"]),
                    max_retries=int(config.surfaces["max_retries"]),
                    cache_dir=work_dir / "_bgt",
                ),
                # What a pole stands on or among: the BGT's walls and
                # fences, the decks, the ground and its walls and water, the
                # buildings.
                plan=run.layout.bgt,
                deck_plan=run.works.deck_plan,
                surfaces=run.ground.surfaces,
                buildings=run.objects.buildings,
            )
            if len(run.objects.signs):
                save_signs(run.objects.signs, work_dir / "signs.npz")
                write_sign_list(run.objects.signs, config.geo, out_dir)
                sign_texture = run.objects.signs.atlas.path

    # After the signs, whose give-way signs get their teeth painted here, and
    # before the furniture: the signal poles this draws with their lights
    # are BGT points the furniture stage would otherwise draw blank.
    traffic_texture = None
    if want_traffic:
        with Stage("traffic lights and road markings (OSM, BGT)", next_step(), total):
            run.objects.traffic = build_traffic(
                run.layout.bgt,
                work_dir,
                traffic_cfg=config.traffic,
                terrain=run.survey.terrain,
                # A zebra on a bridge lies on the deck, not on the canal bed.
                deck_at=(
                    (lambda x, y: run.works.deck_at(x, y, reach=0.0)) if run.works.deck_at is not None else None
                ),
                # Cached by the ground stage when it read it; an empty network
                # on failure, and the signs then find their road without it.
                network=fetch_centrelines(
                    config.bbox,
                    url=str(config.surfaces.get("nwb_url", NWB_URL)),
                    timeout=float(config.surfaces["timeout_s"]),
                    max_retries=int(config.surfaces["max_retries"]),
                    cache_dir=work_dir / "_bgt",
                ),
                osm=run.survey.street_osm,
                signs=run.objects.signs,
            )
            if len(run.objects.traffic):
                traffic_texture = generate_traffic_texture(work_dir)
                write_traffic_list(run.objects.traffic, config.geo, out_dir)

    if want_furniture:
        with Stage("street furniture (BGT, NDW, OpenStreetMap, Mapillary)", next_step(), total):
            roads = run.objects.traffic.roads
            if roads is None:
                roads = road_index(
                    fetch_centrelines(
                        config.bbox,
                        url=str(config.surfaces.get("nwb_url", NWB_URL)),
                        timeout=float(config.surfaces["timeout_s"]),
                        max_retries=int(config.surfaces["max_retries"]),
                        cache_dir=work_dir / "_bgt",
                    ),
                    run.survey.street_osm,
                )
            run.objects.furniture = (
                build_furniture(
                    run.layout.bgt,
                    work_dir,
                    furniture_cfg=config.furniture,
                    terrain=run.survey.terrain,
                    # The signal poles the traffic stage drew with their lights.
                    skip_types=run.objects.traffic.replaces,
                    # Each piece turned to its road.
                    roads=roads,
                    buildings=run.objects.buildings,
                    # OpenStreetMap's objects come in below, with Mapillary's,
                    # by `street_details`: one merge for both.
                    osm=None,
                    chargers=(
                        fetch_chargers(config.bbox, cache_dir=work_dir / "_bgt")
                        if bool(config.furniture.get("chargers", True))
                        else None
                    ),
                )
                if config.furniture["enabled"]
                else FurnitureSet()
            )
            run.survey.osm, found = street_details(
                config, work_dir, run.objects.furniture,
                buildings=run.objects.buildings, surfaces=run.ground.surfaces, terrain=run.survey.terrain,
                surface_at=run.survey.surface_at, street_photos=run.survey.street_photos,
            )
            if found is not None:
                run.objects.furniture = found
                save_furniture(run.objects.furniture, work_dir / "furniture.npz")
            if len(run.objects.furniture):
                run.objects.furniture_texture = generate_furniture_texture(work_dir)

    if len(run.objects.signs) and len(run.objects.furniture):
        # The BGT's bare post where NDW has the pole with its signs.
        dropped = drop_covered_posts(run.objects.furniture, run.objects.signs, sign_kind=KIND_SIGN)
        if dropped:
            run.objects.furniture.counts[FURNITURE_KINDS[KIND_SIGN]] = int(
                (run.objects.furniture.kind == KIND_SIGN).sum()
            )
            LOG.info("dropped %d BGT sign posts and Mapillary poles that an NDW pole stands on", dropped)
    if len(run.objects.furniture):
        # Everything that stands, where a pole may: one rule for the signs'
        # poles and every report of a lamppost, bin or post alike.
        site = run.objects.signs.site or site_of(
            run.layout.bgt, terrain=run.survey.terrain, deck_plan=run.works.deck_plan,
            surfaces=run.ground.surfaces, buildings=run.objects.buildings,
        )
        stood = stand_free(run.objects.furniture, site)
        run.objects.furniture.counts.update({f"stood_{key}": value for key, value in stood.items()})
        LOG.info("street furniture where a pole may stand: %d moved, %d fixed to a wall, %d left out",
                 stood["moved"], stood["mounted"], stood["dropped"])
        save_furniture(run.objects.furniture, work_dir / "furniture.npz")

    if want_barriers:
        with Stage("walls, fences and hedges (BGT)", next_step(), total):
            structures.walls_and_fences(run)

    if want_structures:
        with Stage("bridges and tunnels (BGT)", next_step(), total):
            structures.bridges_and_tunnels(run)

    if want_rails:
        with Stage("railways (BGT)", next_step(), total):
            structures.railways(run)

    if want_platforms:
        with Stage("station platforms (BGT)", next_step(), total):
            structures.station_platforms(run)

    buildings.passage_lining(run)

    with Stage("facade textures", next_step(), total):
        buildings.facade_textures(run)
        ground.paving_textures(run)

    with Stage("scene description", next_step(), total):
        # Steel, paint, wood and glass for what the furniture atlas
        # flattened to one colour each (src/kit_materials.py).
        kit = None
        if run.objects.furniture_texture is not None and bool(
            config.export.get("pbr_materials", True)
        ):
            kit = build_kit_materials(
                work_dir,
                size_px=int(config.export.get("pbr_texture_px", 1024)),
                photo=bool(config.export.get("pbr_photo_textures", True)),
            )
        # The kit's modelled pieces (assets/kit), for the furniture's kinds
        # that have one (src/kit_models.py).
        models = write_kit_models(work_dir) if run.objects.furniture_texture is not None else None
        write_scene_description(
            name=config.name,
            geo=config.geo,
            terrain=run.survey.terrain,
            aerial=run.survey.aerial,
            export_cfg=config.export,
            work_dir=work_dir,
            tree_texture=tree_texture,
            furniture_texture=run.objects.furniture_texture,
            sign_texture=sign_texture,
            traffic_texture=traffic_texture,
            furniture_cfg=config.furniture,
            furniture_models=models.name if models is not None else None,
            kit=kit,
            buildings=buildings.scene(run),
            ground=ground.scene(run),
        )

    if not args.skip_blender:
        with Stage("Blender scene build and FBX export", next_step(), total):
            run_blender_stage(
                work_dir, out_dir, args.blender, str(config.export["fbx_name"])
            )

    furniture, photo_textures = run.objects.furniture, run.objects.photo_textures
    with Stage("metadata and validation", total, total):
        ground_blocks = ground.metadata(run)
        building_blocks = buildings.metadata(run)
        metadata = build_metadata(
            name=config.name,
            geo=config.geo,
            terrain=run.survey.terrain,
            aerial=run.survey.aerial,
            buildings=building_blocks.pop("buildings"),
            materials=building_blocks.pop("materials"),
            lod=str(config.buildings["lod"]),
            ahn_model=str(config.terrain["ahn_model"]),
            trees=run.objects.trees,
            extra={
                "surfaces": ground_blocks.pop("surfaces"),
                "street_furniture": furniture.stats(),
                "traffic_signs": run.objects.signs.stats(),
                "landmarks": building_blocks.pop("landmarks"),
                "traffic": run.objects.traffic.stats(),
                # The walls, fences and hedges, the guardrails, the railways,
                # the platforms and the structures.
                **ground_blocks,
                "building_function": building_blocks.pop("building_function"),
                **(
                    {"street_photos": {
                        **run.survey.street_photos.stats(),
                        **({"photo_textures": photo_textures.stats()}
                           if photo_textures is not None and len(photo_textures) else {}),
                    }} if want_photos else {}
                ),
                # Every wall drawn for itself, and the roofs' own photo.
                **building_blocks,
                # What to collide with and where to stand, which are
                # questions about the FBX and so belong next to it rather
                # than in work/. Read back from the Blender stage's own
                # summary: this says what was drawn, not what was asked for.
                **_blender_metadata(work_dir),
            },
        )
        write_metadata(metadata, out_dir, str(config.export["metadata_name"]))
        from src.street_objects import SOURCE_MAPILLARY, SOURCE_OSM

        drawn_from = (
            {int(v) for v in furniture.source} if furniture.source is not None else set()
        )
        # What the ground's and the buildings' stages drew from: OpenStreetMap
        # for flights of steps and for the buildings' kinds and ground floors,
        # the water boards, TOP10NL, the monuments and the turbines.
        credited = ground.credits(run) | buildings.credits(run)
        write_attribution(
            out_dir,
            mapillary=run.survey.street_photos.uses_mapillary,
            # The road paint and lights read OpenStreetMap too.
            osm=SOURCE_OSM in drawn_from or run.objects.traffic.used_osm or "osm" in credited,
            mapillary_objects=SOURCE_MAPILLARY in drawn_from,
            mapillary_textures=bool(
                photo_textures is not None
                and any(
                    pid.startswith("mly_")
                    for ids in photo_textures.sources.values() for pid in ids
                )
            ),
            chargers=bool(len(furniture) and (furniture.kind == KIND_CHARGER).any()),
            extra=tuple(sorted(credited - {"osm"})),
        )

        # Every check of every module in src/checks/, in its place.
        report = run_checks(CheckReport(), run)
        write_report(report, work_dir / "validation.json")

    if args.photo_checks and not args.skip_blender and want_photos and run.survey.street_photos.coverage is not None:
        # The comparison that started all this: a street photo next to the
        # model seen from the same spot.
        from src.photo_match import write_photo_matches

        try:
            written = write_photo_matches(
                run.survey.street_photos,
                photo_textures,
                out_dir / str(config.export.get("blend_name", "model.blend")),
                out_dir,
                origin_rd=config.geo.origin,
                z_offset=float(json.loads((work_dir / "scene.json").read_text())["ground_z_offset_nap"]),
                blender_command=lambda script, extra: run_blender_script(
                    script.name, extra, args.blender
                ),
            )
            LOG.info("photo and model side by side: %d views in photo_checks/", len(written))
        except Exception as exc:  # noqa: BLE001 - a check never fails a build
            LOG.warning("photo and model side by side not rendered: %s", exc)

    LOG.info("=" * 72)
    LOG.info("%s", report.summary())
    for check in report.failures:
        LOG.error("%s", check)
    for check in report.warnings:
        LOG.warning("%s", check)

    if report.ok:
        LOG.info("output written to %s", out_dir)
        for path in sorted(out_dir.iterdir()):
            LOG.info("  %s (%.2f MB)", path.name, path.stat().st_size / 1e6)
    return 0 if report.ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a textured 3D model of a Dutch bbox for Unity.",
    )
    parser.add_argument(
        "--config", default=str(REPO_ROOT / "config.json"), help="path to config.json"
    )
    parser.add_argument(
        "--blender",
        default=None,
        help="Blender executable; defaults to one on PATH, else the pip bpy module",
    )
    parser.add_argument(
        "--skip-blender",
        action="store_true",
        help="run the data stages only and stop before the scene build",
    )
    parser.add_argument(
        "--skip-reimport-check",
        action="store_true",
        help="skip re-importing the exported FBX to re-measure it",
    )
    parser.add_argument(
        "--photo-checks",
        action="store_true",
        help="with street photos, also render the model beside a few of them, "
        "from where each was taken (photo_checks/match_*.jpg)",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="do not check the data services are reachable before starting",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="build from what an earlier run downloaded into work/<area>/, "
        "without the network; a missing download stops the run. "
        "Implies --skip-preflight",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="write the model here instead of output/<name>/",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    setup_logging(args.verbose)

    try:
        config = load_config(args.config)
    except (ValueError, FileNotFoundError) as exc:
        LOG.error("%s", exc)
        return 2

    started = time.time()
    completed = False
    try:
        code = run(config, args)
        completed = True
    except KeyboardInterrupt:
        LOG.error("interrupted")
        return 130
    except ServiceError as exc:
        # A download the model cannot do without: what went wrong in one line,
        # as no setting and no code here is at fault.
        LOG.error("the build stopped: %s", exc)
        LOG.debug("where it stopped", exc_info=True)
        return 1
    finally:
        # Written even on failure: a partial run still says what the stages
        # that did complete actually cost on this machine. Only a run that
        # reached the end is used to calibrate the estimate.
        write_timings(
            config,
            config.work_dir(REPO_ROOT),
            time.time() - started,
            args,
            completed=completed,
        )
    LOG.info("total runtime %.1fs", time.time() - started)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
