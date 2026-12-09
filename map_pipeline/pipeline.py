#!/usr/bin/env python3
"""Orchestrator: bbox in, textured FBX plus aerial plus metadata out.

    python pipeline.py --config config.json

The Python stages fetch and prepare everything into ``work/<area>/``, then the
Blender stage builds the scene and exports:

    blender --background --python blender/process.py -- --work work/<area> --out output/<area>

Blender is found in this order: an explicit ``--blender`` path, then a
``blender`` executable on PATH, then the pip ``bpy`` module driven through this
interpreter. Any of the three produces the same output.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

if __name__ == "__main__":
    # Before the imports below, which need these packages: a missing one is
    # then a clear message in the first second rather than a traceback from
    # whichever stage first reaches for it.
    from src.dependencies import report_missing

    if report_missing():
        raise SystemExit(2)

from src.bgt import fetch_current as bgt_fetch  # noqa: E402
from src.bgt import fetch_current  # noqa: E402
from src.bgt import use_cache as bgt_cache  # noqa: E402
from src.guardrails import GuardrailSet, build_guardrails  # noqa: E402
from src.harbour import HarbourSet, build_harbour  # noqa: E402
from src.railings import guarded_area  # noqa: E402
from src.buildings import build_buildings  # noqa: E402
from src.config import PipelineConfig, load_config  # noqa: E402
from src.elevation import (  # noqa: E402
    build_terrain,
    ensure_dsm,
    lower_under,
    mesh_survey_error,
    raster_sampler,
)
from src.terrain_mesh import build_terrain_mesh  # noqa: E402
from src.passages import fetch_passage_areas  # noqa: E402
from src.layered import build_layered_ground  # noqa: E402
from src.layered import MOTORWAY, build_layered_ground  # noqa: E402
from src.nwb import NWB_URL, fetch_centrelines  # noqa: E402
from src.roads import (  # noqa: E402
    TERRAIN_CLEARANCE_M,
    road_top,
    road_underside,
)
from src.export import (  # noqa: E402
    build_metadata,
    write_attribution,
    write_metadata,
    write_scene_description,
)
from src.http_util import host_of, keep_downloads, probe_targets  # noqa: E402
from src.sources import (  # noqa: E402
    BY_ID,
    down_sources,
    enabled_sources,
    health_targets,
)
from src.facade import (  # noqa: E402
    CAR_PAINT,
    GROUND_STYLES,
    LookPlan,
    generate_facade_textures,
    generate_fence_texture,
    generate_furniture_texture,
    generate_rail_texture,
    generate_structure_texture,
    generate_tree_texture,
    generate_vehicle_texture,
    generate_water_texture,
)
from src.barriers import BarrierSet, build_barriers  # noqa: E402
from src.kit_materials import build_kit_materials  # noqa: E402
from src.furniture import KIND_NAMES as FURNITURE_KINDS  # noqa: E402
from src.furniture import KIND_SIGN, FurnitureSet, build_furniture, save_furniture  # noqa: E402
from src.signs import (  # noqa: E402
    SignSet,
    build_signs,
    drop_covered_posts,
    save_signs,
    write_sign_list,
)
from src.furniture import KIND_CHARGER, fetch_chargers  # noqa: E402
from src.osm_ways import fetch_osm_ways  # noqa: E402
from src.traffic import (  # noqa: E402
    TrafficSet,
    build_traffic,
    generate_traffic_texture,
    road_index,
    write_traffic_list,
)
from src.imagery import build_aerial  # noqa: E402
from src.rails import KIND_NAMES as RAIL_KIND_NAMES  # noqa: E402
from src.rails import RailSet, build_rails, draw_rails, save_rails  # noqa: E402
from src.platforms import (  # noqa: E402
    PlatformSet,
    StationPlan,
    build_platforms,
    no_trees as railway_without_trees,
    plan_stations,
    save_platforms,
    station_layout,
    write_station_list,
)
from src.structures import KIND_NAMES as STRUCTURE_KIND_NAMES  # noqa: E402
from src.structures import deck_outlines, fill_approaches, fill_under_decks  # noqa: E402
from src.structures import (  # noqa: E402
    StructureSet,
    build_structures,
    lift_area_tunnels,
    plan_area_tunnels,
    plan_decks,
    save_structures,
    write_bridge_list,
)
from src.tunnels import hole_lid, mouth_holes, mouths, seat_mouths  # noqa: E402
from src.waterworks import fetch_waterworks  # noqa: E402
from src.doors import door_meshes  # noqa: E402
from src.landmarks import fetch_landmarks, landmark_meshes, save_landmarks  # noqa: E402
from src.solar import solar_meshes  # noqa: E402
from src.surfaces import (  # noqa: E402
    CLASS_NAMES,
    SurfaceSet,
    blend_surface_detail,
    build_surfaces,
    save_surfaces,
    write_land_cover,
)
from src.relight import remove_cast_shadows  # noqa: E402
from src.roofs import RoofAtlas, build_roof_atlas, roof_settings  # noqa: E402
from src.trees import (  # noqa: E402
    TreeSet,
    bake_canopy_shade,
    build_trees,
    write_tree_list,
)
from src.usage import UsageSet, fetch_usage  # noqa: E402
from src.street_photos import StreetPhotoResult, build_street_photos  # noqa: E402
from src.vehicles import (  # noqa: E402
    VehicleSet,
    build_vehicles,
    save_vehicles,
    write_spawn_list,
)
from src.validate import (  # noqa: E402
    check_photo_textures,
    check_street_photos,
    CheckReport,
    check_aerial,
    check_bbox,
    check_buildings,
    check_buildings_on_terrain,
    check_built_terrain,
    check_export,
    check_fbx_reimport,
    check_barriers,
    check_layered,
    check_furniture,
    check_passages,
    check_roof_atlas,
    check_traffic,
    check_rails,
    check_platforms,
    check_signs,
    check_structures,
    check_vehicles,
    check_guardrails,
    check_harbour,
    check_surfaces,
    check_terrain,
    check_terrain_mesh,
    check_trees,
    write_report,
)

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
            # Rendering previews costs more than every data stage put together,
            # and it happens outside the timed stages, so calibration needs to
            # know whether it ran.
            "preview": bool(args.preview) if args is not None else False,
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
        "process.py",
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


def _open_tunnel_mouths(structures, config, terrain, ground_layers, surfaces, work_dir) -> dict:
    """Open the ground at every tunnel mouth, and save the ground again.

    The survey style's way. The layered ground knows the mouths before it is
    built and is cut away behind each instead (`tunnels.mouth_holes`).
    """
    import shapely

    from src.tunnels import mouths, open_mouths

    openings = mouths(structures.tunnels, area=shapely.box(*config.bbox.as_list()))
    if not openings:
        return {"mouths_opened": 0}
    counts = {"mouths_opened": len(openings), "ground_faces_cut": 0}
    if ground_layers is not None:
        cut = open_mouths(
            ground_layers.mesh, openings,
            face_arrays=("face_kind", "face_part", (ground_layers, "face_material"),
                         (ground_layers, "face_object")),
        )
        counts["ground_faces_cut"] += cut["faces_cut"]
        ground_layers.save(work_dir)
        terrain.save(work_dir)
    elif getattr(terrain, "mesh", None) is not None:
        cut = open_mouths(terrain.mesh, openings, face_arrays=("face_kind", "face_part"))
        counts["ground_faces_cut"] += cut["faces_cut"]
        terrain.save(work_dir)
    roads = getattr(surfaces, "road_mesh", None)
    if roads is not None and len(roads):
        cut = open_mouths(
            roads, openings,
            face_arrays=("face_class", "face_level", "face_object", "face_kind"),
            loop_arrays=("loop_uv",),
        )
        counts["road_faces_cut"] = cut["faces_cut"]
        if cut["faces_cut"] or cut["vertices_moved"]:
            # The checks read the roads as triangles; as they are now.
            tris, owner = roads.triangles()
            surfaces.road_tris = tris
            surfaces.road_tri_class = roads.face_class[owner].astype("int32")
            surfaces.road_tri_level = roads.face_level[owner].astype("int32")
            save_surfaces(surfaces, config.bbox, work_dir)
    LOG.info(
        "tunnel mouths: %d opened, %d ground faces cut",
        counts["mouths_opened"], counts["ground_faces_cut"],
    )
    return counts


def _collision_metadata(work_dir: Path) -> dict:
    """The collision block for metadata.json, read back from Blender's summary.

    Read back rather than rebuilt from the config, so it reports what the FBX
    actually holds. A run with `--skip-blender`, or one where the proxies were
    off, contributes nothing and the key stays out of the metadata entirely
    rather than appearing empty.
    """
    path = work_dir / "blender_summary.json"
    if not path.is_file():
        return {}
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    collision = summary.get("collision") or {}
    return {"collision": collision} if collision.get("objects") else {}


def _deck_paving(surfaces) -> str | None:
    """What the streets on the bridges are paved with: the BGT's road parts
    above the ground, by the area of each material."""
    import numpy as np

    areas = [a for a in getattr(surfaces, "areas", None) or () if a.level >= 1]
    if not areas:
        return None
    total: dict[str, float] = {}
    for area in areas:
        ring = np.asarray(area.rings[0], dtype=np.float64)
        x, y = ring[:, 0], ring[:, 1]
        size = 0.5 * abs(float((x * np.roll(y, -1) - y * np.roll(x, -1)).sum()))
        total[area.material] = total.get(area.material, 0.0) + size
    return max(total, key=total.get) if total else None


def wall_footprints(surfaces):
    """The cellar walls' footprints, as the werf walls stand on them."""
    import numpy as np
    import shapely

    from src.werf import wall_band

    bands = [wall_band(w) for w in getattr(surfaces, "walls", None) or ()]
    bands = [b for b in bands if not b.is_empty]
    return shapely.union_all(np.array(bands, dtype=object)) if bands else None


def tree_free_railway(config, work_dir: Path) -> list:
    """Where the tree detector keeps off the railway (`platforms.no_trees`).

    Read ten stages before the railway is built, and whether or not it is:
    a roof edge taken for a tree is no tree with the tracks left out either.
    The BGT's tracks and platforms are cached, so the railways stage reads
    them again for nothing. A soft source: without it the trees are found as
    they were.
    """
    try:
        tracks = build_rails(config.bbox, work_dir, rails_cfg=config.rails, terrain=None)
        return railway_without_trees(
            config.bbox,
            tracks,
            fetch_kwargs={
                "page_limit": int(config.rails.get("page_limit", 1000)),
                "timeout": float(config.rails.get("timeout_s", 180)),
                "max_retries": int(config.rails.get("max_retries", 4)),
                "max_pages": int(config.rails.get("max_pages", 200)),
            },
        )
    except Exception as exc:  # noqa: BLE001 - the trees do not stand or fall by it
        LOG.warning(
            "the railway could not be read for the trees (%s); a canopy peak on a "
            "platform or between the rails is kept as a tree", exc,
        )
        return []


def stair_outlines(surfaces) -> list:
    """The BGT's flights of public steps ("voetpad op trap"), as polygons."""
    import numpy as np
    import shapely

    from src.layered import is_stair
    from src.terrain_mesh import _polygonal

    out = []
    for area in getattr(surfaces, "areas", None) or ():
        if area.level != 0 or not is_stair(area.functie):
            continue
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in area.rings]
        rings = [r for r in rings if len(r) >= 4]
        if rings:
            polygon = _polygonal(shapely.make_valid(shapely.Polygon(rings[0], rings[1:])))
            if not polygon.is_empty:
                out.append(polygon)
    return out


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


def layered_scene(
    config: PipelineConfig, ground, harbour=None, guardrails=None, paving=None, werf_files=None,
) -> dict:
    """What the Blender stage needs to build the modellers' ground."""
    settings = config.layered
    curb = settings["curb"]
    return {
        "file": "layered_ground.npz",
        "prefix": str(settings["prefix"]),
        "kerbs": bool(settings.get("kerbs", True)),
        # The curb generator's own inputs, by the names its interface uses.
        "curb": {
            "Width": float(curb["width_m"]),
            "Height": float(curb["height_m"]),
            "Height Offset Curb": float(curb["height_offset_curb_m"]),
            "Curb Slant": float(curb["slant"]),
            "Bevel": float(curb["bevel_m"]),
            "Bevel Inner": float(curb["bevel_inner_m"]),
            "Walkway Height Offset": float(curb["walkway_height_offset_m"]),
            "Bevel Curb Outer": bool(curb["bevel_curb_outer"]),
            "Bevel Curb Inner": bool(curb["bevel_curb_inner"]),
            "Smooth by Angle": math.radians(float(curb["smooth_angle_deg"])),
        },
        "water_surface": bool(settings.get("water_surface", True)),
        "harbour": "harbour.npz" if harbour is not None and len(harbour) else "",
        "guardrails": "guardrails.npz" if guardrails is not None and len(guardrails) else "",
        "water_level_offset_m": float(settings.get("water_level_offset_m", 0.0)),
        "walkway_material": str(curb.get("walkway_material") or ""),
        "curb_material": str(curb.get("curb_material") or "Beton"),
        # Photographed paving per material (`src/paving.py`); a material not
        # here keeps its flat colour.
        "paving": dict(paving or {}),
        # Beside photographed paving the hand-made file's white kerb glares:
        # grey concrete, as kerbs are.
        "curb_rgb": [0.3, 0.3, 0.29] if paving else None,
        # The walls between canal streets and their wharves (`src/werf.py`).
        "werf": (
            {
                "file": "werf.npz", "texture": werf_files[0].name, "normal": werf_files[1].name,
                # The quays of a street with cellar walls are its old brick too.
                "brick": werf_files[2].name, "brick_normal": werf_files[3].name,
            }
            if werf_files else {}
        ),
        "stats": {
            k: v for k, v in ground.stats.items()
            if k in ("faces", "vertices", "quad_share", "grid_error_max_m")
        },
    }


def apply_street_photos(
    buildings, street_photos, config: PipelineConfig, work_dir: Path, out_dir: Path,
    *, terrain=None, trees=None, surfaces=None,
):
    """Draw the buildings the photos reached from what the photos gave.

    The buildings file was written before any photo was looked at, so it is
    written again, once, with everything: the storeys the photos counted,
    the bay widths they measured, each read wall pointed at its observed
    style, and the walls that wear their photos pointed at the atlas.
    Returns ``(observed plan or None, photo textures)``.
    """
    from src.buildings import assign_facade_slots, save_buildings
    from src.facade import LookPlan
    from src.facade_observed import apply_floors, plan_observed
    from src.street_photos import bake_photo_textures

    variants = int(config.facade["variants"])
    faces = street_photos.coverage.faces if street_photos.coverage else []
    observed = None
    changed = 0
    if street_photos.facades:
        observed = plan_observed(
            street_photos.facades,
            buildings,
            n_variants=variants,
            max_styles=int(config.photos.get("observed_styles_max", 24)),
            face_keys={i: face.key for i, face in enumerate(faces)},
        )
        changed = apply_floors(buildings, observed)

    textures = bake_photo_textures(
        street_photos, buildings, work_dir, out_dir,
        photos_cfg=config.photos, terrain=terrain, trees=trees, surfaces=surfaces,
        observed=observed, n_variants=variants,
    )
    if config.facade.get("drawn_walls", True):
        # Every exposed wall drawn for itself, as the photos measured it where
        # they read it well; a photo texture, where asked for, keeps its wall.
        from src.wall_atlas import combine, draw_walls

        drawn = draw_walls(
            buildings, faces, work_dir, out_dir, facade_cfg=config.facade,
            layouts=street_photos.layouts, facades=street_photos.facades,
            skip_keys=textures.placements.keys(),
        )
        textures = combine(textures, drawn)
    if observed is None and not len(textures):
        return None, textures

    style_index, plan = assign_facade_slots(buildings, variants, config.facade)
    # The era allocation must not move: the facade stage generates exactly
    # the looks the buildings were first numbered against.
    if buildings.facade_looks and tuple(plan.per_era) != tuple(buildings.facade_looks):
        plan = LookPlan(buildings.facade_looks)
    face_style = {}
    if observed is not None:
        for index, look in observed.look_of.items():
            style_index[index] = plan.total_slots + look
        face_style = {key: plan.total_slots + look for key, look in observed.face_look.items()}
    save_buildings(
        buildings,
        work_dir / "buildings.npz",
        style_index=style_index,
        facade_cfg=config.facade,
        face_style=face_style,
        face_tile_width=observed.face_tile_m if observed is not None else None,
        photo_textures=textures,
    )
    if observed is not None:
        LOG.info(
            "facades from photos: %d walls of %d buildings drawn from %d measured "
            "styles, %d with measured bays, %d storey counts changed",
            len(observed.face_look), len(observed.look_of), len(observed.styles),
            len(observed.face_tile_m), changed,
        )
    return observed, textures


def draw_walls_without_photos(buildings, config: PipelineConfig, work_dir: Path, out_dir: Path):
    """The drawn walls for a run without street photos: every exposed wall
    laid out from the registers. Rewrites the buildings file to wear them.
    Returns the texture set, empty when there is nothing to draw."""
    from src.buildings import assign_facade_slots, save_buildings
    from src.facade import LookPlan
    from src.photo_coverage import _SegmentIndex, mark_exposed, wall_faces
    from src.photo_textures import PhotoTextureSet
    from src.wall_atlas import draw_walls

    if not config.facade.get("drawn_walls", True):
        return PhotoTextureSet()
    faces = wall_faces(buildings)
    mark_exposed(faces, _SegmentIndex(faces))
    textures = draw_walls(buildings, faces, work_dir, out_dir, facade_cfg=config.facade)
    if not len(textures):
        return textures
    variants = int(config.facade["variants"])
    style_index, plan = assign_facade_slots(buildings, variants, config.facade)
    if buildings.facade_looks and tuple(plan.per_era) != tuple(buildings.facade_looks):
        plan = LookPlan(buildings.facade_looks)
    save_buildings(
        buildings, work_dir / "buildings.npz", style_index=style_index,
        facade_cfg=config.facade, photo_textures=textures,
    )
    return textures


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

    layered = config.style == "layered"
    want_trees = bool(config.trees["enabled"])
    # The layered ground is made of the BGT surfaces, so it needs them even
    # with water and land cover both off.
    want_surfaces = bool(
        config.surfaces["water"] or config.surfaces["land_cover"] or layered
    )
    want_furniture = bool(config.furniture["enabled"] or config.furniture.get("osm"))
    want_signs = bool(config.signs["enabled"])
    # Lights and road paint; the signs are the signs stage's.
    want_traffic = any(
        bool(config.traffic.get(key)) for key in ("signals", "markings", "covers")
    )
    want_barriers = bool(config.barriers["enabled"])
    want_usage = bool(config.usage["enabled"])
    want_vehicles = bool(config.vehicles["cars"] or config.vehicles["boats"])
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

    # Five fixed stages, plus aerial relighting and the terrain mesh, plus
    # the optional sources, plus Blender.
    total = 7 + sum(
        (
            want_trees, want_surfaces, want_furniture, want_signs, want_barriers,
            want_usage, want_roofs, want_traffic,
            want_vehicles, want_rails, want_platforms, want_structures, want_photos,
        )
    ) + (0 if args.skip_blender else 1)
    step = 0

    def next_step() -> int:
        nonlocal step
        step += 1
        return step

    with Stage("terrain (AHN DTM)", next_step(), total):
        # Cache BGT responses under this run, so a re-run over the same area
        # starts without waiting on the slowest service it uses.
        bgt_cache(work_dir)
        terrain = build_terrain(config.bbox, work_dir, terrain_cfg=config.terrain)

    with Stage("aerial imagery (PDOK)", next_step(), total):
        aerial = build_aerial(config.bbox, work_dir, aerial_cfg=config.aerial)

    surfaces = SurfaceSet()
    canal_decks = ()
    water_texture = None
    level_dsm = None
    if want_surfaces:
        with Stage(
            "ground surfaces (BGT roads, paving and green)"
            if layered
            else "ground surfaces (BGT water and land cover)",
            next_step(),
            total,
        ):
            # A road on a bridge takes its height from the surface model, so
            # that has to be here before the road geometry is built.
            deck_dsm = None
            # The surface model also reads the water levels: the bare-earth
            # model has next to nothing over water, and what it has is ships.
            if bool(config.surfaces.get("road_geometry", True)) or bool(
                config.surfaces.get("water", True)
            ):
                bridge_dsm = ensure_dsm(
                    terrain.bbox,
                    work_dir,
                    wcs_url=str(config.terrain["wcs_url"]),
                    resolution_m=float(config.terrain["resolution_m"]),
                    timeout=float(config.terrain["timeout_s"]),
                    max_retries=int(config.terrain["max_retries"]),
                )
                level_dsm = bridge_dsm
                if bridge_dsm and bool(config.surfaces.get("road_geometry", True)):
                    deck_dsm = raster_sampler(bridge_dsm)

            # The national road network, for where to cut across each street.
            # A failed fetch is an empty network, not a failed run.
            network = None
            if bool(config.surfaces.get("road_geometry", True)):
                network = fetch_centrelines(
                    config.bbox,
                    url=str(config.surfaces.get("nwb_url", NWB_URL)),
                    timeout=float(config.surfaces["timeout_s"]),
                    max_retries=int(config.surfaces["max_retries"]),
                    cache_dir=work_dir / "_bgt",
                )

            # The survey has no ground on a canal bridge's ramps: AHN files
            # them with the bridge, and the hole, filled in from all round,
            # sank every street into the canal at the bridge. Filled from the
            # street side instead, once the water is known and before the
            # roads, or anything else, are laid on the ground. And under a
            # viaduct the ground is the road that runs under it, not the
            # embankment either side nor the deck the survey read as ground.
            approaches = {}

            def mend_approaches(water):
                approaches["decks"] = deck_outlines(
                    config.bbox, structures_cfg=config.structures, water=water,
                )
                filled = fill_approaches(terrain, approaches["decks"], water=water)
                if filled:
                    LOG.info("%d terrain nodes on the streets up to bridges filled "
                             "from the street", filled)
                if config.structures.get("ground_under_decks", True):
                    approaches["under"] = fill_under_decks(
                        terrain, config.bbox, structures_cfg=config.structures, water=water,
                        dsm_at=deck_dsm or (raster_sampler(level_dsm) if level_dsm else None),
                    )

            surfaces = build_surfaces(
                config.bbox,
                work_dir,
                surfaces_cfg=config.surfaces,
                terrain=terrain,
                deck_sampler=deck_dsm,
                network=network,
                # The modellers' style draws every road, verge and island
                # polygon as a layer of its own.
                keep_areas=layered,
                level_raster=level_dsm,
                before_roads=(
                    mend_approaches
                    if want_structures and config.structures.get("bridges", True)
                    else None
                ),
            )
            canal_decks = approaches.get("decks", ())
            if surfaces.class_grid is not None:
                write_land_cover(surfaces, config.bbox, out_dir)
            # The layered style draws its water in a flat colour of its own,
            # not the photo texture.
            if surfaces.water and not layered:
                water_texture = generate_water_texture(work_dir)

    usage = UsageSet()
    if want_usage:
        with Stage("building function (BAG)", next_step(), total):
            usage = fetch_usage(config.bbox, usage_cfg=config.usage)

    with Stage("buildings (3DBAG LoD2.2)", next_step(), total):
        # The roads, water and platforms at ground level, for a tunnel through
        # every building standing over one. The surfaces stage has read most
        # of them already, so they come back from the run's cache.
        passage_areas = None
        if bool((config.buildings.get("passages") or {}).get("enabled", True)):
            passage_areas = fetch_passage_areas(
                config.bbox,
                bgt_fetch,
                {
                    "page_limit": int(config.surfaces["page_limit"]),
                    "timeout": float(config.surfaces["timeout_s"]),
                    "max_retries": int(config.surfaces["max_retries"]),
                    "max_pages": int(config.surfaces["max_pages"]),
                },
            )
        landmarks = (
            fetch_landmarks(config.bbox, cache_dir=work_dir / "_bgt")
            if bool(config.facade.get("landmarks", True)) else None
        )
        # OpenStreetMap, read once for everything here that needs its roads,
        # nodes and buildings: what the buildings are and what their ground
        # floors are, and later the road paint and the lights. The same cached
        # tiles the street objects read. A failed read is empty.
        street_osm = None
        if bool(config.facade.get("landmarks", True)) or want_traffic or want_solar:
            street_osm = fetch_osm_ways(config.bbox.buffered(30.0), cache_dir=work_dir / "_osm")
        buildings = build_buildings(
            config.bbox,
            work_dir,
            buildings_cfg=config.buildings,
            terrain_sampler=terrain.sample,
            facade_variants=int(config.facade["variants"]),
            ground_floor_height_m=(
                float(config.facade["ground_floor_height_m"])
                if config.facade["ground_floor"]
                else None
            ),
            usage=usage if len(usage) else None,
            facade_cfg=config.facade,
            passage_areas=passage_areas,
            # Churches, towers and rijksmonumenten, from TOP10NL and the
            # monument register; a failure costs only the improvement.
            landmarks=landmarks,
            osm=street_osm if bool(config.facade.get("landmarks", True)) else None,
        )
        # Sails on the windmills the register names, and the wind turbines;
        # a door in the closed walls of every shed, barn and kiosk.
        landmark_file = None
        shapes = landmark_meshes(buildings, landmarks, terrain)
        shapes.update(door_meshes(buildings, osm=street_osm, terrain=terrain))
        # The solar panels OpenStreetMap maps, in the parks and on the roofs.
        if want_solar and street_osm:
            solar, buildings.solar_stats = solar_meshes(street_osm, buildings, terrain, config.bbox)
            shapes.update(solar)
        if shapes:
            landmark_file = save_landmarks(shapes, work_dir / "landmarks.npz")

    roof_atlas = RoofAtlas(None, note="switched off (buildings.roof_cm is 0)")
    if want_roofs:
        with Stage("roof textures (PDOK aerial)", next_step(), total):
            # Only where the roofs are, finer than the ground. The sun comes
            # out of it with the ground's, in the relighting stage.
            roof_atlas = build_roof_atlas(
                config.bbox,
                work_dir,
                roofs=[b.roof_tris for b in buildings.buildings],
                buildings_cfg=config.buildings,
                aerial_cfg=config.aerial,
                ground_m_per_px=aerial.resolution_m,
                layer_name=aerial.layer_name,
            )

    ground_layers = None
    harbour = HarbourSet()
    werf = None
    werf_files = None
    guardrails = GuardrailSet()
    # The tunnels, when the layered ground has to know their mouths first.
    early_tunnels = None
    mouth_list = []
    mouths_cut = None
    if layered:
        with Stage("terrain and ground layers", next_step(), total):
            # The modellers' ground: a coarse terrain within tolerance of the
            # survey, the roads, walkways and grass lying on it as objects of
            # their own. Built before anything is placed, which then stands on
            # whichever layer is under it.
            settings = config.layered
            curb = settings["curb"]
            # The bare-earth survey as fetched, before any smoothing: only the
            # DTM is bare earth, a DSM would read every parked car as a kerb.
            dtm_tif = work_dir / f"ahn_{str(config.terrain['ahn_model']).lower()}.tif"
            if str(config.terrain["ahn_model"]).upper() != "DTM":
                dtm_tif = work_dir / "ahn_dtm.tif"
            # The tunnels' mouths, before the ground: it is cut away behind
            # each as it is built (`tunnels.mouth_holes`), not bent into
            # shape afterwards. Read off the survey, so the same mouths the
            # structures stage would find.
            if want_structures and config.structures["tunnels"]:
                import shapely

                early_tunnels = plan_area_tunnels(
                    config.bbox, config.structures, terrain,
                    water=surfaces.water if want_surfaces else None,
                )
                mouth_list = mouths(early_tunnels, area=shapely.box(*config.bbox.as_list()))
                # Over an underpass the survey saw a deck, not ground, and
                # the grid filled the gap from the cutting floors: through
                # the tunnel's roof. Up to what stands on it, first.
                lifted = lift_area_tunnels(
                    terrain, early_tunnels, water=surfaces.water if want_surfaces else None,
                )
                if lifted["nodes_lifted"]:
                    LOG.info(
                        "ground over the tunnels: %d grid nodes lifted to what stands on them "
                        "(median %.2f m, at most %.2f m)",
                        lifted["nodes_lifted"], lifted["median_lift_m"], lifted["largest_lift_m"],
                    )
            ground_layers = build_layered_ground(
                terrain,
                surfaces.areas,
                prefix=str(settings["prefix"]),
                tolerance_m=float(settings["tolerance_m"]),
                outline_m=float(settings["outline_m"]),
                walkway_raise_m=(
                    float(curb["height_m"]) - float(curb["height_offset_curb_m"])
                    if settings.get("kerbs", True)
                    else 0.0
                ),
                # Carved in as ditches and canals; no water surface is drawn.
                water=surfaces.water,
                quays=surfaces.quays,
                ditch_depth_m=float(settings["ditch_depth_m"]),
                mesher=str(settings["mesher"]),
                square_m=float(settings["square_m"]),
                # The survey at its own half metre: a kerb of 6 cm is a step
                # there and a slope on the terrain's grid.
                ground_at=(
                    raster_sampler(dtm_tif)
                    if settings.get("kerbs", True) and settings.get("flush_walkways", True)
                    and dtm_tif.is_file()
                    else None
                ),
                # The walls between a canal street and its wharf: the ground
                # drops at them rather than down a bank.
                walls=surfaces.walls if settings.get("werven", True) else (),
                # The ground under a canal bridge is the ground beside it.
                under_decks=canal_decks,
                # No ground just behind a tunnel's mouth: its cap is there.
                holes=mouth_holes(mouth_list),
            )
            if mouth_list:
                # The road in the cutting meets the tunnel's floor exactly.
                seated = seat_mouths(ground_layers.mesh, mouth_list, ground_at=terrain.sample)
                # A track or a street crossing over the hole stands on its lid.
                ground_layers.mesh.lid = hole_lid(mouth_list, ground_at=terrain.sample)
                ground_layers.mesh.mouths = [m.line for m in mouth_list]
                early_tunnels.ground_cut = True
                mouths_cut = {
                    "mouths_opened": len(mouth_list),
                    "ground_faces_cut": int(ground_layers.stats.get("holes_faces_left_out", 0)),
                    "mouth_points_seated": seated["points_seated"],
                    "mouth_points_left_at_survey": seated["points_left"],
                    "mouth_seat_largest_m": seated["largest_move_m"],
                    "grid_nodes_lifted_over_tunnels": lifted["nodes_lifted"],
                    "grid_lift_over_tunnels_largest_m": lifted["largest_lift_m"],
                }
                LOG.info(
                    "tunnel mouths: %d cut into the ground, %d faces left out; "
                    "%d points on the mouth lines set on the floor (at most %.2f m), "
                    "%d beside the cutting left as surveyed",
                    len(mouth_list), mouths_cut["ground_faces_cut"],
                    seated["points_seated"], seated["largest_move_m"], seated["points_left"],
                )
            terrain.mesh = ground_layers.mesh
            terrain.layers = ground_layers
            ground_layers.save(work_dir)
            error = mesh_survey_error(terrain, tolerance_m=float(settings["tolerance_m"]))
            if error:
                terrain.survey_error = error
                LOG.info(
                    "terrain within %.3f m of the survey on 95%% of the ground, "
                    "%.3f m on 99%%",
                    error["p95_m"],
                    error["p99_m"],
                )
            terrain.save(work_dir)
            bgt_kwargs = {
                "page_limit": int(config.surfaces["page_limit"]),
                "timeout": float(config.surfaces["timeout_s"]),
                "max_retries": int(config.surfaces["max_retries"]),
                "max_pages": int(config.surfaces["max_pages"]),
            }
            if surfaces.walls and settings.get("werven", True):
                # A brick wall on each, from the wharf to the street, with
                # the cellars' doors in it.
                from src.werf import build_werf_walls, generate_werf_texture, save_werf

                werf = build_werf_walls(surfaces.walls, ground_layers.surface_at)
                if len(werf):
                    from src.werf import generate_brick_texture

                    save_werf(werf, work_dir / "werf.npz")
                    werf_files = generate_werf_texture(work_dir) + generate_brick_texture(work_dir)
            if surfaces.water and bool(settings.get("harbour", True)):
                # Quay faces, jetties, pontoons and mooring posts, at the
                # water levels just read and the ground just built; and the
                # cranes and containers the surface model saw.
                harbour = build_harbour(
                    config.bbox,
                    work_dir,
                    water=surfaces.water,
                    quays=surfaces.quays,
                    surface_at=ground_layers.surface_at,
                    dsm_path=level_dsm,
                    fittings=bool(settings.get("harbour_fittings", True)),
                    cranes=bool(settings.get("harbour_cranes", True)),
                    containers=bool(settings.get("harbour_containers", True)),
                    fetch_kwargs=bgt_kwargs,
                )
            if bool(settings.get("guardrails", True)) and (
                ground_layers.mesh.face_kind == MOTORWAY
            ).any():
                # Steel guardrails along the motorway, standing on the ground
                # just built, and not where the BGT has a wall or fence.
                guardrails = build_guardrails(
                    ground_layers,
                    surfaces.areas,
                    bbox=config.bbox,
                    guarded=guarded_area(config.bbox, fetch_current, bgt_kwargs),
                    collision_thickness_m=(
                        float(config.barriers.get("collision_thickness_m", 0.30))
                        if config.export.get("collision", False)
                        else None
                    ),
                    work_dir=work_dir,
                )

    else:
        with Stage("terrain mesh (outline edges)", next_step(), total):
            # The ground's edges follow the outlines on it -- waterline, road
            # edge, building -- so it is built once all three are known, and
            # before anything is placed on it.
            terrain.mesh = build_terrain_mesh(
                terrain,
                roads=surfaces.road_mesh,
                water=surfaces.water,
                buildings=buildings,
                sources=config.terrain.get("feature_edges", ()),
                water_depth_m=float(config.surfaces.get("water_depth_m", 1.2)),
            )
            if surfaces.road_mesh is not None and len(surfaces.road_mesh):
                # The roads are a separate surface laid on top, so the ground
                # gets out of their way rather than the other way round, and
                # everything placed from here on stands on the road where there
                # is one.
                terrain.road_top = road_top(surfaces.road_mesh, config.bbox)
                lower_under(
                    terrain,
                    road_underside(surfaces.road_mesh, config.bbox),
                    clearance_m=TERRAIN_CLEARANCE_M,
                )
            error = mesh_survey_error(terrain)
            if error:
                terrain.survey_error = error
                LOG.info(
                    "terrain mesh within %.3f m of the survey on 95%% of the ground, "
                    "%.3f m on 99%%",
                    error["p95_m"],
                    error["p99_m"],
                )
            terrain.save(work_dir)

    # The top of every bridge deck, for the things that stand on one: a tree in
    # a planter on a station deck, a parapet along a canal bridge. Read once,
    # as the bridges stage will build the decks.
    deck_at = None
    deck_plan = None
    surface_at = None
    # A sign post on a bridge stands on it too; and the bridges themselves are
    # built at the heights planned here, so nothing stands beside its deck.
    if want_trees or want_barriers or want_signs or want_structures:
        surface_dsm = ensure_dsm(
            terrain.bbox,
            work_dir,
            wcs_url=str(config.terrain["wcs_url"]),
            resolution_m=float(config.terrain["resolution_m"]),
            timeout=float(config.terrain["timeout_s"]),
            max_retries=int(config.terrain["max_retries"]),
        )
        surface_at = raster_sampler(surface_dsm) if surface_dsm else None
        if want_structures and config.structures.get("bridges", True):
            try:
                deck_plan = plan_decks(
                    config.bbox,
                    structures_cfg=config.structures,
                    terrain=terrain,
                    dsm_sampler=surface_at,
                    # The same water the bridges stage reads: a deck over it
                    # is a hump, and what stands on it follows.
                    water=surfaces.water if want_surfaces else None,
                    # Where the roofs are: the survey saw them and not the
                    # deck under them, and a deck under a roof is the
                    # building's.
                    buildings=buildings,
                )
                deck_at = deck_plan.at
            except Exception as exc:  # noqa: BLE001 - what stands on a deck stays on the ground
                LOG.warning("could not plan the bridge decks (%s); they are read again "
                            "when the bridges are built", exc)

    trees = TreeSet()
    tree_texture = None
    if want_trees:
        with Stage("trees (BGT points, AHN heights)", next_step(), total):
            trees = build_trees(
                config.bbox,
                work_dir,
                trees_cfg=config.trees,
                terrain=terrain,
                buildings=buildings,
                # For the water mask: lidar scatter over a canal is six metres
                # of noise, which any height threshold reads as forest.
                surfaces=surfaces if want_surfaces else None,
                # Inside the outline: a tree beside a bridge is on the bank.
                deck_at=(
                    (lambda x, y: deck_at(x, y, reach=0.0)) if deck_at is not None else None
                ),
                # A crane is not a clump of tall trees, nor a stack a hedge;
                # nor the roof over a platform, or a mast between the rails.
                keep_off=[
                    *harbour.no_trees,
                    *(tree_free_railway(config, work_dir)
                      if bool(config.trees.get("detect", True)) else []),
                ],
            )
            if len(trees):
                write_tree_list(
                    trees, config.geo, out_dir,
                    # What each tree stands in -- street, park, water's
                    # edge, wood, garden -- for Unity's species palette.
                    class_grid=surfaces.class_grid if want_surfaces else None,
                    bbox=config.bbox,
                )
                if bool(config.trees["geometry"]):
                    tree_texture = generate_tree_texture(
                        work_dir, size_px=int(config.trees["texture_px"])
                    )

    # Everything that rewrites the aerial, in one place and in this order,
    # because each pass reads what the one before it wrote.
    #
    #   1. The flown sun comes out first, while the photo still holds only
    #      what the camera saw. It needs the buildings and the trees to cast
    #      shadows from, which is why none of this can sit in the aerial
    #      stage.
    #   2. The per-class grain goes onto an evenly lit photo, so it is not
    #      itself amplified where a shadow used to be.
    #   3. The canopy occlusion goes on last. It is the one shading term that
    #      belongs in a ground texture, because it is true at any hour.
    #
    # The roof atlas takes only the first: the same sun, shadow and gains,
    # read at each roof pixel's own position. The grain is for ground classes
    # and a roof has none; the canopy occlusion is the ground's, under trees
    # that mostly stand lower than the roofs beside them.
    with Stage("aerial relighting", next_step(), total):
        shadow_info = remove_cast_shadows(
            aerial.path,
            config.bbox,
            terrain=terrain,
            buildings=buildings,
            trees=trees if len(trees) else None,
            class_grid=surfaces.class_grid,
            strength=float(config.aerial.get("deshadow", 1.0)),
            roofs=roof_atlas if roof_atlas.ok else None,
        )
        if surfaces.class_grid is not None:
            blend_surface_detail(
                aerial.path,
                surfaces,
                config.bbox,
                strength=float(config.surfaces["detail_strength"]),
            )
        if len(trees):
            bake_canopy_shade(
                aerial.path,
                trees,
                config.bbox,
                strength=float(config.trees.get("ground_shade", 0.35)),
            )

    # After the trees, whose crowns hide walls, and after the relighting,
    # since the aerial as the model shows it is what the photos' brightness
    # is matched to.
    street_photos = StreetPhotoResult()
    observed_plan = None
    photo_textures = None
    paving_seen: dict = {}
    if want_photos:
        with Stage("street photos (Mapillary and your own)", next_step(), total):
            street_photos = build_street_photos(
                config.bbox,
                work_dir,
                out_dir,
                photos_cfg=config.photos,
                buildings=buildings,
                terrain=terrain,
                base_dir=REPO_ROOT,
                aerial_path=aerial.path,
                trees=trees if len(trees) else None,
                # A photo taken on a bridge stands on its deck.
                deck_at=deck_at,
            )
            observed_plan, photo_textures = apply_street_photos(
                buildings, street_photos, config, work_dir, out_dir,
                terrain=terrain, trees=trees if len(trees) else None, surfaces=surfaces,
            )
            if layered and config.layered.get("paving", True) and street_photos.coverage is not None:
                # The paving's colour as the street sees it: the aerial makes
                # red-brown brick grey.
                from src.facade_capture import PhotoPixels, crowns_from_trees
                from src.paving import photo_colours
                from src.photo_coverage import _SegmentIndex

                paving_seen = photo_colours(
                    street_photos.photos, surfaces.areas, terrain.sample, PhotoPixels(max_cached=2),
                    faces_index=_SegmentIndex(street_photos.coverage.faces),
                    crowns=crowns_from_trees(trees) if len(trees) else [],
                )

    signs = SignSet()
    sign_texture = None
    if want_signs:
        with Stage("traffic signs (NDW)", next_step(), total):
            signs = build_signs(
                config.bbox,
                work_dir,
                signs_cfg=config.signs,
                terrain=terrain,
                # Each sign is turned to its own road section. Cached by the
                # surfaces stage when it read them; read here when it did not.
                network=fetch_centrelines(
                    config.bbox,
                    url=str(config.surfaces.get("nwb_url", NWB_URL)),
                    timeout=float(config.surfaces["timeout_s"]),
                    max_retries=int(config.surfaces["max_retries"]),
                    cache_dir=work_dir / "_bgt",
                ),
                deck_at=deck_at,
                # Which roads are on a bridge, for a pole inside a deck's
                # outline: on the deck, or on the road under it.
                roads=surfaces.roads if want_surfaces else None,
            )
            if len(signs):
                save_signs(signs, work_dir / "signs.npz")
                write_sign_list(signs, config.geo, out_dir)
                sign_texture = signs.atlas.path

    # After the signs, whose give-way signs get their teeth painted here, and
    # before the furniture: the signal poles this draws with their lights
    # are BGT points the furniture stage would otherwise draw blank.
    traffic = TrafficSet()
    traffic_texture = None
    if want_traffic:
        with Stage("traffic lights and road markings (OSM, BGT)", next_step(), total):
            traffic = build_traffic(
                config.bbox,
                work_dir,
                traffic_cfg=config.traffic,
                terrain=terrain,
                # A zebra on a bridge lies on the deck, not on the canal bed.
                deck_at=(
                    (lambda x, y: deck_at(x, y, reach=0.0)) if deck_at is not None else None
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
                osm=street_osm,
                signs=signs,
            )
            if len(traffic):
                traffic_texture = generate_traffic_texture(work_dir)
                write_traffic_list(traffic, config.geo, out_dir)

    furniture = FurnitureSet()
    furniture_texture = None
    osm = None
    if want_furniture:
        with Stage("street furniture (BGT, NDW, OpenStreetMap, Mapillary)", next_step(), total):
            roads = traffic.roads
            if roads is None:
                roads = road_index(
                    fetch_centrelines(
                        config.bbox,
                        url=str(config.surfaces.get("nwb_url", NWB_URL)),
                        timeout=float(config.surfaces["timeout_s"]),
                        max_retries=int(config.surfaces["max_retries"]),
                        cache_dir=work_dir / "_bgt",
                    ),
                    street_osm,
                )
            furniture = (
                build_furniture(
                    config.bbox,
                    work_dir,
                    furniture_cfg=config.furniture,
                    terrain=terrain,
                    # The signal poles the traffic stage drew with their lights.
                    skip_types=traffic.replaces,
                    # Each piece turned to its road, and off the carriageway.
                    roads=roads,
                    buildings=buildings,
                    carriageway=traffic.carriageway,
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
            osm, found = street_details(
                config, work_dir, furniture,
                buildings=buildings, surfaces=surfaces, terrain=terrain,
                surface_at=surface_at, street_photos=street_photos,
            )
            if found is not None:
                furniture = found
                save_furniture(furniture, work_dir / "furniture.npz")
            if len(furniture):
                furniture_texture = generate_furniture_texture(work_dir)

    if len(signs) and len(furniture):
        # The BGT's bare post where NDW has the pole with its signs.
        dropped = drop_covered_posts(furniture, signs, sign_kind=KIND_SIGN)
        if dropped:
            furniture.counts[FURNITURE_KINDS[KIND_SIGN]] = int(
                (furniture.kind == KIND_SIGN).sum()
            )
            save_furniture(furniture, work_dir / "furniture.npz")
            LOG.info(
                "dropped %d BGT sign posts that an NDW pole stands on",
                dropped,
            )


    barriers = BarrierSet()
    fence_texture = None
    if want_barriers:
        with Stage("walls, fences and hedges (BGT)", next_step(), total):
            # A parapet on a bridge stands on its deck, not on the ground (or
            # canal bed) under it: `deck_at`, read above.
            barriers = build_barriers(
                config.bbox,
                work_dir,
                barriers_cfg=config.barriers,
                terrain=terrain,
                # Sweeping every thin run a second time, and carrying the
                # result in barriers.npz, is pure waste on a run that is not
                # going to export it.
                collision=bool(config.export.get("collision", False)),
                # The layered style builds quay walls as the face of the quay.
                skip_styles=("quay_wall",) if len(harbour) else (),
                deck_at=deck_at,
                # A canopy's roof, where the survey can see it and no
                # building's roof is.
                surface_at=surface_at,
                buildings=buildings,
                # Flights of steps, cut into treads the way the bare earth
                # climbs: the BGT's, and OpenStreetMap's it lacks.
                stair_outlines=stair_outlines(surfaces),
                osm=osm if config.furniture.get("osm") else None,
                blocked=wall_footprints(surfaces) if layered and config.layered.get("werven", True) else None,
                survey_at=(
                    raster_sampler(work_dir / "ahn_dtm.tif")
                    if (work_dir / "ahn_dtm.tif").is_file() else None
                ),
            )
            # Shares the furniture atlas: the same eight flat patches cover a
            # brick wall and a wooden bench, and one texture is one material.
            if len(barriers):
                if furniture_texture is None:
                    furniture_texture = generate_furniture_texture(work_dir)
                # Its own texture, with real holes in it: a fence drawn on the
                # opaque atlas is a hoarding.
                fence_texture = generate_fence_texture(work_dir)

    vehicles = VehicleSet()
    vehicle_texture = None
    if want_vehicles:
        with Stage("cars and boats (BGT)", next_step(), total):
            vehicles = build_vehicles(
                config.bbox,
                work_dir,
                vehicles_cfg=config.vehicles,
                # On the road where there is one: a parked car stands on the
                # bay, not on the ground under it.
                terrain_sampler=terrain.surface,
                surfaces=surfaces if want_surfaces else None,
            )
            if len(vehicles):
                save_vehicles(vehicles, work_dir / "vehicles.npz")
                write_spawn_list(vehicles, config.geo, out_dir)
                vehicle_texture = generate_vehicle_texture(work_dir)

    structures = StructureSet()
    structure_texture = None
    structure_brick = None
    deck_paving = None
    if want_structures:
        with Stage("bridges and tunnels (BGT)", next_step(), total):
            # A bridge deck is a hard surface the surface model sees, so its
            # height is measured rather than guessed. Fetched here only if the
            # trees stage has not already brought it in.
            dsm_path = ensure_dsm(
                terrain.bbox,
                work_dir,
                wcs_url=str(config.terrain["wcs_url"]),
                resolution_m=float(config.terrain["resolution_m"]),
                timeout=float(config.terrain["timeout_s"]),
                max_retries=int(config.terrain["max_retries"]),
            )
            waterworks = (
                fetch_waterworks(config.bbox, cache_dir=work_dir / "_bgt")
                if bool(config.structures.get("water_boards", True)) else None
            )
            structures = build_structures(
                config.bbox,
                work_dir,
                structures_cfg=config.structures,
                terrain=terrain,
                waterworks=waterworks,
                dsm_sampler=raster_sampler(dsm_path) if dsm_path else None,
                # The layered style cuts canal beds below the water; a pier
                # stands on the bed, not on the surveyed ground above it.
                ground_at=ground_layers.surface_at if ground_layers is not None else None,
                # Railings along the sides of decks over water.
                water=surfaces.water if want_surfaces else None,
                # Planned before the layered ground, which was cut round
                # their mouths; None plans them here.
                tunnels=early_tunnels,
                # The decks as planned for what stands on them; None plans
                # them here, with the roofs over them.
                decks=deck_plan,
                buildings=buildings,
            )
            if len(structures.tris):
                save_structures(structures, work_dir / "structures.npz")
                structure_texture = generate_structure_texture(work_dir)
                if structures.counts.get("bridge_bodies"):
                    from src.werf import generate_brick_texture

                    structure_brick = generate_brick_texture(work_dir)
                deck_paving = _deck_paving(surfaces)
            if structures.bridges or structures.locks or structures.weirs:
                write_bridge_list(structures, config.geo, out_dir)

            if mouths_cut is not None:
                # The layered ground was built with a hole behind each mouth.
                structures.counts.update(mouths_cut)
            elif len(structures.tunnels):
                # A height field cannot have a hole in its side: the ground
                # climbs from the cutting floor onto the roof across every
                # mouth. Opened here, so the road can drive in.
                structures.counts.update(
                    _open_tunnel_mouths(structures, config, terrain, ground_layers, surfaces, work_dir)
                )

    rails = RailSet()
    rail_texture = None
    station = StationPlan()
    station_ground = None
    if want_rails:
        with Stage("railways (BGT)", next_step(), total):
            # Track below ground runs on its tunnel's floor.
            tunnel_floor = structures.tunnels.floor_at if len(structures.tunnels) else None
            rails = build_rails(
                config.bbox, work_dir, rails_cfg=config.rails, terrain=None,
                tunnel_floor=tunnel_floor,
            )
            if want_platforms and rails.lines:
                # Beside a platform the track is laid on the survey along its
                # own centreline, not on the ground as drawn: on the layered
                # ground's squares the platform's bump spills into the bed.
                # So the platforms are found before the track is drawn.
                survey_dtm = work_dir / "ahn_dtm.tif"
                # OpenStreetMap numbers the platforms and says where trains
                # stop: the street details' download where there was one.
                station_osm = osm
                if station_osm is None and config.rails.get("osm", True):
                    from src.osm import fetch_osm

                    try:
                        station_osm = fetch_osm(
                            config.bbox, cache_dir=work_dir / "_osm",
                            api_url=str(config.furniture["osm_url"]),
                        )
                    except Exception as exc:  # noqa: BLE001 - a soft source
                        LOG.warning(
                            "OpenStreetMap could not be read (%s); the platforms are "
                            "numbered in turn and no stops are known", exc,
                        )
                station = plan_stations(
                    config.bbox,
                    rails,
                    raster_sampler(survey_dtm) if survey_dtm.is_file() else None,
                    fetch_kwargs={
                        "page_limit": int(config.rails.get("page_limit", 1000)),
                        "timeout": float(config.rails.get("timeout_s", 180)),
                        "max_retries": int(config.rails.get("max_retries", 4)),
                        "max_pages": int(config.rails.get("max_pages", 200)),
                    },
                    osm=station_osm if config.rails.get("osm", True) else None,
                )
                if len(station) and len(station.survey_z):
                    station_ground = station.ground_at(terrain.surface)
            rails = draw_rails(
                rails, work_dir, rails_cfg=config.rails, terrain=terrain,
                tunnel_floor=tunnel_floor, ground_at=station_ground,
                # Track on a viaduct lies on the deck as it is built.
                deck_at=(
                    (lambda x, y: deck_at(x, y, reach=0.0)) if deck_at is not None else None
                ),
            )
            if len(rails.ballast_tris) or len(rails.rail_tris):
                save_rails(rails, work_dir / "rails.npz")
                rail_texture = generate_rail_texture(work_dir)

    platforms = PlatformSet()
    if want_platforms:
        with Stage("station platforms (BGT)", next_step(), total):
            # Built up to the rail beside them, not read off the survey: a
            # platform built after the AHN was flown is not in it. After the
            # rails, whose rail tops they stand on; and the ground gives way
            # where the survey's old bump would show, and under the ballast the
            # station profile moved, so it is saved again.
            platforms = build_platforms(
                station,
                rails,
                terrain,
                ground_at=station_ground,
                above_rail_m=float(config.rails.get("platform_above_rail_m", 0.76)),
                rail_step_m=float(config.rails.get("step_m", 4.0)),
                # The ground under the ballast stops at a tunnel's ceiling.
                tunnels=structures.tunnels if len(structures.tunnels) else None,
            )
            if len(platforms):
                save_platforms(platforms, work_dir / "platforms.npz")
                # Where a train runs through the station and stops, for an
                # engine to run one.
                write_station_list(station_layout(platforms, station, rails), config.geo, out_dir)
                if len(furniture):
                    # Benches, bins and lamps were placed on the survey before
                    # the platform was built: on its top now.
                    lifted, moved = platforms.lift(furniture.xy, furniture.ground_z_nap)
                    platforms.counts["furniture_set_on_the_top"] = moved
                    if moved:
                        furniture.ground_z_nap = lifted
                        save_furniture(furniture, work_dir / "furniture.npz")
                if ground_layers is not None:
                    ground_layers.save(work_dir)
                terrain.save(work_dir)

    if photo_textures is None:
        # No street photos: the walls are still drawn, from the registers.
        photo_textures = draw_walls_without_photos(buildings, config, work_dir, out_dir)

    # The passages cut under buildings are lined in the same concrete, which
    # a run without bridges or tunnels has not made yet.
    passage_texture = None
    if any(len(b.passage_tris) for b in buildings.buildings):
        passage_texture = structure_texture or generate_structure_texture(work_dir)

    with Stage("facade textures", next_step(), total):
        facade_cfg = dict(config.facade)
        facade_cfg["ground_by_function"] = bool(len(usage))
        # The look allocation the buildings were numbered against. Generating
        # a different set here would put the wrong wall on every building
        # after the first era whose count changed.
        plan = (
            LookPlan(buildings.facade_looks) if buildings.facade_looks else None
        )
        facade_paths = generate_facade_textures(
            work_dir, facade_cfg=facade_cfg, plan=plan,
            observed=observed_plan.styles if observed_plan else None,
        )
        ground_variants = (
            (len(GROUND_STYLES) if len(usage) else 1) if config.facade["ground_floor"] else 0
        )
        paving_entry: dict = {}
        if ground_layers is not None and config.layered.get("paving", True):
            from src.layered import MATERIAL_NAMES
            from src.paving import aerial_colours, build_paving_textures, scene_entry, target_colours

            used = [
                MATERIAL_NAMES[m] for m in sorted({int(v) for v in ground_layers.face_material if v >= 0})
            ]
            targets = target_colours(
                used,
                photo=paving_seen,
                aerial=aerial_colours(surfaces.areas, aerial.path, aerial.path.with_suffix(".pgw")),
            )
            paving_entry = scene_entry(build_paving_textures(used, work_dir, targets=targets))

    with Stage("scene description", next_step(), total):
        # Steel, paint, wood and glass for what the furniture and vehicle
        # atlases flattened to one colour each (src/kit_materials.py).
        kit = None
        if (furniture_texture is not None or vehicle_texture is not None) and bool(
            config.export.get("pbr_materials", True)
        ):
            kit = build_kit_materials(
                work_dir,
                car_paint=CAR_PAINT,
                size_px=int(config.export.get("pbr_texture_px", 1024)),
                photo=bool(config.export.get("pbr_photo_textures", True)),
            )
        write_scene_description(
            name=config.name,
            geo=config.geo,
            terrain=terrain,
            aerial=aerial,
            facade_paths=facade_paths,
            facade_cfg=config.facade,
            buildings_cfg=config.buildings,
            export_cfg=config.export,
            work_dir=work_dir,
            tree_texture=tree_texture,
            water_texture=water_texture,
            furniture_texture=furniture_texture,
            sign_texture=sign_texture,
            traffic_texture=traffic_texture,
            landmark_file=landmark_file,
            surfaces_cfg=config.surfaces,
            surface_class_names={
                int(k): v for k, v in CLASS_NAMES.items()
            },
            road_class_names={str(k): v for k, v in CLASS_NAMES.items()},
            furniture_cfg=config.furniture,
            fence_texture=fence_texture,
            barriers_cfg=config.barriers,
            vehicle_texture=vehicle_texture,
            vehicles_cfg=config.vehicles,
            car_colours=len(CAR_PAINT),
            kit=kit,
            rail_texture=rail_texture,
            rail_kind_names={str(k): v for k, v in RAIL_KIND_NAMES.items()},
            platform_file="platforms.npz" if len(platforms) else None,
            structure_texture=structure_texture,
            structure_brick=structure_brick,
            deck_paving=deck_paving if ground_layers is not None else None,
            passage_texture=passage_texture,
            structure_kind_names={
                str(k): v for k, v in STRUCTURE_KIND_NAMES.items()
            },
            ground_variants=ground_variants,
            photo_textures=photo_textures.pages if photo_textures is not None else None,
            photo_normals=photo_textures.normal_pages if photo_textures is not None else None,
            layered=(
                layered_scene(
                    config, ground_layers, harbour, guardrails=guardrails,
                    paving=paving_entry, werf_files=werf_files,
                )
                if ground_layers is not None
                else None
            ),
            roof_atlas=roof_atlas if roof_atlas.ok else None,
        )

    if not args.skip_blender:
        with Stage("Blender scene build and FBX export", next_step(), total):
            run_blender_stage(
                work_dir, out_dir, args.blender, str(config.export["fbx_name"])
            )

    with Stage("metadata and validation", total, total):
        metadata = build_metadata(
            name=config.name,
            geo=config.geo,
            terrain=terrain,
            aerial=aerial,
            buildings=buildings,
            facade_cfg=config.facade,
            lod=str(config.buildings["lod"]),
            ahn_model=str(config.terrain["ahn_model"]),
            trees=trees,
            roof_files=roof_atlas.files if roof_atlas.ok else None,
            extra={
                "surfaces": surfaces.stats(),
                "street_furniture": furniture.stats(),
                "traffic_signs": signs.stats(),
                "landmarks": dict(getattr(buildings, "landmark_stats", {}) or {}),
                "traffic": traffic.stats(),
                "barriers": barriers.stats(),
                **({"guardrails": guardrails.stats()} if len(guardrails) else {}),
                "vehicles": vehicles.stats(),
                "railways": rails.stats(),
                **({"platforms": platforms.stats()} if len(platforms) else {}),
                "structures": {
                    **structures.stats(),
                    "deck_heights_from": "AHN DSM, median over each deck",
                    "deck_thickness": "chosen (structures.deck_thickness_m), not measured",
                    "tunnel_depth": (
                        "measured at the mouths, from the AHN DTM over the cutting "
                        "in front of each; drawn between them, under the ground or "
                        "water over the tunnel: no open dataset carries Dutch "
                        "tunnel depths"
                    ),
                    "tunnels": structures.tunnels.stats() if len(structures.tunnels) else [],
                },
                "building_function": usage.stats(),
                **(
                    {"street_photos": {
                        **street_photos.stats(),
                        **({"photo_textures": photo_textures.stats()}
                           if photo_textures is not None and len(photo_textures) else {}),
                    }} if want_photos else {}
                ),
                # Every wall drawn for itself, and from what.
                **(
                    {"drawn_walls": dict(photo_textures.drawn)}
                    if photo_textures is not None and getattr(photo_textures, "drawn", None) else {}
                ),
                # What was taken out of the aerial and what was left in it.
                # Anyone lighting this model needs to know the photo is no
                # longer carrying its own sun -- and, when it still is, at
                # what angle, so they can match it.
                **({"aerial_relighting": shadow_info} if shadow_info else {}),
                # The roofs' own photo: what was asked, what the budget
                # allowed, and what fetching it cost. Absent when off.
                **(
                    {"roof_atlas": roof_atlas.to_dict()}
                    if want_roofs and roof_atlas.to_dict()
                    else {}
                ),
                # What to collide with, which is a question about the FBX and
                # so belongs next to it rather than in work/. Read back from
                # the Blender stage's own summary: this says what was drawn,
                # not what was asked for.
                **_collision_metadata(work_dir),
            },
        )
        write_metadata(metadata, out_dir, str(config.export["metadata_name"]))
        from src.street_objects import SOURCE_MAPILLARY, SOURCE_OSM

        drawn_from = (
            {int(v) for v in furniture.source} if furniture.source is not None else set()
        )
        write_attribution(
            out_dir,
            mapillary=street_photos.uses_mapillary,
            # The buildings' kinds and ground floors, and the road paint and
            # lights, read OpenStreetMap too.
            osm=SOURCE_OSM in drawn_from or bool(barriers.counts.get("flights_from_osm"))
            or traffic.used_osm
            or bool(
                (getattr(buildings, "landmark_stats", {}) or {}).get("from_osm")
                or (getattr(buildings, "landmark_stats", {}) or {}).get("ground_floors")
            ),
            mapillary_objects=SOURCE_MAPILLARY in drawn_from,
            mapillary_textures=bool(
                photo_textures is not None
                and any(
                    pid.startswith("mly_")
                    for ids in photo_textures.sources.values() for pid in ids
                )
            ),
            chargers=bool(len(furniture) and (furniture.kind == KIND_CHARGER).any()),
            extra=tuple(
                key for key, used in (
                    ("waterworks", bool(structures.bridges and any(
                        b.get("source") == "water board" for b in structures.bridges
                    )) or bool(structures.locks or structures.weirs)),
                    ("top10nl", bool((getattr(buildings, "landmark_stats", {}) or {}).get("typed"))),
                    ("monuments", bool((getattr(buildings, "landmark_stats", {}) or {}).get("monuments"))),
                    ("turbines", bool(landmarks and landmarks.turbines)),
                ) if used
            ),
        )

        report = CheckReport()
        check_bbox(report, config.bbox)
        check_terrain(report, terrain, config.bbox)
        check_buildings(
            report, buildings, max_height_m=float(config.buildings["max_height_m"])
        )
        check_buildings_on_terrain(report, buildings, terrain)
        check_passages(report, buildings)
        check_built_terrain(report, work_dir, terrain)
        check_terrain_mesh(
            report, terrain,
            expect_outlines=bool(config.terrain.get("feature_edges")),
        )
        if not args.skip_blender:
            curb = config.layered["curb"]
            check_layered(
                report, work_dir, ground_layers,
                kerbs=bool(config.layered.get("kerbs", True)),
                # The kerb's top, or the walkway's where the generator lifts
                # it by its own offset at a tight corner, whichever is higher.
                kerb_top_m=max(
                    float(curb["height_m"]),
                    float(curb["height_m"]) - float(curb["height_offset_curb_m"])
                    + float(curb["walkway_height_offset_m"]),
                ),
                kerb_width_m=float(curb["width_m"]),
                water_expected=bool(surfaces.water)
                and bool(config.layered.get("water_surface", True)),
            )
        check_trees(report, trees if want_trees else None, config.bbox)
        check_surfaces(report, surfaces if want_surfaces else None, terrain)
        check_harbour(report, harbour)
        if ground_layers is not None and bool(config.layered.get("guardrails", True)):
            check_guardrails(
                report, guardrails, ground_layers,
                work_dir=None if args.skip_blender else work_dir,
            )
        check_furniture(report, furniture if want_furniture else None, config.bbox)
        check_signs(report, signs if want_signs else None, config.bbox)
        check_traffic(report, traffic if want_traffic else None, config.bbox)
        # Against what they were placed on: the model's own surface, which
        # is the road where there is one and the terrain as drawn elsewhere.
        check_barriers(
            report, barriers if want_barriers else None, terrain.surface,
            deck_at=deck_at,
            # The ground at a tunnel mouth was reshaped after the barriers
            # were stood on it; what stands there says nothing about them.
            mouths=getattr(getattr(terrain, "mesh", None), "mouths", None),
        )
        check_vehicles(
            report, vehicles if want_vehicles else None, config.bbox, surfaces
        )
        check_rails(report, rails if want_rails else None, terrain)
        check_platforms(
            report, platforms if want_platforms else None, terrain,
            furniture=furniture if want_furniture else None,
        )
        check_structures(
            report, structures if want_structures else None, terrain
        )
        check_aerial(report, aerial, config.bbox)
        if want_photos:
            check_street_photos(report, street_photos)
            if not args.skip_blender:
                check_photo_textures(report, photo_textures, out_dir, work_dir)
        if want_roofs:
            check_roof_atlas(
                report,
                roof_atlas,
                out_dir=None if args.skip_blender else out_dir,
                work_dir=work_dir,
                page_cap=int(config.buildings["roof_atlas_px"]),
            )

        if not args.skip_blender:
            check_export(
                report,
                out_dir,
                work_dir=work_dir,
                bbox=config.bbox,
                fbx_name=str(config.export["fbx_name"]),
                aerial_name=str(config.export["aerial_name"]),
                metadata_name=str(config.export["metadata_name"]),
                blend_name=str(config.export.get("blend_name", "model.blend")),
            )
            if not args.skip_reimport_check:
                check_fbx_reimport(
                    report, out_dir / str(config.export["fbx_name"]), config.bbox
                )

        write_report(report, work_dir / "validation.json")

    if args.preview and not args.skip_blender:
        # The numbers cannot judge whether the facades and the aerial drape look
        # right, so render the views that can.
        preview_dir = out_dir / "preview"
        run_blender_script(
            "preview.py",
            [
                "--fbx",
                str(out_dir / str(config.export["fbx_name"])),
                "--out",
                str(preview_dir),
            ],
            args.blender,
        )
        if want_photos and street_photos.coverage is not None:
            # The comparison that started all this: a street photo next to
            # the model seen from the same spot.
            from src.photo_match import write_photo_matches

            try:
                written = write_photo_matches(
                    street_photos,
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
            except Exception as exc:  # noqa: BLE001 - a preview never fails a build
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
        "--preview",
        action="store_true",
        help="also render top-down, oblique and street views of the result",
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
