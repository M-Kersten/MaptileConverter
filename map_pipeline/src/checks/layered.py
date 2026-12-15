"""Checks on the ground layers, as Blender built them."""

from __future__ import annotations

import json
from pathlib import Path

from .report import CheckReport


# How far a layer vertex may miss its band, and what share of them may.
LAYER_SLACK_M = 0.1
LAYER_STRAY_SHARE = 5e-4
# ... and never fewer than this many, so a small layer gets the same few: the
# Rotterdam harbour's 2,008 grass vertices had two on 65 degree slopes.
LAYER_STRAY_MIN = 3


def check_layered(
    report: CheckReport, work_dir: Path, ground, *, kerbs: bool, kerb_top_m: float,
    kerb_width_m: float = 0.3, water_expected: bool = False,
) -> None:
    """The ground as Blender built it.

    Every road, walkway and grass object is in the model; each is the ground
    where it is, not floating over it or sunk under it, and no part of a
    walkway stands higher than the curb generator builds
    (`kerb_top_m` above the walkway's foot); and the walkways have kerbs,
    which only the curb generator makes. Read back from Blender's own
    summary, as with the terrain: the plan says nothing about what the
    modifiers did with it.
    """
    if ground is None:
        return
    summary_path = work_dir / "blender_summary.json"
    if not summary_path.is_file():
        return
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        return
    built = summary.get("layered") or {}
    wanted = [name for name in ground.object_names if name]
    made = set(built.get("objects") or [])
    absent = [name for name in wanted if name not in made]
    report.add(
        "ground_layers_built",
        bool(built) and not absent,
        f"{len(wanted) - len(absent)} of {len(wanted)} road, walkway and grass "
        f"objects are in the model"
        + (f"; missing {', '.join(absent[:5])}" if absent else ""),
    )
    if not built:
        return
    if water_expected:
        report.add(
            "water_surface_built",
            bool(built.get("water_object")),
            f"{built.get('water_object') or 'no'} water object over the BGT water",
        )

    from ..layered import GRASS, MOTORWAY, ROAD, WALKWAY

    kerbed = bool(kerbs and built.get("curb_generator"))
    lift = ground.lift

    def exact(low, high=None):
        # Nothing wraps or drapes a layer onto anything any more: it is the
        # ground, so it measures what it was built at, to the half centimetre.
        high = low if high is None else high
        return low, high, low - 0.005, high + 0.005

    # What each role is built to stand above the ground under it, and the
    # band it may measure in.
    expect = {
        "road": exact(min(lift[ROAD], lift[MOTORWAY]), max(lift[ROAD], lift[MOTORWAY])),
        "grass": exact(lift[GRASS]),
        # A kerbed walkway from its foot to the top of the kerb.
        "walkway": exact(lift[WALKWAY], lift[WALKWAY] + kerb_top_m) if kerbed
        else exact(lift[WALKWAY]),
    }
    above = built.get("height_above_terrain") or {}
    lines, wrong = [], []
    for role, (low, high, floor, ceiling) in expect.items():
        got = above.get(role)
        if not got:
            continue
        # Nothing past the object's own outline but a kerb: built inside it,
        # except where two footpaths touch at a point on the edge of the area
        # and the kerb on the cut edge stands its own width outside (twice
        # over Utrecht). A runaway mitre goes metres.
        past = float(got.get("beyond_outline_m", 0.0))
        reach = kerb_width_m + 0.05 if role == "walkway" else 0.05
        # A layer that floats, sinks or flies off misses its band by far, or
        # everywhere. Nothing may miss it by more than `LAYER_SLACK_M`, and no
        # more than `LAYER_STRAY_SHARE` of the vertices may miss it at all: a
        # kerb mitred round a sharp corner can stand a few centimetres out.
        lowest = got.get("lowest_m")
        highest = got.get("highest_m")
        if lowest is not None and highest is not None:
            n = max(int(got.get("vertices", 0)), 1)
            outside = sum(v < floor for v in lowest) + sum(v > ceiling for v in highest)
            listed = len(lowest) + len(highest)
            ok_band = (
                got["min_m"] >= floor - LAYER_SLACK_M
                and got["max_m"] <= ceiling + LAYER_SLACK_M
                and outside < listed
                and outside <= max(LAYER_STRAY_SHARE * n, LAYER_STRAY_MIN)
            )
        else:
            outside = int(got["min_m"] < floor) + int(got["max_m"] > ceiling)
            ok_band = not outside
        ok = ok_band and not got.get("missed") and past <= reach
        lines.append(
            f"{role} {got['min_m']:.3f} to {got['max_m']:.3f} m "
            f"(built for {low:.2f}" + (f" to {high:.2f}" if high != low else "") + ")"
            + (f", {outside} of {got.get('vertices', '?')} vertices outside "
               f"{floor:.3f} to {ceiling:.3f} m" if outside else "")
            + (f", {got['missed']} vertices not over the ground" if got.get("missed") else "")
            + (f", reaching {past:.2f} m past its outline" if past > 0.05 else "")
        )
        if not ok:
            wrong.append(role)
    if lines:
        report.add(
            "layers_lie_on_the_terrain",
            not wrong,
            "height above the ground: " + "; ".join(lines),
        )
    if kerbs:
        if not built.get("curb_generator"):
            report.add(
                "walkways_have_kerbs",
                False,
                "the curb generator needs Blender 5, so the walkways are flat",
                severity="warning",
            )
        elif not int(built.get("kerbed_objects", 0)) and not int(built.get("walkway_faces", 0)):
            # Greenhouses and fields: a road with a verge and no pavement.
            report.add(
                "walkways_have_kerbs", True, "no walkways in this area", severity="warning",
            )
        else:
            raw = int(built.get("walkway_faces", 0))
            evaluated = int(built.get("walkway_faces_evaluated", 0))
            report.add(
                "walkways_have_kerbs",
                evaluated > raw > 0,
                f"{int(built.get('kerbed_objects', 0))} walkway objects with the curb "
                f"generator: {raw} faces become {evaluated} with their kerbs",
            )


# How the pipeline runs these: (rank in validation.json, call with the run).
def _layered(report: CheckReport, run) -> None:
    """Read back from what Blender built, so not on a run without it."""
    if run.args.skip_blender:
        return
    curb = run.config.layered["curb"]
    check_layered(
        report, run.work_dir, run.ground.ground_layers,
        kerbs=bool(run.config.layered.get("kerbs", True)),
        # The kerb's top, or the walkway's where the generator lifts
        # it by its own offset at a tight corner, whichever is higher.
        kerb_top_m=max(
            float(curb["height_m"]),
            float(curb["height_m"]) - float(curb["height_offset_curb_m"])
            + float(curb["walkway_height_offset_m"]),
        ),
        kerb_width_m=float(curb["width_m"]),
        water_expected=bool(run.ground.surfaces.water)
        and bool(run.config.layered.get("water_surface", True)),
    )


CHECKS = ((80, _layered),)
