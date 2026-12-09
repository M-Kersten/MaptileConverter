"""Checks on what the export wrote: the files, the model's bounds, the page's
3D view, and the FBX read back in.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ..geo import BBox
from .report import CheckReport


def check_export(
    report: CheckReport,
    out_dir: Path,
    *,
    work_dir: Path,
    bbox: BBox,
    fbx_name: str,
    aerial_name: str,
    metadata_name: str,
    blend_name: str = "model.blend",
) -> None:
    """The promised files exist and the model bounds look right."""
    fbx = out_dir / fbx_name
    report.add(
        "fbx_written",
        fbx.is_file() and fbx.stat().st_size > 1024,
        f"{fbx.name} is {fbx.stat().st_size / 1e6:.1f} MB"
        if fbx.is_file()
        else f"{fbx} is missing",
    )
    for filename in (aerial_name, metadata_name):
        path = out_dir / filename
        report.add(
            f"output_{filename}",
            path.is_file(),
            f"{filename} present" if path.is_file() else f"{filename} is missing",
        )
    # The editable copy. Written after the FBX, so a Blender stage that died
    # between the two leaves an FBX and no .blend, and this is what says so.
    blend = out_dir / blend_name
    report.add(
        "blend_written",
        blend.is_file() and blend.stat().st_size > 1024,
        f"{blend.name} is {blend.stat().st_size / 1e6:.1f} MB"
        if blend.is_file()
        else f"{blend} is missing",
    )

    summary_path = work_dir / "blender_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        bounds = summary["bounds_local"]
        span_x = bounds["x"][1] - bounds["x"][0]
        span_y = bounds["y"][1] - bounds["y"][0]
        center_x = 0.5 * (bounds["x"][0] + bounds["x"][1])
        center_y = 0.5 * (bounds["y"][0] + bounds["y"][1])

        # Buildings that straddle the edge are returned whole, so the model can
        # reach a little past the terrain. Allowed, but bounded.
        report.add(
            "model_span",
            abs(span_x - bbox.width) < 120.0 and abs(span_y - bbox.height) < 120.0,
            f"model spans {span_x:.1f} x {span_y:.1f} m against a "
            f"{bbox.width:.0f} x {bbox.height:.0f} m bbox "
            f"(edge buildings are kept whole)",
        )
        allowed_x = _centring_tolerance(span_x, bbox.width)
        allowed_y = _centring_tolerance(span_y, bbox.height)
        report.add(
            "model_centred_on_origin",
            abs(center_x) <= allowed_x and abs(center_y) <= allowed_y,
            f"model centre at ({center_x:.1f}, {center_y:.1f}) m from origin, "
            f"within the {allowed_x:.1f} x {allowed_y:.1f} m the overhang allows",
        )
        check_web_view(report, work_dir, summary.get("web_view"), blend_name)
        check_placements(report, out_dir, summary.get("objects") or [])


def check_placements(report: CheckReport, out_dir: Path, objects: list[str]) -> None:
    """The manifest reads as contract 4.5, and the model has a stand-in for
    every tree and every kind of street furniture it lists."""
    from ..placements import FILE_NAME, problems

    path = out_dir / FILE_NAME
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    found = problems(data) if data else [f"{FILE_NAME} is missing"]
    report.add(
        "placements_valid", not found,
        "; ".join(found[:3]) if found else f"{len(data['items'])} items in {FILE_NAME}",
    )
    if found:
        return
    keys = Counter(entry["key"] for entry in data["items"])
    trees = sum(n for key, n in keys.items() if key.startswith("tree."))
    drawn = sum(1 for name in objects if name.startswith("Tree_"))
    report.add(
        "placements_match_the_trees", drawn in (0, trees),
        f"{trees} trees listed, {drawn} drawn",
    )
    kinds = sorted(key.split(".", 1)[1] for key in keys if key.startswith("furniture."))
    missing = [kind for kind in kinds if f"Furniture_{kind}" not in objects]
    report.add(
        "placements_match_the_furniture", not missing,
        f"no stand-in for {', '.join(missing)}" if missing
        else f"a stand-in for each of {len(kinds)} kinds of street furniture",
    )


def check_web_view(
    report: CheckReport, work_dir: Path, written: dict | None, blend_name: str
) -> None:
    """The page's 3D view was written beside the work files.

    A warning at most: the model is whole without it, and the page writes
    the view from the .blend when it finds none. What this catches is the
    exporter breaking, which would otherwise only show as a wait in the page.
    """
    path = work_dir / str((written or {}).get("file") or "viewer.glb")
    ok = bool(written) and path.is_file() and path.stat().st_size > 0
    report.add(
        "web_view_written",
        ok,
        f"{path.name} is {path.stat().st_size / 1e6:.1f} MB: "
        f"{written.get('triangles', 0)} triangles, {written.get('objects', 0)} "
        f"objects in {written.get('layers', 0)} layers, for the page's 3D view"
        if ok
        else f"no 3D view was written; the page writes one from {blend_name} "
        f"when the model is first opened there",
        severity="warning",
    )


def _centring_tolerance(span: float, bbox_size: float) -> float:
    """How far off centre the model may sit, given how far it overhangs.

    The terrain always covers the bbox exactly, so the model's bounding box
    always contains it and can only ever be *larger*. That makes the offset an
    identity rather than a free parameter::

        centre = (overhang_far - overhang_near) / 2

    which is at most half the total overhang, reached when every metre of it is
    on one side. Buildings are kept whole when their centroid is inside the
    bbox, so one long warehouse near an edge is enough to put it there.

    A fixed limit was wrong twice over. It failed runs that were merely
    lopsided — 120 m of overhang is allowed by ``model_span``, which permits a
    60 m offset, while this check stopped at 30 — and it was far too lax about
    the fault it exists to catch. A wrong origin shifts the model without
    changing its span, so it leaves no overhang to spend, and the tolerance
    collapses to nothing. That is exactly the sensitivity wanted here.
    """
    # A metre of slack for floating point and for the ground skirt.
    return 0.5 * max(span - bbox_size, 0.0) + 1.0


def check_fbx_reimport(report: CheckReport, fbx_path: Path, bbox: BBox) -> None:
    """Re-import the FBX in a clean Blender scene and re-measure it.

    This is the check that catches an export-side axis or scale mistake: the
    numbers only stay sane if what was written matches what was built.
    """
    try:
        import bpy
    except ImportError:
        report.add(
            "fbx_reimport",
            True,
            "skipped: bpy is not importable in this interpreter",
            severity="warning",
        )
        return

    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=str(fbx_path))
    except Exception as exc:  # noqa: BLE001 - a failed import is the finding
        report.add("fbx_reimport", False, f"re-import failed: {exc}")
        return

    import mathutils

    objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not objects:
        report.add("fbx_reimport", False, "re-imported file has no meshes")
        return

    corners = []
    for obj in objects:
        for corner in obj.bound_box:
            corners.append(obj.matrix_world @ mathutils.Vector(corner))

    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]

    # Imported through Blender's own FBX axis conversion, so the model comes
    # back in Blender's frame: X east, Y north, Z up.
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    span_z = max(zs) - min(zs)

    report.add(
        "fbx_reimport",
        True,
        f"{len(objects)} meshes, spans {span_x:.1f} x {span_y:.1f} x {span_z:.1f} m",
    )
    # The terrain is cut to the bbox exactly, so it measures the scale exactly:
    # the whole model also holds every building whose middle is inside, and
    # at Hazeldonk two warehouses reach 100 m and more past the square.
    terrain = next(
        (o for o in objects if o.get("maptile_role") == "terrain" or o.name == "Terrain"),
        None,
    )
    if terrain is not None:
        ends = [terrain.matrix_world @ mathutils.Vector(c) for c in terrain.bound_box]
        ground_x = max(c.x for c in ends) - min(c.x for c in ends)
        ground_y = max(c.y for c in ends) - min(c.y for c in ends)
        report.add(
            "fbx_reimport_scale",
            abs(ground_x - bbox.width) < 1.0 and abs(ground_y - bbox.height) < 1.0,
            f"the terrain spans {ground_x:.1f} x {ground_y:.1f} m against a "
            f"{bbox.width:.0f} x {bbox.height:.0f} m bbox",
        )
    else:
        report.add(
            "fbx_reimport_scale",
            abs(span_x - bbox.width) < 150.0 and abs(span_y - bbox.height) < 150.0,
            f"horizontal spans {span_x:.1f} x {span_y:.1f} m against a "
            f"{bbox.width:.0f} x {bbox.height:.0f} m bbox",
        )
    report.add(
        "fbx_reimport_height",
        0.0 < span_z < 250.0,
        f"vertical span {span_z:.1f} m",
    )
    center_x = 0.5 * (max(xs) + min(xs))
    center_y = 0.5 * (max(ys) + min(ys))
    allowed_x = _centring_tolerance(span_x, bbox.width)
    allowed_y = _centring_tolerance(span_y, bbox.height)
    report.add(
        "fbx_reimport_centred",
        abs(center_x) <= allowed_x and abs(center_y) <= allowed_y,
        f"centre at ({center_x:.1f}, {center_y:.1f}) m, within the "
        f"{allowed_x:.1f} x {allowed_y:.1f} m the overhang allows",
    )
