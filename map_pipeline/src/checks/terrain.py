"""Checks of the area and its terrain: bbox, height grid, aerial photo and mesh."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..geo import BBox
from .common import CheckReport


def check_bbox(report: CheckReport, bbox: BBox) -> None:
    """Sides between 900 and 1100 m, per the plan's tolerance."""
    for label, side in (("width", bbox.width), ("height", bbox.height)):
        report.add(
            f"bbox_{label}",
            900.0 <= side <= 1100.0,
            f"{side:.1f} m (expected 900-1100 m)",
            severity="warning",
        )
    report.add(
        "bbox_in_rd_domain",
        -7000 <= bbox.xmin <= 300000 and 289000 <= bbox.ymin <= 629000,
        f"origin {bbox.center[0]:.0f}, {bbox.center[1]:.0f} is inside RD New",
    )


def check_terrain(report: CheckReport, terrain, bbox: BBox) -> None:
    """The DTM covers the bbox, has no unfilled holes, and reads as NAP."""
    heights = terrain.heights

    report.add(
        "terrain_no_nan",
        bool(np.isfinite(heights).all()),
        f"{int((~np.isfinite(heights)).sum())} non-finite height cells",
    )
    report.add(
        "terrain_grid_shape",
        heights.shape[0] == heights.shape[1] == terrain.n,
        f"{heights.shape[0]}x{heights.shape[1]} vertex grid",
    )

    # The Netherlands runs from about -7 m NAP to +325 m.
    in_range = bool(heights.min() > -25.0 and heights.max() < 400.0)
    report.add(
        "terrain_nap_plausible",
        in_range,
        f"NAP range {heights.min():.2f} to {heights.max():.2f} m",
    )

    # A DTM over a dense city is mostly holes by design, so this is a warning
    # about texture quality rather than a failure.
    report.add(
        "terrain_gap_fill",
        terrain.filled_fraction < 0.75,
        f"{100 * terrain.filled_fraction:.1f}% of grid vertices were "
        f"interpolated across nodata "
        f"({100 * terrain.nodata_fraction_raw:.1f}% of source pixels were nodata)",
        severity="warning",
    )

    grid_span_x = terrain.xs[-1] - terrain.xs[0]
    report.add(
        "terrain_covers_bbox",
        abs(grid_span_x - bbox.width) < 1e-6,
        f"grid spans {grid_span_x:.3f} m against a {bbox.width:.3f} m bbox",
    )

    # How much of the survey the grid gave up. A regular grid cannot follow a
    # quay wall that falls between two of its rows, so this is a statement
    # about the spacing chosen rather than a defect, and it warns: the share of
    # ground more than 25 cm off was 0.8% at 2 m over Bronbeek and 3.3% at 4 m.
    survey = getattr(terrain, "survey_error", None)
    if survey and "tolerance_m" in survey:
        # The layered style's terrain is coarse on purpose, built so every
        # surveyed grid node is within a tolerance; the half-metre survey
        # between the nodes is held to the same figure.
        tolerance = float(survey["tolerance_m"])
        report.add(
            "terrain_follows_the_survey",
            survey["p95_m"] <= tolerance,
            f"within {survey['p95_m']:.2f} m of the 0.5 m survey on 95% of the "
            f"ground and {survey['p99_m']:.2f} m on 99%; "
            f"{100 * survey['over_tolerance']:.2f}% is further off than the "
            f"{tolerance:.2f} m the terrain is built to",
            severity="warning",
        )
    elif survey:
        report.add(
            "terrain_follows_the_survey",
            survey["over_25cm"] <= 0.05,
            f"within {survey['p95_m']:.2f} m of the 0.5 m survey on 95% of the "
            f"ground and {survey['p99_m']:.2f} m on 99%; "
            f"{100 * survey['over_25cm']:.2f}% is more than 25 cm off at "
            f"{terrain.grid_m:.2f} m spacing",
            severity="warning",
        )


def check_aerial(report: CheckReport, aerial, bbox: BBox) -> None:
    """The image has the requested size, real content, and matches the bbox."""
    from PIL import Image

    from ..imagery import _allow_large_images

    _allow_large_images()
    with Image.open(aerial.path) as image:
        size = image.size
        sample = np.asarray(image.convert("RGB").resize((256, 256))).astype(np.float64)

    report.add(
        "aerial_size",
        size == (aerial.size_px, aerial.size_px),
        f"{size[0]}x{size[1]} px (requested {aerial.size_px})",
    )
    report.add(
        "aerial_has_content",
        float(sample.std()) > 5.0,
        f"pixel standard deviation {sample.std():.1f} (a flat image means the "
        f"request missed its coverage)",
    )
    report.add(
        "aerial_georef_matches_bbox",
        aerial.bbox.as_tuple() == bbox.as_tuple(),
        f"image bbox {aerial.bbox} against pipeline bbox {bbox}",
    )

    world_file = aerial.path.with_suffix(".pgw")
    if world_file.is_file():
        values = [float(v) for v in world_file.read_text().split()]
        # X and Y are checked separately: a bbox given in WGS84 is never exactly
        # square once it lands in RD, so the pixels are not square either.
        expected_x = bbox.width / aerial.size_px
        expected_y = bbox.height / aerial.size_px
        report.add(
            "aerial_world_file",
            abs(values[0] - expected_x) < 1e-6 and abs(values[3] + expected_y) < 1e-6,
            f"world file resolution {values[0]:.6f} x {-values[3]:.6f} m/px "
            f"(expected {expected_x:.6f} x {expected_y:.6f})",
        )


def check_built_terrain(report: CheckReport, work_dir: Path, terrain) -> None:
    """The terrain in the model is the grid the pipeline meant to build.

    Every other terrain check reads the grid held in memory, which says nothing
    about what the Blender stage drew. A run that once shipped a different
    terrain from the one it had built passed all of them for exactly that
    reason, so this one reads Blender's own count back.
    """
    summary_path = work_dir / "blender_summary.json"
    if not summary_path.is_file():
        return
    try:
        built = (json.loads(summary_path.read_text(encoding="utf-8")) or {}).get(
            "terrain"
        ) or {}
    except (OSError, ValueError):
        return
    if not built:
        return

    quads = int(built.get("quads", 0))
    others = int(built.get("faces", 0)) - quads
    mesh = getattr(terrain, "mesh", None)
    if mesh is not None:
        want_vertices = len(mesh.vertices)
        want_quads = int((mesh.face_sizes == 4).sum())
        want_others = len(mesh) - want_quads
        plan = (
            f"a mesh of {want_vertices} vertices, {want_quads} quads and "
            f"{want_others} triangles"
        )
    else:
        n = int(terrain.n)
        want_vertices, want_quads, want_others = n * n, (n - 1) ** 2, 0
        plan = f"a {n} x {n} grid of {want_quads} quads"
    report.add(
        "terrain_built_as_planned",
        quads == want_quads and others == want_others
        and int(built.get("vertices", 0)) == want_vertices,
        f"the model's terrain has {built.get('vertices', 0)} vertices, {quads} "
        f"quads and {others} other faces, against {plan}",
    )
    if "exported_non_triangles" in built:
        # The pipeline placed everything on the quads cut first corner to
        # third; a face the FBX leaves whole, Unity cuts its own way.
        left = int(built["exported_non_triangles"])
        report.add(
            "terrain_exported_as_triangles",
            left == 0,
            f"{int(built.get('exported_faces', 0))} terrain faces in the FBX, "
            f"{left} of them not triangles",
        )


def check_terrain_mesh(report: CheckReport, terrain, *, expect_outlines: bool = True) -> None:
    """The terrain mesh is one closed sheet, and its edges follow the outlines.

    Closed: every edge has a face on each side except along the bbox, no edge
    has three, every face looks up, and together they cover the area. A crack
    is a hole in the ground the size of a hairline, invisible until a drone's
    shadow falls through it.
    """
    mesh = getattr(terrain, "mesh", None)
    if mesh is None:
        return
    sizes = mesh.face_sizes.astype(np.int64)
    loops = mesh.face_loops
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    following = np.arange(len(loops)) + 1
    following[starts + sizes - 1] = starts
    pairs = np.sort(np.column_stack([loops, loops[following]]), axis=1)
    edges, counts = np.unique(pairs, axis=0, return_counts=True)
    open_edges = edges[counts == 1]
    # From the corner of the area: in RD metres the areas of small faces drown
    # in the rounding of products near 10^11.
    xy = mesh.vertices[:, :2]
    lo = xy.min(axis=0)
    xy = xy - lo
    span = xy.max(axis=0)

    def sides(points):
        return np.column_stack([
            np.abs(points[:, 0]) < 1e-6, np.abs(points[:, 0] - span[0]) < 1e-6,
            np.abs(points[:, 1]) < 1e-6, np.abs(points[:, 1] - span[1]) < 1e-6,
        ])

    # Open only along one side of the area: an edge from one side to another
    # cuts a corner off.
    along = (sides(xy[open_edges[:, 0]]) & sides(xy[open_edges[:, 1]])).any(axis=1)
    cracks = int((~along).sum())
    shared_by_three = int((counts > 2).sum())
    following_vertex = loops[following]
    twice = np.add.reduceat(
        xy[loops, 0] * xy[following_vertex, 1] - xy[following_vertex, 0] * xy[loops, 1], starts
    ) if len(sizes) else np.zeros(0)
    flipped = int((twice <= 0).sum())
    covered = 0.5 * float(twice.sum())
    whole = float(span[0] * span[1])
    missing = abs(whole - covered)
    report.add(
        "terrain_is_one_closed_sheet",
        cracks == 0 and shared_by_three == 0 and flipped == 0 and missing <= max(0.01, 1e-9 * whole),
        f"{cracks} crack edges, {shared_by_three} edges with more than two faces "
        f"and {flipped} faces upside down, over {len(mesh)} faces covering "
        f"{covered:,.2f} of {whole:,.2f} m2",
    )
    stats = mesh.stats or {}
    if "outline_edges_missing" in stats:
        # The layered style: a road's or a lawn's outline is a terrain edge,
        # or the layer object there takes in a sliver of the next one.
        left = int(stats["outline_edges_missing"])
        report.add(
            "terrain_follows_the_layer_outlines",
            left == 0,
            "every outline of a road, walkway or lawn is an edge of the terrain"
            if left == 0
            else f"{left} outline edges are not terrain edges; the faces there "
            f"went to whichever layer their middle lies in",
            severity="warning",
        )
    outlines = stats.get("outline_edges") or {}
    followed = sum(int(outlines.get(name, 0)) for name in ("waterline", "road_edge", "building_edge"))
    if expect_outlines:
        report.add(
            "terrain_follows_the_outlines",
            followed > 0 or "fallback" not in stats,
            (
                f"{followed} edges along outlines ("
                + ", ".join(f"{v} {k}" for k, v in outlines.items() if v)
                + f"); {round(100 * float(stats.get('quad_share', 0)))}% of faces are quads"
            )
            if "fallback" not in stats
            else f"the outlines could not be meshed, so the terrain is the plain grid: "
            f"{stats['fallback']}",
            severity="warning",
        )


__all__ = [
    "check_aerial",
    "check_bbox",
    "check_built_terrain",
    "check_terrain",
    "check_terrain_mesh",
]
