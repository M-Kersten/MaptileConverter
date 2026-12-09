"""The survey style's ground: the terrain draped with the aerial, the beds
sunk under its water, and the road network on it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common import build_mesh_object, log, planar_uv
from export import _triangulate_on_export
from ground import _load_surfaces
from materials import make_plain_material


def _water_bed_grid(scene: dict, work_dir: Path, shape=None) -> np.ndarray | None:
    """The per-body bed level on the terrain grid, or None if there is none.

    One level per water body, worked out upstream: levels across an area differ
    by metres, so a single shared bed would sit above the surface of the lowest
    canal and poke straight through it.
    """
    data = _load_surfaces(scene, work_dir)
    if data is None or "water_bed" not in data.files:
        return None
    bed = data["water_bed"]
    if bed.size == 0 or not np.isfinite(bed).any():
        return None
    if shape is not None and bed.shape != shape:
        return None
    return bed


def _sink_water_bed(
    scene: dict, work_dir: Path, heights: np.ndarray, n: int, quiet: bool = False
) -> np.ndarray:
    """Push the terrain under each water body below its surface.

    The DTM has almost nothing to work from over water, so the gap filler
    interpolates inward from the banks and leaves a mound where a canal should
    be. Left alone that mound pokes straight through the water surface, so the
    grid inside a water outline is set to a flat bed below its level.
    """
    bed = _water_bed_grid(scene, work_dir, heights.shape)
    if bed is None:
        return heights

    water = np.isfinite(bed)
    out = heights.copy()
    out[water] = np.minimum(out[water], bed[water])
    if not quiet:
        log(
            f"terrain: sank {int(water.sum())} cells to water beds between "
            f"{np.nanmin(bed):.2f} and {np.nanmax(bed):.2f} m NAP"
        )
    return out


def build_roads(scene: dict, work_dir: Path, make_material):
    """The road network: one object per street, junction and stretch of paving.

    Every street is quads cut straight across it from kerb to kerb, so a
    cross-section is an edge loop and so is every kerb; nothing sits in the
    middle of a surface. Junctions, and road no centreline reaches, are one
    face per piece of surface, bounded by its own outline. Footways stand on a
    kerb, and the edge of the whole network has a short skirt down into the
    ground. See src/roads.py.

    Each surface class is its own material slot, textured with the aerial and
    projected the way the terrain is, so the road looks as it did when it was
    pixels in the photo -- and the material is yours to replace. The second UV
    map, RoadUV, runs in metres across and along the street, for a tiling
    asphalt or brick texture and lane markings.
    """
    data = _load_surfaces(scene, work_dir)
    if data is None or "road_vertices" not in data.files:
        return []
    vertices_rd = data["road_vertices"].astype(np.float64)
    sizes = data["road_face_sizes"].astype(np.int64)
    if not len(sizes):
        return []
    loops = data["road_face_loops"].astype(np.int64)
    face_class = data["road_face_class"].astype(np.int64)
    face_object = data["road_face_object"].astype(np.int64)
    loop_uv = data["road_loop_uv"].astype(np.float64)
    object_names = [str(n) for n in data["road_object_names"]]
    object_kinds = [str(n) for n in data["road_object_kinds"]]
    face_kind = data["road_face_kind"] if "road_face_kind" in data.files else None

    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    names = scene.get("surfaces", {}).get("road_class_names", {})
    local = vertices_rd - np.array([origin_x, origin_y, z_offset])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    face_of_loop = np.repeat(np.arange(len(sizes)), sizes)

    materials: dict[int, object] = {}

    def material_for(code: int):
        if code not in materials:
            label = str(names.get(str(code), f"class_{code}"))
            if label == "kerb":
                materials[code] = make_plain_material("M_road_kerb", (0.42, 0.42, 0.40), 0.8)
            else:
                materials[code] = make_material(f"M_road_{label.replace('road_', '')}")
        return materials[code]

    objects = []
    for index, name in enumerate(object_names):
        faces = np.flatnonzero(face_object == index)
        if not len(faces):
            continue
        wanted = np.isin(face_of_loop, faces)
        own_loops = loops[wanted]
        used, remap = np.unique(own_loops, return_inverse=True)
        points = local[used]
        # The object's origin sits on the ground under the middle of it, so it
        # moves, rotates and snaps like the thing it is.
        origin = np.array(
            [0.5 * (points[:, 0].min() + points[:, 0].max()),
             0.5 * (points[:, 1].min() + points[:, 1].max()),
             points[:, 2].min()]
        )
        own_sizes = sizes[faces]
        own_starts = np.concatenate([[0], np.cumsum(own_sizes)[:-1]])
        codes = face_class[faces]
        slots = sorted(set(int(c) for c in codes))
        slot_of = {code: i for i, code in enumerate(slots)}
        obj = build_mesh_object(
            name,
            points - origin,
            remap,
            own_starts,
            own_sizes,
            # The top-down projection the terrain uses, from where the vertex
            # is in the model rather than in the object, so the photo lines up
            # across every join.
            planar_uv(points[remap][:, :2], scene["aerial"]["bbox_local"]),
            np.array([slot_of[int(c)] for c in codes]),
            [material_for(code) for code in slots],
            shade_smooth=False,
            extra_uvs={"RoadUV": loop_uv[wanted]},
        )
        obj.location = tuple(origin)
        obj["kind"] = object_kinds[index] if index < len(object_kinds) else "street"
        if face_kind is not None:
            # 0 surface, 1 kerb, 2 skirt: what the TerreinLab tools fit the
            # terrain under, and what they leave out.
            part = obj.data.attributes.new("road_part", "INT", "FACE")
            part.data.foreach_set("value", face_kind[faces].astype(np.int32))
        _triangulate_on_export(obj, quads="FIXED")
        objects.append(obj)

    quads = int((sizes == 4).sum())
    log(
        f"roads: {len(objects)} objects ({sum(1 for o in objects if o['kind'] == 'street')} "
        f"streets, {sum(1 for o in objects if o['kind'] == 'junction')} junctions), "
        f"{len(sizes)} faces of which {quads} quads, {len(vertices_rd)} vertices"
    )
    return objects


def _tag_surface_regions(
    obj, scene, work_dir, points, loop_vertices, loop_starts, loop_totals
) -> int:
    """Label every face with what it is, and group the vertices to match.

    This is what turns "flatten the ground under this building" from a lasso
    and a prayer into select-then-flatten. The class of every square metre is
    already worked out for the land cover map; it was simply never attached to
    the terrain, so the model arrived knowing which faces were road and telling
    nobody.

    Two forms, because Blender uses them for different things. A face attribute
    is exact and is what the spreadsheet and Select Similar read. Vertex groups
    are one click in the Object Data panel and, more to the point, they drive
    proportional editing -- which is what a designer levelling a plot actually
    reaches for.
    """
    surfaces = scene.get("surfaces") or {}
    if not surfaces.get("file"):
        return 0
    try:
        data = np.load(work_dir / surfaces["file"])
    except OSError:
        return 0
    if "class_grid" not in data:
        return 0
    grid = data["class_grid"]
    if grid.size == 0:
        return 0

    names = {int(k): v for k, v in (surfaces.get("class_names") or {}).items()}
    xmin, ymin, xmax, ymax = scene["bbox_local"]
    rows, cols = grid.shape

    # One class per face, read at the face centroid.
    corner_xy = points[loop_vertices][:, :2]
    centroids = np.add.reduceat(corner_xy, loop_starts, axis=0) / loop_totals[:, None]
    col = np.clip(
        ((centroids[:, 0] - xmin) / max(xmax - xmin, 1e-9) * cols).astype(int),
        0, cols - 1,
    )
    row = np.clip(
        ((centroids[:, 1] - ymin) / max(ymax - ymin, 1e-9) * rows).astype(int),
        0, rows - 1,
    )
    face_class = grid[row, col].astype(np.int32)

    mesh = obj.data
    attribute = mesh.attributes.new("surface_class", "INT", "FACE")
    attribute.data.foreach_set("value", face_class)

    # A vertex belongs to every class touching it, which is what you want at a
    # kerb: grabbing the road takes the edge of the pavement with it.
    loop_class = np.repeat(face_class, loop_totals)
    made = 0
    for value in np.unique(face_class):
        name = names.get(int(value)) or f"class_{int(value)}"
        members = np.unique(loop_vertices[loop_class == value])
        if not len(members):
            continue
        group = obj.vertex_groups.new(name=f"ground_{name}")
        group.add(members.tolist(), 1.0, "REPLACE")
        made += 1
    return made


# What the terrain mesh's bits mean, as vertex groups: select the group and
# the waterline, the road edge or a building outline is selected. Matches
# src/terrain_mesh.py, which this script may not import.
OUTLINE_GROUPS = (
    (1, "outline_waterline"),
    (2, "outline_road"),
    (4, "outline_building"),
    (8, "outline_row"),
    (16, "outline_bed"),
)
# Outlines proper, marked as seams so they show in edit mode. The rows and the
# bed are loops beside them, not outlines.
OUTLINE_SEAMS = 1 | 2 | 4


def build_terrain(scene: dict, work_dir: Path, material) -> object:
    """The terrain, draped with the aerial.

    The mesh whose edges follow the outlines on the ground when the pipeline
    made one (`terrain_mesh.npz`), else the regular grid. Every face is tagged
    with the surface it lies under, so the ground below a road or a lawn is
    one click away; see `_tag_surface_regions`.
    """
    data = np.load(work_dir / scene["terrain"]["file"])
    if "face_loops" in data.files:
        return _build_terrain_mesh(scene, work_dir, material, data)
    heights = data["heights"].astype(np.float64)
    xs = data["xs"]
    ys = data["ys"]

    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    n = heights.shape[0]

    heights = _sink_water_bed(scene, work_dir, heights, n)

    # Row 0 of the height grid is the southern edge, so a plain meshgrid lines
    # up with Blender's +Y = north without any flipping.
    grid_x, grid_y = np.meshgrid(xs - origin_x, ys - origin_y)
    vertices = np.column_stack(
        [grid_x.ravel(), grid_y.ravel(), (heights - z_offset).ravel()]
    )

    # Quads over the grid, wound counter-clockwise so the normals point up.
    row = np.arange(n - 1)
    col = np.arange(n - 1)
    cc, rr = np.meshgrid(col, row)
    bottom_left = (rr * n + cc).ravel()
    quads = np.column_stack(
        [
            bottom_left,
            bottom_left + 1,
            bottom_left + n + 1,
            bottom_left + n,
        ]
    )

    n_quads = len(quads)
    loop_vertex_indices = quads.ravel()
    loop_starts = np.arange(0, n_quads * 4, 4)
    loop_totals = np.full(n_quads, 4)

    uvs = planar_uv(vertices[loop_vertex_indices][:, :2], scene["aerial"]["bbox_local"])

    obj = build_mesh_object(
        "Terrain",
        vertices,
        loop_vertex_indices,
        loop_starts,
        loop_totals,
        uvs,
        np.zeros(n_quads),
        [material],
        shade_smooth=True,
    )
    groups = _tag_surface_regions(
        obj, scene, work_dir, vertices, loop_vertex_indices, loop_starts, loop_totals
    )
    # The ground as surveyed, before anything was pushed down under a road, so
    # the TerreinLab tools can put it back. Water beds stay sunk: that is not a
    # fit to the roads but a fix to the survey.
    if "measured" in data.files:
        measured = _sink_water_bed(
            scene, work_dir, data["measured"].astype(np.float64), n, quiet=True
        )
        attribute = obj.data.attributes.new("measured_z", "FLOAT", "POINT")
        attribute.data.foreach_set("value", (measured - z_offset).ravel().astype(np.float32))
    _triangulate_on_export(obj, quads="FIXED")
    spacing = float(xs[1] - xs[0]) if len(xs) > 1 else 0.0
    log(
        f"terrain: {n}x{n} vertices at {spacing:.2f} m, {n_quads} quads, "
        f"{groups} surface regions tagged"
    )
    return obj


def _build_terrain_mesh(scene: dict, work_dir: Path, material, data) -> object:
    """The terrain mesh: quads and triangles, its outlines tagged and grouped."""
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    vertices = data["vertices"].astype(np.float64) - [origin_x, origin_y, z_offset]
    sizes = data["face_sizes"].astype(np.int64)
    loops = data["face_loops"].astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    uvs = planar_uv(vertices[loops][:, :2], scene["aerial"]["bbox_local"])
    obj = build_mesh_object(
        "Terrain",
        vertices,
        loops,
        starts,
        sizes,
        uvs,
        np.zeros(len(sizes)),
        [material],
        shade_smooth=True,
    )
    mesh = obj.data
    groups = _tag_surface_regions(obj, scene, work_dir, vertices, loops, starts, sizes)
    # The ground as surveyed, before anything was pushed down under a road, so
    # the TerreinLab tools can put it back. Water beds are part of it: they are
    # not a fit to the roads but a fix to the survey.
    measured = mesh.attributes.new("measured_z", "FLOAT", "POINT")
    measured.data.foreach_set(
        "value", (data["measured_z"].astype(np.float64) - z_offset).astype(np.float32)
    )
    if len(mesh.polygons) == len(sizes):
        for name, key in (("ground_kind", "face_kind"), ("ground_part", "face_part")):
            if key in data.files:
                attribute = mesh.attributes.new(name, "INT", "FACE")
                attribute.data.foreach_set("value", data[key].astype(np.int32))
    marked = _mark_outlines(obj, data)
    _triangulate_on_export(obj, quads="FIXED")
    quads = int((sizes == 4).sum())
    log(
        f"terrain: {len(vertices)} vertices, {len(sizes)} faces of which "
        f"{quads} quads; {marked} outline edges marked; {groups} surface regions tagged"
    )
    return obj


def _mark_outlines(obj, data) -> int:
    """Seams, an `outline` edge attribute and a vertex group per outline kind."""
    if "edges" not in data.files or not len(data["edges"]):
        return 0
    mesh = obj.data
    wanted = data["edges"].astype(np.int64)
    bits = data["edge_on"].astype(np.int64)
    count = len(mesh.edges)
    have = np.zeros(count * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", have)
    have = np.sort(have.reshape(-1, 2).astype(np.int64), axis=1)
    n = int(len(mesh.vertices)) + 1
    have_key = have[:, 0] * n + have[:, 1]
    order = np.argsort(have_key)
    wanted = np.sort(wanted, axis=1)
    wanted_key = wanted[:, 0] * n + wanted[:, 1]
    at = np.clip(np.searchsorted(have_key[order], wanted_key), 0, count - 1)
    found = have_key[order][at] == wanted_key
    index = order[at[found]]
    edge_bits = np.zeros(count, dtype=np.int32)
    edge_bits[index] = bits[found]
    attribute = mesh.attributes.new("outline", "INT", "EDGE")
    attribute.data.foreach_set("value", edge_bits)
    seams = (edge_bits & OUTLINE_SEAMS) > 0
    try:
        mesh.edges.foreach_set("use_seam", seams)
    except Exception:  # noqa: BLE001 - a newer Blender keeps seams elsewhere
        pass
    if "vertex_on" in data.files:
        vertex_bits = data["vertex_on"].astype(np.int64)
        for bit, name in OUTLINE_GROUPS:
            members = np.flatnonzero(vertex_bits & bit)
            if len(members):
                group = obj.vertex_groups.new(name=name)
                group.add(members.tolist(), 1.0, "REPLACE")
    return int((edge_bits > 0).sum())
