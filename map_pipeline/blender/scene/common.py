"""What every builder shares: the log line, the bulk mesh builder, the
triangulation for the export, the layer gatherer, the photo UV and the
corner weld.
"""

from __future__ import annotations

import bpy
import numpy as np


def log(message: str) -> None:
    print(f"[blender] {message}", flush=True)


def build_mesh_object(
    name: str,
    vertices: np.ndarray,
    loop_vertex_indices: np.ndarray,
    loop_starts: np.ndarray,
    loop_totals: np.ndarray,
    uvs: np.ndarray,
    material_indices: np.ndarray,
    materials: list,
    shade_smooth: bool,
    normals: np.ndarray | None = None,
):
    """Create a mesh through the bulk API.

    ``foreach_set`` moves whole numpy arrays across in one call, which keeps a
    few hundred thousand triangles well under a second. Building the same mesh
    element by element takes minutes.

    `normals`, one per loop, are set as the mesh's own (custom split normals):
    a modelled pole stays round and its box beside it stays sharp.
    """
    mesh = bpy.data.meshes.new(name)
    n_vertices = len(vertices)
    n_loops = len(loop_vertex_indices)
    n_polygons = len(loop_starts)

    mesh.vertices.add(n_vertices)
    mesh.vertices.foreach_set("co", vertices.astype(np.float32).ravel())

    mesh.loops.add(n_loops)
    mesh.loops.foreach_set("vertex_index", loop_vertex_indices.astype(np.int32))

    mesh.polygons.add(n_polygons)
    mesh.polygons.foreach_set("loop_start", loop_starts.astype(np.int32))
    try:
        # Removed in some Blender versions, where the total is implied by the
        # next polygon's loop_start.
        mesh.polygons.foreach_set("loop_total", loop_totals.astype(np.int32))
    except Exception:  # noqa: BLE001 - version difference, not a failure
        pass

    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv_layer.data.foreach_set("uv", uvs.astype(np.float32).ravel())
    mesh.uv_layers.active = uv_layer
    if hasattr(uv_layer, "active_render"):
        uv_layer.active_render = True

    for material in materials:
        mesh.materials.append(material)
    if len(materials) > 1:
        mesh.polygons.foreach_set("material_index", material_indices.astype(np.int32))

    mesh.update()
    mesh.validate(verbose=False)

    # Mesh.shade_smooth() and shade_flat() only exist from Blender 4.1. Older
    # versions carry the flag per polygon, so fall back to setting it directly
    # rather than failing the whole run over shading.
    if hasattr(mesh, "shade_smooth") and hasattr(mesh, "shade_flat"):
        mesh.shade_smooth() if shade_smooth else mesh.shade_flat()
    else:
        mesh.polygons.foreach_set(
            "use_smooth", np.full(n_polygons, bool(shade_smooth), dtype=bool)
        )
    if normals is not None:
        if len(mesh.loops) == n_loops == len(normals):
            mesh.normals_split_custom_set(np.asarray(normals, dtype=np.float32).reshape(-1, 3))
        else:
            # validate() dropped a degenerate face, and the loops no longer
            # line up with the normals: Blender's own are close enough.
            log(f"{name}: {len(mesh.loops)} loops after validation for {len(normals)} normals; "
                f"kept Blender's normals")

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _triangulate_on_export(obj, quads: str = "FIXED") -> None:
    """Triangulate for the FBX, and only for the FBX.

    The .blend keeps its quads and n-gons, which is what an editor wants; the
    modifier is off in the viewport and on for render, and export_fbx turns
    render modifiers on while it writes. That decides the split here, where
    it can be matched, rather than leaving it to Unity's importer: the
    terrain's squares are cut first corner to third, south-west to
    north-east, which is the surface the pipeline placed every tree and lamp
    post on. N-gons -- junctions and the edges of car parks, some of them
    concave -- are cut by Blender's own polygon fill rather than by whatever
    an importer does with them.
    """
    if not hasattr(obj, "modifiers") or getattr(obj, "type", "MESH") != "MESH":
        return
    modifier = obj.modifiers.new("Triangulate for export", "TRIANGULATE")
    modifier.quad_method = quads
    modifier.ngon_method = "BEAUTY"
    if hasattr(modifier, "keep_custom_normals"):
        # The weighted normals of the layered ground survive the cut.
        modifier.keep_custom_normals = True
    modifier.show_viewport = False
    modifier.show_render = True


class _Layer:
    """Gather what a builder made into a collection, under one parent.

    The collection is how the .blend is organised; the parent empty is how the
    FBX is, because FBX has no collections and Unity builds its hierarchy from
    parents. Everything a builder adds without a parent of its own is put
    under the layer's empty.
    """

    def __init__(self, collection: str, parent: str | None = None):
        self.collection = collection
        self.parent = parent

    def __enter__(self):
        self.before = {obj.name for obj in bpy.data.objects}
        return self

    def __exit__(self, *exc_info):
        if exc_info[0] is not None:
            return False
        new = [obj for obj in bpy.data.objects if obj.name not in self.before]
        if not new:
            return False
        scene = bpy.context.scene
        collection = bpy.data.collections.get(self.collection)
        if collection is None:
            collection = bpy.data.collections.new(self.collection)
            scene.collection.children.link(collection)
        empty = None
        if self.parent:
            empty = bpy.data.objects.get(self.parent)
            if empty is None:
                empty = bpy.data.objects.new(self.parent, None)
                empty.empty_display_size = 5.0
                collection.objects.link(empty)
        for obj in new:
            for owner in list(obj.users_collection):
                owner.objects.unlink(obj)
            collection.objects.link(obj)
            if empty is not None and obj.parent is None:
                obj.parent = empty
        return False


def planar_uv(points_xy: np.ndarray, aerial_bbox_local: list[float]) -> np.ndarray:
    """Top-down UV from local XY, normalised to the aerial footprint.

    The terrain uses this, and so do the roofs when they have no atlas of
    their own (`roof_atlas_uvs`): the same photo as the ground around them.
    """
    xmin, ymin, xmax, ymax = aerial_bbox_local
    u = (points_xy[:, 0] - xmin) / (xmax - xmin)
    v = (points_xy[:, 1] - ymin) / (ymax - ymin)
    return np.column_stack([u, v])


def _weld_corners(corners, tolerance=1e-4):
    """Merge corners that are the same point, returning points plus indices."""
    quantised = np.round(corners / tolerance).astype(np.int64)
    _, first, inverse = np.unique(
        quantised, axis=0, return_index=True, return_inverse=True
    )
    order = np.argsort(np.argsort(first))
    return corners[np.sort(first)], order[inverse.ravel()].astype(np.int64)
