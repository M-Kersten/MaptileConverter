"""Headless Blender stage: intermediate files in, textured FBX out.

Runs two ways, and figures out which on its own:

    blender --background --python blender/process.py -- --work W --out O
    python  blender/process.py --work W --out O        # with the pip `bpy`

All the CityJSON and raster work already happened upstream. This script only
reads ``scene.json``, two npz files and the textures, so it stays thin and needs
no GUI add-on.

Axes: Blender is built here as X = RD easting, Y = RD northing, Z = NAP height.
The FBX exporter's Unity preset (forward -Z, up Y) turns that into Unity's
X = east, Y = up, Z = north.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import sys
from pathlib import Path

import bpy
import numpy as np

# ---------------------------------------------------------------------------
# Argument handling
# ---------------------------------------------------------------------------


def parse_args(argv: list[str]) -> tuple[Path, Path]:
    """Read --work and --out, from after the ``--`` separator when present."""
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        # Plain `python process.py ...`: drop the script name.
        argv = argv[1:] if argv and argv[0].endswith(".py") else argv

    import argparse

    parser = argparse.ArgumentParser(description="Build the scene and export FBX.")
    parser.add_argument("--work", required=True, help="intermediate file directory")
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args(argv)
    return Path(args.work), Path(args.out)


def log(message: str) -> None:
    print(f"[blender] {message}", flush=True)


# ---------------------------------------------------------------------------
# Scene helpers
# ---------------------------------------------------------------------------


def reset_scene() -> None:
    """Empty the startup file so a --background run starts from nothing."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for collection in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.objects,
    ):
        for item in list(collection):
            collection.remove(item)


def new_node_material(name: str):
    """A material with a node tree, on Blender 4 and 5 alike.

    Blender 5 gives every material its nodes and deprecates the switch.
    """
    material = bpy.data.materials.new(name=name)
    if bpy.app.version < (5, 0, 0):
        material.use_nodes = True
    return material


def make_textured_material(
    name: str, image_path: Path, roughness: float, normal_path: Path | None = None
):
    """Principled BSDF with `image_path` wired into base colour.

    FBX carries the base-colour texture reference and the scalar parameters, so
    this survives the trip into Unity as an albedo map. A normal map, when given,
    goes through a Normal Map node, which the FBX exporter writes to the
    material's bump slot.
    """
    material = new_node_material(name)
    nodes = material.node_tree.nodes
    links = material.node_tree.links

    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        output = nodes.get("Material Output") or nodes.new("ShaderNodeOutputMaterial")
        links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    texture = nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.load(str(image_path), check_existing=True)
    texture.image.name = image_path.name
    texture.extension = "REPEAT"
    texture.location = (-400, 0)
    links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])

    if normal_path is not None:
        normal_texture = nodes.new("ShaderNodeTexImage")
        normal_texture.image = bpy.data.images.load(
            str(normal_path), check_existing=True
        )
        normal_texture.image.name = normal_path.name
        # Normals are vectors, not colour: reading them through sRGB would bend
        # every one of them.
        normal_texture.image.colorspace_settings.name = "Non-Color"
        normal_texture.extension = "REPEAT"
        normal_texture.location = (-700, -320)

        normal_map = nodes.new("ShaderNodeNormalMap")
        normal_map.location = (-380, -320)
        links.new(normal_texture.outputs["Color"], normal_map.inputs["Color"])
        links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])

    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = roughness
    # Flat diffuse reads better than a shiny default for both aerial and facade.
    for socket in ("Specular IOR Level", "Specular"):
        if socket in bsdf.inputs:
            bsdf.inputs[socket].default_value = 0.15
            break

    return material


def make_cutout_material(name: str, image_path: Path, roughness: float):
    """Textured material whose transparent pixels are actually cut away.

    A fence is mostly holes. Wiring the image's alpha into the Principled
    BSDF's alpha socket and setting the blend method to a clip is what makes
    them holes rather than grey; without it a railing is a hoarding, and FBX
    carries the texture reference, so the receiving engine can read the same
    alpha out of the same PNG.
    """
    material = make_textured_material(name, image_path, roughness)
    nodes = material.node_tree.nodes
    links = material.node_tree.links

    bsdf = nodes.get("Principled BSDF")
    texture = next(
        (n for n in nodes if n.type == "TEX_IMAGE" and n.image
         and n.image.name == image_path.name),
        None,
    )
    if bsdf is not None and texture is not None and "Alpha" in bsdf.inputs:
        links.new(texture.outputs["Alpha"], bsdf.inputs["Alpha"])

    # The attribute moved about between versions and is gone in some; none of
    # them are worth failing the whole export over.
    for attribute, value in (
        ("blend_method", "CLIP"),
        ("shadow_method", "CLIP"),
        ("alpha_threshold", 0.5),
        ("use_backface_culling", False),
    ):
        try:
            setattr(material, attribute, value)
        except (AttributeError, TypeError):
            pass
    return material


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
    extra_uvs: dict | None = None,
):
    """Create a mesh through the bulk API.

    ``foreach_set`` moves whole numpy arrays across in one call, which keeps a
    few hundred thousand triangles well under a second. Building the same mesh
    element by element takes minutes.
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
    for uv_name, values in (extra_uvs or {}).items():
        extra = mesh.uv_layers.new(name=uv_name)
        extra.data.foreach_set("uv", np.asarray(values, dtype=np.float32).ravel())
    # The aerial projection is the one that draws; the others are for whoever
    # swaps the material.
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


@contextlib.contextmanager
def render_modifiers():
    """Every modifier as the render has it, for as long as an export runs.

    The FBX exporter evaluates the scene as the viewport shows it, whatever
    its "use render settings" option says: measured on Blender 4.2 and 5.2, a
    triangulation switched on for render only never reached the file, so
    Unity cut the quads and n-gons its own way. For the export each
    modifier's viewport switch is set to its render switch, and back after.
    """
    switched = []
    for obj in bpy.data.objects:
        for modifier in getattr(obj, "modifiers", ()):
            if modifier.show_viewport != modifier.show_render:
                switched.append((modifier, modifier.show_viewport))
                modifier.show_viewport = modifier.show_render
    try:
        yield len(switched)
    finally:
        for modifier, shown in switched:
            modifier.show_viewport = shown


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


def srgb_to_linear(value: float) -> float:
    """One sRGB channel, 0 to 1, as the linear value Blender's colours take."""
    value = float(value)
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def planar_uv(points_xy: np.ndarray, aerial_bbox_local: list[float]) -> np.ndarray:
    """Top-down UV from local XY, normalised to the aerial footprint.

    The terrain uses this, and so do the roofs when they have no atlas of
    their own (`roof_atlas_uvs`): the same photo as the ground around them.
    """
    xmin, ymin, xmax, ymax = aerial_bbox_local
    u = (points_xy[:, 0] - xmin) / (xmax - xmin)
    v = (points_xy[:, 1] - ymin) / (ymax - ymin)
    return np.column_stack([u, v])


# ---------------------------------------------------------------------------
# Terrain and water
# ---------------------------------------------------------------------------


def _load_surfaces(scene: dict, work_dir: Path):
    surface_file = scene.get("surfaces", {}).get("file")
    if not surface_file or not (work_dir / surface_file).is_file():
        return None
    return np.load(work_dir / surface_file)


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


def build_water(scene: dict, work_dir: Path, material, name: str = "Water",
                offset_m: float = 0.0, file: str | None = None):
    """Flat surfaces over the BGT water outlines, one level per body.

    The outlines were triangulated upstream, where the triangulation library
    lives. This script only gets what Blender itself bundles. `offset_m`
    raises or lowers every level: a tide.
    """
    if file:
        data = np.load(work_dir / file) if (work_dir / file).is_file() else None
    else:
        data = _load_surfaces(scene, work_dir)
    if data is None or "water_tris" not in data.files:
        return None

    triangles = data["water_tris"]
    if len(triangles) == 0:
        return None

    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])

    local = triangles.copy()
    local[:, :, 0] -= origin_x
    local[:, :, 1] -= origin_y
    local[:, :, 2] -= z_offset - float(offset_m)

    corners = local.reshape(-1, 3)
    n_triangles = len(local)

    # UV in metres so a tiling water texture keeps a constant wave scale.
    uvs = np.column_stack([corners[:, 0] / 8.0, corners[:, 1] / 8.0])

    obj = build_mesh_object(
        name,
        corners,
        np.arange(n_triangles * 3),
        np.arange(0, n_triangles * 3, 3),
        np.full(n_triangles, 3),
        uvs,
        np.zeros(n_triangles),
        [material],
        shade_smooth=False,
    )
    bodies = len(data["water_levels"]) if "water_levels" in data.files else 0
    log(f"water: {bodies} bodies, {n_triangles} triangles")
    return obj


# The harbour's objects, by kind as harbour.npz numbers them: Dutch names as
# the modellers name theirs, and a plain material each.
HARBOUR_OBJECTS = {
    "quay": ("Kademuren", "Beton", (0.8, 0.8, 0.8), 0.6),
    "jetty": ("Steigers", "Hout", (0.16, 0.1, 0.055), 0.8),
    "pontoon": ("Pontons", "Ponton", (0.12, 0.12, 0.13), 0.6),
    "mooring_post": ("Meerpalen", "Meerpaal", (0.06, 0.05, 0.04), 0.7),
    "catwalk": ("Loopbruggen", "Beton", (0.8, 0.8, 0.8), 0.6),
    "fender": ("Remmingswerk", "Hout", (0.16, 0.1, 0.055), 0.8),
    "railing": ("Leuningen", "Staal", (0.2, 0.22, 0.24), 0.4),
    "pile": ("Steigerpalen", "Meerpaal", (0.06, 0.05, 0.04), 0.7),
    "bollard": ("Bolders", "Gietijzer", (0.03, 0.03, 0.035), 0.5),
    "ladder": ("Kadetrappen", "Staal", (0.2, 0.22, 0.24), 0.4),
    "crane_rail": ("Kraanbanen", "Staal", (0.2, 0.22, 0.24), 0.4),
    # Painted per crane and per container: the paints are in harbour.npz.
    "crane": ("Kranen", "Staal", (0.2, 0.22, 0.24), 0.4),
    "container": ("Containers", "Container_Grijs", (0.35, 0.36, 0.37), 0.6),
}
# Painted steel: the railings along bridges and catwalks.
RAILING_MATERIAL = ("Staal", (0.2, 0.22, 0.24), 0.4)
# The road through a tunnel: the layered style's own asphalt, by name, so a
# model in that style has one asphalt rather than two.
TUNNEL_ROAD_MATERIAL = ("Asfalt", (0.0496, 0.0496, 0.0496), 0.5)


def _werf_brick(scene: dict, work_dir: Path):
    """The old brick of the cellar walls, as a material, or None without any."""
    entry = (scene.get("layered") or {}).get("werf") or {}
    name = entry.get("brick")
    if not name or not (work_dir / name).is_file():
        return None
    existing = bpy.data.materials.get("M_werf_brick")
    if existing is not None:
        return existing
    folder = Path(scene.get("_out_dir") or work_dir)
    for file in (name, entry.get("brick_normal")):
        if file and (work_dir / file).is_file() and (work_dir / file).resolve() != (folder / file).resolve():
            shutil.copyfile(work_dir / file, folder / file)
    normal = entry.get("brick_normal")
    return make_textured_material(
        "M_werf_brick", folder / name, 0.85,
        folder / normal if normal and (folder / normal).is_file() else None,
    )


# Lock gates are tarred timber, their balance beams painted white, a weir is
# steel: no texture says any of that better than the colour does.
PLAIN_STRUCTURES = {
    "lock_gate": ("Sluisdeur", (0.07, 0.05, 0.035), 0.8),
    "lock_beam": ("Balans", (0.82, 0.82, 0.8), 0.6),
    "weir": ("Stuw", (0.23, 0.25, 0.26), 0.5),
}


def build_harbour(scene: dict, work_dir: Path, prefix: str) -> list:
    """Quay faces, jetties, cranes, containers and the rest: one object per kind.

    A kind is one material, except where its triangles carry a paint of
    their own (a crane's colour, a container's): those get a slot each.
    """
    import bmesh

    path = work_dir / str(scene["layered"]["harbour"])
    if not path.is_file():
        return []
    data = np.load(path)
    tris = data["tris"].astype(np.float64)
    kinds = data["tri_kind"].astype(np.int64)
    names = [str(n) for n in data["kind_names"]]
    paints = (
        data["tri_paint"].astype(np.int64) if "tri_paint" in data.files
        else np.full(len(kinds), -1, dtype=np.int64)
    )
    paint_names = [str(n) for n in data["paint_names"]] if "paint_names" in data.files else []
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    tris = tris - [origin_x, origin_y, z_offset]
    made = []
    for k, kind in enumerate(names):
        sel = tris[kinds == k]
        if not len(sel) or kind not in HARBOUR_OBJECTS:
            continue
        word, material_name, rgb, rough = HARBOUR_OBJECTS[kind]
        # Slot 0 is the kind's own material; each paint used gets the next.
        slots = [(material_name, rgb, rough)]
        painted = paints[kinds == k]
        slot_of = np.zeros(len(sel), dtype=np.int64)
        for paint in np.unique(painted[painted >= 0]):
            slot_of[painted == paint] = len(slots)
            slots.append((
                paint_names[paint],
                tuple(float(c) for c in data["paint_rgb"][paint]),
                float(data["paint_rough"][paint]),
            ))
        materials = [
            bpy.data.materials.get(name) or make_plain_material(name, colour, roughness)
            for name, colour, roughness in slots
        ]
        corners = sel.reshape(-1, 3)
        n = len(sel)
        uvs = np.column_stack([corners[:, 0] / 2.0, corners[:, 1] / 2.0])
        brick = _werf_brick(scene, work_dir) if kind == "quay" else None
        if brick is not None:
            # Where the streets have cellar walls the quays are their brick.
            materials[0], uvs = brick, _face_uv(sel, 4.0)
        obj = build_mesh_object(
            f"{prefix}_{word}",
            corners,
            np.arange(n * 3),
            np.arange(0, n * 3, 3),
            np.full(n, 3),
            uvs,
            slot_of,
            materials,
            shade_smooth=False,
        )
        # One vertex per corner, and the faces turned outwards.
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
        obj["maptile_role"] = f"harbour_{kind}"
        made.append(obj.name)
        log(f"harbour: {obj.name}, {n} triangles")
    return made


# The corners of every guardrail post's foot and the top of the rail at every
# post, local coordinates, for the summary to measure against the ground.
_GUARDRAIL_POINTS = {}  # type: dict


def build_guardrails(scene: dict, work_dir: Path, prefix: str):
    """The steel guardrails along the motorway: one object, `<prefix>_Geleiderail`.

    Rail and posts arrive as one welded triangle mesh from src/guardrails.py,
    every face already turned outwards, in the painted steel the railings
    wear. Returns the object, or None where there are none.
    """
    _GUARDRAIL_POINTS.clear()
    name = str(scene["layered"].get("guardrails") or "")
    path = work_dir / name
    if not name or not path.is_file():
        return None
    data = np.load(path)
    triangles = data["triangles"].astype(np.int64)
    if not len(triangles):
        return None
    origin = np.array([*scene["origin_rd"], float(scene["ground_z_offset_nap"])])
    vertices = data["vertices"].astype(np.float64) - origin
    material = bpy.data.materials.get(RAILING_MATERIAL[0]) or make_plain_material(
        *RAILING_MATERIAL
    )
    n = len(triangles)
    obj = build_mesh_object(
        f"{prefix}_Geleiderail",
        vertices,
        triangles.reshape(-1),
        np.arange(0, n * 3, 3),
        np.full(n, 3),
        # Metres along the rail and up from the ground, per loop.
        data["uv"][triangles].reshape(-1, 2),
        np.zeros(n),
        [material],
        shade_smooth=False,
    )
    obj["maptile_role"] = "guardrail"
    if "post_corners" in data.files and "rail_top" in data.files:
        _GUARDRAIL_POINTS["corners"] = data["post_corners"] - origin
        _GUARDRAIL_POINTS["tops"] = data["rail_top"] - origin
    posts = len(_GUARDRAIL_POINTS.get("corners", ())) // 4
    log(f"guardrails: {obj.name}, {posts} posts, {n} triangles")
    return obj


# The layered style's water: a dark, slightly green harbour blue.
WATER_RGB = (0.018, 0.045, 0.05)


def make_plain_material(name: str, colour, roughness: float):
    """An untextured Principled BSDF: a kerb is grey concrete, not photo."""
    material = new_node_material(name)
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = roughness
    material.diffuse_color = (*colour, 1.0)
    return material


# ---------------------------------------------------------------------------
# Physical materials, and the list Unity reads them from
# ---------------------------------------------------------------------------

# The name of the list beside the FBX (TerreinLabNames.MaterialsFile).
MATERIALS_FILE = "materials.json"

# What the FBX cannot carry, per material made here on purpose: the mask map,
# the tint over a colour map, metalness and smoothness as meant. Materials made
# by the other helpers are described from their node trees instead, in
# `_describe_material`.
MATERIAL_SPECS: dict[str, dict] = {}


def _srgb_to_linear(value: float) -> float:
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(value: float) -> float:
    value = max(0.0, float(value))
    return value * 12.92 if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055


def _socket(node, identifier: str, outputs: bool = False):
    """A socket by identifier: the Mix node has an A and a B for every type."""
    sockets = node.outputs if outputs else node.inputs
    return next((s for s in sockets if s.identifier == identifier), None)


def _image_node(nodes, path: Path, *, data: bool, location):
    node = nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(str(path), check_existing=True)
    node.image.name = path.name
    if data:
        # Metal, smoothness and normals are numbers, not colours.
        node.image.colorspace_settings.name = "Non-Color"
    node.extension = "REPEAT"
    node.location = location
    return node


def make_pbr_material(
    name: str,
    colour_srgb,
    metallic: float,
    smoothness: float,
    maps: dict | None = None,
):
    """A kit surface as a Principled BSDF: colour map x tint, normal, metal and smoothness.

    `colour_srgb` is 0-255 sRGB and multiplies the colour map, which is how
    nine paint colours share one photograph. `maps` holds the colour, normal
    and mask (metal in R, smoothness in A) files beside the FBX, or is None
    for a surface with no texture -- glass, water, car paint.

    The FBX keeps only the colour map, and only when it feeds Base Color
    directly; the tint, the mask and the scalars travel in materials.json.
    """
    material = new_node_material(name)
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        output = nodes.get("Material Output") or nodes.new("ShaderNodeOutputMaterial")
        links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])

    srgb = [max(0.0, min(1.0, float(c) / 255.0)) for c in colour_srgb]
    tint = tuple(_srgb_to_linear(c) for c in srgb)
    bsdf.inputs["Base Color"].default_value = (*tint, 1.0)
    bsdf.inputs["Metallic"].default_value = float(metallic)
    bsdf.inputs["Roughness"].default_value = 1.0 - float(smoothness)
    material.diffuse_color = (*tint, 1.0)
    spec = {
        "base_color": [round(c, 4) for c in srgb],
        "metallic": round(float(metallic), 3),
        "smoothness": round(float(smoothness), 3),
    }

    if maps:
        colour = _image_node(nodes, maps["colour"], data=False, location=(-700, 200))
        white = all(c >= 0.999 for c in srgb)
        if white or "ShaderNodeMix" not in dir(bpy.types):
            links.new(colour.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            mix = nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.location = (-380, 200)
            _socket(mix, "Factor_Float").default_value = 1.0
            links.new(colour.outputs["Color"], _socket(mix, "A_Color"))
            _socket(mix, "B_Color").default_value = (*tint, 1.0)
            links.new(_socket(mix, "Result_Color", outputs=True), bsdf.inputs["Base Color"])

        normal = _image_node(nodes, maps["normal"], data=True, location=(-700, -320))
        normal_map = nodes.new("ShaderNodeNormalMap")
        normal_map.location = (-380, -320)
        links.new(normal.outputs["Color"], normal_map.inputs["Color"])
        links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])

        mask = _image_node(nodes, maps["mask"], data=True, location=(-1000, -40))
        # Smoothness sits in alpha, and premultiplying it into the colour
        # would scale the metal by it.
        mask.image.alpha_mode = "CHANNEL_PACKED"
        split = nodes.new("ShaderNodeSeparateColor")
        split.location = (-700, -40)
        links.new(mask.outputs["Color"], split.inputs[0])
        links.new(split.outputs[0], bsdf.inputs["Metallic"])
        rough = nodes.new("ShaderNodeMath")
        rough.operation = "SUBTRACT"
        rough.location = (-380, -120)
        rough.inputs[0].default_value = 1.0
        links.new(mask.outputs["Alpha"], rough.inputs[1])
        links.new(rough.outputs[0], bsdf.inputs["Roughness"])

        spec.update(
            base_map=maps["colour"].name,
            normal_map=maps["normal"].name,
            mask_map=maps["mask"].name,
        )

    MATERIAL_SPECS[name] = spec
    return material


def apply_kit_materials(scene: dict, work_dir: Path, out_dir: Path) -> dict:
    """Swap the furniture and vehicle atlases for physical materials, face by face.

    The builders point every face's UVs at the middle of one atlas patch.
    That patch says what the face is -- metal, wood, red paint, car colour
    three -- so the patch nearest a face's UV picks its surface, and the face
    gets that surface's material and UVs boxed out of its own position in
    metres, sampling the texture at its real size. The builders need not
    know: anything drawn with the atlases is converted, the barriers and the
    vehicles included.

    Box UVs: each face is projected along the axis its normal points most
    along. Kit pieces are boxes and bars, so that is a face's own plane.
    """
    kit = scene.get("kit") or {}
    surfaces = kit.get("surfaces") or {}
    sets = kit.get("sets") or {}
    atlases = {
        name: table
        for name, table in (kit.get("atlases") or {}).items()
        if table and bpy.data.materials.get(name) is not None
    }
    if not surfaces or not atlases:
        return {}
    prefix = str(kit.get("material_prefix") or "M_kit_")

    made: dict[str, object] = {}

    def material_for(surface: str):
        if surface not in made:
            entry = surfaces[surface]
            set_name = entry.get("set")
            maps = None
            if set_name in sets:
                maps = {}
                for key in ("colour", "normal", "mask"):
                    file = sets[set_name][key]
                    source, target = work_dir / file, out_dir / file
                    if source.is_file() and source.resolve() != target.resolve():
                        shutil.copyfile(source, target)
                    maps[key] = target
                if not all(path.is_file() for path in maps.values()):
                    maps = None
            made[surface] = make_pbr_material(
                f"{prefix}{surface}",
                entry["colour"],
                float(entry["metallic"]),
                float(entry["smoothness"]),
                maps,
            )
        return made[surface]

    def tile_of(surface: str) -> float:
        set_name = surfaces[surface].get("set")
        return float(sets[set_name]["tile_m"]) if set_name in sets else 1.0

    faces: dict[str, int] = {}
    done: set[str] = set()
    for obj in list(bpy.context.scene.objects):
        if obj.type != "MESH" or obj.data is None or obj.data.name in done:
            continue
        mesh = obj.data
        slots = list(mesh.materials)
        names = [m.name if m is not None else None for m in slots]
        if not any(name in atlases for name in names):
            continue
        done.add(mesh.name)
        n_poly = len(mesh.polygons)
        n_loops = len(mesh.loops)
        if n_poly == 0 or mesh.uv_layers.active is None:
            continue

        mat_index = np.zeros(n_poly, dtype=np.int32)
        mesh.polygons.foreach_get("material_index", mat_index)
        loop_start = np.zeros(n_poly, dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", loop_start)
        loop_total = np.zeros(n_poly, dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", loop_total)
        normals = np.zeros(n_poly * 3, dtype=np.float32)
        mesh.polygons.foreach_get("normal", normals)
        normals = normals.reshape(-1, 3)
        co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        loop_vertex = np.zeros(n_loops, dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loop_vertex)
        uv_layer = mesh.uv_layers.active
        uvs = np.zeros(n_loops * 2, dtype=np.float32)
        uv_layer.data.foreach_get("uv", uvs)
        uvs = uvs.reshape(-1, 2)
        first_uv = uvs[loop_start]

        new_materials: list = []
        new_index = np.zeros(n_poly, dtype=np.int32)
        convert = np.zeros(n_poly, dtype=bool)
        tile = np.ones(n_poly, dtype=np.float64)

        def slot_of(material) -> int:
            if material not in new_materials:
                new_materials.append(material)
            return new_materials.index(material)

        for old, name in enumerate(names):
            chosen = mat_index == old
            if not chosen.any():
                continue
            polys = np.flatnonzero(chosen)
            table = atlases.get(name)
            if table is None:
                new_index[polys] = slot_of(slots[old])
                continue
            patch_names = list(table)
            centres = np.asarray([table[p] for p in patch_names], dtype=np.float64)
            distance = ((first_uv[polys, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
            nearest = distance.argmin(axis=1)
            for k in np.unique(nearest):
                these = polys[nearest == k]
                surface = patch_names[int(k)]
                if surface not in surfaces:
                    # A patch with no surface keeps its flat atlas colour.
                    new_index[these] = slot_of(slots[old])
                    continue
                new_index[these] = slot_of(material_for(surface))
                convert[these] = True
                tile[these] = tile_of(surface)
                faces[surface] = faces.get(surface, 0) + len(these)

        if convert.any():
            order = np.argsort(loop_start)
            poly_of_loop = np.empty(n_loops, dtype=np.int64)
            for poly in order:
                poly_of_loop[loop_start[poly]:loop_start[poly] + loop_total[poly]] = poly
            points = co[loop_vertex]
            axis = np.abs(normals[poly_of_loop]).argmax(axis=1)
            u = np.where(axis == 0, points[:, 1], points[:, 0])
            v = np.where(axis == 2, points[:, 1], points[:, 2])
            moved = convert[poly_of_loop]
            scale = tile[poly_of_loop]
            uvs[moved, 0] = u[moved] / scale[moved]
            uvs[moved, 1] = v[moved] / scale[moved]
            uv_layer.data.foreach_set("uv", uvs.ravel())

        mesh.materials.clear()
        for material in new_materials:
            mesh.materials.append(material)
        mesh.polygons.foreach_set("material_index", new_index)
        mesh.update()

    if faces:
        log(
            f"kit materials: {sum(faces.values())} faces on {len(made)} physical "
            f"materials ({', '.join(f'{k} {v}' for k, v in sorted(faces.items(), key=lambda kv: -kv[1])[:8])})"
        )
    return faces


def _describe_material(material) -> dict:
    """What a material made by the plain helpers means, read off its nodes."""
    spec: dict = {}
    nodes = material.node_tree.nodes if material.node_tree else []
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        colour = list(material.diffuse_color)[:3]
        return {"base_color": [round(_linear_to_srgb(c), 4) for c in colour],
                "metallic": 0.0, "smoothness": 0.2}

    def linked_image(socket):
        if socket is None or not socket.is_linked:
            return None
        node = socket.links[0].from_node
        if node.type == "NORMAL_MAP":
            return linked_image(node.inputs.get("Color"))
        if node.type == "TEX_IMAGE" and node.image is not None:
            return node
        return None

    base = linked_image(bsdf.inputs.get("Base Color"))
    if base is not None:
        spec["base_map"] = Path(bpy.path.abspath(base.image.filepath)).name or base.image.name
        spec["base_color"] = [1.0, 1.0, 1.0]
    else:
        colour = list(bsdf.inputs["Base Color"].default_value)[:3]
        spec["base_color"] = [round(_linear_to_srgb(c), 4) for c in colour]
    normal = linked_image(bsdf.inputs.get("Normal"))
    if normal is not None:
        spec["normal_map"] = Path(bpy.path.abspath(normal.image.filepath)).name or normal.image.name
    spec["metallic"] = round(float(bsdf.inputs["Metallic"].default_value), 3)
    spec["smoothness"] = round(1.0 - float(bsdf.inputs["Roughness"].default_value), 3)
    alpha = bsdf.inputs.get("Alpha")
    if alpha is not None and alpha.is_linked:
        # The cutouts: fences, sign faces, road symbols. Clipped, never
        # blended, and seen from both sides -- a fence has no back.
        spec["alpha_clip"] = True
        spec["cutoff"] = round(float(getattr(material, "alpha_threshold", 0.5) or 0.5), 3)
        spec["double_sided"] = True
    strength = bsdf.inputs.get("Emission Strength")
    emission = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
    if strength is not None and emission is not None and float(strength.default_value) > 0:
        rgb = list(emission.default_value)[:3]
        if max(rgb) > 0:
            spec["emission"] = [round(_linear_to_srgb(c) * float(strength.default_value), 4) for c in rgb]
    return spec


def write_material_list(out_dir: Path) -> Path:
    """materials.json: every material in the scene as Unity's Lit shader should have it.

    The FBX carries a colour map, a normal map and a diffuse colour, and
    loses the rest on the way: the metal and smoothness maps, the tint over a
    colour map, alpha clipping, two-sided faces. Unity's importer
    (TerreinLabMaterials.cs) reads this file and sets them.
    """
    used: dict[str, object] = {}
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        for slot in obj.material_slots:
            if slot.material is not None:
                used[slot.material.name] = slot.material
    entries = {}
    for name in sorted(used):
        entries[name] = dict(MATERIAL_SPECS.get(name) or _describe_material(used[name]))
    payload = {
        "version": 1,
        "shader": "Universal Render Pipeline/Lit",
        "note": (
            "Colours are sRGB 0-1 and multiply base_map. mask_map is URP's "
            "metallic-smoothness layout: metal in R, smoothness in A. Files "
            "lie beside the FBX."
        ),
        "materials": entries,
    }
    path = out_dir / MATERIALS_FILE
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    log(f"wrote {path.name}: {len(entries)} materials")
    return path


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


def _weld_corners(corners, tolerance=1e-4):
    """Merge corners that are the same point, returning points plus indices."""
    quantised = np.round(corners / tolerance).astype(np.int64)
    _, first, inverse = np.unique(
        quantised, axis=0, return_index=True, return_inverse=True
    )
    order = np.argsort(np.argsort(first))
    return corners[np.sort(first)], order[inverse.ravel()].astype(np.int64)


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


# How many of the lowest and the highest layer vertices the summary lists.
EXTREMES = 50


def _layered_summary(layered: dict) -> dict:
    """What the modifiers actually made of the layers, for the checks.

    Faces per walkway object once evaluated, so a check can tell kerbs from a
    flat outline; and how high every evaluated vertex of every layer stands
    above the ground, by role, so it can tell a road lying on the ground from
    one that floats or sinks, and a kerb at its height from a runaway one.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.geometry import barycentric_transform

    depsgraph = bpy.context.evaluated_depsgraph_get()
    tree = None
    if _GROUND:
        # The whole ground as built, laid flat, so the nearest point of it is
        # the point straight below, edge of the area included; the height is
        # then read off the same triangle standing up. The layers are part of
        # it, so a road reads 0 above it and a kerb its own height.
        g_vertices, g_starts, g_sizes = _GROUND["vertices"], _GROUND["starts"], _GROUND["sizes"]
        g_loops = _GROUND["loops"]
        fans = g_sizes - 2
        face = np.repeat(np.arange(len(g_sizes)), fans)
        step = np.arange(int(fans.sum())) - np.repeat(np.cumsum(fans) - fans, fans) + 1
        first = g_starts[face]
        tris = [tuple(t) for t in np.column_stack(
            [g_loops[first], g_loops[first + step], g_loops[first + step + 1]]
        ).tolist()]
        standing = [Vector(p) for p in g_vertices.tolist()]
        flat = [Vector((p.x, p.y, 0.0)) for p in standing]
        tree = BVHTree.FromPolygons(flat, tris)

    def height_on(surface, x, y):
        """The height of a (tree, flat, standing, triangles) surface straight below."""
        on_tree, on_flat, on_standing, on_tris = surface
        point, _, index, _ = on_tree.find_nearest(Vector((x, y, 0.0)))
        if index is None:
            return None
        a, b, c = on_tris[index]
        return barycentric_transform(
            point, on_flat[a], on_flat[b], on_flat[c],
            on_standing[a], on_standing[b], on_standing[c],
        ).z

    def own_surface(obj):
        """An object's own faces as built, laid flat, as `height_on` reads them.

        A kerb is put back at the height of the walkway straight below it,
        or of its nearest edge where it stands just past it -- on a quay, at
        the quay top, not the canal bed under it -- so that is what it is
        measured against.
        """
        mesh = obj.data
        mesh.calc_loop_triangles()
        matrix = obj.matrix_world
        up = [matrix @ v.co for v in mesh.vertices]
        down = [Vector((p.x, p.y, 0.0)) for p in up]
        faces = [tuple(t.vertices) for t in mesh.loop_triangles]
        return BVHTree.FromPolygons(down, faces), down, up, faces

    raw, evaluated = 0, 0
    heights: dict[str, list] = {}
    missed: dict[str, int] = {}
    beyond: dict[str, float] = {}
    for name in layered.get("objects", []):
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        role = str(obj.get("maptile_role", "ground"))
        holder = obj.evaluated_get(depsgraph)
        mesh = holder.to_mesh()
        try:
            if role == "walkway":
                raw += len(obj.data.polygons)
                evaluated += len(mesh.polygons)
            if tree is None:
                continue
            co = np.empty(len(mesh.vertices) * 3)
            mesh.vertices.foreach_get("co", co)
            matrix = np.asarray(obj.matrix_world)
            world = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
            # How far the modifiers carried anything past the object's own
            # outline: a runaway kerb mitre shows here and nowhere else.
            own = np.empty(len(obj.data.vertices) * 3)
            obj.data.vertices.foreach_get("co", own)
            own = own.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
            if len(own) and len(world):
                past = max(
                    float((own[:, :2].min(axis=0) - world[:, :2].min(axis=0)).max()),
                    float((world[:, :2].max(axis=0) - own[:, :2].max(axis=0)).max()),
                    0.0,
                )
                beyond[role] = max(beyond.get(role, 0.0), past)
            # Straight up from the ground the layer is part of: a road or a
            # lawn reads 0, a walkway its kerb.
            surface = own_surface(obj) if role == "walkway" else (tree, flat, standing, tris)
            for x, y, z in world:
                ground = height_on(surface, x, y)
                if ground is None:
                    missed[role] = missed.get(role, 0) + 1
                    continue
                gap = z - ground
                if not np.isfinite(gap):
                    missed[role] = missed.get(role, 0) + 1
                    continue
                heights.setdefault(role, []).append(gap)
        finally:
            holder.to_mesh_clear()
    guardrail = {}
    rail = bpy.data.objects.get(str(layered.get("guardrail_object") or ""))
    if rail is not None and tree is not None:
        guardrail = _guardrail_summary(rail, (tree, flat, standing, tris), height_on)
    above = {
        role: {
            "min_m": round(float(np.min(values)), 4),
            "max_m": round(float(np.max(values)), 4),
            "vertices": len(values),
            # The extremes, so a check can count how many miss its band.
            "lowest_m": [round(float(v), 4) for v in np.sort(values)[:EXTREMES]],
            "highest_m": [round(float(v), 4) for v in np.sort(values)[::-1][:EXTREMES]],
            "missed": missed.get(role, 0),
            "beyond_outline_m": round(beyond.get(role, 0.0), 3),
        }
        for role, values in heights.items()
        if values
    }
    return {
        "walkway_faces": raw,
        "walkway_faces_evaluated": evaluated,
        "height_above_terrain": above,
        **({"guardrail": guardrail} if guardrail else {}),
    }


# How near a vertex of the object has to be to a point src/guardrails.py
# placed to be that point: it is a vertex, moved only by float32.
GUARDRAIL_POINT_REACH_M = 0.002


def _guardrail_summary(obj, ground, height_on) -> dict:
    """How the guardrails stand on the ground as built, for the checks.

    For every post src/guardrails.py placed, whether the object has its four
    foot corners, and how far into the ground each corner is; for every
    post, whether the object has the top of the rail's face there, and how
    high above the ground that is.
    """
    from mathutils.kdtree import KDTree

    mesh = obj.data
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    matrix = np.asarray(obj.matrix_world)
    world = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    lookup = KDTree(len(world))
    for i, point in enumerate(world.tolist()):
        lookup.insert(point, i)
    lookup.balance()

    def measured(points, sign):
        """Which points the object has, and each one's height against the ground."""
        have, heights = [], []
        for x, y, z in np.asarray(points, dtype=np.float64).reshape(-1, 3).tolist():
            _, _, distance = lookup.find((x, y, z))
            have.append(distance is not None and distance <= GUARDRAIL_POINT_REACH_M)
            below = height_on(ground, x, y)
            if below is not None and np.isfinite(below):
                heights.append(sign * (z - below))
        return np.array(have, dtype=bool), heights

    corners, depths = measured(_GUARDRAIL_POINTS.get("corners", ()), -1.0)
    tops, heights = measured(_GUARDRAIL_POINTS.get("tops", ()), 1.0)
    out = {
        "object": obj.name,
        "posts": int(len(corners) // 4),
        "posts_found": int(corners.reshape(-1, 4).all(axis=1).sum()) if len(corners) else 0,
        "rail_points": int(len(tops)),
        "rail_points_found": int(tops.sum()),
    }
    if depths:
        out.update(
            foot_depth_min_m=round(float(min(depths)), 4),
            foot_depth_max_m=round(float(max(depths)), 4),
        )
    if heights:
        out.update(
            rail_top_min_m=round(float(min(heights)), 4),
            rail_top_max_m=round(float(max(heights)), 4),
        )
    return out


def _terrain_summary(names="Terrain") -> dict:
    """Vertex and face counts of the ground as built, for the checks to read.

    `names` is one object or, for the layered style, every object the ground
    is made of: their faces are added up and their vertices counted once per
    place, since two objects meeting along an edge each carry its vertices.
    """
    if isinstance(names, str):
        names = [names]
    objects = [bpy.context.scene.objects.get(n) for n in names]
    objects = [o for o in objects if o is not None and o.type == "MESH"]
    if not objects:
        return {}
    faces = quads = 0
    places = []
    for obj in objects:
        mesh = obj.data
        totals = np.empty(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", totals)
        faces += len(totals)
        quads += int((totals == 4).sum())
        co = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        matrix = np.asarray(obj.matrix_world)
        places.append(co.reshape(-1, 3)[:, :2] @ matrix[:2, :2].T + matrix[:2, 3])
    places = np.concatenate(places)
    vertices = (
        len(places) if len(objects) == 1
        else len(np.unique(np.rint(places * 1000.0).astype(np.int64), axis=0))
    )
    return {
        "vertices": int(vertices),
        "faces": int(faces),
        "quads": int(quads),
        # A grid is quads, every adaptive mesh is triangles. One number tells
        # you which of the two the model actually contains.
        "triangles": int(faces - quads),
    }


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


# ---------------------------------------------------------------------------
# The modellers' style: a coarse terrain with the ground layers on it
# ---------------------------------------------------------------------------

# Layer numbers as src/layered.py writes them; this script may not import it.
LAYER_ROAD, LAYER_MOTORWAY, LAYER_WALKWAY, LAYER_GRASS = 1, 4, 5, 6
LAYER_ROLES = {
    LAYER_ROAD: "road", LAYER_MOTORWAY: "road",
    LAYER_WALKWAY: "walkway", LAYER_GRASS: "grass",
}
CURB_ASSET = Path(__file__).resolve().with_name("assets") / "curb_generator.blend"
CURB_GROUP = "CurbGenerator"


def set_modifier_input(modifier, name: str, value) -> bool:
    """Set a geometry-nodes modifier input by the name its interface shows.

    Blender 4 keeps the values as ID properties on the modifier; Blender 5
    under ``modifier.properties.inputs``, one struct per socket.
    """
    for item in modifier.node_group.interface.items_tree:
        if getattr(item, "item_type", "") != "SOCKET" or item.in_out != "INPUT":
            continue
        if item.name != name:
            continue
        holder = getattr(modifier, "properties", None)
        if holder is not None and hasattr(holder, "inputs"):
            getattr(holder.inputs, item.identifier).value = value
        else:
            modifier[item.identifier] = value
        return True
    return False


def load_curb_generator():
    """The modellers' curb generator, appended from the asset in the repo.

    It is built on the Bevel geometry node, which only Blender 5 has; with an
    older Blender the walkways are left flat and the run says so.
    """
    group = bpy.data.node_groups.get(CURB_GROUP)
    if group is not None:
        return group
    if bpy.app.version < (5, 0, 0):
        log(
            f"WARNING: the curb generator needs Blender 5; this is "
            f"{bpy.app.version_string}, so the walkways are left flat without kerbs"
        )
        return None
    if not CURB_ASSET.is_file():
        log(f"WARNING: {CURB_ASSET} is missing, so the walkways get no kerbs")
        return None
    with bpy.data.libraries.load(str(CURB_ASSET), link=False) as (source, target):
        target.node_groups = [n for n in source.node_groups if n == CURB_GROUP]
    return bpy.data.node_groups.get(CURB_GROUP)


KERB_GROUP = "TerreinLab_Kerbs"


def _kerb_group(curb):
    """Geometry nodes: the curb generator on a walkway laid flat, put back.

    The curb generator was made for the modellers' level outlines. On an
    outline that follows the survey it throws spikes: measured over
    Hazeldonk, 1.5% of kerb vertices stood up to 0.65 m off the ground,
    while the same outlines laid flat came out exact. So the walkway is laid
    flat, the curb generator run on it -- every one of its inputs passed
    through, so the modifier shows them as it would show the generator's own
    -- and each point of the result raised by the height of the walkway as
    it came in, straight below it: a kerb stays 15 cm over the ground on a
    slope. The height is read off the walkway itself, laid flat with its
    heights kept, so there is no terrain to read it from; the nearest point
    of it is the point straight below, edge of the area included.
    """
    name = f"{KERB_GROUP}_{curb.name}"
    group = bpy.data.node_groups.get(name)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(name, "GeometryNodeTree")
    face = group.interface
    nodes, links = group.nodes, group.links
    inner = nodes.new("GeometryNodeGroup")
    inner.node_tree = curb
    passed = []
    geometry_in = None
    for item in curb.interface.items_tree:
        if getattr(item, "item_type", "") != "SOCKET" or item.in_out != "INPUT":
            continue
        made = face.new_socket(item.name, in_out="INPUT", socket_type=item.socket_type)
        for attr in ("default_value", "min_value", "max_value", "subtype", "description"):
            if hasattr(item, attr) and hasattr(made, attr):
                try:
                    setattr(made, attr, getattr(item, attr))
                except (AttributeError, TypeError, ValueError):
                    pass
        if item.socket_type == "NodeSocketGeometry" and geometry_in is None:
            geometry_in = (made, item)
        else:
            passed.append((made, item))
    if geometry_in is None:
        made = face.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        geometry_in = (made, None)
        face.move(made, 0)
    face.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    source, sink = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")

    def level(field):
        """(x, y, 0) of a position field, and its z."""
        split = nodes.new("ShaderNodeSeparateXYZ")
        flat = nodes.new("ShaderNodeCombineXYZ")
        links.new(field, split.inputs[0])
        links.new(split.outputs["X"], flat.inputs["X"])
        links.new(split.outputs["Y"], flat.inputs["Y"])
        return flat.outputs[0], split.outputs["Z"]

    walkway = source.outputs[geometry_in[0].identifier]
    # The walkway laid flat, its heights kept: what each point is raised by.
    capture = nodes.new("GeometryNodeCaptureAttribute")
    capture.domain = "POINT"
    capture.capture_items.new("FLOAT", "Height")
    links.new(walkway, capture.inputs[0])
    flat_position, height = level(nodes.new("GeometryNodeInputPosition").outputs[0])
    links.new(height, capture.inputs["Height"])
    lay = nodes.new("GeometryNodeSetPosition")
    links.new(capture.outputs[0], lay.inputs["Geometry"])
    links.new(flat_position, lay.inputs["Position"])

    # The curb generator on it.
    inner_geometry = (
        inner.inputs[geometry_in[1].identifier] if geometry_in[1] is not None
        else next(s for s in inner.inputs if s.type == "GEOMETRY")
    )
    links.new(lay.outputs[0], inner_geometry)
    for made, item in passed:
        links.new(source.outputs[made.identifier], inner.inputs[item.identifier])
    built = next(s for s in inner.outputs if s.type == "GEOMETRY")

    # Each point of the result raised by the walkway's height straight below.
    sample = nodes.new("GeometryNodeSampleNearestSurface")
    sample.data_type = "FLOAT"
    links.new(lay.outputs[0], sample.inputs["Mesh"])
    links.new(capture.outputs["Height"], sample.inputs["Value"])
    flat_point, _ = level(nodes.new("GeometryNodeInputPosition").outputs[0])
    links.new(flat_point, sample.inputs["Sample Position"])
    up = nodes.new("ShaderNodeCombineXYZ")
    links.new(sample.outputs["Value"], up.inputs["Z"])
    move = nodes.new("GeometryNodeSetPosition")
    links.new(built, move.inputs["Geometry"])
    links.new(up.outputs[0], move.inputs["Offset"])
    links.new(move.outputs[0], sink.inputs[0])
    return group


def _weighted_normals(obj, keep_sharp: bool) -> None:
    modifier = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
    modifier.mode = "FACE_AREA"
    modifier.keep_sharp = keep_sharp


# The whole ground of the layered style, terrain and layers together, in
# scene coordinates: what `_layered_summary` measures each layer against now
# that no one object holds all of it.
_GROUND = {}  # type: dict


def _faces_subset(vertices, loops, starts, sizes, faces):
    """The given faces as a mesh of their own: points, loops, starts, sizes,
    and which of the original vertices each point is."""
    face_sizes = sizes[faces]
    if not len(faces):
        empty = np.zeros(0, dtype=np.int64)
        return np.zeros((0, 3)), empty, empty, empty, empty
    face_loops = np.concatenate([loops[starts[f]: starts[f] + sizes[f]] for f in faces])
    used, local = np.unique(face_loops, return_inverse=True)
    local_starts = np.concatenate([[0], np.cumsum(face_sizes)[:-1]]).astype(np.int64)
    return vertices[used].copy(), local.ravel(), local_starts, face_sizes, used


def build_layered(scene: dict, work_dir: Path, aerial_material) -> dict:
    """The ground as one sheet in pieces: the terrain, roads, walkways, grass.

    Every face of the ground is in exactly one object. The terrain object
    holds what no layer covers -- bare ground, the ground under buildings,
    the beds of the water -- and each road, walkway and grass object the
    faces under it, at the same heights, sharing the vertices along every
    edge where two meet. Nothing lies on anything: delete the terrain and
    only the bare ground goes. Walkways carry the curb generator, which
    raises them and builds the kerb. Returns counts for the summary.
    """
    cfg = scene["layered"]
    data = np.load(work_dir / cfg["file"])
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    vertices = data["vertices"].astype(np.float64) - [origin_x, origin_y, z_offset]
    sizes = data["face_sizes"].astype(np.int64)
    loops = data["face_loops"].astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    face_layer = data["face_layer"].astype(np.int64)
    face_material = data["face_material"].astype(np.int64)
    face_object = data["face_object"].astype(np.int64)
    names = [str(n) for n in data["object_names"]]
    layers = [int(v) for v in data["object_layer"]]
    lifts = [float(v) for v in data["object_lift"]]
    material_names = [str(n) for n in data["material_names"]]
    bbox_local = scene["aerial"]["bbox_local"]
    prefix = str(cfg.get("prefix") or "Area")
    _GROUND.clear()
    _GROUND.update(vertices=vertices, loops=loops, starts=starts, sizes=sizes)

    paving = scene.get("_paving") or {}
    materials = {
        name: (
            make_textured_material(
                name, paving[name]["colour_path"], float(paving[name]["roughness"]),
                paving[name]["normal_path"],
            )
            if name in paving
            else make_plain_material(name, tuple(rgb), float(rough))
        )
        for name, rgb, rough in zip(
            material_names, data["material_rgb"], data["material_roughness"]
        )
    }
    curb_rgb = cfg.get("curb_rgb")
    curb_name = str(cfg.get("curb_material") or "Beton")
    if curb_rgb and curb_name in materials and curb_name not in paving:
        # Recoloured in place: a second material of the same name would be
        # "Beton.001", and whatever else looks "Beton" up -- the quays -- would
        # keep the white.
        bsdf = materials[curb_name].node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (*curb_rgb, 1.0)
        materials[curb_name].diffuse_color = (*curb_rgb, 1.0)
    # What a viewport in solid mode shows: the paving's own colour.
    for name, entry in paving.items():
        if name in materials and entry.get("rgb"):
            rgb = [srgb_to_linear(v / 255.0) for v in entry["rgb"]]
            materials[name].diffuse_color = (*rgb, 1.0)
    # Metres of ground each material's texture covers, for its faces' UVs.
    tile_m = np.array([
        float(paving[name]["tile_m"]) if name in paving else 0.0 for name in material_names
    ])

    # ---- the terrain: the ground no layer covers ---------------------------
    bare = np.flatnonzero((face_object < 0) | (face_layer == 0))
    points, local, local_starts, local_sizes, used = _faces_subset(
        vertices, loops, starts, sizes, bare
    )
    with _Layer(f"{prefix}_Terrain", f"{prefix}_Terrain"):
        terrain = build_mesh_object(
            str(data["terrain_name"]),
            points,
            local,
            local_starts,
            local_sizes,
            planar_uv(points[local][:, :2], bbox_local),
            np.zeros(len(local_sizes)),
            [aerial_material],
            shade_smooth=True,
        )
        terrain["maptile_role"] = "terrain"
        terrain["maptile_ground"] = True
        mesh = terrain.data
        measured = mesh.attributes.new("measured_z", "FLOAT", "POINT")
        measured.data.foreach_set("value", points[:, 2].astype(np.float32))
        marked = _mark_layer_outlines(terrain, data, used)
        _weighted_normals(terrain, keep_sharp=False)
        _triangulate_on_export(terrain, quads="FIXED")

        curb_group = load_curb_generator() if cfg.get("kerbs", True) else None
        made = _layer_objects(
            scene, cfg, vertices, loops, starts, sizes, face_material, face_object,
            names, layers, lifts, material_names, materials, curb_group,
            only=lambda layer: layer != LAYER_GRASS, tile_m=tile_m,
        )
    with _Layer("Terrain Cutout", "Terrain_Cutout"):
        made += _layer_objects(
            scene, cfg, vertices, loops, starts, sizes, face_material, face_object,
            names, layers, lifts, material_names, materials, curb_group,
            only=lambda layer: layer == LAYER_GRASS, tile_m=tile_m,
        )
    kerbed = sum(1 for _, layer, kerbs in made if kerbs)
    log(
        f"layered ground: {len(sizes)} faces in all, {int((sizes == 4).sum())} quads; "
        f"terrain {len(points)} vertices, {len(local_sizes)} faces, {marked} outline "
        f"edges marked; {len(made)} layer objects, {kerbed} with the curb generator"
    )
    return {
        "terrain": terrain.name,
        "objects": [name for name, _, _ in made],
        "kerbed_objects": kerbed,
        "curb_generator": curb_group is not None,
    }


def split_pinches(points, loops, starts, sizes):
    """Each outline vertex where two outlines touch, made one per side.

    Where two footpaths meet at a single corner -- or one footpath meets
    itself -- four outline edges share a vertex. The curb generator follows
    an outline expecting two at every vertex; at four it pairs the wrong
    ones and its kerb flies off, 800 m sideways over Utrecht and a metre up
    elsewhere. Every fan of faces round such a vertex but the first gets its
    own copy of it, in the same place, so each outline is a simple loop.
    Returns the points and the loops.
    """
    loops = np.asarray(loops, dtype=np.int64).copy()
    starts = np.asarray(starts, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    following = np.arange(len(loops)) + 1
    following[starts + sizes - 1] = starts
    pairs = np.sort(np.column_stack([loops, loops[following]]), axis=1)
    _, inverse, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    outline = counts[inverse] == 1
    per_vertex = np.bincount(pairs[outline].ravel(), minlength=len(points))
    pinched = np.flatnonzero(per_vertex > 2)
    if not len(pinched):
        return points, loops
    extra = []
    for vertex in pinched.tolist():
        at = np.flatnonzero(loops == vertex)
        faces = face_of[at].tolist()
        parent = {f: f for f in faces}

        def root(f):
            while parent[f] != f:
                parent[f] = parent[parent[f]]
                f = parent[f]
            return f

        # Faces round the vertex are one fan where they share an inner edge
        # through it.
        by_edge: dict[int, list[int]] = {}
        for loop in np.flatnonzero((pairs == vertex).any(axis=1) & ~outline).tolist():
            by_edge.setdefault(int(inverse[loop]), []).append(int(face_of[loop]))
        for owners in by_edge.values():
            for other in owners[1:]:
                parent[root(other)] = root(owners[0])
        fans: dict[int, list[int]] = {}
        for loop, face in zip(at.tolist(), faces):
            fans.setdefault(root(face), []).append(loop)
        for members in list(fans.values())[1:]:
            loops[members] = len(points) + len(extra)
            extra.append(points[vertex])
    if extra:
        points = np.vstack([points, np.array(extra)])
    return points, loops


def build_werf(scene: dict, work_dir: Path, out_dir: Path, entry: dict, *, name: str):
    """The walls between the canal streets and their wharves (`src/werf.py`).

    Brick, a cellar door and a window to every six metres, from just under the
    wharf to the street's edge. One object, one material: the texture tiles
    along every wall, its UVs written by the pipeline in tiles.
    """
    data = np.load(work_dir / entry["file"])
    tris = np.asarray(data["tris"], dtype=np.float64)
    if not len(tris):
        return None
    uvs = np.asarray(data["uvs"], dtype=np.float64).reshape(-1, 2)
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    points = tris.reshape(-1, 3) - [origin_x, origin_y, z_offset]
    texture, normal = entry.get("texture"), entry.get("normal")
    material = None
    if texture and (work_dir / texture).is_file():
        for file in (texture, normal):
            if file and (work_dir / file).is_file() and (work_dir / file).resolve() != (out_dir / file).resolve():
                shutil.copyfile(work_dir / file, out_dir / file)
        material = make_textured_material(
            "M_werfmuur", out_dir / texture, 0.85,
            out_dir / normal if normal and (out_dir / normal).is_file() else None,
        )
    else:
        material = make_plain_material("M_werfmuur", (0.2, 0.09, 0.06), 0.85)
    n = len(tris)
    obj = build_mesh_object(
        name,
        points,
        np.arange(n * 3),
        np.arange(0, n * 3, 3),
        np.full(n, 3),
        uvs,
        np.zeros(n),
        [material],
        shade_smooth=False,
    )
    obj["maptile_role"] = "werf_wall"
    log(f"werven: {name}, {n} triangles")
    return obj


def _face_uv(triangles: np.ndarray, tile: float) -> np.ndarray:
    """UVs per corner, projected along each triangle's own facing: from above
    for what faces up or down, from the side for a wall, in tiles of `tile`
    metres. A deck read from above was right; a bridge's side read from above
    was its texture stretched into lines."""
    tri = np.asarray(triangles, dtype=np.float64)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    flat = np.abs(normal[:, 2]) >= 0.7
    # Along the wall: the horizontal direction in its plane.
    along = np.column_stack([-normal[:, 1], normal[:, 0]])
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-12)
    u_wall = (tri[:, :, 0] * along[:, None, 0] + tri[:, :, 1] * along[:, None, 1])
    uv = np.where(
        flat[:, None, None],
        tri[:, :, :2],
        np.dstack([u_wall, tri[:, :, 2]]),
    )
    return (uv / float(tile)).reshape(-1, 2)


def _paving_uv(points_xy: np.ndarray, loop_material: np.ndarray, tile_m: np.ndarray, bbox_local):
    """UVs for the ground's loops: metres over each material's texture size.

    A face whose material wears a photographed paving gets the ground's own
    x and y divided by the metres that photograph covers, so a brick is a
    brick's size wherever it is and whatever reads the FBX. Faces in a flat
    colour keep the aerial's UVs, as before.
    """
    uv = planar_uv(points_xy, bbox_local)
    if tile_m is None or not len(loop_material):
        return uv
    size = np.where(loop_material >= 0, tile_m[np.clip(loop_material, 0, len(tile_m) - 1)], 0.0)
    textured = size > 0
    if textured.any():
        uv[textured] = points_xy[textured] / size[textured, None]
    return uv


def _layer_objects(
    scene, cfg, vertices, loops, starts, sizes, face_material, face_object,
    names, layers, lifts, material_names, materials, curb_group, only, tile_m=None,
) -> list:
    """One object per name: its faces of the ground, where they are."""
    made = []
    bbox_local = scene["aerial"]["bbox_local"]
    curb_settings = dict(cfg.get("curb") or {})
    curb_material = materials.get(str(cfg.get("curb_material") or "Beton"))
    if curb_material is None:
        curb_material = make_plain_material(str(cfg.get("curb_material")), (0.8, 0.8, 0.8), 0.5)
    walkway_name = str(cfg.get("walkway_material") or "")
    walkway_material = materials.get(walkway_name) if walkway_name else None
    for index, name in enumerate(names):
        layer = layers[index]
        if not name or not only(layer):
            continue
        faces = np.flatnonzero(face_object == index)
        if not len(faces):
            continue
        face_sizes = sizes[faces]
        face_loops = np.concatenate([loops[starts[f]: starts[f] + sizes[f]] for f in faces])
        used, local = np.unique(face_loops, return_inverse=True)
        local = local.ravel()
        points = vertices[used].copy()
        points[:, 2] += lifts[index]
        local_starts = np.concatenate([[0], np.cumsum(face_sizes)[:-1]]).astype(np.int64)
        if layer == LAYER_WALKWAY and curb_group is not None:
            points, local = split_pinches(points, local, local_starts, face_sizes)
        slots = sorted({int(m) for m in face_material[faces] if m >= 0})
        slot_of = {m: i for i, m in enumerate(slots)}
        obj = build_mesh_object(
            name,
            points,
            local,
            local_starts,
            face_sizes,
            _paving_uv(
                points[local][:, :2], np.repeat(face_material[faces], face_sizes), tile_m, bbox_local,
            ),
            np.array([slot_of.get(int(m), 0) for m in face_material[faces]]),
            [materials[material_names[m]] for m in slots] or [curb_material],
            shade_smooth=False,
        )
        obj["maptile_role"] = LAYER_ROLES.get(layer, "ground")
        obj["maptile_ground"] = True
        measured = obj.data.attributes.new("measured_z", "FLOAT", "POINT")
        measured.data.foreach_set(
            "value", (points[:, 2] - lifts[index]).astype(np.float32)
        )
        kerbs = layer == LAYER_WALKWAY and curb_group is not None
        if kerbs:
            # Flat in, kerbs on, back onto the ground: see _kerb_group.
            modifier = obj.modifiers.new("CurbGenerator", "NODES")
            modifier.node_group = _kerb_group(curb_group)
            for key, value in curb_settings.items():
                if not set_modifier_input(modifier, key, value):
                    log(f"WARNING: the curb generator has no input called {key!r}")
            set_modifier_input(modifier, "Curb Material", curb_material)
            if walkway_material is not None:
                set_modifier_input(modifier, "Walkway Material", walkway_material)
            _weighted_normals(obj, keep_sharp=True)
        # Cut as the terrain beside it is cut.
        _triangulate_on_export(obj, quads="FIXED")
        made.append((name, layer, kerbs))
    return made


def _mark_layer_outlines(obj, data, used=None) -> int:
    """Seams where the layer changes, and a vertex group per layer outline.

    `used` is which of the ground's vertices each of the object's is, for an
    object holding only some of the ground.
    """
    if "edges" not in data.files or not len(data["edges"]):
        return 0
    mesh = obj.data
    wanted = data["edges"].astype(np.int64)
    bits = data["edge_on"].astype(np.int64)
    vertex_bits = data["vertex_on"].astype(np.int64)
    if used is not None:
        index = np.full(len(vertex_bits), -1, dtype=np.int64)
        index[used] = np.arange(len(used))
        wanted = index[wanted]
        keep = (wanted >= 0).all(axis=1)
        wanted, bits = wanted[keep], bits[keep]
        vertex_bits = vertex_bits[used]
    if not len(wanted):
        return 0
    wanted = np.sort(wanted, axis=1)
    count = len(mesh.edges)
    have = np.zeros(count * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", have)
    have = np.sort(have.reshape(-1, 2).astype(np.int64), axis=1)
    n = int(len(mesh.vertices)) + 1
    have_key = have[:, 0] * n + have[:, 1]
    order = np.argsort(have_key)
    wanted_key = wanted[:, 0] * n + wanted[:, 1]
    at = np.clip(np.searchsorted(have_key[order], wanted_key), 0, count - 1)
    found = have_key[order][at] == wanted_key
    edge_bits = np.zeros(count, dtype=np.int32)
    edge_bits[order[at[found]]] = bits[found]
    attribute = mesh.attributes.new("outline", "INT", "EDGE")
    attribute.data.foreach_set("value", edge_bits)
    try:
        mesh.edges.foreach_set("use_seam", edge_bits > 0)
    except Exception:  # noqa: BLE001 - a newer Blender keeps seams elsewhere
        pass
    for layer, label in (
        (LAYER_ROAD, "outline_road"), (LAYER_MOTORWAY, "outline_motorway"),
        (LAYER_WALKWAY, "outline_walkway"), (LAYER_GRASS, "outline_grass"),
    ):
        members = np.flatnonzero(vertex_bits & (1 << layer))
        if len(members):
            group = obj.vertex_groups.new(name=label)
            group.add(members.tolist(), 1.0, "REPLACE")
    return int((edge_bits > 0).sum())


# ---------------------------------------------------------------------------
# Buildings
# ---------------------------------------------------------------------------


def wall_uvs(
    u: np.ndarray,
    triangles: np.ndarray,
    building_index: np.ndarray,
    base_z: np.ndarray,
    floor_height: np.ndarray,
) -> np.ndarray:
    """Pair a fitted U with a V that counts storeys from the wall's base.

    V uses an effective storey height of ``height / storeys`` so the top storey
    finishes flush with the eaves instead of being cut mid-window, and measures
    from ``base_z`` rather than from the ground, so a wall sitting on top of a
    split-off ground storey still starts its first row of windows on a line.
    """
    corners = triangles.reshape(-1, 3)
    base_per_corner = np.repeat(base_z[building_index], 3)
    floor_per_corner = np.repeat(floor_height[building_index], 3)
    v = (corners[:, 2] - base_per_corner) / floor_per_corner
    return np.column_stack([u, v])


def concrete_uvs(triangles: np.ndarray, tile_m: float = 6.0) -> np.ndarray:
    """Metre UVs for a tiling concrete, one pair per corner.

    A ceiling is mapped from above; a wall along itself and up, so the
    shuttering lines of the texture run level along it rather than smeared
    down it, as a top-down map would leave them.
    """
    triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    if not len(triangles):
        return np.zeros((0, 2))
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normal, axis=1)
    length[length == 0] = 1.0
    level = np.abs(normal[:, 2]) / length > 0.7
    # Along a wall: its horizontal direction, from its normal.
    along = np.column_stack([-normal[:, 1], normal[:, 0]])
    norm = np.linalg.norm(along, axis=1)
    norm[norm == 0] = 1.0
    along /= norm[:, None]
    u = np.where(
        level[:, None],
        triangles[:, :, 0],
        triangles[:, :, 0] * along[:, None, 0] + triangles[:, :, 1] * along[:, None, 1],
    )
    v = np.where(level[:, None], triangles[:, :, 1], triangles[:, :, 2])
    return np.column_stack([u.ravel(), v.ravel()]) / float(tile_m)


def roof_atlas_uvs(scene: dict, work_dir: Path, n_roofs: int, n_pages: int):
    """The roof atlas UVs and pages from roofs.npz, or None to use the aerial.

    Per roof triangle in buildings.npz order: three UVs, and the page, -1 for
    a roof left on the aerial. Anything that does not line up with the
    buildings -- a stale file, a page this scene has no material for -- puts
    every roof back on the aerial rather than on the wrong photo.
    """
    name = (scene.get("roofs") or {}).get("file")
    if not name or not n_pages or not (work_dir / name).is_file():
        return None
    data = np.load(work_dir / name)
    uv = np.asarray(data["roof_uv"], dtype=np.float64).reshape(-1, 2)
    page = np.asarray(data["roof_page"], dtype=np.int64)
    if len(page) != n_roofs or len(uv) != 3 * n_roofs or page.max(initial=-1) >= n_pages:
        log(
            f"WARNING: {name} does not match buildings.npz ({len(page)} roof "
            f"triangles against {n_roofs}); the roofs stay on the aerial"
        )
        return None
    return uv, page


def build_buildings(
    scene: dict,
    work_dir: Path,
    facade_materials: list,
    aerial_material,
    ground_materials: list | None = None,
    photo_materials: list | None = None,
    passage_material=None,
    roof_materials: list | None = None,
    report: dict | None = None,
):
    """One object per building, with facade and roof material slots.

    A roof is on its page of the roof atlas when there is one, each triangle
    mapped into its building's rectangle; otherwise on the aerial, as the
    ground is. `report`, when given, is filled with how many went where.

    Walls that wear their own street photos take an atlas page's material
    and the texture coordinates the photo stage worked out for them,
    instead of the facade's.

    A building with a road or a canal under it also carries the tunnel's
    lining (`src/passages.py`) in `passage_material`, the concrete the
    bridges and tunnels are drawn in.
    """
    data = np.load(work_dir / scene["buildings"]["file"])
    wall_tris = data["wall_tris"]
    roof_tris = data["roof_tris"]
    wall_owner = data["wall_building"]
    roof_owner = data["roof_building"]
    has_ground = "ground_wall_tris" in data.files and bool(ground_materials)
    ground_tris = data["ground_wall_tris"] if has_ground else np.zeros((0, 3, 3))
    ground_owner = (
        data["ground_wall_building"] if has_ground else np.zeros((0,), dtype=np.int32)
    )
    has_passages = (
        "passage_tris" in data.files and len(data["passage_tris"]) > 0
    )
    passage_tris = data["passage_tris"] if has_passages else np.zeros((0, 3, 3))
    passage_owner = (
        data["passage_building"] if has_passages else np.zeros((0,), dtype=np.int32)
    )
    if has_passages and passage_material is None:
        # Only without the concrete texture: the colour of its base.
        passage_material = make_plain_material("M_structure", (0.30, 0.30, 0.29), 0.8)
    ground_style = (
        data["ground_style"]
        if "ground_style" in data.files
        else np.zeros(len(data["ground_z_nap"]), dtype=np.int32)
    )
    ground_z_nap = data["ground_z_nap"]
    # Storeys divide the wall, not the roof ridge, so the top row of windows
    # finishes at the eaves instead of being cut in half by them.
    wall_height_m = (
        data["wall_height_m"] if "wall_height_m" in data.files else data["height_m"]
    )
    floors = data["floors"].astype(np.float64)
    style_index = data["style_index"] if "style_index" in data.files else None

    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    facade_cfg = scene["facade"]

    def to_local(tris: np.ndarray) -> np.ndarray:
        if len(tris) == 0:
            return np.zeros((0, 3, 3))
        out = tris.copy()
        out[:, :, 0] -= origin_x
        out[:, :, 1] -= origin_y
        out[:, :, 2] -= z_offset
        return out

    walls = to_local(wall_tris)
    roofs = to_local(roof_tris)
    grounds = to_local(ground_tris)
    passages = to_local(passage_tris)
    n_walls, n_roofs, n_grounds = len(walls), len(roofs), len(grounds)
    n_passages = len(passages)
    if n_walls + n_roofs + n_grounds == 0:
        raise SystemExit("buildings.npz holds no triangles")

    ground_z_local = ground_z_nap - z_offset
    nominal_floor = float(facade_cfg["floor_height_m"])
    ground_floor_m = float(facade_cfg.get("ground_floor_height_m", 3.6))

    archetype = (
        data["archetype"]
        if "archetype" in data.files
        else np.zeros(len(ground_z_nap), dtype=np.int32)
    )
    # Matches src/buildings.py.
    ARCH_INDUSTRIAL, ARCH_MONUMENTAL = 4, 5
    # The Python side says per building how high one tile is (0: a storey)
    # and where it cut the ground storey off. An older buildings.npz has
    # neither, and only the two archetypes that were special then.
    bay_from_scene = data["bay_height_m"] if "bay_height_m" in data.files else None
    if bay_from_scene is not None:
        special = bay_from_scene > 0
    else:
        special = (archetype == ARCH_MONUMENTAL) | (archetype == ARCH_INDUSTRIAL)

    # Which buildings actually had a ground storey taken off them. A church and
    # a warehouse keep their wall whole, so their base is still the ground.
    if "ground_cut_m" in data.files and has_ground:
        cut_m = np.asarray(data["ground_cut_m"], dtype=np.float64)
        was_split = cut_m > 0
    else:
        was_split = (
            has_ground & ~special & (wall_height_m > ground_floor_m * 1.2)
            if has_ground
            else np.zeros(len(ground_z_nap), dtype=bool)
        )
        cut_m = np.where(was_split, ground_floor_m, 0.0)
    wall_base_z = ground_z_local + cut_m
    # What is left for the storeys above the shopfront.
    upper_height = np.maximum(wall_height_m - cut_m, 0.1)

    # An effective storey height makes the top storey finish flush with the top
    # of the wall rather than being clipped mid-window, and measuring from the
    # first-floor line means the bottom row starts on one too.
    storeys = np.where(was_split, floors - 1.0, floors)
    storeys = np.maximum(storeys, 1.0)
    # A storey of one metre or four means the storey count is wrong, not the
    # height; fall back to dividing by the nominal storey and refit, so the top
    # of the wall still lands on a line.
    implausible = (upper_height / storeys < 1.8) | (upper_height / storeys > 6.0)
    storeys = np.where(
        implausible, np.maximum(1.0, np.round(upper_height / nominal_floor)), storeys
    )
    effective_floor = np.clip(upper_height / storeys, 1.5, 8.0)

    # A church or hall has no storeys to stack, so its wall is divided into a
    # few tall bays instead. Dividing its height by three is what turned the
    # Dom into thirty-six rows of domestic windows.
    if special.any():
        bay_height = bay_from_scene if bay_from_scene is not None else np.where(
            archetype == ARCH_INDUSTRIAL,
            float(facade_cfg.get("industrial_bay_m", 6.0)),
            float(facade_cfg.get("monumental_bay_m", 9.0)),
        )
        bay_height = np.where(bay_height > 0, bay_height, 1.0)
        # One tile per bay, with the bay count rounded so the top of the wall
        # lands on a tile edge.
        bays = np.maximum(1.0, np.round(wall_height_m / bay_height))
        effective_floor = np.where(special, wall_height_m / bays, effective_floor)

    roof_materials = list(roof_materials or [])
    atlas = roof_atlas_uvs(scene, work_dir, n_roofs, len(roof_materials))
    materials = list(facade_materials) + [aerial_material]
    aerial_slot = len(facade_materials)
    roof_slot_base = len(materials)
    if atlas is not None:
        materials.extend(roof_materials)
    ground_slot_base = len(materials)
    if has_ground:
        materials.extend(ground_materials)
    photo_slot_base = len(materials)
    photo_materials = list(photo_materials or [])
    materials.extend(photo_materials)
    passage_slot = len(materials)
    if n_passages:
        materials.append(passage_material)

    parts = [chunk for chunk in (walls, roofs, grounds, passages) if len(chunk)]
    triangles = np.concatenate(parts, axis=0)

    uv_chunks = []
    if n_walls:
        uv_chunks.append(
            wall_uvs(
                data["wall_u"],
                walls,
                wall_owner,
                wall_base_z,
                effective_floor,
            )
        )
    if n_roofs:
        roof_uv = planar_uv(roofs.reshape(-1, 3)[:, :2], scene["aerial"]["bbox_local"])
        if atlas is not None:
            on_atlas = np.repeat(atlas[1] >= 0, 3)
            roof_uv[on_atlas] = atlas[0][on_atlas]
        uv_chunks.append(roof_uv)
    if n_grounds:
        # The ground storey gets exactly one tile vertically, so the shopfront
        # spans it instead of repeating inside it.
        storey = np.full(len(ground_z_local), ground_floor_m)
        uv_chunks.append(
            wall_uvs(
                data["ground_wall_u"],
                grounds,
                ground_owner,
                ground_z_local,
                storey,
            )
        )
    if n_passages:
        uv_chunks.append(concrete_uvs(passages))
    uvs = np.concatenate(uv_chunks, axis=0)

    material_indices = np.empty(n_walls + n_roofs + n_grounds + n_passages, dtype=np.int32)
    if n_walls:
        if "wall_style" in data.files and len(facade_materials) > 1:
            # Per wall, where the street photos read walls of one building
            # as different materials; the rest wear their building's style.
            material_indices[:n_walls] = np.clip(
                data["wall_style"], 0, len(facade_materials) - 1
            )
        elif style_index is not None and len(facade_materials) > 1:
            material_indices[:n_walls] = np.clip(
                style_index[wall_owner], 0, len(facade_materials) - 1
            )
        else:
            material_indices[:n_walls] = 0
    material_indices[n_walls : n_walls + n_roofs] = aerial_slot
    if atlas is not None:
        material_indices[n_walls : n_walls + n_roofs] = np.where(
            atlas[1] >= 0, roof_slot_base + atlas[1], aerial_slot
        )
    if report is not None:
        on_atlas = int((atlas[1] >= 0).sum()) if atlas is not None else 0
        report.update({
            "atlas_triangles": on_atlas,
            "aerial_triangles": int(n_roofs - on_atlas),
            "materials": [
                getattr(m, "name", str(m)) for m in roof_materials
            ] if atlas is not None else [],
        })
    if n_grounds:
        material_indices[n_walls + n_roofs : n_walls + n_roofs + n_grounds] = (
            ground_slot_base
            + np.clip(ground_style[ground_owner], 0, max(0, len(ground_materials) - 1))
        )
    if n_passages:
        material_indices[n_walls + n_roofs + n_grounds :] = passage_slot

    # Walls wearing their photos: the atlas page's material and its UVs.
    if photo_materials and "wall_photo_page" in data.files:
        corner_uv = uvs.reshape(-1, 3, 2)
        for page_key, uv_key, offset, count in (
            ("wall_photo_page", "wall_photo_uv", 0, n_walls),
            ("ground_wall_photo_page", "ground_wall_photo_uv", n_walls + n_roofs, n_grounds),
        ):
            if not count or page_key not in data.files:
                continue
            page = data[page_key][:count]
            on = page >= 0
            if not on.any():
                continue
            idx = np.flatnonzero(on) + offset
            material_indices[idx] = photo_slot_base + np.clip(page[on], 0, len(photo_materials) - 1)
            corner_uv[idx] = data[uv_key][:count][on]
        uvs = corner_uv.reshape(-1, 2)

    owner = np.concatenate(
        [chunk for chunk, count in ((wall_owner, n_walls), (roof_owner, n_roofs),
                                    (ground_owner, n_grounds),
                                    (passage_owner, n_passages)) if count]
    ).astype(np.int64)
    ids = (
        [str(i) for i in data["building_ids"]]
        if "building_ids" in data.files
        else [f"{i:05d}" for i in range(len(ground_z_nap))]
    )
    years = data["build_year"] if "build_year" in data.files else None
    heights = data["height_m"] if "height_m" in data.files else None
    landmarks = data["landmark"] if "landmark" in data.files else None
    names = data["name"] if "name" in data.files else None
    occupants = data["occupants"] if "occupants" in data.files else None
    addresses = data["address"] if "address" in data.files else None
    address_counts = data["address_count"] if "address_count" in data.files else None
    monuments = data["monument"] if "monument" in data.files else None
    kind_labels = data["kind_label"] if "kind_label" in data.files else None

    # One object per building, so a building is something you click on, move,
    # delete or swap, and its own GameObject in Unity. The triangles of each
    # are pulled out in one sort rather than one search per building.
    order = np.argsort(owner, kind="stable")
    bounds = np.searchsorted(owner[order], np.arange(len(ground_z_nap) + 1))
    corner_uvs = uvs.reshape(-1, 3, 2)
    objects = []
    for index in range(len(ground_z_nap)):
        mine = order[bounds[index] : bounds[index + 1]]
        if not len(mine):
            continue
        tris = triangles[mine]
        points, loops = _weld_corners(tris.reshape(-1, 3))
        slots = sorted(set(int(m) for m in material_indices[mine]))
        slot_of = {m: i for i, m in enumerate(slots)}
        # The origin on the ground under the middle of the footprint, so the
        # building stands on its origin: snapping it to the terrain, or
        # swapping it for a modelled one, then just works.
        origin = np.array([
            0.5 * (points[:, 0].min() + points[:, 0].max()),
            0.5 * (points[:, 1].min() + points[:, 1].max()),
            float(ground_z_local[index]),
        ])
        identifier = ids[index]
        obj = build_mesh_object(
            "Pand_" + identifier.rsplit(".", 1)[-1],
            points - origin,
            loops,
            np.arange(0, len(mine) * 3, 3),
            np.full(len(mine), 3),
            corner_uvs[mine].reshape(-1, 2),
            np.array([slot_of[int(m)] for m in material_indices[mine]]),
            [materials[m] for m in slots],
            shade_smooth=False,
        )
        obj.location = tuple(origin)
        # Carried into the FBX as user properties, where a Unity asset
        # postprocessor can read them.
        obj["bag_id"] = identifier
        # What it is called, where it is and what is in it, for whoever
        # clicks on it: OpenStreetMap or TOP10NL, the BAG's units, and the
        # shops and offices OpenStreetMap places inside.
        if names is not None and str(names[index]):
            obj["building_name"] = str(names[index])
        if addresses is not None and str(addresses[index]):
            obj["address"] = str(addresses[index])
            obj["address_count"] = int(address_counts[index])
        if occupants is not None and str(occupants[index]):
            obj["occupants"] = str(occupants[index])
        if years is not None:
            obj["build_year"] = int(years[index])
        if heights is not None:
            obj["height_m"] = round(float(heights[index]), 2)
        # What TOP10NL types it as ("kerk", "toren"), and its rijksmonument
        # number: a postprocessor can swap a church for a modelled one by this.
        if landmarks is not None and str(landmarks[index]):
            obj["landmark"] = str(landmarks[index])
        if monuments is not None and int(monuments[index]):
            obj["rijksmonument"] = int(monuments[index])
        # What kind of building it is (kerk, school, schuur), from the
        # registers, OpenStreetMap or the BAG's empty units.
        if kind_labels is not None and str(kind_labels[index]):
            obj["kind"] = str(kind_labels[index])
        objects.append(obj)

    log(
        f"buildings: {len(objects)} objects, {n_walls} wall triangles, "
        f"{n_roofs} roof triangles, {n_grounds} ground-storey triangles"
        + (
            f", {n_passages} passage triangles under "
            f"{len(np.unique(passage_owner))} buildings"
            if n_passages else ""
        )
        + (
            f"; {int((atlas[1] >= 0).sum())} roof triangles on "
            f"{len(roof_materials)} roof atlas page(s)"
            if atlas is not None
            else ""
        )
    )
    return objects


# ---------------------------------------------------------------------------
# Trees
# ---------------------------------------------------------------------------


def _octahedron_canopy(subdivisions: int = 1):
    """A low-poly ball: an octahedron, subdivided and pushed onto a sphere.

    One subdivision is 32 triangles, which reads as a canopy at street distance
    without putting a real sphere on every tree in the area.
    """
    verts = [
        (0, 0, 1), (1, 0, 0), (0, 1, 0),
        (-1, 0, 0), (0, -1, 0), (0, 0, -1),
    ]
    faces = [
        (0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1),
        (5, 2, 1), (5, 3, 2), (5, 4, 3), (5, 1, 4),
    ]
    verts = [np.asarray(v, dtype=np.float64) for v in verts]

    for _ in range(subdivisions):
        midpoints: dict[tuple[int, int], int] = {}
        new_faces = []

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in midpoints:
                point = (verts[a] + verts[b]) * 0.5
                verts.append(point / np.linalg.norm(point))
                midpoints[key] = len(verts) - 1
            return midpoints[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        faces = new_faces

    return np.asarray(verts), np.asarray(faces, dtype=np.int64)


def _tree_dice(x, y):
    """Four stable pseudo-random numbers in [0, 1) from a tree's position.

    From the position rather than from a running generator, so a tree looks the
    same whatever else is in the model: turning detection off, or rebuilding
    one group and not the other, must not reshape the trees that were already
    there. A sequential generator cannot promise that, because the order it is
    drawn in changes with the membership.
    """
    seed = np.float64(x) * 73856093.0 + np.float64(y) * 19349663.0
    out = []
    for salt in (0.0, 1.7, 3.1, 5.9):
        value = np.sin(seed * 0.0001 + salt) * 43758.5453
        out.append(float(value - np.floor(value)))
    return out


def _lobed_crown(shape, faces, lobes, crown_r, crown_h, squash, spin):
    """A crown built from overlapping lobes, as (vertices, faces).

    One deformed ellipsoid is still an ellipsoid: push it about as much as you
    like and the outline stays convex, which is what makes a lollipop a
    lollipop. A real broadleaf crown is a cluster of masses with sky showing
    between them, and the only way to an outline like that is more than one
    lump.

    Lobes are placed around the axis and at different heights, overlapping
    enough that the joins read as foliage rather than as separate balls, and
    each is deformed on its own so no two match.
    """
    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    offset = 0

    for lobe in range(lobes):
        turn = spin + lobe * 2.399963  # the golden angle, so nothing lines up
        # A single lobe sits on the axis; several spread around it, and the
        # spread stays well inside the crown radius or the tree reads as a
        # bunch of balloons rather than one canopy.
        half_h = crown_h * 0.5
        out = 0.0 if lobes == 1 else crown_r * 0.34
        rise = 0.0 if lobes == 1 else (lobe / (lobes - 1) - 0.5) * half_h * 0.50
        centre = np.array([out * np.cos(turn), out * np.sin(turn), rise])

        # Each lobe is a lump rather than a copy of the whole crown. Scaling a
        # lobe by the full crown height is what turns three of them into three
        # separate elongated diamonds floating above a stick: at 0.62 they are
        # wider than the gaps between their centres, so the union closes up.
        size = 1.0 if lobes == 1 else 0.62
        radii = np.array([crown_r * size, crown_r * squash * size,
                          half_h * size])

        wobble = (
            1.0
            + 0.28 * np.sin(shape[:, 0] * 2.1 + turn)
            * np.cos(shape[:, 1] * 1.8 - turn * 0.7)
            + 0.16 * np.sin(shape[:, 2] * 3.3 + shape[:, 0] * 1.4 + turn * 1.9)
        )
        all_verts.append(shape * wobble[:, None] * radii + centre)
        all_faces.append(faces + offset)
        offset += len(shape)

    crown = np.vstack(all_verts)

    # Fit the union to the crown it was asked for. Lobes overlap, so their
    # union is smaller than any one of them implies -- three at 0.62 with a
    # spread of 0.25 fill about 0.87 of the height, which made every tree a
    # sixth shorter than the canopy model measured it to be. Scaling the
    # finished cluster is robust to whatever the lobe numbers are, which
    # picking them to add up to one is not.
    low, high = crown.min(axis=0), crown.max(axis=0)
    span = high - low
    want = np.array([crown_r * 2.0, crown_r * squash * 2.0, crown_h])
    # About the middle of the box, not about the mean of the vertices: a lobed
    # crown is not symmetric, so its mean sits off-centre and scaling about it
    # leaves one side longer than asked for. That is how a 28 m tree came out
    # 28.7 m tall.
    crown = (crown - (low + high) * 0.5) * (want / np.maximum(span, 1e-6))

    return crown, np.vstack(all_faces)


# Tree shapes are built once at unit size and shared: every tree is an
# instance of one, scaled to its own crown and height and turned to its own
# angle. Two crown types by size, four trunk proportions, four shapes each.
TREE_TRUNK_FRACTIONS = (0.25, 0.35, 0.45, 0.55)
TREE_SHAPES_PER_KIND = 4


def _tree_instance(x: float, y: float, height: float, trunk_h: float) -> dict:
    """Which shape a tree is drawn with, and how it is turned and squashed.

    From the tree's position, so a tree looks the same whatever else is in the
    model. The drawn tree and its collision proxy both read this, which is
    what keeps the proxy round the tree rather than near it.
    """
    spin_d, squash_d, _spare, shape_d = _tree_dice(x, y)
    fraction = trunk_h / max(height, 1e-3)
    trunk = int(np.argmin([abs(fraction - f) for f in TREE_TRUNK_FRACTIONS]))
    return {
        "lobes": 2 if height >= 14.0 else 1,
        "trunk": trunk,
        "shape": int(shape_d * TREE_SHAPES_PER_KIND) % TREE_SHAPES_PER_KIND,
        "spin": spin_d * 2 * np.pi,
        "squash": 0.78 + 0.34 * squash_d,
    }


def _shape_lean(shape: int) -> float:
    """The lean of one unit tree shape, in units of its crown radius."""
    return (_tree_dice(31.0 * shape + 7.0, 17.0 * shape + 3.0)[3] - 0.5) * 0.06


def _unit_tree(lobes: int, trunk_fraction: float, shape: int):
    """One tree at unit size, as (vertices, faces, uvs) with its foot at 0.

    One unit tall and one unit of crown radius, so an instance scaled to
    (crown radius, crown radius x squash, height) is that tree. The same
    construction as the per-tree mesh this replaced -- tapered, flared trunk
    with a slight lean, lobed crown -- with the shape drawn from `shape`
    instead of from the tree's position.
    """
    spin = _tree_dice(31.0 * shape + 7.0, 17.0 * shape + 3.0)[0] * 2 * np.pi
    trunk_h = trunk_fraction
    crown_h = max(0.05, 1.0 - trunk_h)
    trunk_sides = 5
    angles = np.linspace(0, 2 * np.pi, trunk_sides, endpoint=False)
    cos_a, sin_a = np.cos(angles + spin), np.sin(angles + spin)
    trunk_r = 0.12
    lean = _shape_lean(shape)
    tops = np.column_stack([
        lean + trunk_r * 0.55 * cos_a, lean * 0.4 + trunk_r * 0.55 * sin_a,
        np.full(trunk_sides, trunk_h + 0.15 * crown_h),
    ])
    mids = np.column_stack([
        trunk_r * cos_a, trunk_r * sin_a, np.full(trunk_sides, trunk_h * 0.35),
    ])
    feet = np.column_stack([
        trunk_r * 1.5 * cos_a, trunk_r * 1.5 * sin_a, np.full(trunk_sides, -0.01),
    ])
    vertices = [np.vstack([feet, mids, tops])]
    faces = []
    for side in range(trunk_sides):
        nxt = (side + 1) % trunk_sides
        for lower_ring, upper_ring in ((0, 1), (1, 2)):
            a = lower_ring * trunk_sides
            b = upper_ring * trunk_sides
            faces.append([a + side, a + nxt, b + nxt])
            faces.append([a + side, b + nxt, b + side])
    uvs = [np.tile([0.25, 0.5], (len(faces) * 3, 1))]
    shape_verts, shape_faces = _octahedron_canopy(1)
    crown, crown_faces = _lobed_crown(shape_verts, shape_faces, lobes, 1.0, crown_h, 1.0, spin)
    crown = crown + np.array([lean, 0.0, trunk_h + crown_h * 0.5])
    offset = trunk_sides * 3
    vertices.append(crown)
    faces = np.vstack([np.asarray(faces), crown_faces + offset])
    uvs.append(np.tile([0.75, 0.5], (len(crown_faces) * 3, 1)))
    return np.vstack(vertices), faces, np.vstack(uvs)


def _tree_group_mesh(members, fields, origin, rng=None):
    """The trees exactly as drawn, flattened into one (vertices, faces, uvs).

    Not used to build the scene -- that instances shared shapes -- but the
    same transform the instances get, applied here, so anything that has to
    agree with the drawn trees (the collision proxies, the tests) can measure
    against what is drawn rather than against a description of it.
    """
    xy, ground, heights, crowns, trunks = fields
    origin_x, origin_y, z_offset = origin
    all_verts, all_faces, all_uvs = [], [], []
    offset = 0
    for index in np.flatnonzero(members):
        height = float(heights[index])
        crown_r = float(crowns[index])
        params = _tree_instance(xy[index, 0], xy[index, 1], height, float(trunks[index]))
        vertices, faces, uvs = _unit_tree(
            params["lobes"], TREE_TRUNK_FRACTIONS[params["trunk"]], params["shape"]
        )
        scaled = vertices * np.array([crown_r, crown_r * params["squash"], height])
        c, s_ = np.cos(params["spin"]), np.sin(params["spin"])
        turned = np.column_stack([
            scaled[:, 0] * c - scaled[:, 1] * s_,
            scaled[:, 0] * s_ + scaled[:, 1] * c,
            scaled[:, 2],
        ])
        turned += np.array([
            float(xy[index, 0]) - origin_x,
            float(xy[index, 1]) - origin_y,
            float(ground[index]) - z_offset,
        ])
        all_verts.append(turned)
        all_faces.append(faces + offset)
        all_uvs.append(uvs)
        offset += len(turned)
    if not all_verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 2))
    return np.vstack(all_verts), np.vstack(all_faces), np.vstack(all_uvs)


def build_trees(scene: dict, work_dir: Path, tree_material):
    """Every tree its own object: an instance of one of a few shared shapes.

    Solid geometry rather than crossed billboards, so nothing depends on alpha
    settings surviving the FBX trip and being configured again in Unity.

    One object per tree is what makes a tree something you can select, move or
    delete in Blender, and its own GameObject in Unity. The shapes are shared
    meshes -- 32 of them -- so ten thousand trees cost ten thousand transforms,
    not ten thousand meshes: the FBX writes each shape once.

    Split into Trees_registered and Trees_detected. The BGT tree register is a
    municipal asset list rather than a survey of vegetation -- over a square
    kilometre of Utrecht centre it holds 1489 trees where the canopy model
    finds 8700 -- so most of what arrives was found rather than surveyed. The
    detector is good and not perfect, so the found ones stay their own group
    and a bad patch can be deleted together without touching a surveyed tree.
    """
    tree_file = scene.get("trees", {}).get("file")
    if not tree_file or not (work_dir / tree_file).is_file():
        return []

    data = np.load(work_dir / tree_file)
    xy = data["xy"]
    if len(xy) == 0:
        return []

    ground = data["ground_z_nap"]
    heights = data["height_m"]
    crowns = data["crown_radius_m"]
    trunks = data["trunk_height_m"]
    detected = (
        data["detected"] if "detected" in data.files
        else np.zeros(len(xy), dtype=bool)
    )
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])

    shapes: dict[tuple, object] = {}

    def shape_for(lobes: int, trunk: int, kind: int):
        key = (lobes, trunk, kind)
        if key not in shapes:
            vertices, faces, uvs = _unit_tree(lobes, TREE_TRUNK_FRACTIONS[trunk], kind)
            n_triangles = len(faces)
            holder = build_mesh_object(
                f"TreeShape_{lobes}{trunk}{kind}",
                vertices,
                faces.reshape(-1),
                np.arange(0, n_triangles * 3, 3),
                np.full(n_triangles, 3),
                uvs,
                np.zeros(n_triangles),
                [tree_material],
                shade_smooth=False,
            )
            # Only the mesh is wanted; the object that came with it goes.
            mesh = holder.data
            bpy.data.objects.remove(holder)
            shapes[key] = mesh
        return shapes[key]

    objects = []
    for label, prefix, members in (
        ("Trees_registered", "Tree_", ~detected),
        ("Trees_detected", "Tree_d", detected),
    ):
        if not members.any():
            continue
        group = bpy.data.objects.new(label, None)
        bpy.context.scene.collection.objects.link(group)
        objects.append(group)
        for count, index in enumerate(np.flatnonzero(members), start=1):
            height = float(heights[index])
            crown_r = float(crowns[index])
            params = _tree_instance(xy[index, 0], xy[index, 1], height, float(trunks[index]))
            mesh = shape_for(params["lobes"], params["trunk"], params["shape"])
            tree = bpy.data.objects.new(f"{prefix}{count:05d}", mesh)
            tree.location = (
                float(xy[index, 0]) - origin_x,
                float(xy[index, 1]) - origin_y,
                float(ground[index]) - z_offset,
            )
            tree.rotation_euler[2] = params["spin"]
            tree.scale = (crown_r, crown_r * params["squash"], height)
            tree.parent = group
            tree["height_m"] = round(height, 2)
            tree["detected"] = bool(detected[index])
            bpy.context.scene.collection.objects.link(tree)
            objects.append(tree)
        log(f"{label}: {int(members.sum())} trees as instances of {len(shapes)} shapes")
    return objects


# ---------------------------------------------------------------------------
# Street furniture
# ---------------------------------------------------------------------------


def _box(cx, cy, cz, sx, sy, sz, spin=0.0):
    """Axis-aligned box, optionally spun about Z, as (verts, faces)."""
    corners = np.array(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float64,
    ) * np.array([sx, sy, sz]) * 0.5

    if spin:
        cos_a, sin_a = np.cos(spin), np.sin(spin)
        rotated = corners.copy()
        rotated[:, 0] = corners[:, 0] * cos_a - corners[:, 1] * sin_a
        rotated[:, 1] = corners[:, 0] * sin_a + corners[:, 1] * cos_a
        corners = rotated

    corners += np.array([cx, cy, cz])
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return corners, faces


def _bar(p0, p1, width):
    """A square bar from p0 to p1, as (verts, faces): a box turned along it."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return _box(*p0, width, width, width)
    axis /= length
    up = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    side = np.cross(axis, up)
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    half = width / 2.0
    corners = []
    for end in (p0, p1):
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            corners.append(end + side * a * half + other * b * half)
    _, faces = _box(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    return np.array(corners), faces


def _bicycle(x, y, base, spin, colour):
    """A parked bicycle: two wheels and a frame, in thin bars, along `spin`."""
    d = np.array([np.cos(spin), np.sin(spin), 0.0])
    across = np.array([-np.sin(spin), np.cos(spin), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    o = np.array([x, y, base])
    r = 0.33
    pieces = []
    for axle in (-0.52, 0.52):
        centre = o + d * axle + z * r
        ring = [centre + r * (np.cos(t) * d + np.sin(t) * z) for t in np.radians(np.arange(0, 360, 60))]
        for a, b in zip(ring, ring[1:] + ring[:1]):
            pieces.append((_bar(a, b, 0.035), colour))
    rear, front = o + d * -0.52 + z * r, o + d * 0.52 + z * r
    crank, seat, head = o + z * 0.3, o + d * -0.15 + z * 0.85, o + d * 0.36 + z * 0.82
    for a, b in ((rear, crank), (crank, seat), (seat, rear), (seat, head), (crank, head), (head, front)):
        pieces.append((_bar(a, b, 0.03), colour))
    bar = head + z * 0.18
    pieces.append((_bar(bar - across * 0.28, bar + across * 0.28, 0.03), colour))
    pieces.append((_bar(head, bar, 0.03), colour))
    pieces.append((_box(*(seat + z * 0.04), 0.24, 0.1, 0.05, spin), colour))
    return pieces


def _along(x, y, spin, a, c=0.0):
    """The point `a` along `spin` and `c` across it from (x, y)."""
    return (x + a * np.cos(spin) - c * np.sin(spin), y + a * np.sin(spin) + c * np.cos(spin))


def _figure(x, y, z, height, spin, colour):
    """A standing figure in boxes: legs, body, arms, head, `height` tall."""
    s = height / 1.75
    pieces = []
    for side in (-1.0, 1.0):
        lx, ly = _along(x, y, spin, 0.0, side * 0.09 * s)
        pieces.append((_box(lx, ly, z + 0.42 * s, 0.14 * s, 0.13 * s, 0.84 * s, spin), colour))
        ax, ay = _along(x, y, spin, 0.0, side * 0.25 * s)
        pieces.append((_box(ax, ay, z + 1.13 * s, 0.1 * s, 0.1 * s, 0.6 * s, spin), colour))
    pieces.append((_box(x, y, z + 1.14 * s, 0.24 * s, 0.4 * s, 0.62 * s, spin), colour))
    pieces.append((_box(x, y, z + 1.6 * s, 0.17 * s, 0.17 * s, 0.24 * s, spin), colour))
    return pieces


def _ring_solid(cx, cy, cz, axis, side, radius, half, sides=8, rim=0.0):
    """A closed n-sided prism: a post, a bin, a bicycle wheel.

    `axis` is the unit vector it runs along and `side` a unit vector across
    it; the prism spans `half` either way of (cx, cy, cz) along `axis`. With
    `axis` straight up it is a post standing on cz - half. A `rim` makes it a
    ring that thick instead, open in the middle: a wheel, not a disc.
    """
    axis = np.asarray(axis, dtype=np.float64)
    side = np.asarray(side, dtype=np.float64)
    third = np.cross(axis, side)
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    ring = np.cos(angles)[:, None] * side + np.sin(angles)[:, None] * third
    centre = np.array([cx, cy, cz], dtype=np.float64)
    low = centre - axis * half + ring * radius
    high = centre + axis * half + ring * radius
    faces = []
    for k in range(sides):
        n = (k + 1) % sides
        faces.append([k, n, sides + n])
        faces.append([k, sides + n, sides + k])
    if rim <= 0.0:
        vertices = np.vstack([low, high])
        for k in range(1, sides - 1):
            faces.append([sides, sides + k, sides + k + 1])
            faces.append([0, k + 1, k])
        return vertices, np.asarray(faces, dtype=np.int64)
    inner = max(radius - rim, 0.01)
    low_in = centre - axis * half + ring * inner
    high_in = centre + axis * half + ring * inner
    vertices = np.vstack([low, high, low_in, high_in])
    a, b, c = sides, 2 * sides, 3 * sides
    for k in range(sides):
        n = (k + 1) % sides
        # The inside of the ring faces the middle.
        faces.append([b + k, c + n, b + n])
        faces.append([b + k, c + k, c + n])
        # The two faces of the ring, between its outer and inner edges.
        faces.append([a + k, a + n, c + n])
        faces.append([a + k, c + n, c + k])
        faces.append([k, b + n, n])
        faces.append([k, b + k, b + n])
    return vertices, np.asarray(faces, dtype=np.int64)


def _furniture_pieces(kind, x, y, base, spin, uv, cfg, height=float("nan"),
                      size=float("nan"), lift=float("nan")):
    """The boxes one piece of street furniture is made of.

    A proxy, not a model: three or four boxes that read correctly at the
    distance anyone will see them from. What matters is the silhouette -- a
    flagpole is tall and thin with something at the top, a bus shelter is a
    roof on posts -- because that is all the eye gets at street scale, and
    anything more would be a thousand objects nobody asked to be detailed.
    """
    metal, wood = uv["metal"], uv["wood"]
    stone, glass, paint = uv["stone"], uv["glass"], uv["paint"]
    lamp_h = float(cfg.get("lamp_height_m", 5.0))
    bollard_h = float(cfg.get("bollard_height_m", 0.9))
    bench_l = float(cfg.get("bench_length_m", 1.8))

    if kind == 0:  # lamppost: column plus a short arm
        return [
            (_box(x, y, base + lamp_h / 2, 0.14, 0.14, lamp_h, spin), metal),
            (_box(x, y, base + lamp_h + 0.08, 0.7, 0.24, 0.16, spin), metal),
        ]
    if kind == 1:  # bollard
        return [
            (_box(x, y, base + bollard_h / 2, 0.16, 0.16, bollard_h, spin), metal),
        ]
    if kind == 2:  # bench: seat on two legs
        return [
            (_box(x, y, base + 0.45, bench_l, 0.5, 0.08, spin), wood),
            (_box(x, y, base + 0.22, bench_l * 0.8, 0.1, 0.44, spin), metal),
        ]
    if kind == 3:  # sign post
        return [
            (_box(x, y, base + 1.1, 0.09, 0.09, 2.2, spin), metal),
            (_box(x, y, base + 2.1, 0.5, 0.05, 0.4, spin), metal),
        ]
    if kind == 4:  # flagpole: tall, thin, and a flag hanging off the top
        pole = float(cfg.get("flagpole_height_m", 7.0))
        return [
            (_box(x, y, base + pole / 2, 0.12, 0.12, pole, spin), metal),
            (_box(x, y, base + pole - 0.9, 0.06, 0.06, 0.3, spin), metal),
            # Hung against the pole rather than flying: a flag modelled flat
            # and horizontal reads as a mistake on a still day.
            (_box(x + 0.5 * np.cos(spin), y + 0.5 * np.sin(spin),
                  base + pole - 1.1, 1.0, 0.04, 0.7, spin), glass),
        ]
    if kind == 5:  # bus shelter: roof on four posts, one glazed side
        return [
            (_box(x, y, base + 2.45, 3.6, 1.6, 0.12, spin), metal),
            (_box(x, y, base + 1.2, 3.4, 0.06, 2.4, spin), glass),
            (_box(x, y, base + 0.5, 2.4, 0.4, 0.08, spin), wood),
        ]
    if kind == 6:  # advertising column: a drum on a plinth
        return [
            (_box(x, y, base + 0.1, 1.3, 1.3, 0.2, spin), stone),
            (_box(x, y, base + 1.5, 1.2, 1.2, 2.6, spin), glass),
            (_box(x, y, base + 2.9, 1.34, 1.34, 0.16, spin), metal),
        ]
    if kind == 7:  # art object: a plinth and something on it
        top = 2.2 if not np.isfinite(height) else max(0.4, height - 0.4)
        return [
            (_box(x, y, base + 0.2, 1.6, 1.6, 0.4, spin), stone),
            (_box(x, y, base + 0.4 + top / 2, 0.7, 0.7, top, spin + 0.6), stone),
        ]
    if kind == 8:  # memorial: a wider plinth, a slab, and a step
        return [
            (_box(x, y, base + 0.15, 3.0, 2.2, 0.3, spin), stone),
            (_box(x, y, base + 0.5, 2.2, 1.4, 0.4, spin), stone),
            (_box(x, y, base + 1.7, 1.4, 0.5, 2.0, spin), stone),
        ]
    if kind == 9:  # playground: a frame with a crossbar and a slide
        return [
            (_box(x - 1.4 * np.cos(spin), y - 1.4 * np.sin(spin),
                  base + 1.1, 0.12, 0.12, 2.2, spin), paint),
            (_box(x + 1.4 * np.cos(spin), y + 1.4 * np.sin(spin),
                  base + 1.1, 0.12, 0.12, 2.2, spin), paint),
            (_box(x, y, base + 2.2, 3.0, 0.14, 0.14, spin), paint),
            (_box(x + 1.0 * np.sin(spin), y - 1.0 * np.cos(spin),
                  base + 0.6, 1.2, 0.7, 0.1, spin), paint),
        ]
    if kind == 10:  # picnic table: top and two benches
        return [
            (_box(x, y, base + 0.74, 1.8, 0.8, 0.07, spin), wood),
            (_box(x + 0.72 * np.sin(spin), y - 0.72 * np.cos(spin),
                  base + 0.45, 1.8, 0.3, 0.06, spin), wood),
            (_box(x - 0.72 * np.sin(spin), y + 0.72 * np.cos(spin),
                  base + 0.45, 1.8, 0.3, 0.06, spin), wood),
            (_box(x, y, base + 0.35, 0.2, 0.7, 0.7, spin), metal),
        ]
    if kind == 11:  # electrical cabinet: a box with a lid
        return [
            (_box(x, y, base + 0.6, 0.9, 0.45, 1.2, spin), paint),
            (_box(x, y, base + 1.23, 0.96, 0.5, 0.06, spin), metal),
        ]
    if kind == 12:  # waste collection point: a below-ground container's head
        return [
            (_box(x, y, base + 0.05, 1.5, 1.5, 0.1, spin), stone),
            (_box(x, y, base + 0.6, 0.8, 0.8, 1.0, spin), metal),
        ]
    if kind == 13:  # catenary mast: a tapered post with a bracket arm
        mast = float(cfg.get("catenary_height_m", 7.5))
        return [
            (_box(x, y, base + mast / 2, 0.24, 0.24, mast, spin), paint),
            (_box(x + 0.8 * np.cos(spin), y + 0.8 * np.sin(spin),
                  base + mast - 0.4, 1.6, 0.1, 0.1, spin), paint),
        ]
    # Patches a scene file from before the atlas grew to sixteen lacks.
    black, red, white = (uv.get(n, metal) for n in ("black", "red", "white"))
    canvas, rattan, bronze = (uv.get(n, stone) for n in ("canvas", "rattan", "bronze"))
    water, terracotta, hedge = (uv.get(n, glass) for n in ("water", "terracotta", "hedge"))
    if kind == 14:  # bike rack, with the bikes parked in it
        stands = int(np.clip(size if np.isfinite(size) else 6, 2, 12))
        length = 0.6 * stands
        pieces = [(_box(x, y, base + 0.3, length, 0.05, 0.08, spin), metal)]
        for i in range(stands):
            sx, sy = _along(x, y, spin, -length / 2 + 0.3 + 0.6 * i)
            pieces.append((_box(sx, sy, base + 0.2, 0.04, 0.5, 0.4, spin), metal))
        # Seven in ten stands taken: a Dutch rack is never empty.
        for i in range(stands):
            if (i * 7) % 10 >= 7:
                continue
            bx, by = _along(x, y, spin, -length / 2 + 0.3 + 0.6 * i)
            pieces += _bicycle(bx, by, base, spin + np.pi / 2, black)
        return pieces
    if kind == 15:  # litter bin
        return [
            (_box(x, y, base + 0.45, 0.42, 0.42, 0.9, spin), black),
            (_box(x, y, base + 0.92, 0.48, 0.48, 0.05, spin), metal),
        ]
    if kind == 16:  # shop sign, flat on the wall above the shop front
        z = base + (lift if np.isfinite(lift) else 3.1)
        return [
            (_box(x, y, z, 1.9, 0.04, 0.55, spin), black),
            (_box(x, y, z, 1.8, 0.07, 0.45, spin), white),
        ]
    if kind == 17:  # sign or banner out from the wall on a bracket
        z = base + (lift if np.isfinite(lift) else 3.1)
        bx, by = _along(x, y, spin, -0.35)
        return [
            (_box(bx, by, z + 0.36, 0.8, 0.04, 0.04, spin), metal),
            (_box(x, y, z, 0.6, 0.04, 0.7, spin), canvas),
        ]
    if kind == 18:  # manhole cover, gully grating, valve lid
        side = size if np.isfinite(size) else 0.6
        return [(_box(x, y, base + 0.006, side, side * (0.7 if side < 0.5 else 1.0), 0.012, spin), metal)]
    if kind == 19:  # fountain: a basin with a column, or a drinking tap
        if np.isfinite(size) and size < 0.5:
            return [(_box(x, y, base + 0.5, 0.28, 0.28, 1.0, spin), metal)]
        return [
            (_box(x, y, base + 0.25, 2.6, 2.6, 0.5, spin), stone),
            (_box(x, y, base + 0.44, 2.3, 2.3, 0.04, spin), water),
            (_box(x, y, base + 1.0, 0.4, 0.4, 1.4, spin), stone),
            (_box(x, y, base + 1.7, 0.9, 0.9, 0.12, spin), stone),
        ]
    if kind == 20:  # planter with a shrub in it
        return [
            (_box(x, y, base + 0.3, 1.1, 1.1, 0.6, spin), terracotta),
            (_box(x, y, base + 0.95, 0.9, 0.9, 0.7, spin + 0.4), hedge),
        ]
    if kind == 21:  # post box on its post
        return [
            (_box(x, y, base + 0.5, 0.12, 0.12, 1.0, spin), metal),
            (_box(x, y, base + 1.2, 0.46, 0.34, 0.5, spin), red),
        ]
    if kind == 22:  # pole
        tall = height if np.isfinite(height) else 4.0
        return [(_box(x, y, base + tall / 2, 0.12, 0.12, tall, spin), metal)]
    if kind == 23:  # statue: a plinth and a figure on it, as tall as surveyed
        total = height if np.isfinite(height) else 3.2
        plinth = float(np.clip(0.38 * total, 0.5, 1.6))
        figure = max(total - plinth, 0.8)
        return [(_box(x, y, base + plinth / 2, 1.1, 1.1, plinth, spin), stone)] + _figure(
            x, y, base + plinth, figure, spin, bronze,
        )
    if kind == 24:  # terrace table and its chairs
        chairs = 4 if not np.isfinite(size) or size >= 3 else 2
        pieces = [
            (_box(x, y, base + 0.74, 0.7, 0.7, 0.04, spin), white),
            (_box(x, y, base + 0.37, 0.07, 0.07, 0.72, spin), black),
        ]
        sides = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)][:chairs]
        for da, dc in sides:
            cx, cy = _along(x, y, spin, 0.62 * da, 0.62 * dc)
            facing = spin + (0.0 if dc == 0 else np.pi / 2)
            pieces.append((_box(cx, cy, base + 0.45, 0.42, 0.42, 0.05, facing), rattan))
            pieces.append((_box(cx, cy, base + 0.22, 0.05, 0.05, 0.44, facing), black))
            rx, ry = _along(cx, cy, spin, 0.2 * da, 0.2 * dc)
            pieces.append((_box(rx, ry, base + 0.7, 0.05 if dc == 0 else 0.42,
                                0.42 if dc == 0 else 0.05, 0.5, spin), rattan))
        return pieces
    if kind == 25:  # parasol
        width = size if np.isfinite(size) else 2.6
        return [
            (_box(x, y, base + 1.2, 0.06, 0.06, 2.4, spin), metal),
            (_box(x, y, base + 2.3, width, width, 0.05, spin), canvas),
            (_box(x, y, base + 2.4, width * 0.62, width * 0.62, 0.14, spin), canvas),
            (_box(x, y, base + 2.5, width * 0.25, width * 0.25, 0.1, spin), canvas),
        ]
    if kind == 26:  # lantern on a bracket on the facade
        z = base + (lift if np.isfinite(lift) else 4.5)
        bx, by = _along(x, y, spin, -0.25)
        return [
            (_box(bx, by, z + 0.25, 0.5, 0.05, 0.05, spin), black),
            (_box(x, y, z, 0.22, 0.22, 0.38, spin), black),
            (_box(x, y, z - 0.02, 0.16, 0.16, 0.24, spin), white),
        ]
    # The BGT and NDW kinds the furniture stage adds (`furniture.KIND_CONTAINER`
    # and on): boxes laid out along `spin`, X along the street, +Y towards it.
    cos_s, sin_s = np.cos(spin), np.sin(spin)
    up = np.array([0.0, 0.0, 1.0])
    along = np.array([cos_s, sin_s, 0.0])
    across = np.array([-sin_s, cos_s, 0.0])

    def at(dx, dy):
        return x + dx * cos_s - dy * sin_s, y + dx * sin_s + dy * cos_s

    def box(dx, dy, z, sx, sy, sz, patch, turn=0.0):
        px, py = at(dx, dy)
        return (_box(px, py, base + z, sx, sy, sz, spin + turn), uv[patch])

    def post(dx, dy, z0, z1, radius, patch, sides=8):
        px, py = at(dx, dy)
        half = (z1 - z0) / 2.0
        return (
            _ring_solid(px, py, base + z0 + half, up, along, radius, half, sides),
            uv[patch],
        )

    def wheel(dx, dy, radius, patch):
        px, py = at(dx, dy)
        return (
            _ring_solid(px, py, base + radius, along, across, radius, 0.02, 6, 0.05),
            uv[patch],
        )

    if kind == 27:  # roll container: a box with a lid
        return [
            box(0.0, 0.0, 0.62, 1.37, 1.07, 1.0, "grey"),
            box(0.0, 0.04, 1.16, 1.4, 1.12, 0.08, "green"),
            box(0.0, 0.0, 0.06, 1.2, 0.9, 0.12, "black"),
        ]
    if kind == 28:  # camera: a pole, an arm, a white housing over the street
        return [
            post(0.0, 0.0, 0.0, 4.8, 0.06, "grey"),
            box(0.3, 0.0, 4.7, 0.6, 0.06, 0.06, "grey"),
            box(0.62, 0.0, 4.6, 0.34, 0.14, 0.15, "white"),
        ]
    if kind == 29:  # direction sign: two white blades on a post
        return [
            post(0.0, 0.0, 0.0, 2.6, 0.05, "grey"),
            box(0.65, 0.0, 2.35, 1.2, 0.05, 0.32, "white"),
            box(-0.55, 0.0, 1.95, 1.0, 0.05, 0.3, "white"),
        ]
    if kind == 30:  # billboard: a lit panel on a foot
        return [
            box(0.0, 0.0, 0.15, 1.4, 0.32, 0.3, "grey"),
            box(0.0, 0.0, 1.3, 1.3, 0.25, 2.0, "white"),
            box(0.0, 0.0, 2.33, 1.36, 0.3, 0.06, "grey"),
        ]
    if kind == 31:  # information board: a board on two posts
        return [
            box(-0.55, 0.0, 0.9, 0.08, 0.08, 1.8, "wood"),
            box(0.55, 0.0, 0.9, 0.08, 0.08, 1.8, "wood"),
            box(0.0, 0.0, 1.45, 1.2, 0.05, 0.8, "green"),
        ]
    if kind == 32:  # parking meter: a grey pillar with a blue head
        return [
            box(0.0, 0.0, 0.75, 0.38, 0.3, 1.5, "grey"),
            box(0.0, 0.02, 1.55, 0.42, 0.34, 0.12, "blue"),
            box(0.0, 0.16, 1.2, 0.22, 0.02, 0.18, "black"),
        ]
    if kind == 33:  # public toilet: a green drum under a cap
        return [
            post(0.0, 0.0, 0.0, 2.1, 0.9, "green", 10),
            post(0.0, 0.0, 2.1, 2.25, 1.0, "green", 10),
        ]
    if kind == 34:  # bicycle locker: a long box with a rounded back
        return [
            box(0.0, 0.0, 0.65, 2.0, 1.2, 1.3, "grey"),
            box(0.0, 0.0, 1.36, 1.9, 0.9, 0.12, "grey"),
        ]
    if kind == 35:  # mooring bollard: short, wide, cast iron
        return [
            post(0.0, 0.0, 0.0, 0.5, 0.14, "black"),
            post(0.0, 0.0, 0.5, 0.6, 0.19, "black"),
        ]
    if kind == 36:  # hectometre post: a white post and a green plate
        return [
            box(0.0, 0.0, 0.55, 0.08, 0.08, 1.1, "white"),
            box(0.0, 0.0, 1.2, 0.3, 0.04, 0.35, "green"),
        ]
    if kind == 37:  # charging point: pillars, one for every two connectors
        pillars = int(min(4, max(1, np.ceil(float((size if np.isfinite(size) and size > 0 else 0) or 2) / 2.0))))
        out = []
        for k in range(pillars):
            dx = (k - (pillars - 1) / 2.0) * 1.4
            out += [
                box(dx, 0.0, 0.65, 0.4, 0.25, 1.3, "white"),
                box(dx, 0.0, 1.33, 0.42, 0.27, 0.06, "green"),
                box(dx, 0.13, 1.0, 0.24, 0.02, 0.2, "black"),
            ]
        return out
    if kind == 38:  # bus stop: a pole with its sign, the timetable below
        return [
            post(0.0, 0.0, 0.0, 2.9, 0.05, "grey"),
            box(0.25, 0.0, 2.55, 0.5, 0.04, 0.55, "white"),
            box(0.25, 0.0, 2.88, 0.5, 0.045, 0.1, "blue"),
            box(0.0, 0.06, 1.4, 0.35, 0.06, 0.5, "white"),
        ]
    # Anything unmapped would be a guess. Drawing nothing is the honest answer.
    return []


def build_barriers(scene: dict, work_dir: Path, material, fence_material=None):
    """Walls, fences and hedges, one object per BGT type.

    Split by type rather than delivered as one mesh, because that is the
    difference between "a wall" and "every wall": a designer can hide the
    fences to see the plots, swap the hedge material for a real one, or put
    the quay walls on their own collision layer without selecting anything by
    hand. Nearly all of them share one material, so the split costs nothing to
    draw; the see-through ones get a second, alpha-clipped one, because a fence
    is mostly holes and a solid slab reads as a hoarding.
    """
    barriers_file = scene.get("barriers", {}).get("file")
    if not barriers_file or not (work_dir / barriers_file).is_file():
        return []

    data = np.load(work_dir / barriers_file)
    vertices = data["vertices"]
    triangles = data["triangles"]
    if len(triangles) == 0:
        return []

    kind = data["kind"]
    kind_names = [str(n) for n in data["kind_names"]]
    material_of = data["material"]
    material_names = [str(n) for n in data["material_names"]]

    uv = data["uv"] if "uv" in data.files else None
    cutout = (
        {str(n) for n in data["see_through"]} if "see_through" in data.files else set()
    )
    tile_m = float(scene.get("barriers", {}).get("fence_tile_m", 2.5))
    table = scene.get("furniture", {}).get("atlas_uv") or {}
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    local = vertices - np.array([origin_x, origin_y, z_offset])

    objects = []
    total = 0
    for index, name in enumerate(kind_names):
        mask = kind == index
        if not mask.any():
            continue
        part = triangles[mask]
        # Only the vertices this type actually uses, renumbered, so each
        # object carries its own buffer rather than a slice of everyone's.
        used = np.unique(part)
        renumber = np.zeros(len(local), dtype=np.int64)
        renumber[used] = np.arange(len(used))
        corners = local[used]
        loops, sizes = _barrier_faces(renumber[part])
        n_faces = len(sizes)

        see_through = name in cutout and fence_material is not None and uv is not None
        if see_through:
            # Metres in the file, tiles here: a fence four hundred metres long
            # gets four hundred metres of uprights rather than eight stretched
            # across the whole run.
            loop_uv = uv[used][loops].copy()
            loop_uv[:, 0] /= tile_m      # U tiles along the run; V does not
        else:
            patch = np.asarray(
                table.get(material_names[int(material_of[mask][0])], (0.125, 0.75)),
                dtype=np.float64,
            )
            loop_uv = np.tile(patch, (len(loops), 1))

        objects.append(
            build_mesh_object(
                f"Barriers_{name}",
                corners,
                loops,
                np.concatenate([[0], np.cumsum(sizes)[:-1]]),
                sizes,
                loop_uv,
                np.zeros(n_faces),
                [fence_material if see_through else material],
                shade_smooth=False,
            )
        )
        total += n_faces

    log(
        f"barriers: {len(objects)} kinds, {total} faces from {len(triangles)} triangles "
        f"({', '.join(kind_names)})"
    )
    return objects


def _barrier_faces(triangles):
    """Barrier triangles joined back into the quads they were cut from.

    The barriers stage writes every quad -- a wall's side, a rung across its
    top -- as the pair (a, b, c), (a, c, d), so a pair is found by its
    indices, not guessed from its shape; anything else stays a triangle.
    Returns the face corners in order and the face sizes.
    """
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if not len(t):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    pairs = np.zeros(len(t), dtype=bool)
    pairs[:-1] = (t[:-1, 0] == t[1:, 0]) & (t[:-1, 2] == t[1:, 1])
    loops, sizes = [], []
    i, n = 0, len(t)
    while i < n:
        if pairs[i]:
            loops.extend([t[i, 0], t[i, 1], t[i, 2], t[i + 1, 2]])
            sizes.append(4)
            i += 2
        else:
            loops.extend(t[i].tolist())
            sizes.append(3)
            i += 1
    return np.asarray(loops, dtype=np.int64), np.asarray(sizes, dtype=np.int64)


def build_furniture(scene: dict, work_dir: Path, material):
    """Street furniture as small groups of boxes, one shape per BGT type.

    Every piece shares one material and one atlas, so a couple of thousand
    objects cost one draw call rather than a couple of thousand.
    """
    furniture_file = scene.get("furniture", {}).get("file")
    if not furniture_file or not (work_dir / furniture_file).is_file():
        return None

    data = np.load(work_dir / furniture_file)
    xy = data["xy"]
    if len(xy) == 0:
        return None

    ground = data["ground_z_nap"]
    kinds = data["kind"]
    # Which way each piece faces, where the street says; NaN where it does
    # not, and the dice decide. An older furniture.npz has neither array.
    spins = data["spin"] if "spin" in data.files else np.full(len(xy), np.nan)
    sizes = data["size"] if "size" in data.files else np.zeros(len(xy))
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    cfg = scene.get("furniture", {})

    def column(name):
        if name in data.files and len(data[name]) == len(xy):
            return np.asarray(data[name], dtype=np.float64)
        return np.full(len(xy), np.nan)

    spins, heights, sizes, lifts = column("spin"), column("height_m"), column("size"), column("z_m")

    # Where each material sits in the atlas, from the scene file rather than
    # duplicated here. Falls back to the built-in table so an older
    # scene.json still renders.
    table = cfg.get("atlas_uv") or {}
    uv = {
        name: np.asarray(table.get(name, default), dtype=np.float64)
        for name, default in (
            # V from the bottom of the image: the first row is written at
            # the top. See `furniture_uv`.
            ("metal", (0.1, 0.9)), ("wood", (0.3, 0.9)),
            ("brick", (0.5, 0.9)), ("concrete", (0.7, 0.9)),
            ("hedge", (0.9, 0.9)), ("paint", (0.1, 0.7)),
            ("stone", (0.3, 0.7)), ("glass", (0.5, 0.7)),
            ("bronze", (0.7, 0.7)), ("canvas", (0.9, 0.7)),
            ("rattan", (0.1, 0.5)), ("terracotta", (0.3, 0.5)),
            ("red", (0.5, 0.5)), ("white", (0.7, 0.5)),
            ("black", (0.9, 0.5)), ("water", (0.1, 0.3)),
            ("green", (0.3, 0.3)), ("blue", (0.5, 0.3)),
            ("yellow", (0.7, 0.3)), ("grey", (0.9, 0.3)),
            ("orange", (0.1, 0.1)),
        )
    }
    # A patch the scene names and this table does not.
    for name, value in table.items():
        uv.setdefault(name, np.asarray(value, dtype=np.float64))
    # An atlas from before the colour patches: stand the nearest old patch in.
    for name, stand_in in (
        ("black", "metal"), ("white", "glass"), ("red", "brick"), ("green", "hedge"),
        ("blue", "glass"), ("yellow", "wood"), ("grey", "concrete"), ("orange", "brick"),
    ):
        if table and name not in table:
            uv[name] = uv[stand_in]

    # One object per group, so a designer can hide the summer terraces or
    # the signs on the facades in one click; one material for all of them.
    furniture_groups = {24: "Terraces", 25: "Terraces", 16: "FacadeDetail",
                        17: "FacadeDetail", 26: "FacadeDetail"}
    groups: dict[str, dict] = {}
    rng = np.random.default_rng(808)
    drawn = 0

    for index in range(len(xy)):
        x = float(xy[index, 0]) - origin_x
        y = float(xy[index, 1]) - origin_y
        base = float(ground[index]) - z_offset
        kind = int(kinds[index])
        # Drawn for every object, so an object with a direction of its own
        # leaves every other's spin as it was.
        spin = float(rng.random()) * np.pi
        if np.isfinite(spins[index]):
            spin = float(spins[index])

        pieces = _furniture_pieces(
            kind, x, y, base, spin, uv, cfg,
            height=float(heights[index]), size=float(sizes[index]), lift=float(lifts[index]),
        )
        if pieces:
            drawn += 1
        group = groups.setdefault(
            furniture_groups.get(kind, "StreetFurniture"),
            {"vertices": [], "faces": [], "uvs": [], "offset": 0},
        )
        for (piece_verts, piece_faces), uv_patch in pieces:
            group["vertices"].append(piece_verts)
            group["faces"].append(piece_faces + group["offset"])
            group["uvs"].append(np.tile(uv_patch, (len(piece_faces) * 3, 1)))
            group["offset"] += len(piece_verts)

    made = []
    for name, group in groups.items():
        if not group["vertices"]:
            continue
        all_faces = np.vstack(group["faces"])
        n_triangles = len(all_faces)
        made.append(build_mesh_object(
            name,
            np.vstack(group["vertices"]),
            all_faces.reshape(-1),
            np.arange(0, n_triangles * 3, 3),
            np.full(n_triangles, 3),
            np.vstack(group["uvs"]),
            np.zeros(n_triangles),
            [material],
            shade_smooth=False,
        ))
        log(f"street furniture: {name}, {n_triangles} triangles")
    if not made:
        log("street furniture: nothing of a drawable type")
        return None
    log(f"street furniture: {drawn} of {len(xy)} objects drawn")
    return made[0]


def build_signs(scene: dict, work_dir: Path, material):
    """Traffic signs: poles, faces and backs, built on the Python side.

    One object and one material: every face is a cell of one atlas, cut to its
    outline by the alpha, so five hundred poles are one draw. The geometry
    arrives finished -- poles as octagonal tubes, each sign a quad for its
    face and one behind it for the bare aluminium back -- because the stacking
    and the turning to the road are the part worth testing, and tests cannot
    run Blender.
    """
    signs_file = scene.get("signs", {}).get("file")
    if not signs_file or not (work_dir / signs_file).is_file():
        return None
    data = np.load(work_dir / signs_file)
    sizes = data["sizes"]
    if len(sizes) == 0:
        return None
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    vertices = data["vertices"] - np.array([origin_x, origin_y, z_offset])
    loops = data["loops"]
    obj = build_mesh_object(
        "TrafficSigns",
        vertices,
        loops,
        np.concatenate([[0], np.cumsum(sizes)[:-1]]),
        sizes,
        data["uv"][loops],
        np.zeros(len(sizes)),
        [material],
        shade_smooth=False,
    )
    log(
        f"traffic signs: {len(data['pole_xy'])} poles, {len(sizes)} faces"
    )
    return obj


TRAFFIC_OBJECTS = (
    # npz prefix, object name
    ("signs", "TrafficSigns"),
    ("signals", "TrafficLights"),
    ("markings", "RoadMarkings"),
    ("symbols", "RoadSymbols"),
    ("covers", "StreetCovers"),
)
# Drawn through the alpha-cut material: a symbol is white paint on a cell
# that is otherwise transparent.
CUTOUT_TRAFFIC = ("symbols",)


def build_traffic(scene: dict, work_dir: Path, material, cutout_material=None) -> list:
    """Signs, lights, road paint and covers, one object each.

    The meshes arrive finished from `src/traffic.py`, in RD and NAP: all that
    is left to do here is move them to the model's origin. They share one
    atlas, and all but the symbols one material.
    """
    traffic_file = scene.get("traffic", {}).get("file")
    if not traffic_file or not (work_dir / traffic_file).is_file():
        return []

    data = np.load(work_dir / traffic_file)
    origin_x, origin_y = scene["origin_rd"]
    shift = np.array([origin_x, origin_y, float(scene["ground_z_offset_nap"])])

    objects = []
    for prefix, name in TRAFFIC_OBJECTS:
        if f"{prefix}_faces" not in data.files:
            continue
        if prefix in CUTOUT_TRAFFIC and cutout_material is None:
            continue
        faces = np.asarray(data[f"{prefix}_faces"], dtype=np.int64)
        if not len(faces):
            continue
        vertices = np.asarray(data[f"{prefix}_vertices"], dtype=np.float64) - shift
        uv = np.asarray(data[f"{prefix}_uv"], dtype=np.float64)
        n_triangles = len(faces)
        loops = faces.reshape(-1)
        objects.append(
            build_mesh_object(
                name,
                vertices,
                loops,
                np.arange(0, n_triangles * 3, 3),
                np.full(n_triangles, 3),
                uv[loops],
                np.zeros(n_triangles),
                [cutout_material if prefix in CUTOUT_TRAFFIC else material],
                shade_smooth=False,
            )
        )
        log(f"{name}: {n_triangles} triangles")
    return objects


LANDMARK_OBJECTS = {
    # npz key: object name, plain material
    "sails": ("WindmillSails", ("Wieken", (0.12, 0.09, 0.07), 0.8)),
    "turbines": ("WindTurbines", ("Windturbine", (0.86, 0.87, 0.88), 0.4)),
    # Solar panels (src/solar.py): dark glass, and galvanised posts.
    "solar_panels": ("SolarPanels", ("Zonnepaneel", (0.025, 0.035, 0.07), 0.15)),
    "solar_posts": ("SolarPosts", ("Zonnepaneelpaal", (0.55, 0.57, 0.58), 0.5)),
}
# The doors of sheds, barns and kiosks (src/doors.py): part of the buildings.
DOOR_OBJECTS = {
    "doors": ("Doors", ("Deur", (0.16, 0.13, 0.1), 0.7)),
    "steel_doors": ("SteelDoors", ("Staaldeur", (0.3, 0.32, 0.31), 0.45)),
    "door_frames": ("DoorFrames", ("Kozijn", (0.82, 0.81, 0.77), 0.55)),
}


def build_landmarks(scene: dict, work_dir: Path, objects_by_key: dict | None = None) -> list:
    """Windmill sails and wind turbines, built in RD by `src/landmarks.py`;
    with `objects_by_key`, the other meshes the same file carries."""
    landmark_file = scene.get("landmarks", {}).get("file")
    if not landmark_file or not (work_dir / landmark_file).is_file():
        return []
    data = np.load(work_dir / landmark_file)
    origin_x, origin_y = scene["origin_rd"]
    shift = np.array([origin_x, origin_y, float(scene["ground_z_offset_nap"])])
    objects = []
    for key, (name, plain) in (objects_by_key or LANDMARK_OBJECTS).items():
        if key not in data.files or not len(data[key]):
            continue
        triangles = np.asarray(data[key], dtype=np.float64) - shift
        corners, indices = _weld_corners(triangles.reshape(-1, 3))
        n_triangles = len(triangles)
        material = bpy.data.materials.get(plain[0]) or make_plain_material(*plain)
        objects.append(build_mesh_object(
            name, corners, indices, np.arange(0, n_triangles * 3, 3),
            np.full(n_triangles, 3), _box_uvs(triangles, 4.0),
            np.zeros(n_triangles), [material], shade_smooth=False,
        ))
        log(f"{name}: {n_triangles} triangles")
    return objects


def _hull(cx, cy, cz, length, beam, depth, freeboard, spin):
    """A boat hull: a box with the bow drawn to a point, as (verts, faces).

    Six vertices a side rather than four. A rectangular boat reads as a crate,
    and the taper is the whole difference between the two at the distance
    anyone will actually look at these from.
    """
    half_l, half_b = length * 0.5, beam * 0.5
    # Bow at +X, stern at -X. The waterline sits at z = 0.
    outline = np.array(
        [
            [half_l, 0.0],            # stem
            [half_l * 0.55, half_b],  # shoulder
            [-half_l, half_b * 0.85], # transom corner
            [-half_l, -half_b * 0.85],
            [half_l * 0.55, -half_b],
        ]
    )
    n = len(outline)
    lower = np.column_stack([outline * 0.72, np.full(n, -depth)])
    upper = np.column_stack([outline, np.full(n, freeboard)])
    corners = np.vstack([lower, upper])

    cos_a, sin_a = np.cos(spin), np.sin(spin)
    spun = corners.copy()
    spun[:, 0] = corners[:, 0] * cos_a - corners[:, 1] * sin_a
    spun[:, 1] = corners[:, 0] * sin_a + corners[:, 1] * cos_a
    spun += np.array([cx, cy, cz])

    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
    # Deck and bottom, fanned from the first vertex.
    for i in range(1, n - 1):
        faces.append([n, n + i, n + i + 1])
        faces.append([0, i + 1, i])
    return spun, np.array(faces, dtype=np.int64)


def build_vehicles(scene: dict, work_dir: Path, material):
    """Parked cars, moored boats and the posts they are tied to.

    All three share one material and one mesh, so a few hundred of them cost
    one draw call. The car atlas carries several body colours, because a street
    where every car is the same colour looks worse than no cars at all.
    """
    vehicle_file = scene.get("vehicles", {}).get("file")
    if not vehicle_file or not (work_dir / vehicle_file).is_file():
        return None

    data = np.load(work_dir / vehicle_file)
    xy = data["xy"]
    if len(xy) == 0:
        return None

    z_nap = data["z_nap"]
    heading = data["heading"]
    lengths = data["length"]
    widths = data["width"]
    kinds = data["kind"]
    colours = data["colour"]

    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    cfg = scene.get("vehicles", {})
    car_height = float(cfg.get("car_height_m", 1.5))
    n_colours = max(1, int(cfg.get("car_colours", 6)))

    # The atlas is one row of car colours over a row holding hull and post.
    # Sampling the middle of each patch keeps bilinear filtering off the seams.
    def car_uv(slot: int) -> np.ndarray:
        return np.array([(slot + 0.5) / n_colours, 0.75])

    hull_uv = np.array([0.25, 0.25])
    post_uv = np.array([0.75, 0.25])

    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    uvs: list[np.ndarray] = []
    offset = 0

    for index in range(len(xy)):
        x = float(xy[index, 0]) - origin_x
        y = float(xy[index, 1]) - origin_y
        base = float(z_nap[index]) - z_offset
        kind = int(kinds[index])
        spin = float(heading[index])
        length = float(lengths[index])
        width = float(widths[index])

        pieces = []
        if kind == 0:  # car: body with a cabin set back on it
            uv = car_uv(int(colours[index]) % n_colours)
            body_h = car_height * 0.52
            pieces.append(
                (_box(x, y, base + body_h / 2, length, width, body_h, spin), uv)
            )
            # The cabin sits behind centre, which is what makes a box read as
            # having a bonnet and therefore a front.
            cabin_h = car_height - body_h
            back_x = x - np.cos(spin) * length * 0.10
            back_y = y - np.sin(spin) * length * 0.10
            pieces.append(
                (
                    _box(
                        back_x, back_y, base + body_h + cabin_h / 2,
                        length * 0.52, width * 0.88, cabin_h, spin,
                    ),
                    uv,
                )
            )
        elif kind == 1:  # boat: hull at the waterline, with a low cabin
            draft = min(0.55, width * 0.35)
            freeboard = max(0.35, width * 0.30)
            pieces.append(
                (_hull(x, y, base, length, width, draft, freeboard, spin), hull_uv)
            )
            if length > 6.0:
                back_x = x - np.cos(spin) * length * 0.15
                back_y = y - np.sin(spin) * length * 0.15
                pieces.append(
                    (
                        _box(
                            back_x, back_y, base + freeboard + 0.35,
                            length * 0.34, width * 0.62, 0.7, spin,
                        ),
                        hull_uv,
                    )
                )
        else:  # mooring post
            pieces.append((_box(x, y, base + 0.45, 0.22, 0.22, 1.4, spin), post_uv))

        for (piece_verts, piece_faces), uv in pieces:
            vertices.append(piece_verts)
            faces.append(piece_faces + offset)
            uvs.append(np.tile(uv, (len(piece_faces) * 3, 1)))
            offset += len(piece_verts)

    if not vertices:
        return None

    all_vertices = np.vstack(vertices)
    all_faces = np.vstack(faces)
    all_uvs = np.vstack(uvs)
    n_triangles = len(all_faces)

    obj = build_mesh_object(
        "Vehicles",
        all_vertices,
        all_faces.reshape(-1),
        np.arange(0, n_triangles * 3, 3),
        np.full(n_triangles, 3),
        all_uvs,
        np.zeros(n_triangles),
        [material],
        shade_smooth=False,
    )
    counts = np.bincount(kinds, minlength=3)
    log(
        f"vehicles: {counts[0]} cars, {counts[1]} boats, {counts[2]} mooring "
        f"posts, {n_triangles} triangles"
    )
    return obj


# The parts of a station platform, by kind as platforms.npz numbers them: the
# material each is drawn in. Tegels is the layered ground's own, by name, so a
# photographed paving of that name is the platform's too.
PLATFORM_MATERIALS = {
    "paving": ("Tegels", (0.305, 0.2961, 0.2705), 0.6),
    "edge_stones": ("Perronrand", (0.42, 0.42, 0.40), 0.7),
    "tactile_strip": ("Geleidelijn", (0.72, 0.72, 0.68), 0.7),
    "sides": ("Perronrand", (0.42, 0.42, 0.40), 0.7),
}


def build_platforms(scene: dict, work_dir: Path) -> list:
    """Station platforms: one object each, `Perron_01` west to east.

    The bodies arrive closed and turned outwards from src/platforms.py; here
    the corners they share are welded, so a platform is one piece a person
    can select with L, and each part gets its material.
    """
    import bmesh

    entry = scene.get("platforms") or {}
    name = str(entry.get("file") or "")
    path = work_dir / name
    if not name or not path.is_file():
        return []
    with np.load(path) as data:
        tris = data["tris"].astype(np.float64)
        kinds = data["tri_kind"].astype(np.int64)
        owner = data["tri_platform"].astype(np.int64)
        names = [str(n) for n in data["platform_names"]]
        kind_names = [str(n) for n in data["kind_names"]]
        refs = (
            [str(r) for r in data["platform_refs"]] if "platform_refs" in data.files
            else [""] * len(names)
        )
    if not len(tris):
        return []
    origin = np.array([*scene["origin_rd"], float(scene["ground_z_offset_nap"])])
    tris = tris - origin

    # One slot per material, whichever kinds share it.
    slot_names: list = []
    slot_of_kind = np.zeros(len(kind_names), dtype=np.int64)
    materials = []
    for k, kind in enumerate(kind_names):
        material_name, rgb, rough = PLATFORM_MATERIALS.get(kind, PLATFORM_MATERIALS["sides"])
        if material_name not in slot_names:
            slot_names.append(material_name)
            materials.append(
                bpy.data.materials.get(material_name)
                or make_plain_material(material_name, rgb, rough)
            )
        slot_of_kind[k] = slot_names.index(material_name)
    # In the paving's own tiles where the ground has it photographed.
    paving = ((scene.get("layered") or {}).get("paving") or {}).get("Tegels") or {}
    tile = float(paving.get("tile_m") or 2.0)

    made = []
    for p, label in enumerate(names):
        sel = owner == p
        if not sel.any():
            continue
        part = tris[sel]
        n = len(part)
        obj = build_mesh_object(
            label,
            part.reshape(-1, 3),
            np.arange(n * 3),
            np.arange(0, n * 3, 3),
            np.full(n, 3),
            _face_uv(part, tile),
            slot_of_kind[kinds[sel]],
            materials,
            shade_smooth=False,
        )
        # Welded, not re-turned: the faces already look out of the body.
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)
        bm.to_mesh(obj.data)
        bm.free()
        obj["maptile_role"] = "platform"
        if p < len(refs) and refs[p]:
            # The tracks it serves, OpenStreetMap's numbers: "1a", "2;3".
            obj["platform_ref"] = refs[p]
        made.append(obj.name)
        log(f"platforms: {obj.name}, {n} triangles")
    return made


def build_rails(scene: dict, work_dir: Path, material):
    """Track: a ballast bed with the two rails on it, one object per kind.

    Heavy rail, tram and metro become separate objects for the same reason the
    roads do — each is its own GameObject, so a tram route and a railway can be
    treated differently downstream without splitting anything by hand.

    The UVs were built upstream, running in metres along the track, so the
    sleepers in the ballast texture stay evenly spaced through curves.
    """
    rail_file = scene.get("rails", {}).get("file")
    if not rail_file or not (work_dir / rail_file).is_file():
        return []

    data = np.load(work_dir / rail_file)
    if not len(data["ballast_tris"]) and not len(data["rail_tris"]):
        return []

    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    names = scene.get("rails", {}).get("kind_names", {})
    # Metres of track one tile of the atlas covers.
    tile_m = float(scene.get("rails", {}).get("tile_length_m", 2.0))

    def to_local(tris):
        if not len(tris):
            return tris
        out = tris.copy()
        out[:, :, 0] -= origin_x
        out[:, :, 1] -= origin_y
        out[:, :, 2] -= z_offset
        return out

    ballast = to_local(data["ballast_tris"])
    rails = to_local(data["rail_tris"])
    ballast_kind = data["ballast_kind"]
    rail_kind = data["rail_kind"]

    # The atlas is ballast on the left half, rail steel on the right, so U is
    # squeezed into one half or the other rather than spanning the image.
    def atlas_uv(uv, left: bool):
        out = uv.copy()
        out[:, 0] = out[:, 0] * 0.46 + (0.02 if left else 0.52)
        out[:, 1] = out[:, 1] / tile_m
        return out

    objects = []
    for code in sorted(set(int(k) for k in np.concatenate([ballast_kind, rail_kind]))):
        parts, uvs = [], []
        for tris, kinds, uv, left in (
            (ballast, ballast_kind, data["ballast_uv"], True),
            (rails, rail_kind, data["rail_uv"], False),
        ):
            if not len(tris):
                continue
            mask = kinds == code
            if not mask.any():
                continue
            parts.append(tris[mask])
            uvs.append(atlas_uv(uv.reshape(-1, 3, 2)[mask].reshape(-1, 2), left))
        if not parts:
            continue

        triangles = np.concatenate(parts)
        uv = np.concatenate(uvs).reshape(-1, 3, 2)
        label = str(names.get(str(code), f"kind_{code}"))
        corners, corner_uv, sizes = _rail_quads(triangles, uv)
        # One vertex per place, so a strip is one piece a person can select
        # with L, not a few thousand loose faces.
        keys = np.rint(corners * 1000.0).astype(np.int64)
        _, first, loops = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        objects.append(
            build_mesh_object(
                f"Rails_{label}",
                corners[first],
                loops.ravel(),
                np.concatenate([[0], np.cumsum(sizes)[:-1]]),
                sizes,
                corner_uv,
                np.zeros(len(sizes)),
                [material],
                shade_smooth=False,
            )
        )
        log(f"rails: {label}, {int((sizes == 4).sum())} quads, {int((sizes == 3).sum())} triangles")

    return objects


def _rail_quads(triangles, uv):
    """The ribbon triangles of the rails stage paired back into quads.

    `rails._ribbon` writes each step along a strip as the two triangles
    (a, b, d) and (a, d, c) of the quad a, b, d, c; each such pair becomes
    that quad, and anything else stays a triangle. Returns the corners, their
    UVs and the face sizes.
    """
    corners, corner_uv, sizes = [], [], []
    i = 0
    n = len(triangles)
    while i < n:
        t = triangles[i]
        if i + 1 < n:
            u = triangles[i + 1]
            if np.allclose(t[0], u[0]) and np.allclose(t[2], u[1]):
                corners.extend([t[0], t[1], t[2], u[2]])
                corner_uv.extend([uv[i][0], uv[i][1], uv[i][2], uv[i + 1][2]])
                sizes.append(4)
                i += 2
                continue
        corners.extend(t)
        corner_uv.extend(uv[i])
        sizes.append(3)
        i += 1
    return np.asarray(corners), np.asarray(corner_uv), np.asarray(sizes, dtype=np.int64)


def _box_uvs(triangles: np.ndarray, scale: float) -> np.ndarray:
    """Metre UVs projected along each triangle's own main axis, (n*3, 2).

    A deck is mapped from above, a wall from the side it faces. Mapping
    everything from above, as this used to, smeared a pier's or an arch's
    walls into vertical streaks: every point straight above another has the
    same x and y.
    """
    edges_a = triangles[:, 1] - triangles[:, 0]
    edges_b = triangles[:, 2] - triangles[:, 0]
    normal = np.abs(np.cross(edges_a, edges_b))
    flat = triangles.reshape(-1, 3)
    uvs = flat[:, :2].copy()
    facing_x = np.repeat((normal[:, 0] >= normal[:, 1]) & (normal[:, 0] > normal[:, 2]), 3)
    facing_y = np.repeat((normal[:, 1] > normal[:, 0]) & (normal[:, 1] > normal[:, 2]), 3)
    uvs[facing_x] = flat[facing_x][:, [1, 2]]
    uvs[facing_y] = flat[facing_y][:, [0, 2]]
    return uvs / float(scale)


def build_structures(scene: dict, work_dir: Path, material):
    """Bridge decks, the piers under them, tunnels below the ground, and the
    gates of locks and the crests of weirs.

    One object per kind, so a deck can be given a drivable collider and a pier
    cannot, and so the tunnel is selectable on its own. The sides and arch of
    a canal bridge are brick, with their own material.
    """
    structures_file = scene.get("structures", {}).get("file")
    if not structures_file or not (work_dir / structures_file).is_file():
        return []

    data = np.load(work_dir / structures_file)
    triangles = data["tris"]
    if len(triangles) == 0:
        return []

    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    names = scene.get("structures", {}).get("kind_names", {})
    entry = scene.get("structures", {})
    # Brick for a bridge's sides and arch; its deck in the street's own paving.
    brick = None
    if entry.get("brick_texture") and (work_dir / entry["brick_texture"]).is_file():
        folder = scene.get("_out_dir")
        target = Path(folder) if folder else work_dir
        for file in (entry.get("brick_texture"), entry.get("brick_normal")):
            if file and (work_dir / file).is_file() and (work_dir / file).resolve() != (target / file).resolve():
                shutil.copyfile(work_dir / file, target / file)
        normal = entry.get("brick_normal")
        brick = make_textured_material(
            "M_bridge_brick", target / entry["brick_texture"], 0.85,
            target / normal if normal and (target / normal).is_file() else None,
        )
    deck_material, deck_tile = None, 2.0
    paving = (scene.get("_paving") or {}).get(entry.get("deck_paving") or "")
    if paving:
        deck_material = bpy.data.materials.get(entry["deck_paving"])
        deck_tile = float(paving.get("tile_m", 2.0))

    local = triangles.copy()
    local[:, :, 0] -= origin_x
    local[:, :, 1] -= origin_y
    local[:, :, 2] -= z_offset
    kinds = data["tri_kind"]

    objects = []
    for code in sorted(set(int(k) for k in kinds)):
        part = local[kinds == code]
        if not len(part):
            continue
        # Welded, so a deck arrives indexed. Every triangle used to carry its
        # own three corners, which is three times the vertex buffer with no
        # reuse at all -- and no shared normals, so an engine cannot smooth the
        # surface even where it should be smooth.
        corners, indices = _weld_corners(part.reshape(-1, 3))
        n_triangles = len(part)
        label = str(names.get(str(code), f"kind_{code}"))

        # Metre UVs: a deck and a tunnel wall both want a tiling concrete, not
        # a photo stretched over them.
        #
        # Per loop, not per vertex. Blender's uv layer holds one pair for every
        # corner of every face, so after a weld the UVs follow `indices` rather
        # than `corners` -- and the loop indices have to be `indices` too, or
        # they address a buffer that no longer exists at that length.
        tile = 6.0
        own = material
        if label in ("bridge_side", "arch") and brick is not None:
            own, tile = brick, 4.0
        elif label == "deck" and deck_material is not None:
            own, tile = deck_material, deck_tile
        elif label == "railing":
            # A railing is painted steel, not the concrete of the deck it is on.
            own = bpy.data.materials.get(RAILING_MATERIAL[0]) or make_plain_material(*RAILING_MATERIAL)
        elif label in PLAIN_STRUCTURES:
            # Lock gates, their balance beams and weirs: a colour each.
            plain = PLAIN_STRUCTURES[label]
            own = bpy.data.materials.get(plain[0]) or make_plain_material(*plain)
        elif label == "tunnel_road":
            # A tunnel's floor is the road through it.
            own = (
                bpy.data.materials.get(TUNNEL_ROAD_MATERIAL[0])
                or make_plain_material(*TUNNEL_ROAD_MATERIAL)
            )
        uvs = _face_uv(corners[indices].reshape(-1, 3, 3), tile)
        objects.append(
            build_mesh_object(
                f"Structures_{label}",
                corners,
                indices,
                np.arange(0, n_triangles * 3, 3),
                np.full(n_triangles, 3),
                uvs,
                np.zeros(n_triangles),
                [own],
                shade_smooth=False,
            )
        )
        log(f"structures: {label}, {n_triangles} triangles")

    return objects


# ---------------------------------------------------------------------------
# Collision
# ---------------------------------------------------------------------------

def reused_colliders() -> dict:
    """Which visible object serves as its own collider, and why.

    A simulation needs to know what to collide with for every layer, not only
    for the two that get a proxy. Shipping a copy of a mesh that is already the
    right shape is only a bigger FBX, so these are named instead.
    """
    return {
        "Terrain": "a regular grid already; a coarser one would not be the "
                   "ground the drone is flying over",
        "Pand_*": "walls are a prism per footprint edge and the roof is a "
                   "few triangles, so there is nothing to take out",
        "Road_*, Path_*, Junction_*, Lanes_*, Paths_*, Paving": (
            "the road surface itself, kerbs included: a drone that lands wants "
            "the real camber and a car wants the real kerb"
        ),
        "Water": "one flat quad per body",
        "Structures_*": "bridge decks and piers, already low-poly prisms; a tunnel's "
                        "floor, walls and ceiling, already the surfaces a car meets",
    }


def _collision_tree_mesh(members, fields, origin, crowns: bool):
    """A trunk prism and a crown box per tree, as (vertices, faces).

    This is not the drawn tree with fewer triangles -- it is the volume the
    drawn tree occupies, and the difference decides whether it is any use. The
    drawn crown is two overlapping lobes, deliberately concave and
    self-intersecting so no two trees match; a physics engine wants neither.

    **It has to enclose, and a plausible-looking proxy does not.** The first
    attempt was the ellipsoid inscribed in the crown's bounding box -- 32
    triangles, convex, visually a good fit. Measured against the drawn
    vertices, foliage stuck out of it by up to 4.3 m, because the drawn crown
    fills that box while the inscribed ellipsoid only touches it on the axes.
    A drone would have flown through the visible canopy and felt nothing.

    So the crown is the box itself. That is 12 triangles rather than 32, it
    contains the drawn crown by construction -- `_lobed_crown` scales its
    lobes to exactly this box -- and where it is wrong it is wrong in the safe
    direction: a drone stops short at a corner instead of passing through
    leaves. The trunk is a straight prism at the flare radius, widened by the
    lean so it covers all three of the drawn trunk's rings, and spun to the
    same angle so its five faces line up rather than cutting the corners off.

    `crowns=False` leaves the canopy out: 16 triangles a tree instead of 28,
    for a simulation that treats foliage as soft and only wants wood to be
    solid.
    """
    xy, ground, heights, crown_radii, trunks = fields
    origin_x, origin_y, z_offset = origin

    sides = 5
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)

    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    offset = 0

    for index in np.flatnonzero(members):
        base_x = float(xy[index, 0]) - origin_x
        base_y = float(xy[index, 1]) - origin_y
        base_z = float(ground[index]) - z_offset
        height = float(heights[index])
        crown_r = float(crown_radii[index])
        trunk_h = float(trunks[index])

        # The same instance the drawn tree is, so the proxy lands on that tree
        # rather than near it. Matching it exactly is the whole job: a proxy
        # built from different numbers is a proxy for nothing.
        params = _tree_instance(xy[index, 0], xy[index, 1], height, trunk_h)
        spin = params["spin"]
        squash = params["squash"]
        fraction = TREE_TRUNK_FRACTIONS[params["trunk"]]
        crown_h = max(0.05, 1.0 - fraction) * height
        canopy_base = base_z + fraction * height
        # The unit shape's lean, in its own x, scaled by the crown radius and
        # turned with the tree.
        lean = _shape_lean(params["shape"]) * crown_r
        cos_s, sin_s = np.cos(spin), np.sin(spin)

        # Trunk. The drawn one has three rings -- flared feet, plain middle,
        # tapered top -- and the feet are the widest, so one prism at the flare
        # radius covers all three. Squashed sideways with the crown, so the
        # radius takes the wider of the two; the lean goes into the radius
        # instead of tilting the prism.
        # The top ring is pushed by the lean in the shape's own x, and by
        # four tenths of it in y, which the squash then scales.
        # And the drawn trunk is turned by its shape's own angle, not the
        # tree's, so its corners can fall anywhere round the prism: the prism
        # is sized to circumscribe the circle they lie in, not to pass through
        # them. A pentagon's sides sit at cos(36 deg) of its corner radius.
        trunk_r = (
            0.12 * 1.5 * crown_r * max(1.0, squash)
            + abs(lean) * (1.0 + 0.4 * squash)
            + 0.01
        ) / np.cos(np.pi / sides)
        cos_a = np.cos(angles + spin)
        sin_a = np.sin(angles + spin)
        rings = [
            np.column_stack([
                base_x + trunk_r * cos_a,
                base_y + trunk_r * sin_a,
                np.full(sides, z),
            ])
            for z in (base_z - 0.02 * height, canopy_base + 0.15 * crown_h)
        ]
        all_verts.append(np.vstack(rings))
        for side in range(sides):
            nxt = (side + 1) % sides
            all_faces.append(np.array([
                [offset + side, offset + nxt, offset + sides + nxt],
                [offset + side, offset + sides + nxt, offset + sides + side],
            ]))
        # Caps, so the prism is a solid rather than a pipe. A fan off the first
        # vertex is enough for a convex polygon.
        for ring, flip in ((0, True), (sides, False)):
            for side in range(1, sides - 1):
                fan = [offset + ring, offset + ring + side,
                       offset + ring + side + 1]
                all_faces.append(np.array([fan[::-1] if flip else fan]))
        offset += sides * 2

        if crowns:
            # Exactly the box the unit crown is fitted to, scaled and turned
            # as the instance is.
            box, box_faces = _box(
                base_x + lean * cos_s, base_y + lean * sin_s,
                canopy_base + crown_h * 0.5,
                crown_r * 2.0, crown_r * squash * 2.0, crown_h, spin=spin,
            )
            all_verts.append(box)
            all_faces.append(box_faces + offset)
            offset += len(box)

    if not all_verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.vstack(all_verts), np.vstack(all_faces)


def build_collision(scene: dict, work_dir: Path):
    """Physics proxies, named so a designer can set them up in one pass.

    Two objects, and a third for the layered style's guardrails, because only
    those earn their place. Everything
    else in the scene is already the right shape to collide with, and
    `reused_colliders` records which object to use instead -- a copy of a
    mesh that is already minimal is only a bigger file.

    No materials: this geometry is never drawn. In Unity the pass is select the
    Collision_* objects, add a Mesh Collider, untick Mesh Renderer.

    Returns `{object name: triangle count}` rather than the objects the other
    builders return, because the count is what the summary reports and reading
    it back off a Blender object is the one thing that cannot be exercised
    without Blender.
    """
    export_cfg = scene.get("export", {})
    if not bool(export_cfg.get("collision", False)):
        return {}

    built: dict[str, int] = {}

    def add(name: str, vertices, faces):
        n = len(faces)
        if not n:
            return
        build_mesh_object(
            name,
            vertices,
            np.asarray(faces).reshape(-1),
            np.arange(0, n * 3, 3),
            np.full(n, 3),
            np.zeros((n * 3, 2)),
            np.zeros(n),
            [],
            shade_smooth=False,
        )
        built[name] = n
        log(f"{name}: {n} triangles")

    # Barriers. The reason this layer exists: a fence is drawn 6 cm thick, and
    # at Unity's default 50 Hz discrete stepping a body doing 20 m/s crosses
    # 40 cm between steps and never touches it.
    barriers_file = scene.get("barriers", {}).get("file")
    if barriers_file and (work_dir / barriers_file).is_file():
        data = np.load(work_dir / barriers_file)
        if "collision_triangles" in data.files and len(data["collision_triangles"]):
            origin_x, origin_y = scene["origin_rd"]
            z_offset = float(scene["ground_z_offset_nap"])
            add(
                "Collision_Barriers",
                data["collision_vertices"]
                - np.array([origin_x, origin_y, z_offset]),
                data["collision_triangles"],
            )

    # The motorway's guardrails, in the layered style. The beam is 8 cm deep,
    # as easy to pass through between two steps as a fence; the proxy is a
    # block from the rail's face back over its posts, fattened as a fence is.
    rail_file = (scene.get("layered") or {}).get("guardrails")
    if rail_file and (work_dir / rail_file).is_file():
        data = np.load(work_dir / rail_file)
        if "collision_triangles" in data.files and len(data["collision_triangles"]):
            origin_x, origin_y = scene["origin_rd"]
            z_offset = float(scene["ground_z_offset_nap"])
            add(
                "Collision_Guardrails",
                data["collision_vertices"] - np.array([origin_x, origin_y, z_offset]),
                data["collision_triangles"],
            )

    # Trees. The drawn crown is two overlapping lobes on purpose, which is
    # concave and self-intersecting; the proxy is the ellipsoid they fill.
    tree_file = scene.get("trees", {}).get("file")
    if tree_file and (work_dir / tree_file).is_file():
        data = np.load(work_dir / tree_file)
        xy = data["xy"]
        if len(xy):
            fields = (xy, data["ground_z_nap"], data["height_m"],
                      data["crown_radius_m"], data["trunk_height_m"])
            origin = (*scene["origin_rd"], float(scene["ground_z_offset_nap"]))
            verts, faces = _collision_tree_mesh(
                np.ones(len(xy), dtype=bool),
                fields,
                origin,
                bool(export_cfg.get("collision_tree_crowns", True)),
            )
            add("Collision_Trees", verts, faces)

    if built:
        log(
            "collision: "
            + ", ".join(sorted(built))
            + "; everything else collides with its own mesh ("
            + ", ".join(sorted(reused_colliders())) + ")"
        )
    return built


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


# The FBX settings, in one place. The TerreinLab tools carry a copy so a
# re-export from an edited .blend matches; a test keeps the two equal.
FBX_SETTINGS = dict(
    use_selection=False,
    apply_unit_scale=True,
    # "FBX All": every object arrives in Unity at scale 1.
    apply_scale_options="FBX_SCALE_ALL",
    global_scale=1.0,
    axis_forward="-Z",
    axis_up="Y",
    # Not Apply Transform. It would put the axis conversion into the vertices
    # and leave every object unrotated -- except that it cannot rewrite a mesh
    # several objects share, and the trees are ten thousand instances of a
    # dozen meshes: measured, each tree came out at its Blender coordinates
    # in Unity's frame, 375 m below ground. The conversion stays on the root
    # objects as a -90 degree X rotation instead, and Unity's own "Bake Axis
    # Conversion" import option takes it off, instances included.
    bake_space_transform=False,
    # Empties carry the hierarchy: Roads, Buildings, Trees and the rest are
    # parents in Unity as they are in Blender.
    object_types={"MESH", "EMPTY"},
    # The triangulation modifiers are render-only, so the .blend keeps its
    # quads; export_fbx switches them on while it writes.
    use_mesh_modifiers=True,
    use_mesh_modifiers_render=True,
    # BAG id, build year and height per building; height per tree. Unity can
    # read them in an AssetPostprocessor.
    use_custom_props=True,
    mesh_smooth_type="FACE",
    use_tspace=True,
    path_mode="STRIP",
    embed_textures=False,
    bake_anim=False,
)


def export_fbx(out_path: Path, terrain: str | None = None) -> dict:
    """Write the scene to FBX for Unity.

    Blender is right-handed Z-up and Unity is left-handed Y-up. Exporting with
    forward -Z and up Y sends east to Unity's X, NAP height to Y and north to Z,
    and the handedness change cancels against the axis change, so the model is
    not mirrored.

    Texture paths are stripped to bare filenames because the images are written
    next to the FBX, which is where Unity looks for them.

    Returns the terrain's faces as written, `terrain` naming it, so a check
    can tell a triangulated export from one Unity will cut itself.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with render_modifiers():
        bpy.ops.export_scene.fbx(filepath=str(out_path), **FBX_SETTINGS)
        written = _faces_as_evaluated(terrain) if terrain else {}
    log(f"exported {out_path}")
    return written


def _faces_as_evaluated(name: str) -> dict:
    """Face counts of an object with its modifiers applied."""
    obj = bpy.context.scene.objects.get(name)
    if obj is None or obj.type != "MESH":
        return {}
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        totals = np.empty(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", totals)
    finally:
        evaluated.to_mesh_clear()
    return {
        "exported_faces": int(len(totals)),
        "exported_non_triangles": int((totals != 3).sum()),
    }


def save_blend(out_dir: Path, name: str = "model.blend") -> Path:
    """Save the scene as a .blend for editing, tools included.

    Texture paths are made relative, so the folder can be moved or zipped and
    the .blend still finds its images beside it. The TerreinLab tools go in as a
    text block to run from the Text Editor, and as a file next to the .blend
    to install once as an add-on. The text block is not marked to register
    itself on load: Blender stops every file that asks that with a security
    warning, which is what everyone opening a model met first.
    """
    tools = Path(__file__).with_name("maptile_tools.py")
    if tools.is_file():
        shutil.copyfile(tools, out_dir / tools.name)
        text = bpy.data.texts.load(str(out_dir / tools.name))
        text.name = tools.name
        text.use_module = False
    path = out_dir / name
    # No model.blend1 backup beside it: this is a fresh file every run.
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_mainfile(compress=True)
    log(f"saved {path}")
    return path


def write_web_view(work_dir: Path, out_dir: Path, blend: Path) -> dict:
    """The model for the page's 3D view, from the scene still open here.

    Written after the .blend is saved, and stamped with it, so the page knows
    this view shows that file. Best effort: the model is finished whatever
    happens here, and the page writes the view from the .blend itself when it
    finds none.
    """
    try:
        # Blender does not put a script's folder on the path; the pip module
        # does. A script beside this one is held to the same import rule.
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        import web_export

        return web_export.write(
            work_dir / web_export.FILE_NAME, out_dir, source=blend
        )
    except Exception as exc:  # noqa: BLE001 - the model itself is done
        log(
            f"WARNING: no 3D view written ({type(exc).__name__}: {exc}); the page "
            f"writes one from {blend.name} when the model is opened"
        )
        return {}


def copy_textures(
    scene: dict, work_dir: Path, out_dir: Path
) -> tuple[Path, list[tuple[Path, Path | None]], dict[str, Path]]:
    """Place the textures beside the FBX before the materials reference them."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def copy(name: str) -> Path:
        src = work_dir / name
        dst = out_dir / name
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        return dst

    aerial_src = work_dir / scene["aerial"]["file"]
    aerial_dst = out_dir / scene["export"]["aerial_name"]
    if aerial_src.resolve() != aerial_dst.resolve():
        shutil.copyfile(aerial_src, aerial_dst)

    normals = scene["facade"].get("normal_files") or [None] * len(
        scene["facade"]["files"]
    )
    facades = [
        (copy(name), copy(normal) if normal else None)
        for name, normal in zip(scene["facade"]["files"], normals)
    ]
    # Atlas pages of walls drawn for themselves (or wearing their photos),
    # each with its normal map where it has one.
    photo_files = scene["facade"].get("photo_files", [])
    photo_normals = scene["facade"].get("photo_normal_files") or [""] * len(photo_files)
    scene["_photo_pages"] = [copy(name) for name in photo_files]
    scene["_photo_normals"] = [copy(name) if name else None for name in photo_normals]

    extras: dict[str, Path] = {}
    for key, section in (
        ("tree", "trees"),
        ("water", "surfaces"),
        ("furniture", "furniture"),
        ("sign", "signs"),
        ("fence", "barriers"),
        ("traffic", "traffic"),
        ("vehicle", "vehicles"),
        ("rail", "rails"),
        ("structure", "structures"),
    ):
        name = scene.get(section, {}).get("texture")
        if name and (work_dir / name).is_file():
            extras[key] = copy(name)
    # Photographed paving for the layered ground's materials.
    paving = {}
    for material, entry in ((scene.get("layered") or {}).get("paving") or {}).items():
        colour = entry.get("colour")
        if not colour or not (work_dir / colour).is_file():
            continue
        normal = entry.get("normal")
        paving[material] = {
            **entry,
            "colour_path": copy(colour),
            "normal_path": copy(normal) if normal and (work_dir / normal).is_file() else None,
        }
    scene["_paving"] = paving
    # The lining of the passages under buildings is the tunnels' concrete.
    passage = scene.get("buildings", {}).get("passage_texture")
    if passage and (work_dir / passage).is_file():
        extras["passage"] = copy(passage)
    # The roof atlas pages, kept in order: a page's number is its material's.
    roof_names = (scene.get("roofs") or {}).get("textures") or []
    if roof_names and all((work_dir / name).is_file() for name in roof_names):
        for index, name in enumerate(roof_names):
            extras[f"roof_{index:02d}"] = copy(name)
    return aerial_dst, facades, extras


def main() -> int:
    work_dir, out_dir = parse_args(list(sys.argv))
    work_dir = work_dir.resolve()
    out_dir = out_dir.resolve()

    log(f"Blender {bpy.app.version_string} on {sys.platform}")
    if bpy.app.version < (3, 3):
        log(
            f"WARNING: Blender {bpy.app.version_string} is older than 3.3 and is "
            f"not supported; the mesh and export APIs differ"
        )

    scene_path = work_dir / "scene.json"
    if not scene_path.is_file():
        raise SystemExit(f"missing {scene_path}; run the Python stages first")
    scene = json.loads(scene_path.read_text(encoding="utf-8"))

    log(f"building scene {scene['name']!r}")
    reset_scene()

    aerial_texture, facade_textures, extra_textures = copy_textures(
        scene, work_dir, out_dir
    )
    scene["_out_dir"] = str(out_dir)

    # Ground-storey textures are written last, so they are the trailing entries.
    n_ground = int(scene["facade"].get("ground_variants", 0))
    wall_textures = facade_textures[: len(facade_textures) - n_ground] if n_ground else facade_textures
    ground_textures = facade_textures[len(facade_textures) - n_ground :] if n_ground else []

    aerial_material = make_textured_material("M_aerial", aerial_texture, roughness=0.9)
    # The roofs' own photo, one material per atlas page, named as
    # src/export.py names them in the metadata.
    roof_pages = sorted(k for k in extra_textures if k.startswith("roof_"))
    roof_names = (scene.get("roofs") or {}).get("materials") or []
    roof_materials = [
        make_textured_material(
            roof_names[i] if i < len(roof_names) else f"M_roof_{i:02d}",
            extra_textures[key],
            roughness=0.9,
        )
        for i, key in enumerate(roof_pages)
    ]
    facade_materials = [
        make_textured_material(
            # Named after the texture, so the slot says which era and which
            # look it is -- "M_facade_04_historic_1" rather than
            # "M_facade_04". With three looks an area carries seventeen wall
            # materials, and a designer reassigning one has to be able to tell
            # them apart in a list.
            "M_facade"
            if len(wall_textures) == 1
            else f"M_facade_{colour.stem.replace('facade_', '')}",
            colour,
            roughness=0.75,
            normal_path=normal,
        )
        for colour, normal in wall_textures
    ]
    ground_materials = [
        make_textured_material(
            f"M_facade_{colour.stem.replace('facade_', '')}",
            colour,
            roughness=0.6,
            normal_path=normal,
        )
        for colour, normal in ground_textures
    ]
    # One material per atlas page, not per building: a few draw calls for
    # every photographed wall in the area.
    photo_materials = [
        make_textured_material(f"M_{page.stem}", page, roughness=0.85, normal_path=normal)
        for page, normal in zip(
            scene.get("_photo_pages", []),
            scene.get("_photo_normals") or [None] * len(scene.get("_photo_pages", [])),
        )
    ]

    # Each layer its own collection in the .blend and its own parent in the
    # FBX, so Unity's hierarchy reads Roads > Road_Velperweg rather than a
    # flat list of two thousand names.
    layered = None
    if scene.get("style") == "layered" and scene.get("layered"):
        # The modellers' ground: the coarse terrain, and the roads, walkways
        # and grass as objects of their own lying on it.
        layered = build_layered(scene, work_dir, aerial_material)
    else:
        with _Layer("Terrain"):
            build_terrain(scene, work_dir, aerial_material)
        with _Layer("Roads", "Roads"):
            # Just above the terrain, one object per street, junction and
            # stretch of paving, each surface class its own material slot.
            build_roads(
                scene,
                work_dir,
                lambda name: make_textured_material(name, aerial_texture, roughness=0.85),
            )
    # Cast concrete: the bridges and tunnels, and the lining of the passages
    # cut under buildings. One texture, so one material.
    concrete = extra_textures.get("structure") or extra_textures.get("passage")
    structure_material = (
        make_textured_material("M_structure", concrete, roughness=0.8)
        if concrete is not None
        else None
    )

    roof_report: dict = {}
    with _Layer("Buildings", "Buildings"):
        build_buildings(
            scene, work_dir, facade_materials, aerial_material, ground_materials,
            photo_materials=photo_materials,
            passage_material=structure_material,
            roof_materials=roof_materials, report=roof_report,
        )
        build_landmarks(scene, work_dir, DOOR_OBJECTS)

    werf_entry = (scene.get("layered") or {}).get("werf") or {}
    if layered is not None and werf_entry.get("file") and (work_dir / werf_entry["file"]).is_file():
        prefix = str(scene["layered"].get("prefix") or "Area")
        with _Layer(f"{prefix}_Werven"):
            build_werf(scene, work_dir, out_dir, werf_entry, name=f"{prefix}_Werfmuren")

    if layered is not None and scene["layered"].get("water_surface", True):
        # The modellers' ground in flat colours, its water too: one object,
        # at the levels read from the survey plus any tide set in the config.
        # Move it up or down in Blender for another tide.
        prefix = str(scene["layered"].get("prefix") or "Area")
        # One object, so no empty to group it under (it would share its name).
        with _Layer(f"{prefix}_Water"):
            water = build_water(
                scene,
                work_dir,
                make_plain_material("Water", WATER_RGB, 0.08),
                name=f"{prefix}_Water",
                offset_m=float(scene["layered"].get("water_level_offset_m", 0.0)),
                file=str(scene["layered"].get("water_file") or "surfaces.npz"),
            )
            if water is not None:
                water["maptile_role"] = "water"
                layered["water_object"] = water.name
    if layered is not None and scene["layered"].get("harbour"):
        prefix = str(scene["layered"].get("prefix") or "Area")
        with _Layer(f"{prefix}_Haven", f"{prefix}_Haven"):
            layered["harbour_objects"] = build_harbour(scene, work_dir, prefix)
    if layered is None and "water" in extra_textures:
        # Water is the one smooth thing in the scene, so it gets a low
        # roughness while everything else stays matte.
        with _Layer("Water"):
            build_water(
                scene,
                work_dir,
                make_textured_material("M_water", extra_textures["water"], roughness=0.12),
            )

    if "tree" in extra_textures:
        with _Layer("Trees", "Trees"):
            build_trees(
                scene,
                work_dir,
                make_textured_material("M_tree", extra_textures["tree"], roughness=0.85),
            )

    if "furniture" in extra_textures:
        # One material for both: the atlas covers a brick wall and a wooden
        # bench alike, and sharing it keeps the whole streetscape to one draw.
        furniture_material = make_textured_material(
            "M_furniture", extra_textures["furniture"], roughness=0.55
        )
        with _Layer("Street furniture"):
            build_furniture(scene, work_dir, furniture_material)
        with _Layer("Barriers", "Barriers"):
            build_barriers(
                scene,
                work_dir,
                furniture_material,
                make_cutout_material("M_fence", extra_textures["fence"], roughness=0.6)
                if "fence" in extra_textures
                else None,
            )

    if "sign" in extra_textures:
        # Sign faces are retroreflective sheeting: smoother than the street
        # furniture, though nothing like glass.
        with _Layer("Traffic signs"):
            build_signs(
                scene,
                work_dir,
                make_cutout_material("M_signs", extra_textures["sign"], roughness=0.4),
            )

    if layered is not None and scene["layered"].get("guardrails"):
        # The motorway's guardrails: a barrier like the walls and fences, so
        # in their collection and under their parent.
        prefix = str(scene["layered"].get("prefix") or "Area")
        with _Layer("Barriers", "Barriers"):
            rail = build_guardrails(scene, work_dir, prefix)
            if rail is not None:
                layered["guardrail_object"] = rail.name
    if "traffic" in extra_textures:
        with _Layer("Traffic", "Traffic"):
            build_traffic(
                scene,
                work_dir,
                make_textured_material(
                    "M_traffic", extra_textures["traffic"], roughness=0.6
                ),
                make_cutout_material(
                    "M_traffic_symbols", extra_textures["traffic"], roughness=0.7
                ),
            )

    with _Layer("Landmarks", "Landmarks"):
        build_landmarks(scene, work_dir)


    if "vehicle" in extra_textures:
        # Car paint is the one glossy thing out here.
        with _Layer("Vehicles"):
            build_vehicles(
                scene,
                work_dir,
                make_textured_material(
                    "M_vehicle", extra_textures["vehicle"], roughness=0.35
                ),
            )

    if "rail" in extra_textures:
        with _Layer("Rail", "Rails"):
            build_rails(
                scene,
                work_dir,
                make_textured_material("M_rail", extra_textures["rail"], roughness=0.7),
            )

    if (scene.get("platforms") or {}).get("file"):
        with _Layer("Perrons", "Perrons"):
            build_platforms(scene, work_dir)

    if "structure" in extra_textures:
        with _Layer("Structures", "Structures"):
            build_structures(scene, work_dir, structure_material)

    # The furniture and vehicle atlases as steel, paint, wood and glass, once
    # everything that draws with them is built.
    apply_kit_materials(scene, work_dir, out_dir)

    # After everything visible, because the proxies are built from the same
    # intermediates and the log reads better with them at the end.
    with _Layer("Collision", "Collision"):
        collision = build_collision(scene, work_dir)
    # Present in the file and in the FBX, but out of the way while editing.
    layer = bpy.context.view_layer.layer_collection.children.get("Collision")
    if layer is not None:
        layer.hide_viewport = True

    # Report the scene bounds so a coordinate or scale error shows up in the log
    # rather than only in Unity.
    xs, ys, zs = [], [], []
    for obj in bpy.context.scene.objects:
        for corner in obj.bound_box:
            world = obj.matrix_world @ __import__("mathutils").Vector(corner)
            xs.append(world.x)
            ys.append(world.y)
            zs.append(world.z)
    log(
        f"scene bounds X [{min(xs):.1f}, {max(xs):.1f}] "
        f"Y [{min(ys):.1f}, {max(ys):.1f}] Z [{min(zs):.1f}, {max(zs):.1f}]"
    )

    terrain_name = layered["terrain"] if layered else "Terrain"
    written = export_fbx(out_dir / scene["export"]["fbx_name"], terrain_name)
    write_material_list(out_dir)
    ground_names = [terrain_name] + (list(layered["objects"]) if layered else [])
    blend = save_blend(out_dir, scene["export"].get("blend_name", "model.blend"))
    web_view = write_web_view(work_dir, out_dir, blend)

    summary = {
        "fbx": scene["export"]["fbx_name"],
        "blend": blend.name,
        # The page's 3D view: what was written, or nothing if it failed.
        "web_view": web_view,
        "layers": {
            collection.name: len(collection.all_objects)
            for collection in bpy.context.scene.collection.children
        },
        "bounds_local": {
            "x": [min(xs), max(xs)],
            "y": [min(ys), max(ys)],
            "z": [min(zs), max(zs)],
        },
        "objects": [obj.name for obj in bpy.context.scene.objects],
        "materials": [m.name for m in bpy.data.materials],
        # Where the roofs ended up: on the atlas or on the aerial. Read back
        # by the checks, which otherwise only know what was planned.
        "roofs": roof_report,
        "collision": {
            "objects": collision,
            # The layers with no proxy, and which object to collide with
            # instead. Without this a designer has to guess from 25 names.
            "reuses_its_own_mesh": reused_colliders(),
            "note": (
                "Add a Mesh Collider to each Collision_* object and untick its "
                "Mesh Renderer. Barrier proxies are fattened so a body cannot "
                "tunnel through a 6 cm fence at Unity's default 50 Hz discrete "
                "stepping; above about 15 m/s set the moving body's Collision "
                "Detection to Continuous Dynamic as well."
            ),
        }
        if collision
        else {},
        # What the terrain actually came out as. Every check upstream reads the
        # mesh the Python stages built in memory, which says nothing about what
        # this script drew: a scene.json missing its mesh_file shipped the
        # plain grid for weeks with every terrain check passing.
        "terrain": {**_terrain_summary(ground_names), **written},
    }
    if layered:
        summary["layered"] = {**layered, **_layered_summary(layered)}
    (work_dir / "blender_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    log("done")
    return 0


ERROR_FILE = "blender_error.txt"


def _run() -> int:
    """Run main and record any failure where the orchestrator can find it.

    Blender in background mode exits 0 even when the script it was given raises,
    so a traceback here would otherwise scroll past and the run would look like
    it succeeded until the FBX turned out to be missing. The traceback is
    written next to the intermediates so the orchestrator can quote it.
    """
    import traceback

    try:
        return main()
    except SystemExit:
        raise
    except BaseException:
        detail = traceback.format_exc()
        print("[blender] FAILED\n" + detail, file=sys.stderr, flush=True)
        try:
            work_dir, _ = parse_args(list(sys.argv))
            work_dir.mkdir(parents=True, exist_ok=True)
            (work_dir / ERROR_FILE).write_text(
                f"Blender {bpy.app.version_string} on {sys.platform}\n\n{detail}",
                encoding="utf-8",
            )
        except Exception:  # noqa: BLE001 - the original error is what matters
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(_run())
