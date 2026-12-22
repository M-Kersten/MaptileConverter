"""Materials: the node materials the builders draw with, the rows of the
material table (`src/materials.py`) as materials, and the physical materials
the furniture atlas becomes, with the list beside the FBX that Unity reads
them from.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import bpy
import numpy as np

from scene.common import log
from src.materials import linear_to_srgb, material as table_row, srgb8, srgb_to_linear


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


def aerial_material(scene: dict, out_dir: Path):
    """The aerial photo, `M_aerial`, from its copy beside the FBX: the ground
    no layer covers wears it, and the roofs the roof atlas does not hold.
    Made once, by whichever builder needs it first."""
    existing = bpy.data.materials.get("M_aerial")
    if existing is not None:
        return existing
    return make_textured_material(
        "M_aerial", out_dir / scene["export"]["aerial_name"], roughness=0.9
    )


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


def table_material(name: str):
    """The material of a row of the material table, in its flat look, made once.

    An untextured Principled BSDF: a kerb is grey concrete, not photo. A
    material of that name made already -- the ground's photographed paving,
    which a tunnel's road and a platform share -- is that one. A name that is
    not a row is an error.
    """
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    row = table_row(name)
    material = new_node_material(name)
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*row.rgb, 1.0)
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = row.roughness
    material.diffuse_color = (*row.rgb, 1.0)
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
    for a surface with no texture -- glass, water. A drawn sheet, the shops'
    names, has a colour map only.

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
    tint = tuple(srgb_to_linear(c) for c in srgb)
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
        spec["base_map"] = maps["colour"].name

    if maps and maps.get("normal"):
        normal = _image_node(nodes, maps["normal"], data=True, location=(-700, -320))
        normal_map = nodes.new("ShaderNodeNormalMap")
        normal_map.location = (-380, -320)
        links.new(normal.outputs["Color"], normal_map.inputs["Color"])
        links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])
        spec["normal_map"] = maps["normal"].name

    if maps and maps.get("mask"):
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
        spec["mask_map"] = maps["mask"].name

    MATERIAL_SPECS[name] = spec
    return material


def apply_kit_materials(scene: dict, work_dir: Path, out_dir: Path) -> dict:
    """Swap the furniture atlas for physical materials, face by face.

    The builders point every face's UVs at the middle of one atlas patch.
    That patch says what the face is -- metal, wood, red paint -- so the
    patch nearest a face's UV picks its surface, and the face gets that
    surface's material and UVs boxed out of its own position in metres,
    sampling the texture at its real size. The builders need not know:
    anything drawn with the atlas is converted, the barriers included.

    Box UVs: each face is projected along the axis its normal points most
    along. Kit pieces are boxes and bars, so that is a face's own plane.
    """
    kit = scene.get("kit") or {}
    sets = kit.get("sets") or {}
    atlases = {
        name: table
        for name, table in (kit.get("atlases") or {}).items()
        if table and bpy.data.materials.get(name) is not None
    }
    if not atlases:
        return {}
    prefix = str(kit.get("material_prefix") or "M_kit_")

    def row_of(surface: str):
        try:
            return table_row(f"{prefix}{surface}")
        except KeyError:
            return None

    rows = {surface: row_of(surface) for table in atlases.values() for surface in table}
    surfaces = {surface: row for surface, row in rows.items() if row is not None}
    made: dict[str, object] = {}

    def material_for(surface: str):
        if surface not in made:
            row = surfaces[surface]
            maps = None
            if row.texture in sets:
                maps = {}
                for key in ("colour", "normal", "mask"):
                    file = sets[row.texture][key]
                    source, target = work_dir / file, out_dir / file
                    if source.is_file() and source.resolve() != target.resolve():
                        shutil.copyfile(source, target)
                    maps[key] = target
                if not all(path.is_file() for path in maps.values()):
                    maps = None
            # A photograph keeps its own colour unless it is a neutral grain.
            colour = srgb8(row.rgb) if row.texture is None or row.neutral else (255, 255, 255)
            made[surface] = make_pbr_material(
                row.name, colour, float(row.metallic), float(row.smoothness), maps,
            )
        return made[surface]

    def tile_of(surface: str) -> float:
        texture = surfaces[surface].texture
        return float(sets[texture]["tile_m"]) if texture in sets else 1.0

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
                    # A patch with no row keeps its flat atlas colour.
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
        return {"base_color": [round(linear_to_srgb(c), 4) for c in colour],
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
        spec["base_color"] = [round(linear_to_srgb(c), 4) for c in colour]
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
            spec["emission"] = [round(linear_to_srgb(c) * float(strength.default_value), 4) for c in rgb]
    return spec


def write_material_list(out_dir: Path) -> Path:
    """materials.json: every material in the scene as Unity's Lit shader should have it.

    The FBX carries a colour map, a normal map and a diffuse colour, and
    loses the rest on the way: the metal and smoothness maps, the tint over a
    colour map, alpha clipping, two-sided faces. Unity's importer
    (TerreinLabMaterials.cs) reads this file and sets them.
    """
    used: dict[str, object] = {}
    # Evaluated as well: the curb generator puts the kerb's material on the
    # faces it builds, and no slot of the outline it builds them from has it.
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        for owner in (obj, obj.evaluated_get(depsgraph)):
            for slot in owner.material_slots:
                if slot.material is not None:
                    used[slot.material.name] = slot.material.original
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
