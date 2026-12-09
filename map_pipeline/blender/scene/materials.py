"""The scene's materials: the table's flat ones, and the textured ones of today
that their packages are still to replace (docs/PLAN.md, 4.1)."""

from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np

# The material table is src/materials.py. It holds nothing outside the
# standard library, so Blender's own Python reads it as well as the pip
# module's: map_pipeline/ goes on the path right after the scene's folder.
sys.path.insert(1, str(Path(__file__).resolve().parents[2]))
from src.materials import MATERIALS  # noqa: E402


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


def flat_material(name: str):
    """The material `name` as the table's row draws it in Blender, made once.

    Its colour and roughness; a cutout (a mesh fence, a railing) at half
    opacity, since its pattern lives only in the library. Every flat material
    in the scene comes from here, so a name is one look in the whole model.
    A name the table does not hold stops the build.
    """
    material = bpy.data.materials.get(name)
    if material is not None:
        return material
    row = MATERIALS.get(name)
    if row is None:
        raise LookupError(f"no material {name!r} in the table, src/materials.py")
    alpha = 0.5 if row.kind == "cutout" else 1.0
    material = new_node_material(name)
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*row.rgb, 1.0)
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = row.roughness
        if alpha < 1.0 and "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = alpha
    material.diffuse_color = (*row.rgb, alpha)
    if alpha < 1.0:
        # Blended rather than dithered, in EEVEE as it is now and as it was.
        for attribute, value in (("surface_render_method", "BLENDED"),
                                 ("blend_method", "BLEND")):
            if hasattr(material, attribute):
                setattr(material, attribute, value)
                break
    return material


def materials_on_faces() -> list[str]:
    """The names of the materials the model's faces carry, sorted.

    Read off every mesh as evaluated, modifiers and all, because that is what
    the FBX gets: the kerbs exist only as the curb generator's output, and
    their material is in no slot of the walkway they are built on. A slot no
    face uses does not count.
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    used = set()
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        mesh = obj.evaluated_get(depsgraph).data
        slots = np.zeros(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("material_index", slots)
        for slot in np.unique(slots).tolist():
            if slot < len(mesh.materials) and mesh.materials[slot] is not None:
                used.add(mesh.materials[slot].name)
    return sorted(used)
