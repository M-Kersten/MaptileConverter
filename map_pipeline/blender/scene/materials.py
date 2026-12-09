"""The materials: the table's flat colours, and the atlases and the photo,
all Principled BSDF.
"""

from __future__ import annotations

from pathlib import Path

import bpy

from src.materials import material as table_row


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

    Made once per name and shared, as `table_material` is: the furniture and
    the barriers both wear the furniture atlas.
    """
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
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
    """The photo, `M_aerial`, from its copy beside the FBX: one material per
    area, on the ground that no layer covers and on the roofs."""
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
    """The material called `name` in the material table, as its flat colour.

    Every material from the table is made here, once, and shared: the ground,
    the harbour and the bridges all ask for Beton. A cutout (a mesh fence, a
    railing) is its colour at half opacity; its pattern is only in the library.
    """
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    row = table_row(name)
    alpha = 0.5 if row.kind == "cutout" else 1.0
    material = new_node_material(name)
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*row.rgb, 1.0)
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = row.roughness
        if alpha < 1.0 and "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = alpha
    if alpha < 1.0:
        # Blender 4.2 renamed the switch for blending.
        if hasattr(material, "surface_render_method"):
            material.surface_render_method = "BLENDED"
        else:
            material.blend_method = "BLEND"
    material.diffuse_color = (*row.rgb, alpha)
    return material
