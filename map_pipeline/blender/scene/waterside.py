"""The waterside: the water, the walls of the werven and the harbour.

main.py calls `add_waterside` (through `scene.ground`), after the buildings,
as they have always come in the file: it places its textures beside the FBX
and makes its own materials.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import bpy
import numpy as np

from scene.common import _Layer, build_mesh_object, log
from scene.materials import make_textured_material, table_material
from scene.structures import _face_uv


# The harbour's objects, by kind as harbour.npz numbers them: Dutch names as
# the modellers name theirs, and a plain material each. Cranes and containers
# are painted, each in one of the paints harbour.npz names.
HARBOUR_OBJECTS = {
    "quay": "Kademuren", "jetty": "Steigers", "pontoon": "Pontons",
    "mooring_post": "Meerpalen", "catwalk": "Loopbruggen", "fender": "Remmingswerk",
    "railing": "Leuningen", "pile": "Steigerpalen", "bollard": "Bolders",
    "ladder": "Kadetrappen", "crane_rail": "Kraanbanen", "crane": "Kranen",
    "container": "Containers",
}
HARBOUR_MATERIALS = {
    "quay": "Beton", "jetty": "Hout", "pontoon": "Ponton", "mooring_post": "Meerpaal",
    "catwalk": "Beton", "fender": "Hout", "railing": "Staal", "pile": "Meerpaal",
    "bollard": "Gietijzer", "ladder": "Staal", "crane_rail": "Staal", "crane": "Staal",
    "container": "Container_Grijs",
}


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
        word = HARBOUR_OBJECTS[kind]
        # Slot 0 is the kind's own material; each paint used gets the next.
        slots = [HARBOUR_MATERIALS[kind]]
        painted = paints[kinds == k]
        slot_of = np.zeros(len(sel), dtype=np.int64)
        for paint in np.unique(painted[painted >= 0]):
            slot_of[painted == paint] = len(slots)
            slots.append(paint_names[paint])
        materials = [table_material(name) for name in slots]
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
        material = table_material("M_werfmuur")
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


def build_water(scene: dict, work_dir: Path, material, name: str, file: str,
                offset_m: float = 0.0):
    """Flat surfaces over the BGT water outlines, one level per body.

    The outlines were triangulated upstream, where the triangulation library
    lives. This script only gets what Blender itself bundles. `offset_m`
    raises or lowers every level: a tide.
    """
    data = np.load(work_dir / file) if (work_dir / file).is_file() else None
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


def add_waterside(scene: dict, work_dir: Path, out_dir: Path) -> dict:
    """The walls of the werven, the water and the harbour, each in a layer of
    its own, after the buildings as they have always come in the file.
    Returns what they add to the ground's block of the summary."""
    layered: dict = {}
    werf_entry = scene["layered"].get("werf") or {}
    if werf_entry.get("file") and (work_dir / werf_entry["file"]).is_file():
        prefix = str(scene["layered"].get("prefix") or "Area")
        with _Layer(f"{prefix}_Werven"):
            build_werf(scene, work_dir, out_dir, werf_entry, name=f"{prefix}_Werfmuren")

    if scene["layered"].get("water_surface", True):
        # The modellers' ground in flat colours, its water too: one object,
        # at the levels read from the survey plus any tide set in the config.
        # Move it up or down in Blender for another tide.
        prefix = str(scene["layered"].get("prefix") or "Area")
        # One object, so no empty to group it under (it would share its name).
        with _Layer(f"{prefix}_Water"):
            water = build_water(
                scene,
                work_dir,
                table_material("Water"),
                name=f"{prefix}_Water",
                file=str(scene["layered"].get("water_file") or "surfaces.npz"),
                offset_m=float(scene["layered"].get("water_level_offset_m", 0.0)),
            )
            if water is not None:
                water["maptile_role"] = "water"
                layered["water_object"] = water.name
    if scene["layered"].get("harbour"):
        prefix = str(scene["layered"].get("prefix") or "Area")
        with _Layer(f"{prefix}_Haven", f"{prefix}_Haven"):
            layered["harbour_objects"] = build_harbour(scene, work_dir, prefix)
    return layered
