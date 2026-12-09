"""Look at a built model.blend from where a person would stand.

A development tool: it is not part of the product, the pipeline never calls it
and nothing in the output depends on it. It exists so that whoever changes the
pipeline (a person, or an agent on a machine without Unity) can see the result
at eye level before the model goes to Unity.

    .venv/bin/python tools/review_render.py \\
        --blend output/<area>/model.blend --out work/_review/<label>/<area> \\
        --library library --board work/_review/<label>/board_<area>.jpg

Cycles on the CPU under a physical sky: it needs no display and no GPU, which
the Workbench preview does. Views:

  street_N    1.7 m above a road, looking along it
  facade_N    the same spot, turned to the nearest wall
  drone       45 m up, looking 25 degrees down at the middle
  overview    from a corner, high

The street views stand at the model's review spots, the eye-level cameras that
metadata.json beside the .blend lists (docs/PLAN.md, 4.6), so the pictures lie
beside Unity's from the same spots. For a model without them the tool picks
its own (--street of them): on a road with walls close on both sides and a long
view ahead, looking down the longest free direction. --at="x,y;x,y" stands at
given positions instead, 1.7 m above what is there (with the "=", or a first x
below zero reads as an option); views.json beside the pictures records where
each camera stood, so a later run can stand where this one did.

--library <dir> dresses the scene in memory before it renders, with the
library that tools/build_library.py writes, so the pictures show the materials
Unity will show (`dress` says what changes). The .blend is never saved.

--board <file.jpg> tiles the pictures of --out into one captioned JPEG. With
--before <dir>, the folder of an earlier set, each of its views stands beside
the same view of this one. Without --blend nothing is rendered: the tool only
makes the board.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

try:
    import bpy
    from mathutils import Vector
except ImportError:  # the board and the arithmetic the tests check need no Blender
    bpy = Vector = None

ROAD_WORDS = ("wegen", "snelweg", "road_", "junction_", "lanes_", "paving", "path_", "paths_")
EYE_M = 1.7
# How much a camera looks up, per metre ahead: a street view barely, a facade
# view enough to show the eaves.
STREET_RISE, FACADE_RISE = 0.03, 0.18

# ---------------------------------------------------------------------------
# Review spots
# ---------------------------------------------------------------------------


def review_spots(metadata: Path) -> list[dict]:
    """The model's review spots as `{x, y, z, yaw}` floats; none when
    metadata.json lists none (package C writes them, docs/PLAN.md 4.6)."""
    if not metadata.is_file():
        return []
    spots = json.loads(metadata.read_text(encoding="utf-8")).get("review_spots") or []
    try:
        return [{key: float(spot[key]) for key in ("x", "y", "z", "yaw")} for spot in spots]
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"{metadata}: review_spots is not a list of {{x, y, z, yaw}} ({exc!r})")


def spot_view(spot: dict) -> tuple[tuple[float, float, float], float]:
    """Where a review spot's camera stands in the .blend, and its heading.

    A spot is in Unity's frame: x east, y up, z north, and yaw degrees
    clockwise from north. The .blend is x east, y north, z up, and a heading
    here is degrees counter-clockwise from east.
    """
    return (spot["x"], spot["z"], spot["y"]), (90.0 - spot["yaw"]) % 360.0


def look_at(eye, heading_deg: float, rise: float) -> tuple[float, float, float]:
    """A point a camera at `eye` looks at: along the heading, `rise` up per metre."""
    angle = math.radians(heading_deg)
    return (eye[0] + math.cos(angle), eye[1] + math.sin(angle), eye[2] + rise)


# ---------------------------------------------------------------------------
# The library
# ---------------------------------------------------------------------------

# A textured material is dressed on an object only where the object's UVs
# show its set at the true size: on SCALE_SHARE of the area of its faces, one
# UV unit must cover the same metres in every direction, give or take
# SCALE_TOLERANCE. A projection from above passes on ground up to 37 degrees
# steep (cos 37 = 0.8) and fails on a wall, where it shrinks to a line.
SCALE_TOLERANCE = 0.2
SCALE_SHARE = 0.9

# What the library's mask feeds (docs/PLAN.md, 4.2: R metallic, G occlusion,
# B 0, A smoothness): the Principled input, the channel, and whether the input
# is one minus the channel.
MASK_INPUTS = (("Metallic", 0, False), ("Roughness", 3, True))

# The IOR of a plain row of these kinds; the Principled BSDF's own otherwise.
IOR = {"water": 1.33, "glass": 1.5}


def uv_scale(corners, uvs, tolerance: float = SCALE_TOLERANCE) -> tuple[float, float]:
    """Metres one UV unit covers on these triangles, and the share of their
    area where it covers that in every direction.

    `corners` is (T, 3, 3) in metres, `uvs` (T, 3, 2). On each triangle the UV
    is a linear map of the surface; its two singular values are the UV units
    per metre along the most and the least stretched direction. The larger
    holds on a slope too (along the contour), so its median over the area is
    the scale. A triangle counts where both values are within `tolerance` of
    the scale. Returns (0, 0) where the UVs give no scale.
    """
    p = np.asarray(corners, dtype=np.float64)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    normal = np.cross(e1, e2)
    area = np.linalg.norm(normal, axis=1) / 2.0
    keep = area > 1e-9
    if not keep.any():
        return 0.0, 0.0
    e1, e2, normal, area = e1[keep], e2[keep], normal[keep], area[keep]
    q = np.asarray(uvs, dtype=np.float64)[keep]
    # Each triangle in its own plane: x along its first edge, y across it.
    x = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    y = np.cross(normal / (2.0 * area)[:, None], x)
    surface = np.stack([np.stack([(e1 * x).sum(1), (e2 * x).sum(1)], 1),
                        np.stack([(e1 * y).sum(1), (e2 * y).sum(1)], 1)], 1)
    uv = np.stack([q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]], 2)
    stretch = np.linalg.svd(uv @ np.linalg.inv(surface), compute_uv=False)
    order = np.argsort(stretch[:, 0])
    cumulative = np.cumsum(area[order])
    scale = stretch[order[np.searchsorted(cumulative, cumulative[-1] / 2.0)], 0]
    if scale <= 0.0:
        return 0.0, 0.0
    fits = (np.abs(stretch / scale - 1.0) <= tolerance).all(axis=1)
    return float(1.0 / scale), float(area[fits].sum() / area.sum())


def load_library(folder: Path) -> dict[str, dict]:
    """The rows of the library's materials.json by name, with their files as
    absolute paths."""
    path = folder / "materials.json"
    if not path.is_file():
        raise SystemExit(f"{path} is missing: build the library with tools/build_library.py")
    rows = {}
    for row in json.loads(path.read_text(encoding="utf-8"))["materials"]:
        for key in ("albedo", "normal", "mask"):
            if row[key]:
                row[key] = (folder / row[key]).resolve()
                if not row[key].is_file():
                    raise SystemExit(f"{row[key]} is missing: rebuild the library")
        rows[row["name"]] = row
    return rows


def dress(library: dict) -> list[str]:
    """Swap, in memory, each library material on the model's faces for its
    library look. Returns what changed and what did not, a line a material.

    Per object and material, on the faces as rendered: modifiers applied, as
    the curb generator builds the kerbs and writes the walkways' UVs. A plain
    row is dressed wherever it is. A textured row is dressed where `uv_scale`
    finds the UVs at one scale, so its set repeats every `size_m` metres; on
    other objects its flat colour stays. A material outside the library -- the
    photo, the painted facades, the other textured ones of before -- stays as
    it is.
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    swaps, verdicts, outside = [], {}, Counter()
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        for name, corners, uvs in faces_by_material(obj, depsgraph):
            row = library.get(name)
            if row is None:
                outside[name] += 1
                continue
            if row["texture"]:
                metres, share = uv_scale(corners, uvs) if uvs is not None else (0.0, 0.0)
                metres = float(f"{metres:.4g}")
                how = f"{metres:g} m per UV unit on {share:.0%} of it"
                new = textured_material(row, metres) if share >= SCALE_SHARE else None
            else:
                new, how = plain_material(row), "plain"
            verdicts.setdefault(name, []).append((obj.name, new is not None, how))
            if new is not None:
                swaps.append((obj, bpy.data.materials[name], new))
    for obj, old, new in swaps:
        swap_material(obj, old, new)

    lines = []
    for name, entries in verdicts.items():
        for dressed, word in ((True, "dressed"), (False, "left")):
            mine = [f"{obj} ({how})" for obj, ok, how in entries if ok == dressed]
            if mine:
                lines.append(f"{word} {name} on {len(mine)} object{'s' if len(mine) > 1 else ''}"
                             f": {'; '.join(mine)}")
    if any(not ok for entries in verdicts.values() for _, ok, _ in entries):
        lines.append(f"left: the UVs are at one scale, within {SCALE_TOLERANCE:.0%}, "
                     f"on less than {SCALE_SHARE:.0%} of the faces")
    if outside:
        lines.append("not in the library, as they were: "
                     + ", ".join(f"{name} on {n}" for name, n in sorted(outside.items())))
    # What renders now: each dressed material on the faces it was meant for.
    depsgraph = bpy.context.evaluated_depsgraph_get()
    rendered = {}
    for obj, old, new in swaps:
        if obj.name not in rendered:
            rendered[obj.name] = {name for name, _, _ in faces_by_material(obj, depsgraph)}
        if new.name not in rendered[obj.name]:
            lines.append(f"WARNING: {new.name} is not on the faces of {obj.name}")
    return lines


def faces_by_material(obj, depsgraph) -> list:
    """Per material on the object's faces as rendered: its name, the corners
    of its triangles in metres and their UVs (None without a UV map)."""
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        count = len(mesh.loop_triangles)
        loops, slots = np.zeros(count * 3, np.int32), np.zeros(count, np.int32)
        mesh.loop_triangles.foreach_get("loops", loops)
        mesh.loop_triangles.foreach_get("material_index", slots)
        vertex = np.zeros(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", vertex)
        points = np.zeros(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", points)
        matrix = np.array(evaluated.matrix_world)
        points = points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        layer = next((layer for layer in mesh.uv_layers if layer.active_render), None)
        uv = None
        if layer is not None:
            uv = np.zeros(len(mesh.loops) * 2, np.float32)
            layer.data.foreach_get("uv", uv)
            uv = uv.reshape(-1, 2)
        loops = loops.reshape(-1, 3)
        found = {}
        for slot in np.unique(slots).tolist():
            if slot < len(mesh.materials) and mesh.materials[slot] is not None:
                found.setdefault(mesh.materials[slot].name, []).append(loops[slots == slot])
        return [
            (name, points[vertex[mine]], None if uv is None else uv[mine])
            for name, mine in ((name, np.concatenate(parts)) for name, parts in found.items())
        ]
    finally:
        evaluated.to_mesh_clear()


def swap_material(obj, old, new) -> None:
    """`new` wherever `old` is on `obj`: its slots, and the material inputs of
    its geometry-nodes modifiers (the kerbs take theirs from one)."""
    if obj.data.users > 1:
        obj.data = obj.data.copy()  # its own mesh, so the swap stays on it
    for slot in obj.material_slots:
        if slot.material == old:
            slot.material = new
    for modifier in obj.modifiers:
        if modifier.type != "NODES" or modifier.node_group is None:
            continue
        for item in modifier.node_group.interface.items_tree:
            if getattr(item, "socket_type", "") == "NodeSocketMaterial" and item.in_out == "INPUT":
                value = getattr(modifier.properties.inputs, item.identifier)
                if value.value == old:
                    value.value = new


def plain_material(row: dict):
    """A plain row's look: its colour, its metallic, and 1 - smoothness as
    roughness.

    Glass and water stay opaque, dark and smooth, each with its IOR: nothing
    lies behind a pane (no rooms) or under the water (no volume), so a
    see-through surface would show the inside of a shell or the photo on the
    bed. Unity's library makes glass dark, smooth and opaque as well.
    """
    name = f"{row['name']} (library)"
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)  # with a Principled BSDF, in Blender 5
        bsdf = material.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*row["rgb"], 1.0)
        bsdf.inputs["Metallic"].default_value = row["metallic"]
        bsdf.inputs["Roughness"].default_value = 1.0 - row["smoothness"]
        if row["kind"] in IOR:
            bsdf.inputs["IOR"].default_value = IOR[row["kind"]]
    return material


def textured_material(row: dict, metres_per_uv: float):
    """A textured row on UVs of `metres_per_uv` metres a unit.

    The set repeats every `size_m` metres. The albedo times the tint is the
    base colour, unclamped; the normal map (OpenGL) goes through a normal-map
    node; the mask feeds what MASK_INPUTS says; a cutout takes its alpha from
    the albedo.
    """
    name = f"{row['name']} (library, {metres_per_uv:g} m per UV unit)"
    material = bpy.data.materials.get(name)
    if material is not None:
        return material
    material = bpy.data.materials.new(name)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = nodes["Principled BSDF"]
    repeat = nodes.new("ShaderNodeVectorMath")
    repeat.operation = "SCALE"
    repeat.inputs["Scale"].default_value = metres_per_uv / row["size_m"]
    links.new(nodes.new("ShaderNodeUVMap").outputs["UV"], repeat.inputs[0])  # the render UV

    def image(key: str, colorspace: str):
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(row[key]), check_existing=True)
        node.image.colorspace_settings.name = colorspace
        links.new(repeat.outputs["Vector"], node.inputs["Vector"])
        return node

    albedo = image("albedo", "sRGB")
    tint = nodes.new("ShaderNodeVectorMath")
    tint.operation = "MULTIPLY"
    tint.inputs[1].default_value = row["tint"]
    links.new(albedo.outputs["Color"], tint.inputs[0])
    links.new(tint.outputs["Vector"], bsdf.inputs["Base Color"])
    if row["kind"] == "cutout":
        links.new(albedo.outputs["Alpha"], bsdf.inputs["Alpha"])
    normal = nodes.new("ShaderNodeNormalMap")
    normal.space, normal.convention = "TANGENT", "OPENGL"
    links.new(image("normal", "Non-Color").outputs["Color"], normal.inputs["Color"])
    links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
    mask = image("mask", "Non-Color")
    mask.image.alpha_mode = "CHANNEL_PACKED"  # or Blender multiplies R, G, B by A
    channels = nodes.new("ShaderNodeSeparateColor")
    links.new(mask.outputs["Color"], channels.inputs["Color"])
    for socket, channel, inverted in MASK_INPUTS:
        value = mask.outputs["Alpha"] if channel == 3 else channels.outputs[channel]
        if inverted:
            flip = nodes.new("ShaderNodeMath")
            flip.operation = "SUBTRACT"
            flip.inputs[0].default_value = 1.0
            links.new(value, flip.inputs[1])
            value = flip.outputs["Value"]
        links.new(value, bsdf.inputs[socket])
    return material


# ---------------------------------------------------------------------------
# The board
# ---------------------------------------------------------------------------

TILE_W, TILE_H, CAPTION_H, TITLE_H = 800, 450, 34, 60
VIEW_GROUPS = ("street", "facade", "drone", "overview")


def view_key(name: str):
    """Board order: street views, facade views, drone, overview, the rest;
    numbered views by number."""
    stem, _, number = name.rpartition("_")
    group, n = (stem, int(number)) if number.isdigit() else (name, 0)
    return (VIEW_GROUPS.index(group) if group in VIEW_GROUPS else len(VIEW_GROUPS), group, n)


def board_rows(sets: list[Path]) -> list[list[tuple]]:
    """The board as rows of (picture or None, caption).

    One set: its views four to a row. Two: a row per view, the earlier set's
    picture on the left. A caption names the area, the label and the view,
    read off a folder laid out as work/_review/<label>/<area>.
    """
    pictures = [{path.stem: path for path in folder.glob("*.png")} for folder in sets]
    names = sorted(set().union(*pictures), key=view_key)
    rows = [[(have.get(name), f"{folder.name} · {folder.parent.name} · {name}")
             for folder, have in zip(sets, pictures)] for name in names]
    if len(sets) > 1:
        return rows
    return [[row[0] for row in rows[i:i + 4]] for i in range(0, len(rows), 4)]


def write_board(path: Path, sets: list[Path]) -> tuple[int, int]:
    """Tile the pictures of `sets` (see `board_rows`) into one JPEG; returns
    its size."""
    from PIL import Image, ImageDraw, ImageFont

    rows = board_rows(sets)
    if not rows:
        raise SystemExit(f"no pictures in {', '.join(map(str, sets))}")
    columns = max(len(row) for row in rows)
    board = Image.new("RGB", (columns * TILE_W, TITLE_H + len(rows) * (TILE_H + CAPTION_H)),
                      (24, 24, 24))
    draw = ImageDraw.Draw(board)
    title = f"{sets[-1].name}: " + " beside ".join(folder.parent.name for folder in sets)
    draw.text((16, 14), title, font=ImageFont.load_default(30), fill=(240, 240, 240))
    font = ImageFont.load_default(22)
    for r, row in enumerate(rows):
        y = TITLE_H + r * (TILE_H + CAPTION_H)
        for c, (picture, caption) in enumerate(row):
            if picture is None:
                caption += " (none)"
            else:
                with Image.open(picture) as image:
                    tile = image.convert("RGB").resize((TILE_W, TILE_H), Image.LANCZOS)
                board.paste(tile, (c * TILE_W, y))
            draw.text((c * TILE_W + 8, y + TILE_H + 4), caption, font=font, fill=(220, 220, 220))
    path.parent.mkdir(parents=True, exist_ok=True)
    board.save(path, quality=88)
    return board.size


# ---------------------------------------------------------------------------
# The scene and the cameras
# ---------------------------------------------------------------------------


def args_after_dashes():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
    parser = argparse.ArgumentParser(description="Pictures of a model.blend from eye level.")
    parser.add_argument("--blend", help="the model to render; without it only --board is made")
    parser.add_argument("--out", required=True, help="the pictures' folder, work/_review/<label>/<area>")
    parser.add_argument("--library", help="dress the scene with this material library first")
    parser.add_argument("--board", help="tile the pictures of --out into this JPEG")
    parser.add_argument("--before", help="with --board: an earlier set's folder, beside this one")
    parser.add_argument("--street", type=int, default=3,
                        help="street spots to pick for a model without review spots")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--only", default="")
    parser.add_argument("--at", default="",
                        help='--at="x,y;x,y": local positions to stand at, in place of the review spots')
    args = parser.parse_args(argv)
    if not args.blend and not args.board:
        parser.error("nothing to do: give --blend to render, --board to tile, or both")
    return args


def setup(samples, width, height):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    try:
        scene.cycles.use_denoising = True
    except Exception:
        pass
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.threads_mode = "AUTO"
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        pass

    world = bpy.data.worlds.new("ReviewSky")  # with its nodes, in Blender 5
    nodes, links = world.node_tree.nodes, world.node_tree.links
    background = nodes.get("Background") or nodes.new("ShaderNodeBackground")
    output = nodes.get("World Output") or nodes.new("ShaderNodeOutputWorld")
    sky = nodes.new("ShaderNodeTexSky")
    chosen = None
    for kind in ("MULTIPLE_SCATTERING", "NISHITA", "SINGLE_SCATTERING", "HOSEK_WILKIE"):
        try:
            sky.sky_type = kind
            chosen = kind
            break
        except Exception:
            continue
    for attribute, value in (
        ("sun_elevation", math.radians(38.0)),
        ("sun_rotation", math.radians(215.0)),
        ("sun_disc", True),
        ("sun_intensity", 1.0),
    ):
        try:
            setattr(sky, attribute, value)
        except Exception:
            pass
    links.new(sky.outputs[0], background.inputs[0])
    background.inputs[1].default_value = 0.12
    links.new(background.outputs[0], output.inputs[0])
    scene.world = world
    print(f"[views] sky {chosen}", flush=True)

    for collection in bpy.data.collections:
        if collection.name.lower().startswith("collision"):
            collection.hide_render = True
            for obj in collection.all_objects:
                obj.hide_render = True
    # Everything the modeller sees in the viewport should render.
    layer = bpy.context.view_layer.layer_collection

    def unhide(node):
        if node.name.lower().startswith("collision"):
            node.exclude = True
            return
        for child in node.children:
            unhide(child)

    unhide(layer)


def collection_of(obj):
    for collection in obj.users_collection:
        return collection.name
    return ""


def camera(name, location, target, lens=28.0):
    data = bpy.data.cameras.new(name)
    data.lens = lens
    data.clip_start = 0.1
    data.clip_end = 20000.0
    cam = bpy.data.objects.new(name, data)
    cam.location = location
    direction = Vector(target) - Vector(location)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(cam)
    return cam


def render(cam, path):
    scene = bpy.context.scene
    scene.camera = cam
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    print(f"[views] wrote {path}", flush=True)


def bounds():
    lo = Vector((1e9, 1e9, 1e9))
    hi = Vector((-1e9, -1e9, -1e9))
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or collection_of(obj).lower().startswith("collision"):
            continue
        for corner in obj.bound_box:
            world = obj.matrix_world @ Vector(corner)
            lo = Vector(map(min, lo, world))
            hi = Vector(map(max, hi, world))
    return lo, hi


def look_around(eye, ahead=None):
    """Free distance in 24 directions from an eye point, and what to look at.

    Returns the distances, the direction ahead (the longest view unless
    given), the direction of the nearest building, its distance, and how many
    of the two sides square to the view ahead are buildings. A direction is
    k, 15 k degrees counter-clockwise from east.
    """
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    free, what = [], []
    for k in range(24):
        angle = 2 * math.pi * k / 24
        direction = Vector((math.cos(angle), math.sin(angle), 0.0))
        hit, location, normal, index, obj, matrix = scene.ray_cast(
            depsgraph, eye, direction, distance=250.0
        )
        free.append((location - eye).length if hit else 250.0)
        what.append(collection_of(obj).lower() if hit and obj is not None else "")
    best = max(range(24), key=lambda k: free[k]) if ahead is None else ahead
    walls = sum(1 for k in ((best + 6) % 24, (best - 6) % 24) if "building" in what[k])
    nearest = min(range(24), key=lambda k: free[k] if "building" in what[k] else 1e9)
    near_m = free[nearest] if "building" in what[nearest] else 1e9
    return free, best, nearest, near_m, walls


def spots_at(text, lo, hi):
    """Eye points above the given local x,y positions ("x,y;x,y")."""
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    spots = []
    for pair in filter(None, text.split(";")):
        x, y = (float(value) for value in pair.split(","))
        hit, location, normal, index, obj, matrix = scene.ray_cast(
            depsgraph, Vector((x, y, hi.z + 50.0)), Vector((0, 0, -1)), distance=hi.z - lo.z + 200.0
        )
        if not hit:
            print(f"[views] nothing under {x},{y}; skipped", flush=True)
            continue
        eye = location + Vector((0, 0, EYE_M))
        free, best, nearest, near_m, walls = look_around(eye)
        spots.append((eye, 15.0 * best, 15.0 * nearest, near_m, walls))
    return spots


def spots_of_review(given):
    """Eye points and headings of the model's review spots, and what is
    under each, for whoever wrote them to check."""
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    spots = []
    for n, spot in enumerate(given, 1):
        eye, heading = spot_view(spot)
        eye = Vector(eye)
        hit, location, normal, index, obj, matrix = scene.ray_cast(
            depsgraph, eye, Vector((0, 0, -1)), distance=1000.0
        )
        under = f"{eye.z - location.z:.2f} m above {obj.name}" if hit else "nothing under it"
        print(f"[views] review spot {n}: x {spot['x']:g}, y {spot['y']:g}, z {spot['z']:g}, "
              f"yaw {spot['yaw']:g}; {under}", flush=True)
        free, best, nearest, near_m, walls = look_around(eye, round(heading / 15.0) % 24)
        spots.append((eye, heading, 15.0 * nearest, near_m, walls))
    return spots


def find_street_spots(count, lo, hi):
    """Spots on a road with walls close on both sides and a long view ahead."""
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    span_x, span_y = hi.x - lo.x, hi.y - lo.y
    candidates = []
    steps = 44
    for i in range(steps):
        for j in range(steps):
            x = lo.x + span_x * (0.12 + 0.76 * (i + 0.5) / steps)
            y = lo.y + span_y * (0.12 + 0.76 * (j + 0.5) / steps)
            hit, location, normal, index, obj, matrix = scene.ray_cast(
                depsgraph, Vector((x, y, hi.z + 50.0)), Vector((0, 0, -1)), distance=hi.z - lo.z + 200.0
            )
            if not hit or obj is None:
                continue
            name = obj.name.lower()
            if not any(word in name for word in ROAD_WORDS):
                continue
            eye = location + Vector((0, 0, EYE_M))
            free, best, nearest, near_m, walls = look_around(eye)
            # The two directions square to the view: how close the walls are.
            left, right = free[(best + 6) % 24], free[(best - 6) % 24]
            if free[best] < 60.0 or min(free) < 2.5:
                continue
            score = free[best] * 0.2 + walls * 40.0 - abs(left - 12.0) - abs(right - 12.0)
            candidates.append((score, eye.copy(), best, nearest, near_m, walls))
    candidates.sort(key=lambda c: -c[0])
    chosen = []
    for item in candidates:
        if all((item[1] - other[1]).length > min(span_x, span_y) * 0.18 for other in chosen):
            chosen.append(item)
        if len(chosen) >= count:
            break
    return [(eye, 15.0 * best, 15.0 * nearest, near_m, walls)
            for _, eye, best, nearest, near_m, walls in chosen]


def render_views(args, out: Path) -> None:
    if bpy is None:
        raise SystemExit("rendering needs Blender's Python module, bpy")
    out.mkdir(parents=True, exist_ok=True)
    blend = Path(args.blend).absolute()  # not resolved: metadata.json and the textures beside the path given
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    setup(args.samples, args.width, args.height)
    if args.library:
        for line in dress(load_library(Path(args.library))):
            print(f"[library] {line}", flush=True)
    lo, hi = bounds()
    centre = (lo + hi) * 0.5
    span = max(hi.x - lo.x, hi.y - lo.y)
    print(f"[views] bounds {tuple(round(v, 1) for v in lo)} {tuple(round(v, 1) for v in hi)}", flush=True)
    only = set(filter(None, args.only.split(",")))
    record = {}

    def want(name):
        return not only or name in only or name.split("_")[0] in only

    if args.at:
        spots = spots_at(args.at, lo, hi)
    elif given := review_spots(blend.with_name("metadata.json")):
        spots = spots_of_review(given)
    else:
        spots = find_street_spots(args.street, lo, hi) if args.street else []
    # Past the edge of the model: a plain ground to the horizon, so the picture
    # is judged on the model and not on the void round it.
    mesh = bpy.data.meshes.new("ReviewGround")
    far = 30000.0
    mesh.from_pydata(
        [(-far, -far, lo.z - 1.5), (far, -far, lo.z - 1.5), (far, far, lo.z - 1.5), (-far, far, lo.z - 1.5)],
        [], [(0, 1, 2, 3)],
    )
    ground = bpy.data.objects.new("ReviewGround", mesh)
    material = bpy.data.materials.new("ReviewGround")  # with a Principled BSDF, in Blender 5
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.33, 0.36, 0.30, 1.0)
    bsdf.inputs["Roughness"].default_value = 1.0
    mesh.materials.append(material)
    bpy.context.scene.collection.objects.link(ground)
    for n, (eye, heading, wall_heading, wall_m, walls) in enumerate(spots, 1):
        record[f"street_{n}"] = {"eye": list(eye), "heading_deg": heading, "walls": walls}
        if want(f"street_{n}"):
            view = camera(f"street_{n}", eye, look_at(eye, heading, STREET_RISE), lens=24.0)
            render(view, out / f"street_{n}.png")
        if wall_m < 60.0:
            record[f"facade_{n}"] = {"eye": list(eye), "heading_deg": wall_heading, "distance_m": wall_m}
            if want(f"facade_{n}"):
                view = camera(f"facade_{n}", eye, look_at(eye, wall_heading, FACADE_RISE), lens=24.0)
                render(view, out / f"facade_{n}.png")

    if want("drone"):
        eye = Vector((centre.x - span * 0.16, centre.y - span * 0.20, lo.z + 45.0 + (centre.z - lo.z)))
        target = Vector((centre.x, centre.y, lo.z + 8.0 + (centre.z - lo.z) * 0.5))
        render(camera("drone", eye, target, lens=24.0), out / "drone.png")
    if want("overview"):
        eye = Vector((centre.x - span * 0.55, centre.y - span * 0.62, lo.z + span * 0.42))
        target = Vector((centre.x, centre.y, lo.z + 10.0))
        render(camera("overview", eye, target, lens=35.0), out / "overview.png")

    (out / "views.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print("[views] done", flush=True)


def main():
    args = args_after_dashes()
    out = Path(args.out).resolve()
    if args.blend:
        render_views(args, out)
    if args.board:
        sets = [Path(args.before).resolve(), out] if args.before else [out]
        width, height = write_board(Path(args.board), sets)
        print(f"[views] board {args.board}, {width} x {height}", flush=True)


if __name__ == "__main__":
    main()
