"""Look at a built model.blend from where a person would stand.

A development tool: it is not part of the product, the pipeline never calls it
and nothing in the output depends on it. It exists so that whoever changes the
pipeline (a person, or an agent on a machine without Unity) can see the result
at eye level before the model goes to Unity.

    .venv/bin/python tools/review_render.py \\
        --blend output/<area>/model.blend --out work/_review/<label>/<area>

Cycles on the CPU under a physical sky: it needs no display and no GPU, which
the Workbench preview does. Views:

  street_N    1.7 m above a road, looking down the longest free direction
  facade_N    the same spot, turned to the nearest wall
  drone       45 m up, looking 25 degrees down at the middle
  overview    from a corner, high

views.json beside the pictures records where each camera stood, so a second
run with --at stands in the same places.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROAD_WORDS = ("wegen", "snelweg", "road_", "junction_", "lanes_", "paving", "path_", "paths_")
EYE_M = 1.7


def args_after_dashes():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("--blend", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--street", type=int, default=3)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--only", default="")
    parser.add_argument("--at", default="", help="x,y;x,y local positions to stand at")
    return parser.parse_args(argv)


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

    world = bpy.data.worlds.new("ReviewSky")
    try:
        world.use_nodes = True
    except Exception:
        pass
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


def look_around(eye):
    """Free distance in 24 directions from an eye point, and what to look at.

    Returns the distances, the direction with the longest view, the direction
    of the nearest building, its distance, and how many of the two sides square
    to the view are buildings.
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
    best = max(range(24), key=lambda k: free[k])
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
        spots.append((0.0, eye, best, nearest, near_m, walls))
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
    return chosen


def main():
    args = args_after_dashes()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(Path(args.blend).resolve()))
    setup(args.samples, args.width, args.height)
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
    material = bpy.data.materials.new("ReviewGround")
    try:
        material.use_nodes = True
    except Exception:
        pass
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.33, 0.36, 0.30, 1.0)
        bsdf.inputs["Roughness"].default_value = 1.0
    mesh.materials.append(material)
    bpy.context.scene.collection.objects.link(ground)
    for n, (score, eye, best, nearest, near_m, walls) in enumerate(spots, 1):
        angle = 2 * math.pi * best / 24
        ahead = eye + Vector((math.cos(angle), math.sin(angle), 0.03)) * 50.0
        record[f"street_{n}"] = {"eye": list(eye), "heading_deg": math.degrees(angle), "walls": walls}
        if want(f"street_{n}"):
            render(camera(f"street_{n}", eye, ahead, lens=24.0), out / f"street_{n}.png")
        angle2 = 2 * math.pi * nearest / 24
        wall = eye + Vector((math.cos(angle2), math.sin(angle2), 0.18)) * 20.0
        if near_m < 60.0:
            record[f"facade_{n}"] = {"eye": list(eye), "heading_deg": math.degrees(angle2), "distance_m": near_m}
            if want(f"facade_{n}"):
                render(camera(f"facade_{n}", eye, wall, lens=24.0), out / f"facade_{n}.png")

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


if __name__ == "__main__":
    main()
