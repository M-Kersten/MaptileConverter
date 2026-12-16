"""Look at a built model.blend from where a person would stand, dressed as Unity will dress it.

A development tool: it is not part of the product, the pipeline never calls it
and nothing in the output depends on it. It exists so that whoever changes the
pipeline (a person, or an agent on a machine without Unity) can see the result
at eye level before the model goes to Unity.

    .venv/bin/python tools/review_render.py \\
        --blend output/<area>/model.blend --out work/_review/<label>/<area> --board

Cycles on the CPU under a physical sky: it needs no display and no GPU, which
Workbench and EEVEE do. The .blend is never saved.

Dressing. Every material with an entry in the materials.json beside the
.blend is rebuilt, in memory only, from that entry and the textures beside
the FBX, the way the Unity importer (TerreinLabMaterials.cs) sets up URP Lit:
the base map times the base colour (sRGB, so made linear here), the normal
map (OpenGL, as Unity and Blender both read it, always as data), the mask map
with metal in R and smoothness in A or else the entry's metallic and
smoothness, roughness being 1 minus smoothness. A cutout clips on the base
map's alpha at its cutoff. Faces are seen from the front only, as URP culls
the back of every material that is not double-sided. Glass and water are what
their entries say: opaque, dark and smooth. Everything samples the first UV
map at its own scale, as Unity does: the pipeline writes the tiling into the
UVs. A material without an entry keeps its look. What this cannot show:
Unity's lighting, shadows, reflection probes and mipmaps, and a texture the
importer would take for colour by its name (the dressing reads every normal
map as data).

Views, all at 24 mm unless recorded otherwise:

  spot_N      the review spots of the metadata.json beside the .blend
              (contract 4.3), level, as Unity's camera will be; --spots
              <metadata.json> takes another build's spots instead
  --views     <views.json> replays the cameras a former run recorded there,
              eye, heading, pitch and lens, so a board stands beside that
              run's board (street_N and facade_N of the Gate 0 baseline)
  drone       45 m up, looking down at the middle
  wander_N    --wander N adds N cameras at random places on the ground,
              every other one at eye height and the rest 18 m up looking
              down, as one flies round the model; --seed picks the places
              (the run prints it). The fixed views show where a fault was;
              these show where nobody looked.
  overview    from a corner, high

views.json beside the pictures records every camera. --board tiles the
views into <out>_board.jpg beside the output folder; --only renders the
views named.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from scene.review_spots import bounds, from_unity  # noqa: E402
from src.materials import srgb_to_linear  # noqa: E402

LENS_MM = 24.0
# A views.json written before the pitch was recorded (the Gate 0 baseline):
# its street views looked 0.03 m up per metre ahead, its facade views 0.18.
LEGACY_PITCH_DEG = {"street": math.degrees(math.atan(0.03)), "facade": math.degrees(math.atan(0.18))}


def args_after_dashes():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]
    parser = argparse.ArgumentParser()
    parser.add_argument("--blend", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--only", default="")
    parser.add_argument("--spots", default="", help="stand at the review spots of this metadata.json")
    parser.add_argument("--views", default="", help="replay the cameras of this views.json")
    parser.add_argument("--board", action="store_true", help="tile the views into <out>_board.jpg")
    parser.add_argument("--wander", type=int, default=0, help="add this many cameras at random places")
    parser.add_argument("--seed", type=int, default=-1, help="the places --wander picks; random if left out")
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
    layer = bpy.context.view_layer.layer_collection

    def unhide(node):
        if node.name.lower().startswith("collision"):
            node.exclude = True
            return
        for child in node.children:
            unhide(child)

    unhide(layer)


def unity_material(material, entry: dict, folder: Path) -> None:
    """Rebuild `material`'s nodes from its materials.json entry, as URP Lit will have it."""
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs["BSDF"], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])

    def image(key):
        path = folder / entry[key] if entry.get(key) else None
        if path is None or not path.is_file():
            if path is not None:
                print(f"[views] {material.name}: {path.name} is missing; Unity keeps the FBX's", flush=True)
            return None
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(path), check_existing=True)
        if key != "base_map":
            node.image.colorspace_settings.name = "Non-Color"
        if key == "mask_map":  # smoothness in the alpha must not touch the colour
            node.image.alpha_mode = "CHANNEL_PACKED"
        return node

    def math_node(operation, first, second):
        node = nodes.new("ShaderNodeMath")
        node.operation = operation
        for socket, value in zip(node.inputs, (first, second)):
            if isinstance(value, (int, float)):
                socket.default_value = value
            else:
                links.new(value, socket)
        return node.outputs["Value"]

    colour = [*(entry.get("base_color") or [1.0, 1.0, 1.0]), 1.0][:4]
    linear = (*(srgb_to_linear(c) for c in colour[:3]), 1.0)
    base = image("base_map")
    if base is None:
        bsdf.inputs["Base Color"].default_value = linear
    else:
        tint = nodes.new("ShaderNodeVectorMath")
        tint.operation = "MULTIPLY"
        tint.inputs[1].default_value = linear[:3]
        links.new(base.outputs["Color"], tint.inputs[0])
        links.new(tint.outputs["Vector"], bsdf.inputs["Base Color"])

    normal = image("normal_map")
    if normal is not None:
        bump = nodes.new("ShaderNodeNormalMap")
        links.new(normal.outputs["Color"], bump.inputs["Color"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    mask = image("mask_map")
    if mask is None:
        bsdf.inputs["Metallic"].default_value = float(entry.get("metallic", 0.0))
        bsdf.inputs["Roughness"].default_value = 1.0 - float(entry.get("smoothness", 0.5))
    else:
        channels = nodes.new("ShaderNodeSeparateColor")
        links.new(mask.outputs["Color"], channels.inputs["Color"])
        links.new(channels.outputs["Red"], bsdf.inputs["Metallic"])
        links.new(math_node("SUBTRACT", 1.0, mask.outputs["Alpha"]), bsdf.inputs["Roughness"])

    # Cycles reads the Alpha input as coverage, so a 0 there is a hole: the
    # clipped texels of a cutout, and the back of a face URP culls.
    alpha = None
    if entry.get("alpha_clip"):
        coverage = colour[3] if base is None else math_node("MULTIPLY", base.outputs["Alpha"], colour[3])
        alpha = math_node("GREATER_THAN", coverage, float(entry.get("cutoff", 0.5)))
    if not entry.get("double_sided"):
        front = math_node("SUBTRACT", 1.0, nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"])
        alpha = front if alpha is None else math_node("MULTIPLY", alpha, front)
    if alpha is not None:
        links.new(alpha, bsdf.inputs["Alpha"])

    emission = entry.get("emission")
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*(srgb_to_linear(c) for c in emission[:3]), 1.0)
        bsdf.inputs["Emission Strength"].default_value = 1.0


def dress(folder: Path) -> int:
    """Give every material the materials.json in `folder` lists its Unity look.

    Returns how many were dressed.
    """
    path = folder / "materials.json"
    if not path.is_file():
        print(f"[views] no {path}; the materials render as the .blend holds them", flush=True)
        return 0
    entries = json.loads(path.read_text(encoding="utf-8"))["materials"]
    # Unity reads the first UV channel; Cycles the active render one.
    for mesh in bpy.data.meshes:
        if mesh.uv_layers:
            mesh.uv_layers[0].active_render = True
    dressed = [m for m in bpy.data.materials if m.name in entries and m.node_tree is not None]
    for material in dressed:
        unity_material(material, entries[material.name], folder)
    return len(dressed)


def view(eye, heading_deg: float, pitch_deg: float = 0.0, lens_mm: float = LENS_MM) -> dict:
    """One camera as views.json records it."""
    return {"eye": [float(v) for v in eye], "heading_deg": float(heading_deg),
            "pitch_deg": float(pitch_deg), "lens_mm": float(lens_mm)}


def view_towards(eye, target, lens_mm: float) -> dict:
    d = Vector(target) - Vector(eye)
    return view(eye, math.degrees(math.atan2(d.y, d.x)), math.degrees(math.atan2(d.z, d.xy.length)), lens_mm)


def plan(args, blend: Path, lo, hi) -> dict[str, dict]:
    """The cameras to render, by name: --views, else the review spots, then
    the drone and the overview unless the views file has its own."""
    cameras: dict[str, dict] = {}
    if args.views:
        for name, recorded in json.loads(Path(args.views).read_text(encoding="utf-8")).items():
            pitch = recorded.get("pitch_deg", LEGACY_PITCH_DEG.get(name.split("_")[0], 0.0))
            cameras[name] = view(recorded["eye"], recorded["heading_deg"], pitch, recorded.get("lens_mm", LENS_MM))
    else:
        metadata = Path(args.spots) if args.spots else blend.parent / "metadata.json"
        spots = json.loads(metadata.read_text(encoding="utf-8")).get("review_spots") if metadata.is_file() else None
        if not spots:
            print(f"[views] {metadata} has no review_spots; drone and overview only", flush=True)
        for n, spot in enumerate(spots or [], 1):
            eye, heading = from_unity(spot)
            cameras[f"spot_{n}"] = view(eye, math.degrees(heading))
    cameras.update(wander(getattr(args, "wander", 0), getattr(args, "seed", -1), lo, hi))
    centre = (lo + hi) * 0.5
    span = max(hi.x - lo.x, hi.y - lo.y)
    eye = Vector((centre.x - span * 0.16, centre.y - span * 0.20, lo.z + 45.0 + (centre.z - lo.z)))
    cameras.setdefault("drone", view_towards(eye, (centre.x, centre.y, lo.z + 8.0 + (centre.z - lo.z) * 0.5), 24.0))
    eye = Vector((centre.x - span * 0.55, centre.y - span * 0.62, lo.z + span * 0.42))
    cameras.setdefault("overview", view_towards(eye, (centre.x, centre.y, lo.z + 10.0), 35.0))
    return cameras


def wander(count: int, seed: int, lo, hi) -> dict[str, dict]:
    """`count` cameras over random ground, not in a building or the water:
    level at eye height, or from 18 m looking 35 degrees down."""
    import random

    if count <= 0:
        return {}
    seed = seed if seed >= 0 else random.randrange(10**6)
    print(f"[views] wander seed {seed}", flush=True)
    pick = random.Random(seed)
    scene, depsgraph = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    cameras: dict[str, dict] = {}
    for _ in range(count * 40):
        if len(cameras) >= count:
            break
        x = lo.x + (hi.x - lo.x) * pick.uniform(0.08, 0.92)
        y = lo.y + (hi.y - lo.y) * pick.uniform(0.08, 0.92)
        hit, where, _, _, obj, _ = scene.ray_cast(
            depsgraph, Vector((x, y, hi.z + 50.0)), Vector((0, 0, -1)), distance=hi.z - lo.z + 200.0,
        )
        if not hit or obj is None or obj.get("maptile_role") not in ("road", "walkway", "grass", "terrain"):
            continue
        high = len(cameras) % 2 == 1
        eye = where + Vector((0, 0, 18.0 if high else 1.7))
        cameras[f"wander_{len(cameras) + 1}"] = view(eye, pick.uniform(-180.0, 180.0), -35.0 if high else -4.0)
    return cameras


def camera(name: str, recorded: dict):
    data = bpy.data.cameras.new(name)
    data.lens = recorded["lens_mm"]
    data.clip_start = 0.1
    data.clip_end = 20000.0
    cam = bpy.data.objects.new(name, data)
    cam.location = recorded["eye"]
    heading, pitch = math.radians(recorded["heading_deg"]), math.radians(recorded["pitch_deg"])
    direction = Vector((math.cos(heading) * math.cos(pitch), math.sin(heading) * math.cos(pitch), math.sin(pitch)))
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(cam)
    return cam


def render(cam, path):
    scene = bpy.context.scene
    scene.camera = cam
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    print(f"[views] wrote {path}", flush=True)


BOARD_WIDTH, BOARD_COLUMNS, BOARD_GAP, CAPTION_H, TITLE_H = 2400, 2, 8, 34, 48


def font(size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def board(pictures: list[Path], title: str, path: Path) -> tuple[int, int]:
    """Tile `pictures` two across, each captioned with its name, under a title
    line, into one JPEG of quality 85. Returns its size in pixels."""
    tile_w = (BOARD_WIDTH - BOARD_GAP * (BOARD_COLUMNS + 1)) // BOARD_COLUMNS
    with Image.open(pictures[0]) as first:
        tile_h = round(tile_w * first.height / first.width)
    rows = -(-len(pictures) // BOARD_COLUMNS)
    sheet = Image.new("RGB", (BOARD_WIDTH, TITLE_H + rows * (tile_h + CAPTION_H + BOARD_GAP) + BOARD_GAP),
                      (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    draw.text((BOARD_GAP + 4, 10), title, fill=(235, 235, 235), font=font(28))
    small = font(22)
    for i, picture in enumerate(pictures):
        row, column = divmod(i, BOARD_COLUMNS)
        x = BOARD_GAP + column * (tile_w + BOARD_GAP)
        y = TITLE_H + row * (tile_h + CAPTION_H + BOARD_GAP)
        with Image.open(picture) as image:
            sheet.paste(image.convert("RGB").resize((tile_w, tile_h), Image.LANCZOS), (x, y + CAPTION_H))
        draw.text((x + 4, y + 5), picture.stem, fill=(235, 235, 235), font=small)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, "JPEG", quality=85)
    return sheet.size


def main():
    args = args_after_dashes()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    blend = Path(args.blend).resolve()
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    setup(args.samples, args.width, args.height)
    print(f"[views] dressed {dress(blend.parent)} materials from materials.json", flush=True)
    lo, hi = bounds()
    print(f"[views] bounds {tuple(round(v, 1) for v in lo)} {tuple(round(v, 1) for v in hi)}", flush=True)
    cameras = plan(args, blend, lo, hi)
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

    only = set(filter(None, args.only.split(",")))
    rendered = []
    for name, recorded in cameras.items():
        if only and name not in only and name.split("_")[0] not in only:
            continue
        render(camera(name, recorded), out / f"{name}.png")
        rendered.append(out / f"{name}.png")
    (out / "views.json").write_text(json.dumps(cameras, indent=1), encoding="utf-8")
    if args.board and rendered:
        path = out.parent / f"{out.name}_board.jpg"
        size = board(rendered, f"{out.name}  {out.parent.name}", path)
        print(f"[views] board {path} {size[0]}x{size[1]}", flush=True)
    print("[views] done", flush=True)


if __name__ == "__main__":
    main()
