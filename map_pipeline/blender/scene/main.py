"""Headless Blender stage: intermediate files in, textured FBX out.

Runs two ways, and figures out which on its own:

    blender --background --python blender/scene/main.py -- --work W --out O
    python  blender/scene/main.py --work W --out O     # with the pip `bpy`

All the CityJSON and raster work already happened upstream. This script only
reads ``scene.json``, the npz files and the textures, so it stays thin and needs
no GUI add-on.

Axes: Blender is built here as X = RD easting, Y = RD northing, Z = NAP height.
The FBX exporter's Unity preset (forward -Z, up Y) turns that into Unity's
X = east, Y = up, Z = north.

The builders are the modules beside this one: `materials`, `ground`,
`buildings`, `structures` (harbour, guardrails, werven, walls and fences,
platforms, rails, bridges and tunnels), `trees`, `furniture`, `placed`
(signs, traffic, landmarks), `collision`, `export` and `review_spots`,
with what they share in `common`. They import each other as `scene.<module>`.

The ground, the buildings and the structures are each reached by a call with
(scene, work_dir, out_dir), `add_ground` and the rest: each places its own
textures beside the FBX, makes its own materials from the material table and
returns what it reports for the summary, so what changes in one of them
needs no change here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Blender does not put a script's folder on the path, and the pip module
# puts this one's, which is the package itself: the package is imported
# as `scene`, from the folder above it.
BLENDER_DIR = str(Path(__file__).resolve().parents[1])
if BLENDER_DIR not in sys.path:
    sys.path.insert(0, BLENDER_DIR)

import bpy  # noqa: E402

from scene.buildings import add_buildings  # noqa: E402
from scene.collision import build_collision, reused_colliders  # noqa: E402
from scene.common import _Layer, log  # noqa: E402
from scene.export import copy_textures, export_fbx, save_blend, write_web_view  # noqa: E402
from scene.furniture import build_furniture  # noqa: E402
from scene.ground import (  # noqa: E402
    _layered_summary,
    _terrain_summary,
    add_ground,
    add_waterside,
)
from scene.materials import (  # noqa: E402
    apply_kit_materials,
    make_cutout_material,
    make_textured_material,
    write_material_list,
)
from scene.placed import build_landmarks, build_signs, build_traffic  # noqa: E402
from scene.review_spots import find as find_review_spots  # noqa: E402
from scene.structures import (  # noqa: E402
    add_barriers,
    add_guardrails,
    add_railways_and_bridges,
)
from scene.trees import build_trees  # noqa: E402


def parse_args(argv: list[str]) -> tuple[Path, Path]:
    """Read --work and --out, from after the ``--`` separator when present."""
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        # Plain `python main.py ...`: drop the script name.
        argv = argv[1:] if argv and argv[0].endswith(".py") else argv

    import argparse

    parser = argparse.ArgumentParser(description="Build the scene and export FBX.")
    parser.add_argument("--work", required=True, help="intermediate file directory")
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args(argv)
    return Path(args.work), Path(args.out)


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

    _aerial, extra_textures = copy_textures(scene, work_dir, out_dir)
    scene["_out_dir"] = str(out_dir)

    # Each layer its own collection in the .blend and its own parent in the
    # FBX, so Unity's hierarchy reads Buildings > Pand_<id> rather than a
    # flat list of two thousand names. The modellers' ground first: the
    # coarse terrain, and the roads, walkways and grass as objects of their
    # own in it. What the ground's calls report goes into `layered`.
    layered = add_ground(scene, work_dir, out_dir)
    built = add_buildings(scene, work_dir, out_dir)
    layered.update(add_waterside(scene, work_dir, out_dir))
    if "tree" in extra_textures:
        with _Layer("Trees", "Trees"):
            build_trees(
                scene,
                work_dir,
                make_textured_material("M_tree", extra_textures["tree"], roughness=0.85),
            )

    if "furniture" in extra_textures:
        # One material for the furniture and the walls and fences: the atlas
        # covers a brick wall and a wooden bench alike, and sharing it keeps
        # the whole streetscape to one draw.
        furniture_material = make_textured_material(
            "M_furniture", extra_textures["furniture"], roughness=0.55
        )
        with _Layer("Street furniture"):
            build_furniture(scene, work_dir, furniture_material)
    layered.update(add_barriers(scene, work_dir, out_dir))

    if "sign" in extra_textures:
        # Sign faces are retroreflective sheeting: smoother than the street
        # furniture, though nothing like glass.
        with _Layer("Traffic signs"):
            build_signs(
                scene,
                work_dir,
                make_cutout_material("M_signs", extra_textures["sign"], roughness=0.4),
            )

    layered.update(add_guardrails(scene, work_dir, out_dir))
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

    layered.update(add_railways_and_bridges(scene, work_dir, out_dir))

    # The furniture atlas as steel, paint, wood and glass, once everything
    # that draws with it is built.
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

    terrain_name = layered["terrain"]
    written = export_fbx(out_dir / scene["export"]["fbx_name"], terrain_name)
    write_material_list(out_dir)
    ground_names = [terrain_name] + list(layered["objects"])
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
        # What the buildings report: where the roofs ended up, on the atlas
        # or on the aerial. Read back by the checks, which otherwise only
        # know what was planned.
        **built,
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
        "review_spots": find_review_spots(),
    }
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
