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
`buildings`, `placed` (trees, furniture), `structures` (harbour, rails,
bridges and tunnels, barriers), `collision` and `export`, with what they
share in `common`. They import each other as `scene.<module>`. Each builder
gets the whole scene description, the work dir it reads and the output dir
its textures go to, and makes its own materials: what a stage of the
pipeline writes, its builder reads, without passing through here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Blender does not put a script's folder on the path, and the pip module
# puts this one's, which is the package itself: the package is imported
# as `scene`, from the folder above it. The pipeline's folder too, for the
# one module of it this stage reads: the material table, `src.materials`.
for folder in (Path(__file__).resolve().parents[2], Path(__file__).resolve().parents[1]):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import bpy  # noqa: E402

from scene.buildings import build_buildings  # noqa: E402
from scene.collision import build_collision, reused_colliders  # noqa: E402
from scene.common import _Layer, log  # noqa: E402
from scene.export import (  # noqa: E402
    export_fbx,
    place_texture,
    save_blend,
    write_web_view,
)
from scene.ground import (  # noqa: E402
    _layered_summary,
    _terrain_summary,
    build_layered,
    build_waterside,
)
from scene.placed import build_furniture, build_trees  # noqa: E402
from scene.structures import build_barriers, build_rails, build_structures  # noqa: E402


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

    # The photo beside the FBX, under the name the export gives it.
    place_texture(
        work_dir, out_dir, scene["aerial"]["file"], scene["export"]["aerial_name"]
    )

    # Each layer its own collection in the .blend and its own parent in the
    # FBX, so Unity's hierarchy reads Buildings > Pand_... rather than a flat
    # list of two thousand names. The ground first: the coarse terrain, and
    # the roads, walkways and grass as objects of their own in it.
    layered = build_layered(scene, work_dir, out_dir)
    with _Layer("Buildings", "Buildings"):
        build_buildings(scene, work_dir, out_dir)
    build_waterside(scene, work_dir, layered)
    with _Layer("Trees", "Trees"):
        build_trees(scene, work_dir, out_dir)
    with _Layer("Street furniture"):
        build_furniture(scene, work_dir, out_dir)
    with _Layer("Barriers", "Barriers"):
        build_barriers(scene, work_dir, out_dir)
    with _Layer("Rail", "Rails"):
        build_rails(scene, work_dir, out_dir)
    with _Layer("Structures", "Structures"):
        build_structures(scene, work_dir, out_dir)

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
        "layered": {**layered, **_layered_summary(layered)},
    }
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
