"""Headless Blender stage: intermediate files in, textured FBX out.

Runs two ways, and figures out which on its own:

    blender --background --python blender/scene/main.py -- --work W --out O
    python  blender/scene/main.py --work W --out O        # with the pip `bpy`

All the CityJSON and raster work already happened upstream. This script only
reads ``scene.json``, the npz files, the textures and the material table
(``src/materials.py``), so it stays thin and needs no GUI add-on.

Axes: Blender is built here as X = RD easting, Y = RD northing, Z = NAP height.
The FBX exporter's Unity preset (forward -Z, up Y) turns that into Unity's
X = east, Y = up, Z = north.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy

# The parts of the scene build are the modules beside this one. Blender does
# not put a script's folder on the path, and the pip module puts its own
# folders before it, so it goes first.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from buildings import build_buildings
from collision import build_collision, reused_colliders
from common import _Layer, log
from export import copy_textures, export_fbx, save_blend, write_web_view
from ground import _layered_summary, _terrain_summary, build_layered, build_water
from materials import (
    flat_material,
    make_cutout_material,
    make_textured_material,
    materials_on_faces,
)
from placed import build_furniture, build_trees
from structures import (
    build_barriers,
    build_harbour,
    build_rails,
    build_structures,
)
from survey import build_roads, build_terrain
from vehicles import build_vehicles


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

    aerial_texture, facade_textures, extra_textures = copy_textures(
        scene, work_dir, out_dir
    )

    # Ground-storey textures are written last, so they are the trailing entries.
    n_ground = int(scene["facade"].get("ground_variants", 0))
    wall_textures = facade_textures[: len(facade_textures) - n_ground] if n_ground else facade_textures
    ground_textures = facade_textures[len(facade_textures) - n_ground :] if n_ground else []

    aerial_material = make_textured_material("M_aerial", aerial_texture, roughness=0.9)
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
    with _Layer("Buildings", "Buildings"):
        build_buildings(
            scene, work_dir, facade_materials, aerial_material, ground_materials
        )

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
                flat_material("Water"),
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

    if "structure" in extra_textures:
        with _Layer("Structures", "Structures"):
            build_structures(
                scene,
                work_dir,
                make_textured_material(
                    "M_structure", extra_textures["structure"], roughness=0.8
                ),
            )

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
        # What the faces carry, which metadata.json passes on and the checks
        # hold against the material table.
        "materials_used": materials_on_faces(),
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
