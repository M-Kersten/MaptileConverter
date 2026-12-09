"""Headless Blender stage: intermediate files in, textured FBX out.

Runs two ways, and figures out which on its own:

    blender --background --python blender/scene/main.py -- --work W --out O
    python  blender/scene/main.py --work W --out O     # with the pip `bpy`

All the CityJSON and raster work already happened upstream. This script only
reads ``scene.json``, two npz files and the textures, so it stays thin and needs
no GUI add-on.

Axes: Blender is built here as X = RD easting, Y = RD northing, Z = NAP height.
The FBX exporter's Unity preset (forward -Z, up Y) turns that into Unity's
X = east, Y = up, Z = north.

The builders are the modules beside this one: `materials`, `ground`,
`buildings`, `structures` (harbour, guardrails, werven, walls and fences,
platforms, rails, bridges and tunnels), `trees`, `furniture`, `placed`
(signs, traffic, landmarks), `collision`, `export` and `review_spots`,
with what they share in `common`. They import each other as `scene.<module>`.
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

from scene.buildings import DOOR_MATERIALS, DOOR_OBJECTS, build_buildings  # noqa: E402
from scene.collision import build_collision, reused_colliders  # noqa: E402
from scene.common import _Layer, log  # noqa: E402
from scene.export import copy_textures, export_fbx, save_blend, write_web_view  # noqa: E402
from scene.furniture import build_furniture  # noqa: E402
from scene.ground import (  # noqa: E402
    _layered_summary,
    _terrain_summary,
    build_layered,
    build_water,
)
from scene.materials import (  # noqa: E402
    apply_kit_materials,
    make_cutout_material,
    make_textured_material,
    table_material,
    write_material_list,
)
from scene.placed import build_landmarks, build_signs, build_traffic  # noqa: E402
from scene.review_spots import find as find_review_spots  # noqa: E402
from scene.structures import (  # noqa: E402
    build_barriers,
    build_guardrails,
    build_harbour,
    build_platforms,
    build_rails,
    build_structures,
    build_werf,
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

    aerial_texture, facade_textures, extra_textures = copy_textures(
        scene, work_dir, out_dir
    )
    scene["_out_dir"] = str(out_dir)

    # Ground-storey textures are written last, so they are the trailing entries.
    n_ground = int(scene["facade"].get("ground_variants", 0))
    wall_textures = facade_textures[: len(facade_textures) - n_ground] if n_ground else facade_textures
    ground_textures = facade_textures[len(facade_textures) - n_ground :] if n_ground else []

    aerial_material = make_textured_material("M_aerial", aerial_texture, roughness=0.9)
    # The roofs' own photo, one material per atlas page, named as
    # src/export.py names them in the metadata.
    roof_pages = sorted(k for k in extra_textures if k.startswith("roof_"))
    roof_names = (scene.get("roofs") or {}).get("materials") or []
    roof_materials = [
        make_textured_material(
            roof_names[i] if i < len(roof_names) else f"M_roof_{i:02d}",
            extra_textures[key],
            roughness=0.9,
        )
        for i, key in enumerate(roof_pages)
    ]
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
    # One material per atlas page, not per building: a few draw calls for
    # every photographed wall in the area.
    photo_materials = [
        make_textured_material(f"M_{page.stem}", page, roughness=0.85, normal_path=normal)
        for page, normal in zip(
            scene.get("_photo_pages", []),
            scene.get("_photo_normals") or [None] * len(scene.get("_photo_pages", [])),
        )
    ]

    # Each layer its own collection in the .blend and its own parent in the
    # FBX, so Unity's hierarchy reads Buildings > Pand_<id> rather than a
    # flat list of two thousand names. The modellers' ground first: the
    # coarse terrain, and the roads, walkways and grass as objects of their
    # own in it.
    layered = build_layered(scene, work_dir, aerial_material)
    # Cast concrete: the bridges and tunnels, and the lining of the passages
    # cut under buildings. One texture, so one material.
    concrete = extra_textures.get("structure") or extra_textures.get("passage")
    structure_material = (
        make_textured_material("M_structure", concrete, roughness=0.8)
        if concrete is not None
        else None
    )

    roof_report: dict = {}
    with _Layer("Buildings", "Buildings"):
        build_buildings(
            scene, work_dir, facade_materials, aerial_material, ground_materials,
            photo_materials=photo_materials,
            passage_material=structure_material,
            roof_materials=roof_materials, report=roof_report,
        )
        build_landmarks(scene, work_dir, DOOR_OBJECTS, DOOR_MATERIALS)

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

    if "sign" in extra_textures:
        # Sign faces are retroreflective sheeting: smoother than the street
        # furniture, though nothing like glass.
        with _Layer("Traffic signs"):
            build_signs(
                scene,
                work_dir,
                make_cutout_material("M_signs", extra_textures["sign"], roughness=0.4),
            )

    if scene["layered"].get("guardrails"):
        # The motorway's guardrails: a barrier like the walls and fences, so
        # in their collection and under their parent.
        prefix = str(scene["layered"].get("prefix") or "Area")
        with _Layer("Barriers", "Barriers"):
            rail = build_guardrails(scene, work_dir, prefix)
            if rail is not None:
                layered["guardrail_object"] = rail.name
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


    if "rail" in extra_textures:
        with _Layer("Rail", "Rails"):
            build_rails(
                scene,
                work_dir,
                make_textured_material("M_rail", extra_textures["rail"], roughness=0.7),
            )

    if (scene.get("platforms") or {}).get("file"):
        with _Layer("Perrons", "Perrons"):
            build_platforms(scene, work_dir)

    if "structure" in extra_textures:
        with _Layer("Structures", "Structures"):
            build_structures(scene, work_dir, structure_material)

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
        # Where the roofs ended up: on the atlas or on the aerial. Read back
        # by the checks, which otherwise only know what was planned.
        "roofs": roof_report,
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
