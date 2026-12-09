"""Export: the textures copied beside the FBX, the FBX for Unity, the .blend
with the TerreinLab tools, and the page's 3D view.
"""

from __future__ import annotations

import contextlib
import shutil
import sys
from pathlib import Path

import bpy
import numpy as np

from scene.common import log


@contextlib.contextmanager
def render_modifiers():
    """Every modifier as the render has it, for as long as an export runs.

    The FBX exporter evaluates the scene as the viewport shows it, whatever
    its "use render settings" option says: measured on Blender 4.2 and 5.2, a
    triangulation switched on for render only never reached the file, so
    Unity cut the quads and n-gons its own way. For the export each
    modifier's viewport switch is set to its render switch, and back after.
    """
    switched = []
    for obj in bpy.data.objects:
        for modifier in getattr(obj, "modifiers", ()):
            if modifier.show_viewport != modifier.show_render:
                switched.append((modifier, modifier.show_viewport))
                modifier.show_viewport = modifier.show_render
    try:
        yield len(switched)
    finally:
        for modifier, shown in switched:
            modifier.show_viewport = shown


# The FBX settings, in one place. The TerreinLab tools carry a copy so a
# re-export from an edited .blend matches; a test keeps the two equal.
FBX_SETTINGS = dict(
    use_selection=False,
    apply_unit_scale=True,
    # "FBX All": every object arrives in Unity at scale 1.
    apply_scale_options="FBX_SCALE_ALL",
    global_scale=1.0,
    axis_forward="-Z",
    axis_up="Y",
    # Not Apply Transform. It would put the axis conversion into the vertices
    # and leave every object unrotated -- except that it cannot rewrite a mesh
    # several objects share, and the trees are ten thousand instances of a
    # dozen meshes: measured, each tree came out at its Blender coordinates
    # in Unity's frame, 375 m below ground. The conversion stays on the root
    # objects as a -90 degree X rotation instead, and Unity's own "Bake Axis
    # Conversion" import option takes it off, instances included.
    bake_space_transform=False,
    # Empties carry the hierarchy: Buildings, Trees and the rest are
    # parents in Unity as they are in Blender.
    object_types={"MESH", "EMPTY"},
    # The triangulation modifiers are render-only, so the .blend keeps its
    # quads; export_fbx switches them on while it writes.
    use_mesh_modifiers=True,
    use_mesh_modifiers_render=True,
    # BAG id, build year and height per building; height per tree. Unity can
    # read them in an AssetPostprocessor.
    use_custom_props=True,
    mesh_smooth_type="FACE",
    use_tspace=True,
    path_mode="STRIP",
    embed_textures=False,
    bake_anim=False,
)


def export_fbx(out_path: Path, terrain: str | None = None) -> dict:
    """Write the scene to FBX for Unity.

    Blender is right-handed Z-up and Unity is left-handed Y-up. Exporting with
    forward -Z and up Y sends east to Unity's X, NAP height to Y and north to Z,
    and the handedness change cancels against the axis change, so the model is
    not mirrored.

    Texture paths are stripped to bare filenames because the images are written
    next to the FBX, which is where Unity looks for them.

    Returns the terrain's faces as written, `terrain` naming it, so a check
    can tell a triangulated export from one Unity will cut itself.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with render_modifiers():
        bpy.ops.export_scene.fbx(filepath=str(out_path), **FBX_SETTINGS)
        written = _faces_as_evaluated(terrain) if terrain else {}
    log(f"exported {out_path}")
    return written


def _faces_as_evaluated(name: str) -> dict:
    """Face counts of an object with its modifiers applied."""
    obj = bpy.context.scene.objects.get(name)
    if obj is None or obj.type != "MESH":
        return {}
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        totals = np.empty(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", totals)
    finally:
        evaluated.to_mesh_clear()
    return {
        "exported_faces": int(len(totals)),
        "exported_non_triangles": int((totals != 3).sum()),
    }


def save_blend(out_dir: Path, name: str = "model.blend") -> Path:
    """Save the scene as a .blend for editing, tools included.

    Texture paths are made relative, so the folder can be moved or zipped and
    the .blend still finds its images beside it. The TerreinLab tools go in as a
    text block to run from the Text Editor, and as a file next to the .blend
    to install once as an add-on. The text block is not marked to register
    itself on load: Blender stops every file that asks that with a security
    warning, which is what everyone opening a model met first.
    """
    tools = Path(__file__).resolve().parents[1] / "maptile_tools.py"
    if tools.is_file():
        shutil.copyfile(tools, out_dir / tools.name)
        text = bpy.data.texts.load(str(out_dir / tools.name))
        text.name = tools.name
        text.use_module = False
    path = out_dir / name
    # No model.blend1 backup beside it: this is a fresh file every run.
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_mainfile(compress=True)
    log(f"saved {path}")
    return path


def write_web_view(work_dir: Path, out_dir: Path, blend: Path) -> dict:
    """The model for the page's 3D view, from the scene still open here.

    Written after the .blend is saved, and stamped with it, so the page knows
    this view shows that file. Best effort: the model is finished whatever
    happens here, and the page writes the view from the .blend itself when it
    finds none.
    """
    try:
        # Blender does not put a script's folder on the path; the pip module
        # does. web_export.py, in the folder above this package, is held to
        # the same import rule.
        here = str(Path(__file__).resolve().parents[1])
        if here not in sys.path:
            sys.path.insert(0, here)
        import web_export

        return web_export.write(
            work_dir / web_export.FILE_NAME, out_dir, source=blend
        )
    except Exception as exc:  # noqa: BLE001 - the model itself is done
        log(
            f"WARNING: no 3D view written ({type(exc).__name__}: {exc}); the page "
            f"writes one from {blend.name} when the model is opened"
        )
        return {}


def copy_textures(
    scene: dict, work_dir: Path, out_dir: Path
) -> tuple[Path, list[tuple[Path, Path | None]], dict[str, Path]]:
    """Place the textures beside the FBX before the materials reference them."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def copy(name: str) -> Path:
        src = work_dir / name
        dst = out_dir / name
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        return dst

    aerial_src = work_dir / scene["aerial"]["file"]
    aerial_dst = out_dir / scene["export"]["aerial_name"]
    if aerial_src.resolve() != aerial_dst.resolve():
        shutil.copyfile(aerial_src, aerial_dst)

    normals = scene["facade"].get("normal_files") or [None] * len(
        scene["facade"]["files"]
    )
    facades = [
        (copy(name), copy(normal) if normal else None)
        for name, normal in zip(scene["facade"]["files"], normals)
    ]
    # Atlas pages of walls drawn for themselves (or wearing their photos),
    # each with its normal map where it has one.
    photo_files = scene["facade"].get("photo_files", [])
    photo_normals = scene["facade"].get("photo_normal_files") or [""] * len(photo_files)
    scene["_photo_pages"] = [copy(name) for name in photo_files]
    scene["_photo_normals"] = [copy(name) if name else None for name in photo_normals]

    extras: dict[str, Path] = {}
    for key, section in (
        ("tree", "trees"),
        ("furniture", "furniture"),
        ("sign", "signs"),
        ("fence", "barriers"),
        ("traffic", "traffic"),
        ("rail", "rails"),
        ("structure", "structures"),
    ):
        name = scene.get(section, {}).get("texture")
        if name and (work_dir / name).is_file():
            extras[key] = copy(name)
    # Photographed paving for the layered ground's materials.
    paving = {}
    for material, entry in ((scene.get("layered") or {}).get("paving") or {}).items():
        colour = entry.get("colour")
        if not colour or not (work_dir / colour).is_file():
            continue
        normal = entry.get("normal")
        paving[material] = {
            **entry,
            "colour_path": copy(colour),
            "normal_path": copy(normal) if normal and (work_dir / normal).is_file() else None,
        }
    scene["_paving"] = paving
    # The lining of the passages under buildings is the tunnels' concrete.
    passage = scene.get("buildings", {}).get("passage_texture")
    if passage and (work_dir / passage).is_file():
        extras["passage"] = copy(passage)
    # The roof atlas pages, kept in order: a page's number is its material's.
    roof_names = (scene.get("roofs") or {}).get("textures") or []
    if roof_names and all((work_dir / name).is_file() for name in roof_names):
        for index, name in enumerate(roof_names):
            extras[f"roof_{index:02d}"] = copy(name)
    return aerial_dst, facades, extras
