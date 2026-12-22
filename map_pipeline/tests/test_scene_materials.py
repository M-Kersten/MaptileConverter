"""Tests for blender/scene/materials.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from tests.helpers import HAVE_BPY, REPO_ROOT


_KIT_SCENE = r"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

blender, work, out = sys.argv[-3:]
sys.path.insert(0, blender)
sys.path.insert(0, str(Path(blender).parent))
from scene.common import build_mesh_object
from scene.furniture import _box
from scene.main import reset_scene
from scene.materials import (
    apply_kit_materials, make_cutout_material, make_textured_material, table_material,
    write_material_list,
)
from src.kit_materials import build_kit_materials

reset_scene()
work, out = Path(work), Path(out)
kit = build_kit_materials(work, size_px=16, photo=False)
atlas = make_textured_material("M_furniture", work / "kit_blue_metal_plate.png", 0.55)
fence = make_cutout_material("M_fence", work / "kit_green_metal_rust.png", 0.6)
uv = kit["atlases"]["M_furniture"]
verts, faces, uvs, slots = [], [], [], []
offset = 0
for box, name, slot in (
    ((0, 0, 2, 0.12, 0.12, 4), "metal", 0),
    ((1, 0, 0.45, 3.6, 0.45, 0.05), "wood", 0),
    ((3, 0, 1, 2, 0.05, 2), None, 1),
):
    v, f = _box(*box)
    verts.append(v)
    faces.append(f + offset)
    offset += len(v)
    uvs.append(np.tile(uv[name] if name else [0.2, 0.3], (len(f) * 3, 1)))
    slots += [slot] * len(f)
faces = np.vstack(faces)
n = len(faces)
obj = build_mesh_object(
    "Furniture", np.vstack(verts), faces.reshape(-1), np.arange(0, n * 3, 3),
    np.full(n, 3), np.vstack(uvs), np.array(slots), [atlas, fence], False,
)
counted = apply_kit_materials({"kit": kit}, work, out)
loops = np.zeros(len(obj.data.loops) * 2, dtype=np.float32)
obj.data.uv_layers.active.data.foreach_get("uv", loops)
# A kerb as the curb generator makes one: its material set by geometry
# nodes, in no slot of the outline it is built from.
group = bpy.data.node_groups.new("SetKerb", "GeometryNodeTree")
group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
source, sink = group.nodes.new("NodeGroupInput"), group.nodes.new("NodeGroupOutput")
paint = group.nodes.new("GeometryNodeSetMaterial")
paint.inputs["Material"].default_value = table_material("Beton")
group.links.new(source.outputs[0], paint.inputs["Geometry"])
group.links.new(paint.outputs["Geometry"], sink.inputs[0])
outline = bpy.data.meshes.new("Outline")
outline.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0)], [], [(0, 1, 2)])
kerb = bpy.data.objects.new("Kerb", outline)
bpy.context.scene.collection.objects.link(kerb)
kerb.modifiers.new("Kerb", "NODES").node_group = group
write_material_list(out)
json.dump({
    "counted": counted,
    "slots": [m.name for m in obj.data.materials],
    "uv_span": float(np.ptp(loops.reshape(-1, 2)[:, 0])),
    "listed": json.loads((out / "materials.json").read_text())["materials"],
}, open(out / "result.json", "w"))
"""


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestKitMaterialsInBlender(unittest.TestCase):
    """apply_kit_materials and write_material_list run in Blender."""

    def test_atlas_faces_become_physical_materials(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            script = folder / "kit.py"
            script.write_text(_KIT_SCENE, encoding="utf-8")
            (folder / "work" / "area").mkdir(parents=True)
            (folder / "out").mkdir()
            result = subprocess.run(
                [sys.executable, str(script), str(REPO_ROOT / "blender"),
                 str(folder / "work" / "area"), str(folder / "out")],
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            found = json.loads((folder / "out" / "result.json").read_text(encoding="utf-8"))
            copied = sorted(p.name for p in (folder / "out").glob("kit_*.png"))

        self.assertEqual(found["counted"], {"metal": 12, "wood": 12})
        # The fence keeps its own material; the atlas is gone.
        self.assertEqual(found["slots"], ["M_kit_metal", "M_kit_wood", "M_fence"])
        # Box UVs in metres over the tile: a 3.6 m bench on a 1.8 m tile spans
        # two repeats, where the atlas UVs spanned nothing at all.
        self.assertGreater(found["uv_span"], 1.5)
        listed = found["listed"]
        self.assertEqual(listed["M_kit_metal"]["metallic"], 1.0)
        self.assertEqual(listed["M_kit_metal"]["mask_map"], "kit_blue_metal_plate_ms.png")
        self.assertTrue(listed["M_fence"]["alpha_clip"])
        self.assertTrue(listed["M_fence"]["double_sided"])
        self.assertIn("kit_weathered_brown_planks_normal.png", copied)
        # In the model through geometry nodes alone, and listed all the same,
        # in the table's flat look: (0.8, 0.8, 0.8) linear is 0.9063 sRGB.
        self.assertEqual(listed["Beton"]["base_color"], [0.9063, 0.9063, 0.9063])
        self.assertEqual(listed["Beton"]["smoothness"], 0.5)
