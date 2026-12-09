"""Tests of blender/scene/materials.py, run in Blender."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import unittest

from src.materials import MATERIALS
from tests.helpers import REPO_ROOT

# Found, not imported: importing it loads the whole of Blender.
HAVE_BPY = importlib.util.find_spec("bpy") is not None

# The scene's material functions on a scene of three meshes: one with two
# slots of which its face uses the first, one whose face is painted by a
# geometry node as the curb generator paints the kerbs, and one with no faces.
# Then the curb generator appended as the build appends it.
_SCRIPT = """
import json
import sys

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
sys.path.insert(0, sys.argv[-1])
from ground import load_curb_generator
from materials import flat_material, materials_on_faces

found = {}


def look(material):
    bsdf = material.node_tree.nodes["Principled BSDF"]
    return {
        "base": list(bsdf.inputs["Base Color"].default_value),
        "roughness": bsdf.inputs["Roughness"].default_value,
        "alpha": bsdf.inputs["Alpha"].default_value,
        "viewport": list(material.diffuse_color),
        "render_method": getattr(material, "surface_render_method", ""),
    }


asphalt = flat_material("Asfalt")
found["once"] = flat_material("Asfalt") == asphalt and len(bpy.data.materials) == 1
found["Asfalt"] = look(asphalt)
found["Hek_Gaas"] = look(flat_material("Hek_Gaas"))
try:
    flat_material("Graniet")
except LookupError as error:
    found["unknown"] = str(error)


def quad(name, materials):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    for material in materials:
        mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


quad("Slots", [asphalt, flat_material("Gras")])
kerb = quad("Kerb", [flat_material("Beton")])
group = bpy.data.node_groups.new("Paint", "GeometryNodeTree")
group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
paint = group.nodes.new("GeometryNodeSetMaterial")
paint.inputs["Material"].default_value = flat_material("Staal")
group.links.new(group.nodes.new("NodeGroupInput").outputs[0], paint.inputs["Geometry"])
group.links.new(paint.outputs["Geometry"], group.nodes.new("NodeGroupOutput").inputs[0])
kerb.modifiers.new("Paint", "NODES").node_group = group
empty = bpy.data.meshes.new("Nothing")
empty.from_pydata([(0, 0, 0)], [], [])
bpy.context.scene.collection.objects.link(bpy.data.objects.new("Nothing", empty))
found["used"] = materials_on_faces()

before = {material.name for material in bpy.data.materials}
found["curb_generator"] = load_curb_generator() is not None
found["curb_materials"] = sorted({m.name for m in bpy.data.materials} - before)
print("FOUND " + json.dumps(found))
"""


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestMaterialsInBlender(unittest.TestCase):
    """The table's rows as Blender materials, and what the faces carry."""

    @classmethod
    def setUpClass(cls):
        result = subprocess.run(
            [sys.executable, "-c", _SCRIPT, str(REPO_ROOT / "blender" / "scene")],
            capture_output=True, text=True, timeout=600,
        )
        lines = [line for line in result.stdout.splitlines() if line.startswith("FOUND ")]
        if result.returncode or not lines:
            raise AssertionError(result.stderr[-2000:] or result.stdout[-2000:])
        cls.found = json.loads(lines[-1][len("FOUND "):])

    def test_a_row_is_its_flat_colour_made_once(self):
        row = MATERIALS["Asfalt"]
        look = self.found["Asfalt"]
        self.assertTrue(self.found["once"])
        for got, want in zip(look["base"] + look["viewport"], [*row.rgb, 1.0] * 2):
            self.assertAlmostEqual(got, want, places=5)
        self.assertAlmostEqual(look["roughness"], row.roughness, places=5)
        self.assertEqual(look["alpha"], 1.0)

    def test_a_cutout_shows_at_half_opacity(self):
        """Its pattern lives in the library; Blender shows the colour, half
        seen-through (4.1)."""
        look = self.found["Hek_Gaas"]
        self.assertEqual(look["alpha"], 0.5)
        self.assertEqual(look["viewport"][3], 0.5)
        self.assertEqual(look["render_method"], "BLENDED")

    def test_a_name_outside_the_table_stops_the_build(self):
        self.assertIn("'Graniet'", self.found["unknown"])

    def test_the_faces_say_which_materials_are_used(self):
        """A slot no face uses does not count; a material a geometry node
        puts on the faces, as the curb generator puts it on the kerbs, does."""
        self.assertEqual(self.found["used"], ["Asfalt", "Staal"])

    def test_the_curb_generator_brings_no_material_outside_the_table(self):
        """The modellers' asset brings no material of its own today; should it
        ever, the table has to hold the name."""
        self.assertTrue(self.found["curb_generator"])
        self.assertLessEqual(set(self.found["curb_materials"]), set(MATERIALS))
