"""Tests for blender/scene/materials.py."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest

from src.materials import material
from tests.helpers import HAVE_BPY, REPO_ROOT

# Rows of the table made in Blender, read back from what Blender holds.
_MAKE = """
import json
import sys

sys.path[:0] = sys.argv[1:3]
import bpy
from scene.materials import table_material

bpy.ops.wm.read_factory_settings(use_empty=True)
looks = {}
for name in ("Asfalt", "Hek_Gaas", "Asfalt"):
    made = table_material(name)
    bsdf = made.node_tree.nodes["Principled BSDF"]
    looks[made.name] = {
        "rgb": list(bsdf.inputs["Base Color"].default_value)[:3],
        "alpha": bsdf.inputs["Alpha"].default_value,
        "viewport_alpha": made.diffuse_color[3],
        "method": made.surface_render_method,
    }
print(json.dumps({"looks": looks, "materials": len(bpy.data.materials)}))
"""


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestTableMaterialInBlender(unittest.TestCase):
    """A row of the table becomes one Blender material in its flat colour, and
    a cutout is that colour at half opacity (contract 4.1)."""

    def test_flat_colour_once_and_cutout_half_see_through(self):
        result = subprocess.run(
            [sys.executable, "-c", _MAKE, str(REPO_ROOT), str(REPO_ROOT / "blender")],
            capture_output=True, text=True, timeout=600,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        made = json.loads(result.stdout.strip().splitlines()[-1])
        # Asked for twice, made once: the ground and the harbour share Beton.
        self.assertEqual(made["materials"], 2)
        for name, alpha, method in (("Asfalt", 1.0, "DITHERED"), ("Hek_Gaas", 0.5, "BLENDED")):
            with self.subTest(material=name):
                look = made["looks"][name]
                for got, want in zip(look["rgb"], material(name).rgb):
                    self.assertAlmostEqual(got, want, places=6)
                self.assertEqual((look["alpha"], look["viewport_alpha"]), (alpha, alpha))
                self.assertEqual(look["method"], method)


if __name__ == "__main__":
    unittest.main()
