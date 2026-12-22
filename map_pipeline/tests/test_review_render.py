"""Tests for the review spots (blender/scene/review_spots.py, contract 4.3) and the
review tool (tools/review_render.py): the Unity frame, the cameras, the dressing."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.helpers import HAVE_BPY, REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "blender"))
from scene.review_spots import from_unity, to_unity  # noqa: E402


class TestReviewSpotFrame(unittest.TestCase):
    """A spot is x east, y up, z north and yaw clockwise from north, as
    TerreinLabModel and Unity's Quaternion.Euler(0, yaw, 0) read it; Blender
    is x east, y north, z up with a heading anticlockwise from east."""

    def test_blender_to_unity(self):
        self.assertEqual(to_unity((10.0, 30.0, 2.5), 0.0), {"x": 10.0, "y": 2.5, "z": 30.0, "yaw": 90.0})
        for heading_deg, yaw in ((90.0, 0.0), (180.0, 270.0), (225.0, 225.0), (285.0, 165.0), (15.0, 75.0)):
            self.assertAlmostEqual(to_unity((0, 0, 0), math.radians(heading_deg))["yaw"], yaw, places=6)

    def test_unity_to_blender_looks_where_unity_looks(self):
        for yaw in (0.0, 45.0, 90.0, 165.0, 270.0, 359.0):
            eye, heading = from_unity({"x": -4.0, "y": 1.7, "z": -8.0, "yaw": yaw})
            self.assertEqual(eye, (-4.0, -8.0, 1.7))
            # Unity's forward for that yaw, (sin, cos) in (east, north).
            self.assertAlmostEqual(math.cos(heading), math.sin(math.radians(yaw)), places=9)
            self.assertAlmostEqual(math.sin(heading), math.cos(math.radians(yaw)), places=9)

    def test_both_ways_round(self):
        for eye, heading_deg in (((124.583, -138.737, 2.97), 285.0), ((-3.0, 7.5, -1.25), 15.0), ((0, 0, 0), 0.0)):
            spot = to_unity(eye, math.radians(heading_deg))
            back, heading = from_unity(spot)
            for got, want in zip(back, eye):
                self.assertAlmostEqual(got, want, places=6)
            self.assertAlmostEqual(math.degrees(heading) % 360.0, heading_deg, places=6)
            self.assertEqual(to_unity(back, heading), spot)

    def test_the_metadata_carries_the_spots_from_the_blender_summary(self):
        """Unity's review capture reads them from metadata.json; they are found
        in the Blender stage, so they come through its summary."""
        import pipeline

        spots = [{"x": 1.0, "y": 2.7, "z": -3.0, "yaw": 165.0}]
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "blender_summary.json").write_text(
                json.dumps({"collision": {}, "review_spots": spots}), encoding="utf-8"
            )
            self.assertEqual(pipeline._blender_metadata(work), {"review_spots": spots})


# Runs in its own Python, since importing bpy loads the whole of Blender: a
# made-up output folder in argv[2], the facts read back as JSON.
_PROBE = r"""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
import bpy
from mathutils import Vector
from PIL import Image
import review_render as tool

folder = Path(sys.argv[2])
for name, mode in (("set.jpg", "RGB"), ("set_normal.png", "RGB"), ("set_ms.png", "RGBA"), ("fence.png", "RGBA")):
    Image.new(mode, (4, 4)).save(folder / name)
(folder / "materials.json").write_text(json.dumps({"version": 1, "materials": {
    "Asfalt": {"base_map": "set.jpg", "normal_map": "set_normal.png", "mask_map": "set_ms.png",
               "base_color": [0.5, 0.5, 0.5], "metallic": 0.0, "smoothness": 0.1},
    "M_fence": {"base_map": "fence.png", "base_color": [1.0, 1.0, 1.0], "metallic": 0.0,
                "smoothness": 0.4, "alpha_clip": True, "cutoff": 0.4, "double_sided": True},
    "M_kit_glass": {"base_color": [0.1569, 0.2039, 0.2275], "metallic": 0.0, "smoothness": 0.94},
}}))
bpy.ops.wm.read_factory_settings(use_empty=True)
for name in ("Asfalt", "M_fence", "M_kit_glass", "M_aerial"):
    bpy.data.materials.new(name)
aerial_nodes = len(bpy.data.materials["M_aerial"].node_tree.nodes)
mesh = bpy.data.meshes.new("Ground")
mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
mesh.uv_layers.new(name="first")
mesh.uv_layers.new(name="second").active_render = True
dressed = tool.dress(folder)


def source(socket):
    if not socket.is_linked:
        return None
    link = socket.links[0]
    node = link.from_node
    fact = {"type": node.type, "socket": link.from_socket.name, "operation": getattr(node, "operation", None)}
    if node.type == "TEX_IMAGE":
        fact.update(file=Path(node.image.filepath).name, colourspace=node.image.colorspace_settings.name,
                    alpha_mode=node.image.alpha_mode, vector=source(node.inputs["Vector"]))
    if node.type in ("MATH", "VECT_MATH"):
        fact.update(first=source(node.inputs[0]), second=source(node.inputs[1]),
                    values=[list(s.default_value) if hasattr(s.default_value, "__len__")
                            else s.default_value for s in node.inputs[:2]])
    if node.type in ("SEPARATE_COLOR", "NORMAL_MAP"):
        fact.update(colour=source(node.inputs["Color"]))
    return fact


looks = {}
for name in ("Asfalt", "M_fence", "M_kit_glass"):
    bsdf = next(n for n in bpy.data.materials[name].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    looks[name] = {socket: source(bsdf.inputs[socket]) for socket in
                   ("Base Color", "Roughness", "Metallic", "Normal", "Alpha")}
    looks[name]["values"] = {"Base Color": list(bsdf.inputs["Base Color"].default_value)[:3],
                             "Roughness": bsdf.inputs["Roughness"].default_value,
                             "Metallic": bsdf.inputs["Metallic"].default_value}

# Cameras: a baseline views.json (no pitch), a newer one, the model's own
# review spots and another build's.
lo, hi = Vector((-100.0, -100.0, -2.0)), Vector((100.0, 100.0, 40.0))
blend = folder / "model.blend"
(folder / "metadata.json").write_text(json.dumps({"review_spots": [
    {"x": 10.0, "y": 2.5, "z": 30.0, "yaw": 0.0}, {"x": 10.0, "y": 2.5, "z": 30.0, "yaw": 90.0}]}))
other = folder / "other_metadata.json"
other.write_text(json.dumps({"review_spots": [{"x": -4.0, "y": 1.7, "z": -8.0, "yaw": 225.0}]}))
baseline = folder / "baseline_views.json"
baseline.write_text(json.dumps({
    "street_1": {"eye": [124.5, -138.7, 2.97], "heading_deg": 285.0, "walls": 2},
    "facade_1": {"eye": [124.5, -138.7, 2.97], "heading_deg": 225.0, "distance_m": 4.3}}))
newer = folder / "newer_views.json"
newer.write_text(json.dumps({
    "spot_1": {"eye": [1.0, 2.0, 3.0], "heading_deg": 10.0, "pitch_deg": 0.0, "lens_mm": 24.0},
    "drone": {"eye": [5.0, 6.0, 70.0], "heading_deg": 45.0, "pitch_deg": -30.0, "lens_mm": 24.0}}))
plans = {label: tool.plan(SimpleNamespace(views=views, spots=spots), blend, lo, hi) for label, views, spots in (
    ("baseline", str(baseline), ""), ("newer", str(newer), ""), ("own", "", ""), ("other", "", str(other)),
    ("none", "", str(folder / "missing.json")))}
looking = {}
for name, recorded in plans["baseline"].items():
    cam = tool.camera(name, recorded)
    looking[name] = list(cam.rotation_euler.to_matrix() @ Vector((0.0, 0.0, -1.0)))
print(json.dumps({"dressed": dressed, "looks": looks, "first_uv_renders": mesh.uv_layers["first"].active_render,
                  "aerial": [aerial_nodes, len(bpy.data.materials["M_aerial"].node_tree.nodes)],
                  "plans": plans, "looking": looking}))
"""


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestReviewTool(unittest.TestCase):
    """The picture must show what Unity will show, from where Unity will stand."""

    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run(
                [sys.executable, "-c", _PROBE, str(REPO_ROOT / "tools"), work],
                capture_output=True, text=True, timeout=600,
            )
            if result.returncode != 0:
                raise AssertionError(result.stderr[-3000:])
            cls.facts = json.loads(result.stdout.strip().splitlines()[-1])

    def test_a_textured_entry_is_base_map_times_colour_with_its_maps(self):
        look = self.facts["looks"]["Asfalt"]
        base = look["Base Color"]
        self.assertEqual((base["type"], base["operation"]), ("VECT_MATH", "MULTIPLY"))
        self.assertEqual((base["first"]["file"], base["first"]["colourspace"]), ("set.jpg", "sRGB"))
        # The entry's colour is sRGB; Blender takes it linear: 0.5 is 0.214.
        for value in base["values"][1]:
            self.assertAlmostEqual(value, 0.2140, places=4)
        # The first UV map at its own scale: the pipeline puts the tiling in the UVs.
        self.assertIsNone(base["first"]["vector"])
        self.assertTrue(self.facts["first_uv_renders"])
        normal = look["Normal"]
        self.assertEqual(normal["type"], "NORMAL_MAP")
        self.assertEqual((normal["colour"]["file"], normal["colour"]["colourspace"]), ("set_normal.png", "Non-Color"))
        # Metal in R, smoothness in A: roughness is 1 minus it.
        self.assertEqual((look["Metallic"]["socket"], look["Metallic"]["colour"]["file"]), ("Red", "set_ms.png"))
        roughness = look["Roughness"]
        self.assertEqual((roughness["operation"], roughness["values"][0]), ("SUBTRACT", 1.0))
        self.assertEqual((roughness["second"]["file"], roughness["second"]["socket"]), ("set_ms.png", "Alpha"))
        self.assertEqual(roughness["second"]["colourspace"], "Non-Color")
        self.assertEqual(roughness["second"]["alpha_mode"], "CHANNEL_PACKED")

    def test_one_sided_faces_are_culled_from_behind(self):
        alpha = self.facts["looks"]["Asfalt"]["Alpha"]
        self.assertEqual((alpha["operation"], alpha["values"][0]), ("SUBTRACT", 1.0))
        self.assertEqual((alpha["second"]["type"], alpha["second"]["socket"]), ("NEW_GEOMETRY", "Backfacing"))

    def test_a_cutout_clips_at_its_cutoff_and_shows_both_sides(self):
        alpha = self.facts["looks"]["M_fence"]["Alpha"]
        self.assertEqual(alpha["operation"], "GREATER_THAN")
        self.assertAlmostEqual(alpha["values"][1], 0.4, places=6)
        coverage = alpha["first"]
        self.assertEqual((coverage["first"]["file"], coverage["first"]["socket"]), ("fence.png", "Alpha"))

    def test_a_plain_entry_is_its_values_and_others_keep_their_look(self):
        self.assertEqual(self.facts["dressed"], 3)
        glass = self.facts["looks"]["M_kit_glass"]
        self.assertIsNone(glass["Base Color"])
        for got, want in zip(glass["values"]["Base Color"], (0.0212, 0.0343, 0.0423)):
            self.assertAlmostEqual(got, want, places=4)
        self.assertAlmostEqual(glass["values"]["Roughness"], 0.06, places=6)
        before, after = self.facts["aerial"]
        self.assertEqual(before, after)

    def test_views_replays_a_baseline_exactly(self):
        plan = self.facts["plans"]["baseline"]
        self.assertEqual(list(plan), ["street_1", "facade_1", "drone", "overview"])
        self.assertEqual(plan["street_1"]["eye"], [124.5, -138.7, 2.97])
        # The baseline looked at eye + (cos, sin, 0.03) * 50 down the street
        # and eye + (cos, sin, 0.18) * 20 at a wall.
        for name, rise, heading in (("street_1", 0.03, 285.0), ("facade_1", 0.18, 225.0)):
            target = [math.cos(math.radians(heading)), math.sin(math.radians(heading)), rise]
            length = math.sqrt(sum(v * v for v in target))
            for got, want in zip(self.facts["looking"][name], target):
                self.assertAlmostEqual(got, want / length, places=6)
            self.assertEqual(plan[name]["lens_mm"], 24.0)

    def test_views_keeps_what_a_newer_file_recorded(self):
        plan = self.facts["plans"]["newer"]
        self.assertEqual(plan["drone"], {"eye": [5.0, 6.0, 70.0], "heading_deg": 45.0, "pitch_deg": -30.0,
                                         "lens_mm": 24.0})
        self.assertEqual(list(plan), ["spot_1", "drone", "overview"])

    def test_spots_from_the_own_metadata_or_another_builds(self):
        own, other = self.facts["plans"]["own"], self.facts["plans"]["other"]
        self.assertEqual(list(own), ["spot_1", "spot_2", "drone", "overview"])
        self.assertEqual(own["spot_1"]["eye"], [10.0, 30.0, 2.5])
        self.assertAlmostEqual(own["spot_1"]["heading_deg"], 90.0)  # yaw 0 is north
        self.assertAlmostEqual(own["spot_2"]["heading_deg"], 0.0)  # yaw 90 is east
        self.assertEqual((own["spot_1"]["pitch_deg"], own["spot_1"]["lens_mm"]), (0.0, 24.0))
        self.assertEqual(list(other), ["spot_1", "drone", "overview"])
        self.assertEqual(other["spot_1"]["eye"], [-4.0, -8.0, 1.7])
        self.assertAlmostEqual(other["spot_1"]["heading_deg"], 225.0)
        self.assertEqual(list(self.facts["plans"]["none"]), ["drone", "overview"])


if __name__ == "__main__":
    unittest.main()
