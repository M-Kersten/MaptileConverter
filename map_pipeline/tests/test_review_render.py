"""Tests for tools/review_render.py: the library look, the review spots, the board."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest

from tests.helpers import HAVE_BPY, REPO_ROOT

# Runs in its own Python, since importing bpy loads the whole of Blender: a
# made-up library and metadata.json in argv[2], the facts read back as JSON.
_PROBE = """
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import bpy
from PIL import Image
import review_render as tool

work = Path(sys.argv[2])
library = work / "library"
(library / "textures").mkdir(parents=True)
for name in ("set_albedo.jpg", "set_normal.png", "set_mask.png", "cut_albedo.png",
             "cut_normal.png", "cut_mask.png"):
    Image.new("RGBA" if name.endswith("albedo.png") or "mask" in name else "RGB",
              (4, 4)).save(library / "textures" / name)

def row(name, texture, kind, size_m=0.0, tint=(1.0, 1.0, 1.0)):
    files = {key: f"textures/{texture}_{key}.{'png' if key != 'albedo' or kind == 'cutout' else 'jpg'}"
             if texture else None for key in ("albedo", "normal", "mask")}
    return {"name": name, "rgb": [0.05, 0.07, 0.08], "roughness": 0.05, "texture": texture,
            "size_m": size_m, "tint": list(tint), "kind": kind, "metallic": 0.0,
            "smoothness": 0.95, **files}

(library / "materials.json").write_text(json.dumps({"version": 1, "materials": [
    row("Asfalt", "set", "opaque", 2.5, (1.5, 0.5, 0.25)),
    row("Hek_Gaas", "cut", "cutout", 1.0),
    row("Glas", None, "glass"),
]}))
bpy.ops.wm.read_factory_settings(use_empty=True)
for name in ("Asfalt", "Hek_Gaas", "Glas", "M_aerial"):
    bpy.data.materials.new(name)
aerial_nodes = len(bpy.data.materials["M_aerial"].node_tree.nodes)
dressed = tool.dress(library)

def source(socket):
    if not socket.is_linked:
        return None
    link = socket.links[0]
    node = link.from_node
    fact = {"type": node.type, "socket": link.from_socket.name,
            "operation": getattr(node, "operation", None)}
    if node.type == "TEX_IMAGE":
        fact.update(file=Path(node.image.filepath).name,
                    colourspace=node.image.colorspace_settings.name,
                    vector=source(node.inputs["Vector"]))
    if node.type == "MAPPING":
        fact.update(scale=list(node.inputs["Scale"].default_value),
                    vector=source(node.inputs["Vector"]))
    if node.type in ("MATH", "VECT_MATH"):
        fact.update(first=source(node.inputs[0]), second=source(node.inputs[1]),
                    values=[list(s.default_value) if hasattr(s.default_value, "__len__")
                            else s.default_value for s in node.inputs[:2]])
    if node.type in ("SEPARATE_COLOR", "NORMAL_MAP"):
        fact.update(colour=source(node.inputs["Color"]))
    return fact

looks = {}
for name in ("Asfalt", "Hek_Gaas", "Glas"):
    bsdf = next(n for n in bpy.data.materials[name].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    looks[name] = {socket: source(bsdf.inputs[socket]) for socket in
                   ("Base Color", "Roughness", "Metallic", "Normal", "Alpha")}
    looks[name]["values"] = {socket: list(bsdf.inputs[socket].default_value)[:3]
                             if socket == "Base Color" else bsdf.inputs[socket].default_value
                             for socket in ("Base Color", "Roughness", "Metallic")}

(work / "metadata.json").write_text(json.dumps({"review_spots": [
    {"x": 10.0, "y": 2.5, "z": 30.0, "yaw": 0.0},
    {"x": -4.0, "y": 1.7, "z": -8.0, "yaw": 90.0},
    {"x": 0.0, "y": 1.7, "z": 0.0, "yaw": 225.0},
]}))
spots = [(list(eye), heading) for eye, heading in tool.review_spots(work / "metadata.json")]
pictures = []
for number in range(3):
    pictures.append(work / f"view_{number}.png")
    Image.new("RGB", (160, 90), (40 * number, 90, 120)).save(pictures[-1])
size = tool.board(pictures, "golden_test  label", work / "test_board.jpg")
with Image.open(work / "test_board.jpg") as made:
    written = [made.format, *made.size]
print(json.dumps({"dressed": dressed, "aerial": [aerial_nodes,
                  len(bpy.data.materials["M_aerial"].node_tree.nodes)],
                  "looks": looks, "spots": spots,
                  "no_spots": tool.review_spots(work / "missing.json"),
                  "board": [*size], "written": written}))
"""


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestReviewRender(unittest.TestCase):
    """The picture must show what Unity will show: the library's look on the
    first UV map at 1 / size_m, cameras at the spots Unity will use."""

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

    def test_textured_row_tiles_tints_and_reads_the_mask(self):
        look = self.facts["looks"]["Asfalt"]
        base = look["Base Color"]
        # Albedo times tint, the tint not clamped to 1.
        self.assertEqual((base["type"], base["operation"]), ("VECT_MATH", "MULTIPLY"))
        self.assertEqual(base["first"]["file"], "set_albedo.jpg")
        self.assertEqual(base["first"]["colourspace"], "sRGB")
        self.assertEqual(base["values"][1], [1.5, 0.5, 0.25])
        # Unity's tiling: the first UV map times 1 / size_m.
        mapping = base["first"]["vector"]
        self.assertEqual((mapping["type"], mapping["vector"]["socket"]), ("MAPPING", "UV"))
        for got, want in zip(mapping["scale"], (0.4, 0.4, 1.0)):
            self.assertAlmostEqual(got, want, places=6)
        # The mask's alpha is smoothness: roughness is 1 minus it.
        roughness = look["Roughness"]
        self.assertEqual((roughness["type"], roughness["operation"]), ("MATH", "SUBTRACT"))
        self.assertEqual(roughness["values"][0], 1.0)
        self.assertEqual((roughness["second"]["file"], roughness["second"]["socket"]),
                         ("set_mask.png", "Alpha"))
        self.assertEqual(roughness["second"]["colourspace"], "Non-Color")
        self.assertEqual((look["Metallic"]["socket"], look["Metallic"]["colour"]["file"]),
                         ("Red", "set_mask.png"))
        self.assertEqual(look["Normal"]["colour"]["file"], "set_normal.png")
        self.assertEqual(look["Normal"]["colour"]["colourspace"], "Non-Color")
        self.assertIsNone(look["Alpha"])

    def test_cutout_clips_on_the_albedo_alpha(self):
        alpha = self.facts["looks"]["Hek_Gaas"]["Alpha"]
        self.assertEqual((alpha["type"], alpha["operation"]), ("MATH", "GREATER_THAN"))
        self.assertEqual((alpha["first"]["file"], alpha["first"]["socket"]),
                         ("cut_albedo.png", "Alpha"))
        self.assertEqual(alpha["values"][1], 0.5)

    def test_plain_rows_are_their_row_and_others_are_left_alone(self):
        self.assertEqual(self.facts["dressed"], 3)
        glass = self.facts["looks"]["Glas"]
        self.assertTrue(all(glass[s] is None for s in ("Base Color", "Roughness", "Alpha")))
        for got, want in zip(glass["values"]["Base Color"], (0.05, 0.07, 0.08)):
            self.assertAlmostEqual(got, want, places=6)
        self.assertAlmostEqual(glass["values"]["Roughness"], 0.05, places=6)
        aerial_before, aerial_after = self.facts["aerial"]
        self.assertEqual(aerial_before, aerial_after)

    def test_spots_from_unity_coordinates(self):
        """Unity x east, y up, z north, yaw clockwise from north, become
        Blender x east, y north, z up and a heading anticlockwise from east."""
        spots = self.facts["spots"]
        for (eye, _), want in zip(spots, ((10.0, 30.0, 2.5), (-4.0, -8.0, 1.7), (0.0, 0.0, 1.7))):
            for got, coordinate in zip(eye, want):
                self.assertAlmostEqual(got, coordinate, places=5)
        self.assertEqual(len(spots), 3)
        for (_, heading), (east, north) in zip(
            spots, ((0.0, 1.0), (1.0, 0.0), (-math.sqrt(0.5), -math.sqrt(0.5)))
        ):
            self.assertAlmostEqual(math.cos(heading), east, places=6)
            self.assertAlmostEqual(math.sin(heading), north, places=6)
        self.assertEqual(self.facts["no_spots"], [])

    def test_board_is_two_across_and_2400_wide(self):
        # Tiles of 1188 x 668 (16:9), two rows of tile and caption, the title.
        self.assertEqual(self.facts["board"], [2400, 48 + 2 * (668 + 34 + 8) + 8])
        self.assertEqual(self.facts["written"], ["JPEG", *self.facts["board"]])


if __name__ == "__main__":
    unittest.main()
