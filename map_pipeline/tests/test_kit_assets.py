"""The kit models in assets/kit, as blender/kit exports them.

Every piece within the triangle budget agreed for it (its node's kit_budget),
standing on the ground, one-sided, at its node's origin; every crane member
with the stretch the reader needs; every file with a builder.
"""

import json
import re
import struct
import unittest
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1]
KIT_DIR = PIPELINE / "assets" / "kit"
BUILDERS_DIR = PIPELINE / "blender" / "kit"


def _gltf(path: Path) -> dict:
    """The JSON chunk of a .glb."""
    data = path.read_bytes()
    magic, _version, _length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"{path.name} is not a binary glTF")
    length, kind = struct.unpack_from("<I4s", data, 12)
    if kind != b"JSON":
        raise ValueError(f"{path.name} has no JSON chunk first")
    return json.loads(data[20:20 + length])


def _triangles(gltf: dict, node: dict) -> int:
    return sum(gltf["accessors"][p["indices"]]["count"] // 3
               for p in gltf["meshes"][node["mesh"]]["primitives"])


def _height_range(gltf: dict, node: dict) -> tuple[float, float]:
    """Lowest and highest point, Y up as glTF has it."""
    accessors = [gltf["accessors"][p["attributes"]["POSITION"]]
                 for p in gltf["meshes"][node["mesh"]]["primitives"]]
    return min(a["min"][1] for a in accessors), max(a["max"][1] for a in accessors)


class TestKitAssets(unittest.TestCase):
    """assets/kit/*.glb against what was agreed for each piece."""

    @classmethod
    def setUpClass(cls):
        cls.files = {p.stem: _gltf(p) for p in sorted(KIT_DIR.glob("*.glb"))}

    def _nodes(self):
        for name, gltf in self.files.items():
            for node in gltf["nodes"]:
                yield name, gltf, node

    def test_there_are_kit_files(self):
        self.assertIn("bollard", self.files)
        self.assertIn("crane_kit", self.files)

    def test_every_piece_within_its_budget(self):
        for name, gltf, node in self._nodes():
            with self.subTest(file=name, node=node["name"]):
                budget = node.get("extras", {}).get("kit_budget")
                self.assertIsNotNone(budget, "no kit_budget")
                self.assertLessEqual(_triangles(gltf, node), budget)

    def test_pieces_stand_on_the_ground(self):
        # A kit of parts (the crane kit) has members on their own axes.
        for name, gltf in self.files.items():
            if len(gltf["nodes"]) != 1:
                continue
            with self.subTest(file=name):
                low, high = _height_range(gltf, gltf["nodes"][0])
                self.assertGreaterEqual(low, -0.005)
                self.assertLessEqual(low, 0.0005)
                self.assertGreater(high, 0.1)

    def test_nodes_sit_at_their_origin(self):
        for name, _gltf, node in self._nodes():
            with self.subTest(file=name, node=node["name"]):
                for key in ("translation", "rotation", "scale", "matrix"):
                    self.assertNotIn(key, node)

    def test_materials_are_one_sided(self):
        # A flipped face must show as a hole, not hide behind a two-sided material.
        for name, gltf in self.files.items():
            for material in gltf.get("materials", []):
                with self.subTest(file=name, material=material["name"]):
                    self.assertFalse(material.get("doubleSided", False))

    def test_crane_members_carry_their_stretch(self):
        gltf = self.files["crane_kit"]
        members = 0
        for node in gltf["nodes"]:
            extras = node.get("extras", {})
            if "kit_stretch_x" not in extras:
                continue
            members += 1
            with self.subTest(node=node["name"]):
                start, end = extras["kit_stretch_x"]
                self.assertLess(start, end)
                self.assertLessEqual(end, extras["kit_length_m"])
                self.assertIn(extras["kit_section"], ("unit", "fixed"))
        self.assertGreaterEqual(members, 6)

    def test_every_file_has_a_builder(self):
        # Kit("name") in blender/kit: a .glb nobody can rebuild is lost the
        # day it needs a change.
        source = "\n".join(p.read_text(encoding="utf-8") for p in BUILDERS_DIR.glob("*.py"))
        built = set(re.findall(r'Kit\("([a-z0-9_]+)"\)', source))
        built |= set(re.findall(r'build_container\("([a-z0-9_]+)"', source))
        for name, gltf in self.files.items():
            with self.subTest(file=name):
                nodes = {node["name"] for node in gltf["nodes"]}
                self.assertTrue(nodes <= built, f"no builder for {sorted(nodes - built)}")


if __name__ == "__main__":
    unittest.main()
