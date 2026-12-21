"""The kit's reader (src/kit_models.py) and the Blender stage's side of it
(blender/scene/kit_models.py): the .glb files read the way they were
modelled, packed for Blender, and placed the way the furniture expects.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.test_kit_assets import KIT_DIR, _gltf, _triangles

PIPELINE = Path(__file__).resolve().parents[1]


def _blender_side():
    """blender/scene/kit_models.py, which needs nothing Blender has and Python lacks."""
    path = PIPELINE / "blender" / "scene" / "kit_models.py"
    spec = importlib.util.spec_from_file_location("blender_kit_models", path)
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


class TestKitModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.kit_models import load_kit

        cls.kit = load_kit()

    def test_every_node_is_read_with_all_its_triangles(self):
        expected = {}
        for path in sorted(KIT_DIR.glob("*.glb")):
            gltf = _gltf(path)
            for node in gltf["nodes"]:
                if "mesh" in node:
                    expected[node["name"]] = _triangles(gltf, node)
        self.assertEqual({n: len(p.faces) for n, p in self.kit.items()}, expected)

    def test_pieces_stand_z_up_on_their_foot(self):
        """glTF's Y up undone: a bollard is 0.9 m tall in Z, its foot at 0."""
        bollard = self.kit["bollard"]
        self.assertAlmostEqual(bollard.vertices[:, 2].min(), 0.0, places=4)
        self.assertAlmostEqual(bollard.height, 0.9, places=4)
        # The lamp's arm reaches out along +X, as modelled.
        self.assertGreater(self.kit["lamppost"].vertices[:, 0].max(), 1.0)

    def test_normals_face_out_of_the_winding(self):
        for name, piece in self.kit.items():
            tris = piece.triangles()
            facing = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            agree = np.einsum("ij,ij->i", facing, piece.corner_normals().mean(axis=1)) > 0
            self.assertGreater(agree.mean(), 0.98, name)

    def test_a_stretched_pole_keeps_its_head(self):
        lamp = self.kit["lamppost"]
        tall = lamp.stretched_z(8.0)
        self.assertAlmostEqual(tall.height, 8.0, places=6)
        # The arm and head moved up whole: as long, and as deep, as before.
        head = lamp.vertices[:, 2] > lamp.extras["kit_stretch_z"][1]
        np.testing.assert_allclose(tall.vertices[head, :2], lamp.vertices[head, :2])
        np.testing.assert_allclose(tall.vertices[head, 2] - lamp.vertices[head, 2], 8.0 - lamp.height)

    def test_a_mirror_turns_the_faces_round(self):
        bin_ = self.kit["bin"]
        mirrored = bin_.scaled(-1.0, 1.0, 1.0)
        tris = mirrored.triangles()
        facing = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        agree = np.einsum("ij,ij->i", facing, mirrored.corner_normals().mean(axis=1)) > 0
        self.assertGreater(agree.mean(), 0.98)

    def test_blender_reads_back_what_was_packed(self):
        from src.kit_models import write_kit_models

        with tempfile.TemporaryDirectory() as folder:
            path = write_kit_models(Path(folder))
            models = _blender_side().load_models(path)
        self.assertEqual(set(models), set(self.kit))
        chair, packed = self.kit["terrace_chair"], models["terrace_chair"]
        np.testing.assert_allclose(packed.vertices, chair.vertices, atol=1e-5)
        self.assertEqual(list(packed.face_material), list(chair.face_material_names()))
        self.assertEqual(models["statue_plinth"].extras, self.kit["statue_plinth"].extras)

    def test_a_placed_model_turns_and_takes_its_patches(self):
        from src.kit_models import write_kit_models

        side = _blender_side()
        with tempfile.TemporaryDirectory() as folder:
            models = side.load_models(write_kit_models(Path(folder)))
        uv = {"metal": (0.1, 0.9), "white": (0.7, 0.5), "black": (0.9, 0.5), "blue": (0.5, 0.3)}
        # Turned a quarter: the lamp's arm, +X, points along +Y.
        lamp = side.place(models["lamppost"], 10.0, 20.0, 1.0, np.pi / 2, uv)
        self.assertAlmostEqual(lamp.vertices[:, 1].max() - 20.0, 1.5, places=4)
        self.assertLess(np.abs(lamp.vertices[:, 0] - 10.0).max(), 0.2)
        self.assertAlmostEqual(lamp.vertices[:, 2].min(), 1.0, places=5)
        # A bike's frame takes the colour it is given.
        bike = side.place(models["bicycle"], 0.0, 0.0, 0.0, 0.0, uv, swaps={"swap_frame": "blue"})
        frame = np.asarray(models["bicycle"].face_material) == "swap_frame"
        np.testing.assert_allclose(bike.face_uv[frame], np.tile(uv["blue"], (frame.sum(), 1)))


class TestHarbourKit(unittest.TestCase):
    """The cranes and containers, assembled from the kit."""

    def test_cranes_come_in_their_paints_with_normals(self):
        from src import harbour_kit as kit

        along = np.array([np.cos(0.5), np.sin(0.5)])
        parts = kit.gantry_crane((0.0, 0.0), along, 20.0, 3.0, 28.0, 4.0)
        paints = {p for _, p, _ in parts}
        self.assertTrue(paints <= set(kit.PAINT_MATERIALS), paints)
        self.assertIn("Kraan_Kabel", paints)
        for tris, _, normals in parts:
            self.assertEqual(tris.shape, normals.shape)
        top = max(t[:, :, 2].max() for t, _, _ in parts)
        self.assertAlmostEqual(top, 28.0, delta=0.05)

    def test_a_stacked_container_has_no_floor_and_no_roof(self):
        from src import harbour_kit as kit

        top, _ = kit.container((0.0, 0.0), (1.0, 0.0), kit.CONTAINER_20_M, 0.0, roof=True)
        inner, _ = kit.container((0.0, 0.0), (1.0, 0.0), kit.CONTAINER_20_M, 0.0, roof=False)
        self.assertLess(len(inner), len(top))
        # 20 ft less a finger: 5.98 m long, 2.38 m wide.
        self.assertAlmostEqual(np.ptp(top[:, :, 0]), kit.CONTAINER_20_M - 0.08, places=3)
        self.assertAlmostEqual(np.ptp(top[:, :, 1]), kit.CONTAINER_WIDTH_M - 0.06, places=3)


if __name__ == "__main__":
    unittest.main()
