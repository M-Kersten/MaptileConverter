"""Tests of tools/review_render.py that need no Blender: the review spots and
the cameras they give, the metres a UV unit covers, the mask the dressing
reads, the library it reads, and the board."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tests.helpers import REPO_ROOT

BLENDER = ("bpy", "mathutils")


def _tool(name: str):
    """A tool as a module, loaded as it loads without Blender: a None in
    sys.modules makes its `import bpy` fail, so this process does not load the
    whole of Blender (tests/test_pipeline.py checks that it is not loaded)."""
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    saved = {key: sys.modules.get(key) for key in BLENDER}
    sys.modules.update(dict.fromkeys(BLENDER))
    try:
        spec.loader.exec_module(module)
    finally:
        for key, value in saved.items():
            if value is None:
                del sys.modules[key]
            else:
                sys.modules[key] = value
    return module


TOOL = _tool("review_render")
LIBRARY = _tool("build_library")

# Six spots as package C will write them: Unity's frame, x east, y up, z north.
SPOTS = [
    {"x": 12.5, "y": 3.2, "z": -40.0, "yaw": 0.0},
    {"x": -80, "y": 1.9, "z": 15, "yaw": 90},
    {"x": 101.25, "y": 2.4, "z": 77.5, "yaw": 180.0},
    {"x": 0.0, "y": 1.7, "z": 0.0, "yaw": 270.0},
    {"x": -150.0, "y": 0.9, "z": -120.0, "yaw": 45.0},
    {"x": 60.0, "y": 5.1, "z": 160.0, "yaw": 359.5},
]


class TestReviewSpots(unittest.TestCase):
    def _metadata(self, folder: Path, document: dict) -> Path:
        path = folder / "metadata.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def test_the_spots_of_the_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._metadata(Path(tmp), {"contract": 1, "review_spots": SPOTS})
            spots = TOOL.review_spots(path)
        self.assertEqual(len(spots), 6)
        self.assertEqual(spots[1], {"x": -80.0, "y": 1.9, "z": 15.0, "yaw": 90.0})
        self.assertTrue(all(isinstance(v, float) for spot in spots for v in spot.values()))

    def test_a_model_without_spots_has_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(TOOL.review_spots(folder / "metadata.json"), [])
            self.assertEqual(TOOL.review_spots(self._metadata(folder, {"contract": 1})), [])
            self.assertEqual(TOOL.review_spots(self._metadata(folder, {"review_spots": []})), [])

    def test_a_spot_without_its_numbers_stops_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            for spots in ([{"x": 1.0, "y": 2.0, "z": 3.0}], [{"x": "a", "y": 2, "z": 3, "yaw": 0}]):
                path = self._metadata(Path(tmp), {"review_spots": spots})
                with self.assertRaises(SystemExit):
                    TOOL.review_spots(path)

    def test_a_spot_is_a_camera_in_the_blends_frame(self):
        """Unity's y is the .blend's z, Unity's z its y; yaw turns clockwise
        from north, a heading counter-clockwise from east."""
        eye, heading = TOOL.spot_view({"x": 12.5, "y": 3.2, "z": -40.0, "yaw": 0.0})
        self.assertEqual(eye, (12.5, -40.0, 3.2))
        s = math.sqrt(0.5)
        for yaw, (dx, dy) in ((0, (0, 1)), (90, (1, 0)), (180, (0, -1)), (270, (-1, 0)), (45, (s, s))):
            eye, heading = TOOL.spot_view({"x": 0.0, "y": 1.7, "z": 0.0, "yaw": float(yaw)})
            target = TOOL.look_at(eye, heading, 0.0)
            self.assertAlmostEqual(target[0], dx, places=9, msg=f"yaw {yaw}")
            self.assertAlmostEqual(target[1], dy, places=9, msg=f"yaw {yaw}")
            self.assertAlmostEqual(target[2], 1.7, places=9)

    def test_a_camera_looks_up_by_its_rise(self):
        target = TOOL.look_at((5.0, 6.0, 2.0), 0.0, TOOL.STREET_RISE)
        self.assertAlmostEqual(target[2] - 2.0, TOOL.STREET_RISE)


def _square(size: float = 10.0) -> np.ndarray:
    """A flat square, `size` metres, as two triangles."""
    a, b, c, d = (0.0, 0.0, 0.0), (size, 0.0, 0.0), (size, size, 0.0), (0.0, size, 0.0)
    return np.array([[a, b, c], [a, c, d]])


def _from_above(corners: np.ndarray, metres: float = 400.0) -> np.ndarray:
    """The photo's UV: x and y over `metres`, seen from above."""
    return corners[..., :2] / metres + 0.5


class TestUvScale(unittest.TestCase):
    def test_ground_under_the_photo_uv(self):
        metres, share = TOOL.uv_scale(_square(), _from_above(_square()))
        self.assertAlmostEqual(metres, 400.0, places=6)
        self.assertAlmostEqual(share, 1.0)

    def test_a_turned_uv_keeps_its_scale(self):
        turn = math.radians(30.0)
        xy = _square()[..., :2]
        uv = np.stack([np.cos(turn) * xy[..., 0] - np.sin(turn) * xy[..., 1],
                       np.sin(turn) * xy[..., 0] + np.cos(turn) * xy[..., 1]], -1) / 2.0
        metres, share = TOOL.uv_scale(_square(), uv)
        self.assertAlmostEqual(metres, 2.0, places=9)
        self.assertAlmostEqual(share, 1.0)

    def test_a_wall_under_the_photo_uv_does_not_count(self):
        """Seen from above a wall is a line: its texture would be streaks."""
        wall = _square()[..., [0, 2, 1]]  # the square stood up in the plane y = 0
        corners = np.concatenate([_square(), wall])
        metres, share = TOOL.uv_scale(corners, _from_above(corners))
        self.assertAlmostEqual(metres, 400.0, places=6)
        self.assertAlmostEqual(share, 0.5)

    def test_a_slope_counts_up_to_the_tolerance(self):
        for degrees, counts in ((30.0, True), (45.0, False)):
            ramp = _square().copy()
            ramp[..., 2] = ramp[..., 1] * math.tan(math.radians(degrees))
            metres, share = TOOL.uv_scale(ramp, _from_above(ramp))
            self.assertAlmostEqual(metres, 400.0, places=6, msg=f"{degrees} degrees")
            self.assertEqual(share, 1.0 if counts else 0.0, msg=f"{degrees} degrees")

    def test_a_stretched_uv_does_not_count(self):
        xy = _square()[..., :2]
        metres, share = TOOL.uv_scale(_square(), xy / [2.0, 3.0])
        self.assertAlmostEqual(metres, 2.0)
        self.assertEqual(share, 0.0)

    def test_an_atlas_does_not_count(self):
        """Every face a patch of its own size, as the facade tiles have."""
        rng = np.random.default_rng(7)
        corners = np.concatenate([_square() + [10.0 * k, 0.0, 0.0] for k in range(40)])
        uv = np.concatenate([_square()[..., :2] * rng.uniform(0.02, 0.5) for _ in range(40)])
        metres, share = TOOL.uv_scale(corners, uv)
        self.assertLess(share, 0.5)

    def test_uvs_in_one_point_give_no_scale(self):
        self.assertEqual(TOOL.uv_scale(_square(), np.full((2, 3, 2), 0.5)), (0.0, 0.0))


class TestMask(unittest.TestCase):
    def test_the_dressing_reads_what_the_sets_arm_map_says(self):
        """build_library packs a set's arm map (occlusion, roughness,
        metallic) into the mask; the dressing reads metallic and roughness
        back out of it."""
        arm = np.array([[[10, 200, 0], [60, 120, 255]], [[255, 0, 30], [128, 64, 7]]], dtype=np.uint8)
        mask = LIBRARY.mask_from_arm(arm) / 255.0
        read = {socket: 1.0 - mask[..., channel] if inverted else mask[..., channel]
                for socket, channel, inverted in TOOL.MASK_INPUTS}
        self.assertEqual(set(read), {"Metallic", "Roughness"})
        np.testing.assert_allclose(read["Metallic"], arm[..., 2] / 255.0)
        np.testing.assert_allclose(read["Roughness"], arm[..., 1] / 255.0)


class TestLibrary(unittest.TestCase):
    def _library(self, folder: Path) -> None:
        (folder / "textures").mkdir()
        files = {key: f"textures/set_{key}.png" for key in ("albedo", "normal", "mask")}
        for name in files.values():
            (folder / name).write_bytes(b"")
        rows = [{"name": "Asfalt", "texture": "set", **files},
                {"name": "Water", "texture": "", "albedo": "", "normal": "", "mask": ""}]
        (folder / "materials.json").write_text(json.dumps({"contract": 1, "materials": rows}),
                                               encoding="utf-8")

    def test_rows_by_name_with_their_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self._library(folder)
            library = TOOL.load_library(folder)
            self.assertEqual(library["Asfalt"]["mask"], (folder / "textures" / "set_mask.png").resolve())
            self.assertEqual(library["Water"]["albedo"], "")

    def test_a_missing_library_or_file_stops_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(SystemExit):
                TOOL.load_library(folder)
            self._library(folder)
            (folder / "textures" / "set_normal.png").unlink()
            with self.assertRaises(SystemExit):
                TOOL.load_library(folder)


class TestBoard(unittest.TestCase):
    def _views(self, folder: Path, names) -> Path:
        folder.mkdir(parents=True)
        for name in names:
            Image.new("RGB", (16, 9), (40, 80, 120)).save(folder / f"{name}.png")
        return folder

    def test_one_set_four_views_to_a_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self._views(Path(tmp) / "p13" / "centrum", [
                "overview", "street_2", "facade_1", "street_10", "drone", "street_1", "facade_2", "street_3"])
            rows = TOOL.board_rows([folder])
        self.assertEqual([[path.stem for path, _ in row] for row in rows], [
            ["street_1", "street_2", "street_3", "street_10"],
            ["facade_1", "facade_2", "drone", "overview"]])
        self.assertEqual(rows[0][0][1], "centrum · p13 · street_1")

    def test_two_sets_a_view_to_a_row_the_earlier_on_the_left(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = self._views(Path(tmp) / "baseline" / "centrum", ["street_1", "drone"])
            after = self._views(Path(tmp) / "p13" / "centrum", ["street_1", "street_2", "drone"])
            rows = TOOL.board_rows([before, after])
        self.assertEqual([[None if path is None else path.parent.parent.name for path, _ in row]
                          for row in rows],
                         [["baseline", "p13"], [None, "p13"], ["baseline", "p13"]])
        self.assertEqual([row[1][1] for row in rows],
                         ["centrum · p13 · street_1", "centrum · p13 · street_2", "centrum · p13 · drone"])
        self.assertEqual(rows[1][0][1], "centrum · baseline · street_2")

    def test_the_board_is_one_jpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = self._views(Path(tmp) / "baseline" / "centrum", ["street_1", "drone"])
            after = self._views(Path(tmp) / "p13" / "centrum", ["street_1", "street_2", "drone"])
            path = Path(tmp) / "boards" / "centrum.jpg"
            size = TOOL.write_board(path, [before, after])
            self.assertEqual(size, (2 * TOOL.TILE_W, TOOL.TITLE_H + 3 * (TOOL.TILE_H + TOOL.CAPTION_H)))
            with Image.open(path) as board:
                self.assertEqual((board.format, board.size), ("JPEG", size))
            with self.assertRaises(SystemExit):
                TOOL.write_board(path, [Path(tmp) / "empty"])


if __name__ == "__main__":
    unittest.main()
