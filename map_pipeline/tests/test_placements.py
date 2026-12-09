"""Tests for src/placements.py: the manifest Unity places prefabs from, and
the review spots."""

from __future__ import annotations

import json
import math
import random
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.buildings import Building, BuildingSet
from src.furniture import FurnitureSet
from src.geo import BBox, GeoContext
from src.placements import (
    KEYS, build_placements, furniture_items, landmark_items, problems, review_spots,
    tree_items, tree_size, tree_yaw, write_placements,
)
from src.surfaces import CLASS_CYCLE, CLASS_FOOTPATH, CLASS_ROAD, RoadPart, SurfaceSet
from src.trees import Tree, TreeSet
from tests.helpers import REPO_ROOT, _process_namespace, _rect_ring

ASSETS = REPO_ROOT.parent / "docs" / "ASSETS.md"
# Golden centrum: origin at RD (136700, 455900).
GEO = GeoContext.from_bbox(BBox(136500.0, 455700.0, 136900.0, 456100.0))
OFFSET = 3.0172


def _tree(x, y, nap=4.0, height=10.0, crown=3.0, form="deciduous") -> Tree:
    return Tree(x, y, nap, height, crown, 3.0, measured=True, form=form)


def _written(trees) -> tuple[dict, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = write_placements(Path(tmp), GEO, OFFSET, tree_items(trees, GEO, OFFSET))
        text = path.read_text(encoding="utf-8")
    return json.loads(text), text


def _some_trees(count=40, seed=7) -> list[Tree]:
    rng = random.Random(seed)
    trees = [
        _tree(136500 + rng.uniform(0, 400), 455700 + rng.uniform(0, 400),
              height=rng.uniform(3, 30), crown=rng.uniform(1, 6))
        for _ in range(count)
    ]
    # Two trees in one decimetre: the same source for the id.
    return trees + [_tree(136600.01, 455800.01), _tree(136600.03, 455800.02, height=12.0)]


def _road(x0, y0, x1, y1, surface=CLASS_ROAD) -> RoadPart:
    return RoadPart([_rect_ring(x0, y0, x1, y1)], surface)


def _block(identifier, x0, y0, x1, y1, ground=2.0, top=12.0) -> Building:
    corners = [(x0, y0, top), (x1, y0, top), (x1, y1, top), (x0, y1, top)]
    roof = np.array([[corners[0], corners[1], corners[2]], [corners[0], corners[2], corners[3]]])
    return Building(identifier, np.zeros((0, 3, 3)), roof, ground, top, 3)


class SizeTest(unittest.TestCase):
    def test_a_height_on_a_bound_takes_the_larger_size(self):
        for height, size in (
            (0.0, "s"), (7.99, "s"), (8.0, "m"), (13.99, "m"), (14.0, "l"),
            (21.99, "l"), (22.0, "xl"), (45.0, "xl"),
        ):
            self.assertEqual(tree_size(height), size, height)


class ManifestTest(unittest.TestCase):
    def test_items_are_flat_and_the_file_is_contract_4_5(self):
        data, _ = _written(_some_trees())
        self.assertEqual(problems(data), [])
        self.assertEqual(len(data["items"]), 42)
        for entry in data["items"]:
            self.assertTrue(all(isinstance(v, (str, float)) for v in entry.values()), entry)
            self.assertIn(entry["key"], KEYS)

    def test_the_check_finds_what_unity_could_not_read(self):
        data, _ = _written(_some_trees(3))
        nested = dict(data, items=[dict(data["items"][0], x={"value": 1.0})])
        self.assertTrue(problems(nested))
        unknown = dict(data, items=[dict(data["items"][0], key="tree.palm.m")])
        self.assertTrue(problems(unknown))
        twice = dict(data, items=[data["items"][0], data["items"][0]])
        self.assertTrue(problems(twice))

    def test_ids_come_from_the_data(self):
        trees = _some_trees()
        data, text = _written(trees)
        ids = [entry["id"] for entry in data["items"]]
        self.assertEqual(len(set(ids)), len(ids))
        shuffled = trees[:]
        random.Random(3).shuffle(shuffled)
        self.assertEqual(_written(shuffled)[1], text)
        # A tree that goes takes only its own id with it.
        fewer, _ = _written(trees[1:])
        before = {(e["x"], e["z"]): e["id"] for e in data["items"]}
        for entry in fewer["items"]:
            self.assertEqual(entry["id"], before[(entry["x"], entry["z"])])

    def test_a_tree_lands_at_unity_east_up_north(self):
        data, _ = _written([_tree(136790.986, 455777.627, nap=4.428, height=15.13, crown=3.93)])
        self.assertEqual(data["origin_rd"], [136700.0, 455900.0])
        self.assertEqual(data["ground_z_offset_nap"], OFFSET)
        entry = data["items"][0]
        self.assertEqual(
            (entry["x"], entry["y"], entry["z"]), (90.986, round(4.428 - OFFSET, 3), -122.373)
        )
        self.assertEqual((entry["key"], entry["h"], entry["w"]), ("tree.deciduous.l", 15.13, 7.86))

    def test_a_conifer_is_keyed_as_one(self):
        data, _ = _written([_tree(136700.0, 455900.0, height=9.0, form="conifer")])
        self.assertEqual(data["items"][0]["key"], "tree.conifer.m")


class HeadingTest(unittest.TestCase):
    def test_a_tree_faces_the_way_its_stand_in_is_turned(self):
        """The stand-in is turned anticlockwise by its spin and a yaw is
        clockwise: the same angle the other way round."""
        blender = _process_namespace({"_tree_dice", "_tree_instance", "TREE_TRUNK_FRACTIONS",
                                      "TREE_SHAPES_PER_KIND"})
        rng = np.random.default_rng(5)
        for x, y in zip(rng.uniform(100000, 200000, 300), rng.uniform(380000, 470000, 300)):
            spin = blender["_tree_instance"](np.float64(x), np.float64(y), 12.0, 4.0)["spin"]
            turn = (tree_yaw(x, y) + math.degrees(spin)) % 360.0
            self.assertLess(min(turn, 360.0 - turn), 1e-6, (x, y))
        yaws = [tree_yaw(x, 455900.0) for x in np.linspace(136500, 136900, 200)]
        self.assertGreater(np.std(yaws), 80.0, "every tree is turned alike")

    def test_furniture_faces_the_nearest_road(self):
        """A road along x with a cycle path south of it, one along y, and a
        footpath beside the first and one far from both. Beside a road a piece
        faces it; on one, it faces into it; a footpath counts only with no
        road near."""
        roads = [
            _road(136600, 455890, 136800, 455900), _road(136600, 455870, 136800, 455874, CLASS_CYCLE),
            _road(136840, 455700, 136850, 456100),
            _road(136600, 455903, 136800, 455910, CLASS_FOOTPATH),
            _road(136600, 456000, 136606, 456100, CLASS_FOOTPATH),
        ]
        spots = {
            "lamppost": ((136700.0, 455905.0), 180.0),  # on the footpath beside the road
            "bench": ((136700.0, 455876.0), 180.0),     # just north of the cycle path
            "cabinet": ((136856.0, 456000.0), 270.0),   # east of the road along y
            "bollard": ((136700.0, 455899.0), 180.0),   # on the road, by its north edge
            "sign": ((136610.0, 456050.0), 270.0),      # by the far footpath
        }
        furniture = FurnitureSet(
            xy=np.array([xy for xy, _ in spots.values()]), ground_z_nap=np.full(len(spots), 2.0),
            kind=list(spots), source_id=[f"G{i}" for i in range(len(spots))],
        )
        items = {e["key"]: e for e in furniture_items(furniture, GEO, OFFSET, roads)}
        for kind, (_, yaw) in spots.items():
            self.assertEqual(items[f"furniture.{kind}"]["yaw"], yaw, kind)
        self.assertEqual(items["furniture.lamppost"]["h"], 5.0)
        manifest = {"version": 1, "origin_rd": [1.0, 2.0], "ground_z_offset_nap": OFFSET,
                    "items": list(items.values())}
        self.assertEqual(problems(manifest), [])

    def test_a_piece_keeps_its_id_when_the_survey_moves_it(self):
        def ids(x):
            furniture = FurnitureSet(xy=np.array([[x, 455905.0], [136650.0, 455905.0]]),
                                     ground_z_nap=np.zeros(2), kind=["bench", "bench"],
                                     source_id=["G0344.abc", ""])
            return [e["id"] for e in furniture_items(furniture, GEO, OFFSET, [])]

        self.assertEqual(ids(136700.0), ids(136700.4))
        self.assertTrue(all(i.startswith("f") for i in ids(136700.0)))


class LandmarkTest(unittest.TestCase):
    def test_a_landmark_stands_on_its_ground_in_the_middle_of_its_outline(self):
        buildings = BuildingSet([
            _block("NL.IMBAG.Pand.0344100000039864", 136790, 455770, 136810, 455800, top=106.0),
            _block("NL.IMBAG.Pand.0344100000000001", 136600, 455800, 136620, 455820),
        ])
        items = landmark_items(buildings, ["0344100000039864", "0344100000005581"], GEO, OFFSET)
        self.assertEqual(len(items), 1)
        entry = items[0]
        self.assertEqual(entry["key"], "landmark.0344100000039864")
        self.assertEqual((entry["x"], entry["y"], entry["z"]), (100.0, round(2.0 - OFFSET, 3), -115.0))
        self.assertEqual((entry["yaw"], entry["h"]), (0.0, 104.0))
        self.assertRegex(entry["id"], r"l\d{6}")


class ReviewSpotTest(unittest.TestCase):
    """A town of three streets each way, 12 m wide, with a block of
    buildings between them set 3 m back from the road."""

    LINES = (136600.0, 136700.0, 136800.0)
    ROWS = (455800.0, 455900.0, 456000.0)

    def _town(self):
        roads = [_road(x - 6, 455700, x + 6, 456100) for x in self.LINES]
        roads += [_road(136500, y - 6, 136900, y + 6) for y in self.ROWS]
        edges = (136500.0, *self.LINES, 136900.0)
        rows = (455700.0, *self.ROWS, 456100.0)
        blocks = [
            _block(f"NL.IMBAG.Pand.{i:016d}", x0 + 9, y0 + 9, x1 - 9, y1 - 9)
            for i, ((x0, x1), (y0, y1)) in enumerate(
                (x, y) for x in zip(edges, edges[1:]) for y in zip(rows, rows[1:])
            )
        ]
        terrain = SimpleNamespace(center_z_nap=OFFSET,
                                  surface=lambda x, y: np.full(np.shape(x), 2.0))
        return roads, BuildingSet(blocks), terrain

    def test_six_spots_on_the_streets_looking_along_them(self):
        roads, buildings, terrain = self._town()
        spots = review_spots(GEO, terrain, roads, buildings)
        self.assertEqual(len(spots), 6)
        self.assertEqual(spots, review_spots(GEO, terrain, roads, buildings))
        for spot in spots:
            self.assertEqual(set(spot), {"x", "y", "z", "yaw"})
            self.assertAlmostEqual(spot["y"], 2.0 + 1.7 - OFFSET, places=3)
            x, y = GEO.local_to_rd(spot["x"], spot["z"])
            on_line = min(abs(x - line) for line in self.LINES) <= 6
            on_row = min(abs(y - row) for row in self.ROWS) <= 6
            self.assertTrue(on_line or on_row, spot)
            if on_line and not on_row:
                self.assertIn(spot["yaw"], (0.0, 180.0), spot)
            if on_row and not on_line:
                self.assertIn(spot["yaw"], (90.0, 270.0), spot)
        gaps = [math.dist((a["x"], a["z"]), (b["x"], b["z"]))
                for i, a in enumerate(spots) for b in spots[i + 1:]]
        self.assertGreater(min(gaps), 40.0, "the spots bunch up")

    def test_an_area_without_streets_has_no_spots(self):
        _, buildings, terrain = self._town()
        footpath = [_road(136600, 455700, 136612, 456100, CLASS_FOOTPATH)]
        self.assertEqual(review_spots(GEO, terrain, footpath, buildings), [])


class StageTest(unittest.TestCase):
    def test_an_area_without_trees_gets_an_empty_manifest(self):
        """Unity reads the manifest whatever the area holds: no trees is an
        empty list of items, not a missing file, and nothing else is written."""
        with tempfile.TemporaryDirectory() as tmp:
            spots = build_placements(
                Path(tmp), GEO, terrain=SimpleNamespace(center_z_nap=OFFSET),
                trees=TreeSet(), furniture=FurnitureSet(), buildings=BuildingSet(),
                surfaces=SurfaceSet(), landmarks=["0344100000039864"],
            )
            data = json.loads((Path(tmp) / "placements.json").read_text(encoding="utf-8"))
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["placements.json"])
        self.assertEqual(problems(data), [])
        self.assertEqual(data["items"], [])
        self.assertEqual(data["ground_z_offset_nap"], OFFSET)
        self.assertEqual(spots, [])


class AssetsTest(unittest.TestCase):
    def test_the_key_list_and_assets_md_agree(self):
        text = ASSETS.read_text(encoding="utf-8")
        start = text.index("\n## 4. ")
        sections = text[start:text.index("\n## 6. ", start)]
        listed = set(re.findall(r"`((?:tree|furniture)\.[a-z_.]+)`", sections))
        self.assertEqual(listed, set(KEYS))


if __name__ == "__main__":
    unittest.main()
