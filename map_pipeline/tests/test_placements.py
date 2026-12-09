"""Tests for src/placements.py: the manifest Unity places prefabs from."""

from __future__ import annotations

import json
import random
import re
import tempfile
import unittest
from pathlib import Path

from src.geo import BBox, GeoContext
from src.placements import KEYS, build_placements, problems, tree_size, write_placements
from src.trees import Tree, TreeSet
from tests.helpers import REPO_ROOT

ASSETS = REPO_ROOT.parent / "docs" / "ASSETS.md"
# Golden centrum: origin at RD (136700, 455900).
GEO = GeoContext.from_bbox(BBox(136500.0, 455700.0, 136900.0, 456100.0))
OFFSET = 3.0172


def _tree(x, y, nap=4.0, height=10.0, crown=3.0) -> Tree:
    return Tree(x, y, nap, height, crown, 3.0, measured=True)


def _written(trees) -> tuple[dict, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = write_placements(Path(tmp), GEO, OFFSET, trees=trees)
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


class StageTest(unittest.TestCase):
    def test_an_area_without_trees_gets_an_empty_manifest(self):
        """Unity reads the manifest whatever the area holds: no trees is an
        empty list of items, not a missing file."""
        from types import SimpleNamespace

        from src.buildings import BuildingSet
        from src.furniture import FurnitureSet
        from src.surfaces import SurfaceSet

        with tempfile.TemporaryDirectory() as tmp:
            spots = build_placements(
                Path(tmp), GEO, terrain=SimpleNamespace(center_z_nap=OFFSET),
                trees=TreeSet(), furniture=FurnitureSet(), buildings=BuildingSet(),
                surfaces=SurfaceSet(),
            )
            data = json.loads((Path(tmp) / "placements.json").read_text(encoding="utf-8"))
            self.assertFalse((Path(tmp) / "trees.json").exists())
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
