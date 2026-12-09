"""Tests for src/trees.py: building the trees and their settings.

Finding the trees the BGT never registered is in test_trees_detection.py.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.geo import BBox
from tests.helpers import types_namespace


class TestTrees(unittest.TestCase):
    def test_superseded_versions_are_dropped(self):
        """The BGT returns every past version; only the current one is a tree."""
        from src.trees import TreeSet

        features = [
            {"properties": {"lokaal_id": "a", "eind_registratie": "2022-01-01"},
             "geometry": {"type": "Point", "coordinates": [136100, 455100]}},
            {"properties": {"lokaal_id": "a", "eind_registratie": None},
             "geometry": {"type": "Point", "coordinates": [136100, 455100]}},
            {"properties": {"lokaal_id": "b", "eind_registratie": None},
             "geometry": {"type": "Point", "coordinates": [136200, 455200]}},
        ]
        result = TreeSet()
        kept = []
        seen = set()
        for feature in features:
            properties = feature["properties"]
            if properties.get("eind_registratie"):
                result.superseded_dropped += 1
                continue
            if properties["lokaal_id"] in seen:
                result.superseded_dropped += 1
                continue
            seen.add(properties["lokaal_id"])
            kept.append(feature)

        self.assertEqual(len(kept), 2)
        self.assertEqual(result.superseded_dropped, 1)

    def test_one_tree_registered_twice_is_one_tree(self):
        """Two register rows, two identifiers, one spot to the centimetre:
        Utrecht Centraal has two. Drawn twice, the crowns grow through each
        other, and the duplicate check fails the run."""
        from unittest import mock

        from src import trees as trees_module
        from src.geo import BBox

        page = {"features": [
            {"properties": {"lokaal_id": "a"},
             "geometry": {"type": "Point", "coordinates": [50.0, 50.0]}},
            {"properties": {"lokaal_id": "b"},
             "geometry": {"type": "Point", "coordinates": [50.001, 50.002]}},
            {"properties": {"lokaal_id": "c"},
             "geometry": {"type": "Point", "coordinates": [60.0, 50.0]}},
        ]}
        cfg = {"api_url": "x", "page_limit": 10, "timeout_s": 1, "max_retries": 0,
               "max_pages": 1, "detect": False, "min_height_m": 2.0, "max_height_m": 30.0,
               "default_height_m": 7.0, "crown_radius_ratio": 0.25,
               "trunk_height_ratio": 0.3, "crown_search_m": 2.0}
        terrain = types_namespace(
            geotiff_path=None, surface=lambda x, y: np.zeros(len(np.atleast_1d(x))),
        )
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(trees_module, "iter_bgt_pages", lambda *a, **k: [page]), \
                mock.patch.object(trees_module, "_load_ndsm",
                                  lambda *a, **k: (np.full((100, 100), 9.0), (0, 0, 100, 100))):
            result = trees_module.build_trees(
                BBox(0.0, 0.0, 100.0, 100.0), Path(tmp), trees_cfg=cfg, terrain=terrain,
            )
        self.assertEqual(len(result), 2)

    def test_a_found_tree_is_kept_off_an_outline_and_a_registered_one_is_not(self):
        """The roof over a station platform has a ragged edge, which is what
        the canopy model takes a tree for: 277 stood on the platforms of
        Utrecht Centraal. The detector keeps off the outlines it is given. A
        tree the BGT registers there is another matter -- the six over those
        platforms stand in planters on the footbridge -- and stays."""
        from unittest import mock

        import shapely

        from src import trees as trees_module
        from src.geo import BBox

        page = {"features": [
            {"properties": {"lokaal_id": "a"},
             "geometry": {"type": "Point", "coordinates": [22.0, 50.0]}},
        ]}
        cfg = {"api_url": "x", "page_limit": 10, "timeout_s": 1, "max_retries": 0,
               "max_pages": 1, "detect": True, "min_height_m": 2.0, "max_height_m": 30.0,
               "default_height_m": 7.0, "crown_radius_ratio": 0.25,
               "trunk_height_ratio": 0.3, "crown_search_m": 2.0}
        terrain = types_namespace(
            geotiff_path=None, surface=lambda x, y: np.zeros(len(np.atleast_1d(x))),
        )
        found = (np.array([[30.0, 50.0], [70.0, 50.0]]), np.array([8.0, 9.0]))
        platform = shapely.box(10.0, 40.0, 40.0, 60.0)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(trees_module, "iter_bgt_pages", lambda *a, **k: [page]), \
                mock.patch.object(trees_module, "detect_trees", lambda *a, **k: found), \
                mock.patch.object(trees_module, "_load_ndsm",
                                  lambda *a, **k: (np.full((100, 100), 9.0), (0, 0, 100, 100))):
            result = trees_module.build_trees(
                BBox(0.0, 0.0, 100.0, 100.0), Path(tmp), trees_cfg=cfg, terrain=terrain,
                keep_off=[platform],
            )
        spots = sorted((t.x, t.detected) for t in result.trees)
        self.assertEqual(spots, [(22.0, False), (70.0, True)])
        self.assertEqual(result.kept_off, 1)
        self.assertEqual(result.stats()["kept_off"], 1)
        self.assertIn("1 found where no tree stands", trees_module._summary_line(result))

    def test_building_mask_covers_roofs(self):
        from src.buildings import Building, BuildingSet
        from src.trees import _rasterize_buildings

        roof = np.array([[[10, 10, 5], [30, 10, 5], [30, 30, 5]]], dtype=float)
        building = Building(
            identifier="x",
            wall_tris=np.zeros((0, 3, 3)),
            roof_tris=roof,
            ground_z_nap=0.0,
            roof_max_nap=5.0,
            floors=1,
        )
        mask = _rasterize_buildings(
            BuildingSet(buildings=[building]), (0.0, 0.0, 40.0, 40.0), (40, 40)
        )
        # Inside the triangle is masked, well outside it is not.
        self.assertTrue(mask[int(40 - 20), 25])
        self.assertFalse(mask[int(40 - 35), 5])

    def test_water_mask_leaves_the_island_inside_a_moat_dry(self):
        """Bourtange: one ring of moat round the town, the town its hole.
        Filling the outline alone drowned the square and every tree on it."""
        from types import SimpleNamespace

        from src.trees import _rasterize_water

        outer = np.array([[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]], dtype=float)
        inner = np.array([[20, 20], [80, 20], [80, 80], [20, 80], [20, 20]], dtype=float)
        surfaces = SimpleNamespace(water=[SimpleNamespace(rings=[outer, inner])])
        mask = _rasterize_water(surfaces, (0.0, 0.0, 100.0, 100.0), (100, 100))
        self.assertTrue(mask[5, 5])  # the moat
        self.assertFalse(mask[50, 50])  # the town in it
        self.assertAlmostEqual(float(mask.mean()), 1.0 - 0.36, delta=0.03)

    def test_local_maximum_finds_a_crown_beside_the_point(self):
        """A BGT point marks the trunk, so a point sample misses the canopy."""
        from src.trees import _max_in_radius

        grid = np.zeros((40, 40))
        grid[20, 22] = 14.0  # crown top, two cells east of the trunk
        bounds = (0.0, 0.0, 40.0, 40.0)
        x = np.array([20.5])
        y = np.array([40 - 20.5])

        point_like = _max_in_radius(grid, bounds, x, y, 0.5)
        wider = _max_in_radius(grid, bounds, x, y, 3.0)
        self.assertEqual(float(point_like[0]), 0.0)
        self.assertEqual(float(wider[0]), 14.0)

    def test_registered_trees_may_stand_close_found_ones_may_not(self):
        """Hazeldonk's register has clumps planted 0.7 m apart, which is the
        register's business. A found tree that close to another is the
        detector drawing one twice -- including a pair the old check, which
        only compared neighbours in order of x, could not see."""
        from src.geo import BBox
        from src.checks import CheckReport, check_trees

        class Trees:
            def __init__(self, points):
                self.trees = [types_namespace(x=x, y=y, height_m=8.0, detected=found)
                              for x, y, found in points]
                self.superseded_dropped = 0

            def __len__(self):
                return len(self.trees)

        def verdict(points):
            report = CheckReport()
            check_trees(report, Trees(points), BBox(0.0, 0.0, 100.0, 100.0))
            return {c.name: c for c in report.checks}["no_two_trees_share_a_spot"]

        far = [(80.0, 80.0, True), (90.0, 10.0, True)]
        self.assertTrue(verdict([(10.0, 10.0, False), (10.5, 10.5, False), *far]).passed)
        self.assertFalse(verdict([(10.0, 10.0, False), (10.5, 10.5, True), *far]).passed)
        hidden = [(20.0, 20.0, True), (20.5, 70.0, False), (20.9, 20.3, True), *far]
        self.assertFalse(verdict(hidden).passed)
        self.assertIn("0.95 m", verdict(hidden).detail)


class TestTreeSettings(unittest.TestCase):
    """What a tree stands in, for Unity's species palette (src/trees.py)."""

    def _trees(self, points):
        from src.trees import Tree, TreeSet

        return TreeSet(trees=[
            Tree(x=x, y=y, ground_z_nap=0.0, height_m=12.0, crown_radius_m=3.0,
                 trunk_height_m=3.0, measured=True)
            for x, y in points
        ])

    def test_settings_from_the_ground_and_the_neighbours(self):
        from src.surfaces import CLASS_GREEN, CLASS_NONE, CLASS_PAVED, CLASS_WATER
        from src.trees import tree_settings

        # 100 m square at 1 m a cell, row 0 the south edge.
        grid = np.full((100, 100), CLASS_PAVED, dtype=np.uint8)
        grid[:, 50:] = CLASS_GREEN
        grid[90:, :] = CLASS_WATER
        grid[:20, :20] = CLASS_NONE
        wood = [(70 + dx, 30 + dy) for dx in (0, 3, 6) for dy in (0, 3, 6)]
        points = [(10.0, 50.0), (60.0, 60.0), (40.0, 86.0), (10.0, 10.0)] + wood
        settings = tree_settings(self._trees(points), grid, BBox(0, 0, 100, 100))
        self.assertEqual(settings[:4], ["street", "park", "water", "yard"])
        self.assertEqual(set(settings[4:]), {"forest"})

    def test_without_a_class_map_crowds_are_still_woods(self):
        from src.trees import tree_settings

        wood = [(dx, dy) for dx in (0, 2, 4) for dy in (0, 2, 4)]
        settings = tree_settings(self._trees([(500.0, 500.0)] + wood), None, None)
        self.assertEqual(settings[0], "street")
        self.assertEqual(set(settings[1:]), {"forest"})

    def test_the_spawn_list_says_it(self):
        from types import SimpleNamespace

        from src.trees import TREE_SETTINGS, write_tree_list

        geo = SimpleNamespace(rd_to_local=lambda x, y: (x - 50.0, y - 50.0))
        with tempfile.TemporaryDirectory() as tmp:
            path = write_tree_list(self._trees([(10.0, 10.0)]), geo, Path(tmp))
            listed = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(listed["settings"], list(TREE_SETTINGS))
        self.assertIn(listed["trees"][0]["setting"], TREE_SETTINGS)
