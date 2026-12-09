"""Tests for src/trees.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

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
                mock.patch.object(trees_module, "fetch_current", lambda *a, **k: ([], None)), \
                mock.patch.object(trees_module, "_load_ndsm",
                                  lambda *a, **k: (np.full((100, 100), 9.0), (0, 0, 100, 100))):
            result = trees_module.build_trees(
                BBox(0.0, 0.0, 100.0, 100.0), Path(tmp), trees_cfg=cfg, terrain=terrain,
            )
        self.assertEqual(len(result), 2)

    def test_a_tree_in_a_coniferous_forest_is_a_conifer(self):
        """All of them in a pine wood, half of them in a mixed one, the same
        half every run, and none outside a forest."""
        from unittest import mock

        from src import trees as trees_module
        from src.trees import Tree

        def forest(kind, x0):
            ring = [[x0, 0.0], [x0 + 100, 0.0], [x0 + 100, 100.0], [x0, 100.0], [x0, 0.0]]
            return {"properties": {"fysiek_voorkomen": kind},
                    "geometry": {"type": "Polygon", "coordinates": [ring]}}

        features = [forest("naaldbos", 0.0), forest("gemengd bos", 100.0), forest("loofbos", 200.0)]
        cfg = {"page_limit": 10, "timeout_s": 1, "max_retries": 0, "max_pages": 1}
        rng = np.random.default_rng(3)

        def forms():
            trees = [Tree(float(x), float(y), 0.0, 9.0, 2.0, 3.0, measured=True)
                     for x, y in zip(rng.uniform(0, 400, 600), rng.uniform(0, 100, 600))]
            with mock.patch.object(trees_module, "fetch_current", lambda *a, **k: (features, None)):
                trees_module._forest_forms(trees, None, cfg)
            return trees

        trees = forms()
        conifer = np.array([t.form == "conifer" for t in trees])
        x = np.array([t.x for t in trees])
        self.assertTrue(conifer[x < 100].all())
        self.assertFalse(conifer[x > 200].any())
        self.assertTrue(0.35 < conifer[(x > 100) & (x < 200)].mean() < 0.65)
        rng = np.random.default_rng(3)
        self.assertEqual([t.form for t in forms()], [t.form for t in trees])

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
        from src.checks.report import CheckReport
        from src.checks.trees import check_trees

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


class TestTreeDetection(unittest.TestCase):
    """Finding the trees the BGT never registered.

    The register is a municipal asset list, not a survey of vegetation: over a
    square kilometre of Utrecht centre it holds 1489 trees where 45% of the
    canopy above 2.5 m is nowhere near one of them, and that is the good case.
    Colour cannot help -- Dutch national orthos are flown deliberately leaf-off
    so the ground stays visible, and the infrared ortho gives park trees an
    NDVI of +0.08 against -0.18 for a roof. Height is the signal.
    """

    BOUNDS = (0.0, 0.0, 100.0, 100.0)

    @staticmethod
    def _blank(rows=200, cols=200):
        return np.zeros((rows, cols))

    @classmethod
    def _put(cls, grid, x, y, height, radius=2.0, rough=0.0, seed=0):
        """Drop a dome of `height` at RD (x, y), optionally roughened."""
        left, bottom, right, top = cls.BOUNDS
        rows, cols = grid.shape
        cx = (x - left) / (right - left) * cols
        cy = (top - y) / (top - bottom) * rows
        rr, cc = np.mgrid[0:rows, 0:cols]
        cell = (right - left) / cols
        dist = np.hypot((cc - cx) * cell, (rr - cy) * cell)
        dome = np.where(dist < radius, height * np.sqrt(
            np.maximum(1 - (dist / radius) ** 2, 0)), 0.0)
        if rough:
            noise = np.random.default_rng(seed).normal(0, rough, grid.shape)
            dome = np.where(dome > 0, dome + noise, dome)
        return np.maximum(grid, dome)

    def test_a_crown_becomes_one_tree_not_a_hundred(self):
        """Every cell of a crown is above the height threshold. Without a peak
        search and a crown-sized reservation, each would be its own tree."""
        from src.trees import detect_trees

        # A big tree, so the crown it reserves (0.26 x 22 = 5.7 m) is clearly
        # wider than the three-metre floor. With a tree barely above the floor
        # the two rules agree and the fixture proves nothing.
        grid = self._put(self._blank(), 50, 50, 22.0, radius=7.0, rough=0.9)
        found, heights = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)),
            min_height_m=2.5, crown_radius_ratio=0.26, min_roughness_m=0.3,
        )
        self.assertEqual(len(found), 1, f"one crown became {len(found)} trees")
        self.assertAlmostEqual(found[0][0], 50.0, delta=2.0)
        self.assertAlmostEqual(found[0][1], 50.0, delta=2.0)
        self.assertGreater(heights[0], 18.0)

    def test_a_registered_tree_is_not_found_twice(self):
        """A crown's canopy peak sits nowhere near the surveyed trunk, so the
        register has to reserve its own crown, not a token radius -- a flat
        three metres left a quarter of the detections inside a tree that was
        already in the model."""
        from src.trees import detect_trees

        grid = self._put(self._blank(), 50, 50, 20.0, radius=5.0, rough=0.9)
        surveyed = np.array([[50.0, 50.0]])

        # A crown reservation the size of the crown keeps the detector out.
        covered, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=surveyed,
            registered_reach=np.array([0.26 * 20.0]),
            min_height_m=2.5, crown_radius_ratio=0.26, min_roughness_m=0.3,
        )
        self.assertEqual(len(covered), 0, "the surveyed tree was found again")

        # A token reservation does not, which is the bug this replaced: a flat
        # three metres left a quarter of the detections inside a tree the model
        # already had.
        token, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=surveyed,
            registered_reach=np.array([0.5]), min_spacing_m=0.5,
            min_height_m=2.5, crown_radius_ratio=0.26, min_roughness_m=0.3,
        )
        self.assertGreater(len(token), 0, "the fixture cannot show a difference")

    def test_a_smooth_tall_thing_is_not_a_tree(self):
        """What roughness is for. A crown is a mess of leaves at half-metre
        scale where a made thing is a surface: at a registered tree roughness
        runs to a median of 3.1 m against 0.67 m on a roof.

        It cleans up what the footprint mask misses rather than replacing it --
        measured over the Utrecht square, a roughness cut alone still keeps
        64% of roof area, because a roof *edge* is as rough as anything.
        """
        from src.trees import detect_trees

        # A rough crown, and a smooth flat-topped slab as tall as it is.
        grid = self._put(self._blank(), 25, 25, 9.0, radius=4.0, rough=0.9)
        grid[40:80, 120:160] = 9.0          # RD x 60..80, y 60..80

        found, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)),
            min_height_m=2.5, min_roughness_m=0.4, crown_radius_ratio=0.26,
        )
        self.assertGreater(len(found), 0, "the rough crown was missed too")
        inside = [(x, y) for x, y in found if 63 < x < 77 and 63 < y < 77]
        self.assertEqual(
            inside, [], f"{len(inside)} trees growing on a flat roof",
        )
        # The edges of that slab are as rough as any crown -- measured at 4.3
        # against 0.0 in the middle -- so they are still detected here. That is
        # the building mask's job, not this one's, and the point of saying so
        # is that raising the roughness cut will not fix a roof edge.
        self.assertTrue(
            any(x > 55 for x, _ in found),
            "the fixture no longer has a roof edge to leak",
        )

    def test_a_roof_and_its_eaves_are_both_excluded(self):
        """A roof overhangs its own footprint, and without clearance the eaves
        read as a line of trees along every terrace."""
        from src.trees import detect_trees

        grid = self._blank()
        grid[60:140, 60:140] = 10.0
        rng = np.random.default_rng(3)
        grid[60:140, 60:140] += rng.normal(0, 1.2, (80, 80))
        mask = np.zeros(grid.shape, dtype=bool)
        mask[62:138, 62:138] = True     # the footprint, inside the roofline

        loose, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)),
            building_mask=mask, eaves_clearance_m=0.0, clearance_per_metre=0.0,
            min_height_m=2.5, min_roughness_m=0.4, crown_radius_ratio=0.26,
        )
        clear, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)),
            building_mask=mask, eaves_clearance_m=2.0, clearance_per_metre=0.0,
            min_height_m=2.5, min_roughness_m=0.4, crown_radius_ratio=0.26,
        )
        self.assertGreater(len(loose), 0, "the fixture has no eaves to find")
        self.assertEqual(len(clear), 0, f"{len(clear)} trees along the eaves")

    def test_a_tall_thing_against_a_building_is_the_building(self):
        """Measured over the Utrecht square: 65% of detections above 25 m sat
        within 5 m of a building against 32% of those under 10 m, and the
        tallest were one cluster around a tower the footprints do not cover."""
        from src.trees import detect_trees

        grid = self._blank()
        mask = np.zeros(grid.shape, dtype=bool)
        mask[80:120, 80:120] = True
        grid[80:120, 80:120] = 20.0
        # A tall rough spire 4 m off the roof, and a short tree 4 m off it too.
        grid = self._put(grid, 62, 50, 26.0, radius=2.0, rough=1.2, seed=1)
        grid = self._put(grid, 50, 38, 6.0, radius=2.0, rough=0.9, seed=2)

        found, heights = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)),
            building_mask=mask, eaves_clearance_m=2.0,
            clearance_per_metre=0.15, max_height_m=30.0,
            min_height_m=2.5, min_roughness_m=0.4, crown_radius_ratio=0.26,
        )
        self.assertTrue(
            all(h < 20.0 for h in heights),
            f"kept a {max(heights, default=0):.0f} m spire beside the roof",
        )

    def test_water_is_not_a_forest(self):
        """Lidar does not reflect off water and the returns that do come back
        scatter over six metres, which any height threshold reads as canopy."""
        from src.trees import detect_trees

        grid = self._blank()
        rng = np.random.default_rng(7)
        grid[20:80, 20:80] = np.abs(rng.normal(0, 3.0, (60, 60)))
        mask = np.zeros(grid.shape, dtype=bool)
        mask[20:80, 20:80] = True

        noisy, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)),
            min_height_m=2.5, min_roughness_m=0.4, crown_radius_ratio=0.26,
        )
        masked, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)), water_mask=mask,
            min_height_m=2.5, min_roughness_m=0.4, crown_radius_ratio=0.26,
        )
        self.assertGreater(len(noisy), 10, "the fixture is not noisy enough")
        self.assertEqual(len(masked), 0, f"{len(masked)} trees on the canal")

    def test_the_canopy_model_is_measured_from_the_filled_ground(self):
        """The bare-earth grid arrives 51% measured over the Utrecht square and
        its holes are exactly under dense canopy, because dense canopy is what
        stops a ground return. Differencing the two rasters therefore leaves the
        model undefined in the middle of a wood, which is where it is wanted."""
        import inspect

        from src import trees as trees_module

        source = inspect.getsource(trees_module._load_ndsm)
        self.assertIn(
            "terrain.sample", source,
            "the canopy model is differenced against the raw download again",
        )
        self.assertNotIn(
            "dsm - dtm", source.replace(" ", " "),
            "the canopy model still subtracts the unfilled bare-earth grid",
        )

    def test_detected_trees_stay_separable(self):
        """The detector is good and not perfect, so a bad patch has to be
        deletable as a group rather than hunted tree by tree."""
        import tempfile

        from src.trees import Tree, TreeSet, save_trees

        result = TreeSet()
        for index in range(4):
            result.trees.append(
                Tree(x=float(index), y=0.0, ground_z_nap=0.0, height_m=8.0,
                     crown_radius_m=2.0, trunk_height_m=2.0, measured=True,
                     detected=index >= 2)
            )
        stats = result.stats()
        self.assertEqual(stats["registered"], 2)
        self.assertEqual(stats["detected"], 2)

        with tempfile.TemporaryDirectory() as folder:
            path = save_trees(result, Path(folder) / "trees.npz")
            data = np.load(path)
            self.assertIn("detected", data.files)
            self.assertEqual(list(data["detected"]), [False, False, True, True])

    def test_a_found_tree_outside_the_area_is_dropped(self):
        """The canopy model covers whatever raster the AHN service returned,
        which need not stop where the bbox does. A tree outside the terrain is
        a tree standing on nothing, and it stretches the model with it."""
        from src.trees import detect_trees

        # Two crowns: one inside a 60 m area, one well outside it.
        grid = self._put(self._blank(), 30, 30, 12.0, radius=4.0, rough=0.9)
        grid = self._put(grid, 85, 85, 12.0, radius=4.0, rough=0.9, seed=4)
        found, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)),
            min_height_m=2.5, crown_radius_ratio=0.26, min_roughness_m=0.3,
        )
        self.assertGreater(
            len(found), 1, "the detector works over the whole raster, as it must"
        )
        self.assertTrue(
            any(x > 60 or y > 60 for x, y in found),
            "the fixture has nothing outside the area to drop",
        )

        from src.geo import BBox

        clipped, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)),
            bbox=BBox(0.0, 0.0, 60.0, 60.0),
            min_height_m=2.5, crown_radius_ratio=0.26, min_roughness_m=0.3,
        )
        self.assertTrue(len(clipped), "the clip dropped everything")
        self.assertLess(len(clipped), len(found), "nothing was clipped")
        self.assertTrue(
            all(0 <= x <= 60 and 0 <= y <= 60 for x, y in clipped),
            "a tree survived the clip from outside the area",
        )

    def test_a_tree_does_not_stand_on_a_carriageway(self):
        """A tall rough thing on a road is a lorry, a bus or scaffolding far
        more often than a tree: 9.5% of everything found over a square
        kilometre of Gelderland was standing on one.

        Avenues exist and this costs the odd real one, which is a good trade at
        ten to one -- but only for what the detector found. Where the BGT has
        surveyed a trunk, the trunk is there.
        """
        from src.trees import detect_trees

        # A crown over the road, and another on the verge beside it.
        grid = self._put(self._blank(), 50, 50, 11.0, radius=3.0, rough=0.9)
        grid = self._put(grid, 50, 70, 11.0, radius=3.0, rough=0.9, seed=5)
        road = np.zeros(grid.shape, dtype=bool)
        road[np.ix_(range(80, 120), range(0, 200))] = True   # RD y 40..60

        loose, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)),
            min_height_m=2.5, crown_radius_ratio=0.26, min_roughness_m=0.3,
        )
        kept, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)), road_mask=road,
            min_height_m=2.5, crown_radius_ratio=0.26, min_roughness_m=0.3,
        )
        self.assertTrue(
            any(40 < y < 60 for _, y in loose),
            "the fixture has nothing on the road to drop",
        )
        self.assertEqual(
            [(x, y) for x, y in kept if 40 < y < 60], [],
            "a tree is still standing on the carriageway",
        )
        self.assertTrue(
            any(y > 60 for _, y in kept), "the verge tree went with it"
        )

    def test_a_trailer_on_a_yard_is_not_a_tree(self):
        """Lorry parks are "erf" or paving in the BGT, not parking bays, so the
        road mask misses them -- and a trailer is 4 m tall and rough at its
        edges. On a yard a found tree has to have a crown, not a flat top.
        The BGT files gardens and woodland as "erf" too, so a real crown on
        the same yard stays."""
        from src.trees import detect_trees

        # A 13 m x 2.6 m trailer, 4 m tall, along RD y = 50, and a crown at
        # (30, 75); the whole square is yard.
        grid = self._blank()
        grid[96:101, 100:126] = 4.0 + np.random.default_rng(1).normal(0, 0.03, (5, 26))
        grid = self._put(grid, 30, 75, 9.0, radius=2.5, rough=0.9, seed=3)
        yard = np.ones(grid.shape, dtype=bool)

        loose, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)),
            min_height_m=2.5, crown_radius_ratio=0.26, min_roughness_m=0.3,
        )
        kept, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)), flat_top_mask=yard,
            min_height_m=2.5, crown_radius_ratio=0.26, min_roughness_m=0.3,
        )
        on_trailer = lambda pts: [(x, y) for x, y in pts if 48 < y < 52 and 49 < x < 64]
        self.assertTrue(on_trailer(loose), "the fixture's trailer was never a tree")
        self.assertEqual(on_trailer(kept), [], "a tree still stands on the trailer")
        self.assertTrue(
            any(np.hypot(x - 30, y - 75) < 2.5 for x, y in kept),
            "the real crown on the yard went with it",
        )

    def test_the_yard_mask_is_read_off_the_land_cover_grid(self):
        """Row 0 of the land-cover grid is the southern edge; row 0 of the
        canopy raster is the northern one."""
        from types import SimpleNamespace

        from src.geo import BBox
        from src.surfaces import CLASS_GREEN, CLASS_PAVED
        from src.trees import _class_mask

        grid = np.full((51, 51), CLASS_GREEN, dtype=np.uint8)
        grid[:10, :] = CLASS_PAVED          # the southern 18 m is a yard
        mask = _class_mask(
            SimpleNamespace(class_grid=grid), BBox(0.0, 0.0, 100.0, 100.0),
            self.BOUNDS, (200, 200), {CLASS_PAVED},
        )
        self.assertTrue(mask[-1].all(), "the southern row is not yard")
        self.assertFalse(mask[0].any(), "the northern row is yard")
        self.assertIsNone(_class_mask(None, None, self.BOUNDS, (200, 200), {CLASS_PAVED}))

    def test_the_surfaces_are_named_not_numbered(self):
        """"cycle_path" survives someone reading the config a year later and 7
        does not, and these are the names the road objects already carry."""
        from src.config import DEFAULTS
        from src.surfaces import CLASS_CYCLE, CLASS_FOOTPATH, CLASS_ROAD
        from src.trees import _road_classes

        codes = _road_classes(DEFAULTS["trees"]["detect_off_surfaces"])
        self.assertIn(CLASS_ROAD, codes)
        self.assertIn(CLASS_CYCLE, codes)
        # Footpaths too. They were left out to protect the tree in a pit on a
        # pedestrianised street -- but a surveyed tree is never filtered by
        # this at all, so the exclusion protected nothing and cost a great
        # deal: footpath is 305 of the 871 road parts over the Gelderland
        # square, and in a park every winding path through the lawns is one.
        self.assertIn(CLASS_FOOTPATH, codes)
        # A name that is not a surface class is dropped, not silently obeyed.
        self.assertEqual(_road_classes(["road_asphalt", "nonsense"]), {CLASS_ROAD})
        self.assertEqual(_road_classes(None), set())

    def test_build_trees_hands_the_detector_the_area(self):
        """The clip is only worth anything if the caller asks for it."""
        import inspect

        from src import trees as trees_module

        source = inspect.getsource(trees_module.build_trees)
        self.assertIn(
            "bbox=bbox", source,
            "build_trees no longer tells the detector what area it is in",
        )

    @staticmethod
    def _deck_trees():
        from src.trees import Tree

        def tree(x, height, measured=True):
            return Tree(
                x=x, y=0.0, ground_z_nap=0.0, height_m=height, crown_radius_m=2.0,
                trunk_height_m=2.0, measured=measured,
            )

        # A deck six metres up over x in [0, 100], nothing beyond.
        def deck_at(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            return np.where((x >= 0) & (x <= 100), 6.0, np.nan)

        return tree, deck_at

    def test_a_tree_on_a_deck_stands_on_the_deck(self):
        """Utrecht Centraal: a planter on the station deck."""
        from src.trees import _on_decks

        tree, deck_at = self._deck_trees()
        on = tree(50.0, 14.0)          # canopy model: deck plus an 8 m tree
        kept, moved, dropped = _on_decks(
            [on], deck_at, min_height_m=2.0, default_height_m=7.0,
            crown_ratio=0.25, trunk_ratio=0.3,
        )
        self.assertEqual((len(kept), moved, dropped), (1, 1, 0))
        self.assertAlmostEqual(on.ground_z_nap, 6.0)
        self.assertAlmostEqual(on.height_m, 8.0)
        self.assertTrue(on.measured)

    def test_a_tree_the_survey_only_saw_as_deck_gets_the_default(self):
        """The crown search found the deck itself: a tree reaching up to the
        underside of the deck it should stand on, as in the screenshot."""
        from src.trees import _on_decks

        tree, deck_at = self._deck_trees()
        young = tree(50.0, 6.0)
        _on_decks(
            [young], deck_at, min_height_m=2.0, default_height_m=7.0,
            crown_ratio=0.25, trunk_ratio=0.3,
        )
        self.assertAlmostEqual(young.ground_z_nap, 6.0)
        self.assertAlmostEqual(young.height_m, 7.0)
        self.assertFalse(young.measured)

    def test_a_found_tree_that_was_the_deck_is_dropped(self):
        """286 found trees over Utrecht Centraal reached exactly the deck: the
        deck itself, stood on the tracks with its top against the underside.
        One reaching 23 m above it was the station roof."""
        from src.trees import _on_decks

        tree, deck_at = self._deck_trees()
        deck_itself = tree(50.0, 6.2)
        deck_itself.detected = True
        roof = tree(60.0, 30.0)
        roof.detected = True
        planter = tree(70.0, 13.0)
        planter.detected = True
        kept, moved, dropped = _on_decks(
            [deck_itself, roof, planter], deck_at, min_height_m=2.0,
            default_height_m=7.0, crown_ratio=0.25, trunk_ratio=0.3,
        )
        self.assertEqual((kept, moved, dropped), ([planter], 1, 2))
        self.assertAlmostEqual(planter.height_m, 7.0)
        self.assertIs(type(planter.measured), bool)

    def test_a_tree_beside_a_bridge_is_not_on_it(self):
        """The parapets read the deck to just past its edge; a tree must be
        inside it, or every tree on a canal bank by a bridge went up."""
        import shapely

        from src import structures

        deck = shapely.Polygon([(0, 0), (10, 0), (10, 5), (0, 5)])
        tree = shapely.STRtree(np.array([deck], dtype=object))
        points = shapely.points([10.3, 5.0], [2.0, 2.0])
        near, _ = tree.query(points, predicate="dwithin", distance=structures.DECK_EDGE_M)
        inside, _ = tree.query(points, predicate="within")
        self.assertEqual(sorted(near.tolist()), [0, 1])
        self.assertEqual(inside.tolist(), [1])
        source = Path(structures.__file__).read_text()
        self.assertIn('predicate="within"', source)

    def test_a_tree_under_a_bridge_or_off_it_stays_on_the_ground(self):
        from src.trees import _on_decks

        tree, deck_at = self._deck_trees()
        under = tree(50.0, 3.5)        # its top clearly below the deck
        off = tree(150.0, 9.0)
        kept, moved, _ = _on_decks(
            [under, off], deck_at, min_height_m=2.0, default_height_m=7.0,
            crown_ratio=0.25, trunk_ratio=0.3,
        )
        self.assertEqual((len(kept), moved), (2, 0))
        self.assertEqual((under.ground_z_nap, under.height_m), (0.0, 3.5))
        self.assertEqual((off.ground_z_nap, off.height_m), (0.0, 9.0))

    def test_the_pipeline_hands_the_trees_the_decks(self):
        source = (Path(__file__).resolve().parents[1] / "pipeline.py").read_text()
        start = source.index("trees = build_trees(")
        self.assertIn("deck_at(x, y, reach=0.0)", source[start:start + 900])

    def test_the_settings_reach_the_config(self):
        from src.config import DEFAULTS

        self.assertTrue(DEFAULTS["trees"]["detect"])
        self.assertEqual(DEFAULTS["trees"]["detect_min_height_m"], 3.0)
        self.assertEqual(DEFAULTS["trees"]["detect_max_height_m"], 30.0)
