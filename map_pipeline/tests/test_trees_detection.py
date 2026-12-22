"""Tests for src/trees.py: finding the trees the BGT never registered."""

import unittest
from pathlib import Path

import numpy as np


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

    def test_a_registered_tree_inside_another_crown_still_reserves_its_own(self):
        """Central Arnhem: two registered trees 2.77 m apart, both small, both
        reserving the three-metre floor. The second had to claim its spot the
        way a seed does, lost to the first and reserved nothing, and the
        detector found its crown again 0.77 m from its trunk. The spacing check
        failed the build on that pair. Both trees are in the model, so both
        reserve, in whichever order the register lists them."""
        from src.trees import detect_trees

        settings = dict(min_height_m=2.5, crown_radius_ratio=0.26, min_roughness_m=0.3)
        grid = self._put(self._blank(), 45.0, 50.0, 3.1, radius=2.0)
        alone, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)), **settings
        )
        self.assertEqual(len(alone), 1, f"the crown came out as {len(alone)} trees")

        # The second trunk 0.77 m west of the canopy peak, the first 2.77 m
        # further west: 3.54 m from the peak, outside its own reservation.
        second = alone[0] - [0.77, 0.0]
        first = second - [2.77, 0.0]
        reach = np.array([0.26 * 3.1, 0.26 * 3.1])
        beyond, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=first[None], registered_reach=reach[:1],
            **settings,
        )
        self.assertEqual(len(beyond), 1, "the first tree covers the crown by itself")

        for order in ([first, second], [second, first]):
            found, _ = detect_trees(
                grid, self.BOUNDS, registered_xy=np.array(order),
                registered_reach=reach, **settings,
            )
            gaps = np.round(np.hypot(*(found - second).T), 2).tolist()
            self.assertEqual(
                gaps, [], "the second tree's crown was found again, at these "
                "distances in metres from its trunk",
            )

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
            with np.load(path) as data:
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

    CROWN_CHECKS = dict(min_crown_fill=0.15, min_crown_texture=0.4,
                        shoulder_m=1.5, shoulder_rise_m=1.0)

    def test_a_pole_is_not_a_tree(self):
        """A lamp post, a catenary mast or a flagpole is tall and rough, and
        one or two cells across. A crown fills the disk it is drawn with."""
        from src.trees import detect_trees

        grid = self._put(self._blank(), 30, 70, 9.0, radius=3.0, rough=0.9)
        grid[118:121, 138:141] = 10.0 + np.array(
            [[0.0, 0.6, 0.1], [0.4, 1.0, 0.3], [0.2, 0.5, 0.0]]
        )                                   # RD (70, 40)
        args = dict(min_height_m=3.0, crown_radius_ratio=0.26, min_roughness_m=0.3)
        loose, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)), **args
        )
        kept, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)), **args,
            **self.CROWN_CHECKS,
        )
        on_pole = lambda pts: [(x, y) for x, y in pts if np.hypot(x - 70, y - 40) < 2]
        self.assertTrue(on_pole(loose), "the fixture's pole was never a tree")
        self.assertEqual(on_pole(kept), [], "a tree still stands on the pole")
        self.assertTrue(
            any(np.hypot(x - 30, y - 70) < 2 for x, y in kept),
            "the real crown went with it",
        )

    def test_a_roof_the_footprints_miss_is_not_a_tree(self):
        """A dome or a station canopy that 3DBAG does not have is as tall and,
        at its edges, as rough as a crown. It is not speckled: lidar falls
        into leaves to a different depth on every return and bounces off a
        roof at the same one."""
        from src.trees import detect_trees

        grid = self._put(self._blank(), 30, 70, 9.0, radius=3.0, rough=0.9)
        # A smooth dome, 12 m tall and 12 m across, at RD (65, 35).
        grid = self._put(grid, 65, 35, 12.0, radius=6.0)
        args = dict(min_height_m=3.0, crown_radius_ratio=0.26, min_roughness_m=0.3)
        loose, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)), **args
        )
        kept, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)), **args,
            **self.CROWN_CHECKS,
        )
        on_dome = lambda pts: [(x, y) for x, y in pts if np.hypot(x - 65, y - 35) < 6]
        self.assertTrue(on_dome(loose), "the fixture's dome was never a tree")
        self.assertEqual(on_dome(kept), [], "a tree still stands on the dome")
        self.assertTrue(
            any(np.hypot(x - 30, y - 70) < 2 for x, y in kept),
            "the real crown went with it",
        )

    def test_the_flank_of_a_crown_is_not_a_second_tree(self):
        """Where a crown's top is refused -- here because it hangs over the
        carriageway -- the highest cell left is on its flank, at the kerb. That
        is the same tree, not another one beside it."""
        from src.trees import detect_trees

        grid = self._put(self._blank(), 50, 50, 16.0, radius=6.0, rough=0.6, seed=8)
        grid = self._put(grid, 25, 80, 9.0, radius=3.0, rough=0.9, seed=9)
        road = np.zeros(grid.shape, dtype=bool)
        road[90:120, :] = True              # RD y 40..55, the crown's top
        args = dict(min_height_m=3.0, crown_radius_ratio=0.26, min_roughness_m=0.3,
                    road_mask=road)
        loose, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)), **args
        )
        kept, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=np.zeros((0, 2)), **args,
            **self.CROWN_CHECKS,
        )
        on_flank = lambda pts: [(x, y) for x, y in pts if np.hypot(x - 50, y - 50) < 7]
        self.assertTrue(on_flank(loose), "the fixture's crown left no flank")
        self.assertEqual(on_flank(kept), [], "the crown's flank is still a tree")
        self.assertTrue(
            any(np.hypot(x - 25, y - 80) < 2 for x, y in kept),
            "the crown standing on its own went with it",
        )

    def test_every_registered_tree_reserves_its_spot(self):
        """Two surveyed trees inside each other's crowns both stand. When the
        second had to pass the spacing test like a found peak, it failed,
        reserved nothing, and a found tree went in 0.64 m from it."""
        from src.trees import detect_trees

        # Two registered trees 2 m apart, and a crown peaking on the second.
        grid = self._put(self._blank(), 52, 50, 12.0, radius=3.0, rough=0.9, seed=6)
        surveyed = np.array([[50.0, 50.0], [52.0, 50.0]])
        found, _ = detect_trees(
            grid, self.BOUNDS, registered_xy=surveyed,
            registered_reach=np.array([3.0, 3.0]),
            min_height_m=2.5, crown_radius_ratio=0.26, min_roughness_m=0.3,
        )
        self.assertEqual(
            [(x, y) for x, y in found if np.hypot(x - 52, y - 50) < 3.0], [],
            "a found tree stands on the spot of the second surveyed tree",
        )

    def test_the_crown_checks_are_on_by_default(self):
        """The checks are only worth anything if the pipeline asks for them."""
        from src.config import DEFAULTS

        trees = DEFAULTS["trees"]
        self.assertGreater(trees["detect_min_crown_fill"], 0)
        self.assertGreater(trees["detect_min_crown_texture"], 0)
        self.assertGreater(trees["detect_shoulder_m"], 0)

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
