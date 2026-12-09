"""Tests of src/surfaces.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.geo import BBox


class TestSurfaces(unittest.TestCase):
    @staticmethod
    def _area(ring):
        if len(ring) < 3:
            return 0.0
        x, y = ring[:, 0], ring[:, 1]
        return 0.5 * abs(
            float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        )

    def test_clipping_bounds_a_canal_that_leaves_the_area(self):
        from src.surfaces import clip_ring_to_bbox

        bbox = BBox(0, 0, 100, 100)
        # A canal running well past the area on both sides.
        ring = np.array(
            [[-500, 40], [600, 40], [600, 60], [-500, 60], [-500, 40]], dtype=float
        )
        clipped = clip_ring_to_bbox(ring, bbox)
        self.assertGreater(len(clipped), 3)
        self.assertGreaterEqual(clipped[:, 0].min(), -1e-9)
        self.assertLessEqual(clipped[:, 0].max(), 100 + 1e-9)
        self.assertAlmostEqual(self._area(clipped), 100 * 20, places=6)

    def test_clipping_leaves_an_interior_ring_alone(self):
        from src.surfaces import clip_ring_to_bbox

        bbox = BBox(0, 0, 100, 100)
        ring = np.array([[10, 10], [90, 10], [90, 90], [10, 90], [10, 10]], float)
        self.assertAlmostEqual(
            self._area(clip_ring_to_bbox(ring, bbox)), self._area(ring), places=6
        )

    def test_polygon_entirely_outside_disappears(self):
        from src.surfaces import clip_ring_to_bbox

        ring = np.array([[200, 200], [300, 200], [300, 300], [200, 200]], float)
        self.assertEqual(len(clip_ring_to_bbox(ring, BBox(0, 0, 100, 100))), 0)

    def test_rasterizer_respects_holes(self):
        from src.bgt import rasterize_rings

        outer = np.array([[1, 1], [9, 1], [9, 9], [1, 9], [1, 1]], float)
        hole = np.array([[3, 3], [7, 3], [7, 7], [3, 7], [3, 3]], float)
        mask = rasterize_rings([[outer, hole]], (0.0, 0.0, 10.0, 10.0), (10, 10))
        self.assertTrue(mask[8, 2])    # inside the outer ring
        self.assertFalse(mask[5, 5])   # inside the hole
        self.assertFalse(mask[0, 0])   # outside everything

    def test_polygon_rings_normalises_multipolygon(self):
        from src.bgt import polygon_rings

        square = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
        single = polygon_rings({"type": "Polygon", "coordinates": [square]})
        multi = polygon_rings(
            {"type": "MultiPolygon", "coordinates": [[square], [square]]}
        )
        self.assertEqual(len(single), 1)
        self.assertEqual(len(multi), 2)
        self.assertEqual(polygon_rings({"type": "Point", "coordinates": [0, 0]}), [])


class TestRoadClasses(unittest.TestCase):
    """A Dutch street is brick, and its cycle path is red. Both matter."""

    def test_function_decides_the_class(self):
        from src.surfaces import (
            CLASS_CYCLE, CLASS_FOOTPATH, CLASS_PARKING, CLASS_ROAD,
            CLASS_TRANSIT, road_class,
        )

        self.assertEqual(road_class("rijbaan lokale weg", "asfalt"), CLASS_ROAD)
        self.assertEqual(road_class("fietspad", "asfalt"), CLASS_CYCLE)
        self.assertEqual(road_class("voetpad", ""), CLASS_FOOTPATH)
        self.assertEqual(road_class("voetpad op trap", ""), CLASS_FOOTPATH)
        self.assertEqual(road_class("OV-baan", "asfalt"), CLASS_TRANSIT)
        self.assertEqual(road_class("parkeervlak", "asfalt"), CLASS_PARKING)

    def test_a_brick_carriageway_is_told_apart_from_asphalt(self):
        from src.surfaces import CLASS_ROAD, CLASS_ROAD_BRICK, road_class

        self.assertEqual(
            road_class("rijbaan lokale weg", "gebakken klinkers"), CLASS_ROAD_BRICK
        )
        self.assertEqual(
            road_class("rijbaan lokale weg", "betonstraatstenen"), CLASS_ROAD_BRICK
        )
        self.assertEqual(road_class("rijbaan lokale weg", "asfalt"), CLASS_ROAD)

    def test_a_cycle_path_is_red_whatever_it_is_made_of(self):
        from src.surfaces import CLASS_CYCLE, road_class

        self.assertEqual(road_class("fietspad", "gebakken klinkers"), CLASS_CYCLE)

    def test_an_unknown_function_falls_back_to_carriageway(self):
        from src.surfaces import CLASS_ROAD, road_class

        self.assertEqual(road_class("", ""), CLASS_ROAD)
        self.assertEqual(road_class("iets nieuws", ""), CLASS_ROAD)

    def test_narrow_surfaces_paint_over_the_broad_ones(self):
        """Junctions overlap, so the order cannot be whatever the API returned."""
        from src.surfaces import (
            CLASS_CYCLE, CLASS_FOOTPATH, CLASS_ROAD, _paint_rank,
        )

        self.assertLess(_paint_rank(CLASS_ROAD), _paint_rank(CLASS_CYCLE))
        self.assertLess(_paint_rank(CLASS_CYCLE), _paint_rank(CLASS_FOOTPATH))


class TestLayeredSurfaces(unittest.TestCase):
    """What the layered style fetches besides its own ground."""

    def _build(self, surfaces_cfg: dict, keep_areas: bool):
        from types import SimpleNamespace
        from unittest import mock

        import rasterio
        from rasterio.transform import from_origin

        import src.surfaces as surfaces_module
        from src.geo import BBox

        bbox = BBox(1000.0, 2000.0, 1100.0, 2100.0)
        square = {"type": "Polygon", "coordinates": [[
            [1020, 2020], [1060, 2020], [1060, 2030], [1020, 2030], [1020, 2020],
        ]]}
        ditch = {"type": "Polygon", "coordinates": [[
            [1010, 2060], [1090, 2060], [1090, 2063], [1010, 2063], [1010, 2060],
        ]]}
        features = {
            "wegdeel": [{"geometry": square, "properties": {
                "functie": "parkeervlak", "fysiek_voorkomen": "gesloten verharding"}}],
            "waterdeel": [{"geometry": ditch, "properties": {"type": "watergang"}}],
        }

        def fetch(collection, _bbox, **_kwargs):
            stats = SimpleNamespace(summary=lambda: {}, current_features=0)
            return features.get(collection, []), stats

        with tempfile.TemporaryDirectory() as tmp:
            tif = Path(tmp) / "dtm.tif"
            with rasterio.open(
                tif, "w", driver="GTiff", width=200, height=200, count=1,
                dtype="float32", transform=from_origin(1000.0, 2100.0, 0.5, 0.5),
            ) as dataset:
                dataset.write(np.full((1, 200, 200), 5.0, dtype=np.float32))
            terrain = SimpleNamespace(
                n=51, geotiff_path=tif,
                sample=lambda x, y: np.full(np.shape(x), 5.0),
            )
            cfg = {"page_limit": 1000, "timeout_s": 1, "max_retries": 0,
                   "max_pages": 1, "water": True, "land_cover": True,
                   "water_depth_m": 1.0, **surfaces_cfg}
            with mock.patch.object(surfaces_module, "fetch_current", fetch), \
                    mock.patch.object(surfaces_module, "build_road_mesh", create=True):
                return surfaces_module.build_surfaces(
                    bbox, Path(tmp), surfaces_cfg=cfg, terrain=terrain,
                    keep_areas=keep_areas,
                )

    def test_the_outlines_the_tree_detector_needs_are_kept(self):
        """Trees stood on parking lots in the layered style: it built no road
        mesh, so it kept no road outlines, and the detector had nothing to keep
        off. The outlines are kept now, the survey style's road mesh still
        not built, and the water is there for the water mask and the ditches."""
        from src.surfaces import CLASS_PARKING
        from src.trees import _rasterize_roads, _rasterize_water

        surfaces = self._build({"road_geometry": False}, keep_areas=True)
        self.assertEqual([p.surface_class for p in surfaces.roads], [CLASS_PARKING])
        self.assertIsNone(surfaces.road_mesh)
        self.assertEqual(len(surfaces.water), 1)
        bounds, shape = (1000.0, 2000.0, 1100.0, 2100.0), (100, 100)
        roads = _rasterize_roads(surfaces, bounds, shape, {CLASS_PARKING})
        self.assertAlmostEqual(roads.sum(), 400, delta=60)
        self.assertAlmostEqual(_rasterize_water(surfaces, bounds, shape).sum(), 240, delta=60)

        # Without the layered ground nothing asks for the outlines.
        self.assertEqual(self._build({"road_geometry": False}, keep_areas=False).roads, [])


class TestWaterLevels(unittest.TestCase):
    """One level per water, from the water and not from what floats on it."""

    def test_ships_do_not_set_the_level(self):
        """In a harbour most returns over the water are ships and pontoons:
        over the Maashaven 41,000 returns, the water's own around +0.5 m NAP
        and the moored barges up to +5 m."""
        from src.surfaces import surface_level

        rng = np.random.default_rng(1)
        water = rng.normal(0.5, 0.05, 2000)
        ships = rng.uniform(2.0, 6.0, 30000)
        level = surface_level(np.concatenate([water, ships]))
        self.assertAlmostEqual(level, 0.5, delta=0.1)
        self.assertIsNone(surface_level(np.array([0.5] * 10)))

    def test_low_canal_boats_do_not_set_the_level(self):
        """Over Amsterdam's canals the boats lie 0.7 m above the water and
        outnumber its returns ten to one, rising in a continuum from just above
        the water up. With a metre's clearance every canal read +0.32 m NAP
        against a real -0.40."""
        from src.surfaces import surface_level

        rng = np.random.default_rng(2)
        water = rng.normal(-0.42, 0.04, 2500)
        boats = rng.uniform(-0.3, 1.2, 25000)
        noise = rng.uniform(-0.8, -0.5, 150)
        level = surface_level(np.concatenate([water, boats, noise]))
        self.assertAlmostEqual(level, -0.40, delta=0.06)

    def test_the_water_runs_on_under_a_bridge(self):
        """The BGT cuts each pier of a canal bridge out of the water as a hole;
        taken for an island, it raised a mound across the canal under every
        bridge in Amsterdam. A pier mostly bordered by water is water; a bridge
        part on land, or one up on the deck, is not."""
        from types import SimpleNamespace
        from unittest import mock

        import shapely

        import src.surfaces as surfaces
        from src.geo import BBox

        hole = [(40, 4), (44, 4), (44, 6), (40, 6), (40, 4)]
        canal = shapely.Polygon([(0, 0), (100, 0), (100, 10), (0, 10)], [hole])
        rings = [[np.asarray(canal.exterior.coords), np.asarray(hole, float)]]
        pier = {"type": "Polygon", "coordinates": [hole]}
        on_land = {"type": "Polygon", "coordinates": [[[40, 30], [44, 30], [44, 34], [40, 34], [40, 30]]]}
        deck = {"type": "Polygon", "coordinates": [[[38, -2], [46, -2], [46, 12], [38, 12], [38, -2]]]}
        rows = [
            {"geometry": pier, "properties": {"relatieve_hoogteligging": 0}},
            {"geometry": on_land, "properties": {"relatieve_hoogteligging": 0}},
            {"geometry": deck, "properties": {"relatieve_hoogteligging": 1}},
        ]

        def fetch(collection, _bbox, **_kwargs):
            return (rows if collection == "overbruggingsdeel" else []), SimpleNamespace()

        with mock.patch.object(surfaces, "fetch_current", fetch):
            polygons, found, filled = surfaces._water_under_bridges(
                [canal], rings, BBox(0.0, 0.0, 100.0, 100.0), {}
            )
        self.assertEqual(filled, 1)
        self.assertEqual(len(polygons), 1)
        self.assertEqual(len(polygons[0].interiors), 0)
        self.assertAlmostEqual(polygons[0].area, 1000.0, delta=1.0)
        self.assertEqual(len(found[0]), 1)

    def test_a_water_flown_twice_reads_its_lower_peak(self):
        """A tidal river flown at two tides has two water peaks; the level is
        one of them, not the gap between."""
        from src.surfaces import surface_level

        rng = np.random.default_rng(3)
        low = rng.normal(-0.82, 0.04, 1500)
        high = rng.normal(-0.05, 0.05, 4000)
        level = surface_level(np.concatenate([low, high]))
        self.assertAlmostEqual(level, -0.82, delta=0.06)

    def test_one_river_is_one_level(self):
        """The BGT cuts the Nieuwe Waterweg into polygons; ferries moored in
        one gave it +3.55 m NAP beside -0.99 m, and the terrain cut below each
        left a 4.5 m cliff across the river."""
        import shapely

        from src.surfaces import water_groups, water_levels

        river = [shapely.box(0, 0, 100, 50), shapely.box(100, 0, 200, 50), shapely.box(200, 0, 300, 50)]
        pond = shapely.box(0, 200, 20, 220)
        polygons = river + [pond]
        rng = np.random.default_rng(2)
        samples = [
            rng.normal(-0.8, 0.03, 300),
            np.concatenate([rng.normal(-0.8, 0.03, 40), rng.uniform(3.0, 4.0, 400)]),
            np.zeros(0),  # no return at all: it is still river
            rng.normal(2.6, 0.02, 200),
        ]
        groups = water_groups(polygons)
        self.assertEqual(len(set(groups[:3])), 1)
        self.assertNotEqual(groups[0], groups[3])
        levels, measured = water_levels(polygons, samples, [np.nan] * 4)
        self.assertTrue(np.allclose(levels[:3], levels[0]))
        self.assertAlmostEqual(levels[0], -0.8, delta=0.05)
        self.assertAlmostEqual(levels[3], 2.6, delta=0.05)
        self.assertTrue(measured.all())

    def test_water_with_no_reading_is_kept(self):
        """A river polygon with no return and no surveyed bank was dropped and
        drawn as land: 38,800 m2 of the Nieuwe Waterweg. It takes the level of
        the waters that have one."""
        import shapely

        from src.surfaces import water_levels

        polygons = [shapely.box(0, 0, 10, 10), shapely.box(500, 0, 510, 10)]
        levels, measured = water_levels(
            polygons, [np.full(100, 0.4), np.zeros(0)], [np.nan, np.nan]
        )
        self.assertTrue(np.isfinite(levels).all())
        self.assertAlmostEqual(levels[1], 0.4, places=6)
        self.assertEqual(list(measured), [True, False])


class TestPathsOverWater(unittest.TestCase):
    """Lidar does not reflect off water, so the bare-earth grid has a hole over
    every body and the filler interpolates across it. The result dips: measured
    over a square kilometre of Gelderland the filled ground mid-water sits
    1.45 m below its own bank, and a footpath draped on that follows it down
    and disappears under the surface it is meant to cross."""

    @staticmethod
    def _body(level, ring):
        from src.surfaces import WaterBody

        return WaterBody(rings=[np.asarray(ring, dtype=float)],
                         level_nap=level, area_m2=100.0, measured=True)

    def test_a_path_does_not_dive_into_the_ditch_it_crosses(self):
        from src.surfaces import _hold_above_water

        ditch = self._body(
            4.0, [[10, -5], [20, -5], [20, 25], [10, 25], [10, -5]]
        )
        points = np.array([[5.0, 10.0], [15.0, 10.0], [25.0, 10.0]])
        # Bank, dip, bank: what the gap filler leaves behind.
        draped = np.array([5.0, 2.6, 5.0])

        held = _hold_above_water(points, draped, [ditch], 0.25)
        self.assertAlmostEqual(held[1], 4.25, places=6)
        # The banks are above water already and are left exactly alone.
        self.assertAlmostEqual(held[0], 5.0, places=6)
        self.assertAlmostEqual(held[2], 5.0, places=6)

    def test_a_bridge_already_clear_of_the_water_is_left_alone(self):
        """Held, not pinned: a real bridge rides higher than a culvert."""
        from src.surfaces import _hold_above_water

        ditch = self._body(4.0, [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]])
        points = np.array([[5.0, 5.0]])
        held = _hold_above_water(points, np.array([9.0]), [ditch], 0.25)
        self.assertAlmostEqual(held[0], 9.0, places=6)

    def test_each_body_holds_its_own_level(self):
        """Levels across one area run to metres. A shared floor would lift a
        low canal's path into the air to clear a high one."""
        from src.surfaces import _hold_above_water

        low = self._body(1.0, [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]])
        high = self._body(8.0, [[20, 0], [30, 0], [30, 10], [20, 10], [20, 0]])
        points = np.array([[5.0, 5.0], [25.0, 5.0]])
        held = _hold_above_water(points, np.array([-2.0, -2.0]), [low, high], 0.25)
        self.assertAlmostEqual(held[0], 1.25, places=6)
        self.assertAlmostEqual(held[1], 8.25, places=6)

    def test_no_water_changes_nothing(self):
        from src.surfaces import _hold_above_water

        z = np.array([1.0, 2.0, 3.0])
        points = np.zeros((3, 2))
        self.assertTrue(np.array_equal(_hold_above_water(points, z, [], 0.25), z))
        self.assertTrue(np.array_equal(_hold_above_water(points, z, None, 0.25), z))

    def test_the_setting_reaches_the_config(self):
        from src.config import DEFAULTS

        self.assertEqual(DEFAULTS["surfaces"]["road_water_clearance_m"], 0.25)
