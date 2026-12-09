"""Checks for the parts that are easy to get subtly wrong.

Run everything (network tests included):

    python tests/test_pipeline.py

Run only the offline tests:

    python tests/test_pipeline.py --offline
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import sys
import tempfile
import time
import unittest
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.buildings import (  # noqa: E402
    _newell_normal,
    _plane_basis,
    decode_vertices,
    is_degenerate_surface,
    triangulate_surface,
)
from src.config import load_config  # noqa: E402
from src.elevation import _bilinear_on_grid, _fill_holes, _resample_to_grid  # noqa: E402
from src.facade import STYLES, render_facade_tile, style_for_height  # noqa: E402
from src.geo import (  # noqa: E402
    BBox,
    GeoContext,
    build_grid_coords,
    parse_bbox,
    validate_bbox,
    wgs84_bbox_to_rd,
)
from src.http_util import extract_service_exception, looks_like_xml  # noqa: E402
from src.geo import tile_edges  # noqa: E402

RUN_NETWORK = "--offline" not in sys.argv
# Found, not imported: importing it loads the whole of Blender.
HAVE_BPY = importlib.util.find_spec("bpy") is not None



def cross2d(a: np.ndarray, b: np.ndarray):
    """Z component of the cross product of 2-D vectors.

    NumPy 2.0 deprecated passing 2-D vectors to np.cross and will remove it,
    so the determinant is spelled out rather than relying on that path.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class TestGeo(unittest.TestCase):
    def test_bbox_rejects_inverted(self):
        with self.assertRaises(ValueError):
            BBox(10, 10, 0, 20)

    def test_local_frame_round_trips(self):
        bbox = BBox(136000, 455000, 137000, 456000)
        geo = GeoContext.from_bbox(bbox)
        self.assertEqual(geo.origin, (136500.0, 455500.0))

        local = geo.rd_to_local(136000.0, 456000.0)
        self.assertAlmostEqual(local[0], -500.0)
        self.assertAlmostEqual(local[1], 500.0)

        back = geo.local_to_rd(*local)
        self.assertAlmostEqual(back[0], 136000.0)
        self.assertAlmostEqual(back[1], 456000.0)

    def test_wgs84_bbox_converts_to_utrecht(self):
        # A box over Utrecht city centre in lon/lat.
        bbox = parse_bbox(
            {
                "crs": "EPSG:4326",
                "xmin": 5.108,
                "ymin": 52.086,
                "xmax": 5.123,
                "ymax": 52.096,
            }
        )
        # Utrecht sits near RD 136000, 455000.
        self.assertTrue(133000 < bbox.xmin < 139000, bbox)
        self.assertTrue(453000 < bbox.ymin < 458000, bbox)

    def test_wgs84_envelope_is_a_superset(self):
        """Edge sampling must not clip the box the way four corners can."""
        wgs = BBox(5.10, 52.08, 5.14, 52.11)
        rd = wgs84_bbox_to_rd(wgs)
        corners_only = wgs84_bbox_to_rd(wgs, edge_samples=1)
        self.assertLessEqual(rd.xmin, corners_only.xmin + 1e-9)
        self.assertGreaterEqual(rd.xmax, corners_only.xmax - 1e-9)

    def test_lonlat_without_crs_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_bbox(BBox(5.10, 52.08, 5.14, 52.11))

    def test_non_square_bbox_warns(self):
        warnings = validate_bbox(BBox(136000, 455000, 137000, 455400))
        self.assertTrue(any("not square" in w for w in warnings), warnings)

    def test_grid_spans_bbox_inclusively(self):
        bbox = BBox(0, 0, 1000, 1000)
        xs, ys = build_grid_coords(bbox, 257)
        self.assertEqual(xs[0], 0.0)
        self.assertEqual(xs[-1], 1000.0)
        self.assertAlmostEqual(float(xs[1] - xs[0]), 1000.0 / 256)


class TestCityJSON(unittest.TestCase):
    def test_transform_is_applied(self):
        """Quantised vertices must come back as real RD coordinates."""
        transform = {"scale": [0.001, 0.001, 0.001], "translate": [136000.0, 455000.0, 0.0]}
        decoded = decode_vertices([[1000, 2000, 3000]], transform)
        np.testing.assert_allclose(decoded[0], [136001.0, 455002.0, 3.0])

    def test_newell_normal_points_up_for_ccw_ring(self):
        ring = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
        np.testing.assert_allclose(_newell_normal(ring), [0, 0, 1], atol=1e-9)

    def test_plane_basis_is_right_handed(self):
        for normal in (
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.3, -0.5, 0.81]) / np.linalg.norm([0.3, -0.5, 0.81]),
        ):
            u, v = _plane_basis(normal)
            np.testing.assert_allclose(np.cross(u, v), normal, atol=1e-9)

    def test_triangulates_square(self):
        ring = np.array([[0, 0, 5], [10, 0, 5], [10, 10, 5], [0, 10, 5]], dtype=float)
        tris = triangulate_surface([ring])
        self.assertEqual(len(tris), 2)
        area = sum(
            0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) for t in tris
        )
        self.assertAlmostEqual(area, 100.0)

    def test_triangulates_ring_with_hole(self):
        outer = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], dtype=float)
        hole = np.array([[3, 3, 0], [3, 7, 0], [7, 7, 0], [7, 3, 0]], dtype=float)
        tris = triangulate_surface([outer, hole])
        area = sum(
            0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) for t in tris
        )
        # 100 for the square minus 16 for the hole.
        self.assertAlmostEqual(area, 84.0, places=6)

    def test_triangulates_vertical_wall(self):
        """Walls are vertical, which is the degenerate case for XY projection."""
        wall = np.array(
            [[0, 0, 0], [0, 0, 10], [10, 0, 10], [10, 0, 0]], dtype=float
        )
        tris = triangulate_surface([wall])
        area = sum(
            0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) for t in tris
        )
        self.assertAlmostEqual(area, 100.0)

    def test_winding_follows_surface_normal(self):
        ring = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], dtype=float)
        expected = _newell_normal(ring)
        for tri in triangulate_surface([ring]):
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            self.assertGreater(float(normal @ expected), 0.0)

    def test_non_planar_surface_still_triangulates(self):
        """LoD2.2 roof faces are not exactly planar."""
        ring = np.array(
            [[0, 0, 0], [10, 0, 0.4], [10, 10, 0], [0, 10, -0.3]], dtype=float
        )
        self.assertEqual(len(triangulate_surface([ring])), 2)

    def test_degenerate_surface_is_detected(self):
        sliver = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=float)
        self.assertTrue(is_degenerate_surface([sliver]))
        self.assertFalse(
            is_degenerate_surface(
                [np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)]
            )
        )


class TestGroundFloorSplit(unittest.TestCase):
    """Cutting a wall at the first-floor line must not lose or move any surface."""

    @staticmethod
    def _area(triangles):
        if len(triangles) == 0:
            return 0.0
        return float(
            sum(
                0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0]))
                for t in triangles
            )
        )

    def test_area_is_conserved(self):
        from src.buildings import split_walls_at_height

        rng = np.random.default_rng(11)
        walls = rng.random((500, 3, 3)) * np.array([12.0, 12.0, 9.0])
        lower, upper = split_walls_at_height(walls, np.full(len(walls), 3.6))
        self.assertAlmostEqual(
            self._area(walls), self._area(lower) + self._area(upper), places=6
        )

    def test_nothing_crosses_the_cut(self):
        from src.buildings import split_walls_at_height

        rng = np.random.default_rng(12)
        walls = rng.random((300, 3, 3)) * np.array([10.0, 10.0, 8.0])
        lower, upper = split_walls_at_height(walls, np.full(len(walls), 4.0))
        if len(lower):
            self.assertLessEqual(lower[:, :, 2].max(), 4.0 + 1e-9)
        if len(upper):
            self.assertGreaterEqual(upper[:, :, 2].min(), 4.0 - 1e-9)

    def test_wall_entirely_below_or_above_is_untouched(self):
        from src.buildings import split_walls_at_height

        below = np.array([[[0, 0, 0], [2, 0, 0], [0, 0, 1]]], dtype=float)
        lower, upper = split_walls_at_height(below, np.array([3.0]))
        self.assertEqual(len(lower), 1)
        self.assertEqual(len(upper), 0)

        above = np.array([[[0, 0, 5], [2, 0, 5], [0, 0, 7]]], dtype=float)
        lower, upper = split_walls_at_height(above, np.array([3.0]))
        self.assertEqual(len(lower), 0)
        self.assertEqual(len(upper), 1)

    def test_each_building_is_cut_at_its_own_height(self):
        """The cut follows the terrain, so it cannot be one global plane."""
        from src.buildings import split_walls_at_height

        walls = np.array(
            [
                [[0, 0, 0], [2, 0, 0], [0, 0, 10]],
                [[0, 0, 0], [2, 0, 0], [0, 0, 10]],
            ],
            dtype=float,
        )
        lower, _ = split_walls_at_height(walls, np.array([2.0, 8.0]))
        self.assertLess(self._area(lower[:1]), self._area(lower[1:]))


class TestArchetypes(unittest.TestCase):
    """What a building is decides its facade, where its era cannot."""

    @staticmethod
    def _building(**kwargs):
        from src.buildings import Building

        defaults = dict(
            identifier="NL.IMBAG.Pand.0001",
            wall_tris=np.zeros((0, 3, 3)),
            roof_tris=np.zeros((0, 3, 3)),
            ground_z_nap=0.0,
            roof_max_nap=10.0,
            wall_top_nap=10.0,
            floors=3,
        )
        defaults.update(kwargs)
        return Building(**defaults)

    def test_a_church_is_monumental(self):
        """The Dom: 104 m, built 1382, and no storey count in the BAG."""
        from src.buildings import ARCH_MONUMENTAL, classify_archetype

        dom = self._building(
            roof_max_nap=104.3,
            wall_top_nap=104.3,
            build_year=1382,
            storeys_known=False,
            footprint_m2=1100.0,
        )
        self.assertEqual(classify_archetype(dom), ARCH_MONUMENTAL)

    def test_a_modern_tower_is_not_monumental(self):
        """Height alone must not make something historic."""
        from src.buildings import ARCH_MONUMENTAL, classify_archetype

        tower = self._building(
            roof_max_nap=90.0,
            wall_top_nap=90.0,
            build_year=2017,
            storeys_known=False,
            footprint_m2=900.0,
        )
        self.assertNotEqual(classify_archetype(tower), ARCH_MONUMENTAL)

    def test_a_wide_low_building_is_industrial(self):
        from src.buildings import ARCH_INDUSTRIAL, classify_archetype

        shed = self._building(
            roof_max_nap=8.0,
            wall_top_nap=8.0,
            build_year=1995,
            footprint_m2=4200.0,
        )
        self.assertEqual(classify_archetype(shed), ARCH_INDUSTRIAL)

    def test_a_small_home_is_a_house(self):
        from src.buildings import ARCH_HOUSE, classify_archetype

        house = self._building(
            roof_max_nap=9.0,
            wall_top_nap=7.0,
            build_year=1912,
            function=0,
            footprint_m2=78.0,
        )
        self.assertEqual(classify_archetype(house), ARCH_HOUSE)

    def test_a_large_home_is_an_apartment_block(self):
        from src.buildings import ARCH_APARTMENT, classify_archetype

        block = self._building(
            roof_max_nap=28.0,
            wall_top_nap=28.0,
            build_year=1975,
            function=0,
            footprint_m2=900.0,
        )
        self.assertEqual(classify_archetype(block), ARCH_APARTMENT)

    def test_the_special_archetypes_get_their_own_style_slots(self):
        from src.facade import ARCHETYPE_STYLE, SPECIAL_ORDER, style_for_archetype, wall_styles

        self.assertIsNone(style_for_archetype(0, 5))  # house: era decides
        self.assertEqual(style_for_archetype(5, 5), 5)  # monumental
        self.assertEqual(style_for_archetype(4, 5), 6)  # industrial

        styles = wall_styles(5)
        self.assertEqual(len(styles), 5 + len(SPECIAL_ORDER))
        self.assertEqual(styles[5].name, "monumental")
        self.assertEqual(styles[6].name, "industrial")
        # Every archetype with a wall of its own finds that wall.
        for archetype, name in ARCHETYPE_STYLE.items():
            self.assertEqual(styles[style_for_archetype(archetype, 5)].name, name)

    def test_slots_stay_put_when_the_era_count_changes(self):
        """Blender addresses these by index, so they cannot shift about."""
        from src.facade import style_for_archetype, wall_styles

        for variants in (1, 3, 5):
            styles = wall_styles(variants)
            self.assertEqual(
                styles[style_for_archetype(5, variants)].name, "monumental"
            )
            self.assertEqual(
                styles[style_for_archetype(4, variants)].name, "industrial"
            )

    def test_a_church_keeps_its_wall_whole(self):
        """A cathedral has no shopfront to split off."""
        from src.buildings import (
            ARCH_HOUSE,
            ARCH_MONUMENTAL,
            BuildingSet,
            apply_ground_floor_split,
        )

        wall = np.array([[[0, 0, 0], [6, 0, 0], [0, 0, 20]]], dtype=float)
        church = self._building(
            wall_tris=wall.copy(), roof_max_nap=20.0, wall_top_nap=20.0
        )
        church.archetype = ARCH_MONUMENTAL
        house = self._building(
            wall_tris=wall.copy(), roof_max_nap=20.0, wall_top_nap=20.0
        )
        house.archetype = ARCH_HOUSE

        apply_ground_floor_split(BuildingSet([church, house], lod="2.2"), 3.6)

        self.assertEqual(len(church.ground_wall_tris), 0)
        self.assertEqual(len(church.wall_tris), 1)
        self.assertGreater(len(house.ground_wall_tris), 0)


class TestBayFitting(unittest.TestCase):
    """Every wall face must end on a tile edge, not through a window."""

    @staticmethod
    def _wall(x0, x1, height=9.0, y=0.0):
        """Two triangles making a rectangular wall facing -Y."""
        a, b = [x0, y, 0.0], [x1, y, 0.0]
        c, d = [x1, y, height], [x0, y, height]
        return np.array([[a, b, c], [a, c, d]], dtype=float)

    def test_a_house_front_gets_a_whole_number_of_bays(self):
        from src.facade_uv import fit_wall_u

        # 5.4 m front on a 4 m tile: fixed tiling would cut a window in half.
        walls = self._wall(0.0, 5.4)
        u = fit_wall_u(walls, np.zeros(len(walls), dtype=np.int32), np.array([4.0]))

        self.assertAlmostEqual(u.min(), 0.0, places=9)
        span = u.max() - u.min()
        self.assertAlmostEqual(span, round(span), places=9)
        self.assertGreaterEqual(span, 1.0)

    def test_every_face_of_a_real_range_of_widths_lands_on_an_edge(self):
        from src.facade_uv import fit_wall_u

        rng = np.random.default_rng(4)
        widths = rng.uniform(3.0, 40.0, 60)
        walls, owners = [], []
        for index, width in enumerate(widths):
            # Spread them out so each is its own face.
            walls.append(self._wall(0.0, width, y=index * 20.0))
            owners.append(np.full(2, index, dtype=np.int32))

        u = fit_wall_u(
            np.concatenate(walls), np.concatenate(owners), np.full(len(widths), 4.0)
        )
        per_face = u.reshape(len(widths), -1)
        for index, row in enumerate(per_face):
            span = row.max() - row.min()
            self.assertAlmostEqual(
                span, round(span), places=8, msg=f"wall {widths[index]:.2f} m"
            )

    def test_bays_stay_close_to_the_requested_width(self):
        from src.facade_uv import fit_wall_u

        for width in (4.4, 7.9, 12.3, 25.1):
            walls = self._wall(0.0, width)
            u = fit_wall_u(walls, np.zeros(2, dtype=np.int32), np.array([4.0]))
            bays = u.max() - u.min()
            self.assertAlmostEqual(width / bays, 4.0, delta=1.0)

    def test_a_sliver_shows_wall_rather_than_a_squashed_window(self):
        """A 0.4 m return must not have a whole window stretched over it."""
        from src.facade_uv import fit_wall_u

        walls = self._wall(0.0, 0.4)
        u = fit_wall_u(walls, np.zeros(2, dtype=np.int32), np.array([4.0]))

        # Centred on the tile seam, which is the pier between windows.
        self.assertLess(abs(u.min() + u.max()), 1e-9)
        self.assertLess(u.max() - u.min(), 0.2)

    def test_the_ground_storey_agrees_with_the_wall_above_it(self):
        from src.buildings import split_walls_at_height
        from src.facade_uv import fit_wall_u

        walls = self._wall(0.0, 13.7)
        lower, upper = split_walls_at_height(walls, np.full(len(walls), 3.6))

        combined = np.concatenate([upper, lower])
        owners = np.zeros(len(combined), dtype=np.int32)
        u = fit_wall_u(combined, owners, np.array([4.0]))

        upper_u = u[: len(upper) * 3]
        lower_u = u[len(upper) * 3 :]
        self.assertAlmostEqual(upper_u.min(), lower_u.min(), places=9)
        self.assertAlmostEqual(upper_u.max(), lower_u.max(), places=9)

    def test_the_result_does_not_depend_on_where_the_origin_is(self):
        """It is computed in RD and consumed in local metres."""
        from src.facade_uv import fit_wall_u

        walls = self._wall(0.0, 9.3)
        owners = np.zeros(2, dtype=np.int32)
        tile = np.array([4.0])

        shifted = walls + np.array([136500.0, 455500.0, 12.0])
        np.testing.assert_allclose(
            fit_wall_u(walls, owners, tile), fit_wall_u(shifted, owners, tile), atol=1e-9
        )

    def test_the_sides_of_a_building_are_separate_faces(self):
        from src.facade_uv import wall_face_ids

        front = self._wall(0.0, 8.0, y=0.0)
        back = self._wall(0.0, 8.0, y=6.0)
        side = np.array(
            [[[0, 0, 0], [0, 6, 0], [0, 6, 9]], [[0, 0, 0], [0, 6, 9], [0, 0, 9]]],
            dtype=float,
        )
        walls = np.concatenate([front, back, side])
        _, count = wall_face_ids(walls, np.zeros(len(walls), dtype=np.int32))
        self.assertEqual(count, 3)

    def test_one_wall_stays_one_face_however_it_was_triangulated(self):
        from src.facade_uv import wall_face_ids

        walls = np.concatenate(
            [self._wall(0.0, 4.0), self._wall(4.0, 9.0), self._wall(9.0, 11.0)]
        )
        _, count = wall_face_ids(walls, np.zeros(len(walls), dtype=np.int32))
        self.assertEqual(count, 1)

    def test_the_same_wall_on_two_buildings_stays_two_faces(self):
        """A terrace is a row of houses, not one continuous ribbon."""
        from src.facade_uv import wall_face_ids

        walls = np.concatenate([self._wall(0.0, 5.4), self._wall(5.4, 10.8)])
        owners = np.array([0, 0, 1, 1], dtype=np.int32)
        _, count = wall_face_ids(walls, owners)
        self.assertEqual(count, 2)

    def test_tile_width_follows_the_archetype(self):
        from src.facade_uv import tile_widths

        cfg = {
            "tile_width_m": 4.0,
            "monumental_tile_m": 7.0,
            "industrial_tile_m": 9.0,
        }
        widths = tile_widths(np.array([0, 4, 5]), cfg)
        np.testing.assert_allclose(widths, [4.0, 9.0, 7.0])


class TestEraStyles(unittest.TestCase):
    def test_build_year_picks_the_era(self):
        from src.facade import STYLES, style_for_building

        n = len(STYLES)
        self.assertEqual(style_for_building(12.0, 1890, n), 0)   # historic
        self.assertEqual(style_for_building(12.0, 1935, n), 1)   # interbellum
        self.assertEqual(style_for_building(12.0, 1960, n), 2)   # postwar
        self.assertEqual(style_for_building(12.0, 1985, n), 3)   # modern
        self.assertEqual(style_for_building(12.0, 2015, n), 4)   # contemporary

    def test_same_height_different_era_gives_different_styles(self):
        from src.facade import STYLES, style_for_building

        n = len(STYLES)
        self.assertNotEqual(
            style_for_building(20.0, 1890, n), style_for_building(20.0, 2015, n)
        )

    def test_missing_year_falls_back_to_height(self):
        from src.facade import STYLES, style_for_building

        n = len(STYLES)
        self.assertEqual(style_for_building(4.0, None, n), 0)
        self.assertGreater(style_for_building(40.0, None, n), 0)

    def test_single_variant_collapses_to_one_style(self):
        from src.facade import style_for_building

        self.assertEqual(style_for_building(40.0, 2015, 1), 0)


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
        from src.validate import CheckReport, check_trees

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


class TestBgtVersioning(unittest.TestCase):
    """Every BGT collection returns its full version history."""

    def test_only_the_open_registration_is_current(self):
        from src.bgt import is_current

        self.assertTrue(is_current({"lokaal_id": "a"}))
        self.assertTrue(is_current({"lokaal_id": "a", "eind_registratie": None}))
        self.assertFalse(
            is_current({"lokaal_id": "a", "eind_registratie": "2022-01-14"})
        )


class TestBuildingFunction(unittest.TestCase):
    def test_gebruiksdoel_maps_to_a_group(self):
        from src.usage import (
            FUNCTION_HOME,
            FUNCTION_OFFICE,
            FUNCTION_RETAIL,
            _group_from_gebruiksdoel,
        )

        self.assertEqual(_group_from_gebruiksdoel("woonfunctie"), FUNCTION_HOME)
        self.assertEqual(_group_from_gebruiksdoel("winkelfunctie"), FUNCTION_RETAIL)
        self.assertEqual(_group_from_gebruiksdoel("kantoorfunctie"), FUNCTION_OFFICE)

    def test_mixed_use_takes_the_street_facing_function(self):
        """A shop under flats is a shop at street level."""
        from src.usage import FUNCTION_RETAIL, _group_from_gebruiksdoel

        self.assertEqual(
            _group_from_gebruiksdoel("woonfunctie,winkelfunctie"), FUNCTION_RETAIL
        )

    def test_lookup_strips_the_3dbag_prefix(self):
        from src.usage import UsageSet

        usage = UsageSet(by_pand={"0344100000071252": 1})
        self.assertEqual(usage.group_for("NL.IMBAG.Pand.0344100000071252"), 1)
        self.assertIsNone(usage.group_for("NL.IMBAG.Pand.0000000000000000"))


class TestElevation(unittest.TestCase):
    def test_nodata_is_masked_not_averaged(self):
        """AHN nodata is ~3.4e38; averaging it in would ruin the whole tile."""
        values = np.array([[1.0, 3.4028235e38], [2.0, 3.0]])
        valid = values < 1e30
        grid, hit = _resample_to_grid(
            values, valid, (0.0, 0.0, 2.0, 2.0), np.array([0.5, 1.5]), np.array([0.5, 1.5])
        )
        self.assertTrue(np.all(np.nan_to_num(grid, nan=0.0) < 10.0))

    def test_holes_are_filled_from_neighbours(self):
        grid = np.full((9, 9), 5.0)
        grid[3:6, 3:6] = np.nan
        filled, missing = _fill_holes(grid)
        self.assertEqual(missing, 9)
        self.assertFalse(np.isnan(filled).any())
        np.testing.assert_allclose(filled, 5.0)

    def test_fill_raises_when_everything_is_nodata(self):
        with self.assertRaises(Exception):
            _fill_holes(np.full((4, 4), np.nan))

    def test_bilinear_sampling(self):
        grid = np.array([[0.0, 10.0], [20.0, 30.0]])
        xs = np.array([0.0, 100.0])
        ys = np.array([0.0, 100.0])
        self.assertAlmostEqual(float(_bilinear_on_grid(grid, xs, ys, 0.0, 0.0)), 0.0)
        self.assertAlmostEqual(float(_bilinear_on_grid(grid, xs, ys, 100.0, 0.0)), 10.0)
        self.assertAlmostEqual(float(_bilinear_on_grid(grid, xs, ys, 50.0, 50.0)), 15.0)
        # Outside the grid clamps rather than extrapolating.
        self.assertAlmostEqual(float(_bilinear_on_grid(grid, xs, ys, -50.0, 0.0)), 0.0)


class TestImagery(unittest.TestCase):
    def test_tiles_cover_every_pixel_exactly_once(self):
        for total, cap in ((4096, 2000), (8192, 2000), (1000, 2000), (2500, 2500)):
            spans = tile_edges(total, cap)
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[-1][1], total)
            for a, b in zip(spans, spans[1:]):
                self.assertEqual(a[1], b[0])
            self.assertTrue(all(end - start <= cap for start, end in spans))

    def test_service_exception_is_recognised(self):
        payload = (
            b'<?xml version="1.0"?>\n<ServiceExceptionReport version="1.3.0">'
            b"<ServiceException>image size too large</ServiceException>"
            b"</ServiceExceptionReport>"
        )
        self.assertTrue(looks_like_xml(payload))
        self.assertEqual(extract_service_exception(payload), "image size too large")

    def test_jpeg_is_not_mistaken_for_xml(self):
        self.assertFalse(looks_like_xml(b"\xff\xd8\xff\xe0\x00\x10JFIF"))


class TestServiceFailures(unittest.TestCase):
    """A dead service should be cheap to discover and obvious to read."""

    def test_connect_is_bounded_separately_from_read(self):
        """One shared timeout makes a dead host cost the whole read budget."""
        from src.http_util import CONNECT_TIMEOUT_S

        self.assertLessEqual(CONNECT_TIMEOUT_S, 15.0)
        # At the configured 180 s read budget, four attempts against a host
        # that is not listening must not run into the minutes.
        worst_case = 4 * CONNECT_TIMEOUT_S + (2 + 4 + 8)
        self.assertLess(worst_case, 60.0)

    def test_unreachable_is_told_apart_from_a_refusal(self):
        import requests

        from src.http_util import is_unreachable

        self.assertTrue(is_unreachable(requests.ConnectionError("boom")))
        self.assertTrue(is_unreachable(requests.ConnectTimeout("boom")))
        # A refusal reached a server, so it is a different kind of problem.
        self.assertFalse(is_unreachable(requests.HTTPError("400")))
        self.assertFalse(is_unreachable(ValueError("nope")))

    def test_error_text_is_readable(self):
        from src.http_util import short_error

        raw = (
            "HTTPSConnectionPool(host='api.3dbag.nl', port=443): Max retries "
            "exceeded with url: /collections/pand/items (Caused by "
            "ConnectTimeoutError(<HTTPSConnection object at 0x10a41c690>, "
            "'Connection to api.3dbag.nl timed out. (connect timeout=180.0)'))"
        )
        self.assertEqual(short_error(Exception(raw)), "connection timed out")
        self.assertEqual(
            short_error(Exception("HTTPSConnectionPool(...): Read timed out.")),
            "connected, but the server never replied",
        )
        self.assertEqual(
            short_error(Exception("Connection reset by peer")),
            "connection reset by the server",
        )
        # Anything unrecognised still comes through, just bounded.
        self.assertLess(len(short_error(Exception("x" * 500))), 165)

    def test_host_is_extracted_for_the_message(self):
        from src.http_util import host_of

        self.assertEqual(host_of("https://api.3dbag.nl/collections/pand"), "api.3dbag.nl")

    def test_preflight_reports_every_service_that_is_down(self):
        from src import http_util

        original = http_util.check_reachable
        try:
            http_util.check_reachable = lambda url, timeout=8.0: (
                ("3dbag" not in url), "connection timed out"
            )
            down = http_util.preflight(
                {
                    "buildings (3DBAG)": "https://api.3dbag.nl/collections/pand/items",
                    "AHN terrain (PDOK)": "https://service.pdok.nl/rws/ahn/wcs/v1_0",
                }
            )
        finally:
            http_util.check_reachable = original

        self.assertEqual(len(down), 1)
        self.assertIn("api.3dbag.nl", down[0])
        self.assertIn("buildings (3DBAG)", down[0])


class TestOfflineBuilds(unittest.TestCase):
    """`--offline` builds from what an earlier run downloaded, or stops."""

    URL = "https://api.3dbag.nl/collections/pand/items"

    def setUp(self):
        import unittest.mock as mock

        from src import http_util

        self.http_util = http_util
        self.addCleanup(http_util.keep_downloads, None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.network = mock.patch.object(http_util.requests, "get").start()
        self.addCleanup(mock.patch.stopall)

    def _serve(self, body: bytes):
        import requests

        response = requests.Response()
        response.status_code = 200
        response._content = body
        self.network.return_value = response

    def test_a_download_is_kept_and_read_back_offline(self):
        http_util = self.http_util
        self._serve(b'{"features": [1, 2]}')
        http_util.keep_downloads(self.tmp)
        http_util.get_with_retry(self.URL, params={"limit": 2}, description="3DBAG page 0")
        kept = http_util.kept_path(self.URL, {"limit": 2})
        self.assertEqual(kept.parent, self.tmp / "_downloads")
        self.assertEqual(kept.read_bytes(), b'{"features": [1, 2]}')

        self.network.reset_mock()
        http_util.keep_downloads(self.tmp, offline=True)
        response = http_util.get_with_retry(
            self.URL, params={"limit": 2}, description="3DBAG page 0"
        )
        self.assertEqual(response.json(), {"features": [1, 2]})
        self.network.assert_not_called()
        # Another page of the same service is another download, not this one.
        with self.assertRaises(SystemExit):
            http_util.get_with_retry(
                self.URL, params={"limit": 2, "offset": 2}, description="3DBAG page 0"
            )

    def test_a_missing_download_stops_the_build_and_names_the_file(self):
        """A stage that carries on without its download online must not
        offline: the model would quietly differ from the online one."""
        from src.elevation import ensure_dsm

        self.http_util.keep_downloads(self.tmp, offline=True)
        with self.assertRaises(SystemExit) as caught:
            ensure_dsm(
                BBox(136500, 455700, 136900, 456100),
                self.tmp,
                wcs_url="https://service.pdok.nl/rws/ahn/wcs/v1_0",
            )
        message = str(caught.exception)
        self.assertIn(str(self.tmp / "_downloads" / "service_pdok_nl_rws_ahn_wcs_v1_0-"), message)
        self.assertIn("without --offline", message)
        self.network.assert_not_called()

    def test_offline_a_service_answers_when_its_downloads_were_kept(self):
        """The 3DBAG probe offline must send the buildings where the online
        run took them: to the API when it answered, else to the tiles."""
        http_util = self.http_util
        http_util.keep_downloads(self.tmp, offline=True)
        self.assertFalse(http_util.check_reachable("https://api.3dbag.nl/collections/pand")[0])

        self._serve(b'{"features": []}')
        http_util.keep_downloads(self.tmp)
        http_util.get_with_retry(self.URL, params={"limit": 2})
        self.network.reset_mock()
        http_util.keep_downloads(self.tmp, offline=True)
        self.assertTrue(http_util.check_reachable("https://api.3dbag.nl/collections/pand")[0])
        self.assertFalse(http_util.check_reachable("https://data.3dbag.nl/api/BAG3D/wfs")[0])
        self.network.assert_not_called()

    def test_offline_takes_a_cache_whatever_its_age(self):
        """An expired cache is fetched again online; offline it is all there
        is, because the run that filled it may have kept no download."""
        from src.osm import tile_elements

        area = BBox(136500, 455700, 136600, 455800)
        self._serve(
            b'<osm><node id="1" lat="52.09" lon="5.12">'
            b'<tag k="amenity" v="bench"/></node></osm>'
        )
        tile_elements(area, cache_dir=self.tmp, pause_s=0.0)
        for cached in self.tmp.glob("*.json.gz"):
            os.utime(cached, (time.time() - 90 * 86400,) * 2)

        self.network.reset_mock()
        self.http_util.keep_downloads(self.tmp, offline=True)
        elements, _ = tile_elements(area, cache_dir=self.tmp, max_age_days=30.0, pause_s=0.0)
        self.assertEqual([e["id"] for e in elements], [1])
        self.network.assert_not_called()

    def test_sign_faces_come_from_their_cache_offline(self):
        """Commons faces are cached for every area under work/_signs, not
        downloaded per area. Offline, a face that is neither there nor known
        to be missing on Commons stops the run."""
        from PIL import Image

        from src.sign_faces import CommonsClient

        (self.tmp / "missing.json").write_text('["Nederlands verkeersbord X9.svg"]')
        client = CommonsClient(self.tmp, pause_s=0.0)
        Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(client._cached("Nederlands verkeersbord C2.svg"))

        self.http_util.keep_downloads(self.tmp / "area", offline=True)
        self.assertIsNotNone(client.get(["Nederlands verkeersbord C2.svg"]))
        self.assertIsNone(client.get(["Nederlands verkeersbord X9.svg"]))
        with self.assertRaises(SystemExit) as caught:
            client.get(["Nederlands verkeersbord C3.svg"])
        self.assertIn(str(client._cached("Nederlands verkeersbord C3.svg")), str(caught.exception))
        self.network.assert_not_called()


class TestShadowCasting(unittest.TestCase):
    """Shadows cast from the geometry the model already has.

    A shadow detector working from pixels alone cannot tell a dark roof from
    a dark roof's shadow. This pipeline knows where the buildings and the
    trees are in three dimensions, so it computes the shadow from the thing
    that casts it, which is the whole reason the relighting can be trusted
    not to stain a dark surface.
    """

    @staticmethod
    def _one_box(height=10.0, size=100):
        surface = np.zeros((size, size))
        surface[size // 2 - 2 : size // 2 + 2, size // 2 - 2 : size // 2 + 2] = height
        return surface

    def _shadow_centre(self, mask):
        rows, cols = np.where(mask > 0.5)
        if not len(rows):
            return None
        half = mask.shape[0] / 2.0
        # East and north offsets in cells from the middle of the raster.
        return float(cols.mean() - half), float(half - rows.mean())

    def test_the_shadow_falls_away_from_the_sun(self):
        from src.relight import cast_shadow

        surface = self._one_box()
        for azimuth, east, north in (
            (180.0, 0.0, +1.0),   # sun due south, shadow to the north
            (0.0, 0.0, -1.0),     # sun due north, shadow to the south
            (90.0, -1.0, 0.0),    # sun due east, shadow to the west
            (270.0, +1.0, 0.0),   # sun due west, shadow to the east
            (225.0, +1.0, +1.0),  # sun south-west, shadow north-east
        ):
            centre = self._shadow_centre(cast_shadow(surface, 1.0, azimuth, 45.0))
            self.assertIsNotNone(centre, f"no shadow at azimuth {azimuth}")
            got_east, got_north = centre
            self.assertGreater(
                got_east * east + got_north * north, 1.0,
                f"sun at {azimuth} deg put the shadow {got_east:+.1f} east "
                f"{got_north:+.1f} north",
            )

    def test_a_lower_sun_casts_a_longer_shadow(self):
        """And by the right amount: height over the tangent of the elevation."""
        from src.relight import cast_shadow

        surface = self._one_box(height=10.0, size=160)
        for elevation, expect in ((45.0, 10.0), (26.565, 20.0), (18.435, 30.0)):
            mask = cast_shadow(surface, 1.0, 180.0, elevation)
            rows = np.where(mask.any(axis=1))[0]
            # The box occupies four rows; the shadow runs north of it.
            length = (160 // 2 - 2) - rows.min()
            self.assertAlmostEqual(
                length, expect, delta=2.0,
                msg=f"at {elevation} deg the shadow ran {length} m, not {expect}",
            )

    def test_a_taller_building_casts_a_longer_shadow(self):
        from src.relight import cast_shadow

        short = cast_shadow(self._one_box(5.0), 1.0, 180.0, 30.0)
        tall = cast_shadow(self._one_box(20.0), 1.0, 180.0, 30.0)
        self.assertGreater(tall.sum(), short.sum() * 2.0)

    def test_nothing_shadows_itself_round_the_edge(self):
        """A roll would let a tower on the north edge darken the south one."""
        from src.relight import cast_shadow

        surface = np.zeros((80, 80))
        surface[0:3, 38:42] = 30.0  # a tower on the north edge
        # Sun in the south, so the shadow would run north -- off the raster.
        mask = cast_shadow(surface, 1.0, 180.0, 20.0)
        self.assertEqual(
            float(mask[40:].sum()), 0.0,
            "the shadow wrapped round to the far side of the area",
        )

    def test_flat_ground_casts_nothing(self):
        from src.relight import cast_shadow

        self.assertEqual(
            float(cast_shadow(np.zeros((60, 60)), 1.0, 180.0, 30.0).sum()), 0.0
        )

    def test_a_slope_shadows_itself(self):
        """Heights are absolute NAP, not height above ground, so a hillside
        shades its own far slope. Arnhem is on a moraine and Bronbeek is on
        the side of it."""
        from src.relight import cast_shadow

        rows = np.arange(100)
        # A ridge: climbs to the middle, drops away north of it.
        surface = np.minimum(rows, 100 - rows)[:, None] * np.ones((1, 100)) * 0.8
        mask = cast_shadow(surface, 1.0, 180.0, 20.0)
        self.assertGreater(
            float(mask[:50].mean()), 0.3,
            "the north-facing slope is not in its own shadow",
        )
        self.assertLess(float(mask[55:].mean()), 0.05, "the sunlit side is shaded")

    def test_a_pitched_roof_is_burned_at_its_real_slope(self):
        """Averaging a triangle's three corner heights gets a flat roof right
        and a pitched one wrong, which is most Dutch houses."""
        from src.geo import BBox
        from src.relight import burn_triangles

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        raster = np.zeros((100, 100))
        # A slope climbing from 4 m at y=20 to 16 m at y=60.
        pitch = np.array([
            [[20.0, 20.0, 4.0], [80.0, 20.0, 4.0], [80.0, 60.0, 16.0]],
            [[20.0, 20.0, 4.0], [80.0, 60.0, 16.0], [20.0, 60.0, 16.0]],
        ])
        burn_triangles(pitch, bbox, raster)
        low = float(raster[78, 50])    # y ~ 22, near the eaves
        high = float(raster[42, 50])   # y ~ 58, near the ridge
        self.assertAlmostEqual(low, 4.0, delta=1.0)
        self.assertAlmostEqual(high, 16.0, delta=1.0)
        self.assertGreater(
            high - low, 8.0,
            "the roof was burned flat; a pitch of 12 m came out as "
            f"{high - low:.1f} m",
        )

    def test_only_the_triangle_is_burned_not_its_bounding_box(self):
        """A thin diagonal covers an eighth of the box it sits in. Filling the
        box instead would have every building shadow a square."""
        from src.geo import BBox
        from src.relight import burn_triangles

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        raster = np.zeros((100, 100))
        wedge = np.array([
            [[10.0, 10.0, 9.0], [90.0, 10.0, 9.0], [90.0, 20.0, 9.0]],
        ])
        burn_triangles(wedge, bbox, raster)
        covered = float((raster > 1.0).sum())
        # Half of an 80 x 10 m box.
        self.assertAlmostEqual(covered, 400.0, delta=80.0)
        self.assertLess(
            covered, 600.0,
            f"{covered:.0f} cells burned for a triangle of about 400",
        )
        # The corner outside the hypotenuse stays clear.
        self.assertAlmostEqual(float(raster[82, 15]), 0.0, places=6)

    def test_a_low_sun_over_regular_streets_is_still_found(self):
        """Shadows merge into a sheet there, which flattens the score surface
        into basins. Refining only the best coarse candidate settled 20
        degrees off this case."""
        from src.relight import cast_shadow, fit_sun

        rng = np.random.default_rng(3)
        surface = np.zeros((600, 600))
        for row in range(30, 570, 44):
            for col in range(30, 570, 70):
                surface[row : row + 20, col : col + 50] = rng.uniform(7, 14)
        mask = cast_shadow(surface, 0.5, 300.0, 14.0)
        luminance = np.full(surface.shape, 150.0)
        luminance[surface > 0.5] = 90.0
        luminance -= 55.0 * mask
        luminance += rng.normal(0, 8, luminance.shape)

        azimuth, elevation, _ = fit_sun(surface, luminance, 0.5)
        gap = min(abs(azimuth - 300.0), 360.0 - abs(azimuth - 300.0))
        self.assertLess(gap, 8.0, f"azimuth {azimuth} against 300")
        self.assertLess(abs(elevation - 14.0), 8.0)

    def test_a_mask_that_covers_everything_scores_nothing(self):
        """A mask with almost no variance cannot be scored -- the
        correlation's denominator goes to zero and the answer is noise. So a
        sun low enough to shadow the whole area must never win, however well
        'everything' happens to correlate with a dark photo.

        The bound is deliberately loose. A tighter one would be a belief about
        how much of a city is in shadow rather than a numerical guard, and
        would reject the right answer for a dense area under a low sun:
        Bronbeek alone comes to 44%.
        """
        from src.relight import cast_shadow, fit_sun

        rng = np.random.default_rng(17)
        # One tall wall along the south edge. At the bottom of the elevation
        # range its shadow runs the length of the area and covers all of it.
        surface = np.zeros((500, 500))
        surface[-10:, :] = 60.0
        saturating = float(cast_shadow(surface, 0.5, 180.0, 8.0).mean())
        self.assertGreater(
            saturating, 0.95, "the fixture cannot saturate; nothing to guard"
        )
        # A photo that is dark nearly everywhere, for reasons that are not
        # this shadow -- so 'shadow everything' correlates with it.
        luminance = np.full(surface.shape, 58.0) + rng.normal(0, 7, surface.shape)
        luminance[surface > 1.0] = 150.0

        azimuth, elevation, score = fit_sun(surface, luminance, 0.5)
        if score > 0.05:
            covered = float(cast_shadow(surface, 0.5, azimuth, elevation).mean())
            self.assertLess(
                covered, 0.95,
                f"the fit accepted a sun shadowing {covered:.0%} of the area",
            )

    def test_a_legitimately_shadowed_area_is_still_fitted(self):
        """The other side of that bound: a real answer may cover a lot of
        ground, and must not be thrown away for it."""
        from src.relight import cast_shadow, fit_sun

        rng = np.random.default_rng(23)
        surface = np.zeros((500, 500))
        for row in range(20, 480, 26):
            for col in range(20, 480, 30):
                surface[row : row + 14, col : col + 20] = rng.uniform(14, 22)
        mask = cast_shadow(surface, 0.5, 200.0, 16.0)
        self.assertGreater(
            float(mask.mean()), 0.55,
            "the fixture is not densely enough shadowed to test the bound",
        )
        luminance = np.full(surface.shape, 150.0)
        luminance[surface > 0.5] = 95.0
        luminance -= 58.0 * mask
        luminance += rng.normal(0, 7, luminance.shape)

        azimuth, _, score = fit_sun(surface, luminance, 0.5)
        self.assertGreater(score, 0.05, "a heavily shadowed area found no sun")
        gap = min(abs(azimuth - 200.0), 360.0 - abs(azimuth - 200.0))
        self.assertLess(gap, 10.0, f"azimuth {azimuth} against 200")

    def test_the_sun_is_recovered_from_the_shadows_it_cast(self):
        """No flight metadata: the WMS does not publish a capture time, so
        the sun is fitted against the area's own geometry."""
        from src.relight import cast_shadow, fit_sun

        rng = np.random.default_rng(3)
        surface = np.zeros((600, 600))
        for row in range(30, 570, 44):
            for col in range(30, 570, 70):
                surface[row : row + 20, col : col + 50] = rng.uniform(7, 14)

        for true_azimuth, true_elevation in ((225.0, 23.0), (150.0, 30.0)):
            mask = cast_shadow(surface, 0.5, true_azimuth, true_elevation)
            luminance = np.full(surface.shape, 150.0)
            luminance[surface > 0.5] = 90.0      # dark roofs, to mislead
            luminance -= 55.0 * mask
            luminance += rng.normal(0, 8, luminance.shape)

            azimuth, elevation, score = fit_sun(surface, luminance, 0.5)
            gap = min(
                abs(azimuth - true_azimuth), 360.0 - abs(azimuth - true_azimuth)
            )
            self.assertLess(gap, 6.0, f"azimuth {azimuth} against {true_azimuth}")
            self.assertLess(
                abs(elevation - true_elevation), 6.0,
                f"elevation {elevation} against {true_elevation}",
            )
            self.assertGreater(score, 0.05)

    def test_an_overcast_flight_fits_no_sun(self):
        """Nothing to remove, and a confident guess would stain the photo
        wherever the buildings happen to be."""
        from src.relight import fit_sun

        rng = np.random.default_rng(11)
        surface = np.zeros((400, 400))
        for row in range(30, 370, 44):
            for col in range(30, 370, 70):
                surface[row : row + 20, col : col + 50] = 10.0
        flat_light = np.full(surface.shape, 140.0) + rng.normal(0, 8, surface.shape)
        _, _, score = fit_sun(surface, flat_light, 0.5)
        self.assertLess(score, 0.05, f"found a sun in an overcast photo: r={score}")

    def test_a_roof_lands_at_its_own_height_over_its_own_footprint(self):
        from src.geo import BBox
        from src.relight import burn_triangles

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        raster = np.zeros((100, 100))
        roof = np.array([
            [[20.0, 20.0, 12.0], [40.0, 20.0, 12.0], [40.0, 40.0, 12.0]],
            [[20.0, 20.0, 12.0], [40.0, 40.0, 12.0], [20.0, 40.0, 12.0]],
        ])
        burn_triangles(roof, bbox, raster)
        # North is up: y=20..40 is rows 60..80, x=20..40 is columns 20..40.
        self.assertAlmostEqual(float(raster[65, 25]), 12.0, places=6)
        self.assertAlmostEqual(float(raster[10, 10]), 0.0, places=6)
        self.assertAlmostEqual(float(raster.max()), 12.0, places=6)
        self.assertAlmostEqual(
            float((raster > 6.0).sum()), 400.0, delta=45.0,
            msg="the 20 x 20 m roof did not cover about 400 cells",
        )

    def test_the_tallest_thing_over_a_cell_wins(self):
        """A roof and the wall under it project onto the same cells, and what
        casts a shadow is the top."""
        from src.geo import BBox
        from src.relight import burn_triangles

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        raster = np.zeros((100, 100))
        low = np.array([[[10.0, 10.0, 3.0], [60.0, 10.0, 3.0], [60.0, 60.0, 3.0]]])
        high = np.array([[[10.0, 10.0, 18.0], [60.0, 10.0, 18.0], [60.0, 60.0, 18.0]]])
        burn_triangles(np.concatenate([high, low]), bbox, raster)
        self.assertAlmostEqual(float(raster.max()), 18.0, places=6)
        burn_triangles(low, bbox, raster)
        self.assertAlmostEqual(
            float(raster.max()), 18.0, places=6,
            msg="a later, lower triangle overwrote a taller one",
        )

    def test_a_canopy_stands_at_the_top_of_its_crown(self):
        from src.geo import BBox
        from src.relight import burn_canopies

        class Trees:
            trees = [type("T", (), {
                "x": 50.0, "y": 50.0, "ground_z_nap": 4.0,
                "height_m": 16.0, "crown_radius_m": 6.0,
            })()]

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        raster = np.zeros((100, 100))
        burn_canopies(Trees(), bbox, raster)
        self.assertAlmostEqual(float(raster[50, 50]), 20.0, places=6)
        self.assertAlmostEqual(float(raster[10, 10]), 0.0, places=6)
        self.assertAlmostEqual(
            float((raster > 1.0).sum()), np.pi * 36.0, delta=20.0
        )

    def test_the_ground_is_the_floor_and_things_stand_on_it(self):
        from src.geo import BBox
        from src.relight import surface_raster

        class Sloped:
            def sample(self, x, y):
                return 2.0 + 0.05 * np.asarray(x)

        class Buildings:
            buildings = [type("B", (), {"roof_tris": np.array([
                [[40.0, 40.0, 30.0], [60.0, 40.0, 30.0], [60.0, 60.0, 30.0]],
            ])})()]

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        raster = surface_raster(bbox, 1.0, terrain=Sloped(), buildings=Buildings())
        self.assertAlmostEqual(float(raster[50, 5]), 2.0 + 0.05 * 5.5, delta=0.1)
        self.assertAlmostEqual(float(raster.max()), 30.0, places=6)


class TestDeShadowing(unittest.TestCase):
    """Taking the flown sun back out of the photo.

    A Dutch ortho is shot on one morning in late winter, so every roof and
    every square metre of ground carries a hard shadow at one sun angle. An
    engine lighting the model at any other hour then has two suns disagreeing.
    """

    PX = 480
    SPAN = 200.0
    AZIMUTH, ELEVATION = 225.0, 25.0
    # How much darker, per channel, a shadow is in these fixtures. Bluer than
    # it is dark: a shadow is lit by sky alone, so it loses more red.
    SHADE_RGB = (0.42, 0.48, 0.62)
    WEIGHTS = np.array([0.2126, 0.7152, 0.0722])

    class _Flat:
        def sample(self, x, y):
            return np.zeros(len(np.atleast_1d(x)))

    @staticmethod
    def _buildings(boxes, height=10.0):
        tris = []
        for x0, y0, x1, y1 in boxes:
            tris.append([[x0, y0, height], [x1, y0, height], [x1, y1, height]])
            tris.append([[x0, y0, height], [x1, y1, height], [x0, y1, height]])
        roof = np.array(tris, dtype=float)
        return type("Buildings", (), {
            "buildings": [type("B", (), {"roof_tris": roof})()]
        })()

    def _scene(self, folder, *, overcast=False, dark_roofs=True,
               classes=None, inverted=None):
        """A photo of flat ground with boxes on it, shadows and all.

        Returns `(path, shadow mask, roof mask)` with the masks at photo
        resolution, so a test can say what should and should not have moved.
        """
        from PIL import Image

        from src.geo import BBox
        from src.relight import cast_shadow, surface_raster

        bbox = BBox(0.0, 0.0, self.SPAN, self.SPAN)
        boxes = [
            (x, y, x + 12.0, y + 8.0)
            for x in range(20, 180, 30) for y in range(20, 180, 30)
        ]
        buildings = self._buildings(boxes)

        surface = surface_raster(bbox, 0.5, terrain=self._Flat(), buildings=buildings)
        mask = cast_shadow(surface, 0.5, self.AZIMUTH, self.ELEVATION) > 0.5
        roof = surface_raster(bbox, 0.5, buildings=buildings) > 0.5

        def grow(small):
            rows = np.arange(self.PX) * small.shape[0] // self.PX
            cols = np.arange(self.PX) * small.shape[1] // self.PX
            return small[rows[:, None], cols[None, :]]

        shadow, roofs = grow(mask), grow(roof)
        rng = np.random.default_rng(5)
        image = np.zeros((self.PX, self.PX, 3))
        image[:, :] = (110.0, 130.0, 85.0)
        if classes is not None:
            # A second surface with its own albedo, so the per-class gains
            # have something to tell apart.
            image[grow(classes) == 1] = (150.0, 148.0, 145.0)
        if dark_roofs:
            # Darker than the shadowed grass below, on purpose: that is the
            # case a brightness threshold cannot get right.
            image[roofs] = (45.0, 40.0, 38.0)
        if not overcast:
            image = image * np.where(shadow[:, :, None], self.SHADE_RGB, 1.0)
        if inverted is not None:
            # Painted after the shadow, so this class comes out *brighter*
            # where it is shadowed than where it is lit: its measured gain is
            # below one.
            image[inverted & shadow] = (170.0, 168.0, 165.0)
            image[inverted & ~shadow] = (100.0, 98.0, 96.0)
            # And a minority of its shadowed pixels are genuinely dark, so
            # they are the ones a gain below one would actually darken.
            # Without them the photometric guard alone keeps the clamp from
            # ever being reached, and the clamp goes untested.
            speckle = np.zeros(inverted.shape, dtype=bool)
            speckle[::3] = True
            image[inverted & shadow & speckle] = (30.0, 29.0, 28.0)
        image += rng.normal(0, 4, image.shape)

        path = Path(folder) / "aerial.png"
        Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(path)
        return path, shadow, roofs, buildings, bbox

    def _luminance(self, path):
        from PIL import Image

        return np.asarray(Image.open(path), dtype=np.float64) @ self.WEIGHTS

    def test_shadowed_ground_is_brought_back_up_to_lit_ground(self):
        import tempfile

        from src.relight import remove_cast_shadows

        with tempfile.TemporaryDirectory() as tmp:
            path, shadow, roofs, buildings, bbox = self._scene(tmp)
            before = self._luminance(path)
            info = remove_cast_shadows(
                path, bbox, terrain=self._Flat(), buildings=buildings
            )
            after = self._luminance(path)

        ground = ~roofs
        lit, shaded = ground & ~shadow, ground & shadow
        target = float(before[lit].mean())
        was = float(before[shaded].mean())
        now = float(after[shaded].mean())
        self.assertLess(was, target * 0.7, "the fixture has no shadow in it")
        self.assertGreater(
            now, target * 0.85,
            f"shadowed ground only came back to {now:.0f} against {target:.0f}",
        )
        self.assertGreater(info["fit_r"], 0.05)

    def test_sunlit_ground_is_left_alone(self):
        """It rewrites the photo, and the photo is the thing you see."""
        import tempfile

        from src.relight import remove_cast_shadows

        with tempfile.TemporaryDirectory() as tmp:
            path, shadow, roofs, buildings, bbox = self._scene(tmp)
            before = self._luminance(path)
            remove_cast_shadows(
                path, bbox, terrain=self._Flat(), buildings=buildings
            )
            after = self._luminance(path)

        lit = (~roofs) & (~shadow)
        self.assertAlmostEqual(
            float(after[lit].mean()), float(before[lit].mean()), delta=1.0
        )

    def test_a_dark_roof_in_the_sun_is_not_mistaken_for_a_shadow(self):
        """The property that makes this safe. These roofs are *darker* than
        the shadowed grass, so anything thresholding on brightness alone
        brightens them; the geometry says no shadow was cast there, and the
        photo agrees they are not shadow-coloured."""
        import tempfile

        from src.relight import remove_cast_shadows

        with tempfile.TemporaryDirectory() as tmp:
            path, shadow, roofs, buildings, bbox = self._scene(tmp)
            before = self._luminance(path)
            roof_lit = roofs & (~shadow)
            ground_shaded = (~roofs) & shadow
            self.assertLess(
                float(before[roof_lit].mean()),
                float(before[ground_shaded].mean()),
                "the fixture's roofs are not darker than its shadows",
            )
            remove_cast_shadows(
                path, bbox, terrain=self._Flat(), buildings=buildings
            )
            after = self._luminance(path)

        lifted = float(after[roof_lit].mean()) / float(before[roof_lit].mean())
        self.assertLess(
            lifted, 1.15,
            f"a lit dark roof was brightened {lifted:.2f}x as if it were shade",
        )

    def test_the_blue_cast_of_skylight_comes_out_too(self):
        """A shadow is lit by sky alone, so it loses more red than blue. Three
        separate channel gains undo that without naming a colour temperature;
        one luminance gain would leave every shadow blue."""
        import tempfile

        from PIL import Image

        from src.relight import remove_cast_shadows

        with tempfile.TemporaryDirectory() as tmp:
            path, shadow, roofs, buildings, bbox = self._scene(tmp)
            before = np.asarray(Image.open(path), dtype=np.float64)
            remove_cast_shadows(
                path, bbox, terrain=self._Flat(), buildings=buildings
            )
            after = np.asarray(Image.open(path), dtype=np.float64)

        ground = ~roofs
        def blueness(image, selector):
            return float(
                (image[selector][:, 2] / np.maximum(image[selector][:, 0], 1)).mean()
            )

        lit = blueness(before, ground & ~shadow)
        was = blueness(before, ground & shadow)
        now = blueness(after, ground & shadow)
        self.assertGreater(was, lit * 1.2, "the fixture's shadows are not blue")
        self.assertLess(
            abs(now - lit), abs(was - lit) * 0.4,
            f"shadow blue/red went {was:.2f} -> {now:.2f}, against {lit:.2f} lit",
        )

    def test_each_surface_gets_its_own_gain(self):
        """How much darker a shadow is depends on what is under it. One gain
        for the whole photo is grass-in-shade measured against asphalt-in-sun.
        """
        import tempfile

        from src.relight import remove_cast_shadows

        # The right half is a brighter surface, as its own class.
        classes = np.zeros((400, 400), dtype=np.int32)
        classes[:, 200:] = 1
        with tempfile.TemporaryDirectory() as tmp:
            path, shadow, roofs, buildings, bbox = self._scene(tmp, classes=classes)
            before = self._luminance(path)
            # `class_grid` is handed over the way the surfaces stage holds it,
            # with row 0 at the south edge.
            remove_cast_shadows(
                path, bbox, terrain=self._Flat(), buildings=buildings,
                class_grid=np.flipud(classes),
            )
            after = self._luminance(path)

        half = self.PX // 2
        for name, columns in (("left", slice(0, half)), ("right", slice(half, None))):
            side = np.zeros((self.PX, self.PX), dtype=bool)
            side[:, columns] = True
            ground = side & ~roofs
            lit, shaded = ground & ~shadow, ground & shadow
            target = float(before[lit].mean())
            now = float(after[shaded].mean())
            self.assertGreater(
                now, target * 0.85,
                f"the {name} surface came back to {now:.0f} of {target:.0f}",
            )

    def test_an_overcast_photo_is_left_alone(self):
        """Nothing to remove. Guessing at a sun would stain the photo
        wherever the buildings happen to be."""
        import tempfile

        from src.relight import remove_cast_shadows

        with tempfile.TemporaryDirectory() as tmp:
            path, _, _, buildings, bbox = self._scene(tmp, overcast=True)
            before = self._luminance(path)
            info = remove_cast_shadows(
                path, bbox, terrain=self._Flat(), buildings=buildings
            )
            after = self._luminance(path)
        self.assertEqual(info, {})
        np.testing.assert_array_equal(after, before)

    def test_it_can_be_switched_off(self):
        import tempfile

        from src.relight import remove_cast_shadows

        with tempfile.TemporaryDirectory() as tmp:
            path, _, _, buildings, bbox = self._scene(tmp)
            before = self._luminance(path)
            info = remove_cast_shadows(
                path, bbox, terrain=self._Flat(), buildings=buildings, strength=0.0
            )
            after = self._luminance(path)
        self.assertEqual(info, {})
        np.testing.assert_array_equal(after, before)

    def test_with_nothing_standing_up_there_is_nothing_to_do(self):
        """And it does not go looking. Fitting a sun means a few hundred
        trial shadow casts; over open country where nothing stands up they
        all come back empty, which is half a minute spent proving it.

        The fit is replaced with a trap rather than merely checking the
        answer, because returning `{}` the slow way looks identical from
        outside.
        """
        import tempfile

        import src.relight as relight_module

        with tempfile.TemporaryDirectory() as tmp:
            path, _, _, _, bbox = self._scene(tmp)
            before = self._luminance(path)
            # Buildings present but flat: no geometry can cast anything.
            flat = self._buildings([(10.0, 10.0, 90.0, 90.0)], height=0.2)
            real_fit = relight_module.fit_sun
            relight_module.fit_sun = lambda *a, **k: self.fail(
                "fitted a sun over ground with nothing standing up on it"
            )
            try:
                info = relight_module.remove_cast_shadows(
                    path, bbox, terrain=self._Flat(), buildings=flat
                )
            finally:
                relight_module.fit_sun = real_fit
            after = self._luminance(path)
        self.assertEqual(info, {})
        np.testing.assert_array_equal(after, before)

    def test_no_geometry_means_no_guessing(self):
        import tempfile

        from src.geo import BBox
        from src.relight import remove_cast_shadows

        with tempfile.TemporaryDirectory() as tmp:
            path, _, _, _, _ = self._scene(tmp)
            before = self._luminance(path)
            info = remove_cast_shadows(
                path, BBox(0.0, 0.0, self.SPAN, self.SPAN), terrain=self._Flat()
            )
            after = self._luminance(path)
        self.assertEqual(info, {})
        np.testing.assert_array_equal(after, before)

    def test_the_gain_is_capped(self):
        """Deep shade holds no detail to recover, so past the cap the gain is
        amplifying sensor noise and JPEG blocks."""
        import tempfile

        from PIL import Image

        from src.relight import remove_cast_shadows

        with tempfile.TemporaryDirectory() as tmp:
            path, shadow, roofs, buildings, bbox = self._scene(tmp)
            before = np.asarray(Image.open(path), dtype=np.float64)
            info = remove_cast_shadows(
                path, bbox, terrain=self._Flat(), buildings=buildings,
                max_gain=1.4,
            )
            after = np.asarray(Image.open(path), dtype=np.float64)

        self.assertLessEqual(info["mean_gain"], 1.4 + 1e-6)
        ratio = float(
            after[shadow & ~roofs].mean() / before[shadow & ~roofs].mean()
        )
        self.assertLessEqual(
            ratio, 1.45, f"shadow was lifted {ratio:.2f}x against a 1.4 cap"
        )

    def test_it_reports_what_it_did(self):
        import tempfile

        from src.relight import remove_cast_shadows

        with tempfile.TemporaryDirectory() as tmp:
            path, _, _, buildings, bbox = self._scene(tmp)
            info = remove_cast_shadows(
                path, bbox, terrain=self._Flat(), buildings=buildings
            )
        gap = min(
            abs(info["sun_azimuth_deg"] - self.AZIMUTH),
            360.0 - abs(info["sun_azimuth_deg"] - self.AZIMUTH),
        )
        self.assertLess(gap, 8.0, f"reported azimuth {info['sun_azimuth_deg']}")
        self.assertLess(abs(info["sun_elevation_deg"] - self.ELEVATION), 8.0)
        self.assertGreater(info["shadow_fraction"], 0.05)
        self.assertGreater(
            info["shadow_luminance_after"], info["shadow_luminance_before"]
        )

    def test_half_strength_does_half_the_work(self):
        """0 and 1 are the easy cases; the knob has to mean something in
        between, and a pass that ignored it would still satisfy both ends."""
        import tempfile

        from src.relight import remove_cast_shadows

        lifts = {}
        for strength in (0.5, 1.0):
            with tempfile.TemporaryDirectory() as tmp:
                path, shadow, roofs, buildings, bbox = self._scene(tmp)
                before = self._luminance(path)
                remove_cast_shadows(
                    path, bbox, terrain=self._Flat(), buildings=buildings,
                    strength=strength,
                )
                after = self._luminance(path)
            shaded = shadow & ~roofs
            lifts[strength] = float(
                after[shaded].mean() - before[shaded].mean()
            )
        self.assertGreater(lifts[0.5], 5.0, "half strength did nothing")
        self.assertAlmostEqual(
            lifts[0.5] / lifts[1.0], 0.5, delta=0.12,
            msg=f"half strength lifted {lifts[0.5]:.1f} against "
                f"{lifts[1.0]:.1f} at full",
        )

    def test_the_mask_edge_is_feathered(self):
        """A hard mask boundary prints a seam into the photo that was not
        there before. Across a shadow edge the correction has to ramp."""
        import tempfile

        from src.relight import remove_cast_shadows

        with tempfile.TemporaryDirectory() as tmp:
            path, shadow, roofs, buildings, bbox = self._scene(tmp)
            before = self._luminance(path)
            remove_cast_shadows(
                path, bbox, terrain=self._Flat(), buildings=buildings
            )
            after = self._luminance(path)

        lift = after - before
        # Along the boundary of the mask, how many pixels got a partial lift?
        edge = shadow ^ np.roll(shadow, 1, axis=0)
        touched = lift > 1.0
        full = float(np.percentile(lift[shadow & ~roofs], 75))
        partial = ((lift > 1.0) & (lift < full * 0.6))[edge & ~roofs]
        self.assertGreater(
            float(partial.mean()), 0.12,
            "the correction steps straight from nothing to full at the edge",
        )

    def test_a_shadow_is_never_made_darker(self):
        """The gain is clamped at the bottom as well as the top.

        A class whose statistics come out backwards -- too few samples, an odd
        surface, something repainted between the flight and the survey -- has
        a measured ratio below one. Applying it would *darken* ground the
        geometry says is already in shadow, which is the opposite of the job.
        """
        import tempfile

        from PIL import Image

        from src.relight import remove_cast_shadows

        # A class painted bright where it is shadowed and dark where it is lit.
        inverted = np.zeros((self.PX, self.PX), dtype=bool)
        inverted[self.PX // 3 : 2 * self.PX // 3] = True
        classes = np.zeros((400, 400), dtype=np.int32)
        classes[400 // 3 : 2 * 400 // 3] = 1

        with tempfile.TemporaryDirectory() as tmp:
            path, shadow, roofs, buildings, bbox = self._scene(
                tmp, inverted=inverted
            )
            before = np.asarray(Image.open(path), dtype=np.float64)
            weights = self.WEIGHTS
            backwards = inverted & shadow
            forwards = inverted & ~shadow
            self.assertGreater(
                float(np.median(before[backwards] @ weights)),
                float(np.median(before[forwards] @ weights)),
                "the fixture's odd class is not actually backwards",
            )
            # The dark minority inside it: these are what a gain below one
            # would darken, and what the clamp has to protect.
            darkest = before[backwards] @ weights
            self.assertGreater(
                float((darkest < 60.0).mean()), 0.2,
                "the fixture has no dark pixels inside the backwards class",
            )
            remove_cast_shadows(
                path, bbox, terrain=self._Flat(), buildings=buildings,
                class_grid=np.flipud(classes),
            )
            after = np.asarray(Image.open(path), dtype=np.float64)

        darkened = float((after < before - 3.0).mean())
        self.assertLess(
            darkened, 0.01,
            f"{darkened:.1%} of the photo was made darker by a de-shadow pass",
        )

    def test_terrain_alone_is_not_enough_to_start_relighting(self):
        """Sloped ground self-shades, so the fit would find something. It is
        still not a reason to rewrite the photo when the thing that casts most
        of the shadow -- the buildings, the trees -- was not fetched."""
        import tempfile

        from src.relight import remove_cast_shadows

        class Ridge:
            def sample(self, x, y):
                x = np.asarray(x, dtype=float)
                return 20.0 - np.abs(x - 100.0) * 0.3

        with tempfile.TemporaryDirectory() as tmp:
            path, _, _, _, bbox = self._scene(tmp)
            before = self._luminance(path)
            info = remove_cast_shadows(path, bbox, terrain=Ridge())
            after = self._luminance(path)
        self.assertEqual(info, {})
        np.testing.assert_array_equal(after, before)

    def test_the_pipeline_relights_in_the_right_order(self):
        """Three passes rewrite the aerial and each reads what the one before
        wrote. The sun comes out first, while the photo holds only what the
        camera saw; the grain goes onto evenly lit ground rather than being
        amplified where a shadow was; the canopy occlusion goes on last,
        because it is the one shading term that belongs in a ground texture.
        """
        import inspect

        import pipeline

        source = inspect.getsource(pipeline.run)
        order = [
            source.index("remove_cast_shadows("),
            source.index("blend_surface_detail("),
            source.index("bake_canopy_shade("),
        ]
        self.assertEqual(order, sorted(order), "the aerial passes are out of order")

    def test_the_metadata_says_the_photo_no_longer_carries_a_sun(self):
        """Anyone lighting this model needs to know the texture is not
        carrying its own sun any more -- and, when it still is, at what angle,
        so they can match it."""
        import inspect

        import pipeline

        source = inspect.getsource(pipeline.run)
        self.assertIn('"aerial_relighting": shadow_info', source)
        # Not reported as an empty block when nothing was done: that reads as
        # a feature that failed rather than one that stood down.
        self.assertIn("if shadow_info else {}", source)

    def test_the_knob_exists_and_reaches_the_pipeline(self):
        import inspect

        import pipeline
        from src.config import DEFAULTS

        self.assertEqual(DEFAULTS["aerial"]["deshadow"], 1.0)
        self.assertIn(
            'config.aerial.get("deshadow"', inspect.getsource(pipeline.run)
        )

    def test_the_roof_atlas_gets_the_grounds_correction(self):
        """The atlas holds the same flight finer, cut up per building, with
        no ground of its own to measure a shadow against. It gets the sun,
        the shadow and the gains fitted on the ground, read at its own
        pixels' positions, so a roof comes out in the tone of the ground."""
        from PIL import Image

        from src.relight import remove_cast_shadows

        # A window of the photo at twice its resolution, as the atlas holds
        # a rectangle: rows north first, with the RD centre of every pixel.
        r0, r1, c0, c1 = 120, 360, 96, 384
        metres = self.SPAN / self.PX

        class Atlas:
            paths = ["roofs_00.png"]

            def map_rects(inner, fn):
                inner.result = fn(inner.block, inner.xs, inner.ys)

        with tempfile.TemporaryDirectory() as tmp:
            path, shadow, roofs, buildings, bbox = self._scene(tmp)
            before = np.asarray(Image.open(path), dtype=np.float64)
            atlas = Atlas()
            atlas.block = before[r0:r1, c0:c1].repeat(2, 0).repeat(2, 1).astype(np.uint8)
            atlas.xs = c0 * metres + (np.arange(2 * (c1 - c0)) + 0.5) * metres / 2
            atlas.ys = self.SPAN - r0 * metres - (np.arange(2 * (r1 - r0)) + 0.5) * metres / 2
            info = remove_cast_shadows(
                path, bbox, terrain=self._Flat(), buildings=buildings, roofs=atlas
            )
            after = np.asarray(Image.open(path), dtype=np.float64)

        ground = after[r0:r1, c0:c1] @ self.WEIGHTS
        roof = atlas.result.astype(np.float64).reshape(
            r1 - r0, 2, c1 - c0, 2, 3
        ).mean(axis=(1, 3)) @ self.WEIGHTS
        window = shadow[r0:r1, c0:c1]
        # The two feathers are drawn at different scales, so compare where
        # neither reaches: seven pixels, about three metres, from any edge.
        stable = np.ones_like(window)
        for dr in range(-7, 8):
            for dc in range(-7, 8):
                stable &= np.roll(np.roll(window, dr, 0), dc, 1) == window
        stable[:7], stable[-7:], stable[:, :7], stable[:, -7:] = False, False, False, False
        self.assertGreater(int(stable.sum()), 1000)
        difference = np.abs(ground - roof)[stable]
        self.assertLess(float(np.median(difference)), 2.0)
        self.assertLess(float(np.percentile(difference, 95)), 6.0)

        lifted = window & stable
        was = float((before[r0:r1, c0:c1] @ self.WEIGHTS)[lifted].mean())
        self.assertGreater(float(roof[lifted].mean()), was * 1.3,
                           "the atlas's shadows were not lifted")
        self.assertIn("roofs", info)
        self.assertGreater(info["roofs"]["shadow_fraction"], 0.05)

    def test_the_roof_atlas_is_left_alone_when_the_ground_is(self):
        """Switched off, or no sun found: the roofs stay as flown, like the
        ground, or the two would disagree."""
        from src.relight import remove_cast_shadows

        class Atlas:
            paths = ["roofs_00.png"]
            touched = False

            def map_rects(inner, fn):
                inner.touched = True

        for overcast, strength in ((False, 0.0), (True, 1.0)):
            atlas = Atlas()
            with tempfile.TemporaryDirectory() as tmp:
                path, _, _, buildings, bbox = self._scene(tmp, overcast=overcast)
                remove_cast_shadows(
                    path, bbox, terrain=self._Flat(), buildings=buildings,
                    strength=strength, roofs=atlas,
                )
            self.assertFalse(atlas.touched, (overcast, strength))

    def test_the_pipeline_relights_the_roofs_with_the_ground(self):
        import inspect

        import pipeline

        source = inspect.getsource(pipeline.run)
        call = source[source.index("remove_cast_shadows("):]
        self.assertIn("roofs=roof_atlas", call[: call.index("\n        )")])


def _box_roof(x0, y0, x1, y1, z=10.0):
    """Two triangles over a rectangle: a flat roof."""
    return np.array([
        [[x0, y0, z], [x1, y0, z], [x1, y1, z]],
        [[x0, y0, z], [x1, y1, z], [x0, y1, z]],
    ], dtype=float)


class TestRoofAtlas(unittest.TestCase):
    """Roofs from the 8 cm ortho, only where the roofs are, in a few atlases.

    Everything here is offline: the photo is a stand-in that writes into each
    pixel which grid pixel it is, so a roof that comes out on the wrong pixel
    shows up as a wrong number rather than as a slightly wrong colour.
    """

    ORIGIN = (1000.0, 2200.0)
    BBOX = (1000.0, 2000.0, 1200.0, 2200.0)

    def _roofs(self):
        """A terrace, a few detached houses, a rotated one, one hanging over
        the area's west edge, and a building with no roof at all."""
        roofs = []
        # A terrace of six houses sharing party walls.
        for i in range(6):
            roofs.append(_box_roof(1020.013 + 5.5 * i, 2150.07, 1025.513 + 5.5 * i, 2160.07))
        # Detached houses, spread out.
        for i, (x, y) in enumerate([(1100.31, 2100.17), (1150.53, 2030.29), (1060.77, 2040.41)]):
            roofs.append(_box_roof(x, y, x + 9.3 + i, y + 7.1))
        # Rotated 30 degrees.
        angle = math.radians(30.0)
        corners = np.array([[0, 0], [14, 0], [14, 6], [0, 6]], dtype=float)
        turned = corners @ np.array([[math.cos(angle), math.sin(angle)],
                                     [-math.sin(angle), math.cos(angle)]])
        turned += (1120.21, 2160.33)
        roofs.append(np.array([
            [[*turned[0], 12.0], [*turned[1], 12.0], [*turned[2], 12.0]],
            [[*turned[0], 12.0], [*turned[2], 12.0], [*turned[3], 12.0]],
        ]))
        # Over the west edge: columns left of the grid's origin.
        roofs.append(_box_roof(995.17, 2080.23, 1004.61, 2090.37))
        roofs.append(np.zeros((0, 3, 3)))
        return roofs

    @staticmethod
    def _coded_fetch(origin, calls):
        """A stand-in ortho: each pixel says which grid column and row it is."""

        def fetch(window, width, height):
            metres = window.width / width
            self_cols = int(round((window.xmin - origin[0]) / metres)) + np.arange(width)
            self_rows = int(round((origin[1] - window.ymax) / metres)) + np.arange(height)
            out = np.zeros((height, width, 3), dtype=np.uint8)
            out[..., 0] = (self_cols % 251)[None, :]
            out[..., 1] = (self_rows % 251)[:, None]
            out[..., 2] = 200
            calls.append((width, height))
            return out

        return fetch

    def _atlas(self, folder, *, roof_cm=10, budget_mpx=48, page_px=8192,
               padding=4, request_px=300):
        from src.geo import BBox
        from src.roofs import build_roof_atlas

        calls: list = []
        atlas = build_roof_atlas(
            BBox(*self.BBOX),
            Path(folder),
            roofs=self._roofs(),
            buildings_cfg={"roof_cm": roof_cm, "roof_max_mpx": budget_mpx,
                           "roof_atlas_px": page_px, "roof_padding_px": padding},
            aerial_cfg={"max_request_px": request_px},
            ground_m_per_px=0.25,
            layer_name="test",
            fetch=self._coded_fetch(self.ORIGIN, calls),
        )
        return atlas, calls

    def test_rectangles_are_padded_and_on_one_grid(self):
        from src.roofs import grid_rects

        rects = grid_rects(
            np.array([[1.0625, 50.0, 3.0, 52.0], [np.nan] * 4]),
            (0.0, 100.0), 0.125, 4,
        )
        # Column 8.5 rounds out to 8, then four of padding; row 0 is north.
        np.testing.assert_array_equal(rects[0], [4, 380, 28, 404])
        np.testing.assert_array_equal(rects[1], [0, 0, 0, 0])

    def test_overlapping_rectangles_merge_only_when_it_saves_space(self):
        from src.roofs import merge_rects

        # Two houses side by side, their padding overlapping: one strip.
        merged, members = merge_rects(np.array([[0, 0, 60, 40], [52, 0, 112, 40]]), 8192)
        np.testing.assert_array_equal(merged, [[0, 0, 112, 40]])
        self.assertEqual(members, [[0, 1]])
        # Corners just touching diagonally: the joint box would hold far
        # more than the two, so they stay apart.
        merged, members = merge_rects(np.array([[0, 0, 50, 50], [45, 45, 95, 95]]), 8192)
        self.assertEqual(len(merged), 2)
        # And never past a page, however much it would save.
        merged, _ = merge_rects(np.array([[0, 0, 60, 40], [52, 0, 112, 40]]), 100)
        self.assertEqual(len(merged), 2)

    def test_packing_never_overlaps_and_stays_on_its_page(self):
        from src.roofs import PAGE_ALIGN, pack_rects

        rng = np.random.default_rng(3)
        for page_px, count in ((512, 300), (2048, 40)):
            sizes = np.column_stack([rng.integers(8, 120, count), rng.integers(8, 90, count)])
            placement, pages = pack_rects(sizes, page_px)
            self.assertTrue((placement[:, 0] >= 0).all(), "a rectangle was not placed")
            for width, height in pages:
                self.assertLessEqual(max(width, height), page_px)
                self.assertEqual((width % PAGE_ALIGN, height % PAGE_ALIGN), (0, 0))
            painted = [np.zeros((h, w), dtype=np.int32) for w, h in pages]
            for (page, x, y), (w, h) in zip(placement, sizes):
                self.assertLessEqual(x + w, pages[page][0])
                self.assertLessEqual(y + h, pages[page][1])
                painted[page][y : y + h, x : x + w] += 1
            self.assertEqual(max(int(p.max()) for p in painted), 1, "two rectangles overlap")
        # 300 rectangles of up to 120 x 90 cannot share one 512 px page.
        self.assertGreater(len(pack_rects(
            np.column_stack([rng.integers(8, 120, 300), rng.integers(8, 90, 300)]), 512
        )[1]), 1)

    def test_one_page_is_sized_to_what_it_holds(self):
        from src.roofs import pack_rects

        sizes = np.full((20, 2), 100)
        placement, pages = pack_rects(sizes, 8192)
        self.assertEqual(len(pages), 1)
        width, height = pages[0]
        self.assertLess(width * height, 1.5 * 20 * 100 * 100)

    def test_the_budget_coarsens_the_roofs_and_says_so(self):
        from src.roofs import plan_roof_atlas, roof_extents

        extents = roof_extents(self._roofs())
        full = plan_roof_atlas(extents, self.ORIGIN, metres_per_px=0.10,
                               ground_m_per_px=0.25, budget_px=10**9)
        self.assertFalse(full.capped)
        self.assertAlmostEqual(full.metres_per_px, 0.10)
        budget = full.total_px // 3
        capped = plan_roof_atlas(extents, self.ORIGIN, metres_per_px=0.10,
                                 ground_m_per_px=0.25, budget_px=budget)
        self.assertTrue(capped.capped)
        self.assertLessEqual(capped.total_px, budget)
        self.assertGreater(capped.metres_per_px, 0.10)
        # Whole millimetres, so request bounds stay exact.
        self.assertAlmostEqual(capped.metres_per_px * 1000, round(capped.metres_per_px * 1000))
        # A budget only the ground's resolution would fit: no atlas at all.
        self.assertIsNone(plan_roof_atlas(extents, self.ORIGIN, metres_per_px=0.10,
                                          ground_m_per_px=0.25, budget_px=2000))
        # Finer than the 8 cm source is the source.
        fine = plan_roof_atlas(extents, self.ORIGIN, metres_per_px=0.03,
                               ground_m_per_px=0.25, budget_px=10**9)
        self.assertAlmostEqual(fine.metres_per_px, 0.08)

    def test_every_roof_corner_lands_on_the_pixel_it_was_photographed_in(self):
        """The whole chain at once: rectangles, requests split across tiles,
        the copy into the pages, and the UVs. A wrong offset anywhere moves
        a roof by whole pixels, and the stand-in photo says by how many."""
        with tempfile.TemporaryDirectory() as tmp:
            atlas, calls = self._atlas(tmp)
            from PIL import Image

            pages = [np.asarray(Image.open(p)) for p in atlas.paths]
        plan = atlas.plan
        self.assertTrue(atlas.ok)
        self.assertGreater(len(calls), 3, "the 300 px requests should split this area")
        self.assertTrue(all(max(w, h) <= 300 for w, h in calls))

        roofs = [r for r in self._roofs() if len(r)]
        corners = np.concatenate(roofs).reshape(-1, 3)[:, :2]
        uv = atlas.roof_uv.reshape(-1, 2).astype(np.float64)
        page = np.repeat(atlas.roof_page, 3)
        self.assertTrue((page >= 0).all())
        r = plan.metres_per_px
        for (x, y), (u, v), p in zip(corners, uv, page):
            width, height = plan.pages[p]
            pixel = pages[p][int((1.0 - v) * height), int(u * width)]
            want_col = math.floor((x - self.ORIGIN[0]) / r) % 251
            want_row = math.floor((self.ORIGIN[1] - y) / r) % 251
            self.assertEqual((int(pixel[0]), int(pixel[1])), (want_col, want_row),
                             f"corner {x:.2f}, {y:.2f}")

    def test_a_terrace_shares_one_rectangle_and_a_building_without_a_roof_has_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            atlas, _ = self._atlas(tmp)
        plan = atlas.plan
        terrace = {int(plan.building_rect[i]) for i in range(6)}
        self.assertEqual(len(terrace), 1)
        self.assertEqual(int(plan.building_rect[-1]), -1)
        self.assertEqual(len(atlas.roof_page), 2 * (len(self._roofs()) - 1))

    def test_the_checks_pass_and_catch_a_stray_uv(self):
        from src.validate import CheckReport, check_roof_atlas

        with tempfile.TemporaryDirectory() as tmp:
            atlas, _ = self._atlas(tmp)
            report = CheckReport()
            check_roof_atlas(report, atlas, out_dir=None, work_dir=Path(tmp), page_cap=8192)
            self.assertEqual([c.name for c in report.checks if not c.passed], [])
            names = {c.name for c in report.checks}
            self.assertLessEqual(
                {"roof_atlas_written", "roof_atlas_within_size_cap",
                 "roof_uvs_inside_their_rectangles", "roof_resolution_as_asked"},
                names,
            )

            # One corner moved into the middle of another building's
            # rectangle: still on the page, on the wrong roof.
            plan = atlas.plan
            other = next(k for k in range(len(plan.rects)) if k != atlas.roof_rect[0])
            page, x, y = plan.placement[other]
            w, h = plan.size(other)
            width, height = plan.pages[page]
            atlas.roof_uv[0, 0] = ((x + w / 2) / width, 1 - (y + h / 2) / height)
            report = CheckReport()
            check_roof_atlas(report, atlas, out_dir=None, work_dir=Path(tmp), page_cap=8192)
            failed = {c.name for c in report.checks if not c.passed}
            self.assertIn("roof_uvs_inside_their_rectangles", failed)

            # A page over the cap.
            report = CheckReport()
            check_roof_atlas(report, atlas, out_dir=None, work_dir=Path(tmp), page_cap=256)
            self.assertIn("roof_atlas_within_size_cap",
                          {c.name for c in report.checks if not c.passed})

    def test_the_cap_shows_as_a_warning(self):
        from src.roofs import plan_roof_atlas, roof_extents
        from src.validate import CheckReport, check_roof_atlas

        extents = roof_extents(self._roofs())
        full = plan_roof_atlas(extents, self.ORIGIN, metres_per_px=0.10,
                               ground_m_per_px=0.25, budget_px=10**9)
        with tempfile.TemporaryDirectory() as tmp:
            atlas, _ = self._atlas(tmp, budget_mpx=full.total_px / 3 / 1e6)
            self.assertTrue(atlas.plan.capped)
            report = CheckReport()
            check_roof_atlas(report, atlas, out_dir=None, work_dir=Path(tmp), page_cap=8192)
        capped = next(c for c in report.checks if c.name == "roof_resolution_as_asked")
        self.assertFalse(capped.passed)
        self.assertEqual(capped.severity, "warning")
        self.assertTrue(report.ok)

    def test_a_service_that_does_not_answer_leaves_the_roofs_on_the_aerial(self):
        from src.geo import BBox
        from src.http_util import ServiceError
        from src.roofs import build_roof_atlas
        from src.validate import CheckReport, check_roof_atlas

        def refuse(window, width, height):
            raise ServiceError("down")

        with tempfile.TemporaryDirectory() as tmp:
            atlas = build_roof_atlas(
                BBox(*self.BBOX), Path(tmp), roofs=self._roofs(),
                buildings_cfg={"roof_cm": 10}, aerial_cfg={},
                ground_m_per_px=0.25, layer_name="test", fetch=refuse,
            )
            self.assertFalse(atlas.ok)
            self.assertIn("down", atlas.note)
            self.assertEqual(list(Path(tmp).glob("roofs_*.png")), [])
        report = CheckReport()
        check_roof_atlas(report, atlas, out_dir=None, work_dir=Path("."), page_cap=8192)
        self.assertTrue(report.ok, "a missing atlas is a warning, not a failure")
        self.assertEqual(report.warnings[0].name, "roof_atlas_written")

    def test_off_is_the_old_behaviour(self):
        from src.geo import BBox
        from src.roofs import build_roof_atlas, roof_settings

        self.assertEqual(roof_settings({"roof_cm": 0})["metres_per_px"], 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            atlas = build_roof_atlas(
                BBox(*self.BBOX), Path(tmp), roofs=self._roofs(),
                buildings_cfg={"roof_cm": 0}, aerial_cfg={},
                ground_m_per_px=0.25, layer_name="test",
                fetch=lambda *a: self.fail("fetched with the roofs switched off"),
            )
        self.assertFalse(atlas.ok)

    def test_the_relighting_pass_rewrites_each_rectangle_in_place(self):
        """`map_rects` hands each rectangle over with the RD centres of its
        pixels, and writes back what it gets."""
        from PIL import Image

        seen = []

        def darken(block, xs, ys):
            seen.append((block.shape, len(xs), len(ys), xs[0], ys[0]))
            return (block // 2).astype(np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            atlas, _ = self._atlas(tmp)
            before = np.asarray(Image.open(atlas.paths[0])).copy()
            atlas.map_rects(darken)
            after = np.asarray(Image.open(atlas.paths[0]))
        plan = atlas.plan
        self.assertEqual(len(seen), len(plan.rects))
        for (shape, nx, ny, x0, y0) in seen:
            self.assertEqual(shape[:2], (ny, nx))
        k = 0
        _, x, y = plan.placement[k]
        w, h = plan.size(k)
        np.testing.assert_array_equal(after[y : y + h, x : x + w], before[y : y + h, x : x + w] // 2)
        xs, ys = plan.pixel_centres(k)
        self.assertAlmostEqual(xs[1] - xs[0], plan.metres_per_px)
        self.assertLess(ys[1], ys[0], "rows run north to south")

    def test_blender_puts_the_roofs_on_their_pages(self):
        """process.py, exec'd against stubs: every roof triangle that has a
        rectangle gets its page's material and the UVs from roofs.npz, and a
        mismatched file puts them all back on the aerial."""
        from src.buildings import Building, BuildingSet, save_buildings

        calls = []

        def record(name, vertices, loops, starts, totals, uvs, mats, materials, **kw):
            calls.append({"uvs": np.asarray(uvs), "mats": np.asarray(mats),
                          "materials": list(materials)})

        namespace = _stubbed_process(record)
        roofs = self._roofs()
        buildings = BuildingSet(buildings=[
            Building(
                identifier=f"NL.IMBAG.Pand.{i}",
                wall_tris=np.array([[[r[0, 0, 0] if len(r) else 1010.0, 2100.0, 0.0],
                                     [1011.0, 2100.0, 0.0], [1011.0, 2100.0, 8.0]]]),
                roof_tris=r, ground_z_nap=0.0, roof_max_nap=10.0, floors=3,
                wall_top_nap=8.0,
            )
            for i, r in enumerate(roofs)
        ])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save_buildings(buildings, folder / "buildings.npz")
            atlas, _ = self._atlas(tmp)
            scene = {
                "buildings": {"file": "buildings.npz"},
                "roofs": {"file": "roofs.npz", "textures": atlas.files,
                          "materials": ["M_roof"]},
                "origin_rd": [1100.0, 2100.0],
                "ground_z_offset_nap": 0.0,
                "aerial": {"bbox_local": [-100.0, -100.0, 100.0, 100.0]},
                "facade": {"floor_height_m": 3.0, "ground_floor_height_m": 3.6},
            }
            report = {}
            namespace["build_buildings"](
                scene, folder, ["F"], "A", None, roof_materials=["R"], report=report
            )
            on_roof = []
            for call in calls:
                for p, slot in enumerate(call["mats"]):
                    if call["materials"][slot] == "R":
                        on_roof.append(call["uvs"][3 * p : 3 * p + 3].ravel())
            self.assertEqual(report["atlas_triangles"], len(atlas.roof_page))
            self.assertEqual(report["aerial_triangles"], 0)
            self.assertEqual(len(on_roof), len(atlas.roof_page))
            got = np.array(sorted(map(tuple, np.round(on_roof, 5))))
            want = np.array(sorted(map(tuple, np.round(atlas.roof_uv.reshape(-1, 6), 5))))
            np.testing.assert_allclose(got, want, atol=1e-5)

            # A roofs.npz that does not match the buildings: all on the aerial.
            np.savez(folder / "roofs.npz", roof_uv=np.zeros((3, 2), np.float32),
                     roof_page=np.zeros(1, np.int16))
            calls.clear()
            report = {}
            namespace["build_buildings"](
                scene, folder, ["F"], "A", None, roof_materials=["R"], report=report
            )
            self.assertEqual(report["atlas_triangles"], 0)
            self.assertFalse(any("R" in call["materials"] for call in calls))

    def test_the_detail_levels_decide_the_roofs(self):
        from src.config import DETAIL_PRESETS

        for level, preset in DETAIL_PRESETS.items():
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "c.json"
                path.write_text(json.dumps({
                    "name": "lvl", "detail": level,
                    "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
                }))
                loaded = load_config(path)
            self.assertEqual(loaded.buildings["roof_cm"], preset["roof_cm"], level)
            self.assertEqual(loaded.buildings["roof_max_mpx"], preset["roof_mpx"], level)
            # Never coarser than the ground, or there would be no point.
            if preset["roof_cm"]:
                self.assertLess(preset["roof_cm"], preset["aerial_cm"], level)
        self.assertEqual(DETAIL_PRESETS["draft"]["roof_cm"], 0)

    def test_roof_settings_are_cleaned_up_on_load(self):
        def load(**buildings):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "c.json"
                path.write_text(json.dumps({
                    "name": "r", "detail": "standard", "buildings": buildings,
                    "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
                }))
                return load_config(path).buildings

        with self.assertLogs("src.config", level="WARNING") as captured:
            self.assertEqual(load(roof_cm=4)["roof_cm"], 8.0)
        self.assertIn("finer than the 8 cm source", " ".join(captured.output))
        # No finer than the 25 cm ground is the same as off.
        self.assertEqual(load(roof_cm=30)["roof_cm"], 0.0)
        self.assertEqual(load(roof_cm=0)["roof_cm"], 0.0)
        self.assertEqual(load(roof_cm=None)["roof_cm"], 0.0)
        with self.assertRaises(ValueError):
            load(roof_cm=-1)
        with self.assertRaises(ValueError):
            load(roof_atlas_px=20000)
        with self.assertRaises(ValueError):
            load(roof_max_mpx=0)


class TestCanopyShade(unittest.TestCase):
    """The aerial is flown leaf-off and the trees are leafy.

    That is not an accident on either side: Dutch orthos are flown in winter so
    the ground is visible, which is what makes the photo usable as a ground
    texture and what the tree detector reads the canopy model against. The
    model then stands a leafy tree over pavement photographed in full sun, and
    the eye reads a tree that is not touching the ground.
    """

    PX = 240

    def _aerial(self, folder: Path, value=150):
        from PIL import Image

        path = folder / "aerial.png"
        Image.fromarray(
            np.full((self.PX, self.PX, 3), value, np.uint8), mode="RGB"
        ).save(path)
        return path

    @staticmethod
    def _trees(*spec):
        from src.trees import Tree, TreeSet

        return TreeSet(trees=[
            Tree(x=float(x), y=float(y), ground_z_nap=2.0, height_m=14.0,
                 crown_radius_m=float(r), trunk_height_m=5.0, measured=True)
            for x, y, r in spec
        ])

    def _bake(self, folder, trees, strength=0.35, bbox=None):
        from PIL import Image

        from src.geo import BBox
        from src.trees import bake_canopy_shade

        path = self._aerial(folder)
        before = np.asarray(Image.open(path), dtype=np.float64)
        changed = bake_canopy_shade(
            path, trees, bbox or BBox(0.0, 0.0, 100.0, 100.0), strength=strength
        )
        after = np.asarray(Image.open(path), dtype=np.float64)
        return changed, before, after

    def _at(self, image, x, y, bbox_size=100.0):
        """The pixel at an RD position, north-up."""
        col = int(x / bbox_size * self.PX)
        row = int((bbox_size - y) / bbox_size * self.PX)
        return float(image[row, col].mean())

    def test_the_ground_under_a_tree_gets_darker(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            changed, before, after = self._bake(
                Path(tmp), self._trees((50.0, 50.0, 6.0))
            )
        self.assertTrue(changed)
        self.assertLess(
            self._at(after, 50.0, 50.0), self._at(before, 50.0, 50.0) * 0.8,
            "the ground under the canopy is as bright as open pavement",
        )

    def test_it_lands_where_the_tree_is(self):
        """North is up in an image and up in RD, so the row axis runs the
        other way. Getting that wrong mirrors every shadow in the model about
        the middle of the area, which on a symmetric fixture looks fine."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            _, before, after = self._bake(
                Path(tmp), self._trees((25.0, 75.0, 6.0))
            )
        self.assertLess(self._at(after, 25.0, 75.0), self._at(before, 25.0, 75.0) * 0.8)
        # The point this would land on if north were flipped, or x and y swapped.
        for x, y in ((25.0, 25.0), (75.0, 75.0), (75.0, 25.0)):
            self.assertAlmostEqual(
                self._at(after, x, y), self._at(before, x, y), delta=0.5,
                msg=f"shade appeared at ({x}, {y}) as well as at (25, 75)",
            )

    def test_ground_away_from_any_tree_is_untouched(self):
        """It darkens the photo, and a photo is the thing you see. A pass that
        dims the whole image is worse than no pass."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            _, before, after = self._bake(
                Path(tmp), self._trees((50.0, 50.0, 4.0))
            )
        untouched = np.isclose(after, before).all(axis=2)
        self.assertGreater(
            untouched.mean(), 0.8,
            f"only {untouched.mean():.0%} of the photo was left alone",
        )
        for x, y in ((5.0, 5.0), (95.0, 95.0), (5.0, 95.0)):
            self.assertAlmostEqual(
                self._at(after, x, y), self._at(before, x, y), delta=0.5
            )

    def test_two_crowns_overlapping_are_one_canopy(self):
        """Summing coverage drives a copse to black: three trees over one spot
        would take 1 - 3 * strength, which at 0.35 is negative. One canopy has
        one sky above it, so the strongest cover wins."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            _, before, alone = self._bake(
                Path(tmp), self._trees((50.0, 50.0, 8.0))
            )
            _, _, clumped = self._bake(
                Path(tmp),
                self._trees((50.0, 50.0, 8.0), (51.0, 50.0, 8.0),
                            (50.0, 51.0, 8.0), (49.0, 49.0, 8.0)),
            )
        self.assertAlmostEqual(
            self._at(clumped, 50.0, 50.0), self._at(alone, 50.0, 50.0), delta=0.5,
            msg="four overlapping crowns shaded harder than one",
        )
        self.assertGreater(
            clumped.min(), 0.0, "the shade drove pixels to black"
        )

    def test_the_strength_is_what_it_says(self):
        import tempfile

        for strength in (0.2, 0.35, 0.6):
            with tempfile.TemporaryDirectory() as tmp:
                _, before, after = self._bake(
                    Path(tmp), self._trees((50.0, 50.0, 10.0)), strength=strength
                )
            ratio = self._at(after, 50.0, 50.0) / self._at(before, 50.0, 50.0)
            self.assertAlmostEqual(
                ratio, 1.0 - strength, delta=0.02,
                msg=f"strength {strength} left {ratio:.3f} of the brightness",
            )

    def test_zero_leaves_the_photo_alone(self):
        """The knob has to reach all the way to off, or someone who does not
        want their aerial touched has no way out."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            changed, before, after = self._bake(
                Path(tmp), self._trees((50.0, 50.0, 8.0)), strength=0.0
            )
        self.assertFalse(changed)
        np.testing.assert_array_equal(after, before)

    def test_no_trees_is_not_an_error(self):
        import tempfile

        from src.trees import TreeSet

        with tempfile.TemporaryDirectory() as tmp:
            changed, before, after = self._bake(Path(tmp), TreeSet())
        self.assertFalse(changed)
        np.testing.assert_array_equal(after, before)

    def test_the_edge_is_soft(self):
        """A hard disk reads as paint on grass rather than as shade. Measured
        across the crown edge, the darkening has to fall off gradually."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            _, before, after = self._bake(
                Path(tmp), self._trees((50.0, 50.0, 10.0))
            )
        ratios = [
            self._at(after, 50.0 + d, 50.0) / self._at(before, 50.0 + d, 50.0)
            for d in (0.0, 6.0, 10.0, 13.0, 16.0, 19.0)
        ]
        # Monotone from dark at the trunk to untouched outside the feather.
        for near, far in zip(ratios, ratios[1:]):
            self.assertLessEqual(near, far + 1e-6, f"not monotone: {ratios}")
        self.assertLess(ratios[0], 0.7, "the middle is not shaded")
        self.assertGreater(ratios[-1], 0.99, "the shade never stops")
        # And genuinely gradual rather than one step: at least three distinct
        # levels across the edge.
        self.assertGreaterEqual(
            len({round(r, 2) for r in ratios}), 4, f"a hard edge: {ratios}"
        )

    def test_a_tree_outside_the_area_does_not_wrap_round(self):
        """Trees are kept slightly outside the bbox on purpose -- a canopy
        overhangs the edge. Its shade has to clip, not appear on the far
        side."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            _, before, after = self._bake(
                Path(tmp), self._trees((-3.0, 50.0, 5.0))
            )
        # It reaches in from the west edge.
        self.assertLess(self._at(after, 1.0, 50.0), self._at(before, 1.0, 50.0))
        # And not from the east.
        self.assertAlmostEqual(
            self._at(after, 98.0, 50.0), self._at(before, 98.0, 50.0), delta=0.5
        )

    def test_a_rectangular_area_is_not_assumed_square(self):
        """Metres per pixel differ between the axes when the bbox is not
        square, and using one for both both stretches every canopy and puts it
        in the wrong place. Both halves are checked: an aspect ratio on its own
        passes when the mark has been pushed off the edge and clipped."""
        import tempfile

        from src.geo import BBox

        with tempfile.TemporaryDirectory() as tmp:
            _, before, after = self._bake(
                Path(tmp), self._trees((50.0, 120.0, 8.0)),
                bbox=BBox(0.0, 0.0, 100.0, 200.0),
            )
        touched = ~np.isclose(after, before).all(axis=2)
        rows = np.where(touched.any(axis=1))[0]
        cols = np.where(touched.any(axis=0))[0]
        self.assertTrue(len(rows) and len(cols), "nothing was shaded at all")

        # Centred on the tree: x=50 of 100 is half way across, y=120 of 200 is
        # 40% down from the top.
        self.assertAlmostEqual(
            float(rows.mean()) / self.PX, 0.40, delta=0.03,
            msg="the mark is not centred on the tree's northing",
        )
        self.assertAlmostEqual(
            float(cols.mean()) / self.PX, 0.50, delta=0.03,
            msg="the mark is not centred on the tree's easting",
        )
        # 8 m is 8/100 of the width but 8/200 of the height, so in pixels the
        # mark is twice as wide as it is tall.
        self.assertAlmostEqual(
            len(cols) / len(rows), 2.0, delta=0.25,
            msg=f"{len(cols)} columns by {len(rows)} rows is not a circle on "
                f"the ground",
        )

    def test_the_shaded_patch_is_round_and_not_square(self):
        """Each tree is drawn into the box its shade can reach, and the
        rounding happens inside that box. A falloff that never reaches zero
        leaves the whole box faintly dark, which is a square halo round every
        tree -- and sampling along an axis never crosses one."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            _, before, after = self._bake(
                Path(tmp), self._trees((50.0, 50.0, 10.0))
            )
        from src.trees import SHADE_FEATHER

        # Just inside the corner of the box, so well outside the circle.
        edge = 10.0 * (1.0 + SHADE_FEATHER) * 0.92
        for dx, dy in ((edge, edge), (-edge, edge), (edge, -edge), (-edge, -edge)):
            self.assertAlmostEqual(
                self._at(after, 50.0 + dx, 50.0 + dy),
                self._at(before, 50.0 + dx, 50.0 + dy), delta=0.5,
                msg=f"the corner of the patch box at ({dx:+.1f}, {dy:+.1f}) "
                    f"is shaded, so the mark is a square",
            )

    def test_the_falloff_eases_out_rather_than_stopping(self):
        """Smoothstep, not a linear ramp. A linear falloff has the same slope
        right up to where it stops, which leaves a visible ring at the outer
        edge; smoothstep flattens into it. Both are monotone and both reach
        zero, so only the shape tells them apart."""
        import tempfile

        from src.trees import SHADE_FEATHER

        crown = 10.0
        with tempfile.TemporaryDirectory() as tmp:
            _, before, after = self._bake(
                Path(tmp), self._trees((50.0, 50.0, crown))
            )

        def coverage(distance_m):
            ratio = (
                self._at(after, 50.0 + distance_m, 50.0)
                / self._at(before, 50.0 + distance_m, 50.0)
            )
            return (1.0 - ratio) / 0.35

        # A tenth of the way in from the outer edge. Linear would give 0.1
        # there; smoothstep gives 3 * 0.1^2 - 2 * 0.1^3 = 0.028.
        reach = crown * (1.0 + SHADE_FEATHER)
        near_edge = coverage(reach - 0.1 * SHADE_FEATHER * crown)
        self.assertLess(
            near_edge, 0.06,
            f"coverage {near_edge:.3f} just inside the edge is a linear ramp, "
            f"not an ease",
        )
        # And symmetrically flat at the inner end of the feather.
        inner = coverage(crown + 0.1 * SHADE_FEATHER * crown)
        self.assertGreater(
            inner, 0.94, f"coverage {inner:.3f} just inside the crown is not full"
        )

    def test_a_canopy_crossing_a_strip_boundary_is_whole(self):
        """The photo is shaded in horizontal strips to bound memory, and a
        tree is only drawn into the strips its shade reaches. Testing the
        reach with an image shorter than one strip exercises none of that."""
        import tempfile

        from PIL import Image

        from src.geo import BBox
        from src.trees import SHADE_STRIP_PX, bake_canopy_shade

        height = SHADE_STRIP_PX * 2 + 64
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aerial.png"
            Image.fromarray(
                np.full((height, 256, 3), 150, np.uint8), mode="RGB"
            ).save(path)
            before = np.asarray(Image.open(path), dtype=np.float64)
            # Metres per pixel on the long axis, so the tree sits exactly on
            # the first strip boundary.
            bbox = BBox(0.0, 0.0, 256.0, float(height))
            y = float(height) - SHADE_STRIP_PX
            bake_canopy_shade(
                path, self._trees((128.0, y, 40.0)), bbox, strength=0.35
            )
            after = np.asarray(Image.open(path), dtype=np.float64)

        column = after[:, 128].mean(axis=1) / np.maximum(
            before[:, 128].mean(axis=1), 1
        )
        above = column[SHADE_STRIP_PX - 30 : SHADE_STRIP_PX]
        below = column[SHADE_STRIP_PX : SHADE_STRIP_PX + 30]
        self.assertLess(above.max(), 0.9, "nothing above the boundary")
        self.assertLess(below.max(), 0.9, "nothing below the boundary")
        self.assertAlmostEqual(
            float(above.mean()), float(below[::-1].mean()), delta=0.02,
            msg="the canopy is cut off at the strip boundary",
        )

    def test_the_pipeline_shades_after_the_detail_pass(self):
        """Both write the aerial in place, so the order is load-bearing: the
        detail pass reads the photo it is given, and reading a shaded one
        would mix the grain into the shade."""
        import inspect

        import pipeline

        source = inspect.getsource(pipeline.run)
        self.assertIn("bake_canopy_shade(", source)
        self.assertLess(
            source.index("blend_surface_detail("),
            source.index("bake_canopy_shade("),
            "the canopy shade is baked before the surface detail",
        )

    def test_the_knob_exists_and_reaches_the_pipeline(self):
        import inspect

        import pipeline
        from src.config import DEFAULTS

        self.assertGreater(DEFAULTS["trees"]["ground_shade"], 0.0)
        self.assertLess(DEFAULTS["trees"]["ground_shade"], 1.0)
        self.assertIn(
            'config.trees.get("ground_shade"', inspect.getsource(pipeline.run)
        )


class TestFacadeLooks(unittest.TestCase):
    """A street is not one house drawn twelve times, and it was.

    Era decides the character of a facade and that part was right -- build year
    predicts a wall far better than height does. But era also decided the
    pixels, so every building of an age shared one texture and a terrace came
    out identical along its whole length. Each era now has several looks, and a
    building picks one from its own BAG identifier.
    """

    @staticmethod
    def _distinct(styles):
        """How many of these differ in something other than their name."""
        import dataclasses

        seen = set()
        for style in styles:
            fields = dataclasses.asdict(style)
            fields.pop("name")
            fields.pop("base_name")
            seen.add(tuple(sorted((k, str(v)) for k, v in fields.items())))
        return len(seen)

    def test_one_look_is_the_era_untouched(self):
        """`looks_per_era: 1` has to give exactly what it gave before any of
        this existed, or every area built so far changes under its owner."""
        from src.facade import STYLES, looks_for_style

        for style in STYLES:
            looks = looks_for_style(style, 1)
            self.assertEqual(len(looks), 1)
            self.assertIs(looks[0], style)

    def test_look_zero_is_always_the_era_itself(self):
        from src.facade import STYLES, looks_for_style

        for style in STYLES:
            self.assertIs(looks_for_style(style, 5)[0], style)

    def test_the_looks_of_one_era_differ(self):
        """Not just in name: a texture is generated per look, so two looks
        that agree on every field are two copies of one image."""
        from src.facade import STYLES, looks_for_style

        for style in STYLES:
            looks = looks_for_style(style, 3)
            self.assertEqual(
                self._distinct(looks), 3,
                f"the three {style.name} looks are not three looks",
            )

    def test_every_field_meant_to_vary_actually_varies(self):
        """Recolouring alone does not break up a terrace: the window rhythm is
        what the eye reads as "the same house again". Each field is checked on
        its own, because a tuple of three only has to differ in one of them --
        freezing any two of these passed a combined check.
        """
        from src.facade import STYLES, looks_for_style

        for field in ("wall_rgb", "trim_rgb", "windows_across",
                      "window_width_frac", "window_height_frac", "sill_frac",
                      "tile_width_m"):
            for style in STYLES:
                looks = looks_for_style(style, 4)
                seen = {
                    getattr(s, field) if not isinstance(getattr(s, field), float)
                    else round(getattr(s, field), 6)
                    for s in looks
                }
                self.assertGreater(
                    len(seen), 1,
                    f"all four {style.name} looks share one {field}: {seen}",
                )

    def test_a_look_is_not_one_change_away_from_its_neighbour(self):
        """Three cycles of different lengths -- walls 4, trims 2 or 3,
        geometry 3 -- so consecutive looks differ in more than one thing."""
        from src.facade import STYLES, looks_for_style

        for style in STYLES:
            looks = looks_for_style(style, 4)
            for a, b in zip(looks, looks[1:]):
                changed = sum((
                    a.wall_rgb != b.wall_rgb,
                    a.trim_rgb != b.trim_rgb,
                    (a.windows_across, a.tile_width_m)
                    != (b.windows_across, b.tile_width_m),
                ))
                self.assertGreaterEqual(
                    changed, 2,
                    f"{a.name} and {b.name} differ in only {changed} of "
                    f"wall, trim and layout",
                )

    def test_nothing_repeats_before_the_palette_runs_out(self):
        """Four wall colours against a three-entry geometry table gives
        twelve. A four-entry table would turn over in step with the colours
        and look 4 would be look 0 in a different window frame."""
        from src.facade import MAX_LOOKS_PER_ERA, STYLES, looks_for_style

        self.assertEqual(MAX_LOOKS_PER_ERA, 12)
        for style in STYLES:
            looks = looks_for_style(style, MAX_LOOKS_PER_ERA)
            self.assertEqual(
                self._distinct(looks), MAX_LOOKS_PER_ERA,
                f"{style.name} runs out of looks before {MAX_LOOKS_PER_ERA}",
            )

    def test_every_era_carries_enough_colours_to_fill_them(self):
        from src.facade import STYLES

        for style in STYLES:
            self.assertGreaterEqual(
                len(style.wall_alternates), 3,
                f"{style.name} has no alternative wall colours",
            )
            self.assertGreaterEqual(
                len(style.trim_alternates), 1,
                f"{style.name} has no alternative trim colours",
            )

    def test_the_slot_layout_holds(self):
        """Blender addresses a style by index, so the layout is a contract:
        era * looks + look, then the two specials. An extra look must not move
        an era, and an extra era must not move the specials."""
        from src.facade import SPECIAL_ORDER, style_for_archetype, wall_styles

        ARCH_INDUSTRIAL, ARCH_MONUMENTAL = 4, 5
        for variants in (1, 3, 5):
            for looks in (1, 2, 4):
                styles = wall_styles(variants, looks)
                self.assertEqual(len(styles), variants * looks + len(SPECIAL_ORDER))
                monumental = style_for_archetype(
                    ARCH_MONUMENTAL, variants, looks
                )
                industrial = style_for_archetype(
                    ARCH_INDUSTRIAL, variants, looks
                )
                self.assertEqual(styles[monumental].name, "monumental")
                self.assertEqual(styles[industrial].name, "industrial")
                self.assertIsNone(style_for_archetype(0, variants, looks))

    def test_the_old_two_argument_calls_still_work(self):
        """Both functions are called with one argument elsewhere, and a
        default of one look is what keeps that meaning the same thing."""
        from src.facade import SPECIAL_ORDER, style_for_archetype, wall_styles

        self.assertEqual(len(wall_styles(5)), 5 + len(SPECIAL_ORDER))
        self.assertEqual(style_for_archetype(5, 5), 5)
        self.assertEqual(style_for_archetype(4, 5), 6)

    def test_a_building_keeps_its_look(self):
        """From the identifier, not a counter, so re-running an area or
        fetching it in another order does not reshuffle the street."""
        from src.facade import look_for_building

        identifier = "NL.IMBAG.Pand.0362100012345678"
        first = look_for_building(identifier, 3)
        for _ in range(5):
            self.assertEqual(look_for_building(identifier, 3), first)

    def test_the_look_survives_a_fresh_process(self):
        """`hash()` is salted per process, so a style index built with it
        would differ between two runs of the same pipeline -- and the textures
        are generated once and referred to by index."""
        import subprocess

        code = (
            "import sys; sys.path.insert(0, '.');"
            "from src.facade import look_for_building;"
            "print([look_for_building(f'NL.IMBAG.Pand.{n}', 3) for n in range(12)])"
        )
        runs = {
            subprocess.run(
                [sys.executable, "-c", code], cwd=REPO_ROOT,
                capture_output=True, text=True, check=True,
                env={**os.environ, "PYTHONHASHSEED": seed},
            ).stdout.strip()
            for seed in ("0", "1", "random")
        }
        self.assertEqual(
            len(runs), 1, f"the look depends on the hash seed: {runs}"
        )

    def test_a_terrace_does_not_all_get_the_same_look(self):
        """The whole point. Twelve neighbours of one era, twelve identifiers
        a digit apart."""
        from src.facade import look_for_building

        ids = [f"NL.IMBAG.Pand.03621000{n:06d}" for n in range(12)]
        looks = [look_for_building(i, 3) for i in ids]
        self.assertGreater(
            len(set(looks)), 1, f"a whole terrace took one look: {looks}"
        )

    def test_the_looks_are_used_about_evenly(self):
        """A hash that piles 90% of buildings onto one look has broken up
        nothing. Not a uniformity proof -- just a check that it is not
        lopsided."""
        from src.facade import look_for_building

        for n_looks in (2, 3, 5):
            counts = [0] * n_looks
            for n in range(3000):
                counts[look_for_building(f"NL.IMBAG.Pand.{n}", n_looks)] += 1
            share = min(counts) / 3000.0
            self.assertGreater(
                share, 0.5 / n_looks,
                f"with {n_looks} looks the rarest got {share:.1%}: {counts}",
            )

    def test_one_look_means_slot_zero(self):
        from src.facade import look_for_building

        for identifier in ("NL.IMBAG.Pand.1", "NL.IMBAG.Pand.2", None, ""):
            self.assertEqual(look_for_building(identifier, 1), 0)

    def test_a_building_with_no_identifier_still_gets_one(self):
        """3DBAG supplies an identifier for everything in practice, but a
        missing one must not put every nameless building on look 0."""
        from src.facade import look_for_building

        self.assertEqual(look_for_building(None, 3, fallback=4), 1)
        self.assertEqual(look_for_building("", 3, fallback=5), 2)

    def test_every_look_resolves_to_its_era_photograph(self):
        """The photographed wall surface is keyed by style, and a look is a
        new style name. Before `family` existed, `historic_1` found no
        photograph and fell back to drawn brick -- so one house in three had
        real grain and its neighbours did not."""
        from src.facade import GROUND_STYLES, wall_styles
        from src.textures import DRAWN_STYLES, WALL_TEXTURES

        for style in list(wall_styles(5, 4)) + list(GROUND_STYLES):
            if style.family in DRAWN_STYLES:
                continue  # planks and glass are drawn, not photographed
            self.assertIn(
                style.family, WALL_TEXTURES,
                f"{style.name} resolves to {style.family!r}, which has no "
                f"photographed wall",
            )

    def test_the_texture_loader_resolves_a_look_to_its_era(self):
        """The map having the right keys is not the same as `wall_base` using
        them. It asks by style, and a look is a new style name -- checking the
        map alone left that unexercised."""
        import tempfile

        from src.facade import STYLES, looks_for_style
        from src.textures import WALL_TEXTURES, TextureUnavailable, wall_base

        reached = []

        def fake_fetch(slug, work_dir, *, timeout_s=60.0):
            reached.append(slug)
            raise TextureUnavailable("stopped before the network")

        import src.textures as textures_module

        real = textures_module.fetch_texture
        textures_module.fetch_texture = fake_fetch
        try:
            with tempfile.TemporaryDirectory() as tmp:
                for look in looks_for_style(STYLES[0], 4):
                    reached.clear()
                    with self.assertRaises(TextureUnavailable):
                        wall_base(
                            look, 64, Path(tmp),
                            tile_width_m=look.tile_width_m, tile_height_m=3.0,
                        )
                    # It got as far as asking for the era's photograph, rather
                    # than giving up because "historic_1" is not in the map.
                    self.assertEqual(
                        reached, [WALL_TEXTURES["historic"]],
                        f"{look.name} asked for {reached} instead of its "
                        f"era's brick",
                    )
        finally:
            textures_module.fetch_texture = real

    def test_a_look_borrows_its_era_brick(self):
        from src.facade import STYLES, looks_for_style

        for style in STYLES:
            for look in looks_for_style(style, 4)[1:]:
                self.assertEqual(look.family, style.name)
                self.assertNotEqual(look.name, style.name)
        # An era is its own family, so nothing else has to special-case it.
        for style in STYLES:
            self.assertEqual(style.family, style.name)

    def test_the_textures_really_are_different_images(self):
        """Different parameters are not different pixels. Measured: looks of
        one era differ by 19-52 mean absolute levels, where two completely
        different eras differ by 50."""
        import tempfile

        from PIL import Image

        from src.config import DEFAULTS
        from src.facade import generate_facade_textures

        cfg = dict(
            DEFAULTS["facade"], texture_px=128, looks_per_era=3,
            photo_textures=False, normal_map=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_facade_textures(Path(tmp), facade_cfg=cfg)
            images = {
                colour.stem: np.asarray(Image.open(colour), dtype=np.float64)
                for colour, _ in paths
            }
            for era in ("historic", "postwar", "contemporary"):
                names = sorted(k for k in images if era in k)
                self.assertEqual(len(names), 3, f"{era} did not get 3 looks")
                base = next(k for k in names if k.endswith(era))
                for other in names:
                    if other == base:
                        continue
                    gap = float(np.abs(images[base] - images[other]).mean())
                    self.assertGreater(
                        gap, 8.0,
                        f"{other} is the same image as {base} (gap {gap:.1f})",
                    )

    def test_each_texture_gets_its_own_noise(self):
        """Two looks differ in colour and layout, but the grain is noise and
        with one seed they would share it, so a street would repeat a brick
        pattern it never repeats in life. The seed advances per slot."""
        from src.facade import STYLES, render_facade_layers

        first, _ = render_facade_layers(STYLES[0], 96, seed=100)
        second, _ = render_facade_layers(STYLES[0], 96, seed=101)
        gap = float(np.abs(first.astype(float) - second.astype(float)).mean())
        self.assertGreater(
            gap, 0.5, "the seed does not change the texture at all"
        )

        import inspect

        from src import facade

        source = inspect.getsource(facade.generate_facade_textures)
        self.assertIn("seed=seed + index", source)

    def test_the_texture_set_is_the_size_the_slots_expect(self):
        """One texture per slot, in slot order, or a building wears the wrong
        wall."""
        import tempfile

        from src.config import DEFAULTS
        from src.facade import generate_facade_textures, wall_styles

        for looks in (1, 3):
            cfg = dict(
                DEFAULTS["facade"], texture_px=64, looks_per_era=looks,
                photo_textures=False, normal_map=False,
            )
            with tempfile.TemporaryDirectory() as tmp:
                paths = generate_facade_textures(Path(tmp), facade_cfg=cfg)
            # The walls, plus one ground storey.
            self.assertEqual(len(paths), len(wall_styles(5, looks)) + 1)

    @staticmethod
    def _buildings(spec):
        """A BuildingSet from (identifier, year, archetype) triples."""
        from src.buildings import Building, BuildingSet

        tri = np.zeros((1, 3, 3))
        return BuildingSet(buildings=[
            Building(
                identifier=ident, wall_tris=tri, roof_tris=tri,
                ground_z_nap=0.0, roof_max_nap=9.0, floors=3,
                wall_top_nap=7.0, build_year=year, archetype=arch,
            )
            for ident, year, arch in spec
        ])

    def test_buildings_spread_one_era_across_its_looks(self):
        """`assign_facade_slots` is where the slot is actually chosen, and a
        test of `look_for_building` alone says nothing about whether it is
        used. This calls the real rule."""
        from src.buildings import assign_facade_slots

        terrace = self._buildings([
            (f"NL.IMBAG.Pand.03621000{n:06d}", 1890, 0) for n in range(300)
        ])
        slots, plan = assign_facade_slots(
            terrace, 5, {"looks_per_era": 12, "buildings_per_look": 80}
        )
        self.assertEqual(len(slots), 300)
        # 300 buildings at 80 apiece is four looks, all inside era 0.
        self.assertEqual(plan.per_era[0], 4)
        self.assertEqual(set(np.unique(slots).tolist()), {0, 1, 2, 3})

    def test_the_looks_go_where_the_buildings_are(self):
        """The whole point of allocating rather than spreading evenly. Over
        the real Bronbeek mix -- 73% of 1322 buildings interbellum -- an even
        allocation spends a dozen textures on sixteen pre-1920 houses and
        still leaves the interbellum era repeating."""
        from src.buildings import assign_facade_slots
        from src.facade import SPECIAL_ORDER

        # The measured Bronbeek era counts.
        mix = []
        for era_year, count in ((1890, 16), (1933, 967), (1960, 240),
                                (1985, 27), (2010, 72)):
            mix += [
                (f"NL.IMBAG.Pand.{era_year}{n:07d}", era_year, 0)
                for n in range(count)
            ]
        slots, plan = assign_facade_slots(
            self._buildings(mix), 5,
            {"looks_per_era": 12, "buildings_per_look": 80},
        )
        self.assertEqual(
            plan.per_era, (1, 12, 3, 1, 1),
            "the looks were not allocated by how many buildings wear them",
        )
        # 18 era looks, not the 60 a flat twelve would cost, and the walls
        # of the buildings that are something else.
        self.assertEqual(plan.total_slots, 18 + len(SPECIAL_ORDER))
        busiest = max(np.bincount(slots))
        self.assertLess(
            busiest, 120,
            f"the busiest wall is still worn by {busiest} buildings",
        )

    def test_a_sparse_era_is_not_given_looks_it_cannot_use(self):
        from src.buildings import assign_facade_slots
        from src.facade import SPECIAL_ORDER

        # Three pre-1920 houses and nothing else.
        _, plan = assign_facade_slots(
            self._buildings([
                (f"NL.IMBAG.Pand.{n}", 1890, 0) for n in range(3)
            ]),
            5, {"looks_per_era": 12, "buildings_per_look": 80},
        )
        self.assertEqual(plan.per_era, (1, 1, 1, 1, 1))
        self.assertEqual(plan.total_slots, 5 + len(SPECIAL_ORDER))

    def test_an_archetype_special_takes_no_era_look(self):
        """A church does not make the houses around it repeat less."""
        from src.buildings import assign_facade_slots

        ARCH_MONUMENTAL = 5
        mix = [(f"NL.IMBAG.Pand.h{n}", 1933, 0) for n in range(160)]
        mix += [(f"NL.IMBAG.Pand.church{n}", 1450, ARCH_MONUMENTAL)
                for n in range(40)]
        slots, plan = assign_facade_slots(
            self._buildings(mix), 5,
            {"looks_per_era": 12, "buildings_per_look": 80},
        )
        # 160 houses is two looks; the 40 churches must not buy a third.
        self.assertEqual(plan.per_era[1], 2)
        self.assertEqual(
            set(slots[160:].tolist()), {plan.archetype_slot(ARCH_MONUMENTAL)},
            "the monumental buildings did not all land on the monumental slot",
        )

    def test_the_slots_index_the_textures_that_get_generated(self):
        """A building carries a slot number, not a style. Generating a
        different set of textures than the slots were numbered against puts
        the wrong wall on every building after the first era whose count
        changed -- and nothing would look broken, just wrong."""
        import tempfile

        from src.buildings import assign_facade_slots
        from src.config import DEFAULTS
        from src.facade import generate_facade_textures

        mix = []
        for era_year, count in ((1890, 16), (1933, 400), (1960, 90)):
            mix += [(f"NL.IMBAG.Pand.{era_year}{n:07d}", era_year, 0)
                    for n in range(count)]
        slots, plan = assign_facade_slots(
            self._buildings(mix), 5,
            {"looks_per_era": 12, "buildings_per_look": 80},
        )
        cfg = dict(DEFAULTS["facade"], texture_px=64, photo_textures=False,
                   normal_map=False, ground_floor=False)
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_facade_textures(
                Path(tmp), facade_cfg=cfg, plan=plan
            )
        self.assertEqual(
            len(paths), plan.total_slots,
            "the texture set is not the size the slots address",
        )
        self.assertLess(
            int(slots.max()), len(paths),
            f"slot {slots.max()} addresses a texture that was never written",
        )

    def test_both_allocation_levers_do_something(self):
        """The cap and the budget are separate knobs and every test here used
        one setting of each, so freezing either passed. The cap only binds
        once an era is dense enough to ask for more than it allows."""
        from src.facade import LookPlan

        # 2000 buildings in one era: 25 looks at a budget of 80, which the
        # cap has to cut down.
        dense = [0, 2000, 0, 0, 0]
        self.assertEqual(LookPlan.from_counts(dense, cap=12, target=80).per_era[1], 12)
        self.assertEqual(LookPlan.from_counts(dense, cap=4, target=80).per_era[1], 4)
        self.assertEqual(LookPlan.from_counts(dense, cap=1, target=80).per_era[1], 1)

        # The budget decides it below the cap.
        moderate = [0, 480, 0, 0, 0]
        for target, expect in ((40, 12), (80, 6), (120, 4), (240, 2), (960, 1)):
            self.assertEqual(
                LookPlan.from_counts(moderate, cap=12, target=target).per_era[1],
                expect,
                f"480 buildings at {target} apiece should be {expect} looks",
            )

    def test_the_cap_cannot_exceed_what_the_palettes_fill(self):
        """Past twelve the looks repeat, so the textures would be duplicates
        taking a material slot each."""
        from src.facade import MAX_LOOKS_PER_ERA, LookPlan

        plan = LookPlan.from_counts([0, 100000, 0, 0, 0], cap=500, target=1)
        self.assertEqual(plan.per_era[1], MAX_LOOKS_PER_ERA)

    def test_the_shipped_budget_is_the_measured_one(self):
        """80 is not arbitrary: it is what puts the busiest Bronbeek wall on
        81 of 1322 buildings rather than 967, at 18 era textures."""
        from src.config import DEFAULTS
        from src.facade import SPECIAL_ORDER, LookPlan

        budget = DEFAULTS["facade"]["buildings_per_look"]
        self.assertEqual(budget, 80)
        plan = LookPlan.from_counts(
            [16, 967, 240, 27, 72],
            cap=DEFAULTS["facade"]["looks_per_era"], target=budget,
        )
        self.assertEqual(plan.per_era, (1, 12, 3, 1, 1))
        self.assertEqual(plan.total_slots, 18 + len(SPECIAL_ORDER))
        self.assertLess(max(967 / 12, 240 / 3), 100)

    def test_the_pipeline_hands_the_plan_to_the_texture_stage(self):
        """Both sides have to use one allocation. The buildings stage
        measures it; the facade stage has to be given it rather than
        recomputing from config and hoping they agree."""
        import inspect

        import pipeline

        source = inspect.getsource(pipeline.run)
        self.assertIn("LookPlan(buildings.facade_looks)", source)
        self.assertIn("plan=plan", source)

    def test_build_buildings_uses_the_shared_rule(self):
        import inspect

        from src import buildings

        source = inspect.getsource(buildings.build_buildings)
        self.assertIn("assign_facade_slots(", source)
        self.assertIn("result.facade_looks = plan.per_era", source)

    def test_the_count_is_clamped_to_what_the_palettes_fill(self):
        from src.facade import MAX_LOOKS_PER_ERA, looks_per_era

        self.assertEqual(looks_per_era({}), 1, "the default here is one look")
        self.assertEqual(looks_per_era({"looks_per_era": 3}), 3)
        self.assertEqual(looks_per_era({"looks_per_era": 0}), 1)
        self.assertEqual(looks_per_era({"looks_per_era": -4}), 1)
        self.assertEqual(
            looks_per_era({"looks_per_era": 99}), MAX_LOOKS_PER_ERA
        )

    def test_the_config_default_asks_for_more_than_one(self):
        """Shipping the feature switched off would be shipping nothing."""
        from src.config import DEFAULTS

        self.assertGreater(DEFAULTS["facade"]["looks_per_era"], 1)

    def test_the_config_rejects_nonsense_and_clamps_excess(self):
        import tempfile

        from src.facade import MAX_LOOKS_PER_ERA

        def load(looks):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "c.json"
                path.write_text(json.dumps({
                    "name": "t",
                    "bbox": {"xmin": 136000, "ymin": 455000,
                             "xmax": 137000, "ymax": 456000},
                    "facade": {"looks_per_era": looks},
                }))
                return load_config(path)

        self.assertEqual(load(4).facade["looks_per_era"], 4)
        self.assertEqual(
            load(500).facade["looks_per_era"], MAX_LOOKS_PER_ERA
        )
        with self.assertRaises(ValueError):
            load(0)


class TestFacade(unittest.TestCase):
    def test_tile_wraps_seamlessly(self):
        """A wall repeats the tile, so opposite edges have to match."""
        tile = render_facade_tile(STYLES[0], 128, seed=7).astype(int)
        left_gap = np.abs(tile[:, 0] - tile[:, -1]).mean()
        self.assertLess(left_gap, 12.0, "left and right edges do not match")

    def test_styles_scale_with_height(self):
        self.assertEqual(style_for_height(6.0, 4), 0)
        self.assertEqual(style_for_height(40.0, 4), 3)
        # With a single variant every building shares the one material.
        self.assertEqual(style_for_height(40.0, 1), 0)

    def test_windows_are_darker_than_wall(self):
        tile = render_facade_tile(STYLES[0], 256, seed=3).astype(float)
        self.assertLess(tile.min(), tile.mean())

    def test_normal_map_is_mostly_flat_and_tiles(self):
        from src.facade import relief_to_normal_map, render_facade_layers

        _, relief = render_facade_layers(STYLES[0], 128, seed=5)
        normal = relief_to_normal_map(relief)

        # A facade is nearly flat, so the map sits close to (128, 128, 255).
        means = normal.reshape(-1, 3).mean(axis=0)
        self.assertAlmostEqual(means[0], 127.5, delta=6)
        self.assertAlmostEqual(means[1], 127.5, delta=6)
        self.assertGreater(means[2], 235)

        # Gradients wrap, so the normal map tiles as exactly as the colour does.
        left_right = np.abs(normal[:, 0].astype(int) - normal[:, -1].astype(int))
        top_bottom = np.abs(normal[0].astype(int) - normal[-1].astype(int))
        self.assertEqual(left_right.max(), 0)
        self.assertEqual(top_bottom.max(), 0)

    def test_relief_and_colour_stay_in_register(self):
        from src.facade import render_facade_layers

        rgb, relief = render_facade_layers(STYLES[0], 128, seed=9)
        self.assertEqual(rgb.shape[:2], relief.shape)
        # The recessed glass must be the deepest thing in the tile.
        self.assertLess(relief.min(), 0.4)
        self.assertGreater(relief.max(), 0.55)

    def test_normal_map_written_alongside_colour(self):
        from src.facade import SPECIAL_ORDER, generate_facade_textures

        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "texture_px": 64, "variants": 1, "seed": 1,
                "normal_map": True, "relief_depth": 0.035,
                "ground_floor": False,
            }
            pairs = generate_facade_textures(Path(tmp), facade_cfg=cfg)
            # One era variant, plus the walls of churches, schools, sheds and
            # the other buildings that every run carries.
            self.assertEqual(len(pairs), 1 + len(SPECIAL_ORDER))
            colour, normal = pairs[0]
            self.assertTrue(colour.is_file())
            self.assertIsNotNone(normal)
            # Unity keys off the _normal suffix to set the texture type.
            self.assertTrue(normal.name.endswith("_normal.png"))

            cfg["normal_map"] = False
            _, without = generate_facade_textures(Path(tmp), facade_cfg=cfg)[0]
            self.assertIsNone(without)

    def test_ground_floor_texture_is_written_last(self):
        """The Blender stage addresses it as the trailing material slot."""
        from src.facade import SPECIAL_ORDER, generate_facade_textures

        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "texture_px": 64, "variants": 2, "seed": 1,
                "normal_map": False, "relief_depth": 0.035,
                "ground_floor": True,
            }
            pairs = generate_facade_textures(Path(tmp), facade_cfg=cfg)
            # Two era variants, the archetype styles, then the ground.
            self.assertEqual(len(pairs), 2 + len(SPECIAL_ORDER) + 1)
            self.assertEqual(pairs[-1][0].name, "facade_ground.png")


class TestPhotoTextures(unittest.TestCase):
    """Photographed masonry under the generated windows."""

    def test_every_style_has_a_texture_mapped(self):
        from src.facade import GROUND_STYLES, STYLES, wall_styles
        from src.textures import DRAWN_STYLES, WALL_TEXTURES

        for style in wall_styles(len(STYLES)) + list(GROUND_STYLES):
            if style.name in DRAWN_STYLES:
                continue
            self.assertIn(style.name, WALL_TEXTURES, f"{style.name} has no surface")

    def test_a_texture_is_tiled_to_its_real_world_size(self):
        """Bricks at the wrong scale are the first thing the eye catches."""
        from src.textures import _tile_to

        # A photograph with one white row, so repeats are countable.
        photo = np.zeros((100, 100, 3), dtype=np.float64)
        photo[0, :] = 255

        # A 3 m photograph over a 6 m tile has to repeat twice.
        tiled = _tile_to(photo, 200, repeats_x=1.0, repeats_y=2.0)
        white_rows = np.flatnonzero(tiled[:, 0, 0] > 128)
        self.assertEqual(len(white_rows), 2)

    def test_tinting_moves_the_colour_but_keeps_the_grain(self):
        from src.textures import _tint

        rng = np.random.default_rng(3)
        photo = rng.uniform(40, 210, (64, 64, 3))
        tinted = _tint(photo, (150, 90, 70), strength=1.0)

        np.testing.assert_allclose(
            tinted.reshape(-1, 3).mean(axis=0), (150, 90, 70), atol=6.0
        )
        # Detail survives exactly: each channel is only rescaled, so every
        # brick, joint and stain stays where it was.
        for channel in range(3):
            self.assertGreater(
                np.corrcoef(
                    photo[:, :, channel].ravel(), tinted[:, :, channel].ravel()
                )[0, 1],
                0.9999,
            )

    def test_no_tint_leaves_the_photograph_alone(self):
        from src.textures import _tint

        photo = np.full((8, 8, 3), 120.0)
        np.testing.assert_array_equal(_tint(photo, (10, 200, 30), 0.0), photo)

    def test_a_missing_style_falls_back_rather_than_failing(self):
        from src.facade import FacadeStyle
        from src.textures import TextureUnavailable, wall_base

        unknown = FacadeStyle(
            name="not_a_real_style",
            wall_rgb=(1, 2, 3), trim_rgb=(1, 2, 3), glass_rgb=(1, 2, 3),
            windows_across=1, window_width_frac=0.2, window_height_frac=0.5,
            sill_frac=0.2, grain=0.1,
        )
        with self.assertRaises(TextureUnavailable):
            wall_base(unknown, 64, Path("/nonexistent/work/area"),
                      tile_width_m=4.0, tile_height_m=3.0)

    def test_a_base_replaces_the_wall_but_not_the_windows(self):
        from src.facade import STYLES, render_facade_layers

        style = STYLES[0]
        base = np.zeros((64, 64, 3), dtype=np.float64)
        base[:, :] = (10, 200, 10)  # unmistakable green

        pixels, _ = render_facade_layers(style, 64, seed=1, base=base)
        greenest = pixels[:, :, 1].astype(int) - pixels[:, :, 0].astype(int)
        self.assertGreater(greenest.max(), 100, "the photograph is not showing")
        # The glass is still drawn on top, so not everything is green.
        self.assertLess(greenest.min(), 20)

    def test_photo_textures_can_be_turned_off(self):
        from src.facade import _wall_bases, wall_styles

        self.assertEqual(
            _wall_bases(wall_styles(1), 64, Path("/tmp"), {"photo_textures": False}),
            {},
        )


class TestArchedOpenings(unittest.TestCase):
    """A rounded head is the clearest sign a wall is not a stack of storeys."""

    @staticmethod
    def _monumental():
        from src.facade import EXTRA_STYLES

        return EXTRA_STYLES["monumental"]

    def test_the_arch_is_widest_at_the_springing_and_closes_at_the_crown(self):
        from src.facade import render_facade_layers

        style = self._monumental()
        pixels, relief = render_facade_layers(style, 256, seed=1)

        # Glass sits deepest in the relief, so it marks the opening.
        opening = relief < 0.35
        rows = np.flatnonzero(opening.any(axis=1))
        self.assertTrue(len(rows) > 10, "no opening was drawn")

        widths = opening.sum(axis=1)[rows]
        # Row 0 is the bottom of the tile, so the last rows are the crown.
        self.assertGreater(
            widths[: len(widths) // 3].mean(),
            widths[-3:].mean(),
            "the arch is upside down: it narrows towards the sill, not the head",
        )

    def test_the_crown_is_narrower_than_the_opening_below_it(self):
        from src.facade import render_facade_layers

        _, relief = render_facade_layers(self._monumental(), 256, seed=1)
        opening = relief < 0.35
        rows = np.flatnonzero(opening.any(axis=1))
        top_row, mid_row = rows[-1], rows[len(rows) // 2]
        self.assertLess(opening[top_row].sum(), opening[mid_row].sum())

    def test_an_unarched_style_has_square_openings(self):
        from src.facade import STYLES, render_facade_layers

        _, relief = render_facade_layers(STYLES[0], 256, seed=1)
        opening = relief < 0.35
        rows = np.flatnonzero(opening.any(axis=1))
        widths = opening.sum(axis=1)[rows]
        # Every row of a rectangular window is the same width.
        self.assertEqual(len(set(widths.tolist())), 1)


class TestCoverageTiling(unittest.TestCase):
    """The AHN WCS caps a coverage at 4000 px, so a large area needs tiles."""

    def test_a_small_area_is_one_request(self):
        from src.elevation import MAX_COVERAGE_PX
        from src.geo import tile_edges

        # 1 km at 0.5 m is 2000 px, well inside the cap.
        self.assertEqual(tile_edges(2000, MAX_COVERAGE_PX), [(0, 2000)])

    def test_the_reported_three_kilometre_area_splits_two_by_two(self):
        from src.elevation import MAX_COVERAGE_PX
        from src.geo import tile_edges

        # 3 km at 0.5 m is 6000 px, which is what the service refused.
        spans = tile_edges(6000, MAX_COVERAGE_PX)
        self.assertEqual(spans, [(0, 3000), (3000, 6000)])

    def test_tiles_are_contiguous_and_cover_everything(self):
        from src.geo import tile_edges

        for total in (1, 999, 4000, 4001, 6000, 25000):
            spans = tile_edges(total, 4000)
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[-1][1], total)
            for (_, end), (start, _) in zip(spans, spans[1:]):
                self.assertEqual(end, start, "a gap or an overlap between tiles")
            for start, end in spans:
                self.assertLessEqual(end - start, 4000)

    def test_the_split_is_even_rather_than_leaving_a_sliver(self):
        from src.geo import tile_edges

        spans = tile_edges(4100, 4000)
        widths = [end - start for start, end in spans]
        self.assertEqual(widths, [2050, 2050])

    def test_tile_bounds_land_on_whole_pixels(self):
        """A boundary mid-pixel would be rounded differently either side."""
        from src.geo import BBox, tile_edges

        bbox = BBox(77632.59, 433641.39, 80632.59, 436641.39)
        resolution = 0.5
        columns = int(round(bbox.width / resolution))

        edges = []
        for start, end in tile_edges(columns, 4000):
            left = bbox.xmin + start * resolution
            right = bbox.xmin + end * resolution
            # Each tile spans a whole number of source cells.
            self.assertAlmostEqual((right - left) / resolution % 1.0, 0.0, places=9)
            edges.append((left, right))

        # And they join exactly, with no gap for a seam to appear in.
        self.assertAlmostEqual(edges[0][1], edges[1][0], places=9)
        self.assertAlmostEqual(edges[-1][1], bbox.xmax, places=9)


class TestServiceExceptionDetail(unittest.TestCase):
    """The reason a request was refused must survive into the error."""

    def test_the_ogc_exception_text_is_not_cut_off_by_the_xml_preamble(self):
        from src.http_util import extract_service_exception, looks_like_xml

        # The body the AHN WCS actually returned, preamble and all.
        body = (
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            b'<ows:ExceptionReport xmlns:ows="http://www.opengis.net/ows/2.0" '
            b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" version="2.0.1" '
            b'xml:lang="en-US" xsi:schemaLocation="http://www.opengis.net/ows/2.0 '
            b'http://schemas.opengis.net/ows/2.0/owsExceptionReport.xsd">\n'
            b'  <ows:Exception exceptionCode="InvalidParameterValue" locator="size">\n'
            b"    <ows:ExceptionText>msWCSGetCoverage20(): WCS server error. "
            b"Raster size out of range, width and height of resulting coverage "
            b"must be no more than MAXSIZE=4000.</ows:ExceptionText>\n"
            b"  </ows:Exception>\n</ows:ExceptionReport>\n"
        )
        self.assertTrue(looks_like_xml(body))

        # Truncating the body at 400 characters stopped at "msWCS", which is
        # what hid the limit.
        self.assertNotIn("MAXSIZE", body.decode()[:400])

        detail = extract_service_exception(body)
        self.assertIn("MAXSIZE=4000", detail)


class TestDetailBlend(unittest.TestCase):
    """The detail pass has to stay affordable as the area grows."""

    @staticmethod
    def _scene(px: int, side_m: float):
        from PIL import Image

        from src.geo import BBox
        from src.surfaces import SurfaceSet

        rng = np.random.default_rng(5)
        image = Image.fromarray(
            (rng.random((px, px, 3)) * 255).astype(np.uint8), mode="RGB"
        )
        grid = rng.integers(0, 12, (65, 65)).astype(np.uint8)
        return image, SurfaceSet(class_grid=grid), BBox(0, 0, side_m, side_m)

    def test_the_grain_keeps_its_size_on_the_ground_whatever_the_area(self):
        """It used to be a fraction of the image, so it grew with the area."""
        from src.surfaces import (
            CLASS_DETAIL, CLASS_ROAD, DETAIL_NOISE_CELLS, DETAIL_NOISE_PX,
        )

        feature_px = DETAIL_NOISE_PX / DETAIL_NOISE_CELLS
        wanted = CLASS_DETAIL[CLASS_ROAD]["cells"]

        for side_m, px in ((600.0, 3072), (3000.0, 4096), (20000.0, 8192)):
            metres_per_px = side_m / px
            scale = wanted / (metres_per_px * feature_px)
            on_ground = feature_px * scale * metres_per_px
            self.assertAlmostEqual(on_ground, wanted, places=6)

    def test_a_tiling_field_repeats_rather_than_running_out(self):
        from src.surfaces import _sample_tiled

        field = np.arange(16, dtype=np.float64).reshape(4, 4)
        rows = np.arange(16)
        columns = np.arange(16)
        sampled = _sample_tiled(field, rows, columns, scale=1.0)

        self.assertEqual(sampled.shape, (16, 16))
        # Wraps every four pixels at this scale.
        np.testing.assert_array_equal(sampled[:4, :4], sampled[4:8, 4:8])

    def test_sampling_stretches_the_field_by_the_scale(self):
        from src.surfaces import _sample_tiled

        field = np.arange(16, dtype=np.float64).reshape(4, 4)
        sampled = _sample_tiled(field, np.arange(8), np.arange(8), scale=2.0)
        # Each field pixel now covers two image pixels.
        self.assertEqual(sampled[0, 0], sampled[0, 1])
        self.assertEqual(sampled[0, 0], sampled[1, 0])
        self.assertNotEqual(sampled[0, 0], sampled[0, 2])

    def test_strips_leave_no_seam(self):
        """Sampling by absolute coordinate is what keeps strips continuous."""
        from PIL import Image

        from src.surfaces import DETAIL_STRIP_PX, blend_surface_detail

        image, surfaces, bbox = self._scene(px=1024, side_m=600.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aerial.png"
            image.save(path)
            blend_surface_detail(path, surfaces, bbox, strength=0.22)
            blended = np.asarray(Image.open(path).convert("RGB")).astype(float)

        def row_jump(row):
            return np.abs(blended[row] - blended[row - 1]).mean()

        boundaries = [
            row_jump(r) for r in range(DETAIL_STRIP_PX, blended.shape[0], DETAIL_STRIP_PX)
        ]
        ordinary = [row_jump(r) for r in range(5, blended.shape[0] - 5, 13)]
        self.assertTrue(boundaries)
        self.assertLessEqual(max(boundaries), np.percentile(ordinary, 99))

    def test_the_photo_is_changed_gently(self):
        from PIL import Image

        from src.surfaces import blend_surface_detail

        image, surfaces, bbox = self._scene(px=512, side_m=600.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aerial.png"
            image.save(path)
            before = np.asarray(Image.open(path).convert("RGB")).astype(int)
            blend_surface_detail(path, surfaces, bbox, strength=0.22)
            after = np.asarray(Image.open(path).convert("RGB")).astype(int)

        change = np.abs(after - before).mean()
        self.assertGreater(change, 0.1, "the blend did nothing")
        self.assertLess(change, 20.0, "the blend overwhelmed the photo")

    def test_zero_strength_leaves_the_photo_alone(self):
        from PIL import Image

        from src.surfaces import blend_surface_detail

        image, surfaces, bbox = self._scene(px=256, side_m=600.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aerial.png"
            image.save(path)
            before = np.asarray(Image.open(path).convert("RGB"))
            self.assertFalse(
                blend_surface_detail(path, surfaces, bbox, strength=0.0)
            )
            np.testing.assert_array_equal(
                np.asarray(Image.open(path).convert("RGB")), before
            )

    def test_no_land_cover_is_not_an_error(self):
        from PIL import Image

        from src.geo import BBox
        from src.surfaces import SurfaceSet, blend_surface_detail

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aerial.png"
            Image.new("RGB", (64, 64)).save(path)
            self.assertFalse(
                blend_surface_detail(
                    path, SurfaceSet(), BBox(0, 0, 600, 600), strength=0.22
                )
            )


class TestStructures(unittest.TestCase):
    """Bridges are measured; tunnels are drawn. Both have to be marked."""

    @staticmethod
    def _square(cx=0.0, cy=0.0, side=20.0):
        h = side / 2
        return np.array(
            [[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]]
        )

    def test_a_ring_and_its_heights_stay_in_step(self):
        """A closed ring repeats its first point; dropping only one crashed."""
        from src.structures import extrude_ring

        closed = np.vstack([self._square(), self._square()[:1]])
        heights = np.arange(len(closed), dtype=float)
        walls = extrude_ring(closed, 10.0, heights)
        self.assertGreater(len(walls), 0)

    def test_a_bridge_over_water_gets_railings_on_its_open_sides(self):
        """Along each side of a deck that is over water, unless a BGT parapet
        or fence already stands there; never across the ends on the quays."""
        import tempfile
        from types import SimpleNamespace
        from unittest import mock

        import src.structures as structures
        from src.geo import BBox
        from src.railings import HEIGHT_M
        from src.surfaces import WaterBody

        canal = WaterBody(rings=[np.array([[0, 40], [100, 40], [100, 60], [0, 60], [0, 40]], float)],
                          level_nap=-0.4, area_m2=2000.0, measured=True)

        def deck(x0, x1):
            return {"type": "Polygon", "coordinates": [[[x0, 35], [x1, 35], [x1, 65], [x0, 65], [x0, 35]]]}

        rows = {
            "overbruggingsdeel": [
                {"geometry": deck(20, 30), "properties": {"type_overbruggingsdeel": "dek", "relatieve_hoogteligging": 1}},
                {"geometry": deck(70, 80), "properties": {"type_overbruggingsdeel": "dek", "relatieve_hoogteligging": 1}},
            ],
            # A parapet down the west side of the second bridge.
            "scheiding_lijn": [
                {"geometry": {"type": "LineString", "coordinates": [[70, 35], [70, 65]]},
                 "properties": {"type": "muur", "relatieve_hoogteligging": 1}},
            ],
        }

        def fetch(collection, _bbox, **_kwargs):
            return rows.get(collection, []), SimpleNamespace(summary=lambda: "")

        class Terrain:
            def sample(self, x, y):
                return np.zeros(np.shape(np.atleast_1d(x)))

        dsm = lambda x, y: np.full(np.shape(np.atleast_1d(x)), 2.0)  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(structures, "fetch_current", fetch):
            built = structures.build_structures(
                BBox(0.0, 0.0, 100.0, 100.0), Path(tmp), structures_cfg={"tunnels": False},
                terrain=Terrain(), dsm_sampler=dsm, water=[canal],
            )
        rail = built.tris[built.tri_kind == structures.KIND_RAILING].reshape(-1, 3)
        # Both sides of the first bridge, one side of the second: 3 x 20 m.
        self.assertAlmostEqual(built.counts["railing_m"], 60.0, delta=0.5)
        self.assertTrue(((rail[:, 1] >= 40.0 - 0.1) & (rail[:, 1] <= 60.0 + 0.1)).all())
        self.assertFalse((np.abs(rail[:, 0] - 70.1) < 0.2).any())
        self.assertAlmostEqual(rail[:, 2].max(), 2.0 + 0.05 + HEIGHT_M + 0.025, places=6)

    def test_mismatched_heights_are_refused_rather_than_broadcast(self):
        from src.structures import extrude_ring

        with self.assertRaises(ValueError):
            extrude_ring(self._square(), 10.0, np.zeros(99))

    def test_a_wall_spans_from_top_to_bottom(self):
        from src.structures import extrude_ring

        walls = extrude_ring(self._square(), 12.0, 2.0)
        z = walls[:, :, 2]
        self.assertAlmostEqual(float(z.max()), 12.0)
        self.assertAlmostEqual(float(z.min()), 2.0)

    def test_a_deck_is_read_below_what_stands_on_it(self):
        """The DSM over a bridge also holds railings and passing lorries."""
        from src.structures import deck_height

        def sampler(x, y):
            readings = np.full(len(np.atleast_1d(x)), 9.0)
            # A gantry and a lorry, which a mean would follow.
            readings[::7] = 40.0
            return readings

        self.assertAlmostEqual(
            deck_height([self._square()], sampler, ground=0.0), 9.0, places=6
        )

    def test_trees_over_a_singel_bridge_do_not_lift_its_deck(self):
        """Two readings in five in the crowns, as over the Maliebaan bridge:
        the median was the crowns' doing, 0.2 m above the road."""
        from src.structures import deck_height

        def sampler(x, y):
            n = len(np.atleast_1d(x))
            readings = 3.7 + 0.3 * np.sin(np.arange(n))  # the road, kerbs and railings
            readings[np.arange(n) % 5 < 2] = 12.0  # the crowns
            return readings

        self.assertAlmostEqual(deck_height([self._square()], sampler, ground=0.0), 3.7, delta=0.1)

    def test_a_small_deck_is_read_over_itself_not_its_edges(self):
        """Read at its triangles' corners, an Amsterdam canal bridge was six
        points on its edges, where the surface model sees water and quay:
        +0.90 m against +2.61 m on the deck. Refused as below the ground, it
        was guessed at five metres over the canal."""
        from src.structures import deck_height

        deck = np.array([[0, 0], [18, 0], [18, 6], [0, 6], [0, 0]], dtype=float)

        def sampler(x, y):
            x = np.atleast_1d(np.asarray(x, float))
            y = np.atleast_1d(np.asarray(y, float))
            edge = (x < 0.3) | (x > 17.7) | (y < 0.3) | (y > 5.7)
            return np.where(edge, 0.7, 2.6)

        self.assertAlmostEqual(deck_height([deck], sampler, ground=1.9), 2.6, places=6)

    def test_a_deck_below_the_ground_it_crosses_is_not_a_deck(self):
        from src.structures import deck_height

        low = lambda x, y: np.full(len(np.atleast_1d(x)), 1.0)  # noqa: E731
        self.assertIsNone(deck_height([self._square()], low, ground=8.0))

    def test_a_deck_with_no_reading_returns_nothing(self):
        from src.structures import deck_height

        nothing = lambda x, y: np.full(len(np.atleast_1d(x)), np.nan)  # noqa: E731
        self.assertIsNone(deck_height([self._square()], nothing, ground=0.0))

    def test_a_mast_is_not_mistaken_for_a_deck(self):
        from src.structures import MAX_DECK_NAP, deck_height

        mast = lambda x, y: np.full(  # noqa: E731
            len(np.atleast_1d(x)), MAX_DECK_NAP + 20.0
        )
        self.assertIsNone(deck_height([self._square()], mast, ground=0.0))


class TestBridgeDecks(unittest.TestCase):
    """A deck may not sink into the ground it crosses.

    A BGT bridge part is often a whole approach, and in dike country the ground
    climbs to meet the deck at the abutment. One flat level for the part then
    leaves the last stretch buried: a fifth of all deck geometry went under the
    terrain over a 2 km area near Dordrecht.
    """

    class _Ramp:
        """Ground rising steeply across the part, as an approach does."""

        @staticmethod
        def sample(x, y):
            return 0.9 * np.atleast_1d(np.asarray(x, dtype=float))

    @staticmethod
    def _flat():
        # Two triangles spanning x = 0 to 20, so the ramp climbs 18 m over them.
        return np.array(
            [
                [[0.0, 0.0], [20.0, 0.0], [20.0, 8.0]],
                [[0.0, 0.0], [20.0, 8.0], [0.0, 8.0]],
            ]
        )

    def test_a_deck_over_rising_ground_is_not_buried(self):
        from src.structures import deck_corner_heights

        z = deck_corner_heights(self._flat(), level=9.0, terrain=self._Ramp(), lift=0.05)
        corners = self._flat().reshape(-1, 2)
        ground = self._Ramp.sample(corners[:, 0], corners[:, 1])
        self.assertTrue(
            (z.reshape(-1) >= ground - 1e-9).all(),
            f"{int((z.reshape(-1) < ground - 1e-9).sum())} deck corners are under "
            f"the ground they cross",
        )

    def test_the_span_itself_stays_flat(self):
        """Only the ends lift. Levelling the whole part to its highest ground
        would take a bridge over a dike and stand it on stilts."""
        from src.structures import deck_corner_heights

        z = deck_corner_heights(self._flat(), level=9.0, terrain=self._Ramp(), lift=0.05)
        self.assertAlmostEqual(float(z.min()), 9.05, places=6)

    def test_ground_below_the_deck_leaves_it_alone(self):
        from src.structures import deck_corner_heights

        class Low:
            @staticmethod
            def sample(x, y):
                return np.zeros(len(np.atleast_1d(x)))

        z = deck_corner_heights(self._flat(), level=9.0, terrain=Low(), lift=0.05)
        np.testing.assert_allclose(z, 9.05)


def _block(x0, y0, x1, y1, z0, z1):
    """A 3DBAG-shaped box: four walls and a roof, faces outward, no floor."""
    from src.buildings import triangulate_surface

    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    walls = [
        triangulate_surface([np.array([[ax, ay, z0], [bx, by, z0], [bx, by, z1], [ax, ay, z1]], float)])
        for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1])
    ]
    roof = triangulate_surface([np.array([[x, y, z1] for x, y in corners], float)])
    return np.concatenate(walls), roof


def _building_over(polygons, *, height=15.0, ground=lambda x, y: np.zeros(np.shape(x)), **cfg):
    """A 20 x 10 m block with `polygons` -- (shapely polygon, kind) -- under it."""
    from src.buildings import Building, BuildingSet
    from src.passages import PassageArea, cut_passages

    walls, roof = _block(0, 0, 20, 10, 0, height)
    building = Building("NL.IMBAG.Pand.1", walls, roof, 0.0, height, 3, wall_top_nap=height)
    buildings = BuildingSet([building])
    buildings.passages = cut_passages(
        buildings, [PassageArea(p, k) for p, k in polygons], ground, cfg or None
    )
    return building, buildings.passages, buildings


def _signed_volume(triangles):
    t = np.asarray(triangles)
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def _normals(triangles):
    n = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return n / np.linalg.norm(n, axis=1)[:, None]


class TestPassagesUnderBuildings(unittest.TestCase):
    """A road or water at ground level inside a footprint runs under the
    building, so the building gets a tunnel. 3DBAG stands every building on
    the ground over its whole top-view footprint, which put a facade across
    the Catharijnebaan and the end of the Catharijnesingel at Hoog Catharijne."""

    def test_a_road_through_a_building_is_a_lined_tunnel(self):
        import shapely

        building, stats, _ = _building_over([(shapely.box(8, -5, 14, 15), "road")])
        self.assertEqual(stats.passages, 1)
        top = stats.cut[0][2]
        self.assertAlmostEqual(top, 4.5)

        # Nothing of either facade is left across the road below the ceiling.
        walls = building.wall_tris
        low_in_road = [
            t for t in walls
            if t[:, 2].min() < top - 1e-6
            and 8.0 + 1e-6 < t[:, 0].mean() < 14.0 - 1e-6
        ]
        self.assertEqual(low_in_road, [])
        # The lintel over the mouth stays.
        lintel = [t for t in walls if t[:, 2].min() >= top - 1e-6 and 8 < t[:, 0].mean() < 14]
        self.assertTrue(lintel)

        lining = building.passage_tris
        normals = _normals(lining)
        ceiling = lining[normals[:, 2] < -0.99]
        self.assertTrue(np.allclose(ceiling[:, :, 2], top))
        self.assertAlmostEqual(
            float(sum(0.5 * abs(np.cross(t[1] - t[0], t[2] - t[0])[2]) for t in ceiling)), 60.0, places=3
        )
        # A side wall each side, facing into the passage, from the wall base up.
        west = lining[np.isclose(lining[:, :, 0], 8.0).all(axis=1)]
        east = lining[np.isclose(lining[:, :, 0], 14.0).all(axis=1)]
        self.assertTrue((_normals(west)[:, 0] > 0.99).all())
        self.assertTrue((_normals(east)[:, 0] < -0.99).all())
        self.assertAlmostEqual(west[:, :, 2].min(), 0.0)
        self.assertAlmostEqual(west[:, :, 2].max(), top)

        # Still one closed shell, every face outward: the block less the tunnel.
        shell = np.concatenate([building.wall_tris, building.roof_tris, lining])
        self.assertAlmostEqual(_signed_volume(shell), 20 * 10 * 15 - 6 * 10 * top, places=6)

    def test_headroom_follows_what_passes_under(self):
        import shapely

        cases = {"path": 3.0, "water": 3.0, "rail": 6.0, "road": 4.5}
        for kind, clearance in cases.items():
            with self.subTest(kind=kind):
                _, stats, _ = _building_over(
                    [(shapely.box(8, -5, 14, 15), kind)], ground=lambda x, y: np.full(np.shape(x), 1.5)
                )
                self.assertAlmostEqual(stats.cut[0][2], 1.5 + clearance)
        # A road and the footpath beside it are one tunnel, high enough for both.
        _, stats, _ = _building_over([
            (shapely.box(8, -5, 12, 15), "road"), (shapely.box(12, -5, 14, 15), "path"),
        ])
        self.assertEqual(stats.passages, 1)
        self.assertAlmostEqual(stats.cut[0][2], 4.5)

    def test_the_ceiling_stays_a_slab_under_the_roof(self):
        import shapely

        _, stats, _ = _building_over([(shapely.box(8, -5, 14, 15), "road")], height=4.8)
        self.assertAlmostEqual(stats.cut[0][2], 4.8 - 0.5)

    def test_a_building_too_low_to_pass_under_is_left_whole(self):
        import shapely

        building, stats, _ = _building_over([(shapely.box(8, -5, 14, 15), "road")], height=2.5)
        self.assertEqual((stats.passages, stats.too_low), (0, 1))
        self.assertEqual(len(building.passage_tris), 0)
        self.assertEqual(len(building.wall_tris), 8)

    def test_a_pavement_grazing_the_facade_is_no_passage(self):
        """The BGT and the BAG disagree about where a facade is by tens of
        centimetres all over the country; that is not an arcade."""
        import shapely

        building, stats, _ = _building_over([(shapely.box(-5, -3, 25, 0.4), "path")])
        self.assertEqual(stats.passages, 0)
        self.assertEqual(len(building.wall_tris), 8)

    def test_a_dead_end_is_closed_at_its_end_and_the_far_facade_stands(self):
        import shapely

        building, stats, _ = _building_over([(shapely.box(8, -5, 14, 5), "road")])
        lining = building.passage_tris
        end = lining[np.isclose(lining[:, :, 1], 5.0).all(axis=1)]
        self.assertTrue(len(end))
        self.assertTrue((_normals(end)[:, 1] < -0.99).all())
        north = [t for t in building.wall_tris if np.isclose(t[:, 1], 10.0).all()]
        self.assertAlmostEqual(
            float(sum(np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) / 2 for t in north)), 20 * 15, places=6
        )
        shell = np.concatenate([building.wall_tris, building.roof_tris, lining])
        self.assertAlmostEqual(_signed_volume(shell), 20 * 10 * 15 - 6 * 5 * 4.5, places=6)

    def test_an_arcade_opens_the_facade_along_it(self):
        """A pavement two metres in under a cantilevered storey: the facade
        over it comes down to a colonnade's ceiling, and the wall behind is
        lined."""
        import shapely

        building, stats, _ = _building_over([(shapely.box(-5, -3, 25, 2), "path")])
        self.assertEqual(stats.passages, 1)
        south = [t for t in building.wall_tris if np.isclose(t[:, 1], 0.0).all()]
        self.assertGreaterEqual(min(t[:, 2].min() for t in south), 3.0 - 1e-6)
        back = building.passage_tris[np.isclose(building.passage_tris[:, :, 1], 2.0).all(axis=1)]
        self.assertTrue((_normals(back)[:, 1] < -0.99).all())

    def test_what_passes_under_is_read_from_the_bgt(self):
        from src.passages import passage_kind

        self.assertEqual(passage_kind("wegdeel", {"functie": "rijbaan lokale weg", "relatieve_hoogteligging": 0}), "road")
        self.assertEqual(passage_kind("wegdeel", {"functie": "OV-baan"}), "road")
        self.assertEqual(passage_kind("wegdeel", {"functie": "fietspad"}), "path")
        self.assertEqual(passage_kind("wegdeel", {"functie": "voetpad op trap"}), "path")
        self.assertEqual(passage_kind("wegdeel", {"functie": "spoorbaan"}), "rail")
        self.assertEqual(passage_kind("waterdeel", {"type": "waterloop"}), "water")
        # A footbridge runs over the building's ground floor or onto it, and a
        # tunnel under its foundations.
        self.assertIsNone(passage_kind("wegdeel", {"functie": "voetpad", "relatieve_hoogteligging": 1}))
        self.assertIsNone(passage_kind("wegdeel", {"functie": "rijbaan", "relatieve_hoogteligging": -1}))
        self.assertEqual(passage_kind("onbegroeidterreindeel", {"fysiek_voorkomen": "gesloten verharding"}), "paved")
        self.assertEqual(passage_kind("kunstwerkdeel_vlak", {"type": "perron"}), "paved")
        self.assertIsNone(passage_kind("kunstwerkdeel_vlak", {"type": "keermuur"}))
        self.assertIsNone(passage_kind("begroeidterreindeel", {}))

    def test_paving_widens_a_passage_but_makes_none_of_its_own(self):
        """A station hall spans its platforms as well as its tracks; a paved
        yard under a building is no road through it."""
        import shapely

        building, stats, _ = _building_over([(shapely.box(8, -5, 14, 15), "paved")])
        self.assertEqual(stats.passages, 0)
        self.assertEqual(len(building.wall_tris), 8)

        _, stats, _ = _building_over([
            (shapely.box(2, -5, 6, 15), "rail"), (shapely.box(6, -5, 10, 15), "paved"),
            (shapely.box(10, -5, 14, 15), "rail"),
        ], height=20.0)
        self.assertEqual(stats.passages, 1)
        self.assertAlmostEqual(stats.cut[0][1].area, 12 * 10, places=6)
        self.assertAlmostEqual(stats.cut[0][2], 6.0)

    def test_switched_off_leaves_the_buildings_alone(self):
        import shapely

        building, stats, _ = _building_over([(shapely.box(8, -5, 14, 15), "road")], enabled=False)
        self.assertEqual(stats.passages, 0)
        self.assertEqual(len(building.wall_tris), 8)

    def test_the_check_reads_the_cut_back(self):
        """It passes on a cut building, and fails on one left standing."""
        import shapely

        from src.validate import CheckReport, check_passages

        _, _, buildings = _building_over([(shapely.box(8, -5, 14, 15), "road")])
        report = CheckReport()
        check_passages(report, buildings)
        self.assertTrue(report.checks[-1].passed, report.checks[-1].detail)

        walls, roof = _block(0, 0, 20, 10, 0, 15)
        buildings.buildings[0].wall_tris = walls
        report = CheckReport()
        check_passages(report, buildings)
        self.assertFalse(report.checks[-1].passed)

    def test_the_passage_is_saved_beside_the_building(self):
        import shapely

        from src.buildings import save_buildings

        _, _, buildings = _building_over([(shapely.box(8, -5, 14, 15), "road")])
        with tempfile.TemporaryDirectory() as tmp:
            path = save_buildings(buildings, Path(tmp) / "buildings.npz")
            with np.load(path) as data:
                self.assertEqual(len(data["passage_tris"]), len(data["passage_building"]))
                self.assertGreater(len(data["passage_tris"]), 0)
                self.assertTrue((data["passage_building"] == 0).all())

class TestTunnels(unittest.TestCase):
    """A tunnel's mouths are measured; between them its floor is drawn.

    The ground here: a street level of +4 m, a tunnel 100 m long and 10 m
    wide along x, and a cutting in front of each end, its floor at -3 m in
    the west and -2 m in the east, which the survey sees. Over the tunnel the
    survey sees nothing: the roof is a structure.
    """

    WEST, EAST = -3.0, -2.0

    @classmethod
    def _survey(cls, x, y):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        out = np.full(x.shape, 4.0)
        lane = np.abs(y) < 5.0
        west = lane & (x < 0.0)
        east = lane & (x > 100.0)
        # The ramps climb at 4% away from each mouth.
        out[west] = cls.WEST + 0.04 * np.minimum(-x[west], 150.0)
        out[east] = cls.EAST + 0.04 * np.minimum(x[east] - 100.0, 150.0)
        out[lane & (x >= 0.0) & (x <= 100.0)] = np.nan
        return out

    @classmethod
    def _survey_filled(cls, x, y):
        """The survey as the terrain grid has it: the roof filled in."""
        out = cls._survey(x, y)
        return np.where(np.isfinite(out), out, 4.0)

    @staticmethod
    def _ground(x, y):
        return np.full(np.shape(np.atleast_1d(x)), 4.0)

    @staticmethod
    def _tunnel(x0=0.0, x1=100.0, y0=-5.0, y1=5.0):
        import shapely

        return shapely.box(x0, y0, x1, y1)

    def _plan(self, polygons=None, area=(-200.0, -100.0, 300.0, 100.0), **kwargs):
        import shapely

        from src.tunnels import plan_tunnels

        return plan_tunnels(
            polygons if polygons is not None else [self._tunnel()],
            ground=self._ground, survey=self._survey, area=shapely.box(*area), **kwargs,
        )

    def test_the_mouths_are_read_where_the_ground_drops_away(self):
        plan = self._plan()
        self.assertEqual(len(plan), 1)
        floors = sorted(p.floor_nap for p in plan.tunnels[0].portals)
        self.assertEqual(len(floors), 2)
        self.assertAlmostEqual(floors[0], self.WEST, delta=0.15)
        self.assertAlmostEqual(floors[1], self.EAST, delta=0.15)
        # Each mouth is the whole end, not a piece of it.
        for portal in plan.tunnels[0].portals:
            self.assertGreater(portal.length, 8.0)

    def test_the_floor_starts_at_the_measured_mouths(self):
        """The first version started the road at ground level, eight metres
        above the measured ramp running into it."""
        tunnel = self._plan().tunnels[0]
        self.assertAlmostEqual(float(tunnel.floor_at(0.5, 0.0)[0]), self.WEST, delta=0.2)
        self.assertAlmostEqual(float(tunnel.floor_at(99.5, 0.0)[0]), self.EAST, delta=0.2)

    def test_the_floor_never_climbs_before_its_deepest_point(self):
        tunnel = self._plan().tunnels[0]
        x = np.linspace(0.5, 99.5, 100)
        z = tunnel.floor_at(x, np.zeros_like(x))
        deepest = int(np.argmin(z))
        self.assertTrue((np.diff(z[: deepest + 1]) <= 0.02).all())
        self.assertTrue((np.diff(z[deepest:]) >= -0.02).all())

    def test_a_street_beside_a_tunnel_is_not_a_mouth(self):
        """The ground on a tunnel stands higher than the street beside it, but
        only a mouth has room under the roof for a tunnel."""
        survey = self._survey

        def beside(x, y):
            out = survey(x, y)
            y = np.atleast_1d(np.asarray(y, dtype=float))
            x = np.atleast_1d(np.asarray(x, dtype=float))
            street = (y < -5.0) & (y > -20.0) & (x > 30.0) & (x < 70.0)
            return np.where(street, 2.0, out)

        import shapely

        from src.tunnels import plan_tunnels

        plan = plan_tunnels([self._tunnel()], ground=self._ground, survey=beside,
                            area=shapely.box(-200, -100, 300, 100))
        self.assertEqual(len(plan.tunnels[0].portals), 2)

    def test_a_street_round_the_corner_does_not_join_a_mouth(self):
        """Joined round its corner to the street beside the tunnel, the
        Maastunnel's south mouth was 57 m long, and pressed the roof down to
        the cutting floor along the side."""
        survey = self._survey

        def beside(x, y):
            out = survey(x, y)
            x = np.atleast_1d(np.asarray(x, dtype=float))
            y = np.atleast_1d(np.asarray(y, dtype=float))
            street = (y < -5.0) & (y > -20.0) & (x > -10.0) & (x < 40.0)
            return np.where(street, 1.0, out)

        import shapely

        from src.tunnels import plan_tunnels

        plan = plan_tunnels([self._tunnel()], ground=self._ground, survey=beside,
                            area=shapely.box(-200, -100, 300, 100))
        west = [p for p in plan.tunnels[0].portals if p.points[:, 0].mean() < 50.0]
        self.assertEqual(len(west), 1)
        self.assertAlmostEqual(west[0].floor_nap, self.WEST, delta=0.15)
        self.assertLess(float(west[0].points[:, 0].max()), 1.0)

    def test_each_tunnel_has_its_own_profile(self):
        """One axis through every tunnel in the area put the Maastunnel's
        north mouth 18 m down, because an underpass further north was the end
        of "the tunnel"."""
        far = self._tunnel(0.0, 100.0, 60.0, 70.0)
        plan = self._plan([self._tunnel(), far])
        self.assertEqual(len(plan), 2)
        mine = [t for t in plan.tunnels if t.polygon.bounds[1] < 0][0]
        self.assertAlmostEqual(float(mine.floor_at(0.5, 0.0)[0]), self.WEST, delta=0.2)

    def test_the_edge_of_the_area_is_not_a_mouth(self):
        """Cut by the area, a tunnel carries on underground: its floor at the
        cut is no higher than a roof and a clearance under the ground."""
        tunnel = self._plan(area=(-200.0, -100.0, 60.0, 100.0)).tunnels[0]
        self.assertEqual(len(tunnel.portals), 1)
        self.assertLessEqual(float(tunnel.floor_at(59.0, 0.0)[0]), 4.0 - tunnel.cover_m + 0.1)

    def _river_plan(self, length):
        """A tunnel `length` long under a 40 m river in its middle."""
        import shapely

        from src.surfaces import WaterBody
        from src.tunnels import plan_tunnels

        middle = length / 2.0

        def survey(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            y = np.atleast_1d(np.asarray(y, dtype=float))
            out = np.full(x.shape, 4.0)
            lane = np.abs(y) < 5.0
            out[lane & (x < 0.0)] = self.WEST
            out[lane & (x > length)] = self.EAST
            out[(x >= 0.0) & (x <= length) & lane] = np.nan
            out[np.abs(x - middle) < 20.0] = np.nan
            return out

        river = WaterBody(
            [np.array([[middle - 20, -50], [middle + 20, -50], [middle + 20, 50],
                       [middle - 20, 50], [middle - 20, -50]], float)],
            level_nap=0.5, area_m2=4000.0, measured=True,
        )
        plan = plan_tunnels(
            [self._tunnel(0.0, length)], ground=self._ground, survey=survey,
            area=shapely.box(-200, -100, length + 200, 100), water=[river],
        )
        return plan.tunnels[0], middle

    def test_under_water_the_floor_goes_under_the_bed(self):
        from src.tunnels import BANK_DEPTH_M, BANK_SLOPE

        tunnel, middle = self._river_plan(600.0)
        bed = 0.5 - (BANK_DEPTH_M + BANK_SLOPE * 19.5)
        self.assertLessEqual(float(tunnel.floor_at(middle, 0.0)[0]), bed - tunnel.cover_m + 0.1)
        # And no steeper than a road tunnel is built.
        x = np.linspace(0.5, 599.5, 600)
        z = tunnel.floor_at(x, np.zeros_like(x))
        self.assertLess(float(np.abs(np.diff(z) / np.diff(x)).max()), 0.05)

    def test_a_measured_mouth_beats_a_guessed_river_bed(self):
        """Too short to reach the bed at a tunnel's grade: the mouths hold,
        and the floor goes as deep as the grade lets it."""
        tunnel, middle = self._river_plan(100.0)
        self.assertAlmostEqual(float(tunnel.floor_at(0.5, 0.0)[0]), self.WEST, delta=0.2)
        self.assertAlmostEqual(float(tunnel.floor_at(99.5, 0.0)[0]), self.EAST, delta=0.2)
        x = np.linspace(0.5, 99.5, 100)
        z = tunnel.floor_at(x, np.zeros_like(x))
        self.assertLess(float(np.abs(np.diff(z) / np.diff(x)).max()), 0.06)
        self.assertLess(float(z.min()), self.WEST - 1.0)

    def test_the_tube_looks_inward(self):
        import shapely

        from src.tunnels import tunnel_geometry

        tunnel = self._plan().tunnels[0]
        built = tunnel_geometry(tunnel, area=shapely.box(-200, -100, 300, 100), top=self._ground)
        n = np.cross(built.floor[:, 1] - built.floor[:, 0], built.floor[:, 2] - built.floor[:, 0])
        self.assertTrue((n[:, 2] > 0).all())
        tube = built.tube
        n = np.cross(tube[:, 1] - tube[:, 0], tube[:, 2] - tube[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None]
        centre = tube.mean(axis=1)
        # Clear of the mouths, whose caps stand beside the tunnel.
        inside = (centre[:, 0] > 10.0) & (centre[:, 0] < 90.0)
        # The ceiling over the middle looks down, a clearance over the floor.
        ceiling = inside & (n[:, 2] < -0.9)
        self.assertTrue(ceiling.any())
        floor = tunnel.floor_at(centre[ceiling, 0], centre[ceiling, 1])
        np.testing.assert_allclose(centre[ceiling, 2] - floor, tunnel.clearance_m, atol=0.05)
        # The side walls look into the tunnel.
        side = inside & (np.abs(n[:, 2]) < 0.1) & (np.abs(centre[:, 1]) > 4.9)
        self.assertTrue(side.any())
        self.assertTrue((n[side, 1] * centre[side, 1] < 0).all())
        # Nothing closes the mouths below the ceiling.
        mouth = (np.abs(n[:, 0]) > 0.9) & (np.abs(tube[:, :, 0] - 0.0).max(axis=1) < 0.01)
        across = mouth & (np.abs(centre[:, 1]) < 4.5)
        self.assertTrue((tube[across][:, :, 2].min(axis=1) >= self.WEST + tunnel.clearance_m - 0.05).all())

    def _grid(self, x0=-30.0, x1=30.0, y0=-15.0, y1=15.0, step=2.0):
        from types import SimpleNamespace

        xs = np.arange(x0, x1 + 1e-9, step)
        ys = np.arange(y0, y1 + 1e-9, step)
        gx, gy = np.meshgrid(xs, ys)
        z = np.where(gx < 0.0, self._survey(gx.ravel(), gy.ravel()).reshape(gx.shape), 4.0)
        # The ground over the roof, as a height field has it: the step
        # smeared over a cell.
        z = np.where(np.isfinite(z), z, 4.0)
        vertices = np.column_stack([gx.ravel(), gy.ravel(), z.ravel()])
        nx = len(xs)
        loops, sizes = [], []
        for j in range(len(ys) - 1):
            for i in range(nx - 1):
                a = j * nx + i
                loops.extend([a, a + 1, a + nx + 1, a + nx])
                sizes.append(4)
        return SimpleNamespace(
            vertices=vertices, measured_z=vertices[:, 2].copy(),
            face_sizes=np.array(sizes), face_loops=np.array(loops),
            face_kind=np.zeros(len(sizes), dtype=np.int8),
        )

    def test_the_ground_opens_across_a_mouth_and_only_there(self):
        """A height field climbs from the cutting floor onto the roof across
        every mouth; the faces doing that go, and nothing outside does."""
        from src.tunnels import MIN_ROOF_M, mouths, open_mouths

        plan = self._plan()
        west = [m for m in mouths(plan) if m.points[:, 0].mean() < 50.0]
        mesh = self._grid()
        before = len(mesh.face_sizes)
        result = open_mouths(mesh, west, face_arrays=("face_kind",))
        self.assertGreater(result["faces_cut"], 0)
        self.assertEqual(len(mesh.face_sizes), before - result["faces_cut"])
        self.assertEqual(len(mesh.face_kind), len(mesh.face_sizes))
        xy, z = mesh.vertices[:, :2], mesh.vertices[:, 2]
        lane = np.abs(xy[:, 1]) < 4.5
        # In front of the mouth the ground is down at the cutting floor.
        front = lane & (xy[:, 0] >= 0.0) & (xy[:, 0] < 0.1)
        self.assertFalse(front.any() and (z[front] > self.WEST + 0.5).any())
        # Behind it, the ground is up over the ceiling.
        behind = lane & (xy[:, 0] > 0.5) & (xy[:, 0] < 5.0)
        ceiling = self.WEST + plan.tunnels[0].clearance_m + MIN_ROOF_M
        self.assertTrue((z[behind] >= ceiling - 0.3).all())
        # Every face left is wholly on one side of the mouth.
        starts = np.concatenate([[0], np.cumsum(mesh.face_sizes)[:-1]])
        for start, size in zip(starts, mesh.face_sizes):
            face = xy[mesh.face_loops[start:start + size]]
            if (np.abs(face[:, 1]) < 4.5).all():
                self.assertFalse((face[:, 0] < -0.05).any() and (face[:, 0] > 0.05).any())

    def _wide_mouth_ground(self, holes_from=None):
        """The layered ground round the west mouth of a tunnel 16 m wide over
        a 10 m cutting, and its mouth line drawn across the tunnel's whole
        end: at Oldenzaal station the line ran on past the cutting."""
        import shapely

        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.layered import ROAD, GroundArea, build_layered_ground
        from src.tunnels import Mouth, _strip

        axis = np.arange(-40.0, 40.0 + 1e-9, 0.5)
        gx, gy = np.meshgrid(axis, axis)
        heights = self._survey(gx.ravel(), gy.ravel()).reshape(gx.shape)
        heights = np.where(np.isfinite(heights), heights, 4.0).astype(np.float32)
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis, ys=axis, bbox=BBox(-40.0, -40.0, 40.0, 40.0),
            center_z_nap=4.0, nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="t", resolution_m=0.5, measured=heights.copy(),
        )
        tunnel = self._tunnel(0.0, 100.0, -8.0, 8.0)
        line = shapely.LineString([(0.0, -8.0), (0.0, 8.0)])
        points = _strip(np.asarray(line.coords), 1.0)
        mouth = Mouth(line, np.array([-1.0, 0.0]), np.full(len(points), self.WEST), points,
                      4.7, 0.04, tunnel)
        road = GroundArea([_rect_ring(-40.0, -5.0, 0.0, 5.0)], ROAD, "Asfalt")
        holes = holes_from([mouth]) if holes_from is not None else ()
        ground = build_layered_ground(terrain, [road], prefix="T", holes=holes)
        return ground, mouth, holes

    def test_the_layered_ground_is_cut_behind_a_mouth_not_bent_in_front(self):
        """`open_mouths` held everything in front of a mouth's line down to
        the cutting floor, the street beside the cutting with it: four metres
        down beside the underpass at Oldenzaal station. Cut away behind the
        line instead, the street stays where the survey has it, and only the
        road in the cutting is set on the tunnel's floor."""
        import shapely

        from src.tunnels import ON_LINE_M, mouth_holes, open_mouths, seat_mouths

        ground, mouth, holes = self._wide_mouth_ground(mouth_holes)
        self.assertEqual(len(holes), 1)
        mesh = ground.mesh
        seated = seat_mouths(mesh, [mouth], ground_at=self._survey_filled)
        xy, z = mesh.vertices[:, :2], mesh.vertices[:, 2]

        # No ground left in the hole.
        starts = np.concatenate([[0], np.cumsum(mesh.face_sizes)[:-1]])
        middles = np.array([
            xy[mesh.face_loops[s:s + n]].mean(axis=0) for s, n in zip(starts, mesh.face_sizes)
        ])
        inner = holes[0].buffer(-0.3)
        self.assertFalse(shapely.contains_xy(inner, middles[:, 0], middles[:, 1]).any())
        self.assertGreater(ground.stats["holes_faces_left_out"], 0)
        self.assertAlmostEqual(mesh.mouths_m2, holes[0].area, delta=0.5)

        # The street beside the cutting, in front of the line, as surveyed.
        beside = (xy[:, 0] > -6.0) & (xy[:, 0] <= 0.0) & (np.abs(xy[:, 1]) > 6.0) & (np.abs(xy[:, 1]) < 9.0)
        self.assertTrue(beside.any())
        self.assertGreater(float(z[beside].min()), 4.0 - 0.5)
        # The road in the cutting meets the floor on the line, exactly.
        on = (np.abs(xy[:, 0]) <= ON_LINE_M) & (np.abs(xy[:, 1]) < 4.5)
        self.assertTrue(on.any())
        np.testing.assert_allclose(z[on], self.WEST, atol=1e-9)
        self.assertGreater(seated["points_seated"], 0)
        self.assertGreater(seated["points_left"], 0)  # the street on the line

        # The old way, on the same ground uncut, pulls that street down.
        bent, mouth, _ = self._wide_mouth_ground()
        open_mouths(bent.mesh, [mouth], face_arrays=("face_kind",))
        xy, z = bent.mesh.vertices[:, :2], bent.mesh.vertices[:, 2]
        beside = (xy[:, 0] > -6.0) & (xy[:, 0] <= 0.0) & (np.abs(xy[:, 1]) > 6.0) & (np.abs(xy[:, 1]) < 9.0)
        self.assertLess(float(z[beside].min()), 0.0)

    def test_what_crosses_over_a_cut_mouth_stands_on_its_lid(self):
        """A track over an underpass, a street over a tunnel: the ground under
        them is cut away behind the mouth, and they read no height there --
        `rails_follow_terrain` read NaN at Oldenzaal station. The lid is the
        survey, and never lower than a roof over the ceiling."""
        from src.tunnels import MIN_ROOF_M, hole_lid, mouth_holes

        ground, mouth, _ = self._wide_mouth_ground(mouth_holes)
        x, y = np.array([2.0, 2.0, -10.0]), np.array([0.0, 7.0, 0.0])
        before = ground.surface_at(x, y)
        self.assertTrue(np.isnan(before[:2]).all())  # in the hole
        ground.mesh.lid = hole_lid([mouth], ground_at=self._survey_filled)
        after = ground.surface_at(x, y)
        heights = ground.mesh.heights_at(x, y)
        self.assertTrue(np.isfinite(after).all())
        np.testing.assert_allclose(after[:2], 4.0)
        np.testing.assert_allclose(heights[:2], 4.0)
        self.assertEqual(after[2], before[2])  # off the hole, as built
        # Where the survey is lower than the roof, the roof.
        low = hole_lid([mouth], ground_at=lambda x, y: np.full(np.shape(x), -10.0))
        roof = self.WEST + mouth.ceiling_m + MIN_ROOF_M
        np.testing.assert_allclose(low(np.array([2.0]), np.array([0.0])), roof)
        self.assertTrue(np.isnan(low(np.array([-10.0]), np.array([0.0]))).all())

    def test_a_cut_mouth_is_not_a_crack_in_the_ground(self):
        from types import SimpleNamespace

        from src.tunnels import mouth_holes
        from src.validate import CheckReport, check_terrain_mesh

        ground, mouth, _ = self._wide_mouth_ground(mouth_holes)
        ground.mesh.mouths = [mouth.line]
        report = CheckReport()
        check_terrain_mesh(report, SimpleNamespace(mesh=ground.mesh), expect_outlines=False)
        sheet = [c for c in report.checks if c.name == "terrain_is_one_closed_sheet"][0]
        self.assertTrue(sheet.passed, sheet.detail)

    def test_the_grid_over_an_underpass_is_lifted_to_what_stands_on_it(self):
        """The survey sees no ground over an underpass, and the grid filled
        the gap from the cutting floors at its mouths: 3.7 m under the roof at
        Oldenzaal station, through the ceiling. Lifted to the street around it
        before the ground is built; never lowered, not under water, and not
        right at a mouth, where the road in front would read it."""
        import shapely

        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.tunnels import MIN_ROOF_M, lift_over_tunnels

        plan = self._plan()
        tunnel = plan.tunnels[0]
        xs = np.arange(-40.0, 140.0 + 1e-9, 2.0)
        ys = np.arange(-40.0, 40.0 + 1e-9, 2.0)
        gx, gy = np.meshgrid(xs, ys)
        heights = self._survey(gx.ravel(), gy.ravel()).reshape(gx.shape)
        # Filled from the floors either end, as `_fill_holes` does.
        heights = np.where(np.isfinite(heights), heights, 0.0).astype(np.float32)
        heights[(gx == 70.0) & (gy == 0.0)] = 8.0  # higher already: kept
        terrain = TerrainResult(
            heights=heights.copy(), xs=xs, ys=ys, bbox=BBox(-40.0, -40.0, 140.0, 40.0),
            center_z_nap=4.0, nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="t", resolution_m=2.0, measured=heights.copy(),
        )
        wet = shapely.box(39.0, -6.0, 51.0, 6.0)
        stats = lift_over_tunnels(terrain, plan, survey=self._survey, wet=wet)
        self.assertGreater(stats["nodes_lifted"], 0)
        np.testing.assert_array_equal(terrain.heights, terrain.measured)

        def at(x, y):
            return float(terrain.measured[np.flatnonzero(ys == y)[0], np.flatnonzero(xs == x)[0]])

        # The middle, away from the water: the street on either side.
        for x in (10.0, 30.0, 60.0, 90.0):
            self.assertAlmostEqual(at(x, 0.0), 4.0, delta=1e-6)
        self.assertEqual(at(70.0, 0.0), 8.0)
        self.assertEqual(at(44.0, 0.0), 0.0)  # under water
        self.assertEqual(at(0.0, 0.0), 0.0)  # on the mouth line
        self.assertEqual(at(-10.0, 0.0), float(heights[np.flatnonzero(ys == 0.0)[0], 15]))

        # With no survey only the roof holds, and nothing is under it.
        terrain.heights[...] = heights
        terrain.measured[...] = heights
        lift_over_tunnels(terrain, plan)
        inside = shapely.contains_xy(tunnel.polygon, gx, gy) & ~shapely.dwithin(
            shapely.MultiLineString([p.points for p in tunnel.portals]), shapely.points(gx, gy), 2.0,
        )
        roof = tunnel.floor_at(gx[inside], gy[inside]) + tunnel.clearance_m + MIN_ROOF_M
        self.assertTrue((terrain.measured[inside] >= roof.astype(np.float32) - 1e-4).all())
        self.assertLess(float(terrain.measured[inside].min()), 4.0)  # the roof, not the street

    def test_a_railway_over_a_tunnel_keeps_a_deck_over_its_ceiling(self):
        """Under Utrecht Centraal the passages were planned under the highest
        ground around them, which at a station is the platforms, a metre over
        the track: the ceiling came out level with the ballast. A track over
        a tunnel is read along its own centreline, bridged over the gap the
        deck leaves in the survey, and the ceiling stays a deck under it. The
        measured mouths still hold."""
        import shapely

        from src.tunnels import RAIL_DECK_M, plan_tunnels, track_beds

        bed_top = 2.0  # the street round it, the platforms, at +4

        def survey(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            y = np.atleast_1d(np.asarray(y, dtype=float))
            out = self._survey(x, y)
            on_track = (np.abs(x - 50.0) < 2.0) & (np.abs(y) >= 5.0)
            return np.where(on_track, bed_top, out)

        track = shapely.LineString([(50.0, -40.0), (50.0, 40.0)])
        beds = track_beds([(track, 1.95)], survey)
        self.assertEqual(len(beds), 1)
        # Bridged over the tunnel, where the survey saw nothing.
        np.testing.assert_allclose(np.interp(40.0, beds[0].along, beds[0].top), bed_top)

        def plan(**kwargs):
            return plan_tunnels([self._tunnel()], ground=self._ground, survey=survey,
                                area=shapely.box(-200.0, -100.0, 300.0, 100.0), **kwargs)

        before = plan().tunnels[0]
        after = plan(beds=beds).tunnels[0]
        deck = bed_top - RAIL_DECK_M
        self.assertGreater(float(before.floor_at(50.0, 0.0)[0]) + before.clearance_m, deck + 0.5)
        ceiling = float(after.floor_at(50.0, 0.0)[0]) + after.clearance_m
        self.assertLessEqual(ceiling, deck + 0.06)  # the smoothing's allowance
        self.assertGreater(after.stats["under_track_m2"], 0.0)
        self.assertEqual(before.stats["under_track_m2"], 0.0)
        # The mouths are measured, and stay.
        self.assertAlmostEqual(float(after.floor_at(0.5, 0.0)[0]), self.WEST, delta=0.2)
        self.assertAlmostEqual(float(after.floor_at(99.5, 0.0)[0]), self.EAST, delta=0.2)
        # The plan's ceiling is the floor and the headroom.
        from src.tunnels import TunnelPlan

        both = TunnelPlan([after])
        np.testing.assert_allclose(both.ceiling_at([50.0], [0.0]), [ceiling])
        self.assertTrue(np.isnan(both.ceiling_at([50.0], [30.0])).all())

    def test_nothing_pushes_the_ground_into_a_tunnel(self):
        """The platforms push the ground down under the ballast; over a
        tunnel, never through its ceiling. A vertex already below it stays."""
        from src.elevation import TerrainResult, lower_under
        from src.geo import BBox

        axis = np.arange(0.0, 20.0 + 1e-9, 2.0)
        heights = np.full((len(axis), len(axis)), 4.0, dtype=np.float32)
        heights[5, 6] = 2.0  # (12, 10): already low
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis, ys=axis, bbox=BBox(0.0, 0.0, 20.0, 20.0),
            center_z_nap=4.0, nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="t", resolution_m=2.0, measured=heights.copy(),
        )

        def keep_above(x, y):  # a tunnel's ceiling under x < 15
            return np.where(np.asarray(x) < 15.0, 2.5, np.nan)

        points = np.array([[10.0, 10.0, 1.0], [12.0, 10.0, 1.0], [18.0, 10.0, 1.0]])
        stats = lower_under(terrain, points, clearance_m=0.0, record=False, keep_above=keep_above)
        z = terrain.heights
        self.assertAlmostEqual(float(z[5, 5]), 2.5, places=5)  # (10, 10): held up
        self.assertAlmostEqual(float(z[5, 6]), 2.0, places=5)  # stayed, not raised
        self.assertAlmostEqual(float(z[5, 9]), 1.0, places=5)  # (18, 10): no tunnel
        self.assertGreater(stats["held_up"], 0)
        # Without one, as before.
        terrain.heights = heights.copy()
        free = lower_under(terrain, points, clearance_m=0.0, record=False)
        self.assertAlmostEqual(float(terrain.heights[5, 5]), 1.0, places=5)
        self.assertNotIn("held_up", free)

    def test_no_apron_over_ground_that_was_cut(self):
        """Left as surveyed, the road in front of a mouth is the ground's own;
        an apron over it would fight it."""
        import shapely

        from src.tunnels import tunnel_geometry

        tunnel = self._plan().tunnels[0]
        area = shapely.box(-200, -100, 300, 100)
        with_apron = tunnel_geometry(tunnel, area=area, top=self._ground)
        without = tunnel_geometry(tunnel, area=area, top=self._ground, apron=False)
        self.assertTrue((with_apron.floor[:, :, 0] < -1.0).any())
        self.assertFalse((without.floor[:, :, 0] < -0.5).any())
        # The headwall, cap and wing walls stay.
        self.assertEqual(len(with_apron.tube), len(without.tube))

    def test_track_below_ground_runs_on_the_tunnel_floor(self):
        from src.rails import KIND_METRO, RailLine, RailSet, build_track_geometry

        tunnel = self._plan().tunnels[0]
        rails = RailSet()
        rails.lines = [RailLine(np.array([[10.0, 0.0], [90.0, 0.0]]), KIND_METRO, -1)]
        build_track_geometry(rails, self._ground, tunnel_floor=tunnel.floor_at)
        self.assertTrue(len(rails.rail_tris))
        top = rails.rail_tris[:, :, 2].max()
        self.assertLess(top, 4.0 - tunnel.clearance_m)

    def test_the_old_profile_settings_say_what_replaced_them(self):
        from src.config import _retired_keys

        warnings = _retired_keys({"structures": {"tunnel_depth_m": 18.0, "tunnel_ramp_m": 350.0}})
        self.assertEqual(len(warnings), 2)


class TestBridgeApproaches(unittest.TestCase):
    """The street up to a canal bridge is the street, not a slope to the canal.

    AHN files a bridge's ramps with the bridge: the bare earth has a hole a few
    metres into each street, and the hole, filled in from all round, sloped
    each street down toward the canal right where it met the deck.
    """

    @staticmethod
    def _street(x, y):
        return np.where(x < 50.0, 3.4, 3.1)

    def _run(self):
        from types import SimpleNamespace

        import rasterio
        import shapely
        from rasterio.transform import from_origin

        from src.structures import fill_approaches
        from src.surfaces import WaterBody

        # A canal running north, x 45..55; a deck across it, x 44..56.
        canal = WaterBody(rings=[_rect_ring(45.0, 0.0, 55.0, 100.0)], level_nap=0.5,
                          area_m2=1000.0, measured=True)
        deck = shapely.box(44.0, 46.0, 56.0, 54.0)

        def hole(x, y):
            ramp = ((x >= 40.0) & (x < 44.0)) | ((x > 56.0) & (x <= 60.0))
            approach = ramp & (y >= 46.0) & (y <= 54.0)
            # A hole somewhere else in the street, not by a bridge.
            elsewhere = (x >= 30.0) & (x < 35.0) & (y >= 70.0) & (y < 75.0)
            return approach | elsewhere | ((x >= 44.0) & (x <= 56.0))

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tif = Path(tmp.name) / "dtm.tif"
        centres = 0.25 + 0.5 * np.arange(200)
        cx, cy = np.meshgrid(centres, 100.0 - centres)
        band = np.where(hole(cx, cy), np.nan, self._street(cx, cy)).astype(np.float32)
        with rasterio.open(
            tif, "w", driver="GTiff", width=200, height=200, count=1,
            dtype="float32", transform=from_origin(0.0, 100.0, 0.5, 0.5),
        ) as dataset:
            dataset.write(band[None])

        xs = ys = np.arange(101, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        # The hole as the fill left it: sunk toward the canal.
        heights = np.where(hole(gx, gy), 1.5, self._street(gx, gy))
        terrain = SimpleNamespace(xs=xs, ys=ys, heights=heights, measured=heights.copy(),
                                  geotiff_path=tif)
        filled = fill_approaches(terrain, [(deck, (0.0, 1.0))], water=[canal])
        return terrain, filled

    def test_the_street_before_a_deck_is_at_street_height(self):
        terrain, filled = self._run()
        self.assertGreater(filled, 0)
        for grid in (terrain.heights, terrain.measured):
            # [iy, ix]: the west street at 3.4, the east one at 3.1.
            self.assertAlmostEqual(grid[50, 41], 3.4, places=4)
            self.assertAlmostEqual(grid[47, 43], 3.4, places=4)
            self.assertAlmostEqual(grid[50, 59], 3.1, places=4)
            self.assertAlmostEqual(grid[53, 57], 3.1, places=4)

    def test_the_street_reaches_the_deck_at_its_height(self):
        """The ground between two nodes is read off both: with the node
        across the deck's end at the canal's bed, the street still sloped
        down to the deck's edge. That node is the abutment."""
        from src.elevation import _bilinear_on_grid

        terrain, _ = self._run()
        self.assertAlmostEqual(terrain.heights[50, 45], 3.4, places=4)
        self.assertAlmostEqual(terrain.heights[50, 55], 3.1, places=4)
        edge = _bilinear_on_grid(terrain.measured, terrain.xs, terrain.ys,
                                 np.array([44.0, 43.5, 56.0, 56.5]), np.full(4, 50.0))
        np.testing.assert_allclose(edge, [3.4, 3.4, 3.1, 3.1], atol=1e-4)

    def test_only_the_ramps_are_filled(self):
        terrain, _ = self._run()
        # Under the deck and in the canal: the ground under the bridge's own.
        self.assertAlmostEqual(terrain.heights[50, 50], 1.5)
        self.assertAlmostEqual(terrain.heights[50, 46], 1.5)
        self.assertAlmostEqual(terrain.heights[50, 54], 1.5)
        self.assertAlmostEqual(terrain.heights[20, 50], 1.5)
        # A hole away from any bridge is the fill's to close.
        self.assertAlmostEqual(terrain.heights[72, 32], 1.5)


class TestDeckSlab(unittest.TestCase):
    """A deck is a slab, not a sheet: from the water and from a road under a
    viaduct a bridge is mostly its edge and its underside."""

    class _Flat:
        @staticmethod
        def sample(x, y):
            return np.zeros(np.shape(np.atleast_1d(x)))

    @staticmethod
    def _deck(x0, x1, y0=0.0, y1=10.0):
        return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}

    def _build(self, decks, cfg=None, piers=()):
        import tempfile
        from types import SimpleNamespace
        from unittest import mock

        import src.structures as structures
        from src.geo import BBox

        rows = [
            {"geometry": self._deck(*d[:2]), "properties": {"type_overbruggingsdeel": "dek", "relatieve_hoogteligging": 1}}
            for d in decks
        ] + [
            {"geometry": self._deck(*p), "properties": {"type_overbruggingsdeel": "pijler", "relatieve_hoogteligging": 1}}
            for p in piers
        ]
        heights = [(d[0], d[1], d[2]) for d in decks]

        def dsm(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            out = np.full(x.shape, np.nan)
            for x0, x1, z in heights:
                out[(x >= x0) & (x <= x1)] = z
            return out

        def fetch(collection, _bbox, **_kwargs):
            return (rows if collection == "overbruggingsdeel" else []), SimpleNamespace(summary=lambda: "")

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(structures, "fetch_current", fetch):
            built = structures.build_structures(
                BBox(-50.0, -50.0, 150.0, 150.0), Path(tmp),
                structures_cfg={"tunnels": False, "railings": False, **(cfg or {})},
                terrain=self._Flat(), dsm_sampler=dsm,
            )
        return built

    @staticmethod
    def _normals(tris):
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        return n / np.linalg.norm(n, axis=1)[:, None]

    def test_a_deck_has_a_top_an_underside_and_sides(self):
        from src.structures import KIND_DECK

        built = self._build([(0.0, 20.0, 4.0)], {"deck_thickness_m": 0.8})
        deck = built.tris[built.tri_kind == KIND_DECK]
        self.assertAlmostEqual(float(deck[:, :, 2].max()), 4.05, places=6)
        self.assertAlmostEqual(float(deck[:, :, 2].min()), 3.25, places=6)
        n = self._normals(deck)
        up, down = n[:, 2] > 0.9, n[:, 2] < -0.9
        self.assertTrue(up.any() and down.any())
        # The top faces up at the top, the underside down at the bottom.
        self.assertTrue(np.allclose(deck[up][:, :, 2], 4.05))
        self.assertTrue(np.allclose(deck[down][:, :, 2], 3.25))
        # Every side looks away from the middle of the deck.
        side = ~(up | down)
        centre = deck[side].mean(axis=1)[:, :2] - [10.0, 5.0]
        self.assertTrue((np.einsum("ij,ij->i", n[side][:, :2], centre) > 0).all())

    def test_the_slab_is_closed(self):
        """Every edge belongs to two faces: no slot to see into the deck."""
        from collections import Counter

        from src.structures import KIND_DECK

        built = self._build([(0.0, 20.0, 4.0)], {"deck_thickness_m": 0.8})
        deck = np.round(built.tris[built.tri_kind == KIND_DECK], 6)
        edges = Counter()
        for tri in deck:
            for a, b in ((0, 1), (1, 2), (2, 0)):
                edges[tuple(sorted((tuple(tri[a]), tuple(tri[b]))))] += 1
        # A quad side is split along its diagonal, which the top and bottom
        # do not share; every outline edge is counted exactly twice.
        self.assertTrue(all(count == 2 for count in edges.values()))

    def test_two_level_parts_have_no_wall_between_them(self):
        from src.structures import KIND_DECK

        built = self._build([(0.0, 20.0, 4.0), (20.0, 40.0, 4.0)])
        deck = built.tris[built.tri_kind == KIND_DECK]
        vertical = np.abs(self._normals(deck)[:, 2]) < 0.1
        on_seam = np.all(np.abs(deck[:, :, 0] - 20.0) < 1e-6, axis=1)
        self.assertFalse((vertical & on_seam).any())

    def test_a_step_between_two_parts_is_drawn(self):
        from src.structures import KIND_DECK

        built = self._build([(0.0, 20.0, 4.0), (20.0, 40.0, 5.0)])
        deck = built.tris[built.tri_kind == KIND_DECK]
        vertical = np.abs(self._normals(deck)[:, 2]) < 0.1
        on_seam = np.all(np.abs(deck[:, :, 0] - 20.0) < 1e-6, axis=1)
        self.assertTrue((vertical & on_seam).any())

    def test_a_pier_holds_up_the_underside(self):
        from src.structures import KIND_PIER

        built = self._build([(0.0, 20.0, 4.0)], {"deck_thickness_m": 0.8}, piers=[(8.0, 12.0, 4.0, 6.0)])
        pier = built.tris[built.tri_kind == KIND_PIER]
        self.assertAlmostEqual(float(pier[:, :, 2].max()), 4.05 - 0.8 + 0.05, places=6)

    def test_no_thickness_is_the_old_sheet(self):
        from src.structures import KIND_DECK

        built = self._build([(0.0, 20.0, 4.0)], {"deck_thickness_m": 0.0})
        deck = built.tris[built.tri_kind == KIND_DECK]
        self.assertTrue(np.allclose(deck[:, :, 2], 4.05))
        self.assertTrue((self._normals(deck)[:, 2] > 0.9).all())

    def test_the_check_reads_the_top_not_the_underside(self):
        """An abutment's underside is in the ground by design."""
        from src.validate import CheckReport, check_structures

        built = self._build([(0.0, 20.0, 0.2)], {"deck_thickness_m": 1.5})
        report = CheckReport()
        check_structures(report, built, self._Flat())
        result = {c.name: c for c in report.checks}["decks_above_the_ground_they_cross"]
        self.assertTrue(result.passed, result.detail)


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


def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float)


def _street_fixture(*, with_network=True):
    """A T-junction: a main street running east, a side street going north.

    Carriageways 6 m wide with a 2 m footway either side, the main street's
    north footway broken where the side street joins. Centrelines as NWB
    gives them: one section per stretch between junctions, junction ids shared
    where they meet.
    """
    from src.nwb import Centreline, Network
    from src.surfaces import CLASS_FOOTPATH, CLASS_ROAD, RoadPart

    parts = [
        RoadPart([_rect(0, -3, 60, 3)], CLASS_ROAD, 0),
        RoadPart([_rect(0, -5, 60, -3)], CLASS_FOOTPATH, 0),
        RoadPart([_rect(0, 3, 25, 5)], CLASS_FOOTPATH, 0),
        RoadPart([_rect(35, 3, 60, 5)], CLASS_FOOTPATH, 0),
        RoadPart([_rect(27, 3, 33, 40)], CLASS_ROAD, 0),
        RoadPart([_rect(25, 5, 27, 40)], CLASS_FOOTPATH, 0),
        RoadPart([_rect(33, 5, 35, 40)], CLASS_FOOTPATH, 0),
        # The corners where the footways meet.
        RoadPart([_rect(25, 3, 27, 5)], CLASS_FOOTPATH, 0),
        RoadPart([_rect(33, 3, 35, 5)], CLASS_FOOTPATH, 0),
    ]
    lines = []
    if with_network:
        lines = [
            Centreline(np.array([[-5.0, 0.0], [30.0, 0.0]]), 1, 1, 2, "Hoofdstraat", "RB"),
            Centreline(np.array([[30.0, 0.0], [65.0, 0.0]]), 2, 2, 3, "Hoofdstraat", "RB"),
            Centreline(np.array([[30.0, 0.0], [30.0, 45.0]]), 3, 2, 4, "Zijstraat", "RB"),
        ]
    return parts, Network(lines=lines)


def _build_street(**kwargs):
    from src.roads import build_road_mesh

    parts, network = _street_fixture(with_network=kwargs.pop("with_network", True))
    ground = kwargs.pop("ground", lambda x, y: np.full(np.shape(x), 2.0))
    return parts, build_road_mesh(parts, network, ground=ground, **kwargs)


class TestRoadLadders(unittest.TestCase):
    """The roads are meshed so an editor can work with them.

    What that means, concretely, and what each test pins down: no vertex in
    the middle of a surface; every street a ladder of quads whose rungs run
    kerb to kerb across the whole street; junctions as patches of their own;
    a real kerb where a footway meets the carriageway; and the outline the
    BGT surveyed, not an approximation of it.
    """

    @classmethod
    def setUpClass(cls):
        cls.parts, cls.mesh = _build_street(lift_m=0.03, kerb_m=0.10)

    def _surface_faces(self, mesh=None):
        from src.roads import SURFACE

        mesh = mesh or self.mesh
        return [i for i in range(len(mesh)) if mesh.face_kind[i] == SURFACE]

    def test_no_vertex_lies_inside_a_surface(self):
        import shapely

        edges = shapely.union_all(
            [shapely.Polygon(p.rings[0]).boundary for p in self.parts]
        )
        used = np.unique(np.concatenate([self.mesh.face(i) for i in self._surface_faces()]))
        off = shapely.distance(shapely.points(self.mesh.vertices[used, :2]), edges)
        self.assertLess(float(off.max()), 1e-6, "a vertex sits in the middle of a surface")

    def test_streets_are_ladders_of_quads(self):
        streets = [
            i for i in self._surface_faces()
            if self.mesh.object_names[self.mesh.face_object[i]].startswith("Road_")
        ]
        self.assertGreater(len(streets), 30)
        sizes = self.mesh.face_sizes[streets]
        self.assertTrue((sizes == 4).all(), f"street faces of {sorted(set(sizes))} corners")

    def test_every_rung_runs_kerb_to_kerb_across_the_whole_street(self):
        """A cut across the carriageway carries on through both footways, so a
        cross-section is one edge loop rather than three that do not meet."""
        v = self.mesh.vertices
        main = [
            i for i in self._surface_faces()
            if self.mesh.object_names[self.mesh.face_object[i]] == "Road_Hoofdstraat"
        ]
        rungs = sorted({round(float(x), 3) for i in main for x in v[self.mesh.face(i), 0]})
        # Away from the side street, where the north footway is unbroken.
        checked = 0
        for x in rungs:
            if 22.0 < x < 38.0:
                continue
            ys = {round(float(y), 3) for xx, y in v[:, :2] if abs(xx - x) < 1e-6}
            for edge in (-5.0, -3.0, 3.0, 5.0):
                self.assertIn(edge, ys, f"the rung at x={x} stops short of y={edge}")
            checked += 1
        self.assertGreater(checked, 10)
        gaps = np.diff([x for x in rungs if x < 22.0])
        self.assertLessEqual(float(gaps.max()), 3.0 + 1e-6, "rungs further apart than asked")

    def test_the_junction_is_a_patch_of_its_own(self):
        names = set(self.mesh.object_names)
        self.assertIn("Road_Hoofdstraat", names)
        self.assertIn("Road_Zijstraat", names)
        junctions = [n for n in names if n.startswith("Junction_")]
        self.assertEqual(len(junctions), 1, names)
        self.assertIn("Hoofdstraat_x_Zijstraat", junctions[0])
        # It is where the streets meet.
        index = self.mesh.object_names.index(junctions[0])
        faces = [i for i in self._surface_faces() if self.mesh.face_object[i] == index]
        centre = np.vstack([self.mesh.vertices[self.mesh.face(i)] for i in faces])[:, :2].mean(axis=0)
        self.assertLess(float(np.hypot(*(centre - [30.0, 0.0]))), 6.0)

    def test_the_footway_stands_on_a_kerb(self):
        from src.roads import KERB
        from src.surfaces import CLASS_FOOTPATH, CLASS_ROAD

        v = self.mesh.vertices
        for i in self._surface_faces():
            z = v[self.mesh.face(i), 2]
            want = 2.0 + 0.03 + (0.10 if self.mesh.face_class[i] == CLASS_FOOTPATH else 0.0)
            np.testing.assert_allclose(z, want, atol=1e-9)
            self.assertIn(self.mesh.face_class[i], (CLASS_FOOTPATH, CLASS_ROAD))
        kerbs = [i for i in range(len(self.mesh)) if self.mesh.face_kind[i] == KERB]
        length = sum(
            float(np.hypot(*(v[self.mesh.face(i)][1, :2] - v[self.mesh.face(i)][0, :2])))
            for i in kerbs
        )
        # Both sides of the main street, less the side street's mouth, plus
        # both sides of the side street.
        self.assertGreater(length, 2 * 60 - 6 + 2 * 35 - 10)
        # Welded to the faces it joins: its bottom edge is the carriageway's
        # own vertices, its top the footway's.
        tops = {int(k) for i in kerbs for k in self.mesh.face(i)[2:]}
        bottoms = {int(k) for i in kerbs for k in self.mesh.face(i)[:2]}
        surface = {int(k) for i in self._surface_faces() for k in self.mesh.face(i)}
        self.assertTrue(tops <= surface and bottoms <= surface)

    def test_a_kerb_faces_the_carriageway(self):
        """Wound so its normal points at the lower side, or it is invisible
        from the road with backface culling on."""
        from src.roads import KERB

        v = self.mesh.vertices
        for i in [i for i in range(len(self.mesh)) if self.mesh.face_kind[i] == KERB][:40]:
            a, b, c = v[self.mesh.face(i)[:3]]
            normal = np.cross(b - a, c - b)
            mid = (a + b) / 2
            # The carriageway side of a main-street kerb is towards y = 0; of a
            # side-street kerb towards x = 30.
            towards = np.array([30.0, 0.0]) - mid[:2] if mid[1] > 4.5 else np.array([0.0, -mid[1]])
            self.assertGreater(float(normal[:2] @ towards), 0.0)

    def test_the_outline_is_the_surveyed_one(self):
        import shapely

        tris, _ = self.mesh.triangles()
        u = tris[:, 1, :2] - tris[:, 0, :2]
        w = tris[:, 2, :2] - tris[:, 0, :2]
        area = 0.5 * np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]).sum()
        want = shapely.union_all([shapely.Polygon(p.rings[0]) for p in self.parts]).area
        self.assertAlmostEqual(area, want, delta=0.005 * want)

    def test_the_network_edge_has_a_skirt(self):
        from src.roads import SKIRT

        v = self.mesh.vertices
        skirts = [i for i in range(len(self.mesh)) if self.mesh.face_kind[i] == SKIRT]
        self.assertGreater(len(skirts), 20)
        for i in skirts[:20]:
            z = v[self.mesh.face(i), 2]
            self.assertGreater(float(z.max() - z.min()), 0.3)

    def test_road_uvs_run_across_and_along_the_street(self):
        index = self.mesh.object_names.index("Road_Hoofdstraat")
        starts = self.mesh.loop_starts
        across, along = [], []
        for i in self._surface_faces():
            if self.mesh.face_object[i] != index:
                continue
            uv = self.mesh.loop_uv[starts[i] : starts[i] + self.mesh.face_sizes[i]]
            across.extend(uv[:, 0])
            along.extend(uv[:, 1])
        self.assertAlmostEqual(min(across), -5.0, places=3)
        self.assertAlmostEqual(max(across), 5.0, places=3)
        self.assertGreater(max(along) - min(along), 20.0)

    def test_without_centrelines_the_road_draws_its_own(self):
        """Private lanes and park paths are not in NWB. They are cut along a
        centreline drawn down their own middle instead of left whole."""
        _, mesh = _build_street(with_network=False)
        self.assertGreater(mesh.stats["drawn_centrelines"], 0)
        self.assertGreater(mesh.stats["quad_share"], 0.6)
        self.assertTrue(any(n.startswith("Lanes_") for n in mesh.object_names))

    def test_no_roads_is_an_empty_mesh(self):
        from src.nwb import Network
        from src.roads import build_road_mesh

        mesh = build_road_mesh([], Network(), ground=lambda x, y: np.zeros(np.shape(x)))
        self.assertEqual(len(mesh), 0)
        self.assertEqual(mesh.triangles()[0].shape, (0, 3, 3))

    def test_saved_without_pickles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.npz"
            np.savez(path, **self.mesh.to_npz_fields())
            with np.load(path) as data:
                for key in data.files:
                    self.assertNotEqual(data[key].dtype, object, key)
                self.assertIn("Road_Hoofdstraat", [str(n) for n in data["road_object_names"]])


def _ladder(parts, lines):
    from src.nwb import Network
    from src.roads import build_road_mesh

    return build_road_mesh(
        parts, Network(lines=lines),
        ground=lambda x, y: np.full(np.shape(x), 2.0), lift_m=0.03, kerb_m=0.10,
    )


def _off_the_kerbs(mesh, parts):
    """How far the furthest surface vertex is from every surveyed edge."""
    import shapely

    from src.roads import SURFACE

    edges = shapely.union_all(
        [shapely.Polygon(p.rings[0], p.rings[1:]).boundary for p in parts]
    )
    used = np.unique(np.concatenate(
        [mesh.face(i) for i in range(len(mesh)) if mesh.face_kind[i] == SURFACE]
    ))
    return float(shapely.distance(shapely.points(mesh.vertices[used, :2]), edges).max())


def _street_faces(mesh, prefix="Road_"):
    from src.roads import SURFACE

    return [
        i for i in range(len(mesh))
        if mesh.face_kind[i] == SURFACE
        and mesh.object_names[mesh.face_object[i]].startswith(prefix)
    ]


class TestRoadLadderCases(unittest.TestCase):
    """The shapes a real street throws at the cutter, one at a time."""

    @staticmethod
    def _line(points, ident, a, b, name):
        from src.nwb import Centreline

        return Centreline(np.asarray(points, dtype=float), ident, a, b, name, "RB")

    def test_a_street_does_not_cut_across_its_neighbour(self):
        """Two streets side by side, footways touching. Each street's rungs
        stop at its own edge; otherwise both sets land on both streets and
        every face is cut twice."""
        from src.surfaces import CLASS_FOOTPATH, CLASS_ROAD, RoadPart

        parts = [
            RoadPart([_rect(0, -3, 60, 3)], CLASS_ROAD, 0),
            RoadPart([_rect(0, -5, 60, -3)], CLASS_FOOTPATH, 0),
            RoadPart([_rect(0, 3, 60, 5)], CLASS_FOOTPATH, 0),
            # The second street is a metre shorter at each end, so its
            # kerb corners -- and the stations at them -- fall elsewhere.
            # Sixty centimetres of verge between the footways keeps every
            # corner nearer its own street's centreline than the other's.
            RoadPart([_rect(1, 5.6, 59, 8)], CLASS_FOOTPATH, 0),
            RoadPart([_rect(1, 8, 59, 14)], CLASS_ROAD, 0),
            RoadPart([_rect(1, 14, 59, 16)], CLASS_FOOTPATH, 0),
        ]
        mesh = _ladder(parts, [
            self._line([[-5, 0], [65, 0]], 1, 1, 2, "Zuid"),
            self._line([[-5, 11], [65, 11]], 2, 3, 4, "Noord"),
        ])
        v = mesh.vertices
        far = {round(float(x), 3) for x, y in v[:, :2] if abs(y - 16.0) < 1e-6}
        near = {round(float(x), 3) for x, y in v[:, :2] if abs(y + 5.0) < 1e-6}
        # Each outer kerb carries its own street's rungs and no more: about
        # one every 3 m, not the two streets' sets interleaved.
        self.assertLessEqual(len(far), 60 / 3.0 + 4)
        self.assertLessEqual(len(near), 60 / 3.0 + 4)
        self.assertNotEqual(far, near)

    def test_a_footway_beyond_a_verge_is_cut_with_the_street(self):
        from src.surfaces import CLASS_FOOTPATH, CLASS_ROAD, RoadPart

        parts = [
            RoadPart([_rect(0, -3, 60, 3)], CLASS_ROAD, 0),
            # Two metres of grass, then the footway.
            RoadPart([_rect(0, 5, 60, 7)], CLASS_FOOTPATH, 0),
        ]
        mesh = _ladder(parts, [self._line([[-5, 0], [65, 0]], 1, 1, 2, "Laan")])
        footway = [
            i for i in _street_faces(mesh)
            if mesh.face_class[i] == CLASS_FOOTPATH
        ]
        self.assertGreater(len(footway), 15, "the footway past the verge was left whole")
        self.assertTrue((mesh.face_sizes[footway] == 4).all())

    def test_a_slightly_wavy_kerb_still_gives_quads(self):
        """The survey wobbles: a kerb vertex every metre and a half, eight
        centimetres off the line. Kept, every one turns a quad into a
        pentagon; straightened, the kerb moves by less than ten centimetres."""
        from src.surfaces import CLASS_ROAD, RoadPart

        xs = np.arange(0.0, 60.01, 1.5)
        wobble = 3.0 + 0.08 * (np.arange(len(xs)) % 2)
        ring = np.vstack([[[0.0, -3.0], [60.0, -3.0]], np.column_stack([xs, wobble])[::-1],
                          [[0.0, -3.0]]])
        parts = [RoadPart([ring], CLASS_ROAD, 0)]
        mesh = _ladder(parts, [self._line([[-5, 0], [65, 0]], 1, 1, 2, "Kade")])
        faces = _street_faces(mesh)
        self.assertGreater(len(faces), 15)
        self.assertGreater(float((mesh.face_sizes[faces] == 4).mean()), 0.9)
        self.assertLess(_off_the_kerbs(mesh, parts), 0.25 + 1e-6)

    def test_a_parking_bay_corner_gets_a_rung(self):
        """A kerb corner is a vertex that cannot be straightened away, so a
        rung has to pass through it or the face beside it is a pentagon."""
        from src.surfaces import CLASS_FOOTPATH, CLASS_PARKING, CLASS_ROAD, RoadPart

        parts = [
            RoadPart([_rect(0, -3, 60, 3)], CLASS_ROAD, 0),
            # A bay cut into the footway, from x = 20.5 to 31.3.
            RoadPart([_rect(20.5, 3, 31.3, 5)], CLASS_PARKING, 0),
            RoadPart([np.array([[0, 3], [20.5, 3], [20.5, 5], [31.3, 5], [31.3, 3],
                                [60, 3], [60, 7], [0, 7], [0, 3]], dtype=float)],
                     CLASS_FOOTPATH, 0),
        ]
        mesh = _ladder(parts, [self._line([[-5, 0], [65, 0]], 1, 1, 2, "Singel")])
        faces = _street_faces(mesh)
        # Where the bay's back kerb meets a rung the footway face beside it
        # has that point on its straight side: a T, which no cut can avoid.
        # Every face still has four corners.
        corners = []
        for i in faces:
            ring = mesh.vertices[mesh.face(i)][:, :2]
            before = ring - np.roll(ring, 1, axis=0)
            after = np.roll(ring, -1, axis=0) - ring
            cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
            scale = np.hypot(*before.T) * np.hypot(*after.T)
            corners.append(int((np.abs(cross) > 0.02 * scale).sum()))
        self.assertEqual(set(corners), {4}, f"faces of {sorted(set(corners))} corners")
        rungs = {round(float(x), 3) for x, y in mesh.vertices[:, :2] if abs(y + 3.0) < 1e-6}
        self.assertIn(20.5, rungs)
        self.assertIn(31.3, rungs)

    def test_rungs_round_a_bend_never_cross(self):
        """On the inside of a sharp bend the cross-sections converge, and two
        that cross put a vertex in the middle of the carriageway."""
        import shapely

        from src.surfaces import CLASS_ROAD, RoadPart

        bend = shapely.union_all([
            shapely.Polygon(_rect(0, -3, 33, 3)), shapely.Polygon(_rect(27, -3, 33, 40)),
        ])
        ring = np.asarray(bend.exterior.coords)
        parts = [RoadPart([ring], CLASS_ROAD, 0)]
        mesh = _ladder(parts, [self._line([[-5, 0], [30, 0], [30, 45]], 1, 1, 2, "Bocht")])
        self.assertLess(_off_the_kerbs(mesh, parts), 1e-6, "a vertex inside the carriageway")

    def test_rungs_of_a_narrow_fork_never_cross(self):
        """Where a road forks at a narrow angle the two branches share one
        carriageway for a while, and each branch's rungs run across both.
        Kept together, they cross in the middle of the road."""
        import shapely

        from src.surfaces import CLASS_ROAD, RoadPart

        a = np.radians(15.0)
        stem, left, right = [[-30, 0], [0, 0]], [[0, 0], [50 * np.cos(a), 50 * np.sin(a)]], \
            [[0, 0], [50 * np.cos(a), -50 * np.sin(a)]]
        road = shapely.union_all([
            shapely.LineString(c).buffer(3.0, cap_style="flat") for c in (stem, left, right)
        ]).intersection(shapely.box(-25, -40, 45, 40))
        parts = [RoadPart([np.asarray(road.exterior.coords)], CLASS_ROAD, 0)]
        mesh = _ladder(parts, [
            self._line([[-35, 0], [0, 0]], 1, 9, 1, "Stam"),
            self._line([[0, 0], [60 * np.cos(a), 60 * np.sin(a)]], 2, 1, 7, "Links"),
            self._line([[0, 0], [60 * np.cos(a), -60 * np.sin(a)]], 3, 1, 8, "Rechts"),
        ])
        self.assertLess(_off_the_kerbs(mesh, parts), 1e-6, "a vertex inside the carriageway")

    def test_a_lamp_post_under_a_bridge_stands_on_the_quay(self):
        from src.geo import BBox
        from src.nwb import Network
        from src.roads import build_road_mesh, road_top
        from src.surfaces import CLASS_ROAD, RoadPart

        mesh = build_road_mesh(
            [RoadPart([_rect(0, 0, 20, 10)], CLASS_ROAD, 1),
             RoadPart([_rect(0, 20, 20, 30)], CLASS_ROAD, 0)],
            Network(), ground=lambda x, y: np.zeros(np.shape(x)),
            deck_sampler=lambda x, y: np.full(np.shape(x), 8.0),
        )
        top = road_top(mesh, BBox(-5, -5, 25, 35))
        under, beside = top(np.array([10.0, 10.0]), np.array([5.0, 25.0]))
        self.assertTrue(np.isnan(under), "the deck counted as the ground under it")
        self.assertAlmostEqual(float(beside), 0.03, places=3)


class TestRoadHeights(unittest.TestCase):
    """Roads on bridges ride their deck; paths over water stay above it."""

    @staticmethod
    def _deck_part(level):
        from src.surfaces import CLASS_ROAD, RoadPart

        return RoadPart([_rect(0, 0, 20, 10)], CLASS_ROAD, level)

    def _build(self, part, ground, deck):
        from src.nwb import Network
        from src.roads import build_road_mesh

        return build_road_mesh([part], Network(), ground=ground, lift_m=0.06, deck_sampler=deck)

    def test_a_road_on_a_bridge_is_lifted_to_its_deck(self):
        flat = lambda x, y: np.zeros(np.shape(x))  # noqa: E731
        deck = lambda x, y: np.full(np.shape(x), 12.0)  # noqa: E731
        mesh = self._build(self._deck_part(1), flat, deck)
        top = mesh.vertices[np.concatenate([mesh.face(i) for i in range(len(mesh)) if mesh.face_kind[i] == 0])]
        np.testing.assert_allclose(top[:, 2], 12.06, atol=1e-6)
        self.assertTrue((mesh.face_level[mesh.face_kind == 0] > 0).all())

    def test_a_reading_far_too_high_is_not_a_deck(self):
        flat = lambda x, y: np.zeros(np.shape(x))  # noqa: E731
        tower = lambda x, y: np.full(np.shape(x), 95.0)  # noqa: E731
        mesh = self._build(self._deck_part(1), flat, tower)
        self.assertLess(float(mesh.vertices[:, 2].max()), 1.0)
        # And it is said to be at grade, because that is where it is: the
        # terrain is pushed under it like under any other road.
        self.assertTrue((mesh.face_level == 0).all())

    def test_an_unmeasurable_bridge_road_follows_the_ground(self):
        slope = lambda x, y: 0.2 * np.asarray(x, dtype=float)  # noqa: E731
        blank = lambda x, y: np.full(np.shape(x), np.nan)  # noqa: E731
        mesh = self._build(self._deck_part(1), slope, blank)
        top = np.concatenate([mesh.face(i) for i in range(len(mesh)) if mesh.face_kind[i] == 0])
        v = mesh.vertices[top]
        np.testing.assert_allclose(v[:, 2], slope(v[:, 0], v[:, 1]) + 0.06, atol=1e-9)

    def test_a_path_over_a_ditch_stays_above_the_water(self):
        from src.nwb import Network
        from src.roads import build_road_mesh
        from src.surfaces import CLASS_FOOTPATH, RoadPart, WaterBody

        ditch = WaterBody(rings=[_rect(40, -50, 60, 150)], level_nap=4.0,
                          area_m2=4000.0, measured=True)

        def dips(x, y):
            across = np.clip((np.asarray(x, dtype=float) - 40.0) / 20.0, 0.0, 1.0)
            return 6.0 - 3.4 * np.sin(np.pi * across)

        path = RoadPart([_rect(0, 45, 100, 48)], CLASS_FOOTPATH, 0)
        mesh = build_road_mesh(
            [path], Network(), ground=dips, lift_m=0.0, kerb_m=0.0,
            water=[ditch], water_clearance_m=0.25,
        )
        from src.roads import SURFACE

        top = np.unique(np.concatenate(
            [mesh.face(i) for i in range(len(mesh)) if mesh.face_kind[i] == SURFACE]
        ))
        v = mesh.vertices[top]
        over = (v[:, 0] > 40.5) & (v[:, 0] < 59.5)
        self.assertTrue(over.any(), "no vertex over the ditch to test")
        self.assertTrue((v[over, 2] >= 4.25 - 1e-9).all())


class TestRoadRastersAndTerrain(unittest.TestCase):
    """The terrain gets out of the road's way, and stays out of it."""

    def test_after_lowering_no_ground_shows_through(self):
        from src.elevation import TerrainResult, lower_under
        from src.geo import BBox
        from src.roads import road_top, road_underside
        from src.validate import CheckReport, check_roads
        from src.surfaces import SurfaceSet

        bbox = BBox(-10.0, -20.0, 70.0, 60.0)
        axis_x = np.linspace(bbox.xmin, bbox.xmax, 41)
        axis_y = np.linspace(bbox.ymin, bbox.ymax, 41)
        gx, gy = np.meshgrid(axis_x, axis_y)
        # Lumpy ground, so the road between its vertices is not the ground.
        heights = (2.0 + 0.25 * np.sin(gx / 3.0) * np.cos(gy / 4.0)).astype(np.float32)
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis_x, ys=axis_y, bbox=bbox,
            center_z_nap=2.0, nodata_fraction_raw=0.0, filled_fraction=0.0,
            geotiff_path=None, coverage_id="t", resolution_m=0.5,
            measured=heights.copy(),
        )
        _, mesh = _build_street(ground=terrain.sample, lift_m=0.03, kerb_m=0.10)
        surfaces = SurfaceSet()
        surfaces.road_mesh = mesh
        surfaces.road_lift_m = 0.03
        tris, owner = mesh.triangles()
        surfaces.road_tris = tris
        surfaces.road_tri_class = mesh.face_class[owner]
        surfaces.road_tri_level = mesh.face_level[owner]

        report = CheckReport()
        check_roads(report, surfaces, terrain)
        before = {c.name: c for c in report.checks}["terrain_stays_under_roads"]
        self.assertFalse(before.passed, "the fixture's ground never rose above the road")

        lower_under(terrain, road_underside(mesh, bbox), clearance_m=0.05)
        terrain.road_top = road_top(mesh, bbox)
        report = CheckReport()
        check_roads(report, surfaces, terrain)
        verdicts = {c.name: c for c in report.checks}
        self.assertTrue(verdicts["terrain_stays_under_roads"].passed,
                        verdicts["terrain_stays_under_roads"].detail)
        self.assertTrue(verdicts["road_surface_follows_terrain"].passed,
                        verdicts["road_surface_follows_terrain"].detail)
        # What stands on the road stands on the road.
        on_footway = terrain.surface(np.array([10.0]), np.array([4.0]))
        self.assertAlmostEqual(float(on_footway[0]), float(terrain.sample(10.0, 4.0)) + 0.13, delta=0.05)


class TestBigFacesFollowTheGround(unittest.TestCase):
    """A car park has no street to cut it across, and is not flat."""

    def test_a_car_park_is_cut_into_a_grid_that_follows_a_mound(self):
        from src.nwb import Network
        from src.roads import GRID_M, SURFACE, build_road_mesh
        from src.surfaces import CLASS_PARKING, RoadPart

        def mound(x, y):
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            return 1.0 * np.exp(-((x - 20) ** 2 + (y - 20) ** 2) / 120.0)

        park = RoadPart([_rect(0, 0, 40, 40)], CLASS_PARKING, 0)
        mesh = build_road_mesh([park], Network(), ground=mound, lift_m=0.0, kerb_m=0.0)
        faces = [i for i in range(len(mesh)) if mesh.face_kind[i] == SURFACE]
        self.assertGreater(len(faces), 50, "the car park was left as one face")
        tris, owner = mesh.triangles()
        u = tris[:, 1, :2] - tris[:, 0, :2]
        w = tris[:, 2, :2] - tris[:, 0, :2]
        area = np.zeros(len(mesh))
        np.add.at(area, owner, 0.5 * np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]))
        self.assertLessEqual(float(area.max()), (GRID_M + 1.0) ** 2)
        # The middle of the mound is a vertex, not a flat face over it.
        self.assertGreater(float(mesh.vertices[:, 2].max()), 0.8)
        # And it is a grid: rows and columns, mostly quads.
        self.assertGreater(float((mesh.face_sizes[faces] == 4).mean()), 0.7)


class TestRoadFacesFollowAQuayWall(unittest.TestCase):
    """A road face whose corners straddle a quay wall is cut along the grid.

    Over Utrecht's Vismarkt a ramp down to the Oudegracht wharf and the wharf
    path along the wall were single faces with the street on one side and the
    wharf on the other: flat between their corners, they ran up to 2.1 m off
    the ground in between and failed `road_surface_follows_terrain`.
    """

    # A street at 5.3 m NAP, a wharf at 1.2 m, and the wall between y = 6
    # and y = 8: what a 2 m height grid makes of a quay wall.
    @staticmethod
    def wall(x, y):
        return np.interp(np.asarray(y, dtype=float), [6.0, 8.0], [5.3, 1.2]) + 0.0 * np.asarray(x)

    RAMP = _rect(0.0, 0.0, 3.0, 13.0)

    def _mesh(self, ground):
        from src.nwb import Centreline, Network
        from src.roads import build_road_mesh
        from src.surfaces import CLASS_ROAD, RoadPart

        ramp = RoadPart([self.RAMP], CLASS_ROAD, 0)
        line = Centreline(np.array([[1.5, -5.0], [1.5, 18.0]]), 1, 1, 2, "Oudegracht", "RB")
        return build_road_mesh(
            [ramp], Network(lines=[line]), ground=ground, lift_m=0.0, kerb_m=0.0,
            ground_grid=(0.0, 0.0, 2.0),
        )

    @staticmethod
    def _worst_departure(mesh, ground):
        """How far the ground strays from the surface, at most, inside any triangle."""
        tris, _ = mesh.triangles()
        worst = 0.0
        steps = 10
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                w = np.array([i, j, steps - i - j], dtype=float) / steps
                p = np.einsum("k,nkd->nd", w, tris)
                worst = max(worst, float(np.abs(ground(p[:, 0], p[:, 1]) - p[:, 2]).max()))
        return worst

    def test_a_face_across_the_wall_is_cut_so_it_follows_it(self):
        from src.roads import FOLLOW_M, SURFACE

        mesh = self._mesh(self.wall)
        self.assertGreater(mesh.stats["faces_cut_to_the_ground"], 0)
        # Uncut, the cross-sections every 2.6 m put one face from y = 5.2 to
        # 7.8, whose middle hangs 1.1 m below the top of the wall. Cut along
        # the grid, the piece over the wall lies within one cell of it.
        self.assertLess(self._worst_departure(mesh, self.wall), FOLLOW_M)
        faces = [mesh.face(i) for i in range(len(mesh)) if mesh.face_kind[i] == SURFACE]
        surface = mesh.vertices[np.unique(np.concatenate(faces))]
        tops = surface[np.isclose(surface[:, 1], 6.0)]
        # Across the whole road, not one corner.
        self.assertAlmostEqual(float(np.ptp(tops[:, 0])), 3.0, places=6)
        self.assertTrue(np.allclose(tops[:, 2], 5.3))
        # The cuts are shared by the faces either side: no corner of one
        # face sits part way along an edge of another, where it would open
        # a crack.
        corners = mesh.vertices[np.unique(np.concatenate(faces)), :2]
        for loop in faces:
            ring = mesh.vertices[loop, :2]
            for a, b in zip(ring, np.roll(ring, -1, axis=0)):
                d = b - a
                t = np.clip((corners - a) @ d / float(d @ d), 0.0, 1.0)
                off = np.hypot(*(corners - (a + t[:, None] * d)).T)
                inside = (off < 1e-6) & (t > 1e-6) & (t < 1 - 1e-6)
                self.assertFalse(inside.any(), f"a T-junction on edge {a} -> {b}")

    def test_a_street_on_even_ground_keeps_its_ladder(self):
        def flat(x, y):
            return np.full(np.shape(x), 2.0)

        mesh = self._mesh(flat)
        self.assertEqual(mesh.stats["faces_cut_to_the_ground"], 0)
        faces = [i for i in range(len(mesh)) if mesh.face_kind[i] == 0]
        self.assertTrue((mesh.face_sizes[faces] == 4).all())


class TestMedialAxis(unittest.TestCase):
    def test_an_l_shaped_path_gets_one_centreline_without_spurs(self):
        import shapely

        from src.roads import skeleton_centrelines

        path = shapely.union_all([
            shapely.Polygon(_rect(0, 0, 40, 3)), shapely.Polygon(_rect(37, 0, 40, 30)),
        ])
        lines = skeleton_centrelines(path)
        # One line, end to end: the corners throw no spurs of their own.
        self.assertEqual(len(lines), 1, f"{len(lines)} pieces, so spurs survived")
        ends = sorted(tuple(np.round(p, 0)) for p in (lines[0].points[0], lines[0].points[-1]))
        self.assertLess(abs(ends[0][1] - 1.5), 1.6)
        self.assertGreater(ends[1][1], 25.0)
        total = sum(float(np.linalg.norm(np.diff(l.points, axis=0), axis=1).sum()) for l in lines)
        # About the length down the middle, 38.5 + 28.5, and no corner spurs.
        self.assertGreater(total, 55.0)
        self.assertLess(total, 75.0)
        for line in lines:
            self.assertEqual(line.kind, "skeleton")
            inside = shapely.contains(path, shapely.points(line.points))
            self.assertTrue(inside.all())

    def test_a_square_is_not_a_street(self):
        import shapely

        from src.roads import skeleton_centrelines

        self.assertEqual(skeleton_centrelines(shapely.Polygon(_rect(0, 0, 60, 60))), [])


class TestRailways(unittest.TestCase):
    """Track built sideways out of a centreline, the first linear dataset."""

    @staticmethod
    def _bbox():
        from src.geo import BBox

        return BBox(0.0, 0.0, 100.0, 100.0)

    def test_a_track_running_out_of_the_area_is_trimmed(self):
        """One line out of Utrecht CS stretched the model to 1592 m."""
        from src.rails import clip_line_to_bbox

        line = np.array([[-500.0, 50.0], [600.0, 50.0]])
        pieces = clip_line_to_bbox(line, self._bbox())

        self.assertEqual(len(pieces), 1)
        np.testing.assert_allclose(pieces[0], [[0.0, 50.0], [100.0, 50.0]])

    def test_a_track_that_leaves_and_returns_comes_back_in_pieces(self):
        from src.rails import clip_line_to_bbox

        line = np.array(
            [[10.0, 50.0], [50.0, 150.0], [90.0, 50.0]]
        )
        pieces = clip_line_to_bbox(line, self._bbox())
        self.assertEqual(len(pieces), 2)
        for piece in pieces:
            self.assertTrue((piece[:, 1] <= 100.0 + 1e-9).all())

    def test_a_track_wholly_inside_is_untouched(self):
        from src.rails import clip_line_to_bbox

        line = np.array([[10.0, 10.0], [40.0, 40.0], [80.0, 20.0]])
        pieces = clip_line_to_bbox(line, self._bbox())
        self.assertEqual(len(pieces), 1)
        np.testing.assert_allclose(pieces[0], line)

    def test_a_track_wholly_outside_disappears(self):
        from src.rails import clip_line_to_bbox

        line = np.array([[200.0, 200.0], [300.0, 300.0]])
        self.assertEqual(clip_line_to_bbox(line, self._bbox()), [])

    def test_densify_keeps_the_original_vertices(self):
        """Resampling at a fixed interval would round off the curves."""
        from src.rails import densify

        line = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 8.0]])
        dense = densify(line, max_step=4.0)

        for vertex in line:
            self.assertTrue(
                np.isclose(dense, vertex).all(axis=1).any(),
                f"{vertex} was dropped",
            )
        steps = np.linalg.norm(np.diff(dense, axis=0), axis=1)
        self.assertLessEqual(steps.max(), 4.0 + 1e-9)

    def test_a_curve_drawn_every_few_centimetres_is_spaced_like_a_straight(self):
        """"Places with a lot of polygons that add no detail": the BGT draws a
        curve as a vertex every few centimetres, and the track was cut at
        every one. Simplified first, it is cut every few metres, and stays
        within a few centimetres of the BGT's line."""
        from src.rails import SIMPLIFY_M, densify, simplify

        angle = np.linspace(0.0, np.pi / 4, 400)  # a 300 m radius, 236 m of arc
        arc = np.column_stack([300.0 * np.sin(angle), 300.0 * (1 - np.cos(angle))])
        drawn = densify(simplify(arc), 4.0)
        steps = np.linalg.norm(np.diff(drawn, axis=0), axis=1)
        self.assertLess(len(drawn), 80)
        self.assertGreater(steps.min(), 1.0)
        self.assertLessEqual(steps.max(), 4.0 + 1e-9)
        # Every drawn point on the curve, to the tolerance.
        off = np.abs(np.hypot(drawn[:, 0], drawn[:, 1] - 300.0) - 300.0)
        self.assertLessEqual(off.max(), SIMPLIFY_M + 1e-6)
        np.testing.assert_allclose(drawn[[0, -1]], arc[[0, -1]])

    def test_the_track_strips_are_quads(self):
        """Each step along a ballast bed or a rail was two loose triangles;
        it is one quad, and the strip one piece."""
        from src.rails import _ribbon, offset_normals

        quads = _process_namespace({"_rail_quads"})["_rail_quads"]
        line = np.array([[0.0, 0.0], [4.0, 0.0], [8.0, 1.0], [12.0, 3.0]])
        tris, uv = _ribbon(line, np.zeros(4), offset_normals(line), 0.0, 1.5)
        corners, corner_uv, sizes = quads(tris, uv.reshape(-1, 3, 2))
        self.assertEqual(sizes.tolist(), [4, 4, 4])
        self.assertEqual(len(corner_uv), len(corners))
        # Each quad is the two triangles' four corners, the right way up.
        for k in range(3):
            q = corners[4 * k: 4 * k + 4, :2]
            area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
            self.assertGreater(area, 0.0)
            halves = 0.0
            for t in tris[2 * k: 2 * k + 2]:
                u, v = t[1, :2] - t[0, :2], t[2, :2] - t[0, :2]
                halves += 0.5 * abs(u[0] * v[1] - u[1] * v[0])
            self.assertAlmostEqual(area, halves, places=9)

    def test_densify_leaves_a_short_line_alone(self):
        from src.rails import densify

        line = np.array([[0.0, 0.0], [2.0, 0.0]])
        np.testing.assert_allclose(densify(line, max_step=4.0), line)

    def test_the_ribbon_edge_is_continuous_round_a_bend(self):
        """Per-segment normals would leave a notch on every curve."""
        from src.rails import offset_normals

        # A right-angle bend, the worst case rails ever present.
        line = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
        normals = offset_normals(line)

        # The corner normal bisects the turn and is lengthened to reach it.
        corner = normals[1]
        self.assertAlmostEqual(
            abs(corner[0]), abs(corner[1]), places=6, msg="not bisecting the turn"
        )
        self.assertGreater(np.linalg.norm(corner), 1.0, "no mitre widening")

    def test_the_mitre_is_capped_at_a_hairpin(self):
        from src.rails import MAX_MITER, offset_normals

        line = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 0.001]])
        normals = offset_normals(line)
        self.assertLessEqual(np.linalg.norm(normals[1]), MAX_MITER + 1e-6)

    def test_a_railway_gets_ballast_and_a_tram_does_not(self):
        """A gravel bed down a shopping street is worse than nothing."""
        from src.rails import (
            KIND_TRAIN, KIND_TRAM, RailLine, RailSet, build_track_geometry,
        )

        line = np.array([[0.0, 0.0], [40.0, 0.0]])
        flat = lambda x, y: np.zeros_like(np.asarray(x, dtype=float))  # noqa: E731

        train = RailSet(lines=[RailLine(line, KIND_TRAIN, 0)])
        build_track_geometry(train, flat)
        self.assertGreater(len(train.ballast_tris), 0)
        self.assertGreater(len(train.rail_tris), 0)

        tram = RailSet(lines=[RailLine(line, KIND_TRAM, 0)])
        build_track_geometry(tram, flat)
        self.assertEqual(len(tram.ballast_tris), 0)
        self.assertGreater(len(tram.rail_tris), 0)

    def test_the_rails_are_a_standard_gauge_apart(self):
        from src.rails import (
            KIND_TRAIN, PROFILES, RailLine, RailSet, build_track_geometry,
        )

        # Running due east, so the rails separate in Y.
        line = np.array([[0.0, 0.0], [40.0, 0.0]])
        flat = lambda x, y: np.zeros_like(np.asarray(x, dtype=float))  # noqa: E731
        rails = RailSet(lines=[RailLine(line, KIND_TRAIN, 0)])
        build_track_geometry(rails, flat)

        ys = rails.rail_tris.reshape(-1, 3)[:, 1]
        gauge = PROFILES[KIND_TRAIN].gauge
        # Two rails centred on ±gauge/2, each a few centimetres wide.
        self.assertAlmostEqual(ys.max() + ys.min(), 0.0, places=6)
        self.assertAlmostEqual(
            ys.max(), gauge / 2 + PROFILES[KIND_TRAIN].rail_half_width, places=6
        )

    def test_the_rail_head_sits_above_the_ballast(self):
        from src.rails import KIND_TRAIN, RailLine, RailSet, build_track_geometry

        line = np.array([[0.0, 0.0], [40.0, 0.0]])
        flat = lambda x, y: np.full_like(np.asarray(x, dtype=float), 5.0)  # noqa: E731
        rails = RailSet(lines=[RailLine(line, KIND_TRAIN, 0)])
        build_track_geometry(rails, flat)

        self.assertGreater(
            rails.rail_tris[:, :, 2].min(), rails.ballast_tris[:, :, 2].max()
        )

    def test_the_track_follows_a_slope(self):
        from src.rails import KIND_TRAIN, RailLine, RailSet, build_track_geometry

        line = np.array([[0.0, 0.0], [100.0, 0.0]])
        ramp = lambda x, y: 0.05 * np.asarray(x, dtype=float)  # noqa: E731
        rails = RailSet(lines=[RailLine(line, KIND_TRAIN, 0)])
        build_track_geometry(rails, ramp, step_m=4.0)

        z = rails.ballast_tris[:, :, 2]
        self.assertGreater(z.max() - z.min(), 4.0)

    def test_the_uv_runs_in_metres_so_sleepers_stay_evenly_spaced(self):
        from src.rails import KIND_TRAIN, RailLine, RailSet, build_track_geometry

        line = np.array([[0.0, 0.0], [40.0, 0.0]])
        flat = lambda x, y: np.zeros_like(np.asarray(x, dtype=float))  # noqa: E731
        rails = RailSet(lines=[RailLine(line, KIND_TRAIN, 0)])
        build_track_geometry(rails, flat)

        # V is distance along the track, so it reaches the track's length.
        self.assertAlmostEqual(rails.ballast_uv[:, 1].max(), 40.0, places=6)
        self.assertAlmostEqual(rails.ballast_uv[:, 0].min(), 0.0, places=6)
        self.assertAlmostEqual(rails.ballast_uv[:, 0].max(), 1.0, places=6)

    def test_only_rail_functions_are_kept(self):
        from src.rails import RAIL_FUNCTIONS

        self.assertIn("trein", RAIL_FUNCTIONS)
        self.assertIn("tram", RAIL_FUNCTIONS)
        self.assertIn("sneltram", RAIL_FUNCTIONS)
        # Harbour crane rails come through as niet-bgt and are not track.
        self.assertNotIn("niet-bgt", RAIL_FUNCTIONS)


class TestPlatforms(unittest.TestCase):
    """Station platforms: built up to the rail, the rail laid on the survey."""

    # The ground climbs 2 mm a metre eastwards. The survey has the old
    # platform in it as a metre-high bump, 60 m long, north of the track, and
    # sees the top of the ballast along the track, 0.12 m over the ground. The
    # ground as drawn has the bump spilling 0.4 m into the track bed, as the
    # layered ground's squares do.
    GRADE = 0.002
    SPILL = 0.4
    # The profile is the median of the survey read every metre along the
    # track: on the gradient it may sit half a metre's climb off.
    PROFILE_TOL = 0.0015

    def _survey(self, hole=False):
        def survey(x, y):
            x = np.asarray(x, dtype=np.float64)
            y = np.asarray(y, dtype=np.float64)
            z = 10.0 + self.GRADE * x
            z = z + np.where(np.abs(y - 20.0) <= 1.95, 0.12, 0.0)
            bump = (y >= 21.62) & (y <= 29.5) & (x >= 20.0) & (x <= 80.0)
            z = z + np.where(bump, 1.0, 0.0)
            if hole:
                # A bridge over the passenger tunnel: the DTM leaves it out.
                z = np.where((x >= 45.0) & (x <= 52.0) & (np.abs(y - 20.0) <= 3.0), np.nan, z)
            return z

        return survey

    def _build(self, *, survey=True, hole=False, profile=True, osm=None, **kwargs):
        from types import SimpleNamespace
        from unittest import mock

        import shapely

        import src.platforms as platforms
        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.rails import KIND_TRAIN, KIND_TRAM, RailLine, RailSet, build_track_geometry

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        axis = np.linspace(0.0, 100.0, 101)
        gx, gy = np.meshgrid(axis, axis)
        heights = 10.0 + self.GRADE * gx
        bump = (gy >= 21.6) & (gy <= 29.5) & (gx >= 20.0) & (gx <= 80.0)
        spill = (gy >= 17.0) & (gy < 21.6) & (gx >= 20.0) & (gx <= 80.0)
        heights = heights + np.where(bump, 1.0, 0.0) + np.where(spill, self.SPILL, 0.0)
        heights = heights.astype(np.float32)
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis, ys=axis.copy(), bbox=bbox,
            center_z_nap=10.0, nodata_fraction_raw=0.0, filled_fraction=0.0,
            geotiff_path=None, coverage_id="t", resolution_m=0.5,
            measured=heights.copy(),
        )
        rails = RailSet(lines=[
            RailLine(np.array([[0.0, 20.0], [100.0, 20.0]]), KIND_TRAIN, 0),
            RailLine(np.array([[0.0, 60.0], [100.0, 60.0]]), KIND_TRAM, 0),
        ])

        def perron(xmin, ymin, xmax, ymax, level=0, kind="perron"):
            return {
                "geometry": shapely.geometry.mapping(shapely.box(xmin, ymin, xmax, ymax)),
                "properties": {"type": kind, "relatieve_hoogteligging": level},
            }

        features = [
            perron(20.0, 21.62, 80.0, 29.5),  # beside the train track
            perron(30.0, 61.62, 60.0, 64.0),  # beside the tram: not a train platform
            perron(10.0, 80.0, 20.0, 90.0),  # beside nothing
            perron(40.0, 40.0, 60.0, 45.0, level=1),  # up on a viaduct
            perron(85.0, 30.0, 95.0, 35.0, kind="steiger"),
        ]

        def fetch(collection, _bbox, **_kwargs):
            self.assertEqual(collection, "kunstwerkdeel_vlak")
            return features, SimpleNamespace()

        with mock.patch.object(platforms, "fetch_current", fetch):
            plan = platforms.plan_stations(
                bbox, rails, self._survey(hole) if survey else None, osm=osm,
            )
        ground_at = plan.ground_at(terrain.surface) if profile and len(plan.survey_z) else None
        # The rails stage, on the ground as it stands.
        build_track_geometry(rails, terrain.surface, step_m=4.0, ground_at=ground_at)
        built = platforms.build_platforms(plan, rails, terrain, ground_at=ground_at, **kwargs)
        self.plan, self.rails = plan, rails
        return built, terrain

    def _rail_top(self, x):
        return 10.0 + self.GRADE * np.asarray(x) + 0.12 + 0.20

    def _drawn_rail_tops(self, xmin, xmax):
        from src.rails import KIND_TRAIN

        heads = self.rails.rail_tris[self.rails.rail_kind == KIND_TRAIN].reshape(-1, 3)
        return heads[(heads[:, 0] >= xmin) & (heads[:, 0] <= xmax)]

    def test_only_the_platform_beside_a_train_track_is_built(self):
        built, _ = self._build()
        self.assertEqual(built.names, ["Perron_01"])
        self.assertEqual(built.counts["outlines"], 4)
        self.assertEqual(built.counts["skipped_not_at_grade"], 1)
        self.assertEqual(built.counts["skipped_no_train_track"], 2)
        self.assertAlmostEqual(built.counts["edge_m"], 60.0, delta=0.6)

    def test_no_tree_is_found_on_a_train_platform_or_between_the_rails(self):
        """The roof over a platform, a departure board, the masts of the
        overhead line: rough tops, which is what the canopy model takes a tree
        for. The tree detector keeps off every train platform, on a viaduct
        too, and off the track beds. Not off a tram stop, whose trees are
        real, nor off what runs below ground."""
        from types import SimpleNamespace
        from unittest import mock

        import shapely

        import src.platforms as platforms
        from src.geo import BBox
        from src.rails import KIND_TRAIN, KIND_TRAM, RailLine, RailSet

        rails = RailSet(lines=[
            RailLine(np.array([[0.0, 20.0], [100.0, 20.0]]), KIND_TRAIN, 0),
            RailLine(np.array([[0.0, 38.4], [100.0, 38.4]]), KIND_TRAIN, 1),  # on a viaduct
            RailLine(np.array([[0.0, 60.0], [100.0, 60.0]]), KIND_TRAM, 0),
            RailLine(np.array([[0.0, 95.0], [100.0, 95.0]]), KIND_TRAIN, -1),  # in a tunnel
        ])

        def perron(xmin, ymin, xmax, ymax, level=0, kind="perron"):
            return {
                "geometry": shapely.geometry.mapping(shapely.box(xmin, ymin, xmax, ymax)),
                "properties": {"type": kind, "relatieve_hoogteligging": level},
            }

        features = [
            perron(20.0, 21.62, 80.0, 29.5),  # beside the train track
            perron(30.0, 61.62, 60.0, 64.0),  # beside the tram
            perron(10.0, 80.0, 20.0, 90.0),  # beside nothing
            perron(40.0, 40.0, 60.0, 45.0, level=1),  # up on the viaduct, beside its track
            perron(85.0, 30.0, 95.0, 35.0, kind="steiger"),
        ]

        def fetch(collection, _bbox, **_kwargs):
            self.assertEqual(collection, "kunstwerkdeel_vlak")
            return features, SimpleNamespace()

        with mock.patch.object(platforms, "fetch_current", fetch):
            zones = platforms.no_trees(BBox(0.0, 0.0, 100.0, 100.0), rails)
        off = shapely.union_all(np.array(zones, dtype=object))

        def kept_off(x, y):
            return bool(shapely.contains_xy(off, x, y))

        self.assertTrue(kept_off(50.0, 25.0))   # the train platform
        self.assertTrue(kept_off(50.0, 43.0))   # the one on the viaduct
        self.assertTrue(kept_off(50.0, 20.0))   # between the rails
        self.assertTrue(kept_off(5.0, 21.5))    # the bed, where no platform is
        self.assertTrue(kept_off(5.0, 38.4))    # and the bed on the viaduct
        self.assertFalse(kept_off(5.0, 23.0))   # the bank beside the bed
        self.assertFalse(kept_off(45.0, 62.5))  # the tram stop
        self.assertFalse(kept_off(5.0, 60.0))   # the tram's track, in a street
        self.assertFalse(kept_off(15.0, 85.0))  # a platform with no track
        self.assertFalse(kept_off(50.0, 95.0))  # over the tunnel
        # Without a train track, nothing: a tram town keeps its trees.
        with mock.patch.object(platforms, "fetch_current", fetch):
            self.assertEqual(platforms.no_trees(BBox(0.0, 0.0, 100.0, 100.0), RailSet(lines=rails.lines[2:3])), [])

    def test_the_track_beside_a_platform_lies_on_the_survey(self):
        self._build()
        # The bed's top on what the survey sees along the track, not on the
        # ground as drawn, which the old platform's bump spilled into.
        heads = self._drawn_rail_tops(20.0, 80.0)
        np.testing.assert_allclose(heads[:, 2], self._rail_top(heads[:, 0]), atol=self.PROFILE_TOL)
        self.assertEqual(self.rails.counts["tracks_on_a_station_profile"], 1)

    def test_without_the_profile_the_track_lies_on_the_ground_as_drawn(self):
        self._build(profile=False)
        heads = self._drawn_rail_tops(30.0, 70.0)
        np.testing.assert_allclose(heads[:, 2], self._rail_top(heads[:, 0]) + self.SPILL, atol=1e-5)

    def test_a_gap_in_the_survey_is_bridged(self):
        self._build(hole=True)
        self.assertGreater(self.plan.counts["survey_points_missing"], 0)
        heads = self._drawn_rail_tops(40.0, 57.0)
        # The median from either side of the gap: the gradient, give or take
        # a few metres of it.
        np.testing.assert_allclose(heads[:, 2], self._rail_top(heads[:, 0]), atol=0.01)

    def test_the_profile_eases_back_onto_the_ground(self):
        from src.platforms import RAMP_M, ZONE_M

        self._build()
        # Straight off the platform's short west end, along y = 25.
        x = 20.0 - np.array([0.0, ZONE_M, ZONE_M + RAMP_M / 2.0, ZONE_M + RAMP_M, 60.0])
        w = self.plan.weight(x, np.full(len(x), 25.0))
        np.testing.assert_allclose(w, [1.0, 1.0, 0.5, 0.0, 0.0], atol=1e-9)

    def test_the_top_stands_076_over_the_rail_all_along_the_gradient(self):
        from src.platforms import EDGE_STONES, PAVING, TACTILE

        built, _ = self._build()
        np.testing.assert_allclose(built.edge_top - built.edge_rail_top, 0.76, atol=1e-6)
        np.testing.assert_allclose(
            built.edge_rail_top, self._rail_top(built.edge_xy[:, 0]), atol=self.PROFILE_TOL
        )
        top = built.tris[np.isin(built.tri_kind, (PAVING, EDGE_STONES, TACTILE))].reshape(-1, 3)
        np.testing.assert_allclose(top[:, 2], self._rail_top(top[:, 0]) + 0.76, atol=self.PROFILE_TOL)
        # 60 m of platform on a 2 mm gradient: 12 cm from end to end, not flat.
        self.assertAlmostEqual(top[:, 2].max() - top[:, 2].min(), 0.12, delta=2 * self.PROFILE_TOL)

    def test_the_platform_stands_on_the_rails_as_drawn(self):
        built, _ = self._build(profile=False)
        # Whatever the track was laid on, the step into the train holds.
        np.testing.assert_allclose(built.edge_top - built.edge_rail_top, 0.76, atol=1e-6)
        np.testing.assert_allclose(
            built.edge_rail_top, self._rail_top(built.edge_xy[:, 0]) + self.SPILL, atol=1e-5
        )

    def test_the_height_is_a_setting(self):
        built, _ = self._build(above_rail_m=0.84)
        np.testing.assert_allclose(built.edge_top - built.edge_rail_top, 0.84, atol=1e-6)

    def test_edge_stones_and_tactile_strip_run_along_the_track_side(self):
        from src.platforms import EDGE_STONES, PAVING, TACTILE

        built, _ = self._build()

        def plan_area(kind):
            t = built.tris[built.tri_kind == kind]
            e1, e2 = t[:, 1, :2] - t[:, 0, :2], t[:, 2, :2] - t[:, 0, :2]
            return float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2.0), t

        stones_area, stones = plan_area(EDGE_STONES)
        tactile_area, tactile = plan_area(TACTILE)
        paving_area, _ = plan_area(PAVING)
        self.assertAlmostEqual(stones_area, 60.0 * 0.30, delta=0.05)
        self.assertAlmostEqual(tactile_area, 60.0 * 0.30, delta=0.05)
        self.assertAlmostEqual(stones_area + tactile_area + paving_area, 60.0 * 7.88, delta=0.1)
        # On the track side, not round the ends or along the back.
        self.assertLessEqual(stones[:, :, 1].max(), 21.62 + 0.30 + 1e-6)
        self.assertGreaterEqual(tactile[:, :, 1].min(), 21.62 + 0.60 - 1e-6)
        self.assertLessEqual(tactile[:, :, 1].max(), 21.62 + 0.90 + 1e-6)

    def test_every_face_looks_out_of_the_body(self):
        from src.platforms import SIDES

        built, _ = self._build()
        t = built.tris
        normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        centre = t.mean(axis=1)
        top = built.tri_kind != SIDES
        self.assertTrue((normal[top, 2] > 0.99).all(), "the top faces up")
        walls = (built.tri_kind == SIDES) & (np.abs(normal[:, 2]) < 0.5)
        # Out of the 60 x 7.88 m box, whichever side the wall is on.
        middle = np.array([50.0, (21.62 + 29.5) / 2.0])
        outward = ((centre[walls, :2] - middle) * normal[walls, :2]).sum(axis=1)
        self.assertTrue((outward > 0).all(), "a wall faces into the platform")
        bottom = (built.tri_kind == SIDES) & (normal[:, 2] < -0.99)
        self.assertGreater(int(bottom.sum()), 0)

    def test_the_sides_reach_under_the_track_bed(self):
        from src.platforms import SIDES

        built, _ = self._build()
        corners = built.tris[built.tri_kind == SIDES].reshape(-1, 3)
        low = corners[corners[:, 2] < self._rail_top(corners[:, 0])]
        bed = self._rail_top(low[:, 0]) - 0.32
        self.assertTrue((low[:, 2] <= bed - 0.3 + self.PROFILE_TOL).all())

    def test_the_ground_gives_way_on_the_track_side_and_nowhere_else(self):
        built, terrain = self._build()
        x = np.array([50.0])
        ground = 10.0 + self.GRADE * 50.0
        bed_top = ground + 0.12
        # The survey's bump sloped into the ballast; it is under the bed now,
        # between the edge and the track and on the far side of the track.
        for y in (21.5, 20.0, 18.0):
            self.assertLessEqual(float(terrain.surface(x, np.array([y]))[0]), bed_top - 0.03 + 1e-6)
        # Under the platform the bump is under the top already, and stays.
        self.assertAlmostEqual(float(terrain.surface(x, np.array([26.0]))[0]), ground + 1.0, places=5)
        # Behind it the ground is not touched.
        self.assertAlmostEqual(float(terrain.surface(x, np.array([35.0]))[0]), ground, places=5)
        self.assertGreater(built.counts["ground_vertices_lowered"], 0)
        # The roads' figures are the roads' alone.
        self.assertIsNone(terrain.conformed)
        shown = terrain.surface(built.probe_xy[:, 0], built.probe_xy[:, 1])
        self.assertTrue((shown <= built.probe_limit + 1e-6).all())

    def test_the_ground_under_the_ballast_stops_at_a_tunnel_ceiling(self):
        """Under Utrecht Centraal the ground under the ballast came down
        through the ceiling of the passage beneath. Over a tunnel it stops
        `OVER_CEILING_M` over the ceiling; where the track is lower still, it
        shows through the bed, and the check says so rather than failing."""
        import shapely

        from src.tunnels import OVER_CEILING_M, Tunnel, TunnelPlan
        from src.validate import CheckReport, check_platforms

        bed_top = 10.0 + self.GRADE * 50.0 + 0.12
        clearance = 2.8
        tunnel = Tunnel(
            polygon=shapely.box(45.0, 12.0, 55.0, 26.0), kinds={"path"}, clearance_m=clearance,
            x0=40.0, y0=8.0, cell=1.0, floor=np.full((24, 20), bed_top - 0.05 - clearance),
        )
        plan = TunnelPlan([tunnel])
        guard = bed_top - 0.05 + OVER_CEILING_M
        _, before = self._build(lower_ground=False)
        built, terrain = self._build(tunnels=plan)
        self.assertGreater(built.counts["ground_vertices_held_over_a_tunnel"], 0)
        self.assertTrue(built.probe_held.any())
        # Every grid node over the tunnel: no lower than the guard, unless it
        # was lower already. (Between them, on the tunnel's edge, a triangle
        # also leans on nodes outside it, which are free to go.)
        gx, gy = np.meshgrid(terrain.xs, terrain.ys)
        over = shapely.contains_xy(tunnel.polygon, gx, gy)
        floor_of = np.minimum(before.heights[over], guard)
        self.assertTrue((terrain.heights[over] >= floor_of - 1e-4).all())
        self.assertTrue((terrain.heights[over] < before.heights[over] - 1e-3).any())  # some did give
        # Away from the tunnel the ground still gives way under the bed.
        self.assertLessEqual(float(terrain.surface(np.array([30.0]), np.array([20.0]))[0]),
                             10.0 + self.GRADE * 30.0 + 0.12 - 0.03 + 1e-6)
        report = CheckReport()
        check_platforms(report, built, terrain)
        verdict = {c.name: c for c in report.checks}["ground_under_platforms"]
        self.assertTrue(verdict.passed, verdict.detail)
        self.assertIn("over a tunnel", verdict.detail)

    def test_the_ground_can_be_left_alone(self):
        built, terrain = self._build(lower_ground=False)
        self.assertNotIn("ground_vertices_lowered", built.counts)
        self.assertGreater(float(terrain.surface(np.array([50.0]), np.array([21.5]))[0]), 10.4)

    def test_the_checks_hold_the_top_to_the_rail_and_the_rail_to_the_survey(self):
        from src.validate import CheckReport, check_platforms

        built, terrain = self._build()
        report = CheckReport()
        check_platforms(report, built, terrain)
        verdicts = {c.name: c for c in report.checks}
        for name in (
            "platforms_built", "platforms_above_rail", "station_track_on_survey",
            "ground_under_platforms",
        ):
            self.assertTrue(verdicts[name].passed, verdicts[name].detail)

        built.edge_top = built.edge_top + 0.10
        report = CheckReport()
        check_platforms(report, built, terrain)
        self.assertFalse({c.name: c for c in report.checks}["platforms_above_rail"].passed)

        # Laid on the ground as drawn, the track floats over the survey.
        built, terrain = self._build(profile=False)
        report = CheckReport()
        check_platforms(report, built, terrain)
        self.assertFalse({c.name: c for c in report.checks}["station_track_on_survey"].passed)

    def test_without_a_survey_the_platforms_still_stand(self):
        built, _ = self._build(survey=False)
        self.assertEqual(built.names, ["Perron_01"])
        self.assertEqual(len(built.track_rail_top), 0)
        np.testing.assert_allclose(built.edge_top - built.edge_rail_top, 0.76, atol=1e-6)

    def test_saved_for_blender(self):
        from src.platforms import KIND_NAMES

        built, _ = self._build()
        with tempfile.TemporaryDirectory() as tmp:
            path = built.save(Path(tmp) / "platforms.npz")
            with np.load(path) as data:
                self.assertEqual([str(n) for n in data["platform_names"]], ["Perron_01"])
                self.assertEqual(
                    [str(n) for n in data["kind_names"]], [KIND_NAMES[k] for k in sorted(KIND_NAMES)]
                )
                self.assertEqual(len(data["tris"]), len(data["tri_kind"]))
                self.assertEqual(len(data["tris"]), len(data["tri_platform"]))

    def test_no_track_no_platforms_and_nothing_fetched(self):
        from unittest import mock

        import src.platforms as platforms
        from src.geo import BBox
        from src.rails import RailSet

        with mock.patch.object(platforms, "fetch_current", side_effect=AssertionError("fetched")):
            plan = platforms.plan_stations(BBox(0.0, 0.0, 10.0, 10.0), RailSet())
        self.assertEqual(len(plan), 0)
        built = platforms.build_platforms(plan, RailSet(), terrain=None)
        self.assertEqual(len(built), 0)

    @staticmethod
    def _osm(*features):
        from src.osm import OsmFeature, OsmSet

        return OsmSet(features=[
            OsmFeature(f"n{k}", kind, tags, np.asarray(xy, dtype=np.float64), closed)
            for k, (kind, tags, xy, closed) in enumerate(features)
        ])

    def _station_osm(self):
        ring = [[22.0, 22.0], [78.0, 22.0], [78.0, 29.0], [22.0, 29.0], [22.0, 22.0]]
        return self._osm(
            ("rail_platform", {"railway": "platform", "ref": "1a"}, ring, True),
            # Over the tram's platform, which is not built: no number for it.
            ("rail_platform", {"railway": "platform", "ref": "9"},
             [[31, 62], [59, 62], [59, 63], [31, 63], [31, 62]], True),
            ("rail_stop", {"railway": "stop", "ref": "1a"}, [[40.0, 20.0]], False),
            ("rail_station", {"railway": "station", "name": "Teststad", "railway:ref": "Tst"},
             [[50.0, 40.0]], False),
        )

    def test_the_platforms_take_their_numbers_from_openstreetmap(self):
        built, _ = self._build(osm=self._station_osm())
        self.assertEqual(built.names, ["Perron_1a"])
        self.assertEqual(built.refs, [["1a"]])
        self.assertEqual(self.plan.station, {"name": "Teststad", "code": "Tst"})
        with tempfile.TemporaryDirectory() as tmp:
            path = built.save(Path(tmp) / "platforms.npz")
            with np.load(path) as data:
                self.assertEqual([str(r) for r in data["platform_refs"]], ["1a"])

    def test_an_island_takes_both_numbers_in_order(self):
        from src.platforms import _number_outlines

        import shapely

        outline = shapely.box(0.0, 0.0, 100.0, 8.0)
        osm = self._osm(
            ("rail_platform", {"railway": "platform", "ref": "10;2"},
             [[1, 1], [99, 1], [99, 7], [1, 7], [1, 1]], True),
            # A line along it counts as much as an area over it.
            ("rail_platform", {"railway": "platform", "ref": "1b"}, [[5, 4], [90, 4]], False),
            # A neighbour's corner does not.
            ("rail_platform", {"railway": "platform", "ref": "7"},
             [[98, 7], [140, 7], [140, 20], [98, 20], [98, 7]], True),
        )
        self.assertEqual(_number_outlines([outline], osm), [["1b", "2", "10"]])

    def test_a_platform_nobody_numbered_is_numbered_in_turn(self):
        built, _ = self._build()
        self.assertEqual(built.names, ["Perron_01"])
        self.assertEqual(built.refs, [[]])

    def test_the_train_stops_where_openstreetmap_says_on_the_track_as_drawn(self):
        from src.platforms import station_layout

        built, _ = self._build(osm=self._station_osm())
        layout = station_layout(built, self.plan, self.rails)
        self.assertEqual(len(layout["stops"]), 1)
        stop = layout["stops"][0]
        self.assertEqual((stop["ref"], stop["platform"], stop["source"]), ("1a", "Perron_1a", "openstreetmap"))
        self.assertAlmostEqual(stop["along_m"], 40.0, delta=0.01)
        np.testing.assert_allclose(stop["rd"], [40.0, 20.0], atol=1e-6)
        # On the rail top as drawn, east along the track, the platform on the left.
        self.assertAlmostEqual(stop["rail_top_nap"], float(self._rail_top(40.0)), delta=self.PROFILE_TOL)
        self.assertEqual(stop["heading_deg"], 90.0)
        self.assertEqual(stop["platform_side"], "left")
        track = layout["tracks"][stop["track"]]
        self.assertEqual(track["refs"], ["1a"])
        self.assertAlmostEqual(track["length_m"], 100.0, places=3)
        # Every 2 m, the rail top as drawn, which a train's wheels run on.
        self.assertEqual(len(track["rd"]), 51)
        heads = self._drawn_rail_tops(0.0, 100.0)
        for (x, _), z in zip(track["rd"], track["rail_top_nap"]):
            near = np.abs(heads[:, 0] - x) <= 2.01
            self.assertLessEqual(heads[near, 2].min() - 1e-6, z)
            self.assertLessEqual(z, heads[near, 2].max() + 1e-6)

    def test_without_a_mapped_stop_the_train_stops_mid_platform(self):
        from src.platforms import station_layout

        built, _ = self._build()
        layout = station_layout(built, self.plan, self.rails)
        self.assertEqual(len(layout["stops"]), 1)
        stop = layout["stops"][0]
        self.assertEqual((stop["platform"], stop["source"]), ("Perron_01", "platform_middle"))
        self.assertAlmostEqual(stop["along_m"], 50.0, delta=0.5)

    def test_the_path_runs_on_through_the_straightest_switch(self):
        from src.platforms import _chain

        straight = np.array([[0.0, 0.0], [50.0, 0.0]])
        drawn = [
            (0, straight, np.zeros(2)),
            # Drawn the other way round: turned to run on.
            (1, np.array([[100.0, 0.0], [50.0, 0.0]]), np.ones(2)),
            # A branch 31 degrees off: not taken.
            (2, np.array([[50.0, 0.0], [100.0, 30.0]]), np.full(2, 5.0)),
            # Behind the start.
            (3, np.array([[-40.0, 3.0], [0.0, 0.0]]), np.full(2, -1.0)),
        ]
        xy, z = _chain(drawn, 0)
        np.testing.assert_allclose(xy, [[-40.0, 3.0], [0.0, 0.0], [50.0, 0.0], [100.0, 0.0]])
        np.testing.assert_allclose(z, [-1.0, 0.0, 0.0, 1.0])

    def test_the_station_list_is_written_in_the_model_frame(self):
        import json

        from src.geo import BBox, GeoContext
        from src.platforms import station_layout, write_station_list

        built, _ = self._build(osm=self._station_osm())
        geo = GeoContext.from_bbox(BBox(0.0, 0.0, 100.0, 100.0))
        with tempfile.TemporaryDirectory() as tmp:
            path = write_station_list(station_layout(built, self.plan, self.rails), geo, Path(tmp))
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["station"]["name"], "Teststad")
        self.assertEqual(data["platforms"][0]["name"], "Perron_1a")
        self.assertEqual(data["stops"][0]["local"], {"x": -10.0, "z": -30.0})
        self.assertEqual(data["tracks"][0]["local"][0], [-50.0, -30.0])
        self.assertEqual(len(data["tracks"][0]["local"]), len(data["tracks"][0]["rail_top_nap"]))

    def test_openstreetmap_railway_tags_are_read(self):
        from src.osm import classify

        self.assertEqual(classify({"railway": "platform", "ref": "1a"}, True), "rail_platform")
        self.assertEqual(classify({"railway": "stop", "ref": "1a"}, False), "rail_stop")
        self.assertEqual(classify({"public_transport": "stop_position", "train": "yes"}, False), "rail_stop")
        # A bus stop's stop position is not a train's.
        self.assertIsNone(classify({"public_transport": "stop_position", "bus": "yes"}, False))
        self.assertEqual(classify({"railway": "station", "name": "X"}, False), "rail_station")

    def test_what_stands_on_a_platform_is_set_on_its_top(self):
        from src.furniture import FurnitureSet
        from src.validate import CheckReport, check_platforms

        built, terrain = self._build()
        xy = np.array([[50.0, 26.0], [30.0, 25.0], [50.0, 40.0]])
        # Placed on the survey before the platform was built: one under its
        # top, one level with it, one on the forecourt behind it.
        ground = np.array([10.5, float(self._rail_top(30.0)) + 0.76, 10.1])
        lifted, moved = built.lift(xy, ground)
        self.assertEqual(moved, 1)
        np.testing.assert_allclose(lifted[:2], self._rail_top(xy[:2, 0]) + 0.76, atol=self.PROFILE_TOL)
        self.assertEqual(lifted[2], 10.1)
        np.testing.assert_allclose(built.top_at([50.0, 50.0], [26.0, 40.0])[:1], lifted[:1])
        self.assertTrue(np.isnan(built.top_at([50.0], [40.0])[0]))

        def verdict(z):
            report = CheckReport()
            things = FurnitureSet(xy=xy, ground_z_nap=z, kind=np.zeros(len(xy), dtype=np.int32))
            check_platforms(report, built, terrain, furniture=things)
            return {c.name: c for c in report.checks}["furniture_on_platforms"].passed

        self.assertTrue(verdict(lifted))
        self.assertFalse(verdict(ground))


class TestVehiclePlacement(unittest.TestCase):
    """Cars and boats are read off the structures that exist because of them."""

    @staticmethod
    def _rect(cx, cy, length, width, angle=0.0):
        half_l, half_w = length / 2, width / 2
        corners = np.array(
            [[-half_l, -half_w], [half_l, -half_w], [half_l, half_w], [-half_l, half_w]]
        )
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        return corners @ rotation.T + np.array([cx, cy])

    def test_the_long_axis_of_a_rotated_bay_is_found(self):
        from src.vehicles import principal_axes

        ring = self._rect(0, 0, 20.0, 2.5, angle=np.radians(30))
        long_axis, _, along, across = principal_axes(ring)

        self.assertAlmostEqual(along, 20.0, places=6)
        self.assertAlmostEqual(across, 2.5, places=6)
        self.assertAlmostEqual(
            abs(np.degrees(np.arctan2(long_axis[1], long_axis[0]))) % 180, 30.0, places=4
        )

    def test_point_in_polygon(self):
        from src.vehicles import points_in_ring

        ring = self._rect(0, 0, 10.0, 4.0)
        points = np.array([[0.0, 0.0], [4.9, 1.9], [5.1, 0.0], [0.0, 2.1]])
        np.testing.assert_array_equal(
            points_in_ring(points, ring), [True, True, False, False]
        )

    def test_a_narrow_bay_parks_cars_nose_to_tail(self):
        from src.vehicles import cars_in_bay

        # 22 m of kerbside bay, 2.4 m deep, running east-west.
        ring = self._rect(0, 0, 22.0, 2.4)
        placed = cars_in_bay(ring, np.random.default_rng(1), occupancy=1.0)

        self.assertGreaterEqual(len(placed), 3)
        for _, _, heading in placed:
            # Aligned with the bay, so along +x.
            self.assertAlmostEqual(np.sin(heading), 0.0, places=1)

    def test_a_deep_bay_parks_cars_nose_in(self):
        from src.vehicles import cars_in_bay

        # 22 m long, 5 m deep: cars face across it, not along it.
        ring = self._rect(0, 0, 22.0, 5.0)
        placed = cars_in_bay(ring, np.random.default_rng(2), occupancy=1.0)

        self.assertGreaterEqual(len(placed), 6)
        for _, _, heading in placed:
            self.assertAlmostEqual(abs(np.cos(heading)), 0.0, places=1)

    def test_no_car_is_placed_outside_the_bay(self):
        from src.vehicles import cars_in_bay, points_in_ring

        ring = self._rect(5.0, -3.0, 18.0, 2.6, angle=np.radians(65))
        placed = cars_in_bay(ring, np.random.default_rng(3), occupancy=1.0)

        self.assertTrue(placed)
        # Jitter can nudge a centre just over the line; a car length cannot.
        centres = np.array([[x, y] for x, y, _ in placed])
        distances = np.linalg.norm(centres - ring.mean(axis=0), axis=1)
        self.assertLess(distances.max(), 9.0)

    def test_a_bay_too_small_for_a_car_gets_none(self):
        from src.vehicles import cars_in_bay

        self.assertEqual(
            cars_in_bay(self._rect(0, 0, 2.0, 2.0), np.random.default_rng(4),
                        occupancy=1.0),
            [],
        )

    def test_occupancy_leaves_gaps(self):
        from src.vehicles import cars_in_bay

        ring = self._rect(0, 0, 200.0, 2.4)
        full = cars_in_bay(ring, np.random.default_rng(5), occupancy=1.0)
        half = cars_in_bay(ring, np.random.default_rng(5), occupancy=0.5)
        self.assertGreater(len(full), len(half))

    def test_a_chain_of_posts_gives_one_boat_per_gap(self):
        """Not one per pair: that would lay a third boat over the other two."""
        from src.vehicles import _nearest_links

        posts = np.array([[0.0, 0.0], [7.0, 0.0], [14.0, 0.0]])
        self.assertEqual(_nearest_links(posts, 3.5, 18.0), [(0, 1), (1, 2)])

    def test_posts_too_far_apart_are_not_a_mooring(self):
        from src.vehicles import _nearest_links

        posts = np.array([[0.0, 0.0], [90.0, 0.0]])
        self.assertEqual(_nearest_links(posts, 3.5, 18.0), [])

    def test_a_boat_goes_on_the_water_side_of_its_posts(self):
        from src.vehicles import boats_between_posts

        # Canal occupying y in [0, 12]; posts along its southern edge.
        canal = np.array([[-50.0, 0.0], [50.0, 0.0], [50.0, 12.0], [-50.0, 12.0]])
        posts = np.array([[0.0, 0.2], [8.0, 0.2]])

        placed = boats_between_posts(
            posts, [canal], np.random.default_rng(6), occupancy=1.0
        )
        self.assertEqual(len(placed), 1)
        x, y, heading, length, beam = placed[0]
        self.assertGreater(y, 0.0, "the boat was put on the bank, not the water")
        self.assertAlmostEqual(x, 4.0, places=1)
        self.assertAlmostEqual(np.sin(heading), 0.0, places=6)
        self.assertAlmostEqual(length, 8.0 * 0.85, places=6)

    def test_a_boat_floats_clear_of_the_bank(self):
        """Testing only the centre left the inboard gunwale up on the quay."""
        from src.vehicles import _float_clear_of_bank, points_in_ring

        canal = np.array([[-50.0, 0.0], [50.0, 0.0], [50.0, 12.0], [-50.0, 12.0]])
        beam = 3.0
        centre = _float_clear_of_bank(
            np.array([0.0, 0.0]), np.array([0.0, 1.0]), beam, [canal]
        )
        self.assertIsNotNone(centre)
        inboard = centre - np.array([0.0, beam * 0.5])
        outboard = centre + np.array([0.0, beam * 0.5])
        self.assertTrue(points_in_ring(inboard[None, :], canal)[0])
        self.assertTrue(points_in_ring(outboard[None, :], canal)[0])

    def test_posts_with_no_water_get_no_boat(self):
        from src.vehicles import boats_between_posts

        posts = np.array([[0.0, 0.0], [8.0, 0.0]])
        self.assertEqual(
            boats_between_posts(posts, [], np.random.default_rng(7), occupancy=1.0),
            [],
        )

    def test_the_spawn_list_heading_is_a_unity_rotation(self):
        """Held anticlockwise from east; Unity wants clockwise from north."""
        import json

        from src.geo import BBox, GeoContext
        from src.vehicles import KIND_CAR, VehicleSet, write_spawn_list

        vehicles = VehicleSet(
            xy=np.array([[136500.0, 455500.0]]),
            z_nap=np.array([2.0]),
            # Pointing north: 90 degrees anticlockwise from east.
            heading=np.array([np.pi / 2]),
            length=np.array([4.3]),
            width=np.array([1.8]),
            kind=np.array([KIND_CAR], dtype=np.int32),
            colour=np.array([0], dtype=np.int32),
        )
        geo = GeoContext.from_bbox(BBox(136000, 455000, 137000, 456000))

        with tempfile.TemporaryDirectory() as tmp:
            path = write_spawn_list(vehicles, geo, Path(tmp))
            payload = json.loads(path.read_text(encoding="utf-8"))

        record = payload["vehicles"][0]
        self.assertEqual(record["kind"], "car")
        self.assertAlmostEqual(record["heading_deg"], 0.0, places=3)


class TestCentringCheck(unittest.TestCase):
    """A lopsided model is not an off-origin model."""

    @staticmethod
    def _centre_of(overhang_near: float, overhang_far: float, bbox: float = 1000.0):
        """The model bounds a given overhang produces, as (centre, span)."""
        low = -bbox / 2 - overhang_near
        high = bbox / 2 + overhang_far
        return 0.5 * (low + high), high - low

    def test_a_symmetric_overhang_is_centred(self):
        from src.validate import _centring_tolerance

        centre, span = self._centre_of(40.0, 40.0)
        self.assertAlmostEqual(centre, 0.0)
        self.assertLessEqual(abs(centre), _centring_tolerance(span, 1000.0))

    def test_all_the_overhang_on_one_side_still_passes(self):
        """One long warehouse near an edge is enough to do this."""
        from src.validate import _centring_tolerance

        centre, span = self._centre_of(80.0, 0.0)
        self.assertAlmostEqual(centre, -40.0)
        self.assertLessEqual(abs(centre), _centring_tolerance(span, 1000.0))

    def test_the_reported_failure_would_now_pass(self):
        """31 m off centre, which the old fixed 30 m limit rejected."""
        from src.validate import _centring_tolerance

        centre, span = self._centre_of(70.0, 7.8)
        self.assertAlmostEqual(centre, -31.1)
        self.assertLessEqual(abs(centre), _centring_tolerance(span, 1000.0))

    def test_a_wrong_origin_is_still_caught(self):
        """It shifts the model without changing its span, so it cannot hide."""
        from src.validate import _centring_tolerance

        # Terrain displaced 200 m east: same span, badly off centre.
        span = 1000.0
        self.assertGreater(200.0, _centring_tolerance(span, 1000.0))

    def test_a_small_offset_is_caught_when_there_is_no_overhang_to_spend(self):
        from src.validate import _centring_tolerance

        # Nothing hangs over, so almost nothing is allowed.
        self.assertLess(_centring_tolerance(1000.0, 1000.0), 1.5)

    def test_the_tolerance_never_exceeds_what_the_span_check_allows(self):
        from src.validate import _centring_tolerance

        # model_span caps the overhang at 120 m, so this caps out near 60.
        self.assertLess(_centring_tolerance(1120.0, 1000.0), 62.0)


class TestFindingBlender(unittest.TestCase):
    """Blender is installed in places PATH never mentions."""

    def test_a_macos_bundle_resolves_to_its_executable(self):
        """`--blender /Applications/Blender.app` is the obvious thing to pass
        on a Mac, and it is a directory rather than a program."""
        import pipeline

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "Blender.app"
            inner = bundle / "Contents" / "MacOS" / "Blender"
            inner.parent.mkdir(parents=True)
            inner.write_text("#!/bin/sh\n")
            self.assertEqual(pipeline.blender_in_bundle(bundle), inner)
            mode, command = pipeline.find_blender(str(bundle))
            self.assertEqual(mode, "executable")
            self.assertEqual(command, [str(inner)])

    def test_a_bundle_without_the_executable_is_not_accepted(self):
        import pipeline

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "Blender.app"
            bundle.mkdir()
            self.assertIsNone(pipeline.blender_in_bundle(bundle))

    def test_the_search_covers_the_places_installers_use(self):
        import pipeline

        joined = " ".join(pipeline.BLENDER_GLOBS)
        # A macOS .app can never be found by a PATH lookup, so it has to be
        # named explicitly; same for the Windows installer's own directory.
        self.assertIn("/Applications/Blender.app/Contents/MacOS/Blender", joined)
        self.assertIn("Blender*.app", joined)
        self.assertIn("Blender Foundation", joined)

    def test_the_failure_says_where_it_looked(self):
        """The old message claimed no Blender to someone who had just installed
        it, and named neither the bundle path nor how to point at one."""
        import pipeline

        import unittest.mock as mock

        with mock.patch.object(pipeline, "search_for_blender", return_value=[]), \
                mock.patch.object(pipeline, "pip_bpy_version", return_value=None):
            with self.assertRaises(SystemExit) as caught:
                pipeline.find_blender(None)

        message = str(caught.exception)
        self.assertIn("Looked in", message)
        self.assertIn("/Applications/Blender.app", message)
        self.assertIn("CPython 3.13", message)


class TestChoosingBlender(unittest.TestCase):
    """Blender 5 wherever there is one; an older one only with a warning."""

    def _choose(self, installed, module):
        import unittest.mock as mock

        import pipeline

        with mock.patch.object(pipeline, "search_for_blender", return_value=list(installed)), \
                mock.patch.object(pipeline, "blender_version", side_effect=installed.get), \
                mock.patch.object(pipeline, "pip_bpy_version", return_value=module):
            with self.assertLogs("pipeline", level="INFO") as logs:
                mode, command = pipeline.find_blender(None)
        return mode, command, " ".join(logs.output)

    def test_an_installed_blender_5_comes_first(self):
        mode, command, said = self._choose(
            {"/opt/blender-4.2/blender": (4, 2, 3), "/opt/blender-5.2/blender": (5, 2, 3)},
            (5, 2, 3),
        )
        self.assertEqual((mode, command), ("executable", ["/opt/blender-5.2/blender"]))
        self.assertIn("5.2.3", said)

    def test_the_pip_module_wins_over_an_old_install(self):
        """The machine that still has Blender 4.2 in Program Files."""
        import sys

        mode, command, said = self._choose({"C:/Blender 4.2/blender.exe": (4, 2, 0)}, (5, 2, 3))
        self.assertEqual((mode, command), ("bpy", [sys.executable]))

    def test_an_old_blender_is_used_but_named(self):
        mode, command, said = self._choose({"/usr/bin/blender": (4, 2, 0)}, None)
        self.assertEqual(command, ["/usr/bin/blender"])
        self.assertIn("WARNING", said)
        self.assertIn("no kerbs", said)

    def test_the_versions_are_read_without_loading_blender(self):
        import pipeline

        version = pipeline.pip_bpy_version()
        self.assertTrue(version is None or isinstance(version, tuple))
        self.assertNotIn("bpy", sys.modules)


class TestBag3dTiles(unittest.TestCase):
    """The way round an api.3dbag.nl outage."""

    def test_a_tile_id_becomes_its_path(self):
        from src.bag3d_tiles import tile_url

        self.assertEqual(
            tile_url(
                "10/490/596",
                base_url="https://data.3dbag.nl/{version}/tiles",
                version="v20250903",
            ),
            "https://data.3dbag.nl/v20250903/tiles/10/490/596/"
            "10-490-596.city.json.gz",
        )

    def test_a_malformed_tile_id_is_refused(self):
        from src.bag3d_tiles import tile_url

        with self.assertRaises(ValueError):
            tile_url("10/490", base_url="x/{version}", version="v1")

    def test_the_cache_is_shared_between_areas(self):
        """The point of it: one build warms the cache for the next."""
        from src.bag3d_tiles import cache_dir_for

        dom = cache_dir_for(Path("work/utrecht_dom"), "v20250903")
        cs = cache_dir_for(Path("work/utrecht_cs"), "v20250903")
        self.assertEqual(dom, cs)
        self.assertEqual(dom.name, "v20250903")

    def test_versions_do_not_share_a_cache(self):
        from src.bag3d_tiles import cache_dir_for

        self.assertNotEqual(
            cache_dir_for(Path("work/a"), "v20250903"),
            cache_dir_for(Path("work/a"), "v20241216"),
        )

    def test_buildings_outside_the_bbox_are_skipped_on_their_extent(self):
        """A tile covers far more than the bbox; parsing it all is the cost."""
        from src.bag3d_tiles import _extent_misses
        from src.geo import BBox

        bbox = BBox(136000, 455000, 137000, 456000)
        inside = [136400, 455400, 0.0, 136420, 455430, 12.0]
        overlapping = [136990, 455400, 0.0, 137400, 455430, 12.0]
        east = [137200, 455400, 0.0, 137300, 455430, 12.0]
        south = [136400, 454000, 0.0, 136420, 454500, 12.0]
        self.assertFalse(_extent_misses(inside, bbox))
        self.assertFalse(_extent_misses(overlapping, bbox))
        self.assertTrue(_extent_misses(east, bbox))
        self.assertTrue(_extent_misses(south, bbox))
        # No extent means it cannot be ruled out, so it has to be parsed.
        self.assertFalse(_extent_misses(None, bbox))

    def test_a_tile_reads_whether_or_not_it_arrived_gzipped(self):
        """data.3dbag.nl sends Content-Encoding: gzip, so requests hands the
        tile over as plain JSON; a tile from elsewhere may still be gzip."""
        import gzip

        from src.bag3d_tiles import read_tile
        from src.buildings import BuildingSet
        from src.geo import BBox

        document = json.dumps({
            "transform": {"scale": [1, 1, 1], "translate": [0, 0, 0]},
            "CityObjects": {"far": {"type": "Building", "geographicalExtent": [0, 0, 0, 1, 1, 1]}},
            "vertices": [],
        }).encode()
        bbox = BBox(136000, 455000, 137000, 456000)
        with tempfile.TemporaryDirectory() as tmp:
            for name, payload in (("plain", document), ("packed", gzip.compress(document))):
                path = Path(tmp) / f"{name}.city.json.gz"
                path.write_bytes(payload)
                self.assertEqual(read_tile(path, bbox, "2.2", BuildingSet(lod="2.2")), 1)

    def test_an_unknown_source_name_is_refused(self):
        from src.buildings import fetch_buildings
        from src.geo import BBox

        with self.assertRaises(ValueError) as caught:
            fetch_buildings(
                BBox(136000, 455000, 137000, 456000),
                buildings_cfg={"lod": "2.2", "sources": ["api", "smoke-signal"]},
            )
        self.assertIn("smoke-signal", str(caught.exception))

    def test_the_default_order_tries_the_api_then_the_tiles(self):
        from src.config import DEFAULTS

        self.assertEqual(DEFAULTS["buildings"]["sources"], ["api", "tiles"])

    def test_the_shared_vertex_array_is_used_as_given(self):
        """Decoding a tile's vertices once per building costs more than the
        download, so _extract_feature has to accept them pre-decoded."""
        import inspect

        from src.buildings import _extract_feature

        self.assertIn("vertices", inspect.signature(_extract_feature).parameters)


class TestDependencies(unittest.TestCase):
    """A package added to requirements.txt reaches environments set up before it."""

    def test_the_checked_packages_are_the_required_ones(self):
        import re

        from src.dependencies import REQUIRED

        listed = {}
        for line in (REPO_ROOT / "requirements.txt").read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if not line or ";" in line:  # bpy carries a marker and is optional
                continue
            name, minimum = re.match(r"([A-Za-z0-9_.-]+)\s*>=\s*([0-9.]+)", line).groups()
            listed[name.lower()] = minimum
        checked = {package.lower(): minimum for _, package, minimum in REQUIRED}
        self.assertEqual(checked, listed)

    def test_a_missing_or_old_package_is_named(self):
        import importlib.metadata
        import importlib.util
        from unittest import mock

        from src import dependencies

        self.assertEqual(dependencies.missing_dependencies(), [])
        real_find, real_version = importlib.util.find_spec, importlib.metadata.version
        with mock.patch.object(
            importlib.util, "find_spec",
            lambda name, *a: None if name == "shapely" else real_find(name, *a),
        ), mock.patch.object(
            importlib.metadata, "version",
            lambda name: "1.23.5" if name == "numpy" else real_version(name),
        ):
            problems = dependencies.missing_dependencies()
        self.assertEqual(problems, [
            "numpy 1.23.5 is too old; 1.24 or newer is needed",
            "shapely is not installed",
        ])

    def test_the_pipeline_stops_at_once_and_says_how_to_fix_it(self):
        import subprocess

        hide = (
            "import importlib.util as u, runpy, sys\n"
            "real = u.find_spec\n"
            "u.find_spec = lambda n, *a: None if n == 'shapely' else real(n, *a)\n"
            "sys.argv = ['pipeline.py', '--config', 'config.json']\n"
            "runpy.run_path('pipeline.py', run_name='__main__')\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", hide], cwd=str(REPO_ROOT),
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("shapely is not installed", done.stderr)
        self.assertIn("-m pip install -r", done.stderr)

    def test_the_windows_launcher_can_install_python_itself(self):
        """Python 3.13 is the step colleagues get stuck on, so the launcher
        offers to install it: per user, PATH untouched, and only a file whose
        hash matches the one python.org published."""
        raw = (REPO_ROOT / "Start TerreinLab.bat").read_bytes()
        # cmd.exe reads a batch file in blocks and can miss a label in an
        # LF-only file, so every line ends CRLF.
        self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"))
        text = raw.decode("ascii")
        labels = set(re.findall(r"(?im)^:([A-Za-z_]+)\s*$", text))
        targets = set(re.findall(r"(?i)\b(?:goto|call)\s+:([A-Za-z_]+)", text)) - {"eof"}
        self.assertEqual(targets - labels, set(), "a goto or call with no label")
        self.assertIn("choice /c YN", text)
        for flag in ("InstallAllUsers=0", "PrependPath=0", "Include_launcher=0"):
            self.assertIn(flag, text)
        digest = re.search(r'set "PY_SHA256=([0-9a-f]{64})"', text)
        self.assertIsNotNone(digest, "the installer is not pinned to a hash")
        self.assertIn("Get-FileHash", text)
        # The hash check sits between the download and the install.
        self.assertLess(text.index("Get-FileHash"), text.index("start \"\" /wait \"%PY_SETUP%\""))
        self.assertIn(r"%LOCALAPPDATA%\Programs\Python\Python313\python.exe", text)
        self.assertIn('set "PY_VERSION=3.13.', text)

    def test_the_launchers_all_ask_for_the_python_blender_5_needs(self):
        """bpy 5.1 and later is published for CPython 3.13 alone. A launcher
        still asking for 3.11 builds an environment pip cannot put Blender 5
        in, and one left from before keeps its old Blender: each rebuilds an
        environment on another Python."""
        requirement = next(
            line for line in (REPO_ROOT / "requirements.txt").read_text().splitlines()
            if line.startswith("bpy")
        )
        self.assertIn(">=5.2", requirement)
        self.assertIn('python_version >= "3.13" and python_version < "3.14"', requirement)
        for launcher in ("Start TerreinLab.bat", "start-terreinlab.sh",
                         "Start TerreinLab.command"):
            text = (REPO_ROOT / launcher).read_text()
            with self.subTest(launcher=launcher):
                self.assertIn("sys.version_info[:2]==(3,13)", text)
                self.assertNotIn("3.11", text)
                self.assertNotIn("(3,11)", text)
                self.assertIn("Rebuilding the private Python environment", text)

    def test_the_launchers_reinstall_when_requirements_change(self):
        """They used to install once and stamp it done, so an update that
        added shapely never reached a team member's existing environment."""
        for launcher, compare in (
            ("Start TerreinLab.bat", 'fc /b requirements.txt "%STAMP%"'),
            ("start-terreinlab.sh", 'cmp -s requirements.txt "$STAMP"'),
            ("Start TerreinLab.command", 'cmp -s requirements.txt "$STAMP"'),
        ):
            text = (REPO_ROOT / launcher).read_text()
            self.assertIn(compare, text, launcher)
            self.assertIn("requirements.txt", text.split(compare, 1)[1].split("pip install -r", 1)[1])
            self.assertNotIn("echo installed", text, launcher)


class TestConfig(unittest.TestCase):
    def test_shipped_config_loads(self):
        config = load_config(REPO_ROOT / "config.json")
        self.assertEqual(config.bbox.width, 1000.0)
        self.assertEqual(config.geo.origin, (136500.0, 455500.0))
        self.assertEqual(config.warnings, [])
        self.assertEqual(config.terrain["grid_m"], 2.0)

    def test_an_old_config_still_loads_and_says_what_changed(self):
        """A config written for the adaptive terrain and the old road mesher
        loads, and every setting that now does nothing is named, with what
        took its place, rather than being ignored without a word."""
        old = {
            "name": "old",
            "bbox": {"crs": "EPSG:28992", "xmin": 136000, "ymin": 455000,
                     "xmax": 137000, "ymax": 456000},
            "terrain": {"mesh_vertices_per_side": 513, "quads": True,
                        "breaklines": ["roads"]},
            "surfaces": {"road_max_edge_m": 8.0},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.json"
            path.write_text(json.dumps(old))
            with self.assertLogs("src.config", level="WARNING"):
                config = load_config(path)
        said = " ".join(config.warnings)
        for key in ("terrain.mesh_vertices_per_side", "terrain.quads",
                    "terrain.breaklines", "surfaces.road_max_edge_m"):
            self.assertIn(key, said)
        self.assertIn("grid_m", said)
        self.assertEqual(config.terrain["grid_m"], 2.0)

    def test_a_detail_level_in_a_config_file_and_an_explicit_setting(self):
        """The level fills in; whatever the file also sets wins."""
        raw = {
            "name": "lvl",
            "bbox": {"crs": "EPSG:28992", "xmin": 136000, "ymin": 455000,
                     "xmax": 137000, "ymax": 456000},
            "detail": "draft",
            "terrain": {"grid_m": 3.0},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(raw))
            config = load_config(path)
        self.assertEqual(config.terrain["grid_m"], 3.0)
        self.assertEqual(config.aerial["size_px"], 2000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(dict(raw, detail="extreme")))
            with self.assertRaises(ValueError):
                load_config(path)

    def _load(self, raw: dict):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(raw))
            return load_config(path)

    BBOX = {"crs": "EPSG:28992", "xmin": 136000, "ymin": 455000,
            "xmax": 137000, "ymax": 456000}

    def test_the_default_style_is_the_modellers(self):
        """Layered unless asked: water fetched (for the ditches), no
        street-by-street road meshes, no parked cars, and object names
        prefixed after the area."""
        config = self._load({"name": "hazeldonk_west", "bbox": self.BBOX})
        self.assertEqual(config.style, "layered")
        self.assertTrue(config.surfaces["water"])
        self.assertFalse(config.surfaces["road_geometry"])
        self.assertEqual(config.terrain["feature_edges"], [])
        self.assertFalse(config.vehicles["cars"])
        self.assertEqual(config.layered["prefix"], "Hazeldonk_West")
        self.assertEqual(config.as_dict()["style"], "layered")
        survey = self._load({"name": "x", "bbox": self.BBOX, "style": "Survey"})
        self.assertEqual(survey.style, "survey")
        self.assertTrue(survey.surfaces["water"])
        self.assertTrue(survey.surfaces["road_geometry"])

    def test_a_style_preset_gives_way_except_where_it_cannot(self):
        """Cars can be asked for in the layered style; the survey style's road
        meshes cannot, since the layered ground makes its own roads, and the
        file is told so."""
        raw = {"name": "x", "bbox": self.BBOX, "vehicles": {"cars": True},
               "surfaces": {"road_geometry": True}}
        with self.assertLogs("src.config", level="WARNING") as logs:
            config = self._load(raw)
        self.assertTrue(config.vehicles["cars"])
        self.assertFalse(config.surfaces["road_geometry"])
        self.assertIn("surfaces.road_geometry", " ".join(logs.output))
        self.assertTrue(
            self._load({**raw, "style": "survey"}).surfaces["road_geometry"]
        )

    def test_the_layered_settings_are_checked(self):
        base = {"name": "x", "bbox": self.BBOX}
        with self.assertRaises(ValueError):
            self._load({**base, "style": "handmade"})
        for bad in ({"tolerance_m": 0}, {"outline_m": -0.1}, {"square_m": 0},
                    {"curb": {"height_offset_curb_m": 0.2}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self._load({**base, "layered": bad})
        # The zones and the lifts went with the terrain under the layers: a
        # file that still sets them loads, and says so.
        with self.assertLogs("src.config", level="WARNING") as logs:
            config = self._load({**base, "layered": {"focus_m": 100.0, "road_lift_m": 0.05}})
        said = " ".join(logs.output)
        self.assertIn("layered.focus_m no longer does anything", said)
        self.assertIn("layered.road_lift_m no longer does anything", said)
        config = self._load({**base, "layered": {"prefix": " Tankstation ",
                                                 "tolerance_m": "0.25"}})
        self.assertEqual(config.layered["prefix"], "Tankstation")
        self.assertEqual(config.layered["tolerance_m"], 0.25)
        self.assertEqual(config.layered["curb"]["height_m"], 0.15)

    def test_an_area_name_makes_a_clean_prefix(self):
        from src.config import default_prefix

        self.assertEqual(default_prefix("hazeldonk_west"), "Hazeldonk_West")
        self.assertEqual(default_prefix("A12 knooppunt-Gouwe"), "A12_Knooppunt_Gouwe")
        self.assertEqual(default_prefix("café de Ĳssel/2"), "Cafe_De_IJssel2")
        self.assertEqual(default_prefix("__"), "Area")

    def test_defaults_fill_in_missing_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "minimal.json"
            path.write_text(
                json.dumps(
                    {
                        "name": "minimal",
                        "bbox": {
                            "crs": "EPSG:28992",
                            "xmin": 136000,
                            "ymin": 455000,
                            "xmax": 137000,
                            "ymax": 456000,
                        },
                    }
                )
            )
            config = load_config(path)
            self.assertEqual(config.aerial["size_px"], 4096)
            self.assertEqual(config.buildings["lod"], "2.2")
            self.assertEqual(config.terrain["ahn_model"], "DTM")

    def test_bad_ahn_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(
                json.dumps(
                    {
                        "name": "bad",
                        "bbox": {
                            "xmin": 136000,
                            "ymin": 455000,
                            "xmax": 137000,
                            "ymax": 456000,
                        },
                        "terrain": {"ahn_model": "LIDAR"},
                    }
                )
            )
            with self.assertRaises(ValueError):
                load_config(path)


class TestBlenderStageIsolation(unittest.TestCase):
    """The Blender scripts may only use what Blender itself bundles.

    When Blender is a real application rather than the pip module, it runs its
    own Python: none of this pipeline's dependencies are importable there. That
    cannot be caught by running the pipeline here, because the pip-bpy path
    shares this interpreter and every import resolves, so it is checked
    statically instead.
    """

    BUNDLED = {
        "bpy", "numpy", "mathutils", "bmesh", "gpu", "aud",
        "addon_utils", "bpy_extras", "bl_ui",
        # In Blender's own scripts/modules, beside bpy_extras: the problem
        # overlay in maptile_tools.py draws with it.
        "gpu_extras",
    }

    @staticmethod
    def _imported_modules(path: Path) -> set[str]:
        import ast

        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    modules.add(node.module.split(".")[0])
                elif node.level:
                    modules.add(f"<relative:{node.module}>")
        return modules

    def test_blender_scripts_import_nothing_extra(self):
        scripts = sorted((REPO_ROOT / "blender").glob("*.py"))
        self.assertTrue(scripts, "no Blender scripts found")
        # A script may import another one beside it -- process.py writes the
        # 3D view with web_export.py -- because that one is held to this
        # same rule here.
        allowed = self.BUNDLED | set(sys.stdlib_module_names) | {s.stem for s in scripts}

        for script in scripts:
            extra = self._imported_modules(script) - allowed
            self.assertEqual(
                extra,
                set(),
                f"{script.name} imports {sorted(extra)}, which Blender does not "
                f"bundle. Move that work into src/ and pass the result through "
                f"the intermediate files.",
            )

    def test_blender_scripts_do_not_import_the_pipeline(self):
        """They read intermediate files, so they never need src/."""
        for script in sorted((REPO_ROOT / "blender").glob("*.py")):
            modules = self._imported_modules(script)
            self.assertNotIn("src", modules, f"{script.name} imports src")
            self.assertFalse(
                any(m.startswith("<relative:") for m in modules),
                f"{script.name} uses a relative import",
            )


def _blender_mesh_calls():
    """Run every Blender builder against synthetic input, offline.

    Yields `(function name, calls, error)`. Each call records the shapes handed
    to `build_mesh_object`, so the contract can be checked without Blender.

    The Blender stage is the one part of this pipeline the test suite cannot
    execute: it needs `bpy`, which is 880 MB and one CPython only. So the
    functions are exec'd against a stubbed `build_mesh_object` and stubbed
    materials instead, which is enough to catch the shape mistakes -- and one
    of those shipped: `build_structures` welded its corners and then handed
    Blender loop indices for the unwelded buffer, which killed a real run with
    "Array length mismatch (got 210, expected more)".
    """
    import tempfile

    calls: list[dict] = []

    def record(name, vertices, loops, starts, totals, uvs, mats, materials, **kw):
        extra = kw.get("extra_uvs") or {}
        calls.append({
            "object": name,
            "vertices": len(vertices),
            "loops": len(loops),
            "uvs": len(uvs),
            # Every extra UV map is per loop too.
            "extra_uvs": [len(values) for values in extra.values()],
            "polygons": len(starts),
            "totals": len(totals),
            "loop_total_sum": int(np.sum(totals)),
            "material_indices": len(mats),
            "materials": len(materials),
            "max_index": int(np.max(loops)) if len(loops) else -1,
        })

    namespace = _stubbed_process(record)

    rng = np.random.default_rng(11)
    folder = Path(tempfile.mkdtemp())
    yield from _run_blender_builders(namespace, calls, rng, folder)


def _stubbed_process(record):
    """blender/process.py's functions, exec'd against stubs instead of bpy.

    `record(name, vertices, loops, starts, totals, uvs, mats, materials, **kw)`
    stands in for `build_mesh_object` and sees what each builder hands it.
    """
    import re

    source = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")

    class FakeAttributes:
        """Mesh attributes: created and filled, never read back here."""

        @staticmethod
        def new(name, kind, domain):
            class Attribute:
                class data:  # noqa: N801 - mirrors bpy
                    @staticmethod
                    def foreach_set(key, values):
                        pass
            return Attribute

    class FakeMesh:
        attributes = FakeAttributes

    class Stub(str):
        """What the builders get back: a name they can also set things on."""

        data = FakeMesh

        def __setitem__(self, key, value):
            self.__dict__[key] = value

        def __getitem__(self, key):
            return self.__dict__[key]

    def stub(name, *args, **kw):
        record(name, *args, **kw)
        return Stub(name)

    class FakeObject(dict):
        """Enough of a Blender object for a builder to place and name it."""

        def __init__(self, name, data=None):
            super().__init__()
            self.name = name
            self.data = data
            self.location = (0.0, 0.0, 0.0)
            self.rotation_euler = [0.0, 0.0, 0.0]
            self.scale = (1.0, 1.0, 1.0)
            self.parent = None

    class FakeBpy:
        class data:  # noqa: N801 - mirrors bpy.data
            class objects:  # noqa: N801
                @staticmethod
                def new(name, data):
                    return FakeObject(name, data)

                @staticmethod
                def remove(obj):
                    pass

        class context:  # noqa: N801 - mirrors bpy.context
            class scene:  # noqa: N801
                class collection:  # noqa: N801
                    class objects:  # noqa: N801
                        @staticmethod
                        def link(obj):
                            pass

    namespace = {
        "np": np, "Path": Path, "log": lambda *a: None, "bpy": FakeBpy,
        "build_mesh_object": stub,
        "make_material": lambda *a, **k: "M",
        "make_textured_material": lambda *a, **k: "M",
        "make_plain_material": lambda *a, **k: "M",
    }
    # Pull in every helper the builders lean on, in file order.
    for match in re.finditer(r"\ndef (\w+)\(.*?\n(?=\ndef |\n# ---|\Z)", source, re.S):
        # Stubbed above, and the real ones need bpy.
        if match.group(1) in ("build_mesh_object", "make_plain_material"):
            continue
        try:
            exec(match.group(0), namespace)  # noqa: S102 - our own source
        except Exception:  # noqa: BLE001 - helpers needing bpy are not our target
            pass
    return namespace


def _run_blender_builders(namespace, calls, rng, folder):
    """Feed each builder in `namespace` synthetic input; see _blender_mesh_calls."""
    n = 12
    xy = np.column_stack([rng.uniform(0, 200, n), rng.uniform(0, 200, n)])
    # A strip sharing corners along its length, so a weld has something to
    # merge. Random triangles share nothing and would let a broken weld pass.
    strip = np.array([[i * 4.0, 0.0, 0.0] for i in range(n // 2 + 1)]
                     + [[i * 4.0, 6.0, 0.0] for i in range(n // 2 + 1)])
    top = n // 2 + 1
    quads = [[i, i + 1, top + i + 1, top + i] for i in range(n // 2)]
    triangles = np.array(
        [[strip[a], strip[b], strip[c]] for a, b, c, d in quads]
        + [[strip[a], strip[c], strip[d]] for a, b, c, d in quads]
    )
    n = len(triangles)

    np.savez(folder / "trees.npz", xy=xy, ground_z_nap=np.zeros(n),
             height_m=rng.uniform(3, 20, n), crown_radius_m=rng.uniform(1, 4, n),
             trunk_height_m=rng.uniform(1, 3, n), detected=np.arange(n) >= 5)
    np.savez(folder / "furniture.npz", xy=xy, ground_z_nap=np.zeros(n),
             kind=np.arange(n) % 14)
    verts = triangles.reshape(-1, 3)
    np.savez(folder / "barriers.npz", vertices=verts,
             triangles=np.arange(len(verts)).reshape(-1, 3).astype(np.int32),
             material=np.zeros(n, np.int32), kind=(np.arange(n) % 3).astype(np.int32),
             material_names=np.array(["brick", "hedge", "metal"], dtype=str),
             kind_names=np.array(["wall", "hedge", "fence"], dtype=str),
             # The fattened physics proxy, in its own buffer: no UVs and no
             # materials, because it is never drawn.
             collision_vertices=verts + np.array([0.0, 0.0, 0.0]),
             collision_triangles=np.arange(len(verts)).reshape(-1, 3).astype(np.int32),
             collision_thickness_m=np.float64(0.30))
    np.savez(folder / "structures.npz", tris=triangles,
             tri_kind=(np.arange(n) % 2).astype(np.int32))
    np.savez(folder / "rails.npz",
             ballast_tris=triangles, ballast_kind=np.zeros(n, np.int32),
             ballast_uv=rng.uniform(0, 1, (n * 3, 2)),
             rail_tris=triangles, rail_kind=np.zeros(n, np.int32),
             rail_uv=rng.uniform(0, 1, (n * 3, 2)))
    np.savez(folder / "vehicles.npz", xy=xy, z_nap=np.zeros(n),
             heading=rng.uniform(0, 6, n), length=np.full(n, 4.2),
             width=np.full(n, 1.8), kind=np.zeros(n, np.int32),
             colour=rng.integers(0, 4, n))
    # Traffic signs as the Python side builds them: a pole and two plates.
    from src.signs import _Mesh
    sign_mesh = _Mesh()
    sign_mesh.prism(5.0, 5.0, -0.15, 3.0, 0.03, (0.01, 0.99))
    sign_mesh.plate(5.0, 5.0, 0.4, 2.2, 0.6, 0.6, (0.1, 0.1, 0.2, 0.2),
                    (0.3, 0.3, 0.4, 0.4), 0.05, 0.012)
    sign_mesh.plate(5.0, 5.0, 3.5, 2.2, 0.6, 0.2, (0.5, 0.5, 0.6, 0.6),
                    (0.01, 0.99, 0.01, 0.99), 0.05, 0.012)
    sign_vertices, sign_loops, sign_sizes, sign_uv = sign_mesh.arrays()
    np.savez(folder / "signs.npz", vertices=sign_vertices, loops=sign_loops,
             sizes=sign_sizes, uv=sign_uv, pole_xy=np.array([[5.0, 5.0]]),
             pole_ground=np.zeros(1), pole_top=np.array([2.8]))
    # A real road network, from the real mesher: a T-junction.
    _, street = _build_street()
    np.savez(folder / "roads.npz", **street.to_npz_fields(), road_lift_m=0.03)
    # A building with a road under it, cut and saved by the real code, so its
    # tunnel lining rides along in its own material slot.
    import shapely

    from src.buildings import save_buildings

    _, _, passing = _building_over([(shapely.box(8, -5, 14, 15), "road")])
    save_buildings(passing, folder / "buildings.npz")

    scene = {
        "origin_rd": [100.0, 100.0],
        "ground_z_offset_nap": 0.0,
        "aerial": {"bbox_local": [-200.0, -200.0, 200.0, 200.0]},
        "trees": {"file": "trees.npz", "texture": "t.png"},
        "furniture": {"file": "furniture.npz", "texture": "f.png",
                      "atlas_uv": {}},
        "signs": {"file": "signs.npz", "texture": "s.png"},
        "barriers": {"file": "barriers.npz", "texture": "f.png"},
        "structures": {"file": "structures.npz", "kind_names": {"0": "bridge"}},
        "rails": {"file": "rails.npz", "kind_names": {"0": "track"}},
        "vehicles": {"file": "vehicles.npz", "texture": "v.png"},
        "surfaces": {"file": "roads.npz",
                     "road_class_names": {"1": "road_asphalt", "8": "footpath",
                                          "12": "kerb"}},
        "export": {"collision": True, "collision_tree_crowns": True},
        "buildings": {"file": "buildings.npz"},
        "facade": {"floor_height_m": 3.0, "ground_floor_height_m": 3.6},
    }

    for name, args in (
        ("build_buildings", (scene, folder, ["M"], "M", ["M"], "M")),
        ("build_trees", (scene, folder, "M")),
        ("build_furniture", (scene, folder, "M")),
        ("build_signs", (scene, folder, "M")),
        ("build_barriers", (scene, folder, "M")),
        ("build_structures", (scene, folder, "M")),
        ("build_rails", (scene, folder, "M")),
        ("build_vehicles", (scene, folder, "M")),
        ("build_roads", (scene, folder, lambda *a, **k: "M")),
        ("build_collision", (scene, folder)),
    ):
        function = namespace.get(name)
        if function is None:
            yield name, [], "not found in process.py"
            continue
        calls.clear()
        try:
            function(*args)
        except TypeError as exc:
            # A signature this harness does not know about is worth saying so
            # rather than passing quietly.
            yield name, list(calls), f"{type(exc).__name__}: {exc}"
            continue
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            yield name, list(calls), f"{type(exc).__name__}: {exc}"
            continue
        yield name, list(calls), None


class TestTreeShape(unittest.TestCase):
    """A tree used to be a sphere on a prism, which reads as a lollipop.

    None of this is about triangle count for its own sake -- the budget barely
    moved, from 42 to 46 triangles a tree on a real height mix. It is about a
    wooded square kilometre not being fifteen thousand copies of one ball.
    """

    @staticmethod
    def _shapes():
        import re

        source = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
        namespace = {"np": np}
        for constant in ("TREE_TRUNK_FRACTIONS", "TREE_SHAPES_PER_KIND"):
            line = re.search(rf"\n{constant} = .*\n", source)
            assert line is not None, f"{constant} moved"
            exec(line.group(0), namespace)  # noqa: S102 - our own source
        for name in ("_octahedron_canopy", "_tree_dice", "_lobed_crown",
                     "_tree_instance", "_shape_lean", "_unit_tree",
                     "_tree_group_mesh"):
            body = re.search(rf"\ndef {name}\(.*?\n(?=\ndef |\n# )", source, re.S)
            assert body is not None, f"{name} moved"
            exec(body.group(0), namespace)  # noqa: S102 - our own source
        return namespace

    @staticmethod
    def _one(namespace, x, y, height):
        fields = (
            np.array([[x, y]]), np.zeros(1), np.array([float(height)]),
            np.array([float(np.clip(0.26 * height, 0.8, 7.0))]),
            np.array([float(np.clip(0.38 * height, 0.6, 6.0))]),
        )
        return namespace["_tree_group_mesh"](
            np.ones(1, dtype=bool), fields, (x, y, 0.0), np.random.default_rng(1)
        )

    def test_a_tree_is_the_same_tree_every_run(self):
        """Shape comes from the position, not from a running generator. Turning
        detection off, or rebuilding one group and not the other, must not
        reshape the trees that were already there -- and a sequential generator
        cannot promise that, because the order it is drawn in changes with the
        membership."""
        namespace = self._shapes()
        dice = namespace["_tree_dice"]

        self.assertEqual(dice(193627.9, 445301.6), dice(193627.9, 445301.6))
        self.assertNotEqual(dice(193627.9, 445301.6), dice(193628.9, 445301.6))

        rolls = np.array([dice(x, y) for x, y in
                          zip(np.linspace(0, 5000, 400), np.linspace(700, 90, 400))])
        self.assertTrue((rolls >= 0).all() and (rolls < 1).all())
        for column in range(rolls.shape[1]):
            self.assertGreater(
                float(rolls[:, column].std()), 0.2,
                f"die {column} barely varies, so every tree gets the same roll",
            )

    def test_a_mature_crown_is_not_convex(self):
        """One deformed ellipsoid is still an ellipsoid: push it about as much
        as you like and the outline stays convex, which is what makes a
        lollipop a lollipop. The reference is the billowy mass photogrammetry
        gives you, and the only way to an outline like that is more than one
        lump."""
        namespace = self._shapes()
        big, _, _ = self._one(namespace, 5000.0, 900.0, 20.0)
        small, _, _ = self._one(namespace, 5000.0, 900.0, 8.0)
        crown_big = big[15:]
        crown_small = small[15:]

        # Two lobes on the mature tree, one on the young one, so the vertex
        # count doubles rather than the shape merely stretching.
        self.assertEqual(
            len(crown_big), 2 * len(crown_small),
            f"a 20 m crown has {len(crown_big)} vertices against "
            f"{len(crown_small)} on an 8 m one, so it is not lobed",
        )
        # And the lobes are offset from each other rather than stacked.
        half = len(crown_big) // 2
        first = crown_big[:half].mean(axis=0)
        second = crown_big[half:].mean(axis=0)
        self.assertGreater(
            float(np.linalg.norm(first - second)), 1.0,
            "the two lobes sit on top of one another, which is one lobe",
        )
        # Sideways, not merely one above the other: two lobes stacked on the
        # axis are still a single round outline seen from above, and the
        # billowy look is what this is for.
        self.assertGreater(
            float(np.linalg.norm(first[:2] - second[:2])), 1.0,
            f"the lobes are only {np.linalg.norm(first[:2] - second[:2]):.2f} m "
            f"apart in plan, so the crown is round from above",
        )

    def test_no_two_crowns_are_the_same_shape(self):
        """Two trees of the same height next to each other have to differ, or a
        row of them reads as one asset repeated."""
        namespace = self._shapes()
        # Two broadleaves of identical size, at different positions.
        found = []
        for x in np.arange(1000.0, 1400.0, 3.0):
            if namespace["_tree_dice"](x, 500.0)[2] >= 0.34:
                found.append(x)
            if len(found) == 2:
                break
        self.assertEqual(len(found), 2, "could not find two broadleaves")

        first, _, _ = self._one(namespace, found[0], 500.0, 14.0)
        second, _, _ = self._one(namespace, found[1], 500.0, 14.0)
        # Compare the crowns about their own centres, so position is not the
        # difference being measured. The trunk is three rings of five vertices
        # and the crown is appended after it, so the tail is exactly the crown
        # -- a height cut picks different counts once the crowns differ, which
        # is the thing being measured.
        a, b = first[15:], second[15:]
        self.assertEqual(len(a), len(b), "the two crowns are not comparable")
        spread = np.abs((a - a.mean(axis=0)) - (b - b.mean(axis=0))).max()
        self.assertGreater(
            float(spread), 0.15,
            f"two crowns differ by {spread:.3f} m, which is one asset twice",
        )

    def test_a_crown_is_not_a_ball(self):
        """The deformation has to actually deform. An ellipsoid is a lollipop
        at any distance you can still see the trunk at."""
        namespace = self._shapes()
        for x in np.arange(2000.0, 2400.0, 3.0):
            if namespace["_tree_dice"](x, 800.0)[2] >= 0.34:
                break
        # A young tree, deliberately: it gets one lobe, so the deformation is
        # the only thing that can make its crown irregular. On a lobed crown
        # the lobes supply the spread and the wobble could be gone entirely.
        vertices, _, _ = self._one(namespace, x, 800.0, 9.0)
        crown = vertices[15:]
        centre = crown.mean(axis=0)
        radius = np.linalg.norm(crown - centre, axis=1)
        # A sphere has one radius; a lobed crown has a spread of them.
        self.assertGreater(
            float(radius.std() / radius.mean()), 0.12,
            "every crown vertex is the same distance out, so it is a ball",
        )

    def test_a_tree_stands_on_the_ground(self):
        """Whatever the species, the trunk reaches the ground and the crown is
        above it. A tree floating is worse than a tree missing."""
        namespace = self._shapes()
        for height in (3.0, 5.0, 9.0, 18.0, 28.0):
            for x in (1500.0, 1503.0):
                vertices, faces, uvs = self._one(namespace, x, 600.0, height)
                # The flared foot sinks a hundredth of the tree's height in,
                # so it meets the ground rather than standing on it.
                self.assertAlmostEqual(
                    float(vertices[:, 2].min()), -0.01 * height, places=6,
                    msg=f"a {height:.0f} m tree does not meet the ground",
                )
                self.assertLessEqual(
                    float(vertices[:, 2].max()), height + 0.6,
                    f"a {height:.0f} m tree is {vertices[:, 2].max():.1f} m tall",
                )
                self.assertGreater(float(vertices[:, 2].max()), height * 0.6)
                self.assertEqual(len(uvs), len(faces) * 3)

    def test_detail_follows_size(self):
        """A sapling is not worth the geometry of the oak next to it. The
        saving is in the lobe count rather than in a coarser primitive: a
        cheaper ball only ever looked like a gem on a stick."""
        namespace = self._shapes()
        counts = {
            height: len(self._one(namespace, 3000.0, 400.0, height)[1])
            for height in (5.0, 20.0)
        }
        self.assertLess(
            counts[5.0], counts[20.0],
            f"a young tree costs {counts[5.0]} triangles and a mature one "
            f"{counts[20.0]}",
        )

    def test_nothing_comes_out_pointy(self):
        """Leafy, not coniferous. A wood of spikes reads as a Christmas tree
        farm, and these models are of Dutch parks and streets.

        A cone is narrow at the top and wide at the foot all the way down; a
        leafy crown is widest in its middle. That is the difference, and it is
        the one worth asserting.
        """
        namespace = self._shapes()
        for height in (6.0, 12.0, 20.0):
            for x in (6000.0, 6003.0, 6006.0):
                vertices, _, _ = self._one(namespace, x, 200.0, height)
                crown = vertices[15:]
                axis = crown[:, :2].mean(axis=0)
                radius = np.linalg.norm(crown[:, :2] - axis, axis=1)
                low, high = crown[:, 2].min(), crown[:, 2].max()

                def widest(lo, hi):
                    band = (crown[:, 2] >= low + (high - low) * lo) & (
                        crown[:, 2] < low + (high - low) * hi
                    )
                    return float(radius[band].max()) if band.any() else 0.0

                foot, middle = widest(0.0, 0.3), widest(0.35, 0.65)
                self.assertGreater(
                    middle, foot * 0.85,
                    f"a {height:.0f} m crown is {foot:.1f} m across at the "
                    f"foot and {middle:.1f} m in the middle, which is a cone",
                )

class TestBlenderMeshContract(unittest.TestCase):
    """Every mesh handed to Blender has to be shaped the way Blender wants.

    This exists because a real run died on it. `build_structures` welded its
    corners -- turning 210 loose corners into 105 shared vertices -- and then
    told Blender the loop indices still ran 0..209 and handed it one UV per
    welded vertex instead of one per loop. Blender's answer was "Array length
    mismatch (got 210, expected more)", six stack frames from the mistake.

    The rules are small and none of them are checkable by reading:

      * one UV per loop, not per vertex -- a weld breaks the two apart
      * every loop index inside the vertex buffer
      * the loop totals adding up to the number of loops
    """

    def test_every_builder_hands_blender_a_well_formed_mesh(self):
        checked = 0
        for name, calls, error in _blender_mesh_calls():
            with self.subTest(builder=name):
                self.assertIsNone(error, f"{name} raised: {error}")
                for call in calls:
                    checked += 1
                    label = f"{name} -> {call['object']}"
                    self.assertEqual(
                        call["uvs"], call["loops"],
                        f"{label}: {call['uvs']} UVs for {call['loops']} loops. "
                        f"UVs are per loop; after a weld that is corners"
                        f"[indices], not corners.",
                    )
                    for extra in call.get("extra_uvs", []):
                        self.assertEqual(extra, call["loops"], f"{label}: extra UV map")
                    self.assertLess(
                        call["max_index"], call["vertices"],
                        f"{label}: loop index {call['max_index']} into a buffer "
                        f"of {call['vertices']} vertices. After a weld the loop "
                        f"indices are the weld's own, not arange(3n).",
                    )
                    self.assertEqual(
                        call["loop_total_sum"], call["loops"],
                        f"{label}: loop totals sum to "
                        f"{call['loop_total_sum']} for {call['loops']} loops",
                    )
                    self.assertEqual(
                        call["totals"], call["polygons"],
                        f"{label}: {call['totals']} loop totals for "
                        f"{call['polygons']} polygons",
                    )
        self.assertGreater(checked, 8, f"only {checked} meshes were exercised")

    def test_the_welded_builders_really_are_welded(self):
        """A weld that returns as many vertices as loops has done nothing, and
        the whole point of it was to stop every triangle carrying its own three
        corners."""
        welded = {"build_roads", "build_structures"}
        seen = set()
        for name, calls, error in _blender_mesh_calls():
            if name not in welded or error:
                continue
            for call in calls:
                seen.add(name)
                self.assertLess(
                    call["vertices"], call["loops"],
                    f"{name} -> {call['object']}: {call['vertices']} vertices "
                    f"for {call['loops']} loops, so nothing was shared",
                )
        self.assertEqual(seen, welded, f"only exercised {sorted(seen)}")


class TestSourceRegistry(unittest.TestCase):
    """One registry drives the preflight and the UI's source picker."""

    def setUp(self):
        import copy

        from src.config import DEFAULTS

        self.config = copy.deepcopy(DEFAULTS)

    def test_structural_sources_cannot_be_turned_off(self):
        from src.sources import SOURCES, apply_selection, enabled_sources

        required = {s.id for s in SOURCES if s.required}
        self.assertEqual(required, {"terrain", "aerial", "buildings"})

        # Selecting nothing still leaves the three a model cannot do without.
        apply_selection(self.config, set())
        self.assertEqual(
            {s.id for s in enabled_sources(self.config)}, required
        )

    def test_selection_flips_the_matching_config_keys(self):
        from src.sources import apply_selection, enabled_sources

        apply_selection(self.config, {"trees", "water"})
        self.assertTrue(self.config["trees"]["enabled"])
        self.assertTrue(self.config["surfaces"]["water"])
        self.assertFalse(self.config["surfaces"]["land_cover"])
        self.assertFalse(self.config["furniture"]["enabled"])
        self.assertFalse(self.config["usage"]["enabled"])

        self.assertEqual(
            {s.id for s in enabled_sources(self.config)},
            {"terrain", "aerial", "buildings", "trees", "water"},
        )

    def test_shared_hosts_are_probed_once(self):
        """Eight BGT layers behind one host must not look like eight outages."""
        from src.sources import health_targets

        targets = health_targets(self.config)
        bgt = [ids for url, ids in targets.items() if "bgt" in url]
        self.assertEqual(len(bgt), 1)
        self.assertEqual(
            set(bgt[0].split(",")),
            {"trees", "water", "land_cover", "furniture", "barriers",
             "vehicles", "rails", "structures", "signals", "covers",
             # NDW's fallback is the BGT's own sign posts.
             "signs"},
        )

    def test_disabled_sources_are_not_checked(self):
        from src.sources import apply_selection, enabled_sources, health_targets

        apply_selection(self.config, set())
        targets = health_targets(self.config, enabled_sources(self.config))
        joined = " ".join(targets)
        self.assertNotIn("/bgt/", joined)
        # "bag" is a substring of "3dbag", so match the BAG service path.
        self.assertNotIn("/lv/bag/", joined)
        self.assertIn("api.3dbag.nl", joined)
        # Terrain, aerial, and both of the buildings services.
        self.assertIn("data.3dbag.nl", joined)
        self.assertEqual(len(targets), 4)

    def test_the_3dbag_api_being_down_does_not_block_a_run(self):
        """It is the outage the fallback exists for, so it must not abort."""
        from src.sources import BY_ID, down_sources

        buildings = BY_ID["buildings"]
        api, tiles = buildings.probes(self.config)
        blocked = down_sources(self.config, {api: False, tiles: True}, [buildings])
        self.assertEqual(blocked, [])

    def test_both_3dbag_services_down_does_block(self):
        from src.sources import BY_ID, down_sources

        buildings = BY_ID["buildings"]
        api, tiles = buildings.probes(self.config)
        blocked = down_sources(self.config, {api: False, tiles: False}, [buildings])
        self.assertEqual([s.id for s in blocked], ["buildings"])

    def test_a_source_with_one_service_still_blocks_on_it(self):
        from src.sources import BY_ID, down_sources

        terrain = BY_ID["terrain"]
        self.assertEqual(len(terrain.probes(self.config)), 1)
        blocked = down_sources(
            self.config, {terrain.probes(self.config)[0]: False}, [terrain]
        )
        self.assertEqual([s.id for s in blocked], ["terrain"])

    def test_every_source_can_name_its_service(self):
        from src.sources import SOURCES

        for source in SOURCES:
            self.assertTrue(
                source.url(self.config).startswith("http"),
                f"{source.id} has no service URL",
            )
            self.assertTrue(
                source.probe(self.config).startswith("http"),
                f"{source.id} has nothing to probe",
            )
            self.assertTrue(source.contributes, f"{source.id} says nothing")

    def test_reachability_does_not_ask_for_the_whole_national_dataset(self):
        """A feature endpoint with no bbox enumerates the country.

        3DBAG takes fourteen seconds to answer that and the probe gives up
        after six, so the check reported an outage on a service that was up.
        """
        from src.sources import BY_ID, health_targets

        buildings = BY_ID["buildings"]
        self.assertTrue(buildings.url(self.config).endswith("/items"))
        self.assertFalse(buildings.probe(self.config).endswith("/items"))

        self.assertIn(buildings.probe(self.config), health_targets(self.config))


class TestSurfaceRegions(unittest.TestCase):
    """The terrain has to arrive knowing which faces are road and which grass.

    Flattening a plot for a building is the operation, and it was a lasso and a
    prayer: the class of every square metre was already worked out for the land
    cover map and simply never attached to the ground.
    """

    def test_the_class_names_reach_the_blender_stage(self):
        import inspect

        from src.export import write_scene_description

        self.assertIn(
            "surface_class_names",
            inspect.signature(write_scene_description).parameters,
        )
        source = inspect.getsource(write_scene_description)
        self.assertIn('"class_names"', source)

    def test_the_pipeline_passes_the_real_names(self):
        import inspect

        import pipeline
        from src.surfaces import CLASS_NAMES

        self.assertIn("surface_class_names=", inspect.getsource(pipeline.run))
        # The names have to be usable as vertex group suffixes.
        for name in CLASS_NAMES.values():
            self.assertRegex(name, r"^[a-z][a-z0-9_]*$", f"{name!r} is not a safe name")

    def test_the_grid_terrain_is_tagged(self):
        """Wired into the terrain Blender actually builds, or the model looks
        right and is still unworkable."""
        import ast

        source = (REPO_ROOT / "blender" / "process.py").read_text()
        tree = ast.parse(source)
        build = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "build_terrain"
        )
        called = {
            node.func.id for node in ast.walk(build)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("_tag_surface_regions", called)
        # A face attribute for exactness, vertex groups for one-click select and
        # for proportional editing, which is what levelling a plot uses.
        self.assertIn('mesh.attributes.new("surface_class", "INT", "FACE")', source)
        self.assertIn("obj.vertex_groups.new", source)


def _height_by_brute_force(vertices, triangles, query):
    """The height of a triangulation at each query point, found the slow way.

    Every triangle tested against every point, no spatial index, no shared code
    with the sampler under test. It is the reference that makes "the sampler
    picked a triangle the point is not inside" a visible failure rather than a
    plausible-looking height.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    out = np.full(len(query), np.nan)
    for row, (px, py) in enumerate(np.asarray(query, dtype=np.float64)):
        for tri in triangles:
            a, b, c = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
            v0, v1 = b[:2] - a[:2], c[:2] - a[:2]
            cross = v0[0] * v1[1] - v0[1] * v1[0]
            if abs(cross) <= 1e-12:
                continue
            dx, dy = px - a[0], py - a[1]
            u = (dx * v1[1] - dy * v1[0]) / cross
            v = (dy * v0[0] - dx * v0[1]) / cross
            if u >= -1e-9 and v >= -1e-9 and u + v <= 1 + 1e-9:
                out[row] = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
                break
    return out


def _fake_ahn(bbox, raw_fn, *, res=0.5, margin=8.0, holes=None):
    """A stand-in for the AHN GeoTIFF: `raw_fn(x, y)` on a 0.5 m raster.

    `holes` is a function of (x, y) that is True where the survey has no
    return, which is how a building footprint arrives.
    """
    edge = bbox.buffered(margin)
    nx = int(round((edge.xmax - edge.xmin) / res))
    ny = int(round((edge.ymax - edge.ymin) / res))
    rx = edge.xmin + (np.arange(nx) + 0.5) * res
    ry = edge.ymax - (np.arange(ny) + 0.5) * res
    gx, gy = np.meshgrid(rx, ry)
    raw = np.asarray(raw_fn(gx, gy), dtype=np.float64)
    if holes is not None:
        raw = np.where(holes(gx, gy), np.float32(3.4028234663852886e38), raw)

    class FakeDataset:
        def __init__(self):
            self.bounds = type(
                "B", (), {"left": edge.xmin, "bottom": edge.ymin,
                          "right": edge.xmax, "top": edge.ymax},
            )()
            self.crs = None
            self.res = (res, res)

        def read(self, _band):
            return raw

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    return FakeDataset


def _build_fake_terrain(bbox, raw_fn, *, grid_m=2.0, holes=None, smooth=1):
    import unittest.mock as mock

    from src import elevation

    cfg = {
        "grid_m": grid_m, "resolution_m": 0.5, "ahn_model": "DTM",
        "wcs_url": "https://example.invalid/wcs", "timeout_s": 1.0,
        "max_retries": 1, "max_nodata_fraction": 0.9,
        "smooth_iterations": smooth,
    }
    dataset = _fake_ahn(bbox, raw_fn, holes=holes)
    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch.object(elevation, "fetch_dtm_geotiff"), \
            mock.patch("rasterio.open", return_value=dataset()):
        terrain = elevation.build_terrain(bbox, Path(tmp), terrain_cfg=cfg)
        saved = dict(np.load(Path(tmp) / "terrain_grid.npz"))
    return terrain, saved


def _call_keywords(path: Path, function: str, call: str) -> dict:
    """The keyword arguments of `call(...)` inside `function`, evaluated."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == function:
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call) and ast.unparse(inner.func).endswith(call):
                    return {k.arg: ast.literal_eval(k.value) for k in inner.keywords
                            if k.arg != "filepath"}
    raise AssertionError(f"{call} not found in {function}")


def _module_assignment(path: Path, name: str):
    import ast

    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            if isinstance(node.value, ast.Call):
                return {k.arg: ast.literal_eval(k.value) for k in node.value.keywords}
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path.name}")


class TestUnityExport(unittest.TestCase):
    """What the FBX promises Unity, pinned where it can be read."""

    PROCESS = REPO_ROOT / "blender" / "process.py"
    TOOLS = REPO_ROOT / "blender" / "maptile_tools.py"

    def test_the_settings_are_the_ones_measured_to_work(self):
        settings = _module_assignment(self.PROCESS, "FBX_SETTINGS")
        self.assertEqual(settings["axis_forward"], "-Z")
        self.assertEqual(settings["axis_up"], "Y")
        self.assertEqual(settings["apply_scale_options"], "FBX_SCALE_ALL")
        # Apply Transform cannot rewrite a mesh the tree instances share, and
        # left them at their Blender coordinates in Unity's frame.
        self.assertFalse(settings["bake_space_transform"])
        # Empties carry the hierarchy; render modifiers carry the triangulation.
        self.assertEqual(settings["object_types"], {"MESH", "EMPTY"})
        self.assertTrue(settings["use_mesh_modifiers"])
        self.assertTrue(settings["use_mesh_modifiers_render"])
        self.assertTrue(settings["use_custom_props"])

    def test_a_re_export_from_the_tools_matches_the_pipeline(self):
        settings = _module_assignment(self.PROCESS, "FBX_SETTINGS")
        tools = _call_keywords(self.TOOLS, "export_unity_fbx", "export_scene.fbx")
        self.assertEqual(tools, settings)

    def test_the_export_splits_quads_the_way_things_were_placed(self):
        """Trees and lamp posts were placed on each terrain square split south-
        west to north-east; Blender's FIXED method splits first corner to
        third, and the terrain's squares are wound from the south-west."""
        import ast

        source = self.PROCESS.read_text(encoding="utf-8")
        self.assertIn('modifier.quad_method = quads', source)
        tree = ast.parse(source)
        for name in ("build_terrain", "build_roads"):
            body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            calls = [
                c for c in ast.walk(body)
                if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "_triangulate_on_export"
            ]
            self.assertTrue(calls, f"{name} does not triangulate for export")
            for call in calls:
                quads = {k.arg: ast.literal_eval(k.value) for k in call.keywords}.get("quads")
                self.assertEqual(quads, "FIXED", name)
        # And the winding: bottom-left, bottom-right, top-right, top-left.
        self.assertIn("bottom_left + 1,\n            bottom_left + n + 1,", source)

    def test_every_layer_is_gathered_under_a_parent(self):
        source = self.PROCESS.read_text(encoding="utf-8")
        for layer in ('_Layer("Roads", "Roads")', '_Layer("Buildings", "Buildings")',
                      '_Layer("Trees", "Trees")', '_Layer("Collision", "Collision")'):
            self.assertIn(layer, source)


class TestMaptileTools(unittest.TestCase):
    """The tools in the .blend fit the terrain the way the pipeline did."""

    @staticmethod
    def _tools():
        import re

        source = (REPO_ROOT / "blender" / "maptile_tools.py").read_text(encoding="utf-8")
        namespace = {"np": np}
        # The plain constants: a number or a quoted name on one line.
        for line in re.findall(r"\n([A-Z_]+ = (?:[-0-9.]+|\"[^\"\n]*\"))(?=\n)", source):
            exec(line, namespace)  # noqa: S102 - our own source
        for pattern in (r"\nclass TriangleLocator:.*?\n(?=\ndef |\nclass )",
                        r"\ndef fit_terrain\(.*?\n(?=\ndef |\nclass )"):
            body = re.search(pattern, source, re.S)
            exec(body.group(0), namespace)  # noqa: S102 - our own source
        return namespace

    def test_the_constants_agree_with_the_pipeline(self):
        from src import elevation, roads

        tools = self._tools()
        self.assertEqual(tools["TERRAIN_CLEARANCE_M"], roads.TERRAIN_CLEARANCE_M)
        self.assertEqual(tools["HIDDEN_VERTEX_WEIGHT"], elevation.HIDDEN_VERTEX_WEIGHT)

    def test_fitting_in_blender_is_fitting_in_the_pipeline(self):
        """On the terrain mesh, outlines and all: same point location, same
        correction, the same vertices kept back for being in sight."""
        import copy

        from src.elevation import lower_under
        from src.roads import road_underside
        from src.terrain_mesh import ROAD, build_terrain_mesh

        terrain, roads, water, buildings = _outline_terrain()
        terrain.mesh = build_terrain_mesh(terrain, roads=roads, water=water, buildings=buildings)
        mesh = copy.deepcopy(terrain.mesh)
        points = road_underside(roads, terrain.bbox)
        lower_under(terrain, points, clearance_m=0.05)

        # The triangles as the tool reads them from Blender: each face fanned
        # from its first corner, which for a quad is the export's own split.
        sizes = mesh.face_sizes.astype(np.int64)
        fans = sizes - 2
        face = np.repeat(np.arange(len(sizes)), fans)
        step = np.arange(int(fans.sum())) - np.repeat(np.cumsum(fans) - fans, fans) + 1
        first = mesh.loop_starts[face]
        loops = mesh.face_loops
        triangles = np.column_stack([loops[first], loops[first + step], loops[first + step + 1]])
        visible = np.zeros(len(mesh.vertices), dtype=bool)
        face_of_loop = np.repeat(np.arange(len(sizes)), sizes)
        visible[loops[mesh.face_kind[face_of_loop] != ROAD]] = True

        fitted, moved = self._tools()["fit_terrain"](
            mesh.vertices, triangles, visible, points, 0.05, mesh.grid_m
        )
        np.testing.assert_allclose(fitted, terrain.mesh.vertices[:, 2], atol=1e-6)
        self.assertGreater(moved, 0)

    def test_the_tools_find_points_as_the_pipeline_does(self):
        from src.terrain_mesh import TriangleLocator

        terrain, roads, water, buildings = _outline_terrain()
        from src.terrain_mesh import build_terrain_mesh

        mesh = build_terrain_mesh(terrain, roads=roads, water=water, buildings=buildings)
        triangles, _ = mesh.triangles()
        xy = mesh.vertices[:, :2]
        bounds = (*xy.min(axis=0), *xy.max(axis=0))
        rng = np.random.default_rng(8)
        x = rng.uniform(bounds[0] - 5, bounds[2] + 5, 4000)
        y = rng.uniform(bounds[1] - 5, bounds[3] + 5, 4000)
        ours = TriangleLocator(xy, triangles, cell=2.0, bounds=bounds).locate(x, y)
        theirs = self._tools()["TriangleLocator"](xy, triangles, cell=2.0, bounds=bounds).locate(x, y)
        np.testing.assert_array_equal(ours[0], theirs[0])
        np.testing.assert_allclose(ours[1], theirs[1])


class TestProblemFinder(unittest.TestCase):
    """The Problem areas scan in the TerreinLab tab, run without Blender."""

    @staticmethod
    def _scan():
        import ast

        source = (REPO_ROOT / "blender" / "maptile_tools.py").read_text(encoding="utf-8")
        namespace = {"np": np}
        wanted = {"face_problems", "_loop_geometry", "boundary_vertices", "seam_vertices",
                  "problem_spots", "GROUND_ROLES"}
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                exec(compile(ast.Module([node], []), "maptile_tools.py", "exec"), namespace)
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and (
                    node.targets[0].id.isupper()):
                try:
                    exec(compile(ast.Module([node], []), "maptile_tools.py", "exec"), namespace)
                except NameError:
                    pass
        return namespace

    @staticmethod
    def _mesh(faces):
        """Blender's arrays for a list of faces given as vertex index lists."""
        loops = np.concatenate([np.asarray(f) for f in faces])
        total = np.array([len(f) for f in faces])
        start = np.concatenate([[0], np.cumsum(total)[:-1]])
        return loops, start, total

    def test_a_long_thin_triangle_is_a_sliver_and_a_square_is_not(self):
        scan = self._scan()
        co = np.array([[0, 0, 0], [20, 0, 0], [20, 0.5, 0], [0, 4, 0], [4, 4, 0]], float)
        loops, start, total = self._mesh([[0, 1, 2], [0, 1, 4, 3]])
        found, _ = scan["face_problems"](co, loops, start, total, ground=True)
        self.assertEqual(found["sliver"].tolist(), [True, False])
        # A small one is not worth a modeller's look.
        tiny = co * 0.02
        found, _ = scan["face_problems"](tiny, loops, start, total, ground=True)
        self.assertFalse(found["sliver"][0])

    def test_ngons_and_ground_facing_down(self):
        scan = self._scan()
        co = np.array([[0, 0, 0], [4, 0, 0], [6, 2, 0], [4, 4, 0], [0, 4, 0]], float)
        up = [0, 1, 2, 3, 4]
        loops, start, total = self._mesh([up, up[::-1]])
        found, _ = scan["face_problems"](co, loops, start, total, ground=True)
        self.assertEqual(found["ngon"].tolist(), [True, True])
        self.assertEqual(found["flipped"].tolist(), [False, True])

    def test_a_face_wound_against_its_neighbour_is_flipped(self):
        """Barriers are closed solids: a face that disagrees with its
        neighbour about their shared edge is inside out, whichever way it faces."""
        scan = self._scan()
        co = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
        found, _ = scan["face_problems"](co, *self._mesh([[0, 1, 2], [0, 2, 3]]), ground=False)
        self.assertFalse(found["flipped"].any())
        found, _ = scan["face_problems"](co, *self._mesh([[0, 1, 2], [0, 3, 2]]), ground=False)
        self.assertTrue(found["flipped"].all())

    def test_too_many_vertices_in_one_square(self):
        scan = self._scan()
        # A fan of 40 thin triangles in one 5 m square, and one plain quad.
        fan_points = [[1.0, 1.0, 0.0]] + [[1.0 + 3 * np.cos(a), 1.0 + 3 * np.sin(a), 0.0]
                                          for a in np.linspace(0, 1.4, 41)]
        quad = [[20, 20, 0], [24, 20, 0], [24, 24, 0], [20, 24, 0]]
        co = np.array(fan_points + quad, float)
        faces = [[0, k, k + 1] for k in range(1, 41)] + [[42, 43, 44, 45]]
        loops, start, total = self._mesh(faces)
        found, _ = scan["face_problems"](co, loops, start, total, ground=True,
                                         cell_m=5.0, max_vertices=30)
        self.assertTrue(found["dense"][:40].all())
        self.assertFalse(found["dense"][40])

    def test_an_upright_wall_is_counted_by_place(self):
        """A wall's top and bottom corner are one place in the plan: counted
        twice, every fence was too dense for standing upright."""
        scan = self._scan()
        xs = np.linspace(0.5, 4.5, 20)
        bottom = np.column_stack([xs, np.full(20, 1.0), np.zeros(20)])
        top = bottom + [0.0, 0.0, 2.0]
        co = np.vstack([bottom, top])
        faces = [[k, k + 1, 21 + k, 20 + k] for k in range(19)]
        found, _ = scan["face_problems"](co, *self._mesh(faces), ground=False,
                                         cell_m=5.0, max_vertices=30)
        self.assertFalse(found["dense"].any())

    def test_vertices_moved_off_the_survey(self):
        scan = self._scan()
        co = np.array([[0, 0, 0.0], [4, 0, 0.0], [4, 4, 0.9], [0, 4, 0.0]], float)
        loops, start, total = self._mesh([[0, 1, 2, 3]])
        found, _ = scan["face_problems"](co, loops, start, total, ground=True,
                                         surveyed_z=np.zeros(4), moved_m=0.5)
        self.assertTrue(found["moved"][0])
        found, _ = scan["face_problems"](co, loops, start, total, ground=True,
                                         surveyed_z=co[:, 2], moved_m=0.5)
        self.assertFalse(found["moved"][0])

    def test_seams_between_ground_pieces(self):
        """Two pieces of one sheet meet vertex for vertex. A vertex in the
        middle of the neighbour's edge is a T-junction; a partner at another
        height is a step. The outside of the tile is not a seam."""
        scan = self._scan()
        left = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], float)
        right = np.array([[10, 0, 0], [20, 0, 0], [20, 10, 0], [10, 10, 0]], float)
        quad = self._mesh([[0, 1, 2, 3]])
        pieces = [(left, scan["boundary_vertices"](*quad)),
                  (right, scan["boundary_vertices"](*quad))]
        self.assertEqual([len(s) for s in scan["seam_vertices"](pieces)], [0, 0])

        # The right piece split at (10, 5): a T-junction against the left one.
        right_t = np.array([[10, 0, 0], [20, 0, 0], [20, 10, 0], [10, 10, 0], [10, 5, 0]], float)
        mesh_t = self._mesh([[0, 1, 2, 3, 4]])
        pieces = [(left, scan["boundary_vertices"](*quad)),
                  (right_t, scan["boundary_vertices"](*mesh_t))]
        seams = scan["seam_vertices"](pieces)
        self.assertEqual(seams[0].tolist(), [])
        self.assertEqual(seams[1].tolist(), [4])

        # A step: both pieces share (10, 5), the right one 30 cm higher there.
        left_5 = np.array([[0, 0, 0], [10, 0, 0], [10, 5, 0], [10, 10, 0], [0, 10, 0]], float)
        right_5 = np.array([[10, 0, 0], [20, 0, 0], [20, 10, 0], [10, 10, 0], [10, 5, 0.3]], float)
        pentagon = self._mesh([[0, 1, 2, 3, 4]])
        pieces = [(left_5, scan["boundary_vertices"](*pentagon)),
                  (right_5, scan["boundary_vertices"](*pentagon))]
        seams = scan["seam_vertices"](pieces)
        self.assertEqual((seams[0].tolist(), seams[1].tolist()), ([2], [4]))

    def test_spots_are_worst_first(self):
        scan = self._scan()
        names = [n for n, _, _ in scan["PROBLEMS"]]
        centroids = np.array([[1, 1, 0], [2, 2, 0], [3, 1, 0], [55, 55, 0], [99, 1, 0]], float)
        mask = {n: np.zeros(5, bool) for n in names}
        mask["sliver"][:3] = True
        mask["dense"][3] = True
        spots = scan["problem_spots"]([centroids], [mask])
        self.assertEqual([s[1] for s in spots], [3, 1])
        self.assertEqual(spots[0][2], ["sliver"])
        self.assertAlmostEqual(spots[0][0][0], 2.0)

    def test_the_panel_lists_every_problem_it_draws(self):
        source = (REPO_ROOT / "blender" / "maptile_tools.py").read_text(encoding="utf-8")
        for name, _, _ in self._scan()["PROBLEMS"]:
            self.assertIn(f"show_{name}: bpy.props.BoolProperty", source)


class TestBarrierHeightCheck(unittest.TestCase):
    """Walls stand on the ground; awnings and canopies hang over it."""

    @staticmethod
    def _barriers(kind_name, top):
        from src.barriers import BarrierSet

        vertices = np.array([[0, 0, 0], [4, 0, 0], [4, 0, top], [0, 0, top]], dtype=float)
        if kind_name == "awning":
            vertices[:, 2] += top - 0.1  # a plate up in the air
        return BarrierSet(
            vertices=vertices, uv=np.zeros((4, 2)),
            triangles=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
            material=np.zeros(2, np.int32), kind=np.zeros(2, np.int32),
            material_names=["brick"], kind_names=[kind_name], see_through=[],
        )

    def _verdict(self, barriers):
        from src.validate import CheckReport, check_barriers

        report = CheckReport()
        check_barriers(report, barriers, lambda x, y: np.zeros(np.shape(x)))
        return {c.name: c for c in report.checks}["barriers_are_a_believable_height"]

    def test_a_nine_metre_wall_is_a_mistake(self):
        self.assertFalse(self._verdict(self._barriers("wall", 9.0)).passed)

    def test_an_awning_eight_metres_up_is_not(self):
        self.assertTrue(self._verdict(self._barriers("awning", 8.5)).passed)

    def test_a_parapet_is_measured_from_its_deck_and_a_wall_under_it_from_the_bed(self):
        """Over a canal the ground is the bed. A parapet stands on the deck
        four metres up; a wall the BGT puts under the bridge stands in the
        water on the bed, and the deck over it is not its ground."""
        from src.barriers import BarrierSet
        from src.validate import CheckReport, check_barriers

        bed, deck = -1.0, 3.8
        # The parapet from just under the deck to a metre above it, and the
        # wall from the bed to two metres below the deck.
        vertices = np.array([
            [0, 0, deck - 0.2], [4, 0, deck - 0.2], [4, 0, deck + 1.0], [0, 0, deck + 1.0],
            [0, 1, bed], [4, 1, bed], [4, 1, deck - 2.0], [0, 1, deck - 2.0],
        ], dtype=float)
        barriers = BarrierSet(
            vertices=vertices, uv=np.zeros((8, 2)),
            triangles=np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32),
            material=np.zeros(4, np.int32), kind=np.zeros(4, np.int32),
            material_names=["brick"], kind_names=["wall"], see_through=[],
        )
        report = CheckReport()
        check_barriers(
            report, barriers, lambda x, y: np.full(np.shape(x), bed),
            deck_at=lambda x, y: np.full(np.shape(x), deck),
        )
        verdicts = {c.name: c for c in report.checks}
        self.assertTrue(verdicts["barriers_sit_on_the_ground"].passed,
                        verdicts["barriers_sit_on_the_ground"].detail)
        self.assertTrue(verdicts["barriers_are_a_believable_height"].passed)


def _outline_terrain():
    """A small area with everything the terrain mesh follows.

    Lumpy ground 2 m above NAP, the T-junction street from `_street_fixture`,
    a house beside it, a pond at 1 m NAP, and a ditch 4 m wide: too narrow
    for a row on each bank, so it is laddered with a bed line down it.
    """
    import types

    from src.elevation import TerrainResult
    from src.geo import BBox
    from src.surfaces import WaterBody

    bbox = BBox(-20.0, -30.0, 100.0, 90.0)
    axis_x = np.linspace(bbox.xmin, bbox.xmax, 61)
    axis_y = np.linspace(bbox.ymin, bbox.ymax, 61)
    gx, gy = np.meshgrid(axis_x, axis_y)
    heights = (2.0 + 0.3 * np.sin(gx / 7.0) * np.cos(gy / 9.0)).astype(np.float32)
    terrain = TerrainResult(
        heights=heights.copy(), xs=axis_x, ys=axis_y, bbox=bbox, center_z_nap=2.0,
        nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
        coverage_id="t", resolution_m=0.5, measured=heights.copy(),
    )
    _, roads = _build_street(ground=terrain.sample)
    angle = np.linspace(0.0, 2.0 * np.pi, 41)[:-1]
    pond = np.column_stack([70.0 + 14.0 * np.cos(angle), 60.0 + 9.0 * np.sin(angle)])
    pond = np.vstack([pond, pond[:1]])
    ditch = _rect(-10.0, -20.0, 80.0, -16.0)
    water = [
        WaterBody(rings=[pond], level_nap=1.0, area_m2=0.0, measured=True),
        WaterBody(rings=[ditch], level_nap=1.2, area_m2=0.0, measured=True),
    ]
    house = np.array([[5.0, 10.0], [15.0, 10.0], [15.0, 20.0], [5.0, 20.0]])
    roof = np.array([
        [[*house[0], 8.0], [*house[1], 8.0], [*house[2], 8.0]],
        [[*house[0], 8.0], [*house[2], 8.0], [*house[3], 8.0]],
    ])
    buildings = types.SimpleNamespace(buildings=[types.SimpleNamespace(roof_tris=roof)])
    return terrain, roads, water, buildings


class TestTerrainMesh(unittest.TestCase):
    """The terrain's edges follow what is on the ground.

    What the person editing it gets: the waterline, the road edge and each
    building outline as edges, a row of quads along each, the plain grid
    further in -- and one closed sheet, with every height where it belongs.
    """

    @classmethod
    def setUpClass(cls):
        from src.terrain_mesh import build_terrain_mesh

        cls.terrain, cls.roads, cls.water, cls.buildings = _outline_terrain()
        cls.mesh = build_terrain_mesh(
            cls.terrain, roads=cls.roads, water=cls.water, buildings=cls.buildings,
            water_depth_m=1.2,
        )

    def _edges(self, mesh=None):
        mesh = mesh or self.mesh
        sizes = mesh.face_sizes.astype(np.int64)
        starts = mesh.loop_starts
        following = np.arange(len(mesh.face_loops)) + 1
        following[starts + sizes - 1] = starts
        pairs = np.sort(np.column_stack([mesh.face_loops, mesh.face_loops[following]]), axis=1)
        return np.unique(pairs, axis=0, return_counts=True)

    def test_it_is_one_closed_sheet(self):
        from src.validate import CheckReport, check_terrain_mesh

        self.assertNotIn("fallback", self.mesh.stats)
        edges, counts = self._edges()
        self.assertFalse((counts > 2).any(), "an edge with three faces")
        xy = self.mesh.vertices[:, :2]
        open_edges = edges[counts == 1]
        bbox = self.terrain.bbox

        def on_bbox(p):
            return (np.isclose(p[:, 0], bbox.xmin) | np.isclose(p[:, 0], bbox.xmax)
                    | np.isclose(p[:, 1], bbox.ymin) | np.isclose(p[:, 1], bbox.ymax))

        self.assertTrue((on_bbox(xy[open_edges[:, 0]]) & on_bbox(xy[open_edges[:, 1]])).all(),
                        "a crack inside the area")
        triangles, _ = self.mesh.triangles()
        t = xy[triangles]
        area = 0.5 * ((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
                      - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
        self.assertTrue((area > 0).all(), "a face upside down")
        self.assertAlmostEqual(float(area.sum()), bbox.width * bbox.height, places=3)
        report = CheckReport()
        check_terrain_mesh(report, types_namespace(mesh=self.mesh))
        verdicts = {c.name: c for c in report.checks}
        self.assertTrue(verdicts["terrain_is_one_closed_sheet"].passed,
                        verdicts["terrain_is_one_closed_sheet"].detail)

    def test_the_check_finds_a_hole(self):
        from src.terrain_mesh import TerrainMesh
        from src.validate import CheckReport, check_terrain_mesh

        mesh = self.mesh
        keep = np.ones(len(mesh), dtype=bool)
        keep[len(mesh) // 2] = False
        holed = TerrainMesh(
            vertices=mesh.vertices, measured_z=mesh.measured_z,
            face_sizes=mesh.face_sizes[keep],
            face_loops=mesh.face_loops[np.repeat(keep, mesh.face_sizes)],
            face_kind=mesh.face_kind[keep], face_part=mesh.face_part[keep],
            vertex_on=mesh.vertex_on, edges=mesh.edges, edge_on=mesh.edge_on,
            grid_m=mesh.grid_m, stats=dict(mesh.stats),
        )
        report = CheckReport()
        check_terrain_mesh(report, types_namespace(mesh=holed))
        self.assertFalse({c.name: c for c in report.checks}["terrain_is_one_closed_sheet"].passed)

    def test_the_check_finds_a_corner_cut_off(self):
        """Both ends of the cut lie on the bbox -- on two different sides."""
        from src.terrain_mesh import TerrainMesh, grid_mesh
        from src.validate import CheckReport, check_terrain_mesh

        plain = grid_mesh(self.terrain)
        report = CheckReport()
        check_terrain_mesh(report, types_namespace(mesh=plain))
        self.assertTrue({c.name: c for c in report.checks}["terrain_is_one_closed_sheet"].passed)
        # The corner square (0, 1, n + 1, n) loses the triangle at the corner.
        n = len(self.terrain.xs)
        cut = TerrainMesh(
            vertices=plain.vertices, measured_z=plain.measured_z,
            face_sizes=np.concatenate([[3], plain.face_sizes[1:]]).astype(np.int32),
            face_loops=np.concatenate([[1, n + 1, n], plain.face_loops[4:]]),
            face_kind=plain.face_kind, face_part=plain.face_part,
            vertex_on=plain.vertex_on, edges=plain.edges, edge_on=plain.edge_on,
            grid_m=plain.grid_m, stats=dict(plain.stats),
        )
        report = CheckReport()
        check_terrain_mesh(report, types_namespace(mesh=cut))
        verdict = {c.name: c for c in report.checks}["terrain_is_one_closed_sheet"]
        self.assertFalse(verdict.passed)
        self.assertTrue(verdict.detail.startswith("1 crack edges"), verdict.detail)
        self.assertIn("covering 14,398.00 of 14,400.00 m2", verdict.detail)

    def test_the_waterline_is_an_edge_on_the_bank_never_under_water(self):
        """The bank top stays where it was surveyed; the waterline is only
        raised to the water level where the survey dips below it."""
        import copy

        from src.terrain_mesh import WATER, WATERLINE, build_terrain_mesh

        mesh = self.mesh
        line = np.flatnonzero(mesh.vertex_on & WATERLINE)
        self.assertGreater(len(line), 20)
        xy = mesh.vertices[line, :2]
        on_pond = np.hypot((xy[:, 0] - 70.0) / 14.0, (xy[:, 1] - 60.0) / 9.0) < 1.2
        surveyed = self.terrain.sample(xy[on_pond, 0], xy[on_pond, 1])
        np.testing.assert_allclose(mesh.measured_z[line[on_pond]], surveyed, atol=1e-6)
        # The same pond with the water standing above its banks: the
        # waterline comes up to the water, not the water down to the bank.
        flooded = copy.deepcopy(self.water)
        flooded[0].level_nap = 3.0
        high = build_terrain_mesh(self.terrain, roads=self.roads, water=flooded,
                                  buildings=self.buildings)
        edge = np.flatnonzero(high.vertex_on & WATERLINE)
        near = np.hypot((high.vertices[edge, 0] - 70.0) / 14.0,
                        (high.vertices[edge, 1] - 60.0) / 9.0) < 1.2
        np.testing.assert_allclose(high.measured_z[edge[near]], 3.0, atol=1e-9)
        # Everything strictly under water lies on or below the bed.
        face_of_loop = np.repeat(np.arange(len(mesh)), mesh.face_sizes)
        dry = np.zeros(len(mesh.vertices), dtype=bool)
        dry[mesh.face_loops[mesh.face_kind[face_of_loop] != WATER]] = True
        wet = np.zeros(len(mesh.vertices), dtype=bool)
        wet[mesh.face_loops[mesh.face_kind[face_of_loop] == WATER]] = True
        under = wet & ~dry
        self.assertTrue(under.any())
        pond = under & (np.hypot((mesh.vertices[:, 0] - 70.0) / 14.0,
                                 (mesh.vertices[:, 1] - 60.0) / 9.0) < 1.0)
        self.assertTrue((mesh.vertices[pond, 2] <= 1.0 - 1.2 + 1e-9).all())

    def test_a_row_of_quads_runs_along_each_outline(self):
        import shapely

        from src.terrain_mesh import (
            BUILDING_EDGE, LAND, ROAD_EDGE, ROW, ROW_EDGE, WATERLINE,
        )

        mesh = self.mesh
        for bit in (WATERLINE, ROAD_EDGE, BUILDING_EDGE, ROW_EDGE):
            self.assertTrue((mesh.edge_on & bit).any(), f"no edges tagged {bit}")
        row = (mesh.face_part == ROW) & (mesh.face_kind == LAND)
        self.assertGreater(float((mesh.face_sizes[row] == 4).mean()), 0.75)
        # The inner edge of the row is a row's width in from the outline.
        outline = shapely.MultiLineString([
            mesh.vertices[e, :2] for e, bits in zip(mesh.edges, mesh.edge_on)
            if bits & (WATERLINE | ROAD_EDGE | BUILDING_EDGE)
        ])
        inner = np.unique(mesh.edges[(mesh.edge_on & ROW_EDGE) > 0])
        distance = shapely.distance(shapely.points(mesh.vertices[inner, :2]), outline)
        self.assertAlmostEqual(float(np.median(distance)), mesh.grid_m, delta=0.35)

    def test_a_narrow_ditch_is_a_ladder_with_a_bed_line(self):
        from src.terrain_mesh import BED, WATER

        mesh = self.mesh
        bed = np.unique(mesh.edges[(mesh.edge_on & BED) > 0])
        in_ditch = bed[(mesh.vertices[bed, 1] > -19.5) & (mesh.vertices[bed, 1] < -16.5)]
        self.assertGreater(len(in_ditch), 10, "no bed line down the ditch")
        np.testing.assert_allclose(mesh.vertices[in_ditch, 1], -18.0, atol=0.3)
        self.assertTrue((mesh.vertices[in_ditch, 2] <= 1.2 - 1.2 + 1e-9).all())
        cells = np.add.reduceat(mesh.vertices[mesh.face_loops, :2], mesh.loop_starts) / \
            mesh.face_sizes[:, None]
        ditch = (mesh.face_kind == WATER) & (cells[:, 1] < -16.0) & (cells[:, 1] > -20.0) \
            & (cells[:, 0] > 0.0) & (cells[:, 0] < 70.0)
        self.assertGreater(float((mesh.face_sizes[ditch] == 4).mean()), 0.9)
        from src.terrain_mesh import CORE

        self.assertFalse((ditch & (mesh.face_part == CORE)).any(),
                         "a lone grid square in a ditch too narrow for rows")

    def test_open_ground_is_still_the_grid(self):
        from src.terrain_mesh import CORE, WATER

        mesh = self.mesh
        # Under the pond the grid carries on, on the bed rather than the survey.
        core = np.flatnonzero((mesh.face_part == CORE) & (mesh.face_kind != WATER))
        self.assertGreater(len(core), 1000)
        corners = mesh.vertices[mesh.face_loops[mesh.loop_starts[core][:, None] + np.arange(4)]]
        step = self.terrain.grid_m
        np.testing.assert_allclose(corners[:, 1, 0] - corners[:, 0, 0], step, atol=1e-6)
        np.testing.assert_allclose(corners[:, 3, 1] - corners[:, 0, 1], step, atol=1e-6)
        # Its heights are the surveyed grid's own.
        node = corners[:, 0]
        i = np.rint((node[:, 0] - self.terrain.xs[0]) / step).astype(int)
        j = np.rint((node[:, 1] - self.terrain.ys[0]) / step).astype(int)
        np.testing.assert_allclose(mesh.measured_z[mesh.face_loops[mesh.loop_starts[core]]],
                                   self.terrain.measured[j, i], atol=1e-5)

    def test_with_nothing_to_follow_it_is_the_plain_grid(self):
        from src.terrain_mesh import build_terrain_mesh

        mesh = build_terrain_mesh(self.terrain, roads=self.roads, water=self.water,
                                  buildings=self.buildings, sources=[])
        n = len(self.terrain.xs)
        self.assertEqual(len(mesh), (n - 1) ** 2)
        self.assertTrue((mesh.face_sizes == 4).all())
        self.assertEqual(len(mesh.edges), 0)

    def test_outlines_that_cannot_be_meshed_leave_the_plain_grid(self):
        from unittest import mock

        from src import terrain_mesh

        with mock.patch.object(terrain_mesh, "_feature_mesh", side_effect=RuntimeError("bad")):
            mesh = terrain_mesh.build_terrain_mesh(
                self.terrain, roads=self.roads, water=self.water, buildings=self.buildings,
            )
        self.assertEqual(len(mesh), (len(self.terrain.xs) - 1) ** 2)
        self.assertIn("bad", mesh.stats["fallback"])

    def test_points_are_found_in_their_triangle(self):
        mesh = self.mesh
        triangles, _ = mesh.triangles()
        rng = np.random.default_rng(3)
        bbox = self.terrain.bbox
        x = rng.uniform(bbox.xmin, bbox.xmax, 5000)
        y = rng.uniform(bbox.ymin, bbox.ymax, 5000)
        tri, w = mesh.locator().locate(x, y)
        self.assertTrue((tri >= 0).all())
        corners = mesh.vertices[triangles[tri], :2]
        back = (w[:, :, None] * corners).sum(axis=1)
        np.testing.assert_allclose(back, np.column_stack([x, y]), atol=1e-6)
        self.assertTrue((w > -1e-6).all())
        # At a vertex the drawn height is that vertex's.
        some = np.arange(0, len(mesh.vertices), 97)
        np.testing.assert_allclose(
            mesh.heights_at(mesh.vertices[some, 0], mesh.vertices[some, 1]),
            mesh.vertices[some, 2], atol=1e-6,
        )

    def test_the_ground_drawn_is_the_mesh_and_the_fit_clears_the_road(self):
        import copy

        from src.elevation import lower_under
        from src.roads import road_top, road_underside

        terrain = copy.deepcopy(self.terrain)
        terrain.mesh = copy.deepcopy(self.mesh)
        points = road_underside(self.roads, terrain.bbox)
        lower_under(terrain, points, clearance_m=0.05)
        ground = terrain.ground(points[:, 0], points[:, 1])
        self.assertTrue((ground <= points[:, 2] - 0.05 + 1e-6).all())
        self.assertIn("visible_over_half_metre", terrain.conformed)
        terrain.road_top = road_top(self.roads, terrain.bbox)
        np.testing.assert_allclose(
            terrain.surface(np.array([45.0]), np.array([0.0])),
            terrain.road_top(np.array([45.0]), np.array([0.0])),
        )
        # The survey is untouched by the fit.
        np.testing.assert_allclose(terrain.mesh.measured_z, self.mesh.measured_z)

    def test_blender_builds_it_with_its_outlines_selectable(self):
        import re

        from src.terrain_mesh import BUILDING_EDGE, WATERLINE

        source = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
        built = {}

        class Attribute:
            def __init__(self, name):
                self.name, self.values = name, None
                outer = self

                class data:  # noqa: N801 - mirrors bpy
                    @staticmethod
                    def foreach_set(key, values):
                        outer.values = np.asarray(values)
                self.data = data

        class Edges:
            def __init__(self, pairs):
                self.pairs = pairs
                self.seams = None

            def __len__(self):
                return len(self.pairs)

            def foreach_get(self, key, out):
                out[:] = self.pairs.ravel()

            def foreach_set(self, key, values):
                self.seams = np.asarray(values)

        class Group:
            def __init__(self, name):
                self.name, self.members = name, []

            def add(self, members, weight, mode):
                self.members = list(members)

        class Groups(list):
            def new(self, name):
                group = Group(name)
                self.append(group)
                return group

        def build_mesh_object(name, vertices, loops, starts, totals, *rest, **kw):
            following = np.arange(len(loops)) + 1
            following[starts + totals - 1] = starts
            pairs = np.unique(np.sort(np.column_stack([loops, loops[following]]), axis=1), axis=0)

            class Mesh:
                pass

            mesh = Mesh()
            mesh.vertices = [None] * len(vertices)
            mesh.polygons = [None] * len(starts)
            mesh.edges = Edges(pairs[::-1].copy())  # Blender's own order
            created = {}

            class Attributes:
                @staticmethod
                def new(attr_name, kind, domain):
                    created[attr_name] = Attribute(attr_name)
                    return created[attr_name]

            mesh.attributes = Attributes
            obj = type("Object", (), {})()
            obj.name, obj.data, obj.vertex_groups = name, mesh, Groups()
            built.update(obj=obj, attributes=created, vertices=len(vertices),
                         polygons=len(starts))
            return obj

        namespace = {"np": np, "Path": Path, "log": lambda *a: None,
                     "build_mesh_object": build_mesh_object,
                     "_triangulate_on_export": lambda *a, **k: None,
                     "_tag_surface_regions": lambda *a, **k: 0}
        for constant in ("OUTLINE_GROUPS", "OUTLINE_SEAMS"):
            line = re.search(rf"\n{constant} = .*?\n(?=\n)", source, re.S)
            exec(line.group(0), namespace)  # noqa: S102 - our own source
        for name in ("planar_uv", "_mark_outlines", "_build_terrain_mesh", "build_terrain"):
            body = re.search(rf"\ndef {name}\(.*?\n(?=\ndef |\n# ---|\n[A-Z_]+ = )", source, re.S)
            exec(body.group(0), namespace)  # noqa: S102 - our own source
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(Path(tmp) / "terrain_mesh.npz", **self.mesh.to_npz_fields())
            scene = {"terrain": {"file": "terrain_mesh.npz"}, "origin_rd": [40.0, 30.0],
                     "ground_z_offset_nap": 2.0,
                     "aerial": {"bbox_local": [-60.0, -60.0, 60.0, 60.0]}}
            namespace["build_terrain"](scene, Path(tmp), "M")
        self.assertEqual(built["vertices"], len(self.mesh.vertices))
        self.assertEqual(built["polygons"], len(self.mesh))
        outline = built["attributes"]["outline"].values
        self.assertEqual(int((outline > 0).sum()), len(self.mesh.edges))
        seams = built["obj"].data.edges.seams
        self.assertEqual(int(seams.sum()), int(((self.mesh.edge_on & 7) > 0).sum()))
        groups = {g.name: g.members for g in built["obj"].vertex_groups}
        np.testing.assert_array_equal(
            sorted(groups["outline_waterline"]),
            np.flatnonzero(self.mesh.vertex_on & WATERLINE),
        )
        np.testing.assert_array_equal(
            sorted(groups["outline_building"]),
            np.flatnonzero(self.mesh.vertex_on & BUILDING_EDGE),
        )
        for name in ("measured_z", "ground_kind", "ground_part"):
            self.assertIn(name, built["attributes"])

    def test_the_config_names_what_the_terrain_follows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            base = {"name": "x", "style": "survey",
                    "bbox": {"crs": "EPSG:28992", "xmin": 136000,
                             "ymin": 455000, "xmax": 137000, "ymax": 456000}}
            path.write_text(json.dumps(base))
            self.assertEqual(load_config(path).terrain["feature_edges"],
                             ["water", "roads", "buildings"])
            # The layered style's terrain follows its own layers' outlines.
            path.write_text(json.dumps({**base, "style": "layered"}))
            self.assertEqual(load_config(path).terrain["feature_edges"], [])
            path.write_text(json.dumps({**base, "terrain": {"feature_edges": False}}))
            self.assertEqual(load_config(path).terrain["feature_edges"], [])
            path.write_text(json.dumps({**base, "terrain": {"feature_edges": ["Water"]}}))
            self.assertEqual(load_config(path).terrain["feature_edges"], ["water"])
            path.write_text(json.dumps({**base, "terrain": {"feature_edges": ["hedges"]}}))
            with self.assertRaises(ValueError):
                load_config(path)


class TestTerrainMeshHelpers(unittest.TestCase):
    """Each of these made a crack, an overlap or a hole over Bronbeek once.

    The small test area never trips them, so each is pinned down here with
    the shape that did.
    """

    def test_a_shared_edge_gets_identical_stations_from_both_sides(self):
        import shapely

        from src.terrain_mesh import _with_stations

        rng = np.random.default_rng(5)
        for _ in range(50):
            a = rng.uniform(0, 500, 2).round(1)
            b = a + rng.uniform(5, 30, 2).round(1)
            c = a + np.array([0.0, -40.0])
            d = a + np.array([0.0, 40.0])
            left = _with_stations(shapely.Polygon([a, b, d]), 3.2)
            right = _with_stations(shapely.Polygon([b, a, c]), 3.2)
            ab = b - a

            def on_ab(poly):
                return {
                    tuple(p) for p in np.asarray(poly.exterior.coords)
                    if abs(ab[0] * (p - a)[1] - ab[1] * (p - a)[0]) < 1e-6 * np.hypot(*ab)
                }

            self.assertEqual(on_ab(left), on_ab(right))
            self.assertGreater(len(on_ab(left)), 2)

    def test_a_flat_triangle_keeps_its_middle_vertex(self):
        from src.terrain_mesh import _without_flat_triangles

        a, m, b, c = np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([2.0, 0.0]), np.array([1.0, 1.0])
        out = _without_flat_triangles(np.array([[a, m, b], [a, b, c]]))
        self.assertEqual(len(out), 2)
        used = {tuple(p) for t in out for p in t}
        self.assertIn(tuple(m), used)
        area = 0.5 * np.abs((out[:, 1, 0] - out[:, 0, 0]) * (out[:, 2, 1] - out[:, 0, 1])
                            - (out[:, 2, 0] - out[:, 0, 0]) * (out[:, 1, 1] - out[:, 0, 1]))
        self.assertAlmostEqual(float(area.sum()), 1.0)

    def test_a_square_a_pointed_outline_slips_into_is_not_grid(self):
        import shapely

        from src.terrain_mesh import _core_cells

        axis = np.arange(0.0, 12.01, 2.0)
        notch = shapely.Polygon([(3.45, 12.0), (3.55, 12.0), (3.5, 4.5)])
        area = shapely.box(0.0, 0.0, 12.0, 12.0).difference(notch)
        taken = np.zeros((len(axis) - 1, len(axis) - 1), dtype=bool)
        cells = {tuple(c) for c in _core_cells(area, axis, axis, taken)}
        # The square from (2, 4) to (4, 6): its nine samples miss the notch.
        self.assertNotIn((1, 2), cells)
        self.assertIn((3, 2), cells)

    def test_a_gap_left_at_the_bbox_edge_is_given_away(self):
        import shapely

        from src.terrain_mesh import _fill_gaps

        frame = shapely.box(0.0, 0.0, 10.0, 10.0)
        left = shapely.Polygon([(0, 0), (5, 0), (5, 10), (0.3, 10), (0, 9)])
        right = shapely.box(5.0, 0.0, 10.0, 10.0)
        filled = _fill_gaps([left, right], frame)
        self.assertAlmostEqual(shapely.union_all(filled).area, 100.0, places=6)

    def test_a_rung_grazing_the_outline_is_flagged(self):
        import shapely

        from src.terrain_mesh import _grazes

        # An L-shaped region: a rung from one arm to the other can pass a
        # hair's breadth from the inner corner at (5, 5).
        outline = shapely.Polygon([(0, 0), (10, 0), (10, 10), (5, 10), (5, 5), (0, 5)]).boundary
        clear = shapely.LineString([(0.0, 2.0), (10.0, 2.0)])
        grazing = shapely.LineString([(0.0, 4.895), (10.0, 5.095)])  # 5 mm below the corner
        self.assertEqual(list(_grazes([clear, grazing], outline)), [False, True])

    def test_a_rung_middle_goes_into_the_hole_of_a_face_too(self):
        import shapely

        from src.terrain_mesh import _key, _with_middles

        hole = [(4.0, 4.0), (6.0, 4.0), (6.0, 6.0), (4.0, 6.0)]
        face = shapely.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [hole])
        middle = np.array([5.0, 4.0])
        middles = {tuple(sorted((_key((4.0, 4.0)), _key((6.0, 4.0))))): middle}
        withd = _with_middles(face, middles)
        self.assertIn(tuple(middle), {tuple(p) for p in np.asarray(withd.interiors[0].coords)})

    def test_a_strip_too_narrow_for_rows_gets_no_grid_square(self):
        """4.5 m of ground between two outlines: a 2 m square fits in it, a
        row along each side does not. A lone square would only break up the
        ladder straight across it."""
        import shapely

        from src.terrain_mesh import LAND, ROW, _mesh_region

        axis = np.arange(0.0, 60.01, 2.0)
        frame = shapely.segmentize(shapely.box(0.0, 0.0, 60.0, 60.0), 2.0001)
        outer = shapely.difference(frame.buffer(8.0, join_style="mitre"), frame)
        strip = shapely.box(10.0, 9.3, 40.0, 13.8)
        taken = np.zeros((len(axis) - 1, len(axis) - 1), dtype=bool)
        faces, cells, inset, _ = _mesh_region(
            strip, LAND, frame, outer, axis, axis, taken, row_m=2.0, margin_m=0.7,
        )
        self.assertTrue(inset.is_empty)
        self.assertEqual(len(cells), 0)
        self.assertFalse(taken.any())
        self.assertTrue(faces)
        self.assertTrue(all(part == ROW for _, part in faces))

    def test_nested_polygons_are_all_found(self):
        import shapely

        from src.terrain_mesh import _parts

        nested = shapely.GeometryCollection([
            shapely.MultiPolygon([shapely.box(0, 0, 1, 1), shapely.box(2, 0, 3, 1)]),
            shapely.LineString([(0, 0), (5, 5)]),
        ])
        self.assertEqual(len(_parts(nested)), 2)


class TestTerrainMeshAwkwardShapes(unittest.TestCase):
    """Shapes that cracked the terrain while it was being built, one by one.

    Each is meshed on its own, and the sheet has to stay closed. The guard
    against each crack sits in `src/terrain_mesh.py`; the tests above check
    each guard works, these that it is used.
    """

    @classmethod
    def setUpClass(cls):
        cls.terrain = _outline_terrain()[0]

    def _closed(self, **layers):
        from src.terrain_mesh import build_terrain_mesh
        from src.validate import CheckReport, check_terrain_mesh

        mesh = build_terrain_mesh(self.terrain, **layers)
        self.assertNotIn("fallback", mesh.stats)
        report = CheckReport()
        check_terrain_mesh(report, types_namespace(mesh=mesh))
        verdict = {c.name: c for c in report.checks}["terrain_is_one_closed_sheet"]
        self.assertTrue(verdict.passed, verdict.detail)
        return mesh

    @staticmethod
    def _water(*rings, level=1.2):
        from src.surfaces import WaterBody

        rings = [np.array(r + r[:1], dtype=np.float64) for r in rings]
        return [WaterBody(rings=rings, level_nap=level, area_m2=0.0, measured=True)]

    def test_a_house_corner_just_inside_the_bbox(self):
        """20 cm from the edge. Snapping the corners together pulled the
        ground off the edge of the area and left a sliver of nothing."""
        corners = np.array([[90.0, 2.0], [99.8, 7.1], [95.0, 16.0], [85.0, 11.0]])
        roof = np.concatenate([corners, np.full((4, 1), 8.0)], axis=1)
        house = types_namespace(roof_tris=roof[[[0, 1, 2], [0, 2, 3]]])
        self._closed(buildings=types_namespace(buildings=[house]))

    def test_a_small_island_in_a_ditch(self):
        """No rung can cross the island, so the ladder cell around it has it
        as a hole -- and still needs the bed points of the rungs on either
        side, which the cells beside it are split at."""
        from src.terrain_mesh import BED

        ditch = [(10.0, 40.0), (50.0, 40.0), (50.0, 44.4), (10.0, 44.4)]
        island = [(29.5, 41.7), (30.5, 41.7), (30.5, 42.7), (29.5, 42.7)]
        mesh = self._closed(water=self._water(ditch, island))
        self.assertTrue((mesh.edge_on & BED).any())

    def test_a_ditch_that_tapers_to_half_a_metre(self):
        """The rung across the end was snapped onto the far corner, so it
        ran along the outline, and its bed point went into the water's side
        of the bank only."""
        ditch = [(10.0, 40.0), (40.0, 41.75), (40.0, 42.25), (10.0, 44.0)]
        self._closed(water=self._water(ditch))

    def test_a_grid_spacing_that_is_not_whole_centimetres(self):
        """100 m in 33 squares of 3.0303 m, as 250 m at draft detail is 63 of
        3.968254 m. The grid squares kept their exact corners while the faces
        beside them, noded on the centimetre grid, had theirs rounded: every
        edge between the two was a crack (2,818 over Utrecht Vismarkt)."""
        import types

        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.terrain_mesh import CORE

        bbox = BBox(1000.0, 2000.0, 1100.0, 2100.0)
        axis = np.linspace(0.0, 100.0, 34)
        gx, gy = np.meshgrid(1000.0 + axis, 2000.0 + axis)
        heights = (2.0 + 0.3 * np.sin(gx / 7.0) * np.cos(gy / 9.0)).astype(np.float32)
        terrain = TerrainResult(
            heights=heights.copy(), xs=1000.0 + axis, ys=2000.0 + axis, bbox=bbox,
            center_z_nap=2.0, nodata_fraction_raw=0.0, filled_fraction=0.0,
            geotiff_path=None, coverage_id="t", resolution_m=0.5, measured=heights.copy(),
        )
        corners = np.array([[1030.0, 2030.0], [1055.0, 2032.0], [1052.0, 2061.0], [1028.0, 2058.0]])
        roof = np.concatenate([corners, np.full((4, 1), 8.0)], axis=1)
        house = types.SimpleNamespace(roof_tris=roof[[[0, 1, 2], [0, 2, 3]]])
        pond = [(1070.0, 2070.0), (1090.0, 2072.0), (1088.0, 2090.0), (1072.0, 2088.0)]
        saved, self.terrain = self.terrain, terrain
        try:
            mesh = self._closed(
                buildings=types.SimpleNamespace(buildings=[house]),
                water=self._water([(x + 0.0, y + 0.0) for x, y in pond]),
            )
        finally:
            self.terrain = saved
        self.assertTrue((mesh.face_part == CORE).any())
        # A grid node, rounded to the centimetre, still has the node's height.
        node = np.argmin(np.hypot(mesh.vertices[:, 0] - 1000.0 - axis[11],
                                  mesh.vertices[:, 1] - 2000.0 - axis[5]))
        self.assertLess(abs(mesh.vertices[node, 0] - 1000.0 - axis[11]), 0.006)
        self.assertAlmostEqual(float(mesh.measured_z[node]), float(heights[5, 11]), places=5)


def types_namespace(**kwargs):
    import types

    return types.SimpleNamespace(**kwargs)


def _rect_ring(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float)


def _layered_fixture():
    """A 160 m square with everything the layered ground is made of.

    Lumpy ground with the motorway on a 2 m bank along the south, a street
    across the middle with a footpath either side and a brick side street
    off it to the north, a lawn, a green traffic island in the street (a
    hole in the street's polygon, as the BGT has it), and a bridge deck at
    level 1, which the layers leave to the structures stage.
    """
    from src.elevation import TerrainResult
    from src.geo import BBox
    from src.layered import GRASS, MOTORWAY, ROAD, WALKWAY, GroundArea

    bbox = BBox(1000.0, 2000.0, 1160.0, 2160.0)
    axis_x = np.linspace(bbox.xmin, bbox.xmax, 81)
    axis_y = np.linspace(bbox.ymin, bbox.ymax, 81)
    gx, gy = np.meshgrid(axis_x, axis_y)
    heights = (
        3.0 + 1.5 * np.sin((gx - 1000.0) / 23.0) * np.cos((gy - 2000.0) / 31.0)
        + np.clip((20.0 - np.abs(gy - 2020.0)) / 5.0, 0.0, 2.0)
    ).astype(np.float32)
    terrain = TerrainResult(
        heights=heights.copy(), xs=axis_x, ys=axis_y, bbox=bbox, center_z_nap=3.0,
        nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
        coverage_id="t", resolution_m=0.5, measured=heights.copy(),
    )
    island = _rect_ring(1120.0, 2078.0, 1130.0, 2082.0)
    areas = [
        GroundArea([_rect_ring(1000.0, 2010.0, 1160.0, 2030.0)], MOTORWAY, "Asfalt"),
        GroundArea([_rect_ring(1000.0, 2075.0, 1160.0, 2085.0), island[::-1]], ROAD, "Asfalt"),
        GroundArea([_rect_ring(1075.0, 2085.0, 1085.0, 2160.0)], ROAD, "Bakstenen"),
        GroundArea([_rect_ring(1000.0, 2072.0, 1160.0, 2075.0)], WALKWAY, "Beton_Geel"),
        GroundArea([_rect_ring(1000.0, 2085.0, 1075.0, 2088.0)], WALKWAY, "Beton_Geel"),
        GroundArea([_rect_ring(1085.0, 2085.0, 1160.0, 2088.0)], WALKWAY, "Beton_Geel"),
        GroundArea([island], GRASS, "Gras"),
        GroundArea([_rect_ring(1100.0, 2100.0, 1150.0, 2150.0)], GRASS, "Gras"),
        GroundArea([_rect_ring(1030.0, 2000.0, 1040.0, 2045.0)], ROAD, "Asfalt", level=1),
    ]
    return terrain, areas


class TestLayeredSurfaces(unittest.TestCase):
    """What the layered style fetches besides its own ground."""

    def _build(self, surfaces_cfg: dict, keep_areas: bool, **extra):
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
                    keep_areas=keep_areas, **extra,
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

    def test_the_ground_is_mended_by_the_water_before_the_roads_are_laid(self):
        """The streets up to a canal bridge are filled once the water is
        known, and the road mesh, laid on that ground, has to come after."""
        from unittest import mock

        order = []

        class Laid(Exception):
            pass

        def lay(*_args, **_kwargs):
            order.append("roads")
            raise Laid

        def mend(water):
            order.append(("mend", len(water)))

        with mock.patch("src.roads.build_road_mesh", lay), self.assertRaises(Laid):
            self._build({}, keep_areas=False, before_roads=mend)
        self.assertEqual(order, [("mend", 1), "roads"])


class TestQuadTerrain(unittest.TestCase):
    """The layered terrain laid out in quads, as the modellers asked for."""

    @classmethod
    def setUpClass(cls):
        from src.layered import build_layered_ground
        from src.surfaces import WaterBody

        cls.terrain, cls.areas = _layered_fixture()
        cls.ditch = WaterBody(
            rings=[_rect_ring(1100.0, 2040.0, 1150.0, 2043.0)], level_nap=2.0,
            area_m2=150.0, measured=True,
        )
        cls.ground = build_layered_ground(
            cls.terrain, cls.areas, prefix="T", water=[cls.ditch]
        )

    def _faces(self, ground, layer):
        mesh = ground.mesh
        starts = mesh.loop_starts
        for f in np.flatnonzero(mesh.face_kind == layer):
            yield mesh.vertices[mesh.face_loops[starts[f]: starts[f] + mesh.face_sizes[f]]]

    def test_the_terrain_is_quads(self):
        """"Complete triangulation < some quads": the default is the quad mesh."""
        stats = self.ground.stats
        self.assertEqual(stats["mesher"], "quads")
        self.assertGreater(stats["quad_share"], 0.8)
        self.assertTrue(set(np.unique(self.ground.mesh.face_sizes)) <= {3, 4})

    def test_a_road_is_one_quad_from_kerb_to_kerb(self):
        """"Prefer whole continuous quads for roads": away from the junction
        and the island, every face of the 10 m street runs right across it."""
        from src.layered import ROAD

        across = []
        for corners in self._faces(self.ground, ROAD):
            x, y = corners[:, 0], corners[:, 1]
            if 1010.0 < x.min() and x.max() < 1060.0 and y.min() >= 2074.9 and y.max() <= 2085.1:
                across.append(len(corners) == 4 and y.min() < 2075.1 and y.max() > 2084.9)
        self.assertGreater(len(across), 5)
        self.assertTrue(all(across))

    def test_a_ditch_is_cut_into_the_ground(self):
        """"Missing ditches": the middle of a ditch is cut below its banks --
        `ditch_depth_m` below the water level, but no steeper than 45° from
        the bank, as no ditch is -- and no water surface is drawn."""
        v = self.ground.mesh.vertices
        middle = (v[:, 0] > 1102) & (v[:, 0] < 1148) & (np.abs(v[:, 1] - 2041.5) < 0.2)
        banks = (v[:, 0] > 1102) & (v[:, 0] < 1148) & (
            (np.abs(v[:, 1] - 2040.0) < 0.05) | (np.abs(v[:, 1] - 2043.0) < 0.05))
        self.assertTrue(middle.any())
        self.assertTrue(banks.any())
        for x, y, z in v[middle]:
            near = banks & (np.abs(v[:, 0] - x) < 4.0)
            drop = v[near, 2] - z
            self.assertTrue((drop > 0.3).all())
            run = np.hypot(v[near, 0] - x, v[near, 1] - y)
            self.assertTrue((drop <= run + 1e-6).all())
        self.assertGreater(self.ground.stats["water_faces"], 0)
        self.assertEqual(self.ground.stats["water_bodies"], 1)

    def test_one_square_size_everywhere(self):
        """"The difference in resolution throughout the map": no squares merged
        away from the middle and no loops cut where the survey rises, so every
        grid square is the same size, and the ground still follows the survey."""
        stats = self.ground.stats
        self.assertEqual(set(stats["grid_squares"]), {"4 m"})
        self.assertNotIn("grid_blocks", stats)
        self.assertNotIn("loops_cut_to_the_survey", stats)
        self.assertLess(stats["grid_error_p95_m"], 0.5)
        # Its outlines run east-west and north-south: the grid is not turned.
        self.assertEqual(stats["grid_angle_deg"], 0.0)
        # Bigger squares, the same everywhere, for fewer faces.
        from src.layered import build_layered_ground

        coarse = build_layered_ground(self.terrain, self.areas, prefix="T", square_m=8.0)
        self.assertEqual(set(coarse.stats["grid_squares"]), {"8 m"})
        self.assertLess(coarse.stats["faces"], 0.6 * stats["faces"])
        self._assert_closed(coarse.mesh)

    def test_the_grid_is_turned_to_the_streets(self):
        """Across Hoek van Holland the streets run 36 degrees off north, and
        every row along one met the north-south grid in a band of triangles.
        Turned to the streets, the rows meet it square on."""
        import shapely

        from src.layered import GRASS, ROAD, build_layered_ground
        from src.layered import GroundArea

        angle = 30.0
        centre = shapely.Point(1080.0, 2080.0)

        def turned(x0, y0, x1, y1):
            box = shapely.affinity.rotate(shapely.box(x0, y0, x1, y1), angle, origin=centre)
            frame = shapely.box(1000.0, 2000.0, 1160.0, 2160.0)
            part = box.intersection(frame)
            return [np.asarray(part.exterior.coords)]

        import shapely.affinity  # noqa: F401

        areas = [
            GroundArea(turned(960.0, 2070.0, 1200.0, 2082.0), ROAD, "Asfalt"),
            GroundArea(turned(1074.0, 1960.0, 1086.0, 2070.0), ROAD, "Asfalt"),
            GroundArea(turned(1000.0, 2100.0, 1060.0, 2150.0), GRASS, "Gras"),
            GroundArea(turned(1095.0, 2000.0, 1150.0, 2060.0), GRASS, "Gras"),
        ]
        ground = build_layered_ground(self.terrain, areas, prefix="T")
        self.assertAlmostEqual(ground.stats["grid_angle_deg"], angle, delta=0.5)
        self._assert_closed(ground.mesh)
        # In 160 m, the edge of the area -- now at 30 degrees to the grid --
        # is a good part of it, and is cut into triangles.
        self.assertGreater(ground.stats["quad_share"], 0.7)
        # The grid squares are square to the streets.
        mesh = ground.mesh
        starts = mesh.loop_starts
        square = 0
        for f in np.flatnonzero(mesh.face_sizes == 4):
            ring = mesh.vertices[mesh.face_loops[starts[f]: starts[f] + 4], :2]
            side = ring[1] - ring[0]
            if abs(np.hypot(*side) - 4.0) < 1e-3:
                turn = np.degrees(np.arctan2(side[1], side[0])) % 90.0
                square += abs(turn - angle) < 0.5
        self.assertGreater(square, 300)

    def test_the_way_the_streets_run(self):
        """Measured modulo 90 degrees by outline length, the edge of the area
        left out; no direction when the outlines agree on none."""
        import shapely

        from src.layered_mesh import _grid_angle

        def rect(cx, cy, w, h, deg):
            return shapely.affinity.rotate(
                shapely.box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), deg
            )

        import shapely.affinity  # noqa: F401

        streets = [(rect(50, 50, 60, 8, 37.0), 0), (rect(50, 50, 8, 60, 37.0), 0),
                   (shapely.box(0, 0, 100, 100), 0)]
        self.assertAlmostEqual(_grid_angle(streets, (100.0, 100.0)), 37.0, delta=0.2)
        self.assertAlmostEqual(
            _grid_angle([(rect(50, 50, 60, 8, -50.0), 0)], (100.0, 100.0)), 40.0, delta=0.2
        )
        circle = [(shapely.Point(50, 50).buffer(30, 64), 0)]
        self.assertEqual(_grid_angle(circle, (100.0, 100.0)), 0.0)

    def test_a_big_leftover_face_is_filled_through_the_grid(self):
        """"The roads should all be ladders": what the rows leave of a junction
        was fanned from its corners into slivers; filled through the grid
        nodes inside it, it is quads the size of a grid square."""
        import shapely

        from src.terrain_mesh import _fill, _fill_spaced

        xs = ys = np.arange(0.0, 41.0, 4.0)
        ring = []
        for (ax, ay), (bx, by) in zip(
            [(2, 2), (30, 2), (30, 26), (2, 26)], [(30, 2), (30, 26), (2, 26), (2, 2)]
        ):
            n = int(round(max(abs(bx - ax), abs(by - ay)) / 4.0))
            ring.extend((ax + (bx - ax) * k / n, ay + (by - ay) * k / n) for k in range(n))
        face = shapely.Polygon(ring)

        def worst_angle(faces):
            worst = 180.0
            for f in faces:
                f = np.asarray(f)
                for i in range(len(f)):
                    a, b, c = f[i - 1], f[i], f[(i + 1) % len(f)]
                    u, v = a - b, c - b
                    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
                    worst = min(worst, np.degrees(np.arccos(np.clip(cos, -1, 1))))
            return worst

        spaced = _fill_spaced(face, xs, ys)
        fanned = _fill(face)
        area = sum(shapely.Polygon(f).area for f in spaced)
        self.assertAlmostEqual(area, face.area, places=6)
        # Every face the right way up and with area: the stations along a
        # straight edge made flat triangles, upside down in the model.
        for f in spaced:
            f = np.asarray(f)
            signed = 0.5 * np.sum(f[:, 0] * np.roll(f[:, 1], -1) - np.roll(f[:, 0], -1) * f[:, 1])
            self.assertGreater(signed, 1e-6)
        # Each outline station is a corner of some face, so no neighbour is
        # left with a vertex this fill lacks.
        corners = {tuple(np.round(p, 6)) for f in spaced for p in np.asarray(f)}
        for p in ring:
            self.assertIn(tuple(np.round(p, 6)), corners)
        self.assertGreater(sum(len(f) == 4 for f in spaced) / len(spaced), 0.7)
        self.assertGreater(worst_angle(spaced), 25.0)
        self.assertLess(worst_angle(fanned), worst_angle(spaced))

    def test_the_quad_terrain_is_one_closed_sheet(self):
        self._assert_closed(self.ground.mesh)

    def _assert_closed(self, mesh):
        """Every inner edge is shared by two faces, and the faces cover the area."""
        starts = mesh.loop_starts
        nxt = np.arange(len(mesh.face_loops)) + 1
        nxt[starts + mesh.face_sizes - 1] = starts
        pairs = np.sort(np.column_stack([mesh.face_loops, mesh.face_loops[nxt]]), axis=1)
        _, counts = np.unique(pairs, axis=0, return_counts=True)
        self.assertLessEqual(counts.max(), 2)
        tris, _ = mesh.triangles()
        p = mesh.vertices[:, :2]
        a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
        area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                            - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
        self.assertAlmostEqual(area.sum(), 160.0 * 160.0, delta=1.0)
        # Open edges only along the edge of the area.
        once = np.unique(pairs, axis=0, return_counts=True)
        edges = once[0][once[1] == 1]
        mid = 0.5 * (p[edges[:, 0]] + p[edges[:, 1]])
        on_frame = (
            (np.abs(mid[:, 0] - 1000) < 1e-3) | (np.abs(mid[:, 0] - 1160) < 1e-3)
            | (np.abs(mid[:, 1] - 2000) < 1e-3) | (np.abs(mid[:, 1] - 2160) < 1e-3)
        )
        self.assertTrue(on_frame.all())

    def test_a_gap_between_two_pieces_is_not_a_hole(self):
        """Regions are meshed one by one, so a sliver no piece covers -- left
        where a hairpin was trimmed -- went to nobody: at Hazeldonk, 23 crack
        edges. It goes to the neighbour sharing most outline with it."""
        import shapely

        from src.layered_mesh import quad_terrain
        from src.terrain_mesh import TerrainMesh

        west = shapely.Polygon([(0, 0), (80, 0), (79.8, 160), (0, 160)])
        east = shapely.Polygon([(80, 0), (160, 0), (160, 160), (80, 160)])
        vertices, sizes, loops, codes, part, _ = quad_terrain(
            self.terrain, [(west, 0), (east, 6 * 16 + 6)], [], codes_wet=15,
            depth_m=0.6, paved_codes=set(),
        )
        mesh = TerrainMesh(
            vertices=vertices, measured_z=vertices[:, 2], face_sizes=sizes,
            face_loops=loops, face_kind=np.zeros(len(sizes), dtype=np.int8),
            face_part=part.astype(np.int8), vertex_on=np.zeros(len(vertices), dtype=np.int32),
            edges=np.zeros((0, 2), dtype=np.int64), edge_on=np.zeros(0, dtype=np.int32),
        )
        self._assert_closed(mesh)

    def test_two_pieces_overlapping_are_meshed_once(self):
        """Two pieces both claiming a lens of ground were meshed twice, their
        edges matching neither neighbour: 14 crack edges over Rotterdam."""
        import shapely

        from src.layered_mesh import quad_terrain
        from src.terrain_mesh import TerrainMesh

        west = shapely.Polygon([(0, 0), (80.6, 0), (80.6, 160), (0, 160)])
        east = shapely.Polygon([(80, 0), (160, 0), (160, 160), (79.4, 160)])
        vertices, sizes, loops, codes, part, stats = quad_terrain(
            self.terrain, [(west, 0), (east, 6 * 16 + 6)], [], codes_wet=15,
            depth_m=0.6, paved_codes=set(),
        )
        self.assertEqual(stats["pieces_overlapping"], 1)
        mesh = TerrainMesh(
            vertices=vertices, measured_z=vertices[:, 2], face_sizes=sizes,
            face_loops=loops, face_kind=np.zeros(len(sizes), dtype=np.int8),
            face_part=part.astype(np.int8), vertex_on=np.zeros(len(vertices), dtype=np.int32),
            edges=np.zeros((0, 2), dtype=np.int64), edge_on=np.zeros(0, dtype=np.int32),
        )
        self._assert_closed(mesh)

    def test_strips_narrower_than_a_row_are_folded_into_a_neighbour(self):
        """Three BGT borders 35-40 cm wide side by side along a quay at Hoek van
        Holland: narrower than any row, and the rows beside them missed their
        outlines by 20 cm. 21 crack edges."""
        import shapely

        from src.layered_mesh import _without_thin, quad_terrain
        from src.terrain_mesh import TerrainMesh

        west = shapely.Polygon([(0, 0), (80, 0), (80, 160), (0, 160)])
        a = shapely.Polygon([(80, 0), (80.35, 0), (80.45, 160), (80, 160)])
        b = shapely.Polygon([(80.35, 0), (80.75, 0), (80.8, 160), (80.45, 160)])
        east = shapely.Polygon([(80.75, 0), (160, 0), (160, 160), (80.8, 160)])
        pieces = [(west, 0), (a, 6 * 16 + 6), (b, 6 * 16 + 6), (east, 0)]
        folded, count = _without_thin(pieces, 0.5)
        self.assertEqual(count, 2)
        self.assertEqual(len(folded), 2)
        self.assertAlmostEqual(sum(p.area for p, _ in folded), 160 * 160, places=3)

        vertices, sizes, loops, codes, part, stats = quad_terrain(
            self.terrain, pieces, [], codes_wet=15,
            depth_m=0.6, paved_codes=set(),
        )
        self.assertEqual(stats["thin_strips_folded"], 2)
        mesh = TerrainMesh(
            vertices=vertices, measured_z=vertices[:, 2], face_sizes=sizes,
            face_loops=loops, face_kind=np.zeros(len(sizes), dtype=np.int8),
            face_part=part.astype(np.int8), vertex_on=np.zeros(len(vertices), dtype=np.int32),
            edges=np.zeros((0, 2), dtype=np.int64), edge_on=np.zeros(0, dtype=np.int32),
        )
        self._assert_closed(mesh)

    def test_a_thin_land_strip_along_water_stays_land(self):
        import shapely

        from src.layered_mesh import _without_thin

        water = shapely.Polygon([(0, 0), (50, 0), (50, 100), (0, 100)])
        hedge = shapely.Polygon([(50, 0), (50.4, 0), (50.4, 100), (50, 100)])
        lawn = shapely.Polygon([(50.4, 0), (52, 0), (52, 100), (50.4, 100)])
        folded, count = _without_thin([(water, 15), (hedge, 7), (lawn, 7)], 0.5, wet_code=15)
        self.assertEqual(count, 1)
        wet = [p for p, c in folded if c == 15]
        self.assertAlmostEqual(wet[0].area, 50 * 100, places=3)

    def test_a_thin_strip_goes_to_a_walkway_last(self):
        """A walkway is kerbed along its outline, so a strip of anything else
        folded into it gets a kerb, needle tips and all (TestKerbsInBlender);
        it goes to the street beside it, though it shares less with that."""
        import shapely

        from src.layered_mesh import _without_thin

        walkway = shapely.Polygon([(0, 0), (50, 0), (50, 100), (0, 100)])
        strip = shapely.Polygon([(50, 0), (50.4, 0), (50.4, 100), (50, 100)])
        lawn = shapely.Polygon([(50.4, 0), (52, 0), (52, 40), (50.4, 40)])
        street = shapely.Polygon([(50.4, 40), (52, 40), (52, 100), (50.4, 100)])
        pieces = [(walkway, 84), (strip, 0), (lawn, 102), (street, 17)]
        folded, count = _without_thin(pieces, 0.5, kerbed_codes={84})
        self.assertEqual(count, 1)
        self.assertAlmostEqual(next(p for p, c in folded if c == 17).area, 1.6 * 60 + 0.4 * 100, places=3)
        self.assertAlmostEqual(next(p for p, c in folded if c == 84).area, 50 * 100, places=3)
        # Beside walkways only, it still goes into one.
        folded, _ = _without_thin([(walkway, 84), (strip, 0), (lawn.union(street), 84)], 0.5,
                                  kerbed_codes={84})
        self.assertAlmostEqual(sum(p.area for p, c in folded if c == 84), 52 * 100, places=3)

    def test_a_loose_piece_of_mesh_on_the_sheet_goes(self):
        from src.layered_mesh import _floating

        # A 2x2 sheet of unit squares, and one small square lying on it.
        xy = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1], [0, 2], [1, 2], [2, 2],
                       [0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]], dtype=float)
        faces = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7], [9, 10, 11, 12]]
        sizes = np.array([4] * 5)
        loops = np.array([i for f in faces for i in f])
        self.assertEqual(list(_floating(xy, sizes, loops)), [False] * 4 + [True])

    def test_a_ditch_bank_is_held_to_its_slope_against_the_bank_edge(self):
        """The bank's vertices can be metres apart along it while the bank is
        30 cm away: measured to the vertices, the bed dropped 0.9 m in those
        30 cm, a wall 70° steep, and Shrinkwrap threw the grass beside it 13 cm
        up. Measured to the bank edge, the drop is at most the run."""
        from src.layered_mesh import _gentle_banks

        xy = np.array([[0.0, 0.0], [6.0, 0.0], [3.0, -0.3], [0.0, 5.0], [6.0, 5.0]])
        heights = np.array([1.0, 1.0, -0.5, 1.0, 1.0])
        # A water triangle under the bank edge 0-1, and land above it.
        loops = np.array([1, 0, 2, 0, 1, 4, 3])
        sizes = np.array([3, 4])
        kind = np.array([2, 0])
        out = _gentle_banks(heights, loops, sizes, kind, xy, 2)
        self.assertAlmostEqual(out[2], 1.0 - 0.3, places=6)
        self.assertTrue(np.allclose(out[[0, 1, 3, 4]], 1.0))

    def test_a_quay_holds_no_bank_up(self):
        """Along a quay wall the water goes straight down, and further out the
        quay edge must not lift the bed into a fake 45 degree bank either:
        at Hoek van Holland it rose to +2.4 m two metres off the ferry quay."""
        import shapely

        from src.layered_mesh import _gentle_banks

        xy = np.array([[0.0, 0.0], [6.0, 0.0], [3.0, -2.5], [0.0, 5.0], [6.0, 5.0]])
        heights = np.array([4.3, 4.3, -0.9, 4.3, 4.3])
        loops = np.array([1, 0, 2, 0, 1, 4, 3])
        sizes = np.array([3, 4])
        kind = np.array([2, 0])
        quay = shapely.LineString([(0, 0), (6, 0)]).buffer(1.5)
        out = _gentle_banks(heights, loops, sizes, kind, xy, 2, steep=quay)
        self.assertAlmostEqual(out[2], -0.9, places=6)
        # Without the quay the same bank holds the bed up at 45 degrees.
        self.assertAlmostEqual(_gentle_banks(heights, loops, sizes, kind, xy, 2)[2], 4.3 - 2.5, places=6)

    def test_the_triangulation_can_still_be_asked_for(self):
        from src.layered import build_layered_ground

        ground = build_layered_ground(self.terrain, self.areas, prefix="T", mesher="triangles")
        self.assertEqual(ground.stats["mesher"], "triangles")
        self.assertLessEqual(ground.stats["grid_error_max_m"], 0.5 + 1e-6)


class TestRibcageTerrain(unittest.TestCase):
    """The ribcage layout: the 3D team's, beside the grid, on the same fixture.

    Quads do the work across the spaces and follow their shape, triangles
    fill in at the edges, and the quads are never just the underlying grid.
    """

    @classmethod
    def setUpClass(cls):
        from src.layered import build_layered_ground
        from src.surfaces import WaterBody

        cls.terrain, cls.areas = _layered_fixture()
        cls.ditch = WaterBody(
            rings=[_rect_ring(1100.0, 2040.0, 1150.0, 2043.0)], level_nap=2.0,
            area_m2=150.0, measured=True,
        )
        cls.ground = build_layered_ground(
            cls.terrain, cls.areas, prefix="T", water=[cls.ditch], mesher="ribcage",
        )
        cls.grid = build_layered_ground(
            cls.terrain, cls.areas, prefix="T", water=[cls.ditch], mesher="quads",
        )

    def test_it_is_the_ribcage_and_it_is_lighter(self):
        stats = self.ground.stats
        self.assertEqual(stats["mesher"], "ribcage")
        self.assertTrue(set(np.unique(self.ground.mesh.face_sizes)) <= {3, 4})
        self.assertGreater(stats["quad_share"], 0.5)
        self.assertLess(len(self.ground.mesh.face_sizes), len(self.grid.mesh.face_sizes))
        self.assertEqual(stats["regions_filled_whole"], 0)

    def test_it_is_one_closed_sheet(self):
        TestQuadTerrain._assert_closed(self, self.ground.mesh)

    def test_a_road_is_one_quad_from_kerb_to_kerb(self):
        """Ribs straight across the 10 m street, away from the junction and
        the island: a ladder."""
        from src.layered import ROAD

        across = []
        for corners in TestQuadTerrain._faces(self, self.ground, ROAD):
            x, y = corners[:, 0], corners[:, 1]
            if 1010.0 < x.min() and x.max() < 1060.0 and y.min() >= 2074.9 and y.max() <= 2085.1:
                across.append(len(corners) == 4 and y.min() < 2075.1 and y.max() > 2084.9)
        self.assertGreater(len(across), 5)
        self.assertTrue(all(across))

    def test_a_ditch_is_still_cut_in(self):
        v = self.ground.mesh.vertices
        middle = (v[:, 0] > 1102) & (v[:, 0] < 1148) & (v[:, 1] > 2040.2) & (v[:, 1] < 2042.8)
        self.assertTrue(middle.any(), "no vertex inside the ditch to carve its bed with")
        self.assertLess(float(v[middle, 2].min()), 2.0 - 0.1)

    def test_it_stays_on_the_survey(self):
        self.assertLess(self.ground.stats["grid_error_p95_m"], 0.5)

    def test_an_open_space_gets_quads_turned_to_it_not_the_grid(self):
        """A lawn set at 30 degrees to the area: its lattice runs with the
        lawn, where the grid mesher's runs with the streets."""
        import shapely

        from src.layered import GRASS, GroundArea, build_layered_ground

        centre = np.array([1080.0, 2080.0])
        a = np.radians(30.0)
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        corners = np.array([[-35, -25], [35, -25], [35, 25], [-35, 25]]) @ turn.T + centre
        lawn = GroundArea([np.vstack([corners, corners[:1]])], GRASS, "Gras")
        ground = build_layered_ground(self.terrain, [lawn], prefix="T", mesher="ribcage")
        mesh = ground.mesh
        inner = shapely.Polygon(corners).buffer(-8.0)
        angles = []
        starts = mesh.loop_starts
        for f in np.flatnonzero((mesh.face_kind == GRASS) & (mesh.face_sizes == 4)):
            q = mesh.vertices[mesh.face_loops[starts[f]: starts[f] + 4], :2]
            if not inner.contains(shapely.Point(q.mean(axis=0))):
                continue
            d = q[1] - q[0]
            angles.append(np.degrees(np.arctan2(d[1], d[0])) % 90.0)
        self.assertGreater(len(angles), 4)
        off = (np.array(angles) - 30.0 + 45.0) % 90.0 - 45.0
        self.assertLess(float(np.abs(off).max()), 2.0)

    def test_two_regions_meet_vertex_for_vertex(self):
        """Each region is meshed on its own; the stations on their shared
        outline are the same on both sides, so there is no crack."""
        import shapely

        from src.ribcage_mesh import ribcage_terrain
        from src.terrain_mesh import TerrainMesh

        west = shapely.Polygon([(0, 0), (80, 0), (79.8, 160), (0, 160)])
        east = shapely.Polygon([(80, 0), (160, 0), (160, 160), (80, 160)])
        vertices, sizes, loops, codes, part, stats = ribcage_terrain(
            self.terrain, [(west, 0), (east, 6 * 16 + 6)], [], codes_wet=15,
            depth_m=0.6, paved_codes=set(),
        )
        mesh = TerrainMesh(
            vertices=vertices, measured_z=vertices[:, 2], face_sizes=sizes,
            face_loops=loops, face_kind=np.zeros(len(sizes), dtype=np.int8),
            face_part=part.astype(np.int8), vertex_on=np.zeros(len(vertices), dtype=np.int32),
            edges=np.zeros((0, 2), dtype=np.int64), edge_on=np.zeros(0, dtype=np.int32),
        )
        TestQuadTerrain._assert_closed(self, mesh)
        self.assertEqual(stats["t_junctions_mended"], 0)

    def test_the_setting_reaches_the_config(self):
        from src.config import load_config

        def load(mesher):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "c.json"
                path.write_text(json.dumps({
                    "name": "t",
                    "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
                    "layered": {"mesher": mesher},
                }))
                return load_config(path)

        self.assertEqual(load("Ribcage").layered["mesher"], "ribcage")
        self.assertEqual(load("quads").layered["mesher"], "quads")
        with self.assertRaises(ValueError):
            load("spiderweb")


class TestLayeredGround(unittest.TestCase):
    """The modellers' ground: a coarse terrain and the layers lying on it.

    What the person opening the model gets: a terrain no further from the
    survey than asked, every road, walkway and lawn an object of its own
    whose outline is an edge of that terrain, named the way the hand-made
    file names them, and every placed thing standing on the layer under it.
    """

    TOLERANCE = 0.3

    @classmethod
    def setUpClass(cls):
        from src.layered import build_layered_ground

        cls.terrain, cls.areas = _layered_fixture()
        cls.ground = build_layered_ground(
            cls.terrain, cls.areas, prefix="T", tolerance_m=cls.TOLERANCE,
        )
        cls.mesh = cls.ground.mesh

    def _at(self, x, y):
        """The face under RD point (x, y): its layer and material name."""
        from src.layered import MATERIAL_NAMES

        tri, _ = self.mesh.locator().locate(np.array([x]), np.array([y]))
        _, owner = self.mesh.triangles()
        face = int(owner[tri[0]])
        material = int(self.ground.face_material[face])
        return int(self.mesh.face_kind[face]), (MATERIAL_NAMES[material] if material >= 0 else None)

    def test_a_walkway_level_with_its_road_loses_its_kerb(self):
        """Ganzenmarkt: brick from wall to wall, the footpath level with the
        carriageway. The survey says which footpaths are kerbed."""
        from src.layered import GroundArea, ROAD, WALKWAY, flush_walkways

        road = GroundArea([_rect_ring(0.0, 0.0, 40.0, 6.0)], ROAD, "Bakstenen")
        kerbed = GroundArea([_rect_ring(0.0, 6.0, 40.0, 9.0)], WALKWAY, "Bakstenen")
        level = GroundArea([_rect_ring(0.0, -3.0, 40.0, 0.0)], WALKWAY, "Tegels")
        lonely = GroundArea([_rect_ring(100.0, 100.0, 110.0, 110.0)], WALKWAY, "Tegels")
        areas = [road, kerbed, level, lonely]

        def ground_at(x, y):
            y = np.asarray(y, dtype=float)
            # A 12 cm kerb on the north side, none on the south, a 2% camber.
            return 1.0 + 0.02 * np.abs(y - 3.0) + np.where(y > 6.0, 0.12, 0.0)

        stats = flush_walkways(areas, ground_at)
        self.assertEqual(kerbed.layer, WALKWAY)
        self.assertEqual(level.layer, ROAD)
        self.assertEqual(level.material, "Tegels")  # its own paving, kept
        self.assertEqual(lonely.layer, WALKWAY)  # nothing to measure against
        self.assertEqual((stats["measured"], stats["flush"]), (2, 1))

    def test_the_bgt_is_read_the_way_the_modellers_draw_it(self):
        from src.layered import GRASS, MOTORWAY, ROAD, WALKWAY, classify

        cases = [
            ("wegdeel", {"functie": "rijbaan autosnelweg", "fysiek_voorkomen": "gesloten verharding"},
             (MOTORWAY, "Asfalt")),
            ("wegdeel", {"functie": "rijbaan autoweg"}, (MOTORWAY, "Asfalt")),
            ("wegdeel", {"functie": "rijbaan lokale weg", "fysiek_voorkomen": "gesloten verharding"},
             (ROAD, "Asfalt")),
            ("wegdeel", {"functie": "rijbaan lokale weg", "plus_fysiek_voorkomen": "klinkers"},
             (ROAD, "Bakstenen")),
            ("wegdeel", {"functie": "fietspad"}, (ROAD, "Fietspad")),
            ("wegdeel", {"functie": "voetpad"}, (WALKWAY, "Beton_Geel")),
            ("wegdeel", {"functie": "voetgangersgebied"}, (WALKWAY, "Beton_Geel")),
            ("wegdeel", {"functie": "ruiterpad", "fysiek_voorkomen": "onverhard"}, None),
            ("ondersteunendwegdeel", {"functie": "verkeerseiland", "fysiek_voorkomen": "open verharding"},
             (WALKWAY, "Beton_Geel")),
            ("ondersteunendwegdeel", {"functie": "verkeerseiland", "fysiek_voorkomen": "groenvoorziening"},
             (GRASS, "Gras")),
            ("ondersteunendwegdeel", {"functie": "berm", "fysiek_voorkomen": "groenvoorziening"},
             (GRASS, "Gras")),
            ("ondersteunendwegdeel", {"functie": "berm", "fysiek_voorkomen": "half verhard"},
             (ROAD, "Grind")),
            # What the BGT says a street is paved with is what it is drawn in.
            ("wegdeel", {"functie": "voetpad", "fysiek_voorkomen": "open verharding",
                         "plus_fysiek_voorkomen": "gebakken klinkers"}, (WALKWAY, "Bakstenen")),
            ("wegdeel", {"functie": "rijbaan lokale weg", "fysiek_voorkomen": "open verharding",
                         "plus_fysiek_voorkomen": "sierbestrating"}, (ROAD, "Sierbestrating")),
            ("wegdeel", {"functie": "voetpad", "plus_fysiek_voorkomen": "tegels"},
             (WALKWAY, "Tegels")),
            ("wegdeel", {"functie": "voetpad", "plus_fysiek_voorkomen": "betonstraatstenen"},
             (WALKWAY, "Betonstenen")),
            ("wegdeel", {"functie": "voetpad", "fysiek_voorkomen": "gesloten verharding"},
             (WALKWAY, "Verharding")),
            ("wegdeel", {"functie": "voetpad", "fysiek_voorkomen": "half verhard",
                         "plus_fysiek_voorkomen": "grind"}, (WALKWAY, "Grind")),
            # Hindeloopen's cycle path is brick, not red asphalt.
            ("wegdeel", {"functie": "fietspad", "plus_fysiek_voorkomen": "gebakken klinkers"},
             (ROAD, "Bakstenen")),
            ("wegdeel", {"functie": "fietspad", "plus_fysiek_voorkomen": "asfalt"},
             (ROAD, "Fietspad")),
            # A flight of steps is laid flat, without a kerb, under its steps.
            ("wegdeel", {"functie": "voetpad op trap", "fysiek_voorkomen": "gesloten verharding"},
             (ROAD, "Verharding")),
            ("wegdeel", {"functie": "voetpad op trap", "plus_fysiek_voorkomen": "gebakken klinkers"},
             (ROAD, "Bakstenen")),
            ("ondersteunendwegdeel", {"functie": "berm", "fysiek_voorkomen": "onverhard"}, None),
            ("begroeidterreindeel", {"fysiek_voorkomen": "grasland overig"}, (GRASS, "Gras")),
            ("onbegroeidterreindeel", {"fysiek_voorkomen": "gesloten verharding"},
             (ROAD, "Verharding")),
            ("onbegroeidterreindeel", {"fysiek_voorkomen": "zand"}, None),
            ("waterdeel", {"type": "watergang"}, None),
        ]
        for collection, properties, want in cases:
            with self.subTest(collection=collection, properties=properties):
                self.assertEqual(classify(collection, properties), want)

    def test_the_terrain_is_one_closed_sheet(self):
        from src.validate import CheckReport, check_terrain_mesh

        report = CheckReport()
        check_terrain_mesh(report, types_namespace(mesh=self.mesh), expect_outlines=False)
        failed = [str(c) for c in report.checks if not c.passed]
        self.assertEqual(failed, [])
        names = {c.name for c in report.checks}
        self.assertIn("terrain_follows_the_layer_outlines", names)
        self.assertEqual(self.ground.stats["outline_edges_missing"], 0)

    def test_no_face_is_flat(self):
        """A zero-area triangle dropped from the triangulation leaves its
        neighbours a T-junction apart: Hazeldonk had three such cracks."""
        xy = self.mesh.vertices[:, :2] - self.mesh.vertices[:, :2].min(axis=0)
        loops = self.mesh.face_loops
        following = np.arange(len(loops)) + 1
        starts = self.mesh.loop_starts
        following[starts + self.mesh.face_sizes - 1] = starts
        twice = np.add.reduceat(
            xy[loops, 0] * xy[loops[following], 1] - xy[loops[following], 0] * xy[loops, 1], starts
        )
        self.assertGreater(float(twice.min()), 1e-6)

    def test_every_surveyed_node_is_within_the_tolerance(self):
        """Measured on the faces as drawn, each quad split first corner to
        third as Blender draws it and the export cuts it."""
        stats = self.ground.stats
        self.assertLessEqual(stats["grid_error_max_m"], self.TOLERANCE + 1e-9)
        gx, gy = np.meshgrid(self.terrain.xs, self.terrain.ys)
        drawn = self.mesh.locator().interpolate(
            self.mesh.vertices[:, 2], gx.ravel(), gy.ravel()
        )
        error = np.abs(drawn - self.terrain.measured.ravel())
        self.assertLessEqual(float(np.nanmax(error)), self.TOLERANCE + 1e-6)
        # Coarse: far fewer vertices than the grid it was fitted to.
        self.assertLess(len(self.mesh.vertices), 0.5 * gx.size)
        self.assertGreater(stats["quad_share"], 0.2)

    def test_a_flat_triangle_is_mended_not_dropped(self):
        """Three outline points on a line, (0,0), (1,0) and (2,0): the
        triangulator gave Hazeldonk a flat triangle along them, under a
        triangle that spans the line whole. Dropped, the middle point is a
        corner below the line and not above it: a crack. Mended, the
        triangle above is split at the middle point."""
        from src.layered import _without_flat

        points = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0], [1.0, 0.0], [1.0, -1.0]])
        a, b, c, m, d = range(5)
        tris = np.array([[a, b, c], [a, m, b], [a, d, m], [m, d, b]])
        mended = _without_flat(points, tris)
        corners = points[mended]
        twice = ((corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
                 - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1]))
        self.assertTrue((twice > 0).all(), "a flat or flipped triangle is left")
        self.assertAlmostEqual(float(twice.sum()) / 2.0, 2.0)
        edges = np.sort(np.vstack([mended[:, [0, 1]], mended[:, [1, 2]], mended[:, [2, 0]]]), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        outside = {tuple(sorted(e)) for e in ((a, c), (c, b), (b, d), (d, a))}
        for edge, count in zip(map(tuple, unique), counts):
            self.assertEqual(count, 1 if edge in outside else 2, f"edge {edge}")

    def test_the_triangulation_has_no_flat_triangle_in_it(self):
        """Points on the 1 cm grid the outlines are snapped to, for which the
        triangulator returns a flat triangle along (-5.65, 3.57), (-3.67,
        5.88) and (-1.75, 8.12), inside the hull (found by search: about one
        set in two thousand). Dropped, it leaves three cracks."""
        import shapely

        from src.layered import _delaunay

        points = np.array([
            [-5.65, 3.57], [-3.67, 5.88], [-2.99, 6.68], [-1.75, 8.12], [-0.71, 20.15],
            [0.86, 11.17], [1.88, -4.39], [10.35, -4.0], [11.42, 24.51], [13.41, 4.61],
            [16.14, 11.69],
        ])
        tris = _delaunay(points)
        corners = points[tris]
        twice = ((corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
                 - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1]))
        self.assertGreater(float(twice.min()), 1e-9)
        hull = shapely.convex_hull(shapely.multipoints(points)).area
        self.assertAlmostEqual(float(twice.sum()) / 2.0, hull, places=9)
        edges = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertLessEqual(int(counts.max()), 2)
        # An edge with a face on one side only is on the hull: inside it, that
        # is a crack, the middle point a corner on one side and not the other.
        rim = shapely.convex_hull(shapely.multipoints(points)).exterior
        middles = shapely.points(points[unique[counts == 1]].mean(axis=1))
        self.assertLess(float(shapely.distance(rim, middles).max()), 1e-9)

    @staticmethod
    def _coverage(walkway):
        """A 20 m square: one walkway, road everywhere else."""
        import shapely

        from src.layered import ROAD, WALKWAY, _code

        frame = shapely.box(0.0, 0.0, 20.0, 20.0)
        road = shapely.set_precision(frame.difference(walkway), 0.01)
        return [(walkway, _code(WALKWAY, "Beton_Geel")), (road, _code(ROAD, "Asfalt"))]

    def test_a_needle_on_a_walkway_is_trimmed_off(self):
        """A 1.4 degree needle tip: measured on the curb generator, a tip that
        sharp throws its kerb tens of metres (825 m at Hazeldonk). The tip
        goes to the road beside it; nothing else moves."""
        import shapely

        from src.layered import WALKWAY, _hairpins, _without_hairpins

        walkway = shapely.Polygon([(0, 0), (10, 0), (10, 1.9), (18, 2.0), (10, 2.1),
                                   (10, 4), (0, 4)])
        pieces, removed = _without_hairpins(self._coverage(walkway))
        self.assertGreaterEqual(removed, 1)
        trimmed = next(p for p, k in pieces if k // 16 == WALKWAY)
        self.assertEqual(_hairpins(trimmed), set())
        self.assertAlmostEqual(trimmed.area, 40.0, places=6)
        self.assertAlmostEqual(sum(p.area for p, _ in pieces), 400.0, places=6)
        self.assertTrue(shapely.union_all([p for p, _ in pieces]).equals(
            shapely.box(0.0, 0.0, 20.0, 20.0)))

    def test_a_tapering_path_keeps_its_taper(self):
        """A path narrowing to a point over 15 m is a path: trimming it corner
        by corner once ate 900 m2 of Hazeldonk's footpaths."""
        import shapely

        from src.layered import WALKWAY, _without_hairpins

        walkway = shapely.Polygon([(0, 0), (4, 0), (19, 1.5), (4, 3), (0, 3)])
        pieces, _ = _without_hairpins(self._coverage(walkway))
        kept = next(p for p, k in pieces if k // 16 == WALKWAY)
        self.assertAlmostEqual(kept.area, walkway.area, places=6)

    def test_a_walkway_too_thin_for_kerbs_joins_its_neighbour(self):
        import shapely

        from src.layered import ROAD, _without_hairpins

        walkway = shapely.Polygon([(2, 5), (12, 5.2), (2, 5.4)])
        pieces, removed = _without_hairpins(self._coverage(walkway))
        self.assertEqual([k // 16 for _, k in pieces], [ROAD, ROAD])
        self.assertAlmostEqual(sum(p.area for p, _ in pieces), 400.0, places=6)

    def test_a_quad_is_the_two_triangles_that_were_fitted(self):
        from src.layered import _faces

        # Two triangles sharing the edge (0, 0)-(2, 2), the long way across
        # the quad: split the other way, the quad is a different surface.
        points = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
        tris = np.array([[0, 1, 2], [0, 2, 3]])
        faces, codes = _faces(points, tris, np.zeros(2, dtype=np.int64))
        self.assertEqual(len(faces), 1)
        quad = list(faces[0])
        self.assertEqual({quad[0], quad[2]}, {0, 2})
        self.assertEqual(sorted(quad), [0, 1, 2, 3])

    def test_each_area_is_its_layer(self):
        from src.layered import GRASS, MOTORWAY, ROAD, TERRAIN, WALKWAY

        probes = {
            (1080.0, 2020.0): (MOTORWAY, "Asfalt"),
            (1050.0, 2080.0): (ROAD, "Asfalt"),
            (1080.0, 2120.0): (ROAD, "Bakstenen"),
            (1050.0, 2073.5): (WALKWAY, "Beton_Geel"),
            (1125.0, 2125.0): (GRASS, "Gras"),
            (1010.0, 2150.0): (TERRAIN, None),
        }
        for (x, y), want in probes.items():
            with self.subTest(x=x, y=y):
                self.assertEqual(self._at(x, y), want)

    def test_a_green_island_in_the_street_is_raised_and_kerbed(self):
        """Paving all round, small: a walkway, so the curb generator kerbs it,
        still green on top. The lawn beside the side street stays grass."""
        from src.layered import GRASS, WALKWAY

        self.assertEqual(self._at(1125.0, 2080.0), (WALKWAY, "Gras"))
        self.assertEqual(self._at(1110.0, 2110.0), (GRASS, "Gras"))

    def test_a_bridge_deck_is_left_to_the_structures(self):
        from src.layered import TERRAIN

        self.assertEqual(self.ground.stats["parts_on_bridges_or_tunnels"], 1)
        self.assertEqual(self._at(1035.0, 2040.0), (TERRAIN, None))

    def test_the_objects_are_named_as_the_modellers_do(self):
        from src.layered import TERRAIN

        # One object per layer: the modellers divide the model themselves.
        names = self.ground.object_names
        self.assertEqual(sorted(names), ["T_Gras", "T_Snelweg", "T_Voetpaden", "T_Wegen"])
        self.assertEqual(self.ground.terrain_name, "T_Terrein")
        layer = np.asarray(self.mesh.face_kind)
        owner = self.ground.face_object
        np.testing.assert_array_equal(owner < 0, layer == TERRAIN)
        for index, object_layer in enumerate(self.ground.object_layer):
            np.testing.assert_array_equal(layer[owner == index], object_layer)

    def test_no_walkway_is_split_between_two_objects(self):
        """The curb generator kerbs every edge where an object ends, so a
        footpath cut in two would get a kerb across it."""
        from src.layered import WALKWAY

        mesh = self.mesh
        sizes = mesh.face_sizes.astype(np.int64)
        face_of = np.repeat(np.arange(len(sizes)), sizes)
        following = np.arange(len(mesh.face_loops)) + 1
        following[mesh.loop_starts + sizes - 1] = mesh.loop_starts
        edges = np.sort(np.column_stack([mesh.face_loops, mesh.face_loops[following]]), axis=1)
        walk = mesh.face_kind[face_of] == WALKWAY
        seen: dict = {}
        shared = 0
        for edge, face in zip(map(tuple, edges[walk]), face_of[walk]):
            if edge in seen:
                shared += 1
                self.assertEqual(self.ground.face_object[seen[edge]],
                                 self.ground.face_object[face])
            seen[edge] = face
        self.assertGreater(shared, 0)

    def test_things_stand_on_the_layer_under_them(self):
        from src.layered import GRASS, ROAD, TERRAIN, WALKWAY

        # The layers are the ground; only a walkway is raised, by its kerb.
        top = self.ground.top
        self.assertEqual(top[ROAD], 0.0)
        self.assertEqual(top[GRASS], 0.0)
        self.assertAlmostEqual(top[WALKWAY], 0.13)
        for (x, y), layer in {
            (1050.0, 2080.0): ROAD, (1050.0, 2073.5): WALKWAY,
            (1125.0, 2125.0): GRASS, (1010.0, 2150.0): TERRAIN,
        }.items():
            with self.subTest(layer=layer):
                ground = self.mesh.locator().interpolate(
                    self.mesh.vertices[:, 2], np.array([x]), np.array([y])
                )[0]
                self.assertAlmostEqual(
                    float(self.ground.surface_at(x, y)), ground + top.get(layer, 0.0), places=6
                )

    def test_the_file_for_blender_needs_no_pickle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.ground.save(Path(tmp))
            with np.load(path) as data:  # allow_pickle defaults to False
                for key in data.files:
                    self.assertNotEqual(data[key].dtype, object, key)
                self.assertEqual([str(n) for n in data["object_names"]], self.ground.object_names)
                self.assertEqual(str(data["terrain_name"]), "T_Terrein")
                self.assertEqual(len(data["face_object"]), len(self.mesh))

    def test_names(self):
        from src.layered import GRASS, MOTORWAY, ROAD, WALKWAY, object_name

        self.assertEqual(object_name("P", ROAD), "P_Wegen")
        self.assertEqual(object_name("P", GRASS), "P_Gras")
        self.assertEqual(object_name("P", WALKWAY), "P_Voetpaden")
        self.assertEqual(object_name("P", MOTORWAY), "P_Snelweg")


def _process_namespace(names, extra=None):
    """Functions and constants from blender/process.py, without Blender.

    Each is exec'd on its own into one namespace, with whatever stand-ins for
    bpy the caller passes in `extra`.
    """
    import ast
    import contextlib

    source = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
    namespace = {"np": np, "Path": Path, "log": lambda *a: None, "contextlib": contextlib}
    namespace.update(extra or {})
    for node in ast.parse(source).body:
        wanted = (
            isinstance(node, ast.FunctionDef) and node.name in names
        ) or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(n, ast.Name) and n.id in names
                for target in node.targets for n in ast.walk(target)
            )
        )
        if wanted:
            exec(compile(ast.Module([node], []), "process.py", "exec"), namespace)  # noqa: S102
    return namespace


class _FakeModifiers(list):
    def new(self, name, kind):
        modifier = _FakeModifier(name=name, type=kind, show_viewport=True, show_render=True)
        self.append(modifier)
        return modifier


class _FakeModifier(dict):
    """A modifier: attributes as Blender's, item access as Blender 4's inputs."""

    def __init__(self, **kwargs):
        super().__init__()
        self.__dict__.update(kwargs)


class _FakeMesh:
    def __init__(self, vertices, loops, sizes):
        self.co = np.asarray(vertices, dtype=np.float64)
        self.loops = np.asarray(loops)
        self.polygons = list(range(len(sizes)))
        self.vertices = list(range(len(self.co)))
        self.made = {}
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        following = np.arange(len(self.loops)) + 1
        following[starts + np.asarray(sizes) - 1] = starts
        pairs = np.sort(np.column_stack([self.loops, self.loops[following]]), axis=1)
        self.edge_pairs = np.unique(pairs, axis=0)
        mesh = self

        class Attributes:
            @staticmethod
            def new(name, kind, domain):
                values = {}
                mesh.made[name] = values

                class data:  # noqa: N801 - mirrors bpy
                    @staticmethod
                    def foreach_set(key, array):
                        values[key] = np.array(array)

                return types_namespace(data=data)

        class Edges(list):
            @staticmethod
            def foreach_get(key, out):
                out[:] = mesh.edge_pairs.ravel()

            @staticmethod
            def foreach_set(key, array):
                mesh.made["edge_" + key] = np.array(array)

        self.attributes = Attributes
        self.edges = Edges(range(len(self.edge_pairs)))


class _FakeMeshObject(dict):
    def __init__(self, name, vertices, loops, starts, sizes, uvs, slots, materials):
        super().__init__()
        self.name = name
        self.type = "MESH"
        self.data = _FakeMesh(vertices, loops, sizes)
        self.modifiers = _FakeModifiers()
        self.groups = {}
        self.uvs, self.slots, self.materials = len(uvs), np.asarray(slots), list(materials)
        owner = self

        class Groups:
            @staticmethod
            def new(name):
                members = []
                owner.groups[name] = members
                return types_namespace(add=lambda ids, w, mode: members.extend(ids))

        self.vertex_groups = Groups


class TestLayeredInBlender(unittest.TestCase):
    """The Blender stage's half of the layered style, without Blender.

    The functions are exec'd from blender/process.py against stand-ins that
    record what Blender would be asked to make: which objects, their
    vertices, and the modifiers stacked on each.
    """

    @classmethod
    def setUpClass(cls):
        from src.layered import build_layered_ground

        terrain, areas = _layered_fixture()
        cls.ground = build_layered_ground(terrain, areas, prefix="T")
        cls.folder = Path(tempfile.mkdtemp())
        cls.ground.save(cls.folder)

    @staticmethod
    def _group(name, sockets):
        items = [types_namespace(item_type="SOCKET", in_out="INPUT", name=n, identifier=i)
                 for n, i in sockets]
        items.append(types_namespace(item_type="SOCKET", in_out="OUTPUT", name="Geometry",
                                     identifier="Socket_0"))
        return types_namespace(name=name, interface=types_namespace(items_tree=items))

    @classmethod
    def _curb_group(cls):
        return cls._group("CurbGenerator", [
            ("Width", "Socket_2"), ("Height", "Socket_3"),
            ("Height Offset Curb", "Socket_4"), ("Walkway Material", "Socket_5"),
            ("Curb Material", "Socket_6"),
        ])

    def _build(self, curb_group):
        made = []

        def build_mesh_object(name, vertices, loops, starts, sizes, uvs, slots, materials, **kw):
            obj = _FakeMeshObject(name, vertices, loops, starts, sizes, uvs, slots, materials)
            made.append(obj)
            return obj

        class _Layer:
            def __init__(self, *args):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def kerb_group(curb):
            # The wrapper passes every input of the generator through.
            return types_namespace(name=f"TerreinLab_Kerbs_{curb.name}", interface=curb.interface,
                                   inner=curb)

        namespace = _process_namespace(
            {"build_layered", "_layer_objects", "_mark_layer_outlines", "_faces_subset",
             "_GROUND", "split_pinches", "_paving_uv", "srgb_to_linear",
             "_weighted_normals", "_triangulate_on_export", "set_modifier_input",
             "planar_uv", "LAYER_ROAD", "LAYER_MOTORWAY", "LAYER_WALKWAY", "LAYER_GRASS",
             "LAYER_ROLES"},
            {"build_mesh_object": build_mesh_object, "_Layer": _Layer,
             "make_plain_material": lambda name, rgb, rough: f"material {name}",
             "load_curb_generator": lambda: curb_group,
             "_kerb_group": kerb_group},
        )
        # Unpacked from the tuple assignment above.
        self.assertIn("LAYER_WALKWAY", namespace)
        scene = {
            "origin_rd": [1080.0, 2080.0], "ground_z_offset_nap": 0.0,
            "aerial": {"bbox_local": [-80.0, -80.0, 80.0, 80.0]},
            "layered": {
                "file": "layered_ground.npz", "prefix": "T", "kerbs": True,
                "curb": {"Width": 0.3, "Height": 0.15, "Height Offset Curb": 0.02},
                "walkway_material": "", "curb_material": "Beton",
            },
        }
        summary = namespace["build_layered"](scene, self.folder, "aerial")
        return summary, {obj.name: obj for obj in made}

    def test_the_ground_once_in_pieces(self):
        """"Not needed to have it twice": the terrain object holds only the
        ground no layer covers, every face of the ground is in one object and
        no more, and the pieces meet along shared vertices."""
        from src.layered import TERRAIN

        summary, made = self._build(self._curb_group())
        self.assertEqual(summary["terrain"], "T_Terrein")
        self.assertEqual(summary["objects"], self.ground.object_names)
        self.assertEqual(set(made), {"T_Terrein", *self.ground.object_names})
        terrain = made["T_Terrein"]
        self.assertEqual(terrain["maptile_role"], "terrain")
        self.assertTrue(terrain["maptile_ground"])
        bare = int((self.ground.mesh.face_kind == TERRAIN).sum())
        self.assertEqual(len(terrain.data.polygons), bare)
        self.assertEqual(sum(len(o.data.polygons) for o in made.values()),
                         len(self.ground.mesh))
        self.assertNotIn("ground_layer", terrain.data.made)
        self.assertTrue(terrain.data.made["edge_use_seam"].any())
        self.assertIn("outline_walkway", terrain.groups)
        # No loose vertices: the terrain carries only what its faces use.
        self.assertEqual(len(np.unique(terrain.data.loops)), len(terrain.data.co))
        for obj in made.values():
            with self.subTest(obj=obj.name):
                self.assertEqual(obj.uvs, len(obj.data.loops), "one UV per loop")
                self.assertLess(int(obj.data.loops.max()), len(obj.data.co))

    def test_each_layer_is_the_ground_where_it_is(self):
        """A road or lawn is the ground's own faces at the ground's heights,
        with nothing holding it onto anything. A kerbed walkway carries the
        curb generator, wrapped to lay it flat first and put it back after:
        made for level outlines, it threw spikes up to 0.65 m on ones that
        follow the survey."""
        from src.layered import WALKWAY

        _, made = self._build(self._curb_group())
        mesh = self.ground.mesh
        ground_z = {tuple(np.round(p[:2], 6)): p[2] for p in mesh.vertices}
        origin = np.array([1080.0, 2080.0])
        terrain_xy = {tuple(np.round(p[:2] + origin, 6)) for p in made["T_Terrein"].data.co}
        shared = 0
        for index, name in enumerate(self.ground.object_names):
            obj = made[name]
            layer = self.ground.object_layer[index]
            with self.subTest(obj=name):
                xy = obj.data.co[:, :2] + origin
                below = np.array([ground_z[tuple(np.round(p, 6))] for p in xy])
                np.testing.assert_allclose(obj.data.co[:, 2], below, atol=1e-9)
                shared += sum(tuple(np.round(p, 6)) in terrain_xy for p in xy)
                self.assertTrue(obj["maptile_ground"])
                kinds = [m.type for m in obj.modifiers]
                self.assertNotIn("SHRINKWRAP", kinds)
                # The triangulation last, so it cuts what the others made.
                self.assertEqual(kinds[-1], "TRIANGULATE")
                self.assertEqual(obj.modifiers[-1].quad_method, "FIXED")
                self.assertFalse(obj.modifiers[-1].show_viewport)
                self.assertTrue(obj.modifiers[-1].show_render)
                if layer == WALKWAY:
                    self.assertEqual(obj["maptile_role"], "walkway")
                    self.assertEqual(kinds, ["NODES", "WEIGHTED_NORMAL", "TRIANGULATE"])
                    self.assertEqual(obj.modifiers[0].node_group.name,
                                     "TerreinLab_Kerbs_CurbGenerator")
                    continue
                self.assertEqual(kinds, ["TRIANGULATE"])
        # The layers meet the terrain edge to edge.
        self.assertGreater(shared, 0)

    def test_the_curb_generator_gets_its_settings(self):
        summary, made = self._build(self._curb_group())
        walkways = [n for n, layer in zip(self.ground.object_names, self.ground.object_layer)
                    if made[n]["maptile_role"] == "walkway"]
        self.assertTrue(walkways)
        self.assertEqual(summary["kerbed_objects"], len(walkways))
        self.assertTrue(summary["curb_generator"])
        for name in walkways:
            curb = made[name].modifiers[0]
            self.assertEqual(curb["Socket_2"], 0.3)
            self.assertEqual(curb["Socket_3"], 0.15)
            self.assertEqual(curb["Socket_4"], 0.02)
            self.assertEqual(curb["Socket_6"], "material Beton")
            self.assertNotIn("Socket_5", curb, "no walkway material was asked for")

    def test_without_the_curb_generator_the_walkways_lie_flat(self):
        summary, made = self._build(None)
        self.assertEqual(summary["kerbed_objects"], 0)
        self.assertFalse(summary["curb_generator"])
        for obj in made.values():
            self.assertNotIn("NODES", [m.type for m in obj.modifiers])
            if obj.get("maptile_role") == "walkway":
                self.assertEqual([m.type for m in obj.modifiers], ["TRIANGULATE"])

    def test_footpaths_touching_at_a_corner_get_a_vertex_each(self):
        """Two footpaths meeting at one corner share a vertex with four outline
        edges, and the curb generator, following each outline, paired the
        wrong two: over Utrecht kerbs flew 800 m off. Split, each outline is
        a simple loop; nothing moves."""
        split = _process_namespace({"split_pinches"})["split_pinches"]
        points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                           [2, 1, 0], [2, 2, 0], [1, 2, 0]], dtype=float)
        loops = np.array([0, 1, 2, 3, 2, 4, 5, 6])
        starts, sizes = np.array([0, 4]), np.array([4, 4])
        new_points, new_loops = split(points, loops, starts, sizes)
        self.assertEqual(len(new_points), 8)
        self.assertEqual(new_loops[:4].tolist(), [0, 1, 2, 3])
        self.assertNotEqual(new_loops[4], 2)
        np.testing.assert_array_equal(new_points[new_loops[4]], points[2])
        # Every outline vertex now has exactly two outline edges.
        following = np.array([1, 2, 3, 0, 5, 6, 7, 4])
        pairs = np.sort(np.column_stack([new_loops, new_loops[following]]), axis=1)
        _, inverse, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
        per_vertex = np.bincount(pairs[counts[inverse.ravel()] == 1].ravel())
        self.assertEqual(set(per_vertex[per_vertex > 0].tolist()), {2})
        # Two faces sharing an edge through the corner stay one fan.
        joined = np.array([0, 1, 2, 3, 1, 4, 2])
        same_points, same_loops = split(
            np.vstack([points[:3], points[3:4], [[2, 0, 0]]]), joined,
            np.array([0, 4]), np.array([4, 3]))
        self.assertEqual(same_loops.tolist(), joined.tolist())

    def test_inputs_are_set_the_way_each_blender_keeps_them(self):
        namespace = _process_namespace({"set_modifier_input"})
        group = self._curb_group()
        old = _FakeModifier(node_group=group)
        self.assertTrue(namespace["set_modifier_input"](old, "Height", 0.2))
        self.assertEqual(old["Socket_3"], 0.2)
        self.assertFalse(namespace["set_modifier_input"](old, "Geometry", 1))
        self.assertFalse(namespace["set_modifier_input"](old, "Colour", 1))
        inputs = types_namespace(Socket_3=types_namespace(value=None))
        new = _FakeModifier(node_group=group, properties=types_namespace(inputs=inputs))
        self.assertTrue(namespace["set_modifier_input"](new, "Height", 0.2))
        self.assertEqual(inputs.Socket_3.value, 0.2)
        self.assertNotIn("Socket_3", new)

    def test_the_export_switches_on_what_only_the_render_shows(self):
        """Blender's FBX exporter applies the modifiers the viewport shows,
        whatever its render option says: measured on 4.2 and 5.2, a
        render-only triangulation never reached the file."""
        for path in (REPO_ROOT / "blender" / "process.py",
                     REPO_ROOT / "blender" / "maptile_tools.py"):
            with self.subTest(file=path.name):
                import ast

                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source)
                function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                                and n.name in ("export_fbx", "export_unity_fbx"))
                blocks = [n for n in ast.walk(function) if isinstance(n, ast.With)]
                self.assertTrue(any(
                    "render_modifiers" in ast.unparse(item.context_expr)
                    and any("export_scene.fbx" in ast.unparse(c) for c in ast.walk(block))
                    for block in blocks for item in block.items
                ), f"{function.name} exports outside render_modifiers()")

        objects = []
        for flags in ((False, True), (True, False), (True, True), (False, False)):
            modifiers = _FakeModifiers()
            modifier = modifiers.new("m", "TRIANGULATE")
            modifier.show_viewport, modifier.show_render = flags
            objects.append(types_namespace(modifiers=modifiers))
        objects.append(types_namespace())  # an empty: no modifiers at all
        bpy = types_namespace(data=types_namespace(objects=objects))
        namespace = _process_namespace({"render_modifiers"}, {"bpy": bpy})
        before = [(o.modifiers[0].show_viewport, o.modifiers[0].show_render)
                  for o in objects[:4]]
        with namespace["render_modifiers"]() as switched:
            self.assertEqual(switched, 2)
            for obj in objects[:4]:
                self.assertEqual(obj.modifiers[0].show_viewport, obj.modifiers[0].show_render)
        after = [(o.modifiers[0].show_viewport, o.modifiers[0].show_render) for o in objects[:4]]
        self.assertEqual(after, before)

    def test_the_tools_find_the_layered_objects(self):
        import ast

        source = (REPO_ROOT / "blender" / "maptile_tools.py").read_text(encoding="utf-8")
        terrain = types_namespace(type="MESH", name="T_Terrein", get=lambda k, d=None: (
            "terrain" if k == "maptile_role" else d), modifiers=[])

        def layer(name, role, wrapped):
            wrap = types_namespace(type="SHRINKWRAP", target=terrain, show_viewport=True)
            return types_namespace(type="MESH", name=name, modifiers=[wrap] if wrapped else [],
                                   get=lambda k, d=None: role if k == "maptile_role" else d)

        road = layer("T_Centrum_Oost_Wegen", "road", True)
        applied = layer("T_Wegen_Afstand_NO", "road", False)
        grass = layer("T_Gras_Afstand_NO", "grass", False)
        walkway = layer("T_Centrum_Oost_Voetpaden", "walkway", False)
        walkway.modifiers.append(types_namespace(
            type="NODES", show_viewport=True, node_group=types_namespace(name="Maptile_Drape")))
        other = types_namespace(type="MESH", name="Terrain", modifiers=[],
                                get=lambda k, d=None: d)
        bpy = types_namespace(data=types_namespace(
            objects=[other, road, applied, grass, walkway, terrain],
            collections=types_namespace(get=lambda name: None),
        ))
        namespace = {"bpy": bpy, "np": np}
        for node in ast.parse(source).body:
            if (isinstance(node, ast.FunctionDef) and node.name in
                    ("_terrain_object", "_follows", "_road_objects")) or (
                    isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in
                    ("ROAD_COLLECTION", "TERRAIN_NAME", "GROUND_ROLES")):
                exec(compile(ast.Module([node], []), "maptile_tools.py", "exec"), namespace)
        self.assertIs(namespace["_terrain_object"](), terrain)
        # The wrapped road and the draped walkway follow the terrain; the
        # road whose wrap was applied does not, and is what the terrain must
        # stay under.
        self.assertEqual(namespace["_road_objects"](terrain), [applied])
        self.assertIn("grass", namespace["GROUND_ROLES"])
        # Now the roads are pieces of the ground itself: none is fitted under.
        piece = types_namespace(type="MESH", name="T_Wegen", modifiers=[], get=lambda k, d=None: (
            {"maptile_role": "road", "maptile_ground": True}.get(k, d)))
        bpy.data.objects.append(piece)
        self.assertEqual(namespace["_road_objects"](terrain), [applied])


class TestIntermediatesNeedNoPickle(unittest.TestCase):
    """Blender reads these files with its own NumPy, not this one.

    Blender 4.2 bundles NumPy 1.26. An object array is pickled, and a pickle
    written by NumPy 2 refers to `numpy._core`, which 1.26 cannot import: the
    Blender stage died on the first barrier with everything else built.
    """

    def test_barrier_names_load_without_pickle(self):
        from src.barriers import BarrierSet, save_barriers

        barriers = BarrierSet(
            vertices=np.zeros((3, 3)), uv=np.zeros((3, 2)),
            triangles=np.array([[0, 1, 2]], dtype=np.int32),
            material=np.zeros(1, np.int32), kind=np.zeros(1, np.int32),
            material_names=["brick", "paint"], kind_names=["muur", "hek"],
            see_through=["hek"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = save_barriers(barriers, Path(tmp) / "barriers.npz")
            with np.load(path) as data:  # allow_pickle defaults to False
                self.assertEqual([str(n) for n in data["kind_names"]], ["muur", "hek"])
                self.assertEqual([str(n) for n in data["see_through"]], ["hek"])
                for key in data.files:
                    self.assertNotEqual(data[key].dtype, object, key)

    def test_blender_never_unpickles(self):
        self.assertNotIn(
            "allow_pickle=True",
            (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8"),
        )


class TestTerrainGrid(unittest.TestCase):
    """The terrain is a regular grid of quads, because it is edited.

    What is checked here is what an editor and an engine rely on: the spacing
    asked for is the spacing delivered, the surveyed ground is not smoothed
    away, the surface reported to everything placed on it is the surface the
    model draws, and the ground stays out from under the roads.
    """

    def test_the_spacing_asked_for_is_the_spacing_delivered(self):
        from src.elevation import grid_size_for
        from src.geo import BBox

        self.assertEqual(grid_size_for(BBox(0, 0, 1000, 1000), 2.0), 501)
        self.assertEqual(grid_size_for(BBox(0, 0, 1000, 1000), 4.0), 251)
        # Never coarser than asked: 999 m at 2 m is 500 squares, not 499.
        self.assertEqual(grid_size_for(BBox(0, 0, 999, 999), 2.0), 501)
        # An oblong area is sized on its long side.
        self.assertEqual(grid_size_for(BBox(0, 0, 1000, 800), 2.0), 501)
        with self.assertRaises(ValueError):
            grid_size_for(BBox(0, 0, 1000, 1000), 0.0)

    def test_the_surface_is_the_triangles_the_model_draws(self):
        """Each square split south-west to north-east, which is the split
        Blender's fixed quad method and the FBX export make. A bilinear patch
        is no renderer's surface, and the other diagonal is the other one."""
        from src.elevation import _bilinear_on_grid, _triangulated_on_grid

        xs = np.array([0.0, 2.0])
        ys = np.array([0.0, 2.0])
        # A saddle: only the north-east corner is raised.
        grid = np.array([[0.0, 0.0], [0.0, 1.0]])
        # South-east of the diagonal, a quarter of the way up.
        x, y = 1.0, 0.5
        self.assertAlmostEqual(float(_triangulated_on_grid(grid, xs, ys, x, y)), 0.25)
        self.assertAlmostEqual(float(_bilinear_on_grid(grid, xs, ys, x, y)), 0.125)
        # North-west of it, by symmetry.
        self.assertAlmostEqual(float(_triangulated_on_grid(grid, xs, ys, 0.5, 1.0)), 0.25)

        # And against an explicit triangulation of a bumpy grid, point by point.
        n = 9
        axis = np.linspace(0.0, 16.0, n)
        gx, gy = np.meshgrid(axis, axis)
        bumpy = np.sin(gx / 3.0) * np.cos(gy / 4.0) * 2.0
        vertices = np.column_stack([gx.ravel(), gy.ravel(), bumpy.ravel()])
        triangles = []
        for row in range(n - 1):
            for col in range(n - 1):
                bl = row * n + col
                br, tl = bl + 1, bl + n
                tr = tl + 1
                triangles += [[bl, br, tr], [bl, tr, tl]]
        rng = np.random.default_rng(3)
        q = rng.uniform(0.1, 15.9, (300, 2))
        want = _height_by_brute_force(vertices, np.asarray(triangles), q)
        got = _triangulated_on_grid(bumpy, axis, axis, q[:, 0], q[:, 1])
        self.assertLess(float(np.abs(got - want).max()), 1e-9)

    def test_the_last_row_and_column_are_reachable(self):
        from src.elevation import _triangulated_on_grid

        axis = np.array([0.0, 1.0, 2.0])
        grid = np.arange(9.0).reshape(3, 3)
        self.assertAlmostEqual(float(_triangulated_on_grid(grid, axis, axis, 2.0, 2.0)), 8.0)
        self.assertAlmostEqual(float(_triangulated_on_grid(grid, axis, axis, 2.0, 0.0)), 2.0)

    def test_measured_ground_is_not_smoothed(self):
        """Smoothing the survey doubled a 2 m grid's error. Only the ground the
        filler invents under a building is smoothed."""
        from src.geo import BBox

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        # A quay wall: one metre down at x = 50. Smoothing would round it off.
        quay = lambda x, y: np.where(x < 50.0, 3.0, 2.0)
        hole = lambda x, y: (x > 70.0) & (x < 80.0) & (y > 70.0) & (y < 80.0)
        terrain, _ = _build_fake_terrain(bbox, quay, holes=hole, smooth=3)
        col_dry = int(np.searchsorted(terrain.xs, 46.0))
        col_wet = int(np.searchsorted(terrain.xs, 54.0))
        row = int(np.searchsorted(terrain.ys, 20.0))
        self.assertAlmostEqual(float(terrain.heights[row, col_dry]), 3.0, places=5)
        self.assertAlmostEqual(float(terrain.heights[row, col_wet]), 2.0, places=5)
        # The hole was filled and is finite.
        self.assertTrue(np.isfinite(terrain.heights).all())

    def test_a_built_terrain_reports_its_own_accuracy(self):
        from src.geo import BBox

        bbox = BBox(0.0, 0.0, 120.0, 120.0)
        gentle = lambda x, y: 4.0 + 0.01 * x + 0.3 * np.sin(y / 15.0)
        terrain, saved = _build_fake_terrain(bbox, gentle)
        self.assertAlmostEqual(terrain.grid_m, 2.0)
        self.assertEqual(terrain.n, 61)
        self.assertLess(terrain.survey_error["p95_m"], 0.01)
        # Saved for Blender, with the surveyed copy alongside.
        self.assertEqual(saved["heights"].shape, (61, 61))
        self.assertIn("measured", saved)

        # A ground the grid cannot follow says so.
        rough = lambda x, y: 4.0 + 0.6 * np.sin(x * 2.1) * np.cos(y * 1.7)
        coarse, _ = _build_fake_terrain(bbox, rough, grid_m=4.0)
        self.assertGreater(coarse.survey_error["over_25cm"], 0.05)
        from src.validate import CheckReport, check_terrain

        report = CheckReport()
        check_terrain(report, coarse, bbox)
        verdict = {c.name: c for c in report.checks}["terrain_follows_the_survey"]
        self.assertFalse(verdict.passed)

    @staticmethod
    def _flat_terrain(level=5.0):
        from src.elevation import TerrainResult
        from src.geo import BBox

        bbox = BBox(0.0, 0.0, 40.0, 40.0)
        axis = np.linspace(0.0, 40.0, 21)
        flat = np.full((21, 21), level, dtype=np.float32)
        return TerrainResult(
            heights=flat.copy(), xs=axis, ys=axis, bbox=bbox, center_z_nap=level,
            nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="test", resolution_m=0.5, measured=flat.copy(),
        )

    def test_the_ground_never_shows_through_a_road(self):
        """Every point under a road ends up with the terrain as drawn below it,
        including where the road dips between two grid vertices: testing the
        road height at the vertex alone lets that dip sink into the ground."""
        from src.elevation import lower_under

        terrain = self._flat_terrain()
        # A road strip from x = 11 to 19, sagging to 4.7 m in the middle of a
        # grid square (x = 15) and back up to 5.03 m at its edges.
        rng = np.random.default_rng(5)
        px = rng.uniform(11.0, 19.0, 4000)
        py = rng.uniform(0.0, 40.0, 4000)
        road = lambda x: 4.7 + 0.33 * np.abs(x - 15.0) / 4.0  # noqa: E731
        info = lower_under(terrain, np.column_stack([px, py, road(px)]), clearance_m=0.05)

        q = np.column_stack([rng.uniform(11.2, 18.8, 500), rng.uniform(1.0, 39.0, 500)])
        ground = terrain.surface(q[:, 0], q[:, 1])
        self.assertTrue((ground <= road(q[:, 0]) - 0.05 + 0.01).all(),
                        f"ground above the road by {float((ground - road(q[:, 0])).max()):.3f} m")
        # Only what is near a road moved; the far field is untouched.
        self.assertAlmostEqual(float(terrain.heights[10, 2]), 5.0)
        self.assertAlmostEqual(float(terrain.heights[10, 18]), 5.0)
        self.assertGreater(info["vertices"], 0)
        # The survey is kept, and is what `sample` reports.
        self.assertAlmostEqual(float(np.ravel(terrain.sample(15.0, 20.0))[0]), 5.0)

    def test_a_bank_beside_a_road_gives_up_less_than_the_road_side(self):
        """The vertex under the road takes the correction; the one on the bank
        beside it, which everyone sees, moves much less. Holding every vertex
        below the lowest road in the squares around it pulled embankment tops
        down by metres beside the Europaweg."""
        from src.elevation import lower_under

        terrain = self._flat_terrain(level=6.0)
        # A sunken road from x = 10 to 13 at 5 m, the bank rising to 6 m beside
        # it; the vertex at x = 14 is the bank top, a metre from the road.
        rng = np.random.default_rng(8)
        px = rng.uniform(10.0, 13.0, 6000)
        py = rng.uniform(2.0, 38.0, 6000)
        lower_under(terrain, np.column_stack([px, py, np.full(len(px), 5.0)]), clearance_m=0.05)
        bank_top = 6.0 - float(terrain.heights[10, 7])  # x = 14
        road_side = 6.0 - float(terrain.heights[10, 6])  # x = 12, under the road
        # Holding both below the road would have dropped the bank top by the
        # full 1.05 m, the same as the vertex under the road.
        self.assertGreater(road_side, 1.05)
        self.assertLess(bank_top, 0.7)
        self.assertLess(bank_top, 0.5 * road_side)

    def test_surface_reads_the_road_where_there_is_one(self):
        from src.elevation import HeightRaster, TerrainResult
        from src.geo import BBox

        bbox = BBox(0.0, 0.0, 10.0, 10.0)
        axis = np.linspace(0.0, 10.0, 6)
        terrain = TerrainResult(
            heights=np.full((6, 6), 1.0, dtype=np.float32), xs=axis, ys=axis,
            bbox=bbox, center_z_nap=1.0, nodata_fraction_raw=0.0,
            filled_fraction=0.0, geotiff_path=None, coverage_id="t",
            resolution_m=0.5,
        )
        top = np.full((20, 20), np.nan)
        top[:, :10] = 1.2  # the western half is road, rows run north-down
        terrain.road_top = HeightRaster(top, bbox)
        got = terrain.surface(np.array([2.0, 8.0]), np.array([5.0, 5.0]))
        self.assertAlmostEqual(float(got[0]), 1.2)
        self.assertAlmostEqual(float(got[1]), 1.0)

    def test_everything_placed_on_the_ground_uses_the_drawn_surface(self):
        """A tree, a post, a fence rail, a sleeper, a parked car: placed at a
        height, with no lift to absorb a difference, so it has to be the
        height the model draws -- the road top where there is one."""
        # Barriers pick the drawn surface once per feature, and the deck over
        # it where a barrier stands on a bridge (also on the drawn surface).
        for module, count in (
            ("barriers", 2), ("furniture", 1), ("rails", 1), ("trees", 2),
        ):
            text = (REPO_ROOT / "src" / f"{module}.py").read_text(encoding="utf-8")
            self.assertGreaterEqual(
                text.count("terrain.surface"), count,
                f"src/{module}.py places objects on the survey, not on the model",
            )

    def test_the_built_terrain_is_checked_against_the_grid(self):
        from src.validate import CheckReport, check_built_terrain

        class Grid:
            n = 5

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for faces, quads, verts, ok in (
                (16, 16, 25, True), (20, 16, 25, False), (16, 16, 24, False),
            ):
                (work / "blender_summary.json").write_text(json.dumps(
                    {"terrain": {"faces": faces, "quads": quads, "vertices": verts}}
                ))
                report = CheckReport()
                check_built_terrain(report, work, Grid())
                verdict = {c.name: c for c in report.checks}["terrain_built_as_planned"]
                self.assertEqual(verdict.passed, ok, (faces, quads, verts))
                self.assertNotIn(
                    "terrain_exported_as_triangles", {c.name for c in report.checks}
                )

    def test_the_exported_terrain_is_checked_for_whole_quads(self):
        """A quad the FBX leaves whole is cut by Unity, not along the
        diagonal everything was placed on."""
        from src.validate import CheckReport, check_built_terrain

        class Grid:
            n = 5

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for left, ok in ((0, True), (16, False)):
                (work / "blender_summary.json").write_text(json.dumps({"terrain": {
                    "faces": 16, "quads": 16, "vertices": 25,
                    "exported_faces": 32 - left, "exported_non_triangles": left,
                }}))
                report = CheckReport()
                check_built_terrain(report, work, Grid())
                verdict = {c.name: c for c in report.checks}["terrain_exported_as_triangles"]
                self.assertEqual(verdict.passed, ok, left)

    def test_a_coarse_terrain_is_held_to_its_own_tolerance(self):
        from src.validate import CheckReport, check_terrain

        terrain = self._flat_terrain()
        for p95, ok in ((0.31, True), (0.62, False)):
            terrain.survey_error = {"p50_m": 0.1, "p95_m": p95, "p99_m": 0.7,
                                    "over_25cm": 0.09, "tolerance_m": 0.5,
                                    "over_tolerance": 0.004}
            report = CheckReport()
            check_terrain(report, terrain, terrain.bbox)
            verdict = {c.name: c for c in report.checks}["terrain_follows_the_survey"]
            self.assertEqual(verdict.passed, ok, p95)
            self.assertIn("0.50 m the terrain is built to", verdict.detail)

    def test_the_layered_ground_is_checked_as_blender_built_it(self):
        from src.layered import GRASS, MOTORWAY, ROAD, WALKWAY
        from src.validate import CheckReport, check_layered

        # The layers are the ground: built 0 above it, a walkway up to its kerb.
        ground = types_namespace(
            object_names=["P_Snelweg", "P_Wegen", "P_Voetpaden", "P_Gras"],
            lift={ROAD: 0.0, MOTORWAY: 0.0, WALKWAY: 0.0, GRASS: 0.0},
        )
        good = {
            "objects": list(ground.object_names), "kerbed_objects": 1,
            "curb_generator": True, "walkway_faces": 100, "walkway_faces_evaluated": 700,
            "height_above_terrain": {
                "road": {"min_m": -0.0004, "max_m": 0.0003},
                "walkway": {"min_m": 0.0, "max_m": 0.18},
                "grass": {"min_m": -0.0001, "max_m": 0.0002},
            },
        }

        def run(layered, kerbs=True):
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                summary = {"terrain": {}}
                if layered is not None:
                    summary["layered"] = layered
                (work / "blender_summary.json").write_text(json.dumps(summary))
                report = CheckReport()
                check_layered(report, work, ground, kerbs=kerbs, kerb_top_m=0.18)
                return {c.name: c for c in report.checks}

        verdicts = run(good)
        self.assertEqual([str(v) for v in verdicts.values() if not v.passed], [])
        self.assertEqual(set(verdicts), {"ground_layers_built", "layers_lie_on_the_terrain",
                                         "walkways_have_kerbs"})
        floating = json.loads(json.dumps(good))
        floating["height_above_terrain"]["road"]["max_m"] = 0.05
        self.assertFalse(run(floating)["layers_lie_on_the_terrain"].passed)
        sunk = json.loads(json.dumps(good))
        sunk["height_above_terrain"]["grass"]["min_m"] = -0.02
        self.assertFalse(run(sunk)["layers_lie_on_the_terrain"].passed)
        # What the first Hazeldonk run measured: kerb spikes on outlines that
        # follow the survey.
        spiked = json.loads(json.dumps(good))
        spiked["height_above_terrain"]["walkway"] = {"min_m": -0.383, "max_m": 0.653}
        self.assertFalse(run(spiked)["layers_lie_on_the_terrain"].passed)
        # And the kerb mitre that ran 825 m off a needle tip: right height,
        # wrong place.
        runaway = json.loads(json.dumps(good))
        runaway["height_above_terrain"]["walkway"]["beyond_outline_m"] = 825.0
        verdict = run(runaway)["layers_lie_on_the_terrain"]
        self.assertFalse(verdict.passed)
        self.assertIn("825.00 m past its outline", verdict.detail)
        # A kerb mitred round a sharp corner: two of 120,000 vertices a few
        # centimetres out. Not a layer gone wrong.
        mitre = json.loads(json.dumps(good))
        mitre["height_above_terrain"]["walkway"] = {
            "min_m": -0.03, "max_m": 0.21, "vertices": 120000,
            "lowest_m": [-0.03] + [0.0] * 49, "highest_m": [0.21] + [0.18] * 49,
        }
        verdict = run(mitre)["layers_lie_on_the_terrain"]
        self.assertTrue(verdict.passed, verdict.detail)
        self.assertIn("2 of 120000 vertices outside", verdict.detail)
        # But a walkway sunk by more than the slack anywhere still fails ...
        deep = json.loads(json.dumps(mitre))
        deep["height_above_terrain"]["walkway"]["min_m"] = -0.2
        deep["height_above_terrain"]["walkway"]["lowest_m"][0] = -0.2
        self.assertFalse(run(deep)["layers_lie_on_the_terrain"].passed)
        # ... and so does a share of strays, each only a little out.
        many = json.loads(json.dumps(mitre))
        many["height_above_terrain"]["walkway"]["lowest_m"] = [-0.02] * 50
        many["height_above_terrain"]["walkway"]["vertices"] = 20000
        self.assertFalse(run(many)["layers_lie_on_the_terrain"].passed)
        # A small layer may have its few, as a big one may.
        few = json.loads(json.dumps(good))
        few["height_above_terrain"]["grass"] = {
            "min_m": -0.01, "max_m": 0.012, "vertices": 2008,
            "lowest_m": [-0.01, -0.008] + [0.0] * 48, "highest_m": [0.012] + [0.0] * 49,
        }
        self.assertTrue(run(few)["layers_lie_on_the_terrain"].passed)
        # A kerb a kerb's width past its outline, where two footpaths touch
        # on the edge of the area, passes; more does not.
        edge = json.loads(json.dumps(good))
        edge["height_above_terrain"]["walkway"]["beyond_outline_m"] = 0.3
        verdict = run(edge)["layers_lie_on_the_terrain"]
        self.assertTrue(verdict.passed, verdict.detail)
        self.assertIn("0.30 m past its outline", verdict.detail)
        edge["height_above_terrain"]["walkway"]["beyond_outline_m"] = 0.6
        self.assertFalse(run(edge)["layers_lie_on_the_terrain"].passed)
        flat = dict(good, walkway_faces_evaluated=100)
        self.assertFalse(run(flat)["walkways_have_kerbs"].passed)
        # The water object: wanted over a harbour, missing once by mistake.
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "blender_summary.json").write_text(json.dumps({"layered": good}))
            report = CheckReport()
            check_layered(report, work, ground, kerbs=True, kerb_top_m=0.18, water_expected=True)
            self.assertFalse({c.name: c for c in report.checks}["water_surface_built"].passed)
            (work / "blender_summary.json").write_text(
                json.dumps({"layered": dict(good, water_object="P_Water")}))
            report = CheckReport()
            check_layered(report, work, ground, kerbs=True, kerb_top_m=0.18, water_expected=True)
            self.assertTrue({c.name: c for c in report.checks}["water_surface_built"].passed)
        old_blender = dict(good, curb_generator=False, kerbed_objects=0)
        old_blender["height_above_terrain"] = dict(
            good["height_above_terrain"], walkway={"min_m": 0.0, "max_m": 0.001})
        verdicts = run(old_blender)
        self.assertEqual(verdicts["walkways_have_kerbs"].severity, "warning")
        self.assertFalse(verdicts["walkways_have_kerbs"].passed)
        self.assertTrue(verdicts["layers_lie_on_the_terrain"].passed)
        self.assertNotIn("walkways_have_kerbs", run(good, kerbs=False))
        missing = dict(good, objects=good["objects"][:2])
        self.assertFalse(run(missing)["ground_layers_built"].passed)
        self.assertFalse(run(None)["ground_layers_built"].passed)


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


class TestHarbour(unittest.TestCase):
    """Quay faces, jetties, pontoons and mooring posts from the BGT."""

    def _build(self):
        from types import SimpleNamespace
        from unittest import mock

        import shapely

        import src.harbour as harbour
        from src.geo import BBox
        from src.surfaces import WaterBody

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        # A basin in the south half, its north edge a quay wall at +3 m.
        basin = WaterBody(rings=[np.array([[0, 0], [100, 0], [100, 50], [0, 50], [0, 0]], float)],
                          level_nap=0.5, area_m2=5000.0, measured=True)
        quay = shapely.LineString([(10, 50), (90, 50)])
        jetty = {"type": "Polygon", "coordinates": [[[40, 30], [44, 30], [44, 49], [40, 49], [40, 30]]]}
        platform = {"type": "Polygon", "coordinates": [[[40, 60], [60, 60], [60, 70], [40, 70], [40, 60]]]}
        features = {
            "kunstwerkdeel_vlak": [
                {"geometry": jetty, "properties": {"type": "steiger"}},
                {"geometry": platform, "properties": {"type": "perron"}},
            ],
            "waterinrichtingselement_punt": [
                {"geometry": {"type": "Point", "coordinates": [70, 45]}, "properties": {"plus_type": "meerpaal"}},
                {"geometry": {"type": "Point", "coordinates": [70, 90]}, "properties": {"plus_type": "meerpaal"}},
            ],
            "waterinrichtingselement_lijn": [
                # A catwalk between dolphins, out in the basin.
                {"geometry": {"type": "LineString", "coordinates": [[60, 20], [90, 20]]},
                 "properties": {"plus_type": "remmingswerk"}},
                # A fender run along the quay face.
                {"geometry": {"type": "LineString", "coordinates": [[15, 49.6], [35, 49.6]]},
                 "properties": {"plus_type": "remmingswerk"}},
                # Something else the BGT keeps as a line in the water.
                {"geometry": {"type": "LineString", "coordinates": [[5, 10], [25, 10]]},
                 "properties": {"plus_type": "kribbe"}},
            ],
        }

        def fetch(collection, _bbox, **_kwargs):
            return features.get(collection, []), SimpleNamespace()

        def ground(x, y):
            y = np.asarray(y, dtype=float)
            return np.where(y > 50, 3.0, -0.5)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(harbour, "fetch_current", fetch):
            return harbour.build_harbour(
                bbox, Path(tmp), water=[basin], quays=[quay], surface_at=ground,
            )

    def test_the_quay_face_runs_from_the_quay_top_to_under_the_water(self):
        from src.harbour import COPING_M, QUAY, QUAY_REACH_M

        built = self._build()
        quay = built.tris[built.tri_kind == QUAY].reshape(-1, 3)
        self.assertAlmostEqual(quay[:, 2].max(), 3.0, places=6)
        self.assertAlmostEqual(quay[:, 2].min(), 0.5 - 1.5, places=6)
        # Out over the water, never back over the quay.
        self.assertGreaterEqual(quay[:, 1].min(), 50.0 - COPING_M - 1e-6)
        self.assertLessEqual(quay[:, 1].max(), 50.0 + 1e-6)
        # The wall's own 80 m, and the reach either end of it.
        self.assertAlmostEqual(built.counts["quay_m"], 80.0 + 2 * QUAY_REACH_M, delta=0.5)

    def test_a_jetty_stands_above_the_water_and_a_platform_on_land_is_no_jetty(self):
        from src.harbour import DECK_ABOVE_M, JETTY

        built = self._build()
        self.assertEqual(built.counts.get("jetty"), 1)
        self.assertNotIn("pontoon", built.counts)
        self.assertAlmostEqual(float(built.deck_top[0]), 0.5 + DECK_ABOVE_M[JETTY], places=6)

    def test_two_pieces_of_one_jetty_are_one_deck(self):
        """The BGT draws a jetty in pieces; each read its own height off the
        surface model and the two met in a step with a crack down it."""
        from types import SimpleNamespace
        from unittest import mock

        import src.harbour as harbour
        from src.geo import BBox
        from src.harbour import JETTY
        from src.surfaces import WaterBody

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        basin = WaterBody(rings=[np.array([[0, 0], [100, 0], [100, 50], [0, 50], [0, 0]], float)],
                          level_nap=0.5, area_m2=5000.0, measured=True)

        def piece(y0, y1):
            return {"geometry": {"type": "Polygon", "coordinates": [
                [[40, y0], [44, y0], [44, y1], [40, y1], [40, y0]]]},
                "properties": {"type": "steiger"}}

        features = {"kunstwerkdeel_vlak": [piece(10, 30), piece(30, 49), piece(5, 8)]}

        def fetch(collection, _bbox, **_kwargs):
            return features.get(collection, []), SimpleNamespace()

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(harbour, "fetch_current", fetch):
            built = harbour.build_harbour(
                bbox, Path(tmp), water=[basin], quays=[],
                surface_at=lambda x, y: np.full(np.shape(x), 3.0),
            )
        self.assertEqual(built.counts.get("jetty"), 2)
        self.assertEqual(built.counts.get("deck_pieces_joined"), 1)
        deck = built.tris[built.tri_kind == JETTY].reshape(-1, 3)
        # No wall across the joint at y = 30: one deck, end to end.
        across = deck[(np.abs(deck[:, 1] - 30.0) < 1e-6)]
        self.assertEqual(len(across), 0)

    def test_only_mooring_posts_in_the_water_are_built(self):
        from src.harbour import POST

        built = self._build()
        self.assertEqual(built.counts["mooring_post"], 1)
        posts = built.tris[built.tri_kind == POST].reshape(-1, 3)
        self.assertLess(posts[:, 2].min(), 0.5)
        self.assertGreater(posts[:, 2].max(), 2.5)

    def test_fender_works_out_in_the_water_are_a_catwalk_on_posts(self):
        """The BGT keeps the catwalks at a ferry berth only as fender-work
        lines, and the water polygon runs under them."""
        from src.harbour import CATWALK, CATWALK_ABOVE_M, CATWALK_WIDTH_M

        built = self._build()
        self.assertAlmostEqual(built.counts["catwalk_m"], 30.0, places=1)
        walk = built.tris[built.tri_kind == CATWALK].reshape(-1, 3)
        self.assertAlmostEqual(walk[:, 2].max(), 0.5 + CATWALK_ABOVE_M, places=6)
        # Posts down into the water under it.
        self.assertAlmostEqual(walk[:, 2].min(), 0.5 - 1.5, places=6)
        self.assertAlmostEqual(walk[:, 1].max() - walk[:, 1].min(), CATWALK_WIDTH_M, delta=0.5)

    def test_a_catwalk_has_a_railing_down_both_sides(self):
        from src.harbour import CATWALK, RAILING
        from src.railings import HEIGHT_M

        built = self._build()
        self.assertAlmostEqual(built.counts["railing_m"], 60.0, delta=0.5)
        rail = built.tris[built.tri_kind == RAILING].reshape(-1, 3)
        top = built.tris[built.tri_kind == CATWALK].reshape(-1, 3)[:, 2].max()
        self.assertAlmostEqual(rail[:, 2].max(), top + HEIGHT_M + 0.025, places=6)
        self.assertAlmostEqual(rail[:, 2].min(), top, places=6)
        # Both sides of the 2 m catwalk along y = 20, nothing in its middle.
        self.assertTrue((np.abs(rail[:, 1] - 20.0) > 0.8).all())

    def test_fender_works_along_the_quay_are_a_fender_up_to_the_quay_top(self):
        from src.harbour import FENDER

        built = self._build()
        self.assertAlmostEqual(built.counts["fender_m"], 20.0, places=1)
        fender = built.tris[built.tri_kind == FENDER].reshape(-1, 3)
        self.assertAlmostEqual(fender[:, 2].max(), 3.0, places=6)
        self.assertAlmostEqual(fender[:, 2].min(), 0.5 - 1.5, places=6)
        self.assertNotIn("kribbe", " ".join(built.counts))

    def test_the_shore_under_a_jetty_is_quay(self):
        """Where a pier leaves the shore there is a wall under it, not a bank;
        the BGT draws the deck but no quay wall beneath it."""
        from types import SimpleNamespace
        from unittest import mock

        import src.surfaces as surfaces
        from src.geo import BBox
        from src.surfaces import WaterBody

        basin = WaterBody(rings=[np.array([[0, 0], [100, 0], [100, 50], [0, 50], [0, 0]], float)],
                          level_nap=0.5, area_m2=5000.0, measured=True)
        # A pier from the land out over the basin, and a jetty wholly in it.
        pier = {"type": "Polygon", "coordinates": [[[40, 30], [46, 30], [46, 60], [40, 60], [40, 30]]]}
        afloat = {"type": "Polygon", "coordinates": [[[70, 10], [74, 10], [74, 30], [70, 30], [70, 10]]]}

        def fetch(collection, _bbox, **_kwargs):
            rows = [{"geometry": pier, "properties": {"type": "steiger"}},
                    {"geometry": afloat, "properties": {"type": "steiger"}}]
            return (rows if collection == "kunstwerkdeel_vlak" else []), SimpleNamespace()

        # An outline that repairs into a polygon plus a stray line: no
        # boundary on the collection, which crashed Hazeldonk.
        bowtie = WaterBody(rings=[np.array([[80, 80], [90, 80], [90, 90], [80, 90], [80, 80],
                                            [80, 95], [80, 80]], float)],
                           level_nap=0.5, area_m2=100.0, measured=True)
        with mock.patch.object(surfaces, "fetch_current", fetch):
            shores = surfaces._jetty_shores(BBox(0.0, 0.0, 100.0, 100.0), {}, [basin, bowtie])
        self.assertEqual(len(shores), 1)
        # The pier's 6 m, and the reach either side of it.
        self.assertAlmostEqual(shores[0].length, 6.0 + 2 * surfaces.JETTY_SHORE_M, places=6)

    def test_the_checks_read_it(self):
        from src.validate import CheckReport, check_harbour

        report = CheckReport()
        check_harbour(report, self._build())
        verdicts = {c.name: c for c in report.checks}
        self.assertEqual({"harbour_built", "quay_faces_reach_under_water", "decks_above_water"},
                         set(verdicts))
        self.assertTrue(all(v.passed for v in verdicts.values()))


class TestHarbourFittings(unittest.TestCase):
    """What a pier stands on and what a harbour quay carries."""

    def _build(self, **switches):
        from types import SimpleNamespace
        from unittest import mock

        import shapely

        import src.harbour as harbour
        from src.geo import BBox
        from src.surfaces import WaterBody

        bbox = BBox(0.0, 0.0, 200.0, 200.0)
        # A basin 100 m across under a quay at +3 m, and a canal 10 m wide.
        basin = WaterBody(rings=[np.array([[0, 0], [200, 0], [200, 100], [0, 100], [0, 0]], float)],
                          level_nap=0.5, area_m2=20000.0, measured=True)
        canal = WaterBody(rings=[np.array([[0, 150], [200, 150], [200, 160], [0, 160], [0, 150]], float)],
                          level_nap=0.5, area_m2=2000.0, measured=True)
        quays = [shapely.LineString([(20, 100), (180, 100)]), shapely.LineString([(20, 150), (180, 150)])]
        jetty = {"type": "Polygon", "coordinates": [[[40, 60], [44, 60], [44, 99], [40, 99], [40, 60]]]}
        pontoon = {"type": "Polygon", "coordinates": [[[100, 40], [112, 40], [112, 43], [100, 43], [100, 40]]]}
        features = {"kunstwerkdeel_vlak": [
            {"geometry": jetty, "properties": {"type": "steiger"}},
            {"geometry": pontoon, "properties": {"type": "niet-bgt", "plus_type": "ponton"}},
        ]}

        def fetch(collection, _bbox, **_kwargs):
            return features.get(collection, []), SimpleNamespace()

        def ground(x, y):
            y = np.asarray(y, dtype=float)
            return np.where((y > 100) & (y < 150) | (y > 160), 3.0, -0.5) + 0.0 * np.asarray(x)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(harbour, "fetch_current", fetch):
            built = harbour.build_harbour(
                bbox, Path(tmp), water=[basin, canal], quays=quays, surface_at=ground, **switches,
            )
            saved = dict(np.load(Path(tmp) / "harbour.npz"))
        return built, saved

    def test_a_jetty_stands_on_piles_down_into_the_water(self):
        from src.harbour import BELOW_WATER_M, DECK_ABOVE_M, JETTY, PILE, PILE_EVERY_M

        built, _ = self._build()
        piles = built.tris[built.tri_kind == PILE].reshape(-1, 3)
        on_jetty = piles[(piles[:, 0] > 39) & (piles[:, 0] < 45)]
        # Two to a row, a row at least every four metres of its 39.
        self.assertGreaterEqual(len(np.unique(on_jetty[:, 1].round(0))), 39 / PILE_EVERY_M)
        self.assertAlmostEqual(on_jetty[:, 2].min(), 0.5 - BELOW_WATER_M, places=6)
        # Up to the underside of the deck and no further.
        self.assertLess(on_jetty[:, 2].max(), 0.5 + DECK_ABOVE_M[JETTY])
        self.assertGreater(on_jetty[:, 2].max(), 0.5)

    def test_a_wide_jetty_has_a_kerb_round_its_deck(self):
        from src.harbour import DECK_ABOVE_M, JETTY

        built, _ = self._build()
        deck = built.tris[built.tri_kind == JETTY].reshape(-1, 3)
        top = 0.5 + DECK_ABOVE_M[JETTY]
        kerb = deck[deck[:, 2] > top + 1e-6]
        self.assertGreater(len(kerb), 0)
        self.assertLess(kerb[:, 2].max(), top + 0.2)
        # Round the edge, not across the middle of the 4 m deck.
        self.assertTrue((np.abs(kerb[:, 0] - 42.0) > 1.8).all())

    def test_a_pontoon_lies_between_guide_piles(self):
        from src.harbour import PILE, POST_ABOVE_M

        built, _ = self._build()
        piles = built.tris[built.tri_kind == PILE].reshape(-1, 3)
        guides = piles[piles[:, 0] > 90]
        self.assertGreater(len(guides), 0)
        self.assertAlmostEqual(guides[:, 2].max(), 0.5 + POST_ABOVE_M, places=6)
        # Beside the deck, not through it.
        self.assertTrue((guides[:, 1] > 43.0).all())

    def test_a_harbour_quay_has_bollards_and_a_canal_quay_has_none(self):
        from src.harbour import BOLLARD, BOLLARD_EVERY_M
        from src.harbour_kit import BOLLARD_HEIGHT_M

        built, _ = self._build()
        bollards = built.tris[built.tri_kind == BOLLARD].reshape(-1, 3)
        self.assertAlmostEqual(built.counts["bollard"], 160.0 / BOLLARD_EVERY_M, delta=1.5)
        # On the quay, behind its edge, and none along the canal at y = 150.
        self.assertTrue((bollards[:, 1] > 100.0).all())
        self.assertTrue((bollards[:, 1] < 102.0).all())
        self.assertAlmostEqual(bollards[:, 2].min(), 3.0, places=6)
        self.assertAlmostEqual(bollards[:, 2].max(), 3.0 + BOLLARD_HEIGHT_M, places=6)

    def test_ladders_hang_down_the_quay_face_into_the_water(self):
        from src.harbour import COPING_M, LADDER

        built, _ = self._build()
        self.assertGreaterEqual(built.counts["ladder"], 2)
        ladders = built.tris[built.tri_kind == LADDER].reshape(-1, 3)
        self.assertLess(ladders[:, 2].min(), 0.5)
        self.assertGreater(ladders[:, 2].max(), 3.0)
        # Out in front of the coping.
        self.assertTrue((ladders[:, 1] < 100.0 - COPING_M + 0.1).all())

    def test_the_fittings_can_be_left_out(self):
        built, saved = self._build(fittings=False)
        for name in ("pile", "bollard", "ladder"):
            self.assertNotIn(name, built.counts)
        self.assertTrue((saved["tri_paint"] == -1).all())


class TestTerminal(unittest.TestCase):
    """Crane rails from the BGT; cranes and containers as the survey saw them."""

    @staticmethod
    def _field(paint, size=300.0, cell=0.5):
        """A height field over [0, size]^2, `paint(x, y, h)` filling it in."""
        from rasterio.transform import from_origin

        from src.terminal import HeightField

        n = int(size / cell)
        h = np.zeros((n, n))
        transform = from_origin(0.0, size, cell, cell)
        cols, rows = np.meshgrid(np.arange(n), np.arange(n))
        x = (cols + 0.5) * cell
        y = size - (rows + 0.5) * cell
        paint(x, y, h)
        return HeightField(h, transform)

    @staticmethod
    def _track(gauge=20.0, y=100.0, length=200.0):
        from src.terminal import Track

        return Track(start=np.array([50.0, y]), along=np.array([1.0, 0.0]), length=length, gauge=gauge)

    def test_the_rails_of_a_stacking_yard_pair_across_the_lanes_not_the_gaps(self):
        """Rail, lane, rail, gap, rail, lane, rail: the nearest two rails are
        either side of a gap, and a yard cut off by the area's edge has an
        odd rail left over."""
        import shapely

        from src.terminal import pair_tracks

        offsets = [0.0, 20.0, 25.0, 45.0, 50.0]
        rails = [shapely.LineString([(10.0, y), (310.0, y)]) for y in offsets]
        rails.append(shapely.LineString([(10.0, 400.0), (310.0, 400.0)]))  # alone
        rails.append(shapely.LineString([(500.0, 0.0), (500.0, 300.0)]))  # across
        tracks = pair_tracks(rails)
        self.assertEqual(len(tracks), 2)
        for track in tracks:
            self.assertAlmostEqual(track.gauge, 20.0, places=6)
            self.assertAlmostEqual(track.length, 300.0, places=6)
        self.assertEqual(sorted(round(float(t.start[1])) for t in tracks), [10, 35])

    def test_a_bar_across_the_rails_is_a_portal_crane(self):
        from src.terminal import find_cranes

        def paint(x, y, h):
            h[(np.abs(x - 120.0) < 4.0) & (np.abs(y - 100.0) < 12.0)] = 26.0
            # Containers between the rails, five high, are not a crane.
            h[(x > 150.0) & (x < 220.0) & (np.abs(y - 100.0) < 8.0)] = 12.95

        cranes = find_cranes([self._track()], self._field(paint))
        self.assertEqual([c.kind for c in cranes], ["gantry"])
        self.assertAlmostEqual(float(cranes[0].centre[0]), 120.0, delta=1.0)
        self.assertAlmostEqual(float(cranes[0].centre[1]), 100.0, delta=1e-6)
        self.assertAlmostEqual(cranes[0].height_m, 26.0, places=6)

    def test_a_tower_with_an_arm_out_past_the_rails_is_a_slewing_crane(self):
        from src.terminal import find_cranes

        def paint(x, y, h):
            h[(np.abs(x - 120.0) < 3.0) & (np.abs(y - 100.0) < 3.0)] = 22.0
            # The jib, out over the water to the south, rising to its head.
            arm = (np.abs(x - 120.0) < 1.0) & (y < 100.0) & (y > 70.0)
            h[arm] = 22.0 + (100.0 - y[arm]) * 0.4

        cranes = find_cranes([self._track(gauge=8.0)], self._field(paint))
        self.assertEqual([c.kind for c in cranes], ["jib"])
        crane = cranes[0]
        self.assertAlmostEqual(float(crane.centre[0]), 120.0, delta=3.0)
        self.assertAlmostEqual(float(crane.tip[0]), 120.0, delta=1.0)
        self.assertAlmostEqual(float(crane.tip[1]), 71.0, delta=2.0)
        self.assertAlmostEqual(crane.tip_m, 33.5, delta=1.5)

    def test_a_shed_over_the_rails_is_no_crane(self):
        from src.terminal import find_cranes

        def paint(x, y, h):
            h[(x > 60.0) & (x < 200.0) & (np.abs(y - 100.0) < 12.0)] = 14.0

        self.assertEqual(find_cranes([self._track()], self._field(paint)), [])

    def _quay(self, boom_down):
        import shapely

        from src.terminal import find_cranes

        def paint(x, y, h):
            frame = (np.abs(x - 150.0) < 13.0) & (np.abs(y - 100.0) < 17.5)
            h[frame] = 50.0
            h[frame & (y > 105.0)] = 56.0  # the machinery house
            h[(np.abs(x - 150.0) < 2.0) & (y < 86.0) & (y > 78.0)] = 80.0  # the A-frame
            if boom_down:
                h[(np.abs(x - 150.0) < 2.0) & (y <= 78.0) & (y > 25.0)] = 50.0
            else:
                up = (np.abs(x - 150.0) < 2.0) & (y <= 82.0) & (y > 70.0)
                h[up] = 50.0 + (82.0 - y[up]) * 5.0
            # A ship at the quay: lower than the boom, and no part of the crane.
            h[(x > 60.0) & (x < 240.0) & (y < 70.0) & (y > 30.0) & (h < 1.0)] = 30.0

        water = shapely.box(0.0, 0.0, 300.0, 76.0)
        cranes = find_cranes([self._track(gauge=35.0)], self._field(paint), wet=water)
        self.assertEqual([c.kind for c in cranes], ["quay"])
        return cranes[0]

    def test_a_quay_crane_with_its_boom_down_reaches_out_over_the_ship(self):
        crane = self._quay(boom_down=True)
        self.assertFalse(crane.boom_up)
        # Towards the water, to the south.
        np.testing.assert_allclose(crane.water, [0.0, -1.0], atol=1e-9)
        self.assertAlmostEqual(crane.boom_m, 50.0, delta=1.0)
        self.assertAlmostEqual(crane.outreach_m, 82.5 - 25.0, delta=4.0)
        self.assertAlmostEqual(crane.height_m, 80.0, delta=1.0)

    def test_a_quay_crane_with_its_boom_up_keeps_its_girder_height(self):
        crane = self._quay(boom_down=False)
        self.assertTrue(crane.boom_up)
        self.assertAlmostEqual(crane.boom_m, 50.0, delta=1.5)
        # Its top is the boom's head, far above the girder.
        self.assertGreater(crane.height_m, 100.0)

    def _yard(self, paint):
        from src.terminal import find_containers

        field = self._field(paint, size=120.0)
        return find_containers(field, yard=np.ones(field.height.shape, dtype=bool))

    def test_flat_tops_at_container_heights_are_stacks(self):
        from src.harbour_kit import CONTAINER_HEIGHT_M

        def paint(x, y, h):
            # Four wide and two forty-footers long, three high ...
            h[(x >= 20.0) & (x < 44.4) & (y >= 20.0) & (y < 29.8)] = 3 * CONTAINER_HEIGHT_M
            # ... and beside them one twenty-footer, high cube, on its own.
            h[(x >= 60.0) & (x < 62.5) & (y >= 60.0) & (y < 66.0)] = 2.9
            # A lorry: as long as a container and not as high as two.
            h[(x >= 80.0) & (x < 82.5) & (y >= 20.0) & (y < 33.0)] = 4.0
            # A tree.
            bumpy = (x - 100.0) ** 2 + (y - 100.0) ** 2 < 36.0
            h[bumpy] = 5.0 + np.sin(x[bumpy] * 9.0) * np.cos(y[bumpy] * 7.0)

        stacks = self._yard(paint)
        self.assertEqual(sum(s.tiers for s in stacks), 4 * 2 * 3 + 1)
        tall = [s for s in stacks if s.tiers == 3]
        self.assertEqual(len(tall), 8)
        for stack in tall:
            self.assertAlmostEqual(stack.length, 12.19, delta=0.1)
            self.assertAlmostEqual(abs(float(stack.along[0])), 1.0, places=6)
        lone = [s for s in stacks if s.tiers == 1]
        self.assertEqual(len(lone), 1)
        self.assertAlmostEqual(lone[0].length, 6.06, delta=0.01)
        np.testing.assert_allclose(lone[0].centre, [61.25, 63.0], atol=0.6)

    def test_a_bus_and_two_site_huts_are_not_a_container_yard(self):
        def paint(x, y, h):
            h[(x >= 20.0) & (x < 22.5) & (y >= 20.0) & (y < 32.0)] = 3.0
            h[(x >= 60.0) & (x < 62.5) & (y >= 60.0) & (y < 66.0)] = 2.6

        self.assertEqual(self._yard(paint), [])

    def _terminal(self, yard_kind="gesloten verharding", rails=True, basin_width=50.0, **switches):
        """A quay with a crane track, a yard crane on it and a block of stacks.

        `yard_kind` is the yard's BGT ``fysiek_voorkomen``; without `rails`
        the BGT has no crane rails; `basin_width` is how wide the water is.
        """
        from types import SimpleNamespace
        from unittest import mock

        import rasterio
        import shapely
        from rasterio.transform import from_origin

        import src.harbour as harbour
        from src.geo import BBox
        from src.surfaces import WaterBody

        bbox = BBox(0.0, 0.0, 200.0, 200.0)
        shore = 50.0 - basin_width
        basin = WaterBody(rings=[np.array([[0, shore], [200, shore], [200, 50], [0, 50], [0, shore]], float)],
                          level_nap=0.5, area_m2=200.0 * basin_width, measured=True)

        def line(y):
            return {"geometry": {"type": "LineString", "coordinates": [[10, y], [190, y]]},
                    "properties": {"functie": "niet-bgt", "plus_functie": "(haven)kraan",
                                   "relatieve_hoogteligging": 0}}

        square = [[0, 50], [200, 50], [200, 200], [0, 200], [0, 50]]
        train = {"geometry": {"type": "LineString", "coordinates": [[10, 190], [190, 190]]},
                 "properties": {"functie": "trein"}}
        features = {
            "spoor": ([line(60), line(80)] if rails else []) + [train],
            "onbegroeidterreindeel": [{"geometry": {"type": "Polygon", "coordinates": [square]},
                                       "properties": {"fysiek_voorkomen": yard_kind}}],
            "pand": [{"geometry": {"type": "Polygon", "coordinates": [
                [[150, 150], [190, 150], [190, 180], [150, 180], [150, 150]]]}, "properties": {}}],
        }

        def fetch(collection, _bbox, **_kwargs):
            return features.get(collection, []), SimpleNamespace()

        def ground(x, y):
            return np.where(np.asarray(y, dtype=float) > 50, 3.0, -0.5) + 0.0 * np.asarray(x)

        n = 400
        cols, rows = np.meshgrid(np.arange(n), np.arange(n))
        x, y = (cols + 0.5) * 0.5, 200.0 - (rows + 0.5) * 0.5
        dsm = np.where(y > 50, 3.0, np.nan)
        dsm[(np.abs(x - 100.0) < 4.0) & (np.abs(y - 70.0) < 12.0)] = 3.0 + 25.0  # the crane
        dsm[(x >= 20.0) & (x < 44.4) & (y >= 100.0) & (y < 109.8)] = 3.0 + 2 * 2.59  # the stacks
        dsm[(x >= 150.0) & (x < 190.0) & (y >= 150.0) & (y < 180.0)] = 3.0 + 5.2  # a shed, flat roofed

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(harbour, "fetch_current", fetch):
            path = Path(tmp) / "dsm.tif"
            with rasterio.open(path, "w", driver="GTiff", height=n, width=n, count=1,
                               dtype="float32", transform=from_origin(0.0, 200.0, 0.5, 0.5)) as out:
                out.write(dsm.astype(np.float32), 1)
            built = harbour.build_harbour(
                bbox, Path(tmp), water=[basin], quays=[shapely.LineString([(0, 50), (200, 50)])],
                surface_at=ground, dsm_path=path, **switches,
            )
            saved = dict(np.load(Path(tmp) / "harbour.npz"))
        return built, saved

    def test_the_pipeline_keeps_the_trees_off_the_cranes(self):
        source = (Path(__file__).resolve().parents[1] / "pipeline.py").read_text()
        start = source.index("trees = build_trees(")
        call = source[start:start + 1400]
        self.assertIn("keep_off=[", call)
        self.assertIn("*harbour.no_trees", call)

    def test_crane_rails_lie_in_the_paving_and_train_rails_are_left_alone(self):
        from src.harbour import CRANE_RAIL

        built, _ = self._terminal()
        self.assertAlmostEqual(built.counts["crane_rail_m"], 360.0, delta=0.5)
        rails = built.tris[built.tri_kind == CRANE_RAIL].reshape(-1, 3)
        self.assertEqual(sorted(set(rails[:, 1].round(0))), [60.0, 80.0])
        self.assertLess(rails[:, 2].max() - 3.0, 0.1)
        self.assertGreater(rails[:, 2].max(), 3.0)

    def test_the_crane_the_survey_saw_stands_on_its_rails_as_high_as_it_was_seen(self):
        from src.harbour import CRANE

        built, _ = self._terminal()
        self.assertEqual(built.counts.get("gantry_crane"), 1)
        crane = built.tris[built.tri_kind == CRANE].reshape(-1, 3)
        self.assertAlmostEqual(crane[:, 2].max(), 3.0 + 25.0, delta=0.1)
        self.assertAlmostEqual(crane[:, 2].min(), 3.0, delta=0.2)
        # Its feet on the two rails, y = 60 and y = 80.
        feet = crane[crane[:, 2] < 3.5]
        self.assertTrue((np.minimum(np.abs(feet[:, 1] - 60.0), np.abs(feet[:, 1] - 80.0)) < 0.5).all())
        np.testing.assert_allclose(built.crane_height, [25.0], atol=0.1)

    def test_a_crane_keeps_the_tree_detector_off_its_footprint(self):
        """The canopy model reads a crane as a clump of tall trees."""
        import shapely

        built, _ = self._terminal()
        self.assertEqual(len(built.crane_footprints), 1)
        outline = built.crane_footprints[0]
        self.assertTrue(outline.contains(shapely.Point(100.0, 70.0)))
        self.assertTrue(outline.contains(shapely.Point(100.0, 59.0)))
        self.assertFalse(outline.contains(shapely.Point(135.0, 70.0)))
        # And each of the eight stacks its own, the crane's among them all.
        self.assertEqual(len(built.stack_footprints), 8)
        self.assertEqual(len(built.no_trees), 9)
        stacks = shapely.union_all(built.stack_footprints)
        self.assertTrue(stacks.contains(shapely.Point(30.0, 105.0)))
        self.assertFalse(stacks.contains(shapely.Point(60.0, 105.0)))

    def test_containers_are_built_where_they_stood_and_a_shed_is_not_one(self):
        from src.harbour import CONTAINER
        from src.harbour_kit import CONTAINER_HEIGHT_M

        built, _ = self._terminal()
        self.assertEqual(built.counts.get("container"), 4 * 2 * 2)
        self.assertEqual(built.counts.get("container_stack"), 8)
        boxes = built.tris[built.tri_kind == CONTAINER].reshape(-1, 3)
        self.assertGreaterEqual(boxes[:, 0].min(), 19.5)
        self.assertLessEqual(boxes[:, 0].max(), 45.0)
        self.assertGreaterEqual(boxes[:, 1].min(), 99.5)
        self.assertLessEqual(boxes[:, 1].max(), 110.5)
        self.assertAlmostEqual(boxes[:, 2].min(), 3.0, places=6)
        self.assertAlmostEqual(boxes[:, 2].max(), 3.0 + 2 * CONTAINER_HEIGHT_M, delta=0.05)

    def test_a_yard_that_is_someones_erf_has_no_containers(self):
        """Stair towers and sheds in a block's courtyard are flat tops at
        container heights too: 43 containers round the Maliebaan."""
        built, _ = self._terminal(yard_kind="erf")
        self.assertNotIn("container", built.counts)
        self.assertEqual(built.counts.get("gantry_crane"), 1)

    def test_a_harbour_quay_is_enough_without_crane_rails(self):
        built, _ = self._terminal(rails=False)
        self.assertEqual(built.counts.get("container"), 4 * 2 * 2)

    def test_a_canal_with_no_crane_rails_is_no_terminal(self):
        built, _ = self._terminal(rails=False, basin_width=30.0)
        self.assertNotIn("container", built.counts)

    def test_crane_rails_make_a_terminal_by_a_canal(self):
        built, _ = self._terminal(basin_width=30.0)
        self.assertEqual(built.counts.get("container"), 4 * 2 * 2)

    def test_every_crane_and_container_carries_a_paint(self):
        from src.harbour import CONTAINER, CRANE

        built, saved = self._terminal()
        painted = np.isin(built.tri_kind, (CRANE, CONTAINER))
        self.assertTrue((built.tri_paint[painted] >= 0).all())
        self.assertTrue((built.tri_paint[~painted] == -1).all())
        names = [str(n) for n in saved["paint_names"]]
        self.assertEqual(saved["paint_rgb"].shape, (len(names), 3))
        used = {names[i] for i in np.unique(built.tri_paint[built.tri_kind == CONTAINER])}
        self.assertTrue(all(name.startswith("Container_") for name in used))
        # More than one colour in sixteen containers.
        self.assertGreater(len(used), 1)

    def test_the_same_run_paints_the_same_colours(self):
        first, _ = self._terminal()
        second, _ = self._terminal()
        np.testing.assert_array_equal(first.tri_paint, second.tri_paint)

    def test_cranes_and_containers_can_be_left_out(self):
        built, _ = self._terminal(cranes=False, containers=False)
        for name in ("crane_rail_m", "gantry_crane", "container"):
            self.assertNotIn(name, built.counts)

    def test_the_checks_read_the_terminal(self):
        from src.validate import CheckReport, check_harbour

        built, _ = self._terminal()
        report = CheckReport()
        check_harbour(report, built)
        verdicts = {c.name: c for c in report.checks}
        self.assertIn("cranes_as_high_as_cranes", verdicts)
        self.assertIn("containers_stacked_no_higher_than_six", verdicts)
        self.assertTrue(all(v.passed for v in verdicts.values()))

def _grid_ground(xs, ys, kind, z=None):
    """A layered ground of quads on the grid `xs` by `ys`, as built.

    `kind(x, y)` gives the ``(layer, material)`` of the quad whose middle is
    there (material None for bare terrain); `z(x, y)` the ground's height.
    Faces run counter-clockwise from above, as `TerrainMesh` has them.
    """
    from src.layered import GRASS, MATERIAL_NAMES, MOTORWAY, ROAD, WALKWAY, LayeredGround
    from src.terrain_mesh import TerrainMesh

    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    gx, gy = np.meshgrid(xs, ys)
    z = z or (lambda x, y: 3.0 + 0.0 * x)
    vertices = np.column_stack([gx.ravel(), gy.ravel(), z(gx.ravel(), gy.ravel())])
    nx = len(xs)
    loops, layers, materials = [], [], []
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a = j * nx + i
            loops += [a, a + 1, a + 1 + nx, a + nx]
            layer, material = kind(0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1]))
            layers.append(layer)
            materials.append(MATERIAL_NAMES.index(material) if material else -1)
    count = len(layers)
    mesh = TerrainMesh(
        vertices=vertices, measured_z=vertices[:, 2].copy(),
        face_sizes=np.full(count, 4, dtype=np.int32), face_loops=np.array(loops, dtype=np.int64),
        face_kind=np.array(layers, dtype=np.int8), face_part=np.zeros(count, dtype=np.int8),
        vertex_on=np.zeros(len(vertices), dtype=np.int32), edges=np.zeros((0, 2), dtype=np.int64),
        edge_on=np.zeros(0, dtype=np.int32), grid_m=2.0, locator_cell=8.0,
    )
    flat = {ROAD: 0.0, MOTORWAY: 0.0, WALKWAY: 0.0, GRASS: 0.0}
    return LayeredGround(
        mesh=mesh, face_material=np.array(materials, dtype=np.int64),
        face_object=np.full(count, -1, dtype=np.int64), object_names=[], object_layer=[],
        terrain_name="T_Terrein", lift=dict(flat), top={**flat, WALKWAY: 0.13},
    )


def _band_rows(*edges):
    """Grid rows every couple of metres, with a row edge on every band edge."""
    rows = set(np.arange(0.0, max(edges) + 1e-9, 2.5).round(6).tolist()) | set(edges)
    return np.array(sorted(rows))


class TestGuardrails(unittest.TestCase):
    """Steel guardrails along the motorway, on synthetic ground.

    A 120 x 60 m square on a slope with a dual carriageway across it: a
    verge to the south, a 4 m central reservation, a verge to the north with
    a road leaving it at x 80 to 90, and a BGT fence along the south verge
    at x 30 to 50.
    """

    @staticmethod
    def _z(x, y):
        return 3.0 + 0.02 * np.asarray(x) + 0.3 * np.sin(np.asarray(y) / 5.0)

    @classmethod
    def setUpClass(cls):
        import shapely

        from src.geo import BBox
        from src.guardrails import build_guardrails
        from src.layered import GRASS, MOTORWAY, ROAD

        def kind(x, y):
            if 20.0 < y < 31.0 or 35.0 < y < 46.0:
                return MOTORWAY, "Asfalt"
            if y > 46.0 and 80.0 < x < 90.0:
                return ROAD, "Asfalt"
            return GRASS, "Gras"

        cls.ground = _grid_ground(np.arange(0.0, 120.1, 2.0),
                                  _band_rows(0, 20, 31, 35, 46, 60), kind, cls._z)
        cls.fence = shapely.LineString([(30.0, 19.6), (50.0, 19.6)])
        cls.bbox = BBox(0.0, 0.0, 120.0, 60.0)
        with tempfile.TemporaryDirectory() as tmp:
            cls.built = build_guardrails(
                cls.ground, [], bbox=cls.bbox, guarded=cls.fence.buffer(0.6),
                collision_thickness_m=0.3, work_dir=Path(tmp),
            )
            # allow_pickle defaults to False
            with np.load(Path(tmp) / "guardrails.npz") as data:
                cls.saved = {key: data[key] for key in data.files}

    def _rails_at(self, y, within=0.05):
        """Every rail line point within `within` of the line y = `y`."""
        points = [p for line in self.built.lines for p in line if abs(p[1] - y) < within]
        return np.array(points).reshape(-1, 2)

    def test_a_rail_down_each_verge_and_each_side_of_the_reservation(self):
        from src.guardrails import SETBACK_M

        for y in (20.0 - SETBACK_M, 31.0 + SETBACK_M, 35.0 - SETBACK_M, 46.0 + SETBACK_M):
            with self.subTest(y=y):
                self.assertGreater(len(self._rails_at(y)), 1)
        # Nowhere else: every rail point is its setback from a carriageway.
        for line in self.built.lines:
            gaps = np.min(np.abs(line[:, 1][:, None] - np.array([20.0, 31.0, 35.0, 46.0])), axis=1)
            np.testing.assert_allclose(gaps, SETBACK_M, atol=1e-6)
        self.assertGreater(self.built.counts["between_carriageways_m"], 150.0)

    def test_the_carriageway_is_on_the_left_of_every_rail(self):
        """The profile's face, and the posts behind it, are laid out by it."""
        for line in self.built.lines:
            step = line[-1] - line[0]
            left = line[0] + 0.5 * step + 1.0 * np.array([-step[1], step[0]]) / np.hypot(*step)
            y = left[1]
            self.assertTrue(20.0 < y < 31.0 or 35.0 < y < 46.0, f"verge on the left at y {y:.2f}")

    def test_no_rail_across_a_junction_mouth(self):
        """The road leaving the north verge at x 80 to 90: the rail stops
        `CLEAR_M` short of it either side and does not cross."""
        from src.guardrails import CLEAR_M, SETBACK_M

        north = self._rails_at(46.0 + SETBACK_M)
        self.assertFalse(((north[:, 0] > 80.0 - CLEAR_M + 1e-6)
                          & (north[:, 0] < 90.0 + CLEAR_M - 1e-6)).any())
        self.assertAlmostEqual(float(north[north[:, 0] < 85, 0].max()), 80.0 - CLEAR_M, places=6)
        self.assertAlmostEqual(float(north[north[:, 0] > 85, 0].min()), 90.0 + CLEAR_M, places=6)
        # Nothing runs across the end of the area, or across the mouth.
        for line in self.built.lines:
            self.assertLess(float(np.ptp(line[:, 1])), 1e-6)

    def test_no_rail_where_a_barrier_already_stands(self):
        from src.guardrails import GUARDED_M, SETBACK_M

        south = self._rails_at(20.0 - SETBACK_M)
        # Where the rail line passes within GUARDED_M of the fence's ends; the
        # buffer's round ends are drawn a little inside the circle.
        reach = np.sqrt(GUARDED_M ** 2 - (19.6 - (20.0 - SETBACK_M)) ** 2)
        self.assertFalse(((south[:, 0] > 30.0 - reach + 0.05)
                          & (south[:, 0] < 50.0 + reach - 0.05)).any())
        self.assertTrue((south[:, 0] < 29.0).any() and (south[:, 0] > 51.0).any())

    def test_rails_end_inside_the_area(self):
        from src.guardrails import FRAME_CLEAR_M

        points = np.vstack(self.built.lines)
        self.assertAlmostEqual(float(points[:, 0].min()), FRAME_CLEAR_M, places=6)
        self.assertAlmostEqual(float(points[:, 0].max()), 120.0 - FRAME_CLEAR_M, places=6)
        feet = self.built.post_foot
        self.assertTrue(((feet[:, 0] > 0) & (feet[:, 0] < 120)).all())

    def test_posts_stand_on_the_ground_and_the_rail_at_its_height(self):
        from src.guardrails import (
            POST_EMBED_M, POST_EVERY_M, RAIL_HEIGHT_M, RAIL_TOP_M, guardrail,
        )

        # Each foot goes POST_EMBED_M in under the lowest of its corners and
        # its middle; the others deeper, on the slope.
        feet, corners = self.built.post_foot, self.built.post_corners
        self.assertEqual(corners.shape, (len(feet), 4, 3))
        self.assertLess(float(np.abs(corners[:, :, 2] - feet[:, 2:3]).max()), 1e-12)
        under = np.column_stack([
            self.ground.surface_at(feet[:, 0], feet[:, 1]),
            self.ground.surface_at(corners[:, :, 0].ravel(), corners[:, :, 1].ravel()).reshape(-1, 4),
        ])
        depth = under - feet[:, 2:3]
        np.testing.assert_allclose(depth.min(axis=1), POST_EMBED_M, atol=1e-9)
        self.assertGreater(float(depth.max()), POST_EMBED_M + 1e-4)
        line = self.built.lines[0]
        vertices, _, _, kind, foot, _, top = guardrail(line, self.ground.surface_at)
        stations = len(top)
        rail = vertices[: stations * 5].reshape(stations, 5, 3)
        under = self.ground.surface_at(top[:, 0], top[:, 1])
        np.testing.assert_allclose(top[:, 2] - under, RAIL_TOP_M, atol=1e-9)
        np.testing.assert_allclose(rail[:, 0], top, atol=1e-12)
        np.testing.assert_allclose(rail[:, :, 2].max(axis=1) - under, RAIL_TOP_M, atol=1e-9)
        np.testing.assert_allclose(rail[:, :, 2].min(axis=1) - under,
                                   RAIL_TOP_M - RAIL_HEIGHT_M, atol=1e-9)
        spacing = np.linalg.norm(np.diff(foot[:, :2], axis=0), axis=1)
        self.assertLessEqual(float(spacing.max()), POST_EVERY_M + 1e-6)
        self.assertGreater(float(spacing.min()), 0.9 * POST_EVERY_M)
        # Every post on the verge, behind the rail: never on the carriageway.
        self.assertTrue(((foot[:, 1] < 20.0) | (foot[:, 1] > 46.0)
                         | ((foot[:, 1] > 31.0) & (foot[:, 1] < 35.0))).all())

    def test_the_rail_is_a_closed_solid_facing_out(self):
        """Closed, so it is not a hole from behind; turned out, so an engine
        culling back faces draws its face. About 10 triangles a metre."""
        from src.guardrails import RAIL, guardrail

        line = np.array([[0.0, 0.0], [40.0, 0.0]])
        vertices, triangles, uv, kind, _, _, _ = guardrail(line, lambda x, y: np.zeros(np.shape(x)))
        self.assertEqual(len(uv), len(vertices))
        rail = triangles[kind == RAIL]
        # Closed and consistently wound: every edge once each way round.
        directed = np.vstack([rail[:, [0, 1]], rail[:, [1, 2]], rail[:, [2, 0]]])
        _, counts = np.unique(directed, axis=0, return_counts=True)
        self.assertEqual(set(counts.tolist()), {1})
        flipped = {tuple(e) for e in directed[:, ::-1].tolist()}
        self.assertEqual(flipped, {tuple(e) for e in directed.tolist()})
        # ...and outwards: the volume it encloses comes out positive, and is
        # the profile's area along the 40 m.
        corner = vertices[rail]
        volume = float(np.einsum(
            "ij,ij->i", corner[:, 0], np.cross(corner[:, 1], corner[:, 2])).sum()) / 6.0
        self.assertAlmostEqual(volume, 40.0 * (0.08 * 0.31 - 0.5 * 0.04 * 0.31), places=6)
        # Rail and posts on the verge side, right of the line: south of it.
        self.assertTrue((vertices[:, 1] <= 1e-9).all())
        self.assertLess(len(triangles) / 40.0, 11.0)

    def test_the_end_of_a_carriageway_at_a_bridge_has_no_rail_across_it(self):
        """The carriageway runs onto a bridge at x 60, which the structures
        stage builds: no rail across the end. A road bridge over the verges
        at x 20 to 30 leaves their rails where they are."""
        import shapely

        from src.geo import BBox
        from src.guardrails import SETBACK_M, build_guardrails
        from src.layered import GRASS, MOTORWAY, TERRAIN, GroundArea

        def kind(x, y):
            if 20.0 < y < 31.0:
                return (MOTORWAY, "Asfalt") if x < 60.0 else (TERRAIN, None)
            return GRASS, "Gras"

        ground = _grid_ground(np.arange(0.0, 120.1, 2.0), _band_rows(0, 20, 31, 60), kind)
        bridge = GroundArea([_rect_ring(60.0, 20.0, 120.0, 31.0)], MOTORWAY, "Asfalt", level=1)
        over = GroundArea([_rect_ring(20.0, 0.0, 30.0, 60.0)], 1, "Asfalt", level=1)
        bbox = BBox(0.0, 0.0, 120.0, 60.0)
        built = build_guardrails(ground, [bridge, over], bbox=bbox)
        points = np.vstack(built.lines)
        self.assertFalse(((points[:, 0] > 60.0 + 1e-6) & (points[:, 1] > 20.0)
                          & (points[:, 1] < 31.0)).any())
        for y in (20.0 - SETBACK_M, 31.0 + SETBACK_M):
            under = points[(np.abs(points[:, 1] - y) < 1e-6)]
            self.assertTrue(shapely.LineString(under).length > 55.0)
            self.assertAlmostEqual(float(under[:, 0].max()), 60.0, places=6)
        # Without the bridge's part in the BGT, the end is just verge.
        plain = np.vstack(build_guardrails(ground, [], bbox=bbox).lines)
        self.assertTrue((np.abs(plain[:, 0] - (60.0 + SETBACK_M)) < 1e-6).any())

    def test_a_strip_too_narrow_for_two_rails_gets_one(self):
        """Two carriageways with 1.2 m of grass between them: two rails would
        stand in each other's posts. Under a metre, none fits at all."""
        from src.geo import BBox
        from src.guardrails import build_guardrails
        from src.layered import GRASS, MOTORWAY

        for width, want in ((4.0, 2), (1.2, 1), (0.8, 0)):
            def kind(x, y, width=width):
                inside = 20.0 < y < 31.0 or 31.0 + width < y < 42.0 + width
                return (MOTORWAY, "Asfalt") if inside else (GRASS, "Gras")

            ground = _grid_ground(np.arange(0.0, 60.1, 2.0),
                                  _band_rows(0, 20, 31, 31 + width, 42 + width, 60), kind)
            built = build_guardrails(ground, [], bbox=BBox(0.0, 0.0, 60.0, 60.0))
            between = [line for line in built.lines if 31.0 < line[:, 1].mean() < 31.0 + width]
            with self.subTest(width=width):
                self.assertEqual(len(between), want)
                self.assertEqual(len(built.lines), 2 + want)

    def test_the_two_sides_of_a_gore_stop_before_they_meet(self):
        """Offset into a gore, the rails of its two sides join at its tip
        into one line folded back on itself; cut there, the shorter side
        stops where the two come within `APART_M`."""
        from src.guardrails import APART_M, _back_to_back, _split_at_turns

        v = np.array([[0.0, 0.0], [40.0, 1.0], [0.0, 2.0]])
        sides = _split_at_turns(v)
        self.assertEqual(len(sides), 2)
        kept = _back_to_back(sides + [np.array([[0.0, -20.0], [40.0, -20.0]])], 5.0)
        self.assertEqual(len(kept), 3)
        import shapely

        lines = [shapely.LineString(k) for k in kept]
        for i, a in enumerate(lines):
            for b in lines[i + 1:]:
                self.assertGreaterEqual(a.distance(b), APART_M - 1e-3)
        # The longer side whole, to the tip; the other stops short of it.
        self.assertAlmostEqual(max(line.length for line in lines[:2]), np.hypot(40.0, 1.0))
        self.assertLess(min(line.length for line in lines[:2]), np.hypot(40.0, 1.0) - 5.0)

    def test_the_physics_block_holds_the_rail_and_cannot_be_flown_through(self):
        from src.guardrails import POST_EMBED_M, POST_SIZE_M, RAIL_DEPTH_M, RAIL_TOP_M
        from src.guardrails import collision_solid, guardrail

        flat = lambda x, y: np.zeros(np.shape(x))  # noqa: E731
        line = np.array([[0.0, 0.0], [20.0, 0.0]])
        drawn = guardrail(line, flat)[0]
        for asked, deep in ((0.30, 0.30), (0.05, RAIL_DEPTH_M + POST_SIZE_M)):
            block, triangles = collision_solid(line, flat, asked)
            with self.subTest(asked=asked):
                self.assertAlmostEqual(float(-block[:, 1].min()), deep, places=6)
                self.assertAlmostEqual(float(block[:, 1].max()), 0.0, places=6)
                self.assertAlmostEqual(float(block[:, 2].max()), RAIL_TOP_M, places=6)
                self.assertLess(float(block[:, 2].min()), -POST_EMBED_M)
                self.assertTrue((drawn[:, 1] >= block[:, 1].min() - 1e-9).all())
                self.assertTrue((drawn[:, 1] <= 1e-9).all())
                self.assertTrue((drawn[:, 2] >= block[:, 2].min()).all())
        self.assertGreater(len(self.built.collision_triangles), 0)
        self.assertEqual(self.built.collision_thickness_m, 0.3)

    def test_the_checks_read_it(self):
        import copy

        from src.validate import CheckReport, check_guardrails

        report = CheckReport()
        check_guardrails(report, self.built, self.ground)
        verdicts = {c.name: c for c in report.checks}
        self.assertEqual(set(verdicts), {"guardrails_present", "guardrails_on_the_verge",
                                         "guardrails_stand_on_the_ground"})
        self.assertTrue(all(v.passed for v in verdicts.values()), [str(v) for v in verdicts.values()])

        # A post on the carriageway is caught by the faces under it.
        moved = copy.deepcopy(self.built)
        moved.post_foot[3, 1] = 25.0
        report = CheckReport()
        check_guardrails(report, moved, self.ground)
        self.assertFalse({c.name: c for c in report.checks}["guardrails_on_the_verge"].passed)

        # Read back from Blender's summary where it ran: a foot corner in the
        # air, a rail too low, a post missing from the object.
        good = {"object": "T_Geleiderail", "posts": 3, "posts_found": 3,
                "rail_points": 3, "rail_points_found": 3,
                "foot_depth_min_m": 0.1, "foot_depth_max_m": 0.3,
                "rail_top_min_m": 0.749, "rail_top_max_m": 0.751}
        for change, passed in (({}, True), ({"foot_depth_min_m": 0.03}, False),
                               ({"rail_top_min_m": 0.6}, False), ({"posts_found": 2}, False)):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                summary = {"layered": {"guardrail": {**good, **change}}}
                (Path(tmp) / "blender_summary.json").write_text(json.dumps(summary))
                report = CheckReport()
                check_guardrails(report, self.built, self.ground, work_dir=Path(tmp))
                standing = {c.name: c for c in report.checks}["guardrails_stand_on_the_ground"]
                self.assertEqual(standing.passed, passed, standing.detail)
                self.assertIn("T_Geleiderail", standing.detail)

    def test_no_motorway_no_guardrails(self):
        from src.geo import BBox
        from src.guardrails import build_guardrails
        from src.layered import GRASS, ROAD
        from src.validate import CheckReport, check_guardrails

        ground = _grid_ground(np.arange(0.0, 40.1, 2.0), _band_rows(0, 10, 20, 40),
                              lambda x, y: (ROAD, "Asfalt") if 10 < y < 20 else (GRASS, "Gras"))
        built = build_guardrails(ground, [], bbox=BBox(0.0, 0.0, 40.0, 40.0))
        self.assertEqual(len(built), 0)
        report = CheckReport()
        check_guardrails(report, built, ground)
        self.assertEqual([(c.name, c.passed) for c in report.checks], [("guardrails_present", True)])
        self.assertIn("no motorway", report.checks[0].detail)

    def test_the_file_for_blender(self):
        """No pickles, and the post feet the summary measures."""
        for key, value in self.saved.items():
            self.assertNotEqual(value.dtype, object, key)
        self.assertEqual(len(self.saved["triangles"]), len(self.built))
        self.assertEqual([str(n) for n in self.saved["kind_names"]], ["rail", "post"])
        np.testing.assert_allclose(self.saved["post_foot"], self.built.post_foot)
        np.testing.assert_allclose(self.saved["post_corners"],
                                   self.built.post_corners.reshape(-1, 3))
        np.testing.assert_allclose(self.saved["rail_top"], self.built.rail_top)
        # Every corner and every rail top is a vertex Blender can find.
        vertices = {tuple(np.round(v, 9)) for v in self.built.vertices}
        for point in np.vstack([self.saved["post_corners"], self.saved["rail_top"]]):
            self.assertIn(tuple(np.round(point, 9)), vertices)

    def test_blender_makes_one_steel_object_of_it(self):
        made = []

        def build_mesh_object(name, vertices, loops, starts, sizes, uvs, slots, materials, **kw):
            obj = _FakeMeshObject(name, vertices, loops, starts, sizes, uvs, slots, materials)
            made.append(obj)
            return obj

        bpy = types_namespace(data=types_namespace(materials=types_namespace(get=lambda n: None)))
        namespace = _process_namespace(
            {"build_guardrails", "_GUARDRAIL_POINTS", "RAILING_MATERIAL"},
            {"build_mesh_object": build_mesh_object, "bpy": bpy,
             "make_plain_material": lambda name, rgb, rough: f"material {name}"},
        )
        with tempfile.TemporaryDirectory() as tmp:
            self.built.save(Path(tmp) / "guardrails.npz")
            scene = {"origin_rd": [60.0, 30.0], "ground_z_offset_nap": 3.0,
                     "layered": {"guardrails": "guardrails.npz"}}
            obj = namespace["build_guardrails"](scene, Path(tmp), "T")
            # The foot corners and rail tops, local, for the summary to measure.
            points = namespace["_GUARDRAIL_POINTS"]
            self.assertEqual(len(points["corners"]), 4 * len(self.built.post_foot))
            np.testing.assert_allclose(points["tops"] + [60.0, 30.0, 3.0], self.built.rail_top)
            self.assertIsNone(namespace["build_guardrails"](
                {**scene, "layered": {"guardrails": ""}}, Path(tmp), "T"))
            self.assertEqual(namespace["_GUARDRAIL_POINTS"], {})
        self.assertEqual(obj.name, "T_Geleiderail")
        self.assertEqual(obj["maptile_role"], "guardrail")
        self.assertEqual(obj.materials, ["material Staal"])
        self.assertEqual(obj.uvs, len(obj.data.loops))
        self.assertEqual(len(obj.data.co), len(self.built.vertices))
        # In the scene's local frame, centred on the area and its height.
        self.assertLess(float(np.abs(obj.data.co[:, 0]).max()), 61.0)

    def test_the_physics_proxy_lands_in_local_coordinates(self):
        seen = {}
        namespace = TestCollisionLayer._collision_ns(
            on_build=lambda name, vertices, *a, **k: seen.setdefault(name, np.asarray(vertices))
        )
        with tempfile.TemporaryDirectory() as tmp:
            self.built.save(Path(tmp) / "guardrails.npz")
            scene = {"origin_rd": [60.0, 30.0], "ground_z_offset_nap": 3.0,
                     "layered": {"guardrails": "guardrails.npz"},
                     "export": {"collision": True}}
            built = namespace["build_collision"](scene, Path(tmp))
        self.assertEqual(set(built), {"Collision_Guardrails"})
        self.assertEqual(built["Collision_Guardrails"], len(self.built.collision_triangles))
        self.assertLess(float(np.abs(seen["Collision_Guardrails"][:, 0]).max()), 61.0)

    def test_the_setting(self):
        from src.config import DEFAULTS

        self.assertTrue(DEFAULTS["layered"]["guardrails"])
        raw = {"name": "g", "bbox": {"crs": "EPSG:28992", "xmin": 136000, "ymin": 455000,
                                     "xmax": 137000, "ymax": 456000},
               "layered": {"guardrails": False}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(raw))
            self.assertFalse(load_config(path).layered["guardrails"])

    def test_the_scene_names_the_file_only_when_there_is_one(self):
        import pipeline
        from src.guardrails import GuardrailSet

        config = load_config(REPO_ROOT / "config.json")
        self.assertEqual(pipeline.layered_scene(config, self.ground, None, self.built)["guardrails"],
                         "guardrails.npz")
        self.assertEqual(pipeline.layered_scene(config, self.ground, None, GuardrailSet())[
            "guardrails"], "")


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


class TestCollisionLayer(unittest.TestCase):
    """Physics proxies, for a simulation rather than a picture.

    One property decides whether any of this is worth shipping: a collider has
    to *contain* what it stands in for. A proxy that is cheaper and smaller is
    worse than no proxy at all, because the drone flies into visible foliage
    and nothing happens, and it looks entirely reasonable in the viewport
    while doing it. The first tree proxy here was an inscribed ellipsoid and
    drawn foliage stuck 4.3 m out of it.
    """

    SIDES = 5

    @staticmethod
    def _tree_ns():
        import re

        source = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
        namespace = {"np": np}
        for constant in ("TREE_TRUNK_FRACTIONS", "TREE_SHAPES_PER_KIND"):
            line = re.search(rf"\n{constant} = .*\n", source)
            assert line is not None, f"{constant} moved"
            exec(line.group(0), namespace)  # noqa: S102 - our own source
        for name in ("_octahedron_canopy", "_box", "_tree_dice", "_lobed_crown",
                     "_tree_instance", "_shape_lean", "_unit_tree",
                     "_tree_group_mesh", "_collision_tree_mesh"):
            body = re.search(rf"\ndef {name}\(.*?\n(?=\ndef |\n# )", source, re.S)
            assert body is not None, f"{name} moved"
            exec(body.group(0), namespace)  # noqa: S102 - our own source
        return namespace

    @staticmethod
    def _fields(x, y, height):
        return (
            np.array([[x, y]]), np.zeros(1), np.array([float(height)]),
            np.array([float(np.clip(0.26 * height, 0.8, 7.0))]),
            np.array([float(np.clip(0.38 * height, 0.6, 6.0))]),
        )

    def _outside_by(self, points, proxy, has_crown):
        """How far the worst point lies outside the proxy, in metres. Exact.

        The trunk is a convex prism, so a point is inside it when it is behind
        every side plane and between the two ends; the crown is an axis-aligned
        box. Deliberately not sharing any code with the thing under test.
        """
        sides = self.SIDES
        lo_ring = proxy[:sides]
        hi_ring = proxy[sides:sides * 2]
        z_lo, z_hi = lo_ring[0, 2], hi_ring[0, 2]
        centre = lo_ring[:, :2].mean(axis=0)

        planes = []
        for i in range(sides):
            a, b = lo_ring[i, :2], lo_ring[(i + 1) % sides, :2]
            edge = b - a
            normal = np.array([edge[1], -edge[0]])
            normal = normal / np.linalg.norm(normal)
            if normal @ (a - centre) < 0:
                normal = -normal
            planes.append((normal, normal @ a))

        if has_crown:
            box = proxy[sides * 2:]
            box_lo, box_hi = box.min(axis=0), box.max(axis=0)

        worst = 0.0
        for p in points:
            d = max(
                [n @ p[:2] - off for n, off in planes]
                + [z_lo - p[2], p[2] - z_hi]
            )
            if d <= 1e-9:
                continue
            if has_crown:
                over = np.maximum(np.maximum(box_lo - p, p - box_hi), 0.0)
                d = min(d, float(np.linalg.norm(over)))
                if d <= 1e-9:
                    continue
            worst = max(worst, d)
        return worst

    # A position whose dice come out at the extreme of the lean, found by
    # search. A tall tree leaning its hardest is the only case where the trunk
    # proxy needs the lean added to its radius -- the flare covers the rest --
    # and a sweep of ordinary positions never produces one, so it was missed:
    # dropping the allowance passed every test until this went in.
    LEANING = (104114.24, 556464.31)

    def test_the_proxy_contains_every_drawn_vertex(self):
        namespace = self._tree_ns()
        rng = np.random.default_rng(3)
        places = [tuple(rng.uniform(100000, 200000, 2)) for _ in range(9)]
        for height, (x, y) in zip(
            (3.0, 4.0, 7.0, 11.0, 13.9, 14.0, 18.0, 25.0, 32.0), places
        ):
            fields = self._fields(x, y, height)
            drawn, _, _ = namespace["_tree_group_mesh"](
                np.ones(1, bool), fields, (x, y, 0.0), np.random.default_rng(1)
            )
            proxy, _ = namespace["_collision_tree_mesh"](
                np.ones(1, bool), fields, (x, y, 0.0), True
            )
            out = self._outside_by(drawn, proxy, True)
            self.assertLess(
                out, 1e-6,
                f"a {height:.0f} m tree pokes {out:.2f} m out of its own "
                f"collider, so a drone would fly through visible foliage",
            )

    def test_the_trunk_proxy_contains_the_drawn_trunk(self):
        """With crowns off, wood still has to be solid."""
        namespace = self._tree_ns()
        rng = np.random.default_rng(8)
        places = [tuple(rng.uniform(100000, 200000, 2)) for _ in range(4)]
        for height, (x, y) in zip((4.0, 12.0, 22.0, 30.0), places):
            fields = self._fields(x, y, height)
            drawn, _, _ = namespace["_tree_group_mesh"](
                np.ones(1, bool), fields, (x, y, 0.0), np.random.default_rng(1)
            )
            proxy, _ = namespace["_collision_tree_mesh"](
                np.ones(1, bool), fields, (x, y, 0.0), False
            )
            # The drawn trunk is the first three rings of five vertices.
            out = self._outside_by(drawn[: self.SIDES * 3], proxy, False)
            self.assertLess(out, 1e-6, f"the trunk pokes {out:.2f} m out")

    def test_the_hardest_leaning_tree_is_still_contained(self):
        """The trunk proxy is a straight prism and the drawn trunk's top ring
        is pushed sideways by the lean, which is why the lean goes into the
        radius. On most trees the flare already covers it; on a tall one
        leaning its hardest it does not, and dropping the allowance passed
        every other test here."""
        namespace = self._tree_ns()
        x, y = self.LEANING
        _spin, _squash, _spare, lean_d = namespace["_tree_dice"](x, y)
        self.assertLess(
            min(lean_d, 1.0 - lean_d), 0.01,
            "this position no longer gives an extreme lean; search for another",
        )
        for height in (28.0, 30.0, 32.0):
            fields = self._fields(x, y, height)
            drawn, _, _ = namespace["_tree_group_mesh"](
                np.ones(1, bool), fields, (x, y, 0.0), np.random.default_rng(1)
            )
            for crowns in (True, False):
                proxy, _ = namespace["_collision_tree_mesh"](
                    np.ones(1, bool), fields, (x, y, 0.0), crowns
                )
                points = drawn if crowns else drawn[: self.SIDES * 3]
                out = self._outside_by(points, proxy, crowns)
                self.assertLess(
                    out, 1e-6,
                    f"a {height:.0f} m tree leaning hard pokes {out:.2f} m out "
                    f"of its collider (crowns={crowns})",
                )

    def test_it_is_cheaper_than_what_it_replaces(self):
        """Containing the tree is not enough on its own -- the drawn mesh
        contains it perfectly and is what this exists to avoid."""
        namespace = self._tree_ns()
        drawn_total = proxy_total = trunk_total = 0
        for height in (5.0, 9.0, 16.0, 24.0):
            fields = self._fields(150000.0, 450000.0, height)
            _, drawn_faces, _ = namespace["_tree_group_mesh"](
                np.ones(1, bool), fields, (150000.0, 450000.0, 0.0),
                np.random.default_rng(1),
            )
            _, proxy_faces = namespace["_collision_tree_mesh"](
                np.ones(1, bool), fields, (150000.0, 450000.0, 0.0), True
            )
            _, trunk_faces = namespace["_collision_tree_mesh"](
                np.ones(1, bool), fields, (150000.0, 450000.0, 0.0), False
            )
            drawn_total += len(drawn_faces)
            proxy_total += len(proxy_faces)
            trunk_total += len(trunk_faces)
        self.assertEqual(proxy_total, 28 * 4, "28 triangles a tree: 16 + 12")
        self.assertEqual(trunk_total, 16 * 4)
        self.assertGreater(
            drawn_total / proxy_total, 1.8,
            f"{drawn_total} drawn against {proxy_total} proxy is not a saving",
        )

    def test_the_proxy_follows_the_tree_it_stands_for(self):
        """Both read the same dice. A proxy built from its own random numbers
        is a proxy for a different tree in the same place."""
        namespace = self._tree_ns()
        # Two trees a metre apart get different spin, squash and lean, so a
        # proxy that ignored position would contain one and miss the other.
        for x, y in ((150000.0, 450000.0), (150001.0, 450000.0)):
            fields = self._fields(x, y, 20.0)
            drawn, _, _ = namespace["_tree_group_mesh"](
                np.ones(1, bool), fields, (x, y, 0.0), np.random.default_rng(1)
            )
            mine, _ = namespace["_collision_tree_mesh"](
                np.ones(1, bool), fields, (x, y, 0.0), True
            )
            other_fields = self._fields(x + 7.0, y + 13.0, 20.0)
            theirs, _ = namespace["_collision_tree_mesh"](
                np.ones(1, bool), other_fields, (x + 7.0, y + 13.0, 0.0), True
            )
            self.assertLess(self._outside_by(drawn, mine, True), 1e-6)
            # The neighbour's proxy, moved here, should not fit: if it does,
            # the proxy is not reading the tree's own dice at all.
            shifted = theirs - np.array([7.0, 13.0, 0.0])
            self.assertGreater(
                self._outside_by(drawn, shifted, True), 1e-6,
                "any tree's proxy fits any tree, so none of them is specific",
            )

    def test_a_fence_collider_is_too_thick_to_tunnel_through(self):
        from src.barriers import (
            DEFAULT_COLLISION_THICKNESS_M,
            LINE_STYLES,
            collision_style,
        )

        fence = LINE_STYLES[("scheiding_lijn", "hek")]
        self.assertLess(fence.thickness_m, 0.1, "the drawn fence got thick")
        fat = collision_style(fence, DEFAULT_COLLISION_THICKNESS_M)
        self.assertGreaterEqual(fat.thickness_m, DEFAULT_COLLISION_THICKNESS_M)
        # Everything else about it is untouched: the collider is the same
        # fence, in the same place, at the same height.
        self.assertEqual(fat.height_m, fence.height_m)
        self.assertEqual(fat.lift_m, fence.lift_m)

    def test_a_wall_already_thick_enough_is_left_alone(self):
        """Fattening a 70 cm hedge would only move it off its own outline."""
        from src.barriers import LINE_STYLES, collision_style

        hedge = LINE_STYLES[("vegetatieobject_lijn", "haag")]
        self.assertEqual(collision_style(hedge, 0.30), hedge)
        quay = LINE_STYLES[("scheiding_lijn", "kademuur")]
        self.assertEqual(collision_style(quay, 0.30), quay)

    def test_an_awning_is_thickened_downwards_not_sideways(self):
        """An area barrier takes its width from the surveyed outline, so the
        thin direction is its height: a canopy is a 12 cm plate 2.4 m up, and
        a drone climbing a facade goes straight through it."""
        from src.barriers import AREA_STYLES, collision_style

        awning = AREA_STYLES[("gebouwinstallatie", "luifel")]
        self.assertLess(awning.height_m, 0.2)
        fat = collision_style(awning, 0.30)
        self.assertGreaterEqual(fat.height_m, 0.30)
        self.assertEqual(fat.thickness_m, awning.thickness_m)
        self.assertEqual(fat.lift_m, awning.lift_m, "it still hangs off the wall")

    def test_a_shed_is_already_tall_enough(self):
        from src.barriers import AREA_STYLES, collision_style

        for key in (("overigbouwwerk", "bunker"), ("overigbouwwerk", "open loods")):
            style = AREA_STYLES[key]
            self.assertEqual(collision_style(style, 0.30), style)

    def test_the_swept_collider_really_comes_out_thicker(self):
        """`collision_style` only changes a number. What matters is that the
        geometry built from it is wider on the ground than the drawn fence."""
        from src.barriers import LINE_STYLES, _sweep_line, collision_style

        fence = LINE_STYLES[("scheiding_lijn", "hek")]
        run = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
        flat = lambda x, y: np.zeros(len(np.atleast_1d(x)))

        thin, _, _ = _sweep_line(run, flat, fence)
        fat, _, _ = _sweep_line(run, flat, collision_style(fence, 0.30))

        # The run is along X, so the width is the Y span.
        thin_w = float(thin[:, 1].max() - thin[:, 1].min())
        fat_w = float(fat[:, 1].max() - fat[:, 1].min())
        self.assertAlmostEqual(thin_w, fence.thickness_m, places=6)
        self.assertAlmostEqual(fat_w, 0.30, places=6)
        # And it still stands in the same place, at the same height.
        self.assertAlmostEqual(
            float(thin[:, 2].max()), float(fat[:, 2].max()), places=6
        )
        self.assertAlmostEqual(
            float(thin[:, 0].max()), float(fat[:, 0].max()), places=6
        )

    def test_both_geometry_paths_build_a_collider(self):
        """A fence is a line and an awning is a polygon, and they go through
        different code. Wiring up only the line path is the obvious way to get
        this half-right, and counting call sites in the source does not catch
        it -- the count moves whenever the code is tidied."""
        import tempfile

        for only in ("line", "area"):
            with tempfile.TemporaryDirectory() as tmp:
                result = self._run_barriers(True, Path(tmp), only=only)
                self.assertGreater(
                    len(result.triangles), 0, f"the {only} fixture drew nothing"
                )
                self.assertGreater(
                    len(result.collision_triangles), 0,
                    f"the {only} path builds no collider",
                )

    @staticmethod
    def _run_barriers(collision: bool | None, folder: Path, only: str | None = None):
        """`build_barriers` against a stubbed BGT, so the sweep is real.

        `collision=None` leaves the argument out altogether, which is how the
        default gets exercised rather than asserted. `only` narrows the fixture
        to one geometry kind: "line" for a fence and a quay wall, "area" for an
        awning.
        """
        import src.barriers as barriers_module
        from src.geo import BBox

        lines = [
            {"properties": {"type": "hek"},
             "geometry": {"type": "LineString",
                          "coordinates": [[10, 10], [50, 10], [50, 50]]}},
            {"properties": {"type": "kademuur"},
             "geometry": {"type": "LineString",
                          "coordinates": [[10, 90], [80, 90]]}},
        ]
        areas = [
            {"properties": {"type": "luifel"},
             "geometry": {"type": "Polygon", "coordinates": [
                 [[20, 20], [26, 20], [26, 24], [20, 24], [20, 20]]]}},
        ]

        def fake_fetch(collection, bbox, class_field=None, **kw):
            if collection == "scheiding_lijn" and only != "area":
                return lines, {}
            if collection == "gebouwinstallatie" and only != "line":
                return areas, {}
            return [], {}

        class Terrain:
            def surface(self, x, y):
                return 2.0 + 0.02 * np.atleast_1d(np.asarray(x, float))

        real = barriers_module.fetch_current
        barriers_module.fetch_current = fake_fetch
        try:
            return barriers_module.build_barriers(
                BBox(0.0, 0.0, 100.0, 100.0), folder,
                barriers_cfg={"page_limit": 10, "timeout_s": 1,
                              "max_retries": 1, "max_pages": 1},
                terrain=Terrain(),
                **({} if collision is None else {"collision": collision}),
            )
        finally:
            barriers_module.fetch_current = real

    def test_a_parapet_on_a_bridge_stands_on_the_deck(self):
        """A bridge's parapet is a BGT wall up at the deck's level. Stood on
        the ground under it -- the canal bed -- it was a wall from the bed to
        above the deck, closing the canal under every bridge in Amsterdam."""
        import tempfile

        import src.barriers as barriers_module
        from src.geo import BBox

        lines = [
            # The parapet across the canal, up on the deck.
            {"properties": {"type": "muur", "relatieve_hoogteligging": 1},
             "geometry": {"type": "LineString", "coordinates": [[40, 20], [40, 80]]}},
            # A wall on the ground, which stays there.
            {"properties": {"type": "muur", "relatieve_hoogteligging": 0},
             "geometry": {"type": "LineString", "coordinates": [[70, 20], [70, 80]]}},
        ]

        def fake_fetch(collection, bbox, class_field=None, **kw):
            return (lines if collection == "scheiding_lijn" else []), {}

        class Terrain:
            def surface(self, x, y):
                # A canal bed at -1 m between y 30 and 70, quays at +1 m.
                y = np.atleast_1d(np.asarray(y, float))
                return np.where((y > 30) & (y < 70), -1.0, 1.0)

        def deck_at(x, y):
            x = np.atleast_1d(np.asarray(x, float))
            return np.where((x > 35) & (x < 45), 2.5, np.nan)

        real = barriers_module.fetch_current
        barriers_module.fetch_current = fake_fetch
        try:
            with tempfile.TemporaryDirectory() as tmp:
                built = barriers_module.build_barriers(
                    BBox(0.0, 0.0, 100.0, 100.0), Path(tmp),
                    barriers_cfg={"page_limit": 10, "timeout_s": 1,
                                  "max_retries": 1, "max_pages": 1},
                    terrain=Terrain(), deck_at=deck_at,
                )
        finally:
            barriers_module.fetch_current = real
        v = built.vertices
        parapet = v[np.abs(v[:, 0] - 40) < 1]
        ground_wall = v[np.abs(v[:, 0] - 70) < 1]
        self.assertGreaterEqual(parapet[:, 2].min(), 2.5 - 0.3)
        self.assertLess(ground_wall[:, 2].min(), 0.0)

    def test_a_wall_on_a_bridge_is_a_parapet_of_chest_height(self):
        """The BGT draws a bridge's parapet as a wall, with no height. A wall
        is two metres, and every bridge over the Oudegracht stood boxed in
        between two brick walls a head taller than the people on it."""
        import tempfile

        import src.barriers as barriers_module
        from src.geo import BBox

        lines = [
            {"properties": {"type": "muur", "relatieve_hoogteligging": 1},
             "geometry": {"type": "LineString", "coordinates": [[40, 20], [40, 80]]}},
            {"properties": {"type": "muur", "relatieve_hoogteligging": 0},
             "geometry": {"type": "LineString", "coordinates": [[70, 20], [70, 80]]}},
        ]

        def fake_fetch(collection, bbox, class_field=None, **kw):
            return (lines if collection == "scheiding_lijn" else []), {}

        class Terrain:
            def surface(self, x, y):
                return np.zeros(np.shape(np.atleast_1d(x)))

        def deck_at(x, y):
            x = np.atleast_1d(np.asarray(x, float))
            return np.where((x > 35) & (x < 45), 2.5, np.nan)

        real = barriers_module.fetch_current
        barriers_module.fetch_current = fake_fetch
        try:
            with tempfile.TemporaryDirectory() as tmp:
                built = barriers_module.build_barriers(
                    BBox(0.0, 0.0, 100.0, 100.0), Path(tmp),
                    barriers_cfg={"page_limit": 10, "timeout_s": 1,
                                  "max_retries": 1, "max_pages": 1},
                    terrain=Terrain(), deck_at=deck_at,
                )
        finally:
            barriers_module.fetch_current = real
        v = built.vertices
        parapet = v[np.abs(v[:, 0] - 40) < 1]
        ground_wall = v[np.abs(v[:, 0] - 70) < 1]
        self.assertAlmostEqual(parapet[:, 2].max(), 2.5 + barriers_module.PARAPET_M, places=2)
        self.assertAlmostEqual(ground_wall[:, 2].max(), 2.0, places=2)
        self.assertIn("parapet", built.kind_names)
        self.assertIn("wall", built.kind_names)

    def test_a_fence_on_a_bridge_is_a_railing_of_hip_height(self):
        """The BGT draws a bridge's railing as a fence, with no height. A
        fence is 1.8 m, and every deck and stair at Utrecht Centraal stood
        caged in bars a head taller than the people on it. On a deck it is a
        railing of a metre, under its own name; on the ground it stays a
        fence, and `heights.railing` moves the one without the other."""
        import tempfile

        import src.barriers as barriers_module
        from src.geo import BBox

        lines = [
            {"properties": {"type": "hek", "relatieve_hoogteligging": 1},
             "geometry": {"type": "LineString", "coordinates": [[40, 20], [40, 80]]}},
            {"properties": {"type": "hek", "relatieve_hoogteligging": 0},
             "geometry": {"type": "LineString", "coordinates": [[70, 20], [70, 80]]}},
        ]

        def fake_fetch(collection, bbox, class_field=None, **kw):
            return (lines if collection == "scheiding_lijn" else []), {}

        class Terrain:
            def surface(self, x, y):
                return np.zeros(np.shape(np.atleast_1d(x)))

        def deck_at(x, y):
            x = np.atleast_1d(np.asarray(x, float))
            return np.where((x > 35) & (x < 45), 2.5, np.nan)

        def build(heights=None):
            real = barriers_module.fetch_current
            barriers_module.fetch_current = fake_fetch
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    return barriers_module.build_barriers(
                        BBox(0.0, 0.0, 100.0, 100.0), Path(tmp),
                        barriers_cfg={"page_limit": 10, "timeout_s": 1,
                                      "max_retries": 1, "max_pages": 1,
                                      **({"heights": heights} if heights else {})},
                        terrain=Terrain(), deck_at=deck_at,
                    )
            finally:
                barriers_module.fetch_current = real

        built = build()
        v = built.vertices
        railing = v[np.abs(v[:, 0] - 40) < 1]
        fence = v[np.abs(v[:, 0] - 70) < 1]
        self.assertAlmostEqual(railing[:, 2].max(), 2.5 + barriers_module.RAILING_M, places=2)
        self.assertAlmostEqual(fence[:, 2].max(), 1.8, places=2)
        self.assertIn("railing", built.kind_names)
        self.assertIn("fence", built.kind_names)
        # Still mostly holes: the cutout material, not a solid slab.
        self.assertIn("railing", built.see_through)

        taller = build({"railing": 1.2}).vertices
        self.assertAlmostEqual(taller[np.abs(taller[:, 0] - 40) < 1][:, 2].max(), 2.5 + 1.2, places=2)
        self.assertAlmostEqual(taller[np.abs(taller[:, 0] - 70) < 1][:, 2].max(), 1.8, places=2)

    def test_a_wall_beside_a_bridges_end_is_a_wing_wall(self):
        """The BGT puts a singel bridge's wing walls on the ground, level 0: a
        garden wall's two metres, its top dropping with the bank into the
        canal, a brown wedge each side of the Maliebaan bridge. A wing wall is
        a parapet over the street, its foot down the bank; a wall down on a
        wharf under the bridge stays a wall."""
        import tempfile

        import src.barriers as barriers_module
        from src.geo import BBox

        def square(x0, y0, x1, y1):
            return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}

        walls = [
            # Along the west ramp, from the street out over the bank.
            {"properties": {"type": "muur", "relatieve_hoogteligging": 0},
             "geometry": square(30.0, 55.0, 45.5, 55.4)},
            # Down on the wharf, under the bridge.
            {"properties": {"type": "muur", "relatieve_hoogteligging": 0},
             "geometry": square(46.0, 30.0, 46.4, 70.0)},
        ]

        def fake_fetch(collection, bbox, class_field=None, **kw):
            return (walls if collection == "scheiding_vlak" else []), {}

        class Terrain:
            def surface(self, x, y):
                # Street at +3.1 m, the bank down to a wharf at +0.5 m, the
                # canal from x 47 to 53.
                x = np.atleast_1d(np.asarray(x, float))
                return np.interp(np.abs(x - 50.0), [0.0, 3.0, 5.0, 7.0, 100.0], [-1.0, -1.0, 0.5, 3.1, 3.1])

        def deck_at(x, y, reach=0.6):
            # The deck from x 42 to 58 and y 45 to 55: a hump from the street
            # at its ends to +3.85 m over the canal; past its ends, the street.
            x = np.atleast_1d(np.asarray(x, float))
            y = np.atleast_1d(np.asarray(y, float))
            near = (x > 42 - reach) & (x < 58 + reach) & (y > 45 - reach) & (y < 55 + reach)
            hump = np.interp(np.abs(x - 50.0), [0.0, 8.0], [3.85, 3.15])
            return np.where(near, hump, np.nan)

        real = barriers_module.fetch_current
        barriers_module.fetch_current = fake_fetch
        try:
            with tempfile.TemporaryDirectory() as tmp:
                built = barriers_module.build_barriers(
                    BBox(0.0, 0.0, 100.0, 100.0), Path(tmp),
                    barriers_cfg={"page_limit": 10, "timeout_s": 1,
                                  "max_retries": 1, "max_pages": 1},
                    terrain=Terrain(), deck_at=deck_at,
                )
        finally:
            barriers_module.fetch_current = real
        self.assertEqual(built.counts.get("wing_walls"), 1)
        v = built.vertices
        wing = v[(v[:, 1] > 54.9) & (v[:, 0] < 45.6)]
        high = wing[wing[:, 2] > 3.5]
        # Chest height over the street all along: no wedge down the bank ...
        self.assertGreaterEqual(high[:, 2].min(), 3.1 + barriers_module.PARAPET_M - 0.01)
        self.assertLessEqual(high[:, 2].max(), 3.85 + barriers_module.PARAPET_M + 0.01)
        # ... and its foot on the bank where the bank is.
        self.assertLess(wing[:, 2].min(), 0.5)
        wharf = v[np.abs(v[:, 0] - 46.2) < 0.3]
        self.assertTrue(len(wharf))
        self.assertLess(wharf[:, 2].max(), 3.0)
        self.assertIn("parapet", built.kind_names)

    def test_a_long_wall_past_two_decks_is_no_wing_wall(self):
        """A wall 155 m along the bus lane at Utrecht Centraal ran past a low
        deck piece at one end and the station square's deck at the other.
        Its highest ground, in the middle, was within half a metre of the
        lowest deck, at the far end, and the whole wall went up to the
        square: 8 m of brick. Where the deck is beside it the ground is
        metres under the deck, so it stays a wall."""
        import tempfile

        import src.barriers as barriers_module
        from src.geo import BBox

        walls = [{
            "properties": {"type": "muur", "relatieve_hoogteligging": 0},
            # With a corner on the rise in its middle, as the BGT drew it.
            "geometry": {"type": "Polygon", "coordinates": [[
                [1.0, 50.0], [50.0, 50.0], [99.0, 50.0], [99.0, 50.35],
                [50.0, 50.35], [1.0, 50.35], [1.0, 50.0],
            ]]},
        }]

        def fake_fetch(collection, bbox, class_field=None, **kw):
            return (walls if collection == "scheiding_vlak" else []), {}

        class Terrain:
            def surface(self, x, y):
                # Low by the first deck, a rise in the middle, then level.
                x = np.atleast_1d(np.asarray(x, float))
                return np.interp(x, [0.0, 10.0, 50.0, 90.0, 100.0], [2.7, 2.7, 4.3, 3.6, 3.6])

        def deck_at(x, y, reach=0.6):
            # A low piece over x 0..5 and the square over x 90..100, both
            # from y 52, within reach of the wall.
            x = np.atleast_1d(np.asarray(x, float))
            y = np.atleast_1d(np.asarray(y, float))
            beside = (y > 52.0 - reach) & (y < 60.0 + reach)
            low = beside & (x < 5.0 + reach)
            square = beside & (x > 90.0 - reach)
            return np.where(low, 4.6, np.where(square, 10.4, np.nan))

        real = barriers_module.fetch_current
        barriers_module.fetch_current = fake_fetch
        try:
            with tempfile.TemporaryDirectory() as tmp:
                built = barriers_module.build_barriers(
                    BBox(0.0, 0.0, 100.0, 100.0), Path(tmp),
                    barriers_cfg={"page_limit": 10, "timeout_s": 1,
                                  "max_retries": 1, "max_pages": 1},
                    terrain=Terrain(), deck_at=deck_at,
                )
        finally:
            barriers_module.fetch_current = real
        self.assertFalse(built.counts.get("wing_walls"))
        self.assertTrue(len(built.vertices))
        self.assertLess(float(np.nanmax(built.vertices[:, 2])), 4.3 + 2.5)

    def test_a_wall_in_a_tunnel_is_not_drawn_over_it(self):
        """The Maastunnel's dividing wall is in the BGT below ground; stood on
        the ground, it ran up over the headwall and across the park."""
        import tempfile

        import src.barriers as barriers_module
        from src.geo import BBox

        lines = [
            {"properties": {"type": "muur", "relatieve_hoogteligging": -1},
             "geometry": {"type": "LineString", "coordinates": [[40, 20], [40, 80]]}},
            {"properties": {"type": "muur", "relatieve_hoogteligging": 0},
             "geometry": {"type": "LineString", "coordinates": [[70, 20], [70, 80]]}},
        ]

        def fake_fetch(collection, bbox, class_field=None, **kw):
            return (lines if collection == "scheiding_lijn" else []), {}

        class Terrain:
            def surface(self, x, y):
                return np.zeros(np.shape(np.atleast_1d(x)))

        real = barriers_module.fetch_current
        barriers_module.fetch_current = fake_fetch
        try:
            with tempfile.TemporaryDirectory() as tmp:
                built = barriers_module.build_barriers(
                    BBox(0.0, 0.0, 100.0, 100.0), Path(tmp),
                    barriers_cfg={"page_limit": 10, "timeout_s": 1,
                                  "max_retries": 1, "max_pages": 1},
                    terrain=Terrain(),
                )
        finally:
            barriers_module.fetch_current = real
        v = built.vertices
        self.assertFalse((np.abs(v[:, 0] - 40) < 1).any())
        self.assertTrue((np.abs(v[:, 0] - 70) < 1).any())
        self.assertEqual(built.counts.get("below_ground_left_out"), 1)

    def test_the_deck_surface_reaches_the_parapet_on_its_edge(self):
        """A wall is swept on both faces, and a parapet runs along the deck's
        very edge: read only inside the outline, one face stood on the deck
        and the other on the canal bed, a comb of teeth down to the water."""
        from unittest import mock

        import src.structures as structures
        from src.geo import BBox

        deck = {"type": "Polygon", "coordinates": [[[30, 20], [50, 20], [50, 80], [30, 80], [30, 20]]]}
        rows = [{"geometry": deck, "properties": {"type_overbruggingsdeel": "dek",
                                                   "relatieve_hoogteligging": 1}}]

        class Terrain:
            def sample(self, x, y):
                return np.full(np.shape(np.atleast_1d(x)), -1.0)

        def dsm(x, y):
            return np.full(np.shape(np.atleast_1d(x)), 2.5)

        with mock.patch.object(structures, "fetch_current", lambda *a, **k: (rows, None)):
            at = structures.deck_surface(
                BBox(0.0, 0.0, 100.0, 100.0), structures_cfg={}, terrain=Terrain(),
                dsm_sampler=dsm,
            )
        got = at(np.array([40.0, 50.3, 52.0]), np.array([50.0, 50.0, 50.0]))
        self.assertAlmostEqual(got[0], 2.55, places=6)
        self.assertAlmostEqual(got[1], 2.55, places=6)
        self.assertTrue(np.isnan(got[2]))

    def test_no_collider_is_swept_when_it_was_not_asked_for(self):
        """Another sweep of every thin run, and another copy in the npz, on a
        run that will never export it."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            off = self._run_barriers(False, Path(tmp))
            self.assertGreater(len(off.triangles), 0, "the fixture drew nothing")
            self.assertEqual(len(off.collision_triangles), 0)
            self.assertEqual(len(off.collision_vertices), 0)
            self.assertNotIn("collision_triangles", off.stats())

    def test_the_collider_is_swept_when_it_is(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            on = self._run_barriers(True, Path(tmp))
            self.assertGreater(len(on.collision_triangles), 0)
            self.assertEqual(on.collision_thickness_m, 0.30)
            # Indices address the collider's own buffer, which is the mistake
            # that killed a real Blender run once already.
            self.assertLess(
                int(on.collision_triangles.max()), len(on.collision_vertices)
            )
            # The quay wall is already 40 cm, so it gets no second prism: the
            # collider is smaller than the drawn geometry, not a copy of it.
            self.assertLess(
                len(on.collision_triangles), len(on.triangles),
                "every kind got a collider, including the thick ones",
            )

    def test_a_caller_that_says_nothing_gets_the_cheap_path(self):
        """The default has to be the one that costs nothing, so forgetting the
        argument cannot quietly add a sweep and a copy to every run."""
        import inspect
        import tempfile

        from src import barriers

        default = inspect.signature(barriers.build_barriers).parameters[
            "collision"
        ].default
        self.assertIs(default, False)
        with tempfile.TemporaryDirectory() as tmp:
            # Called the same way, with the argument simply left out.
            result = self._run_barriers(None, Path(tmp))
            self.assertGreater(len(result.triangles), 0)
            self.assertEqual(len(result.collision_triangles), 0)

    def test_the_pipeline_asks_for_it_only_when_exporting_it(self):
        import inspect

        import pipeline

        source = inspect.getsource(pipeline.run)
        self.assertIn('collision=bool(config.export.get("collision"', source)

    def test_the_collider_rides_along_in_the_npz(self):
        """Saved and loaded, not grepped for. Writing the right key with the
        wrong value in it looks identical in the source."""
        import tempfile

        from src.barriers import BarrierSet, save_barriers

        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                          [5.0, 5.0, 2.0], [6.0, 5.0, 2.0], [5.0, 6.0, 2.0]])
        barriers = BarrierSet(
            vertices=verts[:3],
            triangles=np.array([[0, 1, 2]], dtype=np.int32),
            uv=np.zeros((3, 2)),
            material=np.zeros(1, np.int32),
            kind=np.zeros(1, np.int32),
            material_names=["paint"],
            kind_names=["fence"],
            collision_vertices=verts[3:],
            collision_triangles=np.array([[0, 1, 2]], dtype=np.int32),
            collision_thickness_m=0.30,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = save_barriers(barriers, Path(tmp) / "barriers.npz")
            with np.load(path, allow_pickle=True) as data:
                self.assertEqual(len(data["collision_triangles"]), 1)
                np.testing.assert_allclose(data["collision_vertices"], verts[3:])
                self.assertAlmostEqual(float(data["collision_thickness_m"]), 0.30)

    def test_an_empty_collider_round_trips_too(self):
        """Most runs have export.collision off, so the arrays are empty and
        the Blender stage has to read that without tripping."""
        import tempfile

        from src.barriers import BarrierSet, save_barriers

        barriers = BarrierSet(
            vertices=np.zeros((3, 3)),
            triangles=np.array([[0, 1, 2]], dtype=np.int32),
            uv=np.zeros((3, 2)),
            material=np.zeros(1, np.int32), kind=np.zeros(1, np.int32),
            material_names=["paint"], kind_names=["fence"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            with np.load(
                save_barriers(barriers, Path(tmp) / "b.npz"), allow_pickle=True
            ) as data:
                self.assertIn("collision_triangles", data.files)
                self.assertEqual(len(data["collision_triangles"]), 0)

    @staticmethod
    def _collision_ns(on_build=None):
        """`build_collision` and its helpers, with Blender stubbed out."""
        import re

        source = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
        namespace = {
            "np": np, "Path": Path, "log": lambda *a: None,
            "build_mesh_object": on_build or (lambda name, *a, **k: name),
        }
        for constant in ("TREE_TRUNK_FRACTIONS", "TREE_SHAPES_PER_KIND"):
            line = re.search(rf"\n{constant} = .*\n", source)
            assert line is not None, f"{constant} moved"
            exec(line.group(0), namespace)  # noqa: S102 - our own source
        for name in ("_octahedron_canopy", "_box", "_tree_dice", "_lobed_crown",
                     "_tree_instance", "_shape_lean",
                     "_collision_tree_mesh", "reused_colliders",
                     "build_collision"):
            body = re.search(
                rf"\ndef {name}\(.*?\n(?=\ndef |\n# ---)", source, re.S
            )
            assert body is not None, f"{name} moved"
            exec(body.group(0), namespace)  # noqa: S102 - our own source
        return namespace

    @staticmethod
    def _collision_work_dir(folder: Path):
        """A work dir with both inputs present, so "built nothing" can only
        mean the flag was honoured and not that there was nothing to read."""
        verts = np.array([[100010.0, 450010.0, 3.0], [100012.0, 450010.0, 3.0],
                          [100010.0, 450012.0, 4.0]])
        np.savez(
            folder / "barriers.npz", vertices=verts,
            triangles=np.array([[0, 1, 2]], dtype=np.int32),
            collision_vertices=verts,
            collision_triangles=np.array([[0, 1, 2]], dtype=np.int32),
            collision_thickness_m=np.float64(0.30),
        )
        np.savez(
            folder / "trees.npz",
            xy=np.array([[100100.0, 450100.0], [100120.0, 450140.0]]),
            ground_z_nap=np.zeros(2), height_m=np.array([8.0, 19.0]),
            crown_radius_m=np.array([2.1, 4.9]),
            trunk_height_m=np.array([3.0, 5.0]),
        )
        return {
            "origin_rd": [100000.0, 450000.0],
            "ground_z_offset_nap": 0.0,
            "barriers": {"file": "barriers.npz"},
            "trees": {"file": "trees.npz"},
        }

    def test_nothing_is_built_unless_it_is_asked_for(self):
        """The proxies cost FBX size, and most imports want a picture.

        Both inputs are on disk, so this cannot pass by there being nothing to
        build -- which is how an earlier version of it passed with the flag
        check removed entirely.
        """
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            scene = self._collision_work_dir(folder)
            namespace = self._collision_ns(
                on_build=lambda *a, **k: self.fail(
                    "built a collider with export.collision off"
                )
            )
            for export_cfg in ({}, {"collision": False}):
                scene["export"] = export_cfg
                self.assertEqual(
                    namespace["build_collision"](scene, folder), {}
                )
            scene.pop("export")
            self.assertEqual(namespace["build_collision"](scene, folder), {})

    def test_both_proxies_are_built_when_it_is_asked_for(self):
        """The other half: the flag on, from the same inputs."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            scene = self._collision_work_dir(folder)
            scene["export"] = {"collision": True, "collision_tree_crowns": True}
            namespace = self._collision_ns()
            built = namespace["build_collision"](scene, folder)
            self.assertEqual(
                set(built), {"Collision_Barriers", "Collision_Trees"}
            )
            self.assertEqual(built["Collision_Barriers"], 1)
            self.assertEqual(built["Collision_Trees"], 28 * 2)

            scene["export"]["collision_tree_crowns"] = False
            trunks = namespace["build_collision"](scene, folder)
            self.assertEqual(trunks["Collision_Trees"], 16 * 2)

    def test_the_barrier_collider_lands_in_local_coordinates(self):
        """Everything in the FBX is relative to the bbox centre. A collider
        left in six-figure RD would sit 100 km from the fence it is for."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            scene = self._collision_work_dir(folder)
            scene["export"] = {"collision": True}
            seen = {}
            namespace = self._collision_ns(
                on_build=lambda name, vertices, *a, **k: seen.setdefault(
                    name, np.asarray(vertices)
                )
            )
            namespace["build_collision"](scene, folder)
            for name, vertices in seen.items():
                self.assertLess(
                    float(np.abs(vertices[:, :2]).max()), 10000.0,
                    f"{name} is still in RD coordinates",
                )

    def test_the_default_is_off_and_the_knobs_exist(self):
        from src.config import DEFAULTS

        self.assertFalse(DEFAULTS["export"]["collision"])
        self.assertTrue(DEFAULTS["export"]["collision_tree_crowns"])
        self.assertEqual(DEFAULTS["barriers"]["collision_thickness_m"], 0.30)

    def test_the_scene_carries_the_flags_to_blender(self):
        """The Blender stage only gets scene.json, so a knob that does not
        reach it is a knob that does nothing.

        This writes a real scene.json and reads the flags back out of it.
        Checking the source for the string instead let a mutation that renamed
        the key to "collisionx" pass, because the name still appeared on the
        line that read the config.
        """
        import json
        import tempfile

        for asked, crowns in ((True, True), (True, False), (False, True)):
            with tempfile.TemporaryDirectory() as tmp:
                scene = json.loads(
                    self._write_scene(
                        Path(tmp),
                        {"collision": asked, "collision_tree_crowns": crowns},
                    ).read_text(encoding="utf-8")
                )
                self.assertIs(scene["export"]["collision"], asked)
                self.assertIs(scene["export"]["collision_tree_crowns"], crowns)

    def test_a_scene_written_without_the_flags_defaults_to_off(self):
        """An older config, or one written by hand, must not turn this on."""
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            scene = json.loads(
                self._write_scene(Path(tmp), {}).read_text(encoding="utf-8")
            )
            self.assertIs(scene["export"]["collision"], False)
            self.assertIs(scene["export"]["collision_tree_crowns"], True)

    @staticmethod
    def _write_scene(work_dir: Path, extra_export: dict) -> Path:
        """A minimal real call to `write_scene_description`."""
        from src.config import DEFAULTS
        from src.elevation import TerrainResult
        from src.export import write_scene_description
        from src.geo import BBox, GeoContext
        from src.imagery import AerialResult

        bbox = BBox(100000.0, 450000.0, 100500.0, 450500.0)
        xs = np.linspace(bbox.xmin, bbox.xmax, 9)
        ys = np.linspace(bbox.ymin, bbox.ymax, 9)
        terrain = TerrainResult(
            heights=np.full((9, 9), 3.0, dtype=np.float32), xs=xs, ys=ys,
            bbox=bbox, center_z_nap=3.0, nodata_fraction_raw=0.0,
            filled_fraction=0.0, geotiff_path=None, coverage_id="dtm_05m",
            resolution_m=0.5,
        )
        aerial = AerialResult(
            path=work_dir / "aerial.png", bbox=bbox, size_px=256,
            layer_name="Actueel_ortho25", layer_title="Luchtfoto",
            source="wms",
        )
        facade = work_dir / "facade_00.png"
        facade.write_bytes(b"")
        (work_dir / "aerial.png").write_bytes(b"")
        return write_scene_description(
            name="test",
            geo=GeoContext.from_bbox(bbox),
            terrain=terrain,
            aerial=aerial,
            facade_paths=[(facade, None)],
            # The real defaults, not a hand-rolled subset: a stub that
            # happens to carry the keys this function reads today is a stub
            # that breaks the next time it reads one more.
            facade_cfg=DEFAULTS["facade"],
            buildings_cfg=DEFAULTS["buildings"],
            export_cfg={
                "fbx_name": "model.fbx", "aerial_name": "aerial.png",
                **extra_export,
            },
            work_dir=work_dir,
        )

    def test_the_metadata_beside_the_fbx_says_what_to_collide_with(self):
        """`blender_summary.json` stays in work/; the designer reads
        output/<area>/metadata.json. The guidance has to be in the second."""
        import tempfile

        import pipeline

        block = {
            "objects": {"Collision_Trees": 364204, "Collision_Barriers": 5120},
            "reuses_its_own_mesh": {"Terrain": "already simplified"},
            "note": "add a Mesh Collider and untick the renderer",
        }
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "blender_summary.json").write_text(
                json.dumps({"collision": block}), encoding="utf-8"
            )
            got = pipeline._collision_metadata(work)
        self.assertEqual(got, {"collision": block})

    def test_no_collision_block_when_there_are_no_colliders(self):
        """An empty "collision": {} in the metadata reads as a feature that
        failed. Nothing built means the key stays out."""
        import tempfile

        import pipeline

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            # No Blender run at all, e.g. --skip-blender.
            self.assertEqual(pipeline._collision_metadata(work), {})
            for summary in ({}, {"collision": {}}, {"collision": {"objects": {}}}):
                (work / "blender_summary.json").write_text(
                    json.dumps(summary), encoding="utf-8"
                )
                self.assertEqual(pipeline._collision_metadata(work), {})
            # And a half-written summary is not worth failing a run over.
            (work / "blender_summary.json").write_text("{ truncated", encoding="utf-8")
            self.assertEqual(pipeline._collision_metadata(work), {})

    def test_the_pipeline_puts_the_block_in_the_metadata(self):
        import inspect

        import pipeline

        source = inspect.getsource(pipeline.run)
        self.assertIn("_collision_metadata(work_dir)", source)

    def test_the_barrier_stats_report_the_collider(self):
        """metadata.json carries barriers.stats(), which is where the thickness
        actually used belongs -- a number the reader cannot otherwise know."""
        from src.barriers import BarrierSet

        bare = BarrierSet(triangles=np.zeros((4, 3), np.int32))
        self.assertNotIn("collision_triangles", bare.stats())

        with_proxy = BarrierSet(
            triangles=np.zeros((4, 3), np.int32),
            collision_triangles=np.zeros((6, 3), np.int32),
            collision_thickness_m=0.30,
        )
        stats = with_proxy.stats()
        self.assertEqual(stats["collision_triangles"], 6)
        self.assertEqual(stats["collision_thickness_m"], 0.30)

    def test_the_layers_without_a_proxy_say_what_to_use(self):
        """A designer with 25 objects and two colliders needs to be told what
        the other 23 are for."""
        import re

        source = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
        body = re.search(r"\ndef reused_colliders\(.*?\n(?=\ndef )", source, re.S)
        self.assertIsNotNone(body, "reused_colliders moved")
        namespace: dict = {}
        exec(body.group(0), namespace)  # noqa: S102 - our own source
        reused = namespace["reused_colliders"]()
        self.assertIn("Terrain", reused)
        # One object per building now, named after its BAG pand.
        self.assertIn("Pand_*", reused)
        for name, why in reused.items():
            self.assertGreater(len(why), 20, f"{name} has no reason given")


class TestBarrierHeightOverride(unittest.TestCase):
    """`barriers.heights` changes a height and nothing else.

    It used to change rather more. The override built a fresh BarrierStyle
    positionally, so inserting `see_through` into the middle of the dataclass
    shifted every later field along one: an overridden fence came out solid,
    and an overridden awning lost its 2.4 m lift *and* picked up the fence's
    cutout material, landing on the pavement as an alpha-clipped slab against
    the wall. Nothing failed, because the default for the knob is empty.
    """

    @staticmethod
    def _styled(name, table_key, table, override):
        """The real override, not a local copy of it.

        A first draft of these tests called `dataclasses.replace` here. All
        three passed against the broken code, because the broken code was in
        `build_barriers` and this helper never went near it.
        """
        from src.barriers import apply_height_override

        return apply_height_override(table[table_key], {name: override})

    def test_a_taller_fence_is_still_see_through(self):
        from src.barriers import LINE_STYLES

        got = self._styled(
            "fence", ("scheiding_lijn", "hek"), LINE_STYLES, 2.5
        )
        self.assertEqual(got.height_m, 2.5)
        self.assertIs(got.see_through, True, "a taller fence came out solid")
        self.assertEqual(got.lift_m, 0.0)
        self.assertEqual(got.material, "paint")

    def test_a_thinner_awning_still_hangs_off_the_wall(self):
        from src.barriers import AREA_STYLES

        got = self._styled(
            "awning", ("gebouwinstallatie", "luifel"), AREA_STYLES, 0.2
        )
        self.assertEqual(got.height_m, 0.2)
        self.assertEqual(
            got.lift_m, 2.4, "an overridden awning fell to the ground"
        )
        self.assertIs(
            got.see_through, False, "an awning is not a fence"
        )

    def test_the_override_is_the_only_thing_that_changes(self):
        """Whatever fields BarrierStyle grows next, they survive an override."""
        import dataclasses

        from src.barriers import AREA_STYLES, LINE_STYLES

        for key, table in (
            (("scheiding_lijn", "hek"), LINE_STYLES),
            (("gebouwinstallatie", "luifel"), AREA_STYLES),
            (("vegetatieobject_lijn", "haag"), LINE_STYLES),
        ):
            before = table[key]
            after = self._styled(before.name, key, table, 9.5)
            for f in dataclasses.fields(before):
                if f.name == "height_m":
                    continue
                self.assertEqual(
                    getattr(after, f.name), getattr(before, f.name),
                    f"overriding the height of {before.name} also changed "
                    f"{f.name}",
                )

    def test_build_barriers_applies_overrides_through_it(self):
        """The tests above reach the real override only while `build_barriers`
        still calls it, and the whole fault was logic living in a closure that
        no test could see."""
        import inspect

        from src import barriers

        source = inspect.getsource(barriers.build_barriers)
        self.assertIn("apply_height_override(", source)
        self.assertNotIn(
            "BarrierStyle(", source,
            "build_barriers constructs a style of its own again",
        )

    def test_an_unmapped_type_stays_unmapped(self):
        from src.barriers import apply_height_override

        self.assertIsNone(apply_height_override(None, {"fence": 2.0}))

    def test_no_override_hands_back_the_table_entry(self):
        """Untouched means untouched: the same object, not a copy of it."""
        from src.barriers import LINE_STYLES, apply_height_override

        style = LINE_STYLES[("scheiding_lijn", "muur")]
        self.assertIs(apply_height_override(style, {}), style)
        self.assertIs(apply_height_override(style, {"fence": 9.0}), style)


class TestStreetDetail(unittest.TestCase):
    """The small things a street is not a street without.

    Three thousand walls and fences per square kilometre, and they were all
    being fetched and thrown away. What these check is not that the numbers
    are right -- the BGT does not survey how tall a wall is, so the heights
    are an assumption -- but that the geometry closes, sits on the ground, and
    comes from the field the data actually uses.
    """

    @staticmethod
    def _slope(gradient=0.05, bump=0.0):
        def sample(x, y):
            x = np.asarray(x, dtype=float)
            return gradient * x + bump * np.sin(x / 7.0)
        return sample

    @staticmethod
    def _closed(vertices, triangles):
        """Boundary edges, non-manifold edges. A closed prism has none of either."""
        edges = np.sort(
            np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                            triangles[:, [2, 0]]]),
            axis=1,
        )
        _, counts = np.unique(edges, axis=0, return_counts=True)
        return int((counts == 1).sum()), int((counts > 2).sum())

    def test_the_type_comes_from_whichever_field_carries_it(self):
        """The bug that made the first run of this draw nothing.

        It is not the same field twice. scheiding and overigbouwwerk put the
        value in `type` and leave `plus_type` explicitly null; gebouwinstallatie
        and vegetatieobject do the reverse, carrying a real `plus_type` beside a
        useless `type: niet-bgt`. Reading only `plus_type` fetched 1563 fences
        and 1450 walls over one square kilometre and built none of them.
        """
        from src.barriers import feature_type

        # A fence, as scheiding_lijn really returns it.
        self.assertEqual(
            feature_type({"plus_type": None, "plus_type_leeg": "waardeOnbekend",
                          "type": "hek"}),
            "hek",
        )
        # Entrance steps, as gebouwinstallatie really returns them.
        self.assertEqual(
            feature_type({"plus_type": "toegangstrap", "type": "niet-bgt"}),
            "toegangstrap",
        )
        # A surveyed object the standard has no type for is not a type.
        self.assertEqual(feature_type({"plus_type": None, "type": "niet-bgt"}), "")
        self.assertEqual(feature_type({}), "")

    def test_a_swept_fence_is_a_closed_prism(self):
        """A wall modelled as a plane is a hole from one side in anything with
        backface culling on, which is every engine."""
        from src.barriers import LINE_STYLES, _sweep_line

        points = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 6.0], [34.0, 6.0]])
        style = LINE_STYLES[("scheiding_lijn", "hek")]
        vertices, triangles, _uv = _sweep_line(
            points, lambda x, y: np.zeros(len(np.atleast_1d(x))), style
        )

        boundary, nonmanifold = self._closed(vertices, triangles)
        self.assertEqual(boundary, 0, f"{boundary} open edges: the prism is a tube")
        self.assertEqual(nonmanifold, 0)
        # And it has the thickness it claims, not zero.
        width = vertices[:, :2].max(axis=0) - vertices[:, :2].min(axis=0)
        self.assertGreater(min(width), 0.0)

    def test_a_barrier_keeps_its_height_up_a_slope(self):
        """Sampling the ground once and extruding from there gives a wall that
        levels off on a hill, which on a canal bank means it disappears."""
        from src.barriers import EMBED_M, LINE_STYLES, _drape_points, _sweep_line

        style = LINE_STYLES[("scheiding_lijn", "muur")]
        line = np.array([[0.0, 0.0], [60.0, 0.0]])
        points, _profile = _drape_points(line, self._slope(0.05), 1.0, 0.05)
        vertices, _, _uv = _sweep_line(points, self._slope(0.05), style)

        n = len(points)
        # The four rails are stacked in order: left-low, left-high, ...
        low, high = vertices[:n, 2], vertices[n : 2 * n, 2]
        heights = high - low
        self.assertAlmostEqual(float(heights.min()), style.height_m + EMBED_M, places=6)
        self.assertAlmostEqual(float(heights.max()), style.height_m + EMBED_M, places=6)
        # And it really did climb, rather than staying flat.
        self.assertGreater(float(high.max() - high.min()), 2.0)

    def test_the_drape_spends_vertices_where_the_ground_bends(self):
        """Cutting every fence at a fixed step holds straight lines straight at
        full price: over one square kilometre it was 203,020 triangles against
        88,324 for the same walls followed to five centimetres."""
        from src.barriers import _drape_points

        line = np.array([[0.0, 0.0], [200.0, 0.0]])
        flat, _ = _drape_points(line, self._slope(0.02, bump=0.0), 1.0, 0.05)
        bumpy, _ = _drape_points(line, self._slope(0.02, bump=0.5), 1.0, 0.05)
        uniform, _ = _drape_points(line, self._slope(0.02, bump=0.0), 1.0, 0.0)

        self.assertLess(
            len(flat), 10,
            f"{len(flat)} vertices to hold a straight line straight",
        )
        self.assertGreater(
            len(bumpy), 4 * len(flat),
            "rolling ground got no more vertices than flat ground",
        )
        self.assertGreater(len(uniform), 100, "the fixed-step path is the baseline")

    def test_the_drape_stays_inside_its_tolerance(self):
        """Thinning is only allowed to cost what it was told it could cost."""
        from src.barriers import _drape_points

        sampler = self._slope(0.02, bump=0.5)
        line = np.array([[0.0, 0.0], [200.0, 0.0]])
        kept, height = _drape_points(line, sampler, 1.0, 0.05)

        # Walk the kept polyline at a fine step and compare to the real ground.
        worst = 0.0
        for (x0, _), (x1, _), z0, z1 in zip(kept[:-1], kept[1:], height[:-1], height[1:]):
            xs = np.linspace(x0, x1, 25)
            along = (xs - x0) / max(x1 - x0, 1e-9)
            worst = max(worst, float(np.abs(z0 + (z1 - z0) * along - sampler(xs, xs)).max()))
        self.assertLess(worst, 0.08, f"the barrier strays {worst:.3f} m from the ground")

    def test_an_awning_hangs_off_the_facade(self):
        """Drawn from the ground it is a solid block against the wall, which is
        worse than leaving it out."""
        from src.barriers import AREA_STYLES, _extrude_rings

        ring = np.array([[0.0, 0.0], [6.0, 0.0], [6.0, 1.4], [0.0, 1.4]])
        style = AREA_STYLES[("gebouwinstallatie", "luifel")]
        vertices, triangles, _uv = _extrude_rings([ring], lambda x, y: np.full(len(x), 3.0), style)

        self.assertGreater(
            float(vertices[:, 2].min()) - 3.0, 2.0,
            "the awning is sitting on the pavement",
        )
        # Its own thickness, not its thickness plus the ground embed. Burying a
        # 12 cm awning by 15 cm more than doubles it and hangs it too low.
        thickness = float(vertices[:, 2].max() - vertices[:, 2].min())
        self.assertAlmostEqual(thickness, style.height_m, places=6)
        # Floating, so it needs a floor as well as a lid.
        boundary, nonmanifold = self._closed(vertices, triangles)
        self.assertEqual(boundary, 0, "the awning has no underside")
        self.assertEqual(nonmanifold, 0)

    def test_a_wall_polygon_follows_the_ground_under_it(self):
        """One height for a whole outline fails where these objects live: a quay
        wall runs along a canal bank, and a single median buried one end by
        0.65 m on a test surface."""
        from src.barriers import AREA_STYLES, _extrude_rings

        ring = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 0.4], [0.0, 0.4]])
        style = AREA_STYLES[("scheiding_vlak", "kademuur")]
        sampler = self._slope(0.05)
        vertices, _, _uv = _extrude_rings([ring], sampler, style)

        below = vertices[:, 2] - sampler(vertices[:, 0], vertices[:, 1])
        self.assertLess(
            float(-below.min()), 0.30,
            f"a corner is {-below.min():.2f} m underground",
        )
        self.assertGreater(
            float(vertices[:, 2].max() - vertices[:, 2].min()), 1.9,
            "the wall came out level across a two-metre rise",
        )

    def test_every_furniture_kind_has_a_shape(self):
        """A type that reaches the export with no proxy is an invisible object
        that still costs a fetch. A type with no *name* is worse."""
        import re

        from src.furniture import KIND_NAMES, WANTED

        from src.facade import FURNITURE_PATCHES
        from src.furniture import MOUNTED_KINDS

        source = (REPO_ROOT / "blender" / "process.py").read_text()
        namespace = {"np": np}
        for name in ("_box", "_bar", "_along", "_bicycle", "_figure", "_ring_solid",
                     "_furniture_pieces"):
            body = re.search(rf"\ndef {name}\(.*?\n(?=\ndef )", source, re.S)
            self.assertIsNotNone(body, f"{name} moved")
            exec(body.group(0), namespace)  # noqa: S102 - our own source, in a test

        uv = {n: np.array([0.5, 0.5]) for n, *_rest in FURNITURE_PATCHES}
        for kind in sorted(KIND_NAMES):
            pieces = namespace["_furniture_pieces"](kind, 0.0, 0.0, 0.0, 0.3, uv, {})
            self.assertTrue(pieces, f"{KIND_NAMES[kind]} has no proxy shape")
            corners = np.vstack([p[0][0] for p in pieces])
            if kind in MOUNTED_KINDS:
                # Hung on a facade: off the ground, and below the gutter.
                self.assertGreater(float(corners[:, 2].min()), 3.0, KIND_NAMES[kind])
                self.assertLess(float(corners[:, 2].max()), 6.0, KIND_NAMES[kind])
                continue
            self.assertAlmostEqual(
                float(corners[:, 2].min()), 0.0, places=6,
                msg=f"{KIND_NAMES[kind]} does not stand on the ground",
            )
            self.assertLess(
                float(corners[:, 2].max()), 12.0,
                f"{KIND_NAMES[kind]} is {corners[:, 2].max():.0f} m tall",
            )

        # Every mapped BGT type lands on a kind that has a name.
        for collection, mapping in WANTED.items():
            for plus_type, kind in mapping.items():
                self.assertIn(kind, KIND_NAMES, f"{collection}/{plus_type}")

    def test_an_unmapped_type_draws_nothing(self):
        """The BGT is full of "niet-bgt". Drawing something specific for
        "unknown" is how a model ends up with seventy identical sheds."""
        import re

        from src.facade import FURNITURE_PATCHES

        source = (REPO_ROOT / "blender" / "process.py").read_text()
        namespace = {"np": np}
        for name in ("_box", "_bar", "_along", "_bicycle", "_figure", "_ring_solid",
                     "_furniture_pieces"):
            body = re.search(rf"\ndef {name}\(.*?\n(?=\ndef )", source, re.S)
            exec(body.group(0), namespace)  # noqa: S102 - our own source, in a test

        uv = {n: np.array([0.5, 0.5]) for n, *_rest in FURNITURE_PATCHES}
        self.assertEqual(namespace["_furniture_pieces"](99, 0, 0, 0, 0, uv, {}), [])

    def test_the_atlas_has_a_patch_for_every_material_in_use(self):
        """The Blender stage addresses the atlas by name through the scene file.
        A style naming a patch that is not there would take the fallback UV and
        paint a hedge in dark metal."""
        from src.barriers import AREA_STYLES, LINE_STYLES
        from src.facade import FURNITURE_PATCHES, furniture_uv

        available = {name for name, *_rest in FURNITURE_PATCHES}
        for style in (*LINE_STYLES.values(), *AREA_STYLES.values()):
            self.assertIn(style.material, available, style.name)
            u, v = furniture_uv(style.material)
            self.assertTrue(0.0 < u < 1.0 and 0.0 < v < 1.0)

    def test_every_patch_name_reads_its_own_colour(self):
        """Read back through the UV the way Blender reads an image -- V up
        from the bottom row -- each name lands on its own colour. Counted from
        the top, metal read hedge: the green canopy roof at Utrecht Centraal."""
        from PIL import Image

        from src.facade import FURNITURE_PATCHES, furniture_uv, generate_furniture_texture

        with tempfile.TemporaryDirectory() as tmp:
            image = np.asarray(Image.open(generate_furniture_texture(Path(tmp))), dtype=float)
        height, width = image.shape[:2]
        for name, colour, *_rest in FURNITURE_PATCHES:
            u, v = furniture_uv(name)
            row = height - 1 - int(v * height)
            column = int(u * width)
            # The patch's average around that point: one pixel is grain.
            pixel = image[row - 12:row + 12, column - 12:column + 12].reshape(-1, 3).mean(0)
            self.assertLess(np.abs(pixel - np.asarray(colour)).max(), 25, name)
            others = [c for n, c, *_r in FURNITURE_PATCHES if n != name]
            nearest = min(others, key=lambda c: np.abs(pixel - np.asarray(c)).sum())
            self.assertLess(
                np.abs(pixel - np.asarray(colour)).sum(),
                np.abs(pixel - np.asarray(nearest)).sum(), name,
            )

    def test_blenders_fallback_atlas_table_matches(self):
        """process.py keeps its own copy of the table for an older scene file."""
        from src.facade import FURNITURE_PATCHES, furniture_uv

        source = (Path(__file__).resolve().parents[1] / "blender" / "process.py").read_text()
        for name, *_rest in FURNITURE_PATCHES:
            u, v = furniture_uv(name)
            self.assertIn(f'("{name}", ({u:g}, {v:g}))', source, name)

    def test_a_wall_on_a_bank_does_not_bury_itself(self):
        """A wall has width, and the mitre at a corner widens it further -- up
        to two and a half times the half-thickness, which on a half-metre quay
        wall is half a metre sideways.

        That is nothing on a pavement and a lot on a canal bank, which is
        exactly where quay walls are. Sampling the ground along the centreline
        and building the corners from it put a wall 0.96 m underground on a
        real run.
        """
        from src.barriers import EMBED_M, LINE_STYLES, _sweep_line

        # A bank: flat on one side, dropping steeply on the other.
        def bank(x, y):
            y = np.asarray(y, dtype=float)
            return np.clip(y, 0.0, 3.0) - 3.0

        style = LINE_STYLES[("scheiding_lijn", "kademuur")]
        # Along the top of the bank, with a corner to engage the mitre.
        line = np.array([[0.0, 3.0], [20.0, 3.0], [26.0, 9.0]])
        vertices, _, _uv = _sweep_line(line, bank, style)

        # The four rails are stacked in order: left-low, left-high, right-high,
        # right-low. Only the two low ones are meant to touch the ground.
        n = len(line)
        base = np.concatenate([vertices[:n], vertices[3 * n : 4 * n]])
        offset = base[:, 2] - bank(base[:, 0], base[:, 1])
        self.assertGreaterEqual(
            float(offset.min()), -(EMBED_M + 0.05),
            f"a corner is {-offset.min():.2f} m underground, against a "
            f"{EMBED_M:.2f} m embed",
        )
        # And not floating either, which is the same mistake the other way up:
        # sampling the middle and building the corners from it lifts the low
        # side clear of the bank instead of burying the high one.
        self.assertLessEqual(
            float(offset.max()), 0.0,
            f"a corner floats {offset.max():.2f} m above the bank",
        )
        # The top is level across the width and taken from the higher side, so
        # the wall is never shorter than it claims on either bank.
        top = vertices[n : 2 * n, 2]
        higher = np.maximum(
            bank(vertices[:n, 0], vertices[:n, 1]),
            bank(vertices[3 * n : 4 * n, 0], vertices[3 * n : 4 * n, 1]),
        )
        self.assertGreaterEqual(
            float((top - higher).min()), style.height_m - 1e-6,
            f"the wall is only {(top - higher).min():.2f} m tall on its high "
            f"side, against {style.height_m:.2f} m asked for",
        )

    def test_a_wall_is_cut_at_the_edge_of_the_area(self):
        """A quay wall follows its canal, and the canal does not stop at the
        bbox. Keeping any polygon whose middle was inside took the model 227 m
        past its own terrain."""
        from src.barriers import AREA_STYLES, _extrude_rings, _prepare_rings
        from src.geo import BBox

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        # A wall running from inside the area to 200 m north of it.
        # Centre inside the area, reaching 200 m past it: exactly the shape a
        # centre test waves through.
        ring = np.array([[49.0, -50.0], [51.0, -50.0], [51.0, 200.0], [49.0, 200.0]])
        self.assertTrue(
            bbox.ymin <= ring[:, 1].mean() <= bbox.ymax,
            "the fixture's centre is outside, so a centre test would catch it",
        )

        rings = _prepare_rings([ring], bbox)
        self.assertEqual(len(rings), 1, "the wall was dropped rather than cut")
        vertices, _, _uv = _extrude_rings(
            rings, lambda x, y: np.zeros(len(x)),
            AREA_STYLES[("scheiding_vlak", "kademuur")],
        )
        self.assertLessEqual(
            float(vertices[:, 1].max()), bbox.ymax + 1e-6,
            f"the wall reaches {vertices[:, 1].max():.0f} m into a "
            f"{bbox.ymax:.0f} m area",
        )

    def test_a_long_wall_follows_the_ground_between_its_corners(self):
        """A survey draws a thirty-metre wall as a four-vertex rectangle.

        Sampling the ground only at those corners leaves the base a straight
        chord over whatever the ground does in between: measured over the
        Gelderland square, one ring edge in five departed from its chord by
        more than the fifteen-centimetre embed and the worst by 3.9 m. The
        swept lines had always been cut up before sampling; polygons were the
        ones left out.
        """
        from src.barriers import AREA_STYLES, EMBED_M, _extrude_rings

        def hummocky(x, y):
            x = np.asarray(x, dtype=float)
            return 1.5 * np.sin(x / 5.0)

        # A 40 m wall, four corners, over ground that rolls underneath it.
        ring = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 0.5], [0.0, 0.5]])
        style = AREA_STYLES[("scheiding_vlak", "muur")]

        coarse, _, _uv = _extrude_rings([ring], hummocky, style, step_m=0.0)
        fine, _, _uv = _extrude_rings([ring], hummocky, style, step_m=1.0)

        def worst_float(vertices):
            """How far the base *surface* rises above the ground.

            Measured along the edges, not at the vertices: the whole fault is
            that the base is a straight chord between two corners that are
            themselves correct, so a vertex sample cannot see it.
            """
            half = len(vertices) // 2
            base = vertices[:half]
            worst = -np.inf
            for start, end in zip(base, np.roll(base, -1, axis=0)):
                t = np.linspace(0, 1, 60)[:, None]
                along = start + (end - start) * t
                gap = along[:, 2] - hummocky(along[:, 0], along[:, 1])
                worst = max(worst, float(gap.max()))
            return worst

        self.assertGreater(
            worst_float(coarse), 0.5,
            "the fixture's ground is too flat to show the difference",
        )
        self.assertLessEqual(
            worst_float(fine), 0.0,
            f"the wall still floats {worst_float(fine):.2f} m above the ground",
        )
        gap = fine[:, 2] - hummocky(fine[:, 0], fine[:, 1])
        self.assertGreaterEqual(
            float(gap.min()), -(EMBED_M + 1e-6),
            f"and buries itself {-gap.min():.2f} m at the worst corner",
        )

    @staticmethod
    def _winding_faults(triangles, open_bottom=0):
        """Directed edges used twice: two neighbouring faces wound against
        each other, one of them inside out."""
        from collections import Counter

        edges = Counter()
        for a, b, c in np.asarray(triangles).tolist():
            for p, q in ((a, b), (b, c), (c, a)):
                edges[(p, q)] += 1
        return sum(1 for count in edges.values() if count > 1)

    @staticmethod
    def _quads(triangles):
        """How many faces the Blender stage joins back into quads."""
        t = np.asarray(triangles).tolist()
        quads, i = 0, 0
        while i < len(t):
            if i + 1 < len(t) and t[i][0] == t[i + 1][0] and t[i][2] == t[i + 1][1]:
                quads += 1
                i += 2
            else:
                i += 1
        return quads

    def test_a_wall_faces_out_whichever_way_the_survey_drew_it(self):
        """A wall drawn clockwise came out inside out: black in the viewport."""
        from src.barriers import AREA_STYLES, LINE_STYLES, _extrude_rings, _sweep_line

        flat = lambda x, y: np.zeros(len(np.atleast_1d(x)))  # noqa: E731
        ring = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 0.6], [0.0, 0.6]])
        for style in (AREA_STYLES[("scheiding_vlak", "muur")],
                      AREA_STYLES[("gebouwinstallatie", "luifel")]):
            for drawn in (ring, ring[::-1]):
                vertices, triangles, _ = _extrude_rings([drawn], flat, style)
                self.assertEqual(self._winding_faults(triangles), 0, style.name)
                # Outward: the side facing -y has its normal pointing -y.
                for a, b, c in triangles:
                    normal = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
                    centre = (vertices[a] + vertices[b] + vertices[c]) / 3
                    if abs(normal[2]) < 1e-9 and centre[1] < 1e-6:
                        self.assertLess(normal[1], 0.0, style.name)
        # And a swept wall's ends face away from it, not into it.
        vertices, triangles, _ = _sweep_line(
            np.array([[0.0, 0.0], [10.0, 0.0]]), flat, LINE_STYLES[("scheiding_lijn", "muur")]
        )
        self.assertEqual(self._winding_faults(triangles), 0)
        for a, b, c in triangles:
            normal = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
            centre = (vertices[a] + vertices[b] + vertices[c]) / 3
            if abs(normal[0]) > 1e-9:
                self.assertEqual(np.sign(normal[0]), np.sign(centre[0] - 5.0))

    def test_a_flat_piece_keeps_only_its_corners(self):
        """An awning cut every metre was a hundred triangles holding a flat
        plate flat: 26,580 of them over Hoek van Holland."""
        from src.barriers import AREA_STYLES, _extrude_rings

        bumpy = lambda x, y: 0.3 * np.sin(np.asarray(x, dtype=float))  # noqa: E731
        ring = np.array([[0.0, 0.0], [12.0, 0.0], [12.0, 1.5], [0.0, 1.5]])
        _, triangles, _ = _extrude_rings(
            [ring], bumpy, AREA_STYLES[("gebouwinstallatie", "luifel")], step_m=1.0
        )
        self.assertEqual(len(triangles), 12)            # a box
        self.assertEqual(self._quads(triangles), 6)

    def test_a_small_wall_in_rd_keeps_every_corner(self):
        """Corners were matched with numpy's relative tolerance: metres at
        RD coordinates. A wall under a metre across lost every corner but one
        and came out as a point; a fence lost the corners it turned at."""
        from src.barriers import AREA_STYLES, _drape_points, _extrude_rings

        flat = lambda x, y: np.zeros(len(np.atleast_1d(x)))  # noqa: E731
        ring = np.array([[0.15, 0.64], [0.04, 0.3], [0.0, 0.18], [0.57, 0.0], [0.61, 0.12],
                         [0.72, 0.45], [0.76, 0.57], [0.18, 0.76]]) + [135606.7, 456165.2]
        vertices, triangles, _ = _extrude_rings(
            [ring], flat, AREA_STYLES[("scheiding_vlak", "muur")], step_m=1.0
        )
        self.assertEqual(len(vertices), 2 * len(ring))
        self.assertEqual(self._winding_faults(triangles), 0)
        fence = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 2.5], [6.0, 2.5]]) + [135606.7, 456165.2]
        kept, _ = _drape_points(fence, flat, 2.0, 0.05)
        for corner in fence:
            self.assertTrue(np.any(np.all(np.abs(kept - corner) < 1e-6, axis=1)), corner)

    def test_a_wall_on_flat_ground_keeps_only_its_corners(self):
        from src.barriers import AREA_STYLES, _extrude_rings

        flat = lambda x, y: np.zeros(len(np.atleast_1d(x)))  # noqa: E731
        ring = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 0.5], [0.0, 0.5]])
        vertices, _, _ = _extrude_rings(
            [ring], flat, AREA_STYLES[("scheiding_vlak", "muur")], step_m=1.0
        )
        self.assertEqual(len(vertices), 8)

    def test_the_top_of_a_wall_is_a_ladder_not_a_fan(self):
        """The two long sides of a wall drawn with different vertices: earcut
        joined one corner to every vertex along the far side, a fan of
        slivers. As a ladder, every rung meets both sides and the top is
        quads."""
        from src.barriers import AREA_STYLES, _extrude_rings

        flat = lambda x, y: np.zeros(len(np.atleast_1d(x)))  # noqa: E731
        ring = np.array([
            [0.0, 0.0], [7.0, 0.0], [13.0, 0.02], [21.0, 0.0], [30.0, 0.0],
            [30.0, 0.6], [22.0, 0.62], [9.0, 0.6], [0.0, 0.6],
        ])
        vertices, triangles, _ = _extrude_rings(
            [ring], flat, AREA_STYLES[("scheiding_vlak", "muur")], step_m=0.0
        )
        top = [t for t in triangles if np.allclose(vertices[t][:, 2], vertices[:, 2].max())]
        self.assertEqual(self._winding_faults(triangles), 0)
        self.assertEqual(self._quads(top) * 2, len(top), "a triangle left in the top")
        # No sliver: every rung is short, so no top triangle has an edge much
        # longer than the longest rung is wide.
        for t in top:
            p = vertices[t][:, :2]
            u, w = p[1] - p[0], p[2] - p[0]
            area = 0.5 * abs(u[0] * w[1] - u[1] * w[0])
            longest = max(np.linalg.norm(p[i] - p[(i + 1) % 3]) for i in range(3))
            self.assertGreater(2 * area / longest, 0.3, "a sliver across the top")
        # Each side's vertex got a partner, and the sides carry them too: the
        # vertices all sit on the outline, none hangs in the middle.
        self.assertTrue(np.all(np.isin(np.round(vertices[:, 1], 2), [0.0, 0.02, 0.6, 0.62])
                               | (np.abs(vertices[:, 1] - 0.3) > 0.25)))

    def test_a_canopy_takes_its_roof_from_the_surface_model(self):
        """Utrecht Centraal: the platform roof stood at a bicycle shelter's
        2.6 m. The surface model sees the roof."""
        from src.barriers import AREA_STYLES, _extrude_rings, _measured_top

        ground = lambda x, y: np.full(len(np.atleast_1d(x)), 4.0)  # noqa: E731
        ring = np.array([[0.0, 0.0], [120.0, 0.0], [120.0, 14.0], [0.0, 14.0]])

        def roof(x, y):          # the roof at 12.5 m NAP, ground at the edges
            x = np.atleast_1d(np.asarray(x, dtype=float))
            y = np.atleast_1d(np.asarray(y, dtype=float))
            inside = (x > 0.5) & (x < 119.5) & (y > 0.5) & (y < 13.5)
            return np.where(inside, 12.5, 4.0)

        top = _measured_top([ring], ground, roof)
        self.assertAlmostEqual(top, 12.5)
        style = AREA_STYLES[("overigbouwwerk", "overkapping")]
        vertices, triangles, _ = _extrude_rings([ring], ground, style, top_z=top)
        self.assertAlmostEqual(float(vertices[:, 2].max()), 12.5)
        self.assertAlmostEqual(float(vertices[:, 2].min()), 12.5 - style.height_m)
        self.assertEqual(self._winding_faults(triangles), 0)

        # Glass the survey saw through: the lift, not the platform.
        self.assertIsNone(_measured_top([ring], ground, ground))

    def test_blender_joins_a_wall_back_into_quads(self):
        """Every side and rung comes out of the barriers stage as a pair of
        triangles; the Blender stage puts the quad back."""
        from src.barriers import AREA_STYLES, _extrude_rings

        faces = _process_namespace({"_barrier_faces"})["_barrier_faces"]
        flat = lambda x, y: np.zeros(len(np.atleast_1d(x)))  # noqa: E731
        ring = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 0.6], [12.0, 0.62], [0.0, 0.6]])
        vertices, triangles, _ = _extrude_rings(
            [ring], flat, AREA_STYLES[("scheiding_vlak", "muur")], step_m=0.0
        )
        loops, sizes = faces(triangles)
        self.assertEqual(int(sizes.sum()), len(loops))
        self.assertTrue(np.all(sizes == 4), sizes.tolist())
        # Each quad flat and the right way round: its corners in order, with
        # the same normal as the two triangles it was made from.
        start = 0
        for size in sizes:
            quad = vertices[loops[start:start + size]]
            normal = np.cross(quad[1] - quad[0], quad[2] - quad[0])
            other = np.cross(quad[2] - quad[0], quad[3] - quad[0])
            self.assertGreater(float(np.dot(normal, other)), 0.0)
            start += size

    def test_a_roof_on_two_levels_follows_the_survey(self):
        """Utrecht Centraal's platform roof is one outline over a hall roof at
        25 m and platform roofs at 8: laid flat at the median, half of it was
        metres off. Draped, each part is at its own height, and it is still a
        closed slab."""
        from src.barriers import AREA_STYLES, _draped_roof, _oriented

        ground = lambda x, y: np.full(len(np.atleast_1d(x)), 4.0)  # noqa: E731

        def roof(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            return np.where(x < 60.0, 25.0, 8.0)

        ring = np.array([[0.0, 0.0], [120.0, 0.0], [120.0, 40.0], [0.0, 40.0]])
        style = AREA_STYLES[("overigbouwwerk", "overkapping")]
        vertices, triangles, _ = _draped_roof(_oriented([ring]), ground, roof, style)
        self.assertEqual(self._winding_faults(triangles), 0)
        top = vertices[len(vertices) // 2:]
        west, east = top[top[:, 0] < 50.0], top[top[:, 0] > 70.0]
        self.assertTrue(np.allclose(west[:, 2], 25.0))
        self.assertTrue(np.allclose(east[:, 2], 8.0))
        # One roof the survey sees at one height stays one flat slab.
        flat = lambda x, y: np.full(len(np.atleast_1d(x)), 8.0)  # noqa: E731
        self.assertIsNone(_draped_roof(_oriented([ring]), ground, flat, style))

    def test_a_slot_down_a_roof_is_bridged(self):
        """Two platform roofs at Utrecht Centraal have a slot down their
        middle, where the survey sees the platform 4 m under the roof. Their
        readings spread like a roof on two levels, and draped on them each
        came out crumpled foil; laid flat at their median, a roof that is
        mostly slot sat down in it. Bridged, each is one flat roof at its
        top."""
        from src.barriers import AREA_STYLES, _draped_roof, _measured_top, _oriented

        ground = lambda x, y: np.full(len(np.atleast_1d(x)), 3.0)  # noqa: E731
        ring = np.array([[0.0, 0.0], [110.0, 0.0], [110.0, 10.0], [0.0, 10.0]])

        def roof(x, y):          # the roof at 9.4 m NAP, a 6 m slot down it
            y = np.atleast_1d(np.asarray(y, dtype=float))
            return np.where(np.abs(y - 5.0) < 3.0, 5.5, 9.4)

        style = AREA_STYLES[("overigbouwwerk", "overkapping")]
        self.assertIsNone(_draped_roof(_oriented([ring]), ground, roof, style))
        self.assertAlmostEqual(_measured_top([ring], ground, roof), 9.4)

        # A step wider than the slots it bridges is two roofs, and stays.
        def two(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            return np.where(x < 40.0, 9.4, 5.5)

        vertices, _, _ = _draped_roof(_oriented([ring]), ground, two, style)
        top = vertices[len(vertices) // 2:]
        self.assertTrue(np.allclose(top[top[:, 0] < 35.0, 2], 9.4))
        self.assertTrue(np.allclose(top[top[:, 0] > 45.0, 2], 5.5))

        # A dip open on one side is no slot: an awning three metres deep,
        # the building it hangs off read along its back edge, stays an
        # awning. Closed over, it went up to the building's roof.
        awning = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 3.0], [0.0, 3.0]])

        def backed(x, y):
            y = np.atleast_1d(np.asarray(y, dtype=float))
            return np.where(y >= 2.0, 21.0, 6.3)

        self.assertAlmostEqual(_measured_top([awning], ground, backed), 6.3)

    def test_a_canopy_stops_where_a_building_roofs_it(self):
        """The station roof's outline runs over the station hall, whose own
        roof the survey reads at the same height: both drawn, they flicker.
        The building is cut out of the canopy."""
        from src.barriers import _footprint_lookup, _off_buildings

        hall = types_namespace(roof_tris=np.array([
            [[40.0, 0.0, 20.0], [80.0, 0.0, 20.0], [80.0, 40.0, 20.0]],
            [[40.0, 0.0, 20.0], [80.0, 40.0, 20.0], [40.0, 40.0, 20.0]],
        ]))
        lookup = _footprint_lookup(types_namespace(buildings=[hall]))
        ring = np.array([[0.0, 0.0], [120.0, 0.0], [120.0, 40.0], [0.0, 40.0], [0.0, 0.0]])
        pieces = _off_buildings([ring], lookup)
        areas = sorted(
            0.5 * abs(np.dot(r[0][:, 0], np.roll(r[0][:, 1], -1))
                      - np.dot(r[0][:, 1], np.roll(r[0][:, 0], -1)))
            for r in pieces
        )
        self.assertEqual(len(pieces), 2)
        self.assertAlmostEqual(sum(areas), 120 * 40 - 40 * 40, delta=20.0)
        self.assertIsNone(_footprint_lookup(None))

    def test_the_pipeline_hands_the_barriers_the_surface_model(self):
        source = (Path(__file__).resolve().parents[1] / "pipeline.py").read_text()
        start = source.index("barriers = build_barriers(")
        self.assertIn("surface_at=", source[start:start + 1400])
        self.assertIn("buildings=buildings", source[start:start + 1400])

    def test_an_awning_clears_the_ground_at_every_corner(self):
        """An awning is flat, and its footprint can straddle a slope. Taking
        the median ground looks like the fair choice and is not: it left one
        half buried by 1.43 m on the Gelderland square. Too high at one end is
        a thing nobody notices; underground is not."""
        from src.barriers import AREA_STYLES, _extrude_rings

        # Steep enough that the median really does bury the high end: the
        # footprint has to span more than twice the lift, or the two rules
        # agree and the fixture proves nothing.
        def slope(x, y):
            return np.asarray(x, dtype=float) * 0.8

        ring = np.array([[0.0, 0.0], [8.0, 0.0], [8.0, 2.0], [0.0, 2.0]])
        style = AREA_STYLES[("gebouwinstallatie", "luifel")]
        vertices, _, _uv = _extrude_rings([ring], slope, style, step_m=1.0)

        above = vertices[:, 2] - slope(vertices[:, 0], vertices[:, 1])
        self.assertGreater(
            float(above.min()), 0.0,
            f"the awning is {-above.min():.2f} m underground at its low end",
        )
        # Still flat: an awning that ripples with the pavement is worse than
        # one that does not.
        self.assertLess(
            float(vertices[:, 2].max() - vertices[:, 2].min()),
            style.height_m + 1e-6,
            "the awning follows the slope instead of hanging level",
        )

    def test_a_fence_is_mostly_holes(self):
        """Drawn as a solid slab a railing is a hoarding, and a fence and a
        hedge come out the same object."""
        import tempfile

        from PIL import Image

        from src.facade import generate_fence_texture

        with tempfile.TemporaryDirectory() as folder:
            path = generate_fence_texture(Path(folder), size_px=128)
            image = Image.open(path)
            self.assertEqual(image.mode, "RGBA", "the fence has no alpha at all")
            alpha = np.asarray(image)[:, :, 3]

        open_fraction = float((alpha <= 127).mean())
        self.assertGreater(open_fraction, 0.4, "the fence is nearly solid")
        self.assertLess(open_fraction, 0.85, "the fence is nearly nothing")
        # Uprights: a row across the middle alternates between bar and gap
        # several times, which a plain slab or a plain hole does not.
        middle = alpha[int(len(alpha) * 0.3)] > 127
        crossings = int(np.count_nonzero(np.diff(middle.astype(np.int8))))
        self.assertGreaterEqual(
            crossings, 6, f"only {crossings} bar edges across the tile",
        )

    def test_only_the_fences_are_see_through(self):
        """A wall is not. Nor is a quay wall, a noise barrier or a hedge."""
        from src.barriers import AREA_STYLES, LINE_STYLES

        by_name = {
            style.name: style
            for style in (*LINE_STYLES.values(), *AREA_STYLES.values())
        }
        self.assertTrue(by_name["fence"].see_through)
        for solid in ("wall", "quay_wall", "noise_barrier", "hedge", "awning"):
            self.assertFalse(
                by_name[solid].see_through, f"{solid} should not be see-through"
            )

    def test_the_fence_texture_tiles_along_the_run(self):
        """Stretched instead of tiled, a four-hundred-metre fence gets eight
        uprights. Up the height it must not tile: one fence is one texture, top
        rail to bottom rail, or most fences simply have no top."""
        from src.barriers import LINE_STYLES, _sweep_line

        style = LINE_STYLES[("scheiding_lijn", "hek")]
        flat = lambda x, y: np.zeros(len(np.atleast_1d(x)))

        short = np.array([[0.0, 0.0], [10.0, 0.0]])
        long = np.array([[0.0, 0.0], [200.0, 0.0]])
        _, _, short_uv = _sweep_line(short, flat, style)
        _, _, long_uv = _sweep_line(long, flat, style)

        self.assertAlmostEqual(float(short_uv[:, 0].max()), 10.0, delta=0.5)
        self.assertAlmostEqual(float(long_uv[:, 0].max()), 200.0, delta=0.5)
        for uv in (short_uv, long_uv):
            self.assertAlmostEqual(float(uv[:, 1].min()), 0.0, places=6)
            self.assertAlmostEqual(float(uv[:, 1].max()), 1.0, places=6)

    def test_the_settings_reach_the_config(self):
        from src.config import DEFAULTS

        self.assertTrue(DEFAULTS["barriers"]["enabled"])
        self.assertEqual(DEFAULTS["barriers"]["fence_tile_m"], 2.5)
        self.assertEqual(DEFAULTS["barriers"]["drape_tolerance_m"], 0.05)
        self.assertEqual(DEFAULTS["furniture"]["flagpole_height_m"], 7.0)

    def test_a_height_override_reaches_the_geometry(self):
        """The heights are an assumption. Putting them in the config is the
        whole point, so the config has to actually win."""
        from src.barriers import LINE_STYLES, BarrierStyle

        style = LINE_STYLES[("scheiding_lijn", "geluidsscherm")]
        override = BarrierStyle(style.name, 6.0, style.thickness_m,
                                style.material, style.lift_m)
        self.assertNotEqual(override.height_m, style.height_m)
        self.assertEqual(override.name, "noise_barrier")


class TestUIServer(unittest.TestCase):
    """The UI writes a config and shells out to pipeline.py, so the translation
    from form fields to config is the part worth pinning down."""

    def setUp(self):
        sys.path.insert(0, str(REPO_ROOT / "ui"))
        import server

        self.server = server

    def test_an_area_carries_the_settings_it_was_built_with(self):
        """Opnieuw bouwen puts the area back on the map with its style and
        detail. A model from before build records is known by what work/
        says: the page's own runs leave work/<name>/ui_config.json, a
        command-line run only the style in its scene. A folder with no model
        in it is the start of one, and is not listed."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a", "b", "c"):
                (root / "output" / name).mkdir(parents=True)
                (root / "output" / name / "metadata.json").write_text("{}")
            (root / "work" / "a").mkdir(parents=True)
            (root / "work" / "a" / "ui_config.json").write_text(json.dumps(
                {"style": "survey", "detail": "high", "export": {"collision": True}}))
            (root / "work" / "b").mkdir(parents=True)
            (root / "work" / "b" / "scene.json").write_text(json.dumps({"style": "layered"}))
            (root / "output" / "half").mkdir(parents=True)
            (root / "output" / "half" / "aerial.png").write_bytes(b"")
            with mock.patch.object(self.server, "REPO_ROOT", root):
                by_name = {a["name"]: a["settings"] for a in self.server.list_areas()}
        self.assertEqual(by_name["a"], {"style": "survey", "detail": "high", "collision": True})
        self.assertEqual(by_name["b"], {"style": "layered"})
        self.assertEqual(by_name["c"], {})
        self.assertNotIn("half", by_name)

    def test_a_reopened_page_finds_the_running_build(self):
        job = self.server.Job("j1", "somewhere", {}, 60.0)
        job.status = "running"
        job.log("Step 3/15  buildings")
        self.server.register(job)
        try:
            listed = {j["id"]: j for j in self.server.list_jobs()}
        finally:
            with self.server.JOBS_LOCK:
                self.server.JOBS.pop("j1", None)
                self.server.JOBS_ORDER.remove("j1")
        self.assertEqual(listed["j1"]["name"], "somewhere")
        self.assertEqual(listed["j1"]["step"], 3)
        self.assertNotIn("lines", listed["j1"], "the job list should not carry whole logs")

    def test_form_payload_becomes_a_loadable_config(self):
        payload = {
            "name": "somewhere",
            "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
            "size_px": 2048,
            "terrain_grid_m": 4.0,
            "facade_variants": 4,
            "clip_mode": "intersect",
        }
        config = self.server.build_config(payload)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            loaded = load_config(path)

        self.assertEqual(loaded.name, "somewhere")
        self.assertEqual(loaded.bbox.width, 1000.0)
        self.assertEqual(loaded.aerial["size_px"], 2048)
        self.assertEqual(loaded.terrain["grid_m"], 4.0)
        self.assertEqual(loaded.facade["variants"], 4)
        self.assertEqual(loaded.buildings["clip_mode"], "intersect")

    def test_the_ground_layout_choice_reaches_the_build_and_comes_back(self):
        """The form's Grondindeling: Raster or Ribbenkast, so the two can be
        built side by side and the card says which is which."""
        payload = {
            "name": "somewhere",
            "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 136500, "ymax": 455500},
            "style": "layered",
            "mesher": "ribcage",
        }
        config = self.server.build_config(payload)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            self.assertEqual(load_config(path).layered["mesher"], "ribcage")
        self.assertNotIn("layered", self.server.build_config({**payload, "mesher": None}))
        html = (REPO_ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn('name="mesher" value="ribcage"', html)
        self.assertIn('setRadio("mesher"', html)

    def test_defaults_apply_when_the_form_omits_fields(self):
        config = self.server.build_config(
            {
                "name": "bare",
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
            }
        )
        self.assertEqual(config["detail"], "standard")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            loaded = load_config(path)
        # Standard: 25 cm a pixel over a kilometre, a 2 m ground grid.
        self.assertEqual(loaded.aerial["size_px"], 4000)
        self.assertEqual(loaded.terrain["grid_m"], 2.0)
        self.assertEqual(loaded.terrain["ahn_model"], "DTM")
        self.assertEqual(loaded.buildings["lod"], "2.2")

    def test_the_collision_toggle_reaches_a_loadable_config(self):
        """The checkbox has to survive the whole trip: form payload, config
        file, `load_config`, and on into scene.json."""
        payload = {
            "name": "sim",
            "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
            "collision": True,
            "collision_tree_crowns": False,
            "collision_thickness_m": 0.45,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(self.server.build_config(payload)))
            loaded = load_config(path)
        self.assertTrue(loaded.export["collision"])
        self.assertFalse(loaded.export["collision_tree_crowns"])
        self.assertEqual(loaded.barriers["collision_thickness_m"], 0.45)

    def test_the_facade_variety_picker_reaches_the_config(self):
        """The form asks how many buildings may share a wall, because that is
        the question someone can answer; how many textures that costs depends
        on what is in the area."""
        payload = {
            "name": "street",
            "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
            "facade_variants": 5,
            "facade_buildings_per_look": 40,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(self.server.build_config(payload)))
            loaded = load_config(path)
        self.assertEqual(loaded.facade["buildings_per_look"], 40)
        self.assertEqual(loaded.facade["looks_per_era"], 12)
        self.assertEqual(loaded.facade["variants"], 5)

    def test_turning_the_variety_off_reaches_the_config(self):
        """The one choice a budget-shaped control could silently overrule."""
        config = self.server.build_config(
            {
                "name": "flat",
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
                "facade_buildings_per_look": 0,
            }
        )
        self.assertEqual(config["facade"]["looks_per_era"], 1)

    def test_the_older_form_field_still_works(self):
        config = self.server.build_config(
            {
                "name": "old",
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
                "facade_looks_per_era": 3,
            }
        )
        self.assertEqual(config["facade"]["looks_per_era"], 3)

    def test_the_deshadow_toggle_reaches_the_config(self):
        for asked, expect in ((True, 1.0), (False, 0.0)):
            config = self.server.build_config({
                "name": "sun",
                "bbox": {"xmin": 136000, "ymin": 455000,
                         "xmax": 137000, "ymax": 456000},
                "deshadow": 1.0 if asked else 0,
            })
            self.assertEqual(config["aerial"]["deshadow"], expect)

    def test_deshadowing_is_on_when_the_form_says_nothing(self):
        config = self.server.build_config({
            "name": "bare",
            "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            loaded = load_config(path)
        self.assertEqual(loaded.aerial["deshadow"], 1.0)
        self.assertEqual(loaded.trees["ground_shade"], 0.35)

    def test_collision_is_off_when_the_form_does_not_ask(self):
        config = self.server.build_config(
            {
                "name": "bare",
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
            }
        )
        self.assertFalse(config["export"]["collision"])
        loaded = self._load(config)
        self.assertTrue(loaded.export["collision_tree_crowns"])
        self.assertEqual(loaded.barriers["collision_thickness_m"], 0.30)

    def _load(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            return load_config(path)

    def test_a_detail_level_sets_photo_ground_and_walls(self):
        from src.config import DETAIL_PRESETS

        for level, preset in DETAIL_PRESETS.items():
            loaded = self._load(self.server.build_config({
                "name": "lvl", "detail": level,
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
            }))
            self.assertEqual(loaded.terrain["grid_m"], preset["grid_m"], level)
            self.assertEqual(loaded.facade["texture_px"], preset["facade_px"], level)
            # Ground resolution, so the pixel count follows the area.
            want = int(round(1000 / (preset["aerial_cm"] / 100) / 4)) * 4
            self.assertEqual(loaded.aerial["size_px"], want, level)

    def test_area_summary_is_none_for_unknown_area(self):
        self.assertIsNone(self.server.area_summary("no_such_area_xyz"))

    def test_quality_fields_reach_the_config(self):
        config = self.server.build_config(
            {
                "name": "q",
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
                "size_px": 12288,
                "terrain_grid_m": 1.0,
                "facade_texture_px": 2048,
                "facade_normal_map": False,
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            loaded = load_config(path)

        self.assertEqual(loaded.aerial["size_px"], 12288)
        self.assertEqual(loaded.terrain["grid_m"], 1.0)
        self.assertEqual(loaded.facade["texture_px"], 2048)
        self.assertFalse(loaded.facade["normal_map"])

    def test_estimate_grows_with_area_pixels_and_features(self):
        estimate = self.server.estimate_seconds
        small = {"bbox": {"xmin": 0, "ymin": 0, "xmax": 500, "ymax": 500}, "size_px": 2048}
        large = {"bbox": {"xmin": 0, "ymin": 0, "xmax": 1000, "ymax": 1000}, "size_px": 2048}
        self.assertGreater(estimate(large)["seconds"], estimate(small)["seconds"])

        coarse = dict(large, size_px=2048)
        fine = dict(large, size_px=8192)
        self.assertGreater(estimate(fine)["seconds"], estimate(coarse)["seconds"])

        # Previews cost more than every data stage put together.
        with_preview = dict(large, preview=True)
        without = dict(large, preview=False)
        self.assertGreater(
            estimate(with_preview)["seconds"], 1.5 * estimate(without)["seconds"]
        )

        # Turning a source off has to make the estimate smaller.
        for flag in ("trees", "furniture", "usage", "water"):
            self.assertLess(
                estimate({**without, flag: False, "land_cover": flag != "water"})["seconds"],
                estimate(without)["seconds"],
                f"disabling {flag} did not reduce the estimate",
            )

    def test_estimate_matches_measured_runs(self):
        """Calibrated against real runs over Utrecht; keep it honest."""
        estimate = self.server.estimate_seconds

        def seconds(side, px, **kw):
            payload = {
                "bbox": {"xmin": 0, "ymin": 0, "xmax": side, "ymax": side},
                "size_px": px,
            }
            payload.update(kw)
            return estimate(payload)["seconds"]

        # The Utrecht runs predate the terrain mesh stage, so its own measured
        # cost -- 48 s a square kilometre over Bronbeek -- is added to them.
        mesh = 48.0
        # And the roof page, fetched and relit: 16 s measured over the Utrecht
        # Dom quarter square kilometre, 30 s over the square kilometre of
        # config.json, where the 48 Mpx budget caps it.
        roofs_km, roofs_quarter = 30.0, 16.0
        # And the lights and road markings stage, as the server estimates it
        # (2 s + 8 s a square kilometre): not measured since the signs left it.
        traffic_km, traffic_quarter = 10.0, 4.0
        measured = [
            (seconds(1000, 4096, preview=True), 468 + mesh + roofs_km + traffic_km),
            (seconds(1000, 4096, preview=False), 218 + mesh + roofs_km + traffic_km),
            (seconds(500, 2048, preview=False), 75 + mesh / 4 + roofs_quarter + traffic_quarter),
        ]
        for predicted, actual in measured:
            self.assertLess(
                abs(predicted - actual) / actual,
                0.30,
                f"estimate {predicted:.0f}s is more than 30% off the measured {actual}s",
            )

    def test_speed_factor_is_bounded(self):
        speed, samples = self.server.measured_speed_factor()
        self.assertGreaterEqual(speed, 0.25)
        self.assertLessEqual(speed, 4.0)
        self.assertGreaterEqual(samples, 0)

    def test_progress_follows_the_step_headers(self):
        """The pipeline already prints its stages; progress reads those."""
        job = self.server.Job("id", "area", {}, estimate=100.0)
        job.status = "running"

        job.log("12:00:00 INFO pipeline | Step 3/10  ground surfaces (BGT water)")
        # The bar is time spent against time needed, so give it some time.
        job.started -= 5
        snapshot = job.snapshot(0)
        self.assertEqual(snapshot["step"], 3)
        self.assertEqual(snapshot["total_steps"], 10)
        self.assertEqual(snapshot["stage"], "ground surfaces (BGT water)")
        self.assertGreater(snapshot["fraction"], 0.0)
        self.assertLess(snapshot["fraction"], 1.0)

        # Previews run after the last numbered stage and dominate the runtime,
        # so they get named rather than looking like a stall.
        job.log("12:05:00 INFO pipeline | running preview.py via bpy")
        self.assertEqual(job.snapshot(0)["stage"], "rendering previews")

        job.status = "done"
        job.finished = job.started + 42
        self.assertEqual(job.snapshot(0)["fraction"], 1.0)

    def test_progress_is_weighted_by_how_long_stages_take_here(self):
        """A stage that took half of earlier runs fills half the bar; the bar
        moves through a stage with the clock, slows when the stage runs
        over, and never goes back."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(3):
                (root / "work" / f"r{i}").mkdir(parents=True)
                (root / "work" / f"r{i}" / "timings.json").write_text(json.dumps({
                    "total_seconds": 100.0, "completed": True,
                    "stages": [{"name": "terrain", "seconds": 10.0},
                               {"name": "aerial relighting", "seconds": 50.0},
                               {"name": "railways", "seconds": 1.0},
                               {"name": "Blender", "seconds": 39.0}],
                }))
            with mock.patch.object(self.server, "REPO_ROOT", root):
                history = self.server.stage_history(max_age=0)
                self.assertEqual(history["stages"]["aerial relighting"], (50.0, 1 / 3))
                self.assertEqual(history["total"], 100.0)

                job = self.server.Job("id", "area", {}, estimate=100.0)
                job.status = "running"
                job.log("Step 2/4  aerial relighting")
                job.started -= 10  # ten seconds of terrain, say
                self.assertAlmostEqual(job.snapshot(0)["fraction"], 0.1, places=2)
                job.started -= 25
                job.stage_started -= 25  # half way through, by the clock
                snap = job.snapshot(0)
                self.assertAlmostEqual(snap["fraction"], 0.35, places=2)
                self.assertAlmostEqual(snap["remaining"], 65.0, delta=1.0)
                job.started -= 500
                job.stage_started -= 500  # far over: slows, never reaches the end
                late = job.snapshot(0)["fraction"]
                self.assertGreater(late, 0.35)
                self.assertLess(late, 0.99)
                job.log("Step 3/4  railways")
                self.assertGreaterEqual(job.snapshot(0)["fraction"], late)
            self.server.stage_history(max_age=0)

    def test_progress_stays_indeterminate_before_the_first_stage(self):
        job = self.server.Job("id", "area", {}, estimate=100.0)
        job.status = "starting"
        snapshot = job.snapshot(0)
        self.assertEqual(snapshot["total_steps"], 0)
        self.assertEqual(snapshot["fraction"], 0.0)

    def test_oversampling_past_the_source_only_warns(self):
        """Asking for more than the source holds is allowed, but flagged."""
        config = self.server.build_config(
            {
                "name": "q",
                "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
                "size_px": 16384,     # finer than the 8 cm ortho
                "terrain_grid_m": 0.25,  # finer than the 0.5 m DTM
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps(config))
            with self.assertLogs("src.config", level="WARNING") as captured:
                loaded = load_config(path)

        messages = " ".join(captured.output)
        self.assertIn("finer than the 8 cm source", messages)
        self.assertIn("finer than the 0.50 m AHN source", messages)
        self.assertEqual(loaded.terrain["grid_m"], 0.25)
        self.assertEqual(loaded.aerial["size_px"], 16384)


class _PanelScan(HTMLParser):
    """Reads the panel the way a browser does.

    A regex over the markup is not good enough here: the help text is HTML in
    an attribute, so it contains its own angle brackets and stops any
    `<span[^>]*>` pattern in the middle of a tip.
    """

    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
            "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids: list[str] = []
        self.tips: list[str | None] = []
        self.explained: set[str] = set()
        self.details_open: list[str] = []
        self.step_numbers: list[str] = []
        self.step_titles: list[str] = []
        self._stack: list[dict] = []
        self._collect: str | None = None

    # A help marker explains whichever group it sits in directly: the <label>
    # that names a control, or the row that holds a checkbox. Counting it
    # against every enclosing element instead would let one "?" in a fieldset
    # vouch for every control in it.
    def _group(self):
        return self._stack[-1] if self._stack else None

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        classes = (d.get("class") or "").split()
        if "id" in d:
            self.ids.append(d["id"])
        if tag == "details" and "open" in d:
            self.details_open.append(str(d))

        group = self._group()
        if "help" in classes:
            self.tips.append(d.get("data-tip"))
            if group:
                group["helps"] += 1
        if tag in ("input", "select", "textarea") and "id" in d and group:
            group["controls"].append(d["id"])
        if "stepnum" in classes or "steptitle" in classes:
            self._collect = "stepnum" if "stepnum" in classes else "steptitle"

        if tag not in self.VOID:
            # A label names its control by `for`; a radio group has no single
            # control to point at, so its heading says which with data-explains.
            if tag == "label" and "for" in d:
                controls = [d["for"]]
            elif "data-explains" in d:
                controls = [d["data-explains"]]
            else:
                controls = []
            self._stack.append({"tag": tag, "controls": controls, "helps": 0})

    def handle_data(self, data):
        if self._collect == "stepnum":
            self.step_numbers.append(data.strip())
        elif self._collect == "steptitle":
            self.step_titles.append(data.strip())

    def handle_endtag(self, tag):
        if tag in self.VOID or not self._stack:
            return
        self._collect = None
        frame = self._stack.pop()
        if frame["helps"]:
            self.explained.update(frame["controls"])


class TestGeocodeTerm(unittest.TestCase):
    """What the place search asks PDOK, for what a person types."""

    def test_a_postcode_with_a_space_is_closed_up(self):
        from ui.server import geocode_term

        self.assertEqual(geocode_term("3011 AA"), "3011AA*")
        self.assertEqual(geocode_term("3011 aa Rotterdam"), "3011AA Rotterdam*")

    def test_a_search_box_searches_by_prefix(self):
        from ui.server import geocode_term

        self.assertEqual(geocode_term("Domplein Utrecht"), "Domplein Utrecht*")
        self.assertEqual(geocode_term("Dom*"), "Dom*")
        self.assertEqual(geocode_term('"Domplein"'), '"Domplein"')

    def test_house_numbers_are_left_alone(self):
        from ui.server import geocode_term

        self.assertEqual(geocode_term("Coolsingel 40"), "Coolsingel 40*")


class TestUIVersions(unittest.TestCase):
    """output/<name>/ is always the newest build that finished; the ones it
    replaced wait in versies/<name>/, the last three of them."""

    def setUp(self):
        from unittest import mock

        sys.path.insert(0, str(REPO_ROOT / "ui"))
        import server

        self.server = server
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        patch = mock.patch.object(server, "REPO_ROOT", self.root)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)

    def model(self, folder: Path, marker: str, built: str | None = None) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.fbx").write_text(marker)
        (folder / "metadata.json").write_text("{}")
        if built:
            (folder / self.server.BUILD_RECORD).write_text(json.dumps({"built": built}))
        return folder

    def job(self, name: str, returncode: int, status: str = "running"):
        job = self.server.Job("j-" + name, name, {"bbox": {}}, 10.0,
                              payload={"name": name, "title": "Maliebaan, Utrecht",
                                       "bbox": {}, "style": "layered", "sources": ["trees"]})
        job.status = status
        job.started = time.time() - 5
        job.finished = time.time()
        job.returncode = returncode
        return job

    def test_a_good_build_moves_in_and_the_old_one_is_kept(self):
        self.model(self.root / "output" / "a", "old", built="2026-01-02T10:30:00+00:00")
        self.model(self.server.staging_dir("a"), "new")
        job = self.job("a", 0)
        self.server.finish_staged(job)

        self.assertEqual(job.status, "done")
        out = self.root / "output" / "a"
        self.assertEqual((out / "model.fbx").read_text(), "new")
        record = self.server.read_record(out)
        self.assertEqual(record["title"], "Maliebaan, Utrecht")
        self.assertEqual(record["settings"], {"style": "layered", "sources": ["trees"]})
        self.assertFalse(self.server.staging_dir("a").exists())
        kept = list((self.root / "versies" / "a").iterdir())
        self.assertEqual(len(kept), 1)
        self.assertEqual((kept[0] / "model.fbx").read_text(), "old")
        # Named for when that build was made, in local time.
        self.assertTrue(kept[0].name.startswith("2026-01-02_"))

    def test_the_first_build_of_a_place_keeps_no_history(self):
        self.model(self.server.staging_dir("a"), "new")
        self.server.finish_staged(self.job("a", 0))
        self.assertEqual((self.root / "output" / "a" / "model.fbx").read_text(), "new")
        self.assertFalse((self.root / "versies" / "a").exists())

    def test_only_the_last_three_builds_are_kept(self):
        for day in range(1, 6):
            self.model(self.root / "versies" / "a" / f"2026-01-0{day}_1200", str(day))
        removed = self.server.prune_versions("a")
        self.assertEqual(removed, ["2026-01-01_1200", "2026-01-02_1200"])
        left = sorted(p.name for p in (self.root / "versies" / "a").iterdir())
        self.assertEqual(left, ["2026-01-03_1200", "2026-01-04_1200", "2026-01-05_1200"])

    def test_a_failed_build_leaves_the_model_alone(self):
        self.model(self.root / "output" / "a", "old")
        staged = self.server.staging_dir("a")
        staged.mkdir(parents=True)
        (staged / "aerial.png").write_bytes(b"")  # got no further
        job = self.job("a", 1)
        self.server.finish_staged(job)
        self.assertEqual(job.status, "failed")
        self.assertEqual((self.root / "output" / "a" / "model.fbx").read_text(), "old")
        self.assertFalse(staged.exists())
        self.assertIsNone(self.server.pending_review("a"))

    def test_a_stopped_build_is_thrown_away(self):
        self.model(self.server.staging_dir("a"), "new")
        self.server.finish_staged(self.job("a", 1, status="cancelled"))
        self.assertFalse(self.server.staging_dir("a").exists())
        self.assertFalse((self.root / "output" / "a").exists())

    def test_a_whole_model_with_failed_checks_waits_to_be_looked_at(self):
        self.model(self.root / "output" / "a", "old")
        self.model(self.server.staging_dir("a"), "new")
        (self.root / "work" / "a" / "validation.json").write_text(json.dumps({
            "ok": False, "passed": 1, "failed": 1, "warned": 0,
            "checks": [{"name": "fbx reimport", "passed": False, "severity": "error",
                        "detail": "3 objects missing"}],
        }))
        job = self.job("a", 1)
        self.server.finish_staged(job)
        self.assertEqual(job.status, "failed")
        review = self.server.pending_review("a")
        self.assertEqual(review["reason"], "checks")
        self.assertEqual(review["failed"], [{"name": "fbx reimport", "detail": "3 objects missing"}])
        # Still the old model, until the user says otherwise.
        self.assertEqual((self.root / "output" / "a" / "model.fbx").read_text(), "old")

        self.assertIsNone(self.server.accept_review("a"))
        self.assertEqual((self.root / "output" / "a" / "model.fbx").read_text(), "new")
        self.assertIsNone(self.server.pending_review("a"))
        self.assertNotIn("review", self.server.read_record(self.root / "output" / "a"))
        self.assertEqual(len(list((self.root / "versies" / "a").iterdir())), 1)

    def test_a_held_build_can_be_thrown_away(self):
        staged = self.model(self.server.staging_dir("a"), "new")
        (staged / self.server.BUILD_RECORD).write_text(json.dumps({"review": {"reason": "checks"}}))
        self.assertIsNotNone(self.server.pending_review("a"))
        self.assertIsNone(self.server.discard_review("a"))
        self.assertFalse(staged.exists())
        self.assertEqual(self.server.discard_review("a")[0], 404)

    def test_an_older_build_can_be_put_back(self):
        self.model(self.root / "output" / "a", "now", built="2026-03-01T12:00:00+00:00")
        self.model(self.root / "versies" / "a" / "2026-02-01_1200", "then")
        self.assertIsNone(self.server.restore_version("a", "2026-02-01_1200"))
        self.assertEqual((self.root / "output" / "a" / "model.fbx").read_text(), "then")
        kept = {p.name: (p / "model.fbx").read_text()
                for p in (self.root / "versies" / "a").iterdir()}
        self.assertEqual(list(kept.values()), ["now"])
        self.assertTrue(next(iter(kept)).startswith("2026-03-01_"))

    def test_versions_are_listed_newest_first_with_their_size(self):
        self.model(self.root / "output" / "a", "now", built="2026-03-01T12:00:00+00:00")
        self.model(self.root / "versies" / "a" / "2026-01-01_1200", "x")
        self.model(self.root / "versies" / "a" / "2026-02-01_1200", "y")
        listed = self.server.list_versions("a")
        self.assertEqual([v["id"] for v in listed["versions"]], ["2026-02-01_1200", "2026-01-01_1200"])
        self.assertEqual(listed["current"]["built"], "2026-03-01T12:00:00+00:00")
        self.assertIn("size_mb", listed["current"])
        self.assertEqual(listed["keep"], 3)

    def test_a_kept_version_without_a_record_is_dated_by_its_folder(self):
        from datetime import datetime

        self.model(self.root / "versies" / "a" / "2026-01-05_0930", "x")
        listed = self.server.list_versions("a")["versions"][0]
        local = datetime.fromisoformat(listed["built"]).astimezone()
        self.assertEqual(local.strftime("%Y-%m-%d %H:%M"), "2026-01-05 09:30")

    def test_the_checks_shown_are_those_of_the_build_in_output(self):
        out = self.model(self.root / "output" / "a", "now")
        (out / self.server.BUILD_RECORD).write_text(json.dumps(
            {"built": "2026-03-01T12:00:00+00:00", "validation": {"ok": True, "checks": []}}))
        (self.root / "work" / "a").mkdir(parents=True)
        (self.root / "work" / "a" / "validation.json").write_text(json.dumps({"ok": False}))
        summary = self.server.area_summary("a")
        self.assertTrue(summary["validation"]["ok"])
        self.assertNotIn(self.server.BUILD_RECORD, [f["name"] for f in summary["files"]])

    def test_names_and_versions_stay_inside_their_folders(self):
        self.assertEqual(self.server.restore_version("a", "..")[0], 400)
        self.assertEqual(self.server.restore_version("..", "x")[0], 400)
        self.assertEqual(self.server.delete_version("a", "../../output")[0], 400)
        self.assertEqual(self.server.open_folder("a", "..")[0], 400)
        self.assertEqual(self.server.open_folder("a")[0], 404)
        self.assertEqual(self.server.restore_version("a", "2026-01-01_1200")[0], 404)

    def test_the_name_check_says_what_a_build_would_do(self):
        self.assertFalse(self.server.name_check("a b")["ok"])
        fresh = self.server.name_check("nieuw")
        self.assertTrue(fresh["ok"])
        self.assertFalse(fresh["exists"])
        out = self.model(self.root / "output" / "a", "now")
        (out / self.server.BUILD_RECORD).write_text(json.dumps({"title": "Maliebaan, Utrecht"}))
        self.model(self.root / "versies" / "a" / "2026-01-01_1200", "x")
        known = self.server.name_check("a")
        self.assertTrue(known["exists"])
        self.assertEqual(known["title"], "Maliebaan, Utrecht")
        self.assertEqual(known["versions"], 1)

    def test_a_model_from_before_records_keeps_its_settings_into_the_history(self):
        """submit() notes what the model in output/ was built with before the
        new run's config overwrites work/ui_config.json."""
        self.model(self.root / "output" / "a", "old")
        (self.root / "work" / "a").mkdir(parents=True)
        (self.root / "work" / "a" / "ui_config.json").write_text(json.dumps({"style": "survey"}))
        self.server.remember_current_build("a")
        record = self.server.read_record(self.root / "output" / "a")
        self.assertEqual(record["settings"], {"style": "survey"})

    def test_deleting_a_place_removes_its_history_too(self):
        self.model(self.root / "output" / "a", "now")
        self.model(self.root / "versies" / "a" / "2026-01-01_1200", "x")
        self.assertIsNone(self.server.delete_area("a"))
        self.assertFalse((self.root / "versies" / "a").exists())


class TestUIPage(unittest.TestCase):
    """The page is one file holding both the markup and the script that drives
    it, so an edit to either can move the two apart. Nothing here renders the
    page — these are the joins that break silently when it is rearranged."""

    @classmethod
    def setUpClass(cls):
        cls.html = (REPO_ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        cls.page = _PanelScan()
        cls.page.feed(cls.html)

    def test_every_element_the_script_reaches_for_exists(self):
        """`$("x")` on a renamed element throws and stops the page dead, and
        the browser reports it nowhere the user is going to look."""
        wanted = set(re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', self.html))
        self.assertTrue(wanted, "found no element lookups; the pattern moved")
        missing = sorted(wanted - set(self.page.ids))
        self.assertEqual(missing, [], f"the script looks up ids that are gone: {missing}")

    def test_no_id_is_used_twice(self):
        """Two elements sharing an id means half the script talks to the wrong
        one, and only sometimes."""
        used = self.page.ids
        repeated = sorted({i for i in used if used.count(i) > 1})
        self.assertEqual(repeated, [], f"duplicate ids: {repeated}")

    def test_every_help_marker_says_something(self):
        """A "?" that opens an empty bubble is worse than no "?" at all."""
        tips = self.page.tips
        self.assertGreaterEqual(len(tips), 7, "help markers have gone missing")
        for tip in tips:
            self.assertIsNotNone(tip, "a help marker carries no data-tip")
            self.assertGreater(len(tip), 40, f"a help marker only says {tip!r}")

    def test_the_settings_that_matter_are_explained(self):
        """Every control a first-time user has to answer carries its own help,
        rather than one note at the top of the group."""
        for control in ("q", "size", "name", "detail", "preview", "collision"):
            self.assertIn(
                control, self.page.explained, f"the control {control} has no help marker"
            )

    def test_the_page_has_the_models_and_the_build_view(self):
        """Modellen first, what has been built and what is building; Nieuw
        gebied on the map. Both views, and the ways between them."""
        for wanted in ("viewModels", "viewBuild", "newArea", "backToModels", "run",
                       "runCard", "modelGrid", "map", "buildBar", "layers"):
            self.assertIn(wanted, self.page.ids, f"the page lost #{wanted}")
        self.assertRegex(self.html, r'<main id="viewModels"')
        self.assertRegex(self.html, r'<section id="viewBuild"[^>]*\bhidden\b',
                         "the map view should start hidden behind Modellen")

    def test_advanced_settings_start_folded_away(self):
        """The point of the section is that a newcomer never has to open it."""
        self.assertEqual(
            self.page.details_open, [], "an advanced section ships open"
        )

    def test_the_detail_levels_match_the_server(self):
        """The page shows what a level means; the server applies it. Two
        tables, so they are held equal here, or the numbers on the page stop
        being the model that gets built."""
        from src.config import DETAIL_PRESETS

        body = re.search(r"const DETAIL = \{(.*?)\n\};", self.html, re.S).group(1)
        shown = {
            name: {k: float(v) for k, v in re.findall(r"(\w+): ([\d.]+)", values)}
            for name, values in re.findall(r"(\w+):\s*\{([^}]*)\}", body)
        }
        self.assertEqual(set(shown), set(DETAIL_PRESETS))
        for name, preset in DETAIL_PRESETS.items():
            self.assertEqual(shown[name]["aerial_cm"], preset["aerial_cm"], name)
            self.assertEqual(shown[name]["grid_m"], preset["grid_m"], name)
            self.assertEqual(shown[name]["facade_px"], preset["facade_px"], name)
        sentences = re.search(r"const DETAIL_PLAIN = \{(.*?)\n\};", self.html, re.S).group(1)
        self.assertEqual(set(re.findall(r"^\s*(\w+):", sentences, re.M)), set(DETAIL_PRESETS))
        options = set(re.findall(r'name="detail" value="(\w+)"', self.html))
        self.assertEqual(options, set(DETAIL_PRESETS))

    def test_there_are_no_sliders_left(self):
        """The ask was fewer controls. What is left: where, which style, how
        much detail, which layers, and whether to add collision shapes and
        previews -- and, for the layered style only, the ground layout, asked
        for so the grid and the ribcage can be built side by side. And two for
        street photos: adding your own, and whether Mapillary's may become
        wall textures, which is a licence decision no default can make. The
        goal sets the others in one go, so most builds need only that."""
        self.assertNotIn('type="range"', self.html)
        controls = set(re.findall(r'<(?:input|select)[^>]*\bid="(\w+)"', self.html))
        groups = set(re.findall(r'<input type="radio" name="(\w+)"', self.html))
        # The model list's own search and style filter are not build
        # settings, and neither are the 3D view's search and wireframe choice.
        self.assertEqual(
            # Outside the build form: finding models, the viewer, and the one-off
        # setup ticked off on an area page.
        (controls | groups) - {"modelStyle", "modelFilter", "viewerSearch", "wireMode",
                               "setupBlender", "setupUnity"},
            {"q", "size", "name", "goal", "style", "detail", "mesher", "preview", "collision",
             "photoInput", "mlyTextures"},
        )

    def test_the_styles_match_the_server(self):
        """The page greys out what a style cannot have and unticks what it
        starts without; the config decides both. Held equal here: a source
        the page lets through in a style that cannot build it would be
        dropped by the config with only a log line to say so."""
        from src.config import STYLE_LOCKED, STYLE_PRESETS
        from src.sources import SOURCES

        body = re.search(r"const STYLE = \{(.*?)\n\};", self.html, re.S).group(1)
        shown = {
            name: {
                key: set(re.findall(r'"(\w+)"', ids))
                for key, ids in re.findall(r"(\w+): \[([^\]]*)\]", values)
            }
            for name, values in re.findall(r"(\w+):\s*\{([^}]*)\}", body)
        }
        self.assertEqual(set(shown), set(STYLE_PRESETS))
        options = set(re.findall(r'name="style" value="(\w+)"', self.html))
        self.assertEqual(options, set(STYLE_PRESETS))

        def value(tree: dict, path) -> object:
            for key in path:
                tree = tree.get(key, {}) if isinstance(tree, dict) else {}
            return tree if not isinstance(tree, dict) or tree else None

        for style in STYLE_PRESETS:
            locked = {
                source.id for source in SOURCES
                if source.toggles and all(
                    STYLE_LOCKED[style].get(tuple(path)) is False for path in source.toggles
                )
            }
            unticked = {
                source.id for source in SOURCES
                if source.toggles and source.id not in locked and all(
                    value(STYLE_PRESETS[style], path) is False for path in source.toggles
                )
            }
            self.assertEqual(shown[style]["locked"], locked, style)
            self.assertEqual(shown[style]["unticked"], unticked, style)
        sentences = re.search(r"const STYLE_PLAIN = \{(.*?)\n\};", self.html, re.S).group(1)
        self.assertEqual(set(re.findall(r"^\s*(\w+):", sentences, re.M)), set(STYLE_PRESETS))

    def _js_table(self, name: str) -> str:
        return re.search(rf"const {name} = [\[{{](.*?)\n[\]}}];", self.html, re.S).group(1)

    def test_every_layer_has_a_dutch_name(self):
        """The page is Dutch; a layer without an entry falls back to the
        server's English label, which is how "Street details" got onto it."""
        from src.sources import SOURCES

        named = set(re.findall(r"(\w+): \"", self._js_table("SOURCE_NAME")))
        missing = sorted(s.id for s in SOURCES if s.id not in named)
        self.assertEqual(missing, [], f"layers without a Dutch name: {missing}")

    def test_every_optional_layer_is_in_one_group(self):
        """Grouped, the panel reads as five choices. A layer the groups forget
        still shows, on its own under them, so this keeps the list tidy rather
        than working: only the street photos, with their own key and licence,
        are meant to stand alone."""
        from src.sources import SOURCES

        groups = re.findall(r"ids: \[([^\]]*)\]", self._js_table("SOURCE_GROUPS"))
        placed = [i for ids in groups for i in re.findall(r'"(\w+)"', ids)]
        self.assertEqual(len(placed), len(set(placed)), "a layer sits in two groups")
        optional = {s.id for s in SOURCES if not s.required}
        self.assertEqual(set(placed) - optional, set(), "a group names a layer that is not there")
        self.assertEqual(optional - set(placed), {"mapillary"})

    def test_every_stage_is_said_in_dutch(self):
        """The progress line names the stage the pipeline printed. The page
        says it in Dutch, keyed by the exact label, so a renamed stage shows
        in English until the table follows: held equal here instead."""
        from pathlib import Path

        pipeline = (Path(__file__).resolve().parents[1] / "pipeline.py").read_text(encoding="utf-8")
        printed = set()
        for call in re.findall(r"with Stage\(\s*(.*?),\s*(?:next_step\(\)|total)", pipeline, re.S):
            printed |= set(re.findall(r'"([^"]+)"', call))
        self.assertGreater(len(printed), 15, "the stage labels are no longer found")
        from ui import server

        printed |= {server.PREVIEW_STAGE, "starting"}
        said = set(re.findall(r'^\s*"([^"]+)": "', self._js_table("STAGE_NL"), re.M))
        self.assertEqual(sorted(printed - said), [], "stages without Dutch")
        self.assertEqual(sorted(said - printed), [], "Dutch for stages that no longer exist")

    def test_every_check_is_said_in_dutch(self):
        """A held build lists the checks that failed. Each one by a Dutch name;
        the measurement after it stays the pipeline's own."""
        from pathlib import Path

        validate = (Path(__file__).resolve().parents[1] / "src" / "validate.py").read_text(encoding="utf-8")
        names = set(re.findall(r'\.add\(\s*f?"([a-z_0-9{}]+)"', validate))
        self.assertGreater(len(names), 80, "the check names are no longer found")
        # bbox_{label} is the width and the height; output_{filename} is read
        # by its own rule on the page.
        names.discard("output_{filename}")
        names.discard("bbox_{label}")
        names |= {"bbox_width", "bbox_height"}
        said = set(re.findall(r"^\s*(\w+): \"", self._js_table("CHECK_NL"), re.M))
        self.assertEqual(sorted(names - said), [], "checks without Dutch")
        self.assertEqual(sorted(said - names), [], "Dutch for checks that no longer exist")

    def test_the_goals_name_real_settings(self):
        """A goal that names a layer, style or detail level the server does not
        have would never match what is on screen, and show Aangepast forever."""
        from src.config import DETAIL_PRESETS, STYLE_PRESETS
        from src.sources import SOURCES

        body = self._js_table("GOALS")
        self.assertEqual(set(re.findall(r"^  (\w+):\s*\{", body, re.M)), {"unity", "blender", "quick"})
        options = set(re.findall(r'name="goal" value="(\w+)"', self.html))
        self.assertEqual(options, {"unity", "blender", "quick", "custom"})
        for style in re.findall(r'style: "(\w+)"', body):
            self.assertIn(style, STYLE_PRESETS)
        for detail in re.findall(r'detail: "(\w+)"', body):
            self.assertIn(detail, DETAIL_PRESETS)
        optional = {s.id for s in SOURCES if not s.required}
        for ids in re.findall(r"(?:only|except): \[([^\]]*)\]", body):
            for source_id in re.findall(r'"(\w+)"', ids):
                self.assertIn(source_id, optional)



    def test_the_3d_view_is_there_and_starts_hidden(self):
        """Opened from a model's card, its dialog and a finished run."""
        for wanted in ("view3d", "viewerCanvas", "viewerLayers", "viewerInfo",
                       "viewerStatus", "viewerBack", "open3dModel", "open3dResult", "viewWire"):
            self.assertIn(wanted, self.page.ids, f"the page lost #{wanted}")
        self.assertRegex(self.html, r'<section id="view3d"[^>]*\bhidden\b',
                         "the 3D view should start hidden behind Modellen")
        self.assertIn('import("/viewer.js")', self.html)

    def test_the_viewer_needs_nothing_from_outside(self):
        """Like the rest of the page: no library, nothing fetched from
        another host, so it works where only this server can be reached."""
        script = (REPO_ROOT / "ui" / "viewer.js").read_text(encoding="utf-8")
        self.assertNotRegex(script, r"(?m)^\s*import\s", "viewer.js imports a module")
        self.assertNotRegex(script, r"https?://", "viewer.js reaches for another host")
        self.assertIn("export class Viewer", script)

    def test_every_layer_the_blender_stage_makes_has_a_name_on_the_page(self):
        """The layers list says "Bomen", not "Trees". A collection added in
        process.py without a name here would show up in English."""
        source = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
        made = set(re.findall(r'_Layer\("([^"]+)"', source))
        prefixed = set(re.findall(r'_Layer\(f"\{prefix\}(_\w+)"', source))
        self.assertTrue(made and prefixed, "found no collections; the pattern moved")
        # The physics proxies too: they come in switched off, to be checked.
        self.assertIn("Collision", made)
        named = set(re.findall(r'"([^"]+)":', re.search(
            r"const LAYER_NAME = \{(.*?)\n\};", self.html, re.S).group(1)))
        suffixes = set(re.findall(r'"(_\w+)":', re.search(
            r"const LAYER_SUFFIX = \{(.*?)\n\};", self.html, re.S).group(1)))
        self.assertEqual(made - named, set())
        self.assertEqual(prefixed - suffixes, set())

    def test_every_property_a_model_carries_has_a_label(self):
        """What a click shows of a building or a tree. maptile_* are the
        pipeline's own bookkeeping and stay out of it; a property the page
        names as null it leaves out on purpose."""
        source = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
        carried = {
            key for key in re.findall(r'\b(?:obj|tree|terrain|water)\["(\w+)"\]\s*=', source)
            if not key.startswith("maptile_")
        }
        self.assertTrue(carried, "found no object properties; the pattern moved")
        labelled = set(re.findall(r"^\s*(\w+): (?:\[|null)", re.search(
            r"const PROPERTY = \{(.*?)\n\};", self.html, re.S).group(1), re.M))
        self.assertEqual(carried - labelled, set())


def _web_export():
    """blender/web_export.py, imported against a stand-in for bpy.

    Its geometry and its file layout are plain NumPy; only reading the scene
    needs Blender, and TestWebViewInBlender runs that part for real wherever
    the pip module is installed.
    """
    import importlib.util
    import types
    from unittest import mock

    stub = types.ModuleType("bpy")
    stub.app = types.SimpleNamespace(version_string="stub")
    stub.path = types.SimpleNamespace(abspath=lambda path: path)
    spec = importlib.util.spec_from_file_location(
        "web_export_under_test", REPO_ROOT / "blender" / "web_export.py"
    )
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"bpy": stub}):
        spec.loader.exec_module(module)
    return module


def _read_glb(blob: bytes) -> tuple[dict, bytes]:
    """A binary glTF back into its document and its binary chunk, checking
    the container on the way."""
    import struct

    magic, version, length = struct.unpack_from("<III", blob, 0)
    assert (magic, version, length) == (0x46546C67, 2, len(blob)), "bad GLB header"
    json_length, json_type = struct.unpack_from("<II", blob, 12)
    assert json_type == 0x4E4F534A and json_length % 4 == 0, "bad JSON chunk"
    document = json.loads(blob[20:20 + json_length])
    binary = b""
    if 20 + json_length < len(blob):
        bin_length, bin_type = struct.unpack_from("<II", blob, 20 + json_length)
        assert bin_type == 0x004E4942 and bin_length % 4 == 0, "bad binary chunk"
        binary = blob[28 + json_length:28 + json_length + bin_length]
    return document, binary


def _accessor(document: dict, binary: bytes, index: int) -> np.ndarray:
    """An accessor's values, one row per element, honouring its stride."""
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    dtype = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
             5125: np.uint32, 5126: np.float32}[accessor["componentType"]]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
    element = np.dtype(dtype).itemsize * width
    stride = view.get("byteStride", element)
    start = view["byteOffset"] + accessor.get("byteOffset", 0)
    assert start % np.dtype(dtype).itemsize == 0, "misaligned accessor"
    assert accessor.get("byteOffset", 0) + stride * (accessor["count"] - 1) + element <= view["byteLength"]
    raw = np.frombuffer(binary, dtype=np.uint8)[start:start + stride * accessor["count"]]
    raw = np.concatenate([raw, np.zeros(stride * accessor["count"] - len(raw), np.uint8)])
    return raw.reshape(accessor["count"], stride)[:, :element].copy().view(dtype).reshape(-1, width)


class TestWebView(unittest.TestCase):
    """The 3D view's file: what blender/web_export.py writes and the page
    reads. A mistake here shows as a model turned on its side, inside out,
    with its trees in the wrong place, or as a page that cannot read it."""

    @classmethod
    def setUpClass(cls):
        cls.web = _web_export()

    @staticmethod
    def _triangles(points, faces, normals=None, uvs=None, slots=None):
        """What object_triangles hands on, from triangles given as indices."""
        points = np.asarray(points, dtype=np.float32)
        corners = np.asarray(faces, dtype=np.int32).reshape(-1)
        if normals is None:
            normals = np.tile([0.0, 0.0, 1.0], (len(corners), 1))
        if uvs is None:
            uvs = points[corners][:, :2] / 10.0
        return {
            "points": points,
            "corner_vertex": corners,
            "corner_normal": np.asarray(normals, dtype=np.float32),
            "corner_uv": np.asarray(uvs, dtype=np.float32),
            "slots": np.asarray(slots if slots is not None else [0] * (len(corners) // 3)),
            "materials": [None],
        }

    def test_the_server_reads_the_layout_this_writes(self):
        """Held equal, so a change in one is a cached view written again
        rather than a view the page misreads."""
        sys.path.insert(0, str(REPO_ROOT / "ui"))
        import server

        self.assertEqual(self.web.FORMAT, server.VIEWER_FORMAT)
        self.assertEqual(self.web.FILE_NAME, server.VIEWER_FILE)
        self.assertEqual(self.web.STAMP_NAME, server.VIEWER_STAMP)

    def test_a_build_without_a_view_only_warns(self):
        """The model is whole without its view, and the page writes one
        when it finds none; the check is there to show the exporter broke."""
        from src.validate import CheckReport, check_web_view

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            report = CheckReport()
            check_web_view(report, work, {}, "model.blend")
            self.assertTrue(report.ok)
            self.assertEqual([c.name for c in report.warnings], ["web_view_written"])

            (work / "viewer.glb").write_bytes(b"glTF" * 100)
            report = CheckReport()
            check_web_view(report, work, {"file": "viewer.glb", "triangles": 9,
                                          "objects": 2, "layers": 1}, "model.blend")
            self.assertEqual(report.warnings, [])
            self.assertIn("9 triangles", report.checks[0].detail)

    def test_a_glb_is_aligned_and_reads_back(self):
        blob = self.web.pack_glb({"asset": {"version": "2.0"}, "é": 1}, b"\x01\x02\x03\x04\x05")
        self.assertEqual(len(blob) % 4, 0)
        document, binary = _read_glb(blob)
        self.assertEqual(document["é"], 1)
        self.assertEqual(binary[:5], b"\x01\x02\x03\x04\x05")

    def test_blender_axes_become_gltf_axes(self):
        """East stays X, up becomes Y, north becomes -Z, and the picture is
        read top row first, as glTF has it."""
        tris = self._triangles(
            [[0, 0, 0], [10, 0, 0], [0, 20, 5]], [[0, 1, 2]],
            normals=[[0.0, 0.0, 1.0]] * 3, uvs=[[0.0, 0.0], [1.0, 0.0], [0.0, 0.25]],
        )
        moved = np.eye(4)
        moved[:3, 3] = (100.0, 200.0, 3.0)
        out = self.web.triangles_as_vertices(tris, moved)
        np.testing.assert_allclose(sorted(map(tuple, out["points"])), sorted([
            (100.0, 3.0, -200.0), (110.0, 3.0, -200.0), (100.0, 8.0, -220.0)]), atol=1e-4)
        np.testing.assert_array_equal(out["normals"], [[0, 127, 0]] * 3)
        np.testing.assert_allclose(sorted(out["uv"][:, 1]), [0.75, 1.0, 1.0])

    def test_a_shared_corner_is_one_vertex_only_where_it_looks_the_same(self):
        """The export triangulation gives every triangle corners of its own.
        A smooth corner is welded back into one vertex; a crease is not."""
        square = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
        smooth = self.web.triangles_as_vertices(self._triangles(square, [[0, 1, 2], [0, 2, 3]]), None)
        self.assertEqual(len(smooth["points"]), 4)
        creased = self._triangles(square, [[0, 1, 2], [0, 2, 3]],
                                  normals=[[0, 0, 1]] * 3 + [[0, 1, 0]] * 3)
        self.assertEqual(len(self.web.triangles_as_vertices(creased, None)["points"]), 6)

    def test_a_mirrored_object_stays_right_side_out(self):
        """Mirroring turns a triangle's winding round; written as it came, the
        page would light it from behind."""
        mirror = np.diag([-1.0, 1.0, 1.0, 1.0])
        out = self.web.triangles_as_vertices(
            self._triangles([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]), mirror)
        a, b, c = out["points"][out["triangles"][0]]
        face = np.cross(b - a, c - a)
        self.assertGreater(float(np.dot(face, out["normals"][0].astype(float))), 0.0)

    def test_the_wireframe_leaves_out_the_diagonals(self):
        """A quad cut in two for the export shows as a quad: its diagonal is
        a side of both triangles and an edge of neither."""
        # Vertices 0-1-2-3 round a quad, cut along 0-2; triangle 2 is a lone
        # triangle 3-2-4 sharing the quad's edge 2-3.
        corners = np.array([[0, 1, 2], [0, 2, 3], [3, 2, 4]])
        edges = np.array(sorted(a * 5 + b for a, b in ((0, 1), (1, 2), (2, 3), (0, 3), (2, 4), (3, 4))))
        mask = self.web.edge_mask(corners, edges, 5)
        # Sides run corner k to corner k+1: 0-1, 1-2 real and 2-0 not; then
        # 0-2 not, 2-3 and 3-0 real; every side of the lone triangle real.
        np.testing.assert_array_equal(mask, [0b011, 0b110, 0b111])

    def test_a_mirrored_triangle_keeps_its_edges_marked(self):
        """Turning a mirrored triangle round reorders its sides, and which of
        them are edges has to turn with them."""
        tris = self._triangles([[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 1, 2]])
        tris["edges"] = np.array([0b001], dtype=np.uint8)  # only the side 0-1
        out = self.web.triangles_as_vertices(tris, np.diag([-1.0, 1.0, 1.0, 1.0]))
        corners = out["triangles"][0]
        marked = [k for k in range(3) if out["edges"][0] >> k & 1]
        self.assertEqual(len(marked), 1)
        # The marked side still joins the corners that came from 0 and 1.
        side = {tuple(out["points"][corners[marked[0]]]), tuple(out["points"][corners[(marked[0] + 1) % 3]])}
        self.assertEqual(side, {(0.0, 0.0, 0.0), (-1.0, 0.0, 0.0)})

    def test_instances_come_apart_into_translation_rotation_and_scale(self):
        """What EXT_mesh_gpu_instancing stores, and what the page puts back
        together: every tree where Blender has it."""
        rng = np.random.default_rng(3)
        convert = np.eye(4)
        convert[:3, :3] = self.web.TO_GLTF
        matrices = []
        for _ in range(20):
            angle = rng.uniform(-np.pi, np.pi)
            rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
            m = np.eye(4)
            m[:3, :3] = rotation @ np.diag(rng.uniform(0.5, 15.0, 3))
            m[:3, 3] = rng.uniform(-500, 500, 3)
            matrices.append(m)
        translation, rotation, scale = self.web.instance_transforms(matrices)
        for m, t, q, s in zip(matrices, translation, rotation, scale):
            x, y, z, w = q
            r = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ])
            rebuilt = np.eye(4)
            rebuilt[:3, :3] = r @ np.diag(s)
            rebuilt[:3, 3] = t
            np.testing.assert_allclose(rebuilt, convert @ m @ np.linalg.inv(convert), atol=1e-6)

    def test_a_scene_becomes_a_file_the_page_can_read(self):
        """Merged buildings, instanced trees, a texture and a cut-out: every
        accessor inside its view, bounds that are true, indices inside their
        vertices, object numbers inside the object table, no empty lists."""
        web = self.web
        box = self._triangles(
            [[0, 0, 0], [10, 0, 0], [10, 6, 0], [0, 6, 0], [0, 0, 9]],
            [[0, 1, 2], [0, 2, 3], [0, 1, 4]], slots=[0, 0, 1])
        box["materials"] = ["brick", "roof"]
        merged = {}
        # Two buildings side by side and one 900 m east: that one is in
        # another tile, so the page can leave it out when it is not in view.
        for object_id, offset in ((0, 0.0), (1, 30.0), (5, 900.0)):
            matrix = np.eye(4)
            matrix[0, 3] = offset
            for slot, part in web.split_by_slot(web.triangles_as_vertices(box, matrix), box["slots"]):
                part["object"] = object_id
                part["centre"] = (offset + 5.0, -3.0)
                merged.setdefault((0, slot), []).append(part)
        tree = web.triangles_as_vertices(self._triangles([[0, 0, 0], [1, 0, 0], [0, 0, 1]], [[0, 1, 2]]), None)
        tree_parts = [(2, part) for _, part in web.split_by_slot(tree, np.zeros(1))]
        members = []
        for k in range(3):
            m = np.eye(4)
            m[:3, 3] = (50.0 + k, 7.0, 0.0)
            members.append((2 + k, m))
        material = {"name": "", "color": [0.5, 0.5, 0.5, 1.0], "texture": None,
                    "normal_texture": None, "roughness": 0.8, "metallic": 0.0, "cutout": False}
        data = {
            "layers": [{"name": "Buildings", "objects": 3, "triangles": 9},
                       {"name": "Trees", "objects": 3, "triangles": 3}],
            "objects": [["Pand_1", 0, {"bag_id": "NL.IMBAG.Pand.1"}], ["Pand_2", 0, {}],
                        ["Tree_1", 1, {}], ["Tree_2", 1, {}], ["Tree_3", 1, {}], ["Pand_3", 0, {}]],
            "materials": [dict(material, name="brick", texture="facade.png"),
                          dict(material, name="roof"),
                          dict(material, name="fence", texture="fence.png", cutout=True)],
            "merged": merged,
            "instanced": [{"layer": 1, "mesh": "TreeShape", "parts": tree_parts, "members": members}],
        }
        document, binary = _read_glb(web.pack_glb(*web.assemble(data)))

        for key, value in document.items():
            if isinstance(value, list):
                self.assertTrue(value, f"empty list {key}")
        self.assertEqual(document["extensionsRequired"], ["KHR_mesh_quantization"])
        self.assertEqual([n["name"] for n in document["nodes"][:2]], ["Buildings", "Trees"])
        self.assertEqual(document["extras"]["terreinlab"]["objects"][0][0], "Pand_1")
        self.assertEqual([i["uri"] for i in document["images"]], ["facade.png", "fence.png"])
        self.assertEqual(document["materials"][2]["alphaMode"], "MASK")

        objects = len(document["extras"]["terreinlab"]["objects"])
        for mesh in document["meshes"]:
            for primitive in mesh["primitives"]:
                attributes = primitive["attributes"]
                points = _accessor(document, binary, attributes["POSITION"])
                accessor = document["accessors"][attributes["POSITION"]]
                np.testing.assert_allclose(accessor["min"], points.min(axis=0))
                np.testing.assert_allclose(accessor["max"], points.max(axis=0))
                normals = _accessor(document, binary, attributes["NORMAL"]).astype(float) / 127
                np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=0.02)
                indices = _accessor(document, binary, primitive["indices"])
                self.assertLess(int(indices.max()), len(points))
                textured = "baseColorTexture" in document["materials"][primitive["material"]]["pbrMetallicRoughness"]
                self.assertEqual("TEXCOORD_0" in attributes, textured)
                if "_OBJECT" in attributes:
                    ids = _accessor(document, binary, attributes["_OBJECT"])
                    self.assertTrue(((ids >= 0) & (ids < objects)).all())
                # One byte per triangle saying which sides the wireframe draws.
                edges = _accessor(document, binary, primitive["extras"]["edges"])
                self.assertEqual(len(edges), len(indices) // 3)
                self.assertTrue((edges <= 7).all())

        # The far building drawn apart from the near two, per material.
        brick = [m["name"] for m in document["meshes"] if m["name"].startswith("Buildings / brick")]
        self.assertEqual(len(brick), 2, brick)

        instanced = [n for n in document["nodes"] if "extensions" in n]
        self.assertEqual(len(instanced), 1)
        parts = instanced[0]["extensions"]["EXT_mesh_gpu_instancing"]["attributes"]
        counts = {k: document["accessors"][v]["count"] for k, v in parts.items()}
        self.assertEqual(set(counts.values()), {3})
        np.testing.assert_allclose(_accessor(document, binary, parts["TRANSLATION"])[0], [50.0, 0.0, -7.0])
        np.testing.assert_array_equal(_accessor(document, binary, parts["_OBJECT"]).ravel(), [2, 3, 4])


class TestBuildQueue(unittest.TestCase):
    """Runs wait their turn, survive the server stopping, and models can be
    removed and handed over whole. The pipeline itself is stood in for."""

    def setUp(self):
        import threading
        from unittest import mock

        sys.path.insert(0, str(REPO_ROOT / "ui"))
        import server

        self.server = server
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ran: list[str] = []
        self.busy = 0
        self.most = 0
        self.gate = threading.Event()
        self.gate.set()
        lock = threading.Lock()

        def fake_run(job, preview):
            with lock:
                self.busy += 1
                self.most = max(self.most, self.busy)
            job.status = "running"
            self.gate.wait(10)
            time.sleep(0.05)
            with lock:
                self.ran.append(job.name)
                self.busy -= 1
            job.status = "done"
            job.finished = time.time()
            job.save()

        self.patches = [mock.patch.object(server, "REPO_ROOT", self.root),
                        mock.patch.object(server, "run_job", fake_run)]
        for patch in self.patches:
            patch.start()
        self.before = set(server.JOBS)

    def tearDown(self):
        self.gate.set()
        for job_id in set(self.server.JOBS) - self.before:
            job = self.server.JOBS[job_id]
            self._wait(lambda j=job: j.status in self.server.FINISHED)
        for patch in self.patches:
            patch.stop()
        with self.server.JOBS_LOCK:
            for job_id in set(self.server.JOBS) - self.before:
                self.server.JOBS.pop(job_id, None)
                if job_id in self.server.JOBS_ORDER:
                    self.server.JOBS_ORDER.remove(job_id)
        self.tmp.cleanup()

    @staticmethod
    def _wait(condition, seconds=10.0):
        end = time.time() + seconds
        while time.time() < end:
            if condition():
                return True
            time.sleep(0.02)
        return False

    def _job(self, name):
        bbox = {"xmin": 136000, "ymin": 455000, "xmax": 136500, "ymax": 455500}
        return self.server.Job(f"q-{name}", name, {"name": name, "bbox": bbox}, 60.0)

    def test_runs_wait_their_turn_one_at_a_time(self):
        jobs = [self._job(n) for n in ("first", "second", "third")]
        for job in jobs:
            self.server.submit(job)
        self.assertTrue(self._wait(lambda: len(self.ran) == 3))
        self.assertEqual(self.ran, ["first", "second", "third"])
        self.assertEqual(self.most, 1, "two builds ran at once")
        # Each kept its record beside its work files.
        record = json.loads((self.root / "work" / "second" / "run.json").read_text())
        self.assertEqual(record["status"], "done")

    def test_a_waiting_run_can_be_taken_out(self):
        self.gate.clear()
        running, waiting = self._job("running"), self._job("waiting")
        self.server.submit(running)
        self.assertTrue(self._wait(lambda: running.status == "running"))
        self.server.submit(waiting)
        self.assertEqual(self.server.active_job("waiting"), waiting)
        self.server.cancel(waiting)
        self.gate.set()
        self.assertTrue(self._wait(lambda: running.status == "done"))
        time.sleep(0.2)
        self.assertEqual(self.ran, ["running"])
        self.assertEqual(waiting.status, "cancelled")

    def test_a_restarted_server_finds_its_runs(self):
        """What was running is shown as interrupted, with its log; what was
        waiting is built."""
        for name, status in (("cut_off", "running"), ("next_up", "queued")):
            folder = self.root / "work" / name
            folder.mkdir(parents=True)
            (folder / "ui_config.json").write_text(json.dumps({"name": name, "bbox": {"xmin": 1}}))
            (folder / "run.json").write_text(json.dumps({
                "id": f"r-{name}", "name": name, "status": status, "queued_at": time.time(),
                "estimate": 60, "preview": False, "step": 4, "total_steps": 15}))
        (self.root / "work" / "cut_off" / "run.log").write_text("Step 4/15  buildings\n")
        self.assertEqual(self.server.restore_jobs(), 1)
        cut = self.server.JOBS["r-cut_off"]
        self.assertEqual(cut.status, "interrupted")
        self.assertIn("Step 4/15  buildings", cut.lines)
        self.assertEqual(cut.snapshot(0)["fraction"], 1.0)
        self.assertTrue(self._wait(lambda: self.ran == ["next_up"]))
        saved = json.loads((self.root / "work" / "cut_off" / "run.json").read_text())
        self.assertEqual(saved["status"], "interrupted")

    @unittest.skipUnless(os.name == "posix", "process groups are POSIX")
    def test_stopping_a_run_stops_what_it_started(self):
        """Blender runs as the pipeline's child: stopping the pipeline alone
        left Blender building on."""
        import subprocess

        pid_file = self.root / "grandchild.pid"
        script = (
            "import subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
            "time.sleep(60)\n"
        )
        process = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
        self.assertTrue(self._wait(lambda: pid_file.is_file() and pid_file.read_text().strip()))
        grandchild = int(pid_file.read_text())
        self.server.stop_process(process)
        self.assertIsNotNone(process.poll())

        def gone():
            try:
                os.kill(grandchild, 0)
            except ProcessLookupError:
                return True
            # Still a zombie until init reaps it: dead all the same.
            try:
                with open(f"/proc/{grandchild}/stat") as stat:
                    return stat.read().split(") ")[1].startswith("Z")
            except OSError:
                return True
            return False

        self.assertTrue(self._wait(gone, 5), "the grandchild outlived the stop")

    def test_a_server_that_stops_marks_its_run_interrupted(self):
        self.gate.clear()
        job = self._job("cut_short")
        self.server.submit(job)
        self.assertTrue(self._wait(lambda: job.status == "running"))
        self.server.stop_running()
        self.assertEqual(job.status, "interrupted")
        record = json.loads((self.root / "work" / "cut_short" / "run.json").read_text())
        self.assertEqual(record["status"], "interrupted")
        # The stand-in finishes by itself; give the record back its end.
        self.gate.set()

    def test_a_model_is_removed_with_its_work_files(self):
        for root in ("output", "work"):
            (self.root / root / "old_area").mkdir(parents=True)
            (self.root / root / "old_area" / "file.txt").write_text("x")
        self.assertIsNone(self.server.delete_area("old_area"))
        self.assertFalse((self.root / "output" / "old_area").exists())
        self.assertFalse((self.root / "work" / "old_area").exists())
        self.assertEqual(self.server.delete_area("old_area")[0], 404)
        self.assertEqual(self.server.delete_area("..")[0], 400)

    def test_a_model_being_built_is_not_removed(self):
        self.gate.clear()
        job = self._job("busy_area")
        (self.root / "output" / "busy_area").mkdir(parents=True)
        self.server.submit(job)
        self.assertEqual(self.server.delete_area("busy_area")[0], 409)
        self.assertTrue((self.root / "output" / "busy_area").is_dir())

    def test_a_model_zips_whole_with_pictures_stored(self):
        import io
        import zipfile

        folder = self.root / "output" / "zipped"
        (folder / "preview").mkdir(parents=True)
        (folder / "model.fbx").write_bytes(b"FBX " * 1000)
        (folder / "aerial.png").write_bytes(b"\x89PNG" + bytes(500))
        (folder / "preview" / "preview_top.png").write_bytes(b"\x89PNG")
        buffer = io.BytesIO()
        self.assertEqual(self.server.write_zip(folder, "zipped", buffer), 3)
        with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as archive:
            info = {i.filename: i for i in archive.infolist()}
            self.assertEqual(set(info), {"zipped/model.fbx", "zipped/aerial.png",
                                         "zipped/preview/preview_top.png"})
            self.assertEqual(info["zipped/aerial.png"].compress_type, zipfile.ZIP_STORED)
            self.assertEqual(info["zipped/model.fbx"].compress_type, zipfile.ZIP_DEFLATED)
            self.assertEqual(archive.read("zipped/model.fbx"), b"FBX " * 1000)

    def test_the_unity_package_downloads_whole(self):
        """The ? dialog hands out the package as a zip: every script with its
        .meta, or Unity gives the components new ids on each machine."""
        import io
        import zipfile

        folder = REPO_ROOT / "unity" / self.server.UNITY_PACKAGE
        on_disk = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        buffer = io.BytesIO()
        self.assertEqual(self.server.write_zip(folder, self.server.UNITY_PACKAGE, buffer), len(on_disk))
        with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as archive:
            names = archive.namelist()
        self.assertTrue(all(n.startswith(f"{self.server.UNITY_PACKAGE}/") for n in names))
        inside = {n.split("/", 1)[1] for n in names}
        self.assertEqual(inside, on_disk)
        self.assertIn("package.json", inside)
        self.assertIn("Editor.meta", inside)
        for name in inside:
            if name.endswith(".cs"):
                self.assertIn(f"{name}.meta", inside)

    def test_a_name_of_dots_or_slashes_builds_nowhere(self):
        """".." passed the old character check and put a build in the project
        folder itself."""
        for name in ("..", ".", "a/b"):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "c.json"
                path.write_text(json.dumps({"name": name, "bbox": {
                    "crs": "EPSG:28992", "xmin": 136000, "ymin": 455000,
                    "xmax": 137000, "ymax": 456000}}))
                with self.assertRaises(ValueError, msg=name):
                    load_config(path)


# A small model, saved by Blender itself: a building with a render-only
# triangulation, ten trees sharing one mesh, and a physics proxy.
_SMALL_MODEL = """
import sys
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def layer(name):
    collection = bpy.data.collections.new(name)
    scene.collection.children.link(collection)
    return collection


box = bpy.data.meshes.new("Box")
box.from_pydata(
    [(x, y, z) for x in (0, 10) for y in (0, 6) for z in (0, 9)], [],
    [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)],
)
box.materials.append(bpy.data.materials.new("Brick"))
building = bpy.data.objects.new("Pand_1", box)
building["bag_id"] = "NL.IMBAG.Pand.1"
building["build_year"] = 1900
layer("Buildings").objects.link(building)
modifier = building.modifiers.new("Triangulate for export", "TRIANGULATE")
modifier.show_viewport = False
modifier.show_render = True

shape = bpy.data.meshes.new("TreeShape")
shape.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [],
                  [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)])
trees = layer("Trees")
for i in range(10):
    tree = bpy.data.objects.new(f"Tree_{i}", shape)
    tree.location = (20 + 3 * i, 40, 0)
    tree.rotation_euler[2] = 0.3 * i
    tree.scale = (1.0, 1.5, 6.0)
    tree["height_m"] = 6.0
    trees.objects.link(tree)

layer("Collision").objects.link(bpy.data.objects.new("Collision_box", box.copy()))
# Hidden in the viewport, as process.py leaves it.
bpy.context.view_layer.layer_collection.children["Collision"].hide_viewport = True
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestWebViewInBlender(unittest.TestCase):
    """web_export.py run the way the page runs it, on a .blend Blender saved:
    the part the stand-in above cannot reach."""

    def test_a_saved_model_becomes_a_view(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            maker = folder / "make.py"
            maker.write_text(_SMALL_MODEL, encoding="utf-8")
            blend = folder / "model.blend"
            subprocess.run([sys.executable, str(maker), str(blend)], check=True,
                           capture_output=True, timeout=600)
            glb = folder / "work" / "viewer.glb"
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "blender" / "web_export.py"),
                 "--blend", str(blend), "--out", str(glb)],
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            stamp = json.loads((glb.parent / "viewer.json").read_text(encoding="utf-8"))
            document, binary = _read_glb(glb.read_bytes())
            saved = blend.stat()

        # Stamped with the save it shows, which is how the page knows it.
        self.assertEqual(stamp["source"], "model.blend")
        self.assertEqual((stamp["source_size"], stamp["source_mtime_ns"]), (saved.st_size, saved.st_mtime_ns))
        # The building, ten trees, and the collision proxy of the building.
        self.assertEqual(stamp["triangles"], 12 + 10 * 4 + 12)
        tables = document["extras"]["terreinlab"]
        # The physics proxies are in, switched off until asked for.
        self.assertEqual([layer["name"] for layer in tables["layers"]], ["Buildings", "Trees", "Collision"])
        self.assertTrue(tables["layers"][2]["hidden"] and tables["layers"][2]["collision"])
        self.assertNotIn("hidden", tables["layers"][0])
        self.assertEqual(len(tables["objects"]), 12)
        building = next(o for o in tables["objects"] if o[0] == "Pand_1")
        self.assertEqual(building[2], {"bag_id": "NL.IMBAG.Pand.1", "build_year": 1900})
        # Counted as Blender shows it: six quads, before the render-only
        # triangulation cuts them.
        self.assertEqual(building[3], [8, 0, 6, 0])
        # Its box, in glTF axes, for the page's search to fly to.
        np.testing.assert_allclose(building[4], [0, 0, -6, 10, 9, 0], atol=0.01)

        # The building, merged, in glTF axes: north is -Z.
        merged = [n for n in document["nodes"] if "mesh" in n and "extensions" not in n]
        primitive = document["meshes"][merged[0]["mesh"]]["primitives"][0]
        position = document["accessors"][primitive["attributes"]["POSITION"]]
        np.testing.assert_allclose(position["min"], [0, 0, -6], atol=1e-5)
        np.testing.assert_allclose(position["max"], [10, 9, 0], atol=1e-5)
        # Its wireframe: twelve triangles, and of their 36 sides the 24 that
        # are the quads' edges; the six diagonals, each twice, are not.
        edges = _accessor(document, binary, primitive["extras"]["edges"]).ravel()
        self.assertEqual(len(edges), 12)
        self.assertEqual(int(np.unpackbits(edges[:, None], axis=1).sum()), 24)

        # The trees, one mesh drawn ten times, each where Blender put it.
        instanced = [n for n in document["nodes"] if "extensions" in n]
        self.assertEqual(len(instanced), 1)
        parts = instanced[0]["extensions"]["EXT_mesh_gpu_instancing"]["attributes"]
        translation = _accessor(document, binary, parts["TRANSLATION"])
        self.assertEqual(len(translation), 10)
        np.testing.assert_allclose(sorted(translation[:, 0]), [20 + 3 * i for i in range(10)], atol=1e-4)
        np.testing.assert_allclose(translation[:, 2], -40.0, atol=1e-4)


# Each walkway given (points, faces) kerbed as process.py kerbs it, and how
# far the furthest point of the result stands outside the walkway's outline.
_KERB_RUN = r"""
import importlib.util
import json
import math
import sys

import bpy
import numpy as np
import shapely

source, cases, out = sys.argv[-3:]
spec = importlib.util.spec_from_file_location("process", source)
process = importlib.util.module_from_spec(spec)
spec.loader.exec_module(process)
curb = process.load_curb_generator()
settings = {
    "Width": 0.3, "Height": 0.15, "Height Offset Curb": 0.02, "Curb Slant": 0.6,
    "Bevel": 0.02, "Bevel Inner": 0.015, "Walkway Height Offset": 0.05,
    "Bevel Curb Outer": True, "Bevel Curb Inner": True,
    "Smooth by Angle": math.radians(46.0),
}
result = {}
for name, case in json.loads(open(cases).read()).items():
    if curb is None:
        result[name] = None
        continue
    points = np.column_stack([case["points"], np.zeros(len(case["points"]))])
    faces = case["faces"]
    sizes = np.array([len(f) for f in faces])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    points, loops = process.split_pinches(points, [i for f in faces for i in f], starts, sizes)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], [loops[s:s + n].tolist() for s, n in zip(starts, sizes)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    modifier = obj.modifiers.new("CurbGenerator", "NODES")
    modifier.node_group = process._kerb_group(curb)
    for key, value in settings.items():
        process.set_modifier_input(modifier, key, value)
    held = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    built = held.to_mesh()
    outline = shapely.union_all([shapely.Polygon(points[f, :2]) for f in faces])
    result[name] = max(outline.distance(shapely.Point(v.co.x, v.co.y)) for v in built.vertices)
    held.to_mesh_clear()
open(out, "w").write(json.dumps(result))
"""


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestKerbsInBlender(unittest.TestCase):
    """The curb generator on walkways the layered ground hands it."""

    @staticmethod
    def _faces(polygon):
        """The polygon as triangles sharing their corners, facing up as the
        layered ground's faces do: the curb generator kerbs a face turned
        over on its outside."""
        import shapely

        triangles = shapely.orient_polygons(shapely.constrained_delaunay_triangles(polygon)).geoms
        corners = np.round([t.exterior.coords[:3] for t in triangles], 6)
        points, index = np.unique(corners.reshape(-1, 2), axis=0, return_inverse=True)
        return {"points": points.tolist(), "faces": index.reshape(-1, 3).tolist()}

    def _kerbed(self, cases):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "run.py").write_text(_KERB_RUN, encoding="utf-8")
            (folder / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(folder / "run.py"), str(REPO_ROOT / "blender" / "process.py"),
                 str(folder / "cases.json"), str(folder / "out.json")],
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            return json.loads((folder / "out.json").read_text(encoding="utf-8"))

    def test_a_thin_strip_of_bare_ground_does_not_become_a_kerbed_needle(self):
        """Over Delft a needle of bare ground 5 degrees across, thinner than a
        row, lay along a footpath. Folded into the footpath, the one it shared
        most outline with, its tip met the rest of the footpath at one point
        round a lawn, and the curb generator threw the kerb mitred round that
        tip 6.7 m, past the edge of the area. The strip goes to a neighbour
        without kerbs instead, and the kerb stays on the path."""
        import shapely

        from src.layered import GRASS, ROAD, TERRAIN, WALKWAY, _code
        from src.layered_mesh import THIN_M, _without_thin

        walk = _code(WALKWAY, "Beton_Geel")
        # A 3 degree needle 4 m long ending on a street, the footpath along
        # both its sides; a lawn and a patch of bare ground either side of its
        # tip.
        needle = shapely.Polygon([(0, 0), (4, 0), (4, 0.21)])
        lawn = shapely.Polygon([(0, 0), (2, 0.105), (0, 3)])
        ground = shapely.Polygon([(0, 0), (1, 0), (1, -2), (-4, -2), (-4, 0)])
        street = shapely.box(4, -6, 10, 6)
        path = shapely.box(-6, -6, 4, 6).difference(shapely.union_all([needle, lawn, ground]))
        pieces = [(path, walk), (needle, TERRAIN * 16), (lawn, _code(GRASS, "Gras")),
                  (ground, TERRAIN * 16), (street, _code(ROAD, "Asfalt"))]

        def walkway(**kw):
            folded, count = _without_thin(pieces, THIN_M, **kw)
            self.assertEqual(count, 1)
            return shapely.union_all([p for p, c in folded if c == walk])

        before = walkway()
        after = walkway(kerbed_codes={walk})
        # As it was: the needle went to the footpath, its tip touching the
        # rest of it at one point.
        self.assertAlmostEqual(before.area, path.area + needle.area, places=2)
        # Now the footpath is as the BGT drew it.
        self.assertTrue(after.equals(path))

        past = self._kerbed({"before": self._faces(before), "after": self._faces(after)})
        if past["after"] is None:
            self.skipTest("the curb generator needs Blender 5")
        # The shape the defect needs: kerbed, the needle throws its kerb
        # metres (4.9 m when this was written).
        self.assertGreater(past["before"], 1.0)
        # Without it nothing stands outside the footpath.
        self.assertLess(past["after"], 0.01)


class TestUIViewer(unittest.TestCase):
    """The server's side of the 3D view: when a view shows the saved model,
    when it is written again, and the routes that hand it to the page."""

    def setUp(self):
        from unittest import mock

        sys.path.insert(0, str(REPO_ROOT / "ui"))
        import server

        self.server = server
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.patches = [mock.patch.object(server, "REPO_ROOT", self.root),
                        mock.patch.object(server, "prepare_view")]
        for patch in self.patches:
            patch.start()
        self.prepare = server.prepare_view
        with server.VIEWER_LOCK:
            server.VIEWER_PREP.clear()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        with self.server.VIEWER_LOCK:
            self.server.VIEWER_PREP.clear()
        self.tmp.cleanup()

    def _area(self, name="area", *, blend=b"model", view=True, stamp=None):
        out = self.root / "output" / name
        out.mkdir(parents=True)
        if blend is not None:
            (out / "model.blend").write_bytes(blend)
        if view:
            work = self.root / "work" / name
            work.mkdir(parents=True)
            (work / "viewer.glb").write_bytes(b"glTF")
            st = (out / "model.blend").stat() if blend is not None else None
            record = {"format": self.server.VIEWER_FORMAT, "triangles": 12, "objects": 1, "layers": 1}
            if st is not None:
                record.update(source="model.blend", source_size=st.st_size, source_mtime_ns=st.st_mtime_ns)
            record.update(stamp or {})
            (work / "viewer.json").write_text(json.dumps(record))
        return out

    def test_a_view_of_the_saved_model_is_ready(self):
        self._area()
        state = self.server.viewer_state("area")
        self.assertEqual(state["state"], "ready")
        self.assertTrue(state["url"].startswith("/viewer/area/viewer.glb?v="))
        self.assertEqual(state["textures"], "/output/area/")
        self.assertFalse(state["stale"])
        self.prepare.assert_not_called()

    def test_saving_the_model_again_writes_the_view_again(self):
        """An edit saved in Blender is what the next view shows."""
        out = self._area()
        (out / "model.blend").write_bytes(b"edited and saved")
        self.assertEqual(self.server.viewer_state("area", start=False)["state"], "absent")
        self.assertEqual(self.server.viewer_state("area")["state"], "preparing")
        self.assertEqual(self.server.viewer_state("area")["state"], "preparing")

    def test_a_view_in_an_older_layout_is_written_again(self):
        self._area(stamp={"format": self.server.VIEWER_FORMAT - 1})
        self.assertEqual(self.server.viewer_state("area")["state"], "preparing")

    def test_a_model_never_viewed_gets_its_view_written(self):
        self._area(view=False)
        self.assertEqual(self.server.viewer_state("area")["state"], "preparing")

    def test_a_model_without_a_blend_has_no_view(self):
        self._area(blend=None, view=False)
        self.assertEqual(self.server.viewer_state("area")["state"], "unavailable")
        self.assertEqual(self.server.viewer_state("no_such_area")["state"], "unavailable")
        self.prepare.assert_not_called()

    def test_a_failure_stands_until_a_retry(self):
        """Not tried again on every poll: a .blend Blender cannot open would
        start Blender once a second for as long as the page stays open."""
        out = self._area(view=False)
        st = (out / "model.blend").stat()
        with self.server.VIEWER_LOCK:
            self.server.VIEWER_PREP["area"] = {"status": "failed", "error": "RuntimeError: no",
                                               "key": (st.st_size, st.st_mtime_ns)}
        self.assertEqual(self.server.viewer_state("area"), {"state": "failed", "error": "RuntimeError: no"})
        self.assertEqual(self.server.viewer_state("area", retry=True)["state"], "preparing")

    def test_an_area_being_built_waits_for_its_build(self):
        """The build writes the view itself; until then the old one will do."""
        job = self.server.Job("view-test", "area", {}, 60.0)
        job.status = "running"
        self.server.register(job)
        try:
            self._area(view=False)
            self.assertEqual(self.server.viewer_state("area")["state"], "building")
            # A view of an earlier save, which the stamp does not match.
            work = self.root / "work" / "area"
            work.mkdir(parents=True)
            (work / "viewer.glb").write_bytes(b"glTF")
            (work / "viewer.json").write_text(json.dumps({"format": self.server.VIEWER_FORMAT}))
            state = self.server.viewer_state("area")
            self.assertEqual(state["state"], "ready")
            self.assertTrue(state["stale"])
        finally:
            with self.server.JOBS_LOCK:
                self.server.JOBS.pop("view-test", None)
                self.server.JOBS_ORDER.remove("view-test")
        self.prepare.assert_not_called()

    def test_a_name_is_one_folder_and_no_more(self):
        ok = self.server.area_name_ok
        for good in ("utrecht_dom", "a.b-c", "Hoek_van_Holland"):
            self.assertTrue(ok(good), good)
        for bad in ("", ".", "..", "a/b", "../output", "a b", "a\\b"):
            self.assertFalse(ok(bad), bad)

    def test_the_line_shown_is_the_one_saying_what_failed(self):
        stderr = ("[viewer] FAILED\nTraceback (most recent call last):\n  File \"x.py\", line 3\n"
                  "RuntimeError: Error: File format is not supported\n")
        self.assertEqual(self.server._error_line(stderr), "RuntimeError: Error: File format is not supported")
        self.assertEqual(self.server._error_line(""), "")

    def test_the_routes_hand_over_the_view_and_nothing_else(self):
        """The view comes from work/, which holds much more than the view:
        only the one file is served from there."""
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer

        self._area()
        (self.root / "work" / "area" / "ui_config.json").write_text("{}")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), self.server.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def get(path, headers=None):
            request = urllib.request.Request(base + path, headers=headers or {})
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    return response.status, response.headers, response.read()
            except urllib.error.HTTPError as error:
                return error.code, error.headers, error.read()

        try:
            status, headers, body = get("/viewer.js")
            self.assertEqual(status, 200)
            self.assertTrue(headers["Content-Type"].startswith("text/javascript"))
            self.assertIn(b"export class Viewer", body)

            status, headers, body = get("/viewer/area/viewer.glb")
            self.assertEqual((status, body), (200, b"glTF"))
            self.assertEqual(headers["Content-Type"], "model/gltf-binary")
            # Opened again: "not modified" instead of the whole file.
            status, _, _ = get("/viewer/area/viewer.glb", {"If-Modified-Since": headers["Last-Modified"]})
            self.assertEqual(status, 304)

            for path in ("/viewer/area/ui_config.json", "/viewer/area/viewer.json",
                         "/viewer/..%2Foutput%2Farea/viewer.glb", "/viewer/area"):
                self.assertEqual(get(path)[0], 404, path)
            self.assertEqual(get("/api/viewer?name=..")[0], 400)
            status, _, body = get("/api/viewer?name=area")
            self.assertEqual(json.loads(body)["state"], "ready")
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestUnityPackage(unittest.TestCase):
    """The Unity package in unity/ recognises a model by names the pipeline
    writes, and nothing else ties the two together.

    Unity is not available here, so the C# is not run. What can drift without
    anyone noticing is the names: rename a texture or a property on this side
    and every model would import as if the package were not installed. So the
    names are read out of the C# constants and checked against the code that
    writes them.
    """

    PACKAGE = REPO_ROOT / "unity" / "com.terreinlab.importer"

    @classmethod
    def _constants(cls, relative: str) -> dict[str, str]:
        text = (cls.PACKAGE / relative).read_text(encoding="utf-8")
        return dict(re.findall(r'public const string (\w+) = "([^"\\]*)";', text))

    def _json(self, relative: str) -> dict:
        return json.loads((self.PACKAGE / relative).read_text(encoding="utf-8"))

    def test_the_manifest_is_one_package_manager_accepts(self):
        manifest = self._json("package.json")
        self.assertEqual(manifest["name"], "com.terreinlab.importer")
        # Reverse-domain and lower case, or Package Manager refuses it.
        self.assertRegex(manifest["name"], r"^[a-z0-9_-]+(\.[a-z0-9_-]+){2,}$")
        self.assertRegex(manifest["version"], r"^\d+\.\d+\.\d+$")
        # The oldest Unity it is written for: the APIs used are all in 2021.3.
        self.assertEqual(manifest["unity"], "2021.3")
        for field in ("displayName", "description"):
            self.assertIsInstance(manifest[field], str)
            self.assertTrue(manifest[field].strip(), field)
        self.assertEqual(manifest.get("dependencies", {}), {})
        # The README sends people to this file.
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("unity/com.terreinlab.importer/package.json", readme)

    def test_the_editor_assembly_references_the_runtime_one(self):
        runtime = self._json("Runtime/TerreinLab.Importer.asmdef")
        editor = self._json("Editor/TerreinLab.Importer.Editor.asmdef")
        self.assertEqual(runtime["name"], "TerreinLab.Importer")
        self.assertEqual(editor["name"], "TerreinLab.Importer.Editor")
        # Editor code in a player build breaks the build.
        self.assertEqual(editor["includePlatforms"], ["Editor"])
        self.assertEqual(editor.get("excludePlatforms", []), [])
        self.assertIn(runtime["name"], editor["references"])
        # The components ship in builds, so the runtime assembly is for every
        # platform and depends on nothing of the editor's.
        self.assertEqual(runtime.get("includePlatforms", []), [])
        self.assertEqual(runtime.get("excludePlatforms", []), [])
        self.assertEqual(runtime.get("references", []), [])

        asmdefs = sorted(
            p.relative_to(self.PACKAGE).as_posix() for p in self.PACKAGE.rglob("*.asmdef")
        )
        self.assertEqual(
            asmdefs,
            ["Editor/TerreinLab.Importer.Editor.asmdef", "Runtime/TerreinLab.Importer.asmdef"],
        )
        scripts = list(self.PACKAGE.rglob("*.cs"))
        self.assertTrue(scripts)
        for script in scripts:
            self.assertIn(script.relative_to(self.PACKAGE).parts[0], ("Editor", "Runtime"), script.name)
        # Unity only attaches a MonoBehaviour that sits in a file of its own name.
        for component in ("TerreinLabModel", "TerreinLabProperties"):
            source = (self.PACKAGE / "Runtime" / f"{component}.cs").read_text(encoding="utf-8")
            self.assertIn(f"public sealed class {component} : MonoBehaviour", source)

    def test_every_file_has_a_meta_with_a_guid_of_its_own(self):
        """A package installed from git is read-only, so Unity cannot write the
        .meta files it lacks and skips those assets. A script's GUID is also
        how a scene refers to its component, so it must be the same on every
        machine rather than made up by each one."""
        guids: dict[str, str] = {}
        for path in sorted(self.PACKAGE.rglob("*")):
            name = path.relative_to(self.PACKAGE).as_posix()
            if path.suffix == ".meta":
                self.assertTrue(path.with_suffix("").exists(), f"{name} belongs to nothing")
                continue
            meta = path.with_name(path.name + ".meta")
            self.assertTrue(meta.is_file(), f"{name} has no .meta")
            found = re.search(r"^guid: ([0-9a-f]{32})$", meta.read_text(encoding="utf-8"), re.M)
            self.assertIsNotNone(found, f"{name}.meta has no GUID")
            guid = found.group(1)
            self.assertNotIn(guid, guids, f"{name} has the GUID of {guids.get(guid)}")
            guids[guid] = name

    def test_the_file_names_are_the_ones_the_pipeline_writes(self):
        from types import SimpleNamespace

        from src.config import DEFAULTS
        from src.export import write_attribution
        from src.facade import generate_facade_textures
        from src.surfaces import write_land_cover

        names = self._constants("Editor/TerreinLabNames.cs")
        export = DEFAULTS["export"]
        self.assertEqual(names["MetadataFile"], export["metadata_name"])
        self.assertEqual(names["AerialFile"], export["aerial_name"])
        self.assertTrue(export["fbx_name"].endswith(names["ModelExtension"]))
        # The aerial lands beside the FBX under that export name.
        process = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
        self.assertIn('aerial_dst = out_dir / scene["export"]["aerial_name"]', process)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertEqual(write_attribution(out).name, names["AttributionFile"])
            land_cover = write_land_cover(
                SimpleNamespace(class_grid=np.zeros((4, 4), dtype=np.uint8)), BBox(0, 0, 8, 8), out
            )
            self.assertEqual(land_cover[0].name, names["LandCoverFile"])
            cfg = dict(
                DEFAULTS["facade"], texture_px=32, variants=1, looks_per_era=1,
                photo_textures=False, normal_map=True, ground_floor=False,
            )
            textures = generate_facade_textures(out, facade_cfg=cfg)

        normals = [normal.name for _, normal in textures if normal is not None]
        self.assertTrue(normals, "no normal maps written to check")
        for name in normals:
            self.assertTrue(name.endswith(names["NormalMapSuffix"]), name)
        # And no colour texture would be imported as one.
        for colour, _ in textures:
            self.assertFalse(colour.name.endswith(names["NormalMapSuffix"]), colour.name)

    def test_the_roof_pages_are_known_by_the_name_they_get(self):
        """A page is sized to what it holds; imported as a colour texture it
        would be scaled to a power of two and the roofs blurred again."""
        from src import roofs

        names = self._constants("Editor/TerreinLabNames.cs")
        self.assertEqual(names["RoofPagePrefix"], f"{roofs.FILE_STEM}_")
        settings = (self.PACKAGE / "Editor" / "TerreinLabImportSettings.cs").read_text(encoding="utf-8")
        case = settings.split("case TextureRole.RoofPage:", 1)[1].split("break;", 1)[0]
        self.assertIn("TextureImporterNPOTScale.None", case)
        self.assertIn("SetLargeMaxSize", case)

    def test_the_tree_material_is_the_one_blender_hands_the_trees(self):
        import ast

        names = self._constants("Editor/TerreinLabNames.cs")
        tree = ast.parse((REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8"))

        def makes(node, material):
            return (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", "") == "make_textured_material"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == material
            )

        handed = [
            arg
            for call in ast.walk(tree)
            if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "build_trees"
            for arg in call.args
        ]
        self.assertTrue(
            any(makes(arg, names["TreeMaterial"]) for arg in handed),
            f"build_trees is no longer given {names['TreeMaterial']}",
        )

    def test_the_metadata_carries_what_marks_a_model(self):
        from types import SimpleNamespace

        from src.config import DEFAULTS
        from src.export import build_metadata

        names = self._constants("Editor/TerreinLabNames.cs")
        metadata = build_metadata(
            name="area",
            geo=GeoContext.from_bbox(BBox(136650, 455600, 137150, 456100)),
            terrain=SimpleNamespace(
                center_z_nap=5.1864, coverage_id="dtm_05m", resolution_m=0.5,
                grid_m=2.0, stats=lambda: {},
            ),
            aerial=SimpleNamespace(layer_title="Luchtfoto", to_dict=lambda: {"file": "aerial.png"}),
            buildings=SimpleNamespace(stats=lambda: {}),
            facade_cfg=DEFAULTS["facade"],
            lod="2.2",
            ahn_model="DTM",
        )
        # Through JSON, as the importer reads it.
        metadata = json.loads(json.dumps(metadata))
        self.assertEqual(metadata[names["JsonName"]], "area")
        self.assertEqual(metadata[names["JsonCrs"]], names["RdCrs"])
        self.assertEqual(metadata[names["JsonOriginRd"]], [136900.0, 455850.0])
        self.assertEqual(metadata[names["JsonGroundZOffsetNap"]], 5.1864)
        self.assertEqual(metadata[names["JsonBboxRd"]], [136650.0, 455600.0, 137150.0, 456100.0])
        self.assertEqual(metadata[names["JsonUnityAxis"]], names["UnityAxis"])

        # TerreinLabModel converts with the formulas the metadata documents.
        self.assertEqual(
            metadata["unity_import"]["local_to_rd"],
            "rd_x = local_x + origin_rd[0], rd_y = local_z + origin_rd[1]",
        )
        self.assertEqual(metadata["unity_import"]["local_to_nap"], "nap = local_y + ground_z_offset_nap")
        model = (self.PACKAGE / "Runtime" / "TerreinLabModel.cs").read_text(encoding="utf-8")
        self.assertIn(
            "localPosition.x + originRdX,\n"
            "                localPosition.z + originRdY,\n"
            "                localPosition.y + groundZOffsetNap",
            model,
        )

    def test_the_property_names_are_the_ones_blender_writes(self):
        keys = self._constants("Runtime/TerreinLabProperties.cs")
        self.assertEqual(
            set(keys),
            {"BagIdKey", "BuildingNameKey", "AddressKey", "AddressCountKey", "OccupantsKey",
             "BuildYearKey", "HeightMKey", "KindKey", "DetectedKey",
             "MaptileRoleKey", "MaptileGroundKey"},
        )
        process = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
        for key in keys.values():
            self.assertRegex(
                process, rf'\w+\["{re.escape(key)}"\] = ', f"process.py no longer sets {key}"
            )

class TestTraffic(unittest.TestCase):
    """Signs, lights and paint: built from fixtures, with no service asked."""

    @staticmethod
    def _road(width=7.0, length=200.0):
        """A straight east-west carriageway as one BGT wegdeel feature."""
        half = width / 2.0
        ring = [[0, -half], [length, -half], [length, half], [0, half], [0, -half]]
        return {
            "properties": {"functie": "rijbaan lokale weg", "relatieve_hoogteligging": 0},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        }

    @staticmethod
    def _osm(tags, node_tags=None, length=200.0):
        from src.osm_ways import OsmData, OsmNode, OsmWay

        points = np.array([[0.0, 0.0], [length / 2.0, 0.0], [length, 0.0]])
        data = OsmData(ways=[OsmWay(id=1, points=points, node_ids=(1, 2, 3), tags=tags)])
        if node_tags is not None:
            data.nodes.append(OsmNode(id=2, xy=(length / 2.0, 0.0), tags=node_tags))
        return data

    @staticmethod
    def _flat(x, y):
        return np.zeros(np.broadcast(np.asarray(x), np.asarray(y)).shape)

    def test_osm_elements_become_highways_in_rd(self):
        from src.osm_ways import parse_elements

        elements = [
            {"type": "node", "id": 1, "lon": 5.1100, "lat": 52.0850},
            {"type": "node", "id": 2, "lon": 5.1110, "lat": 52.0850,
             "tags": {"highway": "crossing", "crossing:markings": "zebra", "name": "x"}},
            {"type": "node", "id": 3, "lon": 5.1120, "lat": 52.0850},
            {"type": "way", "id": 9, "nodes": [1, 2, 3],
             "tags": {"highway": "tertiary", "lanes": "2"}},
            # A building is the registers' business.
            {"type": "way", "id": 10, "nodes": [1, 2, 3], "tags": {"building": "yes"}},
        ]
        data = parse_elements(elements)
        self.assertEqual([w.id for w in data.ways], [9])
        way = data.ways[0]
        # 0.001 degrees of longitude at 52 N is about 68 m, running east.
        self.assertAlmostEqual(way.points[1, 0] - way.points[0, 0], 68.5, delta=1.0)
        self.assertLess(abs(way.points[1, 1] - way.points[0, 1]), 2.0)
        self.assertTrue(130000 < way.points[0, 0] < 140000)
        self.assertEqual(len(data.nodes), 1)
        # Kept whole: a rack's capacity is a tag of its own.
        self.assertEqual(
            data.nodes[0].tags,
            {"highway": "crossing", "crossing:markings": "zebra", "name": "x"},
        )
        self.assertEqual([w.id for w in data.ways_through()[2]], [9])

    def test_osm_outage_is_empty_not_fatal(self):
        from unittest import mock

        from src import osm
        from src.osm_ways import fetch_osm_ways

        def down(*args, **kwargs):
            raise OSError("no route to host")

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(osm, "get_with_retry", down):
            data = fetch_osm_ways(BBox(136000, 455000, 136500, 455500), cache_dir=Path(tmp))
        self.assertFalse(data)
        self.assertEqual(data.source, "unavailable")

    def test_every_sign_series_has_a_face(self):
        from src.traffic import SHAPES, SIGN_FACES, face_cell, face_key, ATLAS_GRID

        for code in ("A1", "B6", "C2", "D2", "E9", "F6", "G11", "H1", "J16", "K14", "L8"):
            self.assertIsNotNone(face_key(code), code)
        self.assertEqual(face_key("A1", "30"), "A1-30")
        self.assertEqual(face_key("A1", "45"), "A1")
        self.assertEqual(face_key("E8-vracht"), "E")
        self.assertEqual(face_key("C22b"), "C")
        self.assertIsNone(face_key("onbekend-x"[0:0]))
        self.assertIsNone(face_key("9x"))
        cells = [face_cell(key) for key in SIGN_FACES]
        self.assertEqual(len(set(cells)), len(cells))
        self.assertLess(max(cells), ATLAS_GRID * ATLAS_GRID)
        for shape, _, _ in SIGN_FACES.values():
            outline = SHAPES[shape]
            # Counter-clockwise, or the plate faces away from its traffic.
            x, y = outline[:, 0], outline[:, 1]
            area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
            self.assertGreater(area, 0.0, shape)
            self.assertLessEqual(float(np.abs(outline).max()), 1.0 + 1e-9)

    def test_atlas_puts_each_colour_where_its_uv_points(self):
        from PIL import Image

        from src.traffic import FLAT_CELLS, face_uv, flat_uv, generate_traffic_texture, SHAPES

        with tempfile.TemporaryDirectory() as tmp:
            image = np.asarray(Image.open(generate_traffic_texture(Path(tmp))), dtype=float)
        height, width = image.shape[:2]

        def pixel(u, v):
            return image[int((1.0 - v) * height), int(u * width)]

        for name, (_, colour) in FLAT_CELLS.items():
            np.testing.assert_allclose(pixel(*flat_uv(name))[:3], colour, atol=3, err_msg=name)
        # No entry: red at the rim, the white bar through the middle.
        rim = face_uv("C2", SHAPES["disc"] * 0.85)
        self.assertGreater(pixel(*rim[4])[0], 150)
        self.assertLess(pixel(*rim[4])[1], 80)
        centre = face_uv("C2", np.zeros((1, 2)))[0]
        self.assertGreater(float(pixel(*centre).min()), 200)
        # A blue sign is blue.
        blue = face_uv("G11", np.array([[0.8, 0.8]]))[0]
        self.assertGreater(pixel(*blue)[2], pixel(*blue)[0] + 80)

    def test_carriageway_is_measured_kerb_to_kerb(self):
        from src.traffic import carriageways

        tunnel = self._road()
        tunnel["properties"]["relatieve_hoogteligging"] = -1
        tunnel["geometry"]["coordinates"][0] = [
            [x, y + 100] for x, y in tunnel["geometry"]["coordinates"][0]
        ]
        footway = {
            "properties": {"functie": "voetpad"},
            "geometry": {"type": "Polygon",
                         "coordinates": [[[0, 3.5], [200, 3.5], [200, 6], [0, 6], [0, 3.5]]]},
        }
        road, cycle = carriageways([self._road(), tunnel, footway])
        self.assertTrue(road)
        self.assertFalse(cycle)
        lo, hi = road.section((100.0, 1.0), (0.0, 1.0))
        self.assertAlmostEqual(lo, -4.5, delta=0.05)
        self.assertAlmostEqual(hi, 2.5, delta=0.05, msg="stops at the kerb, not the footway")
        self.assertIsNone(road.section((100.0, 30.0), (0.0, 1.0)), "not on a road")
        self.assertIsNone(road.section((100.0, 100.0), (0.0, 1.0)), "the tunnel is not up here")
        # Looking along the road finds no kerb at all.
        self.assertIsNone(road.section((100.0, 0.0), (1.0, 0.0)))

    def test_lane_lines_follow_the_lane_count(self):
        from src.traffic import GroundPaint, carriageways, paint_lanes

        road, _ = carriageways([self._road(7.0)])
        paint = GroundPaint()
        stats = paint_lanes(paint, self._osm({"highway": "tertiary", "lanes": "2"}), road)
        self.assertEqual(stats["laned_ways"], 1)
        self.assertGreater(stats["lane_line_m"], 80.0)
        vertices, faces, _ = paint.mesh(self._flat, 0.03).arrays()
        # One line, down the middle, a hand's width wide and just off the road.
        self.assertLess(float(np.abs(vertices[:, 1]).max()), 0.06)
        np.testing.assert_allclose(vertices[:, 2], 0.03)
        tri = vertices[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.assertTrue((normals[:, 2] > 0).all(), "paint faces up")

        # Three lanes need two lines; a road only wide enough for one lane gets none.
        paint = GroundPaint()
        road9, _ = carriageways([self._road(9.6)])
        paint_lanes(paint, self._osm({"highway": "tertiary", "lanes": "3", "oneway": "yes"}), road9)
        ys = paint.mesh(self._flat, 0.0).arrays()[0][:, 1]
        self.assertEqual(sorted(set(np.round(np.round(ys / 1.6) * 1.6, 1))), [-1.6, 1.6])
        for tags, width in (
            ({"highway": "tertiary", "lanes": "2"}, 3.5),
            ({"highway": "tertiary", "lanes": "2"}, 14.0),
            ({"highway": "tertiary", "lanes": "2", "lane_markings": "no"}, 7.0),
            ({"highway": "tertiary", "lanes": "1"}, 7.0),
            ({"highway": "footway", "lanes": "2"}, 7.0),
        ):
            paint = GroundPaint()
            narrow, _ = carriageways([self._road(width)])
            paint_lanes(paint, self._osm(tags), narrow)
            self.assertEqual(len(paint), 0, (tags, width))
        # A line stops short of a zebra.
        paint = GroundPaint()
        paint_lanes(paint, self._osm({"highway": "tertiary", "lanes": "2"}), road,
                    crossings=[{"rd": [100.0, 0.0]}])
        xs = paint.mesh(self._flat, 0.0).arrays()[0][:, 0]
        self.assertFalse(((xs > 97.5) & (xs < 102.5)).any())
        self.assertTrue((xs < 90).any() and (xs > 110).any())
        # And nothing outside the area, however far the way runs.
        paint = GroundPaint()
        paint_lanes(paint, self._osm({"highway": "tertiary", "lanes": "2"}), road,
                    BBox(0, -10, 50, 10))
        self.assertLess(float(paint.mesh(self._flat, 0.0).arrays()[0][:, 0].max()), 52.0)

    def test_crossings_are_painted_as_tagged(self):
        from src.traffic import GroundPaint, carriageways, crossing_style, paint_crossings

        self.assertEqual(crossing_style({"crossing:markings": "zebra"}), "zebra")
        self.assertEqual(crossing_style({"crossing": "zebra"}), "zebra")
        self.assertEqual(crossing_style({"crossing": "uncontrolled"}), "zebra")
        self.assertEqual(
            crossing_style({"crossing": "traffic_signals", "crossing:markings": "zebra"}), "zebra"
        )
        self.assertEqual(crossing_style({"crossing": "traffic_signals"}), "dashes")
        self.assertEqual(crossing_style({"crossing:markings": "dashes"}), "dashes")
        self.assertEqual(crossing_style({"crossing": "unmarked"}), "")
        self.assertEqual(crossing_style({"crossing:markings": "no", "crossing": "marked"}), "")

        road, cycle = carriageways([self._road(7.0)])
        paint = GroundPaint()
        stats, records = paint_crossings(
            paint,
            self._osm({"highway": "tertiary"}, {"highway": "crossing", "crossing:markings": "zebra"}),
            road, cycle,
        )
        self.assertEqual(stats["zebras"], 1)
        self.assertEqual(records[0]["style"], "zebra")
        self.assertAlmostEqual(records[0]["width_m"], 7.0, delta=0.1)
        vertices = paint.mesh(self._flat, 0.0).arrays()[0]
        # Across the whole road but not onto the kerb, and 4 m along it.
        self.assertLess(float(np.abs(vertices[:, 1]).max()), 3.5)
        self.assertGreater(float(np.abs(vertices[:, 1]).max()), 3.0)
        self.assertAlmostEqual(float(np.ptp(vertices[:, 0])), 4.0, places=6)
        self.assertAlmostEqual(float(vertices[:, 0].mean()), 100.0, delta=0.01)

        # A hump gets its blocks; a bare crossing gets nothing.
        for node_tags, key in (({"traffic_calming": "hump"}, "humps"),
                               ({"highway": "crossing", "crossing": "traffic_signals"},
                                "dashed_crossings")):
            paint = GroundPaint()
            stats, _ = paint_crossings(paint, self._osm({"highway": "tertiary"}, node_tags), road, cycle)
            self.assertEqual(stats[key], 1, node_tags)
            self.assertGreater(len(paint), 0)
        paint = GroundPaint()
        paint_crossings(
            paint, self._osm({"highway": "tertiary"}, {"highway": "crossing", "crossing": "unmarked"}),
            road, cycle,
        )
        self.assertEqual(len(paint), 0)

    def test_give_way_teeth_cross_the_lane_and_point_at_the_driver(self):
        from src.traffic import GroundPaint, Sign, carriageways, paint_give_way

        road, cycle = carriageways([self._road(7.0)])
        east = np.array([1.0, 0.0])
        signs = [Sign((60.0, -4.5), "B6"), Sign((60.5, 4.5), "B6"), Sign((120.0, -4.5), "B7"),
                 Sign((150.0, -4.5), "C2")]
        directions = np.array([east, east, east, east])
        points = [np.array([60.0, 0.0]), np.array([60.5, 0.0]), np.array([120.0, 0.0]),
                  np.array([150.0, 0.0])]
        paint = GroundPaint()
        stats = paint_give_way(paint, signs, directions, points, road, cycle)
        self.assertEqual(stats, {"give_way_lines": 1, "stop_lines": 1},
                         "two signs on one lane are one line")
        vertices, faces, _ = paint.mesh(self._flat, 0.0).arrays()
        teeth = vertices[vertices[:, 0] < 100.0]
        # Driving east keeps right: the southern half, and the points face west.
        self.assertLess(float(teeth[:, 1].max()), 0.01)
        self.assertGreater(float(teeth[:, 1].min()), -3.5)
        self.assertAlmostEqual(float(teeth[:, 0].min()), 60.0 - 0.6, places=6)
        self.assertAlmostEqual(float(teeth[:, 0].max()), 60.0, places=6)
        tri = vertices[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.assertTrue((normals[:, 2] > 0).all())
        # A lane too narrow for two directions is crossed whole.
        lane, _ = carriageways([self._road(3.5)])
        paint = GroundPaint()
        paint_give_way(paint, signs[:1], directions[:1], points[:1], lane, cycle)
        ys = paint.mesh(self._flat, 0.0).arrays()[0][:, 1]
        self.assertGreater(float(ys.max()), 1.0)
        self.assertLess(float(ys.min()), -1.0)

    def test_signals_stand_right_of_their_traffic(self):
        from src.traffic import RoadIndex, carriageways, place_signals, signal_mesh

        line = np.array([[0.0, 0.0], [200.0, 0.0]])
        roads = RoadIndex([line])
        road, _ = carriageways([self._road(7.0)])
        osm = self._osm({"highway": "tertiary"}, {"highway": "traffic_signals"})
        # A surveyed pole south of the road serves traffic driving east.
        positions, directions, stats = place_signals(np.array([[100.0, -4.2]]), osm, roads, road)
        self.assertEqual(stats, {"surveyed": 1, "from_osm": 0}, "the survey wins near its poles")
        np.testing.assert_allclose(directions[0], [1.0, 0.0], atol=1e-9)
        # None surveyed: one pole per approach, each on its own kerb.
        positions, directions, stats = place_signals(np.zeros((0, 2)), osm, roads, road)
        self.assertEqual(stats["from_osm"], 2)
        for position, direction in zip(positions, directions):
            rightward = np.array([direction[1], -direction[0]])
            self.assertAlmostEqual(float((position - [100.0, 0.0]) @ rightward), 4.2, delta=0.1)
        one_way = self._osm({"highway": "tertiary", "oneway": "yes"}, {"highway": "traffic_signals"})
        self.assertEqual(place_signals(np.zeros((0, 2)), one_way, roads, road)[2]["from_osm"], 1)

        vertices, faces, uv = signal_mesh(positions[:1], directions[:1], np.array([1.0])).arrays()
        self.assertAlmostEqual(float(vertices[:, 2].min()), 1.0, places=6)
        self.assertAlmostEqual(float(vertices[:, 2].max()), 1.0 + 3.4, delta=0.01)
        from src.traffic import flat_uv
        for colour in ("red", "amber", "green"):
            self.assertTrue((np.abs(uv - flat_uv(colour)).sum(axis=1) < 1e-9).any(), colour)

    def test_covers_lie_where_the_bgt_has_them(self):
        from src.traffic import GroundPaint, RoadIndex, paint_covers

        def put(kind, x, y):
            return {"properties": {"plus_type": kind},
                    "geometry": {"type": "Point", "coordinates": [x, y]}}

        paint = GroundPaint()
        stats = paint_covers(
            paint,
            [put("inspectie- / rioolput", 10, 0), put("kolk", 20, 3), put("niet-bgt", 30, 0),
             put("kolk", 500, 0)],
            BBox(0, -10, 100, 10),
            RoadIndex([np.array([[0.0, 0.0], [0.0, 100.0]])]),
        )
        self.assertEqual(stats, {"manholes": 1, "gullies": 1, "hydrants": 0})
        vertices = paint.mesh(self._flat, 0.015).arrays()[0]
        gully = vertices[vertices[:, 0] > 15]
        # Lengthways along the road, which here runs north.
        self.assertGreater(float(np.ptp(gully[:, 1])), float(np.ptp(gully[:, 0])))

    def test_stage_builds_from_fixtures_and_survives_outages(self):
        from unittest import mock

        from src import traffic as module
        from src.signs import Sign, SignSet
        from src.traffic import build_traffic, write_traffic_list
        from src.validate import CheckReport, check_traffic

        bbox = BBox(0, -50, 200, 50)
        osm = self._osm({"highway": "tertiary", "lanes": "2"},
                        {"highway": "crossing", "crossing:markings": "zebra"})

        def fetch_bgt(collection, bbox, **kwargs):
            if collection == "wegdeel":
                return [self._road(7.0)], None
            if collection == "paal":
                return [{"properties": {"plus_type": "verkeersregelinstallatiepaal"},
                         "geometry": {"type": "Point", "coordinates": [100.0, -4.2]}}], None
            if collection == "put":
                return [{"properties": {"plus_type": "kolk"},
                         "geometry": {"type": "Point", "coordinates": [40.0, 3.3]}}], None
            raise AssertionError(collection)

        class Terrain:
            def surface(self, x, y):
                return np.full(np.broadcast(np.asarray(x), np.asarray(y)).shape, 5.0)

        # As the signs stage places them: the traffic drives east, so the
        # faces look west, back down the road.
        signs = SignSet(signs=[Sign(60.0, -4.5, "B6", facing=np.pi),
                               Sign(30.0, -4.5, "A1", black="30", facing=np.pi)])
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("src.osm_ways.fetch_osm_ways", lambda *a, **k: osm):
            result = build_traffic(
                bbox, Path(tmp), traffic_cfg={}, terrain=Terrain(), fetch_bgt=fetch_bgt,
                deck_at=lambda x, y: np.where(np.asarray(x) > 150, 9.0, np.nan),
                signs=signs,
            )
            self.assertTrue((Path(tmp) / "traffic.npz").is_file())
            with np.load(Path(tmp) / "traffic.npz") as saved:
                for name in ("signals", "markings", "covers"):
                    self.assertGreater(len(saved[f"{name}_faces"]), 0, name)
                    self.assertEqual(len(saved[f"{name}_uv"]), len(saved[f"{name}_vertices"]))
            listed = json.loads(
                write_traffic_list(result, GeoContext.from_bbox(bbox), Path(tmp)).read_text()
            )
        self.assertNotIn("signs", result.meshes)
        self.assertEqual(result.counts["signals"], 1)
        self.assertEqual(result.counts["zebras"], 1)
        self.assertEqual(result.counts["give_way_lines"], 1)
        self.assertEqual(result.counts["gullies"], 1)
        self.assertTrue(result.used_osm)
        # The sign posts are the signs stage's to drop; the signal poles here.
        self.assertEqual(result.replaces, {"verkeersregelinstallatiepaal"})
        markings = result.meshes["markings"][0]
        # On the ground at 5 m, on the bridge deck at 9 m beyond x = 150.
        np.testing.assert_allclose(markings[markings[:, 0] < 150, 2], 5.03)
        np.testing.assert_allclose(markings[markings[:, 0] > 150, 2], 9.03)
        self.assertEqual(listed["signals"][0]["local"]["x"], listed["signals"][0]["rd"][0] - 100.0)
        self.assertEqual(len(listed["crossings"]), 1)

        report = CheckReport()
        check_traffic(report, result, bbox)
        self.assertTrue(all(check.passed for check in report.checks), report.checks)

        # Every service away: an empty result, and no exception.
        def down(*args, **kwargs):
            raise OSError("unreachable")

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("src.osm.get_with_retry", down), \
                mock.patch.object(module, "get_with_retry", down):
            empty = build_traffic(bbox, Path(tmp), traffic_cfg={}, terrain=Terrain(), fetch_bgt=down)
            self.assertEqual(len(empty), 0)
            self.assertFalse((Path(tmp) / "traffic.npz").exists())

    def test_furniture_leaves_what_traffic_drew(self):
        from unittest import mock

        from src import furniture
        from src.config import DEFAULTS

        def fetch(collection, bbox, **kwargs):
            if collection != "paal":
                return [], None
            return [
                {"properties": {"plus_type": kind},
                 "geometry": {"type": "Point", "coordinates": [10.0 + i, 10.0]}}
                for i, kind in enumerate(
                    ("lichtmast", "verkeersbordpaal", "verkeersregelinstallatiepaal")
                )
            ], None

        class Terrain:
            def surface(self, x, y):
                return np.zeros(len(x))

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(furniture, "fetch_current", fetch):
            everything = furniture.build_furniture(
                BBox(0, 0, 100, 100), Path(tmp), furniture_cfg=DEFAULTS["furniture"], terrain=Terrain()
            )
            rest = furniture.build_furniture(
                BBox(0, 0, 100, 100), Path(tmp), furniture_cfg=DEFAULTS["furniture"], terrain=Terrain(),
                skip_types={"verkeersbordpaal", "verkeersregelinstallatiepaal"},
            )
        self.assertEqual(len(everything), 3)
        self.assertEqual(len(rest), 1)

    def test_sources_and_config_carry_the_three_layers(self):
        """Lights, paint and covers are the traffic stage's; the signs stay
        the signs stage's own source and setting."""
        from src.config import DEFAULTS
        from src.sources import BY_ID, apply_selection, down_sources, enabled_sources
        import copy

        for key in ("signals", "markings", "covers"):
            self.assertIs(DEFAULTS["traffic"][key], True)
            self.assertIn(key, BY_ID)
        self.assertNotIn("signs", DEFAULTS["traffic"])
        self.assertEqual(BY_ID["signs"].toggles, (("signs", "enabled"),))
        self.assertTrue(BY_ID["markings"].soft and BY_ID["chargers"].soft)
        self.assertFalse(BY_ID["buildings"].soft)
        config = apply_selection(copy.deepcopy(DEFAULTS), {"markings"})
        self.assertTrue(config["traffic"]["markings"])
        self.assertFalse(config["traffic"]["covers"])
        ids = {s.id for s in enabled_sources(config)}
        self.assertIn("markings", ids)
        self.assertNotIn("covers", ids)
        down = down_sources(DEFAULTS, {}, [BY_ID["markings"]])
        self.assertEqual([s.id for s in down], ["markings"])

    def test_attribution_credits_openstreetmap_only_when_used(self):
        from src.export import write_attribution

        with tempfile.TemporaryDirectory() as tmp:
            plain = write_attribution(Path(tmp)).read_text(encoding="utf-8")
            credited = write_attribution(Path(tmp), osm=True).read_text(encoding="utf-8")
        self.assertNotIn("OpenStreetMap", plain)
        self.assertIn("OpenStreetMap contributors", credited)
        self.assertIn("ODbL", credited)
        self.assertIn("NDW", credited)

    def test_blender_stage_knows_the_traffic_objects(self):
        from src.traffic import OBJECTS

        source = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
        for name in OBJECTS:
            self.assertIn(f'("{name}", ', source)
        self.assertIn('("traffic", "traffic")', source, "the atlas is copied beside the FBX")


class TestStreetFurniture(unittest.TestCase):
    """The furniture stage's sources, merging and facing, without a service."""

    @staticmethod
    def _blender(*names):
        import re

        source = (REPO_ROOT / "blender" / "process.py").read_text()
        namespace = {"np": np}
        for name in ("_box", "_ring_solid", "_furniture_pieces", *names):
            body = re.search(rf"\ndef {name}\(.*?\n(?=\ndef )", source, re.S)
            exec(body.group(0), namespace)  # noqa: S102 - our own source, in a test
        return namespace

    def test_ring_solids_face_outwards(self):
        """Posts, bins and wheels are seen from outside; a face wound the
        wrong way is a hole in Unity, which culls back faces."""
        ring = self._blender()["_ring_solid"]
        for axis, side in (((0, 0, 1), (1, 0, 0)), ((1, 0, 0), (0, 1, 0))):
            vertices, faces = ring(2.0, 3.0, 4.0, np.array(axis, float), np.array(side, float),
                                   0.5, 0.25, 8)
            centre = vertices.mean(axis=0)
            tri = vertices[faces]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            outward = tri.mean(axis=1) - centre
            self.assertTrue(((normals * outward).sum(axis=1) > 0).all(), axis)
            self.assertEqual(len(faces), 8 * 2 + 6 * 2)

    def test_a_wheel_is_a_ring_seen_from_outside(self):
        ring = self._blender()["_ring_solid"]
        axis = np.array([1.0, 0.0, 0.0])
        vertices, faces = ring(0.0, 0.0, 0.5, axis, np.array([0.0, 1.0, 0.0]), 0.33, 0.02, 6, 0.05)
        self.assertEqual(len(faces), 6 * 8)
        tri = vertices[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        centres = tri.mean(axis=1) - np.array([0.0, 0.0, 0.5])
        along = centres @ axis
        radial = centres - along[:, None] * axis
        distance = np.linalg.norm(radial, axis=1)
        unit = normals / np.linalg.norm(normals, axis=1)[:, None]
        cap = np.abs(unit @ axis) > 0.9
        # Centroids of the outer faces sit at 0.29 m, of the inner at 0.25.
        outer = ~cap & (distance > 0.27)
        inner = ~cap & (distance <= 0.27)
        self.assertEqual((int(outer.sum()), int(inner.sum()), int(cap.sum())), (12, 12, 24))
        self.assertTrue(((normals[outer] * radial[outer]).sum(axis=1) > 0).all())
        self.assertTrue(((normals[inner] * radial[inner]).sum(axis=1) < 0).all())
        self.assertTrue(((normals[cap] @ axis) * along[cap] > 0).all())

    def test_points_on_the_road_go_to_the_kerb(self):
        from src.traffic import carriageways

        road, _ = carriageways([{
            "properties": {"functie": "rijbaan lokale weg"},
            "geometry": {"type": "Polygon",
                         "coordinates": [[[0, -3.5], [100, -3.5], [100, 3.5], [0, 3.5], [0, -3.5]]]},
        }])
        moved = road.push_off((50.0, 2.5))
        self.assertAlmostEqual(float(moved[1]), 3.5 + 0.6, delta=0.05)
        self.assertAlmostEqual(float(moved[0]), 50.0, delta=0.05)
        self.assertIsNone(road.push_off((50.0, 10.0)), "already off the road")

    def test_furniture_faces_its_street(self):
        from src.furniture import (
            KIND_BENCH, KIND_FLAGPOLE, KIND_LAMP, facing_spin,
        )
        from src.traffic import RoadIndex

        roads = RoadIndex([np.array([[0.0, 0.0], [100.0, 0.0]])])
        # A bench north of an east-west road runs along it, its front south.
        spin = facing_spin(KIND_BENCH, (50.0, 4.0), roads)
        x_axis = np.array([np.cos(spin), np.sin(spin)])
        front = np.array([-x_axis[1], x_axis[0]])
        self.assertAlmostEqual(abs(x_axis[0]), 1.0, places=6)
        np.testing.assert_allclose(front, [0.0, -1.0], atol=1e-9)
        # The same bench south of the road turns round.
        spin = facing_spin(KIND_BENCH, (50.0, -4.0), roads)
        np.testing.assert_allclose(
            [-np.sin(spin), np.cos(spin)], [0.0, 1.0], atol=1e-9
        )
        # A lamp's arm reaches over the road.
        spin = facing_spin(KIND_LAMP, (50.0, 4.0), roads)
        np.testing.assert_allclose([np.cos(spin), np.sin(spin)], [0.0, -1.0], atol=1e-9)
        # Nothing says which way a flagpole faces, or a bench in a park.
        self.assertTrue(np.isnan(facing_spin(KIND_FLAGPOLE, (50.0, 4.0), roads)))
        self.assertTrue(np.isnan(facing_spin(KIND_BENCH, (50.0, 400.0), roads)))
        self.assertTrue(np.isnan(facing_spin(KIND_BENCH, (50.0, 4.0), None)))

    def test_openstreetmap_tags_and_what_they_refuse(self):
        from src.furniture import (
            KIND_ART, KIND_BIKE_RACK, KIND_BIN, KIND_CAMERA, KIND_INFO_BOARD,
            KIND_PARKING_METER, osm_kind,
        )

        self.assertEqual(osm_kind({"amenity": "waste_basket"})[0], KIND_BIN)
        self.assertEqual(osm_kind({"tourism": "artwork", "artwork_type": "statue"})[0], KIND_ART)
        self.assertIsNone(osm_kind({"tourism": "artwork", "artwork_type": "mural"}))
        self.assertEqual(osm_kind({"amenity": "bicycle_parking"})[0], KIND_BIKE_RACK)
        self.assertIsNone(osm_kind({"amenity": "bicycle_parking", "bicycle_parking": "underground"}))
        self.assertIsNone(osm_kind({"amenity": "bicycle_parking", "level": "-1"}))
        self.assertEqual(osm_kind({"tourism": "information", "information": "board"})[0], KIND_INFO_BOARD)
        self.assertIsNone(osm_kind({"tourism": "information", "information": "office"}))
        self.assertEqual(
            osm_kind({"amenity": "vending_machine", "vending": "parking_tickets"})[0],
            KIND_PARKING_METER,
        )
        self.assertIsNone(osm_kind({"amenity": "vending_machine", "vending": "drinks"}))
        self.assertEqual(osm_kind({"man_made": "surveillance"})[0], KIND_CAMERA)
        self.assertIsNone(osm_kind({"man_made": "surveillance", "camera:mount": "wall"}))
        self.assertIsNone(osm_kind({"shop": "bakery"}))

    def test_other_sources_fill_in_behind_the_bgt(self):
        from src.furniture import KIND_BENCH, KIND_BIN, _Item, merge_sources

        bgt = [_Item(0.0, 0.0, KIND_BENCH, "bgt")]
        extra = [
            _Item(2.0, 0.0, KIND_BENCH, "osm"),    # the same bench, mapped twice
            _Item(30.0, 0.0, KIND_BENCH, "osm"),   # a bench the BGT lacks
            _Item(1.0, 0.0, KIND_BIN, "osm"),      # a bin beside the bench
            _Item(1.5, 0.0, KIND_BIN, "osm"),      # and the same bin again
        ]
        kept = merge_sources(bgt, extra)
        self.assertEqual(
            sorted((i.kind, i.x) for i in kept),
            sorted([(KIND_BENCH, 0.0), (KIND_BENCH, 30.0), (KIND_BIN, 1.0)]),
        )

    def test_chargers_are_read_with_their_connectors(self):
        from src.furniture import KIND_CHARGER, parse_chargers

        def location(lon, lat, *totals):
            return {
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {"availabilities": [{"total": t} for t in totals]},
            }

        items = parse_chargers(
            [location(5.11, 52.085, 2, 1), location(5.11, 52.086), location(4.0, 51.0, 2)],
            BBox(130000, 450000, 140000, 460000),
        )
        self.assertEqual([i.kind for i in items], [KIND_CHARGER, KIND_CHARGER])
        self.assertEqual([i.size for i in items], [3.0, 1.0])
        self.assertTrue(all(130000 < i.x < 140000 for i in items))

    def test_light_points_hang_on_facades(self):
        import shapely

        from src.furniture import (
            KIND_LAMP, KIND_WALL_LAMP, Footprints, _hang_on_walls, _Item,
        )

        house = shapely.box(0.0, 0.0, 10.0, 8.0)
        footprints = Footprints(polygons=[house])
        self.assertTrue(footprints.inside((5.0, 4.0)))
        self.assertFalse(footprints.inside((5.0, 9.0)))
        items = [
            _Item(5.0, 8.6, KIND_LAMP, "bgt_light_point"),    # on the north facade
            _Item(5.0, 30.0, KIND_LAMP, "bgt_light_point"),   # out in the street
            _Item(40.0, 40.0, KIND_LAMP, "bgt"),              # a mast
            _Item(40.3, 40.0, KIND_LAMP, "bgt_light_point"),  # the same light again
        ]
        hung = _hang_on_walls(items, footprints)
        self.assertEqual(hung, 1)
        self.assertEqual(len(items), 3)
        wall = [i for i in items if i.kind == KIND_WALL_LAMP][0]
        # The arm reaches out of the house: north.
        np.testing.assert_allclose([np.cos(wall.spin), np.sin(wall.spin)], [0.0, 1.0], atol=1e-6)
        self.assertEqual(
            sorted(i.kind for i in items), sorted([KIND_WALL_LAMP, KIND_LAMP, KIND_LAMP])
        )

    def test_a_bicycle_parking_area_becomes_racks(self):
        from src.furniture import KIND_BIKE_RACK, _osm_items
        from src.osm_ways import OsmData, OsmWay

        ring = np.array([[0.0, 0.0], [21.0, 0.0], [21.0, 4.5], [0.0, 4.5], [0.0, 0.0]])
        osm = OsmData(areas=[OsmWay(1, ring, (1, 2, 3, 4, 1),
                                    {"amenity": "bicycle_parking", "capacity": "40"})])
        items = _osm_items(osm, BBox(-10, -10, 40, 40))
        self.assertTrue(items)
        self.assertTrue(all(i.kind == KIND_BIKE_RACK for i in items))
        self.assertEqual(sum(i.size for i in items), 40)
        # Two rows of racks across the 4.5 m, running the long way.
        self.assertEqual(len({round(i.y, 3) for i in items}), 2)
        self.assertTrue(all(abs(np.cos(i.spin)) > 0.99 for i in items))

    def test_hydrant_lids_get_a_yellow_frame(self):
        from src.traffic import GroundPaint, RoadIndex, flat_uv, paint_covers

        paint = GroundPaint()
        stats = paint_covers(
            paint,
            [{"properties": {"plus_type": "brandkraan / -put"},
              "geometry": {"type": "Point", "coordinates": [10.0, 0.0]}}],
            BBox(0, -10, 100, 10),
            RoadIndex([np.array([[0.0, 0.0], [100.0, 0.0]])]),
        )
        self.assertEqual(stats["hydrants"], 1)
        vertices, _faces, uv = paint.mesh(lambda x, y: np.zeros(np.shape(x)), 0.0).arrays()
        yellow = np.abs(uv - flat_uv("yellow")).sum(axis=1) < 1e-9
        self.assertTrue(yellow.any() and (~yellow).any())
        # The frame goes round the lid, it does not lie under it.
        self.assertLess(float(vertices[yellow, 0].min()), float(vertices[~yellow, 0].min()))


class TestRoadPaint(unittest.TestCase):
    """Stop lines, parking stalls and road symbols, from fixtures."""

    @staticmethod
    def _surface(ring, function="rijbaan lokale weg"):
        return {
            "properties": {"functie": function, "relatieve_hoogteligging": 0},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        }

    def _road(self, width=7.0, length=200.0, function="rijbaan lokale weg"):
        h = width / 2.0
        return self._surface(
            [[0, -h], [length, -h], [length, h], [0, h], [0, -h]], function
        )

    @staticmethod
    def _flat(x, y):
        return np.zeros(np.broadcast(np.asarray(x), np.asarray(y)).shape)

    def test_a_signalled_junction_lights_its_approaches_only(self):
        from src.osm_ways import OsmData, OsmNode, OsmWay
        from src.traffic import SIGNAL_SETBACK_M, RoadIndex, carriageways, place_signals

        # An east-west road through the junction at (100, 0), and a road
        # from the south that ends there.
        through = OsmWay(1, np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]]), (1, 2, 3),
                         {"highway": "tertiary"})
        ending = OsmWay(2, np.array([[100.0, -100.0], [100.0, 0.0]]), (4, 2),
                        {"highway": "residential"})
        osm = OsmData(ways=[through, ending],
                      nodes=[OsmNode(2, (100.0, 0.0), {"highway": "traffic_signals"})])
        road, _ = carriageways([self._road(7.0)])
        stops: list = []
        positions, directions, stats = place_signals(
            np.zeros((0, 2)), osm, RoadIndex([through.points]), road, stops=stops
        )
        # Two ways in from the east-west road, one from the south; none for
        # traffic leaving southwards.
        self.assertEqual(stats["from_osm"], 3)
        self.assertEqual(len(stops), 3)
        for stop, direction in zip(stops, directions):
            np.testing.assert_allclose(
                stop + direction * SIGNAL_SETBACK_M, [100.0, 0.0], atol=1e-9
            )
        self.assertTrue(any(np.allclose(d, [0.0, 1.0]) for d in directions))
        self.assertFalse(any(np.allclose(d, [0.0, -1.0]) for d in directions))

    def test_stop_lines_cross_the_lanes_the_light_stops(self):
        from src.traffic import (
            KERB_INSET_M, STOP_BEFORE_M, GroundPaint, carriageways, paint_stop_lines,
        )

        road, cycle = carriageways([self._road(7.0)])
        east = np.array([1.0, 0.0])
        paint = GroundPaint()
        stats = paint_stop_lines(
            paint, [np.array([60.0, 0.0]), np.array([61.0, 0.0]), None],
            np.array([east, east, east]), road, cycle,
        )
        self.assertEqual(stats["stop_lines_at_lights"], 1, "two heads, one line")
        vertices = paint.mesh(self._flat, 0.0).arrays()[0]
        self.assertAlmostEqual(float(vertices[:, 0].mean()), 60.0 - STOP_BEFORE_M, places=6)
        # The right-hand half of the road, short of the kerb.
        self.assertAlmostEqual(float(vertices[:, 1].min()), -3.5 + KERB_INSET_M, delta=0.03)
        self.assertAlmostEqual(float(vertices[:, 1].max()), 0.0, delta=0.03)

    def test_parking_bays_are_cut_into_stalls(self):
        from src.traffic import GroundPaint, paint_parking_bays

        strip = self._surface(
            [[0, 10], [22.4, 10], [22.4, 12], [0, 12], [0, 10]], "parkeervlak"
        )
        deep = self._surface(
            [[0, 20], [13, 20], [13, 25], [0, 25], [0, 20]], "parkeervlak"
        )
        paint = GroundPaint()
        stats = paint_parking_bays(paint, [strip, deep, self._road()], BBox(-10, -10, 100, 100))
        self.assertEqual(stats["parking_bays"], 2)
        # Four stalls nose to tail: three lines between them. Five side by
        # side: four.
        self.assertEqual(stats["stall_lines"], 3 + 4)
        vertices = paint.mesh(self._flat, 0.0).arrays()[0]
        in_strip = vertices[vertices[:, 1] < 15]
        self.assertTrue(set(np.round(np.unique(np.round(in_strip[:, 0], 1)), 0)) >= {6.0, 11.0, 17.0})
        self.assertGreater(float(in_strip[:, 1].min()), 10.0)
        self.assertLess(float(in_strip[:, 1].max()), 12.0)

    def test_cycle_tracks_get_bicycles_pointing_the_way_they_ride(self):
        from src.osm_ways import OsmData, OsmWay
        from src.traffic import (
            GroundPaint, carriageways, cell_rect, paint_symbols, symbol_cell,
        )

        track = self._road(2.0, function="fietspad")
        road, cycle = carriageways([track])
        osm = OsmData(ways=[OsmWay(1, np.array([[0.0, 0.0], [200.0, 0.0]]), (1, 2),
                                   {"highway": "cycleway", "oneway": "yes"})])
        paint = GroundPaint()
        stats = paint_symbols(paint, osm, None, road, cycle)
        self.assertEqual(stats["bike_symbols"], 4)
        vertices, faces, uv = paint.mesh(self._flat, 0.0).arrays()
        u0, v0, u1, v1 = cell_rect(symbol_cell("bike"))
        self.assertTrue(((uv[:, 0] >= u0) & (uv[:, 0] <= u1)).all())
        # The top of the symbol is at the far end: east, the way it is ridden.
        top = uv[:, 1] > (v0 + v1) / 2.0
        first = vertices[:4]
        self.assertGreater(float(first[top[:4], 0].mean()), float(first[~top[:4], 0].mean()))
        tri = vertices[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.assertTrue((normals[:, 2] > 0).all())
        # Wide enough and two-way: one each way.
        _, wide = carriageways([self._road(3.0, function="fietspad")])
        osm.ways[0].tags["oneway"] = "no"
        paint = GroundPaint()
        self.assertEqual(paint_symbols(paint, osm, None, road, wide)["bike_symbols"], 8)

    def test_symbols_are_white_on_nothing(self):
        from PIL import Image

        from src.traffic import (
            ATLAS_GRID, FLAT_CELLS, cell_rect, generate_traffic_texture, symbol_cell,
        )

        with tempfile.TemporaryDirectory() as tmp:
            image = np.asarray(Image.open(generate_traffic_texture(Path(tmp))))
        self.assertEqual(image.shape[2], 4)
        size = image.shape[0]

        def pixel(u, v):
            return image[min(size - 1, int((1.0 - v) * size)), min(size - 1, int(u * size))]

        u0, v0, u1, v1 = cell_rect(symbol_cell("arrow"))
        self.assertEqual(int(pixel(u0 + 0.002, v0 + 0.002)[3]), 0, "the corner is clear")
        shaft = pixel((u0 + u1) / 2.0, v0 + (v1 - v0) * 0.3)
        self.assertEqual(int(shaft[3]), 255)
        self.assertGreater(int(shaft[:3].min()), 240)
        cell = FLAT_CELLS["white"][0]
        self.assertEqual(int(pixel(*[(a + b) / 2 for a, b in zip(cell_rect(cell)[:2], cell_rect(cell)[2:])])[3]), 255)
        self.assertEqual(size, ATLAS_GRID * 128)


class TestWaterBridges(unittest.TestCase):
    """Bridge bodies, arches and the water boards' register, from fixtures."""

    class _Terrain:
        def __init__(self, z=2.0):
            self.z = z

        def sample(self, x, y):
            return np.full(np.broadcast(np.asarray(x), np.asarray(y)).shape, self.z)

    @staticmethod
    def _canal(width=10.0, level=0.6):
        """A canal running north-south, `width` wide, centred on x = 0."""
        from src.surfaces import WaterBody

        h = width / 2.0
        ring = np.array([[-h, -100.0], [h, -100.0], [h, 100.0], [-h, 100.0], [-h, -100.0]])
        return [WaterBody(rings=[ring], level_nap=level, area_m2=width * 200.0, measured=True)]

    def test_the_shortest_line_across_a_canal_is_square_to_it(self):
        from src.waterworks import narrowest_crossing, water_geometry

        wet = water_geometry(self._canal(10.0))
        width, axis, middle = narrowest_crossing(wet, (2.0, 30.0))
        self.assertAlmostEqual(width, 10.0, delta=0.05)
        self.assertAlmostEqual(abs(float(axis[0])), 1.0, places=3)
        np.testing.assert_allclose(middle, [0.0, 30.0], atol=0.05)
        self.assertIsNone(narrowest_crossing(wet, (40.0, 30.0)), "on land")

    def test_the_register_sets_the_arch_and_its_clearance(self):
        """The water board's soffit is the crown of the arch `bridge_body`
        draws; a bridge it says is not masonry, or one that opens, is a beam
        at that height."""
        import shapely

        from src.structures import KIND_ARCH, _bridge_record, _wet, bridge_body
        from src.waterworks import WaterBridge

        water = self._canal(10.0, level=0.6)
        wet, _ = _wet(water)
        ground = self._Terrain(2.0).sample
        # A street 8 m wide crossing the canal east-west, on a deck from
        # x = -9 to 9.
        ring = np.array([[-9.0, -4.0], [9.0, -4.0], [9.0, 4.0], [-9.0, 4.0], [-9.0, -4.0]])

        def under(made):
            arch = [t for t, kind in made if kind == KIND_ARCH]
            return np.concatenate(arch).reshape(-1, 3) if arch else np.zeros((0, 3))

        guessed = bridge_body([ring], 5.3, ground_at=ground, wet=wet, water_level=0.6)
        registered = bridge_body([ring], 5.3, ground_at=ground, wet=wet, water_level=0.6,
                                 crown_nap=4.2)
        # Unregistered: the crown a deck's thickness under the deck.
        self.assertAlmostEqual(float(under(guessed)[:, 2].max()), 5.3 - 0.9, delta=0.02)
        # Registered: the crown at the soffit over the middle of the canal,
        # and lower towards the banks.
        points = under(registered)
        self.assertAlmostEqual(float(points[np.abs(points[:, 0]) < 0.5, 2].max()), 4.2, delta=0.02)
        self.assertLess(float(points[np.abs(points[:, 0]) > 4.5, 2].max()), 3.0)

        board = WaterBridge((0.5, 0.0), "B1", soffit_nap=4.2, span_m=12.0, length_m=8.0,
                            material="metselwerk", kind="", manager="HDSR")
        self.assertTrue(board.masonry)
        record = _bridge_record(shapely.Polygon(ring), 5.3, 0.6, board, registered, False)
        self.assertTrue(record["arched"])
        self.assertEqual(record["source"], "water board")
        self.assertAlmostEqual(record["clearance_m"], 4.2 - 0.6, delta=0.02)
        self.assertEqual(record["code"], "B1")

        # Not masonry, or movable: a beam whose underside is the soffit.
        beam = bridge_body([ring], 5.3, ground_at=ground, wet=wet, water_level=0.6,
                           crown_nap=4.2, arch=False)
        self.assertFalse(under(beam).size)
        corners = np.concatenate([t for t, _ in beam]).reshape(-1, 3)
        over_water = corners[np.abs(corners[:, 0]) < 4.5]
        self.assertAlmostEqual(float(over_water[:, 2].min()), 4.2, delta=0.02)

    def test_a_lock_gets_gates_at_its_heads(self):
        import shapely

        from src.surfaces import WaterBody
        from src.waterworks import Lock, lock_geometry, water_geometry

        # A 30 m canal either side of a lock chamber 8 m wide and 40 m long.
        canal = shapely.union_all([
            shapely.box(-15.0, -120.0, 15.0, -20.0),
            shapely.box(-4.0, -20.5, 4.0, 20.5),
            shapely.box(-15.0, 20.0, 15.0, 120.0),
        ])
        rings = [np.asarray(canal.exterior.coords)]
        water = [WaterBody(rings=rings, level_nap=0.5, area_m2=canal.area, measured=True)]
        wet = water_geometry(water)
        levels = {"north": 1.2, "south": 0.5}

        def level_at(xy):
            return levels["north"] if xy[1] > 0 else levels["south"]

        def ground(x, y):
            return np.full(np.shape(x), 2.0)

        lock = Lock((0.0, 0.0), "Test", "schutsluis naar een zijde", 8.0, None)
        pieces, record = lock_geometry(lock, wet, level_at, ground)
        self.assertEqual(record["gates"], 2)
        self.assertAlmostEqual(record["width_m"], 8.0, delta=0.1)
        self.assertGreater(record["chamber_m"], 30.0)
        gates = np.concatenate([t for t, name in pieces if name == "gate"])
        beams = np.concatenate([t for t, name in pieces if name == "beam"])
        self.assertEqual(len(gates), 4 * 12)
        self.assertEqual(len(beams), 4 * 12)
        # The leaves meet north of their heels: the higher water is north.
        for head in (gates[gates[:, :, 1].mean(axis=1) > 0], gates[gates[:, :, 1].mean(axis=1) < 0]):
            points = head.reshape(-1, 3)
            middle = points[np.abs(points[:, 0]) < 0.3]
            heels = points[np.abs(points[:, 0]) > 3.7]
            self.assertGreater(float(middle[:, 1].mean()), float(heels[:, 1].mean()))
        # The beams reach over the quay, past the walls.
        self.assertGreater(float(np.abs(beams[:, :, 0]).max()), 8.0)
        self.assertLess(float(gates[:, :, 2].max()), 2.0)

    def test_a_weir_closes_its_ditch(self):
        import shapely

        from src.surfaces import WaterBody
        from src.waterworks import Weir, water_geometry, weir_geometry

        ditch = shapely.box(-2.0, -50.0, 2.0, 50.0)
        water = [WaterBody(rings=[np.asarray(ditch.exterior.coords)], level_nap=-1.0,
                           area_m2=400.0, measured=True)]
        wet = water_geometry(water)
        weir = Weir((0.5, 10.0), "kantelstuw", 3.0, -0.6, "plaatstaal", 182.0)
        pieces, record = weir_geometry(weir, wet, lambda xy: -1.0)
        self.assertEqual(record["crest_nap"], -0.6)
        self.assertAlmostEqual(record["width_m"], 3.0)
        plate = pieces[0][0]
        self.assertAlmostEqual(float(np.ptp(plate[:, :, 0])), 3.0, delta=0.01)
        self.assertAlmostEqual(float(plate[:, :, 2].max()), -0.6)
        self.assertEqual(len(pieces), 4, "plate, two uprights, a beam")
        # A crest the register puts far above the water is not believed.
        weir.crest_nap = 9.0
        self.assertAlmostEqual(weir_geometry(weir, wet, lambda xy: -1.0)[1]["crest_nap"], -0.85)

    def test_the_water_board_register_is_read(self):
        from src.waterworks import parse_bridges, parse_locks, parse_weirs

        def point(x, y, **props):
            return {"geometry": {"type": "Point", "coordinates": [x, y, 0]},
                    "properties": {"statusobject": "gerealiseerd", **props}}

        bridges = parse_bridges([
            point(1, 2, code="B1", hoogteonderzijde=4.22, breedtedoorvaart=14.2,
                  lengte=7.1, typemateriaal="metselwerk"),
            point(3, 4, code="B2", typemateriaal="beton", statusobject="gesloopt"),
        ])
        self.assertEqual([b.code for b in bridges], ["B1"])
        self.assertTrue(bridges[0].masonry)
        self.assertEqual(bridges[0].soffit_nap, 4.22)
        locks = parse_locks([
            point(0, 0, naam="WEERDSLUIS", doorvaartbreedte=8, richting=121),
            point(1, 1, naam="Weerdsluis", richting=120.9),
        ])
        self.assertEqual(len(locks), 1, "the same lock from two registers")
        self.assertEqual(locks[0].width_m, 8.0)
        weirs = parse_weirs([point(5, 5, typestuw="kantelstuw", kruinbreedte=6.79,
                                   hoogteconstructie=1.15, typemateriaal="plaatstaal")])
        self.assertEqual(weirs[0].crest_width_m, 6.79)

    def test_bridges_json_carries_the_clearance(self):
        from src.structures import StructureSet, write_bridge_list

        structures = StructureSet(bridges=[{
            "rd": [136814.0, 455479.0], "crown_nap": 4.22, "water_nap": 0.6,
            "clearance_m": 3.62, "span_m": 14.2, "source": "water board", "arched": True,
        }])
        with tempfile.TemporaryDirectory() as tmp:
            path = write_bridge_list(
                structures, GeoContext.from_bbox(BBox(136000, 455000, 137000, 456000)), Path(tmp)
            )
            payload = json.loads(path.read_text())
        bridge = payload["bridges"][0]
        self.assertEqual(bridge["clearance_m"], 3.62)
        self.assertEqual(bridge["local"], {"x": 314.0, "z": -21.0})


class TestFacadeRegisters(unittest.TestCase):
    """Churches, monuments and shop boards, from fixtures."""

    @staticmethod
    def _building(identifier, x0, y0, x1, y1, height=10.0, year=1900, floors=3):
        from src.buildings import Building

        roof = np.array([
            [[x0, y0, height], [x1, y0, height], [x1, y1, height]],
            [[x0, y0, height], [x1, y1, height], [x0, y1, height]],
        ])
        return Building(
            identifier=identifier, wall_tris=np.zeros((0, 3, 3)), roof_tris=roof,
            ground_z_nap=0.0, roof_max_nap=height, floors=floors, wall_top_nap=height,
            build_year=year, footprint_m2=(x1 - x0) * (y1 - y0),
        )

    def test_a_registered_church_gets_the_church_wall(self):
        import shapely

        from src.buildings import (
            ARCH_CHURCH, ARCH_HOUSE, ARCH_PARKING, BuildingSet, classify_archetype,
        )
        from src.landmarks import Landmarks, Monument, TypedArea, apply_landmarks

        church = self._building("church", 0, 0, 20, 12, height=11.0, year=1890, floors=2)
        house = self._building("house", 30, 0, 36, 10, height=9.0, year=1900, floors=3)
        garage = self._building("garage", 50, 0, 90, 30, height=12.0, year=1985, floors=4)
        monument = self._building("monument", 0, 30, 8, 40, height=12.0, year=None, floors=3)
        buildings = BuildingSet(buildings=[church, house, garage, monument])
        self.assertEqual(classify_archetype(church), ARCH_HOUSE, "a low church looks like a house")
        landmarks = Landmarks(
            areas=[
                TypedArea(shapely.box(-1, -1, 21, 13), ("kerk",), "Geertekerk"),
                # A block with a church somewhere in it: the house is not it.
                TypedArea(shapely.box(25, -5, 45, 20), ("huizenblok", "kerk"), ""),
                TypedArea(shapely.box(49, -1, 91, 31), ("parkeerdak, parkeerdek, parkeergarage",), ""),
            ],
            monuments=[Monument((4.0, 35.0), 36000, "Woningen en woningbouwcomplexen", "Woonhuis")],
        )
        stats = apply_landmarks(buildings, landmarks)
        self.assertEqual(stats["typed"], 2)
        self.assertEqual(stats["monuments"], 1)
        self.assertEqual(stats["from_top10nl"], 2)
        self.assertEqual(stats["from_monuments"], 0, "a listed house is still a house")
        self.assertEqual(church.landmark, "kerk")
        self.assertEqual(church.landmark_name, "Geertekerk")
        self.assertEqual((church.kind, garage.kind, house.kind), ("church", "parking", ""))
        self.assertEqual(house.landmark, "")
        self.assertEqual(classify_archetype(church), ARCH_CHURCH)
        self.assertEqual(classify_archetype(garage), ARCH_PARKING)
        self.assertEqual(monument.monument, 36000)
        self.assertEqual(monument.build_year, 1850, "a monument the BAG gives no year is old")

    def test_a_religious_monument_is_a_church(self):
        from src.buildings import ARCH_CHURCH, BuildingSet, classify_archetype
        from src.landmarks import Landmarks, Monument, apply_landmarks

        chapel = self._building("chapel", 0, 0, 10, 8, height=8.0, year=1700, floors=1)
        apply_landmarks(BuildingSet(buildings=[chapel]), Landmarks(monuments=[
            Monument((5.0, 4.0), 123, "Religieuze gebouwen", "Kerk en kerkonderdeel")
        ]))
        self.assertEqual(chapel.kind, "church")
        self.assertEqual(classify_archetype(chapel), ARCH_CHURCH)

    def test_the_registers_are_read(self):
        from src.landmarks import parse_monuments, parse_top10

        areas = parse_top10([
            {"properties": {"typegebouw": "huizenblok|klokkentoren", "naam": "Domtoren"},
             "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]]]}},
            {"properties": {"typegebouw": "huizenblok"},
             "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]]]}},
        ])
        self.assertEqual([(a.types, a.name) for a in areas], [(("huizenblok", "klokkentoren"), "Domtoren")])
        # Every type a kind is read from passes, not only churches and towers.
        mill = parse_top10([
            {"properties": {"typegebouw": "windmolen: korenmolen", "naam": "De Windotter"},
             "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]]]}},
        ])
        self.assertEqual([a.types for a in mill], [("windmolen: korenmolen",)])
        monuments = parse_monuments([{
            "geometry": {"type": "Point", "coordinates": [136941, 455423]},
            "properties": {"rijksmonument_nummer": 36123, "hoofdcategorie": "Religieuze gebouwen",
                           "subcategorie": "Kerk en kerkonderdeel"},
        }])
        self.assertEqual(monuments[0].number, 36123)

    def test_a_registered_windmill_gets_its_sails(self):
        from src.landmarks import windmill_sails

        mill = self._building("mill", 0, 0, 8, 8, height=20.0, year=1780, floors=1)
        mill.monument_subcategory = "Industrie- en poldermolen"
        sails = windmill_sails(mill)
        self.assertEqual(len(sails), 12 * 9, "an axle, four stocks, four lattices")
        points = sails.reshape(-1, 3)
        self.assertGreater(float(points[:, 2].min()), 0.0, "the sails clear the ground")
        self.assertGreater(float(points[:, 2].max()), 20.0, "and reach above the cap")
        # Out on the south-west side of the body, into the wind.
        self.assertLess(float(points[:, 0].mean()), 4.0)
        self.assertLess(float(points[:, 1].mean()), 4.0)
        normals = np.cross(sails[:, 1] - sails[:, 0], sails[:, 2] - sails[:, 0])
        self.assertTrue((np.linalg.norm(normals, axis=1) > 0).all())

    def test_a_turbine_is_as_tall_as_the_register_says(self):
        from src.landmarks import Turbine, parse_turbines, turbine_mesh

        turbines = parse_turbines([
            {"geometry": {"type": "Point", "coordinates": [137521.4, 486910.0]},
             "properties": {"ash": 91, "diam": 117, "wt_type": "Vestas V117"}},
            {"geometry": {"type": "Point", "coordinates": [1, 1]},
             "properties": {"ash": None, "diam": 10}},
        ])
        self.assertEqual(len(turbines), 1)
        mesh = turbine_mesh(Turbine((0.0, 0.0), 91.0, 117.0, ""), -4.0)
        top = float(mesh[:, :, 2].max())
        self.assertAlmostEqual(top, -4.0 + 91.0 + 58.5, delta=1.5)
        self.assertAlmostEqual(float(mesh[:, :, 2].min()), -4.0, places=6)


class TestSolarPanels(unittest.TestCase):
    """Solar parks as tables on posts, and arrays lying on the roofs."""

    @staticmethod
    def _flat(z):
        return lambda x, y: np.full(np.size(x), float(z))

    @staticmethod
    def _way(ring, **tags):
        from src.osm_ways import OsmWay

        points = np.asarray(list(ring) + [ring[0]], dtype=np.float64)
        return OsmWay(id=1, points=points, node_ids=(), tags=tags)

    def test_the_cache_keeps_solar_and_only_solar(self):
        from src.osm_ways import keep_way
        from src.solar import is_solar

        self.assertTrue(keep_way({"power": "generator", "generator:source": "solar"}))
        self.assertTrue(keep_way({"power": "plant", "plant:source": "solar"}))
        self.assertFalse(is_solar({"power": "generator", "generator:source": "wind"}))
        self.assertFalse(keep_way({"power": "substation"}))

    def test_a_row_east_west_faces_south_and_north_south_is_a_tent(self):
        from shapely.geometry import Polygon

        from src.solar import row_frame, row_kind

        east_west = row_frame(Polygon([(0, 0), (50, 0), (50, 4), (0, 4)]))
        north_south = row_frame(Polygon([(0, 0), (6, 0), (6, 60), (0, 60)]))
        self.assertAlmostEqual(east_west[2], 50.0, places=6)
        self.assertAlmostEqual(east_west[3], 4.0, places=6)
        self.assertEqual(row_kind(east_west[1]), "south")
        self.assertEqual(row_kind(north_south[1]), "tent")

    def test_a_south_table_is_low_to_the_south(self):
        from src.solar import SOUTH_LOW_M, SOUTH_TILT_DEG, table_mesh

        panels, posts = table_mesh(
            np.array([0.0, 0.0]), np.array([1.0, 0.0]), 30.0, 4.0, "south", self._flat(2.0)
        )
        points = panels.reshape(-1, 3)
        south = points[points[:, 1] < -1.9]
        north = points[points[:, 1] > 1.9]
        self.assertAlmostEqual(float(south[:, 2].max()), 2.0 + SOUTH_LOW_M, places=6)
        self.assertAlmostEqual(
            float(north[:, 2].max()), 2.0 + SOUTH_LOW_M + 4.0 * math.tan(math.radians(SOUTH_TILT_DEG)), places=6
        )
        # Posts stand on the ground and reach the panel's underside.
        self.assertAlmostEqual(float(posts[:, :, 2].min()), 2.0, places=6)
        self.assertLess(float(posts[:, :, 2].max()), float(north[:, 2].max()))
        normals = np.cross(panels[:, 1] - panels[:, 0], panels[:, 2] - panels[:, 0])
        self.assertTrue((np.linalg.norm(normals, axis=1) > 0).all())

    def test_a_wide_table_keeps_its_top_down(self):
        from src.solar import SOUTH_MAX_TOP_M, table_mesh

        panels, _ = table_mesh(np.array([0.0, 0.0]), np.array([1.0, 0.0]), 20.0, 11.0, "south", self._flat(0.0))
        self.assertAlmostEqual(float(panels[:, :, 2].max()), SOUTH_MAX_TOP_M, places=6)

    def test_a_tent_has_its_ridge_in_the_middle(self):
        from src.solar import TENT_LOW_M, table_mesh

        panels, _ = table_mesh(np.array([0.0, 0.0]), np.array([0.0, 1.0]), 30.0, 6.0, "tent", self._flat(0.0))
        points = panels.reshape(-1, 3)
        edges = points[np.abs(points[:, 0]) > 2.9]
        ridge = points[np.abs(points[:, 0]) < 0.1]
        self.assertAlmostEqual(float(edges[:, 2].max()), TENT_LOW_M, places=6)
        self.assertGreater(float(ridge[:, 2].max()), TENT_LOW_M + 0.4)

    def test_a_park_is_filled_inside_its_fence(self):
        from shapely.geometry import Point, Polygon

        from src.solar import FILL_INSET_M, fill_rows

        park = Polygon([(0, 0), (100, 0), (100, 50), (0, 50)])
        rows = fill_rows(park)
        self.assertEqual(len(rows), 7)
        inner = park.buffer(-FILL_INSET_M + 1e-6)
        for centre, along, length, width in rows:
            self.assertAlmostEqual(length, 100.0 - 2 * FILL_INSET_M, places=6)
            for end in (centre - along * length / 2, centre + along * length / 2):
                self.assertTrue(inner.contains(Point(end)))
        # A slanting fence shortens the rows rather than cutting through them.
        wedge = Polygon([(0, 0), (100, 0), (0, 60)])
        for centre, along, length, width in fill_rows(wedge):
            for v in (-width / 2, width / 2):
                for end in (centre + np.array([-length / 2, v]), centre + np.array([length / 2, v])):
                    self.assertTrue(wedge.buffer(1e-6).contains(Point(end)))

    def test_an_array_lies_on_the_roof_and_bends_over_the_ridge(self):
        from shapely.geometry import Polygon

        from src.solar import ROOF_GAP_M, ROOF_THICKNESS_M, roof_array_mesh, roof_heights

        # A gable roof 10 m deep, eaves at 6 m, ridge along y = 5 at 9 m.
        eave, ridge = 6.0, 9.0
        roof = np.array([
            [[0, 0, eave], [20, 0, eave], [20, 5, ridge]], [[0, 0, eave], [20, 5, ridge], [0, 5, ridge]],
            [[0, 5, ridge], [20, 5, ridge], [20, 10, eave]], [[0, 5, ridge], [20, 10, eave], [0, 10, eave]],
        ], dtype=np.float64)
        self.assertAlmostEqual(float(roof_heights(roof, np.array([[10.0, 2.5]]))[0]), 7.5, places=6)
        self.assertTrue(np.isnan(roof_heights(roof, np.array([[30.0, 2.5]]))[0]))
        mesh = roof_array_mesh(Polygon([(2, 1), (18, 1), (18, 9), (2, 9)]), roof)
        self.assertGreater(len(mesh), 0)
        tops = mesh.reshape(-1, 3)
        expected = roof_heights(roof, tops[:, :2]) + ROOF_GAP_M + ROOF_THICKNESS_M
        on_top = np.isclose(tops[:, 2], expected, atol=1e-6)
        under = np.isclose(tops[:, 2], expected - ROOF_THICKNESS_M, atol=1e-6)
        self.assertTrue((on_top | under).all())
        self.assertAlmostEqual(float(tops[:, 2].max()), ridge + ROOF_GAP_M + ROOF_THICKNESS_M, places=6)

    def test_mapped_rows_win_over_the_fence_and_roofs_get_their_array(self):
        from types import SimpleNamespace

        from src.geo import BBox
        from src.osm_ways import OsmData
        from src.solar import solar_meshes

        row = dict(power="generator", **{"generator:source": "solar"})
        plant = dict(power="plant", **{"plant:source": "solar"})
        roof = np.array([[[200, 0, 8], [220, 0, 8], [220, 10, 8]], [[200, 0, 8], [220, 10, 8], [200, 10, 8]]], float)
        osm = OsmData(areas=[
            # A park with its rows mapped: two rows, no fill.
            self._way([(0, 0), (80, 0), (80, 40), (0, 40)], **plant),
            self._way([(5, 10), (75, 10), (75, 14), (5, 14)], **row),
            self._way([(5, 20), (75, 20), (75, 24), (5, 24)], **row),
            # A park with only its fence: filled.
            self._way([(0, 100), (60, 100), (60, 140), (0, 140)], **plant),
            # On the roof of the one building.
            self._way([(202, 2), (218, 2), (218, 8), (202, 8)], **row),
            # Not solar.
            self._way([(300, 0), (310, 0), (310, 5), (300, 5)], power="generator", **{"generator:source": "wind"}),
        ])
        buildings = SimpleNamespace(buildings=[SimpleNamespace(roof_tris=roof)])
        shapes, stats = solar_meshes(osm, buildings, SimpleNamespace(sample=self._flat(1.0)), BBox(-50, -50, 400, 400))
        self.assertEqual(stats["rows_mapped"], 2)
        self.assertEqual(stats["parks_filled"], 1)
        self.assertGreater(stats["rows_laid"], 3)
        self.assertEqual(stats["roof_arrays"], 1)
        panels = shapes["solar_panels"].reshape(-1, 3)
        # In the mapped park, only the two mapped rows.
        first = panels[(panels[:, 0] < 150) & (panels[:, 1] < 50)]
        in_rows = ((first[:, 1] >= 10 - 1e-6) & (first[:, 1] <= 14 + 1e-6)) | \
            ((first[:, 1] >= 20 - 1e-6) & (first[:, 1] <= 24 + 1e-6))
        self.assertTrue(in_rows.all())
        on_roof = panels[panels[:, 0] > 150]
        self.assertGreater(float(on_roof[:, 2].min()), 8.0)
        self.assertIn("solar_posts", shapes)


class TestBuildingKinds(unittest.TestCase):
    """What a building is, and what that does to its walls: the BAG's units,
    OpenStreetMap, TOP10NL, and the doors, canopies and terraces that follow."""

    _building = staticmethod(TestFacadeRegisters._building)

    @staticmethod
    def _box_building(identifier, x0, y0, x1, y1, height):
        """A closed box with real walls, wound to face out."""
        from src.buildings import Building

        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        walls = []
        for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
            walls.append([[ax, ay, 0.0], [bx, by, 0.0], [bx, by, height]])
            walls.append([[ax, ay, 0.0], [bx, by, height], [ax, ay, height]])
        roof = np.array([
            [[x0, y0, height], [x1, y0, height], [x1, y1, height]],
            [[x0, y0, height], [x1, y1, height], [x0, y1, height]],
        ])
        return Building(
            identifier=identifier, wall_tris=np.array(walls, dtype=np.float64), roof_tris=roof,
            ground_z_nap=0.0, roof_max_nap=height, floors=1, wall_top_nap=height,
            build_year=1990, footprint_m2=(x1 - x0) * (y1 - y0),
        )

    def test_the_bag_purposes_are_kept_apart(self):
        from src.usage import (
            FUNCTION_EDUCATION, FUNCTION_HOME, FUNCTION_NONE, FUNCTION_PUBLIC,
            FUNCTION_RETAIL, parse_pand,
        )

        _, school = parse_pand({"identificatie": "0344100000000001",
                                "gebruiksdoel": "onderwijsfunctie", "aantal_verblijfsobjecten": 1})
        self.assertEqual(school.group, FUNCTION_EDUCATION, "a school is no longer a meeting place")
        _, mixed = parse_pand({"identificatie": "2", "aantal_verblijfsobjecten": "3",
                               "gebruiksdoel": "woonfunctie,winkelfunctie,bijeenkomstfunctie"})
        self.assertEqual(mixed.group, FUNCTION_RETAIL)
        self.assertEqual(mixed.groups, frozenset({FUNCTION_HOME, FUNCTION_RETAIL, FUNCTION_PUBLIC}))
        _, shed = parse_pand({"identificatie": "3", "gebruiksdoel": None,
                              "aantal_verblijfsobjecten": 0, "status": "Pand in gebruik"})
        self.assertEqual((shed.group, shed.units), (FUNCTION_NONE, 0))
        self.assertIsNone(parse_pand({"gebruiksdoel": "woonfunctie"}))

    def test_the_registers_name_the_kind(self):
        from src.kinds import (
            bag_key, ground_kind_from_osm, kind_from_monument, kind_from_osm,
            kind_from_top10, stronger_ground,
        )

        self.assertEqual(kind_from_osm({"building": "church"}), "church")
        self.assertEqual(kind_from_osm(
            {"building": "yes", "amenity": "place_of_worship", "religion": "muslim"}), "mosque")
        self.assertEqual(kind_from_osm({"building": "roof", "amenity": "fuel"}), "fuel_canopy")
        # The shop at a petrol station is not the roof over the pumps.
        self.assertEqual(kind_from_osm({"building": "retail", "amenity": "fuel"}), "")
        self.assertEqual(kind_from_osm({"building": "yes", "man_made": "water_tower"}), "water_tower")
        self.assertEqual(kind_from_osm({"building": "house"}), "", "what the BAG import wrote says nothing")
        self.assertEqual(kind_from_top10(["huizenblok", "kas, warenhuis"]), "greenhouse")
        self.assertEqual(kind_from_monument("Molens", "Windmolen"), "windmill")
        self.assertEqual(kind_from_monument("Molens", "Watermolen"), "")
        self.assertEqual(kind_from_monument("Boerderijen, molens en bedrijven", "Schuur"), "barn")
        self.assertEqual(ground_kind_from_osm({"amenity": "cafe"}), "horeca")
        self.assertEqual(ground_kind_from_osm({"amenity": "bench"}), "")
        self.assertEqual(stronger_ground("horeca", "hotel"), "hotel", "the lobby, not the bar in it")
        self.assertEqual(stronger_ground("", "shop"), "shop")
        self.assertEqual(bag_key("NL.IMBAG.Pand.0344100000000004"), bag_key("344100000000004"))

    def test_openstreetmap_names_buildings_by_their_bag_id(self):
        from src.buildings import ARCH_MOSQUE, BuildingSet, classify_archetype, kind_label
        from src.landmarks import apply_landmarks
        from src.osm_ways import OsmData, OsmNode, OsmWay

        mosque = self._building("NL.IMBAG.Pand.0344100000012345", 0, 0, 20, 20)
        corner = self._building("NL.IMBAG.Pand.0344100000054321", 30, 0, 40, 10)
        osm = OsmData(
            buildings=[OsmWay(1, np.zeros((0, 2)), (), {
                "building": "yes", "amenity": "place_of_worship", "religion": "muslim",
                "ref:bag": "344100000012345", "name": "Ulu Camii",
            })],
            nodes=[OsmNode(2, (35.0, 5.0), {"amenity": "cafe"}),
                   OsmNode(3, (36.0, 5.0), {"tourism": "hotel"}),
                   OsmNode(4, (60.0, 5.0), {"shop": "bakery"})],  # in no building
        )
        stats = apply_landmarks(BuildingSet(buildings=[mosque, corner]), None, osm=osm)
        self.assertEqual(stats["from_osm"], 1)
        self.assertEqual((mosque.kind, mosque.landmark_name), ("mosque", "Ulu Camii"))
        self.assertEqual(classify_archetype(mosque), ARCH_MOSQUE)
        self.assertEqual(kind_label(mosque), "moskee")
        self.assertEqual(corner.ground_kind, "hotel")
        self.assertEqual(corner.occupants, [], "unnamed points are no one")

    def test_openstreetmap_names_buildings_and_what_is_in_them(self):
        from src.buildings import BuildingSet, occupants_label
        from src.landmarks import apply_landmarks
        from src.osm_ways import OsmData, OsmNode, OsmWay

        house = self._building("NL.IMBAG.Pand.0344100000000001", 0, 0, 10, 10)
        shop = self._building("NL.IMBAG.Pand.0344100000000002", 20, 0, 40, 10)
        block = self._building("NL.IMBAG.Pand.0344100000000003", 50, 0, 70, 20)
        market = self._building("NL.IMBAG.Pand.0344100000000004", 80, 0, 100, 20)
        osm = OsmData(
            buildings=[
                # A name and nothing else is still a name.
                OsmWay(1, np.zeros((0, 2)), (), {
                    "building": "house", "ref:bag": "344100000000001", "name": "Huize Welgelegen"}),
                # A bakery is in the building; the name is the bakery's.
                OsmWay(2, np.zeros((0, 2)), (), {
                    "building": "yes", "shop": "bakery", "ref:bag": "344100000000002",
                    "name": "Bakkerij Bart"}),
                # A supermarket is the building.
                OsmWay(3, np.zeros((0, 2)), (), {
                    "building": "retail", "shop": "supermarket", "ref:bag": "344100000000004",
                    "name": "Albert Heijn"}),
            ],
            nodes=[OsmNode(10, (25.0, 5.0), {"shop": "chemist", "name": "Kruidvat"}),
                   OsmNode(11, (26.0, 5.0), {"shop": "bakery", "name": "Bakkerij Bart"}),
                   OsmNode(12, (55.0, 5.0), {"amenity": "cafe", "name": "De Gouden Leeuw"}),
                   OsmNode(13, (56.0, 5.0), {"office": "lawyer", "name": "Mr. Jansen"}),
                   OsmNode(14, (57.0, 5.0), {"shop": "books", "name": "Broese"}),
                   OsmNode(15, (58.0, 5.0), {"craft": "tailor", "name": "Kleermakerij"}),
                   OsmNode(16, (59.0, 5.0), {"highway": "street_lamp", "name": "lamp 4"}),
                   OsmNode(17, (85.0, 5.0), {"shop": "supermarket", "name": "Albert Heijn"})],
        )
        stats = apply_landmarks(BuildingSet(buildings=[house, shop, block, market]), None, osm=osm)
        self.assertEqual(house.landmark_name, "Huize Welgelegen")
        self.assertEqual(shop.landmark_name, "", "a bakery does not name the building")
        self.assertEqual(shop.occupants, ["Bakkerij Bart", "Kruidvat"], "once, however often it is mapped")
        self.assertEqual((market.landmark_name, market.occupants), ("Albert Heijn", []))
        self.assertEqual(stats["occupants"], 5)
        self.assertEqual(occupants_label(block), "De Gouden Leeuw, Mr. Jansen, Broese +1")
        self.assertEqual(occupants_label(house), "")

    def test_the_bag_gives_each_building_its_address(self):
        from src.addresses import Unit, format_address, format_postcode, parse_unit
        from src.usage import UsageSet

        panden, dam = parse_unit({
            "openbare_ruimte": "Dam", "huisnummer": 1, "huisletter": "", "toevoeging": "",
            "postcode": "1012JS", "woonplaats": "Amsterdam", "status": "Verblijfsobject in gebruik",
            "pandidentificatie": "0363100012168052",
        })
        self.assertEqual(panden, ["0363100012168052"])
        self.assertEqual(format_address([dam]), "Dam 1, 1012 JS Amsterdam")
        self.assertEqual(format_postcode("3511AB"), "3511 AB")
        self.assertEqual(format_postcode(""), "")
        self.assertIsNone(parse_unit({"openbare_ruimte": "Dam", "huisnummer": 2,
                                      "pandidentificatie": "1", "status": "Verblijfsobject ingetrokken"}))
        self.assertIsNone(parse_unit({"openbare_ruimte": "Dam", "pandidentificatie": "1"}))
        spread, _ = parse_unit({"openbare_ruimte": "Dam", "huisnummer": 3,
                                "pandidentificatie": "0363100012168052, 0363100012168053"})
        self.assertEqual(spread, ["0363100012168052", "0363100012168053"], "one unit, two buildings")

        self.assertEqual(format_address([Unit("Oudegracht", 12, "A", "bis", "3511AB", "Utrecht")]),
                         "Oudegracht 12A-bis, 3511 AB Utrecht")
        flats = [Unit("Oudegracht", n, postcode="3511AB", place="Utrecht") for n in (30, 12, 14)]
        corner = flats + [Unit("Lijnmarkt", 5, postcode="3511KE", place="Utrecht")]
        self.assertEqual(format_address(flats), "Oudegracht 12–30 (3 adressen), 3511 AB Utrecht")
        self.assertEqual(format_address(corner), "Oudegracht 12–30; Lijnmarkt 5 (4 adressen), Utrecht",
                         "two postcodes: only the place")
        stacked = [Unit("Dam", 7, addition=str(i), place="Amsterdam") for i in range(1, 4)]
        self.assertEqual(format_address(stacked), "Dam 7 (3 adressen), Amsterdam")
        many = [Unit(f"Straat {i}", 1, place="Utrecht") for i in range(5)]
        self.assertEqual(format_address(many),
                         "Straat 0 1; Straat 1 1; Straat 2 1; +2 straten (5 adressen), Utrecht")
        border = [Unit("Grensweg", 1, place="Utrecht"), Unit("Grensweg", 2, place="Zeist")]
        self.assertEqual(format_address(border), "Grensweg 1, Utrecht; Grensweg 2, Zeist (2 adressen)")
        self.assertEqual(format_address([]), "")

        usage = UsageSet(addresses={"0363100012168052": [dam]})
        self.assertEqual(usage.addresses_for("NL.IMBAG.Pand.0363100012168052"), [dam])
        self.assertEqual(usage.addresses_for("NL.IMBAG.Pand.1"), [])

    def test_osm_keeps_the_buildings_that_say_something(self):
        from src.osm_ways import parse_elements

        elements = [
            {"type": "node", "id": 1, "lon": 5.1100, "lat": 52.0850},
            {"type": "node", "id": 2, "lon": 5.1101, "lat": 52.0850},
            {"type": "node", "id": 3, "lon": 5.1101, "lat": 52.0851},
            {"type": "way", "id": 10, "nodes": [1, 2, 3, 1],
             "tags": {"building": "church", "ref:bag": "344100000000001"}},
            {"type": "way", "id": 11, "nodes": [1, 2, 3, 1],
             "tags": {"building": "house", "ref:bag": "344100000000002"}},
            {"type": "way", "id": 12, "nodes": [1, 2, 3, 1], "tags": {"building": "church"}},
            {"type": "way", "id": 13, "nodes": [1, 2, 3, 1],
             "tags": {"building": "house", "ref:bag": "344100000000003", "name": "Huize Welgelegen"}},
        ]
        data = parse_elements(elements)
        self.assertEqual([w.id for w in data.buildings], [10, 13], "a name says something")

    def test_buildings_with_nothing_in_them_are_sheds_garages_and_barns(self):
        from src.buildings import (
            ARCH_BARN, ARCH_CHURCH, ARCH_GARAGES, ARCH_HALL, ARCH_HOUSE, ARCH_OUTBUILDING,
            ARCH_SCHOOL, classify_archetype, kind_label,
        )

        def unitless(building):
            building.function, building.units = 11, 0
            return building

        shed = unitless(self._building("shed", 0, 0, 3, 4, height=2.6, year=1990, floors=1))
        self.assertEqual(classify_archetype(shed), ARCH_OUTBUILDING)
        garages = unitless(self._building("garages", 0, 0, 20, 5.5, height=2.8, year=1970, floors=1))
        self.assertEqual(classify_archetype(garages), ARCH_GARAGES)
        barn = unitless(self._building("barn", 0, 0, 40, 15, height=9.0, year=1960, floors=1))
        self.assertEqual(classify_archetype(barn), ARCH_BARN)
        barn.archetype = ARCH_BARN
        self.assertEqual(kind_label(barn), "schuur of stal")
        # The same small building with a home in it is a house.
        house = self._building("house", 0, 0, 3, 4, height=2.6, year=1990, floors=1)
        house.function, house.units = 0, 1
        self.assertEqual(classify_archetype(house), ARCH_HOUSE)
        school = self._building("school", 0, 0, 40, 20, height=9.0, year=1970, floors=2)
        school.function = 6
        self.assertEqual(classify_archetype(school), ARCH_SCHOOL)
        gym = self._building("gym", 0, 0, 40, 25, height=8.0, year=1980, floors=1)
        gym.function = 8
        self.assertEqual(classify_archetype(gym), ARCH_HALL)
        # What a register says outranks the BAG: a church with no unit in it.
        chapel = unitless(self._building("chapel", 0, 0, 10, 8, height=8.0, year=1900, floors=1))
        chapel.kind = "church"
        self.assertEqual(classify_archetype(chapel), ARCH_CHURCH)
        # A listed building with nothing in it is a gate or a tower, not a shed.
        gate = unitless(self._building("gate", 0, 0, 6, 8, height=4.5, year=1600, floors=1))
        gate.monument = 36000
        self.assertNotEqual(classify_archetype(gate), ARCH_OUTBUILDING)

    def test_an_old_house_keeps_its_wall_whatever_it_is_used_for(self):
        """OpenStreetMap tags medieval houses round the Neude building=industrial
        and the university's old houses on the Drift building=university."""
        from src.buildings import (
            ARCH_INDUSTRIAL, ARCH_RETAIL, ARCH_SCHOOL, classify_archetype,
        )

        house = self._building("house", 0, 0, 8, 12, height=13.0, year=1650, floors=4)
        house.function, house.kind = 1, "industrial"
        self.assertEqual(classify_archetype(house), ARCH_RETAIL)
        college = self._building("college", 0, 0, 8, 12, height=13.0, year=1700, floors=4)
        college.function, college.kind = 6, "school"
        self.assertNotEqual(classify_archetype(college), ARCH_SCHOOL)
        # A listed school of 1956 is listed for the way it looks.
        listed = self._building("listed", 0, 0, 40, 12, height=12.0, year=1956, floors=3)
        listed.function, listed.kind, listed.monument = 6, "school", 36151
        self.assertNotEqual(classify_archetype(listed), ARCH_SCHOOL)
        # New, they are what they say.
        shed = self._building("shed", 0, 0, 30, 20, height=8.0, year=1985, floors=1)
        shed.kind = "industrial"
        self.assertEqual(classify_archetype(shed), ARCH_INDUSTRIAL)
        school = self._building("school", 0, 0, 40, 12, height=10.0, year=1975, floors=3)
        school.kind = "school"
        self.assertEqual(classify_archetype(school), ARCH_SCHOOL)

    def test_the_ground_floor_follows_what_is_inside(self):
        from src.buildings import ground_style_for
        from src.facade import (
            GROUND_DOORS, GROUND_HOME, GROUND_HORECA, GROUND_LOBBY, GROUND_RETAIL, GROUND_STYLES,
        )

        building = self._building("b", 0, 0, 10, 10)
        building.function = 1
        self.assertEqual(ground_style_for(building), GROUND_RETAIL)
        building.ground_kind = "horeca"
        self.assertEqual(ground_style_for(building), GROUND_HORECA)
        building.ground_kind = "hotel"
        self.assertEqual(ground_style_for(building), GROUND_LOBBY)
        building.ground_kind, building.kind = "", "fire_station"
        self.assertEqual(ground_style_for(building), GROUND_DOORS)
        building.kind, building.function = "", 0
        self.assertEqual(ground_style_for(building), GROUND_HOME)
        self.assertEqual(GROUND_STYLES[GROUND_DOORS].door, "roller")

    def test_a_church_wall_is_laid_out_in_bays_and_a_school_in_storeys(self):
        from src.buildings import ARCH_CHURCH, ARCH_HOUSE, ARCH_SCHOOL, bay_height_for
        from src.facade import EXTRA_STYLES

        building = self._building("b", 0, 0, 10, 10)
        building.archetype = ARCH_CHURCH
        self.assertEqual(bay_height_for(building, {}), EXTRA_STYLES["church"].tile_height_m)
        building.archetype = ARCH_SCHOOL
        self.assertEqual(bay_height_for(building, {}), 0.0)
        building.archetype = ARCH_HOUSE
        self.assertEqual(bay_height_for(building, {}), 0.0)

    def test_the_new_walls_are_drawn(self):
        """Read off the relief, where glass is set back from the wall. Row 0
        of a tile is the foot of the wall, as for every style."""
        from src.facade import EXTRA_STYLES, RELIEF_WALL, render_facade_layers

        def openings(name):
            relief = render_facade_layers(EXTRA_STYLES[name], 128, seed=3)[1]
            return relief < RELIEF_WALL - 0.05, relief > RELIEF_WALL + 0.05

        glass, raised = openings("closed")
        self.assertLess(float(glass.mean()) + float(raised.mean()), 0.01, "a closed wall has nothing in it")
        glass, _ = openings("glasshouse")
        self.assertGreater(float(glass.mean()), 0.6, "a greenhouse is mostly glass")
        glass, raised = openings("church")
        self.assertGreater(float(raised.mean()), 0.05, "no buttresses")
        rows = np.where(glass.any(axis=1))[0]
        sill, head = int(rows.min()), int(rows.max())
        self.assertGreater(head - sill, 64, "a lancet is tall")
        # Pointed: narrower near its head than half way up.
        self.assertLess(int(glass[head - 2].sum()), int(glass[(sill + head) // 2].sum()) // 2)

    def test_a_canopy_is_a_roof_on_posts(self):
        from src.buildings import CANOPY_FASCIA_M, open_canopy
        from src.facade_uv import fit_wall_u

        canopy = self._box_building("canopy", 0, 0, 20, 12, 5.0)
        canopy.kind = "fuel_canopy"
        self.assertTrue(open_canopy(canopy))
        walls = canopy.wall_tris
        cut = 5.0 - CANOPY_FASCIA_M
        low = walls[(walls[:, :, 2] < cut - 1e-6).any(axis=1)]
        self.assertGreater(len(low), 0, "nothing holds it up")
        # Below the fascia there are only posts, standing inside the outline.
        self.assertTrue((low[:, :, 0] > 0.5).all() and (low[:, :, 0] < 19.5).all())
        self.assertTrue((low[:, :, 1] > 0.5).all() and (low[:, :, 1] < 11.5).all())
        # The soffit faces down, so it is seen from under the canopy.
        flat = walls[(np.abs(walls[:, :, 2] - cut) < 1e-6).all(axis=1)]
        normals = np.cross(flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0])
        self.assertTrue(len(flat) and (normals[:, 2] < 0).all())
        u = fit_wall_u(walls, np.zeros(len(walls), dtype=int), np.array([4.0]))
        self.assertTrue(np.isfinite(u).all())

    def test_a_shed_gets_one_door_facing_the_road(self):
        from src.buildings import ARCH_OUTBUILDING, BuildingSet
        from src.doors import LEAF_DEPTH_M, door_meshes
        from src.osm_ways import OsmData, OsmWay

        shed = self._box_building("shed", 0, 0, 4, 3, 2.5)
        shed.archetype = ARCH_OUTBUILDING
        road = OsmWay(1, np.array([[-50.0, -10.0], [50.0, -10.0]]), (1, 2), {"highway": "residential"})
        meshes = door_meshes(BuildingSet(buildings=[shed]), osm=OsmData(ways=[road]))
        leaf, frame = meshes["doors"], meshes["door_frames"]
        self.assertEqual(len(leaf), 10, "one leaf, its back against the wall")
        self.assertEqual(len(frame), 30)
        # On the south wall, the one that looks at the road, in its middle.
        self.assertAlmostEqual(float(leaf[:, :, 1].max()), 0.0, places=9)
        self.assertAlmostEqual(float(leaf[:, :, 1].min()), -LEAF_DEPTH_M, places=9)
        self.assertAlmostEqual(float(leaf[:, :, 0].mean()), 2.0, places=6)
        self.assertAlmostEqual(float(leaf[:, :, 2].max()), 2.0, places=6)
        normals = np.cross(leaf[:, 1] - leaf[:, 0], leaf[:, 2] - leaf[:, 0])
        front = (np.abs(leaf[:, :, 1] + LEAF_DEPTH_M) < 1e-9).all(axis=1)
        self.assertTrue((normals[front, 1] < 0).all(), "the door faces out")

        # A house against the south wall: the door goes on another one.
        house = self._box_building("house", 0, -8, 4, 0, 8.0)
        meshes = door_meshes(BuildingSet(buildings=[shed, house]), osm=OsmData(ways=[road]))
        self.assertGreater(float(meshes["doors"][:, :, 1].min()), 0.0)

    def test_a_barn_door_is_two_leaves_in_a_gable(self):
        from src.buildings import ARCH_BARN, ARCH_HOUSE, BuildingSet
        from src.doors import door_meshes

        barn = self._box_building("barn", 0, 0, 30, 12, 4.5)
        barn.archetype = ARCH_BARN
        house = self._box_building("house", 50, 0, 60, 10, 6.0)
        house.archetype = ARCH_HOUSE
        meshes = door_meshes(BuildingSet(buildings=[barn, house]))
        leaves = meshes["doors"]
        self.assertEqual(len(leaves), 20)
        x = leaves[:, :, 0]
        self.assertTrue((x <= 1e-9).all() or (x >= 30 - 1e-9).all(), "not in a gable end")
        self.assertAlmostEqual(float(np.ptp(leaves[:, :, 1])), 3.2, places=6)

    def test_a_cafe_with_seats_outside_gets_a_terrace(self):
        import shapely

        from src.furniture import KIND_TERRACE, Footprints, terraces
        from src.osm_ways import OsmData, OsmNode

        footprints = Footprints(polygons=[shapely.box(0, 0, 10, 10)])
        osm = OsmData(nodes=[
            OsmNode(1, (5.0, 1.0), {"amenity": "cafe", "outdoor_seating": "yes"}),
            OsmNode(2, (5.0, 9.0), {"amenity": "restaurant"}),  # seats inside only
            OsmNode(3, (5.0, 5.0), {"amenity": "bench", "outdoor_seating": "yes"}),
        ])
        found = terraces(osm, footprints, BBox(-20, -20, 30, 30))
        self.assertEqual(len(found), 1)
        item = found[0]
        self.assertEqual(item.kind, KIND_TERRACE)
        self.assertAlmostEqual(item.x, 5.0, places=6)
        self.assertAlmostEqual(item.y, -2.4, places=6)
        # The tables run along the front.
        np.testing.assert_allclose([np.cos(item.spin), np.sin(item.spin)], [1.0, 0.0], atol=1e-9)


@unittest.skipUnless(RUN_NETWORK, "network tests disabled with --offline")
class TestLiveServices(unittest.TestCase):
    """Checks against the real services, for the assumptions that can drift."""

    def test_wms_layer_title_resolves_to_name(self):
        from src.config import DEFAULTS
        from src.imagery import resolve_layer_name

        name, title = resolve_layer_name(
            DEFAULTS["aerial"]["wms_url"], "Luchtfoto Actueel Ortho 8cm RGB"
        )
        self.assertEqual(name, "Actueel_orthoHR")
        self.assertEqual(title, "Luchtfoto Actueel Ortho 8cm RGB")

    def test_ahn_still_offers_the_expected_coverages(self):
        from src.config import DEFAULTS
        from src.elevation import discover_coverages

        coverages = discover_coverages(DEFAULTS["terrain"]["wcs_url"])
        self.assertIn("dtm_05m", coverages)
        self.assertIn("dsm_05m", coverages)

    def test_wmts_fallback_produces_a_usable_image(self):
        """The fallback only runs when WMS fails, so exercise it directly."""
        from PIL import Image

        from src.config import DEFAULTS
        from src.imagery import fetch_aerial_wmts

        bbox = BBox(136200, 455200, 136500, 455500)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "wmts.png"
            fetch_aerial_wmts(
                bbox,
                out,
                layer_name="Actueel_orthoHR",
                size_px=512,
                wmts_url=DEFAULTS["aerial"]["wmts_url"],
            )
            with Image.open(out) as image:
                self.assertEqual(image.size, (512, 512))
                self.assertGreater(np.asarray(image.convert("RGB")).std(), 5.0)

    def test_3dbag_pages_decode_with_their_own_transform(self):
        """Each page carries its own quantisation grid, and it does differ."""
        from src.buildings import iter_api_pages
        from src.config import DEFAULTS

        cfg = DEFAULTS["buildings"]
        translates = []
        for index, page in enumerate(
            iter_api_pages(
                BBox(136000, 455000, 136100, 455100),
                api_url=cfg["api_url"],
                page_limit=2,
                max_pages=4,
            )
        ):
            translates.append(tuple(page["metadata"]["transform"]["translate"]))
            if index >= 2:
                break

        self.assertGreater(len(translates), 1)
        self.assertGreater(
            len(set(translates)),
            1,
            "pages shared a transform; merging raw pages would be safe, but the "
            "pipeline no longer assumes that",
        )


class TestTrafficSigns(unittest.TestCase):
    """Traffic signs from NDW's register: turned, stacked and drawn.

    The register gives a sign's position, its code and a bearing rounded to
    the compass. Everything the eye checks first in a street -- that a sign
    faces its road, that two signs on one pole are one pole, that the plates
    under a sign hang under that sign -- is worked out here, which is why it is
    tested here.
    """

    @staticmethod
    def _section(points, section_id=1):
        from src.nwb import Centreline, Network

        line = Centreline(
            points=np.asarray(points, dtype=float), section_id=section_id,
            start_junction=1, end_junction=2, name="Teststraat", kind="RB",
        )
        return Network(lines=[line])

    @staticmethod
    def _sign(x, y, code="C2", bearing=None, direction="", section=None, **kw):
        from src.signs import Sign

        return Sign(x=x, y=y, code=code, bearing=bearing, direction=direction,
                    road_section=section, **kw)

    def test_a_sign_faces_the_traffic_it_addresses_at_its_roads_angle(self):
        """NDW's bearing is the way the addressed traffic drives, rounded to a
        quadrant: on a street at 30 degrees it says 90. The face looks back
        down the road, at the street's own angle, not at the quadrant's."""
        import math

        from src.signs import set_facing

        angle = math.radians(30.0)
        road = self._section([[0, 0], [100 * math.cos(angle), 100 * math.sin(angle)]])
        forth = self._sign(40, 26, bearing=90, direction="FORTH", section=1)
        back = self._sign(40, 20, bearing=270, direction="BACK", section=1)
        counts = set_facing([forth, back], road)

        self.assertEqual(counts["section"], 2)
        self.assertAlmostEqual(math.degrees(forth.facing) % 360, 210.0, places=6)
        self.assertAlmostEqual(math.degrees(back.facing) % 360, 30.0, places=6)

    def test_with_no_direction_the_bearing_picks_which_way_along_the_road(self):
        import math

        from src.signs import set_facing

        road = self._section([[0, 0], [100, 10]])
        # Not its section: the nearest road, and the bearing (west) decides.
        sign = self._sign(50, 8, bearing=270, direction="FORTH", section=999)
        counts = set_facing([sign], road)
        self.assertEqual(counts["nearest road"], 1)
        travel = np.array([-100.0, -10.0]) / math.hypot(100, 10)
        self.assertAlmostEqual(sign.facing, math.atan2(-travel[1], -travel[0]), places=6)

    def test_with_no_road_in_reach_the_rounded_bearing_is_all_there_is(self):
        import math

        from src.signs import set_facing

        far = self._sign(5000, 5000, bearing=180)
        counts = set_facing([far], self._section([[0, 0], [10, 0]]), search_m=25.0)
        self.assertEqual(counts["bearing"], 1)
        # Traffic driving south reads a sign that faces north.
        self.assertAlmostEqual(math.degrees(far.facing) % 360, 90.0, places=6)

    def test_compass_bearing_to_angle(self):
        import math

        from src.signs import compass_to_angle

        for compass, maths in ((0, 90), (90, 0), (180, -90), (270, -180)):
            self.assertAlmostEqual(
                math.cos(compass_to_angle(compass)), math.cos(math.radians(maths)), places=9
            )
            self.assertAlmostEqual(
                math.sin(compass_to_angle(compass)), math.sin(math.radians(maths)), places=9
            )

    def test_records_close_together_are_one_pole(self):
        """Four records strung along a kerb a third of a metre apart are one
        pole, whatever order they come in; one three metres on is another."""
        from src.signs import group_poles

        signs = [self._sign(0.9, 0), self._sign(0, 0), self._sign(0.3, 0),
                 self._sign(0.6, 0), self._sign(3.6, 0)]
        centres = group_poles(signs, 0.5)
        self.assertEqual(len(centres), 2)
        self.assertEqual(len({s.pole for s in signs[:4]}), 1)
        self.assertNotEqual(signs[4].pole, signs[0].pole)
        self.assertAlmostEqual(float(centres[signs[0].pole][0]), 0.45)

    def test_an_overhead_sign_gets_no_pole(self):
        from src.signs import group_poles

        signs = [self._sign(0, 0, overhead=True), self._sign(0.1, 0)]
        centres = group_poles(signs, 0.5)
        self.assertEqual(len(centres), 1)
        self.assertEqual(signs[0].pole, -1)

    def test_a_pole_stacks_down_from_the_top_and_stands_clear_underneath(self):
        """Signs facing one way share a stack, each followed by its own
        onderbord; the lowest plate is at the clearance so a cyclist passes
        under it. Back to back shares heights; at right angles goes below."""
        import math

        from src.signs import Plate, layout_pole

        north = math.pi / 2
        b6 = [Plate(0, ("sign", "B6", ""), 0.9, 0.78, north)]
        c2 = [Plate(1, ("sign", "C2", ""), 0.6, 0.6, north),
              Plate(1, ("plate", "OTHER", "uitgezonderd"), 0.6, 0.2, north)]
        behind = [Plate(2, ("sign", "D2", ""), 0.6, 0.6, -north)]
        across = [Plate(3, ("sign", "E1", ""), 0.6, 0.6, 0.0)]
        top = layout_pole([b6, c2, behind, across], gap_m=0.05, clearance_m=2.2)

        plates = b6 + c2 + behind + across
        self.assertAlmostEqual(min(p.bottom for p in plates), 2.2, places=9)
        self.assertAlmostEqual(top, max(p.bottom + p.height for p in plates), places=9)
        # Down the stack in order, the onderbord right under its own sign.
        self.assertGreater(b6[0].bottom, c2[0].bottom + c2[0].height)
        self.assertAlmostEqual(c2[1].bottom + c2[1].height, c2[0].bottom - 0.05, places=9)
        # Back to back: the same top.
        self.assertAlmostEqual(behind[0].bottom + 0.6, b6[0].bottom + 0.78, places=9)
        # At right angles: wholly below everything above it.
        self.assertLess(across[0].bottom + 0.6, c2[1].bottom)

    def test_a_round_sign_is_smaller_than_a_triangle_of_the_same_series(self):
        from src.sign_faces import shape_of
        from src.signs import plate_size

        class Face:
            aspect = 1.0

        class Wide:
            aspect = 1.15

        round_w, round_h = plate_size(Face, shape_of("C2"), 0.6)
        tri_w, tri_h = plate_size(Wide, shape_of("J29"), 0.6)
        self.assertAlmostEqual(round_w, 0.6)
        self.assertAlmostEqual(tri_w, 0.9)
        self.assertAlmostEqual(tri_h, 0.9 / 1.15)

    def test_shapes_and_printed_values(self):
        from src.sign_faces import black_text, shape_of

        for code, shape in (("B6", "triangle_down"), ("B7", "octagon"),
                            ("B1", "diamond"), ("G7", "round"), ("G11", "round"),
                            ("G5", "rect"), ("E1", "round"), ("E4", "square"),
                            ("A1", "round"), ("A4", "square"), ("J37", "triangle"),
                            ("E8-vracht", "square"), ("onbekend", "rect")):
            self.assertEqual(shape_of(code), shape, code)
        self.assertEqual(black_text("A1", "30"), "30")
        self.assertEqual(black_text("C19", "3.8"), "3,8 m")
        self.assertEqual(black_text("C17", "9.0"), "9 m")
        self.assertEqual(black_text("C20", "2.0"), "2 t")
        self.assertEqual(black_text("D2", "RO"), "")
        self.assertEqual(black_text("H1", "Utrecht"), "Utrecht")

    def test_plate_text_is_repaired_and_never_cut_short(self):
        """NDW stores some plate texts as UTF-8 read as Latin-1, once or twice
        over, and writes pictograms as [[names]]. A long text gets more lines,
        never fewer words."""
        from src.sign_faces import MAX_PLATE_LINES, clean_text, plate_lines

        for original in ("bij groen \u00e9\u00e9n auto", "opladen elektrische auto\u2019s",
                         "wielklemregeling van kracht \u20ac159,-"):
            once = original.encode("utf-8").decode("cp1252")
            twice = once.encode("utf-8").decode("latin-1")
            self.assertEqual(clean_text(once), original)
            self.assertEqual(clean_text(twice), original)
        self.assertEqual(clean_text("[[bus]] [[route-links]]"), "bus \u2190")
        self.assertEqual(plate_lines("onleesbaar"), [])
        text = " ".join(f"woord{i}" for i in range(45))
        lines = plate_lines(text)
        self.assertLessEqual(len(lines), MAX_PLATE_LINES)
        self.assertEqual(" ".join(lines), text)

    def test_commons_file_addresses(self):
        """Commons keeps a file under the first one and two hex digits of the
        MD5 of its name, spaces as underscores."""
        import hashlib

        from src.sign_faces import commons_names, thumb_url

        name = "Nederlands verkeersbord C2.svg"
        digest = hashlib.md5(b"Nederlands_verkeersbord_C2.svg").hexdigest()
        self.assertEqual(
            thumb_url(name, 250),
            "https://upload.wikimedia.org/wikipedia/commons/thumb/"
            f"{digest[0]}/{digest[:2]}/Nederlands_verkeersbord_C2.svg/"
            "250px-Nederlands_verkeersbord_C2.svg.png",
        )
        self.assertEqual(
            commons_names("A1", "30"),
            ["Nederlands verkeersbord A1-30.svg", "Nederlands verkeersbord A1.svg"],
        )
        self.assertEqual(commons_names("E8-vracht")[-1], "Nederlands verkeersbord E8.svg")
        self.assertEqual(commons_names("onbekend"), [])

    def test_commons_is_asked_once_per_name_and_given_up_on_politely(self):
        """A name Commons has not got is remembered, so the next area does not
        ask again; a refusal is not, and enough of them in a row stops the
        asking for the rest of the run."""
        import io

        from PIL import Image

        from src.sign_faces import CommonsClient

        buffer = io.BytesIO()
        Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(buffer, "PNG")
        png = buffer.getvalue()

        class Response:
            def __init__(self, status, content=b"", headers=None):
                self.status_code, self.content, self.headers = status, content, headers or {}

        class Session:
            def __init__(self, answer):
                self.answer, self.urls = answer, []

            def get(self, url, **kw):
                self.urls.append(url)
                return self.answer(url)

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            session = Session(lambda url: Response(200, png) if "B6" in url else Response(404))
            client = CommonsClient(cache, pause_s=0.0, session=session)
            self.assertIsNone(client.get(["Nederlands verkeersbord X9.svg"]))
            self.assertIsNotNone(client.get(["Nederlands verkeersbord B6.svg"]))
            asked = len(session.urls)

            again = CommonsClient(cache, pause_s=0.0, session=session)
            self.assertIsNone(again.get(["Nederlands verkeersbord X9.svg"]))
            self.assertIsNotNone(again.get(["Nederlands verkeersbord B6.svg"]))
            self.assertEqual(len(session.urls), asked, "asked Commons again")
            self.assertEqual(again.from_cache, 1)

            refusing = Session(lambda url: Response(429, headers={"Retry-After": "0"}))
            limited = CommonsClient(cache, pause_s=0.0, max_wait_s=0.0,
                                    give_up_after=3, session=refusing)
            self.assertIsNone(limited.get(["Nederlands verkeersbord C3.svg"]))
            self.assertTrue(limited.given_up)
            self.assertIsNone(limited.get(["Nederlands verkeersbord C4.svg"]))
            self.assertEqual(len(refusing.urls), 3)
            self.assertNotIn(
                "Nederlands verkeersbord C3.svg",
                json.loads((cache / "missing.json").read_text()),
                "a refusal was recorded as a missing file",
            )

    def test_the_atlas_cuts_each_face_to_its_outline(self):
        """A round sign is a disc on a clear square, its back the same disc in
        aluminium, and every UV lands inside its own cell."""
        from PIL import Image

        from src.sign_faces import METAL, build_atlas

        with tempfile.TemporaryDirectory() as tmp:
            atlas = build_atlas([("C2", ""), ("E4", ""), ("A1", "30")],
                                [("OTHER", "uitgezonderd")], Path(tmp) / "signs.png")
            image = np.asarray(Image.open(atlas.path).convert("RGBA"))
        h, w = image.shape[:2]

        def pixel(u, v):
            return image[min(h - 1, int((1 - v) * h)), min(w - 1, int(u * w))]

        c2 = atlas.faces[("sign", "C2", "")]
        u0, v0, u1, v1 = c2.uv
        self.assertTrue(0 <= u0 < u1 <= 1 and 0 <= v0 < v1 <= 1)
        self.assertEqual(int(pixel((u0 + u1) / 2, (v0 + v1) / 2)[3]), 255)
        self.assertLess(int(pixel(u0 + 0.002, v1 - 0.002)[3]), 64, "a disc has clear corners")
        self.assertIsNotNone(c2.back, "a round sign needs a round back")
        back = atlas.faces[c2.back]
        bu0, bv0, bu1, bv1 = back.uv
        centre = pixel((bu0 + bu1) / 2, (bv0 + bv1) / 2)
        self.assertEqual(tuple(int(c) for c in centre[:3]), METAL)
        self.assertLess(int(pixel(bu0 + 0.002, bv1 - 0.002)[3]), 64)
        # A plate is a rectangle: its back is the plain metal patch.
        self.assertIsNone(atlas.faces[("plate", "OTHER", "uitgezonderd")].back)
        self.assertEqual(tuple(int(c) for c in pixel(*atlas.metal_uv)[:3]), METAL)
        self.assertEqual(atlas.counts().get("drawn"), 3)

    def test_a_face_looks_where_the_sign_faces_and_its_back_the_other_way(self):
        import math

        from src.signs import _Mesh

        mesh = _Mesh()
        facing = math.radians(35.0)
        mesh.plate(10.0, 20.0, facing, 2.2, 0.6, 0.6, (0.1, 0.2, 0.3, 0.4),
                   (0.5, 0.6, 0.7, 0.8), 0.05, 0.012)
        vertices, loops, sizes, uv = mesh.arrays()
        self.assertEqual(list(sizes), [4, 4])
        want = np.array([math.cos(facing), math.sin(facing), 0.0])
        for k, sign in ((0, 1.0), (1, -1.0)):
            quad = vertices[loops[4 * k : 4 * k + 4]]
            normal = np.cross(quad[1] - quad[0], quad[3] - quad[0])
            normal /= np.linalg.norm(normal)
            np.testing.assert_allclose(normal, sign * want, atol=1e-9)
        # The front's lower left, as seen by the reader, is the cell's lower left.
        np.testing.assert_allclose(uv[loops[0]], (0.1, 0.2))
        np.testing.assert_allclose(uv[loops[2]], (0.3, 0.4))
        self.assertAlmostEqual(float(vertices[:, 2].min()), 2.2)

    def test_a_bgt_post_under_an_ndw_pole_is_dropped(self):
        from src.furniture import KIND_LAMP, KIND_SIGN, FurnitureSet
        from src.signs import SignSet, drop_covered_posts

        furniture = FurnitureSet(
            xy=np.array([[0.0, 0.0], [10.0, 0.0], [0.5, 0.0]]),
            ground_z_nap=np.zeros(3),
            kind=np.array([KIND_SIGN, KIND_SIGN, KIND_LAMP], dtype=np.int32),
        )
        signs = SignSet(pole_xy=np.array([[1.0, 1.0]]))
        self.assertEqual(drop_covered_posts(furniture, signs, sign_kind=KIND_SIGN), 1)
        self.assertEqual(furniture.kind.tolist(), [KIND_SIGN, KIND_LAMP])
        np.testing.assert_allclose(furniture.xy, [[10.0, 0.0], [0.5, 0.0]])

    def test_a_pole_on_a_bridge_stands_on_the_deck_only_beside_a_raised_road(self):
        """Inside a deck's outline is the road on the bridge or the road under
        it; the nearest BGT road's level says which."""
        from src.signs import _on_deck
        from src.surfaces import RoadPart

        square = [np.array([[0, 0], [20, 0], [20, 10], [0, 10], [0, 0]], float)]
        poles = np.array([[5.0, 5.0], [50.0, 50.0]])
        deck = lambda x, y: np.where(np.asarray(x) < 30, 6.0, np.nan)  # noqa: E731
        ground = np.zeros(2)
        on_bridge = _on_deck(poles, deck, [RoadPart(rings=square, surface_class=1, level=1)], ground)
        under = _on_deck(poles, deck, [RoadPart(rings=square, surface_class=1, level=0)], ground)
        self.assertEqual(float(on_bridge[0]), 6.0)
        self.assertTrue(np.isnan(on_bridge[1]))
        self.assertTrue(np.isnan(under[0]))

    def test_the_register_is_clipped_and_read_once_per_sign(self):
        from src.signs import parse_signs

        def feature(ident, lon, lat, **props):
            return {"type": "Feature", "id": ident,
                    "geometry": {"type": "Point", "coordinates": [lon, lat]},
                    "properties": {"rvvCode": "C2", "bearing": 90, **props}}

        features = [
            # Utrecht centre, twice: once from each of two municipalities.
            feature("a", 5.1214, 52.0907, supplementarySigns=[
                {"signCode": "OTHER", "index": 1, "text": "tweede"},
                {"signCode": "OB54", "index": 0, "text": ""}]),
            feature("a", 5.1214, 52.0907),
            feature("b", 4.9, 52.37),  # Amsterdam
            feature("c", 5.1215, 52.0908, placement="ABOVE", roadSectionId=600123,
                    drivingDirection="BACK", blackCode="3.8", rvvCode="C19"),
        ]
        signs = parse_signs(features, BBox(136000, 455000, 137000, 456000))
        self.assertEqual([s.ndw_id for s in signs], ["a", "c"])
        self.assertEqual(signs[0].plates, [("OB54", ""), ("OTHER", "tweede")])
        self.assertTrue(signs[1].overhead)
        self.assertEqual((signs[1].road_section, signs[1].direction), (600123, "BACK"))
        self.assertEqual(signs[1].black, "3.8")

    def test_a_whole_area_offline(self):
        """The register from the cache, the faces drawn: a pole per group, the
        lowest plate at the clearance, and a sign list that reads back."""
        import gzip
        import math

        from src.geo import GeoContext
        from src.signs import build_signs, save_signs, write_sign_list

        bbox = BBox(136000, 455000, 136200, 455200)
        geo = GeoContext.from_bbox(bbox)
        lon, lat = geo.to_wgs84(136100.0, 455100.0)
        features = [
            {"type": "Feature", "id": f"s{i}",
             "geometry": {"type": "Point", "coordinates": [lon + 1e-6 * i, lat]},
             "properties": {"rvvCode": code, "bearing": 90, "drivingDirection": "FORTH",
                            "roadSectionId": 7, "placement": "ALONG",
                            "supplementarySigns": plates}}
            for i, (code, plates) in enumerate((
                ("C2", [{"signCode": "OTHER", "index": 0, "text": "uitgezonderd"}]),
                ("B6", []),
            ))
        ] + [
            {"type": "Feature", "id": "over",
             "geometry": {"type": "Point", "coordinates": [lon, lat + 2e-4]},
             "properties": {"rvvCode": "C19", "blackCode": "3.5", "bearing": 90,
                            "placement": "ABOVE", "supplementarySigns": []}},
        ]
        road = self._section([[136000, 455090], [136200, 455110]], section_id=7)

        class Ground:
            def surface(self, x, y):
                return np.full(np.shape(np.atleast_1d(x)), 1.5)

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work" / "area"
            (work.parent / "_ndw").mkdir(parents=True)
            with gzip.open(work.parent / "_ndw" / "GM0344.json.gz", "wt") as handle:
                json.dump(features, handle)
            result = build_signs(
                bbox, work, terrain=Ground(), network=road,
                signs_cfg={"municipalities": ["GM0344"], "commons": False},
            )
            path = save_signs(result, work / "signs.npz")
            listed = json.loads(write_sign_list(result, geo, Path(tmp) / "out").read_text())
            # Read whole, and closed, before the folder goes.
            with np.load(path) as data:
                saved = dict(data)

        self.assertEqual(len(result), 3)
        self.assertEqual(result.counts["poles"], 1)
        self.assertEqual(result.counts["overhead"], 1)
        self.assertEqual(result.counts["faced_by_road_section"], 2)
        self.assertEqual(int(saved["sizes"].sum()), len(saved["loops"]))
        self.assertTrue(np.isfinite(saved["vertices"]).all())
        # The lowest plate on the pole at 2.2 m over the 1.5 m ground.
        pole_plates = saved["vertices"][saved["vertices"][:, 2] > 1.5 + 0.5]
        self.assertGreater(len(pole_plates), 0)
        on_pole = [s for s in result.signs if not s.overhead]
        self.assertTrue(all(s.centre_z > 2.2 for s in on_pole))
        # The C19 hangs just above its own 3.5 m.
        over = next(s for s in result.signs if s.overhead)
        self.assertGreater(over.centre_z, 3.6)
        self.assertLess(over.centre_z, 4.4)
        # Traffic drives east along the section, so the face looks west.
        record = next(r for r in listed["signs"] if r["code"] == "C2")
        heading = math.degrees(math.atan2(20, 200))
        self.assertAlmostEqual(record["facing_deg"], (90 - (180 + heading)) % 360, places=0)
        self.assertEqual(record["onderborden"], [{"code": "OTHER", "text": "uitgezonderd"}])



class TestKitMaterials(unittest.TestCase):
    """The furniture and vehicle atlases as physical surfaces (src/kit_materials.py)."""

    def _build(self, tmp):
        from src.facade import CAR_PAINT
        from src.kit_materials import build_kit_materials

        return build_kit_materials(Path(tmp), car_paint=CAR_PAINT, size_px=32, photo=False)

    def test_every_atlas_patch_has_a_surface(self):
        from src.facade import CAR_PAINT, FURNITURE_PATCHES

        with tempfile.TemporaryDirectory() as tmp:
            kit = self._build(tmp)
        patches = {name for name, *_rest in FURNITURE_PATCHES}
        self.assertEqual(set(kit["atlases"]["M_furniture"]), patches)
        # A patch without a surface would keep its one flat colour.
        for table in kit["atlases"].values():
            for surface in table:
                self.assertIn(surface, kit["surfaces"], surface)
        self.assertEqual(
            sum(1 for name in kit["surfaces"] if name.startswith("car_")), len(CAR_PAINT)
        )
        for name, surface in kit["surfaces"].items():
            self.assertTrue(surface["set"] is None or surface["set"] in kit["sets"], name)
            self.assertTrue(0.0 <= surface["metallic"] <= 1.0, name)
            self.assertTrue(0.0 <= surface["smoothness"] <= 1.0, name)

    def test_the_maps_are_laid_out_as_urp_reads_them(self):
        from PIL import Image

        from src.kit_materials import KIT_MASK_SUFFIX, KIT_NORMAL_SUFFIX, TEXTURE_SETS

        with tempfile.TemporaryDirectory() as tmp:
            kit = self._build(tmp)
            for name, entry in kit["sets"].items():
                self.assertTrue(entry["normal"].endswith(KIT_NORMAL_SUFFIX))
                self.assertTrue(entry["mask"].endswith(KIT_MASK_SUFFIX))
                with Image.open(Path(tmp) / entry["mask"]) as mask:
                    # Metal in RGB, smoothness in A.
                    self.assertEqual(mask.mode, "RGBA")
                    pixels = np.asarray(mask, dtype=np.float64) / 255.0
                spec = TEXTURE_SETS[name]
                self.assertAlmostEqual(float(pixels[..., 0].mean()), spec.metallic, delta=0.02)
                self.assertAlmostEqual(
                    float(pixels[..., 3].mean()), 1.0 - spec.roughness, delta=0.1
                )
                with Image.open(Path(tmp) / entry["normal"]) as normal:
                    n = np.asarray(normal, dtype=np.float64) / 255.0 * 2 - 1
                # Pointing out of the surface: a normal map read the wrong way
                # round has its blue near zero.
                self.assertGreater(float(n[..., 2].mean()), 0.8)
                if spec.neutral:
                    with Image.open(Path(tmp) / entry["colour"]) as colour:
                        rgb = np.asarray(colour, dtype=np.float64)
                    # Light and grey, so the material's colour decides the hue.
                    self.assertGreater(rgb.mean(), 190)
                    self.assertLess(np.abs(rgb[..., 0] - rgb[..., 2]).mean(), 2.0)

    def test_the_vehicle_atlas_matches_build_vehicles(self):
        """process.py samples car colour slot i at ((i + 0.5) / n, 0.75)."""
        from src.kit_materials import vehicle_atlas_uv

        table = vehicle_atlas_uv(6)
        self.assertEqual(table["car_0"], [0.5 / 6, 0.75])
        self.assertEqual(table["car_5"], [5.5 / 6, 0.75])
        self.assertEqual(table["hull"], [0.25, 0.25])
        self.assertEqual(table["post"], [0.75, 0.25])
        process = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
        self.assertIn("return np.array([(slot + 0.5) / n_colours, 0.75])", process)
        self.assertIn("hull_uv = np.array([0.25, 0.25])", process)
        self.assertIn("post_uv = np.array([0.75, 0.25])", process)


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


class TestUnityMaterialNames(unittest.TestCase):
    """The names the Unity importer's material bridge and tree tools key on."""

    def test_the_names_are_the_ones_the_pipeline_writes(self):
        import inspect

        from src.kit_materials import KIT_MASK_SUFFIX, KIT_NORMAL_SUFFIX
        from src.trees import write_tree_list

        names = TestUnityPackage._constants("Editor/TerreinLabNames.cs")
        self.assertEqual(names["MaskMapSuffix"], KIT_MASK_SUFFIX)
        self.assertEqual(names["NormalMapSuffix"], KIT_NORMAL_SUFFIX)
        default = inspect.signature(write_tree_list).parameters["filename"].default
        self.assertEqual(names["TreesFile"], default)
        process = (REPO_ROOT / "blender" / "process.py").read_text(encoding="utf-8")
        self.assertIn(f'MATERIALS_FILE = "{names["MaterialsFile"]}"', process)
        for group in ("RegisteredTreesGroup", "DetectedTreesGroup"):
            self.assertIn(f'("{names[group]}", ', process)
        # A mask map is linear data with its alpha kept, never a colour.
        settings = (TestUnityPackage.PACKAGE / "Editor" / "TerreinLabImportSettings.cs").read_text(
            encoding="utf-8"
        )
        case = settings.split("case TextureRole.MaskMap:", 1)[1].split("break;", 1)[0]
        self.assertIn("importer.sRGBTexture = false;", case)
        self.assertIn("importer.alphaIsTransparency = false;", case)


_KIT_SCENE = r"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

source, work, out = sys.argv[-3:]
spec = importlib.util.spec_from_file_location("process", source)
process = importlib.util.module_from_spec(spec)
spec.loader.exec_module(process)
sys.path.insert(0, str(Path(source).parent.parent))
from src.facade import CAR_PAINT
from src.kit_materials import build_kit_materials

process.reset_scene()
work, out = Path(work), Path(out)
kit = build_kit_materials(work, car_paint=CAR_PAINT, size_px=16, photo=False)
atlas = process.make_textured_material("M_furniture", work / "kit_steel.png", 0.55)
fence = process.make_cutout_material("M_fence", work / "kit_paint.png", 0.6)
uv = kit["atlases"]["M_furniture"]
verts, faces, uvs, slots = [], [], [], []
offset = 0
for box, name, slot in (
    ((0, 0, 2, 0.12, 0.12, 4), "metal", 0),
    ((1, 0, 0.45, 3.6, 0.45, 0.05), "wood", 0),
    ((3, 0, 1, 2, 0.05, 2), None, 1),
):
    v, f = process._box(*box)
    verts.append(v)
    faces.append(f + offset)
    offset += len(v)
    uvs.append(np.tile(uv[name] if name else [0.2, 0.3], (len(f) * 3, 1)))
    slots += [slot] * len(f)
faces = np.vstack(faces)
n = len(faces)
obj = process.build_mesh_object(
    "Furniture", np.vstack(verts), faces.reshape(-1), np.arange(0, n * 3, 3),
    np.full(n, 3), np.vstack(uvs), np.array(slots), [atlas, fence], False,
)
counted = process.apply_kit_materials({"kit": kit}, work, out)
loops = np.zeros(len(obj.data.loops) * 2, dtype=np.float32)
obj.data.uv_layers.active.data.foreach_get("uv", loops)
process.write_material_list(out)
json.dump({
    "counted": counted,
    "slots": [m.name for m in obj.data.materials],
    "uv_span": float(np.ptp(loops.reshape(-1, 2)[:, 0])),
    "listed": json.loads((out / "materials.json").read_text())["materials"],
}, open(out / "result.json", "w"))
"""


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestKitMaterialsInBlender(unittest.TestCase):
    """apply_kit_materials and write_material_list run in Blender."""

    def test_atlas_faces_become_physical_materials(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            script = folder / "kit.py"
            script.write_text(_KIT_SCENE, encoding="utf-8")
            (folder / "work" / "area").mkdir(parents=True)
            (folder / "out").mkdir()
            result = subprocess.run(
                [sys.executable, str(script), str(REPO_ROOT / "blender" / "process.py"),
                 str(folder / "work" / "area"), str(folder / "out")],
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            found = json.loads((folder / "out" / "result.json").read_text(encoding="utf-8"))
            copied = sorted(p.name for p in (folder / "out").glob("kit_*.png"))

        self.assertEqual(found["counted"], {"metal": 12, "wood": 12})
        # The fence keeps its own material; the atlas is gone.
        self.assertEqual(found["slots"], ["M_kit_metal", "M_kit_wood", "M_fence"])
        # Box UVs in metres over the tile: a 3.6 m bench on a 1.8 m tile spans
        # two repeats, where the atlas UVs spanned nothing at all.
        self.assertGreater(found["uv_span"], 1.5)
        listed = found["listed"]
        self.assertEqual(listed["M_kit_metal"]["metallic"], 1.0)
        self.assertEqual(listed["M_kit_metal"]["mask_map"], "kit_steel_ms.png")
        self.assertTrue(listed["M_fence"]["alpha_clip"])
        self.assertTrue(listed["M_fence"]["double_sided"])
        self.assertIn("kit_wood_normal.png", copied)


class TestDecksOverLand(unittest.TestCase):
    """A deck over land is a plane for each road, path and square on it, its
    flights of steps treads between them, and the ground under it the road
    that runs under it (`src/raised.py`, `structures.fill_under_decks`)."""

    def test_the_floor_is_read_under_a_roof(self):
        """Under the station's awnings the roof has more readings than the
        floor: the floor is the plane with readings on it and none under it."""
        from src.raised import fit_plane

        rng = np.random.default_rng(1)
        points = rng.uniform(0.0, 20.0, size=(500, 2))
        z = 10.0 + 0.02 * points[:, 0] + rng.normal(0.0, 0.02, len(points))
        roof = rng.random(len(points)) < 0.55
        z[roof] = 16.0 + rng.normal(0.0, 0.05, int(roof.sum()))
        fit = fit_plane(points, z, seed=3)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(float(fit.at(10.0, 10.0)), 10.2, delta=0.05)
        self.assertAlmostEqual(float(fit.grad[0]), 0.02, delta=0.006)

    def _stairway(self):
        """A deck 40 m by 10 m: a square at 4 m, a flight of steps, a square
        at 7 m, the surface model reading each as it is."""
        import shapely

        from src.raised import plan_raised

        def dsm(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            return np.clip(4.0 + 0.3 * (x - 15.0), 4.0, 7.0)

        def ground(x, y):
            return np.zeros(np.shape(np.atleast_1d(x)))

        parts = [
            (shapely.box(0.0, 0.0, 15.0, 10.0), "voetpad"),
            (shapely.box(15.0, 0.0, 25.0, 10.0), "voetpad op trap"),
            (shapely.box(25.0, 0.0, 40.0, 10.0), "voetpad"),
        ]
        return plan_raised([shapely.box(0.0, 0.0, 40.0, 10.0)], parts, ground_at=ground, dsm_at=dsm)

    def test_each_square_on_a_deck_has_its_own_level(self):
        plan = self._stairway()
        self.assertAlmostEqual(float(plan.top(5.0, 5.0)[0]), 4.0, delta=0.05)
        self.assertAlmostEqual(float(plan.top(35.0, 5.0)[0]), 7.0, delta=0.05)
        self.assertEqual(plan.counts.get("flights"), 1)

    def test_a_flight_of_steps_climbs_from_one_square_to_the_other(self):
        plan = self._stairway()
        # What stands on it walks up its pitch line.
        x = np.linspace(15.5, 24.5, 19)
        z = plan.top(x, np.full_like(x, 5.0))
        self.assertTrue(np.isfinite(z).all())
        self.assertTrue((np.diff(z) >= -1e-6).all())
        self.assertGreater(z[-1] - z[0], 2.0)
        # And it is built as treads: level tops, one riser higher each.
        built = plan.geometry(0.8, 0.05)
        self.assertEqual({kind for _, kind in built}, {"deck", "stairs"})
        stairs = np.concatenate([t for t, kind in built if kind == "stairs"])
        normal = np.cross(stairs[:, 1] - stairs[:, 0], stairs[:, 2] - stairs[:, 0])
        up = normal[:, 2] > 0.99 * np.linalg.norm(normal, axis=1)
        treads = np.unique(np.round(stairs[up][:, :, 2].mean(axis=1), 2))
        self.assertGreater(len(treads), 8)
        self.assertLess(float(np.diff(treads).max()), 0.25)

    def test_a_bridge_part_with_no_type_above_the_ground_is_a_deck(self):
        """The railway's viaducts at Utrecht Centraal are drawn so: left out,
        the track lay on the ground and the road under it ran into a bank."""
        from src.structures import KIND_DECK, KIND_PIER, _bridge_kind

        self.assertEqual(_bridge_kind({"relatieve_hoogteligging": 1}), (KIND_DECK, 1))
        self.assertEqual(
            _bridge_kind({"type_overbruggingsdeel": "waardeOnbekend", "relatieve_hoogteligging": 2}),
            (KIND_DECK, 2),
        )
        self.assertIsNone(_bridge_kind({"relatieve_hoogteligging": 0})[0])
        self.assertEqual(
            _bridge_kind({"type_overbruggingsdeel": "pijler", "relatieve_hoogteligging": 0})[0],
            KIND_PIER,
        )

    def test_track_on_a_viaduct_lies_on_the_deck_as_built(self):
        """The surface model's cell under the track is as often a train as
        the deck: where a deck is planned, the track lies on it."""
        from src.rails import KIND_TRAIN, RailLine, RailSet, build_track_geometry

        line = np.array([[0.0, 0.0], [40.0, 0.0]])
        flat = lambda x, y: np.zeros_like(np.asarray(x, dtype=float))  # noqa: E731
        train = lambda points, ground: np.full(len(points), 9.0)  # noqa: E731
        deck = lambda x, y: np.where(np.asarray(x, dtype=float) < 30.0, 4.4, np.nan)  # noqa: E731
        rails = RailSet(lines=[RailLine(line, KIND_TRAIN, 1)])
        build_track_geometry(rails, flat, deck_sampler=train, deck_at=deck)
        self.assertEqual(rails.counts.get("tracks_on_a_deck"), 1)
        tris = rails.ballast_tris
        on = tris[:, :, 0].max(axis=1) < 26.0
        off = tris[:, :, 0].min(axis=1) > 34.0
        self.assertLess(tris[on][:, :, 2].max(), 5.5)
        self.assertGreater(tris[on][:, :, 2].min(), 4.3)
        self.assertGreater(tris[off][:, :, 2].min(), 8.9)

    # ---- the ground under a viaduct ---------------------------------------

    def _viaduct(self, dsm=True):
        """A viaduct running east over a road running north: the road at
        -1 m, the banks of grass either side at 4 m, the deck at 5 m. Under
        the deck's west half the survey read the deck as the ground, and a
        tree on it; under its east half it saw nothing. The grid filled the
        hole from all round: 4.5 m, a bank across the road."""
        from types import SimpleNamespace
        from unittest import mock

        import rasterio
        from rasterio.transform import from_origin

        import src.structures as structures
        from src.geo import BBox

        def survey(x, y):
            road = (x > 40.0) & (x < 60.0)
            under = (y > 45.0) & (y < 55.0)
            z = np.where(road, -1.0, 4.0)
            return np.where(under, np.where(x < 50.0, 5.0, np.nan), z)

        def surface(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            y = np.atleast_1d(np.asarray(y, dtype=float))
            under = (y > 45.0) & (y < 55.0)
            z = np.where((x > 40.0) & (x < 60.0), -1.0, 4.0)
            z = np.where(under, 5.0, z)
            return np.where(under & (x > 26.0) & (x < 34.0), 12.0, z)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tif = Path(tmp.name) / "dtm.tif"
        centres = 0.25 + 0.5 * np.arange(200)
        cx, cy = np.meshgrid(centres, 100.0 - centres)
        with rasterio.open(
            tif, "w", driver="GTiff", width=200, height=200, count=1,
            dtype="float32", transform=from_origin(0.0, 100.0, 0.5, 0.5), nodata=None,
        ) as dataset:
            dataset.write(survey(cx, cy).astype(np.float32)[None])

        xs = ys = np.arange(101, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        heights = survey(gx, gy)
        heights = np.where(np.isfinite(heights) & ~((gy > 45.0) & (gy < 55.0)), heights, 4.5)
        terrain = SimpleNamespace(xs=xs, ys=ys, heights=heights.astype(np.float32),
                                  measured=heights.astype(np.float32), geotiff_path=tif)

        def feature(ring, **properties):
            return {"geometry": {"type": "Polygon", "coordinates": [ring.tolist()]},
                    "properties": properties}

        rows = {
            "overbruggingsdeel": [feature(_rect_ring(-5.0, 45.0, 105.0, 55.0),
                                          type_overbruggingsdeel="dek", relatieve_hoogteligging=1)],
            "wegdeel": [feature(_rect_ring(40.0, -5.0, 60.0, 105.0),
                                functie="rijbaan lokale weg", relatieve_hoogteligging=0)],
            "begroeidterreindeel": [
                feature(_rect_ring(-5.0, -5.0, 40.0, 105.0), relatieve_hoogteligging=0),
                feature(_rect_ring(60.0, -5.0, 105.0, 105.0), relatieve_hoogteligging=0),
            ],
        }

        def fetch(collection, _bbox, **_kwargs):
            return rows.get(collection, []), SimpleNamespace(summary=lambda: "")

        with mock.patch.object(structures, "fetch_current", fetch):
            stats = structures.fill_under_decks(
                terrain, BBox(0.0, 0.0, 100.0, 100.0), structures_cfg={},
                dsm_at=surface if dsm else None,
            )
        return terrain, stats

    def test_the_road_under_a_viaduct_is_at_its_own_height(self):
        terrain, stats = self._viaduct()
        self.assertEqual(stats["decks"], 1)
        for grid in (terrain.heights, terrain.measured):
            # [iy, ix]: the road under the deck, on both halves.
            for ix in (45, 50, 55):
                self.assertAlmostEqual(float(grid[50, ix]), -1.0, delta=0.05)

    def test_the_deck_read_as_ground_is_not_the_ground(self):
        """Under the west half the survey read the deck; under the tree on it
        the surface model stood far over that reading, and it still was."""
        terrain, stats = self._viaduct()
        self.assertGreater(stats["read_the_deck"], 0)
        self.assertEqual(stats["kept_as_ground"], 0)
        # The banks under the deck at the banks' height, the tree's too.
        for ix in (10, 30, 80):
            self.assertAlmostEqual(float(terrain.measured[50, ix]), 4.0, delta=0.05)

    def test_without_the_surface_model_only_the_unseen_ground_is_filled(self):
        terrain, stats = self._viaduct(dsm=False)
        self.assertEqual(stats["read_the_deck"], 0)
        # Read as ground, with nothing to say otherwise: kept as it was.
        self.assertAlmostEqual(float(terrain.measured[50, 45]), 4.5, delta=0.05)
        # The rest from the road's readings, no longer the bank across it.
        self.assertLess(float(terrain.measured[50, 55]), 4.0)

    # ---- a ramp into a car park -------------------------------------------

    @staticmethod
    def _ramp_survey(x, y):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        out = np.full(x.shape, 3.0)
        lane = np.abs(y) < 3.0
        down = lane & (x < 0.0)
        # The open ramp climbs at 10% to the street, 30 m out.
        out[down] = -0.3 + 0.1 * np.minimum(-x[down], 33.0)
        out[lane & (x >= 0.0) & (x <= 20.0)] = np.nan
        return out

    def _ramp_plan(self, survey, polygons=()):
        import shapely

        from src.tunnels import plan_tunnels

        return plan_tunnels(
            list(polygons), ground=lambda x, y: np.full(np.shape(np.atleast_1d(x)), 3.0),
            survey=survey, area=shapely.box(-100.0, -50.0, 100.0, 50.0),
            ramps=[shapely.box(0.0, -3.0, 20.0, 3.0)],
        )

    def test_a_road_below_ground_with_a_mouth_is_a_car_park_ramp(self):
        plan = self._ramp_plan(self._ramp_survey)
        self.assertEqual(len(plan), 1)
        tunnel = plan.tunnels[0]
        self.assertTrue(tunnel.ramp)
        self.assertEqual(len(tunnel.portals), 1)
        self.assertAlmostEqual(tunnel.portals[0].floor_nap, -0.15, delta=0.3)
        self.assertTrue(tunnel.stats["car_park_ramp"])

    def test_a_road_below_ground_with_no_mouth_is_left_alone(self):
        flat = lambda x, y: np.full(np.shape(np.atleast_1d(x)), 3.0)  # noqa: E731
        self.assertEqual(len(self._ramp_plan(flat)), 0)

    def test_a_ramp_in_a_tunnel_is_that_tunnel(self):
        import shapely

        plan = self._ramp_plan(self._ramp_survey, polygons=[shapely.box(-2.0, -3.0, 30.0, 3.0)])
        self.assertEqual(sum(1 for t in plan.tunnels if t.ramp), 0)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--offline"], verbosity=2)
