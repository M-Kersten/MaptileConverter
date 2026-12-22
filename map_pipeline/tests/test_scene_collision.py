"""Tests for blender/scene/collision.py and the colliders src/barriers.py hands it."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from src.plan import Plan

from tests.helpers import _collision_ns, _scene_source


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

        source = _scene_source()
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

        return barriers_module.build_barriers(
            Plan.of(BBox(0.0, 0.0, 100.0, 100.0), fake_fetch), folder,
            barriers_cfg={"page_limit": 10, "timeout_s": 1,
                          "max_retries": 1, "max_pages": 1},
            terrain=Terrain(),
            **({} if collision is None else {"collision": collision}),
        )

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
            # Up on a deck no one draws, the floor of a building over the
            # canal: stood on the water it ran across the canal.
            {"properties": {"type": "muur", "relatieve_hoogteligging": 1},
             "geometry": {"type": "LineString", "coordinates": [[90, 20], [90, 80]]}},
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

        with tempfile.TemporaryDirectory() as tmp:
            built = barriers_module.build_barriers(
                Plan.of(BBox(0.0, 0.0, 100.0, 100.0), fake_fetch), Path(tmp),
                barriers_cfg={"page_limit": 10, "timeout_s": 1,
                              "max_retries": 1, "max_pages": 1},
                terrain=Terrain(), deck_at=deck_at,
            )
        v = built.vertices
        parapet = v[np.abs(v[:, 0] - 40) < 1]
        ground_wall = v[np.abs(v[:, 0] - 70) < 1]
        self.assertGreaterEqual(parapet[:, 2].min(), 2.5 - 0.3)
        self.assertLess(ground_wall[:, 2].min(), 0.0)
        self.assertFalse((np.abs(v[:, 0] - 90) < 1).any())
        self.assertEqual(built.counts["raised_without_deck"], 1)

    def test_a_fence_on_the_ground_across_a_path_under_a_deck_stands_on_it(self):
        """The railway's fences west of Utrecht Centraal are at level 0 in the
        BGT and run across the cycle path under the tracks: stood on the
        path, they closed the passage. Across a path with no deck over it, a
        fence is a gate, and stays on the ground."""
        import tempfile

        import shapely

        import src.barriers as barriers_module
        from src.geo import BBox

        def line(x):
            return {"properties": {"plus_type": "hek", "relatieve_hoogteligging": 0, "lokaal_id": f"hek{x:.0f}"},
                    "geometry": {"type": "LineString", "coordinates": [[x, 30], [x, 70]]}}

        features = {
            "scheiding_lijn": [line(40.0), line(80.0)],
            "wegdeel": [{"properties": {"functie": "fietspad"},
                         "geometry": shapely.geometry.mapping(shapely.box(0.0, 47.0, 100.0, 53.0))}],
        }

        def fake_fetch(collection, bbox, class_field=None, **kw):
            return features.get(collection, []), {}

        class Terrain:
            def surface(self, x, y):
                return np.zeros(np.shape(np.atleast_1d(x)))

        def deck_at(x, y):
            x = np.atleast_1d(np.asarray(x, float))
            return np.where((x > 30) & (x < 50), 4.3, np.nan)

        with tempfile.TemporaryDirectory() as tmp:
            built = barriers_module.build_barriers(
                Plan.of(BBox(0.0, 0.0, 100.0, 100.0), fake_fetch), Path(tmp),
                barriers_cfg={"page_limit": 10, "timeout_s": 1,
                              "max_retries": 1, "max_pages": 1},
                terrain=Terrain(), deck_at=deck_at,
            )
        v = built.vertices
        on_deck, gate = v[np.abs(v[:, 0] - 40) < 1], v[np.abs(v[:, 0] - 80) < 1]
        self.assertGreaterEqual(float(on_deck[:, 2].min()), 4.3 - 0.3)
        self.assertLess(float(gate[:, 2].min()), 0.1)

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

        with tempfile.TemporaryDirectory() as tmp:
            built = barriers_module.build_barriers(
                Plan.of(BBox(0.0, 0.0, 100.0, 100.0), fake_fetch), Path(tmp),
                barriers_cfg={"page_limit": 10, "timeout_s": 1,
                              "max_retries": 1, "max_pages": 1},
                terrain=Terrain(), deck_at=deck_at,
            )
        v = built.vertices
        parapet = v[np.abs(v[:, 0] - 40) < 1]
        ground_wall = v[np.abs(v[:, 0] - 70) < 1]
        self.assertAlmostEqual(parapet[:, 2].max(), 2.5 + barriers_module.PARAPET_M, places=2)
        self.assertAlmostEqual(ground_wall[:, 2].max(), barriers_module.WALL_CLASSES["wall"].unmeasured_m, places=2)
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
            with tempfile.TemporaryDirectory() as tmp:
                return barriers_module.build_barriers(
                    Plan.of(BBox(0.0, 0.0, 100.0, 100.0), fake_fetch), Path(tmp),
                    barriers_cfg={"page_limit": 10, "timeout_s": 1,
                                  "max_retries": 1, "max_pages": 1,
                                  **({"heights": heights} if heights else {})},
                    terrain=Terrain(), deck_at=deck_at,
                )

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

    def _bridge_barriers(self, lines, deck_at, areas=()):
        import tempfile

        import src.barriers as barriers_module
        from src.geo import BBox

        def fake_fetch(collection, bbox, class_field=None, **kw):
            return {"scheiding_lijn": lines, "scheiding_vlak": list(areas)}.get(collection, []), {}

        class Terrain:
            def surface(self, x, y):
                return np.zeros(np.shape(np.atleast_1d(x)))

        with tempfile.TemporaryDirectory() as tmp:
            return barriers_module.build_barriers(
                Plan.of(BBox(0.0, 0.0, 100.0, 100.0), fake_fetch), Path(tmp),
                barriers_cfg={"page_limit": 10, "timeout_s": 1, "max_retries": 1, "max_pages": 1},
                terrain=Terrain(), deck_at=deck_at,
            )

    def test_a_railing_along_a_bridges_parapet_is_the_parapets(self):
        """The BGT draws an Oudegracht bridge's parapet twice, a wall and a
        fence on one line. Both drawn, the railing stood inside the brick and
        ran out past its ends; past the parapet it stays, running on."""
        def line(kind, y0, y1):
            return {"properties": {"type": kind, "relatieve_hoogteligging": 1},
                    "geometry": {"type": "LineString", "coordinates": [[40, y0], [40, y1]]}}

        def deck_at(x, y):
            x = np.atleast_1d(np.asarray(x, float))
            return np.where((x > 35) & (x < 45), 2.5, np.nan)

        built = self._bridge_barriers([line("muur", 20, 60), line("hek", 20, 80)], deck_at)
        # Mostly the BGT draws the parapet as an area, the wall's own outline.
        area = {"properties": {"type": "muur", "relatieve_hoogteligging": 1},
                "geometry": {"type": "Polygon",
                             "coordinates": [[[39.8, 20], [40.2, 20], [40.2, 60], [39.8, 60], [39.8, 20]]]}}
        as_area = self._bridge_barriers([line("hek", 20, 80)], deck_at, areas=[area])
        kinds = list(built.kind_names)
        on = built.triangles[built.kind == kinds.index("railing")].reshape(-1)
        y = built.vertices[on, 1]
        self.assertGreaterEqual(float(y.min()), 60.0 - 0.01)
        self.assertAlmostEqual(float(y.max()), 80.0, places=2)
        self.assertAlmostEqual(built.counts["railing_along_parapets_m"], 40.0, places=0)
        self.assertAlmostEqual(as_area.counts["railing_along_parapets_m"], 40.0, places=0)

    def test_a_fence_where_a_street_runs_onto_a_deck_is_its_railing(self):
        """A yard's 1.8 m fence at a bridge's end, its foot down the bank,
        stood up to 5 m tall across the Catharijnesingel's bridge ends. Where
        the deck is level with the street it is the bridge's railing; under
        a viaduct 5 m up it stays a fence on the ground."""
        def fence(x):
            return {"properties": {"type": "hek", "relatieve_hoogteligging": 0},
                    "geometry": {"type": "LineString", "coordinates": [[x, 20], [x, 30]]}}

        def deck_at(x, y):
            x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
            end = (x > 35) & (x < 45) & (y > 25)
            viaduct = (x > 65) & (x < 75)
            return np.where(end, 0.3, np.where(viaduct, 5.0, np.nan))

        import src.barriers as barriers_module

        built = self._bridge_barriers([fence(40.0), fence(70.0)], deck_at)
        v = built.vertices
        end, under = v[np.abs(v[:, 0] - 40) < 1], v[np.abs(v[:, 0] - 70) < 1]
        self.assertAlmostEqual(float(end[:, 2].max()), 0.3 + barriers_module.RAILING_M, places=2)
        self.assertAlmostEqual(float(under[:, 2].max()), 1.8, places=2)
        self.assertEqual(built.counts["fences_at_a_decks_end"], 1)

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

        with tempfile.TemporaryDirectory() as tmp:
            built = barriers_module.build_barriers(
                Plan.of(BBox(0.0, 0.0, 100.0, 100.0), fake_fetch), Path(tmp),
                barriers_cfg={"page_limit": 10, "timeout_s": 1,
                              "max_retries": 1, "max_pages": 1},
                terrain=Terrain(), deck_at=deck_at,
            )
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

        with tempfile.TemporaryDirectory() as tmp:
            built = barriers_module.build_barriers(
                Plan.of(BBox(0.0, 0.0, 100.0, 100.0), fake_fetch), Path(tmp),
                barriers_cfg={"page_limit": 10, "timeout_s": 1,
                              "max_retries": 1, "max_pages": 1},
                terrain=Terrain(), deck_at=deck_at,
            )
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

        with tempfile.TemporaryDirectory() as tmp:
            built = barriers_module.build_barriers(
                Plan.of(BBox(0.0, 0.0, 100.0, 100.0), fake_fetch), Path(tmp),
                barriers_cfg={"page_limit": 10, "timeout_s": 1,
                              "max_retries": 1, "max_pages": 1},
                terrain=Terrain(),
            )
        v = built.vertices
        self.assertFalse((np.abs(v[:, 0] - 40) < 1).any())
        self.assertTrue((np.abs(v[:, 0] - 70) < 1).any())
        self.assertEqual(built.counts.get("below_ground_left_out"), 1)

    def test_the_deck_surface_reaches_the_parapet_on_its_edge(self):
        """A wall is swept on both faces, and a parapet runs along the deck's
        very edge: read only inside the outline, one face stood on the deck
        and the other on the canal bed, a comb of teeth down to the water."""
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

        from src.plan import Plan

        at = structures.plan_decks(
            BBox(0.0, 0.0, 100.0, 100.0), structures_cfg={}, terrain=Terrain(), dsm_sampler=dsm,
            bgt=Plan.of(BBox(0.0, 0.0, 100.0, 100.0), {"overbruggingsdeel": rows}),
        ).at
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

        from src.stages import structures

        source = inspect.getsource(structures.walls_and_fences)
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

    _collision_ns = staticmethod(_collision_ns)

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

    def test_the_buildings_collide_with_their_plain_shell(self):
        """Collision_Buildings is the walls as 3DBAG gave them, before any
        opening was cut, with the roofs and passages: no reveal, panel or
        part of the drawn walls, welded, in local coordinates."""
        import tempfile

        from src.buildings import ARCH_HOUSE, Building, BuildingSet, save_buildings
        from src.facades.parts import build_parts
        from src.facades.walls import cut_walls, plan_walls
        from src.photo_coverage import _SegmentIndex, mark_exposed, wall_faces

        x0, y0, x1, y1, h = 100000.0, 450000.0, 100010.2, 450008.0, 9.0
        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        walls = []
        for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
            a, b = np.array([ax, ay, 0.0]), np.array([bx, by, 0.0])
            walls += [[a, b, b + [0, 0, h]], [a, b + [0, 0, h], a + [0, 0, h]]]
        roof = [[[x0, y0, h], [x1, y0, h], [x1, y1, h]], [[x0, y0, h], [x1, y1, h], [x0, y1, h]]]
        house = Building("NL.IMBAG.Pand.1", np.array(walls), np.array(roof), 0.0, h, 3,
                         wall_top_nap=h, footprint_m2=81.6, build_year=1930, function=0)
        house.archetype = ARCH_HOUSE
        buildings = BuildingSet([house])
        faces = wall_faces(buildings)
        mark_exposed(faces, _SegmentIndex(faces))
        plan = plan_walls(buildings, faces)
        cut = cut_walls(buildings, plan)
        parts = build_parts(buildings, plan, cut, faces)
        self.assertGreater(len(cut.openings), 10)
        self.assertGreater(len(parts.tris), 100)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save_buildings(buildings, folder / "buildings.npz", walls=cut, parts=parts)
            scene = {"origin_rd": [100000.0, 450000.0], "ground_z_offset_nap": 0.0,
                     "buildings": {"file": "buildings.npz"}, "export": {"collision": True}}
            seen = {}
            namespace = self._collision_ns(on_build=lambda name, vertices, faces, *a, **k: seen.setdefault(
                name, (np.asarray(vertices), np.asarray(faces).reshape(-1, 3))))
            built = namespace["build_collision"](scene, folder)
        self.assertEqual(built, {"Collision_Buildings": 10})
        vertices, triangles = seen["Collision_Buildings"]
        # Eight corners, welded: a box of walls and a flat roof, nothing set back.
        self.assertEqual(len(vertices), 8)
        self.assertLess(float(np.abs(vertices[:, :2]).max()), 20.0)
        tris = vertices[triangles]
        on_outline = (np.isclose(tris[:, :, 0], 0.0) | np.isclose(tris[:, :, 0], 10.2)
                      | np.isclose(tris[:, :, 1], 0.0) | np.isclose(tris[:, :, 1], 8.0))
        self.assertTrue(on_outline.all(), "a vertex off the shell")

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
        (work_dir / "aerial.png").write_bytes(b"")
        return write_scene_description(
            name="test",
            geo=GeoContext.from_bbox(bbox),
            terrain=terrain,
            aerial=aerial,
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
            got = pipeline._blender_metadata(work)
        self.assertEqual(got, {"collision": block})

    def test_no_collision_block_when_there_are_no_colliders(self):
        """An empty "collision": {} in the metadata reads as a feature that
        failed. Nothing built means the key stays out."""
        import tempfile

        import pipeline

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            # No Blender run at all, e.g. --skip-blender.
            self.assertEqual(pipeline._blender_metadata(work), {})
            for summary in ({}, {"collision": {}}, {"collision": {"objects": {}}}):
                (work / "blender_summary.json").write_text(
                    json.dumps(summary), encoding="utf-8"
                )
                self.assertEqual(pipeline._blender_metadata(work), {})
            # And a half-written summary is not worth failing a run over.
            (work / "blender_summary.json").write_text("{ truncated", encoding="utf-8")
            self.assertEqual(pipeline._blender_metadata(work), {})

    def test_the_pipeline_puts_the_block_in_the_metadata(self):
        import inspect

        import pipeline

        source = inspect.getsource(pipeline.run)
        self.assertIn("_blender_metadata(work_dir)", source)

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

        source = _scene_source()
        body = re.search(r"\ndef reused_colliders\(.*?\n(?=\ndef )", source, re.S)
        self.assertIsNotNone(body, "reused_colliders moved")
        namespace: dict = {}
        exec(body.group(0), namespace)  # noqa: S102 - our own source
        reused = namespace["reused_colliders"]()
        self.assertIn("*_Terrein, *_Wegen, *_Snelweg, *_Voetpaden, *_Gras", reused)
        # A building's drawn walls carry reveals and parts: it has a proxy.
        self.assertNotIn("Pand_*", reused)
        for name, why in reused.items():
            self.assertGreater(len(why), 20, f"{name} has no reason given")
