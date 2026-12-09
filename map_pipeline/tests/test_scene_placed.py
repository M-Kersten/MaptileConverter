"""Tests for blender/scene/placed.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.furniture import HEIGHTS_M
from src.materials import material
from src.placements import FURNITURE_KINDS
from tests.helpers import _process_namespace, _scene_source


class TestTreeShape(unittest.TestCase):
    """A tree used to be a sphere on a prism, which reads as a lollipop.

    None of this is about triangle count for its own sake -- the budget barely
    moved, from 42 to 46 triangles a tree on a real height mix. It is about a
    wooded square kilometre not being fifteen thousand copies of one ball.
    """

    @staticmethod
    def _shapes():
        import re

        source = _scene_source()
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

    def test_the_trunk_is_bark_and_the_crown_leaves(self):
        """Two table materials instead of the atlas: per face, 0 for the trunk
        and 1 for the crown, in the order of `TREE_MATERIALS`."""
        namespace = _process_namespace({
            "_octahedron_canopy", "_tree_dice", "_lobed_crown", "_shape_lean", "_unit_tree",
            "TREE_MATERIALS",
        })
        self.assertEqual(list(namespace["TREE_MATERIALS"].values()), ["Boomstam", "Blad"])
        for name in namespace["TREE_MATERIALS"].values():
            material(name)
        for lobes in (1, 2):
            vertices, faces, uvs, which = namespace["_unit_tree"](lobes, 0.35, 2)
            self.assertEqual((len(which), len(uvs)), (len(faces), 3 * len(faces)))
            trunk_top = vertices[faces[which == 0]][:, :, 2].max()
            self.assertEqual(sorted(set(which.tolist())), [0, 1])
            self.assertLess(trunk_top, 0.35 + 0.15 * 0.65 + 1e-9, "a crown face wears bark")
            self.assertLess(np.abs(vertices[faces[which == 0]][:, :, :2]).max(), 0.25)


class TestFurnitureStandIns(unittest.TestCase):
    """One mesh per kind, built from the manifest, on table materials."""

    NAMES = {"_box", "_furniture_standin", "build_furniture", "FURNITURE_STANDINS",
             "FURNITURE_MATERIALS", "_BOX_UV_AXES"}

    def test_every_kind_has_a_stand_in_as_tall_as_the_kind(self):
        namespace = _process_namespace(self.NAMES)
        self.assertEqual(set(namespace["FURNITURE_STANDINS"]), set(FURNITURE_KINDS))
        for name in namespace["FURNITURE_MATERIALS"].values():
            material(name)
        for kind in FURNITURE_KINDS:
            vertices, faces, uvs, which, parts = namespace["_furniture_standin"](kind)
            with self.subTest(kind=kind):
                self.assertAlmostEqual(float(vertices[:, 2].min()), 0.0, places=9)
                self.assertAlmostEqual(float(vertices[:, 2].max()), HEIGHTS_M[kind], places=9)
                # The first box stands on the spot, so a piece is where the
                # manifest says.
                self.assertTrue(np.allclose(vertices[:8, :2].mean(axis=0), 0.0))
                self.assertEqual((len(uvs), len(which)), (3 * len(faces), len(faces)))
                self.assertEqual(sorted(set(which.tolist())), list(range(len(parts))))
        # UVs in metres: the seat of a bench is 1.8 by 0.5 m on its top.
        vertices, faces, uvs, *_ = namespace["_furniture_standin"]("bench")
        top = uvs[6:12]
        self.assertTrue(np.allclose(top.max(axis=0) - top.min(axis=0), (1.8, 0.5)))

    def test_each_piece_stands_where_the_manifest_says_facing_its_yaw(self):
        made, linked = [], []

        def build_mesh_object(name, vertices, loops, starts, totals, uvs, mats, materials, **_):
            obj = SimpleNamespace(name=name, vertices=vertices, loops=loops, uvs=uvs,
                                  mats=mats, materials=materials, parent=None)
            made.append(obj)
            return obj

        bpy = SimpleNamespace(
            data=SimpleNamespace(objects=SimpleNamespace(new=lambda name, data: SimpleNamespace(name=name))),
            context=SimpleNamespace(scene=SimpleNamespace(collection=SimpleNamespace(
                objects=SimpleNamespace(link=linked.append)))),
        )
        namespace = _process_namespace(self.NAMES, {
            "json": json, "bpy": bpy, "build_mesh_object": build_mesh_object,
            "table_material": lambda name: name,
        })
        items = [
            {"key": "furniture.lamppost", "id": "f000001", "x": 10.0, "y": 1.5, "z": -20.0, "yaw": 0.0},
            {"key": "furniture.lamppost", "id": "f000002", "x": -30.0, "y": 0.5, "z": 40.0, "yaw": 90.0},
            {"key": "furniture.bench", "id": "f000003", "x": 5.0, "y": 0.0, "z": 5.0, "yaw": 225.0},
            {"key": "tree.deciduous.m", "id": "t000001", "x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "placements.json").write_text(json.dumps({"items": items}))
            objects = namespace["build_furniture"]({"furniture": {"placements": "placements.json"}},
                                                   Path(tmp), Path(tmp))
        self.assertEqual([o.name for o in objects],
                         ["Street furniture", "Furniture_bench", "Furniture_lamppost"])
        self.assertEqual(linked, objects[:1])
        self.assertTrue(all(o.parent is objects[0] for o in objects[1:]))
        lamps = objects[2]
        self.assertEqual(lamps.materials, ["Staal"])
        self.assertEqual(sorted(objects[1].materials), ["Hout", "Staal"])
        self.assertEqual((len(lamps.vertices), len(lamps.loops)), (2 * 16, 2 * 72))
        for piece, (x, ground, z, arm) in enumerate(((10.0, 1.5, -20.0, (0, 1)), (-30.0, 0.5, 40.0, (1, 0)))):
            corners = lamps.vertices[16 * piece:16 * (piece + 1)]
            self.assertTrue(np.allclose(corners[:8, :2].mean(axis=0), (x, z)))
            self.assertAlmostEqual(float(corners[:, 2].min()), ground)
            reach = corners[8:, :2].mean(axis=0) - corners[:8, :2].mean(axis=0)
            self.assertTrue(np.allclose(reach / np.linalg.norm(reach), arm), reach)
        # Facing south-west: the back of the bench is to the north-east.
        bench = objects[1].vertices
        back = bench[8:16, :2].mean(axis=0) - bench[:8, :2].mean(axis=0)
        self.assertTrue(np.allclose(back / np.linalg.norm(back), (np.sqrt(0.5), np.sqrt(0.5))))

    def test_nothing_is_built_without_a_manifest(self):
        namespace = _process_namespace(self.NAMES)
        with tempfile.TemporaryDirectory() as tmp:
            for section in ({}, {"placements": "placements.json"}):
                self.assertEqual(namespace["build_furniture"]({"furniture": section}, Path(tmp), Path(tmp)), [])

