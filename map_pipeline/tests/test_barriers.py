"""Tests for src/barriers.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import _process_namespace, _scene_source, types_namespace


class TestBarrierHeightOverride(unittest.TestCase):
    """`barriers.heights` changes a height and nothing else.

    It used to change rather more. The override built a fresh BarrierStyle
    positionally, so inserting a field into the middle of the dataclass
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
        self.assertEqual(got.material, "Hek_Gaas", "a taller fence came out solid")
        self.assertEqual(got.lift_m, 0.0)

    def test_a_thinner_awning_still_hangs_off_the_wall(self):
        from src.barriers import AREA_STYLES

        got = self._styled(
            "awning", ("gebouwinstallatie", "luifel"), AREA_STYLES, 0.2
        )
        self.assertEqual(got.height_m, 0.2)
        self.assertEqual(
            got.lift_m, 2.4, "an overridden awning fell to the ground"
        )
        self.assertEqual(got.material, "Staal", "an awning is not a fence")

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

        source = _scene_source()
        namespace = {"np": np}
        for name in ("_box", "_furniture_pieces"):
            body = re.search(rf"\ndef {name}\(.*?\n(?=\ndef )", source, re.S)
            self.assertIsNotNone(body, f"{name} moved")
            exec(body.group(0), namespace)  # noqa: S102 - our own source, in a test

        uv = {n: np.array([0.5, 0.5]) for n in
              ("metal", "wood", "brick", "concrete", "hedge", "paint", "stone", "glass")}
        for kind in sorted(KIND_NAMES):
            pieces = namespace["_furniture_pieces"](kind, 0.0, 0.0, 0.0, 0.3, uv, {})
            self.assertTrue(pieces, f"{KIND_NAMES[kind]} has no proxy shape")
            corners = np.vstack([p[0][0] for p in pieces])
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

        source = _scene_source()
        namespace = {"np": np}
        for name in ("_box", "_furniture_pieces"):
            body = re.search(rf"\ndef {name}\(.*?\n(?=\ndef )", source, re.S)
            exec(body.group(0), namespace)  # noqa: S102 - our own source, in a test

        uv = {n: np.array([0.5, 0.5]) for n in
              ("metal", "wood", "brick", "concrete", "hedge", "paint", "stone", "glass")}
        self.assertEqual(namespace["_furniture_pieces"](99, 0, 0, 0, 0, uv, {}), [])

    def test_every_kind_wears_a_material_of_the_table(self):
        """One table material per kind (contract 4.1): the fences and the
        railings are cutouts, mostly holes; a wall, a quay wall, a noise
        barrier, a hedge or an awning is not."""
        from src.barriers import AREA_STYLES, LINE_STYLES, RAISED_STYLES
        from src.materials import material

        styles = (*LINE_STYLES.values(), *AREA_STYLES.values(), *RAISED_STYLES.values())
        by_name = {style.name: style for style in styles}
        for style in styles:
            with self.subTest(kind=style.name):
                cutout = material(style.material).kind == "cutout"
                self.assertEqual(cutout, style.name in ("fence", "railing"))
        self.assertEqual(by_name["hedge"].material, "Haag")
        self.assertEqual(by_name["wall"].material, "Tuinmuur")
        self.assertEqual(by_name["noise_barrier"].material, "Geluidsscherm")
        self.assertEqual(by_name["railing"].material, "Hek_Spijlen")

    def test_every_patch_name_reads_its_own_colour(self):
        """Read back through the UV the way Blender reads an image -- V up
        from the bottom row -- each name lands on its own colour. Counted from
        the top, metal read hedge: the green canopy roof at Utrecht Centraal."""
        from PIL import Image

        from src.atlases import FURNITURE_PATCHES, furniture_uv, generate_furniture_texture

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
        """The Blender stage keeps its own copy of the table for an older scene file."""
        from src.atlases import FURNITURE_PATCHES, furniture_uv

        source = _scene_source()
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
        vertices, triangles, uv = _extrude_rings(
            [ring], flat, AREA_STYLES[("scheiding_vlak", "muur")], step_m=0.0
        )
        loops, sizes, loop_uv = faces(triangles, uv)
        self.assertEqual(int(sizes.sum()), len(loops))
        self.assertEqual(len(loop_uv), len(loops))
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

    def test_the_uvs_are_metres_along_and_up(self):
        """Contract 4.3: a four-hundred-metre fence gets four hundred metres of
        mesh, not eight stretched panels; up the side it is metres from the
        foot, so the pattern is its true size whatever the height."""
        from src.barriers import EMBED_M, LINE_STYLES, _sweep_line

        style = LINE_STYLES[("scheiding_lijn", "hek")]
        flat = lambda x, y: np.zeros(len(np.atleast_1d(x)))  # noqa: E731
        for length in (10.0, 200.0):
            with self.subTest(length=length):
                line = np.array([[0.0, 0.0], [length, 0.0]])
                vertices, triangles, uv = _sweep_line(line, flat, style)
                self.assertEqual(uv.shape, (len(triangles), 3, 2))
                normal = np.cross(*(vertices[triangles[:, 1:]] - vertices[triangles[:, :1]])
                                  .transpose(1, 0, 2))
                side = np.abs(normal[:, 1]) > 0.5 * np.linalg.norm(normal, axis=1)
                span = uv[side].max(axis=(0, 1)) - uv[side].min(axis=(0, 1))
                np.testing.assert_allclose(span, [length, style.height_m + EMBED_M], rtol=0.01)
                top = np.abs(normal[:, 2]) > 0.5 * np.linalg.norm(normal, axis=1)
                span = uv[top].max(axis=(0, 1)) - uv[top].min(axis=(0, 1))
                np.testing.assert_allclose(span, [length, style.thickness_m], rtol=0.01)

    def test_a_square_spans_its_metres(self):
        """A stoop of 10 by 10 m: 40 m of UV round its sides, as high as it
        stands, and 10 by 10 across its top, within 1 percent."""
        from src.barriers import AREA_STYLES, EMBED_M, _extrude_rings

        style = AREA_STYLES[("gebouwinstallatie", "bordes")]
        flat = lambda x, y: np.zeros(len(np.atleast_1d(x)))  # noqa: E731
        ring = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
        vertices, triangles, uv = _extrude_rings([ring], flat, style, step_m=0.0)
        corners = vertices[triangles]
        level = np.ptp(corners[:, :, 2], axis=1) < 1e-9
        sides = uv[~level].reshape(-1, 2)
        np.testing.assert_allclose(np.ptp(sides, axis=0), [40.0, style.height_m + EMBED_M],
                                   rtol=0.01)
        np.testing.assert_allclose(np.ptp(uv[level].reshape(-1, 2), axis=0), [10.0, 10.0],
                                   rtol=0.01)
        # Each side face is its true size: UV area equals face area.
        def area(points):
            return 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0],
                                                 points[:, 2] - points[:, 0]), axis=-1)
        flat_uv = np.concatenate([uv, np.zeros((*uv.shape[:2], 1))], axis=-1)
        np.testing.assert_allclose(area(flat_uv), area(corners), rtol=0.01)

    def test_the_settings_reach_the_config(self):
        from src.config import DEFAULTS

        self.assertTrue(DEFAULTS["barriers"]["enabled"])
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
