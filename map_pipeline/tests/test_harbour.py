"""Tests for src/harbour.py."""

import tempfile
import unittest
from pathlib import Path

import numpy as np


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
        from src.checks import CheckReport, check_harbour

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
