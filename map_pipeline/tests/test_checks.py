"""Tests for src/checks/."""

from __future__ import annotations

import unittest

import numpy as np


class TestCentringCheck(unittest.TestCase):
    """A lopsided model is not an off-origin model."""

    @staticmethod
    def _centre_of(overhang_near: float, overhang_far: float, bbox: float = 1000.0):
        """The model bounds a given overhang produces, as (centre, span)."""
        low = -bbox / 2 - overhang_near
        high = bbox / 2 + overhang_far
        return 0.5 * (low + high), high - low

    def test_a_symmetric_overhang_is_centred(self):
        from src.checks.export import _centring_tolerance

        centre, span = self._centre_of(40.0, 40.0)
        self.assertAlmostEqual(centre, 0.0)
        self.assertLessEqual(abs(centre), _centring_tolerance(span, 1000.0))

    def test_all_the_overhang_on_one_side_still_passes(self):
        """One long warehouse near an edge is enough to do this."""
        from src.checks.export import _centring_tolerance

        centre, span = self._centre_of(80.0, 0.0)
        self.assertAlmostEqual(centre, -40.0)
        self.assertLessEqual(abs(centre), _centring_tolerance(span, 1000.0))

    def test_the_reported_failure_would_now_pass(self):
        """31 m off centre, which the old fixed 30 m limit rejected."""
        from src.checks.export import _centring_tolerance

        centre, span = self._centre_of(70.0, 7.8)
        self.assertAlmostEqual(centre, -31.1)
        self.assertLessEqual(abs(centre), _centring_tolerance(span, 1000.0))

    def test_a_wrong_origin_is_still_caught(self):
        """It shifts the model without changing its span, so it cannot hide."""
        from src.checks.export import _centring_tolerance

        # Terrain displaced 200 m east: same span, badly off centre.
        span = 1000.0
        self.assertGreater(200.0, _centring_tolerance(span, 1000.0))

    def test_a_small_offset_is_caught_when_there_is_no_overhang_to_spend(self):
        from src.checks.export import _centring_tolerance

        # Nothing hangs over, so almost nothing is allowed.
        self.assertLess(_centring_tolerance(1000.0, 1000.0), 1.5)

    def test_the_tolerance_never_exceeds_what_the_span_check_allows(self):
        from src.checks.export import _centring_tolerance

        # model_span caps the overhang at 120 m, so this caps out near 60.
        self.assertLess(_centring_tolerance(1120.0, 1000.0), 62.0)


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
        from src.checks import CheckReport, check_barriers

        report = CheckReport()
        check_barriers(report, barriers, lambda x, y: np.zeros(np.shape(x)))
        return {c.name: c for c in report.checks}["barriers_are_a_believable_height"]

    def test_a_nine_metre_wall_is_a_mistake(self):
        self.assertFalse(self._verdict(self._barriers("wall", 9.0)).passed)

    def test_an_awning_eight_metres_up_is_not(self):
        self.assertTrue(self._verdict(self._barriers("awning", 8.5)).passed)

    def test_nor_a_retaining_wall_as_tall_as_its_cutting_is_deep(self):
        self.assertTrue(self._verdict(self._barriers("retaining_wall", 9.0)).passed)

    def test_nor_a_wall_the_ground_drops_at_as_tall_as_the_drop(self):
        """The wing walls of the viaduct at Hazeldonk hold its ramp 8.4 m over
        the A16: stood on their lower side they are 10 m of wall."""
        self.assertTrue(self._verdict(self._barriers("holding_wall", 10.0)).passed)

    def test_a_parapet_is_measured_from_its_deck_and_a_wall_under_it_from_the_bed(self):
        """Over a canal the ground is the bed. A parapet stands on the deck
        four metres up; a wall the BGT puts under the bridge stands in the
        water on the bed, and the deck over it is not its ground."""
        from src.barriers import BarrierSet
        from src.checks import CheckReport, check_barriers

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


class TestCheckOrder(unittest.TestCase):
    """`run_checks` runs every module's checks in order of rank, which is
    their order in validation.json."""

    def test_every_check_has_a_rank_of_its_own(self):
        """Two checks at one rank would run in the order of their modules'
        names, and a renamed module would reorder the report."""
        import importlib
        import pkgutil

        import src.checks

        ranks = []
        for info in pkgutil.iter_modules(src.checks.__path__):
            module = importlib.import_module(f"src.checks.{info.name}")
            ranks += [rank for rank, _ in getattr(module, "CHECKS", ())]
        self.assertGreater(len(ranks), 20)
        self.assertEqual(len(ranks), len(set(ranks)), sorted(ranks))
