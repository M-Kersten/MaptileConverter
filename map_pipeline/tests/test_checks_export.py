"""Tests of src/checks/export.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path


class TestMaterialsCheck(unittest.TestCase):
    """The materials on the faces held against the table (docs/PLAN.md, 4.1)."""

    def _materials_check(self, used):
        """The check as check_export runs it, on a summary that says `used`."""
        from src.checks.common import CheckReport
        from src.checks.export import check_export
        from src.geo import BBox

        report = CheckReport()
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            summary = {"bounds_local": {"x": [-200.0, 200.0], "y": [-200.0, 200.0]},
                       "materials_used": used}
            (work / "blender_summary.json").write_text(json.dumps(summary), encoding="utf-8")
            check_export(report, work, work_dir=work, bbox=BBox(0.0, 0.0, 400.0, 400.0),
                         fbx_name="model.fbx", aerial_name="aerial.png",
                         metadata_name="metadata.json")
        (check,) = [c for c in report.checks if c.name == "materials_in_table"]
        return check

    def test_the_table_and_the_photo_pass(self):
        self.assertTrue(self._materials_check(["Asfalt", "Beton", "Gras", "M_aerial"]).passed)

    def test_a_name_outside_the_table_is_a_warning_with_the_name(self):
        """Today's textured materials are outside the table until their
        packages replace them, so this warns rather than fails."""
        check = self._materials_check(["Asfalt", "M_aerial", "M_facade_04_historic_1", "M_tree"])
        self.assertFalse(check.passed)
        self.assertEqual(check.severity, "warning")
        self.assertIn("2 of the 4", check.detail)
        self.assertIn("M_facade_04_historic_1, M_tree", check.detail)
        self.assertNotIn("M_aerial", check.detail)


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
