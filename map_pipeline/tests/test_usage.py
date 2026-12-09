"""Tests for src/usage.py."""

from __future__ import annotations

import unittest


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
