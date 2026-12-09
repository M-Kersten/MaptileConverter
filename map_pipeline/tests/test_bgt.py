"""Tests for src/bgt.py."""

from __future__ import annotations

import unittest


class TestBgtVersioning(unittest.TestCase):
    """Every BGT collection returns its full version history."""

    def test_only_the_open_registration_is_current(self):
        from src.bgt import is_current

        self.assertTrue(is_current({"lokaal_id": "a"}))
        self.assertTrue(is_current({"lokaal_id": "a", "eind_registratie": None}))
        self.assertFalse(
            is_current({"lokaal_id": "a", "eind_registratie": "2022-01-14"})
        )
