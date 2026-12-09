"""Tests for src/structures.py."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np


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

    def test_a_deck_takes_the_median_of_what_the_dsm_sees(self):
        """The DSM over a bridge also holds railings and passing lorries."""
        from src.structures import deck_height

        def sampler(x, y):
            readings = np.full(len(np.atleast_1d(x)), 9.0)
            # A gantry and a lorry, which a mean would follow and a median not.
            readings[::7] = 40.0
            return readings

        self.assertAlmostEqual(
            deck_height([self._square()], sampler, ground=0.0), 9.0, places=6
        )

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

    def test_the_tunnel_is_level_with_the_ground_at_its_portals(self):
        from src.structures import tunnel_depth_profile

        # A 2 km tunnel running east-west.
        along = np.linspace(0, 2000, 201)
        points = np.column_stack([along, np.zeros_like(along)])
        depth = tunnel_depth_profile(points, depth_m=18.0, ramp_m=350.0)

        self.assertAlmostEqual(float(depth[0]), 0.0, places=6)
        self.assertAlmostEqual(float(depth[-1]), 0.0, places=6)

    def test_the_tunnel_reaches_its_full_depth_in_the_middle(self):
        from src.structures import tunnel_depth_profile

        along = np.linspace(0, 2000, 201)
        points = np.column_stack([along, np.zeros_like(along)])
        depth = tunnel_depth_profile(points, depth_m=18.0, ramp_m=350.0)

        self.assertAlmostEqual(float(depth.max()), 18.0, places=6)
        # The deepest point is in the middle, not at an end.
        self.assertGreater(float(depth[len(depth) // 2]), 17.9)

    def test_the_descent_has_no_kink_in_it(self):
        """Smoothstep, so the road eases into the ramp."""
        from src.structures import tunnel_depth_profile

        along = np.linspace(0, 2000, 401)
        points = np.column_stack([along, np.zeros_like(along)])
        depth = tunnel_depth_profile(points, depth_m=18.0, ramp_m=350.0)

        slope = np.diff(depth)
        # The gradient changes smoothly rather than stepping.
        self.assertLess(float(np.abs(np.diff(slope)).max()), 0.05)

    def test_a_short_tunnel_still_reaches_its_depth(self):
        from src.structures import tunnel_depth_profile

        along = np.linspace(0, 80, 41)
        points = np.column_stack([along, np.zeros_like(along)])
        depth = tunnel_depth_profile(points, depth_m=18.0, ramp_m=350.0)
        self.assertGreater(float(depth.max()), 17.0)
        self.assertAlmostEqual(float(depth[0]), 0.0, places=6)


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
