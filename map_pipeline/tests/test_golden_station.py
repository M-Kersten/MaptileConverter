"""The golden station: the BGT round the underpass west of Utrecht Centraal.

A clip of the real register (`tests/data/station_underpass.json.gz`, 135 by
95 m): a railway deck of 3,046 m2 by the water, and the cycle paths and
footpaths that run under it. Each layer is checked on it as it builds on the
one before: the plan finds the way under the tracks, and the bridge built
over it is a way through, not an abutment the path runs into. That was the
underpass drawn as a slab with brick sides. `golden/station.json` is the
whole 400 m square round the station, for a build by hand.
"""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "station_underpass.json.gz"


def _clip():
    from src.geo import BBox
    from src.plan import Plan

    with gzip.open(DATA, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    return Plan.of(BBox(*data["window"]), data["features"])


class TestGoldenStation(unittest.TestCase):
    def test_the_plan_finds_the_way_under_the_tracks(self):
        plan = _clip()
        under = plan.role("underpass")
        self.assertEqual({p.kind.split()[0] for p in under}, {"fietspad", "voetpad"})
        for part in under:
            decks = plan.partners("underpass", part)
            tracks = {t.kind for t in plan.parts if t.collection == "spoor"
                      and any(t.shape.intersects(d.shape) for d in decks)}
            self.assertIn("trein", tracks)

    def test_the_bridge_over_it_is_a_way_through(self):
        """The paths at 0 m, the bank either side up to the deck at 7 m, the
        water by it: the bridge's body leaves room over every path, a
        ceiling its clearance up and walls along it."""
        import shapely

        from src import structures
        from src.surfaces import WaterBody
        from src.tunnels import CLEARANCE_M, MIN_CLEARANCE_M

        plan = _clip()
        paths = shapely.union_all([p.shape for p in plan.role("underpass")]).buffer(0.05)
        wet = [shapely.geometry.shape(f["geometry"]) for f in plan.features("waterdeel")]
        water = [WaterBody(rings=[np.asarray(w.exterior.coords)[:, :2]], level_nap=0.6,
                           area_m2=w.area, measured=True) for w in wet]
        canal = shapely.union_all(wet)

        class Bank:
            def sample(self, x, y):
                x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
                return np.where(shapely.contains_xy(canal, x, y), -1.0,
                                np.where(shapely.contains_xy(paths, x, y), 0.0, 6.2))

            surface = sample

        with tempfile.TemporaryDirectory() as tmp:
            built = structures.build_structures(
                plan.bbox, Path(tmp), structures_cfg={"tunnels": False, "railings": False},
                terrain=Bank(), dsm_sampler=lambda x, y: np.full(np.shape(np.atleast_1d(x)), 7.0),
                water=water, bgt=plan,
            )
        self.assertEqual(built.counts["bridge_bodies"], 1)
        middle = built.tris.mean(axis=1)
        checked = 0
        for part in plan.role("underpass"):
            inside = shapely.contains_xy(part.shape.buffer(-0.3), middle[:, 0], middle[:, 1])
            if not inside.any():
                continue
            # Nothing over the path goes down into it...
            self.assertGreaterEqual(float(built.tris[inside][..., 2].min()), MIN_CLEARANCE_M, part.kind)
            # ...and the ceiling is the room a path needs, where one of its
            # triangles has its middle over this part.
            ceiling = built.tris[inside & (built.tri_kind == structures.KIND_ARCH)][..., 2]
            if not len(ceiling):
                continue
            checked += 1
            self.assertAlmostEqual(float(np.median(ceiling)), CLEARANCE_M["path"], places=2)
        self.assertGreaterEqual(checked, 5)
        self.assertTrue((built.tri_kind == structures.KIND_BRIDGE_SIDE).any())


if __name__ == "__main__":
    unittest.main()
