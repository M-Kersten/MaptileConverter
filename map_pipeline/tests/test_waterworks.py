"""Tests for src/waterworks.py."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.geo import BBox, GeoContext


class TestWaterBridges(unittest.TestCase):
    """Bridge bodies, arches and the water boards' register, from fixtures."""

    class _Terrain:
        def __init__(self, z=2.0):
            self.z = z

        def sample(self, x, y):
            return np.full(np.broadcast(np.asarray(x), np.asarray(y)).shape, self.z)

    @staticmethod
    def _canal(width=10.0, level=0.6):
        """A canal running north-south, `width` wide, centred on x = 0."""
        from src.surfaces import WaterBody

        h = width / 2.0
        ring = np.array([[-h, -100.0], [h, -100.0], [h, 100.0], [-h, 100.0], [-h, -100.0]])
        return [WaterBody(rings=[ring], level_nap=level, area_m2=width * 200.0, measured=True)]

    def test_the_shortest_line_across_a_canal_is_square_to_it(self):
        from src.waterworks import narrowest_crossing, water_geometry

        wet = water_geometry(self._canal(10.0))
        width, axis, middle = narrowest_crossing(wet, (2.0, 30.0))
        self.assertAlmostEqual(width, 10.0, delta=0.05)
        self.assertAlmostEqual(abs(float(axis[0])), 1.0, places=3)
        np.testing.assert_allclose(middle, [0.0, 30.0], atol=0.05)
        self.assertIsNone(narrowest_crossing(wet, (40.0, 30.0)), "on land")

    def test_the_register_sets_the_arch_and_its_clearance(self):
        """The water board's soffit is the crown of the arch `bridge_body`
        draws; a bridge it says is not masonry, or one that opens, is a beam
        at that height."""
        import shapely

        from src.structures import KIND_ARCH, _bridge_record, _wet, bridge_body
        from src.waterworks import WaterBridge

        water = self._canal(10.0, level=0.6)
        wet, _ = _wet(water)
        ground = self._Terrain(2.0).sample
        # A street 8 m wide crossing the canal east-west, on a deck from
        # x = -9 to 9.
        ring = np.array([[-9.0, -4.0], [9.0, -4.0], [9.0, 4.0], [-9.0, 4.0], [-9.0, -4.0]])

        def under(made):
            arch = [t for t, kind in made if kind == KIND_ARCH]
            return np.concatenate(arch).reshape(-1, 3) if arch else np.zeros((0, 3))

        guessed = bridge_body([ring], 5.3, ground_at=ground, wet=wet, water_level=0.6)
        registered = bridge_body([ring], 5.3, ground_at=ground, wet=wet, water_level=0.6,
                                 crown_nap=4.2)
        # Unregistered: the crown a deck's thickness under the deck.
        self.assertAlmostEqual(float(under(guessed)[:, 2].max()), 5.3 - 0.9, delta=0.02)
        # Registered: the crown at the soffit over the middle of the canal,
        # and lower towards the banks.
        points = under(registered)
        self.assertAlmostEqual(float(points[np.abs(points[:, 0]) < 0.5, 2].max()), 4.2, delta=0.02)
        self.assertLess(float(points[np.abs(points[:, 0]) > 4.5, 2].max()), 3.0)

        board = WaterBridge((0.5, 0.0), "B1", soffit_nap=4.2, span_m=12.0, length_m=8.0,
                            material="metselwerk", kind="", manager="HDSR")
        self.assertTrue(board.masonry)
        record = _bridge_record(shapely.Polygon(ring), 5.3, 0.6, board, registered, False)
        self.assertTrue(record["arched"])
        self.assertEqual(record["source"], "water board")
        self.assertAlmostEqual(record["clearance_m"], 4.2 - 0.6, delta=0.02)
        self.assertEqual(record["code"], "B1")

        # Not masonry, or movable: a beam whose underside is the soffit.
        beam = bridge_body([ring], 5.3, ground_at=ground, wet=wet, water_level=0.6,
                           crown_nap=4.2, arch=False)
        self.assertFalse(under(beam).size)
        corners = np.concatenate([t for t, _ in beam]).reshape(-1, 3)
        over_water = corners[np.abs(corners[:, 0]) < 4.5]
        self.assertAlmostEqual(float(over_water[:, 2].min()), 4.2, delta=0.02)

    def test_a_lock_gets_gates_at_its_heads(self):
        import shapely

        from src.surfaces import WaterBody
        from src.waterworks import Lock, lock_geometry, water_geometry

        # A 30 m canal either side of a lock chamber 8 m wide and 40 m long.
        canal = shapely.union_all([
            shapely.box(-15.0, -120.0, 15.0, -20.0),
            shapely.box(-4.0, -20.5, 4.0, 20.5),
            shapely.box(-15.0, 20.0, 15.0, 120.0),
        ])
        rings = [np.asarray(canal.exterior.coords)]
        water = [WaterBody(rings=rings, level_nap=0.5, area_m2=canal.area, measured=True)]
        wet = water_geometry(water)
        levels = {"north": 1.2, "south": 0.5}

        def level_at(xy):
            return levels["north"] if xy[1] > 0 else levels["south"]

        def ground(x, y):
            return np.full(np.shape(x), 2.0)

        lock = Lock((0.0, 0.0), "Test", "schutsluis naar een zijde", 8.0, None)
        pieces, record = lock_geometry(lock, wet, level_at, ground)
        self.assertEqual(record["gates"], 2)
        self.assertAlmostEqual(record["width_m"], 8.0, delta=0.1)
        self.assertGreater(record["chamber_m"], 30.0)
        gates = np.concatenate([t for t, name in pieces if name == "gate"])
        beams = np.concatenate([t for t, name in pieces if name == "beam"])
        self.assertEqual(len(gates), 4 * 12)
        self.assertEqual(len(beams), 4 * 12)
        # The leaves meet north of their heels: the higher water is north.
        for head in (gates[gates[:, :, 1].mean(axis=1) > 0], gates[gates[:, :, 1].mean(axis=1) < 0]):
            points = head.reshape(-1, 3)
            middle = points[np.abs(points[:, 0]) < 0.3]
            heels = points[np.abs(points[:, 0]) > 3.7]
            self.assertGreater(float(middle[:, 1].mean()), float(heels[:, 1].mean()))
        # The beams reach over the quay, past the walls.
        self.assertGreater(float(np.abs(beams[:, :, 0]).max()), 8.0)
        self.assertLess(float(gates[:, :, 2].max()), 2.0)

    def test_a_weir_closes_its_ditch(self):
        import shapely

        from src.surfaces import WaterBody
        from src.waterworks import Weir, water_geometry, weir_geometry

        ditch = shapely.box(-2.0, -50.0, 2.0, 50.0)
        water = [WaterBody(rings=[np.asarray(ditch.exterior.coords)], level_nap=-1.0,
                           area_m2=400.0, measured=True)]
        wet = water_geometry(water)
        weir = Weir((0.5, 10.0), "kantelstuw", 3.0, -0.6, "plaatstaal", 182.0)
        pieces, record = weir_geometry(weir, wet, lambda xy: -1.0)
        self.assertEqual(record["crest_nap"], -0.6)
        self.assertAlmostEqual(record["width_m"], 3.0)
        plate = pieces[0][0]
        self.assertAlmostEqual(float(np.ptp(plate[:, :, 0])), 3.0, delta=0.01)
        self.assertAlmostEqual(float(plate[:, :, 2].max()), -0.6)
        self.assertEqual(len(pieces), 4, "plate, two uprights, a beam")
        # A crest the register puts far above the water is not believed.
        weir.crest_nap = 9.0
        self.assertAlmostEqual(weir_geometry(weir, wet, lambda xy: -1.0)[1]["crest_nap"], -0.85)

    def test_the_water_board_register_is_read(self):
        from src.waterworks import parse_bridges, parse_locks, parse_weirs

        def point(x, y, **props):
            return {"geometry": {"type": "Point", "coordinates": [x, y, 0]},
                    "properties": {"statusobject": "gerealiseerd", **props}}

        bridges = parse_bridges([
            point(1, 2, code="B1", hoogteonderzijde=4.22, breedtedoorvaart=14.2,
                  lengte=7.1, typemateriaal="metselwerk"),
            point(3, 4, code="B2", typemateriaal="beton", statusobject="gesloopt"),
        ])
        self.assertEqual([b.code for b in bridges], ["B1"])
        self.assertTrue(bridges[0].masonry)
        self.assertEqual(bridges[0].soffit_nap, 4.22)
        locks = parse_locks([
            point(0, 0, naam="WEERDSLUIS", doorvaartbreedte=8, richting=121),
            point(1, 1, naam="Weerdsluis", richting=120.9),
        ])
        self.assertEqual(len(locks), 1, "the same lock from two registers")
        self.assertEqual(locks[0].width_m, 8.0)
        weirs = parse_weirs([point(5, 5, typestuw="kantelstuw", kruinbreedte=6.79,
                                   hoogteconstructie=1.15, typemateriaal="plaatstaal")])
        self.assertEqual(weirs[0].crest_width_m, 6.79)

    def test_bridges_json_carries_the_clearance(self):
        from src.structures import StructureSet, write_bridge_list

        structures = StructureSet(bridges=[{
            "rd": [136814.0, 455479.0], "crown_nap": 4.22, "water_nap": 0.6,
            "clearance_m": 3.62, "span_m": 14.2, "source": "water board", "arched": True,
        }])
        with tempfile.TemporaryDirectory() as tmp:
            path = write_bridge_list(
                structures, GeoContext.from_bbox(BBox(136000, 455000, 137000, 456000)), Path(tmp)
            )
            payload = json.loads(path.read_text())
        bridge = payload["bridges"][0]
        self.assertEqual(bridge["clearance_m"], 3.62)
        self.assertEqual(bridge["local"], {"x": 314.0, "z": -21.0})
