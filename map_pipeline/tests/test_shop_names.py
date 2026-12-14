"""Tests for src/shop_names.py: the shops' names on their sign boards and signs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tests.helpers import _building, _stubbed_process


def _node(name, x, y, **tags):
    from src.osm_ways import OsmNode

    return OsmNode(0, (x, y), {"name": name, **tags} if name else dict(tags))


def _fascia(building, x0, x1, z0=3.0, height=0.6):
    """A sign board's opening on a south wall (y = 0), seen from the south."""
    return SimpleNamespace(kind="fascia", building=building, origin=np.array([x0, 0.0, z0]),
                           along=np.array([1.0, 0.0, 0.0]), inward=np.array([0.0, 1.0, 0.0]),
                           width=x1 - x0, height=height)


def _boards(walls, colours):
    """The parts a board's opening has: its board in the shop's colour, and a
    cornice in the frame's, which is no board."""
    from src.facades.materials import FASCIA_MATERIAL, WallMaterial
    from src.facades.parts import PART_KINDS, PartMesh

    walls.materials.append(WallMaterial("Kozijn", None))
    rows = []
    for i, rgb in enumerate(colours):
        walls.materials.append(WallMaterial(FASCIA_MATERIAL, rgb))
        rows += [(i, len(walls.materials) - 1), (i, 0)]
    k = len(rows)
    return PartMesh(np.zeros((k, 3, 3)), np.zeros(k, np.int32),
                    np.array([slot for _, slot in rows], np.int16), np.zeros((k, 3, 2), np.float32),
                    np.full(k, PART_KINDS.index("fascia"), np.int8),
                    np.array([i for i, _ in rows], np.int32))


class TestPlaces(unittest.TestCase):
    """Which named points count, and the building and floor each is on."""

    def test_named_places_join_their_building_and_skip_what_has_no_sign(self):
        from src.buildings import BuildingSet
        from src.landmarks import BuildingIndex, level_of, named_places
        from src.shop_names import NOT_SIGNED, PLACE_KEYS

        index = BuildingIndex(BuildingSet(buildings=[_building("a", 0, 0, 20, 10),
                                                     _building("b", 30, 0, 40, 10)]).buildings)
        osm = SimpleNamespace(nodes=[
            _node("Bakker", 4, 1, shop="bakery"),
            _node("Bloemist", 18, -0.5, shop="florist"),  # on the front wall's line
            _node("Ver weg", 25, -3, shop="kiosk"),  # in the street
            _node("Geldautomaat", 10, 1, amenity="atm"),
            _node("Hotel", 35, 5, tourism="hotel", level="0;1"),
            _node("", 5, 5, shop="bakery"),  # no name
            _node("Kunst", 6, 5, tourism="artwork"),
            _node("Smid", 7, 5, craft="blacksmith"),  # not one of the keys
        ])
        places = named_places(osm, index, PLACE_KEYS, 1.0, NOT_SIGNED)
        self.assertEqual([(p.name, p.building) for p in places],
                         [("Bakker", 0), ("Bloemist", 0), ("Hotel", 1)])
        self.assertEqual(places[2].level, 0.0)
        self.assertEqual([level_of({"level": v}) for v in ("1", "-1;0", "x", "")], [1.0, -1.0, None, None])
        self.assertEqual(index.nearest((50, 50), 1.0), -1)

    def test_the_street_floor_comes_first_and_upstairs_never(self):
        from src.landmarks import Place
        from src.shop_names import choose

        upstairs = Place("Kantoor", (1.0, 0.0), 1.0, 0)
        cellar = Place("Kelder", (2.0, 0.0), -1.0, 0)
        street = Place("Winkel", (6.0, 0.0), None, 0)
        far = lambda xy: abs(xy[0])  # noqa: E731
        self.assertEqual(choose([upstairs, cellar, street], far).name, "Winkel")
        self.assertEqual(choose([upstairs, cellar], far).name, "Kelder")
        self.assertIsNone(choose([upstairs], far))
        self.assertEqual(choose([cellar, street], far, reach=4.0).name, "Kelder")
        self.assertIsNone(choose([street], far, reach=4.0))


class TestNamingShops(unittest.TestCase):
    """Three buildings, four boards, five signs, on made-up geometry."""

    def setUp(self):
        from src.buildings import BuildingSet
        from src.furniture import FurnitureSet
        from src.shop_names import name_shops

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        buildings = BuildingSet(buildings=[_building("a", 0, 0, 20, 10), _building("b", 30, 0, 40, 10),
                                           _building("c", 50, 0, 80, 10)])
        osm = SimpleNamespace(nodes=[
            _node("Bakker Bart", 4, 1, shop="bakery"),
            _node("Bloemist", 18, -0.5, shop="florist"),
            _node("Kantoor Boven", 14, 1, office="company", level="1"),
            _node("Kelder Cafe", 14, 2, amenity="cafe", level="-1"),
            _node("Hotel", 54, 1, tourism="hotel"),  # 16 m from c's only board
        ])
        self.pale, self.dark = (196, 190, 176), (38, 40, 44)
        self.walls = SimpleNamespace(openings=[_fascia(0, 2, 6), _fascia(0, 12, 16), _fascia(1, 32, 38),
                                               _fascia(2, 70, 74)], materials=[])
        parts = _boards(self.walls, [self.pale, self.dark, self.dark, self.pale])
        self.before = len(parts.tris)
        furniture = FurnitureSet(
            xy=np.array([[5.0, -0.06], [14.0, -0.7], [35.0, -0.06], [5.0, 30.0], [6.0, -0.5]]),
            ground_z_nap=np.zeros(5), kind=np.array([16, 17, 16, 16, 3]))
        self.names = name_shops(osm, buildings, self.walls, parts, furniture, Path(self.tmp.name))

    def test_each_board_and_sign_takes_the_nearest_name_in_its_building(self):
        from src.shop_names import NAME_MATERIAL

        stats = self.names.stats
        # b has no place, and c's is too far from its board.
        self.assertEqual((stats["fascias"], stats["fascias_named"]), (4, 2))
        self.assertEqual((stats["signs"], stats["signs_named"]), (4, 2))
        self.assertEqual((stats["names"], stats["cells"]), (2, 3))
        named = np.isfinite(self.names.sign_uv).all(axis=1)
        self.assertEqual(named.tolist(), [True, True, False, False, False])
        self.assertEqual(self.names.material.name, NAME_MATERIAL)
        self.assertIn(self.names.material, self.walls.materials)

    def test_the_sheet_draws_each_name_once_per_cell_on_its_board(self):
        from PIL import Image

        from src.shop_names import NAMES_FILE

        with Image.open(Path(self.tmp.name) / NAMES_FILE) as image:
            sheet = np.asarray(image.convert("RGB"), dtype=np.float64)
        h, w = sheet.shape[:2]
        self.assertLessEqual(max(w, h), 4096)
        cells = []
        for uv in self.names.sign_uv[:2]:
            u0, v0, u1, v1 = uv
            self.assertTrue(0.0 <= u0 < u1 <= 1.0 and 0.0 <= v0 < v1 <= 1.0)
            cells.append(sheet[int(round((1 - v1) * h)):int(round((1 - v0) * h)),
                               int(round(u0 * w)):int(round(u1 * w))])
        bart, panel = cells
        # The flat sign's name is the pale board's: its colour round the
        # edge, near-black letters; the hanging sign's on white.
        np.testing.assert_allclose(bart[2, 2], self.pale, atol=2)
        self.assertLess(bart.sum(axis=2).min(), 200)
        np.testing.assert_allclose(panel[2, 2], (250, 250, 248), atol=2)
        self.assertGreater(panel.shape[0], panel.shape[1])

    def test_a_board_wears_its_name_in_front_facing_the_street(self):
        from src.facades.parts import PART_KINDS

        parts = self.names.parts
        decal = parts.kind == PART_KINDS.index("name")
        self.assertEqual(int(decal.sum()), 4)  # two boards named, two triangles each
        self.assertEqual(len(parts.tris), self.before + 4)
        self.assertTrue((parts.material[decal] == self.walls.materials.index(self.names.material)).all())
        tris, uv = parts.tris[decal], parts.uv[decal]
        normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        self.assertTrue((normal[:, 1] < 0).all())  # out of the south wall
        np.testing.assert_allclose(tris[:, :, 1], -0.095, atol=1e-9)  # 5 mm in front of the board
        first = tris[parts.opening[decal] == 0]
        # Centred on the board, as wide as its cell (4 to 1) within 5 cm.
        np.testing.assert_allclose([first[:, :, 0].min(), first[:, :, 0].max()], [3.0, 5.0], atol=1e-9)
        np.testing.assert_allclose([first[:, :, 2].min(), first[:, :, 2].max()], [3.05, 3.55], atol=1e-9)

    def test_a_boards_name_is_upright_and_reads_left_to_right(self):
        from src.facades.parts import PART_KINDS

        parts = self.names.parts
        decal = parts.kind == PART_KINDS.index("name")
        sign_cell = self.names.sign_uv[0]  # the flat sign's cell is the first board's
        for tri, uv, opening in zip(parts.tris[decal], parts.uv[decal], parts.opening[decal]):
            if opening == 0:
                # Inside the cell, as float32 holds it.
                np.testing.assert_allclose(sorted(set(uv[:, 0])) + sorted(set(uv[:, 1])),
                                           np.asarray(sign_cell)[[0, 2, 1, 3]], atol=1e-6)
            # Seen from the south, east is to the right: U grows with x, V with z.
            for a in range(3):
                for b in range(3):
                    self.assertGreaterEqual((uv[a, 0] - uv[b, 0]) * (tri[a, 0] - tri[b, 0]), 0.0)
                    self.assertGreaterEqual((uv[a, 1] - uv[b, 1]) * (tri[a, 2] - tri[b, 2]), 0.0)


class TestSignFaces(unittest.TestCase):
    """blender/scene/furniture.py: a named sign wears its cell on its board's street faces."""

    def test_a_named_sign_wears_its_cell_on_the_street_face(self):
        calls = []
        namespace = _stubbed_process(lambda name, *args, **kw: calls.append((name, args)))
        namespace["bpy"] = SimpleNamespace(data=SimpleNamespace(materials={"M_shop_names": "N"}))
        flat, hanging = (0.1, 0.2, 0.3, 0.25), (0.5, 0.5, 0.6, 0.62)
        # Both on a south wall: the flat sign's local Y out to the south, the
        # hanging sign's local X.
        spins = [np.arctan2(0.0, -1.0), np.arctan2(-1.0, 0.0), 0.0]
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(Path(tmp) / "furniture.npz", xy=np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]),
                     ground_z_nap=np.zeros(3), kind=np.array([16, 17, 16]), spin=np.array(spins),
                     name_uv=np.array([flat, hanging, (np.nan,) * 4]))
            scene = {"origin_rd": [0.0, 0.0], "ground_z_offset_nap": 0.0,
                     "furniture": {"file": "furniture.npz", "atlas_uv": {}},
                     "shop_names": {"material": "M_shop_names"}}
            namespace["build_furniture"](scene, Path(tmp), "M")
        (name, (vertices, loops, _, _, uvs, slots, materials)), = calls
        self.assertEqual((name, materials), ("FacadeDetail", ["M", "N"]))
        tris = np.asarray(vertices)[np.asarray(loops).reshape(-1, 3)]
        uvs = np.asarray(uvs).reshape(-1, 3, 2)
        on = np.asarray(slots) == 1
        self.assertEqual(int(on.sum()), 2 + 4)  # a flat sign's street face, a panel's two
        normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        for tri, uv, n in zip(tris[on], uvs[on], normal[on]):
            cell = flat if tri[:, 0].mean() < 5 else hanging
            if cell is flat:
                np.testing.assert_allclose(n, (0.0, -1.0, 0.0), atol=1e-9)  # to the street
            self.assertTrue(((uv >= np.array(cell[:2]) - 1e-9) & (uv <= np.array(cell[2:]) + 1e-9)).all())
            right = np.cross(-n, (0.0, 0.0, 1.0))  # a reader's right, facing it
            for a in range(3):
                for b in range(3):
                    self.assertGreaterEqual((uv[a, 0] - uv[b, 0]) * ((tri[a] - tri[b]) @ right), -1e-12)
                    self.assertGreaterEqual((uv[a, 1] - uv[b, 1]) * (tri[a, 2] - tri[b, 2]), -1e-12)
        # The rest keeps its patch of the furniture atlas, one UV a triangle.
        self.assertEqual(float(np.ptp(uvs[~on], axis=1).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
