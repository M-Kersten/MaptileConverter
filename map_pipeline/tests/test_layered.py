"""Tests for src/layered.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import _layered_fixture, _rect_ring, types_namespace


class TestLayeredGround(unittest.TestCase):
    """The modellers' ground: a coarse terrain and the layers lying on it.

    What the person opening the model gets: a terrain no further from the
    survey than asked, every road, walkway and lawn an object of its own
    whose outline is an edge of that terrain, named the way the hand-made
    file names them, and every placed thing standing on the layer under it.
    """

    TOLERANCE = 0.3

    @classmethod
    def setUpClass(cls):
        from src.layered import build_layered_ground

        cls.terrain, cls.areas = _layered_fixture()
        cls.ground = build_layered_ground(
            cls.terrain, cls.areas, prefix="T", tolerance_m=cls.TOLERANCE,
        )
        cls.mesh = cls.ground.mesh

    def _at(self, x, y):
        """The face under RD point (x, y): its layer and material name."""
        from src.layered import MATERIAL_NAMES

        tri, _ = self.mesh.locator().locate(np.array([x]), np.array([y]))
        _, owner = self.mesh.triangles()
        face = int(owner[tri[0]])
        material = int(self.ground.face_material[face])
        return int(self.mesh.face_kind[face]), (MATERIAL_NAMES[material] if material >= 0 else None)

    def test_a_walkway_level_with_its_road_loses_its_kerb(self):
        """Ganzenmarkt: brick from wall to wall, the footpath level with the
        carriageway. The survey says which footpaths are kerbed."""
        from src.layered import GroundArea, ROAD, WALKWAY, flush_walkways

        road = GroundArea([_rect_ring(0.0, 0.0, 40.0, 6.0)], ROAD, "Bakstenen")
        kerbed = GroundArea([_rect_ring(0.0, 6.0, 40.0, 9.0)], WALKWAY, "Bakstenen")
        level = GroundArea([_rect_ring(0.0, -3.0, 40.0, 0.0)], WALKWAY, "Tegels")
        lonely = GroundArea([_rect_ring(100.0, 100.0, 110.0, 110.0)], WALKWAY, "Tegels")
        areas = [road, kerbed, level, lonely]

        def ground_at(x, y):
            y = np.asarray(y, dtype=float)
            # A 12 cm kerb on the north side, none on the south, a 2% camber.
            return 1.0 + 0.02 * np.abs(y - 3.0) + np.where(y > 6.0, 0.12, 0.0)

        stats = flush_walkways(areas, ground_at)
        self.assertEqual(kerbed.layer, WALKWAY)
        self.assertEqual(level.layer, ROAD)
        self.assertEqual(level.material, "Tegels")  # its own paving, kept
        self.assertEqual(lonely.layer, WALKWAY)  # nothing to measure against
        self.assertEqual((stats["measured"], stats["flush"]), (2, 1))

    def test_the_bgt_is_read_the_way_the_modellers_draw_it(self):
        from src.ground_words import classify
        from src.layered import GRASS, MOTORWAY, ROAD, TERRAIN, WALKWAY

        cases = [
            ("wegdeel", {"functie": "rijbaan autosnelweg", "fysiek_voorkomen": "gesloten verharding"},
             (MOTORWAY, "Asfalt")),
            ("wegdeel", {"functie": "rijbaan autoweg"}, (MOTORWAY, "Asfalt")),
            ("wegdeel", {"functie": "rijbaan lokale weg", "fysiek_voorkomen": "gesloten verharding"},
             (ROAD, "Asfalt")),
            ("wegdeel", {"functie": "rijbaan lokale weg", "plus_fysiek_voorkomen": "klinkers"},
             (ROAD, "Bakstenen")),
            ("wegdeel", {"functie": "fietspad"}, (ROAD, "Fietspad")),
            ("wegdeel", {"functie": "voetpad"}, (WALKWAY, "Beton_Geel")),
            ("wegdeel", {"functie": "voetgangersgebied"}, (WALKWAY, "Beton_Geel")),
            ("wegdeel", {"functie": "ruiterpad", "fysiek_voorkomen": "onverhard"}, (TERRAIN, "Aarde")),
            # An unpaved footpath is no kerbed walkway: the sand it is.
            ("wegdeel", {"functie": "voetpad", "fysiek_voorkomen": "onverhard", "plus_fysiek_voorkomen": "zand"},
             (TERRAIN, "Zand")),
            ("ondersteunendwegdeel", {"functie": "verkeerseiland", "fysiek_voorkomen": "open verharding"},
             (WALKWAY, "Beton_Geel")),
            ("ondersteunendwegdeel", {"functie": "verkeerseiland", "fysiek_voorkomen": "groenvoorziening"},
             (GRASS, "Gras")),
            ("ondersteunendwegdeel", {"functie": "berm", "fysiek_voorkomen": "groenvoorziening"},
             (GRASS, "Gras")),
            ("ondersteunendwegdeel", {"functie": "berm", "fysiek_voorkomen": "half verhard"},
             (ROAD, "Grind")),
            # What the BGT says a street is paved with is what it is drawn in.
            ("wegdeel", {"functie": "voetpad", "fysiek_voorkomen": "open verharding",
                         "plus_fysiek_voorkomen": "gebakken klinkers"}, (WALKWAY, "Bakstenen")),
            ("wegdeel", {"functie": "rijbaan lokale weg", "fysiek_voorkomen": "open verharding",
                         "plus_fysiek_voorkomen": "sierbestrating"}, (ROAD, "Sierbestrating")),
            ("wegdeel", {"functie": "voetpad", "plus_fysiek_voorkomen": "tegels"},
             (WALKWAY, "Tegels")),
            ("wegdeel", {"functie": "voetpad", "plus_fysiek_voorkomen": "betonstraatstenen"},
             (WALKWAY, "Betonstenen")),
            ("wegdeel", {"functie": "voetpad", "fysiek_voorkomen": "gesloten verharding"},
             (WALKWAY, "Verharding")),
            ("wegdeel", {"functie": "voetpad", "fysiek_voorkomen": "half verhard",
                         "plus_fysiek_voorkomen": "grind"}, (WALKWAY, "Grind")),
            # Hindeloopen's cycle path is brick, not red asphalt.
            ("wegdeel", {"functie": "fietspad", "plus_fysiek_voorkomen": "gebakken klinkers"},
             (ROAD, "Bakstenen")),
            ("wegdeel", {"functie": "fietspad", "plus_fysiek_voorkomen": "asfalt"},
             (ROAD, "Fietspad")),
            # A flight of steps is laid flat, without a kerb, under its steps.
            ("wegdeel", {"functie": "voetpad op trap", "fysiek_voorkomen": "gesloten verharding"},
             (ROAD, "Verharding")),
            ("wegdeel", {"functie": "voetpad op trap", "plus_fysiek_voorkomen": "gebakken klinkers"},
             (ROAD, "Bakstenen")),
            ("ondersteunendwegdeel", {"functie": "berm", "fysiek_voorkomen": "onverhard"},
             (TERRAIN, "Aarde")),
            ("begroeidterreindeel", {"fysiek_voorkomen": "grasland overig"}, (GRASS, "Gras")),
            ("onbegroeidterreindeel", {"fysiek_voorkomen": "gesloten verharding"},
             (ROAD, "Verharding")),
            # The ground the BGT names and does not pave, as the golden areas
            # have it: yards, bare and construction ground, sand, bark.
            ("onbegroeidterreindeel", {"fysiek_voorkomen": "erf"}, (TERRAIN, "Erf")),
            ("onbegroeidterreindeel", {"fysiek_voorkomen": "onverhard"}, (TERRAIN, "Aarde")),
            ("onbegroeidterreindeel", {"fysiek_voorkomen": "onverhard", "plus_fysiek_voorkomen": "zand"},
             (TERRAIN, "Zand")),
            ("onbegroeidterreindeel", {"fysiek_voorkomen": "onverhard",
                                       "plus_fysiek_voorkomen": "boomschors"}, (TERRAIN, "Beplanting")),
            ("onbegroeidterreindeel", {"fysiek_voorkomen": "zand"}, (TERRAIN, "Zand")),
            # And the green ground in what grows there.
            ("begroeidterreindeel", {"fysiek_voorkomen": "loofbos"}, (GRASS, "Bosgrond")),
            ("begroeidterreindeel", {"fysiek_voorkomen": "groenvoorziening",
                                     "plus_fysiek_voorkomen": "heesters"}, (GRASS, "Beplanting")),
            ("begroeidterreindeel", {"fysiek_voorkomen": "groenvoorziening",
                                     "plus_fysiek_voorkomen": "planten"}, (GRASS, "Beplanting")),
            ("begroeidterreindeel", {"fysiek_voorkomen": "groenvoorziening",
                                     "plus_fysiek_voorkomen": "gras- en kruidachtigen"}, (GRASS, "Gras")),
            ("begroeidterreindeel", {"fysiek_voorkomen": "bouwland"}, (GRASS, "Aarde")),
            ("ondersteunendwegdeel", {"functie": "berm", "fysiek_voorkomen": "groenvoorziening",
                                      "plus_fysiek_voorkomen": "planten"}, (GRASS, "Beplanting")),
            ("waterdeel", {"type": "watergang"}, None),
            ("ondersteunendwaterdeel", {"type": "oever, slootkant"}, (GRASS, "Gras")),
            ("ondersteunendwaterdeel", {"type": "slik"}, (TERRAIN, "Aarde")),
        ]
        for collection, properties, want in cases:
            with self.subTest(collection=collection, properties=properties):
                self.assertEqual(classify(collection, properties), want)

    def test_every_word_for_the_ground_names_a_photographed_material(self):
        """What the BGT names is drawn at eye level in a photograph at its
        size, not the aerial and not a flat colour."""
        from src.ground_words import GREEN_WORDS, PAVING_WORDS, UNPAVED_WORDS
        from src.layered import MATERIAL_NAMES
        from src.paving import paving_row

        for _, name in GREEN_WORDS + UNPAVED_WORDS + PAVING_WORDS + (("", "Aarde"), ("", "Gras")):
            with self.subTest(material=name):
                self.assertIn(name, MATERIAL_NAMES)
                self.assertIsNotNone(paving_row(name))

    def test_the_terrain_is_one_closed_sheet(self):
        from src.checks import CheckReport, check_terrain_mesh

        report = CheckReport()
        check_terrain_mesh(report, types_namespace(mesh=self.mesh))
        failed = [str(c) for c in report.checks if not c.passed]
        self.assertEqual(failed, [])
        self.assertIn("terrain_is_one_closed_sheet", {c.name for c in report.checks})

    def test_no_face_is_flat(self):
        """A zero-area triangle dropped from the triangulation leaves its
        neighbours a T-junction apart: Hazeldonk had three such cracks."""
        xy = self.mesh.vertices[:, :2] - self.mesh.vertices[:, :2].min(axis=0)
        loops = self.mesh.face_loops
        following = np.arange(len(loops)) + 1
        starts = self.mesh.loop_starts
        following[starts + self.mesh.face_sizes - 1] = starts
        twice = np.add.reduceat(
            xy[loops, 0] * xy[loops[following], 1] - xy[loops[following], 0] * xy[loops, 1], starts
        )
        self.assertGreater(float(twice.min()), 1e-6)

    def test_every_surveyed_node_is_within_the_tolerance(self):
        """Measured on the faces as drawn, each quad split first corner to
        third as Blender draws it and the export cuts it."""
        stats = self.ground.stats
        self.assertLessEqual(stats["grid_error_max_m"], self.TOLERANCE + 1e-9)
        gx, gy = np.meshgrid(self.terrain.xs, self.terrain.ys)
        drawn = self.mesh.locator().interpolate(
            self.mesh.vertices[:, 2], gx.ravel(), gy.ravel()
        )
        error = np.abs(drawn - self.terrain.measured.ravel())
        self.assertLessEqual(float(np.nanmax(error)), self.TOLERANCE + 1e-6)
        # Coarse: far fewer vertices than the grid it was fitted to.
        self.assertLess(len(self.mesh.vertices), 0.5 * gx.size)
        self.assertGreater(stats["quad_share"], 0.2)
    @staticmethod
    def _coverage(walkway):
        """A 20 m square: one walkway, road everywhere else."""
        import shapely

        from src.layered import ROAD, WALKWAY, _code

        frame = shapely.box(0.0, 0.0, 20.0, 20.0)
        road = shapely.set_precision(frame.difference(walkway), 0.01)
        return [(walkway, _code(WALKWAY, "Beton_Geel")), (road, _code(ROAD, "Asfalt"))]

    def test_a_needle_on_a_walkway_is_trimmed_off(self):
        """A 1.4 degree needle tip: measured on the curb generator, a tip that
        sharp throws its kerb tens of metres (825 m at Hazeldonk). The tip
        goes to the road beside it; nothing else moves."""
        import shapely

        from src.layered import STRIDE, WALKWAY, _hairpins, _without_hairpins

        walkway = shapely.Polygon([(0, 0), (10, 0), (10, 1.9), (18, 2.0), (10, 2.1),
                                   (10, 4), (0, 4)])
        pieces, removed = _without_hairpins(self._coverage(walkway))
        self.assertGreaterEqual(removed, 1)
        trimmed = next(p for p, k in pieces if k // STRIDE == WALKWAY)
        self.assertEqual(_hairpins(trimmed), set())
        self.assertAlmostEqual(trimmed.area, 40.0, places=6)
        self.assertAlmostEqual(sum(p.area for p, _ in pieces), 400.0, places=6)
        self.assertTrue(shapely.union_all([p for p, _ in pieces]).equals(
            shapely.box(0.0, 0.0, 20.0, 20.0)))

    def test_a_tapering_path_keeps_its_taper(self):
        """A path narrowing to a point over 15 m is a path: trimming it corner
        by corner once ate 900 m2 of Hazeldonk's footpaths."""
        import shapely

        from src.layered import STRIDE, WALKWAY, _without_hairpins

        walkway = shapely.Polygon([(0, 0), (4, 0), (19, 1.5), (4, 3), (0, 3)])
        pieces, _ = _without_hairpins(self._coverage(walkway))
        kept = next(p for p, k in pieces if k // STRIDE == WALKWAY)
        self.assertAlmostEqual(kept.area, walkway.area, places=6)

    def test_a_walkway_too_thin_for_kerbs_joins_its_neighbour(self):
        import shapely

        from src.layered import ROAD, STRIDE, _without_hairpins

        walkway = shapely.Polygon([(2, 5), (12, 5.2), (2, 5.4)])
        pieces, removed = _without_hairpins(self._coverage(walkway))
        self.assertEqual([k // STRIDE for _, k in pieces], [ROAD, ROAD])
        self.assertAlmostEqual(sum(p.area for p, _ in pieces), 400.0, places=6)
    def test_each_area_is_its_layer(self):
        from src.layered import GRASS, MOTORWAY, ROAD, TERRAIN, WALKWAY

        probes = {
            (1080.0, 2020.0): (MOTORWAY, "Asfalt"),
            (1050.0, 2080.0): (ROAD, "Asfalt"),
            (1080.0, 2120.0): (ROAD, "Bakstenen"),
            (1050.0, 2073.5): (WALKWAY, "Beton_Geel"),
            (1125.0, 2125.0): (GRASS, "Gras"),
            (1010.0, 2150.0): (TERRAIN, None),
        }
        for (x, y), want in probes.items():
            with self.subTest(x=x, y=y):
                self.assertEqual(self._at(x, y), want)

    def test_a_green_island_in_the_street_is_raised_and_kerbed(self):
        """Paving all round, small: a walkway, so the curb generator kerbs it,
        still green on top. The lawn beside the side street stays grass."""
        from src.layered import GRASS, WALKWAY

        self.assertEqual(self._at(1125.0, 2080.0), (WALKWAY, "Gras"))
        self.assertEqual(self._at(1110.0, 2110.0), (GRASS, "Gras"))

    def test_a_bridge_deck_is_left_to_the_structures(self):
        from src.layered import TERRAIN

        self.assertEqual(self.ground.stats["parts_on_bridges_or_tunnels"], 1)
        self.assertEqual(self._at(1035.0, 2040.0), (TERRAIN, None))

    def test_the_objects_are_named_as_the_modellers_do(self):
        from src.layered import TERRAIN

        # One object per layer: the modellers divide the model themselves.
        names = self.ground.object_names
        self.assertEqual(sorted(names), ["T_Gras", "T_Snelweg", "T_Voetpaden", "T_Wegen"])
        self.assertEqual(self.ground.terrain_name, "T_Terrein")
        layer = np.asarray(self.mesh.face_kind)
        owner = self.ground.face_object
        np.testing.assert_array_equal(owner < 0, layer == TERRAIN)
        for index, object_layer in enumerate(self.ground.object_layer):
            np.testing.assert_array_equal(layer[owner == index], object_layer)

    def test_no_walkway_is_split_between_two_objects(self):
        """The curb generator kerbs every edge where an object ends, so a
        footpath cut in two would get a kerb across it."""
        from src.layered import WALKWAY

        mesh = self.mesh
        sizes = mesh.face_sizes.astype(np.int64)
        face_of = np.repeat(np.arange(len(sizes)), sizes)
        following = np.arange(len(mesh.face_loops)) + 1
        following[mesh.loop_starts + sizes - 1] = mesh.loop_starts
        edges = np.sort(np.column_stack([mesh.face_loops, mesh.face_loops[following]]), axis=1)
        walk = mesh.face_kind[face_of] == WALKWAY
        seen: dict = {}
        shared = 0
        for edge, face in zip(map(tuple, edges[walk]), face_of[walk]):
            if edge in seen:
                shared += 1
                self.assertEqual(self.ground.face_object[seen[edge]],
                                 self.ground.face_object[face])
            seen[edge] = face
        self.assertGreater(shared, 0)

    def test_things_stand_on_the_layer_under_them(self):
        from src.layered import GRASS, ROAD, TERRAIN, WALKWAY

        # The layers are the ground; only a walkway is raised, by its kerb.
        top = self.ground.top
        self.assertEqual(top[ROAD], 0.0)
        self.assertEqual(top[GRASS], 0.0)
        self.assertAlmostEqual(top[WALKWAY], 0.13)
        for (x, y), layer in {
            (1050.0, 2080.0): ROAD, (1050.0, 2073.5): WALKWAY,
            (1125.0, 2125.0): GRASS, (1010.0, 2150.0): TERRAIN,
        }.items():
            with self.subTest(layer=layer):
                ground = self.mesh.locator().interpolate(
                    self.mesh.vertices[:, 2], np.array([x]), np.array([y])
                )[0]
                self.assertAlmostEqual(
                    float(self.ground.surface_at(x, y)), ground + top.get(layer, 0.0), places=6
                )

    def test_the_file_for_blender_needs_no_pickle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.ground.save(Path(tmp))
            with np.load(path) as data:  # allow_pickle defaults to False
                for key in data.files:
                    self.assertNotEqual(data[key].dtype, object, key)
                self.assertEqual([str(n) for n in data["object_names"]], self.ground.object_names)
                self.assertEqual(str(data["terrain_name"]), "T_Terrein")
                self.assertEqual(len(data["face_object"]), len(self.mesh))

    def test_names(self):
        from src.layered import GRASS, MOTORWAY, ROAD, WALKWAY, object_name

        self.assertEqual(object_name("P", ROAD), "P_Wegen")
        self.assertEqual(object_name("P", GRASS), "P_Gras")
        self.assertEqual(object_name("P", WALKWAY), "P_Voetpaden")
        self.assertEqual(object_name("P", MOTORWAY), "P_Snelweg")
