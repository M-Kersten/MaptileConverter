"""Public space: paving, kerbs, street objects, terraces, statues and steps.

What a square looks like from the middle of it, which the registers describe
in pieces: the BGT what the ground is paved with and where the steps are,
OpenStreetMap the terraces and statues, Mapillary what stands on the street.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tests.helpers import _process_namespace, _rect_ring as _ring  # noqa: E402


def _building(x0, y0, x1, y1, z=5.0):
    """A box building as `Footprints` reads it: roof triangles seen from above."""
    roof = np.array([
        [[x0, y0, z], [x1, y0, z], [x1, y1, z]],
        [[x0, y0, z], [x1, y1, z], [x0, y1, z]],
    ], dtype=float)
    return SimpleNamespace(roof_tris=roof)


class NeedleTipTests(unittest.TestCase):
    def test_a_walkway_needle_tip_goes_to_the_ground_beside_it(self):
        """The mesher's own needle: a 7 degree wedge of walkway between two
        road faces, whose kerb mitre flew 4.5 m off the Ganzenmarkt."""
        from src.layered import ROAD, WALKWAY, _blunt_walkway_tips

        points = np.array([
            [0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0],  # a walkway square
            [5.0, 10.0], [4.4, 15.0], [4.4, 10.0],  # and a needle off its top
            [0.0, 16.0], [10.0, 16.0],
        ])
        faces = [
            [0, 1, 2, 4, 6, 3],  # walkway
            [6, 4, 5],  # the needle, walkway too
            [3, 6, 5, 7],  # road west of the needle
            [4, 2, 8, 5],  # road east of it
        ]
        sizes = np.array([len(f) for f in faces])
        loops = np.concatenate(faces)
        layer = np.array([WALKWAY, WALKWAY, ROAD, ROAD])
        material = np.array([0, 0, 1, 1])
        new_layer, new_material, changed = _blunt_walkway_tips(points, loops, sizes, layer, material)
        self.assertEqual(int(new_layer[1]), ROAD)
        self.assertEqual(int(new_material[1]), 1)
        self.assertEqual(int(new_layer[0]), WALKWAY)  # the square keeps its corners
        self.assertEqual(changed, 1)


    def test_a_slit_into_the_walkway_is_filled(self):
        """The same needle the other way round: road cutting 5 m into a
        walkway at 7 degrees. The kerb's mitre runs up a slit as far."""
        from src.layered import ROAD, WALKWAY, _blunt_walkway_tips

        points = np.array([
            [0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0],
            [4.7, 0.0], [5.0, 5.0], [5.3, 0.0],  # the slit, from the south edge up
            [5.0, -3.0],
        ])
        faces = [
            [0, 4, 5, 6, 1, 2, 3],  # walkway round the slit
            [4, 6, 5],  # the slit: road
            [4, 7, 6],  # road below the walkway
            [0, 7, 4], [6, 7, 1],
        ]
        sizes = np.array([len(f) for f in faces])
        loops = np.concatenate(faces)
        layer = np.array([WALKWAY, ROAD, ROAD, ROAD, ROAD])
        material = np.array([2, 1, 1, 1, 1])
        new_layer, new_material, changed = _blunt_walkway_tips(points, loops, sizes, layer, material)
        self.assertEqual(int(new_layer[1]), WALKWAY)
        self.assertEqual(int(new_material[1]), 2)
        self.assertEqual(int(new_layer[2]), ROAD)
        self.assertEqual(changed, 1)


class ClipTests(unittest.TestCase):
    def test_a_moat_round_the_area_keeps_its_island_dry(self):
        """Bourtange: the moat is one polygon round the fortress, the fortress
        its hole, and both cross the edge of the area. Clipped ring by ring,
        the hole was lost and half the town was carved down to the moat."""
        import shapely

        from src.geo import BBox
        from src.surfaces import clip_polygon_to_bbox

        moat = [_ring(-100, -100, 100, 100), _ring(-60, -60, 60, 60)]
        area = BBox(-30, -80, 30, 0)  # half in the moat, half on the island
        pieces = clip_polygon_to_bbox(moat, area)
        cut = shapely.union_all([shapely.Polygon(p[0], p[1:]) for p in pieces])
        self.assertAlmostEqual(cut.area, 60 * 20, delta=1e-6)  # only the moat
        self.assertFalse(cut.contains(shapely.Point(0, -30)))  # the island
        self.assertTrue(cut.contains(shapely.Point(0, -70)))

    def test_a_polygon_inside_the_area_comes_back_whole(self):
        from src.geo import BBox
        from src.surfaces import clip_polygon_to_bbox

        rings = [_ring(0, 0, 10, 10), _ring(2, 2, 4, 4)]
        (piece,) = clip_polygon_to_bbox(rings, BBox(-50, -50, 50, 50))
        self.assertEqual(len(piece), 2)
        np.testing.assert_allclose(piece[1], rings[1])


class PavingTests(unittest.TestCase):
    def test_the_street_photos_give_the_hue_and_the_aerial_the_brightness(self):
        from src.paving import target_colours

        photo = {"Bakstenen": {"rgb": [130, 80, 60], "samples": 900, "photos": 12}}
        aerial = {"Bakstenen": (129, 125, 119), "Tegels": (120, 120, 118)}
        out = target_colours(["Bakstenen", "Tegels", "Gras"], photo=photo, aerial=aerial)
        brick, source = out["Bakstenen"]
        self.assertIn("street photos", source)
        # Still red: the aerial's grey only moved its brightness.
        self.assertGreater(brick[0], brick[2] + 30)
        self.assertGreater(sum(brick), 130 + 80 + 60)
        tiles, source = out["Tegels"]
        self.assertTrue(source.startswith("typical"))
        self.assertLessEqual(max(tiles), 185)

    def test_a_street_half_in_shadow_keeps_its_sunlit_colour(self):
        """The aerial is as flown: over a narrow street most of the paving can
        lie in the flight's shadow, and its median is the shadow's colour."""
        from PIL import Image

        from src.paving import aerial_colours

        sun, shade = np.array([150, 118, 100]), np.array([60, 48, 42])
        rng = np.random.default_rng(3)
        pixels = np.empty((100, 100, 3))
        pixels[:, :55] = shade  # 55% of the street in shadow
        pixels[:, 55:] = sun
        pixels += rng.uniform(-6, 6, pixels.shape)
        pixels[:, 80:83] = 245  # a white line down the sunlit side
        street = SimpleNamespace(rings=[_ring(1001, 2001, 1024, 2024)], level=0, material="Bakstenen")
        with tempfile.TemporaryDirectory() as tmp:
            aerial = Path(tmp) / "aerial.png"
            Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(aerial)
            # 25 cm a pixel, the top-left corner at (1000, 2025).
            aerial.with_suffix(".pgw").write_text("0.25\n0\n0\n-0.25\n1000\n2025\n")
            colours = aerial_colours([street], aerial, aerial.with_suffix(".pgw"))
        np.testing.assert_allclose(colours["Bakstenen"], sun, atol=6)

    def test_a_texture_is_coloured_and_sized_from_its_photograph(self):
        from PIL import Image

        import src.paving as paving

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / "brick_1k.jpg"
            Image.fromarray(np.full((32, 32, 3), 90, dtype=np.uint8)).save(source)
            with mock.patch.object(paving, "fetch_map", lambda slug, work_dir, **k: source), \
                    mock.patch.object(paving, "photograph", lambda slug, work_dir, **k: np.full((32, 32, 3), 90.0)):
                made = paving.build_paving_textures(
                    ["Bakstenen", "Nothing"], tmp, targets={"Bakstenen": ((150, 90, 70), "street photos")},
                )
            self.assertEqual(set(made), {"Bakstenen"})
            texture = made["Bakstenen"]
            # The real size of the herringbone photograph, from the table.
            self.assertAlmostEqual(texture.tile_m, 2.4)
            mean = np.asarray(Image.open(texture.colour)).reshape(-1, 3).mean(axis=0)
            np.testing.assert_allclose(mean, (150, 90, 70), atol=3)
            entry = paving.scene_entry(made)["Bakstenen"]
            self.assertEqual(entry["colour"], "paving_Bakstenen.jpg")
            self.assertEqual(entry["colour_from"], "street photos")
            # Unity imports a normal map as one by its "_normal.png" suffix
            # alone (TerreinLabNames.cs); the source here is a JPEG.
            self.assertEqual(entry["normal"], "paving_Bakstenen_normal.png")
            with Image.open(texture.normal) as normal:
                self.assertEqual(normal.format, "PNG")

    def test_ground_uvs_are_metres_over_the_texture(self):
        ns = _process_namespace({"_paving_uv", "planar_uv"})
        points = np.array([[0.0, 0.0], [4.8, 2.4], [10.0, 10.0]])
        uv = ns["_paving_uv"](points, np.array([0, 0, 1]), np.array([2.4, 0.0]), [-10, -10, 10, 10])
        np.testing.assert_allclose(uv[1], [2.0, 1.0])  # a textured face: metres / 2.4
        np.testing.assert_allclose(uv[2], [1.0, 1.0])  # a flat colour: the aerial's UVs


class StreetObjectTests(unittest.TestCase):
    def test_the_bgt_wins_and_a_report_close_by_is_the_same_object(self):
        from src.street_objects import (
            KIND_BIN, KIND_POLE, SOURCE_BGT, SOURCE_MAPILLARY, SOURCE_OSM, StreetObject, merge,
        )
        from src.furniture import KIND_BENCH, KIND_LAMP

        objects = [
            StreetObject(KIND_LAMP, 0.0, 0.0, SOURCE_BGT),
            StreetObject(KIND_LAMP, 3.0, 0.0, SOURCE_BGT),  # two BGT lamps stay two
            StreetObject(KIND_LAMP, 1.5, 1.0, SOURCE_MAPILLARY),  # the first, seen
            StreetObject(KIND_POLE, 0.5, 0.5, SOURCE_MAPILLARY),  # its pole
            StreetObject(KIND_BENCH, 20.0, 0.0, SOURCE_OSM),
            StreetObject(KIND_BENCH, 21.0, 0.0, SOURCE_MAPILLARY),
            StreetObject(KIND_BIN, 40.0, 0.0, SOURCE_MAPILLARY),
        ]
        kept, stats = merge(objects)
        self.assertEqual(stats["duplicates_dropped"], 3)
        self.assertEqual(
            sorted((o.kind, o.source) for o in kept),
            sorted([(KIND_LAMP, SOURCE_BGT), (KIND_LAMP, SOURCE_BGT), (KIND_BENCH, SOURCE_OSM),
                    (KIND_BIN, SOURCE_MAPILLARY)]),
        )

    def test_lights_hang_on_walls_and_things_indoors_come_out(self):
        from src.furniture import KIND_LAMP
        from src.street_objects import (
            KIND_BIN, KIND_WALL_LAMP, SOURCE_MAPILLARY, Footprints, StreetObject, place,
        )

        footprints = Footprints(SimpleNamespace(buildings=[_building(0, 0, 10, 10)]))
        objects = [
            StreetObject(KIND_LAMP, 5.0, 11.0, SOURCE_MAPILLARY),  # on the facade
            StreetObject(KIND_BIN, 9.5, 5.0, SOURCE_MAPILLARY),  # just inside
            StreetObject(KIND_BIN, 5.0, 5.0, SOURCE_MAPILLARY),  # deep inside
        ]
        kept, stats = place(objects, footprints)
        by_kind = {o.kind: o for o in kept}
        self.assertIn(KIND_WALL_LAMP, by_kind)
        self.assertEqual(stats["moved_out"], 1)
        self.assertEqual(stats["dropped_indoors"], 1)
        self.assertGreater(by_kind[KIND_BIN].x, 10.0)

    def test_a_statue_is_as_tall_as_the_survey_over_it(self):
        from src.osm import OsmFeature
        from src.street_objects import KIND_STATUE, osm_objects

        statue = OsmFeature("n1", "statue", {"tourism": "artwork", "artwork_type": "statue"},
                            np.array([[100.0, 100.0]]))

        def surface(x, y):
            x, y = np.asarray(x, float), np.asarray(y, float)
            r = np.hypot(x - 100.0, y - 100.0)
            # A 3.4 m statue, a tree crown at 12 m two metres off.
            return np.where(r < 0.6, 5.4, np.where(r > 1.5, 14.0, 2.0))

        def ground(x, y):
            x, y = np.asarray(x, float), np.asarray(y, float)
            # No bare earth under the statue itself: the survey has a hole.
            return np.where(np.hypot(x - 100.0, y - 100.0) < 1.0, np.nan, 2.0)

        (made,) = osm_objects(SimpleNamespace(features=[statue]), surface_at=surface, ground_at=ground)
        self.assertEqual(made.kind, KIND_STATUE)
        self.assertAlmostEqual(made.height_m, 3.4, places=3)
        # A standing figure: no bust mark in its size.
        self.assertTrue(np.isnan(made.size))

    def test_a_bust_says_so_in_its_size(self):
        """Blender stands a bust on its pedestal, not a figure on a plinth."""
        from src.osm import OsmFeature
        from src.street_objects import KIND_STATUE, STATUE_BUST, osm_objects

        bust = OsmFeature("n2", "statue", {"tourism": "artwork", "artwork_type": "bust"},
                          np.array([[10.0, 10.0]]))
        (made,) = osm_objects(SimpleNamespace(features=[bust]))
        self.assertEqual(made.kind, KIND_STATUE)
        self.assertEqual(made.size, STATUE_BUST)

    def test_mapillary_classes_become_objects(self):
        from src.furniture import KIND_SIGN
        from src.street_objects import KIND_MANHOLE, KIND_POLE, mapillary_objects

        made = mapillary_objects([
            {"kind": "pole", "value": "object--support--pole", "x": 0, "y": 0, "heading": 90.0},
            {"kind": "manhole", "value": "object--catch-basin", "x": 0, "y": 0, "heading": None},
            {"kind": "traffic_sign", "value": "regulatory--no-entry--g1", "x": 0, "y": 0, "heading": 0.0},
            {"kind": None, "value": "object--cctv-camera", "x": 0, "y": 0, "heading": None},
        ])
        # Not its traffic signs: NDW has those, with their faces.
        self.assertEqual([o.kind for o in made], [KIND_POLE, KIND_MANHOLE])
        self.assertAlmostEqual(made[0].spin, 0.0)  # a bearing of 90 is east
        self.assertAlmostEqual(made[1].size, 0.45)


class TerraceTests(unittest.TestCase):
    def test_an_outlined_terrace_is_filled_and_a_cafe_gets_a_row_out_front(self):
        from src.layered import GroundArea, ROAD, WALKWAY
        from src.osm import OsmFeature, OsmSet
        from src.street_objects import KIND_PARASOL, KIND_TABLE, Footprints
        from src.terraces import build_terraces, paving_for_terraces

        footprints = Footprints(SimpleNamespace(buildings=[
            _building(0, 0, 10, 10), _building(30, 0, 40, 10),
        ]))
        outline = _ring(60, 0, 68, 6)  # far enough off to be no one else's
        osm = OsmSet(features=[
            OsmFeature("w1", "terrace", {"leisure": "outdoor_seating"}, outline, closed=True),
            # A café in the second building, its door on the north side.
            OsmFeature("n2", "terrace_venue", {"amenity": "cafe", "outdoor_seating": "yes"},
                       np.array([[35.0, 9.0]])),
            # One whose front is a carriageway in asphalt: no terrace there.
            OsmFeature("n3", "terrace_venue", {"amenity": "bar", "outdoor_seating": "yes"},
                       np.array([[5.0, 1.0]])),
        ])
        areas = [
            GroundArea([_ring(-5, 10, 45, 20)], WALKWAY, "Bakstenen"),
            GroundArea([_ring(-5, -10, 25, 0)], ROAD, "Asfalt"),
        ]
        made, stats = build_terraces(osm, footprints, paving_ok=paving_for_terraces(areas))
        tables = [o for o in made if o.kind == KIND_TABLE]
        self.assertEqual(stats["outlined"], 1)
        self.assertEqual(stats["along_facades"], 1)
        self.assertEqual(stats["venues_without_room"], 1)
        inside = [t for t in tables if 60 <= t.x <= 68 and 0 <= t.y <= 6]
        self.assertGreaterEqual(len(inside), 4)
        row = [t for t in tables if 25 < t.x < 45]
        self.assertTrue(row and all(10.5 < t.y < 12.5 for t in row))
        self.assertTrue(any(o.kind == KIND_PARASOL for o in made))
        # Planters close off the café's row; a mapped outline gets none.
        self.assertEqual(stats["planters"], 2)

    def test_a_row_ends_in_a_planter_either_side_that_gives_way(self):
        """Three cafés along one front: the second's left planter would stand
        in the first's right one, and the third's right one off the paving."""
        from src.furniture import KIND_TERRACE_PLANTER
        from src.layered import GroundArea, WALKWAY
        from src.osm import OsmFeature, OsmSet
        from src.street_objects import Footprints
        from src.terraces import PLANTER_PAST_M, build_terraces, paving_for_terraces

        footprints = Footprints(SimpleNamespace(buildings=[_building(0, 0, 40, 10)]))
        cafe = {"amenity": "cafe", "outdoor_seating": "yes"}
        osm = OsmSet(features=[
            OsmFeature(f"n{i}", "terrace_venue", cafe, np.array([[x, 9.5]]))
            for i, x in enumerate((10.0, 16.5, 25.0))
        ])
        areas = [GroundArea([_ring(-5, 10, 27.5, 20)], WALKWAY, "Bakstenen")]
        made, stats = build_terraces(osm, footprints, paving_ok=paving_for_terraces(areas))

        planters = sorted((o for o in made if o.kind == KIND_TERRACE_PLANTER), key=lambda o: o.x)
        self.assertEqual(stats["along_facades"], 3)
        # Tables at 8-10-12, 14.5-16.5-18.5 and 23-25-27: the first café's
        # two planters, the second's right one, the third's left one.
        past = PLANTER_PAST_M
        np.testing.assert_allclose([p.x for p in planters],
                                   [8.0 - past, 12.0 + past, 18.5 + past, 23.0 - past], atol=1e-6)
        row_y = {round(o.y, 6) for o in made if o.kind != KIND_TERRACE_PLANTER}
        for planter in planters:
            # As far out as the tables, its length (+X) out from the wall.
            self.assertEqual({round(planter.y, 6)}, row_y)
            np.testing.assert_allclose([np.cos(planter.spin), np.sin(planter.spin)], [0.0, 1.0], atol=1e-9)


class StairTests(unittest.TestCase):
    def test_a_flight_down_a_slope_is_cut_into_treads(self):
        import shapely

        from src.stairs import public_flight

        # 1.5 m wide, 4 m long, the ground climbing 2 m along it, and a quay
        # drop beside it that a plane fit would read as the way it climbs.
        outline = shapely.box(0.0, 0.0, 4.0, 1.5)

        def ground(x, y):
            x, y = np.asarray(x, float), np.asarray(y, float)
            return np.clip(x, 0.0, 4.0) * 0.5 - np.where(y < 0.0, 3.0, 0.0)

        flight = public_flight(outline, ground_at=ground, survey_at=ground, source="bgt")
        self.assertIsNotNone(flight)
        self.assertAlmostEqual(flight.rise_m, 1.95, delta=0.05)
        self.assertEqual(flight.risers, 11)
        tops = [top for _, top in flight.treads]
        self.assertTrue(all(b > a for a, b in zip(tops, tops[1:])))
        self.assertAlmostEqual(tops[-1], 1.975, delta=0.05)
        lowest = min(flight.treads, key=lambda t: t[1])[0][0]
        self.assertLess(np.asarray(lowest)[:, 0].max(), 0.5)  # the first tread at the low end

    def test_a_flight_the_drawn_ground_does_not_climb_is_left_flat(self):
        """The survey sees steps; the drawn ground, within its tolerance, is
        flat there. Treads on it would climb to nothing."""
        import shapely

        from src.stairs import public_flight

        outline = shapely.box(0.0, 0.0, 4.0, 1.5)
        flight = public_flight(
            outline, ground_at=lambda x, y: np.zeros(np.shape(x)),
            survey_at=lambda x, y: np.asarray(x, float) * 0.5, source="osm", step_count=10,
        )
        self.assertIsNone(flight)

    def test_flat_ground_and_impossible_steepness_make_no_flight(self):
        import shapely

        from src.stairs import public_flight

        outline = shapely.box(0.0, 0.0, 4.0, 1.5)
        flat = public_flight(outline, ground_at=lambda x, y: np.zeros(np.shape(x)),
                             survey_at=None, source="bgt")
        self.assertIsNone(flat)
        sliver = shapely.box(0.0, 0.0, 0.6, 1.5)
        cliff = public_flight(sliver, ground_at=lambda x, y: np.asarray(y, float) * 4.0,
                              survey_at=None, source="bgt")
        self.assertIsNone(cliff)

    def test_a_stoop_climbs_to_its_front_door(self):
        import shapely

        from src.stairs import stoop_flight

        building = shapely.box(0.0, 2.0, 10.0, 10.0)
        stoop = shapely.box(4.0, 0.8, 6.0, 2.0)

        def surface(x, y):
            return np.full(np.shape(x), 0.68)

        flight = stoop_flight(stoop, building=building, ground_at=lambda x, y: np.zeros(np.shape(x)),
                              surface_at=surface)
        self.assertEqual(flight.risers, 4)
        tops = sorted(flight.treads, key=lambda t: t[1])
        # Highest against the wall.
        self.assertGreater(np.asarray(tops[-1][0][0])[:, 1].mean(), np.asarray(tops[0][0][0])[:, 1].mean())


class OsmTests(unittest.TestCase):
    XML = b"""<?xml version="1.0"?>
<osm version="0.6">
  <node id="1" lat="52.0910" lon="5.1180"><tag k="amenity" v="bench"/></node>
  <node id="2" lat="52.0911" lon="5.1181"><tag k="tourism" v="artwork"/><tag k="artwork_type" v="statue"/></node>
  <node id="3" lat="52.0912" lon="5.1182"><tag k="historic" v="memorial"/><tag k="memorial" v="stolperstein"/></node>
  <node id="4" lat="52.0913" lon="5.1183"/>
  <node id="5" lat="52.0914" lon="5.1183"/>
  <node id="6" lat="52.0914" lon="5.1185"/>
  <node id="7" lat="52.0913" lon="5.1185"/>
  <way id="10"><nd ref="4"/><nd ref="5"/><nd ref="6"/><nd ref="7"/><nd ref="4"/>
    <tag k="leisure" v="outdoor_seating"/></way>
  <way id="11"><nd ref="4"/><nd ref="5"/><tag k="highway" v="steps"/></way>
  <node id="8" lat="52.0915" lon="5.1186"><tag k="amenity" v="cafe"/><tag k="outdoor_seating" v="yes"/></node>
</osm>"""

    def test_what_the_map_has_becomes_what_the_model_draws(self):
        from src.osm import classify, parse_osm_xml

        kinds = {i: classify(tags, closed) for i, tags, _c, closed in parse_osm_xml(self.XML)}
        self.assertEqual(kinds["n1"], "bench")
        self.assertEqual(kinds["n2"], "statue")
        self.assertIsNone(kinds["n3"])  # a stone in the pavement, not a statue
        self.assertEqual(kinds["w10"], "terrace")
        self.assertEqual(kinds["w11"], "steps")
        self.assertEqual(kinds["n8"], "terrace_venue")


class SourceTests(unittest.TestCase):
    def test_openstreetmap_is_a_soft_source_on_by_default(self):
        from src.config import DEFAULTS
        from src.sources import BY_ID, enabled_sources

        osm = BY_ID["osm"]
        self.assertTrue(osm.soft)
        self.assertTrue(osm.default_on)
        self.assertIn(osm, enabled_sources(DEFAULTS))
        self.assertTrue(DEFAULTS["layered"]["paving"])
        self.assertTrue(DEFAULTS["layered"]["flush_walkways"])


if __name__ == "__main__":
    unittest.main()


class WerfTests(unittest.TestCase):
    """Utrecht's Oudegracht: the street four metres over its wharf, the
    cellars' wall between them, the bridges spanning street to street."""

    @staticmethod
    def _step(x, y):
        """A canal street at 5.1 m north of y = 0, its wharf at 1.2 m south."""
        y = np.asarray(y, dtype=float)
        return np.where(y > 0.0, 5.1, 1.2) + 0.0 * np.asarray(x, dtype=float)

    def test_retaining_walls_on_and_under_the_ground_are_read(self):
        from src.geo import BBox
        from src.werf import retaining_walls

        square = {"type": "Polygon", "coordinates": [_ring(0, 0, 6, 0.3).tolist()]}
        features = [
            {"properties": {"type": "niet-bgt", "plus_type": "keermuur", "relatieve_hoogteligging": 0},
             "geometry": square},
            {"properties": {"type": "niet-bgt", "plus_type": "keermuur", "relatieve_hoogteligging": -1},
             "geometry": square},
            {"properties": {"type": "steiger", "relatieve_hoogteligging": 1}, "geometry": square},
        ]
        walls = retaining_walls(features, BBox(-10, -10, 10, 10))
        self.assertEqual(len(walls), 2)  # the steiger is no wall

    def test_a_cellar_wall_stands_from_the_wharf_to_the_street(self):
        import shapely

        from src.werf import FOOT_SINK_M, TOP_LIFT_M, WALL, build_werf_walls

        wall = shapely.box(0.0, -0.15, 6.0, 0.15)
        werf = build_werf_walls([wall], self._step)
        self.assertGreater(len(werf), 0)
        z = werf.tris[:, :, 2]
        self.assertAlmostEqual(float(z.max()), 5.1 + TOP_LIFT_M, places=6)
        self.assertAlmostEqual(float(z.min()), 1.2 - FOOT_SINK_M, places=6)
        # The brick in metres up from the wharf, where the wall is seen from:
        # the face's top 3.9 m up, its foot under the wharf.
        brick = werf.kinds == WALL
        faces = brick & (np.ptp(werf.tris[:, :, 2], axis=1) > 1.0)
        v = werf.uvs[faces][:, :, 1][werf.tris[faces][:, :, 2] > 5.0]
        np.testing.assert_allclose(v, 5.1 + TOP_LIFT_M - 1.2, atol=0.011)
        foot = werf.uvs[faces][:, :, 1][werf.tris[faces][:, :, 2] < 1.0]
        np.testing.assert_allclose(foot, -FOOT_SINK_M, atol=1e-6)

    def test_the_cellars_open_onto_the_wharf_and_not_the_street(self):
        """A door and a window to the cellar, on the side the wharf sees,
        facing it, standing on it; nothing on the street side."""
        import shapely

        from src.werf import DOOR_KIND, PROUD_M, WINDOW_KIND, build_werf_walls

        werf = build_werf_walls([shapely.box(0.0, -0.15, 6.0, 0.15)], self._step)
        self.assertEqual(werf.counts["cellar_fronts"], 1)
        for kind in (DOOR_KIND, WINDOW_KIND):
            panel = werf.tris[werf.kinds == kind]
            self.assertGreater(len(panel), 0)
            # In front of the wharf side, the wall's outline at y = -0.31.
            self.assertTrue(np.all(panel[:, :, 1] < -0.31))
            np.testing.assert_allclose(panel[:, :, 1], -0.31 - PROUD_M, atol=1e-6)
            normal = np.cross(panel[:, 1] - panel[:, 0], panel[:, 2] - panel[:, 0])
            self.assertTrue(np.all(normal[:, 1] < 0), "the panels face the wharf")
        door = werf.tris[werf.kinds == DOOR_KIND]
        self.assertAlmostEqual(float(door[:, :, 2].min()), 1.2, places=6)

    def test_a_wall_too_low_for_a_door_gets_none(self):
        import shapely

        from src.werf import build_werf_walls

        def low(x, y):
            return np.where(np.asarray(y, dtype=float) > 0.0, 3.0, 1.2) + 0.0 * np.asarray(x, dtype=float)

        werf = build_werf_walls([shapely.box(0.0, -0.15, 6.0, 0.15)], low)
        self.assertGreater(len(werf), 0)
        self.assertEqual(werf.counts["cellar_fronts"], 0)

    def test_a_wall_too_low_to_be_a_werf_is_left_out(self):
        import shapely

        from src.werf import build_werf_walls

        werf = build_werf_walls([shapely.box(0.0, -0.15, 6.0, 0.15)], lambda x, y: np.where(np.asarray(y) > 0, 1.4, 1.2))
        self.assertEqual(len(werf), 0)
        self.assertEqual(werf.counts["walls_too_low"], 1)

    def test_the_ground_drops_at_the_wall(self):
        """A strip of wall faces between a street and a wharf: their shared
        points take the street's and the wharf's heights, not the grid's."""
        from src.layered import _wall_edges

        xy = np.array([
            [0, 2], [4, 2],  # street, far
            [0, 0.3], [4, 0.3],  # the wall's street edge
            [0, -0.3], [4, -0.3],  # its wharf edge
            [0, -2], [4, -2],  # wharf, far
        ], dtype=float)
        z = np.array([5.1, 5.1, 3.0, 3.0, 3.0, 3.0, 1.2, 1.2])  # the grid's smear
        faces = [[2, 3, 1, 0], [4, 5, 3, 2], [6, 7, 5, 4]]
        sizes = np.array([4, 4, 4])
        loops = np.concatenate(faces)
        z2, changed = _wall_edges(xy, z, loops, sizes, np.array([False, True, False]), self._step)
        np.testing.assert_allclose(z2[[2, 3]], 5.1)
        np.testing.assert_allclose(z2[[4, 5]], 1.2)
        np.testing.assert_allclose(z2[[0, 1, 6, 7]], [5.1, 5.1, 1.2, 1.2])
        self.assertEqual(changed, 4)


class UnderBridgeTests(unittest.TestCase):
    def test_the_wharf_runs_on_under_the_bridge(self):
        """The survey draws a ridge across the canal under a bridge, at the
        streets' height. The wharf under it is the wharf beside it."""
        import shapely

        from src.decks import under_decks

        # The canal runs along x; a wharf strip y in [3, 5] at 1.2 m beside it.
        xy = np.array([
            [-2, 3], [2, 3], [2, 5], [-2, 5],  # wharf under the deck
            [-2, 0], [2, 0],  # the canal's edge, under water
        ], dtype=float)
        z = np.array([5.3, 5.3, 5.3, 5.3, 0.2, 0.2])  # the ridge, and the bed
        faces = [[0, 1, 2, 3], [4, 5, 1, 0]]
        sizes = np.array([4, 4])
        loops = np.concatenate(faces)
        wet_face = np.array([False, True])
        deck = shapely.box(-5.0, -10.0, 5.0, 10.0)

        def ground(x, y):
            y = np.asarray(y, dtype=float)
            return np.where((y >= 3) & (y <= 5), 1.2, np.nan) + 0.0 * np.asarray(x, dtype=float)

        z2, changed = under_decks(xy, z, loops, sizes, wet_face, [(deck, np.array([1.0, 0.0]))], ground)
        np.testing.assert_allclose(z2[:4], 1.2)  # the quay's edge with it
        np.testing.assert_allclose(z2[4:], 0.2)  # under water only: the bed
        self.assertEqual(changed, 4)

    def test_a_street_corner_just_inside_the_deck_stays_the_street(self):
        """A corner of the footpath a few centimetres inside a deck's outline,
        at a quay wall's top, took the wharf beside the deck and pulled the
        path 4 m down to it. Only what lies under the deck alone moves."""
        import shapely

        from src.decks import under_decks

        xy = np.array([
            [0.1, 5.0],  # the street's corner, just inside the deck
            [-3, 4], [-3, 6],  # the street beside the deck
            [3, 4], [3, 6],  # under the deck alone
        ], dtype=float)
        z = np.full(5, 5.1)
        faces = [[1, 0, 2], [0, 3, 4]]
        deck = shapely.box(0.0, 0.0, 10.0, 10.0)

        def ground(x, y):
            x = np.asarray(x, dtype=float)
            return np.where(x < 0, 5.1, np.where(x > 10, 1.2, np.nan))

        z2, _ = under_decks(xy, z, np.concatenate(faces), np.array([3, 3]), np.array([False, False]),
                            [(deck, np.array([1.0, 0.0]))], ground)
        self.assertEqual(z2[0], 5.1)
        np.testing.assert_allclose(z2[3:], 1.2)  # the lower side still wins under it

    def test_a_path_under_a_long_deck_runs_from_one_end_to_the_other(self):
        """The cycle path under the tracks west of Utrecht Centraal runs 115 m
        under the railway's deck, from 1.3 m at one end to 0.3 m at the other.
        Each half read only its own end, and the path stepped 1.1 m halfway.
        Two ends a path can climb between, it climbs between them."""
        import shapely

        from src.decks import under_decks

        x = np.array([10.0, 57.5, 100.0])
        xy = np.column_stack([np.r_[x, x], np.r_[np.full(3, -1.0), np.full(3, 1.0)]])
        z = np.full(6, 4.3)  # the deck, which the survey read as ground
        faces = [[0, 1, 4, 3], [1, 2, 5, 4]]
        deck = shapely.box(0.0, -3.0, 115.0, 3.0)

        def ground(x, y):
            x = np.asarray(x, dtype=float)
            return np.where(x < 0, 1.3, np.where(x > 115, 0.3, np.nan))

        z2, _ = under_decks(xy, z, np.concatenate(faces), np.array([4, 4]), np.array([False, False]),
                            [(deck, np.array([1.0, 0.0]))], ground)
        # Read 0.6 m past either end: from -0.6 to 115.6.
        want = 1.3 - (x + 0.6) / 116.2
        np.testing.assert_allclose(z2[:3], want, atol=1e-6)
        np.testing.assert_allclose(z2[3:], want, atol=1e-6)

    def test_the_bed_beside_a_bridge_stays_under_the_water(self):
        """The survey's ridge under a bridge spills past the deck: a water
        point beside a bridge on the Oudegracht stood at 1.8 m, its faces a
        shoal across the canal under the arch."""
        import shapely

        from src.decks import NEAR_DECK_M, under_decks
        from src.layered import DITCH_DEPTH_M

        xy = np.array([
            [0, -1.0],  # under the deck
            [0, -6.6],  # 0.6 m beside it
            [0, -6.0 - NEAR_DECK_M - 2.0],  # well clear of it
        ], dtype=float)
        z = np.array([5.0, 1.8, 1.8])
        faces = [[0, 1, 2]]
        deck = shapely.box(-8.0, -6.0, 8.0, 6.0)
        z2, _ = under_decks(
            xy, z, np.concatenate(faces), np.array([3]), np.array([True]),
            [(deck, np.array([0.0, 1.0]))], lambda x, y: np.full(np.shape(np.atleast_1d(x)), np.nan),
            water_level_at=lambda point: -0.43,
        )
        np.testing.assert_allclose(z2[:2], -0.43 - DITCH_DEPTH_M)
        self.assertEqual(z2[2], 1.8)  # out of the bridge's reach: as it was


class BridgeBodyTests(unittest.TestCase):
    """A bridge was a sheet at one height. It is a body: deck, sides, arch."""

    @staticmethod
    def _canal():
        import shapely

        # The canal runs along y; the bridge spans it along x.
        wet = shapely.box(-3.0, -50.0, 3.0, 50.0)

        def ground(x, y):
            x = np.asarray(x, dtype=float)
            return np.where(np.abs(x) > 3.0, 4.0, -1.0) + 0.0 * np.asarray(y, dtype=float)

        return wet, ground

    def test_a_canal_bridge_has_an_arch_and_meets_the_streets(self):
        from src.structures import KIND_ARCH, KIND_BRIDGE_SIDE, KIND_DECK, bridge_body

        wet, ground = self._canal()
        deck = [_ring(-5.0, -2.0, 5.0, 2.0)]
        made = dict((kind, tris) for tris, kind in bridge_body(
            deck, 4.0, ground_at=ground, wet=wet, water_level=0.6, lift=0.05,
        ))
        self.assertEqual(set(made), {KIND_DECK, KIND_ARCH, KIND_BRIDGE_SIDE})
        # On the street at its ends, the lift over the water.
        top = made[KIND_DECK][:, :, 2]
        np.testing.assert_allclose(self._deck_top(made, -5.0), 4.0, atol=1e-6)
        np.testing.assert_allclose(self._deck_top(made, 5.0), 4.0, atol=1e-6)
        self.assertAlmostEqual(float(top.max()), 4.05, delta=0.005)
        self.assertGreaterEqual(float(top.min()), 4.0 - 1e-6)
        arch = made[KIND_ARCH]
        over_water = np.abs(arch[:, :, 0]) < 2.9
        crown = arch[:, :, 2][np.abs(arch[:, :, 0]) < 0.3]
        self.assertAlmostEqual(float(crown.max()), 4.0 - 0.9, delta=0.05)
        self.assertGreater(float(arch[:, :, 2][over_water].min()), 0.6)  # springs above the water
        # Over the streets the body goes down into the ground: an abutment.
        self.assertLess(float(arch[:, :, 2][np.abs(arch[:, :, 0]) > 3.5].max()), 4.0)
        # The sides run along the bridge's long edges, from the arch to the top.
        side = made[KIND_BRIDGE_SIDE]
        self.assertAlmostEqual(float(side[:, :, 2].max()), 4.05, places=3)

    def test_a_beam_bridges_underside_is_cut_at_the_water(self):
        """By the station a triangle ran from the slab over the water to the
        foot on the bank, and hung in the water: the underside is the slab's
        over the water and the abutment's over the bank, with nothing
        between."""
        import shapely

        from src.structures import bridge_body

        wet = shapely.box(-20.3, -50.0, 20.3, 50.0)  # no multiple of a strip

        def ground(x, y):
            x = np.asarray(x, dtype=float)
            return np.where(np.abs(x) > 20.3, 3.0, -1.0) + 0.0 * np.asarray(y, dtype=float)

        under = self._underside(bridge_body(
            [_ring(-24.0, -2.0, 24.0, 2.0)], 3.0, ground_at=ground, wet=wet, water_level=0.6, lift=0.05,
        ))
        middle = under.mean(axis=1)
        over = np.abs(middle[:, 0]) < 20.3
        self.assertTrue(over.any() and (~over).any())
        # No triangle crosses the water's edge ...
        self.assertTrue((np.abs(under[over][:, :, 0]) <= 20.3 + 1e-6).all())
        self.assertTrue((np.abs(under[~over][:, :, 0]) >= 20.3 - 1e-6).all())
        # ... and none over the water comes near it.
        self.assertGreater(float(under[over][:, :, 2].min()), 0.6 + 0.5)

    @staticmethod
    def _singel(street=3.1):
        """A canal along y, 6 m wide, the streets either side at `street`."""
        import shapely

        wet = shapely.box(-3.0, -50.0, 3.0, 50.0)

        def ground(x, y):
            x = np.asarray(x, dtype=float)
            return np.where(np.abs(x) > 3.0, street, -1.0) + 0.0 * np.asarray(y, dtype=float)

        return wet, ground

    @staticmethod
    def _deck_top(made, x):
        from src.structures import KIND_DECK

        top = made[KIND_DECK]
        near = np.abs(top[:, :, 0] - x) < 1e-6
        return top[:, :, 2][near]

    def test_a_bridge_above_its_streets_is_a_hump(self):
        """The Maliebaan's singel bridge stood flat 0.7 m above the street at
        one end: a step up onto it. It comes down onto the street at its
        ends, the street's own height, so the two share the edge."""
        from src.structures import bridge_body

        wet, ground = self._singel(street=3.1)
        made = dict((kind, tris) for tris, kind in bridge_body(
            [_ring(-8.0, -2.0, 8.0, 2.0)], 3.8, ground_at=ground, wet=wet, water_level=0.6,
            lift=0.05,
        ))
        for end in (-8.0, 8.0):
            np.testing.assert_allclose(self._deck_top(made, end), 3.1, atol=1e-6)
        self.assertAlmostEqual(float(self._deck_top(made, 0.0).max()), 3.8 + 0.05, delta=0.01)
        # Rising all the way from the street to the crown, never below the street.
        xs = np.arange(-8.0, 0.01, 0.4)
        tops = [float(self._deck_top(made, x).max()) for x in xs if len(self._deck_top(made, x))]
        self.assertTrue(np.all(np.diff(tops) >= -1e-9))

    def test_an_end_onto_another_deck_stays_at_the_decks_level(self):
        """A bridge in several parts is one hump, not a hump per part."""
        import shapely

        from src.structures import bridge_body

        wet, ground = self._singel(street=3.1)
        made = dict((kind, tris) for tris, kind in bridge_body(
            [_ring(-8.0, -2.0, 8.0, 2.0)], 3.8, ground_at=ground, wet=wet, water_level=0.6,
            lift=0.05, others=shapely.box(8.0, -2.0, 20.0, 2.0),
        ))
        np.testing.assert_allclose(self._deck_top(made, 8.0), 3.8 + 0.05, atol=1e-6)
        np.testing.assert_allclose(self._deck_top(made, -8.0), 3.1, atol=1e-6)

    def test_a_high_deck_still_meets_its_streets(self):
        """The Viebrug stood flat at its level, 0.2 m off one street and under
        the other. However high the crown, the ends are the streets'."""
        from src.structures import bridge_body

        wet, ground = self._singel(street=3.1)
        made = dict((kind, tris) for tris, kind in bridge_body(
            [_ring(-8.0, -2.0, 8.0, 2.0)], 5.0, ground_at=ground, wet=wet, water_level=0.6,
            lift=0.05,
        ))
        for end in (-8.0, 8.0):
            np.testing.assert_allclose(self._deck_top(made, end), 3.1, atol=1e-6)
        self.assertAlmostEqual(float(self._deck_top(made, 0.0).max()), 5.0 + 0.05, delta=0.01)

    def test_what_stands_on_a_hump_stands_on_it(self):
        """`DeckPlan.at`, which parapets, trees and lamps stand on, gives the
        tops the bridges stage builds."""
        import src.structures as structures
        from src.geo import BBox

        deck = {"type": "Polygon", "coordinates": [[[42, 45], [58, 45], [58, 55], [42, 55], [42, 45]]]}
        rows = [{"geometry": deck, "properties": {"type_overbruggingsdeel": "dek",
                                                   "relatieve_hoogteligging": 1}}]

        class Water:
            rings = [np.array([[47, 0], [53, 0], [53, 100], [47, 100], [47, 0]], dtype=float)]
            level_nap = 0.6

        class Terrain:
            def sample(self, x, y):
                x = np.asarray(x, dtype=float)
                return np.where(np.abs(x - 50.0) > 3.0, 3.1, -1.0) + 0.0 * np.asarray(y, dtype=float)

            surface = sample

        from src.plan import Plan

        at = structures.plan_decks(
            BBox(0.0, 0.0, 100.0, 100.0), structures_cfg={}, terrain=Terrain(),
            dsm_sampler=lambda x, y: np.full(np.shape(np.atleast_1d(x)), 3.8),
            water=[Water()], bgt=Plan.of(BBox(0.0, 0.0, 100.0, 100.0), {"overbruggingsdeel": rows}),
        ).at
        np.testing.assert_allclose(at(np.array([42.0, 50.0, 58.0]), np.array([50.0, 50.0, 50.0])),
                                   [3.1, 3.85, 3.1], atol=1e-6)
        # Past the end, within reach: the street the hump comes down to.
        self.assertAlmostEqual(float(at(np.array([40.0]), np.array([50.0]), reach=3.0)[0]), 3.1, places=6)
        self.assertTrue(np.isnan(at(np.array([30.0]), np.array([50.0]))[0]))

    def test_a_wharf_passage_opens_under_the_abutment(self):
        import shapely

        from src.structures import KIND_ARCH, bridge_body

        wet, ground = self._canal()

        def wharf(x, y):
            x = np.asarray(x, dtype=float)
            return np.where((x > 3.0) & (x < 5.0), 1.0, ground(x, y))

        passage = shapely.box(3.0, -10.0, 5.0, 10.0)
        made = dict((kind, tris) for tris, kind in bridge_body(
            [_ring(-7.0, -2.0, 7.0, 2.0)], 4.0, ground_at=wharf, wet=wet, water_level=0.6,
            passages=[(passage, 2.5)],
        ))
        arch = made[KIND_ARCH]
        inside = (arch[:, :, 0] > 3.3) & (arch[:, :, 0] < 4.7)
        np.testing.assert_allclose(arch[:, :, 2][inside], 1.0 + 2.5, atol=1e-6)

    def test_a_path_under_a_railway_deck_runs_through_it(self):
        """The cycle path under the tracks west of Utrecht Centraal runs 50 m
        under the railway's deck, which also spans a canal. The deck over the
        land was an abutment down into the ground, and the path ran into it.
        It is a way through: a ceiling its clearance over the floor, walls
        from the floor up to it along its sides, the abutment either side."""
        import shapely

        from src.structures import KIND_ARCH, KIND_BRIDGE_SIDE, bridge_body

        wet = shapely.box(-3.0, -50.0, 3.0, 50.0)
        path = shapely.box(10.0, -2.0, 70.0, 2.0)

        def ground(x, y):
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            on_path = shapely.contains_xy(path.buffer(0.01), x, y)
            return np.where(np.abs(x) <= 3.0, -1.0, np.where(on_path, 0.5, 4.0))

        made = dict((kind, tris) for tris, kind in bridge_body(
            [_ring(-7.0, -10.0, 60.0, 10.0)], 4.5, ground_at=ground, wet=wet, water_level=0.6,
            passages=[(path, 2.8)],
        ))
        under = made[KIND_ARCH]
        x, y, z = under[..., 0], under[..., 1], under[..., 2]
        # The ceiling over the path, and the abutment beside it, buried.
        ceiling = ((x > 11) & (np.abs(y) < 1.9)).all(axis=1)
        np.testing.assert_allclose(z[ceiling], 0.5 + 2.8, atol=1e-6)
        beside = ((x > 11) & (np.abs(y) > 2.1)).all(axis=1)
        np.testing.assert_allclose(z[beside], 4.0 - 0.3, atol=1e-6)
        # Walls along both sides of the path, from under its floor to the ceiling.
        sides = made[KIND_BRIDGE_SIDE]
        for edge in (-2.0, 2.0):
            wall = (np.abs(sides[..., 1] - edge) < 1e-6).all(axis=1) & (sides[..., 0] > 10).all(axis=1)
            self.assertGreater(len(sides[wall]), 50)
            self.assertAlmostEqual(float(sides[wall][..., 2].min()), 0.5 - 0.3, places=6)
            self.assertAlmostEqual(float(sides[wall][..., 2].max()), 0.5 + 2.8, places=6)
            # Facing into the path.
            n = np.cross(sides[wall][:, 1] - sides[wall][:, 0], sides[wall][:, 2] - sides[wall][:, 0])
            self.assertTrue((np.sign(n[:, 1]) == -np.sign(edge)).all())

    def test_a_pier_in_the_canal_splits_the_arch(self):
        """Two arches, quay to pier and pier to quay, landing on the pier: one
        arch over the whole canal had the pier cutting up through it."""
        import shapely

        from src.structures import KIND_ARCH, bridge_body

        wet = shapely.box(-6.0, -50.0, 6.0, 50.0)

        def ground(x, y):
            x = np.asarray(x, dtype=float)
            return np.where(np.abs(x) > 6.0, 4.5, -1.0) + 0.0 * np.asarray(y, dtype=float)

        pier = shapely.box(-1.0, -4.0, 1.0, 4.0)
        made = dict((kind, tris) for tris, kind in bridge_body(
            [_ring(-8.0, -2.0, 8.0, 2.0)], 4.5, ground_at=ground, wet=wet, water_level=0.6,
            piers=[pier],
        ))
        arch = made[KIND_ARCH]
        x, z = arch[:, :, 0], arch[:, :, 2]
        spring, crown = 0.6 + 0.3, 4.5 - 0.9
        # On the pier, the arches' springing.
        np.testing.assert_allclose(z[np.abs(x) < 0.9], spring, atol=1e-6)
        # Each arch's crown is halfway between its quay and the pier.
        for middle in (-3.5, 3.5):
            near = np.abs(x - middle) < 0.25
            self.assertAlmostEqual(float(z[near].max()), crown, delta=0.05)
        # And it comes down to the springing at both ends of each arch.
        for end in (-6.0, -1.0, 1.0, 6.0):
            at = np.abs(x - end) < 1e-6
            self.assertTrue(at.any())
            self.assertAlmostEqual(float(z[at].min()), spring, delta=1e-6)

    def test_a_pier_under_a_brick_arch_is_brick(self):
        from src.structures import (
            KIND_BRIDGE_SIDE, KIND_DECK, KIND_PIER, StructurePart, StructureSet, _build_geometry,
        )

        wet_rings = [np.array([[-6, -50], [6, -50], [6, 50], [-6, 50], [-6, -50]], dtype=float)]

        class Water:
            rings = wet_rings
            level_nap = 0.6

        class Terrain:
            def sample(self, x, y):
                x = np.asarray(x, dtype=float)
                return np.where(np.abs(x) > 6.0, 4.5, -1.0) + 0.0 * np.asarray(y, dtype=float)

            surface = sample

        result = StructureSet(parts=[
            StructurePart(kind=KIND_DECK, level=1, rings=[_ring(-8.0, -2.0, 8.0, 2.0)]),
            StructurePart(kind=KIND_PIER, level=0, rings=[_ring(-1.0, -4.0, 1.0, 4.0)]),
        ])
        _build_geometry(result, Terrain(), lambda x, y: np.full(np.shape(np.atleast_1d(x)), 4.5),
                        {}, water=[Water()])
        self.assertEqual(result.counts.get("piers_under_arches"), 1)
        built = set(np.unique(result.tri_kind).tolist())
        self.assertNotIn(KIND_PIER, built)
        self.assertIn(KIND_BRIDGE_SIDE, built)

    def test_a_wide_crossing_is_a_slab(self):
        import shapely

        from src.structures import KIND_ARCH, bridge_body

        # Wider than the window round a narrow deck: it still spans across.
        wet = shapely.box(-40.0, -50.0, 40.0, 50.0)
        body = bridge_body(
            [_ring(-45.0, -5.0, 45.0, 5.0)], 9.0,
            ground_at=lambda x, y: np.where(np.abs(np.asarray(x, float)) > 40.0, 9.0, -2.0),
            wet=wet, water_level=0.0,
        )
        self.assertNotIn(KIND_ARCH, [kind for _, kind in body])
        under = self._underside(body)
        over = under[:, :, 2][np.abs(under[:, :, 0]) < 39.0]
        self.assertGreater(len(over), 100)
        np.testing.assert_allclose(over, 9.0 - 0.9, atol=1e-6)

    @staticmethod
    def _underside(body):
        """The triangles of a bridge's body that face down."""
        every = np.concatenate([tris for tris, _ in body])
        up = np.cross(every[:, 1] - every[:, 0], every[:, 2] - every[:, 0])
        return every[up[:, 2] < -1e-9]
