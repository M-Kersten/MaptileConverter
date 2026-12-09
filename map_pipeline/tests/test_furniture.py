"""Tests for src/furniture.py."""

import unittest

import numpy as np

from src.geo import BBox
from tests.helpers import _scene_source


class TestStreetFurniture(unittest.TestCase):
    """The furniture stage's sources, merging and facing, without a service."""

    @staticmethod
    def _blender(*names):
        import re

        source = _scene_source()
        namespace = {"np": np}
        for name in ("_box", "_ring_solid", "_furniture_pieces", *names):
            body = re.search(rf"\ndef {name}\(.*?\n(?=\ndef )", source, re.S)
            exec(body.group(0), namespace)  # noqa: S102 - our own source, in a test
        return namespace

    def test_ring_solids_face_outwards(self):
        """Posts, bins and wheels are seen from outside; a face wound the
        wrong way is a hole in Unity, which culls back faces."""
        ring = self._blender()["_ring_solid"]
        for axis, side in (((0, 0, 1), (1, 0, 0)), ((1, 0, 0), (0, 1, 0))):
            vertices, faces = ring(2.0, 3.0, 4.0, np.array(axis, float), np.array(side, float),
                                   0.5, 0.25, 8)
            centre = vertices.mean(axis=0)
            tri = vertices[faces]
            normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            outward = tri.mean(axis=1) - centre
            self.assertTrue(((normals * outward).sum(axis=1) > 0).all(), axis)
            self.assertEqual(len(faces), 8 * 2 + 6 * 2)

    def test_a_wheel_is_a_ring_seen_from_outside(self):
        ring = self._blender()["_ring_solid"]
        axis = np.array([1.0, 0.0, 0.0])
        vertices, faces = ring(0.0, 0.0, 0.5, axis, np.array([0.0, 1.0, 0.0]), 0.33, 0.02, 6, 0.05)
        self.assertEqual(len(faces), 6 * 8)
        tri = vertices[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        centres = tri.mean(axis=1) - np.array([0.0, 0.0, 0.5])
        along = centres @ axis
        radial = centres - along[:, None] * axis
        distance = np.linalg.norm(radial, axis=1)
        unit = normals / np.linalg.norm(normals, axis=1)[:, None]
        cap = np.abs(unit @ axis) > 0.9
        # Centroids of the outer faces sit at 0.29 m, of the inner at 0.25.
        outer = ~cap & (distance > 0.27)
        inner = ~cap & (distance <= 0.27)
        self.assertEqual((int(outer.sum()), int(inner.sum()), int(cap.sum())), (12, 12, 24))
        self.assertTrue(((normals[outer] * radial[outer]).sum(axis=1) > 0).all())
        self.assertTrue(((normals[inner] * radial[inner]).sum(axis=1) < 0).all())
        self.assertTrue(((normals[cap] @ axis) * along[cap] > 0).all())

    def test_points_on_the_road_go_to_the_kerb(self):
        from src.traffic import carriageways

        road, _ = carriageways([{
            "properties": {"functie": "rijbaan lokale weg"},
            "geometry": {"type": "Polygon",
                         "coordinates": [[[0, -3.5], [100, -3.5], [100, 3.5], [0, 3.5], [0, -3.5]]]},
        }])
        moved = road.push_off((50.0, 2.5))
        self.assertAlmostEqual(float(moved[1]), 3.5 + 0.6, delta=0.05)
        self.assertAlmostEqual(float(moved[0]), 50.0, delta=0.05)
        self.assertIsNone(road.push_off((50.0, 10.0)), "already off the road")

    def test_furniture_faces_its_street(self):
        from src.furniture import (
            KIND_BENCH, KIND_FLAGPOLE, KIND_LAMP, facing_spin,
        )
        from src.traffic import RoadIndex

        roads = RoadIndex([np.array([[0.0, 0.0], [100.0, 0.0]])])
        # A bench north of an east-west road runs along it, its front south.
        spin = facing_spin(KIND_BENCH, (50.0, 4.0), roads)
        x_axis = np.array([np.cos(spin), np.sin(spin)])
        front = np.array([-x_axis[1], x_axis[0]])
        self.assertAlmostEqual(abs(x_axis[0]), 1.0, places=6)
        np.testing.assert_allclose(front, [0.0, -1.0], atol=1e-9)
        # The same bench south of the road turns round.
        spin = facing_spin(KIND_BENCH, (50.0, -4.0), roads)
        np.testing.assert_allclose(
            [-np.sin(spin), np.cos(spin)], [0.0, 1.0], atol=1e-9
        )
        # A lamp's arm reaches over the road.
        spin = facing_spin(KIND_LAMP, (50.0, 4.0), roads)
        np.testing.assert_allclose([np.cos(spin), np.sin(spin)], [0.0, -1.0], atol=1e-9)
        # Nothing says which way a flagpole faces, or a bench in a park.
        self.assertTrue(np.isnan(facing_spin(KIND_FLAGPOLE, (50.0, 4.0), roads)))
        self.assertTrue(np.isnan(facing_spin(KIND_BENCH, (50.0, 400.0), roads)))
        self.assertTrue(np.isnan(facing_spin(KIND_BENCH, (50.0, 4.0), None)))

    def test_openstreetmap_tags_and_what_they_refuse(self):
        from src.furniture import (
            KIND_ART, KIND_BIKE_RACK, KIND_BIN, KIND_CAMERA, KIND_INFO_BOARD,
            KIND_PARKING_METER, osm_kind,
        )

        self.assertEqual(osm_kind({"amenity": "waste_basket"})[0], KIND_BIN)
        self.assertEqual(osm_kind({"tourism": "artwork", "artwork_type": "statue"})[0], KIND_ART)
        self.assertIsNone(osm_kind({"tourism": "artwork", "artwork_type": "mural"}))
        self.assertEqual(osm_kind({"amenity": "bicycle_parking"})[0], KIND_BIKE_RACK)
        self.assertIsNone(osm_kind({"amenity": "bicycle_parking", "bicycle_parking": "underground"}))
        self.assertIsNone(osm_kind({"amenity": "bicycle_parking", "level": "-1"}))
        self.assertEqual(osm_kind({"tourism": "information", "information": "board"})[0], KIND_INFO_BOARD)
        self.assertIsNone(osm_kind({"tourism": "information", "information": "office"}))
        self.assertEqual(
            osm_kind({"amenity": "vending_machine", "vending": "parking_tickets"})[0],
            KIND_PARKING_METER,
        )
        self.assertIsNone(osm_kind({"amenity": "vending_machine", "vending": "drinks"}))
        self.assertEqual(osm_kind({"man_made": "surveillance"})[0], KIND_CAMERA)
        self.assertIsNone(osm_kind({"man_made": "surveillance", "camera:mount": "wall"}))
        self.assertIsNone(osm_kind({"shop": "bakery"}))

    def test_other_sources_fill_in_behind_the_bgt(self):
        from src.furniture import KIND_BENCH, KIND_BIN, _Item, merge_sources

        bgt = [_Item(0.0, 0.0, KIND_BENCH, "bgt")]
        extra = [
            _Item(2.0, 0.0, KIND_BENCH, "osm"),    # the same bench, mapped twice
            _Item(30.0, 0.0, KIND_BENCH, "osm"),   # a bench the BGT lacks
            _Item(1.0, 0.0, KIND_BIN, "osm"),      # a bin beside the bench
            _Item(1.5, 0.0, KIND_BIN, "osm"),      # and the same bin again
        ]
        kept = merge_sources(bgt, extra)
        self.assertEqual(
            sorted((i.kind, i.x) for i in kept),
            sorted([(KIND_BENCH, 0.0), (KIND_BENCH, 30.0), (KIND_BIN, 1.0)]),
        )

    def test_chargers_are_read_with_their_connectors(self):
        from src.furniture import KIND_CHARGER, parse_chargers

        def location(lon, lat, *totals):
            return {
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {"availabilities": [{"total": t} for t in totals]},
            }

        items = parse_chargers(
            [location(5.11, 52.085, 2, 1), location(5.11, 52.086), location(4.0, 51.0, 2)],
            BBox(130000, 450000, 140000, 460000),
        )
        self.assertEqual([i.kind for i in items], [KIND_CHARGER, KIND_CHARGER])
        self.assertEqual([i.size for i in items], [3.0, 1.0])
        self.assertTrue(all(130000 < i.x < 140000 for i in items))

    def test_light_points_hang_on_facades(self):
        import shapely

        from src.furniture import (
            KIND_LAMP, KIND_WALL_LAMP, Footprints, _hang_on_walls, _Item,
        )

        house = shapely.box(0.0, 0.0, 10.0, 8.0)
        footprints = Footprints(polygons=[house])
        self.assertTrue(footprints.inside((5.0, 4.0)))
        self.assertFalse(footprints.inside((5.0, 9.0)))
        items = [
            _Item(5.0, 8.6, KIND_LAMP, "bgt_light_point"),    # on the north facade
            _Item(5.0, 30.0, KIND_LAMP, "bgt_light_point"),   # out in the street
            _Item(40.0, 40.0, KIND_LAMP, "bgt"),              # a mast
            _Item(40.3, 40.0, KIND_LAMP, "bgt_light_point"),  # the same light again
        ]
        hung = _hang_on_walls(items, footprints)
        self.assertEqual(hung, 1)
        self.assertEqual(len(items), 3)
        wall = [i for i in items if i.kind == KIND_WALL_LAMP][0]
        # The arm reaches out of the house: north.
        np.testing.assert_allclose([np.cos(wall.spin), np.sin(wall.spin)], [0.0, 1.0], atol=1e-6)
        self.assertEqual(
            sorted(i.kind for i in items), sorted([KIND_WALL_LAMP, KIND_LAMP, KIND_LAMP])
        )

    def test_a_bicycle_parking_area_becomes_racks(self):
        from src.furniture import KIND_BIKE_RACK, _osm_items
        from src.osm_ways import OsmData, OsmWay

        ring = np.array([[0.0, 0.0], [21.0, 0.0], [21.0, 4.5], [0.0, 4.5], [0.0, 0.0]])
        osm = OsmData(areas=[OsmWay(1, ring, (1, 2, 3, 4, 1),
                                    {"amenity": "bicycle_parking", "capacity": "40"})])
        items = _osm_items(osm, BBox(-10, -10, 40, 40))
        self.assertTrue(items)
        self.assertTrue(all(i.kind == KIND_BIKE_RACK for i in items))
        self.assertEqual(sum(i.size for i in items), 40)
        # Two rows of racks across the 4.5 m, running the long way.
        self.assertEqual(len({round(i.y, 3) for i in items}), 2)
        self.assertTrue(all(abs(np.cos(i.spin)) > 0.99 for i in items))

    def test_hydrant_lids_get_a_yellow_frame(self):
        from src.traffic import GroundPaint, RoadIndex, flat_uv, paint_covers

        paint = GroundPaint()
        stats = paint_covers(
            paint,
            [{"properties": {"plus_type": "brandkraan / -put"},
              "geometry": {"type": "Point", "coordinates": [10.0, 0.0]}}],
            BBox(0, -10, 100, 10),
            RoadIndex([np.array([[0.0, 0.0], [100.0, 0.0]])]),
        )
        self.assertEqual(stats["hydrants"], 1)
        vertices, _faces, uv = paint.mesh(lambda x, y: np.zeros(np.shape(x)), 0.0).arrays()
        yellow = np.abs(uv - flat_uv("yellow")).sum(axis=1) < 1e-9
        self.assertTrue(yellow.any() and (~yellow).any())
        # The frame goes round the lid, it does not lie under it.
        self.assertLess(float(vertices[yellow, 0].min()), float(vertices[~yellow, 0].min()))
