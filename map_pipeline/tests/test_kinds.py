"""Tests for src/kinds.py: what a building is, and what that does to its walls."""

import unittest

import numpy as np

from src.geo import BBox
from tests.helpers import _building


class TestBuildingKinds(unittest.TestCase):
    """What a building is, and what that does to its walls: the BAG's units,
    OpenStreetMap, TOP10NL, and the doors, canopies and terraces that follow."""

    _building = staticmethod(_building)

    @staticmethod
    def _box_building(identifier, x0, y0, x1, y1, height):
        """A closed box with real walls, wound to face out."""
        from src.buildings import Building

        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        walls = []
        for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
            walls.append([[ax, ay, 0.0], [bx, by, 0.0], [bx, by, height]])
            walls.append([[ax, ay, 0.0], [bx, by, height], [ax, ay, height]])
        roof = np.array([
            [[x0, y0, height], [x1, y0, height], [x1, y1, height]],
            [[x0, y0, height], [x1, y1, height], [x0, y1, height]],
        ])
        return Building(
            identifier=identifier, wall_tris=np.array(walls, dtype=np.float64), roof_tris=roof,
            ground_z_nap=0.0, roof_max_nap=height, floors=1, wall_top_nap=height,
            build_year=1990, footprint_m2=(x1 - x0) * (y1 - y0),
        )

    def test_the_bag_purposes_are_kept_apart(self):
        from src.usage import (
            FUNCTION_EDUCATION, FUNCTION_HOME, FUNCTION_NONE, FUNCTION_PUBLIC,
            FUNCTION_RETAIL, parse_pand,
        )

        _, school = parse_pand({"identificatie": "0344100000000001",
                                "gebruiksdoel": "onderwijsfunctie", "aantal_verblijfsobjecten": 1})
        self.assertEqual(school.group, FUNCTION_EDUCATION, "a school is no longer a meeting place")
        _, mixed = parse_pand({"identificatie": "2", "aantal_verblijfsobjecten": "3",
                               "gebruiksdoel": "woonfunctie,winkelfunctie,bijeenkomstfunctie"})
        self.assertEqual(mixed.group, FUNCTION_RETAIL)
        self.assertEqual(mixed.groups, frozenset({FUNCTION_HOME, FUNCTION_RETAIL, FUNCTION_PUBLIC}))
        _, shed = parse_pand({"identificatie": "3", "gebruiksdoel": None,
                              "aantal_verblijfsobjecten": 0, "status": "Pand in gebruik"})
        self.assertEqual((shed.group, shed.units), (FUNCTION_NONE, 0))
        self.assertIsNone(parse_pand({"gebruiksdoel": "woonfunctie"}))

    def test_the_registers_name_the_kind(self):
        from src.kinds import (
            bag_key, ground_kind_from_osm, kind_from_monument, kind_from_osm,
            kind_from_top10, stronger_ground,
        )

        self.assertEqual(kind_from_osm({"building": "church"}), "church")
        self.assertEqual(kind_from_osm(
            {"building": "yes", "amenity": "place_of_worship", "religion": "muslim"}), "mosque")
        self.assertEqual(kind_from_osm({"building": "roof", "amenity": "fuel"}), "fuel_canopy")
        # The shop at a petrol station is not the roof over the pumps.
        self.assertEqual(kind_from_osm({"building": "retail", "amenity": "fuel"}), "")
        self.assertEqual(kind_from_osm({"building": "yes", "man_made": "water_tower"}), "water_tower")
        self.assertEqual(kind_from_osm({"building": "house"}), "", "what the BAG import wrote says nothing")
        self.assertEqual(kind_from_top10(["huizenblok", "kas, warenhuis"]), "greenhouse")
        self.assertEqual(kind_from_monument("Molens", "Windmolen"), "windmill")
        self.assertEqual(kind_from_monument("Molens", "Watermolen"), "")
        self.assertEqual(kind_from_monument("Boerderijen, molens en bedrijven", "Schuur"), "barn")
        self.assertEqual(ground_kind_from_osm({"amenity": "cafe"}), "horeca")
        self.assertEqual(ground_kind_from_osm({"amenity": "bench"}), "")
        self.assertEqual(stronger_ground("horeca", "hotel"), "hotel", "the lobby, not the bar in it")
        self.assertEqual(stronger_ground("", "shop"), "shop")
        self.assertEqual(bag_key("NL.IMBAG.Pand.0344100000000004"), bag_key("344100000000004"))

    def test_openstreetmap_names_buildings_by_their_bag_id(self):
        from src.buildings import ARCH_MOSQUE, BuildingSet, classify_archetype, kind_label
        from src.landmarks import apply_landmarks
        from src.osm_ways import OsmData, OsmNode, OsmWay

        mosque = self._building("NL.IMBAG.Pand.0344100000012345", 0, 0, 20, 20)
        corner = self._building("NL.IMBAG.Pand.0344100000054321", 30, 0, 40, 10)
        osm = OsmData(
            buildings=[OsmWay(1, np.zeros((0, 2)), (), {
                "building": "yes", "amenity": "place_of_worship", "religion": "muslim",
                "ref:bag": "344100000012345", "name": "Ulu Camii",
            })],
            nodes=[OsmNode(2, (35.0, 5.0), {"amenity": "cafe"}),
                   OsmNode(3, (36.0, 5.0), {"tourism": "hotel"}),
                   OsmNode(4, (60.0, 5.0), {"shop": "bakery"})],  # in no building
        )
        stats = apply_landmarks(BuildingSet(buildings=[mosque, corner]), None, osm=osm)
        self.assertEqual(stats["from_osm"], 1)
        self.assertEqual((mosque.kind, mosque.landmark_name), ("mosque", "Ulu Camii"))
        self.assertEqual(classify_archetype(mosque), ARCH_MOSQUE)
        self.assertEqual(kind_label(mosque), "moskee")
        self.assertEqual(corner.ground_kind, "hotel")
        self.assertEqual(corner.occupants, [], "unnamed points are no one")

    def test_openstreetmap_names_buildings_and_what_is_in_them(self):
        from src.buildings import BuildingSet, occupants_label
        from src.landmarks import apply_landmarks
        from src.osm_ways import OsmData, OsmNode, OsmWay

        house = self._building("NL.IMBAG.Pand.0344100000000001", 0, 0, 10, 10)
        shop = self._building("NL.IMBAG.Pand.0344100000000002", 20, 0, 40, 10)
        block = self._building("NL.IMBAG.Pand.0344100000000003", 50, 0, 70, 20)
        market = self._building("NL.IMBAG.Pand.0344100000000004", 80, 0, 100, 20)
        osm = OsmData(
            buildings=[
                # A name and nothing else is still a name.
                OsmWay(1, np.zeros((0, 2)), (), {
                    "building": "house", "ref:bag": "344100000000001", "name": "Huize Welgelegen"}),
                # A bakery is in the building; the name is the bakery's.
                OsmWay(2, np.zeros((0, 2)), (), {
                    "building": "yes", "shop": "bakery", "ref:bag": "344100000000002",
                    "name": "Bakkerij Bart"}),
                # A supermarket is the building.
                OsmWay(3, np.zeros((0, 2)), (), {
                    "building": "retail", "shop": "supermarket", "ref:bag": "344100000000004",
                    "name": "Albert Heijn"}),
            ],
            nodes=[OsmNode(10, (25.0, 5.0), {"shop": "chemist", "name": "Kruidvat"}),
                   OsmNode(11, (26.0, 5.0), {"shop": "bakery", "name": "Bakkerij Bart"}),
                   OsmNode(12, (55.0, 5.0), {"amenity": "cafe", "name": "De Gouden Leeuw"}),
                   OsmNode(13, (56.0, 5.0), {"office": "lawyer", "name": "Mr. Jansen"}),
                   OsmNode(14, (57.0, 5.0), {"shop": "books", "name": "Broese"}),
                   OsmNode(15, (58.0, 5.0), {"craft": "tailor", "name": "Kleermakerij"}),
                   OsmNode(16, (59.0, 5.0), {"highway": "street_lamp", "name": "lamp 4"}),
                   OsmNode(17, (85.0, 5.0), {"shop": "supermarket", "name": "Albert Heijn"})],
        )
        stats = apply_landmarks(BuildingSet(buildings=[house, shop, block, market]), None, osm=osm)
        self.assertEqual(house.landmark_name, "Huize Welgelegen")
        self.assertEqual(shop.landmark_name, "", "a bakery does not name the building")
        self.assertEqual(shop.occupants, ["Bakkerij Bart", "Kruidvat"], "once, however often it is mapped")
        self.assertEqual((market.landmark_name, market.occupants), ("Albert Heijn", []))
        self.assertEqual(stats["occupants"], 5)
        self.assertEqual(occupants_label(block), "De Gouden Leeuw, Mr. Jansen, Broese +1")
        self.assertEqual(occupants_label(house), "")

    def test_the_bag_gives_each_building_its_address(self):
        from src.addresses import Unit, format_address, format_postcode, parse_unit
        from src.usage import UsageSet

        panden, dam = parse_unit({
            "openbare_ruimte": "Dam", "huisnummer": 1, "huisletter": "", "toevoeging": "",
            "postcode": "1012JS", "woonplaats": "Amsterdam", "status": "Verblijfsobject in gebruik",
            "pandidentificatie": "0363100012168052",
        })
        self.assertEqual(panden, ["0363100012168052"])
        self.assertEqual(format_address([dam]), "Dam 1, 1012 JS Amsterdam")
        self.assertEqual(format_postcode("3511AB"), "3511 AB")
        self.assertEqual(format_postcode(""), "")
        self.assertIsNone(parse_unit({"openbare_ruimte": "Dam", "huisnummer": 2,
                                      "pandidentificatie": "1", "status": "Verblijfsobject ingetrokken"}))
        self.assertIsNone(parse_unit({"openbare_ruimte": "Dam", "pandidentificatie": "1"}))
        spread, _ = parse_unit({"openbare_ruimte": "Dam", "huisnummer": 3,
                                "pandidentificatie": "0363100012168052, 0363100012168053"})
        self.assertEqual(spread, ["0363100012168052", "0363100012168053"], "one unit, two buildings")

        self.assertEqual(format_address([Unit("Oudegracht", 12, "A", "bis", "3511AB", "Utrecht")]),
                         "Oudegracht 12A-bis, 3511 AB Utrecht")
        flats = [Unit("Oudegracht", n, postcode="3511AB", place="Utrecht") for n in (30, 12, 14)]
        corner = flats + [Unit("Lijnmarkt", 5, postcode="3511KE", place="Utrecht")]
        self.assertEqual(format_address(flats), "Oudegracht 12–30 (3 adressen), 3511 AB Utrecht")
        self.assertEqual(format_address(corner), "Oudegracht 12–30; Lijnmarkt 5 (4 adressen), Utrecht",
                         "two postcodes: only the place")
        stacked = [Unit("Dam", 7, addition=str(i), place="Amsterdam") for i in range(1, 4)]
        self.assertEqual(format_address(stacked), "Dam 7 (3 adressen), Amsterdam")
        many = [Unit(f"Straat {i}", 1, place="Utrecht") for i in range(5)]
        self.assertEqual(format_address(many),
                         "Straat 0 1; Straat 1 1; Straat 2 1; +2 straten (5 adressen), Utrecht")
        border = [Unit("Grensweg", 1, place="Utrecht"), Unit("Grensweg", 2, place="Zeist")]
        self.assertEqual(format_address(border), "Grensweg 1, Utrecht; Grensweg 2, Zeist (2 adressen)")
        self.assertEqual(format_address([]), "")

        usage = UsageSet(addresses={"0363100012168052": [dam]})
        self.assertEqual(usage.addresses_for("NL.IMBAG.Pand.0363100012168052"), [dam])
        self.assertEqual(usage.addresses_for("NL.IMBAG.Pand.1"), [])

    def test_osm_keeps_the_buildings_that_say_something(self):
        from src.osm_ways import parse_elements

        elements = [
            {"type": "node", "id": 1, "lon": 5.1100, "lat": 52.0850},
            {"type": "node", "id": 2, "lon": 5.1101, "lat": 52.0850},
            {"type": "node", "id": 3, "lon": 5.1101, "lat": 52.0851},
            {"type": "way", "id": 10, "nodes": [1, 2, 3, 1],
             "tags": {"building": "church", "ref:bag": "344100000000001"}},
            {"type": "way", "id": 11, "nodes": [1, 2, 3, 1],
             "tags": {"building": "house", "ref:bag": "344100000000002"}},
            {"type": "way", "id": 12, "nodes": [1, 2, 3, 1], "tags": {"building": "church"}},
            {"type": "way", "id": 13, "nodes": [1, 2, 3, 1],
             "tags": {"building": "house", "ref:bag": "344100000000003", "name": "Huize Welgelegen"}},
        ]
        data = parse_elements(elements)
        self.assertEqual([w.id for w in data.buildings], [10, 13], "a name says something")

    def test_osm_keeps_what_a_building_and_its_parts_are_clad_in(self):
        """Utrecht Centraal, and the Bruggebouw over Hoog Catharijne as a
        building:part, are mapped as glass; a part that says nothing of what
        it is made of is the registers' business."""
        from src.osm_ways import parse_elements

        elements = [
            {"type": "node", "id": 1, "lon": 5.1100, "lat": 52.0850},
            {"type": "node", "id": 2, "lon": 5.1101, "lat": 52.0850},
            {"type": "node", "id": 3, "lon": 5.1101, "lat": 52.0851},
            {"type": "way", "id": 20, "nodes": [1, 2, 3, 1],
             "tags": {"building": "train_station", "building:material": "glass", "name": "Utrecht Centraal"}},
            {"type": "way", "id": 21, "nodes": [1, 2, 3, 1],
             "tags": {"building:part": "retail", "building:material": "glass"}},
            {"type": "way", "id": 22, "nodes": [1, 2, 3, 1], "tags": {"building:part": "yes"}},
            {"type": "way", "id": 23, "nodes": [1, 2, 3, 1], "tags": {"building:material": "glass"}},
        ]
        data = parse_elements(elements)
        self.assertEqual(sorted(w.id for w in data.clad), [20, 21])
        self.assertEqual(data.clad[0].tags["building:material"], "glass")

    def test_buildings_with_nothing_in_them_are_sheds_garages_and_barns(self):
        from src.buildings import (
            ARCH_BARN, ARCH_CHURCH, ARCH_GARAGES, ARCH_HALL, ARCH_HOUSE, ARCH_OUTBUILDING,
            ARCH_SCHOOL, classify_archetype, kind_label,
        )

        def unitless(building):
            building.function, building.units = 11, 0
            return building

        shed = unitless(self._building("shed", 0, 0, 3, 4, height=2.6, year=1990, floors=1))
        self.assertEqual(classify_archetype(shed), ARCH_OUTBUILDING)
        garages = unitless(self._building("garages", 0, 0, 20, 5.5, height=2.8, year=1970, floors=1))
        self.assertEqual(classify_archetype(garages), ARCH_GARAGES)
        barn = unitless(self._building("barn", 0, 0, 40, 15, height=9.0, year=1960, floors=1))
        self.assertEqual(classify_archetype(barn), ARCH_BARN)
        barn.archetype = ARCH_BARN
        self.assertEqual(kind_label(barn), "schuur of stal")
        # The same small building with a home in it is a house.
        house = self._building("house", 0, 0, 3, 4, height=2.6, year=1990, floors=1)
        house.function, house.units = 0, 1
        self.assertEqual(classify_archetype(house), ARCH_HOUSE)
        school = self._building("school", 0, 0, 40, 20, height=9.0, year=1970, floors=2)
        school.function = 6
        self.assertEqual(classify_archetype(school), ARCH_SCHOOL)
        gym = self._building("gym", 0, 0, 40, 25, height=8.0, year=1980, floors=1)
        gym.function = 8
        self.assertEqual(classify_archetype(gym), ARCH_HALL)
        # What a register says outranks the BAG: a church with no unit in it.
        chapel = unitless(self._building("chapel", 0, 0, 10, 8, height=8.0, year=1900, floors=1))
        chapel.kind = "church"
        self.assertEqual(classify_archetype(chapel), ARCH_CHURCH)
        # A listed building with nothing in it is a gate or a tower, not a shed.
        gate = unitless(self._building("gate", 0, 0, 6, 8, height=4.5, year=1600, floors=1))
        gate.monument = 36000
        self.assertNotEqual(classify_archetype(gate), ARCH_OUTBUILDING)

    def test_an_old_house_keeps_its_wall_whatever_it_is_used_for(self):
        """OpenStreetMap tags medieval houses round the Neude building=industrial
        and the university's old houses on the Drift building=university."""
        from src.buildings import (
            ARCH_INDUSTRIAL, ARCH_RETAIL, ARCH_SCHOOL, classify_archetype,
        )

        house = self._building("house", 0, 0, 8, 12, height=13.0, year=1650, floors=4)
        house.function, house.kind = 1, "industrial"
        self.assertEqual(classify_archetype(house), ARCH_RETAIL)
        college = self._building("college", 0, 0, 8, 12, height=13.0, year=1700, floors=4)
        college.function, college.kind = 6, "school"
        self.assertNotEqual(classify_archetype(college), ARCH_SCHOOL)
        # A listed school of 1956 is listed for the way it looks.
        listed = self._building("listed", 0, 0, 40, 12, height=12.0, year=1956, floors=3)
        listed.function, listed.kind, listed.monument = 6, "school", 36151
        self.assertNotEqual(classify_archetype(listed), ARCH_SCHOOL)
        # New, they are what they say.
        shed = self._building("shed", 0, 0, 30, 20, height=8.0, year=1985, floors=1)
        shed.kind = "industrial"
        self.assertEqual(classify_archetype(shed), ARCH_INDUSTRIAL)
        school = self._building("school", 0, 0, 40, 12, height=10.0, year=1975, floors=3)
        school.kind = "school"
        self.assertEqual(classify_archetype(school), ARCH_SCHOOL)

    def test_a_hall_by_its_tag_is_shops_where_the_bag_has_shops_in_it(self):
        """Vredenburg 15 (pand 9692), 1954, 30 m: OpenStreetMap's BAG import
        of 2014 says warehouse, the BAG now says shops. A tag for a hall gives
        way to people inside; a garage box filed under its house does not,
        and a works with a works' use stays a works."""
        from src.buildings import ARCH_INDUSTRIAL, ARCH_RETAIL, classify_archetype
        from src.kinds import kind_under_use
        from src.usage import FUNCTION_HOME, FUNCTION_INDUSTRY, FUNCTION_RETAIL

        block = self._building("NL.IMBAG.Pand.0344100000009692", 0, 0, 20, 30, height=29.6,
                               year=1954, floors=10)
        block.function, block.kind = FUNCTION_RETAIL, kind_under_use("industrial", FUNCTION_RETAIL)
        self.assertEqual(block.kind, "")
        self.assertEqual(classify_archetype(block), ARCH_RETAIL)
        works = self._building("works", 0, 0, 30, 20, height=12.0, year=1985, floors=2)
        works.function, works.kind = FUNCTION_INDUSTRY, kind_under_use("industrial", FUNCTION_INDUSTRY)
        self.assertEqual(classify_archetype(works), ARCH_INDUSTRIAL)
        self.assertEqual(kind_under_use("garages", FUNCTION_HOME), "garages")
        self.assertEqual(kind_under_use("industrial", None), "industrial")

    def test_a_canopy_is_a_roof_on_posts(self):
        from src.buildings import CANOPY_FASCIA_M, open_canopy

        canopy = self._box_building("canopy", 0, 0, 20, 12, 5.0)
        canopy.kind = "fuel_canopy"
        self.assertTrue(open_canopy(canopy))
        walls = canopy.wall_tris
        cut = 5.0 - CANOPY_FASCIA_M
        low = walls[(walls[:, :, 2] < cut - 1e-6).any(axis=1)]
        self.assertGreater(len(low), 0, "nothing holds it up")
        # Below the fascia there are only posts, standing inside the outline.
        self.assertTrue((low[:, :, 0] > 0.5).all() and (low[:, :, 0] < 19.5).all())
        self.assertTrue((low[:, :, 1] > 0.5).all() and (low[:, :, 1] < 11.5).all())
        # The soffit faces down, so it is seen from under the canopy.
        flat = walls[(np.abs(walls[:, :, 2] - cut) < 1e-6).all(axis=1)]
        normals = np.cross(flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0])
        self.assertTrue(len(flat) and (normals[:, 2] < 0).all())

    @staticmethod
    def _built(buildings, roads=None):
        """The walls as cut and the parts standing on them."""
        from src.facades.parts import build_parts
        from src.facades.walls import cut_walls, plan_walls
        from src.photo_coverage import _SegmentIndex, mark_exposed, wall_faces

        faces = wall_faces(buildings)
        mark_exposed(faces, _SegmentIndex(faces))
        plan = plan_walls(buildings, faces, roads=roads)
        walls = cut_walls(buildings, plan)
        return walls, build_parts(buildings, plan, walls, faces)

    def test_a_shed_gets_one_boarded_door_facing_the_road(self):
        """A garden shed's door is an opening like every door, in the wall
        that looks at the road, its leaf boarded in the shed's own cladding:
        not a house door, and no windows."""
        from src.buildings import ARCH_HOUSE, ARCH_OUTBUILDING, BuildingSet
        from src.doors import road_index
        from src.facades.parts import PART_KINDS
        from src.osm_ways import OsmData, OsmWay

        shed = self._box_building("shed", 0, 0, 4, 3, 2.5)
        shed.archetype = ARCH_OUTBUILDING
        road = OsmWay(1, np.array([[-50.0, -10.0], [50.0, -10.0]]), (1, 2), {"highway": "residential"})
        roads = road_index(OsmData(ways=[road]))
        walls, parts = self._built(BuildingSet(buildings=[shed]), roads)
        self.assertEqual([r.kind for r in walls.openings], ["door"])
        door = walls.openings[0]
        np.testing.assert_allclose(door.inward, [0.0, 1.0, 0.0])  # the south wall
        self.assertAlmostEqual(float(door.origin[0] + door.width / 2), 2.0, places=6)
        self.assertAlmostEqual(door.width, 0.9, places=6)
        self.assertAlmostEqual(door.height, 2.0, places=6)
        leaf = parts.kind == PART_KINDS.index("leaf")
        self.assertTrue(leaf.any())
        self.assertEqual({walls.materials[m].row for m in parts.material[leaf]}, {"Gevel_Hout"})

        # A house against the south wall: the door goes on another one.
        house = self._box_building("house", 0, -8, 4, 0, 8.0)
        house.archetype = ARCH_HOUSE
        walls, _parts = self._built(BuildingSet(buildings=[shed, house]), roads)
        doors = [r for r in walls.openings if r.building == 0]
        self.assertEqual([r.kind for r in doors], ["door"])
        self.assertFalse(np.allclose(doors[0].inward, [0.0, 1.0, 0.0]))

    def test_a_barn_door_is_two_leaves_in_a_gable(self):
        from src.buildings import ARCH_BARN, Building, BuildingSet
        from src.facades.parts import PART_KINDS

        # A barn 30 by 12 m, its eaves at 4.5 m, its ridge along x at 8 m.
        ring, eave, ridge = [(0, 0), (30, 0), (30, 12), (0, 12)], 4.5, 8.0
        walls = []
        for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
            a, b, up = np.array([ax, ay, 0.0]), np.array([bx, by, 0.0]), np.array([0, 0, eave])
            walls += [[a, b, b + up], [a, b + up, a + up]]
            if ax == bx:  # a gable end
                walls.append([a + up, b + up, [ax, 6.0, ridge]])
        roof = [[[0, 0, eave], [30, 0, eave], [30, 6, ridge]], [[0, 0, eave], [30, 6, ridge], [0, 6, ridge]],
                [[0, 6, ridge], [30, 6, ridge], [30, 12, eave]], [[0, 6, ridge], [30, 12, eave], [0, 12, eave]]]
        barn = Building("barn", np.array(walls, dtype=float), np.array(roof, dtype=float), 0.0, ridge, 1,
                        wall_top_nap=eave, build_year=1930, footprint_m2=360.0)
        barn.archetype = ARCH_BARN
        cut, parts = self._built(BuildingSet(buildings=[barn]))
        doors = [r for r in cut.openings if r.kind == "door"]
        self.assertEqual(len(doors), 1)
        door = doors[0]
        self.assertAlmostEqual(abs(float(door.inward[0])), 1.0, msg="not in a gable end")
        self.assertAlmostEqual(door.width, 3.2, places=6)
        self.assertAlmostEqual(door.height, 3.6, places=6)
        # Two leaves: a meeting stile down the door's middle.
        leaf = parts.tris[parts.kind == PART_KINDS.index("leaf")]
        middle = door.origin + door.along * door.width / 2
        along = (leaf.reshape(-1, 3) - middle) @ door.along
        self.assertTrue((np.abs(along) < 0.031).any())
        # A gutter along each eave, none on the gables.
        gutter = parts.tris[parts.kind == PART_KINDS.index("gutter")]
        self.assertEqual(len(gutter), 20)
        self.assertTrue((np.abs(gutter[:, :, 2] - eave) < 0.2).all())

    def test_a_cafe_with_seats_outside_gets_a_terrace(self):
        import shapely

        from src.furniture import KIND_TERRACE, Footprints, terraces
        from src.osm_ways import OsmData, OsmNode

        footprints = Footprints(polygons=[shapely.box(0, 0, 10, 10)])
        osm = OsmData(nodes=[
            OsmNode(1, (5.0, 1.0), {"amenity": "cafe", "outdoor_seating": "yes"}),
            OsmNode(2, (5.0, 9.0), {"amenity": "restaurant"}),  # seats inside only
            OsmNode(3, (5.0, 5.0), {"amenity": "bench", "outdoor_seating": "yes"}),
        ])
        found = terraces(osm, footprints, BBox(-20, -20, 30, 30))
        self.assertEqual(len(found), 1)
        item = found[0]
        self.assertEqual(item.kind, KIND_TERRACE)
        self.assertAlmostEqual(item.x, 5.0, places=6)
        self.assertAlmostEqual(item.y, -2.4, places=6)
        # The tables run along the front.
        np.testing.assert_allclose([np.cos(item.spin), np.sin(item.spin)], [1.0, 0.0], atol=1e-9)
