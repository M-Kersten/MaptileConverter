"""Tests for src/facades/: walls cut along their openings on table materials,
and pitched roofs on tiles chosen by the colour of their photo."""

import unittest
from collections import Counter

import numpy as np

from src.buildings import (
    ARCH_HOUSE, ARCH_INDUSTRIAL, ARCH_OFFICE, ARCH_RETAIL, Building, BuildingSet,
)
from src.facades.materials import WallMaterial, merge_tints, roof_row, row_of, wall_material
from src.facades.walls import (
    ROLE_PANEL, ROLE_REVEAL, ROLE_WALL, WallPlan, cut_openings, cut_walls, plan_walls,
)
from src.materials import material


def _wall(x0, x1, z1, y=0.0):
    """A wall along +x facing -y (south), two triangles wound outward."""
    a, b = [x0, y, 0.0], [x1, y, 0.0]
    c, d = [x1, y, z1], [x0, y, z1]
    return np.array([[a, b, c], [a, c, d]], dtype=float)


def _box(identifier, x0, y0, x1, y1, height, **kw):
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    walls = []
    for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
        a, b = np.array([ax, ay, 0.0]), np.array([bx, by, 0.0])
        walls += [[a, b, b + [0, 0, height]], [a, b + [0, 0, height], a + [0, 0, height]]]
    roof = [[[x0, y0, height], [x1, y0, height], [x1, y1, height]],
            [[x0, y0, height], [x1, y1, height], [x0, y1, height]]]
    b = Building(identifier, np.array(walls), np.array(roof), 0.0, height, kw.pop("floors", 3),
                 wall_top_nap=height, footprint_m2=(x1 - x0) * (y1 - y0), **kw)
    return b


def _area(tris):
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)


def _faces(buildings):
    from src.photo_coverage import _SegmentIndex, mark_exposed, wall_faces

    faces = wall_faces(buildings)
    mark_exposed(faces, _SegmentIndex(faces))
    return faces


class TestCut(unittest.TestCase):
    def test_a_wall_with_its_openings_cut_out_stays_whole_and_closed(self):
        """Every piece wound as its wall, the area kept, each opening exactly
        its rectangle, and every edge inside the wall shared by exactly two
        pieces: no hole, no T-junction, and nothing added to the outline."""
        wall = _wall(0.0, 6.0, 9.0)
        rects = [(1.0, 2.2, 3.9, 5.5), (3.8, 5.0, 3.9, 5.5), (2.5, 3.5, 0.0, 2.3)]
        pieces, inside = cut_openings(wall, (1.0, 0.0), rects)
        self.assertAlmostEqual(float(_area(pieces).sum()), 54.0, places=9)
        for k, (s0, s1, z0, z1) in enumerate(rects):
            self.assertAlmostEqual(float(_area(pieces[inside == k]).sum()), (s1 - s0) * (z1 - z0), places=9)
        normal = np.cross(pieces[:, 1] - pieces[:, 0], pieces[:, 2] - pieces[:, 0])
        self.assertTrue((normal[:, 1] < 0).all(), "a piece turned round")
        edges = Counter()
        for tri in np.round(pieces, 6):
            for i in range(3):
                edges[tuple(sorted((tuple(tri[i]), tuple(tri[(i + 1) % 3]))))] += 1
        corners = {(0.0, 0.0), (6.0, 0.0), (6.0, 9.0), (0.0, 9.0), (2.5, 0.0), (3.5, 0.0)}
        for (p, q), n in edges.items():
            rim = (p[0] == q[0] and p[0] in (0.0, 6.0)) or (p[2] == q[2] and p[2] in (0.0, 9.0))
            self.assertEqual(n, 1 if rim else 2, f"edge {p} {q}")
        # The outline keeps its corners; only the door, which stands on it, adds two.
        rim_points = {(p[0], p[2]) for tri in np.round(pieces, 6) for p in tri
                      if p[0] in (0.0, 6.0) or p[2] in (0.0, 9.0)}
        self.assertEqual(rim_points, corners)

    def test_the_wall_wears_its_material_at_true_size(self):
        """UVs in metres along the wall and up, over the photograph's size."""
        house = _box("a", 0, 0, 10, 8, 9.0)
        house.wall_tris = house.wall_tris[:2]
        plan = WallPlan(building_material=[WallMaterial("Gevel_Baksteen_Rood", None)])
        mesh = cut_walls(BuildingSet([house]), plan)
        size = material("Gevel_Baksteen_Rood").size_m
        corners, uv = mesh.tris.reshape(-1, 3), mesh.uv.reshape(-1, 2).astype(float)
        i, j = np.argmin(corners[:, 0] + corners[:, 2]), np.argmax(corners[:, 0] + corners[:, 2])
        np.testing.assert_allclose(uv[j] - uv[i], [10.0 / size, 9.0 / size], atol=1e-4)


class TestPlan(unittest.TestCase):
    def test_openings_by_kind_and_none_on_a_party_wall(self):
        """A house front gets windows and a door, a shed roller doors and no
        windows, an office its bands; the wall two houses share gets nothing."""
        left = _box("NL.IMBAG.Pand.1", 0, 0, 6, 9, 9.0, build_year=1930, function=0)
        right = _box("NL.IMBAG.Pand.2", 6, 0, 12, 9, 9.0, build_year=1930, function=0)
        shed = _box("NL.IMBAG.Pand.3", 40, 0, 70, 20, 8.0, build_year=1990, function=3)
        office = _box("NL.IMBAG.Pand.4", 100, 0, 120, 12, 7.0, build_year=1984, function=2, floors=2)
        left.archetype = right.archetype = ARCH_HOUSE
        shed.archetype, office.archetype = ARCH_INDUSTRIAL, ARCH_OFFICE
        buildings = BuildingSet([left, right, shed, office])
        faces = _faces(buildings)
        plan = plan_walls(buildings, faces)
        kinds = {}
        for (face, layout, _era) in plan.layouts.values():
            kinds.setdefault(face.building, []).extend(o.kind for o in layout.openings)
            self.assertTrue(face.exposed)
        party = [f for f in faces if f.building == 0 and np.allclose(f.normal, [1, 0])]
        self.assertTrue(party and not party[0].exposed)
        self.assertNotIn(tuple(party[0].key), plan.layouts)
        self.assertIn("door", kinds[0])
        self.assertIn("window", kinds[0])
        self.assertIn("roller", kinds[2])
        self.assertNotIn("window", kinds[2])
        self.assertIn("band", kinds[3])
        self.assertEqual(plan.building_material[2].row, "Gevel_Staalplaat")
        # Each opening is built whole: its panel exactly its rectangle.
        mesh = cut_walls(buildings, plan)
        area = _area(mesh.tris)
        self.assertEqual(len(mesh.openings), sum(len(l.openings) for _, l, _ in plan.layouts.values()))
        for k, recess in enumerate(mesh.openings):
            panel = (mesh.opening_id == k) & (mesh.role == ROLE_PANEL)
            self.assertAlmostEqual(float(area[panel].sum()), recess.width * recess.height, places=6)

    def test_the_walls_inside_a_glass_outline_are_glass(self):
        """Mapped as glass (`osm_ways.OsmData.clad`), a wall is a curtain of
        glass whatever its building's era; the shop beside it keeps its
        windows."""
        import shapely

        tower = _box("NL.IMBAG.Pand.5", 0, 0, 20, 20, 40.0, build_year=1977, function=1, floors=12)
        shop = _box("NL.IMBAG.Pand.6", 50, 0, 70, 20, 12.0, build_year=1977, function=1, floors=3)
        tower.archetype = shop.archetype = ARCH_RETAIL
        buildings = BuildingSet([tower, shop])
        plan = plan_walls(buildings, _faces(buildings), glass=shapely.box(-1, -1, 21, 21))
        kinds = {}
        for face, layout, _era in plan.layouts.values():
            kinds.setdefault(face.building, set()).update(o.kind for o in layout.openings)
        self.assertEqual(kinds[0], {"glass"})
        self.assertNotIn("glass", kinds[1])

    def test_a_wall_of_glass_high_over_a_road_is_glass_where_the_wall_is(self):
        """The Bruggebouw spans the road: its wall starts 8 m over the
        ground. Its glass is on that wall, not from the road up."""
        from src.buildings import ARCH_GLASSHOUSE
        from src.facades.layouts import kind_layout

        out = kind_layout(ARCH_GLASSHOUSE, face=0, width_m=30.0, z_min=8.0, z_max=20.0,
                          ground_z=0.0, eave_z=20.0, year=1975, entrance=False, at_ground=False)
        z0, z1 = min(o.z0 for o in out.openings), max(o.z1 for o in out.openings)
        self.assertGreaterEqual(z0, 8.0)
        self.assertLessEqual(z1, 20.0)
        self.assertGreater(z1 - z0, 11.0)

    def test_a_neighbour_closes_only_the_glass_panels_it_stands_before(self):
        """A low block 0.3 m off the foot of a tower's glass wall: the panels
        behind it go, the rest of the wall stays glass."""
        import shapely

        tower = _box("NL.IMBAG.Pand.5", 0, 0, 20, 20, 40.0, build_year=1977, function=1, floors=12)
        block = _box("NL.IMBAG.Pand.6", 20.3, 0, 30, 6, 10.0, build_year=1977, function=1, floors=3)
        tower.archetype = block.archetype = ARCH_RETAIL
        buildings = BuildingSet([tower, block])
        faces = _faces(buildings)
        plan = plan_walls(buildings, faces, glass=shapely.box(-1, -1, 20.1, 21))
        east = [l for f, l, _ in plan.layouts.values()
                if f.building == 0 and f.normal[0] > 0.9 and f.z_max > 30.0]
        self.assertTrue(east)
        panels = [o for layout in east for o in layout.openings]
        self.assertTrue(panels and {o.kind for o in panels} == {"glass"})
        self.assertGreater(len(panels), 30)  # most of a 20 by 40 m wall still glass
        start = min(f.start[1] for f, _l, _ in plan.layouts.values() if f.building == 0 and f.normal[0] > 0.9)
        behind = [o for o in panels if start + o.x0 < 6.0 and o.z0 < 10.0]
        self.assertEqual(behind, [])

    def test_a_wind_turbine_gets_no_windows(self):
        from src.buildings import assign_archetypes

        mast = _box("NL.IMBAG.Pand.0879100000024198", 0, 0, 4, 4, 136.0, build_year=2023,
                    storeys_known=False)
        buildings = BuildingSet([mast])
        assign_archetypes(buildings)
        plan = plan_walls(buildings, _faces(buildings))
        self.assertEqual(plan.layouts, {})
        self.assertEqual(plan.counts["openings"], 0)


def _edges(tris):
    """Undirected edges of a triangle soup, rounded, with how often each is used."""
    out = Counter()
    for tri in np.round(tris, 6):
        for i in range(3):
            out[tuple(sorted((tuple(tri[i]), tuple(tri[(i + 1) % 3]))))] += 1
    return out


def _normals(tris):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return n / np.linalg.norm(n, axis=1)[:, None]


class TestOpenings(unittest.TestCase):
    """Openings as geometry on made-up walls: each set back by a reveal of
    four faces, a panel closing it, the building still closed."""

    def _house(self, **kw):
        # A detached house of three storeys, 1930, its front to the south.
        house = _box("NL.IMBAG.Pand.1", 0, 0, 10.2, 8, 9.0, build_year=1930, function=0, **kw)
        house.archetype = ARCH_HOUSE
        return BuildingSet([house])

    def test_storeys_and_bays_as_the_era_lays_them_out(self):
        """A 1930 house 10.2 m wide and 9 m to its eaves with three storeys:
        four bays of the era's 2.4 m on each long wall, a row of windows a
        storey; on its way in, a door every other bay of the ground storey,
        as a row of houses has them; every opening built."""
        buildings = self._house()
        plan = plan_walls(buildings, _faces(buildings))
        mesh = cut_walls(buildings, plan)
        walls = {}
        for r in mesh.openings:
            walls.setdefault(tuple(np.round(r.inward, 6)), []).append(r)
        long = [w for d, w in walls.items() if abs(d[1]) == 1.0]
        self.assertEqual(len(long), 2)
        for openings in long:
            # Three storeys of four bays: the ground storey's doors and windows together.
            rows = Counter(round(r.origin[2], 2) if r.origin[2] > 2.0 else 0.0 for r in openings)
            self.assertEqual(sorted(rows.values()), [4, 4, 4], rows)
        doors = [r for r in mesh.openings if r.kind == "door"]
        self.assertEqual(len(doors), 2)
        self.assertEqual(len({tuple(r.inward) for r in doors}), 1, "doors on more than one wall")
        self.assertEqual(mesh.dropped, {})

    def test_the_building_stays_closed_and_faces_out(self):
        """Every edge of walls and roof together is used twice, but along the
        walls' foot, where the building has no floor; every wall and panel
        faces out of the building, every reveal into its opening, the panel
        its depth behind the wall."""
        buildings = self._house()
        plan = plan_walls(buildings, _faces(buildings))
        mesh = cut_walls(buildings, plan)
        self.assertGreater(len(mesh.openings), 20)
        tris = np.concatenate([mesh.tris, buildings.buildings[0].roof_tris])
        for (p, q), n in _edges(tris).items():
            at_foot = p[2] < 1e-6 and q[2] < 1e-6
            self.assertIn(n, (1, 2) if at_foot else (2,), f"edge {p} {q}")
        normal = _normals(mesh.tris)
        centre = np.array([5.1, 4.0])
        out = mesh.tris.mean(axis=1)[:, :2] - centre
        facing = (normal[:, :2] * out).sum(axis=1)
        flat = mesh.role != ROLE_REVEAL
        self.assertTrue((facing[flat] > 0).all(), "a wall or panel faces in")
        for k, recess in enumerate(mesh.openings):
            mine = mesh.opening_id == k
            reveal = mine & (mesh.role == ROLE_REVEAL)
            panel = mine & (mesh.role == ROLE_PANEL)
            # Four sides: each reveal faces the opening's middle line.
            axis = recess.origin + recess.along * recess.width / 2 + [0, 0, recess.height / 2]
            to_axis = axis - mesh.tris[reveal].mean(axis=1)
            to_axis -= recess.inward * (to_axis @ recess.inward)[:, None]
            self.assertTrue(((normal[reveal] * to_axis).sum(axis=1) > 0).all(), recess.kind)
            sides = {tuple(np.round(n, 3)) for n in normal[reveal]}
            self.assertEqual(len(sides), 4, recess.kind)
            depth = (mesh.tris[panel].reshape(-1, 3) - recess.origin) @ recess.inward
            np.testing.assert_allclose(depth, recess.depth, atol=1e-9)
        # The door, sunk deeper than the windows, stands on the wall's foot.
        door = next(r for r in mesh.openings if r.kind == "door")
        self.assertAlmostEqual(door.origin[2], 0.0)
        self.assertGreater(door.depth, max(r.depth for r in mesh.openings if r.kind == "window"))

    def test_a_blind_wall_and_the_part_of_a_wall_against_a_neighbour_get_nothing(self):
        """The wall two houses share gets no opening; nor does the part of a
        long front that a lower neighbour's wall stands a foot in front of."""
        long = _box("NL.IMBAG.Pand.1", 0, 0, 20, 8, 9.0, build_year=1930, function=0)
        # A shed standing 0.3 m off the long front's left half, 4 m high.
        shed = _box("NL.IMBAG.Pand.2", 0, -6.3, 9, -0.3, 4.0, build_year=1930, function=0, floors=1)
        long.archetype = shed.archetype = ARCH_HOUSE
        buildings = BuildingSet([long, shed])
        faces = _faces(buildings)
        plan = plan_walls(buildings, faces)
        mesh = cut_walls(buildings, plan)
        front = [r for r in mesh.openings if r.building == 0 and np.allclose(r.inward, [0, 1, 0])]
        self.assertTrue(front)
        for r in front:  # nothing looks out at the shed's wall; over its roof, yes
            low_left = r.origin[0] < 9.0 and r.origin[2] + 0.25 < 4.0
            self.assertFalse(low_left, f"{r.kind} at {r.origin} faces the shed's wall")
        self.assertGreater(plan.counts["blind_dropped"], 0)
        from src.checks.facades import blind_openings

        self.assertEqual(blind_openings(mesh, faces), [])

    def test_a_shop_front_reads_as_one(self):
        """Glass in bays over a stall riser, a door that the glass gives way
        to, and the sign board across the front over both, none touching."""
        from src.facade_layout import BULKHEAD_M

        from src.doors import road_index
        from src.osm_ways import OsmData, OsmWay

        shop = _box("NL.IMBAG.Pand.1", 0, 0, 9.6, 10, 12.0, build_year=1900, function=1, floors=4)
        shop.archetype = ARCH_RETAIL
        buildings = BuildingSet([shop])
        street = OsmWay(1, np.array([[-20.0, -6.0], [30.0, -6.0]]), (1, 2), {"highway": "pedestrian"})
        plan = plan_walls(buildings, _faces(buildings), roads=road_index(OsmData(ways=[street])))
        mesh = cut_walls(buildings, plan)
        front = [r for r in mesh.openings if np.allclose(r.inward, [0, 1, 0])]
        kinds = Counter(r.kind for r in front)
        self.assertGreaterEqual(kinds["shop"], 3)
        self.assertEqual(kinds["door"], 1)
        self.assertEqual(kinds["fascia"], 1)
        door = next(r for r in front if r.kind == "door")
        fascia = next(r for r in front if r.kind == "fascia")
        glass = [r for r in front if r.kind == "shop"]
        self.assertTrue(all(abs(g.origin[2] - BULKHEAD_M) < 1e-9 for g in glass))
        self.assertAlmostEqual(door.origin[2], 0.0)
        top = max(g.origin[2] + g.height for g in glass)
        self.assertGreater(fascia.origin[2], top)
        span = (min(g.origin[0] for g in glass), max(g.origin[0] + g.width for g in glass))
        self.assertLessEqual(fascia.origin[0], span[0] + 1e-9)
        self.assertGreaterEqual(fascia.origin[0] + fascia.width, span[1] - 1e-9)
        for g in glass:  # the glass stands clear of the door
            self.assertTrue(g.origin[0] + g.width < door.origin[0] or g.origin[0] > door.origin[0] + door.width)
        self.assertEqual(plan.building_material[0].row, mesh.materials[0].row)
        self.assertIn("Pui_Bord", {m.row for m in mesh.materials})

    def test_a_window_under_a_gable_slope_is_lowered_or_left_out(self):
        """An opening the wall's outline would cut is lowered under it by a
        third at most, or not built; none touches the outline."""
        from src.facades.reveals import CLEAR_M, outline, within

        # A gable end 6 m wide, 6 m to its eaves, 9 m to the ridge.
        a, b, c, d, e = [0, 0, 0], [6, 0, 0], [6, 0, 6], [3, 0, 9], [0, 0, 6]
        wall = np.array([[a, b, c], [a, c, e], [e, c, d]], dtype=float)
        shapes = outline(wall, (1.0, 0.0))
        normal = (0.0, -1.0)
        fits = within(shapes, wall, (1, 0), normal, (2.5, 3.5, 3.0, 5.0), at_foot=False)
        self.assertEqual(fits, (2.5, 3.5, 3.0, 5.0))
        # Up into the slope: its head comes down below the slope, by less than a third.
        lowered = within(shapes, wall, (1, 0), normal, (3.6, 4.6, 5.5, 7.8), at_foot=False)
        self.assertIsNotNone(lowered)
        top = 9.0 - (4.6 - 3.0)  # the slope over the window's right edge
        self.assertLess(lowered[3], top - CLEAR_M)
        self.assertGreater(lowered[3], top - 2 * CLEAR_M)
        self.assertEqual(lowered[:3], (3.6, 4.6, 5.5))
        # Most of it over the slope: not built.
        self.assertIsNone(within(shapes, wall, (1, 0), normal, (4.6, 5.8, 7.0, 9.0), at_foot=False))

    def test_a_gable_end_has_its_storeys_under_its_shoulders_and_attic_windows_over_them(self):
        """The storeys of a gable end run to its shoulders, as its side walls'
        do to their eaves, with its attic windows over them: nothing for the
        slope to cut."""
        from src.buildings import Building

        ring, eave, ridge = [(0, 0), (8, 0), (8, 10), (0, 10)], 6.0, 10.0
        walls = []
        for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
            a, b, up = np.array([ax, ay, 0.0]), np.array([bx, by, 0.0]), np.array([0, 0, eave])
            walls += [[a, b, b + up], [a, b + up, a + up]]
            if ay == by:  # the gable ends face south and north
                walls.append([a + up, b + up, [4.0, ay, ridge]])
        roof = [[[0, 0, eave], [4, 0, ridge], [4, 10, ridge]], [[0, 0, eave], [4, 10, ridge], [0, 10, eave]],
                [[4, 0, ridge], [8, 0, eave], [8, 10, eave]], [[4, 0, ridge], [8, 10, eave], [4, 10, ridge]]]
        house = Building("NL.IMBAG.Pand.1", np.array(walls, dtype=float), np.array(roof, dtype=float), 0.0,
                         ridge, 2, wall_top_nap=ridge, build_year=1930, function=0, footprint_m2=80.0)
        house.archetype = ARCH_HOUSE
        buildings = BuildingSet([house])
        plan = plan_walls(buildings, _faces(buildings))
        mesh = cut_walls(buildings, plan)
        self.assertEqual(mesh.dropped, {})
        gable = [r for r in mesh.openings if abs(r.inward[1]) == 1.0]
        self.assertTrue(any(r.origin[2] > eave for r in gable), "no attic window")
        self.assertTrue(all(r.origin[2] + r.height < eave or r.origin[2] > eave for r in gable))

    def test_a_tower_gets_a_door_slits_and_its_belfry_not_a_grid(self):
        from src.buildings import ARCH_MONUMENTAL

        tower = _box("NL.IMBAG.Pand.1", 0, 0, 9, 9, 60.0, build_year=1450, function=4,
                     storeys_known=False, floors=20)
        tower.archetype = ARCH_MONUMENTAL
        buildings = BuildingSet([tower])
        plan = plan_walls(buildings, _faces(buildings))
        mesh = cut_walls(buildings, plan)
        kinds = Counter(r.kind for r in mesh.openings)
        self.assertEqual(kinds["door"], 1)
        self.assertEqual(kinds["arched"], 8)  # two belfry openings a side, near the top
        self.assertLessEqual(kinds["lancet"], 4 * 7)  # one slit every 7 m up one line
        self.assertTrue(all(r.origin[2] > 50.0 for r in mesh.openings if r.kind == "arched"))
        self.assertNotIn("window", kinds)

    def test_a_narrow_face_holds_one_window_a_storey_and_a_pier_none(self):
        from src.facade_layout import layout_from_data

        wing = layout_from_data(face=0, width_m=1.7, z_min=0.0, z_max=9.0, ground_z=0.0, eave_z=9.0,
                                function=0, year=1930, floors=3, entrance=False)
        self.assertEqual(Counter(round(o.x0, 3) for o in wing.openings).most_common(1)[0][1], 3)
        pier = layout_from_data(face=0, width_m=1.4, z_min=0.0, z_max=9.0, ground_z=0.0, eave_z=9.0,
                                function=0, year=1930, floors=3, entrance=False)
        self.assertEqual(pier.openings, [])

    def test_the_door_goes_to_the_street_and_starts_at_its_level(self):
        """Of a house's walls, the one looking at the street gets the door;
        where the street runs higher than the building's foot, as along a
        block over its car park, the ground storey starts at the street."""
        from src.doors import road_index
        from src.osm_ways import OsmData, OsmWay

        buildings = self._house()
        # A street 8 m north of the house: its back wall is the street side.
        road = OsmWay(1, np.array([[-20.0, 16.0], [30.0, 16.0]]), (1, 2), {"highway": "residential"})
        faces = _faces(buildings)
        plan = plan_walls(buildings, faces, roads=road_index(OsmData(ways=[road])),
                          ground_at=lambda x, y: np.where(np.asarray(y) > 8.0, 1.5, 0.0))
        mesh = cut_walls(buildings, plan)
        doors = [r for r in mesh.openings if r.kind == "door"]
        self.assertTrue(doors)
        self.assertTrue(all(np.allclose(r.inward, [0, -1, 0]) for r in doors), "a door off the street")
        self.assertTrue(all(abs(r.origin[2] - 1.5) < 1e-9 for r in doors))
        from src.stages.buildings import houses_with_street_side

        self.assertEqual(houses_with_street_side(plan, mesh, buildings, faces)["with_door"], 1)


class TestOpeningChecks(unittest.TestCase):
    def test_the_checks_fail_on_a_window_in_a_party_wall_and_a_house_without_its_door(self):
        from types import SimpleNamespace

        from src.checks.facades import check_openings
        from src.checks.report import CheckReport
        from src.doors import road_index
        from src.facades.reveals import Recess
        from src.osm_ways import OsmData, OsmWay

        left = _box("NL.IMBAG.Pand.1", 0, 0, 6, 9, 9.0, build_year=1930, function=0)
        right = _box("NL.IMBAG.Pand.2", 6, 0, 12, 9, 9.0, build_year=1930, function=0)
        left.archetype = right.archetype = ARCH_HOUSE
        buildings = BuildingSet([left, right])
        faces = _faces(buildings)
        street = OsmWay(1, np.array([[-20.0, -6.0], [30.0, -6.0]]), (1, 2), {"highway": "residential"})
        plan = plan_walls(buildings, faces, roads=road_index(OsmData(ways=[street])))
        mesh = cut_walls(buildings, plan)
        from src.stages import Objects

        run = SimpleNamespace(objects=Objects(walls=mesh, wall_plan=plan, wall_faces=faces, buildings=buildings))

        def outcome():
            report = CheckReport()
            check_openings(report, run)
            return {c.name: c.passed for c in report.checks}

        self.assertEqual(outcome(), {"openings_on_open_walls": True,
                                     "doors_on_houses_with_a_street_side": True})
        party = next(f for f in faces if f.building == 0 and np.allclose(f.normal, [1, 0]))
        window = mesh.openings[0]
        mesh.openings.append(Recess(
            key=tuple(party.key), opening=window.opening, face=party, layout=window.layout, era="interbellum",
            building=0, depth=0.1, origin=np.array([6.0, 4.0, 4.0]), along=np.array([0.0, 1.0, 0.0]),
            inward=np.array([-1.0, 0.0, 0.0]), width=1.0, height=1.5))
        mesh.openings[:] = [r for r in mesh.openings if not (r.building == 1 and r.kind == "door")]
        self.assertEqual(outcome(), {"openings_on_open_walls": False,
                                     "doors_on_houses_with_a_street_side": False})


class TestParts(unittest.TestCase):
    """What fills the openings and finishes the walls, on made-up walls."""

    def _built(self, year=1900, **kw):
        from src.doors import road_index
        from src.facades.parts import build_parts
        from src.osm_ways import OsmData, OsmWay

        house = _box("NL.IMBAG.Pand.1", 0, 0, 10.2, 8, 9.0, build_year=year, function=0)
        house.archetype = ARCH_HOUSE
        buildings = BuildingSet([house])
        faces = _faces(buildings)
        street = OsmWay(1, np.array([[-20.0, -6.0], [30.0, -6.0]]), (1, 2), {"highway": "residential"})
        plan = plan_walls(buildings, faces, roads=road_index(OsmData(ways=[street])))
        walls = cut_walls(buildings, plan)
        parts = build_parts(buildings, plan, walls, faces, **kw)
        return buildings, walls, parts

    @staticmethod
    def _local(recess, points):
        """Points in an opening's frame: along from its rim's left edge, out
        of the wall from its face, up from its foot."""
        d = np.asarray(points).reshape(-1, 3) - recess.origin
        return d @ recess.along, -(d @ recess.inward), d[:, 2]

    def test_a_tall_wall_of_glass_has_a_bar_at_every_storey(self):
        """A curtain wall 40 m high is not one pane: a panel to each storey,
        as on the station's hall, and the upright bars."""
        import shapely

        from src.facades.parts import PART_KINDS, build_parts

        tower = _box("NL.IMBAG.Pand.5", 0, 0, 20, 20, 40.0, build_year=1977, function=1, floors=12)
        tower.archetype = ARCH_RETAIL
        buildings = BuildingSet([tower])
        faces = _faces(buildings)
        plan = plan_walls(buildings, faces, glass=shapely.box(-1, -1, 21, 21))
        walls = cut_walls(buildings, plan)
        parts = build_parts(buildings, plan, walls, faces)
        glass = [k for k, r in enumerate(walls.openings) if r.kind == "glass"]
        first = walls.openings[glass[0]]
        wall = [k for k in glass if np.allclose(walls.openings[k].along, first.along)
                and abs(np.dot(walls.openings[k].origin - first.origin, walls.openings[k].inward)) < 1e-6]
        rows = {round(float(walls.openings[k].origin[2]), 1) for k in wall}
        self.assertGreaterEqual(len(rows), 9, "about one row of panels every storey")
        bars = parts.tris[np.isin(parts.opening, wall) & (parts.kind == PART_KINDS.index("bar"))]
        s, _e, _z = self._local(first, bars)
        self.assertGreater(len(np.unique(np.round(s))), 10, "uprights across 20 m")

    def test_each_part_sits_where_its_opening_is(self):
        """A frame round the panel, standing out of it but not out of the
        wall; the glass on the panel; a sill under the rim, standing out of
        the wall; a door's leaf just in front of its panel, inside its
        frame; a step where the street lies lower than the door's foot."""
        from src.facades.parts import FRAME_DEPTH_M, PART_KINDS

        kind = {name: i for i, name in enumerate(PART_KINDS)}
        _b, walls, parts = self._built(ground_at=lambda x, y: np.full(len(x), -0.3))
        windows = [k for k, r in enumerate(walls.openings) if r.kind == "window"]
        doors = [k for k, r in enumerate(walls.openings) if r.kind == "door"]
        self.assertTrue(windows and doors)
        for k in windows + doors:
            r = walls.openings[k]
            mine = parts.opening == k
            panel = (walls.opening_id == k) & (walls.role == ROLE_PANEL)
            self.assertEqual({walls.materials[m].row for m in walls.material[panel]}, {"Glas"})
            s, e, z = self._local(r, parts.tris[mine & (parts.kind == kind["frame"])])
            self.assertAlmostEqual(float(s.min()), 0.0, places=6)
            self.assertAlmostEqual(float(s.max()), r.width, places=6)
            self.assertAlmostEqual(float(z.max()), r.height, places=6)
            self.assertAlmostEqual(float(e.min()), -r.depth, places=6)
            self.assertLessEqual(float(e.max()), min(FRAME_DEPTH_M - r.depth, 0.0) + 1e-9)
            self.assertGreaterEqual(float(z.min()), -1e-9)
        for k in windows:
            r = walls.openings[k]
            s, e, z = self._local(r, parts.tris[(parts.opening == k) & (parts.kind == kind["sill"])])
            self.assertTrue(len(s))
            self.assertLess(float(z.max()), 0.02)  # under the rim
            self.assertLess(float(z.min()), -0.05)
            self.assertGreater(float(e.max()), 0.03)  # out of the wall
            self.assertLess(float(s.min()), 0.0)
            self.assertGreater(float(s.max()), r.width)
        for k in doors:
            r = walls.openings[k]
            mine = parts.opening == k
            s, e, z = self._local(r, parts.tris[mine & (parts.kind == kind["leaf"])])
            self.assertAlmostEqual(float(e.min()), -r.depth + 0.035, places=6)  # in the panel's plane
            self.assertLess(float(e.max()), -r.depth + 0.07)
            self.assertTrue((s > 0.0).all() and (s < r.width).all() and (z >= -1e-9).all())
            s, e, z = self._local(r, parts.tris[mine & (parts.kind == kind["step"])])
            self.assertAlmostEqual(float(z.max()), 0.0, places=6)
            self.assertGreater(float(e.max()), 0.25)
        self.assertNotIn(kind["step"], set(parts.kind[parts.opening < 0]))

    def test_parts_face_out(self):
        """No part faces into the wall it stands on, but a roof trim's back
        over the roof; a box made whole is closed and faces out."""
        from src.facades.materials import WallMaterial
        from src.facades.parts import ON_WALL, BACK, PART_KINDS, Boxes

        _b, walls, parts = self._built()
        normal = _normals(parts.tris)
        for k, r in enumerate(walls.openings):
            facing = normal[parts.opening == k] @ (-r.inward)
            self.assertTrue((facing > -1e-9).all(), r.kind)
        boxes = Boxes()
        f = boxes.frame([1.0, 2.0, 3.0], [0.6, 0.8, 0.0], [0.8, -0.6, 0.0])
        boxes.add(f, (0.0, 2.0), (-0.1, 0.3), (0.0, 1.0), ON_WALL | BACK, WallMaterial("Kozijn", None),
                  "trim", 0, 0.0)
        box = boxes.mesh(lambda m: 0)
        self.assertEqual(len(box.tris), 12)
        self.assertEqual(set(_edges(box.tris).values()), {2})
        centre = box.tris.reshape(-1, 3).mean(axis=0)
        self.assertTrue(((_normals(box.tris) * (box.tris.mean(axis=1) - centre)).sum(axis=1) > 0).all())
        self.assertEqual(box.counts, {"trim": 12})
        self.assertIn("trim", PART_KINDS)

    def test_the_roof_and_the_foot_are_finished(self):
        """A trim along every edge of a flat roof, out of the wall and over
        the roof; a plinth along the foot of every exposed wall, broken at
        the door."""
        from src.facades.parts import PART_KINDS

        buildings, walls, parts = self._built()
        trim = parts.tris[parts.kind == PART_KINDS.index("trim")]
        self.assertEqual(len(trim), 4 * 12)
        self.assertAlmostEqual(float(trim[:, :, 2].max()), 9.05, places=6)
        x, y = trim[:, :, 0], trim[:, :, 1]
        self.assertAlmostEqual(float(x.min()), -0.03, places=6)  # out of the wall, round the corner
        self.assertAlmostEqual(float(y.max()), 8.03, places=6)
        plinth = parts.tris[parts.kind == PART_KINDS.index("plinth")]
        self.assertTrue(len(plinth))
        self.assertAlmostEqual(float(plinth[:, :, 2].max()), 0.5, places=6)  # before 1920
        for door in (r for r in walls.openings if r.kind == "door"):
            s, e, z = self._local(door, plinth)
            near = (np.abs(e) < 0.03)
            self.assertFalse(((s > 0.01) & (s < door.width - 0.01) & near).any(), "a plinth across a door")
        # Where the street in front stands higher than the wall's foot, the
        # plinth stands its height over the street, and gives way to the
        # windows its top would reach.
        _b, walls, parts = self._built(ground_at=lambda x, y: np.full(len(x), 0.3))
        plinth = parts.tris[parts.kind == PART_KINDS.index("plinth")]
        self.assertAlmostEqual(float(plinth[:, :, 2].max()), 0.8, places=6)
        for window in (r for r in walls.openings if r.kind == "window" and r.origin[2] < 1.0):
            s, e, z = self._local(window, plinth)
            self.assertFalse(((s > 0.0) & (s < window.width) & (np.abs(e) < 0.03)).any(), "a sill on the plinth")


class TestMaterials(unittest.TestCase):
    def test_a_tint_is_named_after_its_row(self):
        tinted = wall_material("Gevel_Baksteen_Rood", (150, 80, 60))
        self.assertEqual(tinted.name, "Gevel_Baksteen_Rood_985040")
        self.assertEqual(row_of(tinted.name), "Gevel_Baksteen_Rood")
        self.assertEqual(row_of("Gevel_Baksteen_Rood"), "Gevel_Baksteen_Rood")
        # A wall already the colour of its row wears the row itself.
        from src.materials import srgb8

        own = srgb8(material("Gevel_Baksteen_Geel").rgb)
        self.assertIsNone(wall_material("Gevel_Baksteen_Geel", own).tint)

    def test_the_wall_colour_picks_its_era_s_brick(self):
        from src.facades.materials import layout_row

        self.assertEqual(layout_row("historic", "brick", (152, 78, 60)), "Gevel_Baksteen_Historisch")
        self.assertEqual(layout_row("historic", "brick", (186, 162, 122)), "Gevel_Baksteen_Geel")
        self.assertEqual(layout_row("historic", "brick", (112, 72, 64)), "Gevel_Baksteen_Paars")
        self.assertEqual(layout_row("interbellum", "brick", (174, 104, 74)), "Gevel_Baksteen_Oranje")
        self.assertEqual(layout_row("contemporary", "brick", (134, 130, 124)), "Gevel_Baksteen_Grijs")
        self.assertEqual(layout_row("postwar", "plaster", (208, 198, 164)), "Gevel_Stuc")
        # No brick of its family in its era: the era's first.
        self.assertEqual(layout_row("modern", "brick", (186, 162, 122)), "Gevel_Baksteen_Roodbruin")

    def test_measured_colours_share_a_few_tints(self):
        rng = np.random.default_rng(0)
        chosen = [WallMaterial("Gevel_Stuc", tuple(int(v) for v in rng.integers(0, 32, 3) * 8))
                  for _ in range(60)]
        merged = merge_tints(chosen, 8)
        self.assertLessEqual(len({merged.get(m, m) for m in chosen}), 8)


class TestRoofs(unittest.TestCase):
    def test_the_photo_chooses_the_tiles(self):
        self.assertEqual(roof_row(((200, 150, 130), 0.6), ARCH_HOUSE, 45.0, 1930), "Dak_Pannen_Rood")
        self.assertEqual(roof_row(((70, 70, 74), 0.0), ARCH_HOUSE, 45.0, 1930), "Dak_Pannen_Antraciet")
        self.assertEqual(roof_row(((140, 142, 146), 0.0), ARCH_HOUSE, 45.0, 1900), "Dak_Leien")
        self.assertEqual(roof_row(((140, 142, 146), 0.0), ARCH_HOUSE, 45.0, 1990), "Dak_Pannen_Antraciet")
        # A shed's pitched roof is steel whatever the photo says.
        self.assertEqual(roof_row(((200, 150, 130), 0.6), ARCH_INDUSTRIAL, 20.0, 1990), "Dak_Golfplaat")

    def test_pitched_roofs_wear_tiles_along_the_eaves_and_flat_ones_their_photo(self):
        from src.facades.roofs import plan_roofs, reading

        house = _box("NL.IMBAG.Pand.1", 0, 0, 10, 8, 6.0, build_year=1930)
        # A ridge along x at 4 m: two slopes of 45 degrees, eaves at y=0 and y=8.
        a, b, c, d = [0, 0, 6], [10, 0, 6], [10, 4, 10], [0, 4, 10]
        e, f = [10, 8, 6], [0, 8, 6]
        house.roof_tris = np.array([[a, b, c], [a, c, d], [d, c, e], [d, e, f]], dtype=float)
        flat = _box("NL.IMBAG.Pand.2", 20, 0, 30, 8, 6.0, build_year=1930)
        red = reading(np.tile([[210, 150, 120], [120, 60, 50]], (50, 1)))
        rows, which, uv, stats = plan_roofs(BuildingSet([house, flat]), [red, None])
        self.assertEqual(rows, ["Dak_Pannen_Rood"])
        self.assertTrue((which[:4] == 0).all() and (which[4:] == -1).all())
        size = material("Dak_Pannen_Rood").size_m
        south = uv[0].astype(float)  # a, b, c of the south slope
        np.testing.assert_allclose(south[1] - south[0], [10.0 / size, 0.0], atol=1e-5)
        self.assertAlmostEqual(float(south[2, 1] - south[1, 1]), np.hypot(4, 4) / size, places=4)
        self.assertEqual(stats["Dak_Pannen_Rood"]["roofs"], 1)

    def test_a_small_steep_roof_wears_tiles_and_a_wide_shallow_one_its_photo(self):
        """Tiles go by the slope, not the size: a dormer-sized roof at 45
        degrees wears them, a hall's wave of 14-degree facets keeps its
        photo, which shows it as one roof."""
        from src.facades.roofs import plan_roofs

        def gabled(identifier, x0, width, rise):
            b = _box(identifier, x0, 0, x0 + width, 2, 6.0, build_year=1930)
            a, c, e = [x0, 0, 6], [x0 + width, 0, 6], [x0, 1, 6 + rise]
            b.roof_tris = np.array([[a, c, [x0 + width, 1, 6 + rise]], [a, [x0 + width, 1, 6 + rise], e]],
                                   dtype=float)
            return b

        steep, hall = gabled("NL.IMBAG.Pand.1", 0, 2, 1.0), gabled("NL.IMBAG.Pand.2", 10, 200, 0.25)
        _rows, which, _uv, _stats = plan_roofs(BuildingSet([steep, hall]), [None, None])
        self.assertTrue((which[:2] >= 0).all())  # 45 degrees, 2.8 m2
        self.assertTrue((which[2:] == -1).all())  # 14 degrees, 206 m2

if __name__ == "__main__":
    unittest.main()
