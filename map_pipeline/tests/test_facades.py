"""Tests for src/facades/: walls cut along their openings on table materials,
and pitched roofs on tiles chosen by the colour of their photo."""

import unittest
from collections import Counter

import numpy as np

from src.buildings import (
    ARCH_HOUSE, ARCH_INDUSTRIAL, ARCH_OFFICE, Building, BuildingSet,
)
from src.facades.materials import WallMaterial, merge_tints, roof_row, row_of, wall_material
from src.facades.openings import layout_atlas
from src.facades.walls import WallPlan, cut_openings, cut_walls, plan_walls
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
        mesh = cut_walls(BuildingSet([house]), plan, layout_atlas())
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
        # Each opening is exactly the cells cut out for it, ready to be set back.
        mesh = cut_walls(buildings, plan, layout_atlas())
        area = _area(mesh.tris)
        self.assertEqual(len(mesh.openings), sum(len(l.openings) for _, l, _ in plan.layouts.values()))
        for k, (_key, o, _face) in enumerate(mesh.openings):
            self.assertAlmostEqual(float(area[mesh.opening_id == k].sum()), o.width_m * o.height_m,
                                   places=6, msg=o)

    def test_a_wind_turbine_gets_no_windows(self):
        from src.buildings import assign_archetypes

        mast = _box("NL.IMBAG.Pand.0879100000024198", 0, 0, 4, 4, 136.0, build_year=2023,
                    storeys_known=False)
        buildings = BuildingSet([mast])
        assign_archetypes(buildings)
        plan = plan_walls(buildings, _faces(buildings))
        self.assertEqual(plan.layouts, {})
        self.assertEqual(plan.counts["openings"], 0)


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


if __name__ == "__main__":
    unittest.main()
