"""Tests of src/layered_mesh.py.

TestRibcageTerrain, for src/ribcage_mesh.py, is here because it checks
its mesh with TestQuadTerrain's own methods."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import _layered_fixture, _rect_ring


class TestQuadTerrain(unittest.TestCase):
    """The layered terrain laid out in quads, as the modellers asked for."""

    @classmethod
    def setUpClass(cls):
        from src.layered import build_layered_ground
        from src.surfaces import WaterBody

        cls.terrain, cls.areas = _layered_fixture()
        cls.ditch = WaterBody(
            rings=[_rect_ring(1100.0, 2040.0, 1150.0, 2043.0)], level_nap=2.0,
            area_m2=150.0, measured=True,
        )
        cls.ground = build_layered_ground(
            cls.terrain, cls.areas, prefix="T", water=[cls.ditch]
        )

    def _faces(self, ground, layer):
        mesh = ground.mesh
        starts = mesh.loop_starts
        for f in np.flatnonzero(mesh.face_kind == layer):
            yield mesh.vertices[mesh.face_loops[starts[f]: starts[f] + mesh.face_sizes[f]]]

    def test_the_terrain_is_quads(self):
        """"Complete triangulation < some quads": the default is the quad mesh."""
        stats = self.ground.stats
        self.assertEqual(stats["mesher"], "quads")
        self.assertGreater(stats["quad_share"], 0.8)
        self.assertTrue(set(np.unique(self.ground.mesh.face_sizes)) <= {3, 4})

    def test_a_road_is_one_quad_from_kerb_to_kerb(self):
        """"Prefer whole continuous quads for roads": away from the junction
        and the island, every face of the 10 m street runs right across it."""
        from src.layered import ROAD

        across = []
        for corners in self._faces(self.ground, ROAD):
            x, y = corners[:, 0], corners[:, 1]
            if 1010.0 < x.min() and x.max() < 1060.0 and y.min() >= 2074.9 and y.max() <= 2085.1:
                across.append(len(corners) == 4 and y.min() < 2075.1 and y.max() > 2084.9)
        self.assertGreater(len(across), 5)
        self.assertTrue(all(across))

    def test_a_ditch_is_cut_into_the_ground(self):
        """"Missing ditches": the middle of a ditch is cut below its banks --
        `ditch_depth_m` below the water level, but no steeper than 45° from
        the bank, as no ditch is -- and no water surface is drawn."""
        v = self.ground.mesh.vertices
        middle = (v[:, 0] > 1102) & (v[:, 0] < 1148) & (np.abs(v[:, 1] - 2041.5) < 0.2)
        banks = (v[:, 0] > 1102) & (v[:, 0] < 1148) & (
            (np.abs(v[:, 1] - 2040.0) < 0.05) | (np.abs(v[:, 1] - 2043.0) < 0.05))
        self.assertTrue(middle.any())
        self.assertTrue(banks.any())
        for x, y, z in v[middle]:
            near = banks & (np.abs(v[:, 0] - x) < 4.0)
            drop = v[near, 2] - z
            self.assertTrue((drop > 0.3).all())
            run = np.hypot(v[near, 0] - x, v[near, 1] - y)
            self.assertTrue((drop <= run + 1e-6).all())
        self.assertGreater(self.ground.stats["water_faces"], 0)
        self.assertEqual(self.ground.stats["water_bodies"], 1)

    def test_one_square_size_everywhere(self):
        """"The difference in resolution throughout the map": no squares merged
        away from the middle and no loops cut where the survey rises, so every
        grid square is the same size, and the ground still follows the survey."""
        stats = self.ground.stats
        self.assertEqual(set(stats["grid_squares"]), {"4 m"})
        self.assertNotIn("grid_blocks", stats)
        self.assertNotIn("loops_cut_to_the_survey", stats)
        self.assertLess(stats["grid_error_p95_m"], 0.5)
        # Its outlines run east-west and north-south: the grid is not turned.
        self.assertEqual(stats["grid_angle_deg"], 0.0)
        # Bigger squares, the same everywhere, for fewer faces.
        from src.layered import build_layered_ground

        coarse = build_layered_ground(self.terrain, self.areas, prefix="T", square_m=8.0)
        self.assertEqual(set(coarse.stats["grid_squares"]), {"8 m"})
        self.assertLess(coarse.stats["faces"], 0.6 * stats["faces"])
        self._assert_closed(coarse.mesh)

    def test_the_grid_is_turned_to_the_streets(self):
        """Across Hoek van Holland the streets run 36 degrees off north, and
        every row along one met the north-south grid in a band of triangles.
        Turned to the streets, the rows meet it square on."""
        import shapely

        from src.layered import GRASS, ROAD, build_layered_ground
        from src.layered import GroundArea

        angle = 30.0
        centre = shapely.Point(1080.0, 2080.0)

        def turned(x0, y0, x1, y1):
            box = shapely.affinity.rotate(shapely.box(x0, y0, x1, y1), angle, origin=centre)
            frame = shapely.box(1000.0, 2000.0, 1160.0, 2160.0)
            part = box.intersection(frame)
            return [np.asarray(part.exterior.coords)]

        import shapely.affinity  # noqa: F401

        areas = [
            GroundArea(turned(960.0, 2070.0, 1200.0, 2082.0), ROAD, "Asfalt"),
            GroundArea(turned(1074.0, 1960.0, 1086.0, 2070.0), ROAD, "Asfalt"),
            GroundArea(turned(1000.0, 2100.0, 1060.0, 2150.0), GRASS, "Gras"),
            GroundArea(turned(1095.0, 2000.0, 1150.0, 2060.0), GRASS, "Gras"),
        ]
        ground = build_layered_ground(self.terrain, areas, prefix="T")
        self.assertAlmostEqual(ground.stats["grid_angle_deg"], angle, delta=0.5)
        self._assert_closed(ground.mesh)
        # In 160 m, the edge of the area -- now at 30 degrees to the grid --
        # is a good part of it, and is cut into triangles.
        self.assertGreater(ground.stats["quad_share"], 0.7)
        # The grid squares are square to the streets.
        mesh = ground.mesh
        starts = mesh.loop_starts
        square = 0
        for f in np.flatnonzero(mesh.face_sizes == 4):
            ring = mesh.vertices[mesh.face_loops[starts[f]: starts[f] + 4], :2]
            side = ring[1] - ring[0]
            if abs(np.hypot(*side) - 4.0) < 1e-3:
                turn = np.degrees(np.arctan2(side[1], side[0])) % 90.0
                square += abs(turn - angle) < 0.5
        self.assertGreater(square, 300)

    def test_the_way_the_streets_run(self):
        """Measured modulo 90 degrees by outline length, the edge of the area
        left out; no direction when the outlines agree on none."""
        import shapely

        from src.layered_mesh import _grid_angle

        def rect(cx, cy, w, h, deg):
            return shapely.affinity.rotate(
                shapely.box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), deg
            )

        import shapely.affinity  # noqa: F401

        streets = [(rect(50, 50, 60, 8, 37.0), 0), (rect(50, 50, 8, 60, 37.0), 0),
                   (shapely.box(0, 0, 100, 100), 0)]
        self.assertAlmostEqual(_grid_angle(streets, (100.0, 100.0)), 37.0, delta=0.2)
        self.assertAlmostEqual(
            _grid_angle([(rect(50, 50, 60, 8, -50.0), 0)], (100.0, 100.0)), 40.0, delta=0.2
        )
        circle = [(shapely.Point(50, 50).buffer(30, 64), 0)]
        self.assertEqual(_grid_angle(circle, (100.0, 100.0)), 0.0)

    def test_a_big_leftover_face_is_filled_through_the_grid(self):
        """"The roads should all be ladders": what the rows leave of a junction
        was fanned from its corners into slivers; filled through the grid
        nodes inside it, it is quads the size of a grid square."""
        import shapely

        from src.terrain_mesh import _fill, _fill_spaced

        xs = ys = np.arange(0.0, 41.0, 4.0)
        ring = []
        for (ax, ay), (bx, by) in zip(
            [(2, 2), (30, 2), (30, 26), (2, 26)], [(30, 2), (30, 26), (2, 26), (2, 2)]
        ):
            n = int(round(max(abs(bx - ax), abs(by - ay)) / 4.0))
            ring.extend((ax + (bx - ax) * k / n, ay + (by - ay) * k / n) for k in range(n))
        face = shapely.Polygon(ring)

        def worst_angle(faces):
            worst = 180.0
            for f in faces:
                f = np.asarray(f)
                for i in range(len(f)):
                    a, b, c = f[i - 1], f[i], f[(i + 1) % len(f)]
                    u, v = a - b, c - b
                    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
                    worst = min(worst, np.degrees(np.arccos(np.clip(cos, -1, 1))))
            return worst

        spaced = _fill_spaced(face, xs, ys)
        fanned = _fill(face)
        area = sum(shapely.Polygon(f).area for f in spaced)
        self.assertAlmostEqual(area, face.area, places=6)
        # Every face the right way up and with area: the stations along a
        # straight edge made flat triangles, upside down in the model.
        for f in spaced:
            f = np.asarray(f)
            signed = 0.5 * np.sum(f[:, 0] * np.roll(f[:, 1], -1) - np.roll(f[:, 0], -1) * f[:, 1])
            self.assertGreater(signed, 1e-6)
        # Each outline station is a corner of some face, so no neighbour is
        # left with a vertex this fill lacks.
        corners = {tuple(np.round(p, 6)) for f in spaced for p in np.asarray(f)}
        for p in ring:
            self.assertIn(tuple(np.round(p, 6)), corners)
        self.assertGreater(sum(len(f) == 4 for f in spaced) / len(spaced), 0.7)
        self.assertGreater(worst_angle(spaced), 25.0)
        self.assertLess(worst_angle(fanned), worst_angle(spaced))

    def test_the_quad_terrain_is_one_closed_sheet(self):
        self._assert_closed(self.ground.mesh)

    def _assert_closed(self, mesh):
        """Every inner edge is shared by two faces, and the faces cover the area."""
        starts = mesh.loop_starts
        nxt = np.arange(len(mesh.face_loops)) + 1
        nxt[starts + mesh.face_sizes - 1] = starts
        pairs = np.sort(np.column_stack([mesh.face_loops, mesh.face_loops[nxt]]), axis=1)
        _, counts = np.unique(pairs, axis=0, return_counts=True)
        self.assertLessEqual(counts.max(), 2)
        tris, _ = mesh.triangles()
        p = mesh.vertices[:, :2]
        a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
        area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                            - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
        self.assertAlmostEqual(area.sum(), 160.0 * 160.0, delta=1.0)
        # Open edges only along the edge of the area.
        once = np.unique(pairs, axis=0, return_counts=True)
        edges = once[0][once[1] == 1]
        mid = 0.5 * (p[edges[:, 0]] + p[edges[:, 1]])
        on_frame = (
            (np.abs(mid[:, 0] - 1000) < 1e-3) | (np.abs(mid[:, 0] - 1160) < 1e-3)
            | (np.abs(mid[:, 1] - 2000) < 1e-3) | (np.abs(mid[:, 1] - 2160) < 1e-3)
        )
        self.assertTrue(on_frame.all())

    def test_a_gap_between_two_pieces_is_not_a_hole(self):
        """Regions are meshed one by one, so a sliver no piece covers -- left
        where a hairpin was trimmed -- went to nobody: at Hazeldonk, 23 crack
        edges. It goes to the neighbour sharing most outline with it."""
        import shapely

        from src.layered_mesh import quad_terrain
        from src.terrain_mesh import TerrainMesh

        west = shapely.Polygon([(0, 0), (80, 0), (79.8, 160), (0, 160)])
        east = shapely.Polygon([(80, 0), (160, 0), (160, 160), (80, 160)])
        vertices, sizes, loops, codes, part, _ = quad_terrain(
            self.terrain, [(west, 0), (east, 6 * 16 + 6)], [], codes_wet=15,
            depth_m=0.6, paved_codes=set(),
        )
        mesh = TerrainMesh(
            vertices=vertices, measured_z=vertices[:, 2], face_sizes=sizes,
            face_loops=loops, face_kind=np.zeros(len(sizes), dtype=np.int8),
            face_part=part.astype(np.int8), vertex_on=np.zeros(len(vertices), dtype=np.int32),
            edges=np.zeros((0, 2), dtype=np.int64), edge_on=np.zeros(0, dtype=np.int32),
        )
        self._assert_closed(mesh)

    def test_two_pieces_overlapping_are_meshed_once(self):
        """Two pieces both claiming a lens of ground were meshed twice, their
        edges matching neither neighbour: 14 crack edges over Rotterdam."""
        import shapely

        from src.layered_mesh import quad_terrain
        from src.terrain_mesh import TerrainMesh

        west = shapely.Polygon([(0, 0), (80.6, 0), (80.6, 160), (0, 160)])
        east = shapely.Polygon([(80, 0), (160, 0), (160, 160), (79.4, 160)])
        vertices, sizes, loops, codes, part, stats = quad_terrain(
            self.terrain, [(west, 0), (east, 6 * 16 + 6)], [], codes_wet=15,
            depth_m=0.6, paved_codes=set(),
        )
        self.assertEqual(stats["pieces_overlapping"], 1)
        mesh = TerrainMesh(
            vertices=vertices, measured_z=vertices[:, 2], face_sizes=sizes,
            face_loops=loops, face_kind=np.zeros(len(sizes), dtype=np.int8),
            face_part=part.astype(np.int8), vertex_on=np.zeros(len(vertices), dtype=np.int32),
            edges=np.zeros((0, 2), dtype=np.int64), edge_on=np.zeros(0, dtype=np.int32),
        )
        self._assert_closed(mesh)

    def test_strips_narrower_than_a_row_are_folded_into_a_neighbour(self):
        """Three BGT borders 35-40 cm wide side by side along a quay at Hoek van
        Holland: narrower than any row, and the rows beside them missed their
        outlines by 20 cm. 21 crack edges."""
        import shapely

        from src.layered_mesh import _without_thin, quad_terrain
        from src.terrain_mesh import TerrainMesh

        west = shapely.Polygon([(0, 0), (80, 0), (80, 160), (0, 160)])
        a = shapely.Polygon([(80, 0), (80.35, 0), (80.45, 160), (80, 160)])
        b = shapely.Polygon([(80.35, 0), (80.75, 0), (80.8, 160), (80.45, 160)])
        east = shapely.Polygon([(80.75, 0), (160, 0), (160, 160), (80.8, 160)])
        pieces = [(west, 0), (a, 6 * 16 + 6), (b, 6 * 16 + 6), (east, 0)]
        folded, count = _without_thin(pieces, 0.5)
        self.assertEqual(count, 2)
        self.assertEqual(len(folded), 2)
        self.assertAlmostEqual(sum(p.area for p, _ in folded), 160 * 160, places=3)

        vertices, sizes, loops, codes, part, stats = quad_terrain(
            self.terrain, pieces, [], codes_wet=15,
            depth_m=0.6, paved_codes=set(),
        )
        self.assertEqual(stats["thin_strips_folded"], 2)
        mesh = TerrainMesh(
            vertices=vertices, measured_z=vertices[:, 2], face_sizes=sizes,
            face_loops=loops, face_kind=np.zeros(len(sizes), dtype=np.int8),
            face_part=part.astype(np.int8), vertex_on=np.zeros(len(vertices), dtype=np.int32),
            edges=np.zeros((0, 2), dtype=np.int64), edge_on=np.zeros(0, dtype=np.int32),
        )
        self._assert_closed(mesh)

    def test_a_thin_land_strip_along_water_stays_land(self):
        import shapely

        from src.layered_mesh import _without_thin

        water = shapely.Polygon([(0, 0), (50, 0), (50, 100), (0, 100)])
        hedge = shapely.Polygon([(50, 0), (50.4, 0), (50.4, 100), (50, 100)])
        lawn = shapely.Polygon([(50.4, 0), (52, 0), (52, 100), (50.4, 100)])
        folded, count = _without_thin([(water, 15), (hedge, 7), (lawn, 7)], 0.5, wet_code=15)
        self.assertEqual(count, 1)
        wet = [p for p, c in folded if c == 15]
        self.assertAlmostEqual(wet[0].area, 50 * 100, places=3)

    def test_a_loose_piece_of_mesh_on_the_sheet_goes(self):
        from src.layered_mesh import _floating

        # A 2x2 sheet of unit squares, and one small square lying on it.
        xy = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1], [0, 2], [1, 2], [2, 2],
                       [0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]], dtype=float)
        faces = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7], [9, 10, 11, 12]]
        sizes = np.array([4] * 5)
        loops = np.array([i for f in faces for i in f])
        self.assertEqual(list(_floating(xy, sizes, loops)), [False] * 4 + [True])

    def test_a_ditch_bank_is_held_to_its_slope_against_the_bank_edge(self):
        """The bank's vertices can be metres apart along it while the bank is
        30 cm away: measured to the vertices, the bed dropped 0.9 m in those
        30 cm, a wall 70° steep, and Shrinkwrap threw the grass beside it 13 cm
        up. Measured to the bank edge, the drop is at most the run."""
        from src.layered_mesh import _gentle_banks

        xy = np.array([[0.0, 0.0], [6.0, 0.0], [3.0, -0.3], [0.0, 5.0], [6.0, 5.0]])
        heights = np.array([1.0, 1.0, -0.5, 1.0, 1.0])
        # A water triangle under the bank edge 0-1, and land above it.
        loops = np.array([1, 0, 2, 0, 1, 4, 3])
        sizes = np.array([3, 4])
        kind = np.array([2, 0])
        out = _gentle_banks(heights, loops, sizes, kind, xy, 2)
        self.assertAlmostEqual(out[2], 1.0 - 0.3, places=6)
        self.assertTrue(np.allclose(out[[0, 1, 3, 4]], 1.0))

    def test_a_quay_holds_no_bank_up(self):
        """Along a quay wall the water goes straight down, and further out the
        quay edge must not lift the bed into a fake 45 degree bank either:
        at Hoek van Holland it rose to +2.4 m two metres off the ferry quay."""
        import shapely

        from src.layered_mesh import _gentle_banks

        xy = np.array([[0.0, 0.0], [6.0, 0.0], [3.0, -2.5], [0.0, 5.0], [6.0, 5.0]])
        heights = np.array([4.3, 4.3, -0.9, 4.3, 4.3])
        loops = np.array([1, 0, 2, 0, 1, 4, 3])
        sizes = np.array([3, 4])
        kind = np.array([2, 0])
        quay = shapely.LineString([(0, 0), (6, 0)]).buffer(1.5)
        out = _gentle_banks(heights, loops, sizes, kind, xy, 2, steep=quay)
        self.assertAlmostEqual(out[2], -0.9, places=6)
        # Without the quay the same bank holds the bed up at 45 degrees.
        self.assertAlmostEqual(_gentle_banks(heights, loops, sizes, kind, xy, 2)[2], 4.3 - 2.5, places=6)

    def test_the_triangulation_can_still_be_asked_for(self):
        from src.layered import build_layered_ground

        ground = build_layered_ground(self.terrain, self.areas, prefix="T", mesher="triangles")
        self.assertEqual(ground.stats["mesher"], "triangles")
        self.assertLessEqual(ground.stats["grid_error_max_m"], 0.5 + 1e-6)


class TestRibcageTerrain(unittest.TestCase):
    """The ribcage layout: the 3D team's, beside the grid, on the same fixture.

    Quads do the work across the spaces and follow their shape, triangles
    fill in at the edges, and the quads are never just the underlying grid.
    """

    @classmethod
    def setUpClass(cls):
        from src.layered import build_layered_ground
        from src.surfaces import WaterBody

        cls.terrain, cls.areas = _layered_fixture()
        cls.ditch = WaterBody(
            rings=[_rect_ring(1100.0, 2040.0, 1150.0, 2043.0)], level_nap=2.0,
            area_m2=150.0, measured=True,
        )
        cls.ground = build_layered_ground(
            cls.terrain, cls.areas, prefix="T", water=[cls.ditch], mesher="ribcage",
        )
        cls.grid = build_layered_ground(
            cls.terrain, cls.areas, prefix="T", water=[cls.ditch], mesher="quads",
        )

    def test_it_is_the_ribcage_and_it_is_lighter(self):
        stats = self.ground.stats
        self.assertEqual(stats["mesher"], "ribcage")
        self.assertTrue(set(np.unique(self.ground.mesh.face_sizes)) <= {3, 4})
        self.assertGreater(stats["quad_share"], 0.5)
        self.assertLess(len(self.ground.mesh.face_sizes), len(self.grid.mesh.face_sizes))
        self.assertEqual(stats["regions_filled_whole"], 0)

    def test_it_is_one_closed_sheet(self):
        TestQuadTerrain._assert_closed(self, self.ground.mesh)

    def test_a_road_is_one_quad_from_kerb_to_kerb(self):
        """Ribs straight across the 10 m street, away from the junction and
        the island: a ladder."""
        from src.layered import ROAD

        across = []
        for corners in TestQuadTerrain._faces(self, self.ground, ROAD):
            x, y = corners[:, 0], corners[:, 1]
            if 1010.0 < x.min() and x.max() < 1060.0 and y.min() >= 2074.9 and y.max() <= 2085.1:
                across.append(len(corners) == 4 and y.min() < 2075.1 and y.max() > 2084.9)
        self.assertGreater(len(across), 5)
        self.assertTrue(all(across))

    def test_a_ditch_is_still_cut_in(self):
        v = self.ground.mesh.vertices
        middle = (v[:, 0] > 1102) & (v[:, 0] < 1148) & (v[:, 1] > 2040.2) & (v[:, 1] < 2042.8)
        self.assertTrue(middle.any(), "no vertex inside the ditch to carve its bed with")
        self.assertLess(float(v[middle, 2].min()), 2.0 - 0.1)

    def test_it_stays_on_the_survey(self):
        self.assertLess(self.ground.stats["grid_error_p95_m"], 0.5)

    def test_an_open_space_gets_quads_turned_to_it_not_the_grid(self):
        """A lawn set at 30 degrees to the area: its lattice runs with the
        lawn, where the grid mesher's runs with the streets."""
        import shapely

        from src.layered import GRASS, GroundArea, build_layered_ground

        centre = np.array([1080.0, 2080.0])
        a = np.radians(30.0)
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        corners = np.array([[-35, -25], [35, -25], [35, 25], [-35, 25]]) @ turn.T + centre
        lawn = GroundArea([np.vstack([corners, corners[:1]])], GRASS, "Gras")
        ground = build_layered_ground(self.terrain, [lawn], prefix="T", mesher="ribcage")
        mesh = ground.mesh
        inner = shapely.Polygon(corners).buffer(-8.0)
        angles = []
        starts = mesh.loop_starts
        for f in np.flatnonzero((mesh.face_kind == GRASS) & (mesh.face_sizes == 4)):
            q = mesh.vertices[mesh.face_loops[starts[f]: starts[f] + 4], :2]
            if not inner.contains(shapely.Point(q.mean(axis=0))):
                continue
            d = q[1] - q[0]
            angles.append(np.degrees(np.arctan2(d[1], d[0])) % 90.0)
        self.assertGreater(len(angles), 4)
        off = (np.array(angles) - 30.0 + 45.0) % 90.0 - 45.0
        self.assertLess(float(np.abs(off).max()), 2.0)

    def test_two_regions_meet_vertex_for_vertex(self):
        """Each region is meshed on its own; the stations on their shared
        outline are the same on both sides, so there is no crack."""
        import shapely

        from src.ribcage_mesh import ribcage_terrain
        from src.terrain_mesh import TerrainMesh

        west = shapely.Polygon([(0, 0), (80, 0), (79.8, 160), (0, 160)])
        east = shapely.Polygon([(80, 0), (160, 0), (160, 160), (80, 160)])
        vertices, sizes, loops, codes, part, stats = ribcage_terrain(
            self.terrain, [(west, 0), (east, 6 * 16 + 6)], [], codes_wet=15,
            depth_m=0.6, paved_codes=set(),
        )
        mesh = TerrainMesh(
            vertices=vertices, measured_z=vertices[:, 2], face_sizes=sizes,
            face_loops=loops, face_kind=np.zeros(len(sizes), dtype=np.int8),
            face_part=part.astype(np.int8), vertex_on=np.zeros(len(vertices), dtype=np.int32),
            edges=np.zeros((0, 2), dtype=np.int64), edge_on=np.zeros(0, dtype=np.int32),
        )
        TestQuadTerrain._assert_closed(self, mesh)
        self.assertEqual(stats["t_junctions_mended"], 0)

    def test_the_setting_reaches_the_config(self):
        from src.config import load_config

        def load(mesher):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "c.json"
                path.write_text(json.dumps({
                    "name": "t",
                    "bbox": {"xmin": 136000, "ymin": 455000, "xmax": 137000, "ymax": 456000},
                    "layered": {"mesher": mesher},
                }))
                return load_config(path)

        self.assertEqual(load("Ribcage").layered["mesher"], "ribcage")
        self.assertEqual(load("quads").layered["mesher"], "quads")
        with self.assertRaises(ValueError):
            load("spiderweb")
