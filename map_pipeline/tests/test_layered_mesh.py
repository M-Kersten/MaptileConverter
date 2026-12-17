"""Tests for src/layered_mesh.py."""

import unittest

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

    def test_a_thin_strip_goes_to_a_walkway_last(self):
        """A walkway is kerbed along its outline, so a strip of anything else
        folded into it gets a kerb, needle tips and all (TestKerbsInBlender);
        it goes to the street beside it, though it shares less with that."""
        import shapely

        from src.layered_mesh import _without_thin

        walkway = shapely.Polygon([(0, 0), (50, 0), (50, 100), (0, 100)])
        strip = shapely.Polygon([(50, 0), (50.4, 0), (50.4, 100), (50, 100)])
        lawn = shapely.Polygon([(50.4, 0), (52, 0), (52, 40), (50.4, 40)])
        street = shapely.Polygon([(50.4, 40), (52, 40), (52, 100), (50.4, 100)])
        pieces = [(walkway, 84), (strip, 0), (lawn, 102), (street, 17)]
        folded, count = _without_thin(pieces, 0.5, kerbed_codes={84})
        self.assertEqual(count, 1)
        self.assertAlmostEqual(next(p for p, c in folded if c == 17).area, 1.6 * 60 + 0.4 * 100, places=3)
        self.assertAlmostEqual(next(p for p, c in folded if c == 84).area, 50 * 100, places=3)
        # Beside walkways only, it still goes into one.
        folded, _ = _without_thin([(walkway, 84), (strip, 0), (lawn.union(street), 84)], 0.5,
                                  kerbed_codes={84})
        self.assertAlmostEqual(sum(p.area for p, c in folded if c == 84), 52 * 100, places=3)

    def test_a_loose_piece_of_mesh_on_the_sheet_goes(self):
        from src.layered_mesh import _floating

        # A 2x2 sheet of unit squares, and one small square lying on it.
        xy = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1], [0, 2], [1, 2], [2, 2],
                       [0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]], dtype=float)
        faces = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7], [9, 10, 11, 12]]
        sizes = np.array([4] * 5)
        loops = np.array([i for f in faces for i in f])
        self.assertEqual(list(_floating(xy, sizes, loops)), [False] * 4 + [True])

    def test_a_hole_at_the_edge_of_the_area_is_closed_along_it(self):
        """Three squares of a sheet 4 by 4 m, and the fourth, in the corner or
        in the middle of a side, missing: the area's edge is no face's edge."""
        from src.layered_mesh import _open_edges, _patch_holes

        axis = np.arange(0.0, 9.0, 2.0)
        x, y = np.meshgrid(axis, axis)
        xy = np.column_stack([x.ravel(), y.ravel()])
        a = (np.arange(4)[:, None] * 5 + np.arange(4)).ravel()
        quads = np.column_stack([a, a + 1, a + 6, a + 5])
        for gone in (1, 4, 7, 14, 5):
            left = np.delete(quads, gone, axis=0)
            each = np.zeros(len(left), dtype=np.int64)
            sizes, loops, *_, patched = _patch_holes(
                xy, np.full(len(left), 4), left.ravel(), each, each, each, (8.0, 8.0))
            self.assertEqual(patched, 1)
            self.assertFalse(_open_edges(xy, sizes, loops, (8.0, 8.0))[2].any())
            starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
            area = 0.0
            for start, size in zip(starts, sizes):
                p = xy[loops[start:start + size]]
                q = np.roll(p, -1, axis=0)
                area += 0.5 * float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum())
            self.assertAlmostEqual(area, 64.0)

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


class LoopDownASlopeTests(unittest.TestCase):
    """A paved part as wide as two rows is one quad across, unless the ground
    bends between its sides."""

    def _missed(self, bend_m):
        """How far the ground built for a slope is off its middle."""
        from src.elevation import TerrainResult
        from src.geo import BBox
        from src.layered import ROAD, GroundArea, build_layered_ground

        axis = np.linspace(0.0, 120.0, 61)
        _, gy = np.meshgrid(axis, axis)
        # A quay slope, y 50 to 66, its middle `bend_m` over the straight line.
        heights = 2.0 + bend_m * np.clip(1.0 - np.abs(gy - 58.0) / 8.0, 0.0, 1.0)
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis, ys=axis, bbox=BBox(0.0, 0.0, 120.0, 120.0),
            center_z_nap=2.0, nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
            coverage_id="t", resolution_m=0.5, measured=heights.copy(),
        )
        ground = build_layered_ground(
            terrain, [GroundArea([_rect_ring(0.0, 50.0, 120.0, 66.0)], ROAD, "Asfalt")], prefix="T",
        )
        x = np.arange(20.0, 100.0)
        return float(np.abs(ground.surface_at(x, np.full(len(x), 58.0)) - 2.0 - bend_m).max())

    def test_a_bend_of_a_hand_or_more_is_kept(self):
        for bend in (0.2, 0.45, 0.55, 1.0):
            self.assertLess(self._missed(bend), 0.1, f"a bend of {bend} m")

    def test_what_is_left_out_is_small(self):
        for bend in (0.0, 0.05, 0.1, 0.14, 0.16):
            self.assertLess(self._missed(bend), 0.17, f"a bend of {bend} m")


class YardMarginTests(unittest.TestCase):
    """A strip of the yard, x 0 to 4, between the tracks and the wall it ends
    at, with a street beside it along y = 0."""

    def test_its_corners_lie_at_the_beds_and_the_others_stay(self):
        from types import SimpleNamespace

        import shapely

        from src.layered import _on_the_margins

        xy = np.array([[x, y] for y in (0.0, 1.0, 2.0, 2.4) for x in (0.0, 2.0, 4.0)])
        faces = [[3 * r + c, 3 * r + c + 1, 3 * r + c + 4, 3 * r + c + 3] for r in range(3) for c in range(2)]
        loops, sizes = np.concatenate(faces), np.full(6, 4)
        on_wall = np.array([False] * 4 + [True] * 2)
        margin = shapely.box(0.0, 1.0, 4.0, 2.4)
        margins = SimpleNamespace(margins=margin, margin_at=lambda x, y: np.where(x > 3.0, np.nan, 4.0))
        z = _on_the_margins(xy, np.full(12, 1.5), loops, sizes, on_wall, margins)
        # The street's row and the wall's far side stay, and so does the row
        # the strip shares with either; nothing is left of a strip that thin.
        np.testing.assert_array_equal(z, 1.5)
        z = _on_the_margins(xy, np.full(12, 1.5), loops[:16], sizes[:4], on_wall[:4], margins)
        # Without the wall the row at y = 2 is the strip's alone, and is laid
        # where a bed reaches it.
        np.testing.assert_array_equal(z.reshape(4, 3)[2], [4.0, 4.0, 1.5])
        np.testing.assert_array_equal(np.delete(z.reshape(4, 3), 2, axis=0), 1.5)
