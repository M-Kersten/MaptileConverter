"""Tests of src/roads.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import _build_street, _rect


class TestRoadLadders(unittest.TestCase):
    """The roads are meshed so an editor can work with them.

    What that means, concretely, and what each test pins down: no vertex in
    the middle of a surface; every street a ladder of quads whose rungs run
    kerb to kerb across the whole street; junctions as patches of their own;
    a real kerb where a footway meets the carriageway; and the outline the
    BGT surveyed, not an approximation of it.
    """

    @classmethod
    def setUpClass(cls):
        cls.parts, cls.mesh = _build_street(lift_m=0.03, kerb_m=0.10)

    def _surface_faces(self, mesh=None):
        from src.roads import SURFACE

        mesh = mesh or self.mesh
        return [i for i in range(len(mesh)) if mesh.face_kind[i] == SURFACE]

    def test_no_vertex_lies_inside_a_surface(self):
        import shapely

        edges = shapely.union_all(
            [shapely.Polygon(p.rings[0]).boundary for p in self.parts]
        )
        used = np.unique(np.concatenate([self.mesh.face(i) for i in self._surface_faces()]))
        off = shapely.distance(shapely.points(self.mesh.vertices[used, :2]), edges)
        self.assertLess(float(off.max()), 1e-6, "a vertex sits in the middle of a surface")

    def test_streets_are_ladders_of_quads(self):
        streets = [
            i for i in self._surface_faces()
            if self.mesh.object_names[self.mesh.face_object[i]].startswith("Road_")
        ]
        self.assertGreater(len(streets), 30)
        sizes = self.mesh.face_sizes[streets]
        self.assertTrue((sizes == 4).all(), f"street faces of {sorted(set(sizes))} corners")

    def test_every_rung_runs_kerb_to_kerb_across_the_whole_street(self):
        """A cut across the carriageway carries on through both footways, so a
        cross-section is one edge loop rather than three that do not meet."""
        v = self.mesh.vertices
        main = [
            i for i in self._surface_faces()
            if self.mesh.object_names[self.mesh.face_object[i]] == "Road_Hoofdstraat"
        ]
        rungs = sorted({round(float(x), 3) for i in main for x in v[self.mesh.face(i), 0]})
        # Away from the side street, where the north footway is unbroken.
        checked = 0
        for x in rungs:
            if 22.0 < x < 38.0:
                continue
            ys = {round(float(y), 3) for xx, y in v[:, :2] if abs(xx - x) < 1e-6}
            for edge in (-5.0, -3.0, 3.0, 5.0):
                self.assertIn(edge, ys, f"the rung at x={x} stops short of y={edge}")
            checked += 1
        self.assertGreater(checked, 10)
        gaps = np.diff([x for x in rungs if x < 22.0])
        self.assertLessEqual(float(gaps.max()), 3.0 + 1e-6, "rungs further apart than asked")

    def test_the_junction_is_a_patch_of_its_own(self):
        names = set(self.mesh.object_names)
        self.assertIn("Road_Hoofdstraat", names)
        self.assertIn("Road_Zijstraat", names)
        junctions = [n for n in names if n.startswith("Junction_")]
        self.assertEqual(len(junctions), 1, names)
        self.assertIn("Hoofdstraat_x_Zijstraat", junctions[0])
        # It is where the streets meet.
        index = self.mesh.object_names.index(junctions[0])
        faces = [i for i in self._surface_faces() if self.mesh.face_object[i] == index]
        centre = np.vstack([self.mesh.vertices[self.mesh.face(i)] for i in faces])[:, :2].mean(axis=0)
        self.assertLess(float(np.hypot(*(centre - [30.0, 0.0]))), 6.0)

    def test_the_footway_stands_on_a_kerb(self):
        from src.roads import KERB
        from src.surfaces import CLASS_FOOTPATH, CLASS_ROAD

        v = self.mesh.vertices
        for i in self._surface_faces():
            z = v[self.mesh.face(i), 2]
            want = 2.0 + 0.03 + (0.10 if self.mesh.face_class[i] == CLASS_FOOTPATH else 0.0)
            np.testing.assert_allclose(z, want, atol=1e-9)
            self.assertIn(self.mesh.face_class[i], (CLASS_FOOTPATH, CLASS_ROAD))
        kerbs = [i for i in range(len(self.mesh)) if self.mesh.face_kind[i] == KERB]
        length = sum(
            float(np.hypot(*(v[self.mesh.face(i)][1, :2] - v[self.mesh.face(i)][0, :2])))
            for i in kerbs
        )
        # Both sides of the main street, less the side street's mouth, plus
        # both sides of the side street.
        self.assertGreater(length, 2 * 60 - 6 + 2 * 35 - 10)
        # Welded to the faces it joins: its bottom edge is the carriageway's
        # own vertices, its top the footway's.
        tops = {int(k) for i in kerbs for k in self.mesh.face(i)[2:]}
        bottoms = {int(k) for i in kerbs for k in self.mesh.face(i)[:2]}
        surface = {int(k) for i in self._surface_faces() for k in self.mesh.face(i)}
        self.assertTrue(tops <= surface and bottoms <= surface)

    def test_a_kerb_faces_the_carriageway(self):
        """Wound so its normal points at the lower side, or it is invisible
        from the road with backface culling on."""
        from src.roads import KERB

        v = self.mesh.vertices
        for i in [i for i in range(len(self.mesh)) if self.mesh.face_kind[i] == KERB][:40]:
            a, b, c = v[self.mesh.face(i)[:3]]
            normal = np.cross(b - a, c - b)
            mid = (a + b) / 2
            # The carriageway side of a main-street kerb is towards y = 0; of a
            # side-street kerb towards x = 30.
            towards = np.array([30.0, 0.0]) - mid[:2] if mid[1] > 4.5 else np.array([0.0, -mid[1]])
            self.assertGreater(float(normal[:2] @ towards), 0.0)

    def test_the_outline_is_the_surveyed_one(self):
        import shapely

        tris, _ = self.mesh.triangles()
        u = tris[:, 1, :2] - tris[:, 0, :2]
        w = tris[:, 2, :2] - tris[:, 0, :2]
        area = 0.5 * np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]).sum()
        want = shapely.union_all([shapely.Polygon(p.rings[0]) for p in self.parts]).area
        self.assertAlmostEqual(area, want, delta=0.005 * want)

    def test_the_network_edge_has_a_skirt(self):
        from src.roads import SKIRT

        v = self.mesh.vertices
        skirts = [i for i in range(len(self.mesh)) if self.mesh.face_kind[i] == SKIRT]
        self.assertGreater(len(skirts), 20)
        for i in skirts[:20]:
            z = v[self.mesh.face(i), 2]
            self.assertGreater(float(z.max() - z.min()), 0.3)

    def test_road_uvs_run_across_and_along_the_street(self):
        index = self.mesh.object_names.index("Road_Hoofdstraat")
        starts = self.mesh.loop_starts
        across, along = [], []
        for i in self._surface_faces():
            if self.mesh.face_object[i] != index:
                continue
            uv = self.mesh.loop_uv[starts[i] : starts[i] + self.mesh.face_sizes[i]]
            across.extend(uv[:, 0])
            along.extend(uv[:, 1])
        self.assertAlmostEqual(min(across), -5.0, places=3)
        self.assertAlmostEqual(max(across), 5.0, places=3)
        self.assertGreater(max(along) - min(along), 20.0)

    def test_without_centrelines_the_road_draws_its_own(self):
        """Private lanes and park paths are not in NWB. They are cut along a
        centreline drawn down their own middle instead of left whole."""
        _, mesh = _build_street(with_network=False)
        self.assertGreater(mesh.stats["drawn_centrelines"], 0)
        self.assertGreater(mesh.stats["quad_share"], 0.6)
        self.assertTrue(any(n.startswith("Lanes_") for n in mesh.object_names))

    def test_no_roads_is_an_empty_mesh(self):
        from src.nwb import Network
        from src.roads import build_road_mesh

        mesh = build_road_mesh([], Network(), ground=lambda x, y: np.zeros(np.shape(x)))
        self.assertEqual(len(mesh), 0)
        self.assertEqual(mesh.triangles()[0].shape, (0, 3, 3))

    def test_saved_without_pickles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.npz"
            np.savez(path, **self.mesh.to_npz_fields())
            data = np.load(path)
            for key in data.files:
                self.assertNotEqual(data[key].dtype, object, key)
            self.assertIn("Road_Hoofdstraat", [str(n) for n in data["road_object_names"]])


def _ladder(parts, lines):
    from src.nwb import Network
    from src.roads import build_road_mesh

    return build_road_mesh(
        parts, Network(lines=lines),
        ground=lambda x, y: np.full(np.shape(x), 2.0), lift_m=0.03, kerb_m=0.10,
    )


def _off_the_kerbs(mesh, parts):
    """How far the furthest surface vertex is from every surveyed edge."""
    import shapely

    from src.roads import SURFACE

    edges = shapely.union_all(
        [shapely.Polygon(p.rings[0], p.rings[1:]).boundary for p in parts]
    )
    used = np.unique(np.concatenate(
        [mesh.face(i) for i in range(len(mesh)) if mesh.face_kind[i] == SURFACE]
    ))
    return float(shapely.distance(shapely.points(mesh.vertices[used, :2]), edges).max())


def _street_faces(mesh, prefix="Road_"):
    from src.roads import SURFACE

    return [
        i for i in range(len(mesh))
        if mesh.face_kind[i] == SURFACE
        and mesh.object_names[mesh.face_object[i]].startswith(prefix)
    ]


class TestRoadLadderCases(unittest.TestCase):
    """The shapes a real street throws at the cutter, one at a time."""

    @staticmethod
    def _line(points, ident, a, b, name):
        from src.nwb import Centreline

        return Centreline(np.asarray(points, dtype=float), ident, a, b, name, "RB")

    def test_a_street_does_not_cut_across_its_neighbour(self):
        """Two streets side by side, footways touching. Each street's rungs
        stop at its own edge; otherwise both sets land on both streets and
        every face is cut twice."""
        from src.surfaces import CLASS_FOOTPATH, CLASS_ROAD, RoadPart

        parts = [
            RoadPart([_rect(0, -3, 60, 3)], CLASS_ROAD, 0),
            RoadPart([_rect(0, -5, 60, -3)], CLASS_FOOTPATH, 0),
            RoadPart([_rect(0, 3, 60, 5)], CLASS_FOOTPATH, 0),
            # The second street is a metre shorter at each end, so its
            # kerb corners -- and the stations at them -- fall elsewhere.
            # Sixty centimetres of verge between the footways keeps every
            # corner nearer its own street's centreline than the other's.
            RoadPart([_rect(1, 5.6, 59, 8)], CLASS_FOOTPATH, 0),
            RoadPart([_rect(1, 8, 59, 14)], CLASS_ROAD, 0),
            RoadPart([_rect(1, 14, 59, 16)], CLASS_FOOTPATH, 0),
        ]
        mesh = _ladder(parts, [
            self._line([[-5, 0], [65, 0]], 1, 1, 2, "Zuid"),
            self._line([[-5, 11], [65, 11]], 2, 3, 4, "Noord"),
        ])
        v = mesh.vertices
        far = {round(float(x), 3) for x, y in v[:, :2] if abs(y - 16.0) < 1e-6}
        near = {round(float(x), 3) for x, y in v[:, :2] if abs(y + 5.0) < 1e-6}
        # Each outer kerb carries its own street's rungs and no more: about
        # one every 3 m, not the two streets' sets interleaved.
        self.assertLessEqual(len(far), 60 / 3.0 + 4)
        self.assertLessEqual(len(near), 60 / 3.0 + 4)
        self.assertNotEqual(far, near)

    def test_a_footway_beyond_a_verge_is_cut_with_the_street(self):
        from src.surfaces import CLASS_FOOTPATH, CLASS_ROAD, RoadPart

        parts = [
            RoadPart([_rect(0, -3, 60, 3)], CLASS_ROAD, 0),
            # Two metres of grass, then the footway.
            RoadPart([_rect(0, 5, 60, 7)], CLASS_FOOTPATH, 0),
        ]
        mesh = _ladder(parts, [self._line([[-5, 0], [65, 0]], 1, 1, 2, "Laan")])
        footway = [
            i for i in _street_faces(mesh)
            if mesh.face_class[i] == CLASS_FOOTPATH
        ]
        self.assertGreater(len(footway), 15, "the footway past the verge was left whole")
        self.assertTrue((mesh.face_sizes[footway] == 4).all())

    def test_a_slightly_wavy_kerb_still_gives_quads(self):
        """The survey wobbles: a kerb vertex every metre and a half, eight
        centimetres off the line. Kept, every one turns a quad into a
        pentagon; straightened, the kerb moves by less than ten centimetres."""
        from src.surfaces import CLASS_ROAD, RoadPart

        xs = np.arange(0.0, 60.01, 1.5)
        wobble = 3.0 + 0.08 * (np.arange(len(xs)) % 2)
        ring = np.vstack([[[0.0, -3.0], [60.0, -3.0]], np.column_stack([xs, wobble])[::-1],
                          [[0.0, -3.0]]])
        parts = [RoadPart([ring], CLASS_ROAD, 0)]
        mesh = _ladder(parts, [self._line([[-5, 0], [65, 0]], 1, 1, 2, "Kade")])
        faces = _street_faces(mesh)
        self.assertGreater(len(faces), 15)
        self.assertGreater(float((mesh.face_sizes[faces] == 4).mean()), 0.9)
        self.assertLess(_off_the_kerbs(mesh, parts), 0.25 + 1e-6)

    def test_a_parking_bay_corner_gets_a_rung(self):
        """A kerb corner is a vertex that cannot be straightened away, so a
        rung has to pass through it or the face beside it is a pentagon."""
        from src.surfaces import CLASS_FOOTPATH, CLASS_PARKING, CLASS_ROAD, RoadPart

        parts = [
            RoadPart([_rect(0, -3, 60, 3)], CLASS_ROAD, 0),
            # A bay cut into the footway, from x = 20.5 to 31.3.
            RoadPart([_rect(20.5, 3, 31.3, 5)], CLASS_PARKING, 0),
            RoadPart([np.array([[0, 3], [20.5, 3], [20.5, 5], [31.3, 5], [31.3, 3],
                                [60, 3], [60, 7], [0, 7], [0, 3]], dtype=float)],
                     CLASS_FOOTPATH, 0),
        ]
        mesh = _ladder(parts, [self._line([[-5, 0], [65, 0]], 1, 1, 2, "Singel")])
        faces = _street_faces(mesh)
        # Where the bay's back kerb meets a rung the footway face beside it
        # has that point on its straight side: a T, which no cut can avoid.
        # Every face still has four corners.
        corners = []
        for i in faces:
            ring = mesh.vertices[mesh.face(i)][:, :2]
            before = ring - np.roll(ring, 1, axis=0)
            after = np.roll(ring, -1, axis=0) - ring
            cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
            scale = np.hypot(*before.T) * np.hypot(*after.T)
            corners.append(int((np.abs(cross) > 0.02 * scale).sum()))
        self.assertEqual(set(corners), {4}, f"faces of {sorted(set(corners))} corners")
        rungs = {round(float(x), 3) for x, y in mesh.vertices[:, :2] if abs(y + 3.0) < 1e-6}
        self.assertIn(20.5, rungs)
        self.assertIn(31.3, rungs)

    def test_rungs_round_a_bend_never_cross(self):
        """On the inside of a sharp bend the cross-sections converge, and two
        that cross put a vertex in the middle of the carriageway."""
        import shapely

        from src.surfaces import CLASS_ROAD, RoadPart

        bend = shapely.union_all([
            shapely.Polygon(_rect(0, -3, 33, 3)), shapely.Polygon(_rect(27, -3, 33, 40)),
        ])
        ring = np.asarray(bend.exterior.coords)
        parts = [RoadPart([ring], CLASS_ROAD, 0)]
        mesh = _ladder(parts, [self._line([[-5, 0], [30, 0], [30, 45]], 1, 1, 2, "Bocht")])
        self.assertLess(_off_the_kerbs(mesh, parts), 1e-6, "a vertex inside the carriageway")

    def test_rungs_of_a_narrow_fork_never_cross(self):
        """Where a road forks at a narrow angle the two branches share one
        carriageway for a while, and each branch's rungs run across both.
        Kept together, they cross in the middle of the road."""
        import shapely

        from src.surfaces import CLASS_ROAD, RoadPart

        a = np.radians(15.0)
        stem, left, right = [[-30, 0], [0, 0]], [[0, 0], [50 * np.cos(a), 50 * np.sin(a)]], \
            [[0, 0], [50 * np.cos(a), -50 * np.sin(a)]]
        road = shapely.union_all([
            shapely.LineString(c).buffer(3.0, cap_style="flat") for c in (stem, left, right)
        ]).intersection(shapely.box(-25, -40, 45, 40))
        parts = [RoadPart([np.asarray(road.exterior.coords)], CLASS_ROAD, 0)]
        mesh = _ladder(parts, [
            self._line([[-35, 0], [0, 0]], 1, 9, 1, "Stam"),
            self._line([[0, 0], [60 * np.cos(a), 60 * np.sin(a)]], 2, 1, 7, "Links"),
            self._line([[0, 0], [60 * np.cos(a), -60 * np.sin(a)]], 3, 1, 8, "Rechts"),
        ])
        self.assertLess(_off_the_kerbs(mesh, parts), 1e-6, "a vertex inside the carriageway")

    def test_a_lamp_post_under_a_bridge_stands_on_the_quay(self):
        from src.geo import BBox
        from src.nwb import Network
        from src.roads import build_road_mesh, road_top
        from src.surfaces import CLASS_ROAD, RoadPart

        mesh = build_road_mesh(
            [RoadPart([_rect(0, 0, 20, 10)], CLASS_ROAD, 1),
             RoadPart([_rect(0, 20, 20, 30)], CLASS_ROAD, 0)],
            Network(), ground=lambda x, y: np.zeros(np.shape(x)),
            deck_sampler=lambda x, y: np.full(np.shape(x), 8.0),
        )
        top = road_top(mesh, BBox(-5, -5, 25, 35))
        under, beside = top(np.array([10.0, 10.0]), np.array([5.0, 25.0]))
        self.assertTrue(np.isnan(under), "the deck counted as the ground under it")
        self.assertAlmostEqual(float(beside), 0.03, places=3)


class TestRoadHeights(unittest.TestCase):
    """Roads on bridges ride their deck; paths over water stay above it."""

    @staticmethod
    def _deck_part(level):
        from src.surfaces import CLASS_ROAD, RoadPart

        return RoadPart([_rect(0, 0, 20, 10)], CLASS_ROAD, level)

    def _build(self, part, ground, deck):
        from src.nwb import Network
        from src.roads import build_road_mesh

        return build_road_mesh([part], Network(), ground=ground, lift_m=0.06, deck_sampler=deck)

    def test_a_road_on_a_bridge_is_lifted_to_its_deck(self):
        flat = lambda x, y: np.zeros(np.shape(x))  # noqa: E731
        deck = lambda x, y: np.full(np.shape(x), 12.0)  # noqa: E731
        mesh = self._build(self._deck_part(1), flat, deck)
        top = mesh.vertices[np.concatenate([mesh.face(i) for i in range(len(mesh)) if mesh.face_kind[i] == 0])]
        np.testing.assert_allclose(top[:, 2], 12.06, atol=1e-6)
        self.assertTrue((mesh.face_level[mesh.face_kind == 0] > 0).all())

    def test_a_reading_far_too_high_is_not_a_deck(self):
        flat = lambda x, y: np.zeros(np.shape(x))  # noqa: E731
        tower = lambda x, y: np.full(np.shape(x), 95.0)  # noqa: E731
        mesh = self._build(self._deck_part(1), flat, tower)
        self.assertLess(float(mesh.vertices[:, 2].max()), 1.0)
        # And it is said to be at grade, because that is where it is: the
        # terrain is pushed under it like under any other road.
        self.assertTrue((mesh.face_level == 0).all())

    def test_an_unmeasurable_bridge_road_follows_the_ground(self):
        slope = lambda x, y: 0.2 * np.asarray(x, dtype=float)  # noqa: E731
        blank = lambda x, y: np.full(np.shape(x), np.nan)  # noqa: E731
        mesh = self._build(self._deck_part(1), slope, blank)
        top = np.concatenate([mesh.face(i) for i in range(len(mesh)) if mesh.face_kind[i] == 0])
        v = mesh.vertices[top]
        np.testing.assert_allclose(v[:, 2], slope(v[:, 0], v[:, 1]) + 0.06, atol=1e-9)

    def test_a_path_over_a_ditch_stays_above_the_water(self):
        from src.nwb import Network
        from src.roads import build_road_mesh
        from src.surfaces import CLASS_FOOTPATH, RoadPart, WaterBody

        ditch = WaterBody(rings=[_rect(40, -50, 60, 150)], level_nap=4.0,
                          area_m2=4000.0, measured=True)

        def dips(x, y):
            across = np.clip((np.asarray(x, dtype=float) - 40.0) / 20.0, 0.0, 1.0)
            return 6.0 - 3.4 * np.sin(np.pi * across)

        path = RoadPart([_rect(0, 45, 100, 48)], CLASS_FOOTPATH, 0)
        mesh = build_road_mesh(
            [path], Network(), ground=dips, lift_m=0.0, kerb_m=0.0,
            water=[ditch], water_clearance_m=0.25,
        )
        from src.roads import SURFACE

        top = np.unique(np.concatenate(
            [mesh.face(i) for i in range(len(mesh)) if mesh.face_kind[i] == SURFACE]
        ))
        v = mesh.vertices[top]
        over = (v[:, 0] > 40.5) & (v[:, 0] < 59.5)
        self.assertTrue(over.any(), "no vertex over the ditch to test")
        self.assertTrue((v[over, 2] >= 4.25 - 1e-9).all())


class TestRoadRastersAndTerrain(unittest.TestCase):
    """The terrain gets out of the road's way, and stays out of it."""

    def test_after_lowering_no_ground_shows_through(self):
        from src.elevation import TerrainResult, lower_under
        from src.geo import BBox
        from src.roads import road_top, road_underside
        from src.checks.common import CheckReport
        from src.checks.surfaces import check_roads
        from src.surfaces import SurfaceSet

        bbox = BBox(-10.0, -20.0, 70.0, 60.0)
        axis_x = np.linspace(bbox.xmin, bbox.xmax, 41)
        axis_y = np.linspace(bbox.ymin, bbox.ymax, 41)
        gx, gy = np.meshgrid(axis_x, axis_y)
        # Lumpy ground, so the road between its vertices is not the ground.
        heights = (2.0 + 0.25 * np.sin(gx / 3.0) * np.cos(gy / 4.0)).astype(np.float32)
        terrain = TerrainResult(
            heights=heights.copy(), xs=axis_x, ys=axis_y, bbox=bbox,
            center_z_nap=2.0, nodata_fraction_raw=0.0, filled_fraction=0.0,
            geotiff_path=None, coverage_id="t", resolution_m=0.5,
            measured=heights.copy(),
        )
        _, mesh = _build_street(ground=terrain.sample, lift_m=0.03, kerb_m=0.10)
        surfaces = SurfaceSet()
        surfaces.road_mesh = mesh
        surfaces.road_lift_m = 0.03
        tris, owner = mesh.triangles()
        surfaces.road_tris = tris
        surfaces.road_tri_class = mesh.face_class[owner]
        surfaces.road_tri_level = mesh.face_level[owner]

        report = CheckReport()
        check_roads(report, surfaces, terrain)
        before = {c.name: c for c in report.checks}["terrain_stays_under_roads"]
        self.assertFalse(before.passed, "the fixture's ground never rose above the road")

        lower_under(terrain, road_underside(mesh, bbox), clearance_m=0.05)
        terrain.road_top = road_top(mesh, bbox)
        report = CheckReport()
        check_roads(report, surfaces, terrain)
        verdicts = {c.name: c for c in report.checks}
        self.assertTrue(verdicts["terrain_stays_under_roads"].passed,
                        verdicts["terrain_stays_under_roads"].detail)
        self.assertTrue(verdicts["road_surface_follows_terrain"].passed,
                        verdicts["road_surface_follows_terrain"].detail)
        # What stands on the road stands on the road.
        on_footway = terrain.surface(np.array([10.0]), np.array([4.0]))
        self.assertAlmostEqual(float(on_footway[0]), float(terrain.sample(10.0, 4.0)) + 0.13, delta=0.05)

    def test_a_slope_is_burned_at_its_real_slope(self):
        """Averaging a triangle's three corner heights gets a flat road right
        and a sloping one wrong."""
        from src.geo import BBox
        from src.roads import burn_triangles

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        raster = np.zeros((100, 100))
        # A slope climbing from 4 m at y=20 to 16 m at y=60.
        slope = np.array([
            [[20.0, 20.0, 4.0], [80.0, 20.0, 4.0], [80.0, 60.0, 16.0]],
            [[20.0, 20.0, 4.0], [80.0, 60.0, 16.0], [20.0, 60.0, 16.0]],
        ])
        burn_triangles(slope, bbox, raster)
        low = float(raster[78, 50])    # y ~ 22, near the foot
        high = float(raster[42, 50])   # y ~ 58, near the top
        self.assertAlmostEqual(low, 4.0, delta=1.0)
        self.assertAlmostEqual(high, 16.0, delta=1.0)
        self.assertGreater(
            high - low, 8.0,
            "the slope was burned flat; a rise of 12 m came out as "
            f"{high - low:.1f} m",
        )

    def test_only_the_triangle_is_burned_not_its_bounding_box(self):
        """A thin diagonal covers an eighth of the box it sits in. Filling the
        box instead would push the ground down far beside the road."""
        from src.geo import BBox
        from src.roads import burn_triangles

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        raster = np.zeros((100, 100))
        wedge = np.array([
            [[10.0, 10.0, 9.0], [90.0, 10.0, 9.0], [90.0, 20.0, 9.0]],
        ])
        burn_triangles(wedge, bbox, raster)
        covered = float((raster > 1.0).sum())
        # Half of an 80 x 10 m box.
        self.assertAlmostEqual(covered, 400.0, delta=80.0)
        self.assertLess(
            covered, 600.0,
            f"{covered:.0f} cells burned for a triangle of about 400",
        )
        # The corner outside the hypotenuse stays clear.
        self.assertAlmostEqual(float(raster[82, 15]), 0.0, places=6)

    def test_a_square_lands_at_its_own_height_over_its_own_footprint(self):
        from src.geo import BBox
        from src.roads import burn_triangles

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        raster = np.zeros((100, 100))
        square = np.array([
            [[20.0, 20.0, 12.0], [40.0, 20.0, 12.0], [40.0, 40.0, 12.0]],
            [[20.0, 20.0, 12.0], [40.0, 40.0, 12.0], [20.0, 40.0, 12.0]],
        ])
        burn_triangles(square, bbox, raster)
        # North is up: y=20..40 is rows 60..80, x=20..40 is columns 20..40.
        self.assertAlmostEqual(float(raster[65, 25]), 12.0, places=6)
        self.assertAlmostEqual(float(raster[10, 10]), 0.0, places=6)
        self.assertAlmostEqual(float(raster.max()), 12.0, places=6)
        self.assertAlmostEqual(
            float((raster > 6.0).sum()), 400.0, delta=45.0,
            msg="the 20 x 20 m square did not cover about 400 cells",
        )

    def test_the_highest_triangle_over_a_cell_wins(self):
        """Where a kerb and the carriageway beside it cover one cell, what
        stands there stands on the kerb."""
        from src.geo import BBox
        from src.roads import burn_triangles

        bbox = BBox(0.0, 0.0, 100.0, 100.0)
        raster = np.zeros((100, 100))
        low = np.array([[[10.0, 10.0, 3.0], [60.0, 10.0, 3.0], [60.0, 60.0, 3.0]]])
        high = np.array([[[10.0, 10.0, 18.0], [60.0, 10.0, 18.0], [60.0, 60.0, 18.0]]])
        burn_triangles(np.concatenate([high, low]), bbox, raster)
        self.assertAlmostEqual(float(raster.max()), 18.0, places=6)
        burn_triangles(low, bbox, raster)
        self.assertAlmostEqual(
            float(raster.max()), 18.0, places=6,
            msg="a later, lower triangle overwrote a higher one",
        )


class TestBigFacesFollowTheGround(unittest.TestCase):
    """A car park has no street to cut it across, and is not flat."""

    def test_a_car_park_is_cut_into_a_grid_that_follows_a_mound(self):
        from src.nwb import Network
        from src.roads import GRID_M, SURFACE, build_road_mesh
        from src.surfaces import CLASS_PARKING, RoadPart

        def mound(x, y):
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            return 1.0 * np.exp(-((x - 20) ** 2 + (y - 20) ** 2) / 120.0)

        park = RoadPart([_rect(0, 0, 40, 40)], CLASS_PARKING, 0)
        mesh = build_road_mesh([park], Network(), ground=mound, lift_m=0.0, kerb_m=0.0)
        faces = [i for i in range(len(mesh)) if mesh.face_kind[i] == SURFACE]
        self.assertGreater(len(faces), 50, "the car park was left as one face")
        tris, owner = mesh.triangles()
        u = tris[:, 1, :2] - tris[:, 0, :2]
        w = tris[:, 2, :2] - tris[:, 0, :2]
        area = np.zeros(len(mesh))
        np.add.at(area, owner, 0.5 * np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]))
        self.assertLessEqual(float(area.max()), (GRID_M + 1.0) ** 2)
        # The middle of the mound is a vertex, not a flat face over it.
        self.assertGreater(float(mesh.vertices[:, 2].max()), 0.8)
        # And it is a grid: rows and columns, mostly quads.
        self.assertGreater(float((mesh.face_sizes[faces] == 4).mean()), 0.7)


class TestMedialAxis(unittest.TestCase):
    def test_an_l_shaped_path_gets_one_centreline_without_spurs(self):
        import shapely

        from src.roads import skeleton_centrelines

        path = shapely.union_all([
            shapely.Polygon(_rect(0, 0, 40, 3)), shapely.Polygon(_rect(37, 0, 40, 30)),
        ])
        lines = skeleton_centrelines(path)
        # One line, end to end: the corners throw no spurs of their own.
        self.assertEqual(len(lines), 1, f"{len(lines)} pieces, so spurs survived")
        ends = sorted(tuple(np.round(p, 0)) for p in (lines[0].points[0], lines[0].points[-1]))
        self.assertLess(abs(ends[0][1] - 1.5), 1.6)
        self.assertGreater(ends[1][1], 25.0)
        total = sum(float(np.linalg.norm(np.diff(l.points, axis=0), axis=1).sum()) for l in lines)
        # About the length down the middle, 38.5 + 28.5, and no corner spurs.
        self.assertGreater(total, 55.0)
        self.assertLess(total, 75.0)
        for line in lines:
            self.assertEqual(line.kind, "skeleton")
            inside = shapely.contains(path, shapely.points(line.points))
            self.assertTrue(inside.all())

    def test_a_square_is_not_a_street(self):
        import shapely

        from src.roads import skeleton_centrelines

        self.assertEqual(skeleton_centrelines(shapely.Polygon(_rect(0, 0, 60, 60))), [])
