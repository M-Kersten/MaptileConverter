"""Tests for src/structures.py."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import _rect_ring, types_namespace


class TestStructures(unittest.TestCase):
    """Bridges are measured; tunnels are drawn. Both have to be marked."""

    @staticmethod
    def _square(cx=0.0, cy=0.0, side=20.0):
        h = side / 2
        return np.array(
            [[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]]
        )

    def test_a_ring_and_its_heights_stay_in_step(self):
        """A closed ring repeats its first point; dropping only one crashed."""
        from src.structures import extrude_ring

        closed = np.vstack([self._square(), self._square()[:1]])
        heights = np.arange(len(closed), dtype=float)
        walls = extrude_ring(closed, 10.0, heights)
        self.assertGreater(len(walls), 0)

    def test_a_bridge_over_water_gets_railings_on_its_open_sides(self):
        """Along each side of a deck that is over water, unless a BGT parapet
        or fence already stands there; never across the ends on the quays."""
        import tempfile
        from types import SimpleNamespace
        from unittest import mock

        import src.structures as structures
        from src.geo import BBox
        from src.railings import HEIGHT_M
        from src.surfaces import WaterBody

        canal = WaterBody(rings=[np.array([[0, 40], [100, 40], [100, 60], [0, 60], [0, 40]], float)],
                          level_nap=-0.4, area_m2=2000.0, measured=True)

        def deck(x0, x1):
            return {"type": "Polygon", "coordinates": [[[x0, 35], [x1, 35], [x1, 65], [x0, 65], [x0, 35]]]}

        rows = {
            "overbruggingsdeel": [
                {"geometry": deck(20, 30), "properties": {"type_overbruggingsdeel": "dek", "relatieve_hoogteligging": 1}},
                {"geometry": deck(70, 80), "properties": {"type_overbruggingsdeel": "dek", "relatieve_hoogteligging": 1}},
            ],
            # A parapet down the west side of the second bridge.
            "scheiding_lijn": [
                {"geometry": {"type": "LineString", "coordinates": [[70, 35], [70, 65]]},
                 "properties": {"type": "muur", "relatieve_hoogteligging": 1}},
            ],
        }

        class Terrain:
            # The quays at the decks' height, the canal's bed under them.
            def sample(self, x, y):
                y = np.asarray(np.atleast_1d(y), dtype=float)
                return np.where((y > 40.0) & (y < 60.0), -1.5, 2.0)

        dsm = lambda x, y: np.full(np.shape(np.atleast_1d(x)), 2.0)  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            from src.plan import Plan

            built = structures.build_structures(
                BBox(0.0, 0.0, 100.0, 100.0), Path(tmp), structures_cfg={"tunnels": False},
                terrain=Terrain(), dsm_sampler=dsm, water=[canal],
                bgt=Plan.of(BBox(0.0, 0.0, 100.0, 100.0), rows),
            )
        rail = built.tris[built.tri_kind == structures.KIND_RAILING].reshape(-1, 3)
        # Both sides of the first bridge, one side of the second: 3 x 20 m.
        self.assertAlmostEqual(built.counts["railing_m"], 60.0, delta=0.5)
        self.assertTrue(((rail[:, 1] >= 40.0 - 0.1) & (rail[:, 1] <= 60.0 + 0.1)).all())
        self.assertFalse((np.abs(rail[:, 0] - 70.1) < 0.2).any())
        self.assertAlmostEqual(rail[:, 2].max(), 2.0 + 0.05 + HEIGHT_M + 0.025, places=3)

    def test_mismatched_heights_are_refused_rather_than_broadcast(self):
        from src.structures import extrude_ring

        with self.assertRaises(ValueError):
            extrude_ring(self._square(), 10.0, np.zeros(99))

    def test_a_wall_spans_from_top_to_bottom(self):
        from src.structures import extrude_ring

        walls = extrude_ring(self._square(), 12.0, 2.0)
        z = walls[:, :, 2]
        self.assertAlmostEqual(float(z.max()), 12.0)
        self.assertAlmostEqual(float(z.min()), 2.0)

    def test_a_deck_is_read_below_what_stands_on_it(self):
        """The DSM over a bridge also holds railings and passing lorries."""
        from src.structures import deck_height

        def sampler(x, y):
            readings = np.full(len(np.atleast_1d(x)), 9.0)
            # A gantry and a lorry, which a mean would follow.
            readings[::7] = 40.0
            return readings

        self.assertAlmostEqual(
            deck_height([self._square()], sampler, ground=0.0), 9.0, places=6
        )

    def test_trees_over_a_singel_bridge_do_not_lift_its_deck(self):
        """Two readings in five in the crowns, as over the Maliebaan bridge:
        the median was the crowns' doing, 0.2 m above the road."""
        from src.structures import deck_height

        def sampler(x, y):
            n = len(np.atleast_1d(x))
            readings = 3.7 + 0.3 * np.sin(np.arange(n))  # the road, kerbs and railings
            readings[np.arange(n) % 5 < 2] = 12.0  # the crowns
            return readings

        self.assertAlmostEqual(deck_height([self._square()], sampler, ground=0.0), 3.7, delta=0.1)

    def test_a_small_deck_is_read_over_itself_not_its_edges(self):
        """Read at its triangles' corners, an Amsterdam canal bridge was six
        points on its edges, where the surface model sees water and quay:
        +0.90 m against +2.61 m on the deck. Refused as below the ground, it
        was guessed at five metres over the canal."""
        from src.structures import deck_height

        deck = np.array([[0, 0], [18, 0], [18, 6], [0, 6], [0, 0]], dtype=float)

        def sampler(x, y):
            x = np.atleast_1d(np.asarray(x, float))
            y = np.atleast_1d(np.asarray(y, float))
            edge = (x < 0.3) | (x > 17.7) | (y < 0.3) | (y > 5.7)
            return np.where(edge, 0.7, 2.6)

        self.assertAlmostEqual(deck_height([deck], sampler, ground=1.9), 2.6, places=6)

    def test_a_deck_below_the_ground_it_crosses_is_not_a_deck(self):
        from src.structures import deck_height

        low = lambda x, y: np.full(len(np.atleast_1d(x)), 1.0)  # noqa: E731
        self.assertIsNone(deck_height([self._square()], low, ground=8.0))

    def test_a_deck_with_no_reading_returns_nothing(self):
        from src.structures import deck_height

        nothing = lambda x, y: np.full(len(np.atleast_1d(x)), np.nan)  # noqa: E731
        self.assertIsNone(deck_height([self._square()], nothing, ground=0.0))

    def test_a_mast_is_not_mistaken_for_a_deck(self):
        from src.structures import MAX_DECK_NAP, deck_height

        mast = lambda x, y: np.full(  # noqa: E731
            len(np.atleast_1d(x)), MAX_DECK_NAP + 20.0
        )
        self.assertIsNone(deck_height([self._square()], mast, ground=0.0))


class TestBridgeDecks(unittest.TestCase):
    """A deck may not sink into the ground it crosses.

    A BGT bridge part is often a whole approach, and in dike country the ground
    climbs to meet the deck at the abutment. One flat level for the part then
    leaves the last stretch buried: a fifth of all deck geometry went under the
    terrain over a 2 km area near Dordrecht.
    """

    class _Ramp:
        """Ground rising steeply across the part, as an approach does."""

        @staticmethod
        def sample(x, y):
            return 0.9 * np.atleast_1d(np.asarray(x, dtype=float))

    @staticmethod
    def _flat():
        # Two triangles spanning x = 0 to 20, so the ramp climbs 18 m over them.
        return np.array(
            [
                [[0.0, 0.0], [20.0, 0.0], [20.0, 8.0]],
                [[0.0, 0.0], [20.0, 8.0], [0.0, 8.0]],
            ]
        )

    def test_a_deck_over_rising_ground_is_not_buried(self):
        from src.structures import deck_corner_heights

        z = deck_corner_heights(self._flat(), level=9.0, terrain=self._Ramp(), lift=0.05)
        corners = self._flat().reshape(-1, 2)
        ground = self._Ramp.sample(corners[:, 0], corners[:, 1])
        self.assertTrue(
            (z.reshape(-1) >= ground - 1e-9).all(),
            f"{int((z.reshape(-1) < ground - 1e-9).sum())} deck corners are under "
            f"the ground they cross",
        )

    def test_the_span_itself_stays_flat(self):
        """Only the ends lift. Levelling the whole part to its highest ground
        would take a bridge over a dike and stand it on stilts."""
        from src.structures import deck_corner_heights

        z = deck_corner_heights(self._flat(), level=9.0, terrain=self._Ramp(), lift=0.05)
        self.assertAlmostEqual(float(z.min()), 9.05, places=6)

    def test_ground_below_the_deck_leaves_it_alone(self):
        from src.structures import deck_corner_heights

        class Low:
            @staticmethod
            def sample(x, y):
                return np.zeros(len(np.atleast_1d(x)))

        z = deck_corner_heights(self._flat(), level=9.0, terrain=Low(), lift=0.05)
        np.testing.assert_allclose(z, 9.05)


class TestBridgeApproaches(unittest.TestCase):
    """The street up to a canal bridge is the street, not a slope to the canal.

    AHN files a bridge's ramps with the bridge: the bare earth has a hole a few
    metres into each street, and the hole, filled in from all round, sloped
    each street down toward the canal right where it met the deck.
    """

    @staticmethod
    def _street(x, y):
        return np.where(x < 50.0, 3.4, 3.1)

    def _run(self):
        from types import SimpleNamespace

        import rasterio
        import shapely
        from rasterio.transform import from_origin

        from src.structures import fill_approaches
        from src.surfaces import WaterBody

        # A canal running north, x 45..55; a deck across it, x 44..56.
        canal = WaterBody(rings=[_rect_ring(45.0, 0.0, 55.0, 100.0)], level_nap=0.5,
                          area_m2=1000.0, measured=True)
        deck = shapely.box(44.0, 46.0, 56.0, 54.0)

        def hole(x, y):
            ramp = ((x >= 40.0) & (x < 44.0)) | ((x > 56.0) & (x <= 60.0))
            approach = ramp & (y >= 46.0) & (y <= 54.0)
            # A hole somewhere else in the street, not by a bridge.
            elsewhere = (x >= 30.0) & (x < 35.0) & (y >= 70.0) & (y < 75.0)
            return approach | elsewhere | ((x >= 44.0) & (x <= 56.0))

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tif = Path(tmp.name) / "dtm.tif"
        centres = 0.25 + 0.5 * np.arange(200)
        cx, cy = np.meshgrid(centres, 100.0 - centres)
        band = np.where(hole(cx, cy), np.nan, self._street(cx, cy)).astype(np.float32)
        with rasterio.open(
            tif, "w", driver="GTiff", width=200, height=200, count=1,
            dtype="float32", transform=from_origin(0.0, 100.0, 0.5, 0.5),
        ) as dataset:
            dataset.write(band[None])

        xs = ys = np.arange(101, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        # The hole as the fill left it: sunk toward the canal.
        heights = np.where(hole(gx, gy), 1.5, self._street(gx, gy))
        terrain = SimpleNamespace(xs=xs, ys=ys, heights=heights, measured=heights.copy(),
                                  geotiff_path=tif)
        filled = fill_approaches(terrain, [(deck, (0.0, 1.0))], water=[canal])
        return terrain, filled

    def test_the_street_before_a_deck_is_at_street_height(self):
        terrain, filled = self._run()
        self.assertGreater(filled, 0)
        for grid in (terrain.heights, terrain.measured):
            # [iy, ix]: the west street at 3.4, the east one at 3.1.
            self.assertAlmostEqual(grid[50, 41], 3.4, places=4)
            self.assertAlmostEqual(grid[47, 43], 3.4, places=4)
            self.assertAlmostEqual(grid[50, 59], 3.1, places=4)
            self.assertAlmostEqual(grid[53, 57], 3.1, places=4)

    def test_the_street_reaches_the_deck_at_its_height(self):
        """The ground between two nodes is read off both: with the node
        across the deck's end at the canal's bed, the street still sloped
        down to the deck's edge. That node is the abutment."""
        from src.elevation import _bilinear_on_grid

        terrain, _ = self._run()
        self.assertAlmostEqual(terrain.heights[50, 45], 3.4, places=4)
        self.assertAlmostEqual(terrain.heights[50, 55], 3.1, places=4)
        edge = _bilinear_on_grid(terrain.measured, terrain.xs, terrain.ys,
                                 np.array([44.0, 43.5, 56.0, 56.5]), np.full(4, 50.0))
        np.testing.assert_allclose(edge, [3.4, 3.4, 3.1, 3.1], atol=1e-4)

    def test_only_the_ramps_are_filled(self):
        terrain, _ = self._run()
        # Under the deck and in the canal: the ground under the bridge's own.
        self.assertAlmostEqual(terrain.heights[50, 50], 1.5)
        self.assertAlmostEqual(terrain.heights[50, 46], 1.5)
        self.assertAlmostEqual(terrain.heights[50, 54], 1.5)
        self.assertAlmostEqual(terrain.heights[20, 50], 1.5)
        # A hole away from any bridge is the fill's to close.
        self.assertAlmostEqual(terrain.heights[72, 32], 1.5)


class TestDeckSlab(unittest.TestCase):
    """A deck is a slab, not a sheet: from the water and from a road under a
    viaduct a bridge is mostly its edge and its underside."""

    class _Flat:
        geotiff_path = None

        @staticmethod
        def sample(x, y):
            return np.zeros(np.shape(np.atleast_1d(x)))

        ground = sample

    @staticmethod
    def _deck(x0, x1, y0=0.0, y1=10.0):
        return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}

    def _build(self, decks, cfg=None, piers=()):
        import tempfile
        from types import SimpleNamespace
        from unittest import mock

        import src.structures as structures
        from src.geo import BBox

        rows = [
            {"geometry": self._deck(*d[:2]), "properties": {"type_overbruggingsdeel": "dek", "relatieve_hoogteligging": 1}}
            for d in decks
        ] + [
            {"geometry": self._deck(*p), "properties": {"type_overbruggingsdeel": "pijler", "relatieve_hoogteligging": 1}}
            for p in piers
        ]
        heights = [(d[0], d[1], d[2]) for d in decks]

        def dsm(x, y):
            x = np.atleast_1d(np.asarray(x, dtype=float))
            out = np.full(x.shape, np.nan)
            for x0, x1, z in heights:
                out[(x >= x0) & (x <= x1)] = z
            return out

        from src.plan import Plan

        with tempfile.TemporaryDirectory() as tmp:
            built = structures.build_structures(
                BBox(-50.0, -50.0, 150.0, 150.0), Path(tmp),
                structures_cfg={"tunnels": False, "railings": False, **(cfg or {})},
                terrain=self._Flat(), dsm_sampler=dsm,
                bgt=Plan.of(BBox(-50.0, -50.0, 150.0, 150.0), {"overbruggingsdeel": rows}),
            )
        return built

    @staticmethod
    def _normals(tris):
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        return n / np.linalg.norm(n, axis=1)[:, None]

    def test_a_deck_has_a_top_an_underside_and_sides(self):
        from src.structures import KIND_DECK

        built = self._build([(0.0, 20.0, 4.0)], {"deck_thickness_m": 0.8})
        deck = built.tris[built.tri_kind == KIND_DECK]
        self.assertAlmostEqual(float(deck[:, :, 2].max()), 4.05, places=6)
        self.assertAlmostEqual(float(deck[:, :, 2].min()), 3.25, places=6)
        n = self._normals(deck)
        up, down = n[:, 2] > 0.9, n[:, 2] < -0.9
        self.assertTrue(up.any() and down.any())
        # The top faces up at the top, the underside down at the bottom.
        self.assertTrue(np.allclose(deck[up][:, :, 2], 4.05))
        self.assertTrue(np.allclose(deck[down][:, :, 2], 3.25))
        # Every side looks away from the middle of the deck.
        side = ~(up | down)
        centre = deck[side].mean(axis=1)[:, :2] - [10.0, 5.0]
        self.assertTrue((np.einsum("ij,ij->i", n[side][:, :2], centre) > 0).all())

    def test_the_slab_is_closed(self):
        """Every edge belongs to two faces: no slot to see into the deck."""
        from collections import Counter

        from src.structures import KIND_DECK

        built = self._build([(0.0, 20.0, 4.0)], {"deck_thickness_m": 0.8})
        deck = np.round(built.tris[built.tri_kind == KIND_DECK], 6)
        edges = Counter()
        for tri in deck:
            for a, b in ((0, 1), (1, 2), (2, 0)):
                edges[tuple(sorted((tuple(tri[a]), tuple(tri[b]))))] += 1
        # A quad side is split along its diagonal, which the top and bottom
        # do not share; every outline edge is counted exactly twice.
        self.assertTrue(all(count == 2 for count in edges.values()))

    def test_two_level_parts_have_no_wall_between_them(self):
        from src.structures import KIND_DECK

        built = self._build([(0.0, 20.0, 4.0), (20.0, 40.0, 4.0)])
        deck = built.tris[built.tri_kind == KIND_DECK]
        vertical = np.abs(self._normals(deck)[:, 2]) < 0.1
        on_seam = np.all(np.abs(deck[:, :, 0] - 20.0) < 1e-6, axis=1)
        self.assertFalse((vertical & on_seam).any())

    def test_a_step_between_two_parts_is_drawn(self):
        from src.structures import KIND_DECK

        built = self._build([(0.0, 20.0, 4.0), (20.0, 40.0, 5.0)])
        deck = built.tris[built.tri_kind == KIND_DECK]
        vertical = np.abs(self._normals(deck)[:, 2]) < 0.1
        # Cut where the readings step (`raised._halves`): between the last
        # one at 4 m and the first at 5, to within half their spacing.
        on_seam = np.all(np.abs(deck[:, :, 0] - 20.0) < 0.3, axis=1)
        self.assertTrue((vertical & on_seam).any())

    def test_a_pier_holds_up_the_underside(self):
        from src.structures import KIND_PIER

        built = self._build([(0.0, 20.0, 4.0)], {"deck_thickness_m": 0.8}, piers=[(8.0, 12.0, 4.0, 6.0)])
        pier = built.tris[built.tri_kind == KIND_PIER]
        self.assertAlmostEqual(float(pier[:, :, 2].max()), 4.05 - 0.8 + 0.05, places=6)

    def test_no_thickness_is_the_old_sheet(self):
        from src.structures import KIND_DECK

        built = self._build([(0.0, 20.0, 4.0)], {"deck_thickness_m": 0.0})
        deck = built.tris[built.tri_kind == KIND_DECK]
        self.assertTrue(np.allclose(deck[:, :, 2], 4.05))
        self.assertTrue((self._normals(deck)[:, 2] > 0.9).all())

    def test_the_check_reads_the_top_not_the_underside(self):
        """An abutment's underside is in the ground by design."""
        from src.checks import CheckReport, check_structures

        built = self._build([(0.0, 20.0, 0.2)], {"deck_thickness_m": 1.5})
        report = CheckReport()
        check_structures(report, built, self._Flat())
        result = {c.name: c for c in report.checks}["decks_above_the_ground_they_cross"]
        self.assertTrue(result.passed, result.detail)

    def test_the_check_holds_a_deck_to_the_ground_the_survey_saw_not_its_gaps(self):
        """Under a canal bridge the survey has no return, and its grid is drawn
        in from the streets either side, a ridge over the deck; the ground as
        built is the canal bed. Where the survey did see the ground over the
        deck's top, the deck is buried."""
        import tempfile

        import rasterio
        from rasterio.transform import from_origin

        from src.checks import CheckReport, check_structures

        built = self._build([(0.0, 20.0, 4.0)])
        # The AHN's own mark for no return. Written out as 3.4028235e38 it is
        # just over what a float32 holds, and with NumPy 1 rasterio refuses it.
        no_return = float(np.finfo(np.float32).max)

        def verdict(survey_value):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "dtm.tif"
                band = np.full((40, 80), survey_value, dtype=np.float32)
                with rasterio.open(
                    path, "w", driver="GTiff", width=80, height=40, count=1, dtype="float32",
                    crs="EPSG:28992", transform=from_origin(-10.0, 15.0, 0.5, 0.5),
                    nodata=no_return,
                ) as out:
                    out.write(band, 1)
                terrain = types_namespace(
                    geotiff_path=path,
                    sample=lambda x, y: np.full(np.shape(np.atleast_1d(x)), 5.0),
                    ground=lambda x, y: np.zeros(np.shape(np.atleast_1d(x))),
                )
                report = CheckReport()
                check_structures(report, built, terrain)
            return {c.name: c for c in report.checks}["decks_above_the_ground_they_cross"].passed

        self.assertTrue(verdict(no_return), "no return under the deck: the canal bed counts")
        self.assertFalse(verdict(5.0), "the survey saw ground over the deck: buried")


class TestTableSets(unittest.TestCase):
    """The structures wear rows of the material table, photographed."""

    def test_rows_sharing_a_photograph_share_its_files_scaled_to_their_hue(self):
        from types import SimpleNamespace
        from unittest import mock

        from PIL import Image

        import src.polyhaven as polyhaven
        from src.materials import material, srgb8
        from src.stages.structures import table_set

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rng = np.random.default_rng(1)
            maps = {}
            for kind, base in (("diffuse", (150, 130, 120)), ("normal", (128, 128, 255)), ("arm", (255, 200, 0))):
                pixels = np.clip(np.array(base) + rng.normal(0, 20, (64, 64, 3)), 0, 255)
                maps[kind] = folder / f"photo_{kind}.png"
                Image.fromarray(pixels.astype(np.uint8)).save(maps[kind])
            fetched = []

            def fetch_map(slug, work_dir, *, kind="diffuse", timeout_s=60.0):
                fetched.append((slug, kind))
                return maps[kind]

            run = SimpleNamespace(config=SimpleNamespace(export={"pbr_texture_px": 32}),
                                  work_dir=folder, table_sets={})
            with mock.patch.object(polyhaven, "fetch_map", fetch_map):
                bridge = table_set(run, "M_bridge_brick")
                quay = table_set(run, "M_werf_brick")
            self.assertEqual(bridge, quay)
            self.assertEqual(len(fetched), 3, "one download of each map for both rows")
            entry = run.table_sets["M_werf_brick"]
            self.assertEqual(entry["slug"], "medieval_red_brick")
            self.assertEqual(entry["tile_m"], material("M_werf_brick").size_m)
            for key in ("colour", "normal", "mask"):
                self.assertTrue((folder / entry[key]).is_file())
            with Image.open(bridge) as image:
                mean = np.asarray(image.convert("RGB"), dtype=np.float64).reshape(-1, 3).mean(axis=0)
            np.testing.assert_allclose(mean, srgb8(material("M_bridge_brick").hue), atol=3.0)

    def test_the_concrete_the_passages_are_lined_in_is_made_once(self):
        """`concrete_texture` serves the passages under buildings, with or
        without bridges: the M_structure set, made the first time."""
        from types import SimpleNamespace
        from unittest import mock

        import src.polyhaven as polyhaven
        from src.stages.structures import concrete_texture

        def unreachable(*args, **kwargs):
            raise polyhaven.TextureUnavailable("no network")

        with tempfile.TemporaryDirectory() as tmp:
            run = SimpleNamespace(config=SimpleNamespace(export={"pbr_texture_px": 16}),
                                  work_dir=Path(tmp), table_sets={})
            with mock.patch.object(polyhaven, "fetch_map", unreachable):
                first = concrete_texture(run)
                again = concrete_texture(run)
            self.assertEqual(first, again)
            self.assertTrue(first.is_file())
            self.assertEqual(list(run.table_sets), ["M_structure"])
