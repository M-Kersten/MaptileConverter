"""Tests for src/walls.py: how tall a wall on the ground is, and what kind of
wall it is, on made-up survey rasters."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.plan import Plan
import shapely

CELL_M = 0.5
NAN = np.nan


def raster(fn):
    """A survey raster: `fn` read at the centre of the half-metre cell each
    point falls in, NaN where it gives NaN, the way `elevation.raster_sampler`
    reads the AHN."""
    def sample(x, y):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        cx = (np.floor(x / CELL_M) + 0.5) * CELL_M
        cy = (np.floor(y / CELL_M) + 0.5) * CELL_M
        return np.broadcast_to(np.asarray(fn(cx, cy), dtype=float), cx.shape).copy()
    return sample


class Terrain:
    """The ground as drawn, from a function of x and y."""

    def __init__(self, fn):
        self.fn = fn

    def surface(self, x, y):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        return np.broadcast_to(np.asarray(self.fn(x, y), dtype=float), x.shape).copy()


def tree(x, y, crown):
    from src.trees import Tree

    return Tree(x, y, 0.0, 10.0, crown, 2.0, True)


def ring_wall(outer=2.0, inner=1.4):
    centre = shapely.Point(0.0, 0.0)
    return centre.buffer(outer, quad_segs=16).difference(centre.buffer(inner, quad_segs=16))


class TestWallHeights(unittest.TestCase):
    """A wall on the ground is as tall as the survey sees it."""

    @staticmethod
    def _style(line=False):
        from src.barriers import AREA_STYLES, LINE_STYLES

        return LINE_STYLES[("scheiding_lijn", "muur")] if line else AREA_STYLES[("scheiding_vlak", "muur")]

    def test_a_wall_is_as_tall_as_the_survey_sees_it(self):
        """A 1.2 m garden wall on flat ground: its top where the survey sees
        it, and brick, as a wall a metre and more is."""
        from src.walls import WallSurvey

        on_wall = lambda x, y: (y > 0.0) & (y < 0.5)  # noqa: E731 - the cells across it
        survey = WallSurvey(
            Terrain(lambda x, y: 2.0),
            surface_at=raster(lambda x, y: np.where(on_wall(x, y), 3.2, 2.0)),
            survey_at=raster(lambda x, y: np.where(on_wall(x, y), NAN, 2.0)),
        )
        stand = survey.stand(shapely.box(0.0, 0.0, 10.0, 0.3), self._style())
        record = survey.records[-1]
        self.assertEqual(record.name, "wall")
        self.assertEqual(record.source, "survey")
        self.assertAlmostEqual(stand.style.height_m, 1.2, places=3)
        self.assertEqual(stand.style.material, "brick")
        self.assertAlmostEqual(record.survey_top_nap, 3.2, places=3)
        self.assertAlmostEqual(record.model_top_nap, 3.2, places=3)

    def test_a_low_wall_is_stone(self):
        from src.walls import WallSurvey

        on_wall = lambda x, y: (y > 0.0) & (y < 0.5)  # noqa: E731
        survey = WallSurvey(
            Terrain(lambda x, y: 2.0),
            surface_at=raster(lambda x, y: np.where(on_wall(x, y), 2.6, 2.0)),
            survey_at=raster(lambda x, y: np.where(on_wall(x, y), NAN, 2.0)),
        )
        stand = survey.stand(shapely.box(0.0, 0.0, 10.0, 0.3), self._style())
        self.assertAlmostEqual(stand.style.height_m, 0.6, places=3)
        self.assertEqual(stand.style.material, "stone")

    def test_a_line_wall_stands_over_its_higher_side(self):
        """A wall along a terrace edge: a metre over the terrace, which is
        the side `_sweep_line` levels its top over."""
        from src.barriers import _sweep_line
        from src.walls import WallSurvey

        across = lambda x, y: np.abs(y) < 0.5  # noqa: E731
        terrain = Terrain(lambda x, y: np.where(y > 0.0, 3.0, 2.0))
        survey = WallSurvey(
            terrain,
            surface_at=raster(lambda x, y: np.where(across(x, y), 4.0, np.where(y > 0, 3.0, 2.0))),
            survey_at=raster(lambda x, y: np.where(across(x, y), NAN, np.where(y > 0, 3.0, 2.0))),
        )
        points = np.array([[0.0, 0.0], [10.0, 0.0]])
        style, ground, base = survey.stand(shapely.LineString(points), self._style(line=True))
        self.assertEqual(style.name, "step_wall")
        self.assertAlmostEqual(style.height_m, 1.0, places=3)
        vertices, _, _ = _sweep_line(points, ground, style, base=base)
        self.assertAlmostEqual(float(vertices[:, 2].max()), 4.0, places=3)

    def test_a_wall_with_the_yard_behind_it_stands_over_the_yard(self):
        """The survey sees the path at the wall's foot and nothing of the
        yard under the roofs behind it: by the path alone it was a plain wall,
        whose top followed the fall the drawn ground makes under it."""
        from src.walls import WallSurvey

        ground = lambda x, y: np.where(y > 0.0, 4.0, 1.0)  # noqa: E731
        path = raster(lambda x, y: np.where(y > 0.0, NAN, 1.0))
        yard = lambda x, y: np.where(np.asarray(y) > 0.0, 4.0, NAN)  # noqa: E731
        line = shapely.LineString([(0.0, 0.0), (10.0, 0.0)])
        for laid_at, name in ((None, "wall"), (yard, "step_wall")):
            survey = WallSurvey(Terrain(ground), surface_at=path, survey_at=path, laid_at=laid_at)
            self.assertEqual(survey.stand(line, self._style(line=True)).style.name, name)

    def test_a_wall_the_ground_drops_at_covers_the_drop(self):
        """The wall that holds the yard of Utrecht Centraal 3.6 m over the
        path beside it: the ground drops across a strip wider than the wall,
        and the wall stood on the middle of it, a metre of bare earth under
        its foot. Not on a wharf: that wall stands on the wharf's own."""
        from src.barriers import _sweep_line
        from src.walls import HELD_WIDTH_M, WallSurvey

        def ground(x, y):  # the drop, across the strip cut for the wall
            return 1.0 + 3.0 * np.clip((np.asarray(y) + 0.31) / 0.62, 0.0, 1.0)

        seen = raster(lambda x, y: np.where(y > 0.0, 4.0, 1.0))
        points = np.array([[0.0, 0.0], [10.0, 0.0]])
        line = shapely.LineString(points)
        held = line.buffer(0.15, cap_style="flat")
        style, top, base = WallSurvey(
            Terrain(ground), surface_at=seen, survey_at=seen, held=held,
        ).stand(line, self._style(line=True))
        self.assertEqual(style.name, "holding_wall")
        self.assertAlmostEqual(style.thickness_m, HELD_WIDTH_M)
        vertices, _, _ = _sweep_line(points, top, style, base=base)
        # Its foot in the path, no deeper than any wall's is in the ground.
        self.assertLessEqual(float(vertices[:, 2].min()), 1.0)
        self.assertGreater(float(vertices[:, 2].min()), 0.7)
        self.assertGreaterEqual(float(vertices[:, 2].max()), 4.0)

        wharf = WallSurvey(
            Terrain(ground), surface_at=seen, survey_at=seen, held=held, wharves=[held.buffer(0.1)],
        ).stand(line, self._style(line=True))
        self.assertEqual(wharf.style.name, "step_wall")

    def test_a_wide_wall_the_ground_filter_kept_is_low(self):
        """Most of a wide wall in the bare-earth model: the survey's ground
        filter took its top for the ground, and something else -- a planter's
        shrubs -- stands on it."""
        from src.walls import LOW_WALL_M, WallSurvey

        on_wall = lambda x, y: (y > 0.0) & (y < 2.0)  # noqa: E731
        survey = WallSurvey(
            Terrain(lambda x, y: 2.0),
            surface_at=raster(lambda x, y: np.where(on_wall(x, y), 3.5, 2.0)),
            survey_at=raster(lambda x, y: np.where(on_wall(x, y), 2.4, 2.0)),
        )
        stand = survey.stand(shapely.box(0.0, 0.0, 10.0, 2.0), self._style())
        self.assertAlmostEqual(stand.style.height_m, LOW_WALL_M, places=3)

    def test_a_wall_the_survey_cannot_see_is_low(self):
        """Without the survey, or under a tree's crown, which the survey sees
        instead: the class's unmeasured height, well under the old two
        metres."""
        from src.walls import WALL_CLASSES, WallSurvey

        wall = shapely.box(0.0, 0.0, 10.0, 0.3)
        blind = WallSurvey(Terrain(lambda x, y: 2.0))
        stand = blind.stand(wall, self._style())
        self.assertEqual(stand.style.height_m, WALL_CLASSES["wall"].unmeasured_m)
        self.assertEqual(blind.records[-1].source, "default")
        self.assertEqual(stand.style.material, "stone")

        under_a_tree = WallSurvey(
            Terrain(lambda x, y: 2.0),
            surface_at=raster(lambda x, y: np.full(np.shape(x), 14.0)),
            survey_at=raster(lambda x, y: np.where((y > 0.0) & (y < 0.5), NAN, 2.0)),
            trees=[tree(5.0, 0.0, 8.0)],
        )
        stand = under_a_tree.stand(wall, self._style())
        self.assertEqual(under_a_tree.records[-1].source, "default")
        self.assertLessEqual(stand.style.height_m, 1.2)

    def test_a_roof_beside_the_wall_is_not_its_top(self):
        """Against a building the survey reads the roof's edge."""
        from src.walls import WallSurvey

        house = shapely.box(0.0, 0.3, 10.0, 8.0)
        survey = WallSurvey(
            Terrain(lambda x, y: 2.0),
            surface_at=raster(lambda x, y: np.where(y > 0.0, 12.0, 2.0)),
            survey_at=raster(lambda x, y: np.where(y > -0.5, NAN, 2.0)),
            footprints_under=lambda polygon: house if polygon.intersects(house) else None,
        )
        survey.stand(shapely.box(0.0, 0.0, 10.0, 0.3), self._style())
        self.assertEqual(survey.records[-1].source, "default")

    def test_the_config_sets_a_class_by_its_name(self):
        from src.walls import WallSurvey

        survey = WallSurvey(Terrain(lambda x, y: 2.0), heights={"tree_bench": 0.6},
                            trees=[tree(0.0, 0.0, 1.0)])
        stand = survey.stand(ring_wall(), self._style())
        self.assertEqual(stand.style.name, "tree_bench")
        self.assertEqual(stand.style.height_m, 0.6)
        self.assertEqual(survey.records[-1].source, "config")


class TestWallClasses(unittest.TestCase):
    """What a wall is, told by its shape and what lies beside it."""

    _style = staticmethod(TestWallHeights._style)

    def test_a_ring_round_a_tree_is_a_stone_bench(self):
        """The Vredenburg benches: a 0.6 m ring round a tree, which the
        survey sees 0.6 m up. A bench is no taller than 0.45 m, and stone."""
        from src.walls import WALL_CLASSES, WallSurvey

        def on_ring(x, y):
            r = np.hypot(x, y)
            return (r > 1.3) & (r < 2.1)

        survey = WallSurvey(
            Terrain(lambda x, y: 3.7),
            surface_at=raster(lambda x, y: np.where(on_ring(x, y), 4.3, 3.7)),
            survey_at=raster(lambda x, y: np.where(on_ring(x, y), NAN, 3.7)),
            trees=[tree(0.0, 0.0, 1.0)],
        )
        stand = survey.stand(ring_wall(), self._style())
        self.assertEqual(stand.style.name, "tree_bench")
        self.assertEqual(stand.style.height_m, WALL_CLASSES["tree_bench"].highest_m)
        self.assertEqual(stand.style.material, WALL_CLASSES["tree_bench"].material)

    def test_a_ring_round_a_planting_bed_is_a_bench_too(self):
        from src.layered import GRASS, GroundArea
        from src.walls import WallSurvey

        bed = np.asarray(shapely.Point(0.0, 0.0).buffer(1.4).exterior.coords)
        survey = WallSurvey(Terrain(lambda x, y: 3.7), areas=[GroundArea([bed], GRASS, "Beplanting")])
        self.assertEqual(survey.stand(ring_wall(), self._style()).style.name, "tree_bench")

    def test_a_walled_garden_is_no_bench(self):
        """A ring round a lawn the size of a garden is a garden wall."""
        from src.walls import WallSurvey

        survey = WallSurvey(Terrain(lambda x, y: 3.7), trees=[tree(0.0, 0.0, 1.0)])
        self.assertEqual(survey.stand(ring_wall(6.0, 5.6), self._style()).style.name, "wall")

    def test_a_pond_rim_stands_over_the_square_not_on_the_bed(self):
        """The ground is cut to the bed under the water. A rim stood on it,
        two metres tall, stood a metre and a half over the square; its top is
        a hand over the square and its foot in the water."""
        from src.barriers import _extrude_rings
        from src.surfaces import WaterBody
        from src.walls import WallSurvey

        pond = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]])
        rim = shapely.box(-0.4, 0.0, 0.0, 10.0)
        land, on_rim = (lambda x, y: x < -0.5), (lambda x, y: (x > -0.5) & (x < 0.0))
        survey = WallSurvey(
            Terrain(lambda x, y: np.where(x > 0.0, 1.0, 2.5)),
            surface_at=raster(lambda x, y: np.where(on_rim(x, y), 2.7, np.where(land(x, y), 2.5, 2.3))),
            survey_at=raster(lambda x, y: np.where(land(x, y), 2.5, NAN)),
            water=[WaterBody([pond], 2.3, 100.0, True)],
        )
        style, ground, base = survey.stand(rim, self._style())
        self.assertEqual(style.name, "water_rim")
        self.assertAlmostEqual(style.height_m, 0.2, places=3)
        vertices, _, _ = _extrude_rings(
            [np.asarray(rim.exterior.coords)], ground, style, base=base
        )
        self.assertAlmostEqual(float(vertices[:, 2].max()), 2.7, places=3)
        self.assertAlmostEqual(float(vertices[:, 2].min()), 2.3 - 0.15, places=3)

    def test_a_strip_between_two_pools_is_flush_with_the_water(self):
        """Three metres of wall stood on the cut bed between two pools."""
        from src.barriers import _extrude_rings
        from src.surfaces import WaterBody
        from src.walls import WALL_CLASSES, WallSurvey

        west = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]])
        east = west + np.array([10.15, 0.0])
        strip = shapely.box(10.0, 0.0, 10.15, 10.0)
        survey = WallSurvey(
            Terrain(lambda x, y: 1.0),
            water=[WaterBody([west], 2.3, 100.0, True), WaterBody([east], 2.3, 100.0, True)],
        )
        style, ground, base = survey.stand(strip, self._style())
        self.assertEqual(style.name, "water_strip")
        vertices, _, _ = _extrude_rings([np.asarray(strip.exterior.coords)], ground, style, base=base)
        self.assertAlmostEqual(
            float(vertices[:, 2].max()), 2.3 + WALL_CLASSES["water_strip"].unmeasured_m, places=3
        )
        self.assertGreater(float(vertices[:, 2].min()), 2.0)

    def test_a_canal_wall_behind_the_quay_is_a_wall(self):
        """Water two metres off, behind the quay: not a rim."""
        from src.surfaces import WaterBody
        from src.walls import WallSurvey

        canal = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]])
        survey = WallSurvey(Terrain(lambda x, y: 2.5), water=[WaterBody([canal], 0.5, 100.0, True)])
        wall = shapely.box(-2.4, 0.0, -2.0, 10.0)
        self.assertEqual(survey.stand(wall, self._style()).style.name, "wall")

    def test_a_wall_along_a_ramp_holds_the_street_up(self):
        """A wall along a ramp down to a garage, the street 3 m over the ramp
        floor: its top over the street, its foot on the floor."""
        from src.barriers import _extrude_rings
        from src.layered import ROAD, GroundArea
        from src.walls import WallSurvey

        def bare(x, y):
            return np.where(y > 0.0, 3.5, np.where(y < -0.5, 0.5, NAN))

        ramp = np.array([[0.0, -10.0], [20.0, -10.0], [20.0, -0.4], [0.0, -0.4], [0.0, -10.0]])
        survey = WallSurvey(
            Terrain(lambda x, y: np.where(y >= -0.2, 3.5, 0.5)),
            surface_at=raster(lambda x, y: np.where(np.isnan(bare(x, y)), 3.9, bare(x, y))),
            survey_at=raster(bare),
            areas=[GroundArea([ramp], ROAD, "Asfalt", -1)],
        )
        wall = shapely.box(0.0, -0.4, 20.0, 0.0)
        style, ground, base = survey.stand(wall, self._style())
        self.assertEqual(style.name, "retaining_wall")
        self.assertEqual(style.material, "concrete")
        self.assertAlmostEqual(style.height_m, 0.4, places=3)
        vertices, _, _ = _extrude_rings([np.asarray(wall.exterior.coords)], ground, style, base=base)
        self.assertAlmostEqual(float(vertices[:, 2].max()), 3.9, places=3)
        self.assertAlmostEqual(float(vertices[:, 2].min()), 0.5 - 0.15, places=3)

    @staticmethod
    def _at_a_wharf(on_top):
        """A survey of a wharf's edge: the street at 5 m for y over 0, the
        wharf at 1 m under it, `on_top` read over the wall across y = 0."""
        from src.walls import WallSurvey

        def bare(x, y):
            return np.where(np.abs(y) < 0.4, NAN, np.where(y > 0.0, 5.0, 1.0))

        return WallSurvey(
            Terrain(lambda x, y: np.where(y >= 0.0, 5.0, 1.0)),
            surface_at=raster(lambda x, y: np.where(np.abs(y) < 0.4, on_top, bare(x, y))),
            survey_at=raster(bare),
        )

    def test_a_wall_at_a_step_stands_over_its_higher_side(self):
        """A wall along a wharf's edge, the street 4 m over the wharf: 0.6 m
        over the street, its foot down to the wharf where it hangs over it.
        On the ground under it, it took the middle of the step for its
        ground and stood 2 m over the street."""
        from src.barriers import _extrude_rings

        survey = self._at_a_wharf(5.6)
        wall = shapely.box(0.0, -0.3, 6.0, 0.3)
        style, ground, base = survey.stand(wall, self._style())
        self.assertEqual(style.name, "step_wall")
        self.assertAlmostEqual(style.height_m, 0.6, places=3)
        self.assertAlmostEqual(survey.records[-1].model_top_nap, 5.6, places=3)
        vertices, _, _ = _extrude_rings([np.asarray(wall.exterior.coords)], ground, style, base=base)
        self.assertAlmostEqual(float(vertices[:, 2].max()), 5.6, places=3)
        self.assertAlmostEqual(float(vertices[:, 2].min()), 1.0 - 0.15, places=3)

    def test_a_long_wall_that_ends_at_a_bridge_is_no_wing_wall(self):
        """The last 3 m of the wall between the tracks and the tram at Utrecht
        Centraal meet a bridge, and all 78 m went up as its parapet."""
        from src.walls import WallSurvey

        survey = WallSurvey(
            Terrain(lambda x, y: 4.0),
            deck_at=lambda x, y, reach=0.0: np.where(np.asarray(x, dtype=float) > -reach, 4.2, NAN),
        )
        for length, wing in ((8.0, True), (78.0, False)):
            line = {"type": "LineString", "coordinates": [[-length, 0.0], [0.0, 0.0]]}
            self.assertEqual(survey.is_wing(line), wing, f"{length} m")

    def test_a_post_at_a_step_stands_on_the_street(self):
        """A 0.6 m post on the same edge, the survey over it reading a crown
        at 8.4 m: a post no taller than a railing's, on the street, not a
        column from the wharf up."""
        from src.barriers import _extrude_rings
        from src.walls import WALL_CLASSES

        survey = self._at_a_wharf(8.4)
        post = shapely.box(0.0, -0.3, 0.6, 0.3)
        style, ground, base = survey.stand(post, self._style())
        self.assertEqual(style.name, "post")
        self.assertAlmostEqual(style.height_m, WALL_CLASSES["post"].highest_m, places=3)
        vertices, _, _ = _extrude_rings([np.asarray(post.exterior.coords)], ground, style, base=base)
        self.assertAlmostEqual(float(vertices[:, 2].max()), 5.0 + 1.2, places=3)
        self.assertAlmostEqual(float(vertices[:, 2].min()), 5.0 - 0.15, places=3)

    def test_a_wall_over_a_tunnel_stays_a_wall(self):
        """A road part below the ground with no fall beside the wall is a
        tunnel under it, not a ramp beside it."""
        from src.layered import ROAD, GroundArea
        from src.walls import WallSurvey

        tunnel = np.array([[0.0, -10.0], [20.0, -10.0], [20.0, -0.4], [0.0, -0.4], [0.0, -10.0]])
        survey = WallSurvey(
            Terrain(lambda x, y: 3.5),
            surface_at=raster(lambda x, y: np.full(np.shape(x), 3.5)),
            survey_at=raster(lambda x, y: np.full(np.shape(x), 3.5)),
            areas=[GroundArea([tunnel], ROAD, "Asfalt", -1)],
        )
        self.assertEqual(survey.stand(shapely.box(0.0, -0.4, 20.0, 0.0), self._style()).style.name, "wall")


class TestWallsInTheBuild(unittest.TestCase):
    """`build_barriers` stands the walls on the ground through the survey."""

    def test_the_walls_on_the_ground_are_classed_and_counted(self):
        import src.barriers as barriers_module
        from src.geo import BBox
        from src.surfaces import SurfaceSet, WaterBody

        pond = np.array([[50.0, 50.0], [60.0, 50.0], [60.0, 60.0], [50.0, 60.0], [50.0, 50.0]])
        bench = ring_wall()
        bench = shapely.affinity.translate(bench, 20.0, 20.0)
        polygons = [
            {"properties": {"type": "muur", "relatieve_hoogteligging": 0},
             "geometry": shapely.geometry.mapping(bench)},
            {"properties": {"type": "muur", "relatieve_hoogteligging": 0},
             "geometry": shapely.geometry.mapping(shapely.box(49.6, 50.0, 50.0, 60.0))},
        ]
        lines = [
            {"properties": {"type": "muur", "relatieve_hoogteligging": 0},
             "geometry": {"type": "LineString", "coordinates": [[70, 20], [70, 40]]}},
        ]

        def fake_fetch(collection, bbox, class_field=None, **kw):
            return {"scheiding_vlak": polygons, "scheiding_lijn": lines}.get(collection, []), {}

        with tempfile.TemporaryDirectory() as tmp:
            built = barriers_module.build_barriers(
                Plan.of(BBox(0.0, 0.0, 100.0, 100.0), fake_fetch), Path(tmp),
                barriers_cfg={"page_limit": 10, "timeout_s": 1,
                              "max_retries": 1, "max_pages": 1},
                terrain=Terrain(lambda x, y: 2.5),
                trees=[tree(20.0, 20.0, 1.0)],
                surfaces=SurfaceSet(water=[WaterBody([pond], 2.3, 100.0, True)]),
            )
        self.assertEqual(sorted(built.kind_names), ["tree_bench", "wall", "water_rim"])
        walls = built.stats()["walls_on_the_ground"]
        self.assertEqual((walls["count"], walls["tree_bench"], walls["water_rim"], walls["wall"]), (3, 1, 1, 1))
        self.assertEqual(walls["height_from_default"], 3)
        self.assertLessEqual(float(built.vertices[:, 2].max()), 2.5 + 0.8 + 1e-6)

    def test_a_noise_barrier_stands_on_the_wall_under_it(self):
        """On the edge of the yard by Utrecht Centraal it wavered between the
        yard and the path below, 3.5 m, as the line the BGT draws did."""
        import src.barriers as barriers_module
        from src.geo import BBox

        lines = [{"properties": {"type": "geluidsscherm", "relatieve_hoogteligging": 0},
                  "geometry": {"type": "LineString",
                               "coordinates": [[10 + 2 * i, 50 + 0.1 * (-1) ** i] for i in range(21)]}}]

        def fake_fetch(collection, bbox, class_field=None, **kw):
            return {"scheiding_lijn": lines}.get(collection, []), {}

        feet = {}
        for name, held in (("held", [shapely.box(0.0, 49.8, 100.0, 50.2)]), ("plain", [])):
            with tempfile.TemporaryDirectory() as tmp:
                built = barriers_module.build_barriers(
                    Plan.of(BBox(0.0, 0.0, 100.0, 100.0), fake_fetch), Path(tmp),
                    barriers_cfg={"page_limit": 10, "timeout_s": 1, "max_retries": 1, "max_pages": 1},
                    terrain=Terrain(lambda x, y: np.where(y > 50.0, 4.0, 1.0)), held=held,
                )
            self.assertEqual(list(built.kind_names), ["noise_barrier"])
            feet[name] = np.ptp(built.vertices[:, 2])
        self.assertLess(feet["held"], 3.5)
        self.assertGreater(feet["plain"], 5.5)

    def test_blender_draws_each_face_in_its_own_patch(self):
        """A wall under a metre is stone and one over it brick, and both are
        the one object `Barriers_wall`."""
        from src.barriers import AREA_STYLES, _extrude_rings
        from tests.helpers import _stubbed_process

        flat = lambda x, y: np.zeros(len(np.atleast_1d(x)))  # noqa: E731
        style = AREA_STYLES[("scheiding_vlak", "muur")]
        low, low_tris, _ = _extrude_rings([np.array([[0, 0], [9, 0], [9, 0.3], [0, 0.3]], float)], flat, style)
        high, high_tris, _ = _extrude_rings([np.array([[0, 5], [9, 5], [9, 5.3], [0, 5.3]], float)], flat, style)
        vertices = np.vstack([low, high])
        triangles = np.vstack([low_tris, high_tris + len(low)]).astype(np.int32)
        material = np.repeat([0, 1], [len(low_tris), len(high_tris)]).astype(np.int32)
        made = []
        namespace = _stubbed_process(lambda name, *args, **kw: made.append((name, args)))
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(
                Path(tmp) / "barriers.npz", vertices=vertices, triangles=triangles,
                material=material, kind=np.zeros(len(triangles), np.int32), uv=np.zeros((len(vertices), 2)),
                material_names=np.array(["stone", "brick"], dtype=str),
                kind_names=np.array(["wall"], dtype=str), see_through=np.array([], dtype=str),
            )
            scene = {
                "origin_rd": [0.0, 0.0], "ground_z_offset_nap": 0.0,
                "barriers": {"file": "barriers.npz"},
                "furniture": {"atlas_uv": {"stone": (0.1, 0.1), "brick": (0.9, 0.9)}},
            }
            namespace["build_barriers"](scene, Path(tmp), "M")
        (name, args), = made
        self.assertEqual(name, "Barriers_wall")
        loop_uv = np.asarray(args[4])
        seen = {tuple(np.round(uv, 3)) for uv in loop_uv}
        self.assertEqual(seen, {(0.1, 0.1), (0.9, 0.9)})


class TestWallChecks(unittest.TestCase):
    """The walls' own checks in validation.json."""

    @staticmethod
    def _barriers(kind="wall", foot=0.0, walls=()):
        from src.barriers import BarrierSet, LINE_STYLES, _sweep_line

        style = LINE_STYLES[("scheiding_lijn", "muur")]
        vertices, triangles, _ = _sweep_line(
            np.array([[0.0, 0.0], [10.0, 0.0]]), lambda x, y: np.full(np.shape(x), foot), style
        )
        return BarrierSet(
            vertices=vertices, triangles=triangles.astype(np.int32),
            kind=np.zeros(len(triangles), np.int32), material=np.zeros(len(triangles), np.int32),
            kind_names=[kind], material_names=["stone"], walls=list(walls),
        )

    @staticmethod
    def _run(barriers, ground=0.0):
        from src.checks import CheckReport, check_barriers

        report = CheckReport()
        check_barriers(report, barriers, lambda x, y: np.full(np.shape(x), ground))
        return {c.name: c for c in report.checks}

    def test_the_walls_stand_as_tall_as_the_survey_sees_them(self):
        from src.walls import WallRecord

        near = [WallRecord("wall", 1.0, "survey", 3.0, 3.1, 0.0, 0.0)] * 9
        far = [WallRecord("wall", 3.5, "survey", 9.0, 5.5, 4.0, 2.0)]
        checks = self._run(self._barriers(walls=near + far))
        self.assertTrue(checks["walls_stand_as_tall_as_the_survey_sees_them"].passed)
        checks = self._run(self._barriers(walls=near[:3] + far * 2))
        check = checks["walls_stand_as_tall_as_the_survey_sees_them"]
        self.assertFalse(check.passed)
        self.assertEqual(check.severity, "warning")
        self.assertIn("4.0, 2.0", check.detail)

    def test_no_wall_the_survey_cannot_see_is_tall(self):
        from src.walls import WallRecord

        low = WallRecord("wall", 0.8, "default", NAN, NAN, 0.0, 0.0)
        tall = WallRecord("wall", 2.0, "default", NAN, NAN, 7.0, 8.0)
        self.assertTrue(self._run(self._barriers(walls=[low]))["unmeasured_walls_are_low"].passed)
        check = self._run(self._barriers(walls=[low, tall]))["unmeasured_walls_are_low"]
        self.assertFalse(check.passed)
        self.assertEqual(check.severity, "error")

    def test_a_retaining_walls_foot_may_go_down_to_the_ramp(self):
        """Its foot is on the ramp floor, three metres under the street it
        holds up; a garden wall's there has sunk out of sight."""
        for kind in ("wall", "step_wall"):
            sunk = self._run(self._barriers(kind, foot=-3.0))["barriers_sit_on_the_ground"]
            self.assertFalse(sunk.passed, kind)
        reaching = self._run(self._barriers("retaining_wall", foot=-3.0))["barriers_sit_on_the_ground"]
        self.assertTrue(reaching.passed)


class TestRaisedBarriers(unittest.TestCase):
    def test_a_raised_wall_is_drawn_only_where_its_deck_is(self):
        """A fence 100 m long over a deck 10 m wide: the 10 m over it stays,
        the rest would stand on the ground; with no deck, none of it."""
        import shapely

        from src.barriers import _carried_part

        deck = shapely.box(45, -5, 55, 5)
        deck_at = lambda x, y: np.where(shapely.contains_xy(deck, np.asarray(x), np.asarray(y)), 6.0, np.nan)
        fence = {"type": "LineString", "coordinates": [[0, 0], [100, 0]]}
        part = shapely.geometry.shape(_carried_part(fence, deck_at))
        self.assertAlmostEqual(part.length, 10.0, delta=1.0)
        self.assertGreaterEqual(part.bounds[0], 44.0)
        self.assertLessEqual(part.bounds[2], 56.0)
        inside = {"type": "LineString", "coordinates": [[46, 0], [54, 0]]}
        self.assertIs(_carried_part(inside, deck_at), inside)
        self.assertIsNone(_carried_part(fence, lambda x, y: np.full(np.shape(x), np.nan)))

    def test_it_stands_at_the_decks_height_just_past_its_edge(self):
        """Off the deck by half a metre: still the deck's height. Further off
        there is no deck, and nothing is made up."""
        import shapely

        from src.barriers import deck_beside

        deck = shapely.box(45, -5, 55, 5)
        deck_at = lambda x, y: np.where(shapely.contains_xy(deck, np.asarray(x), np.asarray(y)), 6.0, np.nan)
        z = deck_beside(deck_at)(np.array([50.0, 55.5, 44.4, 60.0]), np.zeros(4))
        np.testing.assert_array_equal(z, [6.0, 6.0, 6.0, np.nan])

    def test_a_fence_is_cut_to_its_deck_and_a_canopy_is_not(self):
        """A fence and a canopy, both over the ground and 40 m long, with a
        deck under their first 10 m: the fence, a railing up there, is drawn
        there only; the
        canopy hangs on its own posts and is drawn whole."""
        import src.barriers as barriers_module
        from src.geo import BBox

        deck = shapely.box(0, -5, 10, 25)
        deck_at = lambda x, y, reach=0.6: np.where(  # noqa: E731
            shapely.dwithin(deck, shapely.points(np.atleast_1d(x), np.atleast_1d(y)), reach), 6.0, np.nan)
        polygons = [{"properties": {"type": "overkapping", "relatieve_hoogteligging": 1},
                     "geometry": shapely.geometry.mapping(shapely.box(0, 10, 40, 20))}]
        lines = [{"properties": {"type": "hek", "relatieve_hoogteligging": 1},
                  "geometry": {"type": "LineString", "coordinates": [[0, 0], [40, 0]]}}]

        def fake_fetch(collection, bbox, class_field=None, **kw):
            return {"scheiding_vlak": [], "scheiding_lijn": lines,
                    "overigbouwwerk": polygons}.get(collection, []), {}

        with tempfile.TemporaryDirectory() as tmp:
            built = barriers_module.build_barriers(
                Plan.of(BBox(-10.0, -10.0, 60.0, 60.0), fake_fetch), Path(tmp),
                barriers_cfg={"page_limit": 10, "timeout_s": 1, "max_retries": 1, "max_pages": 1},
                terrain=Terrain(lambda x, y: 1.0), deck_at=deck_at,
            )
        names = list(built.kind_names)
        for name, reach in (("railing", 11.0), ("canopy", 40.0)):
            xs = built.vertices[built.triangles[built.kind == names.index(name)]][..., 0]
            self.assertAlmostEqual(float(xs.max()), reach, delta=1.0, msg=name)


if __name__ == "__main__":
    unittest.main()
