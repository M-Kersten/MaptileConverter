"""Tests for blender/maptile_tools.py."""

import unittest

import numpy as np

from tests.helpers import REPO_ROOT, _layered_fixture


class TestMaptileTools(unittest.TestCase):
    """The tools in the .blend fit the terrain the way the pipeline did."""

    @staticmethod
    def _tools():
        import re

        source = (REPO_ROOT / "blender" / "maptile_tools.py").read_text(encoding="utf-8")
        namespace = {"np": np}
        # The plain constants: a number or a quoted name on one line.
        for line in re.findall(r"\n([A-Z_]+ = (?:[-0-9.]+|\"[^\"\n]*\"))(?=\n)", source):
            exec(line, namespace)  # noqa: S102 - our own source
        for pattern in (r"\nclass TriangleLocator:.*?\n(?=\ndef |\nclass )",
                        r"\ndef fit_terrain\(.*?\n(?=\ndef |\nclass )"):
            body = re.search(pattern, source, re.S)
            exec(body.group(0), namespace)  # noqa: S102 - our own source
        return namespace

    def test_the_constants_agree_with_the_pipeline(self):
        from src import elevation

        self.assertEqual(self._tools()["HIDDEN_VERTEX_WEIGHT"], elevation.HIDDEN_VERTEX_WEIGHT)

    @staticmethod
    def _ground():
        """The layered ground of `_layered_fixture`, as built."""
        from src.layered import build_layered_ground

        terrain, areas = _layered_fixture()
        terrain.mesh = build_layered_ground(terrain, areas, prefix="T").mesh
        return terrain

    def test_fitting_in_blender_is_fitting_in_the_pipeline(self):
        """On the ground as built: same point location, same correction, the
        same vertices kept back for being in sight."""
        import copy

        from src.elevation import lower_under
        from src.terrain_mesh import ROAD

        terrain = self._ground()
        mesh = copy.deepcopy(terrain.mesh)
        # Points along the street, under the ground there: it has to give way.
        rng = np.random.default_rng(5)
        x = rng.uniform(1005.0, 1155.0, 600)
        y = rng.uniform(2076.0, 2084.0, 600)
        points = np.column_stack([x, y, terrain.ground(x, y) - 0.3])
        lower_under(terrain, points, clearance_m=0.05, under="the test")

        # The triangles as the tool reads them from Blender: each face fanned
        # from its first corner, which for a quad is the export's own split.
        sizes = mesh.face_sizes.astype(np.int64)
        fans = sizes - 2
        face = np.repeat(np.arange(len(sizes)), fans)
        step = np.arange(int(fans.sum())) - np.repeat(np.cumsum(fans) - fans, fans) + 1
        first = mesh.loop_starts[face]
        loops = mesh.face_loops
        triangles = np.column_stack([loops[first], loops[first + step], loops[first + step + 1]])
        visible = np.zeros(len(mesh.vertices), dtype=bool)
        face_of_loop = np.repeat(np.arange(len(sizes)), sizes)
        visible[loops[mesh.face_kind[face_of_loop] != ROAD]] = True

        fitted, moved = self._tools()["fit_terrain"](
            mesh.vertices, triangles, visible, points, 0.05, mesh.locator_cell
        )
        np.testing.assert_allclose(fitted, terrain.mesh.vertices[:, 2], atol=1e-6)
        self.assertGreater(moved, 0)

    def test_the_tools_find_points_as_the_pipeline_does(self):
        from src.terrain_mesh import TriangleLocator

        mesh = self._ground().mesh
        triangles, _ = mesh.triangles()
        xy = mesh.vertices[:, :2]
        bounds = (*xy.min(axis=0), *xy.max(axis=0))
        rng = np.random.default_rng(8)
        x = rng.uniform(bounds[0] - 5, bounds[2] + 5, 4000)
        y = rng.uniform(bounds[1] - 5, bounds[3] + 5, 4000)
        ours = TriangleLocator(xy, triangles, cell=2.0, bounds=bounds).locate(x, y)
        theirs = self._tools()["TriangleLocator"](xy, triangles, cell=2.0, bounds=bounds).locate(x, y)
        np.testing.assert_array_equal(ours[0], theirs[0])
        np.testing.assert_allclose(ours[1], theirs[1])


class TestProblemFinder(unittest.TestCase):
    """The Problem areas scan in the TerreinLab tab, run without Blender."""

    @staticmethod
    def _scan():
        import ast

        source = (REPO_ROOT / "blender" / "maptile_tools.py").read_text(encoding="utf-8")
        namespace = {"np": np}
        wanted = {"face_problems", "_loop_geometry", "boundary_vertices", "seam_vertices",
                  "problem_spots", "GROUND_ROLES"}
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                exec(compile(ast.Module([node], []), "maptile_tools.py", "exec"), namespace)
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and (
                    node.targets[0].id.isupper()):
                try:
                    exec(compile(ast.Module([node], []), "maptile_tools.py", "exec"), namespace)
                except NameError:
                    pass
        return namespace

    @staticmethod
    def _mesh(faces):
        """Blender's arrays for a list of faces given as vertex index lists."""
        loops = np.concatenate([np.asarray(f) for f in faces])
        total = np.array([len(f) for f in faces])
        start = np.concatenate([[0], np.cumsum(total)[:-1]])
        return loops, start, total

    def test_a_long_thin_triangle_is_a_sliver_and_a_square_is_not(self):
        scan = self._scan()
        co = np.array([[0, 0, 0], [20, 0, 0], [20, 0.5, 0], [0, 4, 0], [4, 4, 0]], float)
        loops, start, total = self._mesh([[0, 1, 2], [0, 1, 4, 3]])
        found, _ = scan["face_problems"](co, loops, start, total, ground=True)
        self.assertEqual(found["sliver"].tolist(), [True, False])
        # A small one is not worth a modeller's look.
        tiny = co * 0.02
        found, _ = scan["face_problems"](tiny, loops, start, total, ground=True)
        self.assertFalse(found["sliver"][0])

    def test_ngons_and_ground_facing_down(self):
        scan = self._scan()
        co = np.array([[0, 0, 0], [4, 0, 0], [6, 2, 0], [4, 4, 0], [0, 4, 0]], float)
        up = [0, 1, 2, 3, 4]
        loops, start, total = self._mesh([up, up[::-1]])
        found, _ = scan["face_problems"](co, loops, start, total, ground=True)
        self.assertEqual(found["ngon"].tolist(), [True, True])
        self.assertEqual(found["flipped"].tolist(), [False, True])

    def test_a_face_wound_against_its_neighbour_is_flipped(self):
        """Barriers are closed solids: a face that disagrees with its
        neighbour about their shared edge is inside out, whichever way it faces."""
        scan = self._scan()
        co = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
        found, _ = scan["face_problems"](co, *self._mesh([[0, 1, 2], [0, 2, 3]]), ground=False)
        self.assertFalse(found["flipped"].any())
        found, _ = scan["face_problems"](co, *self._mesh([[0, 1, 2], [0, 3, 2]]), ground=False)
        self.assertTrue(found["flipped"].all())

    def test_too_many_vertices_in_one_square(self):
        scan = self._scan()
        # A fan of 40 thin triangles in one 5 m square, and one plain quad.
        fan_points = [[1.0, 1.0, 0.0]] + [[1.0 + 3 * np.cos(a), 1.0 + 3 * np.sin(a), 0.0]
                                          for a in np.linspace(0, 1.4, 41)]
        quad = [[20, 20, 0], [24, 20, 0], [24, 24, 0], [20, 24, 0]]
        co = np.array(fan_points + quad, float)
        faces = [[0, k, k + 1] for k in range(1, 41)] + [[42, 43, 44, 45]]
        loops, start, total = self._mesh(faces)
        found, _ = scan["face_problems"](co, loops, start, total, ground=True,
                                         cell_m=5.0, max_vertices=30)
        self.assertTrue(found["dense"][:40].all())
        self.assertFalse(found["dense"][40])

    def test_an_upright_wall_is_counted_by_place(self):
        """A wall's top and bottom corner are one place in the plan: counted
        twice, every fence was too dense for standing upright."""
        scan = self._scan()
        xs = np.linspace(0.5, 4.5, 20)
        bottom = np.column_stack([xs, np.full(20, 1.0), np.zeros(20)])
        top = bottom + [0.0, 0.0, 2.0]
        co = np.vstack([bottom, top])
        faces = [[k, k + 1, 21 + k, 20 + k] for k in range(19)]
        found, _ = scan["face_problems"](co, *self._mesh(faces), ground=False,
                                         cell_m=5.0, max_vertices=30)
        self.assertFalse(found["dense"].any())

    def test_vertices_moved_off_the_survey(self):
        scan = self._scan()
        co = np.array([[0, 0, 0.0], [4, 0, 0.0], [4, 4, 0.9], [0, 4, 0.0]], float)
        loops, start, total = self._mesh([[0, 1, 2, 3]])
        found, _ = scan["face_problems"](co, loops, start, total, ground=True,
                                         surveyed_z=np.zeros(4), moved_m=0.5)
        self.assertTrue(found["moved"][0])
        found, _ = scan["face_problems"](co, loops, start, total, ground=True,
                                         surveyed_z=co[:, 2], moved_m=0.5)
        self.assertFalse(found["moved"][0])

    def test_seams_between_ground_pieces(self):
        """Two pieces of one sheet meet vertex for vertex. A vertex in the
        middle of the neighbour's edge is a T-junction; a partner at another
        height is a step. The outside of the tile is not a seam."""
        scan = self._scan()
        left = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], float)
        right = np.array([[10, 0, 0], [20, 0, 0], [20, 10, 0], [10, 10, 0]], float)
        quad = self._mesh([[0, 1, 2, 3]])
        pieces = [(left, scan["boundary_vertices"](*quad)),
                  (right, scan["boundary_vertices"](*quad))]
        self.assertEqual([len(s) for s in scan["seam_vertices"](pieces)], [0, 0])

        # The right piece split at (10, 5): a T-junction against the left one.
        right_t = np.array([[10, 0, 0], [20, 0, 0], [20, 10, 0], [10, 10, 0], [10, 5, 0]], float)
        mesh_t = self._mesh([[0, 1, 2, 3, 4]])
        pieces = [(left, scan["boundary_vertices"](*quad)),
                  (right_t, scan["boundary_vertices"](*mesh_t))]
        seams = scan["seam_vertices"](pieces)
        self.assertEqual(seams[0].tolist(), [])
        self.assertEqual(seams[1].tolist(), [4])

        # A step: both pieces share (10, 5), the right one 30 cm higher there.
        left_5 = np.array([[0, 0, 0], [10, 0, 0], [10, 5, 0], [10, 10, 0], [0, 10, 0]], float)
        right_5 = np.array([[10, 0, 0], [20, 0, 0], [20, 10, 0], [10, 10, 0], [10, 5, 0.3]], float)
        pentagon = self._mesh([[0, 1, 2, 3, 4]])
        pieces = [(left_5, scan["boundary_vertices"](*pentagon)),
                  (right_5, scan["boundary_vertices"](*pentagon))]
        seams = scan["seam_vertices"](pieces)
        self.assertEqual((seams[0].tolist(), seams[1].tolist()), ([2], [4]))

    def test_spots_are_worst_first(self):
        scan = self._scan()
        names = [n for n, _, _ in scan["PROBLEMS"]]
        centroids = np.array([[1, 1, 0], [2, 2, 0], [3, 1, 0], [55, 55, 0], [99, 1, 0]], float)
        mask = {n: np.zeros(5, bool) for n in names}
        mask["sliver"][:3] = True
        mask["dense"][3] = True
        spots = scan["problem_spots"]([centroids], [mask])
        self.assertEqual([s[1] for s in spots], [3, 1])
        self.assertEqual(spots[0][2], ["sliver"])
        self.assertAlmostEqual(spots[0][0][0], 2.0)

    def test_the_panel_lists_every_problem_it_draws(self):
        source = (REPO_ROOT / "blender" / "maptile_tools.py").read_text(encoding="utf-8")
        for name, _, _ in self._scan()["PROBLEMS"]:
            self.assertIn(f"show_{name}: bpy.props.BoolProperty", source)
