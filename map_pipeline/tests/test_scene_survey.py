"""Tests of blender/scene/survey.py."""

from __future__ import annotations

import unittest

from tests.helpers import _scene_source


class TestSurfaceRegions(unittest.TestCase):
    """The terrain has to arrive knowing which faces are road and which grass.

    Flattening a plot for a building is the operation, and it was a lasso and a
    prayer: the class of every square metre was already worked out for the land
    cover map and simply never attached to the ground.
    """

    def test_the_class_names_reach_the_blender_stage(self):
        import inspect

        from src.export import write_scene_description

        self.assertIn(
            "surface_class_names",
            inspect.signature(write_scene_description).parameters,
        )
        source = inspect.getsource(write_scene_description)
        self.assertIn('"class_names"', source)

    def test_the_pipeline_passes_the_real_names(self):
        import inspect

        import pipeline
        from src.surfaces import CLASS_NAMES

        self.assertIn("surface_class_names=", inspect.getsource(pipeline.run))
        # The names have to be usable as vertex group suffixes.
        for name in CLASS_NAMES.values():
            self.assertRegex(name, r"^[a-z][a-z0-9_]*$", f"{name!r} is not a safe name")

    def test_the_grid_terrain_is_tagged(self):
        """Wired into the terrain Blender actually builds, or the model looks
        right and is still unworkable."""
        import ast

        source = _scene_source()
        tree = ast.parse(source)
        build = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "build_terrain"
        )
        called = {
            node.func.id for node in ast.walk(build)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertIn("_tag_surface_regions", called)
        # A face attribute for exactness, vertex groups for one-click select and
        # for proportional editing, which is what levelling a plot uses.
        self.assertIn('mesh.attributes.new("surface_class", "INT", "FACE")', source)
        self.assertIn("obj.vertex_groups.new", source)
