"""Tests of blender/scene/export.py."""

from __future__ import annotations

import unittest
from pathlib import Path

from tests.helpers import REPO_ROOT, _scene_source


def _call_keywords(path: Path, function: str, call: str) -> dict:
    """The keyword arguments of `call(...)` inside `function`, evaluated."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == function:
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call) and ast.unparse(inner.func).endswith(call):
                    return {k.arg: ast.literal_eval(k.value) for k in inner.keywords
                            if k.arg != "filepath"}
    raise AssertionError(f"{call} not found in {function}")


def _module_assignment(path: Path, name: str):
    import ast

    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            if isinstance(node.value, ast.Call):
                return {k.arg: ast.literal_eval(k.value) for k in node.value.keywords}
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path.name}")


class TestUnityExport(unittest.TestCase):
    """What the FBX promises Unity, pinned where it can be read."""

    EXPORT = REPO_ROOT / "blender" / "scene" / "export.py"
    TOOLS = REPO_ROOT / "blender" / "maptile_tools.py"

    def test_the_settings_are_the_ones_measured_to_work(self):
        settings = _module_assignment(self.EXPORT, "FBX_SETTINGS")
        self.assertEqual(settings["axis_forward"], "-Z")
        self.assertEqual(settings["axis_up"], "Y")
        self.assertEqual(settings["apply_scale_options"], "FBX_SCALE_ALL")
        # Apply Transform cannot rewrite a mesh the tree instances share, and
        # left them at their Blender coordinates in Unity's frame.
        self.assertFalse(settings["bake_space_transform"])
        # Empties carry the hierarchy; render modifiers carry the triangulation.
        self.assertEqual(settings["object_types"], {"MESH", "EMPTY"})
        self.assertTrue(settings["use_mesh_modifiers"])
        self.assertTrue(settings["use_mesh_modifiers_render"])
        self.assertTrue(settings["use_custom_props"])

    def test_a_re_export_from_the_tools_matches_the_pipeline(self):
        settings = _module_assignment(self.EXPORT, "FBX_SETTINGS")
        tools = _call_keywords(self.TOOLS, "export_unity_fbx", "export_scene.fbx")
        self.assertEqual(tools, settings)

    def test_the_export_splits_quads_the_way_things_were_placed(self):
        """Trees and lamp posts were placed on each terrain square split south-
        west to north-east; Blender's FIXED method splits first corner to
        third, and the terrain's squares are wound from the south-west."""
        import ast

        source = _scene_source()
        self.assertIn('modifier.quad_method = quads', source)
        tree = ast.parse(source)
        for name in ("build_terrain", "build_roads"):
            body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
            calls = [
                c for c in ast.walk(body)
                if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "_triangulate_on_export"
            ]
            self.assertTrue(calls, f"{name} does not triangulate for export")
            for call in calls:
                quads = {k.arg: ast.literal_eval(k.value) for k in call.keywords}.get("quads")
                self.assertEqual(quads, "FIXED", name)
        # And the winding: bottom-left, bottom-right, top-right, top-left.
        self.assertIn("bottom_left + 1,\n            bottom_left + n + 1,", source)

    def test_every_layer_is_gathered_under_a_parent(self):
        source = _scene_source()
        for layer in ('_Layer("Roads", "Roads")', '_Layer("Buildings", "Buildings")',
                      '_Layer("Trees", "Trees")', '_Layer("Collision", "Collision")'):
            self.assertIn(layer, source)
