"""Tests of blender/scene/main.py: what the Blender scripts may import."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from tests.helpers import REPO_ROOT


class TestBlenderStageIsolation(unittest.TestCase):
    """The Blender scripts may only use what Blender itself bundles.

    When Blender is a real application rather than the pip module, it runs its
    own Python: none of this pipeline's dependencies are importable there. That
    cannot be caught by running the pipeline here, because the pip-bpy path
    shares this interpreter and every import resolves, so it is checked
    statically instead.
    """

    BUNDLED = {
        "bpy", "numpy", "mathutils", "bmesh", "gpu", "aud",
        "addon_utils", "bpy_extras", "bl_ui",
        # In Blender's own scripts/modules, beside bpy_extras: the problem
        # overlay in maptile_tools.py draws with it.
        "gpu_extras",
    }

    @staticmethod
    def _imported_modules(path: Path) -> set[str]:
        import ast

        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    modules.add(node.module.split(".")[0])
                elif node.level:
                    modules.add(f"<relative:{node.module}>")
        return modules

    def test_blender_scripts_import_nothing_extra(self):
        scripts = sorted((REPO_ROOT / "blender").glob("**/*.py"))
        self.assertTrue(scripts, "no Blender scripts found")
        # A script may import another Blender script -- scene/main.py builds
        # from the modules beside it, scene/export.py writes the 3D view with
        # web_export.py -- because that one is held to this same rule here.
        allowed = self.BUNDLED | set(sys.stdlib_module_names) | {s.stem for s in scripts}

        for script in scripts:
            extra = self._imported_modules(script) - allowed
            self.assertEqual(
                extra,
                set(),
                f"{script.name} imports {sorted(extra)}, which Blender does not "
                f"bundle. Move that work into src/ and pass the result through "
                f"the intermediate files.",
            )

    def test_blender_scripts_do_not_import_the_pipeline(self):
        """They read intermediate files, so they never need src/."""
        for script in sorted((REPO_ROOT / "blender").glob("**/*.py")):
            modules = self._imported_modules(script)
            self.assertNotIn("src", modules, f"{script.name} imports src")
            self.assertFalse(
                any(m.startswith("<relative:") for m in modules),
                f"{script.name} uses a relative import",
            )
