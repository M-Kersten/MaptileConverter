"""Tests of pipeline.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


class TestFindingBlender(unittest.TestCase):
    """Blender is installed in places PATH never mentions."""

    def test_a_macos_bundle_resolves_to_its_executable(self):
        """`--blender /Applications/Blender.app` is the obvious thing to pass
        on a Mac, and it is a directory rather than a program."""
        import pipeline

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "Blender.app"
            inner = bundle / "Contents" / "MacOS" / "Blender"
            inner.parent.mkdir(parents=True)
            inner.write_text("#!/bin/sh\n")
            self.assertEqual(pipeline.blender_in_bundle(bundle), inner)
            mode, command = pipeline.find_blender(str(bundle))
            self.assertEqual(mode, "executable")
            self.assertEqual(command, [str(inner)])

    def test_a_bundle_without_the_executable_is_not_accepted(self):
        import pipeline

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "Blender.app"
            bundle.mkdir()
            self.assertIsNone(pipeline.blender_in_bundle(bundle))

    def test_the_search_covers_the_places_installers_use(self):
        import pipeline

        joined = " ".join(pipeline.BLENDER_GLOBS)
        # A macOS .app can never be found by a PATH lookup, so it has to be
        # named explicitly; same for the Windows installer's own directory.
        self.assertIn("/Applications/Blender.app/Contents/MacOS/Blender", joined)
        self.assertIn("Blender*.app", joined)
        self.assertIn("Blender Foundation", joined)

    def test_the_failure_says_where_it_looked(self):
        """The old message claimed no Blender to someone who had just installed
        it, and named neither the bundle path nor how to point at one."""
        import pipeline

        import unittest.mock as mock

        with mock.patch.object(pipeline, "search_for_blender", return_value=[]), \
                mock.patch.object(pipeline, "pip_bpy_version", return_value=None):
            with self.assertRaises(SystemExit) as caught:
                pipeline.find_blender(None)

        message = str(caught.exception)
        self.assertIn("Looked in", message)
        self.assertIn("/Applications/Blender.app", message)
        self.assertIn("CPython 3.13", message)


class TestChoosingBlender(unittest.TestCase):
    """Blender 5 wherever there is one; an older one only with a warning."""

    def _choose(self, installed, module):
        import unittest.mock as mock

        import pipeline

        with mock.patch.object(pipeline, "search_for_blender", return_value=list(installed)), \
                mock.patch.object(pipeline, "blender_version", side_effect=installed.get), \
                mock.patch.object(pipeline, "pip_bpy_version", return_value=module):
            with self.assertLogs("pipeline", level="INFO") as logs:
                mode, command = pipeline.find_blender(None)
        return mode, command, " ".join(logs.output)

    def test_an_installed_blender_5_comes_first(self):
        mode, command, said = self._choose(
            {"/opt/blender-4.2/blender": (4, 2, 3), "/opt/blender-5.2/blender": (5, 2, 3)},
            (5, 2, 3),
        )
        self.assertEqual((mode, command), ("executable", ["/opt/blender-5.2/blender"]))
        self.assertIn("5.2.3", said)

    def test_the_pip_module_wins_over_an_old_install(self):
        """The machine that still has Blender 4.2 in Program Files."""
        import sys

        mode, command, said = self._choose({"C:/Blender 4.2/blender.exe": (4, 2, 0)}, (5, 2, 3))
        self.assertEqual((mode, command), ("bpy", [sys.executable]))

    def test_an_old_blender_is_used_but_named(self):
        mode, command, said = self._choose({"/usr/bin/blender": (4, 2, 0)}, None)
        self.assertEqual(command, ["/usr/bin/blender"])
        self.assertIn("WARNING", said)
        self.assertIn("no kerbs", said)

    def test_the_versions_are_read_without_loading_blender(self):
        import pipeline

        version = pipeline.pip_bpy_version()
        self.assertTrue(version is None or isinstance(version, tuple))
        self.assertNotIn("bpy", sys.modules)


class TestBlenderMetadata(unittest.TestCase):
    """What metadata.json takes from the Blender stage's summary."""

    def test_the_materials_on_the_faces_are_passed_on(self):
        """The names the faces carry, not every material the file holds."""
        import json

        import pipeline

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            summary = {"materials": ["Asfalt", "Beton", "Gras", "M_aerial"],
                       "materials_used": ["Asfalt", "Gras", "M_aerial"],
                       "collision": {"objects": {}}}
            (work / "blender_summary.json").write_text(json.dumps(summary), encoding="utf-8")
            self.assertEqual(
                pipeline._blender_metadata(work),
                {"materials_used": ["Asfalt", "Gras", "M_aerial"]},
            )
