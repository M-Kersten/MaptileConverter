"""Tests for src/dependencies.py."""

from __future__ import annotations

import re
import sys
import unittest

from tests.helpers import REPO_ROOT


class TestDependencies(unittest.TestCase):
    """A package added to requirements.txt reaches environments set up before it."""

    def test_the_checked_packages_are_the_required_ones(self):
        import re

        from src.dependencies import REQUIRED

        listed = {}
        for line in (REPO_ROOT / "requirements.txt").read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if not line or ";" in line:  # bpy carries a marker and is optional
                continue
            name, minimum = re.match(r"([A-Za-z0-9_.-]+)\s*>=\s*([0-9.]+)", line).groups()
            listed[name.lower()] = minimum
        checked = {package.lower(): minimum for _, package, minimum in REQUIRED}
        self.assertEqual(checked, listed)

    def test_a_missing_or_old_package_is_named(self):
        import importlib.metadata
        import importlib.util
        from unittest import mock

        from src import dependencies

        self.assertEqual(dependencies.missing_dependencies(), [])
        real_find, real_version = importlib.util.find_spec, importlib.metadata.version
        with mock.patch.object(
            importlib.util, "find_spec",
            lambda name, *a: None if name == "shapely" else real_find(name, *a),
        ), mock.patch.object(
            importlib.metadata, "version",
            lambda name: "1.23.5" if name == "numpy" else real_version(name),
        ):
            problems = dependencies.missing_dependencies()
        self.assertEqual(problems, [
            "numpy 1.23.5 is too old; 1.24 or newer is needed",
            "shapely is not installed",
        ])

    def test_the_pipeline_stops_at_once_and_says_how_to_fix_it(self):
        import subprocess

        hide = (
            "import importlib.util as u, runpy, sys\n"
            "real = u.find_spec\n"
            "u.find_spec = lambda n, *a: None if n == 'shapely' else real(n, *a)\n"
            "sys.argv = ['pipeline.py', '--config', 'config.json']\n"
            "runpy.run_path('pipeline.py', run_name='__main__')\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", hide], cwd=str(REPO_ROOT),
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("shapely is not installed", done.stderr)
        self.assertIn("-m pip install -r", done.stderr)

    def test_the_windows_launcher_can_install_python_itself(self):
        """Python 3.13 is the step colleagues get stuck on, so the launcher
        offers to install it: per user, PATH untouched, and only a file whose
        hash matches the one python.org published."""
        raw = (REPO_ROOT / "Start TerreinLab.bat").read_bytes()
        # cmd.exe reads a batch file in blocks and can miss a label in an
        # LF-only file, so every line ends CRLF.
        self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"))
        text = raw.decode("ascii")
        labels = set(re.findall(r"(?im)^:([A-Za-z_]+)\s*$", text))
        targets = set(re.findall(r"(?i)\b(?:goto|call)\s+:([A-Za-z_]+)", text)) - {"eof"}
        self.assertEqual(targets - labels, set(), "a goto or call with no label")
        self.assertIn("choice /c YN", text)
        for flag in ("InstallAllUsers=0", "PrependPath=0", "Include_launcher=0"):
            self.assertIn(flag, text)
        digest = re.search(r'set "PY_SHA256=([0-9a-f]{64})"', text)
        self.assertIsNotNone(digest, "the installer is not pinned to a hash")
        self.assertIn("Get-FileHash", text)
        # The hash check sits between the download and the install.
        self.assertLess(text.index("Get-FileHash"), text.index("start \"\" /wait \"%PY_SETUP%\""))
        self.assertIn(r"%LOCALAPPDATA%\Programs\Python\Python313\python.exe", text)
        self.assertIn('set "PY_VERSION=3.13.', text)

    def test_the_launchers_all_ask_for_the_python_blender_5_needs(self):
        """bpy 5.1 and later is published for CPython 3.13 alone. A launcher
        still asking for 3.11 builds an environment pip cannot put Blender 5
        in, and one left from before keeps its old Blender: each rebuilds an
        environment on another Python."""
        requirement = next(
            line for line in (REPO_ROOT / "requirements.txt").read_text().splitlines()
            if line.startswith("bpy")
        )
        self.assertIn(">=5.2", requirement)
        self.assertIn('python_version >= "3.13" and python_version < "3.14"', requirement)
        for launcher in ("Start TerreinLab.bat", "start-terreinlab.sh",
                         "Start TerreinLab.command"):
            text = (REPO_ROOT / launcher).read_text()
            with self.subTest(launcher=launcher):
                self.assertIn("sys.version_info[:2]==(3,13)", text)
                self.assertNotIn("3.11", text)
                self.assertNotIn("(3,11)", text)
                self.assertIn("Rebuilding the private Python environment", text)

    def test_the_launchers_reinstall_when_requirements_change(self):
        """They used to install once and stamp it done, so an update that
        added shapely never reached a team member's existing environment."""
        for launcher, compare in (
            ("Start TerreinLab.bat", 'fc /b requirements.txt "%STAMP%"'),
            ("start-terreinlab.sh", 'cmp -s requirements.txt "$STAMP"'),
            ("Start TerreinLab.command", 'cmp -s requirements.txt "$STAMP"'),
        ):
            text = (REPO_ROOT / launcher).read_text()
            self.assertIn(compare, text, launcher)
            self.assertIn("requirements.txt", text.split(compare, 1)[1].split("pip install -r", 1)[1])
            self.assertNotIn("echo installed", text, launcher)
