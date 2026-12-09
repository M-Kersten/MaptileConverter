"""Tests of ui/index.html."""

from __future__ import annotations

import re
import unittest
from html.parser import HTMLParser

from tests.helpers import REPO_ROOT, _scene_source


class _PanelScan(HTMLParser):
    """Reads the panel the way a browser does.

    A regex over the markup is not good enough here: the help text is HTML in
    an attribute, so it contains its own angle brackets and stops any
    `<span[^>]*>` pattern in the middle of a tip.
    """

    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
            "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids: list[str] = []
        self.tips: list[str | None] = []
        self.explained: set[str] = set()
        self.details_open: list[str] = []
        self.step_numbers: list[str] = []
        self.step_titles: list[str] = []
        self._stack: list[dict] = []
        self._collect: str | None = None

    # A help marker explains whichever group it sits in directly: the <label>
    # that names a control, or the row that holds a checkbox. Counting it
    # against every enclosing element instead would let one "?" in a fieldset
    # vouch for every control in it.
    def _group(self):
        return self._stack[-1] if self._stack else None

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        classes = (d.get("class") or "").split()
        if "id" in d:
            self.ids.append(d["id"])
        if tag == "details" and "open" in d:
            self.details_open.append(str(d))

        group = self._group()
        if "help" in classes:
            self.tips.append(d.get("data-tip"))
            if group:
                group["helps"] += 1
        if tag in ("input", "select", "textarea") and "id" in d and group:
            group["controls"].append(d["id"])
        if "stepnum" in classes or "steptitle" in classes:
            self._collect = "stepnum" if "stepnum" in classes else "steptitle"

        if tag not in self.VOID:
            # A label names its control by `for`; a radio group has no single
            # control to point at, so its heading says which with data-explains.
            if tag == "label" and "for" in d:
                controls = [d["for"]]
            elif "data-explains" in d:
                controls = [d["data-explains"]]
            else:
                controls = []
            self._stack.append({"tag": tag, "controls": controls, "helps": 0})

    def handle_data(self, data):
        if self._collect == "stepnum":
            self.step_numbers.append(data.strip())
        elif self._collect == "steptitle":
            self.step_titles.append(data.strip())

    def handle_endtag(self, tag):
        if tag in self.VOID or not self._stack:
            return
        self._collect = None
        frame = self._stack.pop()
        if frame["helps"]:
            self.explained.update(frame["controls"])


class TestUIPage(unittest.TestCase):
    """The page is one file holding both the markup and the script that drives
    it, so an edit to either can move the two apart. Nothing here renders the
    page — these are the joins that break silently when it is rearranged."""

    @classmethod
    def setUpClass(cls):
        cls.html = (REPO_ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        cls.page = _PanelScan()
        cls.page.feed(cls.html)

    def test_every_element_the_script_reaches_for_exists(self):
        """`$("x")` on a renamed element throws and stops the page dead, and
        the browser reports it nowhere the user is going to look."""
        wanted = set(re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', self.html))
        self.assertTrue(wanted, "found no element lookups; the pattern moved")
        missing = sorted(wanted - set(self.page.ids))
        self.assertEqual(missing, [], f"the script looks up ids that are gone: {missing}")

    def test_no_id_is_used_twice(self):
        """Two elements sharing an id means half the script talks to the wrong
        one, and only sometimes."""
        used = self.page.ids
        repeated = sorted({i for i in used if used.count(i) > 1})
        self.assertEqual(repeated, [], f"duplicate ids: {repeated}")

    def test_every_help_marker_says_something(self):
        """A "?" that opens an empty bubble is worse than no "?" at all."""
        tips = self.page.tips
        self.assertGreaterEqual(len(tips), 7, "help markers have gone missing")
        for tip in tips:
            self.assertIsNotNone(tip, "a help marker carries no data-tip")
            self.assertGreater(len(tip), 40, f"a help marker only says {tip!r}")

    def test_the_settings_that_matter_are_explained(self):
        """Every control a first-time user has to answer carries its own help,
        rather than one note at the top of the group."""
        for control in ("q", "size", "name", "detail", "preview", "collision"):
            self.assertIn(
                control, self.page.explained, f"the control {control} has no help marker"
            )

    def test_the_page_has_the_models_and_the_build_view(self):
        """Modellen first, what has been built and what is building; Nieuw
        gebied on the map. Both views, and the ways between them."""
        for wanted in ("viewModels", "viewBuild", "newArea", "backToModels", "run",
                       "runCard", "modelGrid", "map", "buildBar", "layers"):
            self.assertIn(wanted, self.page.ids, f"the page lost #{wanted}")
        self.assertRegex(self.html, r'<main id="viewModels"')
        self.assertRegex(self.html, r'<section id="viewBuild"[^>]*\bhidden\b',
                         "the map view should start hidden behind Modellen")

    def test_advanced_settings_start_folded_away(self):
        """The point of the section is that a newcomer never has to open it."""
        self.assertEqual(
            self.page.details_open, [], "an advanced section ships open"
        )

    def test_the_detail_levels_match_the_server(self):
        """The page shows what a level means; the server applies it. Two
        tables, so they are held equal here, or the numbers on the page stop
        being the model that gets built."""
        from src.config import DETAIL_PRESETS

        body = re.search(r"const DETAIL = \{(.*?)\n\};", self.html, re.S).group(1)
        shown = {
            name: {k: float(v) for k, v in re.findall(r"(\w+): ([\d.]+)", values)}
            for name, values in re.findall(r"(\w+):\s*\{([^}]*)\}", body)
        }
        self.assertEqual(set(shown), set(DETAIL_PRESETS))
        for name, preset in DETAIL_PRESETS.items():
            self.assertEqual(shown[name]["aerial_cm"], preset["aerial_cm"], name)
            self.assertEqual(shown[name]["grid_m"], preset["grid_m"], name)
            self.assertEqual(shown[name]["facade_px"], preset["facade_px"], name)
        sentences = re.search(r"const DETAIL_PLAIN = \{(.*?)\n\};", self.html, re.S).group(1)
        self.assertEqual(set(re.findall(r"^\s*(\w+):", sentences, re.M)), set(DETAIL_PRESETS))
        options = set(re.findall(r'name="detail" value="(\w+)"', self.html))
        self.assertEqual(options, set(DETAIL_PRESETS))

    def test_there_are_no_sliders_left(self):
        """The ask was fewer controls. What is left: where, which style, how
        much detail, which layers, and whether to add collision shapes and
        previews -- and, for the layered style only, the ground layout, asked
        for so the grid and the ribcage can be built side by side."""
        self.assertNotIn('type="range"', self.html)
        controls = set(re.findall(r'<(?:input|select)[^>]*\bid="(\w+)"', self.html))
        groups = set(re.findall(r'<input type="radio" name="(\w+)"', self.html))
        # The model list's own search and style filter are not build settings.
        self.assertEqual(
            (controls | groups) - {"modelStyle", "modelFilter"},
            {"q", "size", "name", "style", "detail", "mesher", "preview", "collision"},
        )

    def test_the_styles_match_the_server(self):
        """The page greys out what a style cannot have and unticks what it
        starts without; the config decides both. Held equal here: a source
        the page lets through in a style that cannot build it would be
        dropped by the config with only a log line to say so."""
        from src.config import STYLE_LOCKED, STYLE_PRESETS
        from src.sources import SOURCES

        body = re.search(r"const STYLE = \{(.*?)\n\};", self.html, re.S).group(1)
        shown = {
            name: {
                key: set(re.findall(r'"(\w+)"', ids))
                for key, ids in re.findall(r"(\w+): \[([^\]]*)\]", values)
            }
            for name, values in re.findall(r"(\w+):\s*\{([^}]*)\}", body)
        }
        self.assertEqual(set(shown), set(STYLE_PRESETS))
        options = set(re.findall(r'name="style" value="(\w+)"', self.html))
        self.assertEqual(options, set(STYLE_PRESETS))

        def value(tree: dict, path) -> object:
            for key in path:
                tree = tree.get(key, {}) if isinstance(tree, dict) else {}
            return tree if not isinstance(tree, dict) or tree else None

        for style in STYLE_PRESETS:
            locked = {
                source.id for source in SOURCES
                if source.toggles and all(
                    STYLE_LOCKED[style].get(tuple(path)) is False for path in source.toggles
                )
            }
            unticked = {
                source.id for source in SOURCES
                if source.toggles and source.id not in locked and all(
                    value(STYLE_PRESETS[style], path) is False for path in source.toggles
                )
            }
            self.assertEqual(shown[style]["locked"], locked, style)
            self.assertEqual(shown[style]["unticked"], unticked, style)
        sentences = re.search(r"const STYLE_PLAIN = \{(.*?)\n\};", self.html, re.S).group(1)
        self.assertEqual(set(re.findall(r"^\s*(\w+):", sentences, re.M)), set(STYLE_PRESETS))


    def test_the_3d_view_is_there_and_starts_hidden(self):
        """Opened from a model's card, its dialog and a finished run."""
        for wanted in ("view3d", "viewerCanvas", "viewerLayers", "viewerInfo",
                       "viewerStatus", "viewerBack", "open3dModel", "open3dResult"):
            self.assertIn(wanted, self.page.ids, f"the page lost #{wanted}")
        self.assertRegex(self.html, r'<section id="view3d"[^>]*\bhidden\b',
                         "the 3D view should start hidden behind Modellen")
        self.assertIn('import("/viewer.js")', self.html)

    def test_the_viewer_needs_nothing_from_outside(self):
        """Like the rest of the page: no library, nothing fetched from
        another host, so it works where only this server can be reached."""
        script = (REPO_ROOT / "ui" / "viewer.js").read_text(encoding="utf-8")
        self.assertNotRegex(script, r"(?m)^\s*import\s", "viewer.js imports a module")
        self.assertNotRegex(script, r"https?://", "viewer.js reaches for another host")
        self.assertIn("export class Viewer", script)

    def test_every_layer_the_blender_stage_makes_has_a_name_on_the_page(self):
        """The layers list says "Bomen", not "Trees". A collection added in
        blender/scene/ without a name here would show up in English."""
        source = _scene_source()
        exporter = (REPO_ROOT / "blender" / "web_export.py").read_text(encoding="utf-8")
        made = set(re.findall(r'_Layer\("([^"]+)"', source))
        prefixed = set(re.findall(r'_Layer\(f"\{prefix\}(_\w+)"', source))
        self.assertTrue(made and prefixed, "found no collections; the pattern moved")
        skipped = set(re.findall(r'"([^"]+)"', re.search(
            r"SKIPPED_COLLECTIONS = frozenset\(\{(.*?)\}\)", exporter).group(1)))
        named = set(re.findall(r'"([^"]+)":', re.search(
            r"const LAYER_NAME = \{(.*?)\n\};", self.html, re.S).group(1)))
        suffixes = set(re.findall(r'"(_\w+)":', re.search(
            r"const LAYER_SUFFIX = \{(.*?)\n\};", self.html, re.S).group(1)))
        self.assertEqual(made - skipped - named, set())
        self.assertEqual(prefixed - suffixes, set())

    def test_every_property_a_model_carries_has_a_label(self):
        """What a click shows of a building or a tree. maptile_* are the
        pipeline's own bookkeeping and stay out of it."""
        source = _scene_source()
        carried = {
            key for key in re.findall(r'\b(?:obj|tree|terrain|water)\["(\w+)"\]\s*=', source)
            if not key.startswith("maptile_")
        }
        self.assertTrue(carried, "found no object properties; the pattern moved")
        labelled = set(re.findall(r"^\s*(\w+): \[", re.search(
            r"const PROPERTY = \{(.*?)\n\};", self.html, re.S).group(1), re.M))
        self.assertEqual(carried - labelled, set())
