"""Tests of src/materials.py: the material table, and the names the code uses."""

from __future__ import annotations

import ast
import sys
import unittest

from src.materials import AERIAL, KINDS, MATERIALS, TABLE
from tests.helpers import REPO_ROOT, _process_namespace

# The textured materials the scene build still makes, outside the table, and
# what removes each (docs/PLAN.md, section 7). A package that replaces one
# takes it off this list in the same commit.
LEGACY = {
    "M_aerial": "none: the photo, the one exception of 4.1",
    "M_facade": "package B",
    "M_facade_*": "package B",
    "M_tree": "package C",
    "M_furniture": "packages C and A: the walls and hedges wear it too",
    "M_fence": "package A",
    "M_structure": "package A",
    "M_rail": "package A",
    # The survey style's: its water (the layered style's is Water), its
    # roads, and the cars it parks on them.
    "M_water": "P0.4",
    "M_road_*": "P0.4",
    "M_vehicle": "P0.4",
}

# The Blender stage's ways to make a material: the table's, and today's
# textured ones (make_material is the survey's roads' name for the latter).
FLAT = {"flat_material"}
TEXTURED = {"make_textured_material", "make_cutout_material", "make_material"}


def _dotted(node) -> str:
    """`bpy.data.materials.new` for the function a call calls."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _spelled(node) -> list[str]:
    """The names an argument can be: a literal, either side of a
    conditional, an f-string as its literal start and a star."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.IfExp):
        return _spelled(node.body) + _spelled(node.orelse)
    if isinstance(node, ast.JoinedStr):
        start = ""
        for part in node.values:
            if not isinstance(part, ast.Constant):
                break
            start += part.value
        return [start + "*"]
    return []


def _calls():
    """(script, top-level function, call) for every call in blender/."""
    for path in sorted((REPO_ROOT / "blender").glob("**/*.py")):
        for top in ast.parse(path.read_text(encoding="utf-8")).body:
            owner = getattr(top, "name", "<module>")
            for node in ast.walk(top):
                if isinstance(node, ast.Call):
                    yield path.name, owner, node


def _names_given(functions: set[str]) -> set[str]:
    """The material names the Blender scripts pass to `functions`."""
    return {
        name
        for _, _, call in _calls()
        if call.args and _dotted(call.func).split(".")[-1] in functions
        for name in _spelled(call.args[0])
    }


class TestTable(unittest.TestCase):
    """The rows: what Blender shows and the library draws, by name."""

    def test_each_name_once_in_the_modellers_style(self):
        """Dutch words, capitalised, joined by underscores (4.1); the photo
        is the one material outside the table."""
        names = [row.name for row in TABLE]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(list(MATERIALS), names)
        for name in names:
            self.assertRegex(name, r"^[A-Z][a-z]+(_[A-Z][a-z]+)*$")
        self.assertNotIn(AERIAL, MATERIALS)

    def test_the_values_are_in_range(self):
        for row in TABLE:
            with self.subTest(row.name):
                self.assertEqual(len(row.rgb), 3)
                self.assertTrue(all(0.0 <= c <= 1.0 for c in row.rgb), row.rgb)
                self.assertTrue(0.0 <= row.roughness <= 1.0)
                self.assertTrue(0.0 <= row.metallic <= 1.0)
                # Without a mask map Unity shows what Blender does.
                self.assertEqual(row.smoothness, round(1.0 - row.roughness, 4))
                self.assertEqual(len(row.tint), 3)
                self.assertTrue(all(0.0 < t <= 4.0 for t in row.tint), row.tint)
                for value in (*row.rgb, row.roughness, row.metallic, *row.tint, row.size_m):
                    self.assertEqual(value, round(value, 4))

    def test_every_set_has_a_size(self):
        """A set tiles at its real size; a plain row has none, and no tint,
        since a tint multiplies the texture."""
        for row in TABLE:
            with self.subTest(row.name):
                if row.texture:
                    self.assertRegex(row.texture, r"^[a-z0-9_]+$")  # a Poly Haven id
                    self.assertGreater(row.size_m, 0.0)
                else:
                    self.assertEqual(row.size_m, 0.0)
                    self.assertEqual(row.tint, (1.0, 1.0, 1.0))

    def test_the_kinds_of_4_1(self):
        self.assertEqual(set(KINDS), {"opaque", "cutout", "glass", "water"})
        self.assertEqual(
            {row.name: row.kind for row in TABLE if row.kind != "opaque"},
            {"Water": "water", "Glas": "glass", "Hek_Gaas": "cutout", "Hek_Spijlen": "cutout"},
        )

    def test_the_table_reads_without_the_pipeline(self):
        """Blender's own Python reads it, and it has nothing but the standard
        library."""
        tree = ast.parse((REPO_ROOT / "src" / "materials.py").read_text(encoding="utf-8"))
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "a relative import")
                modules.add(node.module.split(".")[0])
        self.assertLessEqual(modules, set(sys.stdlib_module_names) | {"__future__"})


class TestNamesInTheCode(unittest.TestCase):
    """Code names no material the table does not hold (4.1)."""

    def test_every_flat_material_the_scene_names_is_a_row(self):
        named = _names_given(FLAT)
        harbour = _process_namespace({"HARBOUR_OBJECTS"})["HARBOUR_OBJECTS"]
        named |= {material for _word, material in harbour.values()}
        # The scan sees them: the water, the railings, the survey's kerbs.
        self.assertLessEqual({"Water", "Staal", "Beton", "Ponton"}, named)
        self.assertLessEqual(named, set(MATERIALS), sorted(named - set(MATERIALS)))

    def test_the_ground_names_are_rows(self):
        from src.layered import MATERIAL_NAMES

        self.assertLessEqual(set(MATERIAL_NAMES), set(MATERIALS))

    def test_the_textured_materials_are_todays_and_no_more(self):
        """Each is on LEGACY with what replaces it: a new one fails here, and
        so does one a package removed without taking it off the list."""
        found = _names_given(TEXTURED)
        self.assertEqual(sorted(found), sorted(LEGACY))
        self.assertFalse(found & set(MATERIALS), "a table name drawn as a texture")

    def test_the_scene_makes_its_materials_in_one_place(self):
        """A material is made by new_node_material, and that only for a row
        of the table or a textured material of today: no third way to give a
        face a colour."""
        def callers(wanted):
            return {
                f"{script}:{owner}" for script, owner, call in _calls() if wanted(_dotted(call.func))
            }

        self.assertEqual(
            callers(lambda f: f.endswith("materials.new")), {"materials.py:new_node_material"}
        )
        self.assertEqual(
            callers(lambda f: f == "new_node_material"),
            {"materials.py:flat_material", "materials.py:make_textured_material"},
        )
