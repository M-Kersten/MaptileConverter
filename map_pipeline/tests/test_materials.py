"""Tests for src/materials.py: the material table, and the names the code uses."""

from __future__ import annotations

import ast
import unittest

from src.materials import KINDS, ROWS
from tests.helpers import REPO_ROOT, SCENE

# The photo: one per area, the one material the table does not hold (4.1).
PHOTO = "M_aerial"

# The atlas and painted-facade materials that still exist. Phase 2 packages
# empty this set as they delete the atlases; a name here that the code no
# longer uses fails the test, so the set only shrinks. `*` ends the fixed
# start of a name built by an f-string.
ATLASES = {
    "M_facade", "M_facade_*", "M_fence", "M_furniture", "M_rail", "M_structure",
    "M_tree",
}

# Calls that make a material or look one up: the name is the first argument.
MATERIAL_CALLS = {
    "material", "table_material", "new_node_material", "make_textured_material",
    "make_cutout_material", "materials.new", "materials.get",
}


def _names(node) -> set[str]:
    """The names an expression spells out; a variable spells none."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value} if node.value else set()
    if isinstance(node, ast.JoinedStr):
        head = node.values[0] if node.values else None
        return {(head.value if isinstance(head, ast.Constant) else "") + "*"}
    if isinstance(node, ast.IfExp):
        return _names(node.body) | _names(node.orelse)
    if isinstance(node, ast.BoolOp):
        return set().union(*map(_names, node.values))
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return set().union(*map(_names, node.elts))
    if isinstance(node, ast.Dict):
        return set().union(*map(_names, node.values))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "str":
        return set().union(*map(_names, node.args))
    return set()


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Attribute):
        return f"{call.func.value.attr}.{call.func.attr}"  # bpy.data.materials.new
    return None


def _is_table(target, value) -> bool:
    """A module-level table of material names: `MATERIAL_NAMES`, a sequence,
    or `<THING>_MATERIALS`, a dict from a thing to its material."""
    name = target.id if isinstance(target, ast.Name) else ""
    return name.endswith("MATERIAL_NAMES") or (
        name.endswith("_MATERIALS") and isinstance(value, ast.Dict)
    )


def names_in_code() -> dict[str, list[str]]:
    """Every material name src/ and blender/scene/ spell out, with where.

    A name counts where it is handed to a call that makes or looks up a
    material, or where it is written in a module-level table of materials
    (`_is_table`). Code that keeps names elsewhere is out of sight here, so
    it keeps them in one of those two ways.
    """
    found: dict[str, list[str]] = {}
    paths = sorted((REPO_ROOT / "src").rglob("*.py")) + sorted(SCENE.glob("*.py"))
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        spelled = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args and _call_name(node) in MATERIAL_CALLS:
                spelled.append((node.lineno, _names(node.args[0])))
        for node in tree.body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(_is_table(target, node.value) for target in targets):
                spelled.append((node.lineno, _names(node.value)))
        where = path.relative_to(REPO_ROOT)
        for line, names in spelled:
            for name in names:
                found.setdefault(name, []).append(f"{where}:{line}")
    return found


class TestMaterialTable(unittest.TestCase):
    """One row per material; the contract between the model and the library."""

    def test_rows_are_well_formed(self):
        names = [row.name for row in ROWS]
        self.assertEqual(len(names), len(set(names)), "a name has two rows")
        for row in ROWS:
            with self.subTest(material=row.name):
                self.assertIn(row.kind, KINDS)
                if row.texture is not None:
                    self.assertGreater(row.size_m, 0, "a texture needs its size in metres")
                # Linear and in [0, 1]: an sRGB byte or a percentage is a mistake.
                for value in (*row.rgb, row.roughness, row.metallic, row.smoothness):
                    self.assertTrue(0.0 <= value <= 1.0, f"{value} out of [0, 1]")
                self.assertTrue(all(t > 0 for t in row.tint))

    def test_every_material_the_code_names_is_in_the_table(self):
        found = names_in_code()
        table = {row.name for row in ROWS}
        stray = {
            name: where for name, where in found.items()
            if name not in table and name != PHOTO and name not in ATLASES
        }
        self.assertEqual(
            stray, {},
            "named in the code but not a row of src/materials.py: add the row, "
            "or use a material the table has",
        )

    def test_the_atlas_set_only_shrinks(self):
        unused = ATLASES - set(names_in_code())
        self.assertEqual(
            unused, set(),
            "no longer named in the code: take these out of ATLASES",
        )


if __name__ == "__main__":
    unittest.main()
