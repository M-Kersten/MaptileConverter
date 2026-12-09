"""Tests for src/materials.py: the material table, and the names the code uses."""

from __future__ import annotations

import ast
import re
import unittest
from fnmatch import fnmatchcase

from src.materials import ATLASES, KINDS, PHOTOS, ROWS
from tests.helpers import REPO_ROOT, SCENE

# Calls that make a material or look one up: the name is the first argument.
MATERIAL_CALLS = {
    "material", "table_row", "table_material", "new_node_material", "make_textured_material",
    "make_cutout_material", "make_pbr_material", "materials.new", "materials.get",
}

# Names the code builds from a file's name, and what they come out as: the
# wall pages, `M_<page stem>`, are photo_wall_NN or drawn_wall_NN.
FROM_FILES = {"M_*": ("M_photo_wall_*", "M_drawn_wall_*")}


def _names(node) -> set[str]:
    """The names an expression spells out; a variable spells none. `*` ends
    the fixed start of a name built by an f-string."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value} if node.value else set()
    if isinstance(node, ast.JoinedStr):
        head = node.values[0] if node.values else None
        start = head.value if isinstance(head, ast.Constant) else ""
        return set(FROM_FILES.get(start + "*", (start + "*",))) if start else set()
    if isinstance(node, ast.IfExp):
        return _names(node.body) | _names(node.orelse)
    if isinstance(node, (ast.BoolOp,)):
        return set().union(*map(_names, node.values))
    if isinstance(node, ast.BinOp):
        return _names(node.left) | _names(node.right)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return set().union(set(), *map(_names, node.elts))
    if isinstance(node, ast.Dict):
        return set().union(set(), *map(_names, node.values))
    return set()


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Attribute):
        return f"{call.func.value.attr}.{call.func.attr}"  # bpy.data.materials.get
    return None


def _is_table(target) -> bool:
    """A module-level table of material names: `MATERIAL_NAMES`, a
    `<THING>_MATERIALS` sequence or dict (its values), or a `<THING>_MATERIAL`."""
    name = target.id if isinstance(target, ast.Name) else ""
    return name.endswith(("MATERIAL", "MATERIALS", "MATERIAL_NAMES"))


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
        if path.name == "materials.py" and path.parent.name == "src":
            continue  # the table itself
        tree = ast.parse(path.read_text(encoding="utf-8"))
        spelled = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args and _call_name(node) in MATERIAL_CALLS:
                spelled.append((node.lineno, _names(node.args[0])))
        for node in tree.body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(_is_table(target) for target in targets):
                spelled.append((node.lineno, _names(node.value)))
        where = path.relative_to(REPO_ROOT)
        for line, names in spelled:
            for name in names:
                found.setdefault(name, []).append(f"{where}:{line}")
    return found


def _exempt(name: str) -> bool:
    """A photograph, or still drawn on an atlas of its own."""
    return any(fnmatchcase(name, pattern) for pattern in (*PHOTOS, *ATLASES))


class TestMaterialTable(unittest.TestCase):
    """One row per material: what the model, the Blender file and Unity share."""

    def test_rows_are_well_formed(self):
        from src.polyhaven import DRAWN, DRAWN_PREFIX

        names = [row.name for row in ROWS]
        self.assertEqual(len(names), len(set(names)), "a name has two rows")
        for row in ROWS:
            with self.subTest(material=row.name):
                self.assertIn(row.kind, KINDS)
                # Linear and in [0, 1]: an sRGB byte or a percentage is a mistake.
                for value in (*row.rgb, row.roughness, row.metallic, row.smoothness):
                    self.assertTrue(0.0 <= value <= 1.0, f"{value} out of [0, 1]")
                if row.texture is None:
                    self.assertIsNone(row.hue, "a hue colours a photograph; there is none")
                    continue
                self.assertGreater(row.size_m, 0, "a texture needs its size in metres")
                if row.texture.startswith(DRAWN_PREFIX):
                    self.assertIn(row.texture[len(DRAWN_PREFIX):], DRAWN, "no such drawn set")
                else:
                    self.assertRegex(row.texture, r"^[a-z0-9_]+$", "not a Poly Haven slug")
                self.assertFalse(_exempt(row.name), "a row and a photo or atlas at once")

    def test_every_material_the_code_names_is_in_the_table(self):
        table = {row.name for row in ROWS}
        stray = {
            name: where for name, where in names_in_code().items()
            if name not in table and not _exempt(name)
        }
        self.assertEqual(
            stray, {},
            "named in the code but not a row of src/materials.py: add the row, "
            "or use a material the table has",
        )

    def test_the_atlas_list_only_shrinks(self):
        unused = set(ATLASES) - set(names_in_code())
        self.assertEqual(
            unused, set(), "no longer named in the code: take these out of ATLASES",
        )

    def test_no_slug_outside_the_table(self):
        """One table says which photograph a material wears: a slug spelled
        in the code is a second answer."""
        slugs = {row.texture for row in ROWS if row.texture}
        pattern = re.compile(r"[\"']([a-z0-9_]+)[\"']")
        for path in sorted((REPO_ROOT / "src").rglob("*.py")) + sorted(SCENE.glob("*.py")):
            if path.name == "materials.py" and path.parent.name == "src":
                continue
            spelled = set(pattern.findall(path.read_text(encoding="utf-8"))) & slugs
            self.assertEqual(spelled, set(), f"{path.relative_to(REPO_ROOT)} spells a slug")


if __name__ == "__main__":
    unittest.main()
