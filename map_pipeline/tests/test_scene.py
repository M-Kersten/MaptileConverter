"""Tests for the Blender stage as a whole: blender/scene/."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import REPO_ROOT, SCENE, _building_over, _scene_source, _stubbed_process

# The kit models' builders (assets/kit/*.glb), held to the same rules.
KIT = REPO_ROOT / "blender" / "kit"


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

    # The one module of the pipeline the Blender stage reads.
    TABLE = "src.materials"

    @staticmethod
    def _imported_modules(path: Path) -> set[str]:
        """Every module a file imports, by its full dotted name."""
        import ast

        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    modules.add(node.module)
                elif node.level:
                    modules.add(f"<relative:{node.module}>")
        return modules

    def _scripts(self):
        return (sorted((REPO_ROOT / "blender").glob("*.py")) + sorted(SCENE.glob("*.py"))
                + sorted(KIT.glob("*.py")))

    def test_blender_scripts_import_nothing_extra(self):
        scripts = self._scripts()
        self.assertTrue(scripts, "no Blender scripts found")
        # A script may import another one beside it -- the scene package
        # writes the 3D view with web_export.py, and its modules import each
        # other as `scene.<module>`, the kit's as `kit.<module>` -- and the
        # material table, because those are held to this same rule here.
        allowed = (
            self.BUNDLED | set(sys.stdlib_module_names) | {"scene", "kit"}
            | {s.stem for s in scripts if s.parent.name == "blender"}
        )
        scripts.append(REPO_ROOT / "src" / "materials.py")

        for script in scripts:
            extra = {
                m for m in self._imported_modules(script)
                if m.split(".")[0] not in allowed and m != self.TABLE
            }
            self.assertEqual(
                extra,
                set(),
                f"{script.relative_to(REPO_ROOT)} imports {sorted(extra)}, which "
                f"Blender does not bundle. Move that work into src/ and pass the "
                f"result through the intermediate files.",
            )

    def test_blender_scripts_import_only_the_material_table_of_the_pipeline(self):
        """They read intermediate files, and from src/ the table alone."""
        for script in self._scripts():
            modules = self._imported_modules(script)
            pipeline = {m for m in modules if m.split(".")[0] == "src"}
            self.assertLessEqual(pipeline, {self.TABLE}, f"{script.name} imports {pipeline}")
            self.assertFalse(
                any(m.startswith("<relative:") for m in modules),
                f"{script.name} uses a relative import",
            )


@unittest.skipUnless(os.name == "posix", "the stand-in Blender is a script with a #! line")
class TestBlenderStageThroughAnExecutable(unittest.TestCase):
    """`--blender <exe>` runs the stage as Blender runs a script: with
    Blender's own bpy, nothing of the script's folder on the path, and its
    arguments after `--`. The pip module, the default here, runs it as a
    plain script, so the golden builds never take this way."""

    def test_the_script_finds_its_package_and_its_arguments(self):
        import pipeline

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "bundled").mkdir()
            (folder / "bundled" / "bpy.py").write_text(
                "class app:\n    version = (5, 2, 0)\n    version_string = 'stand-in'\n",
                encoding="utf-8",
            )
            blender = folder / "blender"
            blender.write_text(
                f"#!{sys.executable} -P\n"
                "import runpy, sys\n"
                f"sys.path.insert(0, {str(folder / 'bundled')!r})\n"
                "runpy.run_path(sys.argv[sys.argv.index('--python') + 1], run_name='__main__')\n",
                encoding="utf-8",
            )
            blender.chmod(0o755)
            work = (folder / "work").resolve()
            work.mkdir()
            with self.assertLogs("pipeline", level="INFO") as logs, self.assertRaises(SystemExit):
                pipeline.run_blender_stage(work, folder / "out", str(blender), "model.fbx")

        said = "\n".join(logs.output)
        # Imported, started, and stopped where a stage given an empty work
        # folder stops.
        self.assertIn("Blender stand-in on", said)
        self.assertIn(f"missing {work / 'scene.json'}; run the Python stages first", said)


def _blender_mesh_calls():
    """Run every Blender builder against synthetic input, offline.

    Yields `(function name, calls, error)`. Each call records the shapes handed
    to `build_mesh_object`, so the contract can be checked without Blender.

    The Blender stage is the one part of this pipeline the test suite cannot
    execute: it needs `bpy`, which is 880 MB and one CPython only. So the
    functions are exec'd against a stubbed `build_mesh_object` and stubbed
    materials instead, which is enough to catch the shape mistakes -- and one
    of those shipped: `build_structures` welded its corners and then handed
    Blender loop indices for the unwelded buffer, which killed a real run with
    "Array length mismatch (got 210, expected more)".
    """
    import tempfile

    calls: list[dict] = []

    def record(name, vertices, loops, starts, totals, uvs, mats, materials, **kw):
        calls.append({
            "object": name,
            "vertices": len(vertices),
            "loops": len(loops),
            "uvs": len(uvs),
            "polygons": len(starts),
            "totals": len(totals),
            "loop_total_sum": int(np.sum(totals)),
            "material_indices": len(mats),
            "materials": len(materials),
            "max_index": int(np.max(loops)) if len(loops) else -1,
            "normals": None if kw.get("normals") is None else len(kw["normals"]),
        })

    namespace = _stubbed_process(record)

    rng = np.random.default_rng(11)
    folder = Path(tempfile.mkdtemp())
    yield from _run_blender_builders(namespace, calls, rng, folder)


def _run_blender_builders(namespace, calls, rng, folder):
    """Feed each builder in `namespace` synthetic input; see _blender_mesh_calls."""
    n = 12
    xy = np.column_stack([rng.uniform(0, 200, n), rng.uniform(0, 200, n)])
    # A strip sharing corners along its length, so a weld has something to
    # merge. Random triangles share nothing and would let a broken weld pass.
    strip = np.array([[i * 4.0, 0.0, 0.0] for i in range(n // 2 + 1)]
                     + [[i * 4.0, 6.0, 0.0] for i in range(n // 2 + 1)])
    top = n // 2 + 1
    quads = [[i, i + 1, top + i + 1, top + i] for i in range(n // 2)]
    triangles = np.array(
        [[strip[a], strip[b], strip[c]] for a, b, c, d in quads]
        + [[strip[a], strip[c], strip[d]] for a, b, c, d in quads]
    )
    n = len(triangles)

    np.savez(folder / "trees.npz", xy=xy, ground_z_nap=np.zeros(n),
             height_m=rng.uniform(3, 20, n), crown_radius_m=rng.uniform(1, 4, n),
             trunk_height_m=rng.uniform(1, 3, n), detected=np.arange(n) >= 5)
    # Every kind once, the kit's models packed beside it the way the scene
    # step does (src/kit_models.py): a bike rack's bikes and a bust in sizes.
    from src.kit_models import write_kit_models

    kinds = np.arange(40)
    furniture_rng = np.random.default_rng(12)
    np.savez(folder / "furniture.npz", xy=furniture_rng.uniform(0, 200, (40, 2)),
             ground_z_nap=np.zeros(40), kind=kinds,
             spin=np.where(kinds % 3 == 0, np.nan, 0.5), height_m=np.where(kinds % 2 == 0, 4.0, np.nan),
             size=np.where(kinds == 14, 5.0, np.where(kinds == 23, 1.0, np.nan)))
    write_kit_models(folder)
    verts = triangles.reshape(-1, 3)
    np.savez(folder / "barriers.npz", vertices=verts,
             triangles=np.arange(len(verts)).reshape(-1, 3).astype(np.int32),
             material=np.zeros(n, np.int32), kind=(np.arange(n) % 3).astype(np.int32),
             material_names=np.array(["brick", "hedge", "metal"], dtype=str),
             kind_names=np.array(["wall", "hedge", "fence"], dtype=str),
             # The fattened physics proxy, in its own buffer: no UVs and no
             # materials, because it is never drawn.
             collision_vertices=verts + np.array([0.0, 0.0, 0.0]),
             collision_triangles=np.arange(len(verts)).reshape(-1, 3).astype(np.int32),
             collision_thickness_m=np.float64(0.30))
    np.savez(folder / "structures.npz", tris=triangles,
             tri_kind=(np.arange(n) % 2).astype(np.int32))
    np.savez(folder / "rails.npz",
             ballast_tris=triangles, ballast_kind=np.zeros(n, np.int32),
             ballast_uv=rng.uniform(0, 1, (n * 3, 2)),
             rail_tris=triangles, rail_kind=np.zeros(n, np.int32),
             rail_uv=rng.uniform(0, 1, (n * 3, 2)))
    # Traffic signs as the Python side builds them: a pole and two plates.
    from src.signs import _Mesh
    sign_mesh = _Mesh()
    sign_mesh.prism(5.0, 5.0, -0.15, 3.0, 0.03, (0.01, 0.99))
    sign_mesh.plate(5.0, 5.0, 0.4, 2.2, 0.6, 0.6, (0.1, 0.1, 0.2, 0.2),
                    (0.3, 0.3, 0.4, 0.4), 0.05, 0.012)
    sign_mesh.plate(5.0, 5.0, 3.5, 2.2, 0.6, 0.2, (0.5, 0.5, 0.6, 0.6),
                    (0.01, 0.99, 0.01, 0.99), 0.05, 0.012)
    sign_vertices, sign_loops, sign_sizes, sign_uv = sign_mesh.arrays()
    np.savez(folder / "signs.npz", vertices=sign_vertices, loops=sign_loops,
             sizes=sign_sizes, uv=sign_uv, pole_xy=np.array([[5.0, 5.0]]),
             pole_ground=np.zeros(1), pole_top=np.array([2.8]))
    # A building with a road under it, cut and saved by the real code, so its
    # tunnel lining rides along in its own material slot.
    import shapely

    from src.buildings import save_buildings

    _, _, passing = _building_over([(shapely.box(8, -5, 14, 15), "road")])
    save_buildings(passing, folder / "buildings.npz")

    scene = {
        "origin_rd": [100.0, 100.0],
        "ground_z_offset_nap": 0.0,
        "aerial": {"bbox_local": [-200.0, -200.0, 200.0, 200.0]},
        "trees": {"file": "trees.npz", "texture": "t.png"},
        "furniture": {"file": "furniture.npz", "texture": "f.png",
                      "atlas_uv": {}, "models": "kit_models.npz"},
        "signs": {"file": "signs.npz", "texture": "s.png"},
        "barriers": {"file": "barriers.npz", "texture": "f.png"},
        "structures": {"file": "structures.npz", "kind_names": {"0": "bridge"}},
        "rails": {"file": "rails.npz", "kind_names": {"0": "track"}},
        "export": {"collision": True, "collision_tree_crowns": True},
        "buildings": {"file": "buildings.npz"},
        "facade": {},
    }

    for name, args in (
        ("build_buildings", (scene, folder, ["M"], "M")),
        ("build_trees", (scene, folder, "M")),
        ("build_furniture", (scene, folder, "M")),
        ("build_signs", (scene, folder, "M")),
        ("build_barriers", (scene, folder, "M")),
        ("build_structures", (scene, folder, "M")),
        ("build_rails", (scene, folder, "M")),
        ("build_collision", (scene, folder)),
    ):
        function = namespace.get(name)
        if function is None:
            yield name, [], "not found in blender/scene"
            continue
        calls.clear()
        try:
            function(*args)
        except TypeError as exc:
            # A signature this harness does not know about is worth saying so
            # rather than passing quietly.
            yield name, list(calls), f"{type(exc).__name__}: {exc}"
            continue
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            yield name, list(calls), f"{type(exc).__name__}: {exc}"
            continue
        yield name, list(calls), None


class TestBlenderMeshContract(unittest.TestCase):
    """Every mesh handed to Blender has to be shaped the way Blender wants.

    This exists because a real run died on it. `build_structures` welded its
    corners -- turning 210 loose corners into 105 shared vertices -- and then
    told Blender the loop indices still ran 0..209 and handed it one UV per
    welded vertex instead of one per loop. Blender's answer was "Array length
    mismatch (got 210, expected more)", six stack frames from the mistake.

    The rules are small and none of them are checkable by reading:

      * one UV per loop, not per vertex -- a weld breaks the two apart
      * every loop index inside the vertex buffer
      * the loop totals adding up to the number of loops
    """

    def test_every_builder_hands_blender_a_well_formed_mesh(self):
        checked = 0
        for name, calls, error in _blender_mesh_calls():
            with self.subTest(builder=name):
                self.assertIsNone(error, f"{name} raised: {error}")
                for call in calls:
                    checked += 1
                    label = f"{name} -> {call['object']}"
                    self.assertEqual(
                        call["uvs"], call["loops"],
                        f"{label}: {call['uvs']} UVs for {call['loops']} loops. "
                        f"UVs are per loop; after a weld that is corners"
                        f"[indices], not corners.",
                    )
                    self.assertLess(
                        call["max_index"], call["vertices"],
                        f"{label}: loop index {call['max_index']} into a buffer "
                        f"of {call['vertices']} vertices. After a weld the loop "
                        f"indices are the weld's own, not arange(3n).",
                    )
                    self.assertEqual(
                        call["loop_total_sum"], call["loops"],
                        f"{label}: loop totals sum to "
                        f"{call['loop_total_sum']} for {call['loops']} loops",
                    )
                    self.assertEqual(
                        call["totals"], call["polygons"],
                        f"{label}: {call['totals']} loop totals for "
                        f"{call['polygons']} polygons",
                    )
                    if call["normals"] is not None:
                        self.assertEqual(
                            call["normals"], call["loops"],
                            f"{label}: {call['normals']} normals for {call['loops']} "
                            f"loops. Custom normals are per loop, like UVs.",
                        )
        self.assertGreater(checked, 8, f"only {checked} meshes were exercised")

    def test_the_welded_builders_really_are_welded(self):
        """A weld that returns as many vertices as loops has done nothing, and
        the whole point of it was to stop every triangle carrying its own three
        corners."""
        welded = {"build_structures"}
        seen = set()
        for name, calls, error in _blender_mesh_calls():
            if name not in welded or error:
                continue
            for call in calls:
                seen.add(name)
                self.assertLess(
                    call["vertices"], call["loops"],
                    f"{name} -> {call['object']}: {call['vertices']} vertices "
                    f"for {call['loops']} loops, so nothing was shared",
                )
        self.assertEqual(seen, welded, f"only exercised {sorted(seen)}")


class TestIntermediatesNeedNoPickle(unittest.TestCase):
    """Blender reads these files with its own NumPy, not this one.

    Blender 4.2 bundles NumPy 1.26. An object array is pickled, and a pickle
    written by NumPy 2 refers to `numpy._core`, which 1.26 cannot import: the
    Blender stage died on the first barrier with everything else built.
    """

    def test_barrier_names_load_without_pickle(self):
        from src.barriers import BarrierSet, save_barriers

        barriers = BarrierSet(
            vertices=np.zeros((3, 3)), uv=np.zeros((3, 2)),
            triangles=np.array([[0, 1, 2]], dtype=np.int32),
            material=np.zeros(1, np.int32), kind=np.zeros(1, np.int32),
            material_names=["brick", "paint"], kind_names=["muur", "hek"],
            see_through=["hek"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = save_barriers(barriers, Path(tmp) / "barriers.npz")
            with np.load(path) as data:  # allow_pickle defaults to False
                self.assertEqual([str(n) for n in data["kind_names"]], ["muur", "hek"])
                self.assertEqual([str(n) for n in data["see_through"]], ["hek"])
                for key in data.files:
                    self.assertNotEqual(data[key].dtype, object, key)

    def test_blender_never_unpickles(self):
        self.assertNotIn(
            "allow_pickle=True",
            _scene_source(),
        )
