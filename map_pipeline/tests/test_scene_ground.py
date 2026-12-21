"""Tests for blender/scene/ground.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.materials import material, srgb_to_linear
from tests.helpers import (
    HAVE_BPY,
    REPO_ROOT,
    SCENE,
    _FakeMeshObject,
    _FakeModifier,
    _FakeModifiers,
    _layered_fixture,
    _process_namespace,
    _rect_ring,
    types_namespace,
)


class TestLayeredInBlender(unittest.TestCase):
    """The Blender stage's half of the layered style, without Blender.

    The functions are exec'd from blender/scene/ against stand-ins that
    record what Blender would be asked to make: which objects, their
    vertices, and the modifiers stacked on each.
    """

    @classmethod
    def setUpClass(cls):
        from src.layered import build_layered_ground

        terrain, areas = _layered_fixture()
        cls.ground = build_layered_ground(terrain, areas, prefix="T")
        cls.folder = Path(tempfile.mkdtemp())
        cls.ground.save(cls.folder)

    @staticmethod
    def _group(name, sockets):
        items = [types_namespace(item_type="SOCKET", in_out="INPUT", name=n, identifier=i)
                 for n, i in sockets]
        items.append(types_namespace(item_type="SOCKET", in_out="OUTPUT", name="Geometry",
                                     identifier="Socket_0"))
        return types_namespace(name=name, interface=types_namespace(items_tree=items))

    @classmethod
    def _curb_group(cls):
        return cls._group("CurbGenerator", [
            ("Width", "Socket_2"), ("Height", "Socket_3"),
            ("Height Offset Curb", "Socket_4"), ("Walkway Material", "Socket_5"),
            ("Curb Material", "Socket_6"),
        ])

    def _build(self, curb_group, folder=None, paving=None):
        made = []

        def build_mesh_object(name, vertices, loops, starts, sizes, uvs, slots, materials, **kw):
            obj = _FakeMeshObject(name, vertices, loops, starts, sizes, uvs, slots, materials)
            obj.uv_values = np.asarray(uvs, dtype=np.float64)
            made.append(obj)
            return obj

        class _Layer:
            def __init__(self, *args):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def kerb_group(curb):
            # The wrapper passes every input of the generator through.
            return types_namespace(name=f"TerreinLab_Kerbs_{curb.name}", interface=curb.interface,
                                   inner=curb)

        namespace = _process_namespace(
            {"build_layered", "_layer_objects", "_mark_layer_outlines", "_faces_subset",
             "_GROUND", "split_pinches", "_paving_uv",
             "_weighted_normals", "_triangulate_on_export", "set_modifier_input",
             "planar_uv", "LAYER_ROAD", "LAYER_MOTORWAY", "LAYER_WALKWAY", "LAYER_GRASS",
             "LAYER_ROLES"},
            {"build_mesh_object": build_mesh_object, "_Layer": _Layer,
             "table_material": lambda name: f"material {name}",
             "table_row": material, "srgb_to_linear": srgb_to_linear,
             "make_textured_material": lambda name, *a, **k: types_namespace(
                 name=f"photographed {name}", diffuse_color=None),
             "load_curb_generator": lambda: curb_group,
             "_kerb_group": kerb_group},
        )
        # Unpacked from the tuple assignment above.
        self.assertIn("LAYER_WALKWAY", namespace)
        scene = {
            "origin_rd": [1080.0, 2080.0], "ground_z_offset_nap": 0.0,
            "aerial": {"bbox_local": [-80.0, -80.0, 80.0, 80.0]},
            "layered": {
                "file": "layered_ground.npz", "prefix": "T", "kerbs": True,
                "curb": {"Width": 0.3, "Height": 0.15, "Height Offset Curb": 0.02},
                "walkway_material": "", "curb_material": "Beton",
            },
            "_paving": dict(paving or {}),
        }
        summary = namespace["build_layered"](scene, folder or self.folder, "aerial")
        return summary, {obj.name: obj for obj in made}

    def test_the_terrain_wears_what_the_bgt_names_and_the_aerial_elsewhere(self):
        """A yard the BGT names is the terrain in its own material, its UVs
        in metres over the size of its photograph; the ground the BGT names
        nothing keeps the aerial, on the aerial's UVs."""
        from src.layered import TERRAIN, GroundArea, build_layered_ground

        terrain, areas = _layered_fixture()
        yard = GroundArea([_rect_ring(1100.0, 2040.0, 1150.0, 2068.0)], TERRAIN, "Erf")
        ground = build_layered_ground(terrain, [*areas, yard], prefix="T")
        folder = Path(tempfile.mkdtemp())
        ground.save(folder)
        paving = {"Erf": {"colour_path": folder / "paving_Erf.jpg", "normal_path": None,
                          "tile_m": 3.0, "rgb": [117, 118, 115]}}
        _, made = self._build(self._curb_group(), folder, paving)
        obj = made["T_Terrein"]
        self.assertEqual([getattr(m, "name", m) for m in obj.materials], ["aerial", "photographed Erf"])
        xy = obj.data.co[obj.data.loops][:, :2] + np.array([1080.0, 2080.0])
        face = np.repeat(np.arange(len(obj.slots)), obj.data.loop_sizes)
        in_yard = obj.slots[face] == 1
        inside = (xy[:, 0] > 1100.5) & (xy[:, 0] < 1149.5) & (xy[:, 1] > 2040.5) & (xy[:, 1] < 2067.5)
        self.assertTrue(in_yard[inside].all())
        self.assertGreater(int(in_yard.sum()), 0)
        # Metres over the tiles' 3 m; the aerial's UVs run 0 to 1 over the area.
        np.testing.assert_allclose(obj.uv_values[in_yard], (xy[in_yard] - [1080.0, 2080.0]) / 3.0, atol=1e-6)
        self.assertTrue(((obj.uv_values[~in_yard] >= 0) & (obj.uv_values[~in_yard] <= 1)).all())

    def test_the_ground_once_in_pieces(self):
        """"Not needed to have it twice": the terrain object holds only the
        ground no layer covers, every face of the ground is in one object and
        no more, and the pieces meet along shared vertices."""
        from src.layered import TERRAIN

        summary, made = self._build(self._curb_group())
        self.assertEqual(summary["terrain"], "T_Terrein")
        self.assertEqual(summary["objects"], self.ground.object_names)
        self.assertEqual(set(made), {"T_Terrein", *self.ground.object_names})
        terrain = made["T_Terrein"]
        self.assertEqual(terrain["maptile_role"], "terrain")
        self.assertTrue(terrain["maptile_ground"])
        bare = int((self.ground.mesh.face_kind == TERRAIN).sum())
        self.assertEqual(len(terrain.data.polygons), bare)
        self.assertEqual(sum(len(o.data.polygons) for o in made.values()),
                         len(self.ground.mesh))
        self.assertNotIn("ground_layer", terrain.data.made)
        self.assertTrue(terrain.data.made["edge_use_seam"].any())
        self.assertIn("outline_walkway", terrain.groups)
        # No loose vertices: the terrain carries only what its faces use.
        self.assertEqual(len(np.unique(terrain.data.loops)), len(terrain.data.co))
        for obj in made.values():
            with self.subTest(obj=obj.name):
                self.assertEqual(obj.uvs, len(obj.data.loops), "one UV per loop")
                self.assertLess(int(obj.data.loops.max()), len(obj.data.co))

    def test_each_layer_is_the_ground_where_it_is(self):
        """A road or lawn is the ground's own faces at the ground's heights,
        with nothing holding it onto anything. A kerbed walkway carries the
        curb generator, wrapped to lay it flat first and put it back after:
        made for level outlines, it threw spikes up to 0.65 m on ones that
        follow the survey."""
        from src.layered import WALKWAY

        _, made = self._build(self._curb_group())
        mesh = self.ground.mesh
        ground_z = {tuple(np.round(p[:2], 6)): p[2] for p in mesh.vertices}
        origin = np.array([1080.0, 2080.0])
        terrain_xy = {tuple(np.round(p[:2] + origin, 6)) for p in made["T_Terrein"].data.co}
        shared = 0
        for index, name in enumerate(self.ground.object_names):
            obj = made[name]
            layer = self.ground.object_layer[index]
            with self.subTest(obj=name):
                xy = obj.data.co[:, :2] + origin
                below = np.array([ground_z[tuple(np.round(p, 6))] for p in xy])
                np.testing.assert_allclose(obj.data.co[:, 2], below, atol=1e-9)
                shared += sum(tuple(np.round(p, 6)) in terrain_xy for p in xy)
                self.assertTrue(obj["maptile_ground"])
                kinds = [m.type for m in obj.modifiers]
                self.assertNotIn("SHRINKWRAP", kinds)
                # The triangulation last, so it cuts what the others made.
                self.assertEqual(kinds[-1], "TRIANGULATE")
                self.assertEqual(obj.modifiers[-1].quad_method, "FIXED")
                self.assertFalse(obj.modifiers[-1].show_viewport)
                self.assertTrue(obj.modifiers[-1].show_render)
                if layer == WALKWAY:
                    self.assertEqual(obj["maptile_role"], "walkway")
                    self.assertEqual(kinds, ["NODES", "WEIGHTED_NORMAL", "TRIANGULATE"])
                    self.assertEqual(obj.modifiers[0].node_group.name,
                                     "TerreinLab_Kerbs_CurbGenerator")
                    continue
                self.assertEqual(kinds, ["TRIANGULATE"])
        # The layers meet the terrain edge to edge.
        self.assertGreater(shared, 0)

    def test_the_curb_generator_gets_its_settings(self):
        summary, made = self._build(self._curb_group())
        walkways = [n for n, layer in zip(self.ground.object_names, self.ground.object_layer)
                    if made[n]["maptile_role"] == "walkway"]
        self.assertTrue(walkways)
        self.assertEqual(summary["kerbed_objects"], len(walkways))
        self.assertTrue(summary["curb_generator"])
        for name in walkways:
            curb = made[name].modifiers[0]
            self.assertEqual(curb["Socket_2"], 0.3)
            self.assertEqual(curb["Socket_3"], 0.15)
            self.assertEqual(curb["Socket_4"], 0.02)
            self.assertEqual(curb["Socket_6"], "material Beton")
            self.assertNotIn("Socket_5", curb, "no walkway material was asked for")

    def test_without_the_curb_generator_the_walkways_lie_flat(self):
        summary, made = self._build(None)
        self.assertEqual(summary["kerbed_objects"], 0)
        self.assertFalse(summary["curb_generator"])
        for obj in made.values():
            self.assertNotIn("NODES", [m.type for m in obj.modifiers])
            if obj.get("maptile_role") == "walkway":
                self.assertEqual([m.type for m in obj.modifiers], ["TRIANGULATE"])

    def test_footpaths_touching_at_a_corner_get_a_vertex_each(self):
        """Two footpaths meeting at one corner share a vertex with four outline
        edges, and the curb generator, following each outline, paired the
        wrong two: over Utrecht kerbs flew 800 m off. Split, each outline is
        a simple loop; nothing moves."""
        split = _process_namespace({"split_pinches"})["split_pinches"]
        points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                           [2, 1, 0], [2, 2, 0], [1, 2, 0]], dtype=float)
        loops = np.array([0, 1, 2, 3, 2, 4, 5, 6])
        starts, sizes = np.array([0, 4]), np.array([4, 4])
        new_points, new_loops = split(points, loops, starts, sizes)
        self.assertEqual(len(new_points), 8)
        self.assertEqual(new_loops[:4].tolist(), [0, 1, 2, 3])
        self.assertNotEqual(new_loops[4], 2)
        np.testing.assert_array_equal(new_points[new_loops[4]], points[2])
        # Every outline vertex now has exactly two outline edges.
        following = np.array([1, 2, 3, 0, 5, 6, 7, 4])
        pairs = np.sort(np.column_stack([new_loops, new_loops[following]]), axis=1)
        _, inverse, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
        per_vertex = np.bincount(pairs[counts[inverse.ravel()] == 1].ravel())
        self.assertEqual(set(per_vertex[per_vertex > 0].tolist()), {2})
        # Two faces sharing an edge through the corner stay one fan.
        joined = np.array([0, 1, 2, 3, 1, 4, 2])
        same_points, same_loops = split(
            np.vstack([points[:3], points[3:4], [[2, 0, 0]]]), joined,
            np.array([0, 4]), np.array([4, 3]))
        self.assertEqual(same_loops.tolist(), joined.tolist())

    def test_inputs_are_set_the_way_each_blender_keeps_them(self):
        namespace = _process_namespace({"set_modifier_input"})
        group = self._curb_group()
        old = _FakeModifier(node_group=group)
        self.assertTrue(namespace["set_modifier_input"](old, "Height", 0.2))
        self.assertEqual(old["Socket_3"], 0.2)
        self.assertFalse(namespace["set_modifier_input"](old, "Geometry", 1))
        self.assertFalse(namespace["set_modifier_input"](old, "Colour", 1))
        inputs = types_namespace(Socket_3=types_namespace(value=None))
        new = _FakeModifier(node_group=group, properties=types_namespace(inputs=inputs))
        self.assertTrue(namespace["set_modifier_input"](new, "Height", 0.2))
        self.assertEqual(inputs.Socket_3.value, 0.2)
        self.assertNotIn("Socket_3", new)

    def test_the_export_switches_on_what_only_the_render_shows(self):
        """Blender's FBX exporter applies the modifiers the viewport shows,
        whatever its render option says: measured on 4.2 and 5.2, a
        render-only triangulation never reached the file."""
        for path in (SCENE / "export.py",
                     REPO_ROOT / "blender" / "maptile_tools.py"):
            with self.subTest(file=path.name):
                import ast

                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source)
                function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                                and n.name in ("export_fbx", "export_unity_fbx"))
                blocks = [n for n in ast.walk(function) if isinstance(n, ast.With)]
                self.assertTrue(any(
                    "render_modifiers" in ast.unparse(item.context_expr)
                    and any("export_scene.fbx" in ast.unparse(c) for c in ast.walk(block))
                    for block in blocks for item in block.items
                ), f"{function.name} exports outside render_modifiers()")

        objects = []
        for flags in ((False, True), (True, False), (True, True), (False, False)):
            modifiers = _FakeModifiers()
            modifier = modifiers.new("m", "TRIANGULATE")
            modifier.show_viewport, modifier.show_render = flags
            objects.append(types_namespace(modifiers=modifiers))
        objects.append(types_namespace())  # an empty: no modifiers at all
        bpy = types_namespace(data=types_namespace(objects=objects))
        namespace = _process_namespace({"render_modifiers"}, {"bpy": bpy})
        before = [(o.modifiers[0].show_viewport, o.modifiers[0].show_render)
                  for o in objects[:4]]
        with namespace["render_modifiers"]() as switched:
            self.assertEqual(switched, 2)
            for obj in objects[:4]:
                self.assertEqual(obj.modifiers[0].show_viewport, obj.modifiers[0].show_render)
        after = [(o.modifiers[0].show_viewport, o.modifiers[0].show_render) for o in objects[:4]]
        self.assertEqual(after, before)

    def test_the_tools_find_the_layered_objects(self):
        import ast

        source = (REPO_ROOT / "blender" / "maptile_tools.py").read_text(encoding="utf-8")
        terrain = types_namespace(type="MESH", name="T_Terrein", get=lambda k, d=None: (
            "terrain" if k == "maptile_role" else d), modifiers=[])

        def layer(name, role, wrapped):
            wrap = types_namespace(type="SHRINKWRAP", target=terrain, show_viewport=True)
            return types_namespace(type="MESH", name=name, modifiers=[wrap] if wrapped else [],
                                   get=lambda k, d=None: role if k == "maptile_role" else d)

        road = layer("T_Centrum_Oost_Wegen", "road", True)
        applied = layer("T_Wegen_Afstand_NO", "road", False)
        grass = layer("T_Gras_Afstand_NO", "grass", False)
        walkway = layer("T_Centrum_Oost_Voetpaden", "walkway", False)
        walkway.modifiers.append(types_namespace(
            type="NODES", show_viewport=True, node_group=types_namespace(name="Maptile_Drape")))
        other = types_namespace(type="MESH", name="Terrain", modifiers=[],
                                get=lambda k, d=None: d)
        bpy = types_namespace(data=types_namespace(
            objects=[other, road, applied, grass, walkway, terrain],
            collections=types_namespace(get=lambda name: None),
        ))
        namespace = {"bpy": bpy, "np": np}
        for node in ast.parse(source).body:
            if (isinstance(node, ast.FunctionDef) and node.name in
                    ("_terrain_object", "_follows", "_road_objects")) or (
                    isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in
                    ("ROAD_COLLECTION", "TERRAIN_NAME", "GROUND_ROLES")):
                exec(compile(ast.Module([node], []), "maptile_tools.py", "exec"), namespace)
        self.assertIs(namespace["_terrain_object"](), terrain)
        # The wrapped road and the draped walkway follow the terrain; the
        # road whose wrap was applied does not, and is what the terrain must
        # stay under.
        self.assertEqual(namespace["_road_objects"](terrain), [applied])
        self.assertIn("grass", namespace["GROUND_ROLES"])
        # Now the roads are pieces of the ground itself: none is fitted under.
        piece = types_namespace(type="MESH", name="T_Wegen", modifiers=[], get=lambda k, d=None: (
            {"maptile_role": "road", "maptile_ground": True}.get(k, d)))
        bpy.data.objects.append(piece)
        self.assertEqual(namespace["_road_objects"](terrain), [applied])


# Each walkway given (points, faces) kerbed as blender/scene/ kerbs it, and how
# far the furthest point of the result stands outside the walkway's outline.
_KERB_RUN = r"""
import json
import math
import sys

import bpy
import numpy as np
import shapely

blender, cases, out = sys.argv[-3:]
sys.path.insert(0, blender)
from scene import ground

curb = ground.load_curb_generator()
settings = {
    "Width": 0.3, "Height": 0.15, "Height Offset Curb": 0.02, "Curb Slant": 0.6,
    "Bevel": 0.02, "Bevel Inner": 0.015, "Walkway Height Offset": 0.05,
    "Bevel Curb Outer": True, "Bevel Curb Inner": True,
    "Smooth by Angle": math.radians(46.0),
}
result = {}
for name, case in json.loads(open(cases).read()).items():
    if curb is None:
        result[name] = None
        continue
    points = np.column_stack([case["points"], np.zeros(len(case["points"]))])
    faces = case["faces"]
    sizes = np.array([len(f) for f in faces])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    points, loops = ground.split_pinches(points, [i for f in faces for i in f], starts, sizes)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], [loops[s:s + n].tolist() for s, n in zip(starts, sizes)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    modifier = obj.modifiers.new("CurbGenerator", "NODES")
    modifier.node_group = ground._kerb_group(curb)
    for key, value in settings.items():
        ground.set_modifier_input(modifier, key, value)
    held = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    built = held.to_mesh()
    outline = shapely.union_all([shapely.Polygon(points[f, :2]) for f in faces])
    result[name] = max(outline.distance(shapely.Point(v.co.x, v.co.y)) for v in built.vertices)
    held.to_mesh_clear()
open(out, "w").write(json.dumps(result))
"""


# A walkway kerbed as blender/scene/ kerbs it, its UVs in metres over a
# paving's size as the ground lays them: the UVs of the result's faces that
# look up, against where each corner stands.
_KERB_UV_RUN = r"""
import json
import sys

import bpy
import numpy as np

blender, out = sys.argv[-2:]
sys.path.insert(0, blender)
from scene import ground

curb = ground.load_curb_generator()
if curb is None:
    open(out, "w").write(json.dumps(None))
    raise SystemExit(0)
tile = 1.85
points = [(0.0, 0.0, 1.0), (6.0, 0.0, 1.2), (6.0, 4.0, 1.3), (0.0, 4.0, 1.1)]
mesh = bpy.data.meshes.new("walk")
mesh.from_pydata(points, [], [(0, 1, 2, 3)])
layer = mesh.uv_layers.new(name=ground.UV_NAME)
for loop in mesh.loops:
    x, y, _ = points[loop.vertex_index]
    layer.data[loop.index].uv = (x / tile, y / tile)
obj = bpy.data.objects.new("walk", mesh)
bpy.context.scene.collection.objects.link(obj)
modifier = obj.modifiers.new("CurbGenerator", "NODES")
modifier.node_group = ground._kerb_group(curb)
ground.set_modifier_input(modifier, "Width", 0.3)
held = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
built = held.to_mesh()
uv = built.uv_layers[ground.UV_NAME]
error, tops = 0.0, 0
for polygon in built.polygons:
    if polygon.normal.z <= 0.9:
        continue
    tops += 1
    for index in polygon.loop_indices:
        co = built.vertices[built.loops[index].vertex_index].co
        want = np.array([co.x, co.y]) / tile
        error = max(error, float(np.abs(np.array(uv.data[index].uv) - want).max()))
held.to_mesh_clear()
open(out, "w").write(json.dumps({"tops": tops, "error": error}))
"""


_GUARDRAIL_RUN = r"""
import json
import sys

import bpy
import numpy as np

blender, out = sys.argv[-2:]
sys.path.insert(0, blender)
from scene import ground_summary, structures

# The sheet, 20 m by 10 m at 0, and over its east half a bridge's street 5 m up.
vertices = np.array([
    [0, 0, 0], [20, 0, 0], [20, 10, 0], [0, 10, 0],
    [10, 0, 5], [20, 0, 5], [20, 10, 5], [10, 10, 5],
], dtype=float)
ground_summary._GROUND.clear()
ground_summary._GROUND.update(
    vertices=vertices, loops=np.arange(8), starts=np.array([0, 4]), sizes=np.array([4, 4]),
    deck=np.array([False, True]),
)
# A post on the sheet beside the bridge, one on the sheet under it, one on its street.
posts = json.loads(sys.argv[-3])
corners, tops = [], []
for x, ground in posts:
    corners += [[x + dx, 5.0 + dy, ground - 0.10] for dx in (-0.05, 0.05) for dy in (-0.05, 0.05)]
    tops.append([x, 5.0, ground + 0.75])
mesh = bpy.data.meshes.new("rail")
mesh.from_pydata(corners + tops, [], [])
obj = bpy.data.objects.new("rail", mesh)
bpy.context.scene.collection.objects.link(obj)
structures._GUARDRAIL_POINTS.clear()
structures._GUARDRAIL_POINTS.update(corners=np.array(corners), tops=np.array(tops))
found = ground_summary._layered_summary({"objects": [], "guardrail_object": obj.name})
open(out, "w").write(json.dumps(found.get("guardrail")))
"""


_TERRAIN_RUN = r"""
import json
import sys

import bpy

blender, out = sys.argv[-2:]
sys.path.insert(0, blender)
from scene import ground_summary

# Ground that drops 2 m at a wall: the wall's top and its foot are one place.
points = [(0, 0, 2), (1, 0, 2), (1, 1, 2), (0, 1, 2), (1, 0, 0), (1, 1, 0), (2, 0, 0), (2, 1, 0)]
faces = [(0, 1, 2, 3), (1, 4, 5, 2), (4, 6, 7, 5)]
names = []
for name, mine in (("one", faces), ("high", faces[:1]), ("low", faces[1:])):
    used = sorted({i for face in mine for i in face})
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([points[i] for i in used], [], [tuple(used.index(i) for i in face) for face in mine])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
found = {
    "whole": ground_summary._terrain_summary(["one"]),
    "cut": ground_summary._terrain_summary(["high", "low"]),
}
open(out, "w").write(json.dumps(found))
"""


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestTerrainSummaryInBlender(unittest.TestCase):
    def test_the_ground_counts_the_same_however_it_is_cut_into_objects(self):
        """A vertex counts once per place on the map: the top and the foot of
        a wall the ground drops at are one, in one object as in two."""
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "run.py").write_text(_TERRAIN_RUN, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(folder / "run.py"), str(REPO_ROOT / "blender"),
                 str(folder / "out.json")],
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            found = json.loads((folder / "out.json").read_text(encoding="utf-8"))
        self.assertEqual(found["whole"]["vertices"], 6)
        self.assertEqual(found["cut"]["vertices"], 6)
        self.assertEqual(found["whole"]["faces"], found["cut"]["faces"])


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestGuardrailsInBlender(unittest.TestCase):
    """How the summary measures the guardrails against the ground as built."""

    def _measured(self, posts):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "run.py").write_text(_GUARDRAIL_RUN, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(folder / "run.py"), json.dumps(posts),
                 str(REPO_ROOT / "blender"), str(folder / "out.json")],
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            return json.loads((folder / "out.json").read_text(encoding="utf-8"))

    def test_a_post_on_a_bridge_is_measured_against_its_street(self):
        """The posts at the ends of the viaduct at Hazeldonk (RD 109880,
        389430) stand on the street on its deck. Measured against the sheet
        under it they read 0.19 m out of the ground; and a post on the ground
        under a bridge does not stand on the street overhead."""
        found = self._measured([[5.0, 0.0], [15.0, 0.0], [15.0, 5.0]])
        self.assertEqual(found["posts_found"], 3)
        self.assertAlmostEqual(found["foot_depth_min_m"], 0.10, places=3)
        self.assertAlmostEqual(found["foot_depth_max_m"], 0.10, places=3)
        self.assertAlmostEqual(found["rail_top_min_m"], 0.75, places=3)
        self.assertAlmostEqual(found["rail_top_max_m"], 0.75, places=3)

    def test_a_post_out_of_the_ground_still_reads_so(self):
        found = self._measured([[5.0, 0.0], [15.0, 5.3]])
        self.assertAlmostEqual(found["foot_depth_min_m"], -0.20, places=3)


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestKerbsInBlender(unittest.TestCase):
    """The curb generator on walkways the layered ground hands it."""

    @staticmethod
    def _faces(polygon):
        """The polygon as triangles sharing their corners, facing up as the
        layered ground's faces do: the curb generator kerbs a face turned
        over on its outside."""
        import shapely

        triangles = shapely.orient_polygons(shapely.constrained_delaunay_triangles(polygon)).geoms
        corners = np.round([t.exterior.coords[:3] for t in triangles], 6)
        points, index = np.unique(corners.reshape(-1, 2), axis=0, return_inverse=True)
        return {"points": points.tolist(), "faces": index.reshape(-1, 3).tolist()}

    def _kerbed(self, cases):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "run.py").write_text(_KERB_RUN, encoding="utf-8")
            (folder / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(folder / "run.py"), str(REPO_ROOT / "blender"),
                 str(folder / "cases.json"), str(folder / "out.json")],
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            return json.loads((folder / "out.json").read_text(encoding="utf-8"))

    def test_the_walkway_keeps_its_paving_at_its_size_through_the_generator(self):
        """The curb generator lays UVs of its own, along its kerbs; the
        walkway's paving was one texel stretched over every footpath. Every
        face of the result that looks up carries the walkway's own UVs."""
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "run.py").write_text(_KERB_UV_RUN, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(folder / "run.py"), str(REPO_ROOT / "blender"),
                 str(folder / "out.json")],
                capture_output=True, text=True, timeout=600,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            found = json.loads((folder / "out.json").read_text(encoding="utf-8"))
        if found is None:
            self.skipTest("no curb generator asset")
        self.assertGreater(found["tops"], 0)
        self.assertLess(found["error"], 0.01)

    def test_a_thin_strip_of_bare_ground_does_not_become_a_kerbed_needle(self):
        """Over Delft a needle of bare ground 5 degrees across, thinner than a
        row, lay along a footpath. Folded into the footpath, the one it shared
        most outline with, its tip met the rest of the footpath at one point
        round a lawn, and the curb generator threw the kerb mitred round that
        tip 6.7 m, past the edge of the area. The strip goes to a neighbour
        without kerbs instead, and the kerb stays on the path."""
        import shapely

        from src.layered import GRASS, ROAD, STRIDE, TERRAIN, WALKWAY, _code
        from src.layered_mesh import THIN_M, _without_thin

        walk = _code(WALKWAY, "Beton_Geel")
        # A 3 degree needle 4 m long ending on a street, the footpath along
        # both its sides; a lawn and a patch of bare ground either side of its
        # tip.
        needle = shapely.Polygon([(0, 0), (4, 0), (4, 0.21)])
        lawn = shapely.Polygon([(0, 0), (2, 0.105), (0, 3)])
        ground = shapely.Polygon([(0, 0), (1, 0), (1, -2), (-4, -2), (-4, 0)])
        street = shapely.box(4, -6, 10, 6)
        path = shapely.box(-6, -6, 4, 6).difference(shapely.union_all([needle, lawn, ground]))
        pieces = [(path, walk), (needle, TERRAIN * STRIDE), (lawn, _code(GRASS, "Gras")),
                  (ground, TERRAIN * STRIDE), (street, _code(ROAD, "Asfalt"))]

        def walkway(**kw):
            folded, count = _without_thin(pieces, THIN_M, **kw)
            self.assertEqual(count, 1)
            return shapely.union_all([p for p, c in folded if c == walk])

        before = walkway()
        after = walkway(kerbed_codes={walk})
        # As it was: the needle went to the footpath, its tip touching the
        # rest of it at one point.
        self.assertAlmostEqual(before.area, path.area + needle.area, places=2)
        # Now the footpath is as the BGT drew it.
        self.assertTrue(after.equals(path))

        past = self._kerbed({"before": self._faces(before), "after": self._faces(after)})
        if past["after"] is None:
            self.skipTest("the curb generator needs Blender 5")
        # The shape the defect needs: kerbed, the needle throws its kerb
        # metres (4.9 m when this was written).
        self.assertGreater(past["before"], 1.0)
        # Without it nothing stands outside the footpath.
        self.assertLess(past["after"], 0.01)
