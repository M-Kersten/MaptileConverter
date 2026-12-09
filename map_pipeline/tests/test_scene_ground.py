"""Tests for blender/scene/ground.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import (
    HAVE_BPY,
    REPO_ROOT,
    SCENE,
    _layered_fixture,
    _process_namespace,
    types_namespace,
)


class _FakeModifiers(list):
    def new(self, name, kind):
        modifier = _FakeModifier(name=name, type=kind, show_viewport=True, show_render=True)
        self.append(modifier)
        return modifier


class _FakeModifier(dict):
    """A modifier: attributes as Blender's, item access as Blender 4's inputs."""

    def __init__(self, **kwargs):
        super().__init__()
        self.__dict__.update(kwargs)


class _FakeMesh:
    def __init__(self, vertices, loops, sizes):
        self.co = np.asarray(vertices, dtype=np.float64)
        self.loops = np.asarray(loops)
        self.polygons = list(range(len(sizes)))
        self.vertices = list(range(len(self.co)))
        self.made = {}
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        following = np.arange(len(self.loops)) + 1
        following[starts + np.asarray(sizes) - 1] = starts
        pairs = np.sort(np.column_stack([self.loops, self.loops[following]]), axis=1)
        self.edge_pairs = np.unique(pairs, axis=0)
        mesh = self

        class Attributes:
            @staticmethod
            def new(name, kind, domain):
                values = {}
                mesh.made[name] = values

                class data:  # noqa: N801 - mirrors bpy
                    @staticmethod
                    def foreach_set(key, array):
                        values[key] = np.array(array)

                return types_namespace(data=data)

        class Edges(list):
            @staticmethod
            def foreach_get(key, out):
                out[:] = mesh.edge_pairs.ravel()

            @staticmethod
            def foreach_set(key, array):
                mesh.made["edge_" + key] = np.array(array)

        self.attributes = Attributes
        self.edges = Edges(range(len(self.edge_pairs)))


class _FakeMeshObject(dict):
    def __init__(self, name, vertices, loops, starts, sizes, uvs, slots, materials):
        super().__init__()
        self.name = name
        self.type = "MESH"
        self.data = _FakeMesh(vertices, loops, sizes)
        self.modifiers = _FakeModifiers()
        self.groups = {}
        self.uv, self.slots, self.materials = np.asarray(uvs), np.asarray(slots), list(materials)
        self.uvs, self.sizes = len(uvs), np.asarray(sizes)
        owner = self

        class Groups:
            @staticmethod
            def new(name):
                members = []
                owner.groups[name] = members
                return types_namespace(add=lambda ids, w, mode: members.extend(ids))

        self.vertex_groups = Groups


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

    def _build(self, curb_group):
        made = []

        def build_mesh_object(name, vertices, loops, starts, sizes, uvs, slots, materials, **kw):
            obj = _FakeMeshObject(name, vertices, loops, starts, sizes, uvs, slots, materials)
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
             "_GROUND", "split_pinches", "_slots", "ground_uv",
             "_weighted_normals", "_triangulate_on_export", "set_modifier_input",
             "planar_uv", "LAYER_ROAD", "LAYER_MOTORWAY", "LAYER_WALKWAY", "LAYER_GRASS",
             "LAYER_ROLES"},
            {"build_mesh_object": build_mesh_object, "_Layer": _Layer,
             "table_material": lambda name: f"material {name}",
             "aerial_material": lambda scene, out_dir: "aerial",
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
        }
        summary = namespace["build_layered"](scene, self.folder, self.folder)
        return summary, {obj.name: obj for obj in made}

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

    def test_every_face_wears_the_table_with_uvs_in_metres(self):
        """Contract 4.1 and 4.3: every ground face has a material of the
        table, the terrain the photo only where the BGT says nothing; a face
        in a table material has u, v = local x, y in metres, the photo's
        faces the photo's UV. The fixture's yard, a 40 m square, spans 40 m
        of UV both ways."""
        from src.layered import MATERIAL_NAMES

        _, made = self._build(self._curb_group())
        table = {f"material {name}" for name in MATERIAL_NAMES}
        yard = []
        for obj in made.values():
            with self.subTest(obj=obj.name):
                slots = obj.slots.astype(int)
                worn = [obj.materials[i] for i in np.unique(slots)]
                if obj.name == "T_Terrein":
                    self.assertEqual(obj.materials[0], "aerial")
                    self.assertLessEqual(set(obj.materials[1:]), table)
                else:
                    self.assertLessEqual(set(worn), table)
                corners = obj.data.co[obj.data.loops][:, :2]
                photo = np.repeat([obj.materials[i] == "aerial" for i in slots], obj.sizes)
                np.testing.assert_allclose(obj.uv[~photo], corners[~photo], atol=1e-9)
                np.testing.assert_allclose(obj.uv[photo], (corners[photo] + 80.0) / 160.0,
                                           atol=1e-9)
                if "material Klinkers_Grijs" in obj.materials:
                    at = obj.materials.index("material Klinkers_Grijs")
                    yard.append(obj.uv[np.repeat(slots == at, obj.sizes)])
        uv = np.concatenate(yard)
        np.testing.assert_allclose(uv.max(axis=0) - uv.min(axis=0), [40.0, 40.0], rtol=0.01)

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


# The ground and the barriers built in Blender, the curb generator run, and
# every face read back as Blender evaluates it: its material, and the UV span
# and the size of the faces of each material.
_BUILD = """
import json
import sys
from pathlib import Path

sys.path[:0] = sys.argv[1:3]
import bpy
import numpy as np
from scene.ground import build_layered
from scene.structures import build_barriers

folder = Path(sys.argv[3])
scene = json.loads((folder / "scene.json").read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
build_layered(scene, folder, folder)
build_barriers(scene, folder, folder)
depsgraph = bpy.context.evaluated_depsgraph_get()
out = {}
for obj in bpy.context.scene.objects:
    if obj.type != "MESH":
        continue
    mesh = obj.evaluated_get(depsgraph).to_mesh()
    uv = np.empty(len(mesh.loops) * 2)
    mesh.uv_layers[0].data.foreach_get("uv", uv)
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    corner = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corner)
    total = np.empty(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", total)
    slot = np.empty(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("material_index", slot)
    face = np.repeat(np.arange(len(total)), total)
    found = {}
    for index in np.unique(slot):
        material = mesh.materials[index] if index < len(mesh.materials) else None
        loops = slot[face] == index
        xyz = co.reshape(-1, 3)[corner[loops]]
        span = uv.reshape(-1, 2)[loops]
        found[material.name if material else ""] = {
            "faces": int((slot == index).sum()),
            "uv_span": (span.max(axis=0) - span.min(axis=0)).tolist(),
            "xy_span": (xyz[:, :2].max(axis=0) - xyz[:, :2].min(axis=0)).tolist(),
            "z_span": float(np.ptp(xyz[:, 2])),
        }
    out[obj.name] = found
    obj.evaluated_get(depsgraph).to_mesh_clear()
print(json.dumps(out))
"""


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestGroundAndBarriersInBlender(unittest.TestCase):
    """Done when (package A): every ground and barrier face has a material of
    the table -- the terrain the photo only where the BGT says nothing -- and
    UV spans match metres within 1 percent on a known square: the fixture's
    40 m yard, the walkways after the curb generator, a 10 m square stoop."""

    @classmethod
    def setUpClass(cls):
        from PIL import Image

        from src.barriers import (
            AREA_STYLES, LINE_STYLES, BarrierSet, _extrude_rings, _sweep_line, save_barriers,
        )
        from src.layered import build_layered_ground

        terrain, areas = _layered_fixture()
        cls.folder = Path(tempfile.mkdtemp())
        build_layered_ground(terrain, areas, prefix="T").save(cls.folder)
        Image.new("RGB", (8, 8)).save(cls.folder / "aerial.png")
        flat = lambda x, y: np.full(len(np.atleast_1d(x)), 3.0)  # noqa: E731
        stoop = AREA_STYLES[("gebouwinstallatie", "bordes")]
        fence = LINE_STYLES[("scheiding_lijn", "hek")]
        square = np.array([[1100.0, 2010.0], [1110.0, 2010.0], [1110.0, 2020.0],
                           [1100.0, 2020.0]])
        parts = [
            (*_extrude_rings([square], flat, stoop, step_m=0.0), stoop),
            (*_sweep_line(np.array([[1000.0, 2050.0], [1060.0, 2050.0]]), flat, fence), fence),
        ]
        offsets = np.cumsum([0] + [len(v) for v, *_ in parts])
        each = [np.full(len(t), i) for i, (_, t, *_) in enumerate(parts)]
        save_barriers(BarrierSet(
            vertices=np.vstack([v for v, *_ in parts]),
            triangles=np.vstack([t + o for (_, t, *_), o in zip(parts, offsets)]),
            uv=np.vstack([uv for _, _, uv, _ in parts]),
            material=np.concatenate(each), kind=np.concatenate(each),
            material_names=[style.material for *_, style in parts],
            kind_names=[style.name for *_, style in parts],
        ), cls.folder / "barriers.npz")
        scene = {
            "origin_rd": [1080.0, 2080.0], "ground_z_offset_nap": 0.0,
            "aerial": {"bbox_local": [-80.0, -80.0, 80.0, 80.0]},
            "export": {"aerial_name": "aerial.png"},
            "barriers": {"file": "barriers.npz"},
            "layered": {"file": "layered_ground.npz", "prefix": "T", "kerbs": True,
                        "curb": {"Width": 0.3, "Height": 0.15}, "curb_material": "Beton"},
        }
        (cls.folder / "scene.json").write_text(json.dumps(scene))
        result = subprocess.run(
            [sys.executable, "-c", _BUILD, str(REPO_ROOT), str(REPO_ROOT / "blender"),
             str(cls.folder)],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            raise AssertionError(result.stderr[-3000:])
        cls.built = json.loads(result.stdout.strip().splitlines()[-1])

    def test_every_face_wears_a_material_of_the_table(self):
        from src.materials import ROWS

        table = {row.name for row in ROWS}
        self.assertIn("T_Voetpaden", self.built)
        for name, materials in self.built.items():
            with self.subTest(obj=name):
                allowed = table | ({"M_aerial"} if name == "T_Terrein" else set())
                self.assertLessEqual(set(materials), allowed)
        self.assertEqual(set(self.built["Barriers_stoop"]), {"Hardsteen"})
        self.assertEqual(set(self.built["Barriers_fence"]), {"Hek_Gaas"})
        # The kerbs: the curb generator's, in Beton, with UVs that run.
        kerb = self.built["T_Voetpaden"]["Beton"]
        self.assertGreater(kerb["faces"], 0)
        self.assertGreater(min(kerb["uv_span"]), 0.1)

    def test_uv_spans_are_metres(self):
        yard = self.built["T_Terrein"]["Klinkers_Grijs"]
        np.testing.assert_allclose(yard["uv_span"], [40.0, 40.0], rtol=0.01)
        walkway = self.built["T_Voetpaden"]["Beton_Geel"]
        np.testing.assert_allclose(walkway["uv_span"], walkway["xy_span"], rtol=0.01)
        # 40 m round the stoop's four sides, 10 m across its top.
        stoop = self.built["Barriers_stoop"]["Hardsteen"]
        np.testing.assert_allclose(stoop["uv_span"], [40.0, 10.0], rtol=0.01)
        fence = self.built["Barriers_fence"]["Hek_Gaas"]
        self.assertAlmostEqual(fence["uv_span"][0], 60.0, delta=0.6)
