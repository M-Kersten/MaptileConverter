"""What the test files share: the paths, the switch for the network tests,
and the fixtures and builders more than one file uses.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent

# The network tests run unless TERREINLAB_OFFLINE is set.
RUN_NETWORK = not os.environ.get("TERREINLAB_OFFLINE")
# Found, not imported: importing it loads the whole of Blender.
HAVE_BPY = importlib.util.find_spec("bpy") is not None


def _block(x0, y0, x1, y1, z0, z1):
    """A 3DBAG-shaped box: four walls and a roof, faces outward, no floor."""
    from src.buildings import triangulate_surface

    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    walls = [
        triangulate_surface([np.array([[ax, ay, z0], [bx, by, z0], [bx, by, z1], [ax, ay, z1]], float)])
        for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1])
    ]
    roof = triangulate_surface([np.array([[x, y, z1] for x, y in corners], float)])
    return np.concatenate(walls), roof


def _building_over(polygons, *, height=15.0, ground=lambda x, y: np.zeros(np.shape(x)), **cfg):
    """A 20 x 10 m block with `polygons` -- (shapely polygon, kind) -- under it."""
    from src.buildings import Building, BuildingSet
    from src.passages import PassageArea, cut_passages

    walls, roof = _block(0, 0, 20, 10, 0, height)
    building = Building("NL.IMBAG.Pand.1", walls, roof, 0.0, height, 3, wall_top_nap=height)
    buildings = BuildingSet([building])
    buildings.passages = cut_passages(
        buildings, [PassageArea(p, k) for p, k in polygons], ground, cfg or None
    )
    return building, buildings.passages, buildings


# The Blender stage: a package of modules, run through its main.py.
SCENE = REPO_ROOT / "blender" / "scene"


def _scene_source() -> str:
    """Every module of the Blender stage, one after the other.

    Each starts on a `# ---` line, so a definition read out of it by pattern
    ends where its module does.
    """
    return "".join(
        f"\n# --- {path.name}\n" + path.read_text(encoding="utf-8")
        for path in sorted(SCENE.glob("*.py"))
    )


def _stubbed_process(record):
    """blender/scene/'s functions, exec'd against stubs instead of bpy.

    `record(name, vertices, loops, starts, totals, uvs, mats, materials, **kw)`
    stands in for `build_mesh_object` and sees what each builder hands it.
    """
    import ast

    class FakeAttributes:
        """Mesh attributes: created and filled, never read back here."""

        @staticmethod
        def new(name, kind, domain):
            class Attribute:
                class data:  # noqa: N801 - mirrors bpy
                    @staticmethod
                    def foreach_set(key, values):
                        pass
            return Attribute

    class FakeMesh:
        attributes = FakeAttributes

    class Stub(str):
        """What the builders get back: a name they can also set things on."""

        data = FakeMesh

        def __setitem__(self, key, value):
            self.__dict__[key] = value

        def __getitem__(self, key):
            return self.__dict__[key]

    def stub(name, *args, **kw):
        record(name, *args, **kw)
        return Stub(name)

    class FakeObject(dict):
        """Enough of a Blender object for a builder to place and name it."""

        def __init__(self, name, data=None):
            super().__init__()
            self.name = name
            self.data = data
            self.location = (0.0, 0.0, 0.0)
            self.rotation_euler = [0.0, 0.0, 0.0]
            self.scale = (1.0, 1.0, 1.0)
            self.parent = None

    class FakeBpy:
        class data:  # noqa: N801 - mirrors bpy.data
            class objects:  # noqa: N801
                @staticmethod
                def new(name, data):
                    return FakeObject(name, data)

                @staticmethod
                def remove(obj):
                    pass

        class context:  # noqa: N801 - mirrors bpy.context
            class scene:  # noqa: N801
                class collection:  # noqa: N801
                    class objects:  # noqa: N801
                        @staticmethod
                        def link(obj):
                            pass

    namespace = {
        "np": np, "Path": Path, "log": lambda *a: None, "bpy": FakeBpy,
        "build_mesh_object": stub,
        "make_material": lambda *a, **k: "M",
        "make_textured_material": lambda *a, **k: "M",
        "table_material": lambda *a, **k: "M",
    }
    import sys

    def stdlib(node) -> bool:
        """An import of the standard library's, which any Python has: json,
        dataclasses. Not bpy, and not the stage's own modules, flattened here."""
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
        return all(n.split(".")[0] in sys.stdlib_module_names for n in names)

    # Pull in every helper and table the builders lean on, module by module.
    for node in ast.parse(_scene_source()).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and not stdlib(node):
            continue
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign,
                                 ast.Import, ast.ImportFrom)):
            continue
        # Stubbed above, and the real ones need bpy.
        if getattr(node, "name", None) in ("build_mesh_object", "table_material"):
            continue
        try:
            exec(compile(ast.Module([node], []), "blender/scene", "exec"), namespace)  # noqa: S102 - our own source
        except Exception:  # noqa: BLE001 - helpers needing bpy are not our target
            pass
    return namespace


def types_namespace(**kwargs):
    import types

    return types.SimpleNamespace(**kwargs)


def _rect_ring(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float)


def _layered_fixture():
    """A 160 m square with everything the layered ground is made of.

    Lumpy ground with the motorway on a 2 m bank along the south, a street
    across the middle with a footpath either side and a brick side street
    off it to the north, a lawn, a green traffic island in the street (a
    hole in the street's polygon, as the BGT has it), and a bridge deck at
    level 1, which the layers leave to the structures stage.
    """
    from src.elevation import TerrainResult
    from src.geo import BBox
    from src.layered import GRASS, MOTORWAY, ROAD, WALKWAY, GroundArea

    bbox = BBox(1000.0, 2000.0, 1160.0, 2160.0)
    axis_x = np.linspace(bbox.xmin, bbox.xmax, 81)
    axis_y = np.linspace(bbox.ymin, bbox.ymax, 81)
    gx, gy = np.meshgrid(axis_x, axis_y)
    heights = (
        3.0 + 1.5 * np.sin((gx - 1000.0) / 23.0) * np.cos((gy - 2000.0) / 31.0)
        + np.clip((20.0 - np.abs(gy - 2020.0)) / 5.0, 0.0, 2.0)
    ).astype(np.float32)
    terrain = TerrainResult(
        heights=heights.copy(), xs=axis_x, ys=axis_y, bbox=bbox, center_z_nap=3.0,
        nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
        coverage_id="t", resolution_m=0.5, measured=heights.copy(),
    )
    island = _rect_ring(1120.0, 2078.0, 1130.0, 2082.0)
    areas = [
        GroundArea([_rect_ring(1000.0, 2010.0, 1160.0, 2030.0)], MOTORWAY, "Asfalt"),
        GroundArea([_rect_ring(1000.0, 2075.0, 1160.0, 2085.0), island[::-1]], ROAD, "Asfalt"),
        GroundArea([_rect_ring(1075.0, 2085.0, 1085.0, 2160.0)], ROAD, "Bakstenen"),
        GroundArea([_rect_ring(1000.0, 2072.0, 1160.0, 2075.0)], WALKWAY, "Beton_Geel"),
        GroundArea([_rect_ring(1000.0, 2085.0, 1075.0, 2088.0)], WALKWAY, "Beton_Geel"),
        GroundArea([_rect_ring(1085.0, 2085.0, 1160.0, 2088.0)], WALKWAY, "Beton_Geel"),
        GroundArea([island], GRASS, "Gras"),
        GroundArea([_rect_ring(1100.0, 2100.0, 1150.0, 2150.0)], GRASS, "Gras"),
        GroundArea([_rect_ring(1030.0, 2000.0, 1040.0, 2045.0)], ROAD, "Asfalt", level=1),
    ]
    return terrain, areas


def _process_namespace(names, extra=None):
    """Functions and constants from blender/scene/, without Blender.

    Each is exec'd on its own into one namespace, with whatever stand-ins for
    bpy the caller passes in `extra`.
    """
    import ast
    import contextlib

    source = _scene_source()
    namespace = {"np": np, "Path": Path, "log": lambda *a: None, "contextlib": contextlib}
    namespace.update(extra or {})
    for node in ast.parse(source).body:
        wanted = (
            isinstance(node, ast.FunctionDef) and node.name in names
        ) or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(n, ast.Name) and n.id in names
                for target in node.targets for n in ast.walk(target)
            )
        )
        if wanted:
            exec(compile(ast.Module([node], []), "blender/scene", "exec"), namespace)  # noqa: S102
    return namespace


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
        self.loop_sizes = np.asarray(sizes)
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
        self.uvs, self.slots, self.materials = len(uvs), np.asarray(slots), list(materials)
        owner = self

        class Groups:
            @staticmethod
            def new(name):
                members = []
                owner.groups[name] = members
                return types_namespace(add=lambda ids, w, mode: members.extend(ids))

        self.vertex_groups = Groups


def _collision_ns(on_build=None):
    """`build_collision` and its helpers, with Blender stubbed out."""
    import re

    source = _scene_source()
    namespace = {
        "np": np, "Path": Path, "log": lambda *a: None,
        "build_mesh_object": on_build or (lambda name, *a, **k: name),
    }
    for constant in ("TREE_TRUNK_FRACTIONS", "TREE_SHAPES_PER_KIND"):
        line = re.search(rf"\n{constant} = .*\n", source)
        assert line is not None, f"{constant} moved"
        exec(line.group(0), namespace)  # noqa: S102 - our own source
    for name in ("_octahedron_canopy", "_box", "_tree_dice", "_lobed_crown",
                 "_tree_instance", "_shape_lean",
                 "_collision_tree_mesh", "reused_colliders", "_weld_corners",
                 "_building_shell", "build_collision"):
        body = re.search(
            rf"\ndef {name}\(.*?\n(?=\ndef |\n# ---)", source, re.S
        )
        assert body is not None, f"{name} moved"
        exec(body.group(0), namespace)  # noqa: S102 - our own source
    return namespace


def _building(identifier, x0, y0, x1, y1, height=10.0, year=1900, floors=3):
    """A flat roof over a rectangle, no walls: what the registers are tried on."""
    from src.buildings import Building

    roof = np.array([
        [[x0, y0, height], [x1, y0, height], [x1, y1, height]],
        [[x0, y0, height], [x1, y1, height], [x0, y1, height]],
    ])
    return Building(
        identifier=identifier, wall_tris=np.zeros((0, 3, 3)), roof_tris=roof,
        ground_z_nap=0.0, roof_max_nap=height, floors=floors, wall_top_nap=height,
        build_year=year, footprint_m2=(x1 - x0) * (y1 - y0),
    )
