"""What the test files share: the paths, the switch for the network tests,
and the helpers more than one file uses.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# The network tests run unless TERREINLAB_OFFLINE=1.
RUN_NETWORK = os.environ.get("TERREINLAB_OFFLINE") != "1"


# Found, not imported: importing it loads the whole of Blender.
HAVE_BPY = importlib.util.find_spec("bpy") is not None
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


def cross2d(a: np.ndarray, b: np.ndarray):
    """Z component of the cross product of 2-D vectors.

    NumPy 2.0 deprecated passing 2-D vectors to np.cross and will remove it,
    so the determinant is spelled out rather than relying on that path.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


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
    hole in the street's polygon, as the BGT has it), a paved yard, which
    the terrain keeps in its own material, and a bridge deck at level 1,
    which the layers leave to the structures stage.
    """
    from src.elevation import TerrainResult
    from src.geo import BBox
    from src.layered import GRASS, MOTORWAY, ROAD, TERRAIN, WALKWAY, GroundArea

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
        GroundArea([_rect_ring(1020.0, 2100.0, 1060.0, 2140.0)], TERRAIN, "Klinkers_Grijs"),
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
