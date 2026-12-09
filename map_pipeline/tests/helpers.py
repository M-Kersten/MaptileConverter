"""Fixtures and helpers that more than one test file uses."""

from __future__ import annotations

from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent


def cross2d(a: np.ndarray, b: np.ndarray):
    """Z component of the cross product of 2-D vectors.

    NumPy 2.0 deprecated passing 2-D vectors to np.cross and will remove it,
    so the determinant is spelled out rather than relying on that path.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float)


def _street_fixture(*, with_network=True):
    """A T-junction: a main street running east, a side street going north.

    Carriageways 6 m wide with a 2 m footway either side, the main street's
    north footway broken where the side street joins. Centrelines as NWB
    gives them: one section per stretch between junctions, junction ids shared
    where they meet.
    """
    from src.nwb import Centreline, Network
    from src.surfaces import CLASS_FOOTPATH, CLASS_ROAD, RoadPart

    parts = [
        RoadPart([_rect(0, -3, 60, 3)], CLASS_ROAD, 0),
        RoadPart([_rect(0, -5, 60, -3)], CLASS_FOOTPATH, 0),
        RoadPart([_rect(0, 3, 25, 5)], CLASS_FOOTPATH, 0),
        RoadPart([_rect(35, 3, 60, 5)], CLASS_FOOTPATH, 0),
        RoadPart([_rect(27, 3, 33, 40)], CLASS_ROAD, 0),
        RoadPart([_rect(25, 5, 27, 40)], CLASS_FOOTPATH, 0),
        RoadPart([_rect(33, 5, 35, 40)], CLASS_FOOTPATH, 0),
        # The corners where the footways meet.
        RoadPart([_rect(25, 3, 27, 5)], CLASS_FOOTPATH, 0),
        RoadPart([_rect(33, 3, 35, 5)], CLASS_FOOTPATH, 0),
    ]
    lines = []
    if with_network:
        lines = [
            Centreline(np.array([[-5.0, 0.0], [30.0, 0.0]]), 1, 1, 2, "Hoofdstraat", "RB"),
            Centreline(np.array([[30.0, 0.0], [65.0, 0.0]]), 2, 2, 3, "Hoofdstraat", "RB"),
            Centreline(np.array([[30.0, 0.0], [30.0, 45.0]]), 3, 2, 4, "Zijstraat", "RB"),
        ]
    return parts, Network(lines=lines)


def _build_street(**kwargs):
    from src.roads import build_road_mesh

    parts, network = _street_fixture(with_network=kwargs.pop("with_network", True))
    ground = kwargs.pop("ground", lambda x, y: np.full(np.shape(x), 2.0))
    return parts, build_road_mesh(parts, network, ground=ground, **kwargs)


def _scene_source() -> str:
    """The Blender stage's scene build, blender/scene/, read as one text.

    Each module is closed with a section rule, as each part of it was in the
    one file the checks below were first written against, so a function found
    by its text ends where its module does.
    """
    return "".join(
        path.read_text(encoding="utf-8") + "\n# ---\n"
        for path in sorted((REPO_ROOT / "blender" / "scene").glob("*.py"))
    )


def _outline_terrain():
    """A small area with everything the terrain mesh follows.

    Lumpy ground 2 m above NAP, the T-junction street from `_street_fixture`,
    a house beside it, a pond at 1 m NAP, and a ditch 4 m wide: too narrow
    for a row on each bank, so it is laddered with a bed line down it.
    """
    import types

    from src.elevation import TerrainResult
    from src.geo import BBox
    from src.surfaces import WaterBody

    bbox = BBox(-20.0, -30.0, 100.0, 90.0)
    axis_x = np.linspace(bbox.xmin, bbox.xmax, 61)
    axis_y = np.linspace(bbox.ymin, bbox.ymax, 61)
    gx, gy = np.meshgrid(axis_x, axis_y)
    heights = (2.0 + 0.3 * np.sin(gx / 7.0) * np.cos(gy / 9.0)).astype(np.float32)
    terrain = TerrainResult(
        heights=heights.copy(), xs=axis_x, ys=axis_y, bbox=bbox, center_z_nap=2.0,
        nodata_fraction_raw=0.0, filled_fraction=0.0, geotiff_path=None,
        coverage_id="t", resolution_m=0.5, measured=heights.copy(),
    )
    _, roads = _build_street(ground=terrain.sample)
    angle = np.linspace(0.0, 2.0 * np.pi, 41)[:-1]
    pond = np.column_stack([70.0 + 14.0 * np.cos(angle), 60.0 + 9.0 * np.sin(angle)])
    pond = np.vstack([pond, pond[:1]])
    ditch = _rect(-10.0, -20.0, 80.0, -16.0)
    water = [
        WaterBody(rings=[pond], level_nap=1.0, area_m2=0.0, measured=True),
        WaterBody(rings=[ditch], level_nap=1.2, area_m2=0.0, measured=True),
    ]
    house = np.array([[5.0, 10.0], [15.0, 10.0], [15.0, 20.0], [5.0, 20.0]])
    roof = np.array([
        [[*house[0], 8.0], [*house[1], 8.0], [*house[2], 8.0]],
        [[*house[0], 8.0], [*house[2], 8.0], [*house[3], 8.0]],
    ])
    buildings = types.SimpleNamespace(buildings=[types.SimpleNamespace(roof_tris=roof)])
    return terrain, roads, water, buildings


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
