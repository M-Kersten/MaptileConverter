"""The other things placed in the area, their meshes built on the Python side:
traffic signs, lights, road paint and covers, and windmill sails, wind
turbines and solar panels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scene.common import _weld_corners, build_mesh_object, log
from scene.materials import table_material


def build_signs(scene: dict, work_dir: Path, material):
    """Traffic signs: poles, faces and backs, built on the Python side.

    One object and one material: every face is a cell of one atlas, cut to its
    outline by the alpha, so five hundred poles are one draw. The geometry
    arrives finished -- poles as octagonal tubes, each sign a quad for its
    face and one behind it for the bare aluminium back -- because the stacking
    and the turning to the road are the part worth testing, and tests cannot
    run Blender.
    """
    signs_file = scene.get("signs", {}).get("file")
    if not signs_file or not (work_dir / signs_file).is_file():
        return None
    data = np.load(work_dir / signs_file)
    sizes = data["sizes"]
    if len(sizes) == 0:
        return None
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    vertices = data["vertices"] - np.array([origin_x, origin_y, z_offset])
    loops = data["loops"]
    obj = build_mesh_object(
        "TrafficSigns",
        vertices,
        loops,
        np.concatenate([[0], np.cumsum(sizes)[:-1]]),
        sizes,
        data["uv"][loops],
        np.zeros(len(sizes)),
        [material],
        shade_smooth=False,
    )
    log(
        f"traffic signs: {len(data['pole_xy'])} poles, {len(sizes)} faces"
    )
    return obj


TRAFFIC_OBJECTS = (
    # npz prefix, object name
    ("signs", "TrafficSigns"),
    ("signals", "TrafficLights"),
    ("markings", "RoadMarkings"),
    ("symbols", "RoadSymbols"),
    ("covers", "StreetCovers"),
)
# Drawn through the alpha-cut material: a symbol is white paint on a cell
# that is otherwise transparent.
CUTOUT_TRAFFIC = ("symbols",)


def build_traffic(scene: dict, work_dir: Path, material, cutout_material=None) -> list:
    """Signs, lights, road paint and covers, one object each.

    The meshes arrive finished from `src/traffic.py`, in RD and NAP: all that
    is left to do here is move them to the model's origin. They share one
    atlas, and all but the symbols one material.
    """
    traffic_file = scene.get("traffic", {}).get("file")
    if not traffic_file or not (work_dir / traffic_file).is_file():
        return []

    data = np.load(work_dir / traffic_file)
    origin_x, origin_y = scene["origin_rd"]
    shift = np.array([origin_x, origin_y, float(scene["ground_z_offset_nap"])])

    objects = []
    for prefix, name in TRAFFIC_OBJECTS:
        if f"{prefix}_faces" not in data.files:
            continue
        if prefix in CUTOUT_TRAFFIC and cutout_material is None:
            continue
        faces = np.asarray(data[f"{prefix}_faces"], dtype=np.int64)
        if not len(faces):
            continue
        vertices = np.asarray(data[f"{prefix}_vertices"], dtype=np.float64) - shift
        uv = np.asarray(data[f"{prefix}_uv"], dtype=np.float64)
        n_triangles = len(faces)
        loops = faces.reshape(-1)
        objects.append(
            build_mesh_object(
                name,
                vertices,
                loops,
                np.arange(0, n_triangles * 3, 3),
                np.full(n_triangles, 3),
                uv[loops],
                np.zeros(n_triangles),
                [cutout_material if prefix in CUTOUT_TRAFFIC else material],
                shade_smooth=False,
            )
        )
        log(f"{name}: {n_triangles} triangles")
    return objects


# By npz key, the object each becomes and its material. The solar panels
# (src/solar.py) are dark glass on galvanised posts.
LANDMARK_OBJECTS = {
    "sails": "WindmillSails", "turbines": "WindTurbines",
    "solar_panels": "SolarPanels", "solar_posts": "SolarPosts",
}
LANDMARK_MATERIALS = {
    "sails": "Wieken", "turbines": "Windturbine",
    "solar_panels": "Zonnepaneel", "solar_posts": "Zonnepaneelpaal",
}


def build_landmarks(
    scene: dict, work_dir: Path, parts: dict | None = None, materials: dict | None = None
) -> list:
    """Windmill sails and wind turbines, built in RD by `src/landmarks.py`;
    with `parts` and their `materials`, the other meshes the same file
    carries."""
    landmark_file = scene.get("landmarks", {}).get("file")
    if not landmark_file or not (work_dir / landmark_file).is_file():
        return []
    data = np.load(work_dir / landmark_file)
    origin_x, origin_y = scene["origin_rd"]
    shift = np.array([origin_x, origin_y, float(scene["ground_z_offset_nap"])])
    parts, materials = parts or LANDMARK_OBJECTS, materials or LANDMARK_MATERIALS
    objects = []
    for key, name in parts.items():
        if key not in data.files or not len(data[key]):
            continue
        triangles = np.asarray(data[key], dtype=np.float64) - shift
        corners, indices = _weld_corners(triangles.reshape(-1, 3))
        n_triangles = len(triangles)
        material = table_material(materials[key])
        objects.append(build_mesh_object(
            name, corners, indices, np.arange(0, n_triangles * 3, 3),
            np.full(n_triangles, 3), _box_uvs(triangles, 4.0),
            np.zeros(n_triangles), [material], shade_smooth=False,
        ))
        log(f"{name}: {n_triangles} triangles")
    return objects


def _box_uvs(triangles: np.ndarray, scale: float) -> np.ndarray:
    """Metre UVs projected along each triangle's own main axis, (n*3, 2).

    A deck is mapped from above, a wall from the side it faces. Mapping
    everything from above, as this used to, smeared a pier's or an arch's
    walls into vertical streaks: every point straight above another has the
    same x and y.
    """
    edges_a = triangles[:, 1] - triangles[:, 0]
    edges_b = triangles[:, 2] - triangles[:, 0]
    normal = np.abs(np.cross(edges_a, edges_b))
    flat = triangles.reshape(-1, 3)
    uvs = flat[:, :2].copy()
    facing_x = np.repeat((normal[:, 0] >= normal[:, 1]) & (normal[:, 0] > normal[:, 2]), 3)
    facing_y = np.repeat((normal[:, 1] > normal[:, 0]) & (normal[:, 1] > normal[:, 2]), 3)
    uvs[facing_x] = flat[facing_x][:, [1, 2]]
    uvs[facing_y] = flat[facing_y][:, [0, 2]]
    return uvs / float(scale)
