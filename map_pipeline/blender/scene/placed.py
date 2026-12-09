"""What stands on the ground: the stand-ins for trees and street furniture.

Each is a simple shape on table materials, until Unity has a prefab for its
key of the placement manifest (`src/placements.py`, contract 4.5). A tree
stands where the manifest puts it and is turned as its yaw says; the
furniture is built from the manifest itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import bpy
import numpy as np

from scene.common import build_mesh_object, log
from scene.materials import table_material


# ---------------------------------------------------------------------------
# Trees
# ---------------------------------------------------------------------------


def _octahedron_canopy(subdivisions: int = 1):
    """A low-poly ball: an octahedron, subdivided and pushed onto a sphere.

    One subdivision is 32 triangles, which reads as a canopy at street distance
    without putting a real sphere on every tree in the area.
    """
    verts = [
        (0, 0, 1), (1, 0, 0), (0, 1, 0),
        (-1, 0, 0), (0, -1, 0), (0, 0, -1),
    ]
    faces = [
        (0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1),
        (5, 2, 1), (5, 3, 2), (5, 4, 3), (5, 1, 4),
    ]
    verts = [np.asarray(v, dtype=np.float64) for v in verts]

    for _ in range(subdivisions):
        midpoints: dict[tuple[int, int], int] = {}
        new_faces = []

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in midpoints:
                point = (verts[a] + verts[b]) * 0.5
                verts.append(point / np.linalg.norm(point))
                midpoints[key] = len(verts) - 1
            return midpoints[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        faces = new_faces

    return np.asarray(verts), np.asarray(faces, dtype=np.int64)


def _tree_dice(x, y):
    """Four stable pseudo-random numbers in [0, 1) from a tree's position.

    From the position rather than from a running generator, so a tree looks the
    same whatever else is in the model: turning detection off, or rebuilding
    one group and not the other, must not reshape the trees that were already
    there. A sequential generator cannot promise that, because the order it is
    drawn in changes with the membership.
    """
    seed = np.float64(x) * 73856093.0 + np.float64(y) * 19349663.0
    out = []
    for salt in (0.0, 1.7, 3.1, 5.9):
        value = np.sin(seed * 0.0001 + salt) * 43758.5453
        out.append(float(value - np.floor(value)))
    return out



def _lobed_crown(shape, faces, lobes, crown_r, crown_h, squash, spin):
    """A crown built from overlapping lobes, as (vertices, faces).

    One deformed ellipsoid is still an ellipsoid: push it about as much as you
    like and the outline stays convex, which is what makes a lollipop a
    lollipop. A real broadleaf crown is a cluster of masses with sky showing
    between them, and the only way to an outline like that is more than one
    lump.

    Lobes are placed around the axis and at different heights, overlapping
    enough that the joins read as foliage rather than as separate balls, and
    each is deformed on its own so no two match.
    """
    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    offset = 0

    for lobe in range(lobes):
        turn = spin + lobe * 2.399963  # the golden angle, so nothing lines up
        # A single lobe sits on the axis; several spread around it, and the
        # spread stays well inside the crown radius or the tree reads as a
        # bunch of balloons rather than one canopy.
        half_h = crown_h * 0.5
        out = 0.0 if lobes == 1 else crown_r * 0.34
        rise = 0.0 if lobes == 1 else (lobe / (lobes - 1) - 0.5) * half_h * 0.50
        centre = np.array([out * np.cos(turn), out * np.sin(turn), rise])

        # Each lobe is a lump rather than a copy of the whole crown. Scaling a
        # lobe by the full crown height is what turns three of them into three
        # separate elongated diamonds floating above a stick: at 0.62 they are
        # wider than the gaps between their centres, so the union closes up.
        size = 1.0 if lobes == 1 else 0.62
        radii = np.array([crown_r * size, crown_r * squash * size,
                          half_h * size])

        wobble = (
            1.0
            + 0.28 * np.sin(shape[:, 0] * 2.1 + turn)
            * np.cos(shape[:, 1] * 1.8 - turn * 0.7)
            + 0.16 * np.sin(shape[:, 2] * 3.3 + shape[:, 0] * 1.4 + turn * 1.9)
        )
        all_verts.append(shape * wobble[:, None] * radii + centre)
        all_faces.append(faces + offset)
        offset += len(shape)

    crown = np.vstack(all_verts)

    # Fit the union to the crown it was asked for. Lobes overlap, so their
    # union is smaller than any one of them implies -- three at 0.62 with a
    # spread of 0.25 fill about 0.87 of the height, which made every tree a
    # sixth shorter than the canopy model measured it to be. Scaling the
    # finished cluster is robust to whatever the lobe numbers are, which
    # picking them to add up to one is not.
    low, high = crown.min(axis=0), crown.max(axis=0)
    span = high - low
    want = np.array([crown_r * 2.0, crown_r * squash * 2.0, crown_h])
    # About the middle of the box, not about the mean of the vertices: a lobed
    # crown is not symmetric, so its mean sits off-centre and scaling about it
    # leaves one side longer than asked for. That is how a 28 m tree came out
    # 28.7 m tall.
    crown = (crown - (low + high) * 0.5) * (want / np.maximum(span, 1e-6))

    return crown, np.vstack(all_faces)


# Tree shapes are built once at unit size and shared: every tree is an
# instance of one, scaled to its own crown and height and turned to its own
# angle. Two crown types by size, four trunk proportions, four shapes each.
TREE_TRUNK_FRACTIONS = (0.25, 0.35, 0.45, 0.55)
TREE_SHAPES_PER_KIND = 4
TREE_MATERIALS = {"trunk": "Boomstam", "crown": "Blad"}


def _tree_instance(x: float, y: float, height: float, trunk_h: float) -> dict:
    """Which shape a tree is drawn with, and how it is turned and squashed.

    From the tree's position, so a tree looks the same whatever else is in the
    model. The drawn tree and its collision proxy both read this, which is
    what keeps the proxy round the tree rather than near it.
    """
    spin_d, squash_d, _spare, shape_d = _tree_dice(x, y)
    fraction = trunk_h / max(height, 1e-3)
    trunk = int(np.argmin([abs(fraction - f) for f in TREE_TRUNK_FRACTIONS]))
    return {
        "lobes": 2 if height >= 14.0 else 1,
        "trunk": trunk,
        "shape": int(shape_d * TREE_SHAPES_PER_KIND) % TREE_SHAPES_PER_KIND,
        "spin": spin_d * 2 * np.pi,
        "squash": 0.78 + 0.34 * squash_d,
    }


def _shape_lean(shape: int) -> float:
    """The lean of one unit tree shape, in units of its crown radius."""
    return (_tree_dice(31.0 * shape + 7.0, 17.0 * shape + 3.0)[3] - 0.5) * 0.06


def _unit_tree(lobes: int, trunk_fraction: float, shape: int):
    """One tree at unit size, as (vertices, faces, uvs, material) with its
    foot at 0: a UV per corner, the unit shape seen from the side, and per
    face 0 for the trunk and 1 for the crown, as in `TREE_MATERIALS`.

    One unit tall and one unit of crown radius, so an instance scaled to
    (crown radius, crown radius x squash, height) is that tree. The same
    construction as the per-tree mesh this replaced -- tapered, flared trunk
    with a slight lean, lobed crown -- with the shape drawn from `shape`
    instead of from the tree's position.
    """
    spin = _tree_dice(31.0 * shape + 7.0, 17.0 * shape + 3.0)[0] * 2 * np.pi
    trunk_h = trunk_fraction
    crown_h = max(0.05, 1.0 - trunk_h)
    trunk_sides = 5
    angles = np.linspace(0, 2 * np.pi, trunk_sides, endpoint=False)
    cos_a, sin_a = np.cos(angles + spin), np.sin(angles + spin)
    trunk_r = 0.12
    lean = _shape_lean(shape)
    tops = np.column_stack([
        lean + trunk_r * 0.55 * cos_a, lean * 0.4 + trunk_r * 0.55 * sin_a,
        np.full(trunk_sides, trunk_h + 0.15 * crown_h),
    ])
    mids = np.column_stack([
        trunk_r * cos_a, trunk_r * sin_a, np.full(trunk_sides, trunk_h * 0.35),
    ])
    feet = np.column_stack([
        trunk_r * 1.5 * cos_a, trunk_r * 1.5 * sin_a, np.full(trunk_sides, -0.01),
    ])
    faces = []
    for side in range(trunk_sides):
        nxt = (side + 1) % trunk_sides
        for lower_ring, upper_ring in ((0, 1), (1, 2)):
            a = lower_ring * trunk_sides
            b = upper_ring * trunk_sides
            faces.append([a + side, a + nxt, b + nxt])
            faces.append([a + side, b + nxt, b + side])
    trunk_faces = len(faces)
    shape_verts, shape_faces = _octahedron_canopy(1)
    crown, crown_faces = _lobed_crown(shape_verts, shape_faces, lobes, 1.0, crown_h, 1.0, spin)
    crown = crown + np.array([lean, 0.0, trunk_h + crown_h * 0.5])
    offset = trunk_sides * 3
    vertices = np.vstack([feet, mids, tops, crown])
    faces = np.vstack([np.asarray(faces), crown_faces + offset])
    material = (np.arange(len(faces)) >= trunk_faces).astype(np.int64)
    return vertices, faces, vertices[faces.reshape(-1)][:, [0, 2]], material


def _tree_group_mesh(members, fields, origin, rng=None):
    """The trees exactly as drawn, flattened into one (vertices, faces, uvs).

    Not used to build the scene -- that instances shared shapes -- but the
    same transform the instances get, applied here, so anything that has to
    agree with the drawn trees (the collision proxies, the tests) can measure
    against what is drawn rather than against a description of it.
    """
    xy, ground, heights, crowns, trunks = fields
    origin_x, origin_y, z_offset = origin
    all_verts, all_faces, all_uvs = [], [], []
    offset = 0
    for index in np.flatnonzero(members):
        height = float(heights[index])
        crown_r = float(crowns[index])
        params = _tree_instance(xy[index, 0], xy[index, 1], height, float(trunks[index]))
        vertices, faces, uvs, _ = _unit_tree(
            params["lobes"], TREE_TRUNK_FRACTIONS[params["trunk"]], params["shape"]
        )
        scaled = vertices * np.array([crown_r, crown_r * params["squash"], height])
        c, s_ = np.cos(params["spin"]), np.sin(params["spin"])
        turned = np.column_stack([
            scaled[:, 0] * c - scaled[:, 1] * s_,
            scaled[:, 0] * s_ + scaled[:, 1] * c,
            scaled[:, 2],
        ])
        turned += np.array([
            float(xy[index, 0]) - origin_x,
            float(xy[index, 1]) - origin_y,
            float(ground[index]) - z_offset,
        ])
        all_verts.append(turned)
        all_faces.append(faces + offset)
        all_uvs.append(uvs)
        offset += len(turned)
    if not all_verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 2))
    return np.vstack(all_verts), np.vstack(all_faces), np.vstack(all_uvs)


def build_trees(scene: dict, work_dir: Path, out_dir: Path):
    """Every tree its own object: an instance of one of a few shared shapes.

    Solid geometry rather than crossed billboards, so nothing depends on alpha
    settings surviving the FBX trip and being configured again in Unity.

    One object per tree is what makes a tree something you can select, move or
    delete in Blender, and its own GameObject in Unity. The shapes are shared
    meshes -- 32 of them -- so ten thousand trees cost ten thousand transforms,
    not ten thousand meshes: the FBX writes each shape once.

    Split into Trees_registered and Trees_detected. The BGT tree register is a
    municipal asset list rather than a survey of vegetation -- over a square
    kilometre of Utrecht centre it holds 1489 trees where the canopy model
    finds 8700 -- so most of what arrives was found rather than surveyed. The
    detector is good and not perfect, so the found ones stay their own group
    and a bad patch can be deleted together without touching a surveyed tree.
    """
    section = scene.get("trees", {})
    tree_file = section.get("file")
    if not tree_file or not (work_dir / tree_file).is_file():
        return []

    data = np.load(work_dir / tree_file)
    xy = data["xy"]
    if len(xy) == 0:
        return []

    ground = data["ground_z_nap"]
    heights = data["height_m"]
    crowns = data["crown_radius_m"]
    trunks = data["trunk_height_m"]
    detected = (
        data["detected"] if "detected" in data.files
        else np.zeros(len(xy), dtype=bool)
    )
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    materials = [table_material(name) for name in TREE_MATERIALS.values()]

    shapes: dict[tuple, object] = {}

    def shape_for(lobes: int, trunk: int, kind: int):
        key = (lobes, trunk, kind)
        if key not in shapes:
            vertices, faces, uvs, material = _unit_tree(lobes, TREE_TRUNK_FRACTIONS[trunk], kind)
            n_triangles = len(faces)
            holder = build_mesh_object(
                f"TreeShape_{lobes}{trunk}{kind}",
                vertices,
                faces.reshape(-1),
                np.arange(0, n_triangles * 3, 3),
                np.full(n_triangles, 3),
                uvs,
                material,
                materials,
                shade_smooth=False,
            )
            # Only the mesh is wanted; the object that came with it goes.
            mesh = holder.data
            bpy.data.objects.remove(holder)
            shapes[key] = mesh
        return shapes[key]

    objects = []
    for label, prefix, members in (
        ("Trees_registered", "Tree_", ~detected),
        ("Trees_detected", "Tree_d", detected),
    ):
        if not members.any():
            continue
        group = bpy.data.objects.new(label, None)
        bpy.context.scene.collection.objects.link(group)
        objects.append(group)
        for count, index in enumerate(np.flatnonzero(members), start=1):
            height = float(heights[index])
            crown_r = float(crowns[index])
            params = _tree_instance(xy[index, 0], xy[index, 1], height, float(trunks[index]))
            mesh = shape_for(params["lobes"], params["trunk"], params["shape"])
            tree = bpy.data.objects.new(f"{prefix}{count:05d}", mesh)
            tree.location = (
                float(xy[index, 0]) - origin_x,
                float(xy[index, 1]) - origin_y,
                float(ground[index]) - z_offset,
            )
            tree.rotation_euler[2] = params["spin"]
            tree.scale = (crown_r, crown_r * params["squash"], height)
            tree.parent = group
            tree["height_m"] = round(height, 2)
            tree["detected"] = bool(detected[index])
            bpy.context.scene.collection.objects.link(tree)
            objects.append(tree)
        log(f"{label}: {int(members.sum())} trees as instances of {len(shapes)} shapes")
    return objects


# ---------------------------------------------------------------------------
# Street furniture
# ---------------------------------------------------------------------------


def _box(cx, cy, cz, sx, sy, sz, spin=0.0):
    """Axis-aligned box, optionally spun about Z, as (verts, faces)."""
    corners = np.array(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float64,
    ) * np.array([sx, sy, sz]) * 0.5

    if spin:
        cos_a, sin_a = np.cos(spin), np.sin(spin)
        rotated = corners.copy()
        rotated[:, 0] = corners[:, 0] * cos_a - corners[:, 1] * sin_a
        rotated[:, 1] = corners[:, 0] * sin_a + corners[:, 1] * cos_a
        corners = rotated

    corners += np.array([cx, cy, cz])
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return corners, faces



# What the furniture stand-ins are made of: a part to its table material.
FURNITURE_MATERIALS = {
    "metal": "Staal", "wood": "Hout", "stone": "Hardsteen", "glass": "Glas",
    "concrete": "Beton",
}

# Each kind's stand-in as boxes (centre x, y, z, size x, y, z, part), in
# metres, standing on z = 0 with its front to +Y, which is turned to face the
# road. The first box is centred on the spot, and the top is the kind's
# height in `src/furniture.py`. A proxy, not a model: what matters is the
# silhouette -- a lamppost reaches over the road, a flagpole is tall and thin
# with something at the top, a bus shelter is a roof on a glass back wall --
# because that is all the eye gets at street scale.
FURNITURE_STANDINS = {
    "lamppost": ((0, 0, 2.5, 0.14, 0.14, 5.0, "metal"),
                 (0, 0.45, 4.92, 0.16, 0.9, 0.16, "metal")),
    "bollard": ((0, 0, 0.45, 0.16, 0.16, 0.9, "metal"),),
    "bench": ((0, 0, 0.45, 1.8, 0.5, 0.08, "wood"),
              (0, -0.22, 0.67, 1.8, 0.06, 0.36, "wood"),
              (0, 0, 0.21, 1.44, 0.1, 0.42, "metal")),
    "waste_point": ((0, 0, 0.05, 1.5, 1.5, 0.1, "concrete"),
                    (0, 0, 0.6, 0.8, 0.8, 1.0, "metal")),
    "cabinet": ((0, 0, 0.6, 0.9, 0.45, 1.2, "metal"),
                (0, 0, 1.23, 0.96, 0.5, 0.06, "metal")),
    "playground": ((0, 0, 2.2, 3.0, 0.14, 0.14, "wood"),
                   (-1.4, 0, 1.1, 0.12, 0.12, 2.2, "wood"),
                   (1.4, 0, 1.1, 0.12, 0.12, 2.2, "wood"),
                   (0, -1.0, 0.3, 1.2, 0.7, 0.6, "metal")),
    "catenary_mast": ((0, 0, 3.75, 0.24, 0.24, 7.5, "metal"),
                      (0, 0.8, 7.1, 0.1, 1.6, 0.1, "metal")),
    "pylon": ((0, 0, 20.0, 1.2, 1.2, 40.0, "metal"),
              (0, 0, 30.0, 14.0, 0.8, 0.8, "metal"),
              (0, 0, 36.0, 10.0, 0.8, 0.8, "metal")),
    "bus_shelter": ((0, 0, 2.45, 3.6, 1.6, 0.12, "metal"),
                    (0, -0.75, 1.2, 3.4, 0.06, 2.4, "glass"),
                    (0, -0.5, 0.5, 2.4, 0.4, 0.08, "wood")),
    "ad_column": ((0, 0, 0.1, 1.3, 1.3, 0.2, "stone"),
                  (0, 0, 1.5, 1.2, 1.2, 2.6, "glass"),
                  (0, 0, 2.9, 1.34, 1.34, 0.16, "metal")),
    "art_object": ((0, 0, 0.2, 1.6, 1.6, 0.4, "stone"),
                   (0, 0, 1.5, 0.7, 0.7, 2.2, "stone")),
    "monument": ((0, 0, 0.15, 3.0, 2.2, 0.3, "stone"),
                 (0, 0, 0.5, 2.2, 1.4, 0.4, "stone"),
                 (0, 0, 1.7, 1.4, 0.5, 2.0, "stone")),
    "sign": ((0, 0, 1.1, 0.09, 0.09, 2.2, "metal"),),
    "flagpole": ((0, 0, 3.5, 0.12, 0.12, 7.0, "metal"),
                 (0, 0, 7.02, 0.2, 0.2, 0.16, "metal")),
    "picnic_table": ((0, 0, 0.74, 1.8, 0.8, 0.07, "wood"),
                     (0, 0.72, 0.45, 1.8, 0.3, 0.06, "wood"),
                     (0, -0.72, 0.45, 1.8, 0.3, 0.06, "wood"),
                     (0, 0, 0.35, 0.2, 0.7, 0.7, "metal")),
}

# The two axes each triangle of `_box` lies along, for UVs in metres.
_BOX_UV_AXES = np.array([[0, 1]] * 4 + [[0, 2]] * 2 + [[1, 2]] * 2 + [[0, 2]] * 2 + [[1, 2]] * 2)


def _furniture_standin(kind: str):
    """One kind's stand-in, as (vertices, faces, uvs, material per face,
    parts): UVs in metres along the faces, materials indexing `parts`."""
    parts: list[str] = []
    vertices, faces, uvs, material = [], [], [], []
    for *box, part in FURNITURE_STANDINS[kind]:
        corners, box_faces = _box(*box)
        if part not in parts:
            parts.append(part)
        faces.append(box_faces + 8 * len(vertices))
        vertices.append(corners)
        uvs.append(np.take_along_axis(
            corners[box_faces], np.repeat(_BOX_UV_AXES[:, None], 3, axis=1), axis=2
        ).reshape(-1, 2))
        material.append(np.full(len(box_faces), parts.index(part)))
    return np.vstack(vertices), np.vstack(faces), np.vstack(uvs), np.concatenate(material), parts


def build_furniture(scene: dict, work_dir: Path, out_dir: Path):
    """Street furniture: one mesh per kind, `Furniture_<kind>`, under a
    `Street furniture` parent (contract 4.4), built from the placement
    manifest beside the model.

    Each piece is its kind's stand-in, turned to its yaw and set down at its
    spot as the manifest has them, so the model holds exactly the pieces the
    manifest lists and Unity can hide a kind as a whole once it has a prefab
    for it.
    """
    manifest = scene.get("furniture", {}).get("placements")
    if not manifest or not (out_dir / manifest).is_file():
        return []
    by_kind: dict[str, list[dict]] = {}
    for entry in json.loads((out_dir / manifest).read_text(encoding="utf-8"))["items"]:
        family, _, kind = entry["key"].partition(".")
        if family == "furniture":
            by_kind.setdefault(kind, []).append(entry)
    if not by_kind:
        return []

    parent = bpy.data.objects.new("Street furniture", None)
    bpy.context.scene.collection.objects.link(parent)
    objects = [parent]
    for kind, entries in sorted(by_kind.items()):
        vertices, faces, uvs, material, parts = _furniture_standin(kind)
        count, triangles = len(entries), len(entries) * len(faces)
        yaw = np.radians([entry["yaw"] for entry in entries])[:, None]
        cos, sin = np.cos(yaw), np.sin(yaw)
        # Clockwise from north: local +X goes to (cos, -sin), +Y to (sin, cos).
        x, y, z = vertices.T
        placed = np.stack(
            [x * cos + y * sin, y * cos - x * sin, np.broadcast_to(z, (count, len(z)))], axis=-1
        ) + np.array([[[entry["x"], entry["z"], entry["y"]]] for entry in entries])
        obj = build_mesh_object(
            f"Furniture_{kind}",
            placed.reshape(-1, 3),
            (faces[None] + len(vertices) * np.arange(count)[:, None, None]).reshape(-1),
            np.arange(0, triangles * 3, 3),
            np.full(triangles, 3),
            np.tile(uvs, (count, 1)),
            np.tile(material, count),
            [table_material(FURNITURE_MATERIALS[part]) for part in parts],
            shade_smooth=False,
        )
        obj.parent = parent
        objects.append(obj)
    log("street furniture: " + ", ".join(f"{len(e)} {k}" for k, e in sorted(by_kind.items())))
    return objects
