"""What stands on the ground: trees, street furniture, walls and fences."""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from scene.common import build_mesh_object, log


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
    """One tree at unit size, as (vertices, faces, uvs) with its foot at 0.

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
    vertices = [np.vstack([feet, mids, tops])]
    faces = []
    for side in range(trunk_sides):
        nxt = (side + 1) % trunk_sides
        for lower_ring, upper_ring in ((0, 1), (1, 2)):
            a = lower_ring * trunk_sides
            b = upper_ring * trunk_sides
            faces.append([a + side, a + nxt, b + nxt])
            faces.append([a + side, b + nxt, b + side])
    uvs = [np.tile([0.25, 0.5], (len(faces) * 3, 1))]
    shape_verts, shape_faces = _octahedron_canopy(1)
    crown, crown_faces = _lobed_crown(shape_verts, shape_faces, lobes, 1.0, crown_h, 1.0, spin)
    crown = crown + np.array([lean, 0.0, trunk_h + crown_h * 0.5])
    offset = trunk_sides * 3
    vertices.append(crown)
    faces = np.vstack([np.asarray(faces), crown_faces + offset])
    uvs.append(np.tile([0.75, 0.5], (len(crown_faces) * 3, 1)))
    return np.vstack(vertices), faces, np.vstack(uvs)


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
        vertices, faces, uvs = _unit_tree(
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


def build_trees(scene: dict, work_dir: Path, tree_material):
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
    tree_file = scene.get("trees", {}).get("file")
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

    shapes: dict[tuple, object] = {}

    def shape_for(lobes: int, trunk: int, kind: int):
        key = (lobes, trunk, kind)
        if key not in shapes:
            vertices, faces, uvs = _unit_tree(lobes, TREE_TRUNK_FRACTIONS[trunk], kind)
            n_triangles = len(faces)
            holder = build_mesh_object(
                f"TreeShape_{lobes}{trunk}{kind}",
                vertices,
                faces.reshape(-1),
                np.arange(0, n_triangles * 3, 3),
                np.full(n_triangles, 3),
                uvs,
                np.zeros(n_triangles),
                [tree_material],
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


def _furniture_pieces(kind, x, y, base, spin, uv, cfg):
    """The boxes one piece of street furniture is made of.

    A proxy, not a model: three or four boxes that read correctly at the
    distance anyone will see them from. What matters is the silhouette -- a
    flagpole is tall and thin with something at the top, a bus shelter is a
    roof on posts -- because that is all the eye gets at street scale, and
    anything more would be a thousand objects nobody asked to be detailed.
    """
    metal, wood = uv["metal"], uv["wood"]
    stone, glass, paint = uv["stone"], uv["glass"], uv["paint"]
    lamp_h = float(cfg.get("lamp_height_m", 5.0))
    bollard_h = float(cfg.get("bollard_height_m", 0.9))
    bench_l = float(cfg.get("bench_length_m", 1.8))

    if kind == 0:  # lamppost: column plus a short arm
        return [
            (_box(x, y, base + lamp_h / 2, 0.14, 0.14, lamp_h, spin), metal),
            (_box(x, y, base + lamp_h + 0.08, 0.7, 0.24, 0.16, spin), metal),
        ]
    if kind == 1:  # bollard
        return [
            (_box(x, y, base + bollard_h / 2, 0.16, 0.16, bollard_h, spin), metal),
        ]
    if kind == 2:  # bench: seat on two legs
        return [
            (_box(x, y, base + 0.45, bench_l, 0.5, 0.08, spin), wood),
            (_box(x, y, base + 0.22, bench_l * 0.8, 0.1, 0.44, spin), metal),
        ]
    if kind == 3:  # sign post
        return [
            (_box(x, y, base + 1.1, 0.09, 0.09, 2.2, spin), metal),
            (_box(x, y, base + 2.1, 0.5, 0.05, 0.4, spin), metal),
        ]
    if kind == 4:  # flagpole: tall, thin, and a flag hanging off the top
        pole = float(cfg.get("flagpole_height_m", 7.0))
        return [
            (_box(x, y, base + pole / 2, 0.12, 0.12, pole, spin), metal),
            (_box(x, y, base + pole - 0.9, 0.06, 0.06, 0.3, spin), metal),
            # Hung against the pole rather than flying: a flag modelled flat
            # and horizontal reads as a mistake on a still day.
            (_box(x + 0.5 * np.cos(spin), y + 0.5 * np.sin(spin),
                  base + pole - 1.1, 1.0, 0.04, 0.7, spin), glass),
        ]
    if kind == 5:  # bus shelter: roof on four posts, one glazed side
        return [
            (_box(x, y, base + 2.45, 3.6, 1.6, 0.12, spin), metal),
            (_box(x, y, base + 1.2, 3.4, 0.06, 2.4, spin), glass),
            (_box(x, y, base + 0.5, 2.4, 0.4, 0.08, spin), wood),
        ]
    if kind == 6:  # advertising column: a drum on a plinth
        return [
            (_box(x, y, base + 0.1, 1.3, 1.3, 0.2, spin), stone),
            (_box(x, y, base + 1.5, 1.2, 1.2, 2.6, spin), glass),
            (_box(x, y, base + 2.9, 1.34, 1.34, 0.16, spin), metal),
        ]
    if kind == 7:  # art object: a plinth and something on it
        return [
            (_box(x, y, base + 0.2, 1.6, 1.6, 0.4, spin), stone),
            (_box(x, y, base + 1.5, 0.7, 0.7, 2.2, spin + 0.6), stone),
        ]
    if kind == 8:  # memorial: a wider plinth, a slab, and a step
        return [
            (_box(x, y, base + 0.15, 3.0, 2.2, 0.3, spin), stone),
            (_box(x, y, base + 0.5, 2.2, 1.4, 0.4, spin), stone),
            (_box(x, y, base + 1.7, 1.4, 0.5, 2.0, spin), stone),
        ]
    if kind == 9:  # playground: a frame with a crossbar and a slide
        return [
            (_box(x - 1.4 * np.cos(spin), y - 1.4 * np.sin(spin),
                  base + 1.1, 0.12, 0.12, 2.2, spin), paint),
            (_box(x + 1.4 * np.cos(spin), y + 1.4 * np.sin(spin),
                  base + 1.1, 0.12, 0.12, 2.2, spin), paint),
            (_box(x, y, base + 2.2, 3.0, 0.14, 0.14, spin), paint),
            (_box(x + 1.0 * np.sin(spin), y - 1.0 * np.cos(spin),
                  base + 0.6, 1.2, 0.7, 0.1, spin), paint),
        ]
    if kind == 10:  # picnic table: top and two benches
        return [
            (_box(x, y, base + 0.74, 1.8, 0.8, 0.07, spin), wood),
            (_box(x + 0.72 * np.sin(spin), y - 0.72 * np.cos(spin),
                  base + 0.45, 1.8, 0.3, 0.06, spin), wood),
            (_box(x - 0.72 * np.sin(spin), y + 0.72 * np.cos(spin),
                  base + 0.45, 1.8, 0.3, 0.06, spin), wood),
            (_box(x, y, base + 0.35, 0.2, 0.7, 0.7, spin), metal),
        ]
    if kind == 11:  # electrical cabinet: a box with a lid
        return [
            (_box(x, y, base + 0.6, 0.9, 0.45, 1.2, spin), paint),
            (_box(x, y, base + 1.23, 0.96, 0.5, 0.06, spin), metal),
        ]
    if kind == 12:  # waste collection point: a below-ground container's head
        return [
            (_box(x, y, base + 0.05, 1.5, 1.5, 0.1, spin), stone),
            (_box(x, y, base + 0.6, 0.8, 0.8, 1.0, spin), metal),
        ]
    if kind == 13:  # catenary mast: a tapered post with a bracket arm
        mast = float(cfg.get("catenary_height_m", 7.5))
        return [
            (_box(x, y, base + mast / 2, 0.24, 0.24, mast, spin), paint),
            (_box(x + 0.8 * np.cos(spin), y + 0.8 * np.sin(spin),
                  base + mast - 0.4, 1.6, 0.1, 0.1, spin), paint),
        ]
    # Anything unmapped would be a guess. Drawing nothing is the honest answer.
    return []


def build_barriers(scene: dict, work_dir: Path, material, fence_material=None):
    """Walls, fences and hedges, one object per BGT type.

    Split by type rather than delivered as one mesh, because that is the
    difference between "a wall" and "every wall": a designer can hide the
    fences to see the plots, swap the hedge material for a real one, or put
    the quay walls on their own collision layer without selecting anything by
    hand. Nearly all of them share one material, so the split costs nothing to
    draw; the see-through ones get a second, alpha-clipped one, because a fence
    is mostly holes and a solid slab reads as a hoarding.
    """
    barriers_file = scene.get("barriers", {}).get("file")
    if not barriers_file or not (work_dir / barriers_file).is_file():
        return []

    data = np.load(work_dir / barriers_file)
    vertices = data["vertices"]
    triangles = data["triangles"]
    if len(triangles) == 0:
        return []

    kind = data["kind"]
    kind_names = [str(n) for n in data["kind_names"]]
    material_of = data["material"]
    material_names = [str(n) for n in data["material_names"]]

    uv = data["uv"] if "uv" in data.files else None
    cutout = (
        {str(n) for n in data["see_through"]} if "see_through" in data.files else set()
    )
    tile_m = float(scene.get("barriers", {}).get("fence_tile_m", 2.5))
    table = scene.get("furniture", {}).get("atlas_uv") or {}
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    local = vertices - np.array([origin_x, origin_y, z_offset])

    objects = []
    total = 0
    for index, name in enumerate(kind_names):
        mask = kind == index
        if not mask.any():
            continue
        part = triangles[mask]
        # Only the vertices this type actually uses, renumbered, so each
        # object carries its own buffer rather than a slice of everyone's.
        used = np.unique(part)
        renumber = np.zeros(len(local), dtype=np.int64)
        renumber[used] = np.arange(len(used))
        corners = local[used]
        loops, sizes = _barrier_faces(renumber[part])
        n_faces = len(sizes)

        see_through = name in cutout and fence_material is not None and uv is not None
        if see_through:
            # Metres in the file, tiles here: a fence four hundred metres long
            # gets four hundred metres of uprights rather than eight stretched
            # across the whole run.
            loop_uv = uv[used][loops].copy()
            loop_uv[:, 0] /= tile_m      # U tiles along the run; V does not
        else:
            patch = np.asarray(
                table.get(material_names[int(material_of[mask][0])], (0.125, 0.75)),
                dtype=np.float64,
            )
            loop_uv = np.tile(patch, (len(loops), 1))

        objects.append(
            build_mesh_object(
                f"Barriers_{name}",
                corners,
                loops,
                np.concatenate([[0], np.cumsum(sizes)[:-1]]),
                sizes,
                loop_uv,
                np.zeros(n_faces),
                [fence_material if see_through else material],
                shade_smooth=False,
            )
        )
        total += n_faces

    log(
        f"barriers: {len(objects)} kinds, {total} faces from {len(triangles)} triangles "
        f"({', '.join(kind_names)})"
    )
    return objects


def _barrier_faces(triangles):
    """Barrier triangles joined back into the quads they were cut from.

    The barriers stage writes every quad -- a wall's side, a rung across its
    top -- as the pair (a, b, c), (a, c, d), so a pair is found by its
    indices, not guessed from its shape; anything else stays a triangle.
    Returns the face corners in order and the face sizes.
    """
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if not len(t):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    pairs = np.zeros(len(t), dtype=bool)
    pairs[:-1] = (t[:-1, 0] == t[1:, 0]) & (t[:-1, 2] == t[1:, 1])
    loops, sizes = [], []
    i, n = 0, len(t)
    while i < n:
        if pairs[i]:
            loops.extend([t[i, 0], t[i, 1], t[i, 2], t[i + 1, 2]])
            sizes.append(4)
            i += 2
        else:
            loops.extend(t[i].tolist())
            sizes.append(3)
            i += 1
    return np.asarray(loops, dtype=np.int64), np.asarray(sizes, dtype=np.int64)


def build_furniture(scene: dict, work_dir: Path, material):
    """Street furniture as small groups of boxes, one shape per BGT type.

    Every piece shares one material and one atlas, so a couple of thousand
    objects cost one draw call rather than a couple of thousand.
    """
    furniture_file = scene.get("furniture", {}).get("file")
    if not furniture_file or not (work_dir / furniture_file).is_file():
        return None

    data = np.load(work_dir / furniture_file)
    xy = data["xy"]
    if len(xy) == 0:
        return None

    ground = data["ground_z_nap"]
    kinds = data["kind"]
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    cfg = scene.get("furniture", {})

    # Where each material sits in the atlas, from the scene file rather than
    # duplicated here. Falls back to the old two-patch split so an older
    # scene.json still renders.
    table = cfg.get("atlas_uv") or {}
    uv = {
        name: np.asarray(table.get(name, default), dtype=np.float64)
        for name, default in (
            # V from the bottom of the image: the first row is written at
            # the top. See `furniture_uv`.
            ("metal", (0.125, 0.75)), ("wood", (0.375, 0.75)),
            ("brick", (0.625, 0.75)), ("concrete", (0.875, 0.75)),
            ("hedge", (0.125, 0.25)), ("paint", (0.375, 0.25)),
            ("stone", (0.625, 0.25)), ("glass", (0.875, 0.25)),
        )
    }

    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    uvs: list[np.ndarray] = []
    offset = 0
    rng = np.random.default_rng(808)
    drawn = 0

    for index in range(len(xy)):
        x = float(xy[index, 0]) - origin_x
        y = float(xy[index, 1]) - origin_y
        base = float(ground[index]) - z_offset
        kind = int(kinds[index])
        spin = float(rng.random()) * np.pi

        pieces = _furniture_pieces(kind, x, y, base, spin, uv, cfg)
        if pieces:
            drawn += 1

        for (piece_verts, piece_faces), uv_patch in pieces:
            vertices.append(piece_verts)
            faces.append(piece_faces + offset)
            uvs.append(np.tile(uv_patch, (len(piece_faces) * 3, 1)))
            offset += len(piece_verts)

    if not vertices:
        log("street furniture: nothing of a drawable type")
        return None

    all_vertices = np.vstack(vertices)
    all_faces = np.vstack(faces)
    all_uvs = np.vstack(uvs)
    n_triangles = len(all_faces)

    obj = build_mesh_object(
        "StreetFurniture",
        all_vertices,
        all_faces.reshape(-1),
        np.arange(0, n_triangles * 3, 3),
        np.full(n_triangles, 3),
        all_uvs,
        np.zeros(n_triangles),
        [material],
        shade_smooth=False,
    )
    log(
        f"street furniture: {drawn} of {len(xy)} objects drawn, "
        f"{n_triangles} triangles"
    )
    return obj
