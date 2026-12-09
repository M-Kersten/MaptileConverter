"""The harbour, the railway track, the bridges and tunnels, and the walls,
fences and hedges."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scene.common import _weld_corners, build_mesh_object, log
from scene.materials import table_material


# The harbour's objects, by kind as harbour.npz numbers them: Dutch names as
# the modellers name theirs, and a material from the table each.
HARBOUR_WORDS = {
    "quay": "Kademuren", "jetty": "Steigers", "pontoon": "Pontons",
    "mooring_post": "Meerpalen", "catwalk": "Loopbruggen",
    "fender": "Remmingswerk", "railing": "Leuningen",
}
HARBOUR_MATERIALS = {
    "quay": "Beton", "jetty": "Hout", "pontoon": "Ponton", "mooring_post": "Meerpaal",
    "catwalk": "Beton", "fender": "Hout", "railing": "Staal",
}
# The bridges' and tunnels' parts, by kind as structures.npz names them.
STRUCTURE_MATERIALS = {
    "deck": "Beton", "pier": "Beton", "tunnel_road": "Asfalt", "tunnel_wall": "Beton",
    "railing": "Staal",
}
# The track: a ballast bed, and the rails on it.
RAIL_MATERIALS = {"ballast": "Grind", "rail": "Staal"}
# A face this close to level is mapped from above, x and y: under 8 degrees,
# less than 1 percent short of its true size.
LEVEL_NZ = 0.99


def metre_uv(tris):
    """UVs in metres for loose triangles, (T, 3, 3) to (T, 3, 2): each face
    in its own plane, u level and v up the slope, so a wall or a quay face
    is true size; a face lying (nearly) level from above, local x and y, so
    a deck's triangles tile as one."""
    tris = np.asarray(tris, dtype=np.float64)
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    level = np.hypot(normal[:, 0], normal[:, 1])
    along = np.column_stack([-normal[:, 1], normal[:, 0], np.zeros(len(tris))])
    along /= np.maximum(level, 1e-12)[:, None]
    up = np.cross(normal, along)
    up *= np.where(up[:, 2] < 0, -1.0, 1.0)[:, None]
    uv = np.stack([(tris * along[:, None]).sum(-1), (tris * up[:, None]).sum(-1)], axis=-1)
    flat = np.abs(normal[:, 2]) >= LEVEL_NZ
    uv[flat] = tris[flat][:, :, :2]
    return uv


def build_harbour(scene: dict, work_dir: Path, prefix: str) -> list:
    """Quay faces, jetties, pontoons and mooring posts: one object per kind."""
    import bmesh

    path = work_dir / str(scene["layered"]["harbour"])
    if not path.is_file():
        return []
    data = np.load(path)
    tris = data["tris"].astype(np.float64)
    kinds = data["tri_kind"].astype(np.int64)
    names = [str(n) for n in data["kind_names"]]
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    tris = tris - [origin_x, origin_y, z_offset]
    made = []
    for k, kind in enumerate(names):
        sel = tris[kinds == k]
        if not len(sel) or kind not in HARBOUR_WORDS:
            continue
        material = table_material(HARBOUR_MATERIALS[kind])
        corners = sel.reshape(-1, 3)
        n = len(sel)
        obj = build_mesh_object(
            f"{prefix}_{HARBOUR_WORDS[kind]}",
            corners,
            np.arange(n * 3),
            np.arange(0, n * 3, 3),
            np.full(n, 3),
            metre_uv(sel).reshape(-1, 2),
            np.zeros(n),
            [material],
            shade_smooth=False,
        )
        # One vertex per corner, and the faces turned outwards.
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
        obj["maptile_role"] = f"harbour_{kind}"
        made.append(obj.name)
        log(f"harbour: {obj.name}, {n} triangles")
    return made


def build_rails(scene: dict, work_dir: Path, out_dir: Path):
    """Track: a ballast bed with the two rails on it, one object per kind.

    Heavy rail, tram and metro become separate objects for the same reason the
    roads do — each is its own GameObject, so a tram route and a railway can be
    treated differently downstream without splitting anything by hand. The
    bed wears the ballast's material of the table, the rails steel, with the
    UVs in metres the rails stage built: across, and along the track.
    """
    section = scene.get("rails", {})
    rail_file = section.get("file")
    if not rail_file or not (work_dir / rail_file).is_file():
        return []
    data = np.load(work_dir / rail_file)
    origin = np.array([*scene["origin_rd"], float(scene["ground_z_offset_nap"])])
    names = section.get("kind_names", {})
    parts = [
        (part, data[f"{part}_tris"] - origin, data[f"{part}_kind"], data[f"{part}_uv"])
        for part in RAIL_MATERIALS if len(data[f"{part}_tris"])
    ]
    objects = []
    for code in sorted({int(k) for _, _, kinds, _ in parts for k in kinds}):
        triangles, uvs, slots, materials = [], [], [], []
        for part, tris, kinds, uv in parts:
            mask = kinds == code
            if mask.any():
                triangles.append(tris[mask])
                uvs.append(uv.reshape(-1, 3, 2)[mask])
                slots.append(np.full(int(mask.sum()), len(materials)))
                materials.append(table_material(RAIL_MATERIALS[part]))
        label = str(names.get(str(code), f"kind_{code}"))
        corners, corner_uv, sizes, face_slot = _rail_quads(
            np.concatenate(triangles), np.concatenate(uvs), np.concatenate(slots)
        )
        # One vertex per place, so a strip is one piece a person can select
        # with L, not a few thousand loose faces.
        keys = np.rint(corners * 1000.0).astype(np.int64)
        _, first, loops = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        objects.append(
            build_mesh_object(
                f"Rails_{label}",
                corners[first],
                loops.ravel(),
                np.concatenate([[0], np.cumsum(sizes)[:-1]]),
                sizes,
                corner_uv,
                face_slot,
                materials,
                shade_smooth=False,
            )
        )
        log(f"rails: {label}, {int((sizes == 4).sum())} quads, {int((sizes == 3).sum())} triangles")
    return objects


def _rail_quads(triangles, uv, slot):
    """The ribbon triangles of the rails stage paired back into quads.

    `rails._ribbon` writes each step along a strip as the two triangles
    (a, b, d) and (a, d, c) of the quad a, b, d, c; each such pair becomes
    that quad, and anything else stays a triangle. Returns the corners, their
    UVs, the face sizes and each face's material slot.
    """
    corners, corner_uv, sizes, slots = [], [], [], []
    i = 0
    n = len(triangles)
    while i < n:
        t = triangles[i]
        if i + 1 < n:
            u = triangles[i + 1]
            if np.allclose(t[0], u[0]) and np.allclose(t[2], u[1]):
                corners.extend([t[0], t[1], t[2], u[2]])
                corner_uv.extend([uv[i][0], uv[i][1], uv[i][2], uv[i + 1][2]])
                sizes.append(4)
                slots.append(slot[i])
                i += 2
                continue
        corners.extend(t)
        corner_uv.extend(uv[i])
        sizes.append(3)
        slots.append(slot[i])
        i += 1
    return (np.asarray(corners), np.asarray(corner_uv), np.asarray(sizes, dtype=np.int64),
            np.asarray(slots, dtype=np.int64))


def build_structures(scene: dict, work_dir: Path, out_dir: Path):
    """Bridge decks, the piers under them, and tunnels below the ground.

    One object per kind, so a deck can be given a drivable collider and a pier
    cannot, and so the tunnel is selectable on its own. Each kind wears its
    material of the table (`STRUCTURE_MATERIALS`), with UVs in metres.
    """
    section = scene.get("structures", {})
    structures_file = section.get("file")
    if not structures_file or not (work_dir / structures_file).is_file():
        return []
    data = np.load(work_dir / structures_file)
    origin = np.array([*scene["origin_rd"], float(scene["ground_z_offset_nap"])])
    names = section.get("kind_names", {})
    kinds = data["tri_kind"]
    objects = []
    for code in sorted({int(k) for k in kinds}):
        part = data["tris"][kinds == code] - origin
        # Welded, so a deck arrives indexed. Every triangle used to carry its
        # own three corners, which is three times the vertex buffer with no
        # reuse at all -- and no shared normals, so an engine cannot smooth the
        # surface even where it should be smooth. The UVs stay per loop, in
        # the order of the loops.
        corners, indices = _weld_corners(part.reshape(-1, 3))
        n_triangles = len(part)
        label = str(names.get(str(code), f"kind_{code}"))
        objects.append(
            build_mesh_object(
                f"Structures_{label}",
                corners,
                indices,
                np.arange(0, n_triangles * 3, 3),
                np.full(n_triangles, 3),
                metre_uv(part).reshape(-1, 2),
                np.zeros(n_triangles),
                [table_material(STRUCTURE_MATERIALS.get(label, "Beton"))],
                shade_smooth=False,
            )
        )
        log(f"structures: {label}, {n_triangles} triangles")
    return objects


def build_barriers(scene: dict, work_dir: Path, out_dir: Path):
    """Walls, fences and hedges, one object per BGT type.

    Split by type rather than delivered as one mesh, because that is the
    difference between "a wall" and "every wall": a designer can hide the
    fences to see the plots, swap the hedge material for a real one, or put
    the quay walls on their own collision layer without selecting anything by
    hand. Each type wears its material of the table, with the UVs in metres
    the barriers stage gave every corner.
    """
    barriers_file = scene.get("barriers", {}).get("file")
    if not barriers_file or not (work_dir / barriers_file).is_file():
        return []
    data = np.load(work_dir / barriers_file)
    if not len(data["triangles"]):
        return []
    origin_x, origin_y = scene["origin_rd"]
    local = data["vertices"] - np.array([origin_x, origin_y, float(scene["ground_z_offset_nap"])])
    material_names = [str(n) for n in data["material_names"]]
    objects = []
    for index, name in enumerate(str(n) for n in data["kind_names"]):
        mask = data["kind"] == index
        if not mask.any():
            continue
        part = data["triangles"][mask]
        # Only the vertices this type actually uses, renumbered, so each
        # object carries its own buffer rather than a slice of everyone's.
        used, renumbered = np.unique(part, return_inverse=True)
        loops, sizes, loop_uv = _barrier_faces(renumbered.reshape(-1, 3), data["uv"][mask])
        objects.append(build_mesh_object(
            f"Barriers_{name}",
            local[used],
            loops,
            np.concatenate([[0], np.cumsum(sizes)[:-1]]),
            sizes,
            loop_uv,
            np.zeros(len(sizes)),
            [table_material(material_names[int(data["material"][mask][0])])],
            shade_smooth=False,
        ))
    log(f"barriers: {len(objects)} kinds from {len(data['triangles'])} triangles")
    return objects


def _barrier_faces(triangles, uv):
    """Barrier triangles joined back into the quads they were cut from.

    The barriers stage writes every quad -- a wall's side, a rung across its
    top -- as the pair (a, b, c), (a, c, d), so a pair is found by its
    indices, not guessed from its shape; anything else stays a triangle.
    `uv` is each triangle's corners' UVs. Returns the face corners in order,
    the face sizes and a UV per corner.
    """
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 3, 2)
    if not len(t):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros((0, 2))
    pairs = np.zeros(len(t), dtype=bool)
    pairs[:-1] = (t[:-1, 0] == t[1:, 0]) & (t[:-1, 2] == t[1:, 1])
    loops, sizes, corner_uv = [], [], []
    i, n = 0, len(t)
    while i < n:
        if pairs[i]:
            loops.extend([t[i, 0], t[i, 1], t[i, 2], t[i + 1, 2]])
            corner_uv.extend([uv[i, 0], uv[i, 1], uv[i, 2], uv[i + 1, 2]])
            sizes.append(4)
            i += 2
        else:
            loops.extend(t[i].tolist())
            corner_uv.extend(uv[i])
            sizes.append(3)
            i += 1
    return (np.asarray(loops, dtype=np.int64), np.asarray(sizes, dtype=np.int64),
            np.asarray(corner_uv, dtype=np.float64))
