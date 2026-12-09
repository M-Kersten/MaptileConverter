"""The harbour, the railway track, and the bridges and tunnels."""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from scene.common import _weld_corners, build_mesh_object, log
from scene.materials import make_plain_material


# The harbour's objects, by kind as harbour.npz numbers them: Dutch names as
# the modellers name theirs, and a plain material each.
HARBOUR_OBJECTS = {
    "quay": ("Kademuren", "Beton", (0.8, 0.8, 0.8), 0.6),
    "jetty": ("Steigers", "Hout", (0.16, 0.1, 0.055), 0.8),
    "pontoon": ("Pontons", "Ponton", (0.12, 0.12, 0.13), 0.6),
    "mooring_post": ("Meerpalen", "Meerpaal", (0.06, 0.05, 0.04), 0.7),
    "catwalk": ("Loopbruggen", "Beton", (0.8, 0.8, 0.8), 0.6),
    "fender": ("Remmingswerk", "Hout", (0.16, 0.1, 0.055), 0.8),
    "railing": ("Leuningen", "Staal", (0.2, 0.22, 0.24), 0.4),
}
# Painted steel: the railings along bridges and catwalks.
RAILING_MATERIAL = ("Staal", (0.2, 0.22, 0.24), 0.4)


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
        if not len(sel) or kind not in HARBOUR_OBJECTS:
            continue
        word, material_name, rgb, rough = HARBOUR_OBJECTS[kind]
        material = bpy.data.materials.get(material_name) or make_plain_material(
            material_name, rgb, rough
        )
        corners = sel.reshape(-1, 3)
        n = len(sel)
        obj = build_mesh_object(
            f"{prefix}_{word}",
            corners,
            np.arange(n * 3),
            np.arange(0, n * 3, 3),
            np.full(n, 3),
            np.column_stack([corners[:, 0] / 2.0, corners[:, 1] / 2.0]),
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


def build_rails(scene: dict, work_dir: Path, material):
    """Track: a ballast bed with the two rails on it, one object per kind.

    Heavy rail, tram and metro become separate objects for the same reason the
    roads do — each is its own GameObject, so a tram route and a railway can be
    treated differently downstream without splitting anything by hand.

    The UVs were built upstream, running in metres along the track, so the
    sleepers in the ballast texture stay evenly spaced through curves.
    """
    rail_file = scene.get("rails", {}).get("file")
    if not rail_file or not (work_dir / rail_file).is_file():
        return []

    data = np.load(work_dir / rail_file)
    if not len(data["ballast_tris"]) and not len(data["rail_tris"]):
        return []

    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    names = scene.get("rails", {}).get("kind_names", {})
    # Metres of track one tile of the atlas covers.
    tile_m = float(scene.get("rails", {}).get("tile_length_m", 2.0))

    def to_local(tris):
        if not len(tris):
            return tris
        out = tris.copy()
        out[:, :, 0] -= origin_x
        out[:, :, 1] -= origin_y
        out[:, :, 2] -= z_offset
        return out

    ballast = to_local(data["ballast_tris"])
    rails = to_local(data["rail_tris"])
    ballast_kind = data["ballast_kind"]
    rail_kind = data["rail_kind"]

    # The atlas is ballast on the left half, rail steel on the right, so U is
    # squeezed into one half or the other rather than spanning the image.
    def atlas_uv(uv, left: bool):
        out = uv.copy()
        out[:, 0] = out[:, 0] * 0.46 + (0.02 if left else 0.52)
        out[:, 1] = out[:, 1] / tile_m
        return out

    objects = []
    for code in sorted(set(int(k) for k in np.concatenate([ballast_kind, rail_kind]))):
        parts, uvs = [], []
        for tris, kinds, uv, left in (
            (ballast, ballast_kind, data["ballast_uv"], True),
            (rails, rail_kind, data["rail_uv"], False),
        ):
            if not len(tris):
                continue
            mask = kinds == code
            if not mask.any():
                continue
            parts.append(tris[mask])
            uvs.append(atlas_uv(uv.reshape(-1, 3, 2)[mask].reshape(-1, 2), left))
        if not parts:
            continue

        triangles = np.concatenate(parts)
        uv = np.concatenate(uvs).reshape(-1, 3, 2)
        label = str(names.get(str(code), f"kind_{code}"))
        corners, corner_uv, sizes = _rail_quads(triangles, uv)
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
                np.zeros(len(sizes)),
                [material],
                shade_smooth=False,
            )
        )
        log(f"rails: {label}, {int((sizes == 4).sum())} quads, {int((sizes == 3).sum())} triangles")

    return objects


def _rail_quads(triangles, uv):
    """The ribbon triangles of the rails stage paired back into quads.

    `rails._ribbon` writes each step along a strip as the two triangles
    (a, b, d) and (a, d, c) of the quad a, b, d, c; each such pair becomes
    that quad, and anything else stays a triangle. Returns the corners, their
    UVs and the face sizes.
    """
    corners, corner_uv, sizes = [], [], []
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
                i += 2
                continue
        corners.extend(t)
        corner_uv.extend(uv[i])
        sizes.append(3)
        i += 1
    return np.asarray(corners), np.asarray(corner_uv), np.asarray(sizes, dtype=np.int64)


def build_structures(scene: dict, work_dir: Path, material):
    """Bridge decks, the piers under them, and tunnels below the ground.

    One object per kind, so a deck can be given a drivable collider and a pier
    cannot, and so the tunnel is selectable on its own.
    """
    structures_file = scene.get("structures", {}).get("file")
    if not structures_file or not (work_dir / structures_file).is_file():
        return []

    data = np.load(work_dir / structures_file)
    triangles = data["tris"]
    if len(triangles) == 0:
        return []

    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    names = scene.get("structures", {}).get("kind_names", {})

    local = triangles.copy()
    local[:, :, 0] -= origin_x
    local[:, :, 1] -= origin_y
    local[:, :, 2] -= z_offset
    kinds = data["tri_kind"]

    objects = []
    for code in sorted(set(int(k) for k in kinds)):
        part = local[kinds == code]
        if not len(part):
            continue
        # Welded, so a deck arrives indexed. Every triangle used to carry its
        # own three corners, which is three times the vertex buffer with no
        # reuse at all -- and no shared normals, so an engine cannot smooth the
        # surface even where it should be smooth.
        corners, indices = _weld_corners(part.reshape(-1, 3))
        n_triangles = len(part)
        label = str(names.get(str(code), f"kind_{code}"))

        # Metre UVs: a deck and a tunnel wall both want a tiling concrete, not
        # a photo stretched over them.
        #
        # Per loop, not per vertex. Blender's uv layer holds one pair for every
        # corner of every face, so after a weld the UVs follow `indices` rather
        # than `corners` -- and the loop indices have to be `indices` too, or
        # they address a buffer that no longer exists at that length.
        loop_xy = corners[indices][:, :2]
        uvs = np.column_stack([loop_xy[:, 0] / 6.0, loop_xy[:, 1] / 6.0])
        # A railing is painted steel, not the concrete of the deck it is on.
        own = (
            bpy.data.materials.get(RAILING_MATERIAL[0])
            or make_plain_material(*RAILING_MATERIAL)
        ) if label == "railing" else material
        objects.append(
            build_mesh_object(
                f"Structures_{label}",
                corners,
                indices,
                np.arange(0, n_triangles * 3, 3),
                np.full(n_triangles, 3),
                uvs,
                np.zeros(n_triangles),
                [own],
                shade_smooth=False,
            )
        )
        log(f"structures: {label}, {n_triangles} triangles")

    return objects
