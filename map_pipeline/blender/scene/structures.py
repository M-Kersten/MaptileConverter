"""Structures: the guardrails, walls and fences, station platforms, rails,
and bridges and tunnels.

main.py calls `add_barriers`, `add_guardrails` and `add_railways_and_bridges`
(the ground's `add_waterside`, in `waterside.py`, builds the werven and the
harbour).
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from scene.common import _Layer, _weld_corners, build_mesh_object, log
from scene.export import place_texture
from scene.materials import make_cutout_material, make_pbr_material, make_textured_material, table_material
from src.materials import material as table_row, srgb8


RAILING_MATERIAL = "Staal"
# The road through a tunnel: the ground's own asphalt, by name, so the model
# has one asphalt rather than two.
TUNNEL_ROAD_MATERIAL = "Asfalt"


# Lock gates are tarred timber, their balance beams painted white, a weir is
# steel: no texture says any of that better than the colour does.
STRUCTURE_MATERIALS = {"lock_gate": "Sluisdeur", "lock_beam": "Balans", "weir": "Stuw"}


# The corners of every guardrail post's foot and the top of the rail at every
# post, local coordinates, for the summary to measure against the ground.
_GUARDRAIL_POINTS = {}  # type: dict


def build_guardrails(scene: dict, work_dir: Path, prefix: str):
    """The steel guardrails along the motorway: one object, `<prefix>_Geleiderail`.

    Rail and posts arrive as one welded triangle mesh from src/guardrails.py,
    every face already turned outwards, in the painted steel the railings
    wear. Returns the object, or None where there are none.
    """
    _GUARDRAIL_POINTS.clear()
    name = str(scene["layered"].get("guardrails") or "")
    path = work_dir / name
    if not name or not path.is_file():
        return None
    data = np.load(path)
    triangles = data["triangles"].astype(np.int64)
    if not len(triangles):
        return None
    origin = np.array([*scene["origin_rd"], float(scene["ground_z_offset_nap"])])
    vertices = data["vertices"].astype(np.float64) - origin
    material = table_material(RAILING_MATERIAL)
    n = len(triangles)
    obj = build_mesh_object(
        f"{prefix}_Geleiderail",
        vertices,
        triangles.reshape(-1),
        np.arange(0, n * 3, 3),
        np.full(n, 3),
        # Metres along the rail and up from the ground, per loop.
        data["uv"][triangles].reshape(-1, 2),
        np.zeros(n),
        [material],
        shade_smooth=False,
    )
    obj["maptile_role"] = "guardrail"
    if "post_corners" in data.files and "rail_top" in data.files:
        _GUARDRAIL_POINTS["corners"] = data["post_corners"] - origin
        _GUARDRAIL_POINTS["tops"] = data["rail_top"] - origin
    posts = len(_GUARDRAIL_POINTS.get("corners", ())) // 4
    log(f"guardrails: {obj.name}, {posts} posts, {n} triangles")
    return obj


# How near a vertex of the object has to be to a point src/guardrails.py
# placed to be that point: it is a vertex, moved only by float32.
GUARDRAIL_POINT_REACH_M = 0.002
# A point is over a bridge's street when it is this near it on the map, on it
# give or take float32; and a street more than `GUARDRAIL_OVERHEAD_M` over a
# point is a bridge overhead, not the ground the post stands on.
GUARDRAIL_ON_DECK_M = 0.002
GUARDRAIL_OVERHEAD_M = 1.0


def _guardrail_summary(obj, grounds, height_on) -> dict:
    """How the guardrails stand on the ground as built, for the checks.

    For every post src/guardrails.py placed, whether the object has its four
    foot corners, and how far into the ground each corner is; for every
    post, whether the object has the top of the rail's face there, and how
    high above the ground that is.

    `grounds` are the sheet and, over it, the streets on the bridge decks
    (`ground_summary._layered_summary`). A post stands on the higher of the
    two under it. Measured against the sheet alone, the posts at the ends of
    the viaduct at Hazeldonk (RD 109880, 389430), which stand on its street,
    read 0.19 m out of the ground.
    """
    from mathutils.kdtree import KDTree

    mesh = obj.data
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    matrix = np.asarray(obj.matrix_world)
    world = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    lookup = KDTree(len(world))
    for i, point in enumerate(world.tolist()):
        lookup.insert(point, i)
    lookup.balance()

    def ground_under(x, y, z):
        """The ground a point at (x, y, z) stands on: the highest that is not
        overhead, else the nearest."""
        below = [height_on(grounds[0], x, y)] if grounds else []
        below += [height_on(ground, x, y, GUARDRAIL_ON_DECK_M) for ground in grounds[1:]]
        below = [h for h in below if h is not None and np.isfinite(h)]
        under = [h for h in below if h <= z + GUARDRAIL_OVERHEAD_M]
        if under:
            return max(under)
        return min(below, key=lambda h: abs(z - h)) if below else None

    def measured(points, sign):
        """Which points the object has, and each one's height against the ground."""
        have, heights = [], []
        for x, y, z in np.asarray(points, dtype=np.float64).reshape(-1, 3).tolist():
            _, _, distance = lookup.find((x, y, z))
            have.append(distance is not None and distance <= GUARDRAIL_POINT_REACH_M)
            below = ground_under(x, y, z)
            if below is not None:
                heights.append(sign * (z - below))
        return np.array(have, dtype=bool), heights

    corners, depths = measured(_GUARDRAIL_POINTS.get("corners", ()), -1.0)
    tops, heights = measured(_GUARDRAIL_POINTS.get("tops", ()), 1.0)
    out = {
        "object": obj.name,
        "posts": int(len(corners) // 4),
        "posts_found": int(corners.reshape(-1, 4).all(axis=1).sum()) if len(corners) else 0,
        "rail_points": int(len(tops)),
        "rail_points_found": int(tops.sum()),
    }
    if depths:
        out.update(
            foot_depth_min_m=round(float(min(depths)), 4),
            foot_depth_max_m=round(float(max(depths)), 4),
        )
    if heights:
        out.update(
            rail_top_min_m=round(float(min(heights)), 4),
            rail_top_max_m=round(float(max(heights)), 4),
        )
    return out


def _face_uv(triangles: np.ndarray, tile: float) -> np.ndarray:
    """UVs per corner, projected along each triangle's own facing: from above
    for what faces up or down, from the side for a wall, in tiles of `tile`
    metres. A deck read from above was right; a bridge's side read from above
    was its texture stretched into lines."""
    tri = np.asarray(triangles, dtype=np.float64)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    flat = np.abs(normal[:, 2]) >= 0.7
    # Along the wall: the horizontal direction in its plane.
    along = np.column_stack([-normal[:, 1], normal[:, 0]])
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-12)
    u_wall = (tri[:, :, 0] * along[:, None, 0] + tri[:, :, 1] * along[:, None, 1])
    uv = np.where(
        flat[:, None, None],
        tri[:, :, :2],
        np.dstack([u_wall, tri[:, :, 2]]),
    )
    return (uv / float(tile)).reshape(-1, 2)


def build_barriers(scene: dict, work_dir: Path, material, fence_material=None):
    """Walls, fences and hedges, one object per BGT type.

    Split by type rather than delivered as one mesh, because that is the
    difference between "a wall" and "every wall": a designer can hide the
    fences to see the plots, swap the hedge material for a real one, or put
    the quay walls on their own collision layer without selecting anything by
    hand. Nearly all of them share one material, so the split costs nothing to
    draw; the see-through ones get a second, alpha-clipped one, because a fence
    is mostly holes and a solid slab reads as a hoarding. A type need not be
    one colour: each face takes the atlas patch of its own triangles.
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
            # Each face in the patch of its own material: a wall under a
            # metre is stone and one over it brick, and both are walls. A
            # quad is the pair of triangles it was cut into.
            patches = np.asarray(
                [table.get(m, (0.125, 0.75)) for m in material_names], dtype=np.float64
            ).reshape(-1, 2)
            first = np.concatenate([[0], np.cumsum(np.where(sizes == 4, 2, 1))[:-1]])
            loop_uv = patches[np.repeat(material_of[mask][first], sizes)]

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


# The parts of a station platform, by kind as platforms.npz numbers them: the
# material each is drawn in. Tegels is the layered ground's own, by name, so a
# photographed paving of that name is the platform's too.
PLATFORM_MATERIALS = {
    "paving": "Tegels", "edge_stones": "Perronrand", "tactile_strip": "Geleidelijn",
    "sides": "Perronrand",
}


def build_platforms(scene: dict, work_dir: Path) -> list:
    """Station platforms: one object each, `Perron_01` west to east.

    The bodies arrive closed and turned outwards from src/platforms.py; here
    the corners they share are welded, so a platform is one piece a person
    can select with L, and each part gets its material.
    """
    import bmesh

    entry = scene.get("platforms") or {}
    name = str(entry.get("file") or "")
    path = work_dir / name
    if not name or not path.is_file():
        return []
    with np.load(path) as data:
        tris = data["tris"].astype(np.float64)
        kinds = data["tri_kind"].astype(np.int64)
        owner = data["tri_platform"].astype(np.int64)
        names = [str(n) for n in data["platform_names"]]
        kind_names = [str(n) for n in data["kind_names"]]
        refs = (
            [str(r) for r in data["platform_refs"]] if "platform_refs" in data.files
            else [""] * len(names)
        )
    if not len(tris):
        return []
    origin = np.array([*scene["origin_rd"], float(scene["ground_z_offset_nap"])])
    tris = tris - origin

    # One slot per material, whichever kinds share it.
    slot_names: list = []
    slot_of_kind = np.zeros(len(kind_names), dtype=np.int64)
    materials = []
    for k, kind in enumerate(kind_names):
        material_name = PLATFORM_MATERIALS.get(kind, PLATFORM_MATERIALS["sides"])
        if material_name not in slot_names:
            slot_names.append(material_name)
            materials.append(table_material(material_name))
        slot_of_kind[k] = slot_names.index(material_name)
    # In the paving's own tiles where the ground has it photographed.
    paving = ((scene.get("layered") or {}).get("paving") or {}).get("Tegels") or {}
    tile = float(paving.get("tile_m") or 2.0)

    made = []
    for p, label in enumerate(names):
        sel = owner == p
        if not sel.any():
            continue
        part = tris[sel]
        n = len(part)
        obj = build_mesh_object(
            label,
            part.reshape(-1, 3),
            np.arange(n * 3),
            np.arange(0, n * 3, 3),
            np.full(n, 3),
            _face_uv(part, tile),
            slot_of_kind[kinds[sel]],
            materials,
            shade_smooth=False,
        )
        # Welded, not re-turned: the faces already look out of the body.
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)
        bm.to_mesh(obj.data)
        bm.free()
        obj["maptile_role"] = "platform"
        if p < len(refs) and refs[p]:
            # The tracks it serves, OpenStreetMap's numbers: "1a", "2;3".
            obj["platform_ref"] = refs[p]
        made.append(obj.name)
        log(f"platforms: {obj.name}, {n} triangles")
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


def build_structures(scene: dict, work_dir: Path, material, brick=None):
    """Bridge decks, the piers under them, tunnels below the ground, and the
    gates of locks and the crests of weirs.

    One object per kind, so a deck can be given a drivable collider and a pier
    cannot, and so the tunnel is selectable on its own. `material` is the cast
    concrete, `M_structure`; the sides and arch of a canal bridge are `brick`,
    `M_bridge_brick`, where it is given. UVs in metres over each material's
    size in the table.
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
    paving = data["tri_paving"].astype(np.int64) if "tri_paving" in data.files else None
    paving_names = [str(n) for n in data["paving_names"]] if "paving_names" in data.files else []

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
        own, tile = material, set_tile(scene, "M_structure")
        if label in ("bridge_side", "arch") and brick is not None:
            own, tile = brick, set_tile(scene, "M_bridge_brick")
        elif label == "railing":
            # A railing is painted steel, not the concrete of the deck it is on.
            own = table_material(RAILING_MATERIAL)
        elif label in STRUCTURE_MATERIALS:
            # Lock gates, their balance beams and weirs: a colour each.
            own = table_material(STRUCTURE_MATERIALS[label])
        elif label == "tunnel_road":
            # A tunnel's floor is the road through it, at the size its
            # photographed paving has on the street.
            own = table_material(TUNNEL_ROAD_MATERIAL)
            paving = (scene.get("_paving") or {}).get(TUNNEL_ROAD_MATERIAL) or {}
            tile = float(paving.get("tile_m", tile))
        slots, slot, tiles = [own], np.zeros(n_triangles, dtype=np.int64), np.full(n_triangles, tile)
        if label == "deck" and paving is not None:
            # Its top in the paving of the street it carries (`decks.deck_paving`),
            # at that paving's size on the street.
            slots, slot, tiles = _deck_slots(scene, paving[kinds == code], paving_names, own, tile)
        uvs = _face_uv(corners[indices].reshape(-1, 3, 3), 1.0) / np.repeat(tiles, 3)[:, None]
        objects.append(
            build_mesh_object(
                f"Structures_{label}",
                corners,
                indices,
                np.arange(0, n_triangles * 3, 3),
                np.full(n_triangles, 3),
                uvs,
                slot,
                slots,
                shade_smooth=False,
            )
        )
        log(f"structures: {label}, {n_triangles} triangles")

    return objects


def _deck_slots(scene: dict, paving: np.ndarray, names: list, concrete, tile: float):
    """The materials of a deck's triangles: the concrete first, then each
    paving its tops wear that the ground has made; per triangle its slot and
    its tile in metres."""
    slots, slot, tiles = [concrete], np.zeros(len(paving), dtype=np.int64), np.full(len(paving), tile)
    for code in sorted(set(int(c) for c in paving if c >= 0)):
        name = names[code] if code < len(names) else ""
        made = bpy.data.materials.get(name)
        if made is None:
            continue
        mine = paving == code
        slot[mine] = len(slots)
        tiles[mine] = float(((scene.get("_paving") or {}).get(name) or {}).get("tile_m", 2.0))
        slots.append(made)
    return slots, slot, tiles


def set_tile(scene: dict, name: str, default: float = 1.0) -> float:
    """Metres one repeat of a row's photographed set covers, as scene.json
    lists the set (`table_sets`); `default` without one."""
    entry = (scene.get("table_sets") or {}).get(name) or {}
    return float(entry.get("tile_m") or default)


def textured_row(scene: dict, name: str, work_dir: Path, out_dir: Path):
    """The material of row `name` of the material table, wearing its
    photographed set (`table_sets` in scene.json, written by the pipeline's
    `structures.table_set`): colour, normal and mask placed beside the FBX,
    described for Unity by `make_pbr_material`. Without the set, the row's
    flat look. Made once, by whichever builder needs it first."""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    entry = (scene.get("table_sets") or {}).get(name) or {}
    maps = {key: place_texture(work_dir, out_dir, entry.get(key)) for key in ("colour", "normal", "mask")}
    if not all(maps.values()):
        return table_material(name)
    row = table_row(name)
    # A photograph keeps its own colour unless it is a neutral grain.
    colour = srgb8(row.rgb) if row.neutral else (255, 255, 255)
    return make_pbr_material(name, colour, float(row.metallic), float(row.smoothness), maps)


def concrete_material(scene: dict, work_dir: Path, out_dir: Path):
    """`M_structure`, the cast concrete of the bridges and tunnels and of the
    lining of the passages cut under buildings: one material, made by
    whichever needs it first (`textured_row`)."""
    return textured_row(scene, "M_structure", work_dir, out_dir)


def add_barriers(scene: dict, work_dir: Path, out_dir: Path) -> dict:
    """The walls, fences and hedges, in their layer, on the street furniture's
    atlas, so only with it, and the see-through kinds on their own fence
    texture, alpha-clipped. Like each call main.py makes here, it places its
    textures beside the FBX, makes its own materials and returns what it adds
    to the ground's block of the summary."""
    fence = place_texture(work_dir, out_dir, scene.get("barriers", {}).get("texture"))
    atlas = place_texture(work_dir, out_dir, scene.get("furniture", {}).get("texture"))
    if atlas is None:
        return {}
    # The street furniture's own material, made by main.py before them.
    material = bpy.data.materials.get("M_furniture")
    if material is None:
        material = make_textured_material("M_furniture", atlas, roughness=0.55)
    with _Layer("Barriers", "Barriers"):
        build_barriers(
            scene, work_dir, material,
            make_cutout_material("M_fence", fence, roughness=0.6) if fence is not None else None,
        )
    return {}


def add_guardrails(scene: dict, work_dir: Path, out_dir: Path) -> dict:
    """The motorway's guardrails: a barrier like the walls and fences, so in
    their collection and under their parent. Their object's name goes into
    the summary, which measures it against the ground as built."""
    if not scene["layered"].get("guardrails"):
        return {}
    prefix = str(scene["layered"].get("prefix") or "Area")
    with _Layer("Barriers", "Barriers"):
        rail = build_guardrails(scene, work_dir, prefix)
    return {"guardrail_object": rail.name} if rail is not None else {}


def add_railways_and_bridges(scene: dict, work_dir: Path, out_dir: Path) -> dict:
    """The railway track, the station platforms, and the bridges, tunnels,
    locks and weirs, each in its layer."""
    rail = place_texture(work_dir, out_dir, scene.get("rails", {}).get("texture"))
    if rail is not None:
        with _Layer("Rail", "Rails"):
            build_rails(scene, work_dir, make_textured_material("M_rail", rail, roughness=0.7))

    if (scene.get("platforms") or {}).get("file"):
        with _Layer("Perrons", "Perrons"):
            build_platforms(scene, work_dir)

    if scene.get("structures", {}).get("file"):
        with _Layer("Structures", "Structures"):
            build_structures(
                scene, work_dir, concrete_material(scene, work_dir, out_dir),
                brick=textured_row(scene, "M_bridge_brick", work_dir, out_dir)
                if "M_bridge_brick" in (scene.get("table_sets") or {}) else None,
            )
    return {}
