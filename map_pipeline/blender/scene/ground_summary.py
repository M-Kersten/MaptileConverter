"""The ground's summaries: what was drawn, measured in Blender, for the
checks to read back (`blender_summary.json`)."""

from __future__ import annotations

import bpy
import numpy as np

from scene.structures import _guardrail_summary


# The whole ground, terrain and layers together, in
# scene coordinates: what `_layered_summary` measures each layer against now
# that no one object holds all of it.
_GROUND = {}  # type: dict


# How many of the lowest and the highest layer vertices the summary lists.
EXTREMES = 50


def _layered_summary(layered: dict) -> dict:
    """What the modifiers actually made of the layers, for the checks.

    Faces per walkway object once evaluated, so a check can tell kerbs from a
    flat outline; and how high every evaluated vertex of every layer stands
    above the ground, by role, so it can tell a road lying on the ground from
    one that floats or sinks, and a kerb at its height from a runaway one.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.geometry import barycentric_transform

    depsgraph = bpy.context.evaluated_depsgraph_get()
    tree = None
    grounds = []
    if _GROUND:
        # The whole ground as built, laid flat, so the nearest point of it is
        # the point straight below, edge of the area included; the height is
        # then read off the same triangle standing up. The layers are part of
        # it, so a road reads 0 above it and a kerb its own height. The
        # streets on the bridge decks lie over the sheet, so they are a
        # second ground of their own, and a road reads the nearer of the two.
        g_vertices, g_starts, g_sizes = _GROUND["vertices"], _GROUND["starts"], _GROUND["sizes"]
        g_loops = _GROUND["loops"]
        on_deck = _GROUND.get("deck")
        on_deck = np.zeros(len(g_sizes), dtype=bool) if on_deck is None else on_deck
        standing = [Vector(p) for p in g_vertices.tolist()]
        flat = [Vector((p.x, p.y, 0.0)) for p in standing]
        for faces in (np.flatnonzero(~on_deck), np.flatnonzero(on_deck)):
            if not len(faces):
                continue
            fans = g_sizes[faces] - 2
            face = np.repeat(faces, fans)
            step = np.arange(int(fans.sum())) - np.repeat(np.cumsum(fans) - fans, fans) + 1
            first = g_starts[face]
            tris = [tuple(t) for t in np.column_stack(
                [g_loops[first], g_loops[first + step], g_loops[first + step + 1]]
            ).tolist()]
            grounds.append((BVHTree.FromPolygons(flat, tris), flat, standing, tris))
        tree, flat, standing, tris = grounds[0]

    def height_on(surface, x, y, reach=None):
        """The height of a (tree, flat, standing, triangles) surface straight
        below, or past its edge of its nearest point; with `reach`, None
        further than that past its edge."""
        on_tree, on_flat, on_standing, on_tris = surface
        point, _, index, distance = on_tree.find_nearest(Vector((x, y, 0.0)))
        if index is None or (reach is not None and distance > reach):
            return None
        a, b, c = on_tris[index]
        return barycentric_transform(
            point, on_flat[a], on_flat[b], on_flat[c],
            on_standing[a], on_standing[b], on_standing[c],
        ).z

    def own_surface(obj):
        """An object's own faces as built, laid flat, as `height_on` reads them.

        A kerb is put back at the height of the walkway straight below it,
        or of its nearest edge where it stands just past it -- on a quay, at
        the quay top, not the canal bed under it -- so that is what it is
        measured against.
        """
        mesh = obj.data
        mesh.calc_loop_triangles()
        matrix = obj.matrix_world
        up = [matrix @ v.co for v in mesh.vertices]
        down = [Vector((p.x, p.y, 0.0)) for p in up]
        faces = [tuple(t.vertices) for t in mesh.loop_triangles]
        return BVHTree.FromPolygons(down, faces), down, up, faces, BVHTree.FromPolygons(up, faces)

    def height_under(surface, x, y, z):
        """The height of an object's own face straight under (x, y, z), or,
        past its edge, of the nearest one laid flat. Two walkways stack
        where a path runs under a deck that carries one (the cycle path
        through the Van Sijpesteijntunnel): laid flat, either answers, and
        the path read 7 m under the deck's."""
        hit, *_ = surface[4].ray_cast(Vector((x, y, z + 0.05)), Vector((0.0, 0.0, -1.0)), 1.0)
        return hit.z if hit is not None else height_on(surface[:4], x, y)

    raw, evaluated = 0, 0
    heights: dict[str, list] = {}
    missed: dict[str, int] = {}
    beyond: dict[str, float] = {}
    for name in layered.get("objects", []):
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        role = str(obj.get("maptile_role", "ground"))
        holder = obj.evaluated_get(depsgraph)
        mesh = holder.to_mesh()
        try:
            if role == "walkway":
                raw += len(obj.data.polygons)
                evaluated += len(mesh.polygons)
            if tree is None:
                continue
            co = np.empty(len(mesh.vertices) * 3)
            mesh.vertices.foreach_get("co", co)
            matrix = np.asarray(obj.matrix_world)
            world = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
            # How far the modifiers carried anything past the object's own
            # outline: a runaway kerb mitre shows here and nowhere else.
            own = np.empty(len(obj.data.vertices) * 3)
            obj.data.vertices.foreach_get("co", own)
            own = own.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
            if len(own) and len(world):
                past = max(
                    float((own[:, :2].min(axis=0) - world[:, :2].min(axis=0)).max()),
                    float((world[:, :2].max(axis=0) - own[:, :2].max(axis=0)).max()),
                    0.0,
                )
                beyond[role] = max(beyond.get(role, 0.0), past)
            # Straight up from the ground the layer is part of: a road or a
            # lawn reads 0, a walkway its kerb.
            mine = own_surface(obj) if role == "walkway" else None
            for x, y, z in world:
                below = [height_under(mine, x, y, z)] if mine else [height_on(s, x, y) for s in grounds]
                gaps = [z - g for g in below if g is not None]
                gaps = [g for g in gaps if np.isfinite(g)]
                if not gaps:
                    missed[role] = missed.get(role, 0) + 1
                    continue
                heights.setdefault(role, []).append(min(gaps, key=abs))
        finally:
            holder.to_mesh_clear()
    guardrail = {}
    rail = bpy.data.objects.get(str(layered.get("guardrail_object") or ""))
    if rail is not None and tree is not None:
        guardrail = _guardrail_summary(rail, grounds, height_on)
    above = {
        role: {
            "min_m": round(float(np.min(values)), 4),
            "max_m": round(float(np.max(values)), 4),
            "vertices": len(values),
            # The extremes, so a check can count how many miss its band.
            "lowest_m": [round(float(v), 4) for v in np.sort(values)[:EXTREMES]],
            "highest_m": [round(float(v), 4) for v in np.sort(values)[::-1][:EXTREMES]],
            "missed": missed.get(role, 0),
            "beyond_outline_m": round(beyond.get(role, 0.0), 3),
        }
        for role, values in heights.items()
        if values
    }
    return {
        "walkway_faces": raw,
        "walkway_faces_evaluated": evaluated,
        "height_above_terrain": above,
        **({"guardrail": guardrail} if guardrail else {}),
    }


def _terrain_summary(names: list[str]) -> dict:
    """Vertex and face counts of the ground as built, for the checks to read.

    `names` is every object the ground is made of: their faces are added up
    and their vertices counted once per place on the map, to the millimetre.
    Two objects meeting along an edge each carry its vertices, and the top
    and the foot of a wall the ground drops at are one place; counted so, the
    number does not depend on how the ground is cut into objects
    (`src/checks/terrain.py` counts the plan the same way).
    """
    objects = [bpy.context.scene.objects.get(n) for n in names]
    objects = [o for o in objects if o is not None and o.type == "MESH"]
    if not objects:
        return {}
    faces = quads = 0
    places = []
    for obj in objects:
        mesh = obj.data
        totals = np.empty(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_total", totals)
        faces += len(totals)
        quads += int((totals == 4).sum())
        co = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        matrix = np.asarray(obj.matrix_world)
        places.append(co.reshape(-1, 3)[:, :2] @ matrix[:2, :2].T + matrix[:2, 3])
    places = np.concatenate(places)
    vertices = len(np.unique(np.rint(places * 1000.0).astype(np.int64), axis=0))
    return {
        "vertices": int(vertices),
        "faces": int(faces),
        "quads": int(quads),
        # A grid is quads, every adaptive mesh is triangles. One number tells
        # you which of the two the model actually contains.
        "triangles": int(faces - quads),
    }
