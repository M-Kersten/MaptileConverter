"""The ground: the coarse terrain with the roads, walkways and grass on it,
the water over it, and what Blender made of them, for the checks.
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from scene.common import (
    _Layer,
    _triangulate_on_export,
    build_mesh_object,
    log,
    planar_uv,
)
from scene.materials import aerial_material, table_material
from scene.structures import build_harbour


# ---------------------------------------------------------------------------
# Water
# ---------------------------------------------------------------------------


def build_water(scene: dict, work_dir: Path, material, name: str, file: str,
                offset_m: float = 0.0):
    """Flat surfaces over the BGT water outlines, one level per body.

    The outlines were triangulated upstream, where the triangulation library
    lives. This script only gets what Blender itself bundles. `offset_m`
    raises or lowers every level: a tide.
    """
    data = np.load(work_dir / file) if (work_dir / file).is_file() else None
    if data is None or "water_tris" not in data.files:
        return None

    triangles = data["water_tris"]
    if len(triangles) == 0:
        return None

    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])

    local = triangles.copy()
    local[:, :, 0] -= origin_x
    local[:, :, 1] -= origin_y
    local[:, :, 2] -= z_offset - float(offset_m)

    corners = local.reshape(-1, 3)
    n_triangles = len(local)

    # UV in metres (contract 4.3), as the ground's.
    uvs = corners[:, :2]

    obj = build_mesh_object(
        name,
        corners,
        np.arange(n_triangles * 3),
        np.arange(0, n_triangles * 3, 3),
        np.full(n_triangles, 3),
        uvs,
        np.zeros(n_triangles),
        [material],
        shade_smooth=False,
    )
    bodies = len(data["water_levels"]) if "water_levels" in data.files else 0
    log(f"water: {bodies} bodies, {n_triangles} triangles")
    return obj


def build_waterside(scene: dict, work_dir: Path, layered: dict) -> None:
    """The water surface and the harbour, each in a layer of its own, after
    the buildings as they have always come in the file. What was made goes
    into `layered`, the ground's part of the summary."""
    cfg = scene["layered"]
    prefix = str(cfg.get("prefix") or "Area")
    if cfg.get("water_surface", True):
        # The modellers' ground in flat colours, its water too: one object,
        # at the levels read from the survey plus any tide set in the config.
        # Move it up or down in Blender for another tide. One object, so no
        # empty to group it under (it would share its name).
        with _Layer(f"{prefix}_Water"):
            water = build_water(
                scene,
                work_dir,
                table_material("Water"),
                name=f"{prefix}_Water",
                offset_m=float(cfg.get("water_level_offset_m", 0.0)),
                file=str(cfg.get("water_file") or "surfaces.npz"),
            )
            if water is not None:
                water["maptile_role"] = "water"
                layered["water_object"] = water.name
    if cfg.get("harbour"):
        with _Layer(f"{prefix}_Haven", f"{prefix}_Haven"):
            layered["harbour_objects"] = build_harbour(scene, work_dir, prefix)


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
    if _GROUND:
        # The whole ground as built, laid flat, so the nearest point of it is
        # the point straight below, edge of the area included; the height is
        # then read off the same triangle standing up. The layers are part of
        # it, so a road reads 0 above it and a kerb its own height.
        g_vertices, g_starts, g_sizes = _GROUND["vertices"], _GROUND["starts"], _GROUND["sizes"]
        g_loops = _GROUND["loops"]
        fans = g_sizes - 2
        face = np.repeat(np.arange(len(g_sizes)), fans)
        step = np.arange(int(fans.sum())) - np.repeat(np.cumsum(fans) - fans, fans) + 1
        first = g_starts[face]
        tris = [tuple(t) for t in np.column_stack(
            [g_loops[first], g_loops[first + step], g_loops[first + step + 1]]
        ).tolist()]
        standing = [Vector(p) for p in g_vertices.tolist()]
        flat = [Vector((p.x, p.y, 0.0)) for p in standing]
        tree = BVHTree.FromPolygons(flat, tris)

    def height_on(surface, x, y):
        """The height of a (tree, flat, standing, triangles) surface straight below."""
        on_tree, on_flat, on_standing, on_tris = surface
        point, _, index, _ = on_tree.find_nearest(Vector((x, y, 0.0)))
        if index is None:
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
        return BVHTree.FromPolygons(down, faces), down, up, faces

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
            surface = own_surface(obj) if role == "walkway" else (tree, flat, standing, tris)
            for x, y, z in world:
                ground = height_on(surface, x, y)
                if ground is None:
                    missed[role] = missed.get(role, 0) + 1
                    continue
                gap = z - ground
                if not np.isfinite(gap):
                    missed[role] = missed.get(role, 0) + 1
                    continue
                heights.setdefault(role, []).append(gap)
        finally:
            holder.to_mesh_clear()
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
    }


def _terrain_summary(names: list[str]) -> dict:
    """Vertex and face counts of the ground as built, for the checks to read.

    `names` is every object the ground is made of: their faces are added up
    and their vertices counted once per place, since two objects meeting
    along an edge each carry its vertices.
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
    vertices = (
        len(places) if len(objects) == 1
        else len(np.unique(np.rint(places * 1000.0).astype(np.int64), axis=0))
    )
    return {
        "vertices": int(vertices),
        "faces": int(faces),
        "quads": int(quads),
        # A grid is quads, every adaptive mesh is triangles. One number tells
        # you which of the two the model actually contains.
        "triangles": int(faces - quads),
    }


# ---------------------------------------------------------------------------
# The modellers' style: a coarse terrain with the ground layers on it
# ---------------------------------------------------------------------------

# Layer numbers as src/layered.py writes them; this script may not import it.
LAYER_ROAD, LAYER_MOTORWAY, LAYER_WALKWAY, LAYER_GRASS = 1, 4, 5, 6
LAYER_ROLES = {
    LAYER_ROAD: "road", LAYER_MOTORWAY: "road",
    LAYER_WALKWAY: "walkway", LAYER_GRASS: "grass",
}
CURB_ASSET = Path(__file__).resolve().parents[1] / "assets" / "curb_generator.blend"
CURB_GROUP = "CurbGenerator"


def set_modifier_input(modifier, name: str, value) -> bool:
    """Set a geometry-nodes modifier input by the name its interface shows.

    Blender 4 keeps the values as ID properties on the modifier; Blender 5
    under ``modifier.properties.inputs``, one struct per socket.
    """
    for item in modifier.node_group.interface.items_tree:
        if getattr(item, "item_type", "") != "SOCKET" or item.in_out != "INPUT":
            continue
        if item.name != name:
            continue
        holder = getattr(modifier, "properties", None)
        if holder is not None and hasattr(holder, "inputs"):
            getattr(holder.inputs, item.identifier).value = value
        else:
            modifier[item.identifier] = value
        return True
    return False


def load_curb_generator():
    """The modellers' curb generator, appended from the asset in the repo.

    It is built on the Bevel geometry node, which only Blender 5 has; with an
    older Blender the walkways are left flat and the run says so.
    """
    group = bpy.data.node_groups.get(CURB_GROUP)
    if group is not None:
        return group
    if bpy.app.version < (5, 0, 0):
        log(
            f"WARNING: the curb generator needs Blender 5; this is "
            f"{bpy.app.version_string}, so the walkways are left flat without kerbs"
        )
        return None
    if not CURB_ASSET.is_file():
        log(f"WARNING: {CURB_ASSET} is missing, so the walkways get no kerbs")
        return None
    with bpy.data.libraries.load(str(CURB_ASSET), link=False) as (source, target):
        target.node_groups = [n for n in source.node_groups if n == CURB_GROUP]
    return bpy.data.node_groups.get(CURB_GROUP)


KERB_GROUP = "TerreinLab_Kerbs"
# A face of a walkway this close to level is its top, mapped from above.
LEVEL_NZ = 0.9


def _kerb_group(curb):
    """Geometry nodes: the curb generator on a walkway laid flat, put back.

    The curb generator was made for the modellers' level outlines. On an
    outline that follows the survey it throws spikes: measured over
    Hazeldonk, 1.5% of kerb vertices stood up to 0.65 m off the ground,
    while the same outlines laid flat came out exact. So the walkway is laid
    flat, the curb generator run on it -- every one of its inputs passed
    through, so the modifier shows them as it would show the generator's own
    -- and each point of the result raised by the height of the walkway as
    it came in, straight below it: a kerb stays 15 cm over the ground on a
    slope. The height is read off the walkway itself, laid flat with its
    heights kept, so there is no terrain to read it from; the nearest point
    of it is the point straight below, edge of the area included.
    """
    name = f"{KERB_GROUP}_{curb.name}"
    group = bpy.data.node_groups.get(name)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(name, "GeometryNodeTree")
    face = group.interface
    nodes, links = group.nodes, group.links
    inner = nodes.new("GeometryNodeGroup")
    inner.node_tree = curb
    passed = []
    geometry_in = None
    for item in curb.interface.items_tree:
        if getattr(item, "item_type", "") != "SOCKET" or item.in_out != "INPUT":
            continue
        made = face.new_socket(item.name, in_out="INPUT", socket_type=item.socket_type)
        for attr in ("default_value", "min_value", "max_value", "subtype", "description"):
            if hasattr(item, attr) and hasattr(made, attr):
                try:
                    setattr(made, attr, getattr(item, attr))
                except (AttributeError, TypeError, ValueError):
                    pass
        if item.socket_type == "NodeSocketGeometry" and geometry_in is None:
            geometry_in = (made, item)
        else:
            passed.append((made, item))
    if geometry_in is None:
        made = face.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        geometry_in = (made, None)
        face.move(made, 0)
    face.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    source, sink = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")

    def level(field):
        """(x, y, 0) of a position field, and its z."""
        split = nodes.new("ShaderNodeSeparateXYZ")
        flat = nodes.new("ShaderNodeCombineXYZ")
        links.new(field, split.inputs[0])
        links.new(split.outputs["X"], flat.inputs["X"])
        links.new(split.outputs["Y"], flat.inputs["Y"])
        return flat.outputs[0], split.outputs["Z"]

    walkway = source.outputs[geometry_in[0].identifier]
    # The walkway laid flat, its heights kept: what each point is raised by.
    capture = nodes.new("GeometryNodeCaptureAttribute")
    capture.domain = "POINT"
    capture.capture_items.new("FLOAT", "Height")
    links.new(walkway, capture.inputs[0])
    flat_position, height = level(nodes.new("GeometryNodeInputPosition").outputs[0])
    links.new(height, capture.inputs["Height"])
    lay = nodes.new("GeometryNodeSetPosition")
    links.new(capture.outputs[0], lay.inputs["Geometry"])
    links.new(flat_position, lay.inputs["Position"])

    # The curb generator on it.
    inner_geometry = (
        inner.inputs[geometry_in[1].identifier] if geometry_in[1] is not None
        else next(s for s in inner.inputs if s.type == "GEOMETRY")
    )
    links.new(lay.outputs[0], inner_geometry)
    for made, item in passed:
        links.new(source.outputs[made.identifier], inner.inputs[item.identifier])
    built = next(s for s in inner.outputs if s.type == "GEOMETRY")

    # Each point of the result raised by the walkway's height straight below.
    sample = nodes.new("GeometryNodeSampleNearestSurface")
    sample.data_type = "FLOAT"
    links.new(lay.outputs[0], sample.inputs["Mesh"])
    links.new(capture.outputs["Height"], sample.inputs["Value"])
    flat_point, _ = level(nodes.new("GeometryNodeInputPosition").outputs[0])
    links.new(flat_point, sample.inputs["Sample Position"])
    up = nodes.new("ShaderNodeCombineXYZ")
    links.new(sample.outputs["Value"], up.inputs["Z"])
    move = nodes.new("GeometryNodeSetPosition")
    links.new(built, move.inputs["Geometry"])
    links.new(up.outputs[0], move.inputs["Offset"])

    # The walkway in metres again, x and y as the rest of the ground
    # (contract 4.3): the curb generator writes a thousandth of the position
    # there, which tiles nothing at its size. The kerb keeps the generator's
    # own UVs, in metres along it, except on a level face of it.
    on_face = nodes.new("GeometryNodeFieldOnDomain")
    on_face.domain, on_face.data_type = "FACE", "FLOAT_VECTOR"
    links.new(nodes.new("GeometryNodeInputNormal").outputs["Normal"], on_face.inputs[0])
    _, normal_z = level(on_face.outputs[0])
    is_level = nodes.new("ShaderNodeMath")
    is_level.operation = "GREATER_THAN"
    links.new(normal_z, is_level.inputs[0])
    is_level.inputs[1].default_value = LEVEL_NZ
    kerb = nodes.new("GeometryNodeMaterialSelection")
    curb_material = next((m for m, item in passed if item.name == "Curb Material"), None)
    if curb_material is not None:
        links.new(source.outputs[curb_material.identifier], kerb.inputs["Material"])
    walkway_or_level = nodes.new("FunctionNodeBooleanMath")
    walkway_or_level.operation = "IMPLY"  # a kerb face only where level
    links.new(kerb.outputs[0], walkway_or_level.inputs[0])
    links.new(is_level.outputs[0], walkway_or_level.inputs[1])
    store = nodes.new("GeometryNodeStoreNamedAttribute")
    store.data_type, store.domain = "FLOAT2", "CORNER"
    store.inputs["Name"].default_value = "UVMap"
    links.new(move.outputs[0], store.inputs["Geometry"])
    links.new(walkway_or_level.outputs[0], store.inputs["Selection"])
    links.new(level(nodes.new("GeometryNodeInputPosition").outputs[0])[0], store.inputs["Value"])
    links.new(store.outputs[0], sink.inputs[0])
    return group


def _weighted_normals(obj, keep_sharp: bool) -> None:
    modifier = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
    modifier.mode = "FACE_AREA"
    modifier.keep_sharp = keep_sharp


# The whole ground of the layered style, terrain and layers together, in
# scene coordinates: what `_layered_summary` measures each layer against now
# that no one object holds all of it.
_GROUND = {}  # type: dict


def _faces_subset(vertices, loops, starts, sizes, faces):
    """The given faces as a mesh of their own: points, loops, starts, sizes,
    and which of the original vertices each point is."""
    face_sizes = sizes[faces]
    if not len(faces):
        empty = np.zeros(0, dtype=np.int64)
        return np.zeros((0, 3)), empty, empty, empty, empty
    face_loops = np.concatenate([loops[starts[f]: starts[f] + sizes[f]] for f in faces])
    used, local = np.unique(face_loops, return_inverse=True)
    local_starts = np.concatenate([[0], np.cumsum(face_sizes)[:-1]]).astype(np.int64)
    return vertices[used].copy(), local.ravel(), local_starts, face_sizes, used


def build_layered(scene: dict, work_dir: Path, out_dir: Path) -> dict:
    """The ground as one sheet in pieces: the terrain, roads, walkways, grass.

    Every face of the ground is in exactly one object. The terrain object
    holds what no layer covers -- bare ground, the ground under buildings,
    the beds of the water -- and each road, walkway and grass object the
    faces under it, at the same heights, sharing the vertices along every
    edge where two meet. Nothing lies on anything: delete the terrain and
    only the bare ground goes. Walkways carry the curb generator, which
    raises them and builds the kerb. Returns counts for the summary.
    """
    cfg = scene["layered"]
    data = np.load(work_dir / cfg["file"])
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    vertices = data["vertices"].astype(np.float64) - [origin_x, origin_y, z_offset]
    sizes = data["face_sizes"].astype(np.int64)
    loops = data["face_loops"].astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    face_layer = data["face_layer"].astype(np.int64)
    face_material = data["face_material"].astype(np.int64)
    face_object = data["face_object"].astype(np.int64)
    names = [str(n) for n in data["object_names"]]
    layers = [int(v) for v in data["object_layer"]]
    lifts = [float(v) for v in data["object_lift"]]
    material_names = [str(n) for n in data["material_names"]]
    bbox_local = scene["aerial"]["bbox_local"]
    prefix = str(cfg.get("prefix") or "Area")
    _GROUND.clear()
    _GROUND.update(vertices=vertices, loops=loops, starts=starts, sizes=sizes)

    photo = aerial_material(scene, out_dir)

    # ---- the terrain: the ground no layer covers ---------------------------
    # Yards, gravel and sand in their own materials, the photo (slot 0)
    # where the BGT says nothing.
    bare = np.flatnonzero((face_object < 0) | (face_layer == 0))
    points, local, local_starts, local_sizes, used = _faces_subset(
        vertices, loops, starts, sizes, bare
    )
    slots, slot = _slots(face_material[bare])
    with _Layer(f"{prefix}_Terrain", f"{prefix}_Terrain"):
        terrain = build_mesh_object(
            str(data["terrain_name"]),
            points,
            local,
            local_starts,
            local_sizes,
            ground_uv(points, local, local_sizes, face_material[bare], bbox_local),
            slot + 1,
            [photo] + [table_material(material_names[m]) for m in slots],
            shade_smooth=True,
        )
        terrain["maptile_role"] = "terrain"
        terrain["maptile_ground"] = True
        mesh = terrain.data
        measured = mesh.attributes.new("measured_z", "FLOAT", "POINT")
        measured.data.foreach_set("value", points[:, 2].astype(np.float32))
        marked = _mark_layer_outlines(terrain, data, used)
        _weighted_normals(terrain, keep_sharp=False)
        _triangulate_on_export(terrain, quads="FIXED")

        curb_group = load_curb_generator() if cfg.get("kerbs", True) else None
        made = _layer_objects(
            scene, cfg, vertices, loops, starts, sizes, face_material, face_object,
            names, layers, lifts, material_names, curb_group,
            only=lambda layer: layer != LAYER_GRASS,
        )
    with _Layer("Terrain Cutout", "Terrain_Cutout"):
        made += _layer_objects(
            scene, cfg, vertices, loops, starts, sizes, face_material, face_object,
            names, layers, lifts, material_names, curb_group,
            only=lambda layer: layer == LAYER_GRASS,
        )
    kerbed = sum(1 for _, layer, kerbs in made if kerbs)
    log(
        f"layered ground: {len(sizes)} faces in all, {int((sizes == 4).sum())} quads; "
        f"terrain {len(points)} vertices, {len(local_sizes)} faces, {marked} outline "
        f"edges marked; {len(made)} layer objects, {kerbed} with the curb generator"
    )
    return {
        "terrain": terrain.name,
        "objects": [name for name, _, _ in made],
        "kerbed_objects": kerbed,
        "curb_generator": curb_group is not None,
    }


def split_pinches(points, loops, starts, sizes):
    """Each outline vertex where two outlines touch, made one per side.

    Where two footpaths meet at a single corner -- or one footpath meets
    itself -- four outline edges share a vertex. The curb generator follows
    an outline expecting two at every vertex; at four it pairs the wrong
    ones and its kerb flies off, 800 m sideways over Utrecht and a metre up
    elsewhere. Every fan of faces round such a vertex but the first gets its
    own copy of it, in the same place, so each outline is a simple loop.
    Returns the points and the loops.
    """
    loops = np.asarray(loops, dtype=np.int64).copy()
    starts = np.asarray(starts, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    following = np.arange(len(loops)) + 1
    following[starts + sizes - 1] = starts
    pairs = np.sort(np.column_stack([loops, loops[following]]), axis=1)
    _, inverse, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    outline = counts[inverse] == 1
    per_vertex = np.bincount(pairs[outline].ravel(), minlength=len(points))
    pinched = np.flatnonzero(per_vertex > 2)
    if not len(pinched):
        return points, loops
    extra = []
    for vertex in pinched.tolist():
        at = np.flatnonzero(loops == vertex)
        faces = face_of[at].tolist()
        parent = {f: f for f in faces}

        def root(f):
            while parent[f] != f:
                parent[f] = parent[parent[f]]
                f = parent[f]
            return f

        # Faces round the vertex are one fan where they share an inner edge
        # through it.
        by_edge: dict[int, list[int]] = {}
        for loop in np.flatnonzero((pairs == vertex).any(axis=1) & ~outline).tolist():
            by_edge.setdefault(int(inverse[loop]), []).append(int(face_of[loop]))
        for owners in by_edge.values():
            for other in owners[1:]:
                parent[root(other)] = root(owners[0])
        fans: dict[int, list[int]] = {}
        for loop, face in zip(at.tolist(), faces):
            fans.setdefault(root(face), []).append(loop)
        for members in list(fans.values())[1:]:
            loops[members] = len(points) + len(extra)
            extra.append(points[vertex])
    if extra:
        points = np.vstack([points, np.array(extra)])
    return points, loops


def _slots(face_material):
    """The table materials faces wear, sorted, and each face's slot among
    them; -1, the photo, for a face in none."""
    slots = sorted({int(m) for m in face_material if m >= 0})
    slot_of = np.full(max(slots, default=0) + 2, -1, dtype=np.int64)
    slot_of[slots] = np.arange(len(slots))
    return slots, slot_of[face_material]


def ground_uv(points, loops, sizes, face_material, bbox_local):
    """One UV per loop (contract 4.3): metres, local x and y, on a face in a
    table material; the photo's own on a face that wears it (material -1)."""
    corners = points[loops][:, :2]
    photo = np.repeat(np.asarray(face_material) < 0, sizes)[:, None]
    return np.where(photo, planar_uv(corners, bbox_local), corners)


def _layer_objects(
    scene, cfg, vertices, loops, starts, sizes, face_material, face_object,
    names, layers, lifts, material_names, curb_group, only,
) -> list:
    """One object per name: its faces of the ground, where they are."""
    made = []
    bbox_local = scene["aerial"]["bbox_local"]
    curb_settings = dict(cfg.get("curb") or {})
    curb_material = table_material(str(cfg.get("curb_material") or "Beton"))
    walkway_name = str(cfg.get("walkway_material") or "")
    walkway_material = table_material(walkway_name) if walkway_name else None
    for index, name in enumerate(names):
        layer = layers[index]
        if not name or not only(layer):
            continue
        faces = np.flatnonzero(face_object == index)
        if not len(faces):
            continue
        face_sizes = sizes[faces]
        face_loops = np.concatenate([loops[starts[f]: starts[f] + sizes[f]] for f in faces])
        used, local = np.unique(face_loops, return_inverse=True)
        local = local.ravel()
        points = vertices[used].copy()
        points[:, 2] += lifts[index]
        local_starts = np.concatenate([[0], np.cumsum(face_sizes)[:-1]]).astype(np.int64)
        if layer == LAYER_WALKWAY and curb_group is not None:
            points, local = split_pinches(points, local, local_starts, face_sizes)
        slots, slot = _slots(face_material[faces])
        obj = build_mesh_object(
            name,
            points,
            local,
            local_starts,
            face_sizes,
            ground_uv(points, local, face_sizes, face_material[faces], bbox_local),
            np.maximum(slot, 0),
            [table_material(material_names[m]) for m in slots] or [curb_material],
            shade_smooth=False,
        )
        obj["maptile_role"] = LAYER_ROLES.get(layer, "ground")
        obj["maptile_ground"] = True
        measured = obj.data.attributes.new("measured_z", "FLOAT", "POINT")
        measured.data.foreach_set(
            "value", (points[:, 2] - lifts[index]).astype(np.float32)
        )
        kerbs = layer == LAYER_WALKWAY and curb_group is not None
        if kerbs:
            # Flat in, kerbs on, back onto the ground: see _kerb_group.
            modifier = obj.modifiers.new("CurbGenerator", "NODES")
            modifier.node_group = _kerb_group(curb_group)
            for key, value in curb_settings.items():
                if not set_modifier_input(modifier, key, value):
                    log(f"WARNING: the curb generator has no input called {key!r}")
            set_modifier_input(modifier, "Curb Material", curb_material)
            if walkway_material is not None:
                set_modifier_input(modifier, "Walkway Material", walkway_material)
            _weighted_normals(obj, keep_sharp=True)
        # Cut as the terrain beside it is cut.
        _triangulate_on_export(obj, quads="FIXED")
        made.append((name, layer, kerbs))
    return made


def _mark_layer_outlines(obj, data, used=None) -> int:
    """Seams where the layer changes, and a vertex group per layer outline.

    `used` is which of the ground's vertices each of the object's is, for an
    object holding only some of the ground.
    """
    if "edges" not in data.files or not len(data["edges"]):
        return 0
    mesh = obj.data
    wanted = data["edges"].astype(np.int64)
    bits = data["edge_on"].astype(np.int64)
    vertex_bits = data["vertex_on"].astype(np.int64)
    if used is not None:
        index = np.full(len(vertex_bits), -1, dtype=np.int64)
        index[used] = np.arange(len(used))
        wanted = index[wanted]
        keep = (wanted >= 0).all(axis=1)
        wanted, bits = wanted[keep], bits[keep]
        vertex_bits = vertex_bits[used]
    if not len(wanted):
        return 0
    wanted = np.sort(wanted, axis=1)
    count = len(mesh.edges)
    have = np.zeros(count * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", have)
    have = np.sort(have.reshape(-1, 2).astype(np.int64), axis=1)
    n = int(len(mesh.vertices)) + 1
    have_key = have[:, 0] * n + have[:, 1]
    order = np.argsort(have_key)
    wanted_key = wanted[:, 0] * n + wanted[:, 1]
    at = np.clip(np.searchsorted(have_key[order], wanted_key), 0, count - 1)
    found = have_key[order][at] == wanted_key
    edge_bits = np.zeros(count, dtype=np.int32)
    edge_bits[order[at[found]]] = bits[found]
    attribute = mesh.attributes.new("outline", "INT", "EDGE")
    attribute.data.foreach_set("value", edge_bits)
    try:
        mesh.edges.foreach_set("use_seam", edge_bits > 0)
    except Exception:  # noqa: BLE001 - a newer Blender keeps seams elsewhere
        pass
    for layer, label in (
        (LAYER_ROAD, "outline_road"), (LAYER_MOTORWAY, "outline_motorway"),
        (LAYER_WALKWAY, "outline_walkway"), (LAYER_GRASS, "outline_grass"),
    ):
        members = np.flatnonzero(vertex_bits & (1 << layer))
        if len(members):
            group = obj.vertex_groups.new(name=label)
            group.add(members.tolist(), 1.0, "REPLACE")
    return int((edge_bits > 0).sum())
