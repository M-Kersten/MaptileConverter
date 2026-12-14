"""The ground: the terrain and the layers that are pieces of it (roads,
walkways and grass, with their kerbs).

main.py calls `add_ground`, first, and `add_waterside` (`waterside.py`),
after the buildings: each places its textures beside the FBX and makes its
own materials. The summaries of what was drawn, which the checks read back,
are in `ground_summary.py`; main.py reads both through this module.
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
from scene.export import place_texture
from scene.materials import aerial_material, make_textured_material, srgb_to_linear, table_material
from scene.ground_summary import _GROUND, _layered_summary, _terrain_summary  # noqa: F401
from scene.waterside import add_waterside  # noqa: F401 - main.py calls it from here
from src.materials import material as table_row


# ---------------------------------------------------------------------------
# The ground: the terrain and the layers that are pieces of it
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
# The UV map `build_mesh_object` lays.
UV_NAME = "UVMap"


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

    # The walkway's own UVs on every face of the result that looks up, read
    # off the walkway as it came in: the generator lays UVs of its own, along
    # its kerbs, and left the walkway's paving one texel stretched over the
    # whole footpath. Metres over each paving's size, as on the ground beside.
    own_uv = nodes.new("GeometryNodeInputNamedAttribute")
    own_uv.data_type = "FLOAT_VECTOR"
    own_uv.inputs["Name"].default_value = UV_NAME
    keep = nodes.new("GeometryNodeSampleNearestSurface")
    keep.data_type = "FLOAT_VECTOR"
    links.new(lay.outputs[0], keep.inputs["Mesh"])
    links.new(own_uv.outputs["Attribute"], keep.inputs["Value"])
    corner, _ = level(nodes.new("GeometryNodeInputPosition").outputs[0])
    links.new(corner, keep.inputs["Sample Position"])
    _, facing = level(nodes.new("GeometryNodeInputNormal").outputs["Normal"])
    looks_up = nodes.new("FunctionNodeCompare")
    looks_up.data_type = "FLOAT"
    looks_up.operation = "GREATER_THAN"
    links.new(facing, looks_up.inputs[0])
    looks_up.inputs[1].default_value = 0.5
    store = nodes.new("GeometryNodeStoreNamedAttribute")
    store.data_type = "FLOAT2"
    store.domain = "CORNER"
    store.inputs["Name"].default_value = UV_NAME
    links.new(move.outputs[0], store.inputs["Geometry"])
    links.new(looks_up.outputs[0], store.inputs["Selection"])
    links.new(keep.outputs["Value"], store.inputs["Value"])
    links.new(store.outputs[0], sink.inputs[0])
    return group


def _weighted_normals(obj, keep_sharp: bool) -> None:
    modifier = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
    modifier.mode = "FACE_AREA"
    modifier.keep_sharp = keep_sharp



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


def _paving_beside(scene: dict, work_dir: Path, out_dir: Path) -> dict:
    """Photographed paving for the layered ground's materials, its files
    copied beside the FBX: the entries of the scene's `paving` whose colour
    map is there, with the paths of the copies."""
    paving = {}
    for material, entry in ((scene.get("layered") or {}).get("paving") or {}).items():
        colour = entry.get("colour")
        if not colour or not (work_dir / colour).is_file():
            continue
        paving[material] = {
            **entry,
            "colour_path": place_texture(work_dir, out_dir, colour),
            "normal_path": place_texture(work_dir, out_dir, entry.get("normal")),
        }
    return paving


def add_ground(scene: dict, work_dir: Path, out_dir: Path) -> dict:
    """The modellers' ground: the terrain on the aerial photo, and the roads,
    walkways and grass as objects of their own in it (`build_layered`).
    Returns the ground's block of the summary, which the calls after it add
    to."""
    # The photographed paving, which the bridges' decks wear too.
    scene["_paving"] = _paving_beside(scene, work_dir, out_dir)
    return build_layered(scene, work_dir, aerial_material(scene, out_dir))


def build_layered(scene: dict, work_dir: Path, aerial_material) -> dict:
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
    # The roads and walkways on the bridge decks are faces of the same layers,
    # over the sheet (`src/deck_storey.py`): the summary reads them apart.
    on_deck = (
        data["face_deck"].astype(np.int64) >= 0 if "face_deck" in data.files
        else np.zeros(len(sizes), dtype=bool)
    )
    _GROUND.clear()
    _GROUND.update(vertices=vertices, loops=loops, starts=starts, sizes=sizes, deck=on_deck)

    paving = scene.get("_paving") or {}
    materials = {
        name: (
            make_textured_material(
                name, paving[name]["colour_path"], 1.0 - table_row(name).smoothness,
                paving[name]["normal_path"],
            )
            if name in paving
            else table_material(name)
        )
        for name in material_names
    }
    curb_rgb = cfg.get("curb_rgb")
    curb_name = str(cfg.get("curb_material") or "Beton")
    if curb_rgb and curb_name in materials and curb_name not in paving:
        # Recoloured in place: a second material of the same name would be
        # "Beton.001", and whatever else looks "Beton" up -- the quays -- would
        # keep the white.
        bsdf = materials[curb_name].node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (*curb_rgb, 1.0)
        materials[curb_name].diffuse_color = (*curb_rgb, 1.0)
    # What a viewport in solid mode shows: the paving's own colour.
    for name, entry in paving.items():
        if name in materials and entry.get("rgb"):
            rgb = [srgb_to_linear(v / 255.0) for v in entry["rgb"]]
            materials[name].diffuse_color = (*rgb, 1.0)
    # Metres of ground each material's texture covers, for its faces' UVs.
    tile_m = np.array([
        float(paving[name]["tile_m"]) if name in paving else 0.0 for name in material_names
    ])

    # ---- the terrain: the ground no layer covers ---------------------------
    # The aerial where the BGT names nothing; the yards, bare soil and sand it
    # names in their own materials, at their size (`layered.TERRAIN_MATERIALS`).
    bare = np.flatnonzero((face_object < 0) | (face_layer == 0))
    points, local, local_starts, local_sizes, used = _faces_subset(
        vertices, loops, starts, sizes, bare
    )
    named = sorted({int(m) for m in face_material[bare] if m >= 0})
    slot_of = {m: i + 1 for i, m in enumerate(named)}
    with _Layer(f"{prefix}_Terrain", f"{prefix}_Terrain"):
        terrain = build_mesh_object(
            str(data["terrain_name"]),
            points,
            local,
            local_starts,
            local_sizes,
            _paving_uv(
                points[local][:, :2], np.repeat(face_material[bare], local_sizes), tile_m, bbox_local,
            ),
            np.array([slot_of.get(int(m), 0) for m in face_material[bare]]),
            [aerial_material] + [materials[material_names[m]] for m in named],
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
            names, layers, lifts, material_names, materials, curb_group,
            only=lambda layer: layer != LAYER_GRASS, tile_m=tile_m,
        )
    with _Layer("Terrain Cutout", "Terrain_Cutout"):
        made += _layer_objects(
            scene, cfg, vertices, loops, starts, sizes, face_material, face_object,
            names, layers, lifts, material_names, materials, curb_group,
            only=lambda layer: layer == LAYER_GRASS, tile_m=tile_m,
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


def _paving_uv(points_xy: np.ndarray, loop_material: np.ndarray, tile_m: np.ndarray, bbox_local):
    """UVs for the ground's loops: metres over each material's texture size.

    A face whose material wears a photographed paving gets the ground's own
    x and y divided by the metres that photograph covers, so a brick is a
    brick's size wherever it is and whatever reads the FBX. Faces in a flat
    colour keep the aerial's UVs, as before.
    """
    uv = planar_uv(points_xy, bbox_local)
    if tile_m is None or not len(loop_material):
        return uv
    size = np.where(loop_material >= 0, tile_m[np.clip(loop_material, 0, len(tile_m) - 1)], 0.0)
    textured = size > 0
    if textured.any():
        uv[textured] = points_xy[textured] / size[textured, None]
    return uv


def _layer_objects(
    scene, cfg, vertices, loops, starts, sizes, face_material, face_object,
    names, layers, lifts, material_names, materials, curb_group, only, tile_m=None,
) -> list:
    """One object per name: its faces of the ground, where they are."""
    made = []
    bbox_local = scene["aerial"]["bbox_local"]
    curb_settings = dict(cfg.get("curb") or {})
    curb_name = str(cfg.get("curb_material") or "Beton")
    curb_material = materials.get(curb_name) or table_material(curb_name)
    walkway_name = str(cfg.get("walkway_material") or "")
    walkway_material = materials.get(walkway_name) if walkway_name else None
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
        slots = sorted({int(m) for m in face_material[faces] if m >= 0})
        slot_of = {m: i for i, m in enumerate(slots)}
        obj = build_mesh_object(
            name,
            points,
            local,
            local_starts,
            face_sizes,
            _paving_uv(
                points[local][:, :2], np.repeat(face_material[faces], face_sizes), tile_m, bbox_local,
            ),
            np.array([slot_of.get(int(m), 0) for m in face_material[faces]]),
            [materials[material_names[m]] for m in slots] or [curb_material],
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
