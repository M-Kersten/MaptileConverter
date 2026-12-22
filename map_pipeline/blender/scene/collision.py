"""The collision layer: plain proxies for physics, in the FBX but hidden in
the viewport.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scene.common import _weld_corners, build_mesh_object, log
from scene.furniture import _box
from scene.trees import TREE_TRUNK_FRACTIONS, _shape_lean, _tree_instance


def reused_colliders() -> dict:
    """Which visible object serves as its own collider, and why.

    A simulation needs to know what to collide with for every layer, not only
    for the two that get a proxy. Shipping a copy of a mesh that is already the
    right shape is only a bigger FBX, so these are named instead.
    """
    return {
        "*_Terrein, *_Wegen, *_Snelweg, *_Voetpaden, *_Gras": (
            "the ground itself, quads of a few metres, kerbs included: a coarser "
            "copy would not be the ground a drone flies over, and a car wants "
            "the real kerb"
        ),
        "*_Water": "flat, one level per body",
        "Structures_*": "bridge decks and piers, already low-poly prisms; a tunnel's "
                        "floor, walls and ceiling, already the surfaces a car meets",
    }


def _collision_tree_mesh(members, fields, origin, crowns: bool):
    """A trunk prism and a crown box per tree, as (vertices, faces).

    This is not the drawn tree with fewer triangles -- it is the volume the
    drawn tree occupies, and the difference decides whether it is any use. The
    drawn crown is two overlapping lobes, deliberately concave and
    self-intersecting so no two trees match; a physics engine wants neither.

    **It has to enclose, and a plausible-looking proxy does not.** The first
    attempt was the ellipsoid inscribed in the crown's bounding box -- 32
    triangles, convex, visually a good fit. Measured against the drawn
    vertices, foliage stuck out of it by up to 4.3 m, because the drawn crown
    fills that box while the inscribed ellipsoid only touches it on the axes.
    A drone would have flown through the visible canopy and felt nothing.

    So the crown is the box itself. That is 12 triangles rather than 32, it
    contains the drawn crown by construction -- `_lobed_crown` scales its
    lobes to exactly this box -- and where it is wrong it is wrong in the safe
    direction: a drone stops short at a corner instead of passing through
    leaves. The trunk is a straight prism at the flare radius, widened by the
    lean so it covers all three of the drawn trunk's rings, and spun to the
    same angle so its five faces line up rather than cutting the corners off.

    `crowns=False` leaves the canopy out: 16 triangles a tree instead of 28,
    for a simulation that treats foliage as soft and only wants wood to be
    solid.
    """
    xy, ground, heights, crown_radii, trunks = fields
    origin_x, origin_y, z_offset = origin

    sides = 5
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)

    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    offset = 0

    for index in np.flatnonzero(members):
        base_x = float(xy[index, 0]) - origin_x
        base_y = float(xy[index, 1]) - origin_y
        base_z = float(ground[index]) - z_offset
        height = float(heights[index])
        crown_r = float(crown_radii[index])
        trunk_h = float(trunks[index])

        # The same instance the drawn tree is, so the proxy lands on that tree
        # rather than near it. Matching it exactly is the whole job: a proxy
        # built from different numbers is a proxy for nothing.
        params = _tree_instance(xy[index, 0], xy[index, 1], height, trunk_h)
        spin = params["spin"]
        squash = params["squash"]
        fraction = TREE_TRUNK_FRACTIONS[params["trunk"]]
        crown_h = max(0.05, 1.0 - fraction) * height
        canopy_base = base_z + fraction * height
        # The unit shape's lean, in its own x, scaled by the crown radius and
        # turned with the tree.
        lean = _shape_lean(params["shape"]) * crown_r
        cos_s, sin_s = np.cos(spin), np.sin(spin)

        # Trunk. The drawn one has three rings -- flared feet, plain middle,
        # tapered top -- and the feet are the widest, so one prism at the flare
        # radius covers all three. Squashed sideways with the crown, so the
        # radius takes the wider of the two; the lean goes into the radius
        # instead of tilting the prism.
        # The top ring is pushed by the lean in the shape's own x, and by
        # four tenths of it in y, which the squash then scales.
        # And the drawn trunk is turned by its shape's own angle, not the
        # tree's, so its corners can fall anywhere round the prism: the prism
        # is sized to circumscribe the circle they lie in, not to pass through
        # them. A pentagon's sides sit at cos(36 deg) of its corner radius.
        trunk_r = (
            0.12 * 1.5 * crown_r * max(1.0, squash)
            + abs(lean) * (1.0 + 0.4 * squash)
            + 0.01
        ) / np.cos(np.pi / sides)
        cos_a = np.cos(angles + spin)
        sin_a = np.sin(angles + spin)
        rings = [
            np.column_stack([
                base_x + trunk_r * cos_a,
                base_y + trunk_r * sin_a,
                np.full(sides, z),
            ])
            for z in (base_z - 0.02 * height, canopy_base + 0.15 * crown_h)
        ]
        all_verts.append(np.vstack(rings))
        for side in range(sides):
            nxt = (side + 1) % sides
            all_faces.append(np.array([
                [offset + side, offset + nxt, offset + sides + nxt],
                [offset + side, offset + sides + nxt, offset + sides + side],
            ]))
        # Caps, so the prism is a solid rather than a pipe. A fan off the first
        # vertex is enough for a convex polygon.
        for ring, flip in ((0, True), (sides, False)):
            for side in range(1, sides - 1):
                fan = [offset + ring, offset + ring + side,
                       offset + ring + side + 1]
                all_faces.append(np.array([fan[::-1] if flip else fan]))
        offset += sides * 2

        if crowns:
            # Exactly the box the unit crown is fitted to, scaled and turned
            # as the instance is.
            box, box_faces = _box(
                base_x + lean * cos_s, base_y + lean * sin_s,
                canopy_base + crown_h * 0.5,
                crown_r * 2.0, crown_r * squash * 2.0, crown_h, spin=spin,
            )
            all_verts.append(box)
            all_faces.append(box_faces + offset)
            offset += len(box)

    if not all_verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.vstack(all_verts), np.vstack(all_faces)


def _building_shell(scene: dict, work_dir: Path):
    """The buildings' plain shell as (vertices, faces): their walls as 3DBAG
    gave them, before any opening was cut and set back, their roofs and the
    passages under them, and nothing that stands on them. The drawn
    `Pand_*` carries every reveal, frame and sill, which a body would catch
    on and a physics engine pays for."""
    name = (scene.get("buildings") or {}).get("file")
    if not name or not (work_dir / name).is_file():
        return None
    data = np.load(work_dir / name)
    if "shell_tris" not in data.files:
        return None
    tris = np.concatenate([data[k] for k in ("shell_tris", "roof_tris", "passage_tris") if k in data.files])
    if not len(tris):
        return None
    origin_x, origin_y = scene["origin_rd"]
    shift = np.array([origin_x, origin_y, float(scene["ground_z_offset_nap"])])
    return _weld_corners((np.asarray(tris, dtype=np.float64) - shift).reshape(-1, 3))


def build_collision(scene: dict, work_dir: Path):
    """Physics proxies, named so a designer can set them up in one pass.

    The barriers, the motorway's guardrails, the trees and the buildings'
    plain shell, because only those earn their place. Everything
    else in the scene is already the right shape to collide with, and
    `reused_colliders` records which object to use instead -- a copy of a
    mesh that is already minimal is only a bigger file.

    No materials: this geometry is never drawn. In Unity the pass is select the
    Collision_* objects, add a Mesh Collider, untick Mesh Renderer.

    Returns `{object name: triangle count}` rather than the objects the other
    builders return, because the count is what the summary reports and reading
    it back off a Blender object is the one thing that cannot be exercised
    without Blender.
    """
    export_cfg = scene.get("export", {})
    if not bool(export_cfg.get("collision", False)):
        return {}

    built: dict[str, int] = {}

    def add(name: str, vertices, faces):
        n = len(faces)
        if not n:
            return
        build_mesh_object(
            name,
            vertices,
            np.asarray(faces).reshape(-1),
            np.arange(0, n * 3, 3),
            np.full(n, 3),
            np.zeros((n * 3, 2)),
            np.zeros(n),
            [],
            shade_smooth=False,
        )
        built[name] = n
        log(f"{name}: {n} triangles")

    # Barriers. The reason this layer exists: a fence is drawn 6 cm thick, and
    # at Unity's default 50 Hz discrete stepping a body doing 20 m/s crosses
    # 40 cm between steps and never touches it.
    barriers_file = scene.get("barriers", {}).get("file")
    if barriers_file and (work_dir / barriers_file).is_file():
        data = np.load(work_dir / barriers_file)
        if "collision_triangles" in data.files and len(data["collision_triangles"]):
            origin_x, origin_y = scene["origin_rd"]
            z_offset = float(scene["ground_z_offset_nap"])
            add(
                "Collision_Barriers",
                data["collision_vertices"]
                - np.array([origin_x, origin_y, z_offset]),
                data["collision_triangles"],
            )

    # The motorway's guardrails. The beam is 8 cm deep,
    # as easy to pass through between two steps as a fence; the proxy is a
    # block from the rail's face back over its posts, fattened as a fence is.
    rail_file = (scene.get("layered") or {}).get("guardrails")
    if rail_file and (work_dir / rail_file).is_file():
        data = np.load(work_dir / rail_file)
        if "collision_triangles" in data.files and len(data["collision_triangles"]):
            origin_x, origin_y = scene["origin_rd"]
            z_offset = float(scene["ground_z_offset_nap"])
            add(
                "Collision_Guardrails",
                data["collision_vertices"] - np.array([origin_x, origin_y, z_offset]),
                data["collision_triangles"],
            )

    # Buildings: the shell the walls were cut from, without the openings'
    # reveals and the parts in front of them.
    shell = _building_shell(scene, work_dir)
    if shell is not None:
        add("Collision_Buildings", shell[0], np.asarray(shell[1]).reshape(-1, 3))

    # Trees. The drawn crown is two overlapping lobes on purpose, which is
    # concave and self-intersecting; the proxy is the ellipsoid they fill.
    tree_file = scene.get("trees", {}).get("file")
    if tree_file and (work_dir / tree_file).is_file():
        data = np.load(work_dir / tree_file)
        xy = data["xy"]
        if len(xy):
            fields = (xy, data["ground_z_nap"], data["height_m"],
                      data["crown_radius_m"], data["trunk_height_m"])
            origin = (*scene["origin_rd"], float(scene["ground_z_offset_nap"]))
            verts, faces = _collision_tree_mesh(
                np.ones(len(xy), dtype=bool),
                fields,
                origin,
                bool(export_cfg.get("collision_tree_crowns", True)),
            )
            add("Collision_Trees", verts, faces)

    if built:
        log(
            "collision: "
            + ", ".join(sorted(built))
            + "; everything else collides with its own mesh ("
            + ", ".join(sorted(reused_colliders())) + ")"
        )
    return built
