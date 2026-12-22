"""Review spots: where a person would stand to look at the model (contract 4.3).

Three eye points, each 1.7 m above a public road (a ground object whose
`maptile_role` is "road") with walls close on both sides and a long view
down the street, and from each two level views: down the street and at the
nearest wall. Six spots in all, written to `blender_summary.json` and from
there to `metadata.json`. The review render (`tools/review_render.py`) and
Unity's review capture both stand there, so a picture from Blender and a
screenshot from Unity show the same place.

The search is a fixed grid of rays down onto the finished scene; every road
it hits is looked around from in 24 directions and scored, and the best
three points far enough apart are kept. Nothing in it is random: the same
model gives the same spots.

The frame. A spot is `{x, y, z, yaw}` in the frame `unity_axis` in
metadata.json names and `TerreinLabModel` converts with: x east, y up,
z north, in metres from the model origin (y is the eye's height in the
model's own heights, NAP minus `ground_z_offset_nap`), and yaw in degrees
clockwise from north, the way Unity's `Quaternion.Euler(0, yaw, 0)` turns +z.
Blender's frame here is x east, y north, z up, with a heading in radians
anticlockwise from east. `to_unity` and `from_unity` are the one conversion;
the review tool uses them too.
"""

from __future__ import annotations

import math

# Blender is imported where the scene is searched, not here: the frame
# conversion is shared with the review tool and with tests that load no
# Blender.

EYE_M = 1.7
EYE_POINTS = 3
RAYS = 24
FAR_M = 250.0
# A wall farther than this is no facade view: the second view of the spot
# then looks back up the street instead.
WALL_M = 60.0


def to_unity(eye, heading: float) -> dict:
    """A Blender eye point and heading as a spot of metadata.json."""
    return {
        "x": round(float(eye[0]), 3),
        "y": round(float(eye[2]), 3),
        "z": round(float(eye[1]), 3),
        "yaw": round((90.0 - math.degrees(heading)) % 360.0, 3),
    }


def from_unity(spot: dict) -> tuple[tuple[float, float, float], float]:
    """A spot of metadata.json as a Blender eye point and heading (radians)."""
    eye = (float(spot["x"]), float(spot["z"]), float(spot["y"]))
    return eye, math.radians((90.0 - float(spot["yaw"])) % 360.0)


def find(count: int = EYE_POINTS) -> list[dict]:
    """The review spots of the scene as built: per eye point, street then wall.

    The collision proxies are left out of the search, as they are of every
    picture. Called once the scene is finished.
    """
    import bpy

    from scene.common import log

    hidden = []

    def hide_collision(node):
        if node.name.lower().startswith("collision"):
            if not node.exclude:
                node.exclude = True
                hidden.append(node)
            return
        for child in node.children:
            hide_collision(child)

    hide_collision(bpy.context.view_layer.layer_collection)
    try:
        points = _eye_points(count)
    finally:
        for node in hidden:
            node.exclude = False
    spots = []
    for eye, street, wall in points:
        spots += [to_unity(eye, street), to_unity(eye, wall)]
    log(
        "review spots: "
        + "; ".join(f"({s['x']:.1f}, {s['z']:.1f}) yaw {s['yaw']:.0f}" for s in spots)
        if spots
        else "review spots: no road with a view found"
    )
    return spots


def _collection_of(obj) -> str:
    return obj.users_collection[0].name if obj.users_collection else ""


def bounds():
    """The corners of the box round every mesh but the collision proxies."""
    import bpy
    from mathutils import Vector

    lo = Vector((1e9, 1e9, 1e9))
    hi = Vector((-1e9, -1e9, -1e9))
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or _collection_of(obj).lower().startswith("collision"):
            continue
        for corner in obj.bound_box:
            world = obj.matrix_world @ Vector(corner)
            lo = Vector(map(min, lo, world))
            hi = Vector(map(max, hi, world))
    return lo, hi


def _look_around(eye):
    """Free distance in 24 level directions from an eye point, and what to look at.

    Returns the distances, the direction with the longest view, the direction
    of the nearest building, its distance, and how many of the two sides square
    to the view are buildings.
    """
    import bpy
    from mathutils import Vector

    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    free, what = [], []
    for k in range(RAYS):
        angle = 2 * math.pi * k / RAYS
        direction = Vector((math.cos(angle), math.sin(angle), 0.0))
        hit, location, _, _, obj, _ = scene.ray_cast(depsgraph, eye, direction, distance=FAR_M)
        free.append((location - eye).length if hit else FAR_M)
        what.append(_collection_of(obj).lower() if hit and obj is not None else "")
    quarter = RAYS // 4
    best = max(range(RAYS), key=lambda k: free[k])
    walls = sum(1 for k in ((best + quarter) % RAYS, (best - quarter) % RAYS) if "building" in what[k])
    nearest = min(range(RAYS), key=lambda k: free[k] if "building" in what[k] else 1e9)
    near_m = free[nearest] if "building" in what[nearest] else 1e9
    return free, best, nearest, near_m, walls


def _eye_points(count: int) -> list[tuple[tuple[float, float, float], float, float]]:
    """Eye points on a road with walls close on both sides and a long view
    ahead, best first, each with its street and its wall heading."""
    import bpy
    from mathutils import Vector

    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    lo, hi = bounds()
    span_x, span_y = hi.x - lo.x, hi.y - lo.y
    quarter = RAYS // 4
    candidates = []
    steps = 44
    for i in range(steps):
        for j in range(steps):
            x = lo.x + span_x * (0.12 + 0.76 * (i + 0.5) / steps)
            y = lo.y + span_y * (0.12 + 0.76 * (j + 0.5) / steps)
            hit, location, _, _, obj, _ = scene.ray_cast(
                depsgraph, Vector((x, y, hi.z + 50.0)), Vector((0, 0, -1)), distance=hi.z - lo.z + 200.0
            )
            if not hit or obj is None or obj.get("maptile_role") != "road":
                continue
            eye = location + Vector((0, 0, EYE_M))
            free, best, nearest, near_m, walls = _look_around(eye)
            # The two directions square to the view: how close the walls are.
            left, right = free[(best + quarter) % RAYS], free[(best - quarter) % RAYS]
            if free[best] < 60.0 or min(free) < 2.5:
                continue
            score = free[best] * 0.2 + walls * 40.0 - abs(left - 12.0) - abs(right - 12.0)
            candidates.append((score, eye.copy(), best, nearest, near_m))
    candidates.sort(key=lambda c: -c[0])
    chosen = []
    for item in candidates:
        if all((item[1] - other[1]).length > min(span_x, span_y) * 0.18 for other in chosen):
            chosen.append(item)
        if len(chosen) >= count:
            break
    step = 2 * math.pi / RAYS
    return [
        (tuple(eye), best * step, nearest * step if near_m < WALL_M else best * step + math.pi)
        for _, eye, best, nearest, near_m in chosen
    ]
