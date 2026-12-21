"""The harbour's parts: cranes, containers, bollards, ladders, piles and rails.

The containers and the cranes are the kit's models (assets/kit, read by
src/kit_models.py): a container is one of two .glb pieces, a crane is
assembled from crane_kit.glb's parts. The rest is plain geometry, a few boxes
and beams each. Every function returns triangles in RD and NAP; a container
returns its normals too, and the cranes a list of ``(triangles, paint,
normals)``, `paint` a name out of `PAINT_MATERIALS`, because a crane is more
than one colour.

`harbour` decides where they stand and how large they are.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .kit_models import Piece, load_kit, stretch

# The harbour's paints, rows of the material table (`src/materials.py`). A
# container and a crane take one each; the rest of a kind keeps the kind's own
# material.
CONTAINER_MATERIALS = (
    "Container_Rood", "Container_Blauw", "Container_Groen", "Container_Oranje",
    "Container_Grijs", "Container_Wit", "Container_Geel", "Container_Bruin",
)
CRANE_MATERIALS = ("Kraan_Blauw", "Kraan_Oranje", "Kraan_Groen", "Kraan_Geel", "Kraan_Rood")
PAINT_MATERIALS = CONTAINER_MATERIALS + CRANE_MATERIALS + ("Kraan_Huis", "Kraan_Kabel", "Glas")
# How often each container colour turns up, in the order of CONTAINER_MATERIALS.
CONTAINER_WEIGHTS = np.array([5, 5, 2, 3, 3, 2, 1, 4], dtype=np.float64)

# An ISO container: 8 ft wide, 8 ft 6 in high, 20 or 40 ft long.
CONTAINER_WIDTH_M = 2.44
CONTAINER_HEIGHT_M = 2.59
CONTAINER_20_M = 6.06
CONTAINER_40_M = 12.19

BOLLARD_HEIGHT_M = 0.6
LADDER_WIDTH_M = 0.45
RUNG_EVERY_M = 0.3
RAIL_WIDTH_M = 0.12

_EMPTY = np.zeros((0, 3, 3))


def pick(x: float, y: float, count: int, weights=None) -> int:
    """A choice out of `count` that depends only on where a thing stands, so
    a re-run paints every container and crane the colour it had."""
    seed = (int(round(x * 10.0)) * 73856093) ^ (int(round(y * 10.0)) * 19349663)
    rng = np.random.default_rng(seed & 0x7FFFFFFF)
    if weights is None:
        return int(rng.integers(count))
    w = np.asarray(weights, dtype=np.float64)
    return int(rng.choice(count, p=w / w.sum()))


def box(centre, along, length: float, width: float, bottom: float, top: float) -> np.ndarray:
    """An upright box: `centre` and `along` (a unit vector) in plan."""
    c = np.asarray(centre, dtype=np.float64)[:2]
    u = np.asarray(along, dtype=np.float64)[:2]
    v = np.array([-u[1], u[0]])
    ring = [c + sa * u * length / 2.0 + sb * v * width / 2.0
            for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    low = [np.r_[p, bottom] for p in ring]
    high = [np.r_[p, top] for p in ring]
    tris = [[high[0], high[1], high[2]], [high[0], high[2], high[3]],
            [low[0], low[2], low[1]], [low[0], low[3], low[2]]]
    for i in range(4):
        j = (i + 1) % 4
        tris.append([low[i], low[j], high[j]])
        tris.append([low[i], high[j], high[i]])
    return np.array(tris, dtype=np.float64)


def beam(a, b, width: float, height: float | None = None) -> np.ndarray:
    """A square beam from `a` to `b` in space, any way up, its ends closed."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    height = width if height is None else height
    d = b - a
    length = float(np.linalg.norm(d))
    if length <= 1e-9:
        return _EMPTY
    d = d / length
    side = np.cross([0.0, 0.0, 1.0], d)
    if np.linalg.norm(side) < 1e-6:  # upright: any side will do
        side = np.array([1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    up = np.cross(d, side)
    offsets = [(-side * width - up * height) / 2.0, (side * width - up * height) / 2.0,
               (side * width + up * height) / 2.0, (-side * width + up * height) / 2.0]
    near = [a + o for o in offsets]
    far = [b + o for o in offsets]
    tris = [[near[0], near[2], near[1]], [near[0], near[3], near[2]],
            [far[0], far[1], far[2]], [far[0], far[2], far[3]]]
    for i in range(4):
        j = (i + 1) % 4
        tris.append([near[i], near[j], far[j]])
        tris.append([near[i], far[j], far[i]])
    return np.array(tris, dtype=np.float64)


def prism(x: float, y: float, radius: float, bottom: float, top: float, sides: int = 8) -> np.ndarray:
    """An upright post of `sides` sides with a flat top."""
    angles = np.linspace(0.0, 2 * np.pi, sides, endpoint=False)
    ring = np.column_stack([x + radius * np.cos(angles), y + radius * np.sin(angles)])
    tris = []
    for i in range(sides):
        a, b = ring[i], ring[(i + 1) % sides]
        tris.append([np.r_[a, bottom], np.r_[b, bottom], np.r_[b, top]])
        tris.append([np.r_[a, bottom], np.r_[b, top], np.r_[a, top]])
        tris.append([np.r_[x, y, top], np.r_[a, top], np.r_[b, top]])
    return np.array(tris, dtype=np.float64)


def bollard(x: float, y: float, ground: float) -> np.ndarray:
    """A mooring bollard: a stem and a wider head, cast iron."""
    neck = ground + BOLLARD_HEIGHT_M - 0.18
    return np.concatenate([
        prism(x, y, 0.2, ground, neck),
        prism(x, y, 0.3, neck, ground + BOLLARD_HEIGHT_M),
    ])


def ladder(foot, out, top: float, bottom: float) -> np.ndarray:
    """A quay ladder against a wall: `foot` in plan, `out` the way off the wall."""
    p = np.asarray(foot, dtype=np.float64)[:2]
    n = np.asarray(out, dtype=np.float64)[:2]
    t = np.array([-n[1], n[0]])
    left = p - t * LADDER_WIDTH_M / 2.0
    right = p + t * LADDER_WIDTH_M / 2.0
    parts = [
        beam(np.r_[left, bottom], np.r_[left, top], 0.05),
        beam(np.r_[right, bottom], np.r_[right, top], 0.05),
    ]
    for z in np.arange(bottom + RUNG_EVERY_M, top - 0.05, RUNG_EVERY_M):
        parts.append(beam(np.r_[left, z], np.r_[right, z], 0.03))
    return np.concatenate(parts)


def rail(points: np.ndarray, tops: np.ndarray) -> np.ndarray:
    """A crane rail along `points`, its head a few centimetres out of the paving."""
    parts = [
        beam(np.r_[points[i], tops[i] - 0.06], np.r_[points[i + 1], tops[i + 1] - 0.06],
             RAIL_WIDTH_M, 0.2)
        for i in range(len(points) - 1)
    ]
    parts = [p for p in parts if len(p)]
    return np.concatenate(parts) if parts else _EMPTY


def container(centre, along, length: float, bottom: float, roof: bool = True):
    """One container, the kit's 20 or 40 ft model, a finger narrower than its
    slot so a stack shows its joints. No floor, and a roof only when `roof`:
    the boxes in a stack hide each other's. Returns (triangles, normals)."""
    long = length > (CONTAINER_20_M + CONTAINER_40_M) / 2.0
    model = load_kit()["container_40" if long else "container_20"]
    u = np.asarray(along, dtype=np.float64)[:2]
    u = u / np.linalg.norm(u)
    model_length = float(np.ptp(model.vertices[:, 0]))
    linear = np.column_stack([np.r_[u, 0.0] * (length - 0.08) / model_length,
                              [-u[1], u[0], 0.0], UP])
    c = np.asarray(centre, dtype=np.float64)[:2]
    placed = model.transformed(linear, np.r_[c, bottom])
    tris, normals = placed.triangles(), placed.corner_normals()
    facing = _face_normals(tris)[:, 2]
    keep = facing > -0.5
    if not roof:
        keep &= ~((facing > 0.5) & (tris[:, :, 2].min(axis=1) > bottom + CONTAINER_HEIGHT_M - 0.2))
    return tris[keep], normals[keep]


def _face_normals(tris: np.ndarray) -> np.ndarray:
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


# ---- cranes ----------------------------------------------------------------
#
# Assembled from the kit's crane parts (assets/kit/crane_kit.glb, modelled in
# blender/kit/crane.py): members lie along +X from 0 to kit_length_m with a
# unit section on the axis, so one is placed by stretching it inside its
# stretch zone (kit_stretch_x) to its length and scaling its section; the
# rest (house, cab, trolley) are scaled to the sizes the cranes always had.

UP = np.array([0.0, 0.0, 1.0])


def _v(xy, z: float) -> np.ndarray:
    return np.r_[np.asarray(xy, dtype=np.float64)[:2], float(z)]


def _axes(x_axis, side=(1.0, 0.0, 0.0)):
    """A member's frame: X along it, Y level across it, Z the rest."""
    x = np.asarray(x_axis, dtype=np.float64)
    x = x / np.linalg.norm(x)
    y = np.cross(UP, x)
    if np.linalg.norm(y) < 1e-6:
        y = np.asarray(side, dtype=np.float64)
    y = y - x * float(y @ x)
    y = y / np.linalg.norm(y)
    return x, y, np.cross(x, y)


def _paint_of(material: str, paint: str) -> str:
    """The paint a kit material becomes: the crane's colour for its body,
    the material table's own row for the house, the cables and the glass."""
    if material == "glass":
        return "Glas"
    if material in PAINT_MATERIALS and material != "swap_crane":
        return material
    return paint


class _Crane:
    """One crane's parts, gathered by paint as (triangles, normals)."""

    def __init__(self, paint: str):
        self.paint = paint
        self.kit = load_kit()
        self.out: dict[str, list] = {}

    def emit(self, piece: Piece) -> None:
        tris, normals = piece.triangles(), piece.corner_normals()
        names = piece.face_material_names()
        for material in piece.materials:
            sel = names == material
            self.out.setdefault(_paint_of(material, self.paint), []).append((tris[sel], normals[sel]))

    def parts(self) -> list:
        return [
            (np.concatenate([t for t, _ in got]), paint, np.concatenate([n for _, n in got]))
            for paint, got in self.out.items()
        ]

    def member(self, part: str, a, b, w: float = 1.0, h: float | None = None, side=(1.0, 0.0, 0.0)):
        """A member from `a` to `b`, its section `w` wide and `h` deep."""
        piece = self.kit[part]
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        length = float(np.linalg.norm(b - a))
        x, y, z = _axes(b - a, side)
        h = w if h is None else h
        sw, sh = (w, h) if piece.extras.get("kit_section") == "unit" else (1.0, 1.0)
        self.emit(piece.stretched_x(length).transformed(np.column_stack([x, y * sw, z * sh]), a))
        return x, y, z, length

    def box_member(self, part: str, centre, along, length, width, bottom, top):
        """What `box` drew, an upright box, as a member along `along`."""
        c, u = np.asarray(centre, dtype=np.float64)[:2], np.asarray(along, dtype=np.float64)[:2]
        mid = (bottom + top) / 2.0
        return self.member(part, _v(c - u * length / 2.0, mid), _v(c + u * length / 2.0, mid),
                           width, top - bottom)

    def thing(self, part: str, at, forward, size=None, rope_top: float | None = None):
        """A part stood at `at` facing `forward`: scaled to `size`, or its
        rope (kit_stretch_z) let out to reach up to `rope_top`."""
        piece = self.kit[part]
        at = np.asarray(at, dtype=np.float64)
        x = _v(forward, 0.0)
        x = x / np.linalg.norm(x)
        y = np.array([-x[1], x[0], 0.0])
        scale, offset = np.ones(3), at
        if rope_top is not None:
            s0, s1 = (float(s) for s in piece.extras["kit_stretch_z"])
            v = piece.vertices
            piece = replace(piece, vertices=np.column_stack(
                [v[:, :2], stretch(v[:, 2], s0, s1, s1, rope_top - at[2])]))
        elif size is not None:
            low, high = piece.vertices.min(axis=0), piece.vertices.max(axis=0)
            scale = np.asarray(size, dtype=np.float64) / (high - low)
            offset = at - UP * low[2] * scale[2]
        self.emit(piece.transformed(np.column_stack([x * scale[0], y * scale[1], UP * scale[2]]), offset))

    def catwalk(self, a, b) -> None:
        """A catwalk from `a` to `b`, a rail post every bay."""
        x, y, z, length = self.member("crane_catwalk", a, b)
        bay = float(self.kit["crane_catwalk"].extras.get("kit_bay_m", 5.0))
        post = self.kit["crane_rail_post"]
        a = np.asarray(a, dtype=np.float64)
        for i in range(int(length // bay) + 1):
            self.emit(post.transformed(np.column_stack([x, y, z]), a + x * min(i * bay, length)))

    def jib(self, a, b) -> None:
        """A lattice jib from `a` to its head at `b`: chords that taper from
        root to tip, a diagonal bay repeated, and the head."""
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        head = self.kit["crane_jib_head"]
        x, y, z = _axes(b - a)
        length = float(np.linalg.norm(b - a)) - float(head.extras.get("kit_length_m", 1.5))
        chords = self.kit["crane_jib_chords"]
        root = np.asarray(chords.extras["kit_section_root"], dtype=np.float64)
        tip = np.asarray(chords.extras["kit_section_tip"], dtype=np.float64)
        self.member("crane_jib_chords", a, a + x * length)
        bay = self.kit["crane_jib_bay"]
        bay_m = float(bay.extras.get("kit_bay_m", 2.0))
        n = max(1, round(length / bay_m))
        each = length / n
        for i in range(n):
            along = i * each + bay.vertices[:, 0] * each / bay_m
            w, h = (root[:, None] + (tip - root)[:, None] * (along / length)[None, :])
            verts = (a + x * along[:, None] + y * (bay.vertices[:, 1] * w)[:, None]
                     + z * (bay.vertices[:, 2] * h)[:, None])
            mid = root + (tip - root) * ((i + 0.5) * each / length)
            normals = bay.normals @ np.linalg.inv(np.column_stack([x * each / bay_m, y * mid[0], z * mid[1]]))
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            self.emit(replace(bay, vertices=verts, normals=normals))
        self.emit(head.transformed(np.column_stack([x, y, z]), a + x * length))


def gantry_crane(centre, along, gauge: float, ground: float, height: float,
                 overhang: float = 0.0) -> list:
    """A portal crane across its two rails: legs, two girders with their
    catwalks, a trolley with its cab and hook.

    The yard crane over a container stack and the gantry on a shipyard quay.
    `height` is its top above NAP, `overhang` how far the girders reach past
    the rails on either side. Returns (triangles, paint, normals) per paint.
    """
    centre = np.asarray(centre, dtype=np.float64)[:2]
    along = np.asarray(along, dtype=np.float64)[:2]
    across = np.array([-along[1], along[0]])
    k = _Crane(CRANE_MATERIALS[pick(centre[0], centre[1], len(CRANE_MATERIALS))])
    wheelbase = float(np.clip(gauge * 0.45, 5.0, 14.0))
    depth = float(np.clip((height - ground) * 0.08, 1.0, 2.5))
    girder_top = height - 2.0
    for side in (-1.0, 1.0):
        foot = centre + side * across * gauge / 2.0
        for end in (-1.0, 1.0):
            p = foot + end * along * wheelbase / 2.0
            k.member("crane_leg", _v(p, ground + 0.9), _v(p, girder_top - depth), 0.7, side=_v(along, 0.0))
        k.box_member("crane_beam", foot, along, wheelbase + 2.0, 0.7, ground + 0.1, ground + 0.9)
    span = gauge + 2.0 * overhang + 1.0
    for end in (-1.0, 1.0):
        k.box_member("crane_girder", centre + end * along * wheelbase / 2.0, across, span, 1.0,
                     girder_top - depth, girder_top)
        # A tie along the rail under the girders, on either side.
        k.box_member("crane_beam", centre + end * across * gauge / 2.0, along, wheelbase, 0.6,
                     girder_top - depth, girder_top - depth + 0.8)
        # A catwalk on the girder's outside: its +Y (its outside) away from the middle.
        c = centre + end * along * (wheelbase / 2.0 + 0.5)
        a, b = c - across * span / 2.0, c + across * span / 2.0
        if end > 0:
            a, b = b, a
        k.catwalk(_v(a, girder_top - depth + 0.1), _v(b, girder_top - depth + 0.1))
    offset = (pick(centre[0], centre[1], 5) - 2) * gauge / 8.0
    at = centre + across * offset
    k.thing("crane_trolley", _v(at, girder_top), across, (4.0, wheelbase + 1.2, height - girder_top))
    k.thing("crane_cab", _v(centre + across * (offset + 3.0), girder_top - depth - 2.2), across,
            (2.0, 2.0, 2.2))
    k.thing("crane_hook", _v(at, ground + 6.0), across, rope_top=girder_top - depth)
    return k.parts()


def jib_crane(centre, along, gauge: float, ground: float, height: float, tip) -> list:
    """A slewing harbour crane: a portal on the rails, a slewing ring, a house
    with its counterweight, an A-frame, a lattice jib and its hook.

    `tip` is where the jib's head is, in space; `height` the top above NAP.
    """
    centre = np.asarray(centre, dtype=np.float64)[:2]
    along = np.asarray(along, dtype=np.float64)[:2]
    across = np.array([-along[1], along[0]])
    tip = np.asarray(tip, dtype=np.float64)
    k = _Crane(CRANE_MATERIALS[pick(centre[0], centre[1], len(CRANE_MATERIALS))])
    rise = height - ground
    wheelbase = float(np.clip(gauge, 5.0, 10.0))
    portal = ground + float(np.clip(0.25 * rise, 4.5, 10.0))
    for side in (-1.0, 1.0):
        foot = centre + side * across * gauge / 2.0
        for end in (-1.0, 1.0):
            p = foot + end * along * wheelbase / 2.0
            k.member("crane_leg", _v(p, ground + 0.9), _v(p, portal), 0.7, side=_v(along, 0.0))
        k.box_member("crane_beam", foot, along, wheelbase + 2.0, 0.7, ground + 0.1, ground + 0.9)
    k.box_member("crane_beam", centre, along, wheelbase + 0.7, gauge + 0.7, portal, portal + 0.8)
    k.thing("crane_slew", _v(centre, portal + 0.8), along, (2.8, 2.8, 1.4))

    reach = tip[:2] - centre
    flat = float(np.linalg.norm(reach))
    way = reach / flat if flat > 1e-6 else across
    house_floor = portal + 2.2
    house_top = house_floor + 3.5
    k.thing("crane_house", _v(centre - way * 1.5, house_floor), way, (8.0, 4.0, 3.5))
    k.thing("crane_counterweight", _v(centre - way * 6.5, house_floor + 0.3), way, (2.0, 3.6, 2.4))
    pivot = _v(centre + way * 2.5, house_top - 1.0)
    apex = _v(centre - way * 1.0, max(house_top + 5.0, pivot[2] + 0.6 * (tip[2] - pivot[2])))
    side = np.array([-way[1], way[0]])
    for s in (-1.0, 1.0):
        k.member("crane_beam", _v(centre + way * 2.0 + s * side * 1.6, house_top), apex, 0.4)
        k.member("crane_beam", _v(centre - way * 4.5 + s * side * 1.6, house_top), apex, 0.4)
    k.jib(pivot, tip)
    k.member("crane_stay", apex, tip, 0.15)
    hook = max(ground + 2.0, portal)
    if tip[2] - hook > 1.0:
        k.thing("crane_hook", _v(tip[:2], hook - 0.8), way, rope_top=tip[2] - 0.5)
    return k.parts()


def quay_crane(centre, along, water, gauge: float, ground: float, height: float, *,
               boom_height: float, outreach: float, backreach: float, boom_up: bool) -> list:
    """A ship-to-shore container crane: portal, girder and boom with their
    catwalks, A-frame and stays, machinery house, cab, trolley and spreader.

    `water` is the unit vector across the rails towards the ship. With the
    boom down it reaches `outreach` past the waterside rail at `boom_height`
    and `height` is the top of the A-frame; with the boom up, `height` is the
    boom's head.
    """
    centre = np.asarray(centre, dtype=np.float64)[:2]
    along = np.asarray(along, dtype=np.float64)[:2]
    water = np.asarray(water, dtype=np.float64)[:2]
    k = _Crane(CRANE_MATERIALS[pick(centre[0], centre[1], len(CRANE_MATERIALS))])
    wheelbase = float(np.clip(gauge * 0.6, 14.0, 20.0))
    leg, girder = 1.3, 2.2
    for side in (-1.0, 1.0):
        foot = centre + side * water * gauge / 2.0
        for end in (-1.0, 1.0):
            p = foot + end * along * wheelbase / 2.0
            k.member("crane_leg", _v(p, ground + 0.9), _v(p, boom_height), leg, side=_v(along, 0.0))
        k.box_member("crane_beam", foot, along, wheelbase + 2.0, leg, ground + 0.1, ground + 0.9)
    # The portal: a beam between each pair of legs, across and along.
    portal = ground + min(14.0, 0.4 * (boom_height - ground))
    for end in (-1.0, 1.0):
        k.box_member("crane_beam", centre + end * along * wheelbase / 2.0, water, gauge, 1.0,
                     portal - 1.2, portal)
        k.box_member("crane_beam", centre + end * water * gauge / 2.0, along, wheelbase, 1.0,
                     boom_height - 1.5, boom_height)
    sea = centre + water * gauge / 2.0
    land = centre - water * gauge / 2.0
    # The fixed girder, from the back reach to the hinge at the waterside legs.
    hinge = sea + water * 2.0
    back = land - water * backreach
    top = boom_height + girder
    k.member("crane_girder", _v(back, top - girder / 2.0), _v(hinge, top - girder / 2.0), 3.0, girder)
    if boom_up:
        length = max((height - top) / np.sin(np.radians(80.0)), 10.0)
        head = _v(hinge + water * length * np.cos(np.radians(80.0)), top + length * np.sin(np.radians(80.0)))
        apex_z = top + 0.45 * (head[2] - top)
    else:
        length = max(outreach - 2.0, 10.0)
        head = _v(hinge + water * length, top - girder / 2.0)
        apex_z = max(height, top + 8.0)
    start = _v(hinge, top - girder / 2.0)
    _, y, z, _ = k.member("crane_boom", start, head, 3.0, girder)
    apex = _v(sea - water * 2.0, apex_z)
    for end in (-1.0, 1.0):
        k.member("crane_beam", _v(sea + end * along * wheelbase / 2.0, top), apex, 0.9)
        k.member("crane_beam", _v(land + end * along * wheelbase / 2.0, top), apex, 0.6)
    k.member("crane_stay", apex, _v(back, top), 0.3)
    for share in (0.5, 0.95):
        k.member("crane_stay", apex, start + share * (head - start), 0.3)
    k.thing("crane_house", _v(land - water * min(backreach, 8.0) / 2.0, top), water, (12.0, 6.0, 5.0))
    k.thing("crane_cab", _v(centre + water * (gauge / 4.0), boom_height - 3.5), water, (5.0, 4.0, 3.5))
    # Catwalks along the girder's side and the boom's, the trolley, the spreader.
    aside = -_v(along, 0.0) * 1.5
    k.catwalk(_v(back, boom_height + 0.3) + aside, _v(hinge, boom_height + 0.3) + aside)
    k.catwalk(start + y * 1.5 - z * 0.8, head + y * 1.5 - z * 0.8)
    if boom_up:
        at = back + water * 6.0
        k.thing("crane_trolley", _v(at, top), water)
        k.thing("crane_spreader", _v(at, boom_height - 3.0), water, rope_top=boom_height)
    else:
        at = hinge + water * min(30.0, 0.6 * length)
        k.thing("crane_trolley", _v(at, top), water)
        k.thing("crane_spreader", _v(at, min(ground + 22.0, boom_height - 6.0)), water,
                rope_top=boom_height)
    return k.parts()


__all__ = [
    "BOLLARD_HEIGHT_M", "CONTAINER_20_M", "CONTAINER_40_M", "CONTAINER_HEIGHT_M",
    "CONTAINER_MATERIALS", "CONTAINER_WEIGHTS", "CONTAINER_WIDTH_M", "CRANE_MATERIALS",
    "PAINT_MATERIALS",
    "beam", "bollard", "box", "container", "gantry_crane", "jib_crane", "ladder", "pick",
    "prism", "quay_crane", "rail",
]
