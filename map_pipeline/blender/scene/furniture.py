"""Street furniture: lamp posts, benches, bins and the rest, built from boxes
and rings on one atlas.
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from scene.common import build_mesh_object, log

# The faces of a shop sign's board (its last piece) that carry the shop's
# name, in pairs of `_box` triangles: a flat sign's street face (+Y), both
# faces of a hanging sign's panel.
NAME_FACES = {16: ((8, 9),), 17: ((4, 5), (8, 9))}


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


def _bar(p0, p1, width):
    """A square bar from p0 to p1, as (verts, faces): a box turned along it."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return _box(*p0, width, width, width)
    axis /= length
    up = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    side = np.cross(axis, up)
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    half = width / 2.0
    corners = []
    for end in (p0, p1):
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            corners.append(end + side * a * half + other * b * half)
    _, faces = _box(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    return np.array(corners), faces


def _bicycle(x, y, base, spin, colour):
    """A parked bicycle: two wheels and a frame, in thin bars, along `spin`."""
    d = np.array([np.cos(spin), np.sin(spin), 0.0])
    across = np.array([-np.sin(spin), np.cos(spin), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    o = np.array([x, y, base])
    r = 0.33
    pieces = []
    for axle in (-0.52, 0.52):
        centre = o + d * axle + z * r
        ring = [centre + r * (np.cos(t) * d + np.sin(t) * z) for t in np.radians(np.arange(0, 360, 60))]
        for a, b in zip(ring, ring[1:] + ring[:1]):
            pieces.append((_bar(a, b, 0.035), colour))
    rear, front = o + d * -0.52 + z * r, o + d * 0.52 + z * r
    crank, seat, head = o + z * 0.3, o + d * -0.15 + z * 0.85, o + d * 0.36 + z * 0.82
    for a, b in ((rear, crank), (crank, seat), (seat, rear), (seat, head), (crank, head), (head, front)):
        pieces.append((_bar(a, b, 0.03), colour))
    bar = head + z * 0.18
    pieces.append((_bar(bar - across * 0.28, bar + across * 0.28, 0.03), colour))
    pieces.append((_bar(head, bar, 0.03), colour))
    pieces.append((_box(*(seat + z * 0.04), 0.24, 0.1, 0.05, spin), colour))
    return pieces


def _along(x, y, spin, a, c=0.0):
    """The point `a` along `spin` and `c` across it from (x, y)."""
    return (x + a * np.cos(spin) - c * np.sin(spin), y + a * np.sin(spin) + c * np.cos(spin))


def _figure(x, y, z, height, spin, colour):
    """A standing figure in boxes: legs, body, arms, head, `height` tall."""
    s = height / 1.75
    pieces = []
    for side in (-1.0, 1.0):
        lx, ly = _along(x, y, spin, 0.0, side * 0.09 * s)
        pieces.append((_box(lx, ly, z + 0.42 * s, 0.14 * s, 0.13 * s, 0.84 * s, spin), colour))
        ax, ay = _along(x, y, spin, 0.0, side * 0.25 * s)
        pieces.append((_box(ax, ay, z + 1.13 * s, 0.1 * s, 0.1 * s, 0.6 * s, spin), colour))
    pieces.append((_box(x, y, z + 1.14 * s, 0.24 * s, 0.4 * s, 0.62 * s, spin), colour))
    pieces.append((_box(x, y, z + 1.6 * s, 0.17 * s, 0.17 * s, 0.24 * s, spin), colour))
    return pieces


def _ring_solid(cx, cy, cz, axis, side, radius, half, sides=8, rim=0.0):
    """A closed n-sided prism: a post, a bin, a bicycle wheel.

    `axis` is the unit vector it runs along and `side` a unit vector across
    it; the prism spans `half` either way of (cx, cy, cz) along `axis`. With
    `axis` straight up it is a post standing on cz - half. A `rim` makes it a
    ring that thick instead, open in the middle: a wheel, not a disc.
    """
    axis = np.asarray(axis, dtype=np.float64)
    side = np.asarray(side, dtype=np.float64)
    third = np.cross(axis, side)
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    ring = np.cos(angles)[:, None] * side + np.sin(angles)[:, None] * third
    centre = np.array([cx, cy, cz], dtype=np.float64)
    low = centre - axis * half + ring * radius
    high = centre + axis * half + ring * radius
    faces = []
    for k in range(sides):
        n = (k + 1) % sides
        faces.append([k, n, sides + n])
        faces.append([k, sides + n, sides + k])
    if rim <= 0.0:
        vertices = np.vstack([low, high])
        for k in range(1, sides - 1):
            faces.append([sides, sides + k, sides + k + 1])
            faces.append([0, k + 1, k])
        return vertices, np.asarray(faces, dtype=np.int64)
    inner = max(radius - rim, 0.01)
    low_in = centre - axis * half + ring * inner
    high_in = centre + axis * half + ring * inner
    vertices = np.vstack([low, high, low_in, high_in])
    a, b, c = sides, 2 * sides, 3 * sides
    for k in range(sides):
        n = (k + 1) % sides
        # The inside of the ring faces the middle.
        faces.append([b + k, c + n, b + n])
        faces.append([b + k, c + k, c + n])
        # The two faces of the ring, between its outer and inner edges.
        faces.append([a + k, a + n, c + n])
        faces.append([a + k, c + n, c + k])
        faces.append([k, b + n, n])
        faces.append([k, b + k, b + n])
    return vertices, np.asarray(faces, dtype=np.int64)


def _furniture_pieces(kind, x, y, base, spin, uv, cfg, height=float("nan"),
                      size=float("nan"), lift=float("nan")):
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
        top = 2.2 if not np.isfinite(height) else max(0.4, height - 0.4)
        return [
            (_box(x, y, base + 0.2, 1.6, 1.6, 0.4, spin), stone),
            (_box(x, y, base + 0.4 + top / 2, 0.7, 0.7, top, spin + 0.6), stone),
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
    # Patches a scene file from before the atlas grew to sixteen lacks.
    black, red, white = (uv.get(n, metal) for n in ("black", "red", "white"))
    canvas, rattan, bronze = (uv.get(n, stone) for n in ("canvas", "rattan", "bronze"))
    water, terracotta, hedge = (uv.get(n, glass) for n in ("water", "terracotta", "hedge"))
    if kind == 14:  # bike rack, with the bikes parked in it
        stands = int(np.clip(size if np.isfinite(size) else 6, 2, 12))
        length = 0.6 * stands
        pieces = [(_box(x, y, base + 0.3, length, 0.05, 0.08, spin), metal)]
        for i in range(stands):
            sx, sy = _along(x, y, spin, -length / 2 + 0.3 + 0.6 * i)
            pieces.append((_box(sx, sy, base + 0.2, 0.04, 0.5, 0.4, spin), metal))
        # Seven in ten stands taken: a Dutch rack is never empty.
        for i in range(stands):
            if (i * 7) % 10 >= 7:
                continue
            bx, by = _along(x, y, spin, -length / 2 + 0.3 + 0.6 * i)
            pieces += _bicycle(bx, by, base, spin + np.pi / 2, black)
        return pieces
    if kind == 15:  # litter bin
        return [
            (_box(x, y, base + 0.45, 0.42, 0.42, 0.9, spin), black),
            (_box(x, y, base + 0.92, 0.48, 0.48, 0.05, spin), metal),
        ]
    if kind == 16:  # shop sign, flat on the wall above the shop front
        z = base + (lift if np.isfinite(lift) else 3.1)
        return [
            (_box(x, y, z, 1.9, 0.04, 0.55, spin), black),
            (_box(x, y, z, 1.8, 0.07, 0.45, spin), white),
        ]
    if kind == 17:  # sign or banner out from the wall on a bracket
        z = base + (lift if np.isfinite(lift) else 3.1)
        bx, by = _along(x, y, spin, -0.35)
        return [
            (_box(bx, by, z + 0.36, 0.8, 0.04, 0.04, spin), metal),
            (_box(x, y, z, 0.6, 0.04, 0.7, spin), canvas),
        ]
    if kind == 18:  # manhole cover, gully grating, valve lid
        side = size if np.isfinite(size) else 0.6
        return [(_box(x, y, base + 0.006, side, side * (0.7 if side < 0.5 else 1.0), 0.012, spin), metal)]
    if kind == 19:  # fountain: a basin with a column, or a drinking tap
        if np.isfinite(size) and size < 0.5:
            return [(_box(x, y, base + 0.5, 0.28, 0.28, 1.0, spin), metal)]
        return [
            (_box(x, y, base + 0.25, 2.6, 2.6, 0.5, spin), stone),
            (_box(x, y, base + 0.44, 2.3, 2.3, 0.04, spin), water),
            (_box(x, y, base + 1.0, 0.4, 0.4, 1.4, spin), stone),
            (_box(x, y, base + 1.7, 0.9, 0.9, 0.12, spin), stone),
        ]
    if kind == 20:  # planter with a shrub in it
        return [
            (_box(x, y, base + 0.3, 1.1, 1.1, 0.6, spin), terracotta),
            (_box(x, y, base + 0.95, 0.9, 0.9, 0.7, spin + 0.4), hedge),
        ]
    if kind == 21:  # post box on its post
        return [
            (_box(x, y, base + 0.5, 0.12, 0.12, 1.0, spin), metal),
            (_box(x, y, base + 1.2, 0.46, 0.34, 0.5, spin), red),
        ]
    if kind == 22:  # pole
        tall = height if np.isfinite(height) else 4.0
        return [(_box(x, y, base + tall / 2, 0.12, 0.12, tall, spin), metal)]
    if kind == 23:  # statue: a plinth and a figure on it, as tall as surveyed
        total = height if np.isfinite(height) else 3.2
        plinth = float(np.clip(0.38 * total, 0.5, 1.6))
        figure = max(total - plinth, 0.8)
        return [(_box(x, y, base + plinth / 2, 1.1, 1.1, plinth, spin), stone)] + _figure(
            x, y, base + plinth, figure, spin, bronze,
        )
    if kind == 24:  # terrace table and its chairs
        chairs = 4 if not np.isfinite(size) or size >= 3 else 2
        pieces = [
            (_box(x, y, base + 0.74, 0.7, 0.7, 0.04, spin), white),
            (_box(x, y, base + 0.37, 0.07, 0.07, 0.72, spin), black),
        ]
        sides = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)][:chairs]
        for da, dc in sides:
            cx, cy = _along(x, y, spin, 0.62 * da, 0.62 * dc)
            facing = spin + (0.0 if dc == 0 else np.pi / 2)
            pieces.append((_box(cx, cy, base + 0.45, 0.42, 0.42, 0.05, facing), rattan))
            pieces.append((_box(cx, cy, base + 0.22, 0.05, 0.05, 0.44, facing), black))
            rx, ry = _along(cx, cy, spin, 0.2 * da, 0.2 * dc)
            pieces.append((_box(rx, ry, base + 0.7, 0.05 if dc == 0 else 0.42,
                                0.42 if dc == 0 else 0.05, 0.5, spin), rattan))
        return pieces
    if kind == 25:  # parasol
        width = size if np.isfinite(size) else 2.6
        return [
            (_box(x, y, base + 1.2, 0.06, 0.06, 2.4, spin), metal),
            (_box(x, y, base + 2.3, width, width, 0.05, spin), canvas),
            (_box(x, y, base + 2.4, width * 0.62, width * 0.62, 0.14, spin), canvas),
            (_box(x, y, base + 2.5, width * 0.25, width * 0.25, 0.1, spin), canvas),
        ]
    if kind == 26:  # lantern on a bracket on the facade
        z = base + (lift if np.isfinite(lift) else 4.5)
        bx, by = _along(x, y, spin, -0.25)
        return [
            (_box(bx, by, z + 0.25, 0.5, 0.05, 0.05, spin), black),
            (_box(x, y, z, 0.22, 0.22, 0.38, spin), black),
            (_box(x, y, z - 0.02, 0.16, 0.16, 0.24, spin), white),
        ]
    # The BGT and NDW kinds the furniture stage adds (`furniture.KIND_CONTAINER`
    # and on): boxes laid out along `spin`, X along the street, +Y towards it.
    cos_s, sin_s = np.cos(spin), np.sin(spin)
    up = np.array([0.0, 0.0, 1.0])
    along = np.array([cos_s, sin_s, 0.0])
    across = np.array([-sin_s, cos_s, 0.0])

    def at(dx, dy):
        return x + dx * cos_s - dy * sin_s, y + dx * sin_s + dy * cos_s

    def box(dx, dy, z, sx, sy, sz, patch, turn=0.0):
        px, py = at(dx, dy)
        return (_box(px, py, base + z, sx, sy, sz, spin + turn), uv[patch])

    def post(dx, dy, z0, z1, radius, patch, sides=8):
        px, py = at(dx, dy)
        half = (z1 - z0) / 2.0
        return (
            _ring_solid(px, py, base + z0 + half, up, along, radius, half, sides),
            uv[patch],
        )

    def wheel(dx, dy, radius, patch):
        px, py = at(dx, dy)
        return (
            _ring_solid(px, py, base + radius, along, across, radius, 0.02, 6, 0.05),
            uv[patch],
        )

    if kind == 27:  # roll container: a box with a lid
        return [
            box(0.0, 0.0, 0.62, 1.37, 1.07, 1.0, "grey"),
            box(0.0, 0.04, 1.16, 1.4, 1.12, 0.08, "green"),
            box(0.0, 0.0, 0.06, 1.2, 0.9, 0.12, "black"),
        ]
    if kind == 28:  # camera: a pole, an arm, a white housing over the street
        return [
            post(0.0, 0.0, 0.0, 4.8, 0.06, "grey"),
            box(0.3, 0.0, 4.7, 0.6, 0.06, 0.06, "grey"),
            box(0.62, 0.0, 4.6, 0.34, 0.14, 0.15, "white"),
        ]
    if kind == 29:  # direction sign: two white blades on a post
        return [
            post(0.0, 0.0, 0.0, 2.6, 0.05, "grey"),
            box(0.65, 0.0, 2.35, 1.2, 0.05, 0.32, "white"),
            box(-0.55, 0.0, 1.95, 1.0, 0.05, 0.3, "white"),
        ]
    if kind == 30:  # billboard: a lit panel on a foot
        return [
            box(0.0, 0.0, 0.15, 1.4, 0.32, 0.3, "grey"),
            box(0.0, 0.0, 1.3, 1.3, 0.25, 2.0, "white"),
            box(0.0, 0.0, 2.33, 1.36, 0.3, 0.06, "grey"),
        ]
    if kind == 31:  # information board: a board on two posts
        return [
            box(-0.55, 0.0, 0.9, 0.08, 0.08, 1.8, "wood"),
            box(0.55, 0.0, 0.9, 0.08, 0.08, 1.8, "wood"),
            box(0.0, 0.0, 1.45, 1.2, 0.05, 0.8, "green"),
        ]
    if kind == 32:  # parking meter: a grey pillar with a blue head
        return [
            box(0.0, 0.0, 0.75, 0.38, 0.3, 1.5, "grey"),
            box(0.0, 0.02, 1.55, 0.42, 0.34, 0.12, "blue"),
            box(0.0, 0.16, 1.2, 0.22, 0.02, 0.18, "black"),
        ]
    if kind == 33:  # public toilet: a green drum under a cap
        return [
            post(0.0, 0.0, 0.0, 2.1, 0.9, "green", 10),
            post(0.0, 0.0, 2.1, 2.25, 1.0, "green", 10),
        ]
    if kind == 34:  # bicycle locker: a long box with a rounded back
        return [
            box(0.0, 0.0, 0.65, 2.0, 1.2, 1.3, "grey"),
            box(0.0, 0.0, 1.36, 1.9, 0.9, 0.12, "grey"),
        ]
    if kind == 35:  # mooring bollard: short, wide, cast iron
        return [
            post(0.0, 0.0, 0.0, 0.5, 0.14, "black"),
            post(0.0, 0.0, 0.5, 0.6, 0.19, "black"),
        ]
    if kind == 36:  # hectometre post: a white post and a green plate
        return [
            box(0.0, 0.0, 0.55, 0.08, 0.08, 1.1, "white"),
            box(0.0, 0.0, 1.2, 0.3, 0.04, 0.35, "green"),
        ]
    if kind == 37:  # charging point: pillars, one for every two connectors
        pillars = int(min(4, max(1, np.ceil(float((size if np.isfinite(size) and size > 0 else 0) or 2) / 2.0))))
        out = []
        for k in range(pillars):
            dx = (k - (pillars - 1) / 2.0) * 1.4
            out += [
                box(dx, 0.0, 0.65, 0.4, 0.25, 1.3, "white"),
                box(dx, 0.0, 1.33, 0.42, 0.27, 0.06, "green"),
                box(dx, 0.13, 1.0, 0.24, 0.02, 0.2, "black"),
            ]
        return out
    if kind == 38:  # bus stop: a pole with its sign, the timetable below
        return [
            post(0.0, 0.0, 0.0, 2.9, 0.05, "grey"),
            box(0.25, 0.0, 2.55, 0.5, 0.04, 0.55, "white"),
            box(0.25, 0.0, 2.88, 0.5, 0.045, 0.1, "blue"),
            box(0.0, 0.06, 1.4, 0.35, 0.06, 0.5, "white"),
        ]
    # Anything unmapped would be a guess. Drawing nothing is the honest answer.
    return []


def _name_uv(vertices, faces, cell):
    """UVs for a pair of `_box` triangles, one face of a board, into the
    name's `cell` (u0, v0, u1, v1): upright, and read from in front."""
    corners = vertices[faces]
    normal = np.cross(corners[0, 1] - corners[0, 0], corners[0, 2] - corners[0, 0])
    right = np.cross(-normal, (0.0, 0.0, 1.0))  # a reader's right, facing it
    across = corners @ (right / np.linalg.norm(right))
    up = corners[:, :, 2]
    u = (across - across.min()) / max(np.ptp(across), 1e-9)
    v = (up - up.min()) / max(np.ptp(up), 1e-9)
    u0, v0, u1, v1 = cell
    return np.stack([u0 + u * (u1 - u0), v0 + v * (v1 - v0)], axis=-1).reshape(-1, 2)


def build_furniture(scene: dict, work_dir: Path, material):
    """Street furniture as small groups of boxes, one shape per BGT type.

    Every piece shares one material and one atlas, so a couple of thousand
    objects cost one draw call rather than a couple of thousand. A shop sign
    with a name (`name_uv`) wears it on its board's faces (`NAME_FACES`), on
    the names' material, which the buildings made (`src/shop_names.py`).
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
    # Which way each piece faces, where the street says; NaN where it does
    # not, and the dice decide. An older furniture.npz has neither array.
    spins = data["spin"] if "spin" in data.files else np.full(len(xy), np.nan)
    sizes = data["size"] if "size" in data.files else np.zeros(len(xy))
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    cfg = scene.get("furniture", {})

    def column(name):
        if name in data.files and len(data[name]) == len(xy):
            return np.asarray(data[name], dtype=np.float64)
        return np.full(len(xy), np.nan)

    spins, heights, sizes, lifts = column("spin"), column("height_m"), column("size"), column("z_m")
    names = np.full((len(xy), 4), np.nan)
    if "name_uv" in data.files and data["name_uv"].shape == names.shape:
        names = np.asarray(data["name_uv"], dtype=np.float64)
    named = np.isfinite(names).all(axis=1) & np.isin(kinds, list(NAME_FACES))
    names_material = None
    if named.any():
        names_material = bpy.data.materials.get(str((scene.get("shop_names") or {}).get("material") or ""))
        named &= names_material is not None

    # Where each material sits in the atlas, from the scene file rather than
    # duplicated here. Falls back to the built-in table so an older
    # scene.json still renders.
    table = cfg.get("atlas_uv") or {}
    uv = {
        name: np.asarray(table.get(name, default), dtype=np.float64)
        for name, default in (
            # V from the bottom of the image: the first row is written at
            # the top. See `furniture_uv`.
            ("metal", (0.1, 0.9)), ("wood", (0.3, 0.9)),
            ("brick", (0.5, 0.9)), ("concrete", (0.7, 0.9)),
            ("hedge", (0.9, 0.9)), ("paint", (0.1, 0.7)),
            ("stone", (0.3, 0.7)), ("glass", (0.5, 0.7)),
            ("bronze", (0.7, 0.7)), ("canvas", (0.9, 0.7)),
            ("rattan", (0.1, 0.5)), ("terracotta", (0.3, 0.5)),
            ("red", (0.5, 0.5)), ("white", (0.7, 0.5)),
            ("black", (0.9, 0.5)), ("water", (0.1, 0.3)),
            ("green", (0.3, 0.3)), ("blue", (0.5, 0.3)),
            ("yellow", (0.7, 0.3)), ("grey", (0.9, 0.3)),
            ("orange", (0.1, 0.1)),
        )
    }
    # A patch the scene names and this table does not.
    for name, value in table.items():
        uv.setdefault(name, np.asarray(value, dtype=np.float64))
    # An atlas from before the colour patches: stand the nearest old patch in.
    for name, stand_in in (
        ("black", "metal"), ("white", "glass"), ("red", "brick"), ("green", "hedge"),
        ("blue", "glass"), ("yellow", "wood"), ("grey", "concrete"), ("orange", "brick"),
    ):
        if table and name not in table:
            uv[name] = uv[stand_in]

    # One object per group, so a designer can hide the summer terraces or
    # the signs on the facades in one click; one material for all of them.
    furniture_groups = {24: "Terraces", 25: "Terraces", 16: "FacadeDetail",
                        17: "FacadeDetail", 26: "FacadeDetail"}
    groups: dict[str, dict] = {}
    rng = np.random.default_rng(808)
    drawn = 0

    for index in range(len(xy)):
        x = float(xy[index, 0]) - origin_x
        y = float(xy[index, 1]) - origin_y
        base = float(ground[index]) - z_offset
        kind = int(kinds[index])
        # Drawn for every object, so an object with a direction of its own
        # leaves every other's spin as it was.
        spin = float(rng.random()) * np.pi
        if np.isfinite(spins[index]):
            spin = float(spins[index])

        pieces = _furniture_pieces(
            kind, x, y, base, spin, uv, cfg,
            height=float(heights[index]), size=float(sizes[index]), lift=float(lifts[index]),
        )
        if pieces:
            drawn += 1
        group = groups.setdefault(
            furniture_groups.get(kind, "StreetFurniture"),
            {"vertices": [], "faces": [], "uvs": [], "slots": [], "offset": 0},
        )
        for k, ((piece_verts, piece_faces), uv_patch) in enumerate(pieces):
            uvs = np.tile(uv_patch, (len(piece_faces) * 3, 1))
            slots = np.zeros(len(piece_faces))
            if named[index] and k == len(pieces) - 1:
                for pair in NAME_FACES[kind]:
                    loops = (np.asarray(pair)[:, None] * 3 + np.arange(3)).reshape(-1)
                    uvs[loops] = _name_uv(piece_verts, piece_faces[list(pair)], names[index])
                    slots[list(pair)] = 1
            group["vertices"].append(piece_verts)
            group["faces"].append(piece_faces + group["offset"])
            group["uvs"].append(uvs)
            group["slots"].append(slots)
            group["offset"] += len(piece_verts)

    made = []
    for name, group in groups.items():
        if not group["vertices"]:
            continue
        all_faces = np.vstack(group["faces"])
        n_triangles = len(all_faces)
        slots = np.concatenate(group["slots"])
        made.append(build_mesh_object(
            name,
            np.vstack(group["vertices"]),
            all_faces.reshape(-1),
            np.arange(0, n_triangles * 3, 3),
            np.full(n_triangles, 3),
            np.vstack(group["uvs"]),
            slots,
            [material, names_material] if slots.any() else [material],
            shade_smooth=False,
        ))
        log(f"street furniture: {name}, {n_triangles} triangles")
    if not made:
        log("street furniture: nothing of a drawable type")
        return None
    log(f"street furniture: {drawn} of {len(xy)} objects drawn")
    return made[0]
