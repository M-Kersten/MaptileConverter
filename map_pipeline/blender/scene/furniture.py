"""Street furniture: lamp posts, benches, bins and the rest, on one atlas.

Most kinds are the kit's models (assets/kit, packed by src/kit_models.py into
kit_models.npz); the kinds nobody has modelled yet are drawn as boxes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scene.common import build_mesh_object, log
from scene.kit_models import SWAP_CANVAS, SWAP_FRAME, box_part, load_models, place

# The bicycle's front axle (blender/kit/street.py build_bicycle): where it sits
# in a rack's stand (the rack's kit_stands), and its wheelbase.
BIKE_FRONT_AXLE = np.array([0.57, 0.0, 0.355])
BIKE_WHEELBASE_M = 1.14
# A terrace table's chairs, from its centre (blender/kit/terrace.py CHAIR_RING_M).
CHAIR_RING_M = 0.55
# A memorial this tall or taller is the obelisk; lower, the slab.
OBELISK_FROM_M = 3.5

# The models each kind needs; a kind is drawn from them or not at all.
MODELLED = {
    0: ("lamppost",), 1: ("bollard",), 2: ("bench",), 5: ("bus_shelter",),
    8: ("memorial_slab", "memorial_obelisk"), 11: ("cabinet",), 12: ("waste_point",),
    13: ("catenary_mast",), 14: ("bike_rack", "bicycle"), 15: ("bin",),
    20: ("terrace_planter",), 21: ("post_box",), 22: ("sign_pole",),
    23: ("statue_plinth", "statue_figure", "statue_pedestal", "statue_bust"),
    24: ("terrace_table", "terrace_chair"), 25: ("terrace_parasol",),
    32: ("parking_meter",), 35: ("bollard",), 37: ("charger",), 38: ("bus_stop",),
    39: ("terrace_planter",),
}


def _dice(x, y, salt=0):
    """A generator seeded by the spot, so a piece's choices survive a rerun
    and do not shift when another piece is added."""
    return np.random.default_rng([int(round(x * 10)) & 0xFFFFFFFF,
                                  int(round(y * 10)) & 0xFFFFFFFF, salt])


def _model_parts(kind, x, y, base, spin, uv, cfg, models, height=float("nan"),
                 size=float("nan")):
    """The kit's models one piece of furniture is drawn with, placed.

    X along `spin`, +Y (the front) towards the street, as the kit is
    modelled. Poles stretch in their stretch zone, so a head keeps its size.
    """
    def put(model, dx=0.0, dy=0.0, dz=0.0, turn=0.0, scale=1.0, pitch=0.0, swaps=None):
        if isinstance(model, str):
            model = models[model]
        px, py = _along(x, y, spin, dx, dy)
        return place(model, px, py, base + dz, spin + turn, uv, scale, pitch, swaps)

    def tall(name, height_m):
        return models[name].stretched_z(height_m)

    if kind == 0:  # lamppost; the model is the config's default, 5 m
        lamp = models["lamppost"]
        return [put(lamp.stretched_z(lamp.height + float(cfg.get("lamp_height_m", 5.0)) - 5.0))]
    if kind == 1:
        return [put(tall("bollard", float(cfg.get("bollard_height_m", 0.9))))]
    if kind == 2:  # bench, the model 1.8 m long
        return [put("bench", scale=(float(cfg.get("bench_length_m", 1.8)) / 1.8, 1.0, 1.0))]
    if kind == 8:  # memorial: the obelisk if tall, the slab if low, else the dice
        dice = _dice(x, y, 8).random()
        if np.isfinite(height):
            obelisk = height >= OBELISK_FROM_M
        else:
            obelisk = dice < 0.5
        if obelisk:
            return [put(tall("memorial_obelisk", height) if np.isfinite(height) else "memorial_obelisk")]
        return [put("memorial_slab")]
    if kind == 13:  # catenary mast; the model is the config's default, 7.5 m
        mast = models["catenary_mast"]
        return [put(mast.stretched_z(mast.height + float(cfg.get("catenary_height_m", 7.5)) - 7.5))]
    if kind == 14:  # bike rack, its module repeated, with the bikes parked in it
        rack = models["bike_rack"]
        module = float(rack.extras.get("kit_module_m", 1.2))
        spots = np.asarray(rack.extras.get("kit_stands", [0.0, 0.0, 0.355]), dtype=np.float64)
        spots = spots.reshape(-1, 3)
        stands = int(np.clip(size if np.isfinite(size) else 6, 2, 12))
        modules = int(np.ceil(stands / len(spots)))
        parts, dice = [], _dice(x, y, 14)
        for m in range(modules):
            dx = (m - (modules - 1) / 2.0) * module
            parts.append(put(rack, dx))
            for k, (sx, sy, sz) in enumerate(spots):
                i = m * len(spots) + k
                # Seven in ten stands taken: a Dutch rack is never empty.
                if i >= stands or (i * 7) % 10 >= 7:
                    continue
                # Front wheel in the stand, the bike out on the -Y side; a high
                # stand tips it back onto its rear wheel.
                pitch = float(np.arcsin(np.clip((sz - BIKE_FRONT_AXLE[2]) / BIKE_WHEELBASE_M, -1, 1)))
                c, s = np.cos(pitch), np.sin(pitch)
                fx, fz = c * BIKE_FRONT_AXLE[0] - s * BIKE_FRONT_AXLE[2], s * BIKE_FRONT_AXLE[0] + c * BIKE_FRONT_AXLE[2]
                frame = SWAP_FRAME[int(dice.integers(len(SWAP_FRAME)))]
                parts.append(put("bicycle", dx + sx, sy - fx, sz - fz, np.pi / 2, pitch=pitch,
                                 swaps={"swap_frame": frame}))
        return parts
    if kind == 22:  # pole: the sign pole, as tall as surveyed
        return [put(tall("sign_pole", height if np.isfinite(height) else 4.0))]
    if kind == 23:  # statue: a bust on its pedestal, or a figure on a plinth
        if np.isfinite(size) and size == 1.0:
            bust = models["statue_bust"]
            top = float(np.clip((height if np.isfinite(height) else 2.0) - bust.height, 0.9, 1.8))
            return [put(tall("statue_pedestal", top)), put(bust, dz=top)]
        total = height if np.isfinite(height) else 3.2
        plinth = float(np.clip(0.38 * total, 0.5, 1.6))
        figure = models["statue_figure"]
        scale = max(total - plinth, 0.8) / figure.height
        return [put(tall("statue_plinth", plinth)), put(figure, dz=plinth, scale=scale)]
    if kind == 24:  # terrace table and its chairs, turned to it give or take 10 degrees
        chairs = 4 if not np.isfinite(size) or size >= 3 else 2
        dice = _dice(x, y, 24)
        parts = [put("terrace_table")]
        for dx, dy in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)][:chairs]:
            turn = np.arctan2(dx, -dy) + np.radians(dice.uniform(-10.0, 10.0))
            parts.append(put("terrace_chair", CHAIR_RING_M * dx, CHAIR_RING_M * dy, turn=turn))
        return parts
    if kind == 25:  # parasol, its canvas one colour per cafe (20 m round)
        width = size if np.isfinite(size) and size > 0 else 2.6
        canvas = SWAP_CANVAS[int(_dice(round(x / 20.0), round(y / 20.0), 25).integers(len(SWAP_CANVAS)))]
        return [put("terrace_parasol", scale=(width / 2.6, width / 2.6, 1.0),
                    swaps={"swap_canvas": canvas})]
    if kind == 35:  # mooring bollard: the street bollard, squat and wide
        return [put("bollard", scale=(2.4, 2.4, 0.6 / models["bollard"].height))]
    if kind == 37:  # charging point: a pillar for every two connectors
        pillars = int(min(4, max(1, np.ceil(float((size if np.isfinite(size) and size > 0 else 0) or 2) / 2.0))))
        return [put("charger", (k - (pillars - 1) / 2.0) * 1.4) for k in range(pillars)]
    # The rest stand as modelled: a terrace's planter (39) with its length
    # out from the wall, as src/terraces.py turns it.
    return [put(MODELLED[kind][0])]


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


def _along(x, y, spin, a, c=0.0):
    """The point `a` along `spin` and `c` across it from (x, y)."""
    return (x + a * np.cos(spin) - c * np.sin(spin), y + a * np.sin(spin) + c * np.cos(spin))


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
    """The boxes a kind with no model yet is drawn as (`_model_parts` has the rest).

    A proxy, not a model: three or four boxes that read correctly at the
    distance anyone will see them from. What matters is the silhouette -- a
    flagpole is tall and thin with something at the top -- because that is
    all the eye gets at street scale.
    """
    metal, wood = uv["metal"], uv["wood"]
    stone, glass, paint = uv["stone"], uv["glass"], uv["paint"]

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
    # Patches a scene file from before the atlas grew to sixteen lacks.
    black, white = (uv.get(n, metal) for n in ("black", "white"))
    water = uv.get("water", glass)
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
    if kind == 36:  # hectometre post: a white post and a green plate
        return [
            box(0.0, 0.0, 0.55, 0.08, 0.08, 1.1, "white"),
            box(0.0, 0.0, 1.2, 0.3, 0.04, 0.35, "green"),
        ]
    # Anything unmapped would be a guess. Drawing nothing is the honest answer.
    return []


def build_furniture(scene: dict, work_dir: Path, material):
    """Street furniture: the kit's models, and boxes for the kinds without one.

    Every piece shares one material and one atlas, so a couple of thousand
    objects cost one draw call rather than a couple of thousand. The models
    keep their own normals, so a pole is round and a box is still a box.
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
    # the lanterns on the facades in one click; one material for all of them.
    furniture_groups = {24: "Terraces", 25: "Terraces", 39: "Terraces", 26: "FacadeDetail"}
    groups: dict[str, dict] = {}
    rng = np.random.default_rng(808)
    drawn = 0
    models_file = cfg.get("models")
    models = load_models(work_dir / models_file) if models_file else {}
    unmodelled: dict[int, int] = {}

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

        if kind in MODELLED:
            if all(name in models for name in MODELLED[kind]):
                parts = _model_parts(
                    kind, x, y, base, spin, uv, cfg, models,
                    height=float(heights[index]), size=float(sizes[index]),
                )
            else:
                parts = []
                unmodelled[kind] = unmodelled.get(kind, 0) + 1
        else:
            parts = [box_part(*piece, patch) for piece, patch in _furniture_pieces(
                kind, x, y, base, spin, uv, cfg,
                height=float(heights[index]), size=float(sizes[index]), lift=float(lifts[index]),
            )]
        if parts:
            drawn += 1
        group = groups.setdefault(
            furniture_groups.get(kind, "StreetFurniture"),
            {"vertices": [], "faces": [], "uvs": [], "normals": [], "offset": 0},
        )
        for part in parts:
            group["vertices"].append(part.vertices)
            group["faces"].append(part.faces + group["offset"])
            group["uvs"].append(np.repeat(part.face_uv, 3, axis=0))
            group["normals"].append(part.normals[part.faces].reshape(-1, 3))
            group["offset"] += len(part.vertices)

    made = []
    for name, group in groups.items():
        if not group["vertices"]:
            continue
        all_faces = np.vstack(group["faces"])
        n_triangles = len(all_faces)
        made.append(build_mesh_object(
            name,
            np.vstack(group["vertices"]),
            all_faces.reshape(-1),
            np.arange(0, n_triangles * 3, 3),
            np.full(n_triangles, 3),
            np.vstack(group["uvs"]),
            np.zeros(n_triangles),
            [material],
            shade_smooth=True,
            normals=np.vstack(group["normals"]),
        ))
        log(f"street furniture: {name}, {n_triangles} triangles")
    if unmodelled:
        log(f"street furniture: no model for {sum(unmodelled.values())} objects of kinds "
            f"{sorted(unmodelled)} (is {models_file or 'kit_models.npz'} missing?); not drawn")
    if not made:
        log("street furniture: nothing of a drawable type")
        return None
    log(f"street furniture: {drawn} of {len(xy)} objects drawn")
    return made[0]
