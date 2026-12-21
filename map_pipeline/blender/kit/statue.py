"""Statues and memorials: a bronze figure on a stone plinth, a bust on a
pedestal, and two memorials, picked per spot.

The figure and the bust face +Y. The reader stands the figure on the plinth's
top (kit_top_m, after the plinth's shaft is stretched to its height) and
scales it evenly to the rest of the statue's measured height.
"""
import math

import bpy
from mathutils import Vector

from kit.lib import Kit, round_sec

BRONZE, STONE = "bronze", "stone"
Q = math.sqrt(2.0)          # a 4-sided lathe's radius for a square's half width


def _ell(z, rx, ry, cy=0.0, n=16):
    """An elliptic ring at height z, counter-clockwise seen from above."""
    return [(rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n), z)
            for i in range(n)]


# The head's rings above the neck's top: (dz, half width, half depth, forward).
HEAD = [(-0.005, 0.060, 0.070, 0.010), (0.030, 0.075, 0.085, 0.015),
        (0.075, 0.082, 0.095, 0.012), (0.115, 0.085, 0.100, 0.005),
        (0.155, 0.085, 0.098, 0.000), (0.200, 0.070, 0.080, -0.005),
        (0.225, 0.035, 0.040, -0.010)]


def _head(k, z0):
    """Neck from z0, a head on it with a nose, the face +Y. 0.31 m tall."""
    k.loft([_ell(z0, 0.06, 0.06, 0.0, 10), _ell(z0 + 0.09, 0.055, 0.055, 0.0, 10)],
           BRONZE, smooth=70.0)
    hz = z0 + 0.085
    k.loft([_ell(hz + dz, rx, ry, cy, 12) for dz, rx, ry, cy in HEAD], BRONZE,
           smooth=70.0, cap0=True, cap1=True)
    k.prism([(0.097, hz + 0.078), (0.118, hz + 0.082), (0.1, hz + 0.122)], "x",
            -0.013, 0.013, BRONZE)
    for s in (-1, 1):               # ears, flat against the head
        k.taper([(s * 0.083, -0.005, hz + 0.08), (s * 0.088, -0.01, hz + 0.11),
                 (s * 0.084, -0.012, hz + 0.14)], [0.012, 0.022, 0.012], 4, BRONZE,
                up=(1, 0, 0), squash=0.35, smooth=50.0, cap0=True, cap1=True)


def _collar(k, z0, lapel_top, lapel_mid, lapel_bottom):
    """A standing collar round the neck's foot, and the coat's two lapels."""
    k.loft([_ell(z0 - 0.035, 0.105, 0.095, 0.0, 12), _ell(z0 + 0.035, 0.085, 0.08, 0.0, 12)],
           BRONZE, smooth=70.0)
    for s in (-1, 1):
        # A thin V: the two meet at the bottom, against the chest.
        path = [(s * x, y, z) for x, y, z in (lapel_bottom, lapel_mid, lapel_top)]
        k.taper(path, [0.006, 0.026, 0.03], 4, BRONZE, up=(0, 1, 0), squash=0.18,
                smooth=50.0, cap0=True, cap1=True)


def build_statue_figure():
    """A man in a frock coat to the knees, bare-headed, the left hand on his
    lapel and the right arm out forward as if he speaks. 1.81 m, bronze."""
    k = Kit("statue_figure")
    # Trousers below the coat, the left foot a little forward, and shoes.
    for x, fy, ty in ((-0.1, 0.05, 0.0), (0.1, -0.03, 0.0)):
        k.taper([(x, fy, 0.07), (x, (fy + ty) / 2, 0.35), (x, ty, 0.62)],
                [0.055, 0.065, 0.075], 10, BRONZE)
        k.taper([(x, fy - 0.06, 0.031), (x, fy + 0.04, 0.0325), (x, fy + 0.14, 0.022)],
                [0.048, 0.05, 0.034], 6, BRONZE, squash=0.75, turn=0.0,
                smooth=50.0, cap0=True, cap1=True)
    # The coat: flared hem, waist, chest, round shoulders; closed at both ends.
    coat = [(0.55, 0.25, 0.21, -0.01), (0.70, 0.23, 0.18, -0.005), (0.95, 0.195, 0.145, 0.0),
            (1.06, 0.175, 0.13, 0.005), (1.27, 0.195, 0.14, 0.012), (1.41, 0.215, 0.125, 0.0),
            (1.47, 0.16, 0.10, 0.0), (1.51, 0.075, 0.07, 0.0)]
    k.loft([_ell(z, rx, ry, cy, 20) for z, rx, ry, cy in coat], BRONZE, smooth=70.0,
           cap0=True, cap1=True)
    _collar(k, 1.50, (0.08, 0.108, 1.44), (0.06, 0.152, 1.28), (0.012, 0.141, 1.10))
    # Right arm out forward, the hand flat; left hand flat on the chest.
    k.taper([(0.19, 0.0, 1.40), (0.27, 0.13, 1.20), (0.31, 0.40, 1.27)],
            [0.068, 0.057, 0.048], 10, BRONZE)
    k.taper([(0.31, 0.40, 1.27), (0.322, 0.48, 1.27), (0.335, 0.58, 1.255)],
            [0.032, 0.042, 0.022], 6, BRONZE, squash=0.42, cap1=True)
    k.taper([(-0.19, 0.0, 1.40), (-0.27, 0.02, 1.14), (-0.15, 0.15, 1.21)],
            [0.068, 0.057, 0.048], 10, BRONZE)
    k.taper([(-0.15, 0.15, 1.21), (-0.095, 0.155, 1.26), (-0.045, 0.158, 1.305)],
            [0.032, 0.042, 0.024], 6, BRONZE, up=(0, 1, 0), squash=0.42, cap1=True)
    _head(k, 1.50)
    return k.finish(1200)


def _plinth(k, profile, plaque, budget, stretch):
    """A square stone plinth from a (z, half width) profile, a bronze plaque
    on its front (+Y). kit_top_m is where the figure stands."""
    k.lathe([(z, h * Q) for z, h in profile], 4, STONE, smooth=30.0)
    x, z0, z1, y = plaque
    k.panel([(-x, y, z0), (x, y, z0), (x, y, z1), (-x, y, z1)], BRONZE, (0, 1, 0))
    return k.finish(budget, stretch_z=stretch, extra={"kit_top_m": float(profile[-1][0])})


def build_statue_plinth():
    """1.1 m square: a foot, a shaft that stretches, a moulded cap. 1.15 m."""
    return _plinth(Kit("statue_plinth"),
                   [(0.0, 0.62), (0.12, 0.62), (0.12, 0.55), (1.0, 0.55), (1.05, 0.6),
                    (1.12, 0.6), (1.15, 0.57)],
                   (0.28, 0.45, 0.75, 0.555), 100, (0.2, 0.95))


def build_statue_pedestal():
    """The bust's pedestal: the plinth, tall and narrow. 1.33 m."""
    return _plinth(Kit("statue_pedestal"),
                   [(0.0, 0.3), (0.1, 0.3), (0.1, 0.22), (1.18, 0.22), (1.22, 0.27),
                    (1.3, 0.27), (1.33, 0.25)],
                   (0.14, 0.7, 0.9, 0.225), 100, (0.2, 1.1))


def build_statue_bust():
    """Head and shoulders on a round socle, the face +Y. 0.7 m, bronze."""
    k = Kit("statue_bust")
    k.lathe([(0.0, 0.13), (0.03, 0.13), (0.05, 0.09), (0.1, 0.07)], 12, BRONZE,
            cap_top=False, smooth=50.0)
    chest = [(0.1, 0.17, 0.1, 0.0), (0.2, 0.21, 0.12, 0.005), (0.3, 0.22, 0.12, 0.0),
             (0.36, 0.16, 0.095, 0.0), (0.4, 0.075, 0.07, 0.0)]
    k.loft([_ell(z, rx, ry, cy, 16) for z, rx, ry, cy in chest], BRONZE, smooth=70.0,
           cap0=True, cap1=True)
    _collar(k, 0.39, (0.08, 0.092, 0.35), (0.06, 0.121, 0.27), (0.012, 0.116, 0.15))
    _head(k, 0.39)
    return k.finish(600)


def build_memorial_slab():
    """Two steps, a base block, an upright slab with an arched top and a
    bronze plaque (+Y), a ledge with a wreath. 2.4 m."""
    k = Kit("memorial_slab")
    k.box((0, 0, 0.0), (2.6, 1.8, 0.15), STONE, skip=("bottom",))
    k.box((0, 0, 0.15), (2.0, 1.3, 0.15), STONE, skip=("bottom",))
    k.box((0, 0, 0.3), (1.7, 0.7, 0.3), STONE, skip=("bottom",))
    arch = [(0.7 * math.cos(math.radians(a)), 2.0 + 0.4 * math.sin(math.radians(a)))
            for a in range(0, 181, 30)]
    k.prism([(-0.7, 0.6), (0.7, 0.6)] + arch, "y", -0.16, 0.16, STONE, smooth=40.0)
    k.panel([(-0.45, 0.165, 1.0), (0.45, 0.165, 1.0), (0.45, 0.165, 1.7), (-0.45, 0.165, 1.7)],
            BRONZE, (0, 1, 0))
    k.box((0, 0.62, 0.15), (1.0, 0.5, 0.27), STONE, skip=("bottom",))
    k.torus((0, 0.62, 0.46), (1, 0, 0), (0, 1, 0), 0.19, round_sec(0.045, 4), 10, "hedge")
    return k.finish(300)


def build_memorial_obelisk():
    """A naald: two steps, a block with a cornice and a plaque (+Y), a tapering
    shaft with a pointed top, four posts with chains. 5.5 m; the shaft stretches."""
    k = Kit("memorial_obelisk")
    k.box((0, 0, 0.0), (2.4, 2.4, 0.15), STONE, skip=("bottom",))
    k.box((0, 0, 0.15), (1.8, 1.8, 0.15), STONE, skip=("bottom",))
    k.lathe([(z, h * Q) for z, h in ((0.3, 0.65), (0.4, 0.65), (0.4, 0.55), (1.3, 0.55),
                                     (1.36, 0.62), (1.45, 0.62), (1.48, 0.58))],
            4, STONE, smooth=30.0)
    k.panel([(-0.35, 0.555, 0.65), (0.35, 0.555, 0.65), (0.35, 0.555, 1.1), (-0.35, 0.555, 1.1)],
            BRONZE, (0, 1, 0))
    top = 5.2
    shaft = k.loft([[(x * h, y * h, z) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                    for z, h in ((1.48, 0.32), (top, 0.2))], STONE, smooth=0.0)
    base = [v for f in shaft for v in f.verts if abs(v.co.z - top) < 1e-6]
    ring = sorted(set(base), key=lambda v: math.atan2(v.co.y, v.co.x))
    apex = k.bm.verts.new(Vector((0.0, 0.0, top + 0.3)))
    k._done([k._face((ring[i], ring[(i + 1) % 4], apex), STONE, 0.0) for i in range(4)])
    posts = [(sx * 1.05, sy * 1.05) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for x, y in posts:
        k.lathe([(0.15, 0.05), (0.8, 0.05), (0.88, 0.02)], 6, STONE, center=(x, y), smooth=50.0)
    for (x0, y0), (x1, y1) in zip(posts, posts[1:] + posts[:1]):
        k.sweep([(x0, y0, 0.74), ((x0 + x1) / 2, (y0 + y1) / 2, 0.56), (x1, y1, 0.74)],
                round_sec(0.012, 3), "black", smooth=70.0, caps=False)
    return k.finish(300, stretch_z=(1.6, 5.0))


BUILDERS = {
    "statue_figure": build_statue_figure,
    "statue_plinth": build_statue_plinth,
    "statue_pedestal": build_statue_pedestal,
    "statue_bust": build_statue_bust,
    "memorial_slab": build_memorial_slab,
    "memorial_obelisk": build_memorial_obelisk,
}


def demo():
    """The statues in a scene of their own, set up the way the reader will:
    a 3 m statue (plinth 1.15, figure scaled to 1.85), a bust on its
    pedestal, the two memorials. Instances, so a rebuild shows at once."""
    scene = bpy.data.scenes.get("statue_demo") or bpy.data.scenes.new("statue_demo")
    for o in list(scene.collection.objects):
        bpy.data.objects.remove(o)
    scene.world = bpy.data.worlds.get("World")

    def put(name, x, z=0.0, scale=1.0):
        e = bpy.data.objects.new("show_" + name, None)
        e.instance_type = "COLLECTION"
        e.instance_collection = bpy.data.collections[name]
        e.location = (x, 0.0, z)
        e.scale = (scale,) * 3
        scene.collection.objects.link(e)

    plinth_top = bpy.data.objects["statue_plinth"]["kit_top_m"]
    put("statue_plinth", 0.0)
    put("statue_figure", 0.0, plinth_top, 1.85 / bpy.data.objects["statue_figure"].dimensions.z)
    put("statue_pedestal", 2.6)
    put("statue_bust", 2.6, bpy.data.objects["statue_pedestal"]["kit_top_m"])
    put("memorial_slab", 5.6)
    put("memorial_obelisk", 9.2)

    cam = bpy.data.objects.new("statue_cam", bpy.data.cameras.new("statue_cam"))
    cam.data.lens = 35
    cam.location = (4.6, 13.0, 3.2)
    cam.rotation_euler = (Vector((4.6, 0.0, 2.0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam)
    scene.camera = cam
    sun = bpy.data.objects.new("statue_sun", bpy.data.lights.new("statue_sun", "SUN"))
    sun.data.energy = 3.5
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(150))
    scene.collection.objects.link(sun)
    return scene
