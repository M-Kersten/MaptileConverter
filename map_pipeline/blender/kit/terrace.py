"""The terrace set: chair, table, parasol, planter.

Separate pieces; the reader sets 2 or 4 chairs round each table, each chair's
+Y (its front) turned to the table. The parasol's canopy is swap_canvas, a
colour per café.
"""
import math
import random

import bpy
from mathutils import Vector

from kit.lib import Kit, chamfer_rect, rect_sec


def _square(r, z):
    """A square ring, counter-clockwise seen from above."""
    return [(-r, -r, z), (r, -r, z), (r, r, z), (-r, r, z)]


def _rect(a, b, z):
    return [(-a, -b, z), (a, -b, z), (a, b, z), (-a, b, z)]


def build_terrace_chair():
    """Rattan bistro chair: woven seat, curved back band, black legs. Front +Y."""
    k = Kit("terrace_chair")
    S = 0.46                                          # seat top
    k.loft([chamfer_rect(0.215, 0.2, 0.07, z) for z in (S - 0.045, S)], "rattan",
           smooth=50.0, cap0=True, cap1=True)
    for sx in (-1.0, 1.0):
        k.bar((sx * 0.17, 0.15, S - 0.045), (sx * 0.19, 0.19, 0.0), 0.025, 0.025, "black", caps=False)
    # The back band wraps round the back (-Y); the rear legs run up into its ends.
    B, BH = 0.73, 0.14
    band = [(0.215 * math.cos(math.radians(a)), -0.02 + 0.2 * math.sin(math.radians(a)), B)
            for a in (200 + 28 * i for i in range(6))]
    k.sweep(band, rect_sec(0.022, BH), "rattan", smooth=60.0, caps=True)
    for p in (band[0], band[-1]):
        k.bar((p[0], -0.25, 0.0), (p[0], p[1], B + BH / 2), 0.025, 0.025, "black", caps=False)
    for sx in (-1.0, 1.0):                            # two spindles, seat to band
        k.tube((sx * 0.0735, -0.19, S - 0.01), (sx * 0.0735, -0.205, B - BH / 2 + 0.005),
               0.012, 3, "rattan", caps=False)
    return k.finish(120)


def build_terrace_table():
    """Round bistro table: 0.6 m white top, black column on a cast cone foot."""
    k = Kit("terrace_table")
    H = 0.74
    k.lathe([(H - 0.03, 0.30), (H, 0.30)], 12, "white", cap_top=True, cap_bottom=True)
    k.lathe([(0.06, 0.028), (H - 0.03, 0.028)], 6, "black", cap_top=False, smooth=70.0)
    k.lathe([(0.0, 0.22), (0.07, 0.035)], 8, "black", cap_top=False, smooth=50.0)
    return k.finish(80)


def build_terrace_parasol():
    """Square market parasol, 2.6 m: cross base, centre pole, 8 ribs and struts,
    a canopy that bends like a low dome, a valance and a vent on top."""
    k = Kit("terrace_parasol")
    W, ZE = 1.3, 2.25                                 # half width, canopy edge
    rings = [(W, ZE), (0.65, 2.55), (0.2, 2.70)]      # edge, bend, top hole
    canvas, alu = "swap_canvas", "grey"

    for ax, ay in (((1, 0, 0), (0, 1, 0)), ((0, 1, 0), (-1, 0, 0))):
        k.obox((0, 0, 0.03), ax, ay, (0, 0, 1), (0.9, 0.07, 0.06), "black", skip=("bottom",))
    k.lathe([(0.06, 0.025), (2.73, 0.025)], 8, alu, cap_top=False, smooth=50.0)
    k.lathe([(2.0, 0.045), (2.1, 0.045)], 6, alu, cap_top=True, cap_bottom=True, smooth=70.0)

    # Canopy: the top faces up, a second shell 12 mm under it faces down.
    k.loft([_square(r, z) for r, z in rings], canvas, smooth=0.0)
    k.loft([list(reversed(_square(r, z - 0.012))) for r, z in rings], canvas, smooth=0.0)
    # Valance, outside and inside.
    k.loft([_square(W, ZE - 0.2), _square(W, ZE)], canvas, smooth=0.0)
    k.loft([list(reversed(_square(W - 0.006, z))) for z in (ZE - 0.2, ZE)], canvas, smooth=0.0)
    # Vent: a low square hat over the top hole, with its underside.
    base = [k.bm.verts.new(Vector(p)) for p in _square(0.3, 2.73)]
    tip = k.bm.verts.new(Vector((0.0, 0.0, 2.86)))
    faces = [k._face((base[i], base[(i + 1) % 4], tip), canvas, 0.0) for i in range(4)]
    faces.append(k._face(list(reversed(base)), canvas, 0.0))
    k._done(faces)

    # Ribs: straight, to the corners and the side middles; under a dome a
    # straight rib stays below the cloth. Struts from the runner to the corner ribs.
    drop = 0.035
    for i in range(8):
        a = math.radians(45 * i)
        c, s = math.cos(a), math.sin(a)
        reach = W / max(abs(c), abs(s))               # out to the square's edge
        inner = 0.2 / max(abs(c), abs(s))
        top = Vector((inner * c, inner * s, rings[2][1] - drop))
        tip_ = Vector((reach * c, reach * s, ZE - drop))
        k.tube(top, tip_, 0.015, 3, alu, caps=False)
        if i % 2 == 1:
            k.tube((0.04 * c, 0.04 * s, 2.1), top.lerp(tip_, 0.5), 0.012, 3, alu, caps=False)
    return k.finish(200)


def build_terrace_planter():
    """Slatted wooden planter, 1.0 x 0.4 x 0.45 along +X, with a clipped hedge."""
    k = Kit("terrace_planter")
    L, D = 1.0, 0.4
    for x in (-0.4, 0.4):                             # two skids
        k.box((x, 0.0, 0.0), (0.06, D - 0.02, 0.04), "black", skip=("top", "bottom"))
    # A dark core shows in the gaps between the slats.
    k.box((0.0, 0.0, 0.04), (L - 0.02, D - 0.02, 0.37), "black", skip=("top",))
    for z in (0.045, 0.17, 0.295):
        k.box((0.0, 0.0, z), (L, D, 0.11), "wood", skip=("top", "bottom"))
    k.box((0.0, 0.0, 0.41), (L + 0.04, D + 0.04, 0.04), "wood", skip=("bottom",))
    # Hedge, its top edges clipped.
    k.loft([_rect(0.47, 0.17, 0.45), _rect(0.47, 0.17, 0.80), _rect(0.43, 0.13, 0.85)],
           "hedge", smooth=0.0, cap1=True)
    return k.finish(80)


BUILDERS = {
    "terrace_chair": build_terrace_chair,
    "terrace_table": build_terrace_table,
    "terrace_parasol": build_terrace_parasol,
    "terrace_planter": build_terrace_planter,
}

CHAIR_RING_M = 0.55       # a chair's origin from its table's centre


def demo():
    """A test terrace in a scene of its own: three tables with 4, 2 and 4
    chairs set the way the reader will, two parasols, a row of planters, a
    camera and a sun. Instances of the pieces, so a rebuild shows at once."""
    scene = bpy.data.scenes.get("terrace_demo") or bpy.data.scenes.new("terrace_demo")
    for o in list(scene.collection.objects):
        bpy.data.objects.remove(o)
    scene.world = bpy.data.worlds.get("World")
    rng = random.Random(7)

    def put(name, x, y, rot=0.0):
        e = bpy.data.objects.new("show_" + name, None)
        e.instance_type = "COLLECTION"
        e.instance_collection = bpy.data.collections[name]
        e.location = (x, y, 0.0)
        e.rotation_euler = (0, 0, rot)
        scene.collection.objects.link(e)

    for tx, n in ((0.0, 4), (2.0, 2), (4.0, 4)):
        put("terrace_table", tx, 0.0)
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)][:n]:
            # The chair's front, +Y, turned to the table, give or take 10 degrees.
            a = math.atan2(dx, -dy) + math.radians(rng.uniform(-10, 10))
            put("terrace_chair", tx + CHAIR_RING_M * dx, CHAIR_RING_M * dy, a)
    for tx in (0.0, 4.0):
        put("terrace_parasol", tx, 0.0)
    for i in range(5):
        put("terrace_planter", -0.6 + i * 1.08, 1.5)

    cam = bpy.data.objects.new("terrace_cam", bpy.data.cameras.new("terrace_cam"))
    cam.data.lens = 35
    cam.location = (2.0, 8.5, 3.6)
    cam.rotation_euler = (Vector((2.0, 0.0, 0.9)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam)
    scene.camera = cam
    sun = bpy.data.objects.new("terrace_sun", bpy.data.lights.new("terrace_sun", "SUN"))
    sun.data.energy = 3.5
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(150))
    scene.collection.objects.link(sun)
    return scene
