"""The street furniture kit, one builder per piece.

Each builder returns Kit.finish(): the triangle count against the agreed budget.
"""
import math

import bmesh
from mathutils import Vector

from kit.lib import Kit, arc, chamfer_rect, rect_sec, round_sec


# ---- street set --------------------------------------------------------------

def build_bollard():
    """Modern Dutch bollard: 12 sides, 133 mm across, 0.9 m, a 20 mm chamfer
    round the top and one white band."""
    k = Kit("bollard")
    r = 0.0665
    k.lathe([(0.0, r), (0.70, r), (0.80, r), (0.88, r), (0.90, r - 0.02)], 12,
            ["metal", "white", "metal", "metal"])
    return k.finish(120, stretch_z=(0.05, 0.65))


def build_lamppost():
    """Conical anthracite pole, a short straight arm along +X, a flat LED head."""
    k = Kit("lamppost")
    H = 5.0                                           # config lamp_height_m
    k.lathe([(0.0, 0.10), (0.25, 0.10), (0.27, 0.085), (H - 0.05, 0.038)], 16, "metal")
    k.tube((0.0, 0.0, H - 0.16), (0.95, 0.0, H - 0.08), 0.03, 8, "metal")
    # The head tapers to its tip; a lens underneath.
    near = [(0.88, y, z + H - 0.06) for y, z, _ in chamfer_rect(0.13, 0.045, 0.02, 0)]
    tip = [(1.50, y, z + H - 0.04) for y, z, _ in chamfer_rect(0.11, 0.025, 0.015, 0)]
    k.loft([near, tip], "metal", smooth=50.0, cap0=True, cap1=True)
    s = (0.065 - 0.105) / (1.50 - 0.88) * -1.0        # the bottom rises towards the tip
    ax, az = Vector((1, 0, s)).normalized(), Vector((-s, 0, 1)).normalized()
    bottom = H - 0.105 + s * (1.19 - 0.88)
    k.obox((1.19, 0.0, bottom - 0.004), ax, (0, 1, 0), az, (0.46, 0.16, 0.01), "white",
           skip=("top",))
    return k.finish(300, stretch_z=(0.3, H - 0.3))


def build_bench():
    """Wood slats on two anthracite steel side frames, with a backrest.
    Long side along X, the seat's front +Y."""
    k = Kit("bench")
    L = 1.8                                           # config bench_length_m
    for x in (-0.72, 0.72):
        frame = dict(up=(1, 0, 0), smooth=0.0)
        k.sweep([(x, 0.21, 0.0), (x, 0.21, 0.64), (x, -0.24, 0.64)],
                rect_sec(0.05, 0.035), "metal", **frame)          # front leg + armrest
        k.sweep([(x, -0.21, 0.0), (x, -0.17, 0.42), (x, -0.30, 0.86)],
                rect_sec(0.05, 0.035), "metal", **frame)          # rear leg + back support
        k.bar((x, 0.23, 0.40), (x, -0.19, 0.38), 0.05, 0.035, "metal", up=(1, 0, 0))
    for y in (0.18, 0.07, -0.04, -0.15):
        k.box((0.0, y, 0.42), (L, 0.09, 0.03), "wood")
    b0, b1 = Vector((0, -0.17, 0.42)), Vector((0, -0.30, 0.86))
    az = (b1 - b0).normalized()
    ay = Vector((0, az.z, -az.y))                     # forward, out of the back
    for f in (0.42, 0.64, 0.86):
        c = b0 + (b1 - b0) * f + ay * 0.04
        k.obox(c, (1, 0, 0), ay, az, (L, 0.03, 0.09), "wood")
    return k.finish(400)


def build_bin():
    """Round drum with a hood, fir-green; the throw-in slot faces +Y."""
    k = Kit("bin")
    prof = [(0.0, 0.25), (0.78, 0.25), (0.90, 0.25), (0.90, 0.27), (0.95, 0.27), (1.03, 0.19)]
    faces = k.lathe(prof, 16, "green")
    k.recolor(faces, "black",
              lambda f: 0.77 < f.calc_center_median().z < 0.91
              and f.normal.y > 0.57 and abs(f.normal.z) < 0.1)
    return k.finish(200)


def build_cabinet():
    """Grey utility cabinet: plinth, body, overhanging lid, two doors (+Y)."""
    k = Kit("cabinet")
    k.box((0, 0, 0.0), (0.84, 0.39, 0.08), "black", skip=("top", "bottom"))
    k.box((0, 0, 0.08), (0.90, 0.45, 1.10), "grey", skip=("top", "bottom"))
    k.box((0, 0, 1.18), (0.96, 0.51, 0.06), "grey")
    k.box((0, 0.2265, 0.16), (0.012, 0.004, 0.96), "black", skip=("-y", "top", "bottom"))
    k.box((0.07, 0.2275, 0.68), (0.03, 0.006, 0.08), "metal", skip=("-y", "bottom"))
    return k.finish(60)


# ---- bikes ---------------------------------------------------------------------

def build_bicycle():
    """Opafiets: diamond frame, rear carrier, chain guard, mudguards, swept bars.
    Front wheel +X, centre between the axles, on the ground. The frame, fork,
    mudguards and chain guard are swap_frame; the rest stays black."""
    k = Kit("bicycle")
    fr = "swap_frame"
    R, F = (-0.57, 0.355), (0.57, 0.355)              # axles (x, z)
    BB = (-0.11, 0.285)
    ST = (-0.315, 0.85)                               # seat tube top
    HB, HT = (0.42, 0.726), (0.345, 0.911)            # head tube bottom, top

    def P(xz, y=0.0):
        return (xz[0], y, xz[1])

    def lerp(a, b, t):
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)

    for axle in (R, F):                               # tyres, a vertex on the ground
        k.torus(P(axle), (1, 0, 0), (0, 0, 1), 0.335, rect_sec(0.04, 0.038), 14, "black",
                a0=-90.0, a1=270.0)
    k.tube(P(BB), P(lerp(HB, HT, 0.15)), 0.018, 6, fr, caps=False)    # down tube
    k.tube(P(BB), P(ST), 0.016, 6, fr, caps=False)                    # seat tube
    k.tube(P(ST), P(lerp(HB, HT, 0.85)), 0.015, 6, fr, caps=False)    # top tube
    k.tube(P(HB), P(HT), 0.02, 6, fr)                                 # head tube
    sts = lerp(BB, ST, 0.94)
    thin = dict(caps=False, smooth=100.0)
    for s in (-1, 1):
        k.tube(P(sts, 0.02 * s), P(R, 0.065 * s), 0.009, 4, fr, **thin)   # seat stays
        k.tube(P(BB, 0.03 * s), P(R, 0.065 * s), 0.01, 4, fr, **thin)     # chain stays
        k.tube(P(HB, 0.025 * s), P(F, 0.05 * s), 0.011, 4, fr, **thin)   # fork

    sd = Vector((ST[0] - BB[0], ST[1] - BB[1])).normalized()
    SP = (ST[0] + sd.x * 0.15, ST[1] + sd.y * 0.15)
    k.tube(P(ST), P(SP), 0.012, 4, "metal", **thin)                   # seat post
    back = [(SP[0] - 0.08, -0.09, SP[1] + 0.005), (SP[0] - 0.08, 0.09, SP[1] + 0.005),
            (SP[0] - 0.08, 0.09, SP[1] + 0.06), (SP[0] - 0.08, -0.09, SP[1] + 0.06)]
    nose = [(SP[0] + 0.17, -0.025, SP[1] + 0.02), (SP[0] + 0.17, 0.025, SP[1] + 0.02),
            (SP[0] + 0.17, 0.025, SP[1] + 0.05), (SP[0] + 0.17, -0.025, SP[1] + 0.05)]
    k.loft([back, nose], "black", smooth=0.0, cap0=True, cap1=True)   # saddle

    hd = Vector((HT[0] - HB[0], HT[1] - HB[1])).normalized()
    HS = (HT[0] + hd.x * 0.12, HT[1] + hd.y * 0.12)
    k.tube(P(HT), P(HS), 0.012, 4, "black", **thin)                   # stem
    bars = [(0.15, -0.27, 1.02), (0.25, -0.20, 1.045), (HS[0] + 0.01, 0.0, HS[1] + 0.01),
            (0.25, 0.20, 1.045), (0.15, 0.27, 1.02)]
    k.sweep(bars, round_sec(0.011, 4), "black", smooth=100.0)         # swept-back bars

    k.box((-0.60, 0.0, 0.795), (0.44, 0.15, 0.012), "black")          # carrier
    for s in (-1, 1):
        k.tube((-0.80, 0.07 * s, 0.80), P(R, 0.065 * s), 0.007, 4, "black", **thin)

    guard = (0.008, 0.055)
    k.torus(P(F), (1, 0, 0), (0, 0, 1), 0.385, rect_sec(*guard), 4, fr, a0=10, a1=150, caps=False)
    k.torus(P(R), (1, 0, 0), (0, 0, 1), 0.385, rect_sec(*guard), 5, fr, a0=50, a1=205, caps=False)
    k.prism([(-0.60, 0.33), (-0.55, 0.385), (-0.12, 0.40), (-0.02, 0.35), (-0.04, 0.24),
             (-0.13, 0.20), (-0.56, 0.29)], "y", -0.085, -0.075, fr)  # chain guard, right

    c = 0.12
    for s, (dx, dz) in ((-1, (c, -c)), (1, (-c, c))):
        y = 0.10 * s
        k.bar((BB[0], y, BB[1]), (BB[0] + dx, y, BB[1] + dz), 0.025, 0.012, "metal", up=(0, 1, 0))
        k.box((BB[0] + dx, y + 0.05 * s, BB[1] + dz - 0.0125), (0.10, 0.08, 0.025), "black",
              skip=("bottom",))                                       # pedals

    k.box((0.47, 0.0, 0.68), (0.06, 0.06, 0.06), "black", skip=("bottom",))   # lamp
    k.box((-0.826, 0.0, 0.77), (0.012, 0.07, 0.03), "red",
          skip=("+x", "+y", "-y", "top", "bottom"))                   # rear reflector
    k.tube((-0.45, 0.05, 0.33), (-0.40, 0.20, 0.01), 0.008, 4, "metal", **thin)  # kickstand
    return k.finish(600)


def build_bike_rack():
    """Low front-wheel rack, one high-low pair of stands: the module the
    pipeline repeats along X. kit_stands has each stand's front-axle spot."""
    k = Kit("bike_rack")
    L, yc = 1.2, -0.05
    for y in (0.17, -0.27):
        k.box((0, y, 0.0), (L, 0.04, 0.04), "grey")
    for x, lift in ((-0.3, 0.0), (0.3, 0.25)):
        for dx in (-0.032, 0.032):
            hoop = arc((x + dx, yc, 0.04 + lift), 0.21, (0, 1, 0), (0, 0, 1), 0, 180, 5)
            k.sweep(hoop, rect_sec(0.03, 0.008), "grey", up=(1, 0, 0), smooth=70.0)
            if lift:
                for y in (yc - 0.21, yc + 0.21):
                    k.tube((x + dx, y, 0.04), (x + dx, y, 0.04 + lift), 0.012, 4, "grey",
                           caps=False, smooth=100.0)
    return k.finish(300, extra={"kit_module_m": L,
                                "kit_stands": [-0.3, yc, 0.355, 0.3, yc, 0.605]})


# ---- harbour -------------------------------------------------------------------

def build_container(name, length):
    """ISO box, a finger smaller than its slot as harbour_kit does: corner posts
    and rails as a raised frame round recessed walls, lock bars on the doors (+X)."""
    k = Kit(name)
    W, H = 2.44 - 0.06, 2.59 - 0.03
    faces = k.box((0, 0, 0), (length, W, H), "swap_container")
    for f in faces:
        f.normal_update()
    walls = [f for f in faces if abs(f.normal.z) < 0.5]
    bmesh.ops.inset_individual(k.bm, faces=walls, thickness=0.13, depth=0.0, use_even_offset=True)
    bmesh.ops.inset_individual(k.bm, faces=walls, thickness=0.004, depth=-0.03, use_even_offset=True)
    x = length / 2.0 - 0.0175
    for y in (-0.85, -0.35, 0.35, 0.85):
        k.box((x, y, 0.17), (0.025, 0.035, H - 0.34), "swap_container",
              skip=("-x", "top", "bottom"))
    return k.finish(150)


# ---- transit and signs -------------------------------------------------------

def build_sign_pole():
    """The one grey sign pole (signs.pole_diameter_m 0.06), stretched to each stack."""
    k = Kit("sign_pole")
    k.lathe([(0.0, 0.03), (2.985, 0.03), (3.0, 0.018)], 8, "grey")
    return k.finish(40, stretch_z=(0.1, 2.9))


def build_catenary_mast():
    """Tapered round tram mast, cantilever and stay over the track (+X)."""
    k = Kit("catenary_mast")
    H = 7.5                                           # config catenary_height_m
    k.lathe([(0.0, 0.22), (0.04, 0.22), (0.04, 0.15), (H, 0.10)], 12, "grey")
    k.tube((0.0, 0, 6.6), (1.85, 0, 6.6), 0.04, 8, "grey")            # cantilever
    k.tube((0.0, 0, 7.3), (1.7, 0, 6.64), 0.025, 6, "grey")           # stay
    k.tube((0.12, 0, 6.6), (0.42, 0, 6.6), 0.06, 8, "black")          # insulator
    k.tube((1.8, 0, 6.6), (1.8, 0, 6.15), 0.02, 6, "grey")            # dropper
    k.tube((1.8, 0, 6.2), (2.3, 0, 6.02), 0.018, 6, "grey")           # registration arm
    return k.finish(250, stretch_z=(0.3, 6.0))


def build_bus_shelter():
    """Glass abri: steel frame, glass back and -X side, roof, lit ad panel at +X,
    perch seat inside. Open front +Y."""
    k = Kit("bus_shelter")
    L, D, Hr = 3.6, 1.6, 2.35
    px, py = L / 2 - 0.06, D / 2 - 0.06
    for x in (-px, px):
        for y in (-py, py):
            k.box((x, y, 0), (0.08, 0.08, Hr), "metal", skip=("top", "bottom"))
    k.box((0, -py, 0), (0.08, 0.08, Hr), "metal", skip=("top", "bottom"))
    k.box((0, 0, Hr), (L + 0.1, D + 0.1, 0.12), "metal")                   # roof
    k.box((0, -py, 0.15), (2 * px, 0.02, 2.05), "glass")                   # back glass
    k.box((-px, 0, 0.15), (0.02, 2 * py, 2.05), "glass")                   # side glass
    for z in (0.10, 2.20):
        low = ("bottom",) if z < 1 else ()
        k.box((0, -py, z), (2 * px, 0.05, 0.05), "metal", skip=low)
        k.box((-px, 0, z), (0.05, 2 * py, 0.05), "metal", skip=low)
    k.box((px, 0.0, 0.05), (0.16, 1.3, 2.05), "metal", mats={"+x": "white", "-x": "white"})
    k.box((-0.3, -py + 0.2, 0.43), (1.8, 0.3, 0.04), "metal")              # seat
    for x in (-1.0, 0.4):
        k.box((x, -py + 0.12, 0.0), (0.05, 0.05, 0.43), "metal", skip=("bottom",))
    k.box((0.9, -py + 0.017, 1.0), (0.6, 0.012, 0.8), "white", skip=("-y",))  # timetable
    return k.finish(400)


def build_bus_stop():
    """Haltepaal: grey pole, stop flag out towards the road (+X), timetable (+Y)."""
    k = Kit("bus_stop")
    k.lathe([(0.0, 0.038), (3.0, 0.038)], 12, "grey")
    k.box((0.285, 0, 2.35), (0.50, 0.03, 0.50), "white")
    k.box((0.285, 0, 2.85), (0.50, 0.032, 0.12), "blue")
    k.box((0.0, 0.07, 0.95), (0.34, 0.06, 0.55), "grey")
    k.box((0.0, 0.1012, 1.0), (0.28, 0.003, 0.45), "white", skip=("-y",))
    return k.finish(150)


# ---- extras --------------------------------------------------------------------

def build_waste_point():
    """Underground container's inlet: steel column, drum flap on the front (+Y),
    on a floor plate."""
    k = Kit("waste_point")
    k.box((0, 0, 0), (1.5, 1.5, 0.02), "grey", skip=("bottom",))
    w, d, c = 0.30, 0.27, 0.06
    k.loft([chamfer_rect(w, d, c, 0.02), chamfer_rect(w, d, c, 1.10),
            chamfer_rect(w - 0.04, d - 0.04, c, 1.17)], "grey", smooth=50.0, cap1=True)
    zc, r = 0.92, 0.17
    drum = [(d + r * math.cos(math.radians(t)), zc + r * math.sin(math.radians(t)))
            for t in (-90, -45, 0, 45, 90)]
    k.prism(drum, "x", -0.18, 0.18, "black", smooth=50.0)
    k.box((0, d + r + 0.015, zc - 0.015), (0.2, 0.03, 0.03), "metal")       # handle
    return k.finish(150)


def build_post_box():
    """Orange PostNL box with a rounded top on a thin grey pole; slot +Y."""
    k = Kit("post_box")
    k.lathe([(0.0, 0.035), (0.92, 0.035)], 8, "grey", cap_top=False)
    k.box((0, 0, 0.91), (0.1, 0.1, 0.04), "grey", skip=("top", "bottom"))
    k.box((0, 0, 0.95), (0.40, 0.30, 0.38), "orange", skip=("top",))
    top = [(0.15 * math.cos(math.radians(t)), 1.33 + 0.105 * math.sin(math.radians(t)))
           for t in range(0, 181, 30)]
    k.prism(top, "x", -0.20, 0.20, "orange", smooth=50.0)
    k.box((0, 0.1515, 1.24), (0.22, 0.004, 0.025), "black", skip=("-y",))  # slot
    k.box((0, 0.1515, 1.08), (0.12, 0.004, 0.08), "white", skip=("-y",))   # logo plate
    return k.finish(120)


def build_charger():
    """Slim grey-white charging pillar, a socket on each side (+/-X), green light."""
    k = Kit("charger")
    w, d, c = 0.20, 0.125, 0.05
    rings = [chamfer_rect(w + 0.01, d + 0.01, c, 0.0), chamfer_rect(w + 0.01, d + 0.01, c, 0.08),
             chamfer_rect(w, d, c, 0.08), chamfer_rect(w, d, c, 1.20),
             chamfer_rect(w, d, c, 1.26), chamfer_rect(w - 0.02, d - 0.02, c - 0.01, 1.30)]
    k.loft(rings, ["grey", "grey", "white", "green", "white"], smooth=50.0, cap1=True,
           cap_mat="white")
    for s in (-1, 1):
        k.box((s * (w + 0.01), 0, 0.64), (0.02, 0.12, 0.22), "black",
              skip=("-x" if s > 0 else "+x",))
    return k.finish(120)


def build_parking_meter():
    """Grey pillar with a blue head; screen on the slanted face, keypad (+Y)."""
    k = Kit("parking_meter")
    k.box((0, 0, 0), (0.30, 0.24, 0.05), "grey", skip=("bottom",))
    k.box((0, 0, 0.05), (0.26, 0.20, 1.13), "grey", skip=("top", "bottom"))
    k.prism([(-0.13, 1.18), (0.15, 1.18), (0.15, 1.38), (-0.05, 1.62), (-0.13, 1.62)],
            "x", -0.17, 0.17, "blue")
    a, b = Vector((0, 0.15, 1.38)), Vector((0, -0.05, 1.62))
    az = (b - a).normalized()
    ay = Vector((0, -az.z, az.y)) * -1.0              # out of the slanted face
    ay = Vector((0, az.z, -az.y)) if ay.y < 0 else ay
    k.obox((a + b) / 2 + ay * 0.002, (1, 0, 0), ay, az, (0.24, 0.004, 0.2), "black",
           skip=("-y",))
    k.box((0, 0.152, 1.22), (0.16, 0.004, 0.12), "metal", skip=("-y",))   # keypad
    return k.finish(100)


BUILDERS = {
    "bollard": build_bollard, "lamppost": build_lamppost, "bench": build_bench, "bin": build_bin,
    "cabinet": build_cabinet, "bicycle": build_bicycle, "bike_rack": build_bike_rack,
    "container_20": lambda: build_container("container_20", 6.06 - 0.08),
    "container_40": lambda: build_container("container_40", 12.19 - 0.08),
    "sign_pole": build_sign_pole, "catenary_mast": build_catenary_mast,
    "bus_shelter": build_bus_shelter, "bus_stop": build_bus_stop,
    "waste_point": build_waste_point, "post_box": build_post_box,
    "charger": build_charger, "parking_meter": build_parking_meter,
}
