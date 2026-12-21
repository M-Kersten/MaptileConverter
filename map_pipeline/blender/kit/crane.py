"""The crane part kit: one crane_kit.glb, each part a node.

Long parts (members) lie along +X from 0 to kit_length_m, their section a unit
square centred on the axis; the reader stretches X inside kit_stretch_x and
scales Y, Z to the member's width and height (kit_section "unit"). Parts with
kit_section "fixed" keep their size. Objects (house, cab, trolley, ...) stand
on their origin with +X forward and are scaled to the crane's sizes; ropes
stretch inside kit_stretch_z.

Paint: swap_crane (the reader picks Kraan_Blauw/Oranje/Groen/Geel/Rood),
Kraan_Huis, Kraan_Kabel, Kraan_Geel, glass.
"""
import math

from mathutils import Vector

from kit.lib import Kit, round_sec

COLL = "crane_kit"
PAINT, HOUSE, CABLE, YELLOW = "swap_crane", "Kraan_Huis", "Kraan_Kabel", "Kraan_Geel"


def sec8(hy, hz, c):
    """A chamfered rectangle in (y, z), counter-clockwise seen from +X."""
    return [(-hy + c, -hz), (hy - c, -hz), (hy, -hz + c), (hy, hz - c),
            (hy - c, hz), (-hy + c, hz), (-hy, hz - c), (-hy, -hz + c)]


def xring(x, sec, dz=0.0):
    return [(x, a, b + dz) for a, b in sec]


def panel(k, pts, mat, out):
    """One flat face, turned to face `out`."""
    vs = [k.bm.verts.new(Vector(p)) for p in pts]
    f = k._face(vs, mat, 0.0)
    f.normal_update()
    if f.normal.dot(Vector(out)) < 0:
        f.normal_flip()
    return k._done([f])


def member_extra(length, s0=0.0, s1=None, section="unit"):
    return {"kit_length_m": float(length),
            "kit_stretch_x": [float(s0), float(length if s1 is None else s1)],
            "kit_section": section}


# ---- members -----------------------------------------------------------------

def build_crane_leg():
    """Chamfered box leg on a foot flange."""
    k = Kit("crane_leg")
    L, F = 10.0, 0.12
    flange, body = sec8(0.68, 0.68, 0.1), sec8(0.5, 0.5, 0.12)
    k.loft([xring(0, flange), xring(F, flange), xring(F, body), xring(L, body)],
           PAINT, smooth=30.0, cap0=True, cap1=True)
    return k.finish(60, extra=member_extra(L, F), collection=COLL)


def build_crane_beam():
    """Chamfered box beam: sills, portal beams, ties, A-frame struts, the jib deck."""
    k = Kit("crane_beam")
    L = 10.0
    k.loft([xring(0, sec8(0.5, 0.5, 0.12)), xring(L, sec8(0.5, 0.5, 0.12))],
           PAINT, smooth=30.0, cap0=True, cap1=True)
    return k.finish(30, extra=member_extra(L), collection=COLL)


def _rails(k, x0, x1):
    for y in (-0.36, 0.36):
        k.obox(((x0 + x1) / 2, y, 0.54), (1, 0, 0), (0, 1, 0), (0, 0, 1),
               (x1 - x0, 0.06, 0.08), CABLE, skip=("bottom",))


def build_crane_girder():
    """Box girder with the trolley's two rails on top."""
    k = Kit("crane_girder")
    L = 20.0
    k.loft([xring(0, sec8(0.5, 0.5, 0.1)), xring(L, sec8(0.5, 0.5, 0.1))],
           PAINT, smooth=30.0, cap0=True, cap1=True)
    _rails(k, 0.0, L)
    return k.finish(50, extra=member_extra(L), collection=COLL)


def build_crane_boom():
    """Box boom: a hinge flange, a middle that stretches, a fixed tapered nose
    whose top stays level with the rails."""
    k = Kit("crane_boom")
    L, F, N = 40.0, 0.15, 34.0
    flange, body = sec8(0.56, 0.56, 0.12), sec8(0.5, 0.5, 0.1)
    k.loft([xring(0, flange), xring(F, flange), xring(F, body), xring(N, body),
            xring(L, sec8(0.4, 0.3, 0.08), dz=0.2)], PAINT, smooth=30.0, cap0=True, cap1=True)
    _rails(k, F, L)
    return k.finish(100, extra=member_extra(L, F, N), collection=COLL)


def build_crane_stay():
    """A stay or cable: a round rod, unit thick."""
    k = Kit("crane_stay")
    L = 10.0
    k.tube((0, 0, 0), (L, 0, 0), 0.5, 6, CABLE, caps=False, up=(0, 0, 1))
    return k.finish(12, extra=member_extra(L), collection=COLL)


def build_crane_catwalk():
    """Walkway 1 m wide along a girder's side (+Y outward), handrail on the outer
    edge; real size, only X stretches. Posts every kit_bay_m: crane_rail_post."""
    k = Kit("crane_catwalk")
    L = 10.0
    k.obox((L / 2, 0.5, -0.025), (1, 0, 0), (0, 1, 0), (0, 0, 1), (L, 1.0, 0.05), PAINT)
    for z in (0.55, 1.1):
        k.tube((0, 0.95, z), (L, 0.95, z), 0.03, 3, YELLOW, caps=False)
    extra = member_extra(L, section="fixed")
    extra["kit_bay_m"] = 5.0
    return k.finish(24, extra=extra, collection=COLL)


def build_crane_rail_post():
    """A handrail post, in the catwalk's frame at x = 0."""
    k = Kit("crane_rail_post")
    k.tube((0, 0.95, 0), (0, 0.95, 1.1), 0.025, 3, YELLOW, caps=False)
    return k.finish(6, extra={"kit_section": "fixed"}, collection=COLL)


# ---- the lattice jib ---------------------------------------------------------

ROOT, TIP = (1.6, 1.2), (0.8, 0.8)


def build_crane_jib_chords():
    """Four tube chords on a rectangular section tapering root to tip."""
    k = Kit("crane_jib_chords")
    L = 20.0
    for sy in (-1, 1):
        for sz in (-1, 1):
            k.tube((0, sy * ROOT[0] / 2, sz * ROOT[1] / 2), (L, sy * TIP[0] / 2, sz * TIP[1] / 2),
                   0.09, 6, PAINT, caps=False)
    extra = member_extra(L, section="fixed")
    extra["kit_section_root"], extra["kit_section_tip"] = list(ROOT), list(TIP)
    return k.finish(48, extra=extra, collection=COLL)


def build_crane_jib_bay():
    """One 2 m bay of lacing at unit section, a diagonal on each face; they
    spiral round, so bay after bay joins up. Scaled per vertex to the jib's
    section where the bay sits."""
    k = Kit("crane_jib_bay")
    B = 2.0
    for p, q in (((0, 0.5, -0.5), (B, 0.5, 0.5)), ((0, 0.5, 0.5), (B, -0.5, 0.5)),
                 ((0, -0.5, 0.5), (B, -0.5, -0.5)), ((0, -0.5, -0.5), (B, 0.5, -0.5))):
        k.tube(p, q, 0.045, 3, PAINT, caps=False)
    return k.finish(24, extra={"kit_length_m": B, "kit_bay_m": B, "kit_section": "unit"},
                    collection=COLL)


def build_crane_jib_head():
    """The jib's nose at the tip section, with the rope sheave under it."""
    k = Kit("crane_jib_head")
    L = 1.5
    k.loft([xring(0, [(-0.42, -0.42), (0.42, -0.42), (0.42, 0.42), (-0.42, 0.42)]),
            xring(L, [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.2), (-0.3, 0.2)])],
           PAINT, smooth=0.0, cap0=True, cap1=True)
    k.prism([(1.2 + 0.4 * math.cos(a), -0.45 + 0.4 * math.sin(a))
             for a in (2 * math.pi * i / 8 + math.pi / 8 for i in range(8))],
            "y", -0.07, 0.07, CABLE, smooth=50.0)
    return k.finish(40, extra={"kit_length_m": L, "kit_section": "fixed"}, collection=COLL)


# ---- objects -----------------------------------------------------------------

def build_crane_house():
    """Machinery house 12 x 6 x 5 (+X forward): roof overhang, louvres, door, a vent."""
    k = Kit("crane_house")
    Lx, Wy, H = 12.0, 6.0, 5.0
    k.box((0, 0, 0), (Lx, Wy, H), HOUSE, skip=("bottom",))
    k.box((0, 0, H), (Lx + 0.6, Wy + 0.6, 0.3), HOUSE)
    k.box((-2.5, 0, H + 0.3), (2.0, 2.0, 0.8), HOUSE, skip=("bottom",))
    for s in (-1, 1):
        y = s * (Wy / 2 + 0.02)
        for x in (-3.5, 0.0, 3.5):
            panel(k, [(x - 0.9, y, 2.6), (x + 0.9, y, 2.6), (x + 0.9, y, 3.8), (x - 0.9, y, 3.8)],
                  CABLE, (0, s, 0))
    x = -Lx / 2 - 0.02
    panel(k, [(x, -0.5, 0.2), (x, 0.5, 0.2), (x, 0.5, 2.3), (x, -0.5, 2.3)], CABLE, (-1, 0, 0))
    return k.finish(50, collection=COLL)


def build_crane_cab():
    """Operator cab 3 x 2.5 x 2.5: glass front and sloped floor window (+X), side windows."""
    k = Kit("crane_cab")
    faces = k.prism([(-1.5, 0.0), (0.9, 0.0), (1.5, 0.9), (1.5, 2.5), (-1.5, 2.5)],
                    "y", -1.25, 1.25, HOUSE)
    k.recolor(faces, "glass", lambda f: f.normal.x > 0.3)
    for s in (-1, 1):
        y = s * 1.27
        panel(k, [(-0.2, y, 1.0), (1.3, y, 1.0), (1.3, y, 2.2), (-0.2, y, 2.2)], "glass", (0, s, 0))
    return k.finish(24, collection=COLL)


def build_crane_trolley():
    """Trolley 4 x 4 x 2 (+X along the girder): wheels, deck, hoist house."""
    k = Kit("crane_trolley")
    for sx in (-1.4, 1.4):
        for sy in (-1.6, 1.6):
            k.prism([(sx + 0.3 * math.cos(a), 0.3 + 0.3 * math.sin(a))
                     for a in (2 * math.pi * i / 6 for i in range(6))],
                    "y", sy - 0.1, sy + 0.1, CABLE)
    k.box((0, 0, 0.5), (4.0, 4.0, 0.5), PAINT)
    k.box((-0.4, 0, 1.0), (2.6, 3.2, 1.0), HOUSE, skip=("bottom",))
    return k.finish(110, collection=COLL)


def build_crane_spreader():
    """Container spreader in the trolley's frame (long axis Y), on four ropes."""
    k = Kit("crane_spreader")
    TOP = 11.2
    k.box((0, 0, 0.2), (0.7, 12.2, 0.5), YELLOW)
    for y in (-5.9, 5.9):
        k.box((0, y, 0.2), (2.4, 0.4, 0.5), YELLOW)
    k.box((0, 0, 0.7), (2.0, 2.0, 0.6), YELLOW, skip=("bottom",))
    for x in (-0.6, 0.6):
        for y in (-0.6, 0.6):
            k.tube((x, y, 1.3), (x, y, TOP), 0.04, 3, CABLE, caps=False)
    return k.finish(80, stretch_z=(1.3, TOP), collection=COLL)


def build_crane_hook():
    """Hook block on two ropes; origin at the hook's bottom."""
    k = Kit("crane_hook")
    TOP = 11.8
    k.box((0, 0, 1.0), (0.5, 0.35, 0.8), YELLOW)
    path = [(0.0, 0, 1.05), (0.0, 0, 0.19), (0.044, 0, 0.084), (0.15, 0, 0.04),
            (0.256, 0, 0.084), (0.3, 0, 0.19), (0.3, 0, 0.27)]
    k.sweep([(x - 0.15, y, z) for x, y, z in path], round_sec(0.04, 3), CABLE,
            up=(0, 1, 0), smooth=70.0, caps=True)
    for x in (-0.12, 0.12):
        k.tube((x, 0, 1.8), (x, 0, TOP), 0.025, 3, CABLE, caps=False)
    return k.finish(70, stretch_z=(1.8, TOP), collection=COLL)


def build_crane_slew():
    """Pedestal and slewing ring, 16 sides, 1.4 m high."""
    k = Kit("crane_slew")
    k.lathe([(0.0, 1.3), (0.95, 1.3), (0.95, 1.6), (1.4, 1.6)], 16,
            [PAINT, CABLE, CABLE], cap_top=True, smooth=30.0, cap_mat=CABLE)
    return k.finish(120, collection=COLL)


def build_crane_counterweight():
    """Counterweight 2 x 3.6 x 2.4, its back top edge cut (+X towards the jib)."""
    k = Kit("crane_counterweight")
    k.prism([(-1.0, 0.0), (1.0, 0.0), (1.0, 2.4), (-0.6, 2.4), (-1.0, 2.0)], "y", -1.8, 1.8, CABLE)
    return k.finish(20, collection=COLL)


BUILDERS = {name[len("build_"):]: fn for name, fn in list(globals().items())
            if name.startswith("build_crane_")}
