"""Test assembly of the crane kit: a prototype of the pipeline's reader.

Ports harbour_kit.quay_crane / gantry_crane / jib_crane onto the parts. Each
placement copies a part's mesh and moves its vertices the way the reader
will: stretch X (or Z) inside the stretch band, scale the section, place.
Reads only the parts' meshes and their kit_* properties, so what it needs
the glb's node extras hold too.
"""
import math
from collections import Counter

import bpy
from mathutils import Vector

from kit.lib import material

UP = Vector((0, 0, 1))


def frame(x_axis, side=(1, 0, 0)):
    X = Vector(x_axis).normalized()
    Y = UP.cross(X)
    if Y.length < 1e-6:
        Y = Vector(side)
    Y = (Y - X * Y.dot(X)).normalized()
    return X, Y, X.cross(Y)


def stretch(v, s0, s1, L0, L):
    if v <= s0:
        return v
    if v >= s1:
        return v + (L - L0)
    return s0 + (v - s0) * (s1 - s0 + L - L0) / (s1 - s0)


class Crane:
    def __init__(self, scene, name, paint):
        self.scene, self.name, self.paint = scene, name, paint
        self.n, self.tris, self.per = 0, 0, Counter()

    def _emit(self, part, fn):
        me = bpy.data.objects[part].data.copy()
        for v in me.vertices:
            v.co = fn(v.co.copy())
        for i, m in enumerate(me.materials):
            if m and m.name == "swap_crane":
                me.materials[i] = material(self.paint)
        me.update()
        ob = bpy.data.objects.new(f"{self.name}.{part[6:]}.{self.n}", me)
        self.scene.collection.objects.link(ob)
        self.n += 1
        me.calc_loop_triangles()
        self.tris += len(me.loop_triangles)
        self.per[part[6:]] += len(me.loop_triangles)

    def member(self, part, a, b, w=1.0, h=None, side=(1, 0, 0)):
        src = bpy.data.objects[part]
        h = w if h is None else h
        a, b = Vector(a), Vector(b)
        L = (b - a).length
        X, Y, Z = frame(b - a, side)
        L0 = src["kit_length_m"]
        s0, s1 = list(src["kit_stretch_x"])
        sw, sh = (w, h) if src["kit_section"] == "unit" else (1.0, 1.0)
        self._emit(part, lambda c: a + X * stretch(c.x, s0, s1, L0, L) + Y * (c.y * sw) + Z * (c.z * sh))
        return X, Y, Z, L

    def box_member(self, part, centre_xy, along, length, width, bottom, top):
        """harbour_kit.box(): an upright box as a member along `along`."""
        c, u = Vector((*centre_xy, 0)), Vector((*along, 0)).normalized()
        z = (bottom + top) / 2.0
        a, b = c - u * length / 2.0, c + u * length / 2.0
        a.z = b.z = z
        return self.member(part, a, b, width, top - bottom)

    def thing(self, part, at, forward, size=None, rope_top=None):
        src = bpy.data.objects[part]
        X = Vector((forward[0], forward[1], 0)).normalized()
        Y = Vector((-X.y, X.x, 0))
        at = Vector(at)
        if size:
            lo = [min(v[i] for v in src.bound_box) for i in range(3)]
            d = src.dimensions
            sx, sy, sz = size[0] / d.x, size[1] / d.y, size[2] / d.z
            z0 = lo[2]
        else:
            sx = sy = sz = 1.0
            z0 = 0.0
        if rope_top is not None:
            s0, s1 = list(src["kit_stretch_z"])
            L = rope_top - at.z
            zf = lambda z: stretch(z, s0, s1, s1, L)
        else:
            zf = lambda z: (z - z0) * sz
        self._emit(part, lambda c: at + X * (c.x * sx) + Y * (c.y * sy) + UP * zf(c.z))

    def catwalk(self, a, b, z_side=0.0):
        X, Y, Z, L = self.member("crane_catwalk", a, b)
        post = bpy.data.objects["crane_rail_post"]
        bay = bpy.data.objects["crane_catwalk"]["kit_bay_m"]
        n = int(L // bay)
        a = Vector(a)
        for i in range(n + 1):
            x = min(i * bay, L)
            self._emit("crane_rail_post", lambda c, x=x: a + X * (c.x + x) + Y * c.y + Z * c.z)

    def jib(self, a, b):
        a, b = Vector(a), Vector(b)
        head = bpy.data.objects["crane_jib_head"]["kit_length_m"]
        X, Y, Z = frame(b - a)
        L = (b - a).length - head
        chords = bpy.data.objects["crane_jib_chords"]
        root, tip = list(chords["kit_section_root"]), list(chords["kit_section_tip"])
        self.member("crane_jib_chords", a, a + X * L)
        B = bpy.data.objects["crane_jib_bay"]["kit_bay_m"]
        n = max(1, round(L / B))
        bl = L / n

        def bay(c, x0):
            x = x0 + c.x * bl / B
            t = x / L
            w = root[0] + (tip[0] - root[0]) * t
            h = root[1] + (tip[1] - root[1]) * t
            return a + X * x + Y * (c.y * w) + Z * (c.z * h)
        for i in range(n):
            self._emit("crane_jib_bay", lambda c, x0=i * bl: bay(c, x0))
        end = a + X * L
        self._emit("crane_jib_head", lambda c: end + X * c.x + Y * c.y + Z * c.z)


def _v(xy, z):
    return Vector((xy[0], xy[1], z))


def quay(scene, name, paint, centre, gauge, ground, height, boom_height, outreach,
         backreach, boom_up):
    k = Crane(scene, name, paint)
    centre = Vector((*centre, 0)).to_2d()
    along, water = Vector((1, 0)), Vector((0, 1))
    wb, leg, girder = min(max(gauge * 0.6, 14.0), 20.0), 1.3, 2.2
    for side in (-1, 1):
        foot = centre + side * water * gauge / 2
        for end in (-1, 1):
            p = foot + end * along * wb / 2
            k.member("crane_leg", _v(p, ground + 0.9), _v(p, boom_height), leg, side=(1, 0, 0))
        k.box_member("crane_beam", foot, along, wb + 2.0, leg, ground + 0.1, ground + 0.9)
    portal = ground + min(14.0, 0.4 * (boom_height - ground))
    for end in (-1, 1):
        k.box_member("crane_beam", centre + end * along * wb / 2, water, gauge, 1.0, portal - 1.2, portal)
        k.box_member("crane_beam", centre + end * water * gauge / 2, along, wb, 1.0,
                     boom_height - 1.5, boom_height)
    sea, land = centre + water * gauge / 2, centre - water * gauge / 2
    hinge, back = sea + water * 2.0, land - water * backreach
    top = boom_height + girder
    k.member("crane_girder", _v(back, top - girder / 2), _v(hinge, top - girder / 2), 3.0, girder)
    if boom_up:
        length = max((height - top) / math.sin(math.radians(80)), 10.0)
        head = _v(hinge + water * length * math.cos(math.radians(80)),
                  top + length * math.sin(math.radians(80)))
        apex_z = top + 0.45 * (head.z - top)
    else:
        head = _v(hinge + water * max(outreach - 2.0, 10.0), top - girder / 2)
        apex_z = max(height, top + 8.0)
    start = _v(hinge, top - girder / 2)
    X, Y, Z, L = k.member("crane_boom", start, head, 3.0, girder)
    apex = _v(sea - water * 2.0, apex_z)
    for end in (-1, 1):
        k.member("crane_beam", _v(sea + end * along * wb / 2, top), apex, 0.9)
        k.member("crane_beam", _v(land + end * along * wb / 2, top), apex, 0.6)
    k.member("crane_stay", apex, _v(back, top), 0.3)
    for share in (0.5, 0.95):
        k.member("crane_stay", apex, start + share * (head - start), 0.3)
    k.thing("crane_house", _v(land - water * min(backreach, 8.0) / 2, top), water, (12, 6, 5))
    k.thing("crane_cab", _v(centre + water * gauge / 4, boom_height - 3.5), water, (5, 4, 3.5))
    # New in the kit: catwalks on the girder's and boom's side, trolley, spreader.
    gy = Vector((-1, 0, 0)) * 1.5
    k.catwalk(_v(back, boom_height + 0.3) + gy, _v(hinge, boom_height + 0.3) + gy)
    k.catwalk(start + Y * 1.5 - Z * 0.8, head + Y * 1.5 - Z * 0.8)
    if boom_up:
        at = back + water * 6.0
        k.thing("crane_trolley", _v(at, top), water)
        k.thing("crane_spreader", _v(at, boom_height - 3.0), water, rope_top=boom_height)
    else:
        at = hinge + water * 30.0
        k.thing("crane_trolley", _v(at, top), water)
        k.thing("crane_spreader", _v(at, ground + 22.0), water, rope_top=boom_height)
    return k


def gantry(scene, name, paint, centre, gauge, ground, height, overhang):
    k = Crane(scene, name, paint)
    centre = Vector(centre)
    along, across = Vector((1, 0)), Vector((0, 1))
    wb = min(max(gauge * 0.45, 5.0), 14.0)
    depth = min(max((height - ground) * 0.08, 1.0), 2.5)
    gtop = height - 2.0
    for side in (-1, 1):
        foot = centre + side * across * gauge / 2
        for end in (-1, 1):
            p = foot + end * along * wb / 2
            k.member("crane_leg", _v(p, ground + 0.9), _v(p, gtop - depth), 0.7)
        k.box_member("crane_beam", foot, along, wb + 2.0, 0.7, ground + 0.1, ground + 0.9)
    span = gauge + 2 * overhang + 1
    for end in (-1, 1):
        k.box_member("crane_girder", centre + end * along * wb / 2, across, span, 1.0, gtop - depth, gtop)
        k.box_member("crane_beam", centre + end * across * gauge / 2, along, wb, 0.6,
                     gtop - depth, gtop - depth + 0.8)
    # Catwalks on the outsides of both girders, +Y outward.
    for end in (-1, 1):
        c = centre + end * along * (wb / 2 + 0.5)
        a, b = c - across * span / 2, c + across * span / 2
        if end > 0:
            a, b = b, a
        k.catwalk(_v(a, gtop - depth + 0.1), _v(b, gtop - depth + 0.1))
    offset = 2.5
    at = centre + across * offset
    k.thing("crane_trolley", _v(at, gtop), across, (4.0, wb + 1.2, 2.0))
    k.thing("crane_cab", _v(centre + across * (offset + 3.0), gtop - depth - 2.2), across, (2, 2, 2.2))
    k.thing("crane_hook", _v(at, ground + 6.0), across, rope_top=gtop - depth)
    return k


def jib(scene, name, paint, centre, gauge, ground, height, tip):
    k = Crane(scene, name, paint)
    centre, tip = Vector(centre), Vector(tip)
    along, across = Vector((1, 0)), Vector((0, 1))
    rise = height - ground
    wb = min(max(gauge, 5.0), 10.0)
    portal = ground + min(max(0.25 * rise, 4.5), 10.0)
    for side in (-1, 1):
        foot = centre + side * across * gauge / 2
        for end in (-1, 1):
            p = foot + end * along * wb / 2
            k.member("crane_leg", _v(p, ground + 0.9), _v(p, portal), 0.7)
        k.box_member("crane_beam", foot, along, wb + 2.0, 0.7, ground + 0.1, ground + 0.9)
    k.box_member("crane_beam", centre, along, wb + 0.7, gauge + 0.7, portal, portal + 0.8)
    k.thing("crane_slew", _v(centre, portal + 0.8), along, (2.8, 2.8, 1.4))
    reach = tip.to_2d() - centre
    way = reach.normalized()
    floor, htop = portal + 2.2, portal + 5.7
    k.thing("crane_house", _v(centre - way * 1.5, floor), way, (8, 4, 3.5))
    k.thing("crane_counterweight", _v(centre - way * 6.5, floor + 0.3), way, (2.0, 3.6, 2.4))
    pivot = _v(centre + way * 2.5, htop - 1.0)
    apex = _v(centre - way * 1.0, max(htop + 5.0, pivot.z + 0.6 * (tip.z - pivot.z)))
    side = Vector((-way.y, way.x))
    for s in (-1, 1):
        k.member("crane_beam", _v(centre + way * 2.0 + s * side * 1.6, htop), apex, 0.4)
        k.member("crane_beam", _v(centre - way * 4.5 + s * side * 1.6, htop), apex, 0.4)
    k.jib(pivot, tip)
    k.member("crane_stay", apex, tip, 0.15)
    hook = max(ground + 2.0, portal)
    k.thing("crane_hook", _v(tip.to_2d(), hook - 0.8), way, rope_top=tip.z - 0.5)
    return k


def demo():
    scene = bpy.data.scenes.get("crane_demo") or bpy.data.scenes.new("crane_demo")
    for o in list(scene.collection.objects):
        me = o.data if o.type == "MESH" else None
        bpy.data.objects.remove(o)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)
    scene.world = bpy.data.worlds.get("World")
    cranes = [
        quay(scene, "quay_down", "Kraan_Blauw", (0, 0), 30.0, 0.0, 72.0, 39.8, 50.0, 15.0, False),
        quay(scene, "quay_up", "Kraan_Oranje", (60, 0), 30.0, 0.0, 95.0, 39.8, 50.0, 15.0, True),
        gantry(scene, "gantry", "Kraan_Geel", (125, 0), 20.0, 0.0, 25.0, 4.0),
        jib(scene, "jib", "Kraan_Rood", (170, 0), 8.0, 0.0, 35.0, (170, 22, 28)),
    ]
    cam = bpy.data.objects.new("crane_cam", bpy.data.cameras.new("crane_cam"))
    cam.data.lens, cam.data.clip_end = 30, 2000
    cam.location = (-70, -150, 70)
    cam.rotation_euler = (Vector((95, 15, 30)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam)
    scene.camera = cam
    sun = bpy.data.objects.new("crane_sun", bpy.data.lights.new("crane_sun", "SUN"))
    sun.data.energy = 3.5
    sun.rotation_euler = (math.radians(45), math.radians(15), math.radians(-30))
    scene.collection.objects.link(sun)
    return scene, {c.name: {"tris": c.tris, "objects": c.n, "per_part": dict(c.per)} for c in cranes}
