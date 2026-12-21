"""The Kit builder: lofts, lathes, sweeps and boxes into one bmesh per piece,
then its shading, UVs, object and glTF export.

UVs are a 0-1 box projection over the piece's bounds; the reader maps them
into the piece's atlas cell. Faces are one-sided (backface culling on every
material), so a flipped face shows as a hole.
"""
import contextlib
import math
import os
from collections import Counter
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

# map_pipeline/assets/kit, from map_pipeline/blender/kit/lib.py
KIT_DIR = str(Path(__file__).resolve().parents[2] / "assets" / "kit")
KIT_SCENE = "kit"

ATLAS = {
    "metal": (62, 64, 68), "wood": (124, 92, 58), "brick": (146, 96, 78),
    "concrete": (166, 164, 158), "hedge": (74, 102, 54), "paint": (96, 112, 104),
    "stone": (150, 146, 138), "glass": (128, 150, 160), "bronze": (70, 60, 40),
    "canvas": (222, 216, 200), "rattan": (156, 118, 74), "terracotta": (158, 92, 62),
    "red": (178, 42, 38), "white": (226, 226, 222), "black": (32, 33, 35),
    "water": (64, 104, 118), "green": (32, 84, 58), "blue": (30, 70, 140),
    "yellow": (226, 182, 40), "grey": (120, 124, 126), "orange": (238, 112, 22),
}
# Placeholders the reader swaps per object; the colour is a preview only.
SWAPS = {
    "swap_frame": (30, 70, 140),
    "swap_container": (178, 42, 38),
    "swap_crane": (40, 90, 170),
    "swap_canvas": (178, 42, 38),
}
METALLIC = {"metal", "grey"}
# The harbour's own materials (src/materials.py), already linear.
HARBOUR = {
    "Kraan_Blauw": (0.03, 0.1, 0.32), "Kraan_Oranje": (0.75, 0.22, 0.03),
    "Kraan_Groen": (0.06, 0.28, 0.14), "Kraan_Geel": (0.8, 0.58, 0.04),
    "Kraan_Rood": (0.5, 0.05, 0.04), "Kraan_Huis": (0.72, 0.73, 0.74),
    "Kraan_Kabel": (0.05, 0.05, 0.06),
}


def _lin(c):
    c /= 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def material(name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    if name in HARBOUR:
        rgba = (*HARBOUR[name], 1.0)
    else:
        rgb = ATLAS.get(name) or SWAPS.get(name) or (255, 0, 255)
        rgba = (*(_lin(float(c)) for c in rgb), 1.0)
    mat.diffuse_color = rgba
    mat.use_backface_culling = True     # a flipped face shows as a hole
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Metallic"].default_value = 0.5 if name in METALLIC else 0.0
        bsdf.inputs["Roughness"].default_value = 0.5
    return mat


# ---- sections and paths ------------------------------------------------------

def round_sec(r, n, turn=None):
    off = math.pi / n if turn is None else turn
    return [(r * math.cos(off + 2 * math.pi * k / n), r * math.sin(off + 2 * math.pi * k / n))
            for k in range(n)]


def rect_sec(w, h):
    """w across the path in its plane, h along the sweep's `up`."""
    return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]


def chamfer_rect(w, d, c, z):
    """A ring of 8 points: a w x d half-size rectangle, corners cut by c, at height z."""
    return [(-w + c, -d, z), (w - c, -d, z), (w, -d + c, z), (w, d - c, z),
            (w - c, d, z), (-w + c, d, z), (-w, d - c, z), (-w, -d + c, z)]


def arc(center, radius, u, v, a0, a1, n):
    c, u, v = Vector(center), Vector(u), Vector(v)
    t0, t1 = math.radians(a0), math.radians(a1)
    return [c + radius * (math.cos(t) * u + math.sin(t) * v)
            for t in (t0 + (t1 - t0) * i / n for i in range(n + 1))]


def _basis(t, up):
    t = t.normalized()
    side = t.cross(up)
    for ref in (Vector((1, 0, 0)), Vector((0, 1, 0))):
        if side.length > 1e-6:
            break
        side = t.cross(ref)
    side.normalize()
    return side, side.cross(t).normalized()


# ---- the builder -------------------------------------------------------------

class Kit:
    def __init__(self, name):
        self.name = name
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")
        self.L_prim = self.bm.faces.layers.int.new("prim")
        self.L_smooth = self.bm.faces.layers.float.new("smooth")
        self.mats = []
        self.prim = 0

    def slot(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def _face(self, verts, mat, smooth):
        f = self.bm.faces.new(verts)
        f.material_index = self.slot(mat)
        f[self.L_prim] = self.prim
        f[self.L_smooth] = smooth
        return f

    def _done(self, faces):
        self.prim += 1
        return faces

    # A loft joins rings of the same length; the rings run counter-clockwise
    # seen from where the loft is heading, so every face points outward.
    def loft(self, rings, mats, smooth=40.0, cap0=False, cap1=False, closed=False, cap_mat=None):
        vs = [[self.bm.verts.new(Vector(p)) for p in ring] for ring in rings]
        n = len(vs[0])
        segs = len(vs) if closed else len(vs) - 1
        mats = [mats] * segs if isinstance(mats, str) else list(mats)
        faces = []
        for i in range(segs):
            lo, hi = vs[i], vs[(i + 1) % len(vs)]
            for k in range(n):
                m = (k + 1) % n
                faces.append(self._face((lo[k], lo[m], hi[m], hi[k]), mats[i], smooth))
        if cap0:
            faces.append(self._face(list(reversed(vs[0])), cap_mat or mats[0], 0.0))
        if cap1:
            faces.append(self._face(vs[-1], cap_mat or mats[-1], 0.0))
        return self._done(faces)

    def lathe(self, profile, sides, mats, center=(0.0, 0.0), sx=1.0, sy=1.0,
              cap_top=True, cap_bottom=False, smooth=40.0, turn=None, cap_mat=None):
        """Rings of (z, radius) around a vertical axis; mats per segment."""
        cx, cy = center
        sec = round_sec(1.0, sides, turn)
        rings = [[(cx + sx * r * a, cy + sy * r * b, z) for a, b in sec] for z, r in profile]
        return self.loft(rings, mats, smooth, cap0=cap_bottom, cap1=cap_top, cap_mat=cap_mat)

    @staticmethod
    def _frames(pts, up, closed=False):
        """Each path point with its (side, up) pair, the section's plane."""
        n = len(pts)
        for i, p in enumerate(pts):
            if closed:
                t = pts[(i + 1) % n] - pts[i - 1]
            elif i == 0:
                t = pts[1] - pts[0]
            elif i == n - 1:
                t = pts[-1] - pts[-2]
            else:
                t = (pts[i + 1] - p).normalized() + (p - pts[i - 1]).normalized()
            yield (p, *_basis(t, up))

    def sweep(self, path, sec, mats, up=(0, 0, 1), smooth=40.0, caps=True, closed=False):
        """A section swept along a path. `up` steadies the section's turn."""
        sec = list(reversed(sec))          # clockwise in (side, up) = outward faces
        pts = [Vector(p) for p in path]
        rings = [[p + side * a + u * b for a, b in sec]
                 for p, side, u in self._frames(pts, Vector(up), closed)]
        open_ends = caps and not closed
        return self.loft(rings, mats, smooth, cap0=open_ends, cap1=open_ends, closed=closed)

    def taper(self, path, radii, sides, mats, up=(0, 0, 1), smooth=70.0, cap0=False,
              cap1=False, squash=1.0, turn=None):
        """A round section along a path, its radius at each point: limbs,
        hands, shoes. `squash` flattens it along the section's `up`."""
        sec = list(reversed(round_sec(1.0, sides, turn)))
        pts = [Vector(p) for p in path]
        rings = [[p + side * (a * r) + u * (b * r * squash) for a, b in sec]
                 for (p, side, u), r in zip(self._frames(pts, Vector(up)), radii)]
        return self.loft(rings, mats, smooth, cap0=cap0, cap1=cap1)

    def panel(self, pts, mat, out):
        """One flat face, turned to face `out`: a plaque, a louvre, a window."""
        vs = [self.bm.verts.new(Vector(p)) for p in pts]
        f = self._face(vs, mat, 0.0)
        f.normal_update()
        if f.normal.dot(Vector(out)) < 0:
            f.normal_flip()
        return self._done([f])

    def tube(self, p0, p1, r, sides, mat, caps=True, smooth=70.0, up=(0, 0, 1)):
        return self.sweep([p0, p1], round_sec(r, sides), mat, up=up, smooth=smooth, caps=caps)

    def bar(self, p0, p1, w, h, mat, up=(0, 0, 1), caps=True):
        return self.sweep([p0, p1], rect_sec(w, h), mat, up=up, smooth=0.0, caps=caps)

    def torus(self, center, u, v, radius, sec, segs, mat, smooth=70.0, a0=0.0, a1=360.0, caps=True):
        """A section swept round an arc in the (u, v) plane, a0..a1 degrees from u."""
        closed = abs((a1 - a0) - 360.0) < 1e-6
        pts = arc(center, radius, u, v, a0, a1, segs)
        if closed:
            pts = pts[:-1]
        axis = Vector(u).cross(Vector(v))
        return self.sweep(pts, sec, mat, up=axis, smooth=smooth, caps=caps, closed=closed)

    def obox(self, center, ax, ay, az, size, mat, mats=None, skip=()):
        """A box on axes ax, ay, az (right-handed). Faces: +x -x +y -y top bottom."""
        c = Vector(center)
        ax, ay, az = (Vector(a).normalized() for a in (ax, ay, az))
        hx, hy, hz = (s / 2.0 for s in size)
        mats = mats or {}

        def P(i, j, k):
            return self.bm.verts.new(c + ax * (i * hx) + ay * (j * hy) + az * (k * hz))

        lo = [P(-1, -1, -1), P(1, -1, -1), P(1, 1, -1), P(-1, 1, -1)]
        hi = [P(-1, -1, 1), P(1, -1, 1), P(1, 1, 1), P(-1, 1, 1)]
        faces = []
        for key, (i, j) in {"-y": (0, 1), "+x": (1, 2), "+y": (2, 3), "-x": (3, 0)}.items():
            if key not in skip:
                faces.append(self._face((lo[i], lo[j], hi[j], hi[i]), mats.get(key, mat), 0.0))
        if "top" not in skip:
            faces.append(self._face(hi, mats.get("top", mat), 0.0))
        if "bottom" not in skip:
            faces.append(self._face(list(reversed(lo)), mats.get("bottom", mat), 0.0))
        for v in lo + hi:
            if not v.link_faces:
                self.bm.verts.remove(v)
        return self._done(faces)

    def box(self, base, size, mat, rot=0.0, mats=None, skip=()):
        """A box standing on base = (x, y, z bottom), turned `rot` about Z."""
        x, y, z0 = base
        ca, sa = math.cos(rot), math.sin(rot)
        return self.obox((x, y, z0 + size[2] / 2.0), (ca, sa, 0), (-sa, ca, 0), (0, 0, 1),
                         size, mat, mats, skip)

    def prism(self, poly, axis, a0, a1, mat, smooth=0.0, cap_mat=None):
        """A 2D outline extruded from a0 to a1 along 'x' (outline in y, z),
        'y' (outline in x, z) or 'z' (outline in x, y)."""
        area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1]))
        pts = list(poly) if area > 0 else list(reversed(poly))
        if axis == "x":
            to3 = lambda p, q, s: (s, p, q)
        elif axis == "y":
            pts = list(reversed(pts))       # (x, z) is left-handed about +y
            to3 = lambda p, q, s: (p, s, q)
        else:
            to3 = lambda p, q, s: (p, q, s)
        rings = [[to3(p, q, s) for p, q in pts] for s in (a0, a1)]
        return self.loft(rings, mat, smooth, cap0=True, cap1=True, cap_mat=cap_mat)

    def recolor(self, faces, mat, test):
        for f in faces:
            f.normal_update()
            if test(f):
                f.material_index = self.slot(mat)

    # ---- finish: shading, UVs, the object ------------------------------------

    def finish(self, budget, stretch_z=None, extra=None, collection=None):
        bm = self.bm
        bm.normal_update()
        for f in bm.faces:
            f.smooth = True
        for e in bm.edges:
            fs = e.link_faces
            if len(fs) != 2:
                continue
            a, b = fs
            limit = min(a[self.L_smooth], b[self.L_smooth])
            same = a[self.L_prim] == b[self.L_prim]
            e.smooth = same and e.calc_face_angle(0.0) < math.radians(limit)

        co = [v.co for v in bm.verts]
        mn = [min(c[i] for c in co) for i in range(3)]
        ext = [max(max(c[i] for c in co) - mn[i], 1e-6) for i in range(3)]
        for f in bm.faces:
            n = f.normal
            ax = max(range(3), key=lambda i: abs(n[i]))
            i, j = ((1, 2), (0, 2), (0, 1))[ax]
            for loop in f.loops:
                c = loop.vert.co
                loop[self.uv].uv = ((c[i] - mn[i]) / ext[i], (c[j] - mn[j]) / ext[j])

        mesh = bpy.data.meshes.get(self.name) or bpy.data.meshes.new(self.name)
        mesh.materials.clear()              # slots first: clearing later resets indices
        for m in self.mats:
            mesh.materials.append(material(m))
        bm.to_mesh(mesh)
        bm.free()
        for attr in ("prim", "smooth"):
            a = mesh.attributes.get(attr)
            if a:
                mesh.attributes.remove(a)
        mesh.update()

        scene = kit_scene()
        coll_name = collection or self.name
        coll = bpy.data.collections.get(coll_name)
        if coll is None:
            coll = bpy.data.collections.new(coll_name)
            scene.collection.children.link(coll)
        obj = bpy.data.objects.get(self.name)
        if obj is None:
            obj = bpy.data.objects.new(self.name, mesh)
            coll.objects.link(obj)
        obj.data = mesh
        obj.location, obj.rotation_euler, obj.scale = (0, 0, 0), (0, 0, 0), (1, 1, 1)
        for key in [k for k in obj.keys() if k.startswith("kit_")]:
            del obj[key]
        obj["kit_budget"] = budget
        if stretch_z:
            obj["kit_stretch_z"] = [float(z) for z in stretch_z]
        for key, value in (extra or {}).items():
            obj[key] = value

        mesh.calc_loop_triangles()
        per = Counter(self.mats[t.material_index] for t in mesh.loop_triangles)
        tris = len(mesh.loop_triangles)
        return {"name": self.name, "tris": tris, "budget": budget, "ok": tris <= budget,
                "dims": [round(d, 3) for d in obj.dimensions], "per_mat": dict(per)}


# ---- scenes and export -------------------------------------------------------

def lineup(rows):
    """Collection instances of the pieces, side by side, in a 'lineup' scene."""
    scene = bpy.data.scenes.get("lineup") or bpy.data.scenes.new("lineup")
    for o in list(scene.collection.objects):
        if o.name.startswith("show_"):
            bpy.data.objects.remove(o)
    for y, names, gap in rows:
        x = 0.0
        for name in names:
            obj = bpy.data.objects[name]
            w = obj.dimensions.x
            e = bpy.data.objects.new("show_" + name, None)
            e.instance_type = "COLLECTION"
            e.instance_collection = bpy.data.collections[name]
            e.location = (x + w / 2.0, y, 0.0)
            scene.collection.objects.link(e)
            x += w + gap
    return scene


def kit_scene():
    return bpy.data.scenes.get(KIT_SCENE) or bpy.data.scenes.new(KIT_SCENE)


def _export_objects(objs, path):
    """The objects alone into one .glb: Y up, normals, UVs, materials and the
    kit_* custom properties as node extras. Works in the GUI and in
    ``blender --background``, which has no window to switch scenes in."""
    scene = kit_scene()
    layer = scene.view_layers[0]
    if bpy.context.window is not None:
        bpy.context.window.scene = scene
        context = contextlib.nullcontext()
    else:
        context = bpy.context.temp_override(scene=scene, view_layer=layer)
    with context:
        for o in scene.objects:
            o.select_set(False, view_layer=layer)
        for o in objs:
            o.select_set(True, view_layer=layer)
        layer.objects.active = objs[0]
        bpy.ops.export_scene.gltf(
            filepath=path, export_format="GLB", use_selection=True,
            export_yup=True, export_apply=True, export_texcoords=True,
            export_normals=True, export_materials="EXPORT",
            export_cameras=False, export_lights=False, export_extras=True,
        )
        for o in objs:
            o.select_set(False, view_layer=layer)
    return os.path.getsize(path)


def export(names, out_dir=None):
    """One .glb per piece, named after it."""
    out = out_dir or KIT_DIR
    return {name: _export_objects([bpy.data.objects[name]], os.path.join(out, name + ".glb"))
            for name in names}


def export_collection(collection, file_name, out_dir=None):
    """Every object of a collection into one .glb, a node each (the crane kit)."""
    objs = sorted(bpy.data.collections[collection].objects, key=lambda o: o.name)
    path = os.path.join(out_dir or KIT_DIR, file_name + ".glb")
    return {file_name: _export_objects(objs, path)}
