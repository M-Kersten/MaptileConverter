"""What fills the openings: frames, glass, sills, bars, door leaves and steps,
the piers, stall risers and sign boards of a shop front (package B3).

Every opening is a hole in its wall closed by a panel at the back of its
reveal (`reveals.Recess`), and the panel is its glass (`walls.panel_material`).
The parts stand in front of the panel, each a box in the opening's own
frame: `s` along the wall from the rim's left edge, `z` up from its foot,
`e` out of the wall from its face, so the panel lies at ``e = -depth``. A
box leaves out the faces that lie against the wall, the panel or the reveal
(`Boxes`), and every face it keeps faces out of it.

* A window: a frame round the panel, the bars its era has (Appendix B: a
  cross before 1920, a row of top lights to 1945, one pane after, a
  mullion where a pane would be too wide), and a sill standing out of the
  wall under it, stone or, after 2000, aluminium in the frame's colour.
* A door: jambs and a head; the leaf just in front of the panel, as
  `doors.door_style` says: painted with raised panels, glazed between
  stiles, flush steel, or boarded in its building's own cladding with
  ledges; a fanlight over a tall one, two leaves on a wide one, and a step
  where its foot stands above the ground in front of it.
* A shop front: a frame, a top light and mullions round each pane, a stall
  riser under it, a pier on each strip of wall between two panes and at
  either end, and the sign board standing out of the wall with a cornice.
* A roller door, an office's window band, a church's lancet, a
  glasshouse: a frame and mullions or, on the roller door, the slats of its
  panel; no sill.

Sizes are by era (`ERA_PARTS`) where nothing measured them; colours come from
the layout (`Recess.layout`): frames in its frame colour, doors in its door
colour, the sign board in the shop's (`walls.panel_material`). Gutters,
roof trims and plinths are `edges`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ..doors import door_style, leaves
from ..materials import material as table_row
from .materials import WallMaterial, merge_tints, wall_material

# Which faces of a box are kept.
FRONT, BACK, TOP, BOTTOM, LEFT, RIGHT = 1, 2, 4, 8, 16, 32
# A box standing on a wall: all but its back.
ON_WALL = FRONT | TOP | BOTTOM | LEFT | RIGHT
# What the triangles are, for the counts: "name" is the shop's name on a
# sign board (`shop_names`).
PART_KINDS = ("frame", "bar", "sill", "leaf", "step", "pier", "riser", "fascia", "gutter", "trim",
              "plinth", "name")

FRAME_MATERIAL = "Kozijn"
DOOR_MATERIAL = "Deur"
STEEL_MATERIAL = "Staaldeur"
STONE_MATERIAL = "Dorpel"
RISER_MATERIAL = "Plint"
# Rows whose photograph's boards or ribs run level, turned to stand on a leaf.
TURNED_ROWS = frozenset({"Gevel_Hout"})


class EraParts(NamedTuple):
    """A window's parts in an era (Appendix B where nothing measured them)."""

    frame_m: float  # the frame's width seen from outside
    bars: str  # "cross" (a mullion and a transom), "toplight" (a transom), "none"
    sill: tuple  # height, how far it stands out, how far past the rim either side
    sill_row: str | None  # None: aluminium, in the frame's colour
    plinth_m: float  # the plinth along the wall's foot (`edges`)


ERA_PARTS = {
    "historic": EraParts(0.08, "cross", (0.10, 0.05, 0.06), STONE_MATERIAL, 0.5),
    "interbellum": EraParts(0.07, "toplight", (0.08, 0.05, 0.05), STONE_MATERIAL, 0.45),
    "postwar": EraParts(0.06, "none", (0.06, 0.04, 0.03), STONE_MATERIAL, 0.4),
    "modern": EraParts(0.07, "none", (0.06, 0.04, 0.03), STONE_MATERIAL, 0.35),
    "contemporary": EraParts(0.05, "none", (0.03, 0.04, 0.01), None, 0.3),
}
# How far a frame stands out of the panel, a bar, a leaf; what a frame keeps
# behind the wall's face.
FRAME_DEPTH_M, BAR_DEPTH_M, LEAF_DEPTH_M, FRAME_BEHIND_M = 0.06, 0.04, 0.035, 0.01
BAR_M = 0.05
# A historic window's transom, as a share of its height; a top light's
# height; a pane wider than this gets a mullion.
CROSS_AT, TOPLIGHT_M, MAX_PANE_M = 0.62, 0.35, 1.6
# A sill's top stands this far over the rim's foot, so it covers the reveal.
SILL_RISE_M = 0.015
# Doors: a fanlight over one this tall; raised panels this far proud, this
# far in from the leaf's edge; a glazed leaf's stiles and kick rail; a
# boarded one's ledges; a step's tread and rise.
FANLIGHT_FROM_M, FANLIGHT_M = 2.25, 0.4
PANEL_PROUD_M, PANEL_INSET_M = 0.025, 0.12
STILE_M, KICK_M = 0.1, 0.22
LEDGE_M, LEDGE_PROUD_M = 0.12, 0.02
STEP_TREAD_M, STEP_RISE_M, STEP_MIN_M, STEP_MAX_M = 0.3, 0.18, 0.06, 1.0
# Shop fronts: a top light over glass this tall, panes this wide at most;
# the stall riser's and the piers' depth, a pier between two panes this
# narrow at most, and one this wide at either end; the sign board and its
# cornice.
SHOP_TOPLIGHT_FROM_M, SHOP_TOPLIGHT_M, SHOP_PANE_M = 2.0, 0.45, 2.2
RISER_DEPTH_M, PIER_DEPTH_M, PIER_MAX_M, PIER_END_M = 0.04, 0.06, 1.5, 0.3
FASCIA_DEPTH_M, FASCIA_PAST_M, CORNICE_M, CORNICE_DEPTH_M = 0.09, 0.05, 0.06, 0.14
# Roller doors: guides and the coil's box; office bands; a church's stone
# frame and its transoms; a glasshouse's glazing bars.
ROLLER_SIDE_M, ROLLER_HEAD_M = 0.1, 0.3
BAND_FRAME_M, BAND_MULLION_FROM_M = 0.06, 1.2
LANCET_FRAME_M, LANCET_TRANSOM_EVERY_M = 0.12, 1.5
GLASSHOUSE_FRAME_M, GLASSHOUSE_BAR_EVERY_M = 0.05, 1.2


@dataclass
class PartMesh:
    """The parts as the buildings file stores them: per triangle its
    building, its material (an index into the walls' list), its UVs in
    metres over its row's size, what part it is (`PART_KINDS`) and the
    opening it belongs to (an index into `WallMesh.openings`, -1 for a
    gutter, a trim or a plinth)."""

    tris: np.ndarray
    building: np.ndarray
    material: np.ndarray
    uv: np.ndarray
    kind: np.ndarray
    opening: np.ndarray

    @property
    def counts(self) -> dict[str, int]:
        found = np.bincount(self.kind, minlength=len(PART_KINDS)) if len(self.kind) else ()
        return {name: int(n) for name, n in zip(PART_KINDS, found) if n}


@dataclass
class Boxes:
    """Boxes standing on walls and roofs, each in a frame (origin, along, out:
    3D, along and out level), made into triangles all at once (`mesh`)."""

    frames: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    materials: dict = field(default_factory=dict)

    def frame(self, origin, along, out) -> int:
        self.frames.append(np.concatenate([np.asarray(v, dtype=np.float64) for v in (origin, along, out)]))
        return len(self.frames) - 1

    def add(self, frame: int, s, e, z, faces: int, material: WallMaterial, kind: str, building: int,
            ground: float, turned: bool = False, opening: int = -1) -> None:
        if s[1] - s[0] < 1e-4 or z[1] - z[0] < 1e-4 or e[1] < e[0]:
            return
        slot = self.materials.setdefault(material, len(self.materials))
        self.rows.append((frame, *s, *e, *z, faces, slot, PART_KINDS.index(kind), building, ground,
                          float(turned), opening))

    def mesh(self, slot_of, origin=(0.0, 0.0)) -> PartMesh:
        """The triangles, each material's slot given by `slot_of`."""
        if not self.rows:
            return PartMesh(np.zeros((0, 3, 3)), np.zeros(0, np.int32), np.zeros(0, np.int16),
                            np.zeros((0, 3, 2), np.float32), np.zeros(0, np.int8), np.zeros(0, np.int32))
        rows = np.asarray(self.rows, dtype=np.float64)
        frames = np.asarray(self.frames)[rows[:, 0].astype(np.int64)]
        o, a, u = frames[:, :3], frames[:, 3:6], frames[:, 6:9]
        s0, s1, e0, e1, z0, z1 = rows[:, 1:7].T
        faces = rows[:, 7].astype(np.int64)
        keys = list(self.materials)
        slots = np.array([slot_of(m) for m in keys], dtype=np.int16)
        size = np.array([max(table_row(m.row).size_m, 1.0 if not table_row(m.row).texture else 0.1)
                         for m in keys])
        mat = rows[:, 8].astype(np.int64)
        up = np.array([0.0, 0.0, 1.0])

        def at(on, s, e, z):
            return o[on] + s[on, None] * a[on] + e[on, None] * u[on] + z[on, None] * up

        # Per face: its four corners, the way it faces, its UV axes.
        sides = {
            FRONT: ((s0, e1, z0), (s1, e1, z0), (s1, e1, z1), (s0, e1, z1), u, "sz"),
            BACK: ((s0, e0, z0), (s1, e0, z0), (s1, e0, z1), (s0, e0, z1), -u, "sz"),
            TOP: ((s0, e0, z1), (s1, e0, z1), (s1, e1, z1), (s0, e1, z1), up, "se"),
            BOTTOM: ((s0, e0, z0), (s1, e0, z0), (s1, e1, z0), (s0, e1, z0), -up, "se"),
            LEFT: ((s0, e0, z0), (s0, e1, z0), (s0, e1, z1), (s0, e0, z1), -a, "ez"),
            RIGHT: ((s1, e0, z0), (s1, e1, z0), (s1, e1, z1), (s1, e0, z1), a, "ez"),
        }
        shift = np.array([origin[0], origin[1], 0.0])
        names = ("tris", "building", "material", "uv", "kind", "opening")
        out = {k: [] for k in names}
        for bit, (*corners, normal, axes) in sides.items():
            on = (faces & bit) > 0
            if bit in (TOP, BOTTOM):
                on &= e1 - e0 > 1e-4
            if bit in (LEFT, RIGHT):
                on &= e1 - e0 > 1e-4
            if not on.any():
                continue
            q = [at(on, *corner) for corner in corners]
            tris = np.concatenate([np.stack([q[0], q[1], q[2]], axis=1), np.stack([q[0], q[2], q[3]], axis=1)])
            want = np.concatenate([normal[on] if normal.ndim == 2 else np.tile(normal, (on.sum(), 1))] * 2)
            n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            flip = (n * want).sum(axis=1) < 0
            tris[flip] = tris[flip][:, ::-1]
            pick = np.concatenate([np.flatnonzero(on)] * 2)
            p = tris - shift
            along = (p * a[pick][:, None, :]).sum(axis=2)
            outward = (p * u[pick][:, None, :]).sum(axis=2)
            height = p[:, :, 2] - rows[pick, 11][:, None]
            first, second = {"sz": (along, height), "se": (along, outward), "ez": (outward, height)}[axes]
            uv = np.stack([first, second], axis=-1) / size[mat[pick]][:, None, None]
            turned = rows[pick, 12] > 0
            uv[turned] = uv[turned][:, :, ::-1]
            out["tris"].append(tris)
            out["building"].append(rows[pick, 10].astype(np.int32))
            out["material"].append(slots[mat[pick]])
            out["uv"].append(uv.astype(np.float32))
            out["kind"].append(rows[pick, 9].astype(np.int8))
            out["opening"].append(rows[pick, 13].astype(np.int32))
        return PartMesh(*(np.concatenate(out[k]) for k in names))


def _tinted(row: str, rgb) -> WallMaterial:
    return wall_material(row, rgb)


class _Opening:
    """One opening's frame on the boxes and what its parts share."""

    def __init__(self, boxes: Boxes, recess, ground: float, index: int):
        self.boxes, self.r, self.index = boxes, recess, index
        self.f = boxes.frame(recess.origin, recess.along, -np.asarray(recess.inward))
        self.w, self.h, self.e0 = float(recess.width), float(recess.height), -float(recess.depth)
        self.building, self.ground = int(recess.building), ground

    def add(self, s, e, z, faces, material, kind, turned=False):
        self.boxes.add(self.f, s, e, z, faces, material, kind, self.building, self.ground, turned,
                       self.index)

    def depth(self, wanted: float) -> float:
        """How far a part may stand out of the panel: never past the wall."""
        return max(0.005, min(wanted, -self.e0 - FRAME_BEHIND_M))

    def frame(self, material, side, *, head=None, bottom=True, depth=FRAME_DEPTH_M):
        w, h, e0 = self.w, self.h, self.e0
        e = (e0, e0 + self.depth(depth))
        head = side if head is None else head
        self.add((0.0, side), e, (0.0, h), FRONT | RIGHT, material, "frame")
        self.add((w - side, w), e, (0.0, h), FRONT | LEFT, material, "frame")
        self.add((side, w - side), e, (h - head, h), FRONT | BOTTOM, material, "frame")
        if bottom:
            self.add((side, w - side), e, (0.0, side), FRONT | TOP, material, "frame")

    def mullion(self, material, s, z0, z1, width=BAR_M, depth=BAR_DEPTH_M, kind="bar"):
        e = (self.e0, self.e0 + self.depth(depth))
        self.add((s - width / 2, s + width / 2), e, (z0, z1), FRONT | LEFT | RIGHT, material, kind)

    def transom(self, material, z, s0, s1, width=BAR_M, depth=BAR_DEPTH_M):
        e = (self.e0, self.e0 + self.depth(depth))
        self.add((s0, s1), e, (z - width / 2, z + width / 2), FRONT | TOP | BOTTOM, material, "bar")

    def panes(self, material, side, widest, depth=BAR_DEPTH_M, z0=None, z1=None):
        """Mullions so no pane is wider than `widest`."""
        inner = self.w - 2 * side
        n = max(1, math.ceil(inner / widest - 1e-6))
        for k in range(1, n):
            self.mullion(material, side + k * inner / n, side if z0 is None else z0,
                         self.h - side if z1 is None else z1, depth=depth)


def _window(op: _Opening, era: EraParts, frame_m: WallMaterial) -> None:
    side, w, h = era.frame_m, op.w, op.h
    op.frame(frame_m, side)
    if era.bars == "cross" and h >= 1.0:
        op.transom(frame_m, CROSS_AT * h, side, w - side)
    if era.bars == "toplight" and h >= 1.2:
        op.transom(frame_m, h - side - TOPLIGHT_M, side, w - side)
    if era.bars == "cross" and w >= 0.6 or era.bars == "toplight" and w >= 1.2:
        op.mullion(frame_m, w / 2, side, h - side)
    else:
        op.panes(frame_m, side, MAX_PANE_M)
    sill_h, sill_out, past = era.sill
    sill = WallMaterial(era.sill_row, None) if era.sill_row else frame_m
    op.add((-past, w + past), (op.e0, sill_out), (-sill_h, SILL_RISE_M), ON_WALL, sill, "sill")


def _door(op: _Opening, era: EraParts, frame_m: WallMaterial, layout, archetype: int, wall,
          front_ground: float | None) -> None:
    style = door_style(archetype, layout.ground)
    w, h, e0 = op.w, op.h, op.e0
    side = BAND_FRAME_M if style in ("steel", "boarded") else max(era.frame_m, 0.07)
    leaf_m = {"panelled": _tinted(DOOR_MATERIAL, layout.door_rgb), "glazed": frame_m,
              "steel": WallMaterial(STEEL_MATERIAL, None), "boarded": wall}[style]
    if style == "steel":
        frame_m = leaf_m
    elif style == "boarded":
        frame_m = wall
    op.frame(frame_m, side, bottom=False)
    top = h - side
    if style in ("panelled", "glazed") and h >= FANLIGHT_FROM_M:
        top = h - side - FANLIGHT_M
        op.transom(frame_m, top, side, w - side, width=0.07, depth=FRAME_DEPTH_M)
        top -= 0.035
    leaf_e = (e0, e0 + op.depth(LEAF_DEPTH_M))
    n = leaves(archetype, w)
    inner = w - 2 * side
    each = [(side + k * inner / n, side + (k + 1) * inner / n) for k in range(n)]
    turned = style == "boarded" and wall.row in TURNED_ROWS
    if style == "glazed":
        for a, b in each:  # stiles and rails round the glass, a kick rail at its foot
            op.add((a, a + STILE_M), leaf_e, (0.0, top), FRONT | RIGHT, leaf_m, "leaf")
            op.add((b - STILE_M, b), leaf_e, (0.0, top), FRONT | LEFT, leaf_m, "leaf")
            op.add((a + STILE_M, b - STILE_M), leaf_e, (top - STILE_M, top), FRONT | BOTTOM, leaf_m, "leaf")
            op.add((a + STILE_M, b - STILE_M), leaf_e, (0.0, KICK_M), FRONT | TOP, leaf_m, "leaf")
    else:
        op.add((side, w - side), (e0, leaf_e[1]), (0.0, top), FRONT, leaf_m, "leaf", turned)
    proud = (leaf_e[1], leaf_e[1] + (PANEL_PROUD_M if style == "panelled" else LEDGE_PROUD_M))
    for a, b in each:
        if style == "panelled":
            inset = min(PANEL_INSET_M, 0.2 * (b - a))
            for z0, z1 in ((0.15, 0.42 * top), (0.5 * top, top - 0.15)):
                op.add((a + inset, b - inset), proud, (z0, z1), ON_WALL, leaf_m, "leaf")
        elif style == "boarded":
            for z in (0.2 * top, 0.8 * top):
                op.add((a + 0.05, b - 0.05), proud, (z - LEDGE_M / 2, z + LEDGE_M / 2), ON_WALL, wall, "leaf")
    if n > 1:
        op.mullion(frame_m, side + inner / 2, 0.0, top, width=0.06, depth=LEAF_DEPTH_M + 0.01, kind="leaf")
    if front_ground is not None:
        rise = float(op.r.origin[2]) - front_ground
        if STEP_MIN_M <= rise <= STEP_MAX_M:
            steps = max(1, math.ceil(rise / STEP_RISE_M - 0.3))
            for k in range(steps):  # from the top down, each wider and further out
                past = 0.1 + 0.01 * k
                op.add((-past, w + past), (0.0, (k + 1) * STEP_TREAD_M), (-rise - 0.05, -k * rise / steps),
                       FRONT | TOP | LEFT | RIGHT, WallMaterial(STONE_MATERIAL, None), "step")


def _shop(op: _Opening, frame_m: WallMaterial, layout) -> None:
    side = 0.07
    op.frame(frame_m, side)
    head = op.h - side
    if op.h >= SHOP_TOPLIGHT_FROM_M:
        head = op.h - side - SHOP_TOPLIGHT_M
        op.transom(frame_m, head, side, op.w - side, width=0.06)
    op.panes(frame_m, side, SHOP_PANE_M)
    foot = float(layout.ground_z) - float(op.r.origin[2])
    if foot < -0.05:
        op.add((0.0, op.w), (0.0, RISER_DEPTH_M), (foot - 0.05, 0.0), FRONT | TOP | LEFT | RIGHT,
               WallMaterial(RISER_MATERIAL, None), "riser")


def _fascia(op: _Opening, frame_m: WallMaterial, board: WallMaterial) -> None:
    w, h = op.w, op.h
    op.add((-FASCIA_PAST_M, w + FASCIA_PAST_M), (0.0, FASCIA_DEPTH_M), (-0.03, h), ON_WALL, board, "fascia")
    past = FASCIA_PAST_M + 0.03
    op.add((-past, w + past), (0.0, CORNICE_DEPTH_M), (h, h + CORNICE_M), ON_WALL, frame_m, "fascia")


def _kind_frame(op: _Opening, kind: str, frame_m: WallMaterial, era: EraParts) -> None:
    """A roller door's guides and coil box, an office band's frame and
    mullion, a church window's stone frame, bars and sill, a glasshouse's
    glazing bars."""
    if kind == "roller":
        op.frame(frame_m, ROLLER_SIDE_M, head=ROLLER_HEAD_M, bottom=False, depth=0.1)
    elif kind == "band":
        op.frame(frame_m, BAND_FRAME_M)
        if op.w >= BAND_MULLION_FROM_M:
            op.mullion(frame_m, op.w / 2, BAND_FRAME_M, op.h - BAND_FRAME_M, width=BAND_FRAME_M)
    elif kind in ("lancet", "arched"):
        stone = WallMaterial(STONE_MATERIAL, None)
        side = min(LANCET_FRAME_M, 0.2 * op.w)
        op.frame(stone, side, depth=0.1)
        if op.w >= 0.9:
            op.mullion(stone, op.w / 2, side, op.h - side, width=0.08, depth=0.08)
        z = LANCET_TRANSOM_EVERY_M
        while z < op.h - 0.5:
            op.transom(frame_m, z, side, op.w - side, width=0.03, depth=0.03)
            z += LANCET_TRANSOM_EVERY_M
        sill_h, sill_out, past = ERA_PARTS["historic"].sill
        op.add((-past, op.w + past), (op.e0, sill_out), (-sill_h, SILL_RISE_M), ON_WALL, stone, "sill")
    elif kind == "glass":
        op.frame(frame_m, GLASSHOUSE_FRAME_M, depth=0.02)
        op.panes(frame_m, GLASSHOUSE_FRAME_M, GLASSHOUSE_BAR_EVERY_M, depth=0.015)


def _piers(boxes: Boxes, recesses: list, wall: WallMaterial, ground: float) -> None:
    """The piers of one shop front: on each strip of wall between two of its
    panes or its door, and at either end, from the foot to the sign board."""
    shop = [r for r in recesses if r.kind == "shop" or (r.kind == "door" and r.layout.ground == "shop")]
    if not shop:
        return
    first = min(shop, key=lambda r: float(np.dot(r.origin[:2], r.along[:2])))
    s_of = {id(r): float(np.dot(r.origin[:2] - first.origin[:2], first.along[:2])) for r in shop}
    shop.sort(key=lambda r: s_of[id(r)])
    layout, face = first.layout, first.face
    fascia = [r for r in recesses if r.kind == "fascia"]
    top = (min(float(r.origin[2]) for r in fascia) - 0.03 if fascia
           else max(float(r.origin[2] + r.height) for r in shop) + 0.1) - float(first.origin[2])
    foot = float(layout.ground_z) - float(first.origin[2]) - 0.05
    left = float(np.dot(first.origin[:2] - np.asarray(face.start), first.along[:2]))
    f = boxes.frame(first.origin, first.along, -np.asarray(first.inward))
    strips = [(s_of[id(a)] + a.width, s_of[id(b)]) for a, b in zip(shop, shop[1:])]
    strips = [(a, b, FRONT | LEFT | RIGHT | (0 if fascia else TOP)) for a, b in strips if 0.0 < b - a <= PIER_MAX_M]
    end = s_of[id(shop[-1])] + shop[-1].width
    # The end piers stop short of the sign board, which runs a little past them.
    if left >= PIER_END_M + 0.05:
        strips.append((-PIER_END_M, 0.0, FRONT | LEFT | TOP))
    if face.width_m - left - end >= PIER_END_M + 0.05:
        strips.append((end, end + PIER_END_M, FRONT | RIGHT | TOP))
    for a, b, faces in strips:
        z1 = top - (0.02 if faces & TOP and fascia else 0.0)
        boxes.add(f, (a, b), (0.0, PIER_DEPTH_M), (foot, z1), faces, wall, "pier", first.building, ground)


def opening_parts(boxes: Boxes, walls, plan, buildings, front_ground=None) -> None:
    """The parts of every opening `walls` (`walls.WallMesh`) holds, on
    `boxes`. `front_ground[i]` is the ground in front of opening i (NaN
    where unknown), for the doors' steps."""
    from .walls import panel_material

    by_face: dict = {}
    for i, r in enumerate(walls.openings):
        building = buildings.buildings[r.building]
        ground = float(building.ground_z_nap)
        op = _Opening(boxes, r, ground, i)
        era = ERA_PARTS.get(r.era, ERA_PARTS["historic"])
        frame_m = _tinted(FRAME_MATERIAL, r.layout.frame_rgb)
        wall = plan.material_of(r.key, r.building)
        kind = r.kind
        if kind == "window":
            _window(op, era, frame_m)
        elif kind == "door":
            g = None if front_ground is None or not np.isfinite(front_ground[i]) else float(front_ground[i])
            _door(op, era, frame_m, r.layout, building.archetype, wall, g)
        elif kind == "shop":
            _shop(op, frame_m, r.layout)
        elif kind == "fascia":
            _fascia(op, frame_m, panel_material(r.opening, r.layout, wall))
        else:
            _kind_frame(op, kind, frame_m, era)
        if kind in ("shop", "door", "fascia") and r.layout.ground == "shop":
            by_face.setdefault(r.key, []).append(r)
    for key, recesses in by_face.items():
        building = buildings.buildings[recesses[0].building]
        _piers(boxes, recesses, plan.material_of(key, recesses[0].building), float(building.ground_z_nap))


def front_grounds(walls, ground_at) -> np.ndarray | None:
    """The ground 0.6 m in front of the middle of every door, NaN for the
    other openings or where `ground_at` cannot say."""
    if ground_at is None or not walls.openings:
        return None
    out = np.full(len(walls.openings), np.nan)
    doors = [i for i, r in enumerate(walls.openings) if r.kind == "door"]
    if not doors:
        return out
    points = np.array([walls.openings[i].origin + walls.openings[i].along * walls.openings[i].width / 2
                       - walls.openings[i].inward * 0.6 for i in doors])
    try:
        out[doors] = np.asarray(ground_at(points[:, 0], points[:, 1]), dtype=np.float64)
    except Exception:  # noqa: BLE001 - a sampler outside its grid
        pass
    return out


def build_parts(buildings, plan, walls, faces, *, origin=(0.0, 0.0), ground_at=None,
                max_tints: int = 8) -> PartMesh:
    """Every part: what fills the openings (`opening_parts`) and the gutters,
    roof trims and plinths (`edges.edge_parts`), on materials added to
    `walls.materials` (tints merged to `max_tints` a row)."""
    from .edges import edge_parts

    boxes = Boxes()
    opening_parts(boxes, walls, plan, buildings, front_grounds(walls, ground_at))
    edge_parts(boxes, buildings, faces, walls, ground_at)
    # The commonest tints of a row kept, as for the walls.
    uses = np.bincount(np.asarray([row[8] for row in boxes.rows], dtype=np.int64),
                       minlength=len(boxes.materials)) if boxes.rows else []
    merged = merge_tints([m for m, n in zip(boxes.materials, uses) for _ in range(int(n))], max_tints)
    slot: dict = {m: i for i, m in enumerate(walls.materials)}

    def slot_of(m: WallMaterial) -> int:
        m = merged.get(m, m)
        if m not in slot:
            slot[m] = len(walls.materials)
            walls.materials.append(m)
        return slot[m]

    return boxes.mesh(slot_of, origin)


__all__ = ["BACK", "BOTTOM", "Boxes", "ERA_PARTS", "EraParts", "FRONT", "LEFT", "ON_WALL",
           "PART_KINDS", "PartMesh", "RIGHT", "TOP", "build_parts", "front_grounds",
           "opening_parts"]
