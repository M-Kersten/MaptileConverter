"""Every wall on its material, cut along its openings.

`plan_walls` decides, per building, the material its walls wear (its kind's,
or its era's brick, plaster or stone tinted to its colour), and per exposed
wall the layout of its openings (`layouts.face_layout`). `cut_walls` then
cuts each wall's triangles along the lines of its openings: the vertical
lines of the wall's own openings and the horizontal lines of every opening of
the building, so two walls meeting at a corner are cut at the same heights
and no vertex lies on another wall's edge. What falls inside an opening is
an opening cell; the rest is wall.

The wall cells get UVs in metres along the wall, left to right seen from
outside, and up from the building's ground, divided by the size of their
row's photograph (contract 4.2); the opening cells are stretched over the
painted opening their layout names (`openings`). Package B2 sets the
opening cells back by a reveal and builds what is in them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np

from ..facade_layout import FacadeLayout, era_for
from ..facade_uv import wall_face_keys
from ..materials import material as table_row
from ..buildings import is_slender
from .layouts import MIN_HEIGHT_M, MIN_WIDTH_M, face_layout
from .materials import WallMaterial, kind_material, layout_row, merge_tints, wall_material

LOG = logging.getLogger(__name__)

# Two lines nearer than this are one; a vertex nearer a line is on it.
SNAP_M = 0.01
EPS_M = 1e-4
# Tints one wall row may come in, before the rarest share the nearest.
MAX_TINTS_PER_ROW = 8
# A wall leaning this far from vertical is mapped from above.
LEVEL_NZ = 0.7


@dataclass
class WallPlan:
    """What every wall wears, and the layouts of the ones with openings."""

    # Per building.
    building_material: list[WallMaterial] = field(default_factory=list)
    # Face key -> its own material, where a photo read it apart.
    face_material: dict = field(default_factory=dict)
    # Face key -> (WallFace, FacadeLayout, era name), the walls with openings.
    layouts: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)

    def material_of(self, key: tuple, building: int) -> WallMaterial:
        return self.face_material.get(key, self.building_material[building])


def building_colours(faces, layouts: dict) -> dict[int, FacadeLayout]:
    """Per building, the measured wall that says most about its colours:
    the best read, if any read at all."""
    best: dict[int, FacadeLayout] = {}
    for index, layout in layouts.items():
        if layout is None or not layout.wall_rgb or index >= len(faces):
            continue
        building = faces[index].building
        if building not in best or layout.quality > best[building].quality:
            best[building] = layout
    return best


# A reading has to be at least this good for its storey height to be used.
STOREY_QUALITY = 0.25


def building_storeys(faces, layouts: dict, facades: dict | None = None,
                     ids: dict | None = None) -> dict[int, tuple[float, float | None]]:
    """Per building, the storey height its photos measured, and its ground
    storey's: the window rows are the steadiest thing a photo shows, even
    where its columns could not be told from the clutter. `facades` are the
    wall readings by building id (`facade_measure`), whose storey heights
    count too; `ids` maps building index to id."""
    found: dict[int, list] = {}
    grounds: dict[int, list] = {}
    for index, layout in layouts.items():
        if layout is None or index >= len(faces) or layout.storey_m is None:
            continue
        if layout.quality < STOREY_QUALITY:
            continue
        found.setdefault(faces[index].building, []).append(layout.storey_m)
        if layout.ground_m:
            grounds.setdefault(faces[index].building, []).append(layout.ground_m)
    for building, identifier in (ids or {}).items():
        reading = (facades or {}).get(identifier)
        storey = float(getattr(reading, "storey_m", 0.0) or 0.0)
        if 2.6 <= storey <= 5.5:
            found.setdefault(building, []).append(storey)
    return {
        building: (float(np.median(values)),
                   float(np.median(grounds[building])) if building in grounds else None)
        for building, values in found.items()
    }


def era_colour(building, index: int) -> tuple[int, int, int]:
    """The wall colour of a building nothing measured: one of its era's
    palette (`facade.STYLES`), the same one in every run."""
    from ..facade import STYLES

    era = era_for(building.build_year)
    style = next((st for st in STYLES if st.name == era.name), STYLES[0])
    choices = [style.wall_rgb, *style.wall_alternates]
    rng = np.random.default_rng(index)
    return tuple(int(v) for v in choices[int(rng.integers(len(choices)))])


def era_material(era: str) -> str:
    """What a wall of an era is built of where nothing says: brick, but the
    render and concrete of the post-war years."""
    return "plaster" if era == "postwar" else "brick"


def plan_walls(buildings, faces, *, layouts: dict | None = None, facades: dict | None = None,
               min_quality: float = 0.5, skip_keys=()) -> WallPlan:
    """The material of every building's walls and the layout of every exposed
    wall big enough to hold an opening.

    `faces` are `photo_coverage.WallFace` with `exposed` marked; `layouts`
    the walls the street photos measured, by face index
    (`facade_layout.measure_layout`); `facades` the street photos' wall
    readings by building id (`facade_measure`), whose colour, read from the
    sunlit half of each wall, is preferred; `skip_keys` the faces that wear
    their own photo, which keep it.
    """
    layouts = layouts or {}
    plan = WallPlan()
    ids = {i: b.identifier for i, b in enumerate(buildings.buildings)}
    measured_colour = building_colours(faces, layouts)
    storeys = building_storeys(faces, layouts, facades, ids)
    sunlit = {
        i: tuple(int(v) for v in facades[identifier].wall_rgb)
        for i, identifier in ids.items()
        if facades and identifier in facades and getattr(facades[identifier], "wall_rgb", None)
    }

    kinds: dict[int, tuple] = {}
    for index, building in enumerate(buildings.buildings):
        era = era_for(building.build_year).name
        kind = kind_material(building.archetype, building.build_year, building.identifier,
                             slender=is_slender(building))
        if kind is not None:
            kinds[index] = kind
            plan.building_material.append(wall_material(*kind))
            continue
        rgb, built_of = era_colour(building, index), era_material(era)
        seen = measured_colour.get(index)
        if seen is not None:
            rgb, built_of = seen.wall_rgb, seen.material
        if index in sunlit:
            rgb = sunlit[index]
        plan.building_material.append(wall_material(layout_row(era, built_of, rgb), rgb))

    # Where the doors go. 3DBAG cuts a long front into a face at every
    # change of roof, and a door on each made a row of front doors along a
    # public building: a building that is not housing has one entrance, on
    # its widest wall to the street; a house front has its own.
    skip = {tuple(k) for k in skip_keys}
    chosen = [
        i for i, face in enumerate(faces)
        if face.exposed and face.width_m >= MIN_WIDTH_M and face.height_m >= MIN_HEIGHT_M
        and tuple(face.key) not in skip
    ]
    widest: dict[int, int] = {}
    for index in chosen:
        face = faces[index]
        building = buildings.buildings[face.building]
        if face.z_min > building.ground_z_nap + 1.0:
            continue
        if face.building not in widest or face.width_m > faces[widest[face.building]].width_m:
            widest[face.building] = index

    counts = {"walls": 0, "measured": 0, "data+colour": 0, "data": 0, "kind": 0, "openings": 0}
    for index in chosen:
        face = faces[index]
        building = buildings.buildings[face.building]
        measured = layouts.get(index)
        if measured is None and face.building in measured_colour:
            # A wall the photos did not read takes its building's colours
            # from one they did, never its windows.
            measured = replace(measured_colour[face.building], openings=[], quality=0.0)
        if measured is not None and face.building in sunlit:
            measured = replace(measured, wall_rgb=sunlit[face.building])
        own = plan.building_material[face.building]
        rgb = own.tint or era_colour(building, face.building)
        layout = face_layout(
            index, face, building, archetype=building.archetype,
            entrance=widest.get(face.building) == index
            or (building.function == 0 and face.width_m >= 3.5),
            wall_rgb=rgb, measured=None if face.building in kinds else measured,
            storeys=storeys.get(face.building, (None, None)), min_quality=min_quality,
        )
        source = "kind" if layout.notes and layout.notes[0].startswith(("kind", "slender")) else (
            "measured" if layout.source == "photo" else layout.source)
        counts[source] = counts.get(source, 0) + 1
        counts["walls"] += 1
        counts["openings"] += len(layout.openings)
        era = era_for(building.build_year).name
        if layout.source in ("photo", "data+colour") and face.building not in kinds:
            plan.face_material[tuple(face.key)] = wall_material(
                layout_row(era, layout.material, layout.wall_rgb), layout.wall_rgb)
        if layout.openings:
            plan.layouts[tuple(face.key)] = (face, layout, era)

    # Measured colours come in any shade: a few tints a row.
    merged = merge_tints(list(plan.building_material) + list(plan.face_material.values()),
                         MAX_TINTS_PER_ROW)
    plan.building_material = [merged.get(m, m) for m in plan.building_material]
    plan.face_material = {k: merged.get(m, m) for k, m in plan.face_material.items()}
    plan.counts = counts
    LOG.info(
        "walls: %d exposed walls laid out (%d by kind, %d from the registers, %d measured, "
        "%d in measured colours), %d openings",
        counts["walls"], counts["kind"], counts["data"], counts["measured"],
        counts["data+colour"], counts["openings"],
    )
    return plan


# --------------------------------------------------------------------------
# Cutting a wall along its openings
# --------------------------------------------------------------------------


def _lines(values, low: float, high: float) -> list[float]:
    """Sorted cut lines strictly inside (low, high), near ones merged."""
    out: list[float] = []
    for v in sorted(float(v) for v in values):
        if v <= low + SNAP_M or v >= high - SNAP_M:
            continue
        if out and v - out[-1] < SNAP_M:
            continue
        out.append(v)
    return out


def _split(poly: list, f: list):
    """A convex polygon either side of a line, by the signed distance `f`
    of each corner: ``(below, above)``, either None where empty. A corner
    on the line goes to both."""
    below, above = [], []
    n = len(poly)
    for i in range(n):
        p, fp = poly[i], f[i]
        q, fq = poly[(i + 1) % n], f[(i + 1) % n]
        if fp <= EPS_M:
            below.append(p)
        if fp >= -EPS_M:
            above.append(p)
        if (fp < -EPS_M and fq > EPS_M) or (fp > EPS_M and fq < -EPS_M):
            t = fp / (fp - fq)
            x = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), p[2] + t * (q[2] - p[2]))
            below.append(x)
            above.append(x)
    return (below if len(below) >= 3 else None), (above if len(above) >= 3 else None)


def _peel(polys: list, lines: list[float], coord) -> list:
    """Every polygon cut along every line it crosses."""
    if not lines:
        return polys
    out = []
    for poly in polys:
        values = [coord(p) for p in poly]
        lo, hi = min(values), max(values)
        rest = poly
        for line in lines:
            if line <= lo + EPS_M:
                continue
            if line >= hi - EPS_M:
                break
            below, above = _split(rest, [coord(p) - line for p in rest])
            if below is not None:
                out.append(below)
            if above is None:
                rest = None
                break
            rest = above
        if rest is not None:
            out.append(rest)
    return out


def cut_triangles(triangles: np.ndarray, tangent, s_lines, z_lines) -> np.ndarray:
    """Triangles in a wall, cut along vertical lines at `s_lines` (metres
    along `tangent`, a horizontal unit vector, from RD 0) and horizontal
    lines at `z_lines`. Returns the pieces as triangles, wound as their
    triangle was, none of zero area."""
    tx, ty = float(tangent[0]), float(tangent[1])

    def s_of(p):
        return p[0] * tx + p[1] * ty

    def z_of(p):
        return p[2]

    polys = [[tuple(map(float, c)) for c in tri] for tri in np.asarray(triangles, dtype=np.float64)]
    if len(polys):
        all_s = [s_of(p) for poly in polys for p in poly]
        all_z = [p[2] for poly in polys for p in poly]
        s_lines = _lines(s_lines, min(all_s), max(all_s))
        z_lines = _lines(z_lines, min(all_z), max(all_z))
    polys = _peel(_peel(polys, s_lines, s_of), z_lines, z_of)
    out = []
    for poly in polys:
        for k in range(1, len(poly) - 1):
            out.append((poly[0], poly[k], poly[k + 1]))
    if not out:
        return np.zeros((0, 3, 3))
    pieces = np.asarray(out, dtype=np.float64)
    area = np.linalg.norm(np.cross(pieces[:, 1] - pieces[:, 0], pieces[:, 2] - pieces[:, 0]), axis=1)
    return pieces[area > 1e-9]


@dataclass
class WallMesh:
    """The walls as the buildings file stores them."""

    tris: np.ndarray
    building: np.ndarray
    # Per triangle: an index into `materials`, the wall materials, or
    # `len(materials)` for an opening cell.
    material: np.ndarray
    uv: np.ndarray
    materials: list
    # Per triangle: the painted opening's cell, -1 for wall.
    opening: np.ndarray
    area_m2: dict = field(default_factory=dict)
    # Per triangle: which opening it fills, -1 for wall; `openings[i]` is
    # ``(face key, Opening, WallFace)``, the rectangle whose edges the wall
    # was cut along, for B2 to set back and build in.
    opening_id: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    openings: list = field(default_factory=list)


def _face_frame(face):
    """The wall's left-to-right tangent seen from outside, and where its
    left end lies along it."""
    tangent = np.array([-face.normal[1], face.normal[0]], dtype=np.float64)
    return tangent, float(np.dot(face.start, tangent))


def cut_walls(buildings, plan: WallPlan, atlas, *, origin=(0.0, 0.0)) -> WallMesh:
    """Every wall triangle of every building, cut along its openings, with
    its material and UVs. `atlas` (`openings.OpeningAtlas`) places each
    opening on the painted openings; `origin` is the model's, RD, so the
    UVs stay small numbers."""
    chunks, owners = [], []
    for index, building in enumerate(buildings.buildings):
        tris = building.all_wall_tris
        if len(tris):
            chunks.append(np.asarray(tris, dtype=np.float64))
            owners.append(np.full(len(tris), index, dtype=np.int64))
    if not chunks:
        return WallMesh(np.zeros((0, 3, 3)), np.zeros(0, np.int32), np.zeros(0, np.int16),
                        np.zeros((0, 3, 2), np.float32), [], np.zeros(0, np.int32))
    tris = np.concatenate(chunks)
    owner = np.concatenate(owners)
    face_of, keys = wall_face_keys(tris, owner)
    key_rows = [tuple(int(v) for v in row) for row in keys]

    # The heights every wall of a building is cut at: its openings' heads
    # and sills, so the corners match.
    z_cuts: dict[int, list[float]] = {}
    for key, (face, layout, _era) in plan.layouts.items():
        z_cuts.setdefault(int(face.building), []).extend(
            v for o in layout.openings for v in (o.z0, o.z1))

    materials: list[WallMaterial] = []
    slot: dict[WallMaterial, int] = {}
    out_tris, out_owner, out_mat, out_uv, out_cell, out_id = [], [], [], [], [], []
    openings: list = []
    area: dict[str, float] = {}
    order = np.argsort(face_of, kind="stable")
    bounds = np.searchsorted(face_of[order], np.arange(len(keys) + 1))
    ox, oy = float(origin[0]), float(origin[1])
    ground = np.array([b.ground_z_nap for b in buildings.buildings], dtype=np.float64)
    for f, key in enumerate(key_rows):
        members = order[bounds[f]:bounds[f + 1]]
        if not len(members):
            continue
        building = int(key[0])
        mine = tris[members]
        wall = plan.material_of(key, building)
        if wall not in slot:
            slot[wall] = len(materials)
            materials.append(wall)
        size = max(float(table_row(wall.row).size_m), 0.1)
        normal = np.cross(mine[:, 1] - mine[:, 0], mine[:, 2] - mine[:, 0]).sum(axis=0)
        found = plan.layouts.get(key)
        if found is not None:
            face, layout, era = found
            tangent, s0 = _face_frame(face)
        else:
            length = float(np.hypot(normal[0], normal[1]))
            tangent = np.array([-normal[1], normal[0]]) / length if length > 1e-9 else np.array([1.0, 0.0])
            s0 = 0.0
        z_lines = z_cuts.get(building, [])
        if found is not None:
            s_lines = [s0 + v for o in layout.openings for v in (o.x0, o.x1)]
            pieces = cut_triangles(mine, tangent, s_lines, z_lines)
        elif z_lines:
            pieces = cut_triangles(mine, tangent, [], z_lines)
        else:
            pieces = mine
        if not len(pieces):
            continue
        corners = pieces.reshape(-1, 3)
        s = corners[:, 0] * tangent[0] + corners[:, 1] * tangent[1]
        cell = np.full(len(pieces), -1, dtype=np.int32)
        which = np.full(len(pieces), -1, dtype=np.int32)
        uv = np.zeros((len(pieces), 3, 2), dtype=np.float64)
        if found is not None:
            cs = s.reshape(-1, 3).mean(axis=1) - s0
            cz = pieces[:, :, 2].mean(axis=1)
            for o in layout.openings:
                inside = (cs > o.x0) & (cs < o.x1) & (cz > o.z0) & (cz < o.z1) & (cell < 0)
                if not inside.any():
                    continue
                c = atlas.cell_for(o, layout, era)
                cell[inside] = c
                which[inside] = len(openings)
                openings.append((key, o, face))
                u0, v0, u1, v1 = atlas.cell_uv(c)
                ps = s.reshape(-1, 3)[inside] - s0
                pz = pieces[inside][:, :, 2]
                uv[inside, :, 0] = u0 + (ps - o.x0) / max(o.x1 - o.x0, 1e-6) * (u1 - u0)
                uv[inside, :, 1] = v0 + (pz - o.z0) / max(o.z1 - o.z0, 1e-6) * (v1 - v0)
        on_wall = cell < 0
        # Along the wall from the model's origin, up from the building's ground.
        origin_s = ox * tangent[0] + oy * tangent[1]
        level = np.abs(normal[2]) / max(float(np.linalg.norm(normal)), 1e-9) > LEVEL_NZ
        if level:
            uv[on_wall, :, 0] = (pieces[on_wall][:, :, 0] - ox) / size
            uv[on_wall, :, 1] = (pieces[on_wall][:, :, 1] - oy) / size
        else:
            uv[on_wall, :, 0] = (s.reshape(-1, 3)[on_wall] - origin_s) / size
            uv[on_wall, :, 1] = (pieces[on_wall][:, :, 2] - ground[building]) / size
        piece_area = 0.5 * np.linalg.norm(
            np.cross(pieces[:, 1] - pieces[:, 0], pieces[:, 2] - pieces[:, 0]), axis=1)
        area[wall.name] = area.get(wall.name, 0.0) + float(piece_area[on_wall].sum())
        if (~on_wall).any():
            area["openings"] = area.get("openings", 0.0) + float(piece_area[~on_wall].sum())
        out_tris.append(pieces)
        out_owner.append(np.full(len(pieces), building, dtype=np.int32))
        out_mat.append(np.where(on_wall, slot[wall], -1).astype(np.int16))
        out_uv.append(uv)
        out_cell.append(cell)
        out_id.append(which)
    material = np.concatenate(out_mat)
    material[material < 0] = len(materials)
    return WallMesh(
        tris=np.concatenate(out_tris), building=np.concatenate(out_owner), material=material,
        uv=np.concatenate(out_uv).astype(np.float32), materials=materials,
        opening=np.concatenate(out_cell), area_m2=area,
        opening_id=np.concatenate(out_id), openings=openings,
    )


__all__ = [
    "WallMesh", "WallPlan", "building_colours", "building_storeys", "cut_triangles",
    "cut_walls", "era_colour", "plan_walls",
]
