"""Every wall on its material, cut along its openings.

`plan_walls` decides, per building, the material its walls wear (its kind's,
or its era's brick, plaster or stone tinted to its colour), and per exposed
wall the layout of its openings (`layouts.face_layout`). `cut_walls` then
cuts each opening out of its wall's triangles (`cut_openings`): what falls
inside an opening is an opening cell, the rest is wall, triangulated round
the openings' edges with nothing added to the wall's outline.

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


def _to_3d(tri3: np.ndarray, tri2: np.ndarray, points2: np.ndarray) -> np.ndarray:
    """Points in a triangle's (s, z) plane back in 3D, barycentric: exact on
    the triangle's own plane, so a wall that steps back stays stepped."""
    a, b, c = tri2
    m = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
    uv = np.linalg.solve(m, (points2 - a).T).T
    return tri3[0] + uv[:, :1] * (tri3[1] - tri3[0]) + uv[:, 1:] * (tri3[2] - tri3[0])


def _triangles_of(geometry) -> np.ndarray:
    """The triangles of a constrained triangulation of `geometry`, (k, 3, 2),
    counter-clockwise."""
    import shapely

    if geometry is None or geometry.is_empty:
        return np.zeros((0, 3, 2))
    parts = [g for g in shapely.get_parts(shapely.constrained_delaunay_triangles(geometry))
             if g.geom_type == "Polygon" and not g.is_empty]
    if not parts:
        return np.zeros((0, 3, 2))
    out = np.array([np.asarray(g.exterior.coords)[:3] for g in parts], dtype=np.float64)
    turn = ((out[:, 1, 0] - out[:, 0, 0]) * (out[:, 2, 1] - out[:, 0, 1])
            - (out[:, 1, 1] - out[:, 0, 1]) * (out[:, 2, 0] - out[:, 0, 0]))
    out[turn < 0] = out[turn < 0][:, ::-1]
    return out[np.abs(turn) > 1e-9]


def cut_openings(triangles: np.ndarray, tangent, rects) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of a wall with its openings cut out of them.

    `rects` are ``(s0, s1, z0, z1)``: metres along `tangent` (left to right
    seen from outside, from RD 0) and NAP. Each triangle an opening touches
    is triangulated again round the opening's edges, the opening's part of
    it apart, with no point added but where an opening's edge crosses one of
    the triangle's: two triangles sharing an edge are cut at the same points
    on it, and the wall's outline is left as it was, so nothing meeting it,
    a roof or the next wall, gets a vertex in the middle of an edge.

    Returns the pieces, wound as the wall, and per piece the opening it lies
    in, -1 for wall.
    """
    import shapely

    triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    tx, ty = float(tangent[0]), float(tangent[1])
    flat = np.stack([triangles[:, :, 0] * tx + triangles[:, :, 1] * ty, triangles[:, :, 2]], axis=-1)
    boxes = [shapely.box(r[0], r[2], r[1], r[3]) for r in rects]
    if not boxes:
        return triangles, np.full(len(triangles), -1, dtype=np.int32)
    holes = shapely.union_all(boxes)
    polys = shapely.polygons(np.concatenate([flat, flat[:, :1]], axis=1))
    touched = shapely.intersects(polys, holes) & ~shapely.touches(polys, holes)
    pieces, which = [triangles[~touched]], [np.full(int((~touched).sum()), -1, dtype=np.int32)]
    for i in np.flatnonzero(touched):
        tri2 = flat[i]
        turn = ((tri2[1, 0] - tri2[0, 0]) * (tri2[2, 1] - tri2[0, 1])
                - (tri2[1, 1] - tri2[0, 1]) * (tri2[2, 0] - tri2[0, 0]))
        if abs(turn) < 1e-9:
            pieces.append(triangles[i:i + 1])  # seen edge-on: nothing to cut
            which.append(np.full(1, -1, dtype=np.int32))
            continue
        parts = [(shapely.difference(polys[i], holes), -1)]
        parts += [(shapely.intersection(polys[i], box), k) for k, box in enumerate(boxes)]
        for geometry, k in parts:
            flat_tris = _triangles_of(geometry)
            if not len(flat_tris):
                continue
            if turn < 0:
                flat_tris = flat_tris[:, ::-1]  # wound as the triangle it was cut from
            pieces.append(_to_3d(triangles[i], tri2, flat_tris.reshape(-1, 2)).reshape(-1, 3, 3))
            which.append(np.full(len(flat_tris), k, dtype=np.int32))
    return np.concatenate(pieces), np.concatenate(which)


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
        cell = np.full(len(mine), -1, dtype=np.int32)
        which = np.full(len(mine), -1, dtype=np.int32)
        if found is not None:
            pieces, inside = cut_openings(
                mine, tangent, [(s0 + o.x0, s0 + o.x1, o.z0, o.z1) for o in layout.openings])
            cell = np.full(len(pieces), -1, dtype=np.int32)
            which = np.full(len(pieces), -1, dtype=np.int32)
        else:
            pieces, inside = mine, np.full(len(mine), -1, dtype=np.int32)
        if not len(pieces):
            continue
        corners = pieces.reshape(-1, 3)
        s = corners[:, 0] * tangent[0] + corners[:, 1] * tangent[1]
        uv = np.zeros((len(pieces), 3, 2), dtype=np.float64)
        if found is not None:
            for k, o in enumerate(layout.openings):
                here = inside == k
                if not here.any():
                    continue
                c = atlas.cell_for(o, layout, era)
                cell[here] = c
                which[here] = len(openings)
                openings.append((key, o, face))
                u0, v0, u1, v1 = atlas.cell_uv(c)
                ps = s.reshape(-1, 3)[here] - s0
                pz = pieces[here][:, :, 2]
                uv[here, :, 0] = u0 + (ps - o.x0) / max(o.x1 - o.x0, 1e-6) * (u1 - u0)
                uv[here, :, 1] = v0 + (pz - o.z0) / max(o.z1 - o.z0, 1e-6) * (v1 - v0)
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
    "WallMesh", "WallPlan", "building_colours", "building_storeys", "cut_openings",
    "cut_walls", "era_colour", "plan_walls",
]
