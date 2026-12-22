"""Every wall on its material, cut along its openings.

`plan_walls` decides, per building, the material its walls wear (its kind's,
or its era's brick, plaster or stone tinted to its colour), and per exposed
wall the layout of its openings (`layouts.face_layout`): its doors on the
walls that face a street (`street_sides`), its ground storey at the street
in front of it where that is higher (`ground_in_front`), and none where
another building stands in front of it (`blind_openings`). `cut_walls` then
cuts each opening that fits the wall (`reveals.within`) out of its
triangles (`cut_openings`), with nothing added to the wall's outline, and
sets it back by its reveal (`reveals.set_back`).

The wall and the reveals get UVs in metres along the wall, left to right
seen from outside, and up from the building's ground, divided by the size of
their row's photograph (contract 4.2); a panel wears glass, or the row its
kind has (`panel_material`), in metres too. What stands in front of it,
frames, leaves and sills, is `parts`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np

from ..facade_layout import FacadeLayout, era_for
from ..facade_uv import wall_face_keys
from ..materials import material as table_row
from ..buildings import (
    ARCH_APARTMENT as APARTMENT, ARCH_BARN as BARN, ARCH_CHURCH as CHURCH,
    ARCH_GLASSHOUSE as GLASSHOUSE, ARCH_HOUSE as HOUSE,
    ARCH_MONUMENTAL as MONUMENTAL, ARCH_OFFICE as OFFICE, ARCH_RETAIL as RETAIL,
    ARCH_SCHOOL as SCHOOL, is_slender,
)
from .layouts import MIN_HEIGHT_M, MIN_WIDTH_M, SHOP_GROUND, face_layout
from .materials import (
    WallMaterial, fascia_material, kind_material, layout_row, merge_tints, wall_material,
)
from .reveals import Recess, fit, outline, reveal_depth, rim, set_back, within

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
    # The keys of the walls laid out, with openings or without, and of the
    # walls that face a street.
    chosen: set = field(default_factory=set)
    street: set = field(default_factory=set)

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


# How far out from a wall a street may run and still be the one it faces,
# and the spread of the looks cast for it either side of square on.
STREET_REACH_M = 30.0
STREET_FAN_DEG = (0.0, -35.0, 35.0)
# A wall of a house this wide on its street has a door of its own.
HOUSE_DOOR_MIN_M = 3.5
# An opening with another building this close in front of it is on a wall
# against a neighbour: it goes.
BLIND_REACH_M = 1.0
# The ground in front of a wall counts where it stands this much above the
# building's own.
RAISED_GROUND_M = 0.3
# The kinds of building whose walls are meant to have openings: a blank wall
# of one of these is counted.
OPEN_KINDS = frozenset({HOUSE, APARTMENT, RETAIL, OFFICE, SCHOOL, MONUMENTAL, CHURCH})


def is_house(building) -> bool:
    """A house, for the door count: a building laid out storey by storey
    that people live in, by its kind or by the BAG's use; not a mast."""
    return not is_slender(building) and (building.archetype in (HOUSE, APARTMENT) or (
        building.function == 0 and building.archetype in (RETAIL, MONUMENTAL)))


def _segments(faces):
    from ..photo_coverage import _SegmentIndex

    return _SegmentIndex(faces)


def street_sides(faces, roads, segments=None) -> np.ndarray:
    """Per face, whether it faces a street: 2 where a look out of it square
    on, at eye height, reaches one of `roads` (`doors.road_index`) within
    `STREET_REACH_M` before any other wall, 1 where only a look 35 degrees
    to either side does, 0 where none does."""
    import shapely

    out = np.zeros(len(faces), dtype=np.int8)
    if roads is None or not len(faces):
        return out
    segments = segments or _segments(faces)
    lines = roads["lines"]
    for i, face in enumerate(faces):
        if not face.exposed:
            continue
        mid = 0.5 * (np.asarray(face.start) + np.asarray(face.end))
        z = face.z_min + 1.5
        for turn in STREET_FAN_DEG:
            c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
            n = np.array([c * face.normal[0] - s * face.normal[1], s * face.normal[0] + c * face.normal[1]])
            ray = shapely.LineString([mid + n * 0.3, mid + n * STREET_REACH_M])
            hits = roads["tree"].query(ray, predicate="intersects")
            if not len(hits):
                continue
            reach = min(float(shapely.Point(mid).distance(shapely.intersection(ray, lines[int(h)])))
                        for h in hits)
            target = np.array([[*(mid + n * reach), z]])
            near = segments.near(mid[0], mid[1], reach + 1.0)
            if not segments.blocked(np.array([*(mid - n * 0.2), z]), target, near, np.array([i]))[0]:
                out[i] = 2 if turn == 0.0 else 1
                break
    return out


def blind_openings(face, index: int, layout, segments) -> list:
    """The openings of a wall that another building stands against: a look
    out of the opening, at its middle or just over its sill, meets a wall
    within `BLIND_REACH_M`."""
    if not layout.openings:
        return []
    tangent = np.array([-face.normal[1], face.normal[0]])
    start, normal = np.asarray(face.start, dtype=np.float64), np.asarray(face.normal, dtype=np.float64)
    near = segments.near(*(0.5 * (start + np.asarray(face.end))), 0.5 * face.width_m + BLIND_REACH_M + 1.0)
    out = []
    for o in layout.openings:
        xy = start + tangent * (0.5 * (o.x0 + o.x1))
        # Looked out of at its middle and just over its sill.
        for z in (0.5 * (o.z0 + o.z1), min(o.z0 + 0.25, 0.5 * (o.z0 + o.z1))):
            if segments.blocked(np.array([*(xy - normal * 0.2), z]),
                                np.array([[*(xy + normal * BLIND_REACH_M), z]]), near, np.array([index]))[0]:
                out.append(o)
                break
    return out


def entrance_rank(face, building, street: int) -> tuple:
    """How fit a wall is for a building's one entrance, the higher the
    better: facing a street, square on before at an angle, then the widest;
    a barn's in a gable end, where its big doors are, first."""
    gable = building.archetype == BARN and face.z_max > float(building.wall_top_nap or 0.0) + 1.0
    return (gable, street, face.width_m)


def ground_in_front(face, building, ground_at) -> float | None:
    """The ground in front of a wall that reaches down to its building's
    ground, where it stands higher than the building's own: a street along
    a block built over its car park. None where it does not."""
    if ground_at is None or face.z_min > building.ground_z_nap + 1.0:
        return None
    start, end = np.asarray(face.start, dtype=np.float64), np.asarray(face.end, dtype=np.float64)
    points = np.array([start + (end - start) * t for t in (0.25, 0.5, 0.75)]) + np.asarray(face.normal) * 1.5
    try:
        z = float(np.median(np.asarray(ground_at(points[:, 0], points[:, 1]), dtype=np.float64)))
    except Exception:  # noqa: BLE001 - a sampler outside its grid
        return None
    if not np.isfinite(z) or z < building.ground_z_nap + RAISED_GROUND_M or z > face.z_max - MIN_HEIGHT_M:
        return None
    return z


def plan_walls(buildings, faces, *, layouts: dict | None = None, facades: dict | None = None,
               min_quality: float = 0.5, skip_keys=(), roads=None, ground_at=None,
               glass=None) -> WallPlan:
    """The material of every building's walls and the layout of every exposed
    wall big enough to hold an opening.

    `faces` are `photo_coverage.WallFace` with `exposed` marked; `layouts`
    the walls the street photos measured, by face index
    (`facade_layout.measure_layout`); `facades` the street photos' wall
    readings by building id (`facade_measure`), whose colour, read from the
    sunlit half of each wall, is preferred; `skip_keys` the faces that wear
    their own photo, which keep it; `roads` the streets
    (`doors.road_index`), which decide which walls face one and so where
    the doors go; `ground_at(x, y)` the terrain's height, for the walls
    whose street runs higher than their building's ground. A wall whose
    middle is inside `glass` (shapely, RD: `osm_ways.OsmData.clad_in`) is a
    curtain of glass, laid out as a glasshouse's wall is, whatever its era
    or its photos say: the station's hall read as 1977 concrete.
    """
    import shapely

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

    # Where the doors go: on the walls that face a street. 3DBAG cuts a long
    # front into a face at every change of roof, and a door on each made a
    # row of front doors along a public building: a building that is not
    # housing or a shop has one entrance, on its widest wall to the street,
    # square on before at an angle (`entrance_rank`); housing and shops have
    # one there and on every other wall of a house's width square on to its
    # street. A building with no wall to a street has its entrance on its
    # widest wall.
    skip = {tuple(k) for k in skip_keys}
    chosen = [
        i for i, face in enumerate(faces)
        if face.exposed and face.width_m >= MIN_WIDTH_M and face.height_m >= MIN_HEIGHT_M
        and tuple(face.key) not in skip
    ]
    segments = _segments(faces) if len(faces) else None
    street = street_sides(faces, roads, segments)
    plan.street = {tuple(faces[i].key) for i in np.flatnonzero(street)}
    widest: dict[int, int] = {}
    for index in chosen:
        face = faces[index]
        building = buildings.buildings[face.building]
        if face.z_min > building.ground_z_nap + 1.0:
            continue
        rank = entrance_rank(face, building, int(street[index]))
        best = widest.get(face.building)
        if best is None or rank > entrance_rank(faces[best], building, int(street[best])):
            widest[face.building] = index

    counts = {"walls": 0, "measured": 0, "data+colour": 0, "data": 0, "kind": 0, "openings": 0,
              "blind_dropped": 0, "raised_ground": 0, "glass": 0}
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
        # A house, and a shop, has a door on each of its fronts to the street.
        own_door = building.function in (0, 1) or building.archetype in (HOUSE, APARTMENT) \
            or getattr(building, "ground_kind", "") in SHOP_GROUND
        entrance = widest.get(face.building) == index or (
            own_door and street[index] == 2 and face.width_m >= HOUSE_DOOR_MIN_M)
        ground = ground_in_front(face, building, ground_at)
        counts["raised_ground"] += ground is not None
        clear = glass is not None and bool(shapely.contains_xy(glass, *(0.5 * (face.start + face.end))))
        counts["glass"] += clear
        layout = face_layout(
            index, face, building, archetype=GLASSHOUSE if clear else building.archetype,
            entrance=entrance, wall_rgb=rgb,
            measured=None if face.building in kinds or clear else measured,
            storeys=storeys.get(face.building, (None, None)), min_quality=min_quality,
            ground_z=ground,
        )
        blind = blind_openings(face, index, layout, segments)
        if blind:
            layout.openings = [o for o in layout.openings if o not in blind]
            counts["blind_dropped"] += len(blind)
        source = "kind" if layout.notes and layout.notes[0].startswith(("kind", "slender")) else (
            "measured" if layout.source == "photo" else layout.source)
        counts[source] = counts.get(source, 0) + 1
        counts["walls"] += 1
        counts["openings"] += len(layout.openings)
        era = era_for(building.build_year).name
        if layout.source in ("photo", "data+colour") and face.building not in kinds:
            plan.face_material[tuple(face.key)] = wall_material(
                layout_row(era, layout.material, layout.wall_rgb), layout.wall_rgb)
        plan.chosen.add(tuple(face.key))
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
        "%d in measured colours), %d openings; %d facing a street, %d on raised ground; "
        "%d openings against a neighbour left out; %d walls of glass",
        counts["walls"], counts["kind"], counts["data"], counts["measured"],
        counts["data+colour"], counts["openings"], len(plan.street), counts["raised_ground"],
        counts["blind_dropped"], counts["glass"],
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


# What each triangle of the walls is.
ROLE_WALL, ROLE_REVEAL, ROLE_PANEL = 0, 1, 2
# Openings whose foot may stand on the wall's foot, cut short where the
# ground in front is higher than the building's.
AT_FOOT = frozenset({"door", "roller"})


@dataclass
class WallMesh:
    """The walls as the buildings file stores them."""

    tris: np.ndarray
    building: np.ndarray
    # Per triangle: an index into `materials`, the walls' rows and the
    # panels' (and, once `parts.build_parts` has run, the parts').
    material: np.ndarray
    uv: np.ndarray
    materials: list
    area_m2: dict = field(default_factory=dict)
    # Per triangle: wall, reveal or panel (`ROLE_*`), and the opening a
    # reveal or a panel belongs to, -1 for wall: `openings[i]` is its
    # `reveals.Recess`, what package B3 hangs its parts on.
    role: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int8))
    opening_id: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    openings: list = field(default_factory=list)
    # The walls laid out, by face key: how many openings were built on each.
    built: dict = field(default_factory=dict)
    # Openings the wall could not hold whole (`reveals.fit`), by kind.
    dropped: dict = field(default_factory=dict)


def _face_frame(face):
    """The wall's left-to-right tangent seen from outside, and where its
    left end lies along it."""
    tangent = np.array([-face.normal[1], face.normal[0]], dtype=np.float64)
    return tangent, float(np.dot(face.start, tangent))


# What the panel at the back of an opening wears: glass, opaque, as the
# buildings are hollow; a roller door its slats (`TURNED_PANELS`: the
# photograph's ribs stand upright, turned to run level).
GLASS_MATERIAL = "Glas"
PANEL_MATERIALS = {"roller": "Roldeur"}
TURNED_PANELS = frozenset({"roller"})


def panel_material(opening, layout, wall: WallMaterial) -> WallMaterial:
    """What the panel at the back of an opening wears: glass, the roller
    door's slats, the sign board over a shop front its colour (one that
    stands out from the wall), a car park's open deck the wall's own
    concrete, deep in its shadow."""
    if opening.kind == "fascia":
        return fascia_material(layout.fascia[2] if layout.fascia else None, wall=layout.wall_rgb)
    if opening.kind == "deck":
        return wall
    return WallMaterial(PANEL_MATERIALS.get(opening.kind, GLASS_MATERIAL), None)


def _on_rim(edges: np.ndarray, tangent, rect) -> bool:
    """Every rim edge runs along the rectangle's outline: no crack in the
    wall inside the opening reads as its edge."""
    s = edges[:, :, :2] @ tangent
    z = edges[:, :, 2]
    s0, s1, z0, z1 = rect
    tol = 1e-4
    along_s = ((np.abs(s - s0) < tol) | (np.abs(s - s1) < tol)).all(axis=1)
    along_z = ((np.abs(z - z0) < tol) | (np.abs(z - z1) < tol)).all(axis=1)
    return bool((along_s | along_z).all())


def _metre_uv(tris, tangent, inward, origin, ground: float, size: float, side=None) -> np.ndarray:
    """UVs in metres over the photograph's size, from the model's origin:
    along the wall and up; a reveal's side (`side`) into the wall and up, so
    its courses run on from the wall's; a sill or a head along the wall and
    into it."""
    xy = tris[:, :, :2] - np.asarray(origin, dtype=np.float64)
    s, d, z = xy @ tangent, xy @ inward, tris[:, :, 2] - ground
    if side is None:
        return np.stack([s, z], axis=-1) / size
    level = ~np.asarray(side, dtype=bool)[:, None]
    return np.stack([np.where(level, s, d), np.where(level, d, z)], axis=-1) / size


def cut_walls(buildings, plan: WallPlan, *, origin=(0.0, 0.0)) -> WallMesh:
    """Every wall triangle of every building, cut along its openings, each
    opening set back by its reveal (`reveals`) and closed by its panel, with
    its material and UVs. `origin` is the model's, RD, so the UVs stay
    small numbers."""
    chunks, owners = [], []
    for index, building in enumerate(buildings.buildings):
        tris = building.all_wall_tris
        if len(tris):
            chunks.append(np.asarray(tris, dtype=np.float64))
            owners.append(np.full(len(tris), index, dtype=np.int64))
    if not chunks:
        return WallMesh(np.zeros((0, 3, 3)), np.zeros(0, np.int32), np.zeros(0, np.int16),
                        np.zeros((0, 3, 2), np.float32), [])
    tris = np.concatenate(chunks)
    owner = np.concatenate(owners)
    face_of, keys = wall_face_keys(tris, owner)
    key_rows = [tuple(int(v) for v in row) for row in keys]

    materials: list[WallMaterial] = []
    slot: dict[WallMaterial, int] = {}

    def slot_of(m: WallMaterial) -> int:
        if m not in slot:
            slot[m] = len(materials)
            materials.append(m)
        return slot[m]

    out: dict[str, list] = {k: [] for k in ("tris", "owner", "mat", "uv", "role", "id")}
    openings: list[Recess] = []
    built: dict = {}
    dropped: dict[str, int] = {}
    area: dict[str, float] = {}
    order = np.argsort(face_of, kind="stable")
    bounds = np.searchsorted(face_of[order], np.arange(len(keys) + 1))
    ox, oy = float(origin[0]), float(origin[1])
    ground = np.array([b.ground_z_nap for b in buildings.buildings], dtype=np.float64)

    def emit(pieces, building, mat, uv, role=ROLE_WALL, ident=-1):
        n = len(pieces)
        out["tris"].append(pieces)
        out["owner"].append(np.full(n, building, dtype=np.int32))
        out["mat"].append(np.full(n, mat, dtype=np.int16))
        out["uv"].append(uv)
        out["role"].append(np.full(n, role, dtype=np.int8))
        out["id"].append(np.full(n, ident, dtype=np.int32))
        piece_area = 0.5 * np.linalg.norm(np.cross(pieces[:, 1] - pieces[:, 0], pieces[:, 2] - pieces[:, 0]), axis=1)
        name = materials[mat].name
        area[name] = area.get(name, 0.0) + float(piece_area.sum())

    for f, key in enumerate(key_rows):
        members = order[bounds[f]:bounds[f + 1]]
        if not len(members):
            continue
        building = int(key[0])
        mine = tris[members]
        wall = plan.material_of(key, building)
        wall_slot = slot_of(wall)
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
        level = np.abs(normal[2]) / max(float(np.linalg.norm(normal)), 1e-9) > LEVEL_NZ
        recessed = []
        if found is None:
            pieces, inside = mine, np.full(len(mine), -1, dtype=np.int32)
        else:
            import shapely

            out_n = np.array([face.normal[0], face.normal[1]], dtype=np.float64)
            inward2 = -out_n
            inward = np.array([inward2[0], inward2[1], 0.0])
            shapes = outline(mine, tangent)
            wanted = []
            for o in layout.openings:
                planned = shapely.box(s0 + o.x0, o.z0, s0 + o.x1, o.z1)
                if shapely.area(shapely.intersection(shapes[0], planned)) < 0.05 * shapely.area(planned):
                    continue  # a storey this part of the wall does not reach
                rect = within(shapes, mine, tangent, out_n, (s0 + o.x0, s0 + o.x1, o.z0, o.z1),
                              at_foot=o.kind in AT_FOOT and o.z0 <= layout.ground_z + 0.05)
                if rect is None:
                    dropped[o.kind] = dropped.get(o.kind, 0) + 1
                else:
                    wanted.append((o, rect))
            # Cut along the openings that fit; one whose cells still do not
            # fill it (a crack in the wall) is left out and the wall cut again.
            while True:
                pieces, inside = cut_openings(mine, tangent, [r for _o, r in wanted])
                bad = [k for k, (_o, r) in enumerate(wanted)
                       if not (inside == k).any() or not fit(pieces[inside == k], tangent, out_n, r)
                       or not _on_rim(rim(pieces[inside == k]), tangent, r)]
                if not bad:
                    break
                for k in bad:
                    dropped[wanted[k][0].kind] = dropped.get(wanted[k][0].kind, 0) + 1
                wanted = [w for k, w in enumerate(wanted) if k not in bad]
            built[key] = 0
            recessed = [(k, o, pieces[inside == k], r) for k, (o, r) in enumerate(wanted)]
        on_wall = inside < 0
        wall_pieces = pieces[on_wall]
        if len(wall_pieces):
            if level:
                uv = np.stack([wall_pieces[:, :, 0] - ox, wall_pieces[:, :, 1] - oy], axis=-1) / size
            else:
                uv = _metre_uv(wall_pieces, tangent, tangent, (ox, oy), ground[building], size)
            emit(wall_pieces, building, wall_slot, uv)
        for k, o, cells, rect in recessed:
            depth = reveal_depth(o.kind, era)
            panel, reveal = set_back(cells, inward, depth)
            ident = len(openings)
            offset = float(np.mean(cells.reshape(-1, 3)[:, :2] @ out_n))
            a, b, z0, z1 = rect
            openings.append(Recess(
                key=key, opening=o, face=face, layout=layout, era=era, building=building, depth=depth,
                origin=np.array([*(tangent * a + out_n * offset), z0]),
                along=np.array([tangent[0], tangent[1], 0.0]), inward=inward,
                width=b - a, height=z1 - z0,
            ))
            built[key] += 1
            rn = np.cross(reveal[:, 1] - reveal[:, 0], reveal[:, 2] - reveal[:, 0])
            side = np.abs(rn[:, 2]) <= LEVEL_NZ * np.maximum(np.linalg.norm(rn, axis=1), 1e-12)
            emit(reveal, building, wall_slot,
                 _metre_uv(reveal, tangent, inward2, (ox, oy), ground[building], size, side),
                 role=ROLE_REVEAL, ident=ident)
            own = panel_material(o, layout, wall)
            own_size = max(float(table_row(own.row).size_m), 1.0 if own.row == GLASS_MATERIAL else 0.1)
            uv = _metre_uv(panel, tangent, inward2, (ox, oy), ground[building], own_size)
            emit(panel, building, slot_of(own), uv[:, :, ::-1] if o.kind in TURNED_PANELS else uv,
                 role=ROLE_PANEL, ident=ident)
    return WallMesh(
        tris=np.concatenate(out["tris"]), building=np.concatenate(out["owner"]),
        material=np.concatenate(out["mat"]), uv=np.concatenate(out["uv"]).astype(np.float32),
        materials=materials, area_m2=area, role=np.concatenate(out["role"]),
        opening_id=np.concatenate(out["id"]), openings=openings, built=built, dropped=dropped,
    )


__all__ = [
    "ROLE_PANEL", "ROLE_REVEAL", "ROLE_WALL", "WallMesh", "WallPlan", "blind_openings",
    "building_colours", "building_storeys", "cut_openings", "cut_walls", "entrance_rank",
    "era_colour", "ground_in_front", "is_house", "panel_material", "plan_walls", "street_sides",
]
