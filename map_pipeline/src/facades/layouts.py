"""The openings of a wall, from what its building is.

A house, a block of flats or a shop is laid out storey by storey from its
era (`facade_layout.layout_from_data`), or as the street photos measured it.
A monument is laid out the same way, storey by storey from its era, unless
it is a tower. The rest have openings of their kind (Appendix B of the plan
where the registers say nothing): a shed its roller doors and no windows, an
office and a school their window bands on a 1.8 m module, a church its tall
lancets, a tower a door, slits up its stair and its belfry openings near
the top, a glasshouse glass, a car park its open decks. A barn, a garden
shed, a transformer house or a closed building gets its one door
(`doors.DOORS`) in its entrance wall and no windows; a mast, a chimney or a
wind turbine (`buildings.is_slender`) gets nothing.

`tidy` keeps every layout buildable: no two openings overlap or touch, so
each is a hole of its own with wall round it (`reveals`).
"""

from __future__ import annotations

import numpy as np

from ..buildings import (
    ARCH_APARTMENT as APARTMENT, ARCH_CHURCH as CHURCH, ARCH_GARAGES as GARAGES,
    ARCH_GLASSHOUSE as GLASSHOUSE, ARCH_HALL as HALL, ARCH_HOUSE as HOUSE,
    ARCH_INDUSTRIAL as INDUSTRIAL, ARCH_MONUMENTAL as MONUMENTAL, ARCH_MOSQUE as MOSQUE,
    ARCH_OFFICE as OFFICE, ARCH_PARKING as PARKING, ARCH_RETAIL as RETAIL, ARCH_SCHOOL as SCHOOL,
    is_slender,
)
from ..doors import NO_DOOR_KINDS, closed_door
from ..facade_layout import DOOR_H_M, DOOR_W_M, FacadeLayout, Opening, era_for, layout_from_data

# A wall smaller than this holds no opening: narrower is a pier or the
# return of a bay; lower holds no storey with a window and its sill.
MIN_WIDTH_M = 1.5
MIN_HEIGHT_M = 2.2
# A wall rising this far over its shoulders is a gable end.
GABLE_M = 1.0
# Two openings keep at least this much wall between them, and from the
# wall's ends.
OPENING_GAP_M = 0.1

# A wall of glass: panels about this wide and one storey high, a strip of
# wall between them, so a neighbour against part of it closes only the
# panels it stands before (`walls.blind_openings`).
GLASS_PANEL_M = 3.6

# Appendix B: a shed's roller door, and the door beside it.
ROLLER_W_M, ROLLER_H_M = 4.0, 4.2
ROLLER_EVERY_M = 16.0
GARAGE_W_M, GARAGE_H_M, GARAGE_BAY_M = 2.4, 2.1, 2.8
# Appendix B: an office's window band, 1.6 m high on a 1.8 m module.
BAND_H_M, BAND_MODULE_M, BAND_SILL_M = 1.6, 1.8, 0.9
OFFICE_STOREY_M = 3.3
BANDS_FROM_YEAR = 1960
# A church: one lancet per bay of this width, one on a narrower face it
# fits, smaller ones on its low walls. A mosque: arched windows.
CHURCH_BAY_M, LANCET_W_M = 6.0, 1.6
LOW_LANCET_W_M, LOW_CHURCH_M = 1.0, 6.0
MOSQUE_BAY_M, MOSQUE_W_M, MOSQUE_ROW_M = 4.0, 1.4, 7.0
# A tower: taller than this many times the side of its footprint, with no
# storeys to count. Its door, slits up the stair every few metres, and the
# belfry openings under its top.
TOWER_MIN_M, TOWER_RATIO = 20.0, 3.0
TOWER_DOOR_W_M, TOWER_DOOR_H_M = 1.4, 3.2
SLIT_W_M, SLIT_H_M, SLIT_EVERY_M = 0.45, 1.4, 7.0
BELFRY_W_M, BELFRY_GAP_M, BELFRY_SHARE, BELFRY_MAX_M = 1.3, 0.8, 0.12, 6.0
# The kinds laid out storey by storey from the era.
STOREYED = frozenset({HOUSE, APARTMENT, RETAIL})
# Ground floors the points inside call a shop front.
SHOP_GROUND = frozenset({"shop", "horeca", "supermarket", "hotel"})


def _empty(face: int, width_m: float, z_min: float, z_max: float, ground_z: float, eave: float,
           note: str) -> FacadeLayout:
    layout = FacadeLayout(face=face, width_m=float(width_m), z_min=float(z_min),
                          z_max=float(z_max), ground_z=float(ground_z), eave_z=float(eave),
                          floors=[float(ground_z)], ground="none")
    layout.notes.append(note)
    return layout


def _centred(width_m: float, n: int, w: float) -> list[tuple[float, float]]:
    """`n` openings `w` wide centred in `n` equal bays across the wall."""
    bay = width_m / n
    return [((k + 0.5) * bay - w / 2.0, (k + 0.5) * bay + w / 2.0) for k in range(n)]


def kind_layout(archetype: int, *, face: int, width_m: float, z_min: float, z_max: float,
                ground_z: float, eave_z: float, year: int | None, entrance: bool,
                at_ground: bool) -> FacadeLayout | None:
    """The openings of a building of its own kind, or None for one laid out
    by its era."""
    eave = float(min(max(eave_z, ground_z + 2.6), z_max))
    height = eave - ground_z
    out = _empty(face, width_m, z_min, z_max, ground_z, eave, f"kind {archetype}")
    g0 = ground_z
    if archetype == INDUSTRIAL or archetype == GARAGES:
        if not (entrance and at_ground):
            return out
        if archetype == GARAGES:
            n = max(1, int(width_m // GARAGE_BAY_M))
            for a, b in _centred(width_m, n, GARAGE_W_M):
                out.openings.append(Opening("roller", a, b, g0, g0 + min(GARAGE_H_M, height - 0.3)))
            return out
        top = g0 + min(ROLLER_H_M, height - 0.6)
        n = max(1, int(round(width_m / ROLLER_EVERY_M)))
        doors = _centred(width_m, n, ROLLER_W_M) if width_m >= ROLLER_W_M + 3.0 else []
        for a, b in doors:
            out.openings.append(Opening("roller", a, b, g0, top))
        # The way in for people, beside the first roller door.
        if doors and doors[0][0] > DOOR_W_M + 1.0:
            x = doors[0][0] - 1.0 - DOOR_W_M
            out.openings.append(Opening("door", x, x + DOOR_W_M, g0, g0 + DOOR_H_M))
        return out
    if archetype in (OFFICE, SCHOOL) and year and year >= BANDS_FROM_YEAR:
        storeys = max(1, int(round(height / OFFICE_STOREY_M)))
        storey = height / storeys
        n = int((width_m - 0.6) // BAND_MODULE_M)
        if n >= 1:
            span = n * BAND_MODULE_M
            x0 = (width_m - span) / 2.0
            for k in range(storeys):
                z0 = g0 + k * storey + BAND_SILL_M
                z1 = min(z0 + BAND_H_M, g0 + (k + 1) * storey - 0.3)
                if z1 - z0 < 0.8:
                    continue
                for j in range(n):
                    a = x0 + j * BAND_MODULE_M
                    out.openings.append(Opening("band", a + 0.05, a + BAND_MODULE_M - 0.05, z0, z1))
        if entrance and at_ground and n >= 2:
            # The entrance in the middle of the ground storey's band.
            j = n // 2
            a = (width_m - n * BAND_MODULE_M) / 2.0 + j * BAND_MODULE_M
            out.openings = [o for o in out.openings if not (o.z0 < g0 + storey and o.x0 > a - 0.1 and o.x1 < a + BAND_MODULE_M + 0.1)]
            out.openings.append(Opening("door", a + 0.1, a + BAND_MODULE_M - 0.1, g0, g0 + 2.4))
        return out
    if archetype in (CHURCH, MOSQUE):
        if archetype == CHURCH:
            bay, w, kind = CHURCH_BAY_M, LANCET_W_M, "lancet"
            rows = [(g0 + 2.5, eave - 1.5)] if height > LOW_CHURCH_M else [(g0 + 1.0, eave - 0.6)]
            if height <= LOW_CHURCH_M:
                w = LOW_LANCET_W_M
        else:
            bay, w, kind = MOSQUE_BAY_M, MOSQUE_W_M, "arched"
            rows = []
            z = g0 + 1.5
            while z + 2.5 < eave - 0.8:
                rows.append((z, min(z + 3.5, eave - 0.8)))
                z += MOSQUE_ROW_M
        n = max(int(width_m // bay), 1 if width_m >= w + 1.0 else 0)
        for a, b in (_centred(width_m, n, w) if n else []):
            for z0, z1 in rows:
                if z1 - z0 >= 2.0:
                    out.openings.append(Opening(kind, a, b, z0, z1, arch=1.0))
        if entrance and at_ground and width_m >= 4.0:
            # The door under the middle window, which it replaces.
            c = width_m / 2.0
            out.openings = [o for o in out.openings if not (o.x0 < c + 1.0 and o.x1 > c - 1.0 and o.z0 < g0 + 4.0)]
            out.openings.append(Opening("door", c - 0.9, c + 0.9, g0, g0 + min(3.2, height - 0.5)))
        return out
    if archetype == MONUMENTAL:
        # Only a tower gets here (`face_layout`).
        return tower_layout(out, width_m=width_m, ground_z=g0, eave=eave,
                            entrance=entrance and at_ground)
    if archetype == HALL:
        if entrance and at_ground and width_m >= 4.0:
            c = width_m / 2.0
            out.openings.append(Opening("door", c - 1.0, c + 1.0, g0, g0 + 2.4))
        return out
    if archetype == GLASSHOUSE:
        # On the wall itself: one high over a road (the Bruggebouw) starts
        # far above its ground.
        gap = OPENING_GAP_M
        z0, z1 = max(g0, z_min) + 0.4, min(eave, z_max) - gap
        if width_m < 0.6 or z1 - z0 < 0.6:
            return out
        xs = np.linspace(gap, width_m, max(1, round((width_m - gap) / GLASS_PANEL_M)) + 1)
        zs = np.linspace(z0, z1 + gap, max(1, round((z1 - z0) / GLASS_PANEL_M)) + 1)
        out.openings += [Opening("glass", float(a), float(b - gap), float(c), float(d - gap))
                         for a, b in zip(xs[:-1], xs[1:]) for c, d in zip(zs[:-1], zs[1:])]
        return out
    if archetype == PARKING:
        storeys = max(1, int(round(height / 3.0)))
        storey = height / storeys
        for k in range(storeys):
            z0 = g0 + k * storey + 1.0
            z1 = min(z0 + 1.5, g0 + (k + 1) * storey - 0.3)
            if z1 - z0 > 0.6 and width_m > 1.2:
                out.openings.append(Opening("deck", 0.3, width_m - 0.3, z0, z1))
        return out
    if archetype in STOREYED or archetype in (OFFICE, SCHOOL):
        return None
    # Closed, technical, barns, sheds: one door on the way in, no windows.
    door = closed_door(archetype, width_m, height) if entrance and at_ground else None
    if door is not None:
        c, (w, h) = width_m / 2.0, door
        out.openings.append(Opening("door", c - w / 2, c + w / 2, g0, g0 + h))
    return out


def is_tower(building) -> bool:
    """A monument that is a tower: called one, or tall for its footprint with
    no storeys to count."""
    if getattr(building, "kind", "") == "tower":
        return True
    footprint = float(getattr(building, "footprint_m2", 0.0) or 0.0)
    height = float(building.height_m)
    return (not getattr(building, "storeys_known", True) and height >= TOWER_MIN_M
            and footprint > 0.0 and height >= TOWER_RATIO * footprint ** 0.5)


def tower_layout(out: FacadeLayout, *, width_m: float, ground_z: float, eave: float,
                 entrance: bool) -> FacadeLayout:
    """A tower's few openings on one of its faces: the door at its foot on
    its way in, a slit every few metres up the stair beside it, and one or
    two tall belfry openings under the top. Not a grid."""
    if width_m < 2.0:
        return out
    height = eave - ground_z
    belfry_h = min(BELFRY_MAX_M, BELFRY_SHARE * height)
    top = eave - 1.0
    if belfry_h >= 2.0:
        w = min(BELFRY_W_M, 0.3 * width_m)
        pair = width_m >= 2 * w + BELFRY_GAP_M + 1.2
        c = width_m / 2.0
        for x in ((c - BELFRY_GAP_M / 2 - w, c + BELFRY_GAP_M / 2) if pair else (c - w / 2,)):
            out.openings.append(Opening("arched", x, x + w, top - belfry_h, top, arch=1.0))
    # The stair turns in a corner: its slits a third of the way along.
    x = width_m * (0.3 if width_m >= 4.0 else 0.5) - SLIT_W_M / 2
    z = ground_z + 4.5
    while z + SLIT_H_M < top - belfry_h - 2.0:
        out.openings.append(Opening("lancet", x, x + SLIT_W_M, z, z + SLIT_H_M, arch=1.0))
        z += SLIT_EVERY_M
    if entrance and height > TOWER_DOOR_H_M + 1.0:
        c = width_m / 2.0
        w = min(TOWER_DOOR_W_M, width_m - 0.6)
        out.openings.append(Opening("door", c - w / 2, c + w / 2, ground_z, ground_z + TOWER_DOOR_H_M,
                                    arch=1.0))
    return out


# Which of two overlapping openings stays: a door before a shop front before
# the rest; a shop's glass gives way round its door.
_PRIORITY = {"door": 0, "roller": 1, "shop": 2, "fascia": 3}


def with_fascia(layout: FacadeLayout) -> FacadeLayout:
    """A shop front's sign board as an opening of its own across the front,
    between the glass's head and the storey above (`FacadeLayout.fascia`),
    so it reads as a band of its own colour."""
    shop = [o for o in layout.openings if o.kind in ("shop", "door") and o.z0 < layout.ground_z + 1.0]
    if layout.fascia is None or not any(o.kind == "shop" for o in shop) \
            or any(o.kind == "fascia" for o in layout.openings):
        return layout
    z0, z1, _rgb = layout.fascia
    head = max(o.z1 for o in shop)
    z0, z1 = max(z0, head) + OPENING_GAP_M + 0.02, z1 - 0.02
    if z1 - z0 >= 0.3:
        layout.openings.append(Opening("fascia", min(o.x0 for o in shop), max(o.x1 for o in shop), z0, z1))
    return layout


def tidy(layout: FacadeLayout) -> FacadeLayout:
    """The layout's openings kept apart and inside the wall: each at least
    `OPENING_GAP_M` from the wall's ends and from every other one. A shop
    front's glass that runs into its door is cut back on either side of it;
    any other opening that runs into one kept before it goes."""
    gap = OPENING_GAP_M
    kept: list[Opening] = []

    def clear(o: Opening) -> bool:
        g = gap - 1e-6
        return all(o.x1 + g <= k.x0 or k.x1 + g <= o.x0 or o.z1 + g <= k.z0 or k.z1 + g <= o.z0
                   for k in kept)

    order = sorted(layout.openings, key=lambda o: (_PRIORITY.get(o.kind, 9), o.z0, o.x0))
    for o in order:
        x0, x1 = max(o.x0, gap), min(o.x1, layout.width_m - gap)
        if x1 - x0 < 0.3 or o.z1 - o.z0 < 0.3:
            continue
        o = Opening(o.kind, x0, x1, o.z0, o.z1, o.arch)
        if clear(o):
            kept.append(o)
            continue
        if o.kind != "shop":
            continue
        # The glass either side of what it runs into.
        pieces = [o]
        for k in kept:
            if o.z1 + gap <= k.z0 or k.z1 + gap <= o.z0:
                continue
            pieces = [part for p in pieces for part in (
                Opening(p.kind, p.x0, min(p.x1, k.x0 - gap), p.z0, p.z1),
                Opening(p.kind, max(p.x0, k.x1 + gap), p.x1, p.z0, p.z1),
            ) if part.x1 - part.x0 >= 0.6]
        kept.extend(p for p in pieces if clear(p))
    layout.openings = sorted(kept, key=lambda o: (o.z0, o.x0))
    return layout


def shoulders(face) -> float:
    """How high a wall runs its whole width: a gable end's shoulders, the
    top of any other wall."""
    tris = np.asarray(face.triangles, dtype=np.float64).reshape(-1, 3)
    if not len(tris):
        return float(face.z_max)
    s = (tris[:, :2] - np.asarray(face.start, dtype=np.float64)) @ np.array([-face.normal[1], face.normal[0]])
    z = tris[:, 2]
    return float(min(z[s < s.min() + 0.05].max(), z[s > s.max() - 0.05].max()))


def face_layout(face_index: int, face, building, *, archetype: int, entrance: bool,
                wall_rgb, measured: FacadeLayout | None = None, storeys=(None, None),
                min_quality: float = 0.5, ground_z: float | None = None) -> FacadeLayout:
    """One exposed wall's layout: as measured where the photos read it well,
    else from its building's kind, or its era and the registers.

    `ground_z` is the ground in front of the wall where it stands higher
    than the building's own lowest ground, as a street does along a block
    built over its car park: the ground storey starts there."""
    from ..facade_layout import merged_layout

    ground = float(building.ground_z_nap if ground_z is None else ground_z)
    eave = float(building.wall_top_nap or building.roof_max_nap)
    # A gable end's storeys stop at its shoulders, where the side walls'
    # eaves are; over them it has its attic windows, not storeys the slope
    # would cut.
    top = shoulders(face)
    if ground + MIN_HEIGHT_M < top < face.z_max - GABLE_M:
        eave = min(eave, top)
    at_ground = face.z_min <= ground + 1.0
    tower = archetype == MONUMENTAL and is_tower(building)
    if is_slender(building) and not tower:
        return _empty(face_index, face.width_m, face.z_min, face.z_max, ground,
                      eave, "slender: no openings")
    if archetype == MONUMENTAL and not tower:
        archetype = HOUSE  # a monument with storeys is laid out by them
    entrance = entrance and getattr(building, "kind", "") not in NO_DOOR_KINDS
    special = kind_layout(
        archetype, face=face_index, width_m=face.width_m, z_min=face.z_min, z_max=face.z_max,
        ground_z=ground, eave_z=eave, year=building.build_year,
        entrance=entrance, at_ground=at_ground,
    )
    if special is not None:
        special.wall_rgb = tuple(int(v) for v in wall_rgb)
        special.frame_rgb = (70, 74, 78) if archetype in (INDUSTRIAL, GARAGES, OFFICE, SCHOOL) \
            else era_for(building.build_year).frame_rgb
        return tidy(special)
    function = building.function
    if getattr(building, "ground_kind", "") in SHOP_GROUND:
        function = 1
    floors = int(building.floors) if getattr(building, "storeys_known", True) else None
    data = layout_from_data(
        face=face_index, width_m=face.width_m, z_min=face.z_min, z_max=face.z_max,
        ground_z=ground, eave_z=eave, function=function,
        year=building.build_year, floors=floors, wall_rgb=wall_rgb,
        storey_m=storeys[0], ground_m=storeys[1],
        footprint_m2=float(getattr(building, "footprint_m2", 0.0) or 0.0),
        entrance=entrance, seed=face.building,
    )
    return tidy(with_fascia(merged_layout(measured, data, min_quality=min_quality)))


__all__ = ["MIN_HEIGHT_M", "MIN_WIDTH_M", "OPENING_GAP_M", "face_layout", "is_slender",
           "is_tower", "kind_layout", "shoulders", "tidy", "tower_layout", "with_fascia"]
