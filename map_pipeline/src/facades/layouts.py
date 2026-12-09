"""The openings of a wall, from what its building is.

A house, a block of flats or a shop is laid out storey by storey from its
era (`facade_layout.layout_from_data`), or as the street photos measured it.
The rest have openings of their kind (Appendix B of the plan where the
registers say nothing): a shed its roller doors and no windows, an office
and a school their window bands on a 1.8 m module, a church its tall
lancets, a glasshouse glass, a car park its open decks. A mast, a chimney
or a wind turbine (`buildings.is_slender`), a tower with nothing in it, a
barn and a shed get none: their door, where they have one, is geometry
(`src/doors.py`).
"""

from __future__ import annotations

from ..buildings import (
    ARCH_APARTMENT as APARTMENT, ARCH_CHURCH as CHURCH, ARCH_GARAGES as GARAGES,
    ARCH_GLASSHOUSE as GLASSHOUSE, ARCH_HALL as HALL, ARCH_HOUSE as HOUSE,
    ARCH_INDUSTRIAL as INDUSTRIAL, ARCH_MONUMENTAL as MONUMENTAL, ARCH_MOSQUE as MOSQUE,
    ARCH_OFFICE as OFFICE, ARCH_PARKING as PARKING, ARCH_RETAIL as RETAIL, ARCH_SCHOOL as SCHOOL,
    is_slender,
)
from ..facade_layout import DOOR_H_M, DOOR_W_M, FacadeLayout, Opening, era_for, layout_from_data

# A wall smaller than this holds no opening.
MIN_WIDTH_M = 1.5
MIN_HEIGHT_M = 2.5

# Appendix B: a shed's roller door, and the door beside it.
ROLLER_W_M, ROLLER_H_M = 4.0, 4.2
ROLLER_EVERY_M = 16.0
GARAGE_W_M, GARAGE_H_M, GARAGE_BAY_M = 2.4, 2.1, 2.8
# Appendix B: an office's window band, 1.6 m high on a 1.8 m module.
BAND_H_M, BAND_MODULE_M, BAND_SILL_M = 1.6, 1.8, 0.9
OFFICE_STOREY_M = 3.3
BANDS_FROM_YEAR = 1960
# A church: one lancet per bay of this width.
CHURCH_BAY_M, LANCET_W_M = 6.0, 1.6
MONUMENT_BAY_M, MONUMENT_W_M, MONUMENT_ROW_M = 4.0, 1.4, 7.0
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
    if archetype in (CHURCH, MONUMENTAL, MOSQUE):
        if archetype == CHURCH:
            bay, w, kind = CHURCH_BAY_M, LANCET_W_M, "lancet"
            rows = [(g0 + 2.5, eave - 1.5)] if height > 6.0 else []
        else:
            bay, w, kind = MONUMENT_BAY_M, MONUMENT_W_M, "arched"
            rows = []
            z = g0 + 1.5
            while z + 2.5 < eave - 0.8:
                rows.append((z, min(z + 3.5, eave - 0.8)))
                z += MONUMENT_ROW_M
        n = int(width_m // bay)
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
    if archetype == HALL:
        if entrance and at_ground and width_m >= 4.0:
            c = width_m / 2.0
            out.openings.append(Opening("door", c - 1.0, c + 1.0, g0, g0 + 2.4))
        return out
    if archetype == GLASSHOUSE:
        if width_m > 0.6 and height > 1.0:
            out.openings.append(Opening("glass", 0.1, width_m - 0.1, g0 + 0.4, eave - 0.1))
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
    # Closed, technical, barns, sheds: no openings; a door is geometry.
    return out


def face_layout(face_index: int, face, building, *, archetype: int, entrance: bool,
                wall_rgb, measured: FacadeLayout | None = None, storeys=(None, None),
                min_quality: float = 0.5) -> FacadeLayout:
    """One exposed wall's layout: as measured where the photos read it well,
    else from its building's kind, or its era and the registers."""
    from ..facade_layout import merged_layout

    eave = float(building.wall_top_nap or building.roof_max_nap)
    at_ground = face.z_min <= building.ground_z_nap + 1.0
    if is_slender(building):
        return _empty(face_index, face.width_m, face.z_min, face.z_max, building.ground_z_nap,
                      eave, "slender: no openings")
    special = kind_layout(
        archetype, face=face_index, width_m=face.width_m, z_min=face.z_min, z_max=face.z_max,
        ground_z=building.ground_z_nap, eave_z=eave, year=building.build_year,
        entrance=entrance, at_ground=at_ground,
    )
    if special is not None:
        special.wall_rgb = tuple(int(v) for v in wall_rgb)
        special.frame_rgb = (70, 74, 78) if archetype in (INDUSTRIAL, GARAGES, OFFICE, SCHOOL) \
            else era_for(building.build_year).frame_rgb
        return special
    function = building.function
    if getattr(building, "ground_kind", "") in SHOP_GROUND:
        function = 1
    floors = int(building.floors) if getattr(building, "storeys_known", True) else None
    data = layout_from_data(
        face=face_index, width_m=face.width_m, z_min=face.z_min, z_max=face.z_max,
        ground_z=building.ground_z_nap, eave_z=eave, function=function,
        year=building.build_year, floors=floors, wall_rgb=wall_rgb,
        storey_m=storeys[0], ground_m=storeys[1],
        footprint_m2=float(getattr(building, "footprint_m2", 0.0) or 0.0),
        entrance=entrance, seed=face.building,
    )
    return merged_layout(measured, data, min_quality=min_quality)


__all__ = ["MIN_HEIGHT_M", "MIN_WIDTH_M", "face_layout", "is_slender", "kind_layout"]
