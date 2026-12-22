"""Pitched roofs on table materials, chosen by the colour of their own photo.

A roof as steep as `CREASE_DEG` or steeper wears clay pantiles, dark tiles,
slates or thatch, whichever the median colour of the 8 cm roof photo over the
building's pitched roof is nearest (`materials.roof_row`); a shed's or a
hall's pitched roof corrugated steel. Its UVs run along the eaves and up the
slope, in metres over the size of the row's photograph (contract 4.2), so a
tile is a tile's size. A flat roof keeps the photo, which shows what stands
on it, and so does a shallow one: 3DBAG folds a flat roof or a curved
one (the station hall's wave) into shallow facets, and tiles on those make a
patchwork of what the photo shows as one roof.

The photo is read for its median colour and its share of warm pixels
(`reading`): the far slope of a ridge roof lies in the flight's shadow, and
a red roof's median falls between its pale sunlit side and its dark one.
"""

from __future__ import annotations

import numpy as np

from ..materials import material as table_row
from .materials import PITCHED_DEG, lab, roof_row

# Shallower than this a slope is a crease in a flat or curved roof, as 3DBAG
# reconstructs it, and keeps the photo. Steeper, it is a roof of tiles,
# however small: a dormer's or a turret's.
CREASE_DEG = 25.0
# Samples per square metre of roof, and at most per building.
SAMPLES_PER_M2 = 25.0
MAX_SAMPLES = 4000
# A photo pixel this blue and this dark is a solar panel (CIE b*, L*).
PANEL_B, PANEL_L = -4.0, 50.0
# A pixel this red and this yellow is clay (CIE a*, b*).
WARM_A, WARM_B = 6.0, 3.0


def slopes_deg(tris: np.ndarray) -> np.ndarray:
    """Each triangle's slope from level, in degrees; 90 for one facing down
    or sideways."""
    tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(n, axis=1)
    length[length == 0] = 1.0
    cos = n[:, 2] / length
    return np.where(cos > 0, np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))), 90.0)


def pitched(tris: np.ndarray) -> np.ndarray:
    """Which roof triangles are pitched: facing up, steeper than level."""
    slope = slopes_deg(tris)
    return (slope > PITCHED_DEG) & (slope < 89.0)


def tiled(tris: np.ndarray) -> np.ndarray:
    """Which roof triangles wear tiles: pitched, and no crease."""
    return pitched(tris) & (slopes_deg(tris) >= CREASE_DEG)


def _samples(tris: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Points spread over triangles by area: ``(triangle index, barycentric)``."""
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    total = float(area.sum())
    n = int(min(MAX_SAMPLES, max(8, total * SAMPLES_PER_M2)))
    which = rng.choice(len(tris), size=n, p=area / total) if total > 0 else np.zeros(n, int)
    a, b = rng.random(n), rng.random(n)
    flip = a + b > 1.0
    a[flip], b[flip] = 1.0 - a[flip], 1.0 - b[flip]
    return which, np.column_stack([1.0 - a - b, a, b])


def reading(pixels: np.ndarray):
    """What a roof's photo pixels say: ``(median sRGB, warm share)``, or None.

    Solar panels (dark and blue) are left out: they lie on the tiles, they
    are not them. Red clay reads red on both slopes, its sunlit side pale
    and its shaded side dark, so the share of warm pixels says more than
    the median alone, which falls between the two.
    """
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 3)
    if len(pixels) < 4:
        return None
    L, a, b = np.moveaxis(lab(pixels), -1, 0)
    panel = (b < PANEL_B) & (L < PANEL_L)
    if (~panel).sum() >= 4:
        pixels, L, a, b = pixels[~panel], L[~panel], a[~panel], b[~panel]
    warm = float(((a > WARM_A) & (b > WARM_B)).mean())
    return tuple(int(round(v)) for v in np.median(pixels, axis=0)), round(warm, 3)


def atlas_colours(roofs: list[np.ndarray], roof_uv: np.ndarray, roof_page: np.ndarray,
                  pages: list[np.ndarray], *, seed: int = 0) -> list:
    """Per building, the `reading` of the roof photo over its pitched roof,
    or None (no pitched roof, or not on the atlas).

    `roof_uv` and `roof_page` are per roof triangle in the order of `roofs`
    (`roofs.roof_uvs`); `pages` the atlas pages as arrays, row 0 at the top.
    """
    rng = np.random.default_rng(seed)
    out = []
    start = 0
    for tris in roofs:
        tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
        n = len(tris)
        uv, page = roof_uv[start:start + n], roof_page[start:start + n]
        start += n
        mask = tiled(tris) & (page >= 0) if n else np.zeros(0, bool)
        if not mask.any():
            out.append(None)
            continue
        which, bary = _samples(tris[mask], rng)
        corner_uv = np.asarray(uv, dtype=np.float64)[mask][which]
        point = (corner_uv * bary[:, :, None]).sum(axis=1)
        on = page[mask][which]
        values = []
        for p in np.unique(on):
            image = pages[int(p)]
            h, w = image.shape[:2]
            sel = point[on == p]
            x = np.clip((sel[:, 0] * w).astype(int), 0, w - 1)
            y = np.clip(((1.0 - sel[:, 1]) * h).astype(int), 0, h - 1)
            values.append(image[y, x, :3])
        out.append(reading(np.concatenate(values)))
    return out


def image_colours(roofs: list[np.ndarray], image: np.ndarray, world, *, seed: int = 0) -> list:
    """The same from an image georeferenced by a world file ``(A, D, B, E,
    C, F)``: the aerial, where the roofs have no photo of their own."""
    a, _d, _b, e, c, f = (float(v) for v in world)
    h, w = image.shape[:2]
    rng = np.random.default_rng(seed)
    out = []
    for tris in roofs:
        tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
        mask = tiled(tris) if len(tris) else np.zeros(0, bool)
        if not mask.any():
            out.append(None)
            continue
        which, bary = _samples(tris[mask], rng)
        point = (tris[mask][which][:, :, :2] * bary[:, :, None]).sum(axis=1)
        x = np.clip(((point[:, 0] - c) / a).astype(int), 0, w - 1)
        y = np.clip(((point[:, 1] - f) / e).astype(int), 0, h - 1)
        out.append(reading(image[y, x, :3]))
    return out


def roof_uv(tris: np.ndarray, size_m: float, origin=(0.0, 0.0)) -> np.ndarray:
    """UVs along the eaves and up the slope, in metres over `size_m`, per
    corner: (n, 3, 2). Seen from above the eaves run left to right, so a
    photograph is never mirrored."""
    tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    eave = np.column_stack([-n[:, 1], n[:, 0], np.zeros(len(n))])
    length = np.linalg.norm(eave, axis=1)
    flat = length < 1e-6
    eave[flat] = (1.0, 0.0, 0.0)
    eave /= np.maximum(np.linalg.norm(eave, axis=1), 1e-12)[:, None]
    up = np.cross(n, eave)
    p = tris - np.array([origin[0], origin[1], 0.0])
    u = (p * eave[:, None, :]).sum(axis=2)
    v = (p * up[:, None, :]).sum(axis=2)
    return np.stack([u, v], axis=-1) / max(float(size_m), 0.1)


def plan_roofs(buildings, colours: list, *, origin=(0.0, 0.0)):
    """Per roof triangle in buildings order: its material's index into the
    returned row list, -1 for one that keeps the photo, and its UVs; and
    the stats per row (roofs, triangles, m2)."""
    rows: list[str] = []
    material, uvs, stats = [], [], {}
    for index, building in enumerate(buildings.buildings):
        tris = np.asarray(building.roof_tris, dtype=np.float64).reshape(-1, 3, 3)
        if not len(tris):
            continue
        on = tiled(tris)
        mine = np.full(len(tris), -1, dtype=np.int16)
        uv = np.zeros((len(tris), 3, 2), dtype=np.float32)
        area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
        if on.any():
            slope = float(np.average(slopes_deg(tris[on]), weights=area[on]))
            colour = colours[index] if index < len(colours) else None
            row = roof_row(colour, building.archetype, slope, building.build_year)
            if row not in rows:
                rows.append(row)
            mine[on] = rows.index(row)
            uv[on] = roof_uv(tris[on], table_row(row).size_m, origin)
            entry = stats.setdefault(row, {"roofs": 0, "triangles": 0, "m2": 0.0})
            entry["roofs"] += 1
            entry["triangles"] += int(on.sum())
            entry["m2"] += float(area[on].sum())
        if (~on).any():
            entry = stats.setdefault("photo", {"roofs": 0, "triangles": 0, "m2": 0.0})
            entry["roofs"] += 1
            entry["triangles"] += int((~on).sum())
            entry["m2"] += float(area[~on].sum())
        material.append(mine)
        uvs.append(uv)
    for entry in stats.values():
        entry["m2"] = round(entry["m2"], 1)
    if not material:
        return rows, np.zeros(0, np.int16), np.zeros((0, 3, 2), np.float32), stats
    return rows, np.concatenate(material), np.concatenate(uvs), stats


__all__ = ["atlas_colours", "image_colours", "pitched", "plan_roofs", "reading", "roof_uv",
           "slopes_deg", "tiled"]
