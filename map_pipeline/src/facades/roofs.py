"""Roofs: a table material per roof face, by slope and by the photo's colour.

Under 10 degrees a face is flat and gets bitumen, gravel or sedum; steeper,
it gets orange or dark tiles, slates or steel; a shed gets steel or bitumen. Which one comes from the aerial photo inside the roof's outline:
the median of the brighter half of its pixels (the photo has shadows),
nearest in Lab to how each material looks from the air (the palette). A building's flat
faces share one colour and its pitched faces another: the north side of a
roof is the same tiles as the south side, only in shadow.

UVs are metres along the eaves (u) and up the slope from the eaves (v).
"""

from __future__ import annotations

import math

import numpy as np
import shapely

FLAT_DEG = 10.0
# Pixels this close to a roof's outline are left out: the photo is not a true
# orthophoto, so its edge shows a strip of wall or street.
EDGE_M = 0.3

# How roofs look from the air in the PDOK photo, sRGB, per kind of roof:
# the medians of clusters of 2,354 measured roof colours over the four
# golden areas (2026-12-09), each named by looking at the roofs in it. The
# photo is hazy: sunlit clay tiles come out a pale peach, dark tiles a middle
# grey. The first entry of a kind is its material when the photo has nothing.
#
# Pitched roofs leave out `Dak_Riet`: in this photo thatch is the brown-grey
# of weathered tiles, and a city roof called thatch is worse than a thatched
# roof called tiles. They take `Dak_Staal` for a light, neutral roof (metal
# or glass), which no tile matches.
PALETTE_MATERIALS: dict[str, dict[tuple[int, int, int], str]] = {
    "flat": {
        (99, 102, 105): "Dak_Bitumen",
        (55, 64, 76): "Dak_Bitumen",
        (150, 148, 145): "Dak_Grind",
        (182, 176, 171): "Dak_Grind",
        (95, 105, 82): "Dak_Sedum",
    },
    "pitched": {
        (105, 106, 109): "Dak_Pannen_Antraciet",
        (140, 135, 133): "Dak_Pannen_Antraciet",  # in full sun
        (173, 145, 132): "Dak_Pannen_Oranje",
        (202, 185, 176): "Dak_Pannen_Oranje",  # in full sun
        (64, 70, 81): "Dak_Leien",
        (200, 202, 206): "Dak_Staal",
    },
    "industrial": {
        (150, 152, 155): "Dak_Staal",
        (200, 202, 206): "Dak_Staal",
        (99, 102, 105): "Dak_Bitumen",
        (55, 64, 76): "Dak_Bitumen",
    },
}


class Photo:
    """The aerial photo as an array, with its bbox in RD."""

    def __init__(self, path, bbox):
        from PIL import Image

        with Image.open(path) as image:
            self.rgb = np.asarray(image.convert("RGB"))
        rows, cols = self.rgb.shape[:2]
        self.xmin, self.ymax = bbox.xmin, bbox.ymax
        self.dx, self.dy = bbox.width / cols, bbox.height / rows

    def pixels(self, polygon) -> np.ndarray:
        """The (k, 3) pixels whose centres lie inside `polygon` (RD)."""
        rows, cols = self.rgb.shape[:2]
        minx, miny, maxx, maxy = polygon.bounds
        c0 = max(0, int(math.floor((minx - self.xmin) / self.dx)))
        c1 = min(cols, int(math.ceil((maxx - self.xmin) / self.dx)))
        r0 = max(0, int(math.floor((self.ymax - maxy) / self.dy)))
        r1 = min(rows, int(math.ceil((self.ymax - miny) / self.dy)))
        if c1 <= c0 or r1 <= r0:
            return np.zeros((0, 3), dtype=np.uint8)
        x = self.xmin + (np.arange(c0, c1) + 0.5) * self.dx
        y = self.ymax - (np.arange(r0, r1) + 0.5) * self.dy
        gx, gy = np.meshgrid(x, y)
        inside = shapely.contains_xy(polygon, gx, gy)
        return self.rgb[r0:r1, c0:c1][inside]


def lab(rgb) -> np.ndarray:
    """CIE Lab (D65) of sRGB colours in 0..255."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([
        [0.4124, 0.3576, 0.1805],
        [0.2126, 0.7152, 0.0722],
        [0.0193, 0.1192, 0.9505],
    ]).T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )


def roof_colour(pixels: np.ndarray) -> np.ndarray | None:
    """The median of the brighter half of the pixels, or None for too few."""
    if len(pixels) < 4:
        return None
    pixels = np.asarray(pixels, dtype=np.float64)
    luminance = pixels @ np.array([0.2126, 0.7152, 0.0722])
    return np.median(pixels[luminance >= np.median(luminance)], axis=0)


def nearest(colour, kind: str) -> str:
    """The material of the `kind` palette entry nearest `colour` in Lab; the
    first entry's for no colour."""
    entries = list(PALETTE_MATERIALS[kind].items())
    if colour is None:
        return entries[0][1]
    distance = np.linalg.norm(lab([rgb for rgb, _ in entries]) - lab(colour), axis=1)
    return entries[int(np.argmin(distance))][1]


def face_normals(tris: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The unit normal of each roof face, area weighted over its triangles."""
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals = np.zeros((int(faces.max()) + 1 if len(faces) else 0, 3))
    np.add.at(normals, faces, cross)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(length > 1e-12, normals / np.maximum(length, 1e-12), [0.0, 0.0, 1.0])


def is_flat(normals: np.ndarray) -> np.ndarray:
    return normals[:, 2] >= math.cos(math.radians(FLAT_DEG))


def roof_outline(tris_rd: np.ndarray, faces: np.ndarray):
    """The roof faces seen from above, less a strip along the edge."""
    from .facets import outline

    whole = shapely.union_all(outline(tris_rd[:, :, :2], faces))
    inner = whole.buffer(-EDGE_M)
    return inner if inner.area > 1.0 else whole


def roof_materials(
    tris_rd: np.ndarray, faces: np.ndarray, normals: np.ndarray, photo: Photo | None,
    *, industrial: bool,
) -> list[str | None]:
    """The material of each roof face; None for a face that looks down,
    which wears the wall's."""
    flat = is_flat(normals)
    down = normals[:, 2] < -0.05
    out: list[str | None] = [None] * len(normals)
    groups = (
        [(~down, "industrial")] if industrial
        else [(flat, "flat"), (~flat & ~down, "pitched")]
    )
    for members, kind in groups:
        if not members.any():
            continue
        colour = None
        if photo is not None:
            mine = members[faces]
            colour = roof_colour(photo.pixels(roof_outline(tris_rd[mine], faces[mine])))
        name = nearest(colour, kind)
        for face in np.flatnonzero(members):
            out[face] = name
    return out


def roof_uvs(tris: np.ndarray, faces: np.ndarray, normals: np.ndarray, axis: np.ndarray):
    """(n, 3, 2) metres: u along the eaves, v up the slope from the eaves.

    A flat face has no eaves to follow and runs along `axis`, the building's
    longest wall, so its texture lines up with the walls.
    """
    flat = is_flat(normals) | (normals[:, 2] < -0.05)
    eaves = np.column_stack([-normals[:, 1], normals[:, 0], np.zeros(len(normals))])
    eaves[flat] = axis
    eaves /= np.maximum(np.linalg.norm(eaves, axis=1, keepdims=True), 1e-12)
    up = np.cross(normals, eaves)
    e, s = eaves[faces], up[faces]
    u = np.einsum("nkj,nj->nk", tris, e)
    v = np.einsum("nkj,nj->nk", tris, s)
    low = np.full(len(normals), np.inf)
    np.minimum.at(low, faces, v.min(axis=1))
    return np.stack([u, v - low[faces][:, None]], axis=-1)


__all__ = ["PALETTE_MATERIALS", "Photo", "face_normals", "lab", "nearest",
           "roof_colour", "roof_materials", "roof_uvs"]
