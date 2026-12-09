"""Walls as facets: the wall surfaces of a building, grouped per plane.

A facet is a piece of wall in one vertical plane: an outline in (u, v) with
the holes it has, u in metres along the wall and v the NAP height. u runs
anticlockwise round the building seen from above, so with the outward normal
n, u runs along z x n and (u, v) is a right-handed frame on the outside of
the wall: an anticlockwise outline in (u, v) faces out.

Each facet gets a class from what stands in front of it:

* `narrow`: under 2.5 m wide, whatever else.
* `blind`: a neighbour's footprint within 0.5 m in front of most of it.
* `street`: free in front, and public ground (a BGT road, walkway or cycle
  path) within 25 m along the normal before any other building, for most of
  it.
* `yard`: free in front, no public ground.

`front` keeps the street, yard or blind of a narrow facet too.

Coordinates are local to a building: x and y less its `origin`, z in NAP.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely

# Wall surfaces of one building join one facet when their planes are this
# close: one degree, five centimetres.
PLANE_COS = math.cos(math.radians(1.0))
PLANE_M = 0.05
# Outlines snap to 0.1 mm (`outline`), Blender's weld; 3DBAG's own vertices
# lie on a millimetre grid, so two of them never snap together, and a corner
# within half a millimetre of a source vertex is that vertex (`to_3d`).
GRID_M = 0.0001
SOURCE_M = 0.0005
NARROW_M = 2.5
BLIND_M = 0.5
STREET_M = 25.0
# Test points along the base of a wall, about this far apart.
STEP_M = 1.0
# A wall matches a footprint edge within this angle and distance.
EDGE_COS = math.cos(math.radians(5.0))
EDGE_M = 0.25


@dataclass
class Facet:
    normal: np.ndarray  # (3,) outward, horizontal, unit
    offset: float  # normal . p for every point p of the plane (local)
    outline: shapely.Polygon  # (u, v): u = along . p, v = z
    corners: np.ndarray  # (k, 3) the source vertices in this plane (local)
    kind: str = "yard"
    # What stands in front, narrow or not: a front door can go in a porch
    # recess under 2.5 m wide.
    front: str = "yard"
    # Added to u for the wall UV, so it runs on round the footprint.
    u_shift: float = 0.0

    @property
    def along(self) -> np.ndarray:
        return np.array([-self.normal[1], self.normal[0], 0.0])

    @property
    def width(self) -> float:
        minx, _, maxx, _ = self.outline.bounds
        return maxx - minx

    def to_3d(self, uv: np.ndarray) -> np.ndarray:
        """Points of the outline in 3D: the source vertex where one lies
        there, so walls meet roofs exactly, else the point on the plane."""
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        out = (
            uv[:, :1] * self.along + self.offset * self.normal
            + uv[:, 1:] * np.array([0.0, 0.0, 1.0])
        )
        corner_uv = np.column_stack([self.corners @ self.along, self.corners[:, 2]])
        squared = ((uv[:, None, :] - corner_uv[None, :, :]) ** 2).sum(axis=-1)
        nearest = squared.argmin(axis=1)
        hit = squared[np.arange(len(uv)), nearest] < SOURCE_M**2
        out[hit] = self.corners[nearest[hit]]
        return out

    def triangles(self) -> tuple[np.ndarray, np.ndarray]:
        """The facet as triangles facing out: ((n, 3, 3) local, (n, 3, 2) in (u, v))."""
        import mapbox_earcut

        rings = [np.asarray(self.outline.exterior.coords)[:-1]] + [
            np.asarray(ring.coords)[:-1] for ring in self.outline.interiors
        ]
        flat = np.concatenate(rings)
        ends = np.cumsum([len(ring) for ring in rings]).astype(np.uint32)
        index = np.asarray(mapbox_earcut.triangulate_float64(flat, ends), dtype=np.int64)
        index = index.reshape(-1, 3)
        uv, xyz = flat[index], self.to_3d(flat)[index]
        a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        signed = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        # Two corners snapped onto one source vertex leave nothing to draw.
        area = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1)
        keep = (np.abs(signed) > 1e-9) & (area > 1e-9)
        uv, xyz, flipped = uv[keep], xyz[keep], signed[keep] < 0
        uv[flipped], xyz[flipped] = uv[flipped][:, ::-1], xyz[flipped][:, ::-1]
        return xyz, uv


def wall_facets(tris: np.ndarray, faces: np.ndarray) -> list[Facet]:
    """Group a building's wall triangles (local) per plane into facets.

    `faces` says which source surface each triangle came from; a surface
    keeps its triangles together, whatever their own normals say.
    """
    if not len(tris):
        return []
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    count = int(faces.max()) + 1
    area_normal = np.zeros((count, 3))
    np.add.at(area_normal, faces, cross)
    centre = np.zeros((count, 3))
    np.add.at(centre, faces, tris.mean(axis=1))
    centre /= np.maximum(np.bincount(faces, minlength=count), 1)[:, None]
    horizontal = np.hypot(area_normal[:, 0], area_normal[:, 1])

    planes: list[tuple[np.ndarray, float, list[int]]] = []
    for surface in np.argsort(-horizontal):
        if horizontal[surface] < 1e-9:
            continue
        normal = np.array([*area_normal[surface, :2] / horizontal[surface], 0.0])
        for plane_normal, offset, members in planes:
            if (
                normal @ plane_normal > PLANE_COS
                and abs(plane_normal @ centre[surface] - offset) < PLANE_M
            ):
                members.append(int(surface))
                break
        else:
            planes.append((normal, float(normal @ centre[surface]), [int(surface)]))

    plane_of = np.full(count, -1)
    for index, (_, _, members) in enumerate(planes):
        plane_of[members] = index
    plane_of = plane_of[faces]
    facets = []
    for index, (normal, offset, _) in enumerate(planes):
        along = np.array([-normal[1], normal[0], 0.0])
        mine = tris[plane_of == index]
        pieces = outline(np.stack([mine @ along, mine[:, :, 2]], axis=-1), faces[plane_of == index])
        corners = mine.reshape(-1, 3)
        for part in shapely.get_parts(pieces):
            if part.geom_type == "Polygon" and part.area > 1e-6:
                facets.append(Facet(normal, offset, shapely.orient_polygons(part), corners))
    return facets


def outline(triangles: np.ndarray, faces: np.ndarray) -> list:
    """The pieces of wall the 2D triangles make, with `faces` the source
    surface of each.

    A surface's own triangles tile it, which a coverage union joins fast.
    Surfaces join where they meet, snapped to `GRID_M`, which closes the
    hairline gaps between two that share an edge without sharing its
    vertices. Two that overlap stay apart: they are walls a few centimetres
    behind one another, each with its own roof edge, and one outline round
    both would match neither.
    """
    polygons = shapely.polygons(triangles)
    keep = shapely.area(polygons) > 1e-8
    pieces: list = []
    for face in np.unique(faces[keep]):
        piece = _tiled(polygons[keep & (faces == face)])
        for index, other in enumerate(pieces):
            if other.intersects(piece) and other.intersection(piece).area < 1e-4:
                pieces[index] = shapely.union_all([other, piece], grid_size=GRID_M)
                break
        else:
            pieces.append(piece)
    return pieces


def _tiled(polygons):
    """The union of polygons that tile edge to edge; a plain union where
    they do not (a roof face seen from above can fold over itself)."""
    try:
        joined = shapely.coverage_union_all(polygons)
        if joined.is_valid:
            return joined
    except shapely.errors.GEOSException:
        pass
    return shapely.union_all(polygons, grid_size=GRID_M)


def wrap_round(facets: list[Facet], footprint) -> None:
    """Set each facet's `u_shift`, so wall u is the distance round the
    footprint (local) and runs on round a corner.

    A facet matches the footprint edge it stands on; one that stands on none
    (a set-back storey, the wall above a lower part) keeps its own u.
    """
    if footprint is None or not facets:
        return
    a_list, b_list, start_list = [], [], []
    for polygon in shapely.get_parts(shapely.orient_polygons(footprint)):
        if polygon.geom_type != "Polygon":
            continue
        for ring in (polygon.exterior, *polygon.interiors):
            points = np.asarray(ring.coords)[:, :2]
            lengths = np.hypot(*(points[1:] - points[:-1]).T)
            a_list.append(points[:-1])
            b_list.append(points[1:])
            start_list.append(np.concatenate([[0.0], np.cumsum(lengths)[:-1]]))
    if not a_list:
        return
    a, b, start = np.concatenate(a_list), np.concatenate(b_list), np.concatenate(start_list)
    length = np.maximum(np.hypot(*(b - a).T), 1e-9)
    direction = (b - a) / length[:, None]
    for facet in facets:
        along, normal = facet.along[:2], facet.normal[:2]
        ua, ub = a @ along, b @ along
        umin, _, umax, _ = facet.outline.bounds
        overlap = np.minimum(ub, umax) - np.maximum(ua, umin)
        fits = (
            (direction @ along > EDGE_COS)
            & (np.abs(0.5 * (a + b) @ normal - facet.offset) < EDGE_M)
            & (overlap > 0)
        )
        if fits.any():
            best = np.flatnonzero(fits)[np.argmax(overlap[fits])]
            facet.u_shift = float(start[best] - ua[best])


def classify(
    facets: list[list[Facet]], origins: np.ndarray, footprints: list, public: list
) -> None:
    """Class every facet in place (see the module notes), and say what
    stands in front of it in `front`, narrow or not.

    `facets` and `origins` are per building, `footprints` the buildings'
    footprints in RD (shapely, one per building), `public` the public ground
    as shapely polygons in RD.
    """
    points, normals, owner, which = [], [], [], []
    flat = [(b, f) for b, fs in enumerate(facets) for f in fs]
    for index, (building, facet) in enumerate(flat):
        umin, _, umax, _ = facet.outline.bounds
        count = max(1, int(round((umax - umin) / STEP_M)))
        u = umin + (np.arange(count) + 0.5) * (umax - umin) / count
        base = u[:, None] * facet.along[:2] + facet.offset * facet.normal[:2]
        points.append(base + origins[building])
        normals.append(np.repeat(facet.normal[None, :2], count, axis=0))
        owner.append(np.full(count, building))
        which.append(np.full(count, index))
    if not points:
        return
    points, normals = np.concatenate(points), np.concatenate(normals)
    owner, which = np.concatenate(owner), np.concatenate(which)

    starts = points + 0.05 * normals
    buildings = shapely.STRtree(footprints)
    near = shapely.linestrings(np.stack([starts, points + BLIND_M * normals], axis=1))
    hit, building = buildings.query(near, predicate="intersects")
    blind = np.zeros(len(points), dtype=bool)
    blind[hit[building != owner[hit]]] = True

    rays = shapely.linestrings(np.stack([starts, points + STREET_M * normals], axis=1))
    road = _first_hit(rays, starts, public)
    other = _first_hit(rays, starts, footprints, owner)
    sees_street = road < other

    for index, (_, facet) in enumerate(flat):
        mine = which == index
        free = mine & ~blind
        if blind[mine].mean() >= 0.5:
            facet.front = "blind"
        elif sees_street[free].mean() >= 0.5:
            facet.front = "street"
        else:
            facet.front = "yard"
        facet.kind = "narrow" if facet.width < NARROW_M else facet.front


def _first_hit(rays, starts: np.ndarray, shapes: list, owner: np.ndarray | None = None):
    """How far along each ray the first of `shapes` lies; inf for none.
    With `owner`, shape `owner[ray]` is the ray's own and does not count."""
    out = np.full(len(rays), np.inf)
    if not len(shapes):
        return out
    shapes = np.asarray(shapes, dtype=object)
    ray, shape = shapely.STRtree(shapes).query(rays, predicate="intersects")
    if owner is not None:
        keep = shape != owner[ray]
        ray, shape = ray[keep], shape[keep]
    if len(ray):
        crossing = shapely.intersection(rays[ray], shapes[shape])
        distance = shapely.distance(shapely.points(starts[ray]), crossing)
        np.minimum.at(out, ray, distance)
    return out


__all__ = ["Facet", "classify", "wall_facets", "wrap_round"]
