"""Openings as geometry: each opening set back into its wall by a reveal.

`walls.cut_openings` cuts every opening's rectangle out of its wall's
triangles; what falls inside one is its cells, and every edge round them is
shared with the wall beside it. Here the cells move back into the wall by
the opening's reveal depth and become the panel that closes it, and a reveal
face runs from each edge of the rim back to the panel's edge: the four sides
of the opening, cut where the wall's own triangles cut its rim, so the
reveal shares every point with the wall in front and the panel behind. The
wall stays closed, nothing meets anything in the middle of an edge, and the
building stays the shell it was.

Winding follows the cells: a cell is wound as its wall, outward, so its rim
runs round it counter-clockwise seen from outside; a reveal face made from
each rim edge in that direction faces into the opening (the sill up, the
head down, each side towards the other), and the panel faces out, as the
wall does.

The buildings are hollow shells, so the panel is opaque: it wears the
painted opening (`openings`) or a table row, never glass to see through.

An opening is built only where its rectangle lies whole on one plane of its
wall (`within`): a window that a gable's slope cuts is lowered under it, by
a third at most; a door whose foot stands lower than the wall's is raised,
by a metre at most; one that still does not fit, or straddles a step in the
wall, stays wall, and the wall is cut along the openings that do. So no
opening touches the wall's outline, but a door at its foot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Appendix B: how far an opening is set back, by era, where nothing measured
# it; and the kinds that are set back their own way.
ERA_REVEAL_M = {
    "historic": 0.10, "interbellum": 0.10, "postwar": 0.08, "modern": 0.08,
    "contemporary": 0.12,
}
KIND_REVEAL_M = {
    # A front door stands deeper than its windows; a shop front deeper still.
    "door": 0.15, "shop": 0.15, "shopdoor": 0.2,
    # Appendix B, industrial: a roller door sits nearly flush.
    "roller": 0.05, "band": 0.08, "glass": 0.03,
    # A church's and a tower's walls are thick.
    "lancet": 0.25, "arched": 0.2,
    # The sign board over a shop front, just behind the wall.
    "fascia": 0.03,
    # A car park's open deck: dark under the floor above.
    "deck": 1.2,
}
# How far an opening's cells may stray from one plane, and from its
# rectangle, and still be built.
PLANE_TOL_M = 0.03
EDGE_TOL_M = 0.02
# A door cut short at its foot keeps at least this much.
MIN_DOOR_LEFT_M = 1.6
# What an opening keeps from the wall's outline: it never shares a point
# with a roof or the next wall.
CLEAR_M = 0.02
_KEY = 1e-6


def reveal_depth(kind: str, era: str) -> float:
    """How far an opening of this kind on a wall of this era is set back."""
    if kind in KIND_REVEAL_M:
        return KIND_REVEAL_M[kind]
    return ERA_REVEAL_M.get(era, 0.1)


@dataclass
class Recess:
    """An opening as built: where its rim lies on the wall and how deep its
    reveal runs. What package B3 hangs frames, glass, sills and door leaves
    on: the panel's plane is ``origin + inward * depth``, the sill runs from
    ``origin`` along ``along`` for ``width``, the head ``height`` above it."""

    key: tuple
    opening: object  # facade_layout.Opening, as planned
    face: object  # photo_coverage.WallFace
    layout: object  # facade_layout.FacadeLayout
    era: str
    building: int
    depth: float
    # The bottom-left corner of the rim on the wall's face seen from
    # outside, RD and NAP; the unit vectors along the wall to the right and
    # into the building; the rim's width and height as built.
    origin: np.ndarray
    along: np.ndarray
    inward: np.ndarray
    width: float
    height: float

    @property
    def kind(self) -> str:
        return self.opening.kind


def outline(triangles: np.ndarray, tangent):
    """A wall's outline in its own plane, metres along `tangent` and NAP, a
    tenth of a millimetre wider all round, so the cracks between 3DBAG's
    triangles do not count as outside; and the same `CLEAR_M` inside it, where
    an opening has to stay."""
    import shapely

    tangent = np.asarray(tangent, dtype=np.float64)
    flat = np.stack([triangles[:, :, :2] @ tangent, triangles[:, :, 2]], axis=-1)
    polys = shapely.polygons(np.concatenate([flat, flat[:, :1]], axis=1))
    shape = shapely.union_all(polys[shapely.area(polys) > 1e-9]).buffer(1e-4)
    return shape, shape.buffer(-CLEAR_M)


def within(shapes, triangles: np.ndarray, tangent, normal, rect, *, at_foot: bool):
    """The rectangle ``(s0, s1, z0, z1)`` an opening planned as `rect` can
    have on a wall of these `shapes` (`outline`), or None. It keeps
    `CLEAR_M` from the wall's outline, but for a door standing on the wall's
    foot; its head is lowered where a gable's slope or a step cuts it, or a
    window's sill raised where the wall starts higher, by a third at most; a
    door's foot is raised where the wall stands on higher ground than the
    building's, by a metre at most; and the wall under it is one plane."""
    import shapely

    shape, inner = shapes
    s0, s1, z0, z1 = (float(v) for v in rect)

    def fits(a, b):
        return bool(inner.contains(shapely.box(s0, a, s1, b)))

    def stands(a, b):
        return bool(inner.contains(shapely.box(s0, a + 2 * CLEAR_M, s1, b))
                    and shape.contains(shapely.box(s0, a, s1, b)))

    def lowest(test, lo, hi):
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if test(mid) else (mid, hi)
        return hi

    ok = (lambda a, b: stands(a, b) or fits(a, b)) if at_foot else fits
    if not ok(z0, z1) and at_foot and fits(z0 + 1.0, z1):
        z0 = lowest(lambda a: fits(a, z1), z0, z0 + 1.0)
        ok = fits
    if not ok(z0, z1):
        keep = (z1 - z0) * (2.0 / 3.0)
        if ok(z0, z0 + keep):
            z1 = -lowest(lambda b: ok(z0, -b), -z1, -(z0 + keep))
        elif not at_foot and fits(z1 - keep, z1):
            z0 = lowest(lambda a: fits(a, z1), z0, z1 - keep)
        else:
            return None
    if at_foot and z1 - z0 < MIN_DOOR_LEFT_M:
        return None
    # One plane under it: a step in the wall would tear its reveal.
    tangent = np.asarray(tangent, dtype=np.float64)
    flat = np.stack([triangles[:, :, :2] @ tangent, triangles[:, :, 2]], axis=-1)
    under = shapely.intersects(shapely.polygons(np.concatenate([flat, flat[:, :1]], axis=1)),
                               shapely.box(s0 + 1e-3, z0 + 1e-3, s1 - 1e-3, z1 - 1e-3))
    offset = triangles[under][:, :, :2].reshape(-1, 2) @ np.asarray(normal, dtype=np.float64)
    if len(offset) and float(offset.max() - offset.min()) > PLANE_TOL_M:
        return None
    return s0, s1, z0, z1


def fit(cells: np.ndarray, tangent, normal, rect) -> bool:
    """Whether the cells of an opening fill exactly the rectangle
    ``(s0, s1, z0, z1)`` they were cut for, on one plane."""
    tangent = np.asarray(tangent, dtype=np.float64)
    corners = cells.reshape(-1, 3)
    offset = corners[:, :2] @ np.asarray(normal, dtype=np.float64)
    if float(offset.max() - offset.min()) > PLANE_TOL_M:
        return False
    s, z = corners[:, :2] @ tangent, corners[:, 2]
    found = (float(s.min()), float(s.max()), float(z.min()), float(z.max()))
    if any(abs(a - b) > EDGE_TOL_M for a, b in zip(found, rect)):
        return False
    area = 0.5 * float(np.linalg.norm(
        np.cross(cells[:, 1] - cells[:, 0], cells[:, 2] - cells[:, 0]), axis=1).sum())
    box = (rect[1] - rect[0]) * (rect[3] - rect[2])
    return abs(area - box) <= 0.01 * box + 1e-4


def rim(cells: np.ndarray) -> np.ndarray:
    """The edges round a set of cells, each as its cell runs it: (m, 2, 3).
    An edge two cells share is inside; one only one cell has is the rim."""
    edges = np.stack([cells, np.roll(cells, -1, axis=1)], axis=2).reshape(-1, 2, 3)
    keys = np.round(edges / _KEY).astype(np.int64)
    forward = [tuple(map(tuple, k)) for k in keys]
    count: dict = {}
    for a, b in forward:
        pair = (a, b) if a <= b else (b, a)
        count[pair] = count.get(pair, 0) + 1
    keep = [count[(a, b) if a <= b else (b, a)] == 1 for a, b in forward]
    return edges[np.asarray(keep, dtype=bool)]


def set_back(cells: np.ndarray, inward, depth: float) -> tuple[np.ndarray, np.ndarray]:
    """The panel, the cells moved `depth` along `inward` (3D), and the reveal
    faces from each rim edge back to the panel's: ``(panel, reveal)``, both
    (k, 3, 3), the panel facing out, the reveal into the opening."""
    move = np.asarray(inward, dtype=np.float64) * float(depth)
    panel = cells + move
    edges = rim(cells)
    if not len(edges):
        return panel, np.zeros((0, 3, 3))
    a, b = edges[:, 0], edges[:, 1]
    a2, b2 = a + move, b + move
    reveal = np.concatenate([np.stack([a, b, b2], axis=1), np.stack([a, b2, a2], axis=1)])
    return panel, reveal


__all__ = ["ERA_REVEAL_M", "KIND_REVEAL_M", "Recess", "fit", "outline", "reveal_depth", "rim",
           "set_back", "within"]
