"""Which wall triangles are one face of a wall.

A wall arrives from 3DBAG as a triangle soup, and its openings, its photo and
its texture coordinates are properties of the whole face: the triangles of
one building that point the same way and lie on the same line through the
plan. The key that names a face here names it in the buildings file too, so
the photo stage, working from the buildings in memory, and the walls, written
in another order, agree on which face is which. Plain numpy: the Blender stage
never needs it.
"""

from __future__ import annotations

import numpy as np

# How finely a wall's direction and position are binned when deciding which
# triangles belong to the same face. Loose enough to hold one wall together
# through floating-point noise, tight enough to keep the front of a building
# apart from its side.
DIRECTION_BIN_DEG = 2.0
OFFSET_BIN_M = 0.5


def wall_tangents(triangles: np.ndarray) -> np.ndarray:
    """Horizontal direction along each wall: its normal turned 90° about Z."""
    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]
    normals = np.cross(edge1, edge2)

    tangent = np.column_stack([normals[:, 1], -normals[:, 0]])
    lengths = np.linalg.norm(tangent, axis=1)
    # A near-horizontal face has no meaningful tangent; project it along +X.
    degenerate = lengths < 1e-9
    tangent[degenerate] = [1.0, 0.0]
    lengths[degenerate] = 1.0
    return tangent / lengths[:, None]


def wall_face_ids(
    triangles: np.ndarray, building_index: np.ndarray
) -> tuple[np.ndarray, int]:
    """Group wall triangles into the flat faces they were cut from.

    A facade arrives as a triangle soup but has to be textured as one surface,
    because bay spacing is a property of the whole wall rather than of each
    triangle. Triangles belong together when they are on the same building,
    point the same way, and lie on the same line through the plan.
    """
    face, keys = wall_face_keys(triangles, building_index)
    return face, len(keys)


def wall_face_keys(
    triangles: np.ndarray, building_index: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Like :func:`wall_face_ids`, with each face's key: building, direction
    bin and offset bin, as rows of an (n_faces, 3) array.

    The key names a face independently of the order its triangles came in,
    which is what lets the photo stage, working from the buildings in
    memory, and the buildings file, written in another order, agree on
    which face is which.
    """
    if len(triangles) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.int64)

    tangent = wall_tangents(triangles)

    azimuth = np.degrees(np.arctan2(tangent[:, 1], tangent[:, 0]))
    # The modulo folds the two ways of writing due south, ±180°, onto one bin.
    # Without it a wall facing that way splits down the middle.
    direction = np.round(azimuth / DIRECTION_BIN_DEG).astype(np.int64) % int(
        round(360.0 / DIRECTION_BIN_DEG / 2)
    )

    # How far the wall's line is from the origin, measured along its normal.
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    centroid = triangles.mean(axis=1)[:, :2]
    offset = np.round((centroid * normal).sum(axis=1) / OFFSET_BIN_M).astype(np.int64)

    keys = np.column_stack([building_index.astype(np.int64), direction, offset])
    unique, face = np.unique(keys, axis=0, return_inverse=True)
    face = face.reshape(-1).astype(np.int64)
    return face, unique


__all__ = [
    "wall_face_ids",
    "wall_face_keys",
    "wall_tangents",
]
