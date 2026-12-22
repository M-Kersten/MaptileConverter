"""What finishes the walls and roofs: a gutter along every pitched roof's
eaves, a trim along every flat roof's edge, a plinth along every wall's foot
(package B3), each a box on the `parts.Boxes` the openings' parts are on.

An eave is a level edge of a pitched roof that no other roof triangle
shares and over which the roof rises; a flat roof's edge is any level edge
of a flat roof that no other shares. Either is finished only where an
exposed wall of its own building stands under it (`_walls_under`): not where
a roof meets a neighbour's wall, a higher part of its own building, or the
break of a mansard. The gutter hangs on the wall under the eaves; the trim
caps the wall's top and stands a little over the roof.

The plinth runs along the foot of every exposed wall of a building that has
one (`PLINTH_KINDS`: brick and render, not a shed, a glasshouse or a mast),
its height by era (`parts.ERA_PARTS`), broken where a door, a roller door
or a shop front (its stall risers and piers) comes down to the foot.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..buildings import (
    ARCH_APARTMENT, ARCH_CHURCH, ARCH_HOUSE, ARCH_MONUMENTAL, ARCH_MOSQUE, ARCH_OFFICE,
    ARCH_RETAIL, ARCH_SCHOOL, is_slender,
)
from ..facade_layout import era_for
from .materials import WallMaterial
from .parts import (
    BACK, BOTTOM, ERA_PARTS, FRONT, LEFT, ON_WALL, PIER_END_M, RIGHT, TOP, Boxes,
)
from .roofs import pitched, slopes_deg

GUTTER_MATERIAL = "Goot_Zink"
TRIM_MATERIAL = "Daktrim"
PLINTH_MATERIAL = "Plint"
# A gutter: how far it stands out, its height, how far past the eaves' ends.
GUTTER_OUT_M, GUTTER_H_M, GUTTER_PAST_M = 0.14, 0.13, 0.05
# A roof trim: out of the wall, back over the roof, down the wall, up over
# the roof, past the edge's ends.
TRIM_OUT_M, TRIM_IN_M, TRIM_DOWN_M, TRIM_UP_M, TRIM_PAST_M = 0.03, 0.05, 0.15, 0.05, 0.03
# A plinth stands this far out of the wall and reaches this far into the
# ground; it stands its height over the ground in front, up to this much
# over the wall's foot.
PLINTH_OUT_M, PLINTH_DOWN_M, RAISED_MAX_M = 0.025, 0.1, 1.0
# An opening this little over the plinth breaks it: its sill would meet it.
SILL_ROOM_M = 0.15
PLINTH_KINDS = frozenset({ARCH_HOUSE, ARCH_APARTMENT, ARCH_RETAIL, ARCH_OFFICE, ARCH_SCHOOL,
                          ARCH_MONUMENTAL, ARCH_CHURCH, ARCH_MOSQUE})
# A roof edge counts as level within this rise, and as an edge from this length.
LEVEL_M, MIN_EDGE_M = 0.03, 0.3
# The roof rises at least this much over an eave.
EAVE_RISE_M = 0.2
# Edges closer than this along one line are one run.
JOIN_M = 0.05
# A roof edge this far inside its wall's face, or this far out over it, is
# on that wall.
FLUSH_M, OVERHANG_M = 0.1, 0.4


def roof_edges(tris: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """A building's eaves and flat roof edges, as ``(kind, a, b, out)``:
    "gutter" or "trim", the edge's ends (3D) and the level direction out
    of the roof, away from it."""
    tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    if not len(tris):
        return []
    slope = pitched(tris)
    flat = slopes_deg(tris) <= 10.0
    a = np.concatenate([tris[:, i] for i in range(3)])
    b = np.concatenate([tris[:, (i + 1) % 3] for i in range(3)])
    c = np.concatenate([tris[:, (i + 2) % 3] for i in range(3)])
    owner = np.tile(np.arange(len(tris)), 3)
    # Each edge by its ends to the millimetre, the lesser end first.
    ka, kb = np.round(a * 1000).astype(np.int64), np.round(b * 1000).astype(np.int64)
    first = (ka[:, 0] < kb[:, 0]) | (ka[:, 0] == kb[:, 0]) & (
        (ka[:, 1] < kb[:, 1]) | (ka[:, 1] == kb[:, 1]) & (ka[:, 2] <= kb[:, 2]))
    key = np.where(first[:, None], np.concatenate([ka, kb], axis=1), np.concatenate([kb, ka], axis=1))
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    lone = counts[inverse.ravel()] == 1
    level = np.abs(a[:, 2] - b[:, 2]) < LEVEL_M
    long = np.linalg.norm((b - a)[:, :2], axis=1) >= MIN_EDGE_M
    eave = slope[owner] & (c[:, 2] > np.maximum(a[:, 2], b[:, 2]) + EAVE_RISE_M)
    edge = flat[owner]
    out = []
    for i in np.flatnonzero(lone & level & long & (eave | edge)):
        d = (b[i] - a[i])[:2]
        d = d / np.linalg.norm(d)
        n = np.array([d[1], -d[0]])
        if float(np.dot(n, c[i, :2] - a[i, :2])) > 0:
            n = -n
        out.append(("gutter" if eave[i] else "trim", a[i], b[i], n))
    return out


def _walls_under(a, b, n, faces) -> list[tuple[float, float]]:
    """Where along the edge a-b (fractions of it) an exposed wall of the
    building stands right under it, facing the way the roof ends: flush
    with it, or a little in under an overhang."""
    mid, z = 0.5 * (a[:2] + b[:2]), 0.5 * (a[2] + b[2])
    out = []
    for face in faces:
        if not face.exposed or float(np.dot(face.normal, n)) < 0.9:
            continue
        start = np.asarray(face.start, dtype=np.float64)
        if not -FLUSH_M <= float(np.dot(mid - start, face.normal)) <= OVERHANG_M:
            continue
        if not face.z_min + 0.5 < z <= face.z_max + 0.15:
            continue
        tangent = np.array([-face.normal[1], face.normal[0]])
        sa, sb = float(np.dot(a[:2] - start, tangent)), float(np.dot(b[:2] - start, tangent))
        if abs(sb - sa) < 1e-9:
            continue
        lo, hi = sorted(((0.0 - sa) / (sb - sa), (face.width_m - sa) / (sb - sa)))
        if min(hi, 1.0) - max(lo, 0.0) > 1e-3:
            out.append((max(lo, 0.0), min(hi, 1.0)))
    return out


def _runs(edges) -> list[tuple[str, np.ndarray, np.ndarray, float, float]]:
    """Edges on one line joined into runs: ``(kind, origin, out, length, z)``
    with the origin at the run's start, the run along the out direction
    turned left."""
    lines = defaultdict(list)
    for kind, a, b, n in edges:
        t = np.array([-n[1], n[0]])
        d, z = float(np.dot(a[:2], n)), 0.5 * float(a[2] + b[2])
        angle = round(float(np.degrees(np.arctan2(n[1], n[0]))) / 2.0)
        s0, s1 = sorted((float(np.dot(a[:2], t)), float(np.dot(b[:2], t))))
        lines[(kind, angle, round(d / JOIN_M), round(z / JOIN_M))].append((s0, s1, n, t, d, z))
    out = []
    for (kind, *_), parts in lines.items():
        parts.sort(key=lambda p: p[0])
        n, t, d, z = parts[0][2:]
        start, end = parts[0][0], parts[0][1]
        for s0, s1, *_rest in parts[1:] + [(np.inf, np.inf, None)]:
            if s0 <= end + JOIN_M:
                end = max(end, s1)
                continue
            out.append((kind, np.array([*(t * start + n * d), z]), np.array([*n, 0.0]), end - start, z))
            start, end = s0, s1
    return out


def roof_parts(boxes: Boxes, building, index: int, faces) -> None:
    """The gutters and roof trims of one building."""
    edges = [(kind, a + (b - a) * t0, a + (b - a) * t1, n) for kind, a, b, n in roof_edges(building.roof_tris)
             for t0, t1 in _walls_under(a, b, n, faces)]
    ground = float(building.ground_z_nap)
    for kind, origin, out, length, _z in _runs(edges):
        along = np.array([-out[1], out[0], 0.0])
        f = boxes.frame(origin, along, out)
        if kind == "gutter":
            boxes.add(f, (-GUTTER_PAST_M, length + GUTTER_PAST_M), (0.0, GUTTER_OUT_M),
                      (-GUTTER_H_M, -0.01), ON_WALL, WallMaterial(GUTTER_MATERIAL, None), "gutter",
                      index, ground)
        else:
            boxes.add(f, (-TRIM_PAST_M, length + TRIM_PAST_M), (-TRIM_IN_M, TRIM_OUT_M),
                      (-TRIM_DOWN_M, TRIM_UP_M), ON_WALL | BACK, WallMaterial(TRIM_MATERIAL, None),
                      "trim", index, ground)


def _subtract(runs: list, cuts: list) -> list:
    for c0, c1 in cuts:
        runs = [part for a, b in runs for part in ((a, min(b, c0)), (max(a, c1), b)) if part[1] - part[0] > 0.05]
    return runs


def plinth_parts(boxes: Boxes, building, index: int, face, recesses: list, ground_at=None) -> None:
    """The plinth along one exposed wall's foot, broken where an opening or
    a shop front comes down to it; its height over the ground in front of
    it where `ground_at(x, y)` says that stands higher than the foot, as a
    street does along a building's raised side, which buried it."""
    height = ERA_PARTS[era_for(building.build_year).name].plinth_m
    tris = np.asarray(face.triangles, dtype=np.float64).reshape(-1, 3, 3)
    start = np.asarray(face.start, dtype=np.float64)
    tangent = np.array([-face.normal[1], face.normal[0]])
    runs = []
    for i in range(3):
        p, q = tris[:, i], tris[:, (i + 1) % 3]
        foot = (p[:, 2] < face.z_min + 0.02) & (q[:, 2] < face.z_min + 0.02)
        for x, y in zip((p[foot, :2] - start) @ tangent, (q[foot, :2] - start) @ tangent):
            runs.append((min(x, y), max(x, y)))
    runs.sort()
    joined = []
    for a, b in runs:
        if joined and a <= joined[-1][1] + JOIN_M:
            joined[-1] = (joined[-1][0], max(joined[-1][1], b))
        elif b - a > 1e-3:
            joined.append((a, b))
    if joined:
        height += _raised(start, tangent, face, joined[0][0], joined[-1][1], ground_at)
    cuts, shop = [], []
    for r in recesses:
        x0 = float(np.dot(r.origin[:2] - start, tangent))
        if r.layout.ground == "shop" and r.kind in ("shop", "door"):
            shop += [x0, x0 + r.width]
        elif float(r.origin[2]) - SILL_ROOM_M < face.z_min + height:
            cuts.append((x0, x0 + r.width))
    if shop:
        cuts.append((min(shop) - PIER_END_M, max(shop) + PIER_END_M))
    ends = (joined[0][0], joined[-1][1]) if joined else (0.0, 0.0)
    f = boxes.frame([*start, face.z_min], [*tangent, 0.0], [*face.normal, 0.0])
    for a, b in _subtract(joined, cuts):
        a -= PLINTH_OUT_M if abs(a - ends[0]) < 1e-6 else 0.0
        b += PLINTH_OUT_M if abs(b - ends[1]) < 1e-6 else 0.0
        boxes.add(f, (a, b), (0.0, PLINTH_OUT_M), (-PLINTH_DOWN_M, height), FRONT | TOP | LEFT | RIGHT,
                  WallMaterial(PLINTH_MATERIAL, None), "plinth", index, float(building.ground_z_nap))


def _raised(start, tangent, face, a: float, b: float, ground_at) -> float:
    """How far the ground in front of a wall between `a` and `b` along it
    stands over its foot, at most `RAISED_MAX_M`; 0 where it is lower or
    nothing says."""
    if ground_at is None:
        return 0.0
    points = np.array([start + tangent * x + np.asarray(face.normal) * 0.3 for x in (a, 0.5 * (a + b), b)])
    try:
        z = np.asarray(ground_at(points[:, 0], points[:, 1]), dtype=np.float64)
    except Exception:  # noqa: BLE001 - a sampler outside its grid
        return 0.0
    z = z[np.isfinite(z)]
    return float(np.clip(z.max() - face.z_min, 0.0, RAISED_MAX_M)) if len(z) else 0.0


def edge_parts(boxes: Boxes, buildings, faces, walls, ground_at=None) -> None:
    """Every building's gutters, roof trims and plinths, on `boxes`; `faces`
    are its walls (`photo_coverage.WallFace`, exposure marked), `walls` the
    walls as cut, whose openings break the plinths; `ground_at(x, y)` the
    ground in front of them."""
    by_building = defaultdict(list)
    for face in faces or ():
        by_building[face.building].append(face)
    recesses = defaultdict(list)
    for r in walls.openings:
        recesses[tuple(r.key)].append(r)
    for index, building in enumerate(buildings.buildings):
        if is_slender(building):
            continue
        mine = by_building.get(index, [])
        if len(building.roof_tris):
            roof_parts(boxes, building, index, mine)
        if building.archetype not in PLINTH_KINDS:
            continue
        for face in mine:
            if face.exposed and face.z_min <= building.ground_z_nap + 0.3:
                plinth_parts(boxes, building, index, face, recesses.get(tuple(face.key), []), ground_at)


__all__ = ["GUTTER_MATERIAL", "PLINTH_KINDS", "PLINTH_MATERIAL", "TRIM_MATERIAL", "edge_parts",
           "plinth_parts", "roof_edges", "roof_parts"]
