"""The street on a bridge deck, drawn as the ground's own layers.

The BGT draws the roads, cycle paths and walkways on a bridge at level 1, over
the water at level 0. The layered ground is one sheet at level 0 and left them
out, and the bridge drew its deck in one paving end to end: on the Viebrug a
bus lane, cycle paths, footpaths and a road all one grey, the lane markings
and the kerbs stopping at the bridge. Here they are faces of the ground's own
road and walkway objects, in their own paving, on the deck's top
(`decks.deck_profile`), meeting the street at each end on the ground's own
vertices there (`decks.deck_ends`): the paving and its texture, the kerbs and
the lane markings carry on across the bridge. What no road or path covers is
the bridge's own deck (`DeckPlan.bare`, built by `structures.bridge_body`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

LOG = logging.getLogger(__name__)

# Shapes on a deck are cut on a grid this fine, so the pieces of one meet.
GRID_M = 1e-4
# A gap narrower than this between two areas on a deck, or between an area and
# the deck's end, is two surveys disagreeing: it goes to the area beside it.
SLIVER_M = 0.4
# A vertex of the street on a deck this close to another of its own, or to
# one of the ground's at an end, is that vertex; this close to an edge there,
# it splits the edge. The pieces of two areas on a deck met a few millimetres
# apart: Blender counted such corners as one, and the kerbs mitred off the
# edges between them reached 0.28 m out and 0.75 m up.
WELD_M = 0.005
# The ground under a deck stays at least this far under its top, out of sight,
# going down this far in from the deck's edge where it is at the street's
# height there (`_let_down`). A corner of the ground this near the edge is on
# it: the ground's outlines are simplified, the deck's is the BGT's.
UNDER_GAP_M = 0.3
UNDER_EDGE_M = 0.03
EDGE_NEAR_M = 0.3
# A face of the ground this much under a deck is under it. A walkway's
# kerbs are raised off the walkways laid flat, so one that overlaps the
# walkway on a deck at all takes the kerb to the wrong one (0.75 m up in
# Utrecht): it goes at a hundredth.
UNDER_SHARE = {"walkway": 0.01, "other": 0.25}
# What lies this far under a viaduct is seen from under it, the road's verge
# as well as the road, and keeps its layer.
SEEN_UNDER_M = 2.0
# Ground under a deck that falls this far, and steeper than this, within
# `ABUTMENT_NEAR_M` of a road or path through there is the deck's abutment: it
# drops at once (`_drop_at_abutments`). A bank under a viaduct is built at 1 in
# 1.5 at the steepest.
ABUTMENT_FALL_M = 2.0
ABUTMENT_GRADE = 0.7
ABUTMENT_NEAR_M = 0.5


@dataclass
class Storey:
    """Triangles on the decks, over the ground: a corner >= 0 is the ground's
    own vertex, where the street on a deck meets the street at its end, and
    -1 - i the storey's own vertex i."""

    vertices: np.ndarray  # (n, 3) RD, NAP
    faces: np.ndarray  # (F, 3)
    layer: np.ndarray  # (F,) the ground's layer
    material: np.ndarray  # (F,) index into layered.MATERIAL_NAMES
    deck: np.ndarray  # (F,) which deck

    def __len__(self) -> int:
        return int(len(self.faces))


def _polygons(geometry, least: float = 1e-4) -> list:
    import shapely

    return [p for p in shapely.get_parts(geometry)
            if p.geom_type == "Polygon" and not p.is_empty and p.area > least]


def _union(polygons):
    import shapely

    return shapely.union_all(np.array(polygons, dtype=object), grid_size=GRID_M)


def _areas_on_decks(areas, beds=None):
    """The BGT's roads, cycle paths and walkways above the ground: ``[(polygon,
    layer, material)]``, flights of steps left to the decks' stairs and the
    track beds (`beds`, the plan's ``track_bed_on_deck``) to the track's
    ballast."""
    import shapely

    from .layered import MATERIAL_NAMES, MOTORWAY, ROAD, WALKWAY, is_stair

    out = []
    for area in areas or ():
        if area.level < 1 or area.layer not in (ROAD, MOTORWAY, WALKWAY) or is_stair(area.functie):
            continue
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in area.rings if len(r) >= 4]
        if not rings or area.material not in MATERIAL_NAMES:
            continue
        polygon = shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))
        if polygon.is_empty or polygon.area <= 0.05:
            continue
        if beds is not None and polygon.intersection(beds).area > 0.5 * polygon.area:
            continue
        out.append((polygon, int(area.layer), MATERIAL_NAMES.index(area.material)))
    return out


def _regions(shape, wanted, tree) -> tuple[list, object]:
    """The areas on one deck's `shape`, none over another, and the slivers
    between them and its ends given to the one beside: ``[[layer, material,
    polygon]]``, and what is left of the deck."""
    import shapely

    regions, taken = [], None
    for index in sorted(int(i) for i in tree.query(shape, predicate="intersects")):
        polygon, layer, material = wanted[index]
        # An area that meets the deck along a side as well leaves a line of it.
        parts = _polygons(shapely.intersection(polygon, shape, grid_size=GRID_M), 0.01)
        if parts and taken is not None:
            parts = _polygons(shapely.difference(_union(parts), taken, grid_size=GRID_M), 0.01)
        if not parts:
            continue
        piece = _union(parts)
        regions.append([layer, material, piece])
        taken = piece if taken is None else shapely.union(taken, piece, grid_size=GRID_M)
    if not regions:
        return [], shape
    rest = shapely.difference(shape, taken, grid_size=GRID_M)
    wide = rest.buffer(-0.5 * SLIVER_M, join_style="mitre").buffer(0.5 * SLIVER_M, join_style="mitre")
    for bit in _polygons(shapely.difference(rest, wide, grid_size=GRID_M)):
        touch = [bit.boundary.intersection(r[2].buffer(1e-3)).length for r in regions]
        best = int(np.argmax(touch))
        if touch[best] > 0:
            regions[best][2] = shapely.union(regions[best][2], bit, grid_size=GRID_M)
    bare = shapely.difference(shape, _union([r[2] for r in regions]), grid_size=GRID_M)
    parts = _polygons(bare, 0.01)
    return regions, (_union(parts) if parts else shapely.Polygon())


def _triangles(region, span, cuts) -> np.ndarray:
    """One region cut into strips across the span and each laid in
    triangles: ``(T, 3, 2)``, anticlockwise."""
    import shapely

    from .structures import _slices

    # Centred across the span on the region, so the strips reach over it;
    # along the span the cuts stay where they are.
    across = np.array([-span[1], span[0]])
    middle = across * float((shapely.get_coordinates(region) @ across).mean())
    out = []
    for piece in _slices(region, span, middle, cuts):
        made = shapely.get_parts(shapely.constrained_delaunay_triangles(piece))
        if not len(made):
            continue
        tris = shapely.get_coordinates(made).reshape(len(made), 4, 2)[:, :3]
        out.append(tris)
    if not out:
        return np.zeros((0, 3, 2))
    tris = np.concatenate(out)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tris[area2 < 0] = tris[area2 < 0][:, ::-1]
    return tris[np.abs(area2) > 1e-10]


def _weld(points: np.ndarray, reach: float) -> np.ndarray:
    """For each point, the number of the vertex it is: points within `reach`
    of each other, through any chain of them, are one."""
    parent = np.arange(len(points))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cell = np.floor(points / reach).astype(np.int64)
    bins: dict = {}
    for i, key in enumerate(map(tuple, cell.tolist())):
        bins.setdefault(key, []).append(i)
    for (cx, cy), members in bins.items():
        near = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in bins.get((cx + dx, cy + dy), ())]
        near = np.asarray(near)
        for i in members:
            close = near[np.hypot(*(points[near] - points[i]).T) <= reach]
            for j in close.tolist():
                a, b = root(i), root(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    roots = np.array([root(i) for i in range(len(points))])
    _, number = np.unique(roots, return_inverse=True)
    return number.ravel()


# ---------------------------------------------------------------------------
# The ground, changed to meet the decks
# ---------------------------------------------------------------------------


def _split_edges(layers, cuts: dict) -> dict:
    """Each of the ground's edges in `cuts` (``(u, v)`` to points on it)
    split at those points, both faces either side cut into triangles fanned
    from the corner across; returns each point's new vertex id."""
    mesh = layers.mesh
    sizes = np.asarray(mesh.face_sizes, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    loops = np.asarray(mesh.face_loops, dtype=np.int64)
    following = np.arange(len(loops)) + 1
    following[starts + sizes - 1] = starts
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    wanted = {(min(u, v), max(u, v)) for u, v in cuts}
    hit = np.array([(min(a, b), max(a, b)) in wanted
                    for a, b in zip(loops.tolist(), loops[following].tolist())], dtype=bool)
    faces = np.unique(face_of[hit])
    vertices, measured = [mesh.vertices], [mesh.measured_z]
    vertex_on = [mesh.vertex_on]
    made, count = {}, len(mesh.vertices)
    for (u, v), points in cuts.items():
        a, b = mesh.vertices[u], mesh.vertices[v]
        ab = b[:2] - a[:2]
        t = np.clip(((np.asarray(points) - a[:2]) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        order = np.argsort(t)
        for k in order.tolist():
            vertices.append((a + (b - a) * t[k])[None, :])
            measured.append(np.array([mesh.measured_z[u] + (mesh.measured_z[v] - mesh.measured_z[u]) * t[k]]))
            vertex_on.append(np.array([int(mesh.vertex_on[u]) & int(mesh.vertex_on[v])]))
            made[(u, v, k)] = count
            count += 1
        made[(u, v)] = [made[(u, v, k)] for k in order.tolist()]
    new_tris, owner = [], []
    for f in faces.tolist():
        loop = loops[starts[f]: starts[f] + sizes[f]].tolist()
        tris = [loop[:3]] if len(loop) == 3 else [[loop[0], loop[1], loop[2]], [loop[0], loop[2], loop[3]]]
        for i in range(len(loop)):
            p, q = loop[i], loop[(i + 1) % len(loop)]
            inner = made.get((p, q)) or list(reversed(made.get((q, p), [])))
            if not inner:
                continue
            for index, tri in enumerate(tris):
                spot = [k for k in range(3) if tri[k] == p and tri[(k + 1) % 3] == q]
                if spot:
                    k = spot[0]
                    apex = tri[(k + 2) % 3]
                    chain = [p, *inner, q]
                    tris[index: index + 1] = [[chain[j], chain[j + 1], apex] for j in range(len(chain) - 1)]
                    break
        new_tris.extend(tris)
        owner.extend([f] * len(tris))
    keep = np.ones(len(sizes), dtype=bool)
    keep[faces] = False
    owner = np.asarray(owner, dtype=np.int64)
    mesh.vertices = np.vstack(vertices)
    mesh.measured_z = np.concatenate(measured)
    mesh.vertex_on = np.concatenate(vertex_on).astype(np.int32)
    mesh.face_loops = np.concatenate([loops[np.repeat(keep, sizes)], np.asarray(new_tris, dtype=np.int64).ravel()])
    mesh.face_sizes = np.concatenate([sizes[keep], np.full(len(owner), 3)]).astype(np.int32)
    for name in ("face_kind", "face_part"):
        array = np.asarray(getattr(mesh, name))
        setattr(mesh, name, np.concatenate([array[keep], array[owner]]))
    for name in ("face_material", "face_object"):
        array = np.asarray(getattr(layers, name))
        setattr(layers, name, np.concatenate([array[keep], array[owner]]))
    mesh._locator = None
    return made


def _seat(layers, shapes, tops, through=None, viaducts=None) -> tuple[int, int]:
    """The ground's road, walkway and grass faces under a deck made terrain,
    out of the layers' objects: a footpath on a wharf under the bridge would
    lie under the one on it, and the kerbs are built on the walkways laid
    flat. Not a way `through` under it (the plan's ``underpass``, shapely):
    made terrain, the cycle path through the Van Sijpesteijntunnel wore the
    aerial photo. Nor what lies `SEEN_UNDER_M` under one of the `viaducts`
    (shapely), which have no walkway on them. And every vertex under a deck, at the street's height at an
    abutment, put `UNDER_GAP_M` under its top; those on the deck's edge, which
    the ground beside it has as well, in a copy (`_let_down`). Returns how many
    of each."""
    import shapely

    from .decks import Sheet
    from .layered import TERRAIN, WALKWAY

    sheet = Sheet(layers)
    mesh = layers.mesh
    covered = _union(shapes)
    shapely.prepare(covered)
    near = sheet.near(covered, 3.0)
    under = np.zeros(len(sheet.sizes), dtype=bool)
    under[near] = shapely.contains_xy(covered, sheet.centre[near, 0], sheet.centre[near, 1])
    kind = np.asarray(mesh.face_kind)
    layered = near[(kind[near] != TERRAIN) & ~under[near]]
    if len(layered):
        rings = [sheet.xy[sheet.loops[sheet.starts[f]: sheet.starts[f] + sheet.sizes[f]]] for f in layered]
        polygons = np.array([shapely.Polygon(r) for r in rings], dtype=object)
        share = shapely.area(shapely.intersection(polygons, covered)) / np.maximum(shapely.area(polygons), 1e-9)
        limit = np.where(kind[layered] == WALKWAY, UNDER_SHARE["walkway"], UNDER_SHARE["other"])
        under[layered[share >= limit]] = True
    if through is not None and not through.is_empty:
        under &= ~shapely.contains_xy(through, sheet.centre[:, 0], sheet.centre[:, 1])
    if viaducts is not None and not viaducts.is_empty:
        rows = np.flatnonzero(under)
        middles = shapely.points(sheet.centre[rows])
        rows = rows[shapely.dwithin(middles, viaducts, 5.0)]
        # A face that only reaches in under it has its middle outside: the
        # deck's height over it is that of the edge nearest by.
        x, y = shapely.get_coordinates(
            shapely.shortest_line(viaducts, shapely.points(sheet.centre[rows])))[0::2].T
        high = np.array([sheet.z[sheet.loops[sheet.starts[f]: sheet.starts[f] + sheet.sizes[f]]].max() for f in rows])
        with np.errstate(invalid="ignore"):
            under[rows[np.asarray(tops(x, y), dtype=np.float64) - high > SEEN_UNDER_M]] = False
    made = under & (kind != TERRAIN)
    mesh.face_kind = np.where(made, TERRAIN, kind).astype(kind.dtype)
    layers.face_material = np.where(made, -1, layers.face_material)
    layers.face_object = np.where(made, -1, layers.face_object)
    face_of = np.repeat(np.arange(len(sheet.sizes)), sheet.sizes)
    outside = np.zeros(len(sheet.z), dtype=bool)
    outside[sheet.loops[~under[face_of]]] = True
    inside = np.zeros(len(sheet.z), dtype=bool)
    inside[sheet.loops[under[face_of]]] = True
    alone = np.flatnonzero(inside & ~outside)
    lowered = 0
    if len(alone):
        roof = np.asarray(tops(sheet.xy[alone, 0], sheet.xy[alone, 1]), dtype=np.float64)
        with np.errstate(invalid="ignore"):
            high = np.isfinite(roof) & (sheet.z[alone] > roof - UNDER_GAP_M)
        mesh.vertices[alone[high], 2] = roof[high] - UNDER_GAP_M
        lowered = int(high.sum())
    lowered += _let_down(layers, under, covered, tops)
    return int(made.sum()), lowered + _drop_at_abutments(layers, covered, through)


def _let_down(layers, under, covered, tops) -> int:
    """The ground's faces wholly `under` a deck let down from the deck's edge.

    A deck narrower than two of the ground's squares has no vertex of the
    ground under it alone: all are on its edge, at the height of the street or
    the grass beside it. The ends of the viaduct over the Maasdeltatunnel's ramp
    are 3 m deep, and the ground came up through the road on them. Such
    vertices are put on the deck's edge and get a copy for the faces under it,
    `UNDER_GAP_M` under its top and `UNDER_EDGE_M` further in; a face between
    the two keeps the sheet closed. One that would turn a face over stays.
    Returns how many were let down.
    """
    import shapely

    mesh = layers.mesh
    sizes, starts, loops, following, owner = _corners(mesh)
    xy = np.asarray(mesh.vertices, dtype=np.float64)[:, :2].copy()
    count = len(xy)

    close = covered.buffer(EDGE_NEAR_M)
    shapely.prepare(close)
    off = np.bincount(owner, ~shapely.intersects_xy(close, xy[loops, 0], xy[loops, 1]), minlength=len(sizes))
    inside = under & (off == 0)
    if not inside.any():
        return 0
    # The edge of what is under a deck: its sides no other face under it has.
    a, b = loops, loops[following]
    width = count + 1
    side = np.flatnonzero(inside[owner])
    side = side[~np.isin(a[side] * width + b[side], b[side] * width + a[side])]
    alone = side[~np.isin(a[side] * width + b[side], b * width + a)]  # the area's own edge
    a, b = a[side], b[side]
    # One way in and one way out: two decks' corners meeting at a point stay.
    once = np.flatnonzero((np.bincount(a, minlength=count) == 1) & (np.bincount(b, minlength=count) == 1))
    if not len(once):
        return 0
    onto = shapely.get_coordinates(shapely.shortest_line(shapely.points(xy[once]), covered.boundary))[1::2]
    near = np.hypot(*(onto - xy[once]).T) <= EDGE_NEAR_M
    once, onto = once[near], onto[near]
    roof = np.full(count, np.nan)
    roof[once] = tops(onto[:, 0], onto[:, 1])
    with np.errstate(invalid="ignore"):
        down = mesh.vertices[:, 2] > roof - UNDER_GAP_M + 1e-6
    if not down.any():
        return 0

    # Onto the deck's edge, for the faces either side.
    there = xy.copy()
    there[once] = onto
    move = down.copy()
    move[loops[alone]] = move[loops[following[alone]]] = False
    around = np.flatnonzero(np.bincount(owner, move[loops], minlength=len(sizes))[owner] > 0)
    while move.any():
        back = _turned(np.where(move[:, None], there, xy), around, mesh) & move
        if not back.any():
            break
        move &= ~back
    xy = np.where(move[:, None], there, xy)

    return _copied_down(layers, inside, side, down, roof - UNDER_GAP_M, xy)


def _drop_at_abutments(layers, covered, ways) -> int:
    """The ground under a deck that climbs from a road or path through there
    (`ways`, shapely) to the street at the deck's end, let down to the path.

    The ground is one sheet, and between the path and the street it had
    nothing but a slope: under a bridge over the wharf in Utrecht it climbed
    4.3 m in 1.4 m, through the headroom of the footpath. There stands the
    bridge's abutment, so it goes straight down at the street's edge, to the
    height of the path. Returns how many vertices were let down.
    """
    import shapely

    if ways is None or ways.is_empty:
        return 0
    mesh = layers.mesh
    sizes, starts, loops, following, owner = _corners(mesh)
    xy, z = np.asarray(mesh.vertices, dtype=np.float64)[:, :2].copy(), np.asarray(mesh.vertices)[:, 2]
    top, foot = np.maximum.reduceat(z[loops], starts), np.minimum.reduceat(z[loops], starts)
    steep = np.flatnonzero(top - foot > ABUTMENT_FALL_M)
    if not len(steep):
        return 0
    polygons = np.array([shapely.Polygon(xy[loops[starts[f]: starts[f] + sizes[f]]]) for f in steep], dtype=object)
    middle = np.column_stack([np.bincount(owner, xy[loops, k], minlength=len(sizes)) / sizes for k in (0, 1)])[steep]
    # How steep: off the face's normal (Newell's), about its own first corner.
    p = np.column_stack([xy, z])[loops] - np.column_stack([xy, z])[loops[starts[owner]]]
    q = np.column_stack([xy, z])[loops[following]] - np.column_stack([xy, z])[loops[starts[owner]]]
    nx, ny, nz = (np.bincount(owner, n, minlength=len(sizes))[steep] for n in np.cross(p, q).T)
    # Not one whose top is out past the deck: the yard beside a viaduct over
    # the street got a notch in its edge.
    high = z[loops] > foot[owner] + ABUTMENT_FALL_M
    out = high.copy()
    out[high] = ~shapely.dwithin(covered, shapely.points(xy[loops[high]]), EDGE_NEAR_M)
    bank = np.zeros(len(sizes), dtype=bool)
    bank[steep] = (shapely.contains_xy(covered, middle[:, 0], middle[:, 1])
                   & (np.hypot(nx, ny) > ABUTMENT_GRADE * np.abs(nz))
                   & (np.bincount(owner, out, minlength=len(sizes))[steep] == 0))
    # The whole of it: from the faces by the path on to those that hang off
    # the same corners of the street.
    inside = np.zeros(len(sizes), dtype=bool)
    inside[steep] = shapely.dwithin(polygons, ways, ABUTMENT_NEAR_M)
    inside &= bank
    while True:
        down = np.zeros(len(xy), dtype=bool)
        down[loops[inside[owner] & high]] = True
        more = bank & ~inside & (np.bincount(owner, down[loops] & high, minlength=len(sizes)) > 0)
        if not more.any():
            break
        inside |= more
    if not down.any():
        return 0
    corner = np.flatnonzero(inside[owner])
    # To the height of the path: of the lowest corner of a face it is on.
    to = np.full(len(xy), np.inf)
    np.minimum.at(to, loops[corner], foot[owner[corner]])
    a, b, width = loops, loops[following], len(xy) + 1
    side = corner[~np.isin(a[corner] * width + b[corner], b[corner] * width + a[corner])]
    # Where two such slopes meet at a point only, it stays.
    often = np.bincount(a[side], minlength=len(xy)) > 1
    return _copied_down(layers, inside, side, down & ~often, to, xy)


def _corners(mesh):
    """The faces' sizes and first corners, and of every corner its vertex, the
    next corner of its face and the face."""
    sizes = np.asarray(mesh.face_sizes, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    loops = np.asarray(mesh.face_loops, dtype=np.int64).copy()
    following = np.arange(len(loops)) + 1
    following[starts + sizes - 1] = starts
    return sizes, starts, loops, following, np.repeat(np.arange(len(sizes)), sizes)


def _turned(at, corner, mesh) -> np.ndarray:
    """The vertices of the faces of `corner` that do not look up at `at`."""
    sizes, starts, loops, following, owner = _corners(mesh)
    base = at[loops[starts[owner[corner]]]]
    p, q = at[loops[corner]] - base, at[loops[following[corner]]] - base
    twice = np.bincount(owner[corner], p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1], minlength=len(sizes))
    bad = np.zeros(len(at), dtype=bool)
    bad[loops[corner[twice[owner[corner]] <= 1e-9]]] = True
    return bad


def _copied_down(layers, inside, side, down, to, xy) -> int:
    """A copy of the vertices `down` for the faces `inside`, at the height
    `to` and `UNDER_EDGE_M` further in than `side` (the corners the edge of
    those faces goes from), and a face between the two, which keeps the sheet
    closed. `xy` is where the vertices go. Returns how many were copied."""
    from .layered import TERRAIN

    mesh = layers.mesh
    sizes, starts, loops, following, owner = _corners(mesh)
    count = len(xy)
    a, b = loops[side], loops[following[side]]
    # In from both sides it is on: the deck is on the left of each.
    ab = xy[b] - xy[a]
    normal = np.column_stack([-ab[:, 1], ab[:, 0]]) / np.maximum(np.hypot(*ab.T), 1e-12)[:, None]
    first, second = np.zeros_like(xy), np.zeros_like(xy)
    first[b], second[a] = normal, normal
    turn = np.maximum(1.0 + (first * second).sum(axis=1), 0.25)
    way_in = (first + second) / turn[:, None]
    reach = np.where(down, UNDER_EDGE_M, 0.0)
    corner = np.flatnonzero(inside[owner])
    while down.any():
        at = xy + reach[:, None] * way_in
        back = _turned(at, corner, mesh)
        # The strip from the edge to the copies, as the face it is made.
        u, v, w = xy[b] - xy[a], at[b] - xy[a], at[a] - xy[a]
        strip = (u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1]) + (v[:, 0] * w[:, 1] - w[:, 0] * v[:, 1])
        wrong = (down[a] | down[b]) & (strip <= 1e-9)
        back[a[wrong]] = back[b[wrong]] = True
        if not (back & down).any():
            break
        # Less far in a sliver of a face, or not at all.
        reach[back] = np.where(reach[back] > UNDER_EDGE_M / 10.0, reach[back] / 2.0, 0.0)
        down = reach > 0.0
    mesh.vertices = np.column_stack([xy, np.asarray(mesh.vertices)[:, 2]])
    mesh._locator = None
    if not down.any():
        return 0

    which = np.flatnonzero(down)
    copy = np.arange(count)
    copy[which] = count + np.arange(len(which))
    made = [[p, q, *(int(c) for c, o in ((copy[q], q), (copy[p], p)) if c != o)]
            for p, q in zip(a.tolist(), b.tolist()) if down[p] or down[q]]
    of = owner[side[down[a] | down[b]]]
    loops[corner] = copy[loops[corner]]
    mesh.vertices = np.vstack([
        mesh.vertices, np.column_stack([at[which], to[which]]),
    ])
    mesh.measured_z = np.concatenate([mesh.measured_z, np.asarray(mesh.measured_z)[which]])
    mesh.vertex_on = np.concatenate([mesh.vertex_on, np.asarray(mesh.vertex_on)[which]])
    mesh.face_loops = np.concatenate([loops, *(np.asarray(m, dtype=np.int64) for m in made)])
    mesh.face_sizes = np.concatenate([sizes, [len(m) for m in made]]).astype(np.int32)
    mesh.face_part = np.concatenate([mesh.face_part, np.asarray(mesh.face_part)[of]])
    kind = np.asarray(mesh.face_kind)
    mesh.face_kind = np.concatenate([kind, np.full(len(made), TERRAIN, dtype=kind.dtype)])
    for name in ("face_material", "face_object"):
        array = np.asarray(getattr(layers, name))
        setattr(layers, name, np.concatenate([array, np.full(len(made), -1, dtype=array.dtype)]))
    return len(which)


def _flat_at_sharp_corners(layers, rounds: int = 12) -> int:
    """The walkway on the decks without its kerb where its outline, the
    ground's and the decks' together, has a needle or a slit: those faces
    become road in their own paving. Returns how many.

    `layered._blunt_walkway_tips` gives such a corner to what lies beside it,
    and here nothing may: a needle along the deck's edge has only the canal,
    and a slit between a deck's walkway and the street's only air. Where the
    two ran 2 cm apart past the end of a bridge in the old town of Utrecht,
    the mitre of the kerb ran 58 m up the slit.
    """
    from .layered import HAIRPIN_DEG, ROAD, WALKWAY

    mesh, storey = layers.mesh, layers.storey
    xy = np.asarray(mesh.vertices, dtype=np.float64)[:, :2]
    own = np.asarray(storey.faces, dtype=np.int64)
    own = np.where(own >= 0, own, len(xy) - 1 - own)
    xy = np.vstack([xy, np.asarray(storey.vertices, dtype=np.float64)[:, :2]])
    sizes = np.asarray(mesh.face_sizes, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    loops = np.asarray(mesh.face_loops, dtype=np.int64)
    ahead = np.arange(len(loops)) + 1
    ahead[starts + sizes - 1] = starts
    street = np.repeat(np.asarray(mesh.face_kind) == WALKWAY, sizes)
    ground = np.column_stack([loops, loops[ahead]])[street]
    layer, count = np.asarray(storey.layer).copy(), len(xy)
    changed = 0
    for _ in range(rounds):
        faces = own[layer == WALKWAY]
        edges = np.concatenate([ground, *(np.roll(faces, k, axis=1)[:, :2] for k in range(3))])
        # The outline: the edges no face comes back along, walkway on the left.
        a, b = edges.T
        a, b = (side[~np.isin(a * count + b, b * count + a)] for side in (a, b))
        way = np.degrees(np.arctan2(*(xy[b] - xy[a]).T[::-1])) % 360.0
        leaves, comes = {}, {}
        for p, q, angle in zip(a.tolist(), b.tolist(), way.tolist()):
            leaves.setdefault(p, []).append(angle)
            comes.setdefault(q, []).append((angle + 180.0) % 360.0)
        # Round a corner, anticlockwise: walkway from an edge that leaves it to
        # the next that comes to it, and none from there to the next that leaves.
        sharp = np.zeros(count, dtype=bool)
        for p in np.unique(faces).tolist():
            off, on = np.array(leaves.get(p, ())), np.array(comes.get(p, ()))
            if len(off) and len(on):
                wedge = (on[None, :] - off[:, None]) % 360.0
                sharp[p] = min(wedge.min(axis=1).min(), (-wedge % 360.0).min(axis=0).min()) < HAIRPIN_DEG
        hit = (layer == WALKWAY) & sharp[own].any(axis=1)
        if not hit.any():
            break
        layer[hit] = ROAD
        changed += int(hit.sum())
    storey.layer = layer
    return changed


# ---------------------------------------------------------------------------
# All of it
# ---------------------------------------------------------------------------


def build_storeys(plan, areas, layers, beds=None, through=None) -> dict:
    """The streets on every deck built whole (`plan.profiles`) as faces of
    the ground's layers, on `layers.storey`; what they leave of each deck on
    `plan.bare`. The ground is changed to meet them: each end's vertices at
    the height the deck meets it at (`DeckEnd.z`), an edge split where a
    corner of the street on the deck lies on it, and what lies under a deck
    out of sight but the ways `through` under it (`_seat`).
    Returns the counts, which go on `plan.stats` too."""
    import shapely

    from .decks import Sheet, _largest, footprint
    from .layered import WALKWAY, _blunt_walkway_tips, _layer_outlines
    from .structures import STRIP_M, _rings_polygon, _span_axis

    wanted = _areas_on_decks(areas, beds)
    tree = shapely.STRtree(np.array([w[0] for w in wanted], dtype=object)) if wanted else None
    sheet = Sheet(layers)
    pieces, shapes, every_end, all_ends, tops, viaducts = [], [], [], [], [], []
    stats = {"storey_decks": 0, "storey_m2": 0.0, "storey_deck_m2": 0.0}
    for part in plan.parts:
        key = id(part)
        if key not in plan.profiles:
            continue
        deck = _largest(_rings_polygon(part.rings))
        if deck is None:
            continue
        ends = plan.ends.get(key, [])
        shape = footprint(deck, ends)
        stats["storey_deck_m2"] += float(shape.area)
        regions, bare = _regions(shape, wanted, tree) if tree is not None else ([], shape)
        plan.bare[key] = bare
        number = len(tops)
        tops.append(lambda x, y, top=plan.profiles[key]: top(x, y) + plan.lift)
        all_ends.extend((number, end) for end in ends)
        every_end.extend((number, end) for end in ends if end.welded)
        if not regions:
            continue
        stats["storey_decks"] += 1
        shapes.append(shape)
        dry = plan.wet is None or not plan.wet.intersects(deck)
        if dry and part.level >= 1 and all(layer != WALKWAY for layer, _, _ in regions):
            viaducts.append(shape)
        span, _ = _span_axis(deck, plan.wet)
        s = np.asarray(deck.exterior.coords)[:, :2] @ span
        cuts = np.arange(float(s.min()), float(s.max()), STRIP_M)
        for layer, material, region in regions:
            stats["storey_m2"] += float(region.area)
            tris = _triangles(region, span, cuts)
            if len(tris):
                pieces.append((tris, layer, material, number))

    # The street at each end at the height the deck meets it at.
    for _, end in every_end:
        sheet.mesh.vertices[end.vertices, 2] = end.z
    if not pieces:
        layers.storey = None
        plan.stats.update(stats)
        plan.stats.update(_end_counts(all_ends, tops, Sheet(layers)))
        return plan.stats

    tris = np.concatenate([p[0] for p in pieces])
    layer = np.concatenate([np.full(len(p[0]), p[1]) for p in pieces])
    material = np.concatenate([np.full(len(p[0]), p[2]) for p in pieces])
    owner = np.concatenate([np.full(len(p[0]), p[3]) for p in pieces])
    points = tris.reshape(-1, 2)
    index = _weld(points, WELD_M)
    own = np.zeros((int(index.max()) + 1, 2))
    own[index] = points

    # Which of the storey's vertices are the ground's: an end's vertex, or a
    # point on the edge between two of them, which splits that edge.
    sheet_id = np.full(len(own), -1, dtype=np.int64)
    cuts: dict = {}
    pending: dict = {}
    for _, end in every_end:
        exy = sheet.xy[end.vertices]
        x0, y0 = exy.min(axis=0) - 0.01
        x1, y1 = exy.max(axis=0) + 0.01
        near = np.flatnonzero((own[:, 0] > x0) & (own[:, 0] < x1) & (own[:, 1] > y0) & (own[:, 1] < y1)
                              & (sheet_id < 0))
        if not len(near):
            continue
        gap = np.hypot(*(own[near, None, :] - exy[None, :, :]).transpose(2, 0, 1))
        at = gap.argmin(axis=1)
        on = gap[np.arange(len(near)), at] <= WELD_M
        sheet_id[near[on]] = end.vertices[at[on]]
        a, b = exy[:-1], exy[1:]
        ab = b - a
        for v in near[~on].tolist():
            if v in pending:
                continue
            t = np.clip(((own[v] - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0, 1)
            dist = np.hypot(*(a + ab * t[:, None] - own[v]).T)
            k = int(dist.argmin())
            if dist[k] <= WELD_M:
                edge = (int(end.vertices[k]), int(end.vertices[k + 1]))
                cuts.setdefault(edge, []).append(own[v])
                pending[v] = (edge, len(cuts[edge]) - 1)
    if cuts:
        made = _split_edges(layers, {edge: np.asarray(p) for edge, p in cuts.items()})
        for v, ((a_id, b_id), k) in pending.items():
            sheet_id[v] = made[(a_id, b_id, k)]
        stats["ground_edges_split"] = len(cuts)
    sheet = Sheet(layers)

    # Heights: the ground's own where the storey is the ground's, the deck's
    # top elsewhere (the higher where two decks meet).
    z = np.full(len(own), -np.inf)
    for number in np.unique(owner).tolist():
        mine = np.unique(index.reshape(-1, 3)[owner == number])
        z[mine] = np.fmax(z[mine], tops[number](own[mine, 0], own[mine, 1]))
    shared = sheet_id >= 0
    z[shared] = sheet.z[sheet_id[shared]]
    ids = np.where(shared, sheet_id, -np.cumsum(~shared))
    vertices = np.column_stack([own[~shared], z[~shared]])
    faces = ids[index].reshape(-1, 3)
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    # A needle of pavement the deck's edge cut, blunted as the ground's are:
    # off one at the Catharijnesingel the kerb's mitre ran 21 m over the canal.
    corners = np.where(faces[good] >= 0, faces[good], len(sheet.xy) - 1 - faces[good])
    layer, material, stats["storey_needle_faces"] = _blunt_walkway_tips(
        np.vstack([sheet.xy, vertices[:, :2]]), corners.ravel(), np.full(len(corners), 3),
        layer[good], material[good],
    )
    layers.storey = Storey(vertices, faces[good], layer.astype(np.int64),
                           material.astype(np.int64), owner[good].astype(np.int64))

    # Out of sight under the decks, and the layers' outlines again.
    def roof(x, y):
        return plan.at(x, y, reach=2.0 * UNDER_EDGE_M)

    stats["ground_faces_under_decks"], stats["ground_vertices_lowered"] = _seat(
        layers, shapes, roof, through, _union(viaducts) if viaducts else None,
    )
    stats["storey_faces_without_kerb"] = _flat_at_sharp_corners(layers)
    mesh = layers.mesh
    mesh.edges, mesh.edge_on, mesh.vertex_on = _layer_outlines(
        np.asarray(mesh.face_loops, dtype=np.int64), np.asarray(mesh.face_sizes, dtype=np.int64),
        np.asarray(mesh.face_kind, dtype=np.int64), len(mesh.vertices),
    )
    mesh._locator = None
    stats["storey_faces"] = len(layers.storey)
    stats["storey_vertices_shared"] = int(shared.sum())

    plan.stats.update(stats)
    plan.stats.update(_end_counts(all_ends, tops, Sheet(layers)))
    LOG.info(
        "streets on the decks: %d decks, %.0f of %.0f m2 drawn as the ground's layers, "
        "%d faces, %d corners shared with the street; %d faces of the "
        "ground under the decks made terrain, %d vertices lowered under them",
        stats["storey_decks"], stats["storey_m2"], stats["storey_deck_m2"], stats["storey_faces"],
        stats["storey_vertices_shared"],
        stats["ground_faces_under_decks"], stats["ground_vertices_lowered"],
    )
    return plan.stats


def _end_counts(ends, tops, sheet) -> dict:
    """How the decks meet the streets at their ends, read off the ground as it
    now is (`decks.end_steps`)."""
    from .decks import end_steps

    steps, lengths = [], []
    for number, end in ends:
        step, length = end_steps([end], tops[number], sheet.z_at)
        steps.append(step)
        lengths.append(length)
    return end_counts(steps, lengths)


def end_counts(steps: list, lengths: list) -> dict:
    """The counts the checks read of how the decks meet the streets."""
    from .decks import END_MET_M

    step = np.concatenate(steps) if steps else np.zeros(0)
    length = np.concatenate(lengths) if lengths else np.zeros(0)
    ok = np.isfinite(step)
    step, length = step[ok], length[ok]
    return {
        "deck_end_m": round(float(length.sum()), 1),
        "deck_end_met_m": round(float(length[np.abs(step) <= END_MET_M].sum()), 1),
        "deck_end_step_max_m": round(float(np.abs(step).max()), 3) if len(step) else 0.0,
    }


__all__ = ["Storey", "build_storeys", "end_counts"]
