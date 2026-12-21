"""Where two layers meet: checks over the whole area, on what was built.

Each layer is checked on its own elsewhere, and each passed while the model
showed the ground over the track's ballast, a station's walls standing on
the tracks, lampposts in the cycle path and a deck sloping into the canal.
Those are two layers in one place, so these checks read what both built
(the npz files the scene is made of) and measure, over the whole area, how
much of one stands where the other is.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .report import CheckReport

# The ground may come this close to the top of the ballast, and over this
# share of it no closer: at 15% of Utrecht Centraal's track it stood up to a
# metre over it, the olive patches in the yard and the street over the tram.
COVER_SLACK_M = 0.02
COVER_SHARE = 0.01
# A street on a deck this far over the ballast is a bridge the train passes
# under, not ground on the track: the street of the viaduct at Hazeldonk
# (RD 109840, 389430), 8.2 m over the track, read as 140 m2 of asphalt on it.
TRACK_HEADROOM_M = 4.0
# What stands where nothing may (`sign_poles.KEEP_OFF`): this far inside a
# lane, a cycle path, a parking bay or track; not what lies flat
# (`sign_poles.LIES_FLAT`).
LANE_INSIDE_M = 0.3
# A wall the BGT has over the ground (level 1 and up) is drawn on what
# carries it, so its foot is this far over the ground, or it is not drawn.
RAISED_FOOT_M = 1.0
RAISED_NEAR_M = 0.3
# A wall's foot is on the deck beside it when it is no further than this under it.
RAISED_ON_DECK_M = 0.5
# A deck over the water stands this far over it at least.
DECK_OVER_WATER_M = 0.5
# Nearer the waterline than this is the bridge's foot on the bank, not over it.
WATERLINE_M = 0.05
# Two surfaces closer than this flicker, the renderer picking one per pixel:
# the ballast in the gravel of the yard. Over this much area all told fails.
FLUSH_M = 0.03
FLUSH_LIMIT_M2 = 10.0
# A deck over a road or path (the plan's ``underpass``) clears it by this
# much: the Jaarbeursplein came down to 2.7 m over the bus lane. Lower than
# `WAY_FOOT_M` it is not in the way's headroom but at its foot: a flight of
# steps or a ramp come down to the street, the survey seeing the street.
WAY_CLEARANCE_M = 2.3
WAY_FOOT_M = 0.5


def ground_triangles(ground) -> tuple[np.ndarray, np.ndarray]:
    """The ground's faces (`layered_ground.npz`) as triangles, ``(n, 3, 3)``,
    and the face each came from."""
    sizes = np.asarray(ground["face_sizes"])
    loops = np.asarray(ground["face_loops"])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    face = np.repeat(np.arange(len(sizes)), np.maximum(sizes - 2, 0))
    k = np.arange(len(face)) - np.repeat(np.cumsum(np.maximum(sizes - 2, 0)) - np.maximum(sizes - 2, 0), np.maximum(sizes - 2, 0))
    first = starts[face]
    corners = np.stack([loops[first], loops[first + k + 1], loops[first + k + 2]], axis=1)
    return np.asarray(ground["vertices"])[corners], face


def top_at(tris: np.ndarray, xy: np.ndarray, under=None) -> tuple[np.ndarray, np.ndarray]:
    """The highest of `tris` at each point of `xy`, and which triangle that is
    (-inf and -1 where none is); with `under`, a height per point, the
    highest that is no higher than that."""
    import shapely

    top, which = np.full(len(xy), -np.inf), np.full(len(xy), -1)
    if not len(tris) or not len(xy):
        return top, which
    tree = shapely.STRtree(shapely.polygons(tris[:, :, :2]))
    point, tri = tree.query(shapely.points(xy), predicate="intersects")
    if not len(point):
        return top, which
    a, b, c, p = tris[tri, 0], tris[tri, 1], tris[tri, 2], xy[point]
    e0, e1, e2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], p - a[:, :2]
    det = e0[:, 0] * e1[:, 1] - e1[:, 0] * e0[:, 1]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    u = (e2[:, 0] * e1[:, 1] - e1[:, 0] * e2[:, 1]) / det
    v = (e0[:, 0] * e2[:, 1] - e2[:, 0] * e0[:, 1]) / det
    z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
    if under is not None:
        low = z <= np.asarray(under, dtype=float)[point]
        point, tri, z = point[low], tri[low], z[low]
        if not len(point):
            return top, which
    order = np.lexsort((z, point))
    point, tri, z = point[order], tri[order], z[order]
    last = np.r_[point[1:] != point[:-1], True]
    top[point[last]], which[point[last]] = z[last], tri[last]
    return top, which


def ground_over_track(ground, rails) -> dict:
    """How much of the ballast the ground lies over (`COVER_SLACK_M`), in
    m2, of how much, and by the ground's material.

    The streets on the bridge decks are ground too: one laid on the track it
    shares a deck with counts, one `TRACK_HEADROOM_M` over the track is the
    bridge the train passes under."""
    import shapely

    bed = np.asarray(rails["ballast_tris"])
    if not len(bed):
        return {"covered_m2": 0.0, "ballast_m2": 0.0, "by_material": {}}
    tris, face = ground_triangles(ground)
    on_deck = np.asarray(ground["face_deck"])[face] >= 0
    middle = bed.mean(axis=1)
    top, which = np.full(len(middle), -np.inf), np.full(len(middle), -1)
    for part, under in ((~on_deck, None), (on_deck, middle[:, 2] + TRACK_HEADROOM_M)):
        z, tri = top_at(tris[part], middle[:, :2], under)
        higher = z > top
        top[higher], which[higher] = z[higher], np.flatnonzero(part)[tri[higher]]
    covered = top > middle[:, 2] + COVER_SLACK_M
    area = shapely.area(shapely.polygons(bed[:, :, :2]))
    names = np.asarray(ground["material_names"])[np.asarray(ground["face_material"])]
    by = Counter()
    for i in np.flatnonzero(covered):
        by[str(names[face[which[i]]])] += float(area[i])
    return {"covered_m2": float(area[covered].sum()), "ballast_m2": float(area.sum()),
            "by_material": dict(by.most_common())}


def standing_in_lanes(furniture, kind_names: dict, lanes) -> Counter:
    """What stands in a lane (`LANE_INSIDE_M` inside it), by kind and source:
    ``{(kind name, source): count}``. `lanes` is one shapely geometry."""
    import shapely

    from ..sign_poles import LIES_FLAT

    if lanes is None or lanes.is_empty or not len(furniture["xy"]):
        return Counter()
    inside = lanes.buffer(-LANE_INSIDE_M)
    xy = np.asarray(furniture["xy"])
    hit = shapely.contains_xy(inside, xy[:, 0], xy[:, 1])
    out = Counter()
    for kind, source in zip(np.asarray(furniture["kind"])[hit], np.asarray(furniture["source"])[hit]):
        name = kind_names.get(int(kind), str(int(kind)))
        if name not in LIES_FLAT:
            out[(name, int(source))] += 1
    return out


def raised_walls_on_the_ground(barriers, raised_lines, decks, ground_at, ground_lines=()) -> float:
    """Metres of the walls the BGT has over the ground (`raised_lines`,
    shapely lines) drawn where no deck was built under them (`decks`,
    triangles) with their foot within `RAISED_FOOT_M` of the ground: walls on
    the tracks under the station. What stands along a wall the BGT has on the
    ground (`ground_lines`) is that wall: many a retaining wall is drawn at
    both levels, one line over the other. Steps are no wall, and one that
    runs on a step past its deck at the deck's height stands on the deck
    (`barriers.deck_beside`)."""
    import shapely

    from ..barriers import deck_beside

    if not raised_lines or not len(barriers["triangles"]):
        return 0.0
    tris = np.asarray(barriers["vertices"])[np.asarray(barriers["triangles"])]
    foot = tris[..., 2].min(axis=1)
    middle = tris.mean(axis=1)
    near = shapely.contains_xy(
        shapely.union_all([line.buffer(RAISED_NEAR_M) for line in raised_lines]), middle[:, 0], middle[:, 1],
    )
    if len(ground_lines) and near.any():
        near &= ~shapely.contains_xy(
            shapely.union_all([line.buffer(RAISED_NEAR_M) for line in ground_lines]), middle[:, 0], middle[:, 1],
        )
    if "kind_names" in barriers:
        steps = [i for i, name in enumerate(barriers["kind_names"]) if str(name) == "steps"]
        near &= ~np.isin(np.asarray(barriers["kind"]), steps)
    if not near.any():
        return 0.0
    low = near.copy()
    low[near] = (foot[near] < np.asarray(ground_at(middle[near, 0], middle[near, 1])) + RAISED_FOOT_M) \
        & ~np.isfinite(top_at(decks, middle[near, :2])[0])
    if low.any() and len(decks):
        def deck_at(x, y):
            z = top_at(decks, np.column_stack([x, y]))[0]
            return np.where(np.isfinite(z), z, np.nan)

        beside = deck_beside(deck_at)(middle[low, 0], middle[low, 1])
        low[low] = ~(foot[low] > beside - RAISED_ON_DECK_M)
    if not low.any():
        return 0.0
    drawn = shapely.union_all(shapely.points(middle[low, :2])).buffer(0.5)
    return float(sum(line.intersection(drawn).length for line in raised_lines))


def decks_into_water(structures, water) -> tuple[float, float]:
    """Square metres of deck over the water lower than `DECK_OVER_WATER_M`
    over it, and the lowest such deck under the water's level (m). Not the
    wall of its foot on the bank, which comes down along the waterline."""
    import shapely

    from ..structures import KIND_DECK

    tris = np.asarray(structures["tris"])[np.asarray(structures["tri_kind"]) == KIND_DECK]
    sheet = np.asarray(water["water_tris"])
    if not len(tris) or not len(sheet):
        return 0.0, 0.0
    level = np.asarray(water["water_levels"])[np.asarray(water["water_tri_body"])]
    middle = tris.mean(axis=1)
    _, which = top_at(sheet, middle[:, :2])
    over = which >= 0
    low_by = np.where(over, level[np.maximum(which, 0)] + DECK_OVER_WATER_M - tris[..., 2].min(axis=1), -np.inf)
    low = low_by > 0
    if low.any():
        shore = shapely.union_all(shapely.polygons(sheet[:, :, :2])).boundary
        low[low] = shapely.distance(shore, shapely.points(middle[low, :2])) > WATERLINE_M
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    return float(area[low].sum()), float(low_by[low].max() - DECK_OVER_WATER_M) if low.any() else 0.0


def built_decks(structures, ground) -> np.ndarray:
    """Every deck as built: the structures' deck and the streets drawn on it
    as ground (`deck_storey`), as triangles."""
    from ..structures import KIND_DECK

    parts = [np.zeros((0, 3, 3))]
    if structures is not None:
        parts.append(np.asarray(structures["tris"])[np.asarray(structures["tri_kind"]) == KIND_DECK])
    if ground is not None:
        tris, face = ground_triangles(ground)
        parts.append(tris[np.asarray(ground["face_deck"])[face] >= 0])
    return np.concatenate(parts)


def walkway_needles(ground) -> int:
    """Corners where the walkway's faces meet in less than the hairpin limit:
    the curb generator's mitre runs off each, metres out (`layered.HAIRPIN_DEG`)."""
    from ..layered import HAIRPIN_DEG, WALKWAY

    sizes = np.asarray(ground["face_sizes"], dtype=np.int64)
    loops = np.asarray(ground["face_loops"], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    after = np.arange(len(loops)) + 1
    after[starts + sizes - 1] = starts
    before = np.arange(len(loops)) - 1
    before[starts] = starts + sizes - 1
    walk = np.repeat(np.asarray(ground["face_layer"]) == WALKWAY, sizes)
    xy = np.asarray(ground["vertices"], dtype=np.float64)[:, :2]
    a, b = xy[loops[before]] - xy[loops], xy[loops[after]] - xy[loops]
    angle = np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))))
    total = np.bincount(loops[walk], weights=angle[walk], minlength=len(xy))
    return int(((total > 0) & (total < HAIRPIN_DEG)).sum())


def _upward(tris) -> tuple[np.ndarray, np.ndarray]:
    """The faces of `tris` that look up, and their areas."""
    tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = 0.5 * np.linalg.norm(normal, axis=1)
    up = (normal[:, 2] > 0.9 * 2.0 * area) & (area > 0.01)
    return tris[up], area[up]


def flush_with_the_ground(ground, surfaces: dict) -> dict:
    """m2 of each of `surfaces` (``{name: triangles}``) looking up within
    `FLUSH_M` of the ground's own sheet, over it or under it."""
    tris = _sheet(ground)
    out = {}
    for name, faces in surfaces.items():
        faces, area = _upward(faces)
        if not len(faces):
            out[name] = 0.0
            continue
        middle = faces.mean(axis=1)
        z, which = top_at(tris, middle[:, :2])
        flush = (which >= 0) & (np.abs(middle[:, 2] - z) < FLUSH_M)
        out[name] = float(area[flush].sum())
    return out


def decks_too_low(decks, ground, ways) -> float:
    """m2 of deck over `ways` (shapely) in their headroom: over the ground
    under it by more than `WAY_FOOT_M` and less than `WAY_CLEARANCE_M`."""
    import shapely

    faces, area = _upward(decks)
    if not len(faces) or ways is None or ways.is_empty:
        return 0.0
    middle = faces.mean(axis=1)
    over = shapely.contains_xy(ways, middle[:, 0], middle[:, 1])
    if not over.any():
        return 0.0
    z, which = top_at(_sheet(ground), middle[over, :2])
    clear = middle[over, 2] - z
    low = (which >= 0) & (clear >= WAY_FOOT_M) & (clear < WAY_CLEARANCE_M)
    return float(area[over][low].sum())


def _sheet(ground) -> np.ndarray:
    """The ground's own triangles, not the streets drawn on a deck."""
    tris, face = ground_triangles(ground)
    return tris[np.asarray(ground["face_deck"])[face] < 0]


def _load(work_dir: Path, name: str):
    path = Path(work_dir) / f"{name}.npz"
    return np.load(path, allow_pickle=True) if path.is_file() else None


def check_conflicts(report: CheckReport, run) -> None:
    """The meetings that went wrong, over the whole area."""
    import shapely

    from ..street_objects import ALL_KIND_NAMES as KIND_NAMES
    from ..sign_poles import KEEP_OFF
    from ..structures import KIND_STAIRS

    work, plan = run.work_dir, run.layout.bgt
    ground, rails = _load(work, "layered_ground"), _load(work, "rails")
    if ground is not None and rails is not None:
        cover = ground_over_track(ground, rails)
        share = cover["covered_m2"] / max(cover["ballast_m2"], 1e-9)
        report.add(
            "ground_stays_under_the_ballast", share <= COVER_SHARE,
            f"the ground lies over {cover['covered_m2']:.0f} of {cover['ballast_m2']:.0f} m2 "
            f"of ballast ({100 * share:.1f}%)"
            + "".join(f"; {name} {m2:.0f} m2" for name, m2 in list(cover["by_material"].items())[:3]),
        )
    if ground is not None:
        needles = walkway_needles(ground)
        report.add("walkways_end_in_no_needles", needles == 0,
                   f"{needles} corners of walkway sharper than the kerb can follow")
    if ground is not None:
        surfaces = {"ballast": rails["ballast_tris"] if rails is not None else ()}
        for name in ("platforms", "structures", "werf", "harbour"):
            loaded = _load(work, name)
            if loaded is not None:
                surfaces[name] = loaded["tris"]
        flush = flush_with_the_ground(ground, surfaces)
        total = sum(flush.values())
        report.add(
            "nothing_lies_flush_with_the_ground", total < FLUSH_LIMIT_M2,
            f"{total:.0f} m2 lies within {100 * FLUSH_M:.0f} cm of the ground and flickers"
            + "".join(f"; {name} {m2:.0f} m2" for name, m2 in sorted(flush.items(), key=lambda kv: -kv[1])[:3] if m2 >= 1),
        )
    furniture = _load(work, "furniture")
    if furniture is not None and plan is not None:
        lanes = [p.shape for p in plan.parts if p.collection == "wegdeel" and p.level == 0
                 and p.kind.startswith(KEEP_OFF)]
        standing = standing_in_lanes(furniture, KIND_NAMES, shapely.union_all(lanes) if lanes else None)
        report.add(
            "nothing_stands_in_a_lane", not standing,
            f"{sum(standing.values())} posts and objects stand in a lane, cycle path or track"
            + "".join(f"; {name} ({'BGT OSM Mapillary derived'.split()[src]}) {n}"
                      for (name, src), n in standing.most_common(4)),
        )
    barriers, structures = _load(work, "barriers"), _load(work, "structures")
    if barriers is not None and plan is not None and run.survey.terrain is not None:
        walls = [p for p in plan.parts if p.collection in ("scheiding_vlak", "scheiding_lijn")]
        raised = [p.shape.boundary if p.shape.geom_type.endswith("Polygon") else p.shape
                  for p in walls if p.level > 0]
        # A flight of steps carries the wall along it as a deck does.
        carriers = [built_decks(structures, ground)]
        if structures is not None:
            carriers.append(np.asarray(structures["tris"])[np.asarray(structures["tri_kind"]) == KIND_STAIRS])
        metres = raised_walls_on_the_ground(
            barriers, raised, np.concatenate(carriers), run.survey.terrain.surface,
            ground_lines=[p.shape for p in walls if p.level == 0],
        )
        report.add(
            "raised_walls_stand_on_what_carries_them", metres < 1.0,
            f"{metres:.0f} m of walls the BGT has over the ground stand on the ground, "
            "with nothing under them to carry them",
        )
    if structures is not None and ground is not None and plan is not None:
        low = decks_too_low(built_decks(structures, ground), ground, plan.union("underpass"))
        report.add(
            "decks_clear_the_ways_under_them", low < 1.0,
            f"{low:.0f} m2 of deck over a road or path hangs in its headroom, "
            f"{WAY_FOOT_M} to {WAY_CLEARANCE_M} m over it",
        )
    surfaces = _load(work, "surfaces")
    if structures is not None and surfaces is not None:
        area, deepest = decks_into_water(structures, surfaces)
        report.add(
            "decks_stand_clear_of_the_water", area < 1.0,
            f"{area:.0f} m2 of deck over the water is less than {DECK_OVER_WATER_M} m over it"
            + (f", down to {deepest:.2f} m under its level" if deepest > 0 else ""),
        )


# After the layers' own checks, before the export's.
CHECKS = ((195, check_conflicts),)
