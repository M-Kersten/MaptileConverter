"""Café terraces, from OpenStreetMap.

A square in summer is its terraces: tables and chairs in rows along the
facades and parasols over them. No register has them; OpenStreetMap does, in
two ways:

* ``leisure=outdoor_seating`` areas, the terrace's own outline: six round the
  Ganzenmarkt, twenty-two on the Markt in Delft. Those are filled with table
  sets on a grid turned to the outline's long side, parasols over every
  other one.
* cafés, bars and restaurants tagged ``outdoor_seating=yes`` with no outline:
  twenty-nine round the Ganzenmarkt. Each gets a row of tables along its own
  facade, on the side where the BGT says there is paving, a public street or
  square, and not a yard, a carriageway or the water.

A café's row ends in a planter at either end, square to the facade, the
way a terrace is screened off from the next one. They are summer furniture,
and a model is for every season, so they are objects of their own a designer
can hide in one click.
"""

from __future__ import annotations

import logging

import numpy as np

from .furniture import KIND_TERRACE_PLANTER
from .street_objects import KIND_PARASOL, KIND_TABLE, SOURCE_OSM, Footprints, StreetObject

LOG = logging.getLogger(__name__)

TABLE_PITCH_M = 2.0  # one table and its chairs, centre to centre
EDGE_M = 0.6  # a table's centre this far inside the terrace's outline
PARASOL_MIN_M2 = 8.0
VENUE_REACH_M = 12.0  # a venue's node this far from its facade, at most
VENUE_ROW = (-2.0, 0.0, 2.0)  # tables along the facade, from the venue
VENUE_DEPTH_M = 1.3  # the row's distance out from the wall
OUTLINED_NEAR_M = 15.0  # a venue this close to a mapped terrace has it
CHAIR_ROOM_M = 0.9  # a table's chairs reach this far towards the street
# A planter at a row's end: this far past the last table, clear of its
# chairs, and as far out as the tables, so its metre runs from 0.8 to 1.8 m
# out from the wall.
PLANTER_PAST_M = 1.05
PLANTER_HALF_M = 0.5
PLANTER_GAP_M = 0.5  # two cafés' planters side by side, not in each other
TABLE_CLEAR_M = 1.6  # a table from the next café's

# Paving a terrace may stand on: walkways of any kind, and road in anything
# but asphalt (a pedestrian street paved in brick is a road in the BGT).
ROAD_OK = {"Bakstenen", "Sierbestrating", "Tegels", "Betonstenen", "Beton_Geel", "Verharding", "Grind"}


def paving_for_terraces(areas):
    """``f(x, y) -> bool``: is this public paving a terrace may stand on?"""
    import shapely

    from .layered import ROAD, WALKWAY
    from .terrain_mesh import _polygonal

    shapes = []
    for area in areas or ():
        if getattr(area, "level", 0) != 0:
            continue
        ok = area.layer == WALKWAY or (area.layer == ROAD and area.material in ROAD_OK)
        if not ok:
            continue
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in area.rings]
        rings = [r for r in rings if len(r) >= 4]
        if rings:
            shapes.append(_polygonal(shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))))
    if not shapes:
        return lambda x, y: np.zeros(len(np.atleast_1d(x)), dtype=bool)
    union = shapely.union_all(np.array(shapes, dtype=object))
    shapely.prepare(union)

    def ok(x, y):
        return shapely.contains_xy(
            union, np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(y, dtype=float))
        )

    return ok


def _fill(polygon) -> tuple[list[tuple[float, float]], float]:
    """Table centres on a grid turned to the outline's long side."""
    import shapely

    rect = polygon.minimum_rotated_rectangle
    corners = np.asarray(rect.exterior.coords)[:4]
    edges = np.diff(np.vstack([corners, corners[:1]]), axis=0)
    longest = edges[int(np.argmax(np.hypot(edges[:, 0], edges[:, 1])))]
    angle = float(np.arctan2(longest[1], longest[0]))
    along = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-along[1], along[0]])
    centre = np.asarray(polygon.centroid.coords[0])
    inner = polygon.buffer(-EDGE_M)
    if inner.is_empty:
        return ([tuple(centre)] if polygon.area >= 2.0 else []), angle
    rel = corners - centre
    span_a = np.abs(rel @ along).max()
    span_c = np.abs(rel @ across).max()
    out = []
    for i in np.arange(-span_a, span_a + 1e-6, TABLE_PITCH_M):
        for j in np.arange(-span_c, span_c + 1e-6, TABLE_PITCH_M):
            p = centre + along * i + across * j
            if shapely.contains_xy(inner, p[0], p[1]):
                out.append((float(p[0]), float(p[1])))
    if not out and polygon.area >= 2.0:
        out = [tuple(centre)]
    return out, angle


def build_terraces(
    osm,
    footprints: Footprints | None,
    *,
    paving_ok=None,
    water_at=None,
) -> tuple[list[StreetObject], dict]:
    """Tables and parasols for every terrace OpenStreetMap knows of."""
    import shapely

    out: list[StreetObject] = []
    stats = {"outlined": 0, "along_facades": 0, "venues_without_room": 0, "tables": 0, "parasols": 0,
             "planters": 0}
    outlines = [f for f in getattr(osm, "features", []) if f.kind == "terrace" and len(f.xy) >= 4]
    polygons = []
    for feature in outlines:
        polygon = shapely.make_valid(shapely.Polygon(feature.xy))
        if polygon.is_empty or polygon.area < 1.0:
            continue
        if footprints is not None and footprints.union is not None:
            polygon = polygon.difference(footprints.union)
        if polygon.is_empty:
            continue
        polygons.append(polygon)
        centres, angle = _fill(polygon)
        if not centres:
            continue
        stats["outlined"] += 1
        for index, (x, y) in enumerate(centres):
            out.append(StreetObject(KIND_TABLE, x, y, SOURCE_OSM, spin=angle, size=4.0))
        if polygon.area >= PARASOL_MIN_M2:
            for x, y in centres[::2]:
                out.append(StreetObject(KIND_PARASOL, x, y, SOURCE_OSM, spin=angle, size=2.6))

    covered = shapely.union_all(np.array(polygons, dtype=object)) if polygons else None
    taken = []  # table centres placed so far
    planted = []  # planter centres placed so far

    def room(points, reach):
        """Which `points` are clear for a terrace: out of the buildings and
        the water, on paving a terrace may stand on, and so is each point
        moved on by `reach` (a vector, towards the street)."""
        free = ~footprints.inside(points[:, 0], points[:, 1])
        if paving_ok is not None:
            free &= paving_ok(points[:, 0], points[:, 1])
            free &= paving_ok(points[:, 0] + reach[0], points[:, 1] + reach[1])
        if water_at is not None:
            free &= ~np.array([bool(water_at(px, py)) for px, py in points])
        return free

    def far_from(points, others, distance):
        free = np.ones(len(points), dtype=bool)
        for ox, oy in others:
            free &= np.hypot(points[:, 0] - ox, points[:, 1] - oy) > distance
        return free

    for feature in getattr(osm, "features", []):
        if feature.kind != "terrace_venue" or footprints is None:
            continue
        x, y = (float(v) for v in feature.centroid)
        if covered is not None and covered.distance(shapely.Point(x, y)) < OUTLINED_NEAR_M:
            continue
        wall = footprints.wall_at(x, y, VENUE_REACH_M)
        if wall is None:
            stats["venues_without_room"] += 1
            continue
        foot, normal, along = wall
        row = [foot + normal * VENUE_DEPTH_M + along * t for t in VENUE_ROW]
        row = np.asarray(row)
        # Room for the chairs on the street side, too; clear of the cafés
        # next door, their tables and their planters.
        free = room(row, normal * CHAIR_ROOM_M)
        free &= far_from(row, taken, TABLE_CLEAR_M)
        free &= far_from(row, planted, PLANTER_PAST_M)
        if not free.any():
            stats["venues_without_room"] += 1
            continue
        stats["along_facades"] += 1
        next_door = list(taken)
        spin = float(np.arctan2(along[1], along[0]))
        for (px, py), ok in zip(row, free):
            if ok:
                out.append(StreetObject(KIND_TABLE, float(px), float(py), SOURCE_OSM, spin=spin, size=2.0))
                taken.append((float(px), float(py)))
        middle = row[len(row) // 2]
        if free[len(row) // 2]:
            out.append(StreetObject(KIND_PARASOL, float(middle[0]), float(middle[1]), SOURCE_OSM,
                                    spin=spin, size=2.6))
        # A planter past either end of the row, its length out from the wall:
        # where there is paving all along it, and no table next door as close
        # as its own.
        used = np.flatnonzero(free)
        ends = np.array([row[used[0]] - along * PLANTER_PAST_M, row[used[-1]] + along * PLANTER_PAST_M])
        clear = room(ends - normal * PLANTER_HALF_M, normal * 2.0 * PLANTER_HALF_M)
        clear &= far_from(ends, next_door, PLANTER_PAST_M)
        clear &= far_from(ends, planted, PLANTER_GAP_M)
        for (px, py), ok in zip(ends, clear):
            if ok:
                out.append(StreetObject(KIND_TERRACE_PLANTER, float(px), float(py), SOURCE_OSM,
                                        spin=float(np.arctan2(normal[1], normal[0])), size=1.0))
                planted.append((float(px), float(py)))
    stats["tables"] = sum(1 for o in out if o.kind == KIND_TABLE)
    stats["parasols"] = sum(1 for o in out if o.kind == KIND_PARASOL)
    stats["planters"] = sum(1 for o in out if o.kind == KIND_TERRACE_PLANTER)
    if out:
        LOG.info(
            "terraces: %d outlined in OpenStreetMap, %d along a café's facade, %d tables, "
            "%d parasols, %d planters; %d cafés had no paving in front to put one on",
            stats["outlined"], stats["along_facades"], stats["tables"], stats["parasols"],
            stats["planters"], stats["venues_without_room"],
        )
    return out, stats


__all__ = ["build_terraces", "paving_for_terraces"]
