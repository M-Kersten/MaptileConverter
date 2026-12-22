"""Which door a building has: one way of making a door.

Every door is an opening in a wall (`facades.walls`), set back by its
reveal, with a frame and a leaf in front of the panel at its back
(`facades.parts`). This module decides what that door is, by its
building's kind:

* `DOORS`: the size of the one door of a building with no windows, a barn,
  a garden shed, a transformer house or a closed building
  (`facades.layouts.kind_layout` puts it in the middle of its entrance
  wall, which `facades.walls.entrance_rank` picks: the wall facing the
  street, a barn's gable end); a tank or a canopy has none;
* `door_style`: what its leaf is: panelled and painted on a house, a
  church or a monument, glazed on a shop, an office or a school, steel on a
  shed, a hall or a transformer house, boarded in its own cladding on a
  garden shed or a barn;
* `road_index`: OpenStreetMap's roads, which say which walls face a street.
"""

from __future__ import annotations

import numpy as np

from .buildings import (
    ARCH_BARN, ARCH_CLOSED, ARCH_GARAGES, ARCH_GLASSHOUSE, ARCH_HALL, ARCH_INDUSTRIAL,
    ARCH_OFFICE, ARCH_OUTBUILDING, ARCH_PARKING, ARCH_SCHOOL, ARCH_TECHNICAL,
)

# The door of a building with no windows, by its kind: (width, height,
# leaves) in metres.
DOORS = {
    ARCH_OUTBUILDING: (0.9, 2.0, 1),
    ARCH_BARN: (3.2, 3.6, 2),
    ARCH_TECHNICAL: (1.0, 2.1, 1),
    ARCH_CLOSED: (1.0, 2.2, 1),
}
# Kinds that are closed but have no door to speak of, or no walls at all.
NO_DOOR_KINDS = frozenset({"tank", "canopy", "fuel_canopy", "parking"})
# Space over a door before the eaves, and the least a door can be.
HEAD_ROOM_M = 0.2
MIN_DOOR_M = 1.6
MIN_DOOR_W_M = 0.75

# What a door's leaf is, by its building's kind; any other is panelled, but
# a shop front's, which is glazed.
DOOR_STYLES = {
    ARCH_OUTBUILDING: "boarded", ARCH_BARN: "boarded",
    ARCH_TECHNICAL: "steel", ARCH_CLOSED: "steel", ARCH_HALL: "steel", ARCH_INDUSTRIAL: "steel",
    ARCH_GARAGES: "steel", ARCH_PARKING: "steel",
    ARCH_OFFICE: "glazed", ARCH_SCHOOL: "glazed", ARCH_GLASSHOUSE: "glazed",
}
# A door wider than this has two leaves.
DOUBLE_LEAF_M = 1.5


def door_style(archetype: int, ground: str) -> str:
    """What the leaf of a door of a building of this kind is: "panelled",
    "glazed", "steel" or "boarded"; `ground` is its wall's ground storey
    (`FacadeLayout.ground`), a shop's door glazed."""
    if archetype in DOOR_STYLES:
        return DOOR_STYLES[archetype]
    return "glazed" if ground == "shop" else "panelled"


def leaves(archetype: int, width_m: float) -> int:
    """How many leaves a door of this kind and width has."""
    if archetype in DOORS:
        return DOORS[archetype][2]
    return 2 if width_m > DOUBLE_LEAF_M else 1


def closed_door(archetype: int, width_m: float, height_m: float) -> tuple[float, float] | None:
    """The width and height of the door of a building with no windows in a
    wall this wide and this high to its eaves, or None: a kind with no door,
    or a wall too small for it."""
    if archetype not in DOORS:
        return None
    w, h, _leaves = DOORS[archetype]
    w, h = min(w, width_m - 0.6), min(h, height_m - HEAD_ROOM_M)
    return (w, h) if w >= MIN_DOOR_W_M and h >= MIN_DOOR_M else None


def road_index(osm) -> dict | None:
    """OpenStreetMap's roads as a tree of lines, for "which way is the street"."""
    import shapely

    lines = [
        shapely.LineString(way.points)
        for way in (getattr(osm, "ways", None) or [])
        if len(way.points) >= 2 and way.tags.get("highway")
    ]
    if not lines:
        return None
    lines = np.array(lines, dtype=object)
    return {"lines": lines, "tree": shapely.STRtree(lines)}


__all__ = ["DOORS", "DOOR_STYLES", "NO_DOOR_KINDS", "closed_door", "door_style", "leaves",
           "road_index"]
