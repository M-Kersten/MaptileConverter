"""A building seen from above: the ground it covers, how long and wide it
is, and whether it is a mast rather than a building.

`footprint_area` is the one figure for the ground a building covers. It is
set on `Building.footprint_m2` as the building is read
(`buildings._extract_feature`), and everything that weighs a building by
its footprint -- its archetype, `is_slender`, a tower's openings, a shop's
windows -- reads it there.
"""

from __future__ import annotations

import numpy as np

# A mast, a chimney, a turbine: no more than this footprint, and tall for it.
SLENDER_MAX_M2 = 100.0
SLENDER_MIN_HEIGHT_M = 15.0
SLENDER_RATIO = 8.0


def footprint_area(registered: float, roof_tris) -> float:
    """The ground a building covers: the larger of what 3DBAG registers
    (``b3_opp_grond``) and what its roofs cover seen from above.

    The register's figure can be a sliver of the building. Rabobank's
    106 m office in Utrecht (pand 18495) is registered on 88 m2 under roofs
    that cover 16,989 m2, a shop on the Oudegracht (25013) on 0.01 m2
    under 612 m2: both came out masts (`is_slender`), without a window.
    """
    from .passages import footprint

    roof = np.asarray(roof_tris, dtype=np.float64)
    covered = float(footprint(roof).area) if roof.ndim == 3 and len(roof) else 0.0
    return max(float(registered or 0.0), covered)


def footprint_shape(building):
    """Length and width of a building's footprint, from its roof triangles."""
    import shapely

    from .passages import footprint

    roof = np.asarray(building.roof_tris, dtype=np.float64)
    if roof.ndim != 3 or not len(roof):
        return None
    shape = footprint(roof)
    if shape.is_empty:
        return None
    box = np.asarray(shapely.minimum_rotated_rectangle(shape).exterior.coords)[:4]
    sides = np.linalg.norm(np.diff(np.vstack([box, box[:1]]), axis=0), axis=1)[:2]
    return float(max(sides)), float(min(sides))


def is_slender(building) -> bool:
    """A mast, a chimney or a wind turbine: a footprint of a few square metres
    standing far taller than it is wide. The BAG registers a wind turbine as
    a building, and with no storey count a 136 m one came out a 45-storey
    block of flats."""
    footprint = float(getattr(building, "footprint_m2", 0.0) or 0.0)
    height = float(building.height_m)
    return (
        0.0 < footprint <= SLENDER_MAX_M2
        and height >= SLENDER_MIN_HEIGHT_M
        and height >= SLENDER_RATIO * footprint ** 0.5
    )


__all__ = [
    "SLENDER_MAX_M2",
    "SLENDER_MIN_HEIGHT_M",
    "SLENDER_RATIO",
    "footprint_area",
    "footprint_shape",
    "is_slender",
]
