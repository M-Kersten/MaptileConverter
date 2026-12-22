"""The streets' heights, settled before the ground is built: what the sheet
(`street_sheet`) is laid on, what it reads and what it is held to."""

from __future__ import annotations

import numpy as np

from ..elevation import raster_sampler
from ..layered import MOTORWAY, ROAD, WALKWAY, area_shape, is_stair, stairs_of
from ..street_sheet import Fixed, Surface, lay_streets
from ..tunnels import SEAT_WITHIN_M, mouth_floors

# Under a deck or a raised square a reading of the bare-earth model counts
# only within this of the grid, which was laid under it (`fill_under_decks`).
AGREE_M = 0.35
# The BGT's functions of a road part that is driven or cycled along.
DRIVEN = ("rijbaan", "fietspad", "ov-baan", "inrit")
# In front of a tunnel's mouth the street is in the cutting, not on the roof.
MOUTH_CLEAR_M = 3.0
# A tunnel's floor holds the sheet on a part the survey reads down in its
# cutting this near the floor's point (`in_the_cutting`).
CUTTING_REACH_M = 3.0
# A flight this near a way under the ground goes down to it.
FOOT_REACH_M = 2.5
# A street runs over a deck over land, a viaduct, where the survey has deck and
# street this near each other over this share of the deck's ends, both of them.
VIADUCT_MEETS_M = 0.5
VIADUCT_ENDS_SHARE = 0.6
# ... and most of the deck within this of one height: a hall over a square is
# not driven over, whatever is at its ends.
VIADUCT_OFF_M = 1.5
VIADUCT_CLEAR_SHARE = 0.85


def _carries_a_street(outline, ends, *, streets, stairs, survey_at, deck_at) -> bool:
    """Whether a street on the ground runs onto the deck `outline`, over it and
    off at its other end: at `ends` (`decks.end_joins`) the bare-earth model has
    the street about where the surface model has the deck. With steps on it, or
    roofs over it, it is a square."""
    import shapely

    inside, outside, metres = ends
    if not len(metres) or deck_at is None or any(g.intersection(outline).area > 1.0 for g in stairs):
        return False
    x, y = outline.bounds[0::2], outline.bounds[1::2]
    gx, gy = np.meshgrid(np.arange(x[0], x[1], 1.0) + 0.5, np.arange(y[0], y[1], 1.0) + 0.5)
    on = shapely.contains_xy(outline, gx.ravel(), gy.ravel())
    top = np.asarray(deck_at(gx.ravel()[on], gy.ravel()[on]), dtype=np.float64)
    top = top[np.isfinite(top)]
    if not len(top) or (np.abs(top - np.percentile(top, 25)) <= VIADUCT_OFF_M).mean() < VIADUCT_CLEAR_SHARE:
        return False
    with np.errstate(invalid="ignore"):
        meets = np.abs(np.asarray(deck_at(*inside.T), dtype=np.float64)
                       - np.asarray(survey_at(*outside.T), dtype=np.float64)) <= VIADUCT_MEETS_M
    meets &= shapely.contains_xy(streets, outside[:, 0], outside[:, 1])
    # One end and the other: which way off the deck each point looks.
    way = outside - inside
    ahead = way @ way[int(np.argmax(metres))] > 0
    return all(metres[meets & side].sum() >= VIADUCT_ENDS_SHARE * max(metres[side].sum(), 1e-9)
               for side in (ahead, ~ahead)) and bool(ahead.any() and (~ahead).any())


def in_the_cutting(floors, surfaces, ground_at, *, within_m: float = SEAT_WITHIN_M,
                   reach_m: float = CUTTING_REACH_M) -> np.ndarray:
    """Which of the tunnels' floors in front of their mouths (`mouth_floors`,
    ``(n, 3)``) are on a part of the street that goes down into the cutting:
    the survey (`ground_at`) over the part each is on, within `reach_m` of it,
    has its middle within `within_m` of the floor. Where it reads nothing
    there, as before: held.

    A mouth's line runs on past its cutting to the BGT's outline of the
    tunnel, and its ends lie on the street or the verge beside. Held at the
    ramp's floor there, the street and the paving beside the way into a car
    park in the Catharijnebaan came down 3 m into the cutting in 5 m.
    """
    import shapely

    keep = np.zeros(len(floors), dtype=bool)
    ground = [s.shape for s in surfaces if s.level == 0]
    if not len(floors) or not ground:
        return keep
    tree = shapely.STRtree(ground)
    pins, parts = tree.query(shapely.points(floors[:, 0], floors[:, 1]), predicate="intersects")
    step = 0.5
    offsets = np.arange(-reach_m, reach_m + step / 2.0, step)
    dx, dy = (v.ravel() for v in np.meshgrid(offsets, offsets))
    dx, dy = dx[np.hypot(dx, dy) <= reach_m], dy[np.hypot(dx, dy) <= reach_m]
    for pin, part in zip(pins, parts):
        if keep[pin]:
            continue
        x, y = floors[pin, 0] + dx, floors[pin, 1] + dy
        on = shapely.contains_xy(ground[part], x, y)
        z = np.asarray(ground_at(x[on], y[on]), dtype=np.float64)
        z = z[np.isfinite(z)]
        keep[pin] = not len(z) or abs(float(np.median(z)) - floors[pin, 2]) <= within_m
    return keep


def under_buildings(plan):
    """The ground no one sees or walks on: under the buildings, less every
    road and path the BGT draws at ground level through one. Not less the bare
    ground or the planting it draws there: under a building put up since, that
    is the plot as it was (2,900 m2 under one beside Utrecht Centraal)."""
    import shapely

    frames = plan.bag_ids("stairs")
    houses = [p.shape for p in plan.parts if p.collection == "pand" and p.level == 0 and p.bag not in frames]
    if not houses:
        return shapely.Polygon()
    open_ground = [p.shape for p in plan.parts if p.collection == "wegdeel" and p.level == 0]
    houses = shapely.union_all(np.array(houses, dtype=object))
    return houses.difference(shapely.union_all(np.array(open_ground, dtype=object))) if open_ground else houses


def street_heights(run, areas, *, survey_at, mouth_list=(), tunnels=None, laid=None):
    """The sheet over the streets and paths in `areas` (`layered.GroundArea`)
    and the decks they run over, or None for none of them; with it what lies
    under the decks, over the tunnels and on the steps, set already, and the
    water.

    Not the track beds (`laid` marks the grid's nodes on them), which the
    sheet is held to where a street crosses; nor a flight of steps.
    """
    import shapely

    from ..decks import end_joins
    from ..structures import UNDER_SEEN_M, _rings_polygon, _wet, street_decks

    terrain, plan = run.survey.terrain, run.layout.bgt
    wet, _ = _wet(run.ground.surfaces.water)
    surfaces = [
        Surface(area_shape(a), 0, kerb_m=a.kerb_m, road=str(a.functie).lower().startswith(DRIVEN))
        for a in areas
        if a.level == 0 and a.layer in (ROAD, MOTORWAY, WALKWAY) and not is_stair(a.functie)
        and "spoorbaan" not in str(a.functie).lower()
    ]
    every = [_rings_polygon(p.rings) for p in run.works.bridge_parts]
    every = shapely.union_all(np.array(every, dtype=object)) if every else None
    deck_at = raster_sampler(run.survey.level_dsm) if run.survey.level_dsm else None
    driven = shapely.union_all(np.array([s.shape for s in surfaces], dtype=object)) if surfaces else shapely.Polygon()
    shapely.prepare(driven)
    steps_up = [area_shape(a) for a in areas if a.level >= 1 and is_stair(a.functie)]

    def viaduct(outline):
        return _carries_a_street(outline, end_joins(outline, wet=wet, others=every), streets=driven,
                                 stairs=steps_up, survey_at=survey_at, deck_at=deck_at)

    ends, over_water = [], []
    for part, outline in street_decks(run.works.bridge_parts, water=run.ground.surfaces.water,
                                      tracks=run.layout.track_profiles, viaduct=viaduct):
        level = part.level + 1  # a level of its own, over the streets'
        surfaces.append(Surface(outline, level, key=id(part)))
        over_water.append(outline)
        inside, outside, metres = end_joins(outline, wet=wet, others=every)
        ends.append((inside, outside, level, metres))

    # The bare-earth model, less what it read of the decks and squares above
    # the ground as ground.
    raised = [p.shape for p in plan.parts if p.level >= 1 and p.shape.geom_type in ("Polygon", "MultiPolygon")]
    raised = shapely.union_all(np.array(raised, dtype=object)) if raised else shapely.Polygon()
    bridged = shapely.union_all(np.array(over_water, dtype=object)) if over_water else shapely.Polygon()
    shapely.prepare(raised)
    shapely.prepare(bridged)

    def ground_at(x, y):
        z = np.asarray(survey_at(x, y), dtype=np.float64).copy()
        with np.errstate(invalid="ignore"):
            under = shapely.contains_xy(raised, x, y)
            z[under & ~(np.abs(z - terrain.sample(x, y)) <= AGREE_M)] = np.nan
            under = shapely.contains_xy(bridged, x, y)
            if deck_at is not None and under.any():
                z[under & ~(np.asarray(deck_at(x, y), dtype=np.float64) - z >= UNDER_SEEN_M)] = np.nan
        return z

    fixed, least, over = [], None, shapely.Polygon()
    if laid is not None and laid.any():
        # Where a street crosses a track, not a metre beside it, where the
        # grid is laid to the bed as well: there a bus lane runs below the
        # tracks behind its wall, and came up to them.
        row, col = np.nonzero(laid)
        at = np.column_stack([terrain.xs[col], terrain.ys[row]]).astype(np.float64)
        on = shapely.contains_xy(run.layout.track_profiles.footprint(), at[:, 0], at[:, 1])
        fixed.append(Fixed(at[on], np.asarray(terrain.heights, dtype=np.float64)[row[on], col[on]]))
    if run.layout.track_profiles is not None:
        ends_at = run.layout.track_profiles.street_ends()
        fixed.append(Fixed(ends_at[:, :2], ends_at[:, 2]))
    if mouth_list:
        floors = mouth_floors(mouth_list, ground_at=terrain.sample)
        floors = floors[in_the_cutting(floors, surfaces, ground_at)]
        fixed.append(Fixed(floors[:, :2], floors[:, 2]))
    if tunnels is not None and len(tunnels.tunnels):
        over = shapely.union_all(np.array([t.polygon for t in tunnels.tunnels], dtype=object))
        roofed = over
        if mouth_list:
            lines = shapely.union_all(np.array([m.line for m in mouth_list], dtype=object))
            roofed = over.difference(lines.buffer(MOUTH_CLEAR_M))

        def least(x, y):
            return np.where(shapely.contains_xy(roofed, x, y), tunnels.roof_at(x, y), np.nan)

    streets = lay_streets(
        plan.bbox.as_list(), surfaces, ground_at=ground_at, grid_at=terrain.sample,
        deck_at=deck_at, ends=ends, fixed=fixed, least=least,
    )
    # A flight down to a passage under the ground keeps what the grid has, to
    # the nodes round its corners: its foot is on no street of the sheet, and
    # filled from those round its head it had none.
    below = [p.shape for p in plan.parts if p.level < 0 and p.collection in ("wegdeel", "tunneldeel")]
    below = shapely.union_all(np.array(below, dtype=object)) if below else shapely.Polygon()
    steps = [g.buffer(float(terrain.grid_m)) for g in shapely.get_parts(stairs_of(areas))
             if shapely.dwithin(g, below, FOOT_REACH_M)]
    return streets, shapely.union_all([raised, over, *steps]), wet


__all__ = ["in_the_cutting", "street_heights", "under_buildings"]
