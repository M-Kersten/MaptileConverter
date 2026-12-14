"""The tunnels ahead of the ground: planned for the area from the BGT, and the
terrain grid over them lifted to what stands on them, before the ground is
built on it.

The layered ground is cut away behind each mouth as it is built, so the
tunnels are planned first (`plan_area_tunnels`), from the survey, the water
and the BGT, which are all in by then.

Over an underpass the survey sees no ground: the railway or the road over it
is on a deck, a structure, which the bare-earth model leaves out. The grid
fills such a gap from all round (`elevation._fill_holes`), and all round
includes the cutting floors at both mouths: over the station underpass at
Oldenzaal the ground came out 3.7 m under the tunnel's roof, through its
ceiling, and into the tube. So the grid over each tunnel is lifted
(`lift_over_tunnels`). What to depends on what is over it. A railway runs on
a deck, `tunnels.RAIL_DECK_M` from its bed down to the ceiling, and the floor
was planned under that bed (`tunnels.plan_floor`): over the passage under
Utrecht Centraal's tracks the ground is the deck. Lifted instead to the
highest ground the survey saw round the hole, it stood a metre over the
tracks in a strip across the yard: round a station that is the platforms.
Anywhere else it is what stands on the tunnel (`tunnels.top_reader`).
"""

from __future__ import annotations

import logging

import numpy as np

from .bgt import fetch_current
from .geo import BBox
from .tunnels import MIN_ROOF_M, RAIL_DECK_M, TunnelPlan, top_reader

LOG = logging.getLogger(__name__)

# A road below ground with no tunnel part over it, of at least this much, is a
# ramp into a car park (`plan_area_tunnels`); unless it is one of these.
MIN_RAMP_M2 = 4.0
NOT_DRIVEN = ("spoor", "fiets", "voet", "ruiter", "berm", "trap")


def _level(properties: dict) -> int:
    try:
        return int(properties.get("relatieve_hoogteligging") or 0)
    except (TypeError, ValueError):
        return 0


def plan_area_tunnels(bbox: BBox, structures_cfg: dict, terrain, water=None, beds=()) -> TunnelPlan:
    """Every tunnel in the area, its mouths and its floor (`tunnels.plan_tunnels`),
    ahead of the rest of the structures (`structures.build_structures`).

    What runs through a tunnel decides how high and how steep it is, and
    what lies in front of a mouth is a road, a path or a track: both come
    from the BGT parts the surface stage has already read, from the cache.
    A road below ground that no tunnel part covers is a ramp into a car park
    (`structures.car_park_ramps`): a tunnel of its own, where it has a mouth.
    The walls the barriers stage builds stand instead of a mouth's wing
    walls. The ground as built does not come into it (`TerrainResult.sample`
    is the survey's grid). `beds` are the tracks' beds
    (`track_profile.TrackProfiles.beds`), which a tunnel under them stays a
    deck under.
    """
    import shapely

    from .barriers import feature_type
    from .structures import _fetch_kwargs, _survey_of, _tunnel_parts
    from .tunnels import WALL_TYPES, WATER_DEPTH_M, plan_tunnels

    if terrain is None or not bool(structures_cfg.get("tunnels", True)):
        return TunnelPlan()
    fetch_kwargs = _fetch_kwargs(structures_cfg)
    _, polygons, _ = _tunnel_parts(bbox, fetch_kwargs)

    def read(collection, class_field):
        try:
            return fetch_current(collection, bbox, class_field=class_field, **fetch_kwargs)[0]
        except Exception as exc:  # noqa: BLE001 - a tunnel is planned without it
            LOG.warning("could not read BGT %s for the tunnels: %s", collection, exc)
            return []

    below, at_ground, tracks, ramps, walls = [], [], [], [], []
    want_ramps = bool(structures_cfg.get("car_park_ramps", True))
    for collection in ("wegdeel", "ondersteunendwegdeel"):
        for feature in read(collection, "functie"):
            properties = feature.get("properties") or {}
            level = _level(properties)
            try:
                geometry = shapely.make_valid(shapely.geometry.shape(feature.get("geometry")))
            except Exception:  # noqa: BLE001 - one bad outline is not fatal
                continue
            if geometry.is_empty:
                continue
            if level < 0:
                function = str(properties.get("functie") or "")
                below.append((geometry, function))
                # Driven on: not a track, a cycle or foot path, nor a verge.
                if (want_ramps and collection == "wegdeel" and geometry.area >= MIN_RAMP_M2
                        and not any(w in function.lower() for w in NOT_DRIVEN)):
                    ramps.append(geometry)
            elif level == 0 and collection == "wegdeel":
                at_ground.append(geometry)
    for feature in read("spoor", "functie"):
        properties = feature.get("properties") or {}
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "LineString":
            continue
        line = shapely.LineString(np.asarray(geometry.get("coordinates"), dtype=np.float64)[:, :2])
        if _level(properties) < 0:
            tracks.append((line, str(properties.get("functie") or "")))
        elif _level(properties) == 0:
            # A track bed in front of a mouth is as good as a road.
            at_ground.append(line.buffer(1.5))
    for collection in ("scheiding_vlak", "scheiding_lijn"):
        for feature in read(collection, "plus_type"):
            properties = feature.get("properties") or {}
            if _level(properties) >= 0 and feature_type(properties) in WALL_TYPES and feature.get("geometry"):
                walls.append(shapely.geometry.shape(feature["geometry"]))

    return plan_tunnels(
        polygons,
        ground=terrain.sample,
        survey=_survey_of(terrain),
        area=shapely.box(*bbox.as_list()),
        water=water or (),
        roads=below,
        tracks=tracks,
        surface_roads=at_ground,
        water_depth_m=float(structures_cfg.get("tunnel_water_depth_m", WATER_DEPTH_M)),
        beds=beds,
        ramps=ramps,
        walls=walls,
    )


def lift_area_tunnels(terrain, plan: TunnelPlan, water=None, laid=None) -> dict:
    """The terrain grid over each tunnel up to what stands on it, before the
    ground is built (`lift_over_tunnels`); in place. `laid` marks the nodes
    laid on the tracks' beds already."""
    from .structures import _survey_of, _wet

    wet, _ = _wet(water)
    return lift_over_tunnels(terrain, plan, survey=_survey_of(terrain), wet=wet, laid=laid)


def lift_over_tunnels(terrain, plan: TunnelPlan, *, survey=None, wet=None, laid=None) -> dict:
    """Lift the terrain grid over each tunnel to what stands on it, in place.

    Wherever the survey saw nothing: under a railway (a tunnel the floor of
    which was planned under a track's bed, `under_track_m2`), up to its deck,
    `RAIL_DECK_M` over the ceiling; under anything else up to what
    `top_reader` says stands on the tunnel. Everywhere nowhere lower than a
    roof (`MIN_ROOF_M`) over the ceiling. Only lifted, never lowered. Not
    under water, which the ground carves to its own bed, and not within a
    grid square of a mouth: the road in front reads the grid between its
    nodes, and would climb towards the roof before the mouth.

    `survey(x, y)` is the raw terrain model, NaN where it saw nothing;
    without it only the roof holds. `wet` is the water, one shapely geometry.
    `laid` marks the grid nodes laid on the tracks' beds already
    (`track_profile.lay_rail_beds`), which count as seen. `heights` and
    `measured` both change: the ground is built from them.
    """
    import shapely

    stats = {"nodes_lifted": 0, "nodes_lifted_to_a_deck": 0, "largest_lift_m": 0.0,
             "median_lift_m": 0.0}
    if not len(plan.tunnels):
        return stats
    xs = np.asarray(terrain.xs, dtype=np.float64)
    ys = np.asarray(terrain.ys, dtype=np.float64)
    step = float(xs[1] - xs[0]) if len(xs) > 1 else 1.0
    top = top_reader(terrain.sample, survey)

    measured = terrain.measured if terrain.measured is not None else terrain.heights
    # All read before any is written: `top` reads the grid, and one tunnel's
    # lift is not what stands on the next.
    lifts = []
    decked = 0
    for tunnel in plan.tunnels:
        if not tunnel.floor.size:
            continue
        x0, y0, x1, y1 = tunnel.polygon.bounds
        cols = np.flatnonzero((xs >= x0) & (xs <= x1))
        rows = np.flatnonzero((ys >= y0) & (ys <= y1))
        if not len(cols) or not len(rows):
            continue
        gx, gy = np.meshgrid(xs[cols], ys[rows])
        inside = shapely.contains_xy(tunnel.polygon, gx, gy)
        if wet is not None:
            inside &= ~shapely.contains_xy(wet, gx, gy)
        lines = [shapely.LineString(p.points) for p in tunnel.portals if len(p.points) > 1]
        if lines:
            inside &= ~shapely.dwithin(
                shapely.union_all(np.array(lines, dtype=object)), shapely.points(gx, gy), step,
            )
        if not inside.any():
            continue
        r, c = rows[np.nonzero(inside)[0]], cols[np.nonzero(inside)[1]]
        x, y = xs[c], ys[r]
        now = measured[r, c].astype(np.float64)
        want = now.copy()
        ceiling = tunnel.floor_at(x, y) + tunnel.clearance_m
        if survey is not None:
            unseen = ~np.isfinite(np.asarray(survey(x, y), dtype=np.float64))
            if laid is not None:
                unseen &= ~laid[r, c]
            if unseen.any():
                if tunnel.stats.get("under_track_m2", 0.0) > 0.0:
                    stands = ceiling[unseen] + RAIL_DECK_M
                    decked += int((stands - now[unseen] > 1e-3).sum())
                else:
                    stands = np.asarray(top(x[unseen], y[unseen]), dtype=np.float64)
                want[unseen] = np.fmax(stands, now[unseen])
        want = np.fmax(want, ceiling + MIN_ROOF_M)
        up = want - now > 1e-3
        if up.any():
            lifts.append((r[up], c[up], want[up]))
    if lifts:
        r = np.concatenate([lift[0] for lift in lifts])
        c = np.concatenate([lift[1] for lift in lifts])
        want = np.concatenate([lift[2] for lift in lifts])
        # Two tunnels on one node: the higher.
        flat = r * len(xs) + c
        order = np.lexsort((-want, flat))
        first = np.r_[True, flat[order][1:] != flat[order][:-1]]
        r, c, want = r[order][first], c[order][first], want[order][first]
        lifted = want - measured[r, c].astype(np.float64)
        for grid in {id(terrain.heights): terrain.heights, id(measured): measured}.values():
            grid[r, c] = np.fmax(grid[r, c], want).astype(grid.dtype)
        stats = {
            "nodes_lifted": int(len(lifted)),
            "nodes_lifted_to_a_deck": decked,
            "largest_lift_m": round(float(lifted.max()), 2),
            "median_lift_m": round(float(np.median(lifted)), 2),
        }
    return stats


__all__ = ["MIN_RAMP_M2", "lift_area_tunnels", "lift_over_tunnels", "plan_area_tunnels"]
