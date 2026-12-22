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

Where the survey was flown before a tunnel's approaches were dug, it has no
cutting to read a mouth from: over the Maasdeltatunnel it read the old dikes
and fields, and the motorway ran over them into the tunnel's roof. The BGT is
newer, and those approaches are drawn from it into the survey and the grid
first (`dig_approaches`), before anything reads either.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .tunnels import RAIL_DECK_M, TunnelPlan, top_reader

LOG = logging.getLogger(__name__)


def plan_area_tunnels(plan, structures_cfg: dict, terrain, water=None, beds=()) -> TunnelPlan:
    """Every tunnel in the area, its mouths and its floor (`tunnels.plan_tunnels`),
    ahead of the rest of the structures (`structures.build_structures`).

    All of it from the plan's parts (`plan.Plan`), read once: the BGT's
    tunnel parts; what runs through a tunnel, which decides how high and how
    steep it is; what lies in front of a mouth, a road or a track; and the
    walls the barriers stage builds, which stand instead of a mouth's wing
    walls. A driven road below ground (`plan.DRIVEN`) that no tunnel part
    covers is a ramp into a car park (`structures.car_park_ramps`): a tunnel
    of its own, where it has a mouth. The ground as built does not come into
    it (`TerrainResult.sample` is the survey's grid). `beds` are the tracks'
    beds (`track_profile.TrackProfiles.beds`), which a tunnel under them
    stays a deck under.
    """
    import shapely

    from .plan import DRIVEN
    from .structures import _survey_of
    from .tunnels import WALL_TYPES, WATER_DEPTH_M, plan_tunnels

    if terrain is None or not bool(structures_cfg.get("tunnels", True)):
        return TunnelPlan()
    roads = [p for p in plan.parts if p.collection in ("wegdeel", "ondersteunendwegdeel")]
    tracks = [p for p in plan.parts if p.collection == "spoor" and p.shape.geom_type == "LineString"]
    ramps = [
        p.shape for p in roads if p.level < 0 and p.collection == "wegdeel" and p.kind.startswith(DRIVEN)
    ] if bool(structures_cfg.get("car_park_ramps", True)) else []
    # A track bed in front of a mouth is as good as a road.
    at_ground = [p.shape for p in roads if p.level == 0 and p.collection == "wegdeel"]
    at_ground += [p.shape.buffer(1.5) for p in tracks if p.level == 0]
    return plan_tunnels(
        [p.shape for p in plan.parts if p.collection == "tunneldeel"],
        ground=terrain.sample,
        survey=_survey_of(terrain),
        area=shapely.box(*plan.bbox.as_list()),
        water=water or (),
        roads=[(p.shape, p.kind) for p in roads if p.level < 0],
        tracks=[(p.shape, p.kind) for p in tracks if p.level < 0],
        surface_roads=at_ground,
        water_depth_m=float(structures_cfg.get("tunnel_water_depth_m", WATER_DEPTH_M)),
        beds=beds,
        ramps=ramps,
        walls=[p.shape for p in plan.parts if p.collection in ("scheiding_vlak", "scheiding_lijn")
               and p.level >= 0 and p.kind in WALL_TYPES],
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
    roof over the ceiling (`Tunnel.roof_m`); over the way into a car park
    that is the street's slab: with a tunnel's roof, the street over the ramp
    in the Catharijnebaan rose 0.1 m to a cap that stood on it. Only lifted, never lowered. Not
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
        want = np.fmax(want, ceiling + tunnel.roof_m)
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


__all__ = ["lift_area_tunnels", "lift_over_tunnels", "plan_area_tunnels"]


# ---------------------------------------------------------------------------
# Approaches the survey was flown before
# ---------------------------------------------------------------------------

# A cutting the BGT shows and the survey does not is drawn into the roads in
# front of the mouth and the verges and medians between them, closed over gaps
# this narrow, out to where its ramp meets the ground, and no further than
# this: a ramp that has not met it by then is a road that turned away.
APPROACH_GAP_M = 8.0
APPROACH_MAX_M = 400.0


@dataclass
class Approach:
    """A tunnel's approach the survey was flown before: its mouth, and the
    ramp drawn from it up to the ground."""

    line: np.ndarray  # (n, 2) RD, the mouth along the tunnel's edge
    outward: np.ndarray  # (2,) unit, away from the tunnel
    floor_nap: float  # the road at the mouth: the ground on the tunnel less its cover
    top_nap: float  # the ground on the tunnel, as surveyed
    grade: float
    region: object = None  # shapely: where the ramp is drawn
    under: tuple = ()  # (how far out its far side is, the road's most under it) per deck over it

    def rise(self, along) -> np.ndarray:
        """The road `along` metres out from the mouth: up at the tunnel's
        grade, and under a deck over it a tunnel's cover under that out to
        its far side, then up again."""
        along = np.maximum(np.asarray(along, dtype=np.float64), 0.0)
        z = self.floor_nap + self.grade * along
        for far, most in self.under:
            z = np.minimum(z, most + self.grade * np.maximum(along - far, 0.0))
        return z

    def floor_at(self, x, y) -> np.ndarray:
        """The ramp at RD points (`rise`); NaN off it."""
        import shapely

        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        out = np.full(x.shape, np.nan)
        on = shapely.contains_xy(self.region, x, y)
        out[on] = self.rise((np.column_stack([x[on], y[on]]) - self.line.mean(axis=0)) @ self.outward)
        return out


def plan_approaches(tunnels, *, roads_below=(), tracks_below=(), at_grade=(), decks=(),
                    water=None, area=None, survey) -> list[Approach]:
    """The approaches to draw: where a road at ground level runs into a tunnel
    and the survey reads no cutting in front of it (`tunnels.PORTAL_DROP_M`).

    The Maasdeltatunnel opened in 2024 and the AHN over it is older: it read
    the dikes and fields where the approaches are cut 6 m deep, no mouth was
    found, and the motorway ran over the old ground into nothing. The BGT is
    newer and has the road at grade up to the tunnel's edge, and the tunnel.

    A mouth is a stretch of a tunnel's edge where a road runs on out of it:
    the same road (the BGT's ``functie``) below ground just inside and at
    ground level just outside. Over the Maasdeltatunnel's sides cycle paths
    and a local road touch its edge with the motorway under them, eleven
    "mouths" of 2 to 6 m. The road at a mouth is the ground on the tunnel
    less a tunnel's cover (`tunnels.CLEARANCE_M` and `ROOF_M`, by what it
    carries), and climbs at its grade (`tunnels.GRADE`) straight out from
    the mouth until it meets the surveyed ground. A mouth the survey reads,
    on any of its stretch, is left to it, and so is one where it saw no
    ground on the tunnel: it was flown after.

    `tunnels` are the BGT's parts grouped (`tunnels.group_parts`);
    `roads_below` and `tracks_below` the ``(geometry, functie)`` of what runs
    below ground; `at_grade` those of the roads and verges at ground level;
    `decks` the ``(polygon, top)`` of the bridges over them, as the surface
    model has them (`structures.deck_height`); `water` one shapely geometry
    or None; `area` where the survey can be
    read, None for everywhere; `survey(x, y)` the raw terrain model, NaN
    where it saw nothing.
    """
    import shapely

    from .tunnels import (
        CLEARANCE_M, GRADE, INSIDE_AT_M, MIN_PORTAL_M, OUTSIDE_AT_M, PORTAL_DROP_M, ROOF_M,
        _edge_samples, _kinds_inside, _runs,
    )

    if not at_grade or not len(tunnels):
        return []
    others = shapely.union_all(np.array(tunnels, dtype=object))

    def by_function(pairs):
        out = {}
        for geometry, function in pairs:
            out.setdefault(str(function or ""), []).append(shapely.make_valid(geometry))
        return {f: shapely.union_all(np.array(g, dtype=object)) for f, g in out.items()}

    flat, below = by_function(at_grade), by_function(roads_below)
    # The roads and verges at ground level as one network, the parts that
    # touch one piece, and none of it on a tunnel.
    everything = shapely.difference(
        shapely.union_all(np.array(list(flat.values()), dtype=object)).buffer(0.05), others,
    )

    def read(points):
        return np.asarray(survey(points[:, 0], points[:, 1]), dtype=np.float64)

    out = []
    for polygon in tunnels:
        kinds = _kinds_inside(polygon, roads_below, tracks_below)
        cover = max(CLEARANCE_M[k] for k in kinds) + ROOF_M
        grade = min(GRADE[k] for k in kinds)
        for part in shapely.get_parts(polygon):
            ring = np.asarray(shapely.get_coordinates(shapely.orient_polygons(part).exterior))
            points, outward = _edge_samples(ring, 1.0)
            if not len(points):
                continue
            front = points + OUTSIDE_AT_M[0] * outward
            inner = points - OUTSIDE_AT_M[0] * outward
            opening = np.zeros(len(points), dtype=bool)
            for function in flat.keys() & below.keys():
                opening |= (shapely.intersects_xy(flat[function], front[:, 0], front[:, 1])
                            & shapely.intersects_xy(below[function], inner[:, 0], inner[:, 1]))
            opening &= ~shapely.contains_xy(others, front[:, 0], front[:, 1])
            behind = points - max(INSIDE_AT_M) * outward
            if area is not None:
                opening &= shapely.contains_xy(area, front[:, 0], front[:, 1])
                opening &= shapely.contains_xy(area, behind[:, 0], behind[:, 1])
            if water is not None:
                opening &= ~shapely.intersects_xy(water, front[:, 0], front[:, 1])
            floor = np.fmin(*(read(points + d * outward) for d in OUTSIDE_AT_M))
            top = np.fmax(*(read(points - d * outward) for d in INSIDE_AT_M))
            with np.errstate(invalid="ignore"):
                seen = top - floor >= PORTAL_DROP_M
            for run in _runs(opening, gap=6):
                # Flown after the tunnel was built, the survey has no ground
                # on it, where its roof is a structure: at Oldenzaal station,
                # whose cutting it read. Flown before, it read the ground.
                if len(run) < MIN_PORTAL_M or seen[run].any() or not np.isfinite(top[run]).all():
                    continue
                direction = outward[run].mean(axis=0)
                direction /= max(float(np.hypot(*direction)), 1e-9)
                line = points[run]
                top_nap = float(np.nanmedian(top[run]))
                middle = line.mean(axis=0)
                width = float(np.hypot(*(line[-1] - line[0])))
                approach = Approach(line=line, outward=direction, floor_nap=top_nap - cover,
                                    top_nap=top_nap, grade=grade)
                # Under a deck over it the road keeps a tunnel's cover: risen
                # at its grade, the motorway out of the Maasdeltatunnel's
                # north mouth came up a metre under the bridge 180 m out.
                path = shapely.LineString([middle, middle + APPROACH_MAX_M * direction]).buffer(
                    width / 2.0, cap_style="flat")
                approach.under = tuple(
                    (float(((shapely.get_coordinates(deck.intersection(path)) - middle) @ direction).max()),
                     max(deck_top - cover, approach.floor_nap))
                    for deck, deck_top in decks if deck.intersects(path)
                )
                # Out to where it meets the ground the survey read.
                along = np.arange(0.0, APPROACH_MAX_M, 2.0)
                ground = read(middle + along[:, None] * direction)
                met = np.flatnonzero(np.isfinite(ground) & (approach.rise(along) >= ground))
                reach = float(along[met[0]]) + APPROACH_GAP_M if len(met) else APPROACH_MAX_M
                # The road that runs on out of the mouth, all of it, from wall
                # to wall: dug only as wide as the mouth, the motorway's lanes
                # widening beyond it stood on the old ground, a saw-tooth
                # along both sides of the cutting.
                side = np.array([-direction[1], direction[0]]) * (reach + width)
                band = shapely.Polygon([middle - side, middle + side,
                                        middle + side + reach * direction, middle - side + reach * direction])
                mouth = shapely.LineString(line)
                pieces = [p for p in shapely.get_parts(shapely.intersection(everything, band))
                          if p.geom_type == "Polygon" and shapely.dwithin(p, mouth, 1.0)]
                if not pieces:
                    continue
                approach.region = shapely.union_all(np.array(pieces, dtype=object))
                out.append(approach)
    # A motorway's carriageways are a mouth each, and a strip of the old
    # ground stood between their cuttings: one cutting, where they touch.
    if out:
        joined = shapely.union_all(np.array([a.region for a in out], dtype=object))
        joined = joined.buffer(APPROACH_GAP_M / 2.0).buffer(-APPROACH_GAP_M / 2.0)
        for approach in out:
            approach.region = next(
                (p for p in shapely.get_parts(joined) if p.intersects(approach.region)),
                approach.region,
            )
    return out


def dig_approaches(plan, terrain, surface=None) -> dict:
    """Dig the approaches the survey was flown before (`plan_approaches`) into
    the terrain grid and the survey, in place, before anything reads either:
    the mouths (`tunnels.find_portals`), the retaining walls
    (`profiles.holding_walls`) and the kerbs are read off the survey, and
    find the cutting there as if it had been flown. Only ever lowered, to the
    ramp, so digging twice digs once; the survey is fetched again each run.

    `surface` is the surface model's file, which the bridges over an approach
    are read off. It is not dug: it is kept between runs, so a cutting dug in
    it stays dug when the BGT or this changes; and the trees, which it less
    the survey is how tall they are, are not looked for on a road. The stats
    say how many were drawn and how deep, for `metadata.json`.
    """
    import shapely

    from .elevation import raster_sampler
    from .tunnels import group_parts

    path = getattr(terrain, "geotiff_path", None)
    if path is None:
        return {}
    tunnels = group_parts([p.shape for p in plan.parts if p.collection == "tunneldeel"])
    if not tunnels:
        return {}
    roads = [p for p in plan.parts if p.collection in ("wegdeel", "ondersteunendwegdeel")]
    tracks = [p for p in plan.parts if p.collection == "spoor" and p.shape.geom_type == "LineString"]
    wet = [shapely.make_valid(p.shape) for p in plan.parts if p.collection == "waterdeel"]
    # The bridges over an approach: how high they stand.
    decks = []
    if surface is not None and Path(surface).is_file():
        from .structures import deck_height

        surface_at = raster_sampler(Path(surface))
        for part in plan.parts:
            if part.collection == "overbruggingsdeel" and part.level > 0 and part.shape.geom_type == "Polygon":
                top = deck_height([np.asarray(part.shape.exterior.coords)[:, :2]], surface_at)
                if top is not None:
                    decks.append((part.shape, top))
    approaches = plan_approaches(
        tunnels,
        roads_below=[(p.shape, p.kind) for p in roads if p.level < 0],
        tracks_below=[(p.shape, p.kind) for p in tracks if p.level < 0],
        at_grade=[(p.shape, p.kind) for p in roads
                  if p.level == 0 and p.shape.geom_type in ("Polygon", "MultiPolygon")],
        decks=decks,
        water=shapely.union_all(np.array(wet, dtype=object)) if wet else None,
        area=shapely.box(*plan.bbox.as_list()),
        survey=raster_sampler(path),
    )
    if not approaches:
        return {}

    def ramp(x, y):
        z = np.full(np.shape(x), np.nan)
        for approach in approaches:
            z = np.fmin(z, approach.floor_at(x.ravel(), y.ravel()).reshape(np.shape(x)))
        return z

    gx, gy = np.meshgrid(np.asarray(terrain.xs, dtype=np.float64), np.asarray(terrain.ys, dtype=np.float64))
    want = ramp(gx, gy)
    grids = [terrain.heights] + ([terrain.measured] if terrain.measured is not None else [])
    down = np.isfinite(want) & (want < grids[-1] - 1e-3)
    deepest = float((grids[-1] - want)[down].max()) if down.any() else 0.0
    for grid in grids:
        grid[down] = np.minimum(grid[down], want[down]).astype(grid.dtype)
    cells = _dig_raster(Path(path), ramp)

    stats = {
        "approaches_drawn": len(approaches),
        "approach_floors_nap": [round(a.floor_nap, 2) for a in approaches],
        "approach_deepest_cut_m": round(deepest, 2),
        "approach_grid_nodes_lowered": int(down.sum()),
        "approach_survey_cells_lowered": int(cells),
    }
    LOG.info(
        "%d tunnel approaches the survey was flown before drawn from the BGT, "
        "dug up to %.1f m into %d grid nodes", len(approaches), deepest, stats["approach_grid_nodes_lowered"],
    )
    return stats


def _dig_raster(path: Path, ramp) -> int:
    """Lower a GeoTIFF to `ramp(x, y)` where that is lower, in place; how many
    cells it lowered."""
    import rasterio

    from .elevation import NODATA_CUTOFF

    if not path.is_file():
        return 0
    with rasterio.open(path, "r+") as dataset:
        band = dataset.read(1)
        t = dataset.transform
        rows, cols = np.indices(band.shape)
        z = ramp(t.c + (cols + 0.5) * t.a, t.f + (rows + 0.5) * t.e)
        cut = np.isfinite(z) & (band < NODATA_CUTOFF) & (z < band - 1e-3)
        if cut.any():
            band[cut] = z[cut].astype(band.dtype)
            dataset.write(band, 1)
    return int(cut.sum())
