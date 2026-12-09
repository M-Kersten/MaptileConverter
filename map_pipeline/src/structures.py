"""Bridges and tunnels: the parts of the ground that are not the ground.

Everything else in this pipeline sits on the terrain. These two do not, and
until now both were simply dropped — tunnels skipped outright, bridges draped
onto the surface, which sank the Erasmusbrug into the Maas.

The two need different treatment, because the data for them is not symmetrical.

**A bridge can be measured.** The BGT publishes ``overbruggingsdeel`` split into
``dek`` and ``pijler`` — the deck and the piers holding it up, as separate
polygons — and a deck is a hard surface, so the AHN surface model sees it where
the terrain model, which is bare ground by definition, does not. Over a 1 km
square of the Maas the DSM returns a reading on all fourteen decks. The height
is therefore taken, not invented.

**A tunnel can be measured at its mouths.** Its open approaches are roads at
ground level in a cutting, and the AHN sees them down to the tunnel's edge.
Between the mouths nothing looks down and sees the road, so that part is
drawn to fit the mouths and the ground over it; see `tunnels`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bgt import fetch_current, polygon_rings
from .geo import BBox
from .surfaces import clip_ring_to_bbox

LOG = logging.getLogger(__name__)

KIND_DECK = 0
KIND_PIER = 1
KIND_TUNNEL_ROAD = 2
KIND_TUNNEL_WALL = 3
KIND_RAILING = 4
KIND_BRIDGE_SIDE = 5
KIND_ARCH = 6
KIND_LOCK_GATE = 7
KIND_LOCK_BEAM = 8
KIND_WEIR = 9
KIND_STAIRS = 10

KIND_NAMES = {
    KIND_DECK: "deck",
    KIND_PIER: "pier",
    KIND_TUNNEL_ROAD: "tunnel_road",
    KIND_TUNNEL_WALL: "tunnel_wall",
    KIND_RAILING: "railing",
    KIND_BRIDGE_SIDE: "bridge_side",
    KIND_ARCH: "arch",
    KIND_LOCK_GATE: "lock_gate",
    KIND_LOCK_BEAM: "lock_beam",
    KIND_WEIR: "weir",
    KIND_STAIRS: "stairs",
}

# A bridge is a body, not a sheet: its deck this thick at the crown of its
# arch, the arch springing this far above the water, a passage under it for
# a wharf this high, and the body cut into strips this wide along its span so
# its arch is a curve.
ARCH_CROWN_M = 0.9
SPRING_ABOVE_WATER_M = 0.3
PASSAGE_HEIGHT_M = 2.5
MIN_ARCH_RISE_M = 0.6
STRIP_M = 0.4
# Under this much water span an arch; over it, a beam bridge: a slab.
MAX_ARCH_SPAN_M = 30.0

# BGT type_overbruggingsdeel values worth building. "sloof" is the pile cap,
# which sits at or below the waterline and is not worth its own geometry.
DECK_TYPES = {"dek"}
PIER_TYPES = {"pijler"}
# A part above the ground that the BGT gives no type is a deck as well. The
# railway's own viaducts at Utrecht Centraal are drawn so -- six parts, the
# track on them at level 1 and the road under them at level 0 -- and left
# out, the track there lay on the ground and the road ran into a bank.
UNTYPED = {"", "none", "waardeonbekend", "niet-bgt"}

# A deck with this share of it under a building's roof is the building's: the
# passage through Hoog Catharijne over the Catharijnesingel, read off the
# roof at 23 m, was a bridge with piers 34 m tall and a railing in the sky.
ROOFED_SHARE = 0.5
# What is left of a deck beside a roof is a deck where it is wider than
# twice this.
ROOF_EDGE_M = 0.6
# A pier holds up the deck within this of it.
PIER_REACH_M = 2.0
# What the BGT draws on a deck: roads and paths, verges, squares and planting.
RAISED_COLLECTIONS = (
    ("wegdeel", "functie"),
    ("ondersteunendwegdeel", "functie"),
    ("onbegroeidterreindeel", None),
    ("begroeidterreindeel", None),
)
# And what it draws over one that is no building: under these the surface
# model saw the roof, not the deck (`raised.Shelter`).
SHELTER_TYPES = {"gebouwinstallatie": {"luifel"}, "overigbouwwerk": {"overkapping"}}

# A deck reading has to be a deck. Below this above the water it is the DSM
# seeing the river rather than the bridge; above it, a mast or a crane.
MIN_DECK_NAP = -3.0
MAX_DECK_NAP = 80.0

# How deep a deck is from its top to its underside, edge beam included. A
# canal bridge in Amsterdam is about 0.6 m at its fascia, a concrete viaduct
# over a road 1 to 1.5 m; the surface model sees only the top, so this is
# chosen, not measured (`structures.deck_thickness_m`).
DECK_THICKNESS_M = 0.8

# A deck is read at this percentile of what the surface model saw on it. The
# survey adds height and never takes it away -- a tree crown over the deck, a
# car, a lamp -- and a singel lined with trees put 41% of one Utrecht deck's
# readings in the crowns: the median sat 0.2 m above the road.
DECK_PERCENTILE = 25.0

# A deck higher than the street beyond its end is a hump (`deck_profile`): no
# steeper than this at its steepest, the street read this far past the end.
MAX_HUMP_GRADE = 0.15
STREET_PROBE_M = 1.0
# Where across a deck's end the street is read, as shares of its width.
PROBE_ACROSS = np.array([0.2, 0.35, 0.5, 0.65, 0.8])

# The survey's hole on the street up to a canal bridge is filled from the
# street, this far out past the deck's end and this far either side of it
# (`fill_approaches`).
APPROACH_REACH_M = 10.0
APPROACH_SIDE_M = 2.0

# Under a deck over land the bare-earth survey reads the deck itself where it
# sees nothing else (`fill_under_decks`): a reading less than this under the
# surface model is the deck's top. A reading under a tree or a roof on the
# deck has the surface model far over it, so ground under a deck must also lie
# this far under the deck the survey read within `UNDER_NEAR_M` of it.
UNDER_SEEN_M = 1.0
UNDER_NEAR_M = 15.0
# The ground under a deck is filled from the road's, path's or verge's own
# ground beside the deck, out to this far from it, and eased with this many
# passes of averaging so it slopes from one side to the other.
UNDER_REACH_M = 40.0
UNDER_EASE_PASSES = 60
# What the BGT lays at ground level, under a deck and beside it.
# A road below ground with no tunnel part over it, of at least this much, is
# a ramp into a car park (`_plan_tunnels`); unless it is one of these.
MIN_RAMP_M2 = 4.0
NOT_DRIVEN = ("spoor", "fiets", "voet", "ruiter", "berm", "trap")
GROUND_COLLECTIONS = (
    "wegdeel", "ondersteunendwegdeel", "onbegroeidterreindeel", "begroeidterreindeel",
)


def _empty_plan():
    from .tunnels import TunnelPlan

    return TunnelPlan()


@dataclass
class StructurePart:
    """One bridge or tunnel polygon, with what the BGT says about it."""

    rings: list[np.ndarray]
    kind: int
    level: int
    movable: bool = False


@dataclass
class StructureSet:
    parts: list[StructurePart] = field(default_factory=list)
    # Built once the terrain and the surface model are known.
    tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))
    tri_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    counts: dict[str, int] = field(default_factory=dict)
    stats_by_collection: dict[str, str] = field(default_factory=dict)
    # Deck heights, keyed by the part index they came from, so roads and rails
    # riding on a bridge can be lifted onto it.
    deck_levels: list[tuple[np.ndarray, float]] = field(default_factory=list)
    # Every tunnel's mouths and floor (`tunnels.TunnelPlan`), for the ground
    # to open at the mouths and the track to follow the floor.
    tunnels: object = field(default_factory=lambda: _empty_plan())
    bbox: tuple | None = None
    # One record per deck over water: its opening, and the room under it.
    bridges: list[dict] = field(default_factory=list)
    locks: list[dict] = field(default_factory=list)
    weirs: list[dict] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.parts)

    def count_of(self, kind: int) -> int:
        return sum(1 for part in self.parts if part.kind == kind)

    def count_of_tris(self, kind: int) -> int:
        return int((self.tri_kind == kind).sum()) if len(self.tri_kind) else 0

    def stats(self) -> dict:
        out: dict = {
            "parts": len(self.parts),
            **{f"{name}s": self.count_of(kind) for kind, name in KIND_NAMES.items()},
            "triangles": int(len(self.tris)),
        }
        if self.tris.size:
            out["height_range_nap"] = [
                round(float(self.tris[:, :, 2].min()), 2),
                round(float(self.tris[:, :, 2].max()), 2),
            ]
        out.update(self.counts)
        return out


def _triangulate(rings: list[np.ndarray]) -> np.ndarray:
    """Earcut one ring group into 2-D triangles."""
    import mapbox_earcut

    usable = [np.asarray(r, dtype=np.float64)[:, :2] for r in rings]
    usable = [r for r in usable if len(r) >= 3]
    if not usable:
        return np.zeros((0, 3, 2))

    flat = np.vstack(usable)
    ends = np.cumsum([len(r) for r in usable]).astype(np.uint32)
    try:
        indices = mapbox_earcut.triangulate_float64(flat, ends)
    except Exception as exc:  # noqa: BLE001 - one bad outline is not fatal
        LOG.debug("could not triangulate a structure part: %s", exc)
        return np.zeros((0, 3, 2))
    if len(indices) < 3:
        return np.zeros((0, 3, 2))
    return flat[np.asarray(indices, dtype=np.int64)].reshape(-1, 3, 2)


def extrude_ring(ring: np.ndarray, top, bottom) -> np.ndarray:
    """Vertical wall around a ring, from `top` down to `bottom`.

    Either edge may be one height or one per vertex, which is what lets a pier
    follow the riverbed it stands on and a tunnel wall follow the road inside
    it. A closed ring repeats its first point; that copy is dropped here, and
    from the heights with it — keeping only one of the three in step is how
    this crashed the first time it met a real pier.
    """
    points = np.asarray(ring, dtype=np.float64)[:, :2]
    n = len(points)
    top = np.full(n, float(top)) if np.isscalar(top) else np.asarray(top, dtype=np.float64)
    bottom = (
        np.full(n, float(bottom))
        if np.isscalar(bottom)
        else np.asarray(bottom, dtype=np.float64)
    )
    if len(top) != n or len(bottom) != n:
        raise ValueError(
            f"ring has {n} points but got {len(top)} top and {len(bottom)} "
            f"bottom heights"
        )

    if n > 1 and np.allclose(points[0], points[-1], rtol=0.0, atol=1e-6):
        points, top, bottom = points[:-1], top[:-1], bottom[:-1]
    if len(points) < 3:
        return np.zeros((0, 3, 3))

    upper = np.column_stack([points, top])
    lower = np.column_stack([points, bottom])

    triangles = []
    for index in range(len(points)):
        nxt = (index + 1) % len(points)
        triangles.append([lower[index], lower[nxt], upper[nxt]])
        triangles.append([lower[index], upper[nxt], upper[index]])
    return np.asarray(triangles)


def _inside_points(rings: list[np.ndarray], spacing_m: float = 0.5) -> np.ndarray:
    """A grid of points inside a polygon, at `spacing_m` (coarser on a big one).

    The deck's height used to be read at the corners of its triangles: on a
    small canal bridge that is six points, every one on the deck's edge, where
    the surface model sees the water and the quay. One Amsterdam deck read
    +0.90 m off them against +2.61 m over the deck itself, came out below the
    ground beside it, was refused, and was guessed at five metres above the
    canal instead.
    """
    import shapely

    outer = np.asarray(rings[0], dtype=np.float64)[:, :2]
    holes = [np.asarray(r, dtype=np.float64)[:, :2] for r in rings[1:] if len(r) >= 4]
    polygon = shapely.make_valid(shapely.Polygon(outer, holes))
    if polygon.is_empty or polygon.area <= 0:
        return np.zeros((0, 2))
    step = max(spacing_m, float(np.sqrt(polygon.area / 4000.0)))
    x0, y0, x1, y1 = polygon.bounds
    gx, gy = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    gx, gy = gx.ravel(), gy.ravel()
    inside = shapely.contains_xy(polygon, gx, gy)
    return np.column_stack([gx[inside], gy[inside]])


def deck_height(
    rings: list[np.ndarray], dsm_sampler, ground: float | None = None
) -> float | None:
    """The height of one deck, read off the surface model.

    A low percentile over the whole polygon rather than a single point: the
    DSM over a bridge also catches railings, gantries, whatever was driving
    across when it was flown and the trees leaning over it, all of them above
    the deck (`DECK_PERCENTILE`).
    """
    triangles = _triangulate(rings)
    if not len(triangles):
        return None

    points = _inside_points(rings)
    if not len(points):
        points = triangles.reshape(-1, 2)
    # Cap the work on a long viaduct; a few thousand samples is plenty for a
    # median.
    if len(points) > 4000:
        points = points[:: len(points) // 4000]

    readings = np.asarray(dsm_sampler(points[:, 0], points[:, 1]), dtype=np.float64)
    usable = readings[np.isfinite(readings)]
    usable = usable[(usable > MIN_DECK_NAP) & (usable < MAX_DECK_NAP)]
    if not len(usable):
        return None

    level = float(np.percentile(usable, DECK_PERCENTILE))
    # A deck the surface model puts below the ground it crosses is not a deck.
    if ground is not None and level < ground - 0.5:
        return None
    return level


def _span_axis(deck, wet):
    """The direction a bridge spans: across the water under it, or its long side."""
    import shapely

    if wet is not None:
        over = deck.intersection(wet)
        if not over.is_empty and over.area > 1.0:
            canal = wet.intersection(deck.buffer(15.0))
            rect = canal.minimum_rotated_rectangle
            corners = np.asarray(rect.exterior.coords)[:4, :2]
            edges = np.diff(np.vstack([corners, corners[:1]]), axis=0)
            flow = edges[int(np.argmax(np.hypot(edges[:, 0], edges[:, 1])))]
            flow = flow / max(np.hypot(*flow), 1e-9)
            return np.array([-flow[1], flow[0]]), over
    rect = deck.minimum_rotated_rectangle
    corners = np.asarray(rect.exterior.coords)[:4, :2]
    edges = np.diff(np.vstack([corners, corners[:1]]), axis=0)
    axis = edges[int(np.argmax(np.hypot(edges[:, 0], edges[:, 1])))]
    return axis / max(np.hypot(*axis), 1e-9), shapely.Polygon()


def deck_profile(polygon, level: float, ground_at, *, wet=None, others=None):
    """`top(x, y)` of one deck, without its lift.

    A deck was one height end to end, or the ground where that is higher.
    That fits a deck the streets rise to meet; it does not fit a canal
    bridge, which stands higher than the streets either side of it. The
    singel bridge at the Maliebaan was 0.7 m up off the street at one end and
    0.9 m at the other: a step up onto every bridge.

    So a deck higher than the street beyond an end is a hump. The span runs
    across the water (`_span_axis`); its crown, at `level`, is over the middle
    of the water, and from there each side eases down (a smoothstep, flat at
    both ends) to the street's height at its end. An end is read
    `STREET_PROBE_M` past its edge, on the street. An end that leads onto
    water or onto another deck (`others`) stays at `level`: a bridge in
    several parts is one hump, not one per part. The ramp is never steeper
    than `MAX_HUMP_GRADE`; past that the end keeps what is left of its step.

    The ground still wins where it is higher, as before (`deck_corner_heights`).
    Past an end the top is the street's height, which is what a wing wall
    beside the ramp stands at.
    """
    import shapely

    level = float(level)

    def ground(xy):
        g = np.asarray(ground_at(xy[:, 0], xy[:, 1]), dtype=np.float64).reshape(len(xy))
        return np.where(np.isfinite(g), g, level)

    parts = [p for p in shapely.get_parts(polygon) if p.geom_type == "Polygon" and p.area > 1.0]
    ends = []
    if parts:
        deck = shapely.orient_polygons(max(parts, key=lambda p: p.area))
        span, over = _span_axis(deck, wet)
        across = np.array([-span[1], span[0]])
        ring = np.asarray(deck.exterior.coords)[:, :2]
        s_all = ring @ span
        d0, d1 = float(s_all.min()), float(s_all.max())
        wet_parts = [
            g for g in shapely.get_parts(over) if g.geom_type == "Polygon" and not g.is_empty
        ]
        if not wet_parts:
            # Over dry ground a deck is a viaduct, met by its ramps at its own
            # height: no hump.
            parts = []
    if parts:
        w = np.vstack([np.asarray(g.exterior.coords)[:, :2] for g in wet_parts]) @ span
        crown = float(np.clip(0.5 * (w.min() + w.max()), d0 + 0.5, d1 - 0.5))
        a, b = ring[:-1], ring[1:]
        step = b - a
        length = np.hypot(step[:, 0], step[:, 1])
        real = length > 1e-6
        # Anticlockwise, so (dy, -dx) looks out of the deck.
        normal = np.zeros_like(step)
        normal[real] = np.column_stack([step[real, 1], -step[real, 0]]) / length[real, None]
        for sign in (-1.0, 1.0):
            facing = real & ((normal @ span) * sign > 0.5)
            if not facing.any():
                continue
            corners = np.vstack([a[facing], b[facing]])
            s, c = corners @ span, corners @ across
            # The end as a line across the span, s = s0 + k c: a skewed
            # bridge's end is not square to it.
            k, s0 = np.polyfit(c, s, 1) if np.ptp(c) > 0.1 else (0.0, float(s.mean()))
            run = abs(crown - (s0 + k * float(c.mean())))
            if run < 1.0:
                continue
            # Evenly across the end, a fifth in from either side. Three to
            # each edge facing out gave the short jogs at a skewed end's
            # corners as many as its long middle: the singel bridge's east end
            # had seven of eighteen on the banks beside it, and came down to
            # 3.2 m with the street at 3.4.
            across_end = float(c.min()) + float(np.ptp(c)) * PROBE_ACROSS
            outward = sign * (span - k * across)
            outward = outward / np.hypot(outward[0], outward[1])
            probe = ((s0 + k * across_end)[:, None] * span + across_end[:, None] * across
                     + outward * STREET_PROBE_M)
            keep = np.ones(len(probe), dtype=bool)
            for beyond in (wet, others):
                if beyond is not None and not beyond.is_empty:
                    keep &= ~shapely.contains_xy(beyond, probe[:, 0], probe[:, 1])
            if not keep.any():
                continue
            seen = np.asarray(ground_at(probe[keep, 0], probe[keep, 1]), dtype=np.float64)
            seen = seen[np.isfinite(seen)]
            if not len(seen):
                continue
            street = float(np.median(seen))
            if street >= level - 0.02:
                continue
            # The smoothstep is steepest midway, at 1.5 times its mean grade.
            drop = min(level - street, MAX_HUMP_GRADE * run / 1.5)
            ends.append((sign, float(s0), float(k), level - drop))

    def top(x, y):
        shape = np.shape(x)
        xy = np.column_stack([np.ravel(np.asarray(x, dtype=np.float64)),
                              np.ravel(np.asarray(y, dtype=np.float64))])
        z = np.full(len(xy), level)
        if ends:
            s, c = xy @ span, xy @ across
            for sign, s0, k, low in ends:
                start = s0 + k * c
                reach = crown - start
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = np.where(np.abs(reach) > 0.5, (s - start) / reach, 1.0)
                t = np.clip(t, 0.0, 1.0)
                eased = low + (level - low) * t * t * (3.0 - 2.0 * t)
                z = np.where((s - crown) * sign > 0, eased, z)
        return np.fmax(z, ground(xy)).reshape(shape)

    return top


def _earcut_polygon(polygon) -> tuple[np.ndarray, np.ndarray]:
    """Points and triangles of one polygon, holes and all; triangles face up."""
    import mapbox_earcut

    rings = [np.asarray(polygon.exterior.coords)[:-1, :2]]
    rings += [np.asarray(r.coords)[:-1, :2] for r in polygon.interiors]
    rings = [r for r in rings if len(r) >= 3]
    if not rings:
        return np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int64)
    flat = np.vstack(rings)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    try:
        tris = np.asarray(mapbox_earcut.triangulate_float64(flat, ends), dtype=np.int64).reshape(-1, 3)
    except Exception:  # noqa: BLE001 - one bad outline is not fatal
        return flat, np.zeros((0, 3), dtype=np.int64)
    a, b, c = flat[tris[:, 0]], flat[tris[:, 1]], flat[tris[:, 2]]
    down = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) < 0
    tris[down] = tris[down][:, [0, 2, 1]]
    return flat, tris


def bridge_body(
    rings, level: float, *, ground_at, wet=None, water_level: float | None = None,
    passages=(), piers=(), lift: float = 0.05, crown_nap: float | None = None, arch: bool = True,
    others=None,
):
    """A bridge as a body: ``[(triangles, kind)]`` for its deck, sides and arch.

    The deck was a sheet with no thickness at one height, its ends a step off
    the street it meets and nothing under it: from the wharf a slab floating
    over the canal. Here the deck is cut into strips across its span and each
    point given

    * a top: `deck_profile`, a hump from the street at either end up to the
      deck's level over the water, or the ground as drawn where that is
      higher, so where the deck meets the street it is at the street's
      height; `others`, the other decks, keep a part's end that leads onto
      one at its level;
    * an underside: over the water an arch, springing `SPRING_ABOVE_WATER_M`
      above the water at the quays to `ARCH_CROWN_M` under the deck at its
      crown; over the land the body goes down into the ground, an abutment;
      and where the BGT draws a passage under it (``tunneldeel`` at level -1,
      a wharf going under the bridge) the underside is `PASSAGE_HEIGHT_M` over
      the passage's floor.

    A pier in the water under it (``piers``, BGT ``pijler``) splits the
    arch: the bridges over the south Oudegracht stand on one mid-canal, and
    one arch from quay to quay had the pier cutting up through its opening.
    Each stretch of water between a quay and a pier, or two piers, has its
    own arch, and the arches land on the pier at their springing.

    The water boards' register (`waterworks`), where it has the bridge, gives
    ``crown_nap``, the underside at its highest, and ``arch``: False for a
    bridge it says is not masonry, or one that opens, which is a beam.

    The sides follow the outline from the underside to the top. A bridge over
    more than `MAX_ARCH_SPAN_M` of water is a beam bridge: a slab
    `ARCH_CROWN_M` thick.
    """
    import shapely

    from .terrain_mesh import _polygonal

    outer = np.asarray(rings[0], dtype=np.float64)[:, :2]
    holes = [np.asarray(r, dtype=np.float64)[:, :2] for r in rings[1:] if len(r) >= 4]
    deck = _polygonal(shapely.make_valid(shapely.Polygon(outer, holes)))
    if deck.is_empty or deck.area < 1.0:
        return []
    span, over = _span_axis(deck, wet)
    across = np.array([-span[1], span[0]])
    coords = np.asarray(deck.exterior.coords)[:, :2]
    s_all = coords @ span
    c_all = coords @ across
    d0, d1 = float(s_all.min()), float(s_all.max())
    arches: list[tuple[float, float]] = []  # each arch's ends, along the span
    landings: list[tuple[float, float]] = []  # the piers they land on
    spring = crown = 0.0
    if not over.is_empty:
        oc = np.vstack([np.asarray(g.exterior.coords)[:, :2] for g in getattr(over, "geoms", [over])
                        if g.geom_type == "Polygon"])
        w0, w1 = float((oc @ span).min()), float((oc @ span).max())
        if water_level is None:
            probe = np.asarray(over.representative_point().coords)
            water_level = float(np.nanmin(ground_at(probe[:, 0], probe[:, 1])))
        crown = level - ARCH_CROWN_M
        if crown_nap is not None and crown_nap > float(water_level) + 0.5:
            crown = min(float(crown_nap), level - MIN_CROWN_M)
        spring = float(water_level) + SPRING_ABOVE_WATER_M
        if arch and w1 - w0 <= MAX_ARCH_SPAN_M and crown - spring >= MIN_ARCH_RISE_M:
            cuts = []
            for pier in piers or ():
                on = pier.intersection(over)
                if on.is_empty or on.area < 0.5:
                    continue
                pc = np.vstack([np.asarray(g.exterior.coords)[:, :2]
                                for g in getattr(on, "geoms", [on]) if g.geom_type == "Polygon"])
                cuts.append((max(float((pc @ span).min()), w0), min(float((pc @ span).max()), w1)))
            start = w0
            for p0, p1 in sorted(cuts):
                if p0 - start >= 1.0:
                    arches.append((start, p0))
                landings.append((p0, p1))
                start = max(start, p1)
            if w1 - start >= 1.0:
                arches.append((start, w1))
    floors = []
    for passage in passages or ():
        under = deck.intersection(passage)
        if under.is_empty or under.area < 0.5:
            continue
        probe = np.asarray(under.representative_point().coords)
        floor = np.asarray(ground_at(probe[:, 0], probe[:, 1]), dtype=np.float64)
        if np.isfinite(floor).all():
            floors.append((under.buffer(0.05), float(floor[0])))

    profile = deck_profile(deck, level, ground_at, wet=wet, others=others)

    def top_at(xy):
        return profile(xy[:, 0], xy[:, 1]) + lift

    def under_at(xy, top):
        g = np.asarray(ground_at(xy[:, 0], xy[:, 1]), dtype=np.float64)
        z = np.where(np.isfinite(g), g - 0.3, level - 3.0)
        if arches:
            s = xy @ span
            for a0, a1 in arches:
                mid, half = 0.5 * (a0 + a1), max(0.5 * (a1 - a0), 1e-6)
                inside = (s >= a0) & (s <= a1)
                curve = spring + (crown - spring) * np.sqrt(np.clip(1.0 - ((s - mid) / half) ** 2, 0.0, 1.0))
                z = np.where(inside, curve, z)
            for p0, p1 in landings:
                z = np.where((s > p0) & (s < p1), spring, z)
        elif not over.is_empty:
            # A beam bridge: a slab over the water.
            wet_here = shapely.contains_xy(over.buffer(0.05), xy[:, 0], xy[:, 1])
            z = np.where(wet_here, crown if crown_nap is not None else level - ARCH_CROWN_M, z)
        for area, floor in floors:
            inside = shapely.contains_xy(area, xy[:, 0], xy[:, 1])
            z = np.where(inside, np.fmax(z, floor + PASSAGE_HEIGHT_M), z)
        return np.fmin(z, top - 0.3)

    tops, bottoms, sides = [], [], []
    # A cut at every arch's end too, or the strip across one runs from the
    # foot of the curve to partway up it and the arch lands on a slope.
    ends = [e for pair in arches + landings for e in pair if d0 < e < d1]
    cuts = np.unique(np.concatenate([np.arange(d0, d1, STRIP_M), [d1], ends]))
    c0, c1 = float(c_all.min()) - 1.0, float(c_all.max()) + 1.0
    boundary = deck.boundary
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 1e-6:
            continue
        strip = shapely.Polygon([span * a + across * c0, span * b + across * c0,
                                 span * b + across * c1, span * a + across * c1])
        piece = _polygonal(deck.intersection(strip))
        for part in getattr(piece, "geoms", [piece]):
            if part.is_empty or part.area < 1e-4:
                continue
            part = shapely.orient_polygons(part)
            flat, tris = _earcut_polygon(part)
            if not len(tris):
                continue
            top = top_at(flat)
            bottom = under_at(flat, top)
            tops.append(np.dstack([flat[tris], top[tris][:, :, None]]))
            bottoms.append(np.dstack([flat[tris][:, [0, 2, 1]], bottom[tris][:, [0, 2, 1], None]]))
            # The sides: this strip's edges that are the deck's own outline.
            for ring in [part.exterior, *part.interiors]:
                pts = np.asarray(ring.coords)[:, :2]
                mids = 0.5 * (pts[:-1] + pts[1:])
                on_outline = shapely.distance(boundary, shapely.points(mids)) < 1e-4
                if not on_outline.any():
                    continue
                pa, pb = pts[:-1][on_outline], pts[1:][on_outline]
                ta, tb = top_at(pa), top_at(pb)
                ba, bb = under_at(pa, ta), under_at(pb, tb)
                low_a = np.column_stack([pa, ba])
                low_b = np.column_stack([pb, bb])
                hi_a = np.column_stack([pa, ta])
                hi_b = np.column_stack([pb, tb])
                sides.append(np.stack([low_a, low_b, hi_b], axis=1))
                sides.append(np.stack([low_a, hi_b, hi_a], axis=1))
    out = []
    # Brick where there is an arch, and on a beam bridge unless the register
    # says the bridge is not masonry or it opens (`arch` False): concrete.
    brick = bool(arches) or arch
    if tops:
        out.append((np.concatenate(tops), KIND_DECK))
    if bottoms:
        out.append((np.concatenate(bottoms), KIND_ARCH if arches else (
            KIND_BRIDGE_SIDE if brick else KIND_DECK
        )))
    if sides:
        out.append((np.concatenate(sides), KIND_BRIDGE_SIDE if brick else KIND_DECK))
    return out


def deck_corner_heights(flat, level: float, terrain, lift: float) -> np.ndarray:
    """A deck's height at each corner: its own level, or the ground if higher.

    One height for the whole part, except where the ground rises through it. A
    BGT bridge part is often a whole approach, and in dike country the ground
    climbs to meet the deck at the abutment -- so a single flat level leaves the
    last stretch buried, which put a fifth of all deck geometry under the
    terrain over a 2 km area near Dordrecht.

    Held up per corner rather than moved as a whole. Levelling the part to its
    highest ground would take a bridge over a dike and stand it on stilts; this
    way the span stays flat and only the ends lift, which is what an abutment
    looks like anyway.
    """
    flat = np.asarray(flat, dtype=np.float64)
    if not len(flat):
        return np.zeros((0, 3, 1))
    ground = np.asarray(
        terrain.sample(flat[:, :, 0].ravel(), flat[:, :, 1].ravel()), dtype=np.float64
    ).reshape(len(flat), 3, 1)
    return np.maximum(np.full((len(flat), 3, 1), float(level)), ground) + float(lift)


def _oriented(ring: np.ndarray, ccw: bool) -> np.ndarray:
    """An open ring (first point not repeated), wound the way asked."""
    points = np.asarray(ring, dtype=np.float64)[:, :2]
    if len(points) > 1 and np.allclose(points[0], points[-1], rtol=0.0, atol=1e-6):
        points = points[:-1]
    if len(points) < 3:
        return points
    x, y = points[:, 0], points[:, 1]
    area2 = float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
    return points if (area2 > 0) == ccw else points[::-1]


def _facing_up(triangles: np.ndarray) -> np.ndarray:
    """The same triangles, every one wound counter-clockwise from above."""
    triangles = np.array(triangles, dtype=np.float64)
    if not len(triangles):
        return triangles
    a, b, c = triangles[:, 0, :2], triangles[:, 1, :2], triangles[:, 2, :2]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    flip = area2 < 0
    triangles[flip] = triangles[flip][:, ::-1]
    return triangles


def wall_strip(points: np.ndarray, top, bottom, keep=None, closed: bool = True) -> np.ndarray:
    """Vertical faces along a line of points, from `top` down to `bottom`.

    Like `extrude_ring`, but any edge can be left out (`keep[i]` is the edge
    from point i to the next) and the line need not close. Each face looks to
    the right of the direction the points run in, which for a ring wound
    counter-clockwise is outwards.
    """
    points = np.asarray(points, dtype=np.float64)[:, :2]
    n = len(points)
    top = np.full(n, float(top)) if np.isscalar(top) else np.asarray(top, dtype=np.float64)
    bottom = np.full(n, float(bottom)) if np.isscalar(bottom) else np.asarray(bottom, dtype=np.float64)
    edges = n if closed else n - 1
    if edges < 1:
        return np.zeros((0, 3, 3))
    keep = np.ones(edges, dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    i = np.flatnonzero(keep[:edges])
    j = (i + 1) % n
    # Zero-length edges make no face.
    real = np.hypot(*(points[j] - points[i]).T) > 1e-6
    i, j = i[real], j[real]
    if not len(i):
        return np.zeros((0, 3, 3))
    lower_i = np.column_stack([points[i], bottom[i]])
    lower_j = np.column_stack([points[j], bottom[j]])
    upper_i = np.column_stack([points[i], top[i]])
    upper_j = np.column_stack([points[j], top[j]])
    first = np.stack([lower_i, lower_j, upper_j], axis=1)
    second = np.stack([lower_i, upper_j, upper_i], axis=1)
    return np.concatenate([first, second])


def deck_slab(
    rings: list[np.ndarray],
    flat: np.ndarray,
    top_at,
    thickness: float,
    *,
    shared_edge=None,
) -> np.ndarray:
    """A deck as a slab: its top, its underside `thickness` lower, and the
    sides between them round the outline.

    It used to be the top alone, a sheet of paper over the canal: from the
    water, from the quay and from a car driving under a viaduct a bridge is
    mostly its edge and its underside. `top_at(x, y)` gives the top at any
    corner, so the underside follows a deck that is held up at its ends where
    the ground rises through it (`deck_corner_heights`).

    `shared_edge(points, outward)` says, per outline edge, whether another
    deck carries on level beyond it. A BGT bridge comes in several parts --
    one per carriageway, one per span -- and a side face between two of them
    at the same height is a wall inside the bridge nobody can see.
    """
    flat = np.asarray(flat, dtype=np.float64)
    if not len(flat):
        return np.zeros((0, 3, 3))
    corners = flat.reshape(-1, 2)
    top_z = np.asarray(top_at(corners[:, 0], corners[:, 1]), dtype=np.float64).reshape(-1, 3, 1)
    top = _facing_up(np.dstack([flat, top_z]))
    if thickness <= 0:
        return top
    under = top.copy()
    under[:, :, 2] -= float(thickness)
    # Wound the other way, so the underside looks down.
    under = under[:, ::-1]

    sides = []
    for index, ring in enumerate(rings):
        # Outline anticlockwise and holes clockwise, so every side looks away
        # from the deck.
        points = _oriented(ring, ccw=index == 0)
        if len(points) < 3:
            continue
        z = np.asarray(top_at(points[:, 0], points[:, 1]), dtype=np.float64)
        keep = None
        if shared_edge is not None:
            step = np.roll(points, -1, axis=0) - points
            length = np.hypot(step[:, 0], step[:, 1])
            outward = np.column_stack([step[:, 1], -step[:, 0]]) / np.maximum(length, 1e-9)[:, None]
            middle = points + 0.5 * step
            keep = ~np.asarray(shared_edge(middle, outward, 0.5 * (z + np.roll(z, -1))), dtype=bool)
        sides.append(wall_strip(points, z, z - float(thickness), keep))
    return np.concatenate([top, under, *sides]) if sides else np.concatenate([top, under])


# A point this close to a deck's outline is on the deck, for what stands on it.
DECK_EDGE_M = 0.6


def _bridge_kind(properties: dict) -> tuple[int | None, int]:
    """What one BGT bridge part is -- a deck, a pier, or nothing built --
    and its level. A part with no type is a deck where it is above the
    ground (`UNTYPED`)."""
    try:
        level = int(properties.get("relatieve_hoogteligging") or 0)
    except (TypeError, ValueError):
        level = 0
    part_type = str(properties.get("type_overbruggingsdeel") or "").strip().lower()
    if part_type in DECK_TYPES:
        return KIND_DECK, level
    if part_type in PIER_TYPES:
        return KIND_PIER, level
    if part_type in UNTYPED and level >= 1:
        return KIND_DECK, level
    return None, level


@dataclass
class DeckPlan:
    """Every bridge part in an area, and the top of every deck (`plan_decks`).

    Worked out once and used twice: by what stands on a deck (`at`), stages
    before the bridges are built, and by the bridges themselves. They used to
    read the survey each for itself, and agreed only as long as both did the
    same sum.
    """

    parts: list[StructurePart] = field(default_factory=list)
    summary: str = ""
    lift: float = 0.05
    # Decks built whole, one level each and a hump over water (`deck_profile`):
    # ``id(part)`` to its level, and to its top without the lift.
    levels: dict = field(default_factory=dict)
    profiles: dict = field(default_factory=dict)
    # Decks over land, built in pieces (`raised.RaisedPlan`), and which parts.
    raised: object = None
    land: set = field(default_factory=set)
    # Decks under a building's roof, not built at all; and their outline.
    left_out: set = field(default_factory=set)
    left_out_area: object = None
    measured: int = 0
    guessed: int = 0
    _whole: list = field(default_factory=list)
    _tree: object = None

    def _seal(self) -> None:
        import shapely

        self._whole = []
        for part in self.parts:
            if id(part) in self.profiles:
                polygon = _rings_polygon(part.rings)
                if not polygon.is_empty:
                    self._whole.append((polygon, self.profiles[id(part)]))
        self._tree = (
            shapely.STRtree(np.array([p for p, _ in self._whole], dtype=object))
            if self._whole else None
        )

    def whole_top(self, x, y, reach: float = 0.0):
        """The top of the decks built whole, without the lift; NaN off them."""
        import shapely

        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        out = np.full(x.shape, np.nan)
        if self._tree is None or not x.size:
            return out
        points = shapely.points(x, y)
        # A parapet runs along the deck's very edge, and a wall is swept on
        # both its faces: read only inside the outline, one face stood on the
        # deck and the other on the canal bed, a comb of teeth down to the
        # water. Close to the edge is on it.
        if reach > 0:
            hit_point, hit_deck = self._tree.query(points, predicate="dwithin", distance=reach)
        else:
            hit_point, hit_deck = self._tree.query(points, predicate="within")
        if len(hit_point):
            # Each deck's own top, held up where the ground rises through it
            # as the deck is; the highest where two decks meet.
            seen = np.full(len(hit_point), np.nan)
            for deck in np.unique(hit_deck):
                mine = hit_deck == deck
                seen[mine] = self._whole[int(deck)][1](x[hit_point[mine]], y[hit_point[mine]])
            np.fmax.at(out, hit_point, seen)
        return out

    def at(self, x, y, reach: float = DECK_EDGE_M):
        """The top of whatever deck is at each point, lift and all; NaN off
        every deck. `reach`: how far outside the outline still counts as on
        the deck. A parapet wants the edge; a tree wants to be inside (0)."""
        out = self.whole_top(x, y, reach)
        if self.raised is not None and len(self.raised):
            out = np.fmax(out, self.raised.top(x, y, reach))
        return out + self.lift


def _bridge_parts(bbox: BBox, fetch_kwargs: dict) -> tuple[list[StructurePart], str]:
    """The BGT's decks and piers, clipped to the area; and the fetch's stats."""
    features, stats = fetch_current(
        "overbruggingsdeel", bbox, class_field="type_overbruggingsdeel", **fetch_kwargs,
    )
    parts = []
    for feature in features:
        properties = feature.get("properties") or {}
        kind, level = _bridge_kind(properties)
        if kind is None:
            continue
        movable = str(properties.get("overbrugging_is_beweegbaar") or "").lower() == "true"
        for group in polygon_rings(feature.get("geometry")):
            clipped = [clip_ring_to_bbox(ring, bbox) for ring in group]
            clipped = [r for r in clipped if len(r) >= 3]
            if clipped:
                parts.append(StructurePart(clipped, kind, level, movable))
    return parts, stats.summary() if stats is not None else ""


def _roof_outlines(buildings, near) -> list:
    """The buildings' roofs seen from above, those over `near` only: one
    outline per building, from its roof's triangles."""
    import shapely

    out = []
    if buildings is None or near is None or near.is_empty:
        return out
    shapely.prepare(near)
    for building in getattr(buildings, "buildings", None) or ():
        roof = np.asarray(getattr(building, "roof_tris", []), dtype=np.float64)
        if roof.ndim != 3 or not len(roof):
            continue
        x0, y0 = roof[:, :, 0].min(), roof[:, :, 1].min()
        x1, y1 = roof[:, :, 0].max(), roof[:, :, 1].max()
        if not near.intersects(shapely.box(x0, y0, x1, y1)):
            continue
        triangles = shapely.polygons(roof[:, :, :2])
        triangles = triangles[shapely.area(triangles) > 1e-6]
        if len(triangles):
            out.append(shapely.union_all(triangles))
    return out


def _raised_parts(bbox: BBox, fetch_kwargs: dict) -> list:
    """What the BGT draws above the ground that is walked or driven on:
    ``(outline, functie)``, clipped to the area."""
    import shapely

    area = shapely.box(*bbox.as_list())
    out = []
    for collection, class_field in RAISED_COLLECTIONS:
        try:
            features, _ = fetch_current(collection, bbox, class_field=class_field, **fetch_kwargs)
        except Exception as exc:  # noqa: BLE001 - the decks are then built bare
            LOG.warning("could not read BGT %s for the decks: %s", collection, exc)
            continue
        for feature in features:
            properties = feature.get("properties") or {}
            try:
                level = int(properties.get("relatieve_hoogteligging") or 0)
            except (TypeError, ValueError):
                level = 0
            if level < 1:
                continue
            for group in polygon_rings(feature.get("geometry")):
                rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in group if len(r) >= 4]
                if not rings:
                    continue
                outline = shapely.make_valid(shapely.Polygon(rings[0], rings[1:])).intersection(area)
                if not outline.is_empty and outline.area > 0:
                    out.append((outline, str(properties.get("functie") or "")))
    return out


def _awnings(bbox: BBox, fetch_kwargs: dict) -> list:
    """The BGT's awnings and canopies, as outlines (`SHELTER_TYPES`)."""
    import shapely

    from .barriers import feature_type

    out = []
    for collection, wanted in SHELTER_TYPES.items():
        try:
            features, _ = fetch_current(collection, bbox, class_field="plus_type", **fetch_kwargs)
        except Exception as exc:  # noqa: BLE001 - the survey is then read under them
            LOG.warning("could not read BGT %s for the decks: %s", collection, exc)
            continue
        for feature in features:
            if feature_type(feature.get("properties") or {}).lower() not in wanted:
                continue
            for group in polygon_rings(feature.get("geometry")):
                rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in group if len(r) >= 4]
                if rings:
                    outline = shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))
                    if not outline.is_empty:
                        out.append(outline)
    return out


def plan_decks(
    bbox: BBox, *, structures_cfg: dict, terrain, dsm_sampler, water=None, buildings=None,
    parts: list[StructurePart] | None = None, summary: str = "",
) -> DeckPlan:
    """Every bridge part in the area and the top of every deck.

    A deck over water is one level, read off the surface model at a low
    percentile (`deck_height`), with a hump down to the streets at its ends
    (`deck_profile`): as it was. A deck over land is planned in pieces, a
    plane for each road, path and square the BGT draws on it (`raised`), and
    its flights of steps are cut into treads.

    `buildings` says where the roofs are. Under an awning, a canopy or a roof
    the surface model saw that and not the deck, so nothing is read there;
    and what a building's roof covers is the building's, not a deck's: cut
    out of a deck over land, and a deck over water with `ROOFED_SHARE` of it
    under roofs is not built (`left_out`).

    `structures.deck_planes` false builds every deck whole, as before.
    """
    import shapely

    from .raised import Shelter, plan_raised

    plan = DeckPlan(lift=float(structures_cfg.get("deck_lift_m", 0.05)), summary=summary)
    fetch_kwargs = _fetch_kwargs(structures_cfg)
    if parts is None:
        parts, plan.summary = _bridge_parts(bbox, fetch_kwargs)
    plan.parts = parts
    decks = [p for p in parts if p.kind == KIND_DECK]
    if terrain is None or not decks:
        return plan

    surface = getattr(terrain, "surface", None) or terrain.sample
    wet, _ = _wet(water)
    clearance = float(structures_cfg.get("fallback_clearance_m", 5.0))
    outlines = {id(part): _rings_polygon(part.rings) for part in decks}
    every_deck = _deck_union(p.rings for p in decks)

    planes = bool(structures_cfg.get("deck_planes", True)) and dsm_sampler is not None
    roofs = Shelter()
    if planes or buildings is not None:
        near = shapely.union_all(np.array(
            [o for o in outlines.values() if not o.is_empty], dtype=object,
        )).buffer(5.0)
        roofs = Shelter(_roof_outlines(buildings, near))

    def over_water(outline) -> bool:
        return wet is not None and outline.intersection(wet).area > 1.0

    def guess(part) -> float:
        # Nothing measured it. The ordinal level is all that is left, and a
        # Dutch road bridge clears what it crosses by about five metres.
        # Measured from the highest ground the part covers, not from its
        # centre: a deck spanning a slope would otherwise be guessed from the
        # middle and buried at the upper end.
        corners = _triangulate(part.rings).reshape(-1, 2)
        under = np.asarray(terrain.sample(corners[:, 0], corners[:, 1]), dtype=np.float64)
        return float(np.nanmax(under)) + clearance * max(part.level, 1)

    land = []
    for part in decks:
        outline = outlines[id(part)]
        if outline.is_empty or not len(_triangulate(part.rings)):
            continue
        if planes and part.level >= 1 and not over_water(outline):
            land.append(part)
            continue
        if len(roofs) and roofs.share_of(outline) >= ROOFED_SHARE:
            plan.left_out.add(id(part))
            continue
        corners = _triangulate(part.rings).reshape(-1, 2)
        under = np.asarray(terrain.sample(corners[:, 0], corners[:, 1]), dtype=np.float64)
        level = None
        if dsm_sampler is not None:
            level = deck_height(part.rings, dsm_sampler, ground=float(np.median(under)))
        if level is None:
            level = guess(part)
            plan.guessed += 1
        else:
            plan.measured += 1
        plan.levels[id(part)] = level
        # Its top, a hump from the streets at its ends to its level.
        plan.profiles[id(part)] = deck_profile(outline, level, surface, wet=wet, others=every_deck)
    if plan.left_out:
        plan.left_out_area = shapely.union_all(np.array(
            [outlines[key] for key in plan.left_out], dtype=object,
        ))

    if land:
        plan.land = {id(part) for part in land}
        whole = [outlines[key] for key in plan.profiles] + [outlines[key] for key in plan.left_out]
        whole = shapely.union_all(np.array(whole, dtype=object)) if whole else None
        shelter = Shelter([*roofs.parts, *_awnings(bbox, fetch_kwargs)])

        def clear(outline):
            # Not what a deck built whole carries, nor what a roof covers.
            if whole is not None:
                outline = outline.difference(whole)
            cut = roofs.cut_from(outline)
            if cut is outline:
                return outline
            # A roof's outline and a deck's are two surveys of one wall: what
            # is left along it, a strip a step wide, is their difference.
            wide = [
                p for p in shapely.get_parts(cut)
                if p.geom_type == "Polygon" and not p.buffer(-ROOF_EDGE_M).is_empty
            ]
            return shapely.union_all(np.array(wide, dtype=object)) if wide else shapely.Polygon()

        land_outlines = [outlines[id(part)] for part in land]
        land_tree = shapely.STRtree(np.array(land_outlines, dtype=object))
        as_a_whole: dict[int, float | None] = {}

        def fallback(outline, last: bool):
            """A piece nothing read: its deck's reading as a whole, in the
            open air; and with `last` the old guess."""
            hits = land_tree.query(outline, predicate="intersects")
            if not len(hits):
                return None
            index = int(max(hits, key=lambda i: outline.intersection(land_outlines[int(i)]).area))
            part = land[index]
            if last:
                return guess(part), "guess"
            if index not in as_a_whole:
                points = _inside_points(part.rings)
                level = None
                if len(points):
                    points = points[~shelter.hides(land_outlines[index], points[:, 0], points[:, 1])]
                if len(points) >= 12:
                    seen = np.asarray(dsm_sampler(points[:, 0], points[:, 1]), dtype=np.float64)
                    seen = seen[np.isfinite(seen) & (seen > MIN_DECK_NAP) & (seen < MAX_DECK_NAP)]
                    if len(seen) >= 12:
                        level = float(np.percentile(seen, DECK_PERCENTILE))
                as_a_whole[index] = level
            level = as_a_whole[index]
            return None if level is None else (level, "part")

        plan.raised = plan_raised(
            [clear(outline) for outline in land_outlines],
            [(clear(outline), functie) for outline, functie in _raised_parts(bbox, fetch_kwargs)],
            ground_at=surface, dsm_at=dsm_sampler, shelter=shelter, fallback=fallback,
        )
        plan.measured += len(land)
        plan.guessed += int(plan.raised.counts.get("guessed", 0))
    plan._seal()
    return plan


def deck_outlines(bbox: BBox, *, structures_cfg: dict, water=None) -> list:
    """Every bridge deck over water, as ``(polygon, along)``: its outline and
    the direction the water runs under it, for the ground under it.

    The survey does not see under a bridge: the bare earth there is drawn in
    from the streets at either end, a ridge at street height across the
    canal, and the ground built on it put the wharf four metres up under
    every bridge and a spike out of the canal's bed. Under a deck the ground
    is what it is either side of the bridge, along the water.
    """
    import shapely

    from .terrain_mesh import _polygonal

    fetch_kwargs = dict(
        page_limit=int(structures_cfg.get("page_limit", 1000)),
        timeout=float(structures_cfg.get("timeout_s", 180)),
        max_retries=int(structures_cfg.get("max_retries", 4)),
        max_pages=int(structures_cfg.get("max_pages", 200)),
    )
    try:
        features, _ = fetch_current(
            "overbruggingsdeel", bbox, class_field="type_overbruggingsdeel", **fetch_kwargs
        )
    except Exception as exc:  # noqa: BLE001 - the ground stays as surveyed
        LOG.warning("could not read BGT bridge decks: %s", exc)
        return []
    wet, _ = _wet(water)
    if wet is None:
        return []
    out = []
    for feature in features:
        kind, level = _bridge_kind(feature.get("properties") or {})
        if kind != KIND_DECK or level < 1:
            continue
        for group in polygon_rings(feature.get("geometry")):
            rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in group if len(r) >= 4]
            if not rings:
                continue
            deck = _polygonal(shapely.make_valid(shapely.Polygon(rings[0], rings[1:])))
            if deck.is_empty:
                continue
            span, over = _span_axis(deck, wet)
            if over.is_empty:
                continue
            out.append((deck, np.array([span[1], -span[0]])))
    return out


def fill_approaches(terrain, decks, *, water=None, reach_m: float = APPROACH_REACH_M,
                    side_m: float = APPROACH_SIDE_M) -> int:
    """The streets up to each canal bridge, filled from the street side.

    The bare-earth survey has no ground on a bridge's ramps: AHN files them
    with the bridge. At the Maliebaan the hole ran 3 to 5 m up the street
    past either end of the deck, and the terrain filled it the way it fills
    any hole, by averaging in from all round, the canal bed included: the
    street sank 2 m into the canal in its last few metres, and the bridge
    stood on a step above it.

    So past each end of a deck over water (`decks`, `deck_outlines`), up to
    `reach_m` out along its span and `side_m` either side, each grid node
    the survey has no reading at takes the survey's height at the first
    point further out along the span where it has one: the street. Nodes on
    water or under a deck are left alone, but for the first grid step and a
    half past the street: the ground between two nodes is read off both, and
    with the node across the deck's end at the canal's bed the street still
    sloped half a metre to a metre down to the deck's edge, where the water
    polygon begins. That node is the abutment, at the street's height, and
    the ground drops to the water under the bridge, out of sight. Sets
    `terrain.heights` and `terrain.measured` in place, before anything is
    built on them, and returns how many nodes it set.
    """
    import shapely
    from shapely import affinity

    survey = _survey_of(terrain)
    if survey is None or not decks:
        return 0
    wet, _ = _wet(water)
    blocked = shapely.union_all(np.array([d for d, _ in decks], dtype=object))
    xs = np.asarray(terrain.xs, dtype=np.float64)
    ys = np.asarray(terrain.ys, dtype=np.float64)
    grids = [terrain.heights]
    if terrain.measured is not None and terrain.measured is not terrain.heights:
        grids.append(terrain.measured)
    step = float(xs[1] - xs[0])
    lip_m = 1.5 * step
    steps = np.arange(0.5, reach_m + lip_m + 0.5 * step + 1e-9, 0.5)
    changed = 0
    for deck, along in decks:
        along = np.asarray(along, dtype=np.float64)
        span = np.array([-along[1], along[0]])
        middle = np.asarray(deck.centroid.coords)[0]
        for sign in (1.0, -1.0):
            out = sign * span
            # The deck swept out along its span, and a little either side:
            # the street it lands on, on this side of the water only.
            swept = shapely.union_all([
                deck, affinity.translate(deck, *(out * reach_m)),
            ]).convex_hull.buffer(side_m)
            zone = swept
            for away in (blocked, wet):
                if away is not None and not away.is_empty:
                    zone = zone.difference(away)
            if zone.is_empty:
                continue
            # And the nodes a grid step and a half past it, across the
            # deck's end: the abutment.
            zone = zone.buffer(lip_m).intersection(swept)
            x0, y0, x1, y1 = zone.bounds
            cols = np.flatnonzero((xs >= x0) & (xs <= x1))
            rows = np.flatnonzero((ys >= y0) & (ys <= y1))
            if not len(cols) or not len(rows):
                continue
            cc, rr = np.meshgrid(cols, rows)
            cc, rr = cc.ravel(), rr.ravel()
            px, py = xs[cc], ys[rr]
            keep = shapely.contains_xy(zone, px, py)
            keep &= (np.column_stack([px, py]) - middle) @ out > 0
            if keep.any():
                keep[keep] = ~np.isfinite(np.asarray(survey(px[keep], py[keep]), dtype=np.float64))
            if not keep.any():
                continue
            cc, rr, px, py = cc[keep], rr[keep], px[keep], py[keep]
            # Out along the span from each, every half metre.
            rx = px[:, None] + out[0] * steps[None, :]
            ry = py[:, None] + out[1] * steps[None, :]
            seen = np.asarray(survey(rx.ravel(), ry.ravel()), dtype=np.float64).reshape(rx.shape)
            if wet is not None:
                seen[shapely.contains_xy(wet, rx, ry)] = np.nan
            found = np.isfinite(seen)
            hit = found.any(axis=1)
            if not hit.any():
                continue
            first = np.argmax(found, axis=1)
            value = seen[np.arange(len(seen)), first]
            for grid in grids:
                grid[rr[hit], cc[hit]] = value[hit]
            changed += int(hit.sum())
    return changed


def _land_decks(bbox: BBox, fetch_kwargs: dict, wet) -> tuple[list, list]:
    """The outline of every deck over land: above the ground, and with no
    more than a square metre of water under it (as `plan_decks` sorts them);
    and of every other deck."""
    import shapely

    from .terrain_mesh import _polygonal

    features, _ = fetch_current(
        "overbruggingsdeel", bbox, class_field="type_overbruggingsdeel", **fetch_kwargs,
    )
    land, other = [], []
    for feature in features:
        kind, level = _bridge_kind(feature.get("properties") or {})
        if kind != KIND_DECK:
            continue
        for group in polygon_rings(feature.get("geometry")):
            rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in group if len(r) >= 4]
            if not rings:
                continue
            deck = _polygonal(shapely.make_valid(shapely.Polygon(rings[0], rings[1:])))
            if deck.is_empty:
                continue
            if level < 1 or (wet is not None and deck.intersection(wet).area > 1.0):
                other.append(deck)
            else:
                land.append(deck)
    return land, other


def _ground_parts(bbox: BBox, fetch_kwargs: dict, near) -> tuple[list, list]:
    """The roads, paths, verges and planting the BGT draws that reach `near`,
    one polygon each: those at ground level, and those above it."""
    import shapely

    from .terrain_mesh import _polygonal

    out, raised = [], []
    for collection in GROUND_COLLECTIONS:
        try:
            features, _ = fetch_current(collection, bbox, **fetch_kwargs)
        except Exception as exc:  # noqa: BLE001 - the rest fill from round about
            LOG.warning("could not read BGT %s for the ground under the decks: %s", collection, exc)
            continue
        for feature in features:
            properties = feature.get("properties") or {}
            try:
                level = int(properties.get("relatieve_hoogteligging") or 0)
            except (TypeError, ValueError):
                level = 0
            if level < 0:
                continue
            for group in polygon_rings(feature.get("geometry")):
                rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in group if len(r) >= 4]
                if not rings:
                    continue
                polygon = _polygonal(shapely.make_valid(shapely.Polygon(rings[0], rings[1:])))
                if not polygon.is_empty and polygon.intersects(near):
                    (out if level == 0 else raised).append(polygon)
    return out, raised


def _neighbour_mean(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean of each cell's finite neighbours, eight round, and how many."""
    h, w = values.shape
    padded = np.pad(values, 1, mode="constant", constant_values=np.nan)
    stack = np.stack([
        padded[1 + dr:h + 1 + dr, 1 + dc:w + 1 + dc]
        for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc
    ])
    finite = np.isfinite(stack)
    count = finite.sum(axis=0)
    total = np.where(finite, stack, 0.0).sum(axis=0)
    return total / np.maximum(count, 1), count


def _fill_from(values: np.ndarray, todo: np.ndarray, domain: np.ndarray,
               passes: int = UNDER_EASE_PASSES) -> np.ndarray:
    """`values` at the cells `todo`, from the other cells of `domain` only:
    grown in a cell a pass from what is known, then eased, the known cells
    held, so the fill slopes from one side to the other rather than meeting
    in a seam. Cells it cannot reach stay NaN. A new array."""
    out = np.where(domain & ~todo, values, np.nan)
    for _ in range(values.shape[0] + values.shape[1]):
        missing = todo & domain & ~np.isfinite(out)
        if not missing.any():
            break
        mean, count = _neighbour_mean(out)
        grow = missing & (count > 0)
        if not grow.any():
            break
        out[grow] = mean[grow]
    filled = todo & domain & np.isfinite(out)
    for _ in range(passes if filled.any() else 0):
        mean, count = _neighbour_mean(out)
        out[filled & (count > 0)] = mean[filled & (count > 0)]
    return out


def fill_under_decks(terrain, bbox: BBox, *, structures_cfg: dict, water=None,
                     dsm_at=None) -> dict:
    """The ground under every deck over land at the height of what runs under it.

    The bare-earth survey sees no ground under a viaduct, and where the deck is
    wide and open it reads the deck itself as the ground: on the squares over
    Utrecht Centraal's bus station four readings in five under the decks were
    the deck's top, at 10.3 m. The grid filled the rest from all round, which
    is the railway's embankment at both ends: the road through the underpass
    under the track ran into a bank 5 m up, and the square stood on a mound.

    So every grid node under a deck over land (`_land_decks`) is read again.
    It keeps the survey's reading only where that is ground: more than
    `UNDER_SEEN_M` under the surface model (`dsm_at`) there, and as far under
    the deck the survey read nearby, which a tree or a roof on the deck is not.
    Every other node takes the height of the road, path or verge the BGT lays
    at ground level there (`GROUND_COLLECTIONS`), from that part's own ground
    beside the deck, eased so it slopes from one side to the other; what no
    part covers or reaches is filled from round about, the filled roads
    included. Without `dsm_at` only the nodes the survey saw nothing at are.

    Sets `terrain.heights` and `terrain.measured` in place, before anything is
    built on them, and returns what it did.
    """
    import shapely

    from .elevation import _fill_holes
    from .terrain_mesh import _polygonal

    stats = {"decks": 0, "nodes_under_decks": 0, "kept_as_ground": 0,
             "read_the_deck": 0, "from_the_ground_beside": 0, "from_round_about": 0}
    survey = _survey_of(terrain)
    if survey is None:
        return stats
    fetch_kwargs = _fetch_kwargs(structures_cfg)
    wet, _ = _wet(water)
    try:
        decks, over_water = _land_decks(bbox, fetch_kwargs, wet)
    except Exception as exc:  # noqa: BLE001 - the ground stays as surveyed
        LOG.warning("could not read BGT bridge decks for the ground under them: %s", exc)
        return stats
    # Where the BGT draws a road or a square above the ground over one at it,
    # that is a deck as well, a bridge part or not: the square over the bus
    # station west of Utrecht Centraal is half bridge parts, half not.
    at_ground, raised = _ground_parts(bbox, fetch_kwargs, shapely.box(*bbox.as_list()))
    crossings = []
    if raised and at_ground:
        tree = shapely.STRtree(np.array(at_ground, dtype=object))
        for part in raised:
            hits = tree.query(part, predicate="intersects")
            if not len(hits):
                continue
            cross = part.intersection(shapely.union_all(np.array(
                [at_ground[int(i)] for i in hits], dtype=object,
            )))
            cross = _polygonal(cross)
            if not cross.is_empty and cross.area > 1.0:
                crossings.append(cross)
    if not decks and not crossings:
        return stats
    stats["decks"] = len(decks)
    stats["crossings"] = len(crossings)
    under = shapely.union_all(np.array([*decks, *crossings], dtype=object))
    # What else is above the ground is no ground to fill from: a raised
    # square on a building's roof, a deck over the water.
    lifted = (
        shapely.union_all(np.array([*raised, *over_water], dtype=object)).difference(under)
        if raised or over_water else shapely.Polygon()
    )

    xs = np.asarray(terrain.xs, dtype=np.float64)
    ys = np.asarray(terrain.ys, dtype=np.float64)
    step = float(xs[1] - xs[0]) if len(xs) > 1 else 1.0
    # A window round the decks, wide enough to reach the ground beside them.
    x0, y0, x1, y1 = under.bounds
    pad = UNDER_REACH_M + 2.0 * step
    cols = np.flatnonzero((xs >= x0 - pad) & (xs <= x1 + pad))
    rows = np.flatnonzero((ys >= y0 - pad) & (ys <= y1 + pad))
    if not len(cols) or not len(rows):
        return stats
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    gx, gy = np.meshgrid(xs[c0:c1], ys[r0:r1])
    inside = shapely.contains_xy(under, gx, gy)
    if not inside.any():
        return stats
    stats["nodes_under_decks"] = int(inside.sum())

    # What the survey read under the decks, and which of it is ground.
    px, py = gx[inside], gy[inside]
    z = np.asarray(survey(px, py), dtype=np.float64)
    ground = np.isfinite(z)
    if dsm_at is not None:
        top = np.asarray(dsm_at(px, py), dtype=np.float64)
        deck_read = ground & ~(top - z >= UNDER_SEEN_M)
        ground &= ~deck_read
        stats["read_the_deck"] = int(deck_read.sum())
        if deck_read.any() and ground.any():
            seen = np.flatnonzero(ground)
            tree = shapely.STRtree(shapely.points(px[deck_read], py[deck_read]))
            near, hit = tree.query_nearest(
                shapely.points(px[seen], py[seen]), max_distance=UNDER_NEAR_M,
            )
            deck_z = np.full(len(seen), -np.inf)
            np.maximum.at(deck_z, near, z[deck_read][hit])
            ground[seen[np.isfinite(deck_z) & (deck_z - z[seen] < UNDER_SEEN_M)]] = False
    stats["kept_as_ground"] = int(ground.sum())

    measured = terrain.measured if terrain.measured is not None else terrain.heights
    window = np.asarray(measured[r0:r1, c0:c1], dtype=np.float64).copy()
    # A node the survey saw ground at takes its reading: the grid's node is the
    # mean of the pixels round it, and at a deck's edge some are the deck.
    kept = np.zeros(inside.shape, dtype=bool)
    kept[inside] = ground
    # (Both in the grid's row order: `z` is `inside`'s nodes, `ground` of them.)
    window[kept] = np.fmin(window[kept], z[ground])
    todo = inside & ~kept
    # Filled through, never from nor written: beside the decks, what the
    # survey saw nothing at -- the grid there is a fill of its own, and under
    # the roof of the hall it had filled the ground at the deck's 10.3 m --
    # and the ground under a raised square that is no deck.
    unsure = ~inside & ~np.isfinite(np.asarray(survey(gx, gy), dtype=np.float64))
    if not lifted.is_empty:
        unsure |= ~inside & shapely.contains_xy(lifted, gx, gy)

    # From each road, path or verge's own ground beside the deck.
    reach = under.buffer(UNDER_REACH_M)
    for part in at_ground:
        if not part.intersects(under):
            continue
        part = part.intersection(reach)
        if part.is_empty:
            continue
        bx0, by0, bx1, by1 = part.bounds
        pc = np.flatnonzero((xs[c0:c1] >= bx0) & (xs[c0:c1] <= bx1))
        pr = np.flatnonzero((ys[r0:r1] >= by0) & (ys[r0:r1] <= by1))
        if not len(pc) or not len(pr):
            continue
        sub = (slice(pr[0], pr[-1] + 1), slice(pc[0], pc[-1] + 1))
        domain = shapely.contains_xy(part, gx[sub], gy[sub])
        want = todo[sub] & domain
        if not want.any() or not (domain & ~todo[sub] & ~unsure[sub]).any():
            continue
        filled = _fill_from(window[sub], want | (unsure[sub] & domain), domain)
        got = want & np.isfinite(filled)
        window[sub][got] = filled[got]
        todo[sub][got] = False
        stats["from_the_ground_beside"] += int(got.sum())

    # The rest from round about: under a building, between two parts. From
    # the ground the BGT lays at ground level and what is done under the
    # decks only: a building's roof is no ground, and the square on the roof
    # of the bus station, which the survey reads as ground, put a ridge 10 m
    # up under the deck beside it.
    if todo.any():
        level = shapely.union_all(np.array(at_ground, dtype=object)) if at_ground else None
        seed = inside & ~todo
        if level is not None:
            seed |= ~inside & ~unsure & shapely.contains_xy(level, gx, gy)
        if seed.any():
            filled, _ = _fill_holes(np.where(seed, window, np.nan))
            window[todo] = filled[todo]
            stats["from_round_about"] = int(todo.sum())

    changed = inside & (np.abs(window - measured[r0:r1, c0:c1]) > 1e-4)
    grids = {id(terrain.heights): terrain.heights, id(measured): measured}
    for grid in grids.values():
        view = grid[r0:r1, c0:c1]
        view[changed] = window[changed].astype(grid.dtype)
    stats["nodes_changed"] = int(changed.sum())
    LOG.info(
        "ground under %d decks over land: %d grid nodes, %d kept as surveyed, %d where "
        "the survey read the deck; %d set from the ground beside, %d from round about",
        stats["decks"], stats["nodes_under_decks"], stats["kept_as_ground"],
        stats["read_the_deck"], stats["from_the_ground_beside"], stats["from_round_about"],
    )
    return stats


def deck_surface(bbox: BBox, *, structures_cfg: dict, terrain, dsm_sampler, water=None,
                 buildings=None):
    """The top of every bridge deck, as a function of position: `f(x, y)`
    gives the deck's surface where a deck is and NaN everywhere else.

    For the stages built before the bridges that have something standing on
    one. A parapet on a canal bridge is a BGT wall up at the deck's level, and
    stood on the ground under it -- in the layered style the canal bed -- it
    was a wall five metres tall closing the canal under every bridge in
    Amsterdam. The heights are the ones `build_structures` builds the decks
    at: both read them off one `DeckPlan` (`plan_decks`), whose `at` this is.
    """
    try:
        return plan_decks(
            bbox, structures_cfg=structures_cfg, terrain=terrain, dsm_sampler=dsm_sampler,
            water=water, buildings=buildings,
        ).at
    except Exception as exc:  # noqa: BLE001 - the barriers stay on the ground
        LOG.warning("could not read BGT bridge decks: %s", exc)
        return lambda x, y, reach=DECK_EDGE_M: np.full(np.shape(np.atleast_1d(x)), np.nan)


def build_structures(
    bbox: BBox,
    work_dir: Path,
    *,
    structures_cfg: dict,
    terrain=None,
    dsm_sampler=None,
    ground_at=None,
    water=None,
    waterworks=None,
    tunnels=None,
    buildings=None,
    decks: DeckPlan | None = None,
) -> StructureSet:
    """Fetch bridge and tunnel parts and build them into geometry.

    `decks`, a `DeckPlan` from `plan_decks`, is used as it is: the stages
    before this one stood their parapets and trees on it. None plans the
    decks here, the same way, with `buildings` for the roofs over them.

    `tunnels`, a TunnelPlan from `plan_area_tunnels`, is used as it is rather
    than planned again: the layered ground is built round the mouths, so it
    needs them first.

    `waterworks`, the water boards' register (`waterworks.fetch_waterworks`),
    gives a bridge over water its real underside and opening, and says which
    are masonry and get an arch.

    `water`, the WaterBody list, puts railings along the sides of every deck
    that are over water and not already walled by a BGT barrier
    (`structures.railings`).

    `ground_at(x, y)`, the ground as built where that differs from the survey
    -- the layered style cuts a canal's bed below its water -- is what a pier
    stands on, so it reaches down into the water rather than stopping above it.
    """
    result = StructureSet()
    result.bbox = tuple(bbox.as_list())
    fetch_kwargs = _fetch_kwargs(structures_cfg)

    want_bridges = bool(structures_cfg.get("bridges", True))
    want_tunnels = bool(structures_cfg.get("tunnels", True))

    plan = None
    if want_bridges:
        plan = decks
        if plan is None:
            plan = plan_decks(
                bbox, structures_cfg=structures_cfg, terrain=terrain, dsm_sampler=dsm_sampler,
                water=water, buildings=buildings,
            )
        result.stats_by_collection["overbruggingsdeel"] = plan.summary
        result.parts.extend(plan.parts)

    tunnel_polygons = []
    if want_tunnels:
        parts, tunnel_polygons, stats = _tunnel_parts(bbox, fetch_kwargs)
        result.stats_by_collection["tunneldeel"] = stats.summary()
        result.parts.extend(parts)

    if tunnels is not None:
        # Planned already, before the ground was built round their mouths.
        result.tunnels = tunnels
    elif want_tunnels and terrain is not None:
        # With no tunnel part there may still be a ramp into a car park.
        result.tunnels = _plan_tunnels(
            bbox, tunnel_polygons, terrain, structures_cfg, fetch_kwargs, water=water,
        )

    if (not result.parts and not waterworks and not len(result.tunnels)) or terrain is None:
        if not result.parts and not len(result.tunnels):
            LOG.info("no bridges or tunnels in this area")
        return result

    railing_cover = None
    if water and bool(structures_cfg.get("railings", True)):
        railing_cover = _railing_cover(bbox, water, fetch_kwargs)
    _build_geometry(
        result, terrain, dsm_sampler, structures_cfg, ground_at=ground_at,
        railing_cover=railing_cover, water=water, waterworks=waterworks, plan=plan,
    )
    return result


def _fetch_kwargs(structures_cfg: dict) -> dict:
    return dict(
        page_limit=int(structures_cfg.get("page_limit", 1000)),
        timeout=float(structures_cfg.get("timeout_s", 180)),
        max_retries=int(structures_cfg.get("max_retries", 4)),
        max_pages=int(structures_cfg.get("max_pages", 200)),
    )


def _tunnel_parts(bbox: BBox, fetch_kwargs: dict):
    """The BGT's tunnel parts: as StructureParts clipped to the area, as one
    shapely polygon each, whole, and the fetch's stats."""
    import shapely

    parts, polygons = [], []
    features, stats = fetch_current("tunneldeel", bbox, class_field=None, **fetch_kwargs)
    for feature in features:
        properties = feature.get("properties") or {}
        try:
            level = int(properties.get("relatieve_hoogteligging") or 0)
        except (TypeError, ValueError):
            level = -1
        for group in polygon_rings(feature.get("geometry")):
            clipped = [clip_ring_to_bbox(ring, bbox) for ring in group]
            clipped = [r for r in clipped if len(r) >= 3]
            if clipped:
                parts.append(StructurePart(clipped, KIND_TUNNEL_ROAD, level))
            # Whole, not clipped: where the area cuts a tunnel is not one of
            # its mouths.
            outer = np.asarray(group[0], dtype=np.float64)[:, :2]
            if len(outer) >= 4:
                polygon = shapely.make_valid(shapely.Polygon(
                    outer, [np.asarray(r, dtype=np.float64)[:, :2] for r in group[1:] if len(r) >= 4]
                ))
                if not polygon.is_empty:
                    polygons.append(polygon)
    return parts, polygons, stats


def plan_area_tunnels(bbox: BBox, structures_cfg: dict, terrain, water=None):
    """Every tunnel in the area, its mouths and its floor, ahead of the rest
    of the structures (`build_structures`, `tunnels`).

    The layered ground is cut away behind each mouth as it is built, so the
    mouths have to be known first. All this reads is the survey, the water
    and the BGT, which are all in by then; the ground as built does not come
    into it (`TerrainResult.sample` is the survey's grid).
    """
    from .tunnels import TunnelPlan

    if terrain is None or not bool(structures_cfg.get("tunnels", True)):
        return TunnelPlan()
    fetch_kwargs = _fetch_kwargs(structures_cfg)
    _, polygons, _ = _tunnel_parts(bbox, fetch_kwargs)
    # With no tunnel part at all there may still be a ramp into a car park.
    return _plan_tunnels(bbox, polygons, terrain, structures_cfg, fetch_kwargs, water=water)


def lift_area_tunnels(terrain, plan, water=None) -> dict:
    """The terrain grid over each tunnel up to what stands on it, before the
    ground is built (`tunnels.lift_over_tunnels`); in place."""
    from .tunnels import lift_over_tunnels

    wet, _ = _wet(water)
    return lift_over_tunnels(terrain, plan, survey=_survey_of(terrain), wet=wet)


def _wet(water):
    """The water as one shapely geometry, and `f(point)` for its level there."""
    import shapely

    polygons, levels = [], []
    for body in water or ():
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in body.rings]
        rings = [r for r in rings if len(r) >= 4]
        if not rings:
            continue
        valid = shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))
        for part in shapely.get_parts(valid):
            if part.geom_type == "Polygon":
                polygons.append(part)
                levels.append(float(body.level_nap))
    if not polygons:
        return None, lambda geometry: None
    tree = shapely.STRtree(np.array(polygons, dtype=object))

    def level_under(geometry):
        hits = tree.query(geometry, predicate="intersects")
        if not len(hits):
            return None
        return float(np.median([levels[i] for i in hits]))

    return shapely.union_all(np.array(polygons, dtype=object)), level_under


def _survey_of(terrain):
    """The raw terrain model under a TerrainResult, NaN where it saw nothing."""
    path = getattr(terrain, "geotiff_path", None)
    if path is None or not Path(path).is_file():
        return None
    from .elevation import raster_sampler

    return raster_sampler(Path(path))


def _plan_tunnels(bbox: BBox, polygons, terrain, structures_cfg: dict, fetch_kwargs: dict,
                  water=None):
    """Each tunnel's mouths and floor (`tunnels.plan_tunnels`).

    What runs through a tunnel decides how high and how steep it is, and
    what lies in front of a mouth is a road, a path or a track: both come
    from the BGT parts the surface stage has already read, from the cache.
    A road below ground that no tunnel part covers is a ramp into a car park
    (`structures.car_park_ramps`): a tunnel of its own, where it has a mouth.
    """
    import shapely

    from .rails import PROFILES, RAIL_FUNCTIONS
    from .tunnels import WATER_DEPTH_M, plan_tunnels, track_beds

    below, at_ground, tracks, on_ballast, ramps = [], [], [], [], []
    want_ramps = bool(structures_cfg.get("car_park_ramps", True))
    for collection in ("wegdeel", "ondersteunendwegdeel"):
        try:
            features, _ = fetch_current(collection, bbox, class_field="functie", **fetch_kwargs)
        except Exception as exc:  # noqa: BLE001 - a tunnel without them is a road tunnel
            LOG.warning("could not read BGT %s for the tunnels: %s", collection, exc)
            continue
        for feature in features:
            properties = feature.get("properties") or {}
            try:
                level = int(properties.get("relatieve_hoogteligging") or 0)
            except (TypeError, ValueError):
                level = 0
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
    try:
        features, _ = fetch_current("spoor", bbox, class_field="functie", **fetch_kwargs)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("could not read BGT spoor for the tunnels: %s", exc)
        features = []
    for feature in features:
        properties = feature.get("properties") or {}
        try:
            level = int(properties.get("relatieve_hoogteligging") or 0)
        except (TypeError, ValueError):
            level = 0
        geometry = feature.get("geometry") or {}
        if geometry.get("type") != "LineString":
            continue
        line = shapely.LineString(np.asarray(geometry.get("coordinates"), dtype=np.float64)[:, :2])
        function = str(properties.get("functie") or "")
        if level < 0:
            tracks.append((line, function))
        elif level == 0:
            # A track bed in front of a mouth is as good as a road.
            at_ground.append(line.buffer(1.5))
            # And one over a tunnel is on a deck, which the tunnel is under.
            kind = RAIL_FUNCTIONS.get(function.strip().lower())
            if kind is not None and PROFILES[kind].ballast_half_width > 0.0:
                on_ballast.append((line, PROFILES[kind].ballast_half_width))
    if on_ballast and polygons:
        outline = shapely.union_all(np.array(list(polygons), dtype=object))
        on_ballast = [(line, half) for line, half in on_ballast if shapely.dwithin(outline, line, half)]
    survey = _survey_of(terrain)

    return plan_tunnels(
        polygons,
        ground=terrain.sample,
        survey=survey,
        area=shapely.box(*bbox.as_list()),
        water=water or (),
        roads=below,
        tracks=tracks,
        surface_roads=at_ground,
        water_depth_m=float(structures_cfg.get("tunnel_water_depth_m", WATER_DEPTH_M)),
        beds=track_beds(on_ballast, survey),
        ramps=ramps,
    )


def _railing_cover(bbox: BBox, water, fetch_kwargs: dict):
    """The wet area, and the area a BGT barrier already guards, for railings."""
    import shapely

    from .railings import guarded_area

    polygons = []
    for body in water:
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in body.rings]
        rings = [r for r in rings if len(r) >= 4]
        if rings:
            valid = shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))
            polygons.extend(p for p in shapely.get_parts(valid) if p.geom_type == "Polygon")
    if not polygons:
        return None
    wet = shapely.union_all(np.array(polygons, dtype=object))
    return wet, guarded_area(bbox, fetch_current, fetch_kwargs)


def _rings_polygon(rings):
    """One part's rings as a valid shapely polygon; empty for a degenerate one."""
    import shapely

    outer = np.asarray(rings[0], dtype=np.float64)[:, :2]
    holes = [np.asarray(r, dtype=np.float64)[:, :2] for r in rings[1:] if len(r) >= 4]
    if len(outer) < 4:
        return shapely.Polygon()
    return shapely.make_valid(shapely.Polygon(outer, holes))


def _deck_union(groups):
    """Every deck as one geometry, or None: what a deck's end may lead onto."""
    import shapely

    polygons = [p for p in (_rings_polygon(rings) for rings in groups) if not p.is_empty]
    if not polygons:
        return None
    union = shapely.union_all(np.array(polygons, dtype=object))
    shapely.prepare(union)
    return union


def _deck_railings(rings, top, lift: float, cover, add) -> float:
    """Railings along a deck's sides over water; returns their length."""
    import shapely

    from .railings import open_runs, railing

    wet, guarded = cover
    outline = np.asarray(rings[0], dtype=np.float64)[:, :2]
    if len(outline) < 4:
        return 0.0
    # A hair inside the outline, so the railing stands on the deck's edge
    # rather than over the water beside it.
    deck = shapely.make_valid(shapely.Polygon(outline))
    inner = deck.buffer(-0.1, join_style="mitre")
    if inner.is_empty:
        return 0.0
    total = 0.0
    for ring in shapely.get_parts(shapely.get_exterior_ring(shapely.get_parts(inner))):
        for run in open_runs(ring, wet, guarded):
            # On the deck's top, hump and all (`deck_profile`): a post every
            # metre or so, not a chord from end to end under the crown.
            points = shapely.get_coordinates(shapely.segmentize(run, 1.0))
            base = np.asarray(top(points[:, 0], points[:, 1]), dtype=np.float64) + lift
            add(railing(points, base), KIND_RAILING)
            total += run.length
    return total


# Brick over the top of an arch, at its thinnest.
MIN_CROWN_M = 0.35


def _slices(polygon, axis: np.ndarray, centre: np.ndarray, cuts) -> list:
    """`polygon` cut into strips at distances `cuts` along `axis`."""
    import shapely

    across = np.array([-axis[1], axis[0]])
    coords = shapely.get_coordinates(polygon)
    along = (coords - centre) @ axis
    low, high = float(along.min()), float(along.max())
    edges = [low, *[c for c in sorted(cuts) if low + 1e-6 < c < high - 1e-6], high]
    far = float(np.ptp(coords, axis=0).max()) + 10.0
    pieces = []
    for a, b in zip(edges[:-1], edges[1:]):
        strip = shapely.Polygon([
            centre + axis * a - across * far, centre + axis * b - across * far,
            centre + axis * b + across * far, centre + axis * a + across * far,
        ])
        for piece in shapely.get_parts(polygon.intersection(strip)):
            if piece.geom_type == "Polygon" and piece.area > 1e-4:
                pieces.append(piece)
    return pieces


def _match_water_bridge(polygon, bridges, reach: float = 2.0):
    """The water board's bridge standing on this deck, if any."""
    import shapely

    best = None
    for bridge in bridges or []:
        point = shapely.Point(*bridge.xy)
        distance = polygon.distance(point)
        if distance <= reach and (best is None or distance < best[0]):
            best = (distance, bridge)
    return best[1] if best is not None else None


def _bridge_record(outline, level, water_nap, register, made, movable) -> dict:
    """One bridge over water for waterworks.json: its deck, the water, and
    the room under it, from the register where it has the bridge."""
    inside = outline.representative_point()
    bottom = min(float(t[:, :, 2].min()) for t, kind in made if kind in (KIND_ARCH, KIND_DECK))
    under = [t for t, kind in made if kind == KIND_ARCH]
    crown = max(float(t[:, :, 2].max()) for t in under) if under else bottom
    record = {
        "rd": [round(float(inside.x), 3), round(float(inside.y), 3)],
        "deck_nap": round(float(level), 2),
        "water_nap": None if water_nap is None else round(float(water_nap), 2),
        "movable": bool(movable),
        "arched": any(kind == KIND_ARCH for _, kind in made),
        "crown_nap": round(crown, 2),
        "clearance_m": None if water_nap is None else round(crown - float(water_nap), 2),
        "source": "water board" if register is not None else "estimated",
    }
    if register is not None:
        record.update({
            "code": register.code, "material": register.material, "type": register.kind,
            "manager": register.manager,
        })
    return record


def _build_geometry(
    result: StructureSet, terrain, dsm_sampler, structures_cfg: dict, *, ground_at=None,
    railing_cover=None, water=None, waterworks=None, plan: DeckPlan | None = None,
) -> None:
    """Give every part a height and turn it into triangles.

    The decks' heights are `plan`'s (`plan_decks`); None plans them here.
    """
    import shapely
    tris: list[np.ndarray] = []
    kinds: list[np.ndarray] = []

    def add(triangles: np.ndarray, kind: int) -> None:
        if len(triangles):
            tris.append(triangles)
            kinds.append(np.full(len(triangles), kind, dtype=np.int32))

    lift = float(structures_cfg.get("deck_lift_m", 0.05))
    thickness = max(float(structures_cfg.get("deck_thickness_m", DECK_THICKNESS_M)), 0.0)
    bodies = bool(structures_cfg.get("bridge_bodies", True))
    # The water for every deck's hump (`deck_profile`), bodies or not, so a
    # slab deck has the top `deck_surface` gives what stands on it.
    wet, level_under = _wet(water)
    surface = getattr(terrain, "surface", None) or terrain.sample
    bridge_parts_in = [p for p in result.parts if p.kind in (KIND_DECK, KIND_PIER)]
    if plan is None and bridge_parts_in:
        # The area, or with none given the parts' own extent: it is only where
        # the BGT is read for what stands on a deck over land.
        if result.bbox is not None:
            area = BBox(*result.bbox)
        else:
            corners = np.concatenate([np.asarray(r)[:, :2] for p in bridge_parts_in for r in p.rings])
            area = BBox(*corners.min(axis=0), *corners.max(axis=0))
        plan = plan_decks(
            area, structures_cfg=structures_cfg, terrain=terrain,
            dsm_sampler=dsm_sampler, water=water, parts=bridge_parts_in,
        )
    if plan is None:
        plan = DeckPlan(lift=lift)
    decks = [
        shapely.make_valid(shapely.Polygon(np.asarray(p.rings[0])[:, :2]))
        for p in result.parts if p.kind == KIND_DECK and p.level >= 1
    ]
    deck_area = shapely.union_all(np.array(decks, dtype=object)) if decks else None
    every_deck = _deck_union(p.rings for p in result.parts if p.kind == KIND_DECK)
    # A tunnel part under a deck is a passage under the bridge, a wharf going
    # through its abutment: no road tunnel eighteen metres deep.
    passages = []
    if bodies and deck_area is not None:
        for p in result.parts:
            if p.kind != KIND_TUNNEL_ROAD:
                continue
            outline = shapely.make_valid(shapely.Polygon(np.asarray(p.rings[0])[:, :2]))
            if outline.intersection(deck_area).area > 0.3 * max(outline.area, 1e-9):
                passages.append(outline)
                p.kind = -1  # built by the bridge over it
    result.counts["wharf_passages"] = len(passages)
    arched = 0
    piers = [
        shapely.make_valid(shapely.Polygon(np.asarray(p.rings[0])[:, :2]))
        for p in result.parts if p.kind == KIND_PIER
    ] if bodies else []
    arched_decks = []
    # The water boards' bridges, matched to a deck for its clearance.
    water_bridges = getattr(waterworks, "bridges", None) or []

    # ---- bridges ---------------------------------------------------------
    # The decks built whole: one level each, a hump over water.
    profiles = plan.profiles

    def shared_edge(points, outward, z):
        """True where another deck lies just beyond an edge, its top level
        with this one's: a side face there is a wall inside the bridge."""
        probe = np.asarray(points, dtype=np.float64) + 0.3 * np.asarray(outward, dtype=np.float64)
        beyond = np.asarray(plan.at(probe[:, 0], probe[:, 1], reach=0.0), dtype=np.float64)
        with np.errstate(invalid="ignore"):
            return np.abs(beyond - np.asarray(z, dtype=np.float64)) <= 0.05

    # Decks first: a pier under an arch is built in the arch's brick.
    for part in result.parts:
        if part.kind != KIND_DECK or id(part) not in profiles:
            continue
        flat = _triangulate(part.rings)
        if not len(flat):
            continue
        level = plan.levels[id(part)]
        # One height for the whole part, except where the ground rises
        # through it. A BGT bridge part is often a whole approach, and in
        # dike country the ground climbs to meet the deck at the abutment:
        # a single flat level then leaves the last stretch buried, which is
        # what put a fifth of the deck geometry under the terrain over a
        # 2 km area near Dordrecht. Held up per corner rather than moved as
        # a whole, so the span itself stays flat and only the ends lift --
        # which is what an abutment looks like anyway.
        # A canal bridge is a body, arched over its water; a deck over dry
        # ground stays a slab, so what passes under a viaduct stays open.
        made = []
        outline = None
        if bodies and part.level >= 1 and wet is not None:
            outline = shapely.make_valid(shapely.Polygon(np.asarray(part.rings[0])[:, :2]))
        if outline is not None and outline.intersects(wet):
            water_nap = level_under(outline)
            register = _match_water_bridge(outline, water_bridges)
            soffit = getattr(register, "soffit_nap", None)
            may_arch = not part.movable and (register is None or register.masonry)
            made = bridge_body(
                part.rings, level, ground_at=surface, wet=wet,
                water_level=water_nap, passages=passages, piers=piers, lift=lift,
                crown_nap=soffit, arch=may_arch, others=every_deck,
            )
            if made:
                result.bridges.append(_bridge_record(
                    outline, level, water_nap, register, made, part.movable,
                ))
        if made:
            for triangles, kind in made:
                add(triangles, kind)
            if any(kind == KIND_ARCH for _, kind in made):
                arched += 1
                arched_decks.append(outline)
        else:
            def top_at(x, y, profile=profiles[id(part)]):
                return profile(x, y) + lift

            add(deck_slab(part.rings, flat, top_at, thickness, shared_edge=shared_edge), KIND_DECK)
        result.deck_levels.append((flat.reshape(-1, 2), level))
        if railing_cover is not None:
            metres = _deck_railings(part.rings, profiles[id(part)], lift, railing_cover, add)
            result.counts["railing_m"] = round(result.counts.get("railing_m", 0.0) + metres, 1)

    # The decks over land, in pieces: a plane each, and the steps between.
    if plan.raised is not None and len(plan.raised):
        names = {"deck": KIND_DECK, "stairs": KIND_STAIRS}
        for triangles, name in plan.raised.geometry(thickness, lift, beyond=plan.whole_top):
            add(triangles, names[name])
        for piece in plan.raised.built:
            if piece.flight is None:
                result.deck_levels.append((
                    np.asarray(piece.polygon.exterior.coords)[:, :2], float(piece.c),
                ))
        for key, value in plan.raised.stats().items():
            result.counts[f"deck_pieces_{key}" if key != "pieces" else "deck_pieces"] = value
    if plan.left_out:
        result.counts["decks_under_a_roof_left_out"] = len(plan.left_out)

    for part in result.parts:
        if part.kind != KIND_PIER:
            continue
        # A pier runs from the deck's underside down to whatever it stands
        # on, a hand's breadth into the slab so no seam shows; under a
        # brick arch it is brick, the arches landing on it. The deck is the
        # one over it as planned, not what the survey sees over the pier:
        # at Utrecht Centraal that is the station's roof, and the piers
        # under the hall stood 34 m tall through it.
        outline = shapely.make_valid(shapely.Polygon(np.asarray(part.rings[0])[:, :2]))
        ring = np.asarray(part.rings[0], dtype=np.float64)[:, :2]
        middle = np.asarray(outline.representative_point().coords)
        probe = np.vstack([ring, middle])
        above = np.asarray(plan.at(probe[:, 0], probe[:, 1], reach=PIER_REACH_M), dtype=np.float64)
        if np.isfinite(above).any():
            top = float(np.nanmedian(above)) - thickness + 0.05
        elif plan.left_out_area is not None and plan.left_out_area.intersects(outline):
            # The deck is a building's (`ROOFED_SHARE`), and so is what holds it up.
            result.counts["piers_under_a_roof_left_out"] = (
                result.counts.get("piers_under_a_roof_left_out", 0) + 1
            )
            continue
        elif plan.raised is not None or plan.left_out:
            # Decks were planned and none is over this pier: nothing to hold up.
            result.counts["piers_under_no_deck"] = result.counts.get("piers_under_no_deck", 0) + 1
            continue
        else:
            flat = _triangulate(part.rings)
            if not len(flat):
                continue
            corners = flat.reshape(-1, 2)
            under = np.asarray(terrain.sample(corners[:, 0], corners[:, 1]))
            level = None
            if dsm_sampler is not None:
                level = deck_height(part.rings, dsm_sampler, ground=float(np.median(under)))
            if level is None:
                level = float(under.max()) + float(
                    structures_cfg.get("fallback_clearance_m", 5.0)
                ) * max(part.level, 1)
            top = level + lift - thickness + 0.05
        kind = KIND_PIER
        if arched_decks and any(outline.intersects(deck) for deck in arched_decks):
            kind = KIND_BRIDGE_SIDE
            result.counts["piers_under_arches"] = result.counts.get("piers_under_arches", 0) + 1
        for ring in part.rings:
            base = np.asarray(terrain.sample(ring[:, 0], ring[:, 1]), dtype=np.float64)
            if ground_at is not None:
                built = np.asarray(ground_at(ring[:, 0], ring[:, 1]), dtype=np.float64)
                base = np.where(np.isfinite(built), np.fmin(base, built), base)
            add(extrude_ring(ring, top, np.minimum(base, top - 0.5)), kind)
    if thickness > 0:
        result.counts["deck_thickness_m"] = round(thickness, 2)

    measured, guessed = plan.measured, plan.guessed
    result.counts["decks_measured_from_dsm"] = measured
    result.counts["decks_without_a_reading"] = guessed
    result.counts["bridge_bodies"] = arched

    # ---- locks and weirs --------------------------------------------------
    if waterworks is not None and water and bool(structures_cfg.get("locks_and_weirs", True)):
        from .waterworks import lock_geometry, water_geometry, water_level_at, weir_geometry

        wet_all = wet if wet is not None else water_geometry(water)

        def levels(xy):
            return water_level_at(water, xy)

        def ground(x, y):
            built = ground_at(x, y) if ground_at is not None else None
            surveyed = np.asarray(terrain.sample(x, y), dtype=np.float64)
            return surveyed if built is None else np.fmax(surveyed, np.asarray(built, dtype=np.float64))

        if wet_all is not None:
            kinds_of = {"gate": KIND_LOCK_GATE, "beam": KIND_LOCK_BEAM, "weir": KIND_WEIR}
            for lock in waterworks.locks:
                try:
                    pieces, record = lock_geometry(lock, wet_all, levels, ground)
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("could not build lock %s: %s", lock.name, exc)
                    continue
                for triangles, name in pieces:
                    add(triangles, kinds_of[name])
                if record is not None:
                    result.locks.append(record)
            for weir in waterworks.weirs:
                try:
                    pieces, record = weir_geometry(weir, wet_all, levels)
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("could not build a weir: %s", exc)
                    continue
                for triangles, name in pieces:
                    add(triangles, kinds_of[name])
                if record is not None:
                    result.weirs.append(record)
        result.counts["locks"] = len(result.locks)
        result.counts["weirs"] = len(result.weirs)

    # ---- tunnels ---------------------------------------------------------
    tunnel_parts = [p for p in result.parts if p.kind == KIND_TUNNEL_ROAD]
    if len(result.tunnels):
        import shapely

        from .tunnels import top_reader, tunnel_geometry

        area = shapely.box(*result.bbox) if result.bbox is not None else None
        top = top_reader(terrain.sample, _survey_of(terrain))
        tube = bool(structures_cfg.get("tunnel_walls", True))
        # Where the ground was cut away behind the mouths rather than bent,
        # the road in front is the ground's own: no apron over it.
        apron = not getattr(result.tunnels, "ground_cut", False)
        for tunnel in result.tunnels.tunnels:
            built = tunnel_geometry(tunnel, area=area, top=top, apron=apron)
            add(built.floor, KIND_TUNNEL_ROAD)
            if tube:
                add(built.tube, KIND_TUNNEL_WALL)
        result.counts["tunnel_parts"] = len(tunnel_parts)
        result.counts["tunnels"] = len(result.tunnels)
        result.counts["tunnel_portals"] = sum(len(t.portals) for t in result.tunnels.tunnels)

    if tris:
        result.tris = np.concatenate(tris)
        result.tri_kind = np.concatenate(kinds)
    if result.bridges:
        result.counts["bridges_over_water"] = len(result.bridges)
        result.counts["arched_bridges"] = sum(1 for b in result.bridges if b.get("arched"))
        result.counts["bridges_from_water_board"] = sum(
            1 for b in result.bridges if b.get("source") == "water board"
        )

    LOG.info(
        "structures: %d decks (%d measured from the surface model, %d without "
        "a reading), %d piers, %d tunnel parts, %d triangles",
        result.count_of(KIND_DECK),
        measured,
        guessed,
        result.count_of(KIND_PIER),
        len(tunnel_parts),
        len(result.tris),
    )


def write_bridge_list(
    structures: StructureSet, geo, out_dir: Path, filename: str = "waterworks.json"
) -> Path:
    """Every bridge over water, with the room a boat has under it, and the
    locks and weirs.

    `clearance_m` is from the water's surface to the underside at its highest:
    the water board's figure where it has one, the deck less its thickness
    where it does not, which `source` says.
    """
    import json

    def local(records):
        out = []
        for record in records:
            x, y = geo.rd_to_local(record["rd"][0], record["rd"][1])
            out.append({**record, "local": {"x": round(float(x), 3), "z": round(float(y), 3)}})
        return out

    payload = {
        "crs": "EPSG:28992",
        "note": (
            "local.x / local.z are metres in the model frame. Heights are NAP; "
            "subtract metadata.ground_z_offset_nap for local Y. clearance_m is "
            "crown_nap less water_nap."
        ),
        "source": "BGT overbruggingsdeel, water board register (IMWA) via PDOK",
        "bridges": local(structures.bridges),
        "locks": local(structures.locks),
        "weirs": local(structures.weirs),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    LOG.info(
        "wrote %s (%d bridges, %d locks, %d weirs)",
        path, len(structures.bridges), len(structures.locks), len(structures.weirs),
    )
    return path


def save_structures(structures: StructureSet, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, tris=structures.tris, tri_kind=structures.tri_kind
    )
    LOG.info("wrote %s (%d triangles)", path, len(structures.tris))
    return path


__all__ = [
    "KIND_ARCH",
    "KIND_BRIDGE_SIDE",
    "KIND_DECK",
    "KIND_LOCK_BEAM",
    "KIND_LOCK_GATE",
    "KIND_WEIR",
    "bridge_body",
    "write_bridge_list",
    "deck_corner_heights",
    "deck_outlines",
    "KIND_NAMES",
    "KIND_PIER",
    "KIND_RAILING",
    "KIND_STAIRS",
    "KIND_TUNNEL_ROAD",
    "KIND_TUNNEL_WALL",
    "DeckPlan",
    "fill_under_decks",
    "plan_decks",
    "MAX_DECK_NAP",
    "MIN_DECK_NAP",
    "StructurePart",
    "StructureSet",
    "build_structures",
    "plan_area_tunnels",
    "deck_height",
    "deck_surface",
    "extrude_ring",
    "save_structures",
]
