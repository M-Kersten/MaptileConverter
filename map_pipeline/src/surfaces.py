"""Ground surfaces: water bodies and land cover, from the BGT.

Water is the reason this module exists. Lidar does not reflect off water, so the
AHN DTM is 73% empty over a canal against 47% on land, and the few returns that
do come back scatter over several metres. The gap filler then interpolates from
the banks inward, which turns every canal into a bulge with random lumps in it.
The fix is to stop guessing: take the water outlines from the BGT, work out one
level per body, sink the bed below it and lay a flat surface on top.

Land cover comes from the same three BGT terrain collections. It gives each part
of the ground a class, which the aerial photo cannot: a photo of grass and a
photo of asphalt are just pixels. The class map is exported for Unity to use.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bgt import polygon_rings, rasterize_rings, ring_area
from .geo import BBox, build_grid_coords

LOG = logging.getLogger(__name__)

# Class ids burned into the land-cover raster. 0 means "no BGT class here",
# which is normal: the BGT does not tile the whole country edge to edge.
CLASS_NONE = 0
CLASS_ROAD = 1
CLASS_GREEN = 2
CLASS_PAVED = 3
CLASS_UNPAVED = 4
CLASS_WATER = 5
# The BGT knows what every road surface is for and what it is made of, and a
# Dutch street is unrecognisable without that: the carriageway is brick as
# often as asphalt, the cycle path beside it is red, and the footpath is grey
# tiles. Collapsing all of it into one "road" class threw away the single most
# characteristic thing about the ground here.
CLASS_ROAD_BRICK = 6
CLASS_CYCLE = 7
CLASS_FOOTPATH = 8
CLASS_PARKING = 9
CLASS_TRANSIT = 10
CLASS_QUAY = 11
# The vertical face of a kerb, and the skirt along the outer edge of the road
# network. Never painted into the land-cover raster: it has no area from above.
CLASS_KERB = 12

CLASS_NAMES = {
    CLASS_NONE: "unclassified",
    CLASS_ROAD: "road_asphalt",
    CLASS_GREEN: "green",
    CLASS_PAVED: "paved",
    CLASS_UNPAVED: "unpaved",
    CLASS_WATER: "water",
    CLASS_ROAD_BRICK: "road_brick",
    CLASS_CYCLE: "cycle_path",
    CLASS_FOOTPATH: "footpath",
    CLASS_PARKING: "parking",
    CLASS_TRANSIT: "transit_lane",
    CLASS_QUAY: "quay",
    CLASS_KERB: "kerb",
}

# BGT `functie` on a wegdeel, mapped to what the surface actually is. Matched
# by substring because the vocabulary is finer than this ("rijbaan lokale weg",
# "rijbaan regionale weg", "voetpad op trap" and so on).
ROAD_FUNCTIONS: tuple[tuple[str, int], ...] = (
    ("parkeervlak", CLASS_PARKING),
    ("fietspad", CLASS_CYCLE),
    ("voetpad", CLASS_FOOTPATH),
    ("voetgangersgebied", CLASS_FOOTPATH),
    ("ov-baan", CLASS_TRANSIT),
    ("spoorbaan", CLASS_TRANSIT),
    ("rijbaan", CLASS_ROAD),
    ("inrit", CLASS_ROAD),
)

# The BGT's words for a carriageway in brick rather than asphalt. Only these
# two classes change with the material; a cycle path is red whatever it is
# made of.
BRICK_WORDS = ("klinker", "sierbestrating", "betonstraatstenen", "tegels")


# Broad surfaces first, the things that sit on top of them last. A parking bay
# is cut out of a carriageway and a footpath runs along its edge, so both have
# to win where the polygons overlap.
PAINT_ORDER: tuple[int, ...] = (
    CLASS_ROAD,
    CLASS_ROAD_BRICK,
    CLASS_TRANSIT,
    CLASS_PARKING,
    CLASS_CYCLE,
    CLASS_FOOTPATH,
)


def _paint_rank(code: int) -> int:
    return PAINT_ORDER.index(code) if code in PAINT_ORDER else -1


def road_class(functie: str, material: str) -> int:
    """Which surface class one BGT road part belongs to."""
    functie = (functie or "").strip().lower()
    material = (material or "").strip().lower()

    code = CLASS_ROAD
    for token, mapped in ROAD_FUNCTIONS:
        if token in functie:
            code = mapped
            break

    # A brick carriageway is the default residential street here, not an
    # exception, so it is worth telling apart from asphalt.
    if code in (CLASS_ROAD, CLASS_PARKING) and any(
        token in material for token in BRICK_WORDS
    ):
        return CLASS_ROAD_BRICK
    return code


@dataclass
class WaterBody:
    """One water polygon with the level its surface sits at."""

    rings: list[np.ndarray]
    level_nap: float
    area_m2: float
    measured: bool  # False when AHN gave nothing usable and banks were used


@dataclass
class RoadPart:
    """One road polygon, kept as geometry rather than only as raster class."""

    rings: list[np.ndarray]
    surface_class: int
    # BGT relatieve_hoogteligging. Above zero the road is on a bridge, and
    # draping it on the terrain drops the carriageway off its own deck.
    level: int = 0


@dataclass
class SurfaceSet:
    water: list[WaterBody] = field(default_factory=list)
    roads: list[RoadPart] = field(default_factory=list)
    class_grid: np.ndarray | None = None  # (n, n) uint8 on the terrain grid
    counts: dict[str, int] = field(default_factory=dict)
    # Every BGT road, verge, island and terrain polygon with the layer it is
    # drawn as (`layered.GroundArea`).
    areas: list = field(default_factory=list)
    # The BGT's quay walls (scheiding kademuur), lines and polygons in RD, for
    # the quay faces (`harbour`).
    quays: list = field(default_factory=list)
    # The BGT's retaining walls on the ground (kunstwerkdeel keermuur), shapely
    # polygons in RD: the walls between a canal street and its wharf.
    walls: list = field(default_factory=list)

    @property
    def water_area_m2(self) -> float:
        return float(sum(body.area_m2 for body in self.water))

    def stats(self) -> dict:
        out: dict = {
            "water_bodies": len(self.water),
            "water_area_m2": round(self.water_area_m2, 1),
            "water_levels_measured": sum(1 for b in self.water if b.measured),
        }
        if self.class_grid is not None:
            total = self.class_grid.size
            out["land_cover_fractions"] = {
                name: round(float((self.class_grid == code).sum()) / total, 4)
                for code, name in CLASS_NAMES.items()
            }
        out.update(self.counts)
        return out


def clip_ring_to_bbox(ring: np.ndarray, bbox: BBox) -> np.ndarray:
    """Clip a polygon ring to the bbox by Sutherland-Hodgman.

    Water polygons come back whole, and a canal can run a long way past the
    area: one Utrecht outline stretched the model 300 m beyond its terrain.
    Buildings are kept whole because cutting one opens it up, but a water
    surface is flat, so trimming it costs nothing and keeps the model bounded.
    The bbox is convex, which is exactly the case this algorithm handles.
    """
    edges = (
        ("x", bbox.xmin, True),
        ("x", bbox.xmax, False),
        ("y", bbox.ymin, True),
        ("y", bbox.ymax, False),
    )
    points = np.asarray(ring, dtype=np.float64)
    # Absolutely: numpy's default relative tolerance is metres in RD.
    if len(points) > 1 and np.allclose(points[0], points[-1], rtol=0.0, atol=1e-6):
        points = points[:-1]

    for axis, limit, keep_greater in edges:
        if len(points) == 0:
            return np.zeros((0, 2))
        index = 0 if axis == "x" else 1

        def inside(point: np.ndarray) -> bool:
            return (
                point[index] >= limit if keep_greater else point[index] <= limit
            )

        output: list[np.ndarray] = []
        for i in range(len(points)):
            current = points[i]
            previous = points[i - 1]
            current_in = inside(current)
            previous_in = inside(previous)

            if current_in != previous_in:
                span = current[index] - previous[index]
                if abs(span) > 1e-12:
                    t = (limit - previous[index]) / span
                    output.append(previous + t * (current - previous))
            if current_in:
                output.append(current)
        points = np.asarray(output) if output else np.zeros((0, 2))

    if len(points) < 3:
        return np.zeros((0, 2))
    return np.vstack([points, points[0]])


def clip_polygon_to_bbox(rings, bbox: BBox) -> list[list[np.ndarray]]:
    """A polygon with its holes, cut to the bbox as a whole: rings per piece.

    Ring by ring is wrong as soon as a hole crosses the edge. Bourtange's moat
    is one polygon round the whole fortress, the fortress its hole; clipped
    one ring at a time the hole and the outline both ran along the bbox edge,
    and the polygon that came out covered the hole: half the fortress was
    carved down to the moat, 3.2 m under its square. Each piece comes back
    as its outline and its holes, closed.
    """
    import shapely

    from .terrain_mesh import _polygonal

    rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in rings]
    rings = [r for r in rings if len(r) >= 3]
    if not rings:
        return []
    outer = rings[0]
    if (
        outer[:, 0].min() >= bbox.xmin and outer[:, 0].max() <= bbox.xmax
        and outer[:, 1].min() >= bbox.ymin and outer[:, 1].max() <= bbox.ymax
    ):
        # Wholly inside: as it was, every hole with it.
        closed = [r if np.allclose(r[0], r[-1], rtol=0.0, atol=1e-6) else np.vstack([r, r[:1]]) for r in rings]
        return [closed]
    try:
        polygon = shapely.make_valid(shapely.Polygon(outer, rings[1:]))
        cut = _polygonal(polygon.intersection(shapely.box(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)))
    except Exception:  # noqa: BLE001 - a broken outline is left out, as a sliver would be
        return []
    out = []
    for part in getattr(cut, "geoms", [cut]):
        if part.is_empty or part.area <= 0.0:
            continue
        out.append(
            [np.asarray(part.exterior.coords)[:, :2]]
            + [np.asarray(r.coords)[:, :2] for r in part.interiors]
        )
    return out


# Returns more than this above the lowest over a water are not the water: a
# moored boat, a barge, a pontoon, a jetty. Lidar barely reflects off water --
# 0 to 3% of a harbour basin has a return at all -- and most of the few it has
# are those. It was a metre, which let the ships in Rotterdam out but kept
# Amsterdam's canal boats in: they lie 0.7 m above the water, and outnumber
# its returns ten to one, so every canal read +0.32 m NAP against a real
# -0.40. The water's own returns lie within a few centimetres of each other;
# at 0.3 m the boats' still lifted the main canals to -0.28, at 0.15 they read
# -0.39 and -0.41, and inland ditches moved 5 cm.
SHIP_CLEARANCE_M = 0.15
# Returns this far below the anchor still count: the water's own spread.
WATER_SPREAD_M = 0.1
# Water polygons this close together are one water, at one level.
WATER_JOIN_M = 1.0
# Over a tunnel under the water the survey may have seen it being built: the
# Maasdeltatunnel's trench, dug dry 10 m down in the river, read as the
# river's surface and set it 9.5 m low, its banks a 10 m wall of stone. The
# returns this near a tunnel are left out; at 10 m the trench's sides still
# pulled the river down to -1.76 m NAP, at this to -0.60.
TUNNEL_PIT_M = 25.0


def _water_samples(rings, raster, bounds, nodata_cutoff, skip=None) -> np.ndarray:
    """The surveyed heights inside one water polygon, but not in `skip`, a
    mask of the raster's cells, if given."""
    mask = rasterize_rings([rings], bounds, raster.shape)
    if skip is not None:
        mask &= ~skip
    samples = raster[mask]
    return samples[np.isfinite(samples) & (samples < nodata_cutoff)]


def _bank_level(rings, raster, bounds, nodata_cutoff) -> float:
    """A level from the banks when the water itself has no returns: just below them."""
    left, bottom, right, top = bounds
    rows, cols = raster.shape
    cell_x = (right - left) / cols
    cell_y = (top - bottom) / rows
    outline = rings[0]
    col = np.clip(((outline[:, 0] - left) / cell_x).astype(int), 0, cols - 1)
    row = np.clip(((top - outline[:, 1]) / cell_y).astype(int), 0, rows - 1)
    bank = raster[row, col]
    bank = bank[np.isfinite(bank) & (bank < nodata_cutoff)]
    if len(bank):
        return float(np.percentile(bank, 25) - 0.4)
    return float("nan")


def surface_level(samples: np.ndarray, min_samples: int = 25) -> float | None:
    """The water surface from the returns over a water, or None with too few.

    The lowest returns are the water; anything more than `SHIP_CLEARANCE_M`
    above them stands on it. Anchored on the 1st percentile, or the fifth
    lowest return where there are few, so one stray low return does not set
    the level -- not the 2nd: over Amsterdam's canals the boats already pull
    that 12 cm up. Where the survey flew a tidal water more than once, each
    flight left its own water peak; this reads the lowest.
    """
    samples = np.asarray(samples, dtype=np.float64)
    samples = np.sort(samples[np.isfinite(samples)])
    if len(samples) < min_samples:
        return None
    anchor = float(samples[max(int(0.01 * len(samples)), 4)])
    near = samples[(samples >= anchor - WATER_SPREAD_M) & (samples <= anchor + SHIP_CLEARANCE_M)]
    return float(np.median(near))


def water_groups(polygons, join_m: float = WATER_JOIN_M) -> np.ndarray:
    """A group number per polygon: those within `join_m` of each other share one.

    The BGT cuts a river or a harbour into polygons wherever its managers'
    plots meet, and those lines mean nothing on the water.
    """
    import shapely

    polygons = np.asarray(polygons, dtype=object)
    parent = np.arange(len(polygons))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if len(polygons):
        tree = shapely.STRtree(polygons)
        a, b = tree.query(polygons, predicate="dwithin", distance=join_m)
        for i, j in zip(a, b):
            ri, rj = root(int(i)), root(int(j))
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    return np.array([root(i) for i in range(len(polygons))])


def water_levels(polygons, samples, bank_levels) -> tuple[np.ndarray, np.ndarray]:
    """One level per connected water, and whether it was measured.

    Each polygon's returns are pooled with those of every polygon it touches,
    and the level read from them all (`surface_level`): over Hoek van Holland
    the polygons of one river read from -0.99 to +3.55 m NAP each, the high
    ones off the ferries moored in them, and the terrain cut below each left a
    4.5 m cliff across the Nieuwe Waterweg. A water with too few returns takes
    the level of its banks; one with neither takes the median of the others,
    rather than being dropped and drawn as land.
    """
    groups = water_groups(polygons)
    levels = np.full(len(polygons), np.nan)
    measured = np.zeros(len(polygons), dtype=bool)
    for g in np.unique(groups):
        members = np.flatnonzero(groups == g)
        pooled = np.concatenate([samples[i] for i in members]) if len(members) else np.zeros(0)
        level = surface_level(pooled)
        if level is not None:
            levels[members] = level
            measured[members] = True
            continue
        banks = np.array([bank_levels[i] for i in members], dtype=np.float64)
        banks = banks[np.isfinite(banks)]
        if len(banks):
            levels[members] = float(np.median(banks))
    known = np.isfinite(levels)
    if known.any() and not known.all():
        levels[~known] = float(np.median(levels[known]))
    return levels, measured


def build_surfaces(
    plan,
    work_dir: Path,
    *,
    surfaces_cfg: dict,
    terrain,
    level_raster=None,
    with_water=None,
) -> SurfaceSet:
    """Read water and land cover from the plan (`plan.Plan`), classify the
    terrain grid, and every road, verge, island and terrain polygon with the
    layer the ground draws it
    as (`SurfaceSet.areas`).

    `level_raster`, the surface model's file, reads the water levels: it has
    the water's own returns, which the bare-earth model filters out, keeping
    mostly the ships. ``with_water(water)`` runs once the water is known (an
    empty list if there is none): the pipeline mends the ground there that
    only the water tells it how to (the streets up to a canal bridge), and the
    ground under the viaducts.
    """
    import rasterio

    from .elevation import NODATA_CUTOFF

    bbox, result = plan.bbox, SurfaceSet()
    n = terrain.n

    with rasterio.open(terrain.geotiff_path) as dataset:
        raster = dataset.read(1).astype(np.float64)
        raster_bounds = (
            dataset.bounds.left,
            dataset.bounds.bottom,
            dataset.bounds.right,
            dataset.bounds.top,
        )

    # ---- water -----------------------------------------------------------
    if bool(surfaces_cfg["water"]):
        features = plan.features("waterdeel")

        import shapely

        # Levels are read before clipping, so a body that mostly lies outside
        # the area still gets its true surface height.
        found = [rings for feature in features for rings in polygon_rings(feature.get("geometry"))]
        found = [rings for rings in found if len(rings) and len(rings[0]) >= 4]
        polygons = [
            shapely.make_valid(shapely.Polygon(rings[0][:, :2], [r[:, :2] for r in rings[1:]]))
            for rings in found
        ]
        polygons, found, piers = _water_under_bridges(polygons, found, plan)
        result.counts["bridge_piers_in_water"] = piers
        polygons, found, twice = _water_once(polygons, found)
        result.counts["water_drawn_twice"] = twice
        level_source, level_bounds = raster, raster_bounds
        if level_raster is not None and Path(level_raster).is_file():
            with rasterio.open(level_raster) as dataset:
                level_source = dataset.read(1).astype(np.float64)
                level_bounds = (
                    dataset.bounds.left, dataset.bounds.bottom,
                    dataset.bounds.right, dataset.bounds.top,
                )
        # Not near a tunnel under it (`TUNNEL_PIT_M`).
        pits = [p.shape.buffer(TUNNEL_PIT_M) for p in plan.parts if p.collection == "tunneldeel"]
        skip = None
        if pits:
            from rasterio.features import geometry_mask
            from rasterio.transform import from_bounds

            skip = ~geometry_mask(
                [shapely.union_all(np.array(pits, dtype=object)).__geo_interface__],
                level_source.shape,
                from_bounds(*level_bounds, level_source.shape[1], level_source.shape[0]),
            )
        samples = [
            _water_samples(rings, level_source, level_bounds, NODATA_CUTOFF, skip)
            for rings in found
        ]
        banks = [_bank_level(rings, raster, raster_bounds, NODATA_CUTOFF) for rings in found]
        levels, measured = water_levels(polygons, samples, banks)
        result.counts["water_connected"] = int(len(np.unique(water_groups(polygons)))) if polygons else 0

        for rings, level, was_measured in zip(found, levels, measured):
            if not np.isfinite(level):
                continue
            for clipped in clip_polygon_to_bbox(rings, bbox):
                area = ring_area(clipped[0]) - sum(ring_area(r) for r in clipped[1:])
                result.water.append(
                    WaterBody(
                        rings=clipped,
                        level_nap=float(level),
                        area_m2=float(max(area, 0.0)),
                        measured=bool(was_measured),
                    )
                )

        if result.water:
            levels = np.array([b.level_nap for b in result.water])
            LOG.info(
                "%d water bodies in %d connected waters, covering %.0f m2, levels "
                "%.2f to %.2f m NAP",
                len(result.water),
                result.counts.get("water_connected", 0),
                result.water_area_m2,
                levels.min(),
                levels.max(),
            )

    # ---- land cover ------------------------------------------------------
    if bool(surfaces_cfg["land_cover"]):
        xs, ys = build_grid_coords(bbox, n)
        # Row 0 of the class grid is the southern edge, matching the terrain
        # grid, so it is built north-up and flipped at the end.
        class_grid = np.zeros((n, n), dtype=np.uint8)
        flip_bounds = (bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)

        # Painted in this order so the more specific class wins the overlap.
        layers = [
            ("onbegroeidterreindeel", CLASS_PAVED),
            ("begroeidterreindeel", CLASS_GREEN),
            ("ondersteunendwaterdeel", CLASS_QUAY),
            ("wegdeel", CLASS_ROAD),
        ]
        for collection, code in layers:
            features = plan.features(collection)
            result.counts[f"{collection}_count"] = len(features)

            # Rings gathered per class, so one collection can paint several.
            by_class: dict[int, list[list[np.ndarray]]] = {}
            # The road outlines are kept: the tree detector keeps off roads
            # and parking with them, and the signs find their road by them.
            want_geometry = collection == "wegdeel"
            for feature in features:
                properties = feature.get("properties") or {}
                physical = str(properties.get("fysiek_voorkomen") or "")

                if collection == "wegdeel":
                    target = road_class(
                        str(properties.get("functie") or ""),
                        str(properties.get("plus_fysiek_voorkomen") or physical),
                    )
                elif code == CLASS_PAVED and "onverhard" in physical:
                    target = CLASS_UNPAVED
                else:
                    target = code

                groups = polygon_rings(feature.get("geometry"))
                by_class.setdefault(target, []).extend(groups)

                if want_geometry:
                    # A tunnel drawn on the surface is simply wrong. Bridges
                    # are kept: the DTM under a canal is interpolated up to
                    # bank level, which is about where a low Dutch bridge is.
                    try:
                        level = int(properties.get("relatieve_hoogteligging") or 0)
                    except (TypeError, ValueError):
                        level = 0
                    if level < 0:
                        continue
                    for group in groups:
                        for clipped in clip_polygon_to_bbox(group, bbox):
                            result.roads.append(
                                RoadPart(clipped, target, level)
                            )

            # Explicit order, not dict order: road parts overlap at junctions
            # and kerbs, and whichever painted last would otherwise depend on
            # the order the API happened to return features in.
            for target in sorted(by_class, key=_paint_rank):
                rings = by_class[target]
                if rings:
                    rasterize_rings(
                        rings,
                        flip_bounds,
                        class_grid.shape,
                        out=class_grid,
                        value=target,
                    )

        # Water last: it wins over anything a road or terrain polygon claimed.
        if result.water:
            rasterize_rings(
                [b.rings for b in result.water],
                flip_bounds,
                class_grid.shape,
                out=class_grid,
                value=CLASS_WATER,
            )

        # rasterize_rings works north-up; the terrain grid is south-up.
        result.class_grid = np.flipud(class_grid)

    # With or without water: the ground under a viaduct is mended here too.
    if with_water is not None:
        with_water(result.water)

    if result.roads:
        result.counts["road_parts"] = len(result.roads)
    result.areas = _ground_areas(plan, result)
    if result.water:
        result.quays = _quay_walls(plan) + _jetty_shores(plan, result.water)
    try:
        from .werf import retaining_walls

        result.walls = retaining_walls(plan.features("kunstwerkdeel_vlak"), bbox)
        if result.walls:
            LOG.info("%d retaining walls (keermuur)", len(result.walls))
    except Exception as exc:  # noqa: BLE001 - the wharves are a refinement
        LOG.warning("could not read BGT retaining walls: %s", exc)

    # Outside the water block, and guarded: land cover and water are
    # independently switchable, so this ran on a None grid whenever water was
    # on and land cover was off.
    if result.class_grid is not None:
        fractions = {
            CLASS_NAMES[code]: float((result.class_grid == code).mean())
            for code in CLASS_NAMES
        }
        LOG.info(
            "land cover: %s",
            ", ".join(f"{k} {100 * v:.0f}%" for k, v in fractions.items() if v > 0.005),
        )

    save_surfaces(result, bbox, work_dir)
    return result


def _quay_walls(plan) -> list:
    """The BGT's quay walls as shapely geometries, clipped to the area."""
    import shapely
    from shapely.geometry import shape

    bbox = plan.bbox
    box = shapely.box(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)
    out = []
    for collection in ("scheiding_lijn", "scheiding_vlak"):
        for feature in plan.features(collection):
            props = feature.get("properties") or {}
            kind = str(props.get("plus_type") or props.get("type") or "").lower()
            if "kademuur" not in kind and str(props.get("type") or "").lower() != "kademuur":
                continue
            try:
                geometry = shapely.force_2d(shape(feature.get("geometry"))).intersection(box)
            except Exception:  # noqa: BLE001 - one broken outline
                continue
            if not geometry.is_empty:
                out.append(geometry)
    if out:
        LOG.info("%d quay walls", len(out))
    return out


# A bridge part on the ground is water when at least this share of its
# outline borders water.
PIER_IN_WATER_SHARE = 0.5


def _water_under_bridges(polygons, found, plan):
    """Water polygons with the bridge piers standing in them filled in.

    The BGT cuts every pier of a canal bridge (``overbruggingsdeel`` on the
    ground, ``relatieve_hoogteligging`` 0) out of the water as a hole: 38 holes
    and 4 notches over Amsterdam's centre. The terrain took each for an island,
    filled its height in from the quays at about +1 m, and sloped the bed up to
    it at 45 degrees -- a mound across the canal under every bridge, closing
    it. Filled in, the water and the cut bed run through under the deck; the
    piers themselves are still built, by `structures`, down to the bed.

    Returns the polygons, their rings in the same order, and how many piers
    were filled in.
    """
    import shapely
    from shapely.geometry import shape

    if not polygons:
        return polygons, found, 0
    features = plan.features("overbruggingsdeel")
    tree = shapely.STRtree(np.array(polygons, dtype=object))
    grown = list(polygons)
    filled = 0
    for feature in features:
        props = feature.get("properties") or {}
        try:
            if int(props.get("relatieve_hoogteligging") or 0) != 0:
                continue
            part = shapely.make_valid(shapely.force_2d(shape(feature.get("geometry"))))
        except Exception:  # noqa: BLE001 - one broken outline
            continue
        if part.is_empty or part.length <= 0:
            continue
        near = [int(i) for i in tree.query(part, predicate="dwithin", distance=0.3)]
        if not near:
            continue
        border = [part.boundary.intersection(polygons[i].buffer(0.3)).length for i in near]
        if sum(border) < PIER_IN_WATER_SHARE * part.length:
            continue
        best = near[int(np.argmax(border))]
        grown[best] = shapely.union(grown[best], part.buffer(0.05, join_style="mitre"))
        filled += 1
    if not filled:
        return polygons, found, 0
    LOG.info("%d bridge piers stand in the water; the water runs on under them", filled)
    return *_changed_water(polygons, grown, found), filled


def _changed_water(polygons, changed, found) -> tuple[list, list]:
    """The water polygons as `changed` and their rings, a body cut apart as
    its pieces; those still the same object as in `polygons` as `found`."""
    import shapely

    out_polygons, out_found = [], []
    for before, after, rings in zip(polygons, changed, found):
        if after is before:
            out_polygons.append(before)
            out_found.append(rings)
            continue
        for piece in shapely.get_parts(shapely.make_valid(after)):
            if piece.geom_type != "Polygon" or piece.area < 0.5:
                continue
            out_polygons.append(piece)
            out_found.append(
                [np.asarray(piece.exterior.coords)[:, :2]]
                + [np.asarray(r.coords)[:, :2] for r in piece.interiors]
            )
    return out_polygons, out_found


def _water_once(polygons, found):
    """The water polygons with none of them over another: what two share is the
    larger one's.

    The BGT has 19 m2 of the Catharijnesingel twice, a piece of canal on the
    canal. Two sheets of water on one spot at one level flicker, or go black.

    Returns the polygons, their rings, and how many were cut.
    """
    import shapely

    if len(polygons) < 2:
        return polygons, found, 0
    tree = shapely.STRtree(np.array(polygons, dtype=object))
    changed, cut = list(polygons), 0
    rank = [(p.area, -i) for i, p in enumerate(polygons)]
    for i, polygon in enumerate(polygons):
        over = [polygons[j] for j in tree.query(polygon, predicate="intersects").tolist() if rank[j] > rank[i]]
        over = [p for p in over if p.intersection(polygon).area >= 0.5]
        if over:
            changed[i] = polygon.difference(shapely.union_all(np.array(over, dtype=object)))
            cut += 1
    if not cut:
        return polygons, found, 0
    LOG.info("%d waters lay on another; what they share is the larger one's", cut)
    return *_changed_water(polygons, changed, found), cut


# Waterline within this of a jetty deck is the shore the deck stands off.
JETTY_SHORE_M = 3.0


def _jetty_shores(plan, water) -> list:
    """The stretches of waterline a jetty deck stands over, as quay.

    Where a ferry pier or a linkspan leaves the shore there is a wall under
    it, not a bank: the BGT draws the deck (``kunstwerkdeel_vlak``, type
    ``steiger``) but no quay wall beneath, so the terrain sloped from the quay
    down to the harbour floor and showed as a grey wedge poking out of the
    water beside the deck. Treated as quay, the terrain drops in a hand's
    breadth there and a quay face hides the drop.
    """
    import shapely
    from shapely.geometry import shape

    rings = []
    for body in water:
        parts = [np.asarray(r, dtype=np.float64)[:, :2] for r in body.rings]
        parts = [r for r in parts if len(r) >= 4]
        if parts:
            # A repaired outline can come back as a collection with a stray
            # line in it, which has no boundary: keep the area only.
            valid = shapely.make_valid(shapely.Polygon(parts[0], parts[1:]))
            rings.extend(
                p for p in shapely.get_parts(valid)
                if p.geom_type in ("Polygon", "MultiPolygon") and not p.is_empty
            )
    if not rings:
        return []
    bbox = plan.bbox
    box = shapely.box(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)
    shore = shapely.union_all(np.array(rings, dtype=object)).boundary.difference(
        box.exterior.buffer(0.05)
    )
    features = plan.features("kunstwerkdeel_vlak")
    out = []
    for feature in features:
        props = feature.get("properties") or {}
        if str(props.get("type") or "").lower() != "steiger":
            continue
        try:
            deck = shapely.make_valid(shapely.force_2d(shape(feature.get("geometry"))))
        except Exception:  # noqa: BLE001
            continue
        # The deck's outline stops short of the waterline as often as it
        # crosses it: at the Hoek van Holland ferry pier it runs a metre or two
        # off the quay. Close is enough.
        under = shore.intersection(deck.buffer(JETTY_SHORE_M))
        if not under.is_empty and under.length >= 1.0:
            out.append(under)
    if out:
        LOG.info("%d jetties stand over the waterline; their shore is quay", len(out))
    return out


AREA_COLLECTIONS = (
    "wegdeel",
    # Verges and traffic islands: the islands are what the curb generator
    # raises, and land cover never needed them.
    "ondersteunendwegdeel",
    "begroeidterreindeel",
    "onbegroeidterreindeel",
    "ondersteunendwaterdeel",  # the banks of the water
)


def _ground_areas(plan, result: SurfaceSet) -> list:
    """Every polygon the layered ground draws, with its layer and material."""
    from .ground_words import classify
    from .layered import LAYER_NAMES, GroundArea

    bbox, areas = plan.bbox, []
    for collection in AREA_COLLECTIONS:
        for feature in plan.features(collection):
            properties = feature.get("properties") or {}
            kind = classify(collection, properties)
            if kind is None:
                continue
            try:
                level = int(properties.get("relatieve_hoogteligging") or 0)
            except (TypeError, ValueError):
                level = 0
            for rings in polygon_rings(feature.get("geometry")):
                for clipped in clip_polygon_to_bbox(rings, bbox):
                    clipped = [ring for ring in clipped if len(ring) >= 4]
                    if clipped:
                        areas.append(GroundArea(
                            clipped, kind[0], kind[1], level,
                            functie=str(properties.get("functie") or ""),
                        ))
    counts: dict[str, int] = {}
    for area in areas:
        name = LAYER_NAMES[area.layer]
        counts[name] = counts.get(name, 0) + 1
    result.counts["ground_areas"] = len(areas)
    LOG.info(
        "ground layers: %d areas (%s)",
        len(areas), ", ".join(f"{v} {k}" for k, v in sorted(counts.items())),
    )
    return areas


def triangulate_water(bodies: list[WaterBody]) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate the water outlines into ``(triangles, body index)``.

    This belongs here rather than in the Blender stage. That script may only use
    what Blender itself bundles, which is bpy and numpy: when Blender is a real
    application rather than the pip module, its Python is a different
    interpreter with none of this pipeline's dependencies on it.
    """
    import mapbox_earcut

    triangles: list[np.ndarray] = []
    owner: list[np.ndarray] = []

    for index, body in enumerate(bodies):
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in body.rings]
        rings = [r for r in rings if len(r) >= 3]
        if not rings:
            continue

        flat = np.vstack(rings)
        ring_ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        try:
            indices = mapbox_earcut.triangulate_float64(flat, ring_ends)
        except Exception as exc:  # noqa: BLE001 - one bad outline is not fatal
            LOG.debug("could not triangulate a water body: %s", exc)
            continue
        if len(indices) < 3:
            continue

        corners = flat[np.asarray(indices, dtype=np.int64)].reshape(-1, 3, 2)
        # Carry the surface height with the geometry, as buildings do.
        with_z = np.dstack(
            [corners, np.full((len(corners), 3, 1), body.level_nap)]
        )
        triangles.append(with_z)
        owner.append(np.full(len(corners), index, dtype=np.int32))

    if not triangles:
        return np.zeros((0, 3, 3)), np.zeros(0, dtype=np.int32)
    return np.concatenate(triangles), np.concatenate(owner)


def save_surfaces(surfaces: SurfaceSet, bbox: BBox, work_dir: Path) -> Path:
    """Write water outlines and the class grid for the Blender stage."""
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "surfaces.npz"

    # Rings are ragged, so they go in flattened with an index of where each one
    # starts rather than as an object array.
    ring_points: list[np.ndarray] = []
    ring_offsets: list[int] = [0]
    ring_body: list[int] = []
    body_levels: list[float] = []

    for index, body in enumerate(surfaces.water):
        body_levels.append(body.level_nap)
        for ring in body.rings:
            ring_points.append(ring)
            ring_offsets.append(ring_offsets[-1] + len(ring))
            ring_body.append(index)

    water_tris, water_tri_body = triangulate_water(surfaces.water)

    np.savez_compressed(
        path,
        # Triangulated here, not in the Blender stage: that script only has
        # what Blender bundles, and a real Blender install has its own Python.
        water_tris=water_tris,
        water_tri_body=water_tri_body,
        water_points=(
            np.vstack(ring_points) if ring_points else np.zeros((0, 2))
        ),
        water_ring_offsets=np.asarray(ring_offsets, dtype=np.int64),
        water_ring_body=np.asarray(ring_body, dtype=np.int32),
        water_levels=np.asarray(body_levels, dtype=np.float64),
        class_grid=(
            surfaces.class_grid
            if surfaces.class_grid is not None
            else np.zeros((0, 0), dtype=np.uint8)
        ),
        bbox=np.asarray(bbox.as_list(), dtype=np.float64),
    )
    LOG.info("wrote %s", path)
    return path


def write_land_cover(
    surfaces: SurfaceSet, bbox: BBox, out_dir: Path
) -> list[Path]:
    """Export the class map as a PNG plus a legend, for use in Unity."""
    if surfaces.class_grid is None:
        return []
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    # Row 0 of the grid is the south edge; PNG rows run north-down.
    image = Image.fromarray(np.flipud(surfaces.class_grid), mode="L")
    png = out_dir / "landcover.png"
    image.save(png)

    legend = out_dir / "landcover.json"
    legend.write_text(
        json.dumps(
            {
                "note": (
                    "Greyscale value is the surface class. Row 0 is the north "
                    "edge; the image covers bbox_rd exactly, like aerial.png."
                ),
                "bbox_rd": bbox.as_list(),
                "size_px": list(surfaces.class_grid.shape),
                "classes": {str(code): name for code, name in CLASS_NAMES.items()},
                "source": "BGT wegdeel, begroeidterreindeel, onbegroeidterreindeel, waterdeel",
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    LOG.info("wrote %s and %s", png.name, legend.name)
    return [png, legend]


__all__ = [
    "CLASS_CYCLE", "CLASS_FOOTPATH", "CLASS_GREEN", "CLASS_KERB", "CLASS_NAMES",
    "CLASS_NONE", "CLASS_PARKING", "CLASS_PAVED", "CLASS_QUAY", "CLASS_ROAD",
    "CLASS_ROAD_BRICK", "CLASS_TRANSIT", "CLASS_UNPAVED", "CLASS_WATER", "RoadPart",
    "SurfaceSet", "WaterBody", "build_surfaces", "clip_polygon_to_bbox",
    "clip_ring_to_bbox", "road_class", "triangulate_water", "save_surfaces",
    "write_land_cover",
]
