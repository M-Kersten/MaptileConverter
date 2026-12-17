"""The ground the way the modellers build it: one sheet, in layers they can grab.

The hand-made Hazeldonk model the modellers work from is built in layers,
each a separate object a person can grab:

* **Terrain**, with the aerial on it where the BGT says nothing, and what
  the BGT says it is elsewhere: yards, bare soil, sand (`TERRAIN_MATERIALS`).
* **Roads, the motorway, walkways and grass**, each a separate set of faces.
  Their own colour, no photo.
* **Kerbs** are not modelled at all: every walkway and traffic island is a flat
  outline carrying the modellers' curb generator, which raises the walkway and
  builds the kerb round it. Edit the outline and the kerb follows.

Their file lays the layers a few centimetres over a full terrain. With our
model in hand they asked for the ground once: a terrain under every road is
ground drawn twice, and deleting it leaves holes wherever no layer is. So
here the ground is one sheet cut into those objects. It is laid out in quads
along the outlines of every layer (`layered_mesh`): rungs straight across the
roads, loops along the verges, and one grid of the same squares everywhere
else, turned to the way the streets run. The outlines are edges of it, so
each layer is simply the faces under it and the terrain object what is left
-- they meet edge to edge, sharing every vertex, and none lies on another.

Water is cut into the terrain, with a flat water object over it, and along
quay walls the ground drops straight down (`harbour` builds the quay faces,
jetties and mooring posts). Bridges and tunnels are left to the structures
stage.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .decks import under_decks as ground_under_decks
from .terrain_mesh import GRID_SIZE, TerrainMesh, _parts, _polygonal, _regions

LOG = logging.getLogger(__name__)

# What a stretch of ground is drawn as. Numbered clear of terrain_mesh's
# WATER (2) and BUILDING (3), so a face kind means the same thing to every
# check that reads one; ROAD is the same ground in both: under a road.
TERRAIN, ROAD, MOTORWAY, WALKWAY, GRASS = 0, 1, 4, 5, 6
LAYER_NAMES = {
    TERRAIN: "terrain", ROAD: "road", MOTORWAY: "motorway",
    WALKWAY: "walkway", GRASS: "grass",
}
# The word each layer's objects are named with, as in the hand-made file.
LAYER_WORDS = {ROAD: "Wegen", MOTORWAY: "Snelweg", WALKWAY: "Voetpaden", GRASS: "Gras"}

# The materials the ground is drawn in, in the order its face codes number
# them, each a row of the material table (`src/materials.py`) with its flat
# colour and its photographed paving. Asfalt, Bakstenen, Beton, Beton_Geel and
# Gras are the hand-made file's own; Fietspad and Verharding are the two
# surfaces their square did not need a colour for. Sierbestrating, Tegels,
# Betonstenen and Grind are what the BGT says a street is paved with where it
# says: a city centre is brick and setts from wall to wall, not yellow
# concrete. Erf, Aarde, Zand, Beplanting and Bosgrond are the ground the BGT
# names but does not pave: yards, bare soil and fields, sand, planting beds
# and the floor of a wood. Which BGT word is which: `ground_words`.
MATERIAL_NAMES = (
    "Asfalt", "Bakstenen", "Fietspad", "Verharding", "Beton_Geel", "Beton", "Gras",
    "Sierbestrating", "Tegels", "Betonstenen", "Grind",
    "Erf", "Aarde", "Zand", "Beplanting", "Bosgrond",
)
# Each layer's face codes are numbered from layer * STRIDE, one per material.
STRIDE = 32

# The terrain's own materials: the ground no layer covers that the BGT names
# (`ground_words`). Where it names nothing the terrain wears the aerial.
TERRAIN_MATERIALS = ("Erf", "Aarde", "Zand", "Beplanting", "Bosgrond")

# The surfaces each layer can be drawn in. A road takes what it is paved with;
# a walkway too, and Beton_Geel, the modellers' own walkway, where the BGT does
# not say. A walkway the survey shows level with the road beside it is laid as
# road (`flush_walkways`), in its own material.
ROAD_MATERIALS = ("Asfalt", "Bakstenen", "Sierbestrating", "Betonstenen", "Tegels", "Fietspad")
WALKWAY_MATERIALS = (
    "Beton_Geel", "Bakstenen", "Sierbestrating", "Betonstenen", "Tegels", "Asfalt",
    "Verharding", "Grind",
)

# Which outline wins where two overlap, best first. The BGT is a partition,
# so this only settles the slivers where two surveys disagree.
PRIORITY = (
    ((MOTORWAY, "Asfalt"),)
    + tuple((ROAD, material) for material in ROAD_MATERIALS)
    + tuple((WALKWAY, material) for material in WALKWAY_MATERIALS)
    + ((ROAD, "Beton_Geel"), (ROAD, "Verharding"), (ROAD, "Grind"), (GRASS, "Gras"))
    + tuple((GRASS, material) for material in ("Beplanting", "Bosgrond", "Aarde", "Zand"))
    + tuple((TERRAIN, material) for material in TERRAIN_MATERIALS)
)

# How far a walkway may stand above the road beside it, measured in the
# survey, and still be level with it: no kerb. A Dutch kerb shows 8 to 15 cm;
# the old centres' low ones 5 to 8. Over the Ganzenmarkt 21 of 53 footpaths
# beside a road are within 3 cm of it, and in Hindeloopen 24 of 25.
FLUSH_BELOW_M = 0.05

# A green verge or island counts as an island -- raised, kerbed all round --
# when paving surrounds at least this much of it and it is no bigger than
# `ISLAND_MAX_M2`. A field between two roads is not an island.
ISLAND_SHARE = 0.9
ISLAND_MAX_M2 = 2500.0

# How far each layer lies above the ground: not at all. The roads, walkways
# and grass are the ground, each its own object, sharing the vertices along
# every edge where two meet; nothing is lifted onto a terrain under it. Only
# a walkway's top is higher, by what the curb generator raises it, and a lamp
# post on a footpath stands on that.
DEFAULT_OFFSETS = {ROAD: 0.0, MOTORWAY: 0.0, WALKWAY: 0.0, GRASS: 0.0}

# Ground under water: terrain, carved down to a bed, with no layer on it. A
# terrain code of its own (the last slot, which no material uses) only so
# the mesher can tell it apart; it comes out as plain terrain.
WATER_CODE = TERRAIN * STRIDE + STRIDE - 1
# Under a retaining wall: terrain, the slot before, carrying the drop from the
# street on one side to the wharf on the other (`werf`), under the wall
# standing on it. Plain terrain once built.
WALL_CODE = TERRAIN * STRIDE + STRIDE - 2
# Where the ground is cut away: behind a tunnel's mouth, under the cap over
# its roof (`tunnels.mouth_holes`). A slot of its own, a region of its own so
# the hole has edges of its own, and its faces left out once built.
HOLE_CODE = TERRAIN * STRIDE + STRIDE - 3
# How far under the water level the bed of a ditch is cut. No water surface
# is drawn over it, so this is the dip itself, not a depth for a plane to
# hide: enough to read as a ditch from the air.
DITCH_DEPTH_M = 0.6


def _code(layer: int, material: str) -> int:
    return layer * STRIDE + MATERIAL_NAMES.index(material)


def _split_code(code):
    code = np.asarray(code, dtype=np.int64)
    return code // STRIDE, code % STRIDE


# ---------------------------------------------------------------------------
# What each BGT polygon is
# ---------------------------------------------------------------------------


@dataclass
class GroundArea:
    """One BGT polygon as the layered ground reads it."""

    rings: list[np.ndarray]  # RD; the first is the outline, the rest holes
    layer: int
    material: str
    level: int = 0  # BGT relatieve_hoogteligging
    functie: str = ""  # the BGT's own word for it: "voetpad op trap" is a stair
    kerb_m: float = 0.0  # how far a walkway stands over the road beside it (`flush_walkways`)


def is_stair(functie: str) -> bool:
    """A BGT footpath that is a flight of steps: "voetpad op trap"."""
    return "trap" in str(functie or "").lower()


def area_shape(area):
    """One area's outline as a shapely polygon, empty where it has none."""
    import shapely

    rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in area.rings if len(r) >= 4]
    return shapely.make_valid(shapely.Polygon(rings[0], rings[1:])) if rings else shapely.Polygon()


def stairs_of(areas):
    """The flights of steps on the ground, as one shapely shape."""
    import shapely

    flights = [area_shape(a) for a in areas if a.level == 0 and is_stair(a.functie)]
    return shapely.union_all(np.array(flights, dtype=object)) if flights else shapely.Polygon()


# A step from a road up to a walkway higher than this is no kerb.
MAX_KERB_M = 0.2


def flush_walkways(
    areas: list[GroundArea],
    ground_at,
    *,
    flush_below_m: float = FLUSH_BELOW_M,
    min_stations: int = 6,
) -> dict:
    """Lay as road every walkway the survey shows level with the road beside it.

    The curb generator raises every walkway and builds a kerb round it, which
    is what a suburban footpath is. An old centre's pedestrian street is brick
    from wall to wall, the footpath level with the carriageway: Ganzenmarkt
    drawn with kerbs is a road with pavements it does not have. The survey
    tells them apart. Every half metre along where a walkway meets a road, the
    bare ground 0.75 to 1.25 m inside the walkway is compared with the same
    distance into the road; a walkway whose median step is under
    `flush_below_m` is laid as road, in its own material, and has no kerb.

    `ground_at(x, y)` is the bare-earth survey at its own resolution: a grid
    averaged to a metre smooths a 6 cm kerb into a slope. Walkways meeting no
    road, or too little of one to measure, keep their kerb. Changes `areas`
    in place, with the height of each kerb it measured (`GroundArea.kerb_m`);
    returns what it measured.
    """
    import shapely

    from .terrain_mesh import _polygonal

    def polygon_of(area):
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in area.rings]
        rings = [r for r in rings if len(r) >= 4]
        if not rings:
            return None
        polygon = _polygonal(shapely.make_valid(shapely.Polygon(rings[0], rings[1:])))
        return None if polygon.is_empty else polygon

    roads = [polygon_of(a) for a in areas if a.layer == ROAD and a.level == 0]
    roads = [r for r in roads if r is not None]
    stats = {"walkways": 0, "measured": 0, "flush": 0, "steps_m": []}
    if not roads:
        return stats
    road = shapely.union_all(np.array(roads, dtype=object))
    near_road = road.buffer(0.4)
    shapely.prepare(road)
    shapely.prepare(near_road)
    offsets = np.array([0.75, 1.0, 1.25])
    for area in areas:
        if area.layer != WALKWAY or area.level != 0:
            continue
        stats["walkways"] += 1
        polygon = polygon_of(area)
        if polygon is None or not polygon.intersects(near_road):
            continue
        shared = polygon.boundary.intersection(near_road)
        lines = [g for g in getattr(shared, "geoms", [shared]) if g.geom_type == "LineString"]
        stations, normals = [], []
        for line in lines:
            coords = np.asarray(line.coords)
            for a, b in zip(coords[:-1], coords[1:]):
                length = float(np.hypot(*(b - a)))
                if length < 0.25:
                    continue
                along = (b - a) / length
                normal = np.array([-along[1], along[0]])
                for t in np.arange(0.25, length, 0.5):
                    stations.append(a + along * t)
                    normals.append(normal)
        if len(stations) < min_stations:
            continue
        stations = np.asarray(stations)
        normals = np.asarray(normals)
        # Point every normal into the walkway.
        probe = stations + normals * 0.6
        inward = shapely.contains_xy(polygon, probe[:, 0], probe[:, 1])
        normals[~inward] *= -1.0
        probe = stations + normals * 0.6
        keep = shapely.contains_xy(polygon, probe[:, 0], probe[:, 1])
        inside = stations[:, None, :] + normals[:, None, :] * offsets[None, :, None]
        outside = stations[:, None, :] - normals[:, None, :] * offsets[None, :, None]
        on_road = shapely.contains_xy(road, outside[..., 0], outside[..., 1]).all(axis=1)
        keep &= on_road
        if keep.sum() < min_stations:
            continue
        z_in = np.asarray(ground_at(inside[keep, :, 0].ravel(), inside[keep, :, 1].ravel()),
                          dtype=np.float64).reshape(-1, len(offsets))
        z_out = np.asarray(ground_at(outside[keep, :, 0].ravel(), outside[keep, :, 1].ravel()),
                           dtype=np.float64).reshape(-1, len(offsets))
        good = (np.isfinite(z_in).sum(axis=1) >= 2) & (np.isfinite(z_out).sum(axis=1) >= 2)
        if good.sum() < min_stations:
            continue
        with np.errstate(all="ignore"):
            steps = np.nanmedian(z_in[good], axis=1) - np.nanmedian(z_out[good], axis=1)
        step = float(np.median(steps))
        stats["measured"] += 1
        stats["steps_m"].append(round(step, 3))
        if step < flush_below_m:
            area.layer = ROAD
            stats["flush"] += 1
        else:
            area.kerb_m = min(step, MAX_KERB_M)
    steps = np.asarray(stats["steps_m"])
    stats["step_median_m"] = round(float(np.median(steps)), 3) if len(steps) else None
    LOG.info(
        "kerbs: %d of %d walkways meet a road; %d of them level with it, laid as road "
        "without a kerb (median step %s m)",
        stats["measured"], stats["walkways"], stats["flush"], stats["step_median_m"],
    )
    stats["steps_m"] = stats["steps_m"][:200]
    return stats


# ---------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------


@dataclass
class LayeredGround:
    """The terrain and the layers lying on it, ready for Blender."""

    mesh: TerrainMesh  # the terrain; face_kind is the layer on each face
    face_material: np.ndarray  # (F,) index into MATERIAL_NAMES
    face_object: np.ndarray  # (F,) index into object_names; -1 terrain only
    object_names: list[str]
    object_layer: list[int]
    terrain_name: str
    # How far each layer's object sits above the terrain, and how far above
    # the terrain its top is once Blender has run (a walkway is raised).
    lift: dict[int, float]
    top: dict[int, float]
    origin: tuple[float, float] = (0.0, 0.0)  # local frame origin, RD
    stats: dict = field(default_factory=dict)
    # The roads and walkways on the bridge decks, faces of these same layers
    # over the sheet (`deck_storey.Storey`); None for none.
    storey: object | None = None

    def face_top(self) -> np.ndarray:
        layers = np.asarray(self.mesh.face_kind, dtype=np.int64)
        table = np.zeros(max(LAYER_NAMES) + 1)
        for layer, value in self.top.items():
            table[layer] = value
        return table[layers]

    def surface_at(self, x, y) -> np.ndarray:
        """The top of what is drawn at RD coordinates: terrain plus the layer."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        shape = np.broadcast(x, y).shape
        x = np.broadcast_to(x, shape).ravel()
        y = np.broadcast_to(y, shape).ravel()
        locator = self.mesh.locator()
        tri, weights = locator.locate(x, y)
        _, owner = self.mesh.triangles()
        z = self.mesh.vertices[:, 2]
        out = np.full(len(x), np.nan)
        found = tri >= 0
        corners = locator.tris[tri[found]]
        out[found] = (weights[found] * z[corners]).sum(axis=1)
        out[found] += self.face_top()[owner[tri[found]]]
        # Over a hole behind a tunnel's mouth: what the cap there stands on.
        out = self.mesh.under_lid(out, x, y)
        return out.reshape(shape)

    def to_npz_fields(self) -> dict:
        fields = self.mesh.to_npz_fields()
        names, layers = list(self.object_names), list(self.object_layer)
        face_layer = np.asarray(self.mesh.face_kind, dtype=np.int8)
        face_material, face_object = self.face_material, self.face_object
        # Which deck a face is on (`storey`), -1 the sheet's own.
        face_deck = np.full(len(face_layer), -1, dtype=np.int32)
        storey = self.storey
        if storey is not None and len(storey):
            first, own = len(fields["vertices"]), len(storey.vertices)
            for layer in sorted(set(storey.layer.tolist()) - set(layers)):
                names.append(object_name(self.terrain_name.rsplit("_", 1)[0], layer))
                layers.append(layer)
            loops = np.where(storey.faces >= 0, storey.faces, first - 1 - storey.faces).ravel()
            extra = {
                "vertices": storey.vertices, "measured_z": storey.vertices[:, 2],
                "vertex_on": np.zeros(own), "face_sizes": np.full(len(storey), 3),
                "face_loops": loops, "face_kind": storey.layer, "face_part": np.zeros(len(storey)),
            }
            for key, value in extra.items():
                fields[key] = np.concatenate([fields[key], value.astype(fields[key].dtype)])
            face_layer = fields["face_kind"]
            face_material = np.concatenate([face_material, storey.material])
            face_object = np.concatenate([face_object, [layers.index(v) for v in storey.layer]])
            face_deck = np.concatenate([face_deck, storey.deck]).astype(np.int32)
        fields.update(
            face_layer=face_layer,
            face_material=np.asarray(face_material).astype(np.int16),
            face_object=np.asarray(face_object).astype(np.int32),
            face_deck=face_deck,
            # Plain unicode arrays: Blender reads these without pickle.
            object_names=np.array(names or [""], dtype=str),
            object_layer=np.array(layers or [0], dtype=np.int8),
            object_lift=np.array(
                [self.lift.get(layer, 0.0) for layer in (layers or [0])],
                dtype=np.float64,
            ),
            material_names=np.array(MATERIAL_NAMES, dtype=str),
            terrain_name=np.array(self.terrain_name, dtype=str),
        )
        return fields

    def save(self, work_dir: Path) -> Path:
        path = Path(work_dir) / "layered_ground.npz"
        np.savez_compressed(path, **self.to_npz_fields())
        return path


# ---------------------------------------------------------------------------
# Building it
# ---------------------------------------------------------------------------


def build_layered_ground(
    terrain,
    areas: list[GroundArea],
    *,
    prefix: str,
    tolerance_m: float = 0.5,
    outline_m: float = 0.25,
    lift: dict[int, float] | None = None,
    walkway_raise_m: float = 0.13,
    water=(),
    ditch_depth_m: float = DITCH_DEPTH_M,
    quays=(),
    square_m: float | None = None,
    ground_at=None,
    flush_below_m: float = FLUSH_BELOW_M,
    walls=(),
    under_decks=(),
    holes=(),
    laid=None,
    margins=None,
    streets=None,
) -> LayeredGround:
    """The terrain and its layers, from the survey and the BGT areas.

    `tolerance_m` is how far the terrain may be from the survey where it is
    simplified; `outline_m` how far a simplified outline may stray from the
    BGT's. `water` is the WaterBody list: carved into the terrain as ditches
    and canals `ditch_depth_m` below their level. Each layer is one object;
    the modellers divide the model themselves.

    `square_m` is the size of the grid squares and the spacing of the
    stations along every outline (`layered_mesh.NEAR_CELL_M` if not given),
    the same everywhere; a whole number of survey grid squares.

    `ground_at(x, y)`, the bare-earth survey at its own resolution, lets
    walkways level with the road beside them be laid as road, without a kerb
    (`flush_walkways`); without it every walkway is kerbed. `streets`, the
    streets' sheet (`street_sheet.StreetSheet`), was laid after that was done
    to these `areas`: every road and walkway is drawn on it.

    `walls` are retaining walls (shapely, RD): each is a region of its own,
    its edge on the high side at the ground there and on the low side at the
    ground there, read just beyond it (`werf`). A canal street four metres
    over its wharf drops at the wall, rather than down a bank of grid squares.

    `under_decks` are bridge decks over water, ``(polygon, along)`` in RD
    (`structures.deck_outlines`): the ground under each is read beside the
    bridge along the water rather than off a survey that cannot see there.

    `holes` (shapely, RD) are where there is no ground: just behind a
    tunnel's mouth (`tunnels.mouth_holes`). Each is a region of its own,
    ahead of everything, so the terrain has edges along it; its faces are
    then left out, and the mesh's `opened` and `mouths_m2` say what went, for
    the check that the ground is otherwise one closed sheet.

    `laid` marks the terrain grid's nodes laid on the tracks' beds
    (`track_profile.lay_rail_beds`): the ground there stays as laid, under
    the ballast. `margins` are the tracks' profiles where the yard goes on
    beside the railway's own areas (`TrackProfiles.margins`): that ground and
    the walls along it are at the beds' height to their outline, which falls
    between the grid's nodes.

    The terrain is laid out in quads (`layered_mesh`).
    """
    import shapely

    started = time.time()
    lift = {**DEFAULT_OFFSETS, **(lift or {})}
    xs = np.asarray(terrain.xs, dtype=np.float64)
    ys = np.asarray(terrain.ys, dtype=np.float64)
    ox, oy = float(xs[0]), float(ys[0])
    width, height = float(xs[-1] - ox), float(ys[-1] - oy)
    frame = shapely.box(0.0, 0.0, width, height)

    kerbs = (
        flush_walkways(areas, ground_at, flush_below_m=flush_below_m)
        if ground_at is not None and streets is None else None
    )

    # ---- regions: the BGT cut into one layer and material each -----------
    by_code: dict[int, list] = {}
    skipped_levels = 0
    for area in areas:
        if area.level != 0:
            skipped_levels += 1
            continue
        rings = [np.asarray(r, dtype=np.float64)[:, :2] - [ox, oy] for r in area.rings]
        rings = [r for r in rings if len(r) >= 4]
        if not rings:
            continue
        polygon = _polygonal(shapely.Polygon(rings[0], rings[1:]))
        if not polygon.is_empty:
            by_code.setdefault(_code(area.layer, area.material), []).append(polygon)
    bodies = []
    for body in water or ():
        rings = [np.asarray(r, dtype=np.float64)[:, :2] - [ox, oy] for r in body.rings]
        rings = [r for r in rings if len(r) >= 4]
        if not rings:
            continue
        polygon = _polygonal(shapely.Polygon(rings[0], rings[1:]))
        if polygon.is_empty:
            continue
        by_code.setdefault(WATER_CODE, []).append(polygon)
        bodies.append((polygon.simplify(0.2), float(body.level_nap)))
    wall_bands = []
    if walls:
        from .werf import wall_band

        for wall in walls:
            band = wall_band(wall)
            if band.is_empty:
                continue
            wall_bands.append(band)
            local = shapely.transform(band, lambda c: c - [ox, oy])
            by_code.setdefault(WALL_CODE, []).append(_polygonal(local))
    for hole in holes or ():
        local = _polygonal(shapely.transform(hole, lambda c: c - [ox, oy]))
        if not local.is_empty:
            by_code.setdefault(HOLE_CODE, []).append(local)
    order = [_code(layer, material) for layer, material in PRIORITY]
    # Water after the paving, so a road over a culvert stays a road.
    order.insert(order.index(_code(GRASS, "Gras")), WATER_CODE)
    # A wall before everything: it is where the street and the wharf meet.
    order.insert(0, WALL_CODE)
    # And a hole before that: there is no ground there at all.
    order.insert(0, HOLE_CODE)
    # Anything PRIORITY does not rank still gets drawn, last.
    order += sorted(code for code in by_code if code not in order)
    layers = [
        (code, _polygonal(shapely.union_all(np.array(by_code[code], dtype=object))))
        for code in order
        if code in by_code
    ]
    # The strips under the werf walls and the holes win outright, and no other
    # outline crosses them. The BGT's yards and paths meet a wall's strip at
    # its edges, inside its padding, and cut it lengthwise into strips too
    # thin to keep (`_regions`): where yards met it on both sides, the drop
    # went with them, and the wharf rose to the street up a slope.
    whole = [g for code, g in layers if code in (WALL_CODE, HOLE_CODE)]
    if whole:
        whole = shapely.union_all(np.array(whole, dtype=object))
        layers = [
            (code, g if code in (WALL_CODE, HOLE_CODE) else _polygonal(g.difference(whole)))
            for code, g in layers
        ]
    pieces = _regions(frame, layers, station_m=1e9) if layers else [(frame, 0)]
    pieces = _simplify(pieces, outline_m, frame)
    pieces = _islands(pieces)
    pieces, hairpins = _without_hairpins(pieces)
    timings = {"regions_s": round(time.time() - started, 1)}

    gx, gy = np.meshgrid(xs - ox, ys - oy)
    grid_xy = np.column_stack([gx.ravel(), gy.ravel()])
    grid_z = np.asarray(terrain.measured if terrain.measured is not None else terrain.heights,
                        dtype=np.float64).ravel()
    from .layered_mesh import quad_terrain

    t = time.time()
    vertices_rd, sizes, loops, codes, face_part, mesh_stats = quad_terrain(
        terrain, pieces, bodies, codes_wet=WATER_CODE,
        depth_m=float(ditch_depth_m), tolerance_m=float(tolerance_m),
        # Roads get rows wide enough to ladder straight across; yards,
        # forecourts and footpaths the grid's.
        paved_codes={_code(MOTORWAY, "Asfalt")}
        | {_code(ROAD, material) for material in ROAD_MATERIALS},
        narrow_codes={_code(WALKWAY, material) for material in WALKWAY_MATERIALS}
        | {_code(ROAD, m) for m in ("Beton_Geel", "Verharding", "Grind")},
        # What the curb generator kerbs: no thin strip of anything else goes
        # into it while it has another neighbour.
        kerbed_codes={k for _, k in pieces if k // STRIDE == WALKWAY},
        quays=quays,
        **({"near_m": float(square_m)} if square_m else {}),
    )
    timings["terrain_s"] = round(time.time() - t, 1)
    points = vertices_rd[:, :2] - [ox, oy]
    z = vertices_rd[:, 2].copy()
    walled = 0
    beside = ground_at if ground_at is not None else terrain.sample
    if margins is not None:
        surveyed = beside

        def beside(x, y):
            margin = margins.margin_at(x, y)
            return np.where(np.isfinite(margin), margin, surveyed(x, y))

    if wall_bands:
        z, walled = _wall_edges(
            points + [ox, oy], z, loops, sizes, np.asarray(codes) == WALL_CODE, beside,
        )
    shaded = 0
    if under_decks:
        def water_level_at(point, reach_m=30.0):
            """The level of the water nearest a point, RD, within `reach_m`."""
            local = shapely.Point(point[0] - ox, point[1] - oy)
            near = [(poly.distance(local), level) for poly, level in bodies]
            near = [n for n in near if n[0] <= reach_m]
            return min(near)[1] if near else None

        z, shaded = ground_under_decks(
            points + [ox, oy], z, loops, sizes, np.asarray(codes) == WATER_CODE,
            under_decks, ground_at if ground_at is not None else terrain.sample,
            water_level_at=water_level_at,
        )
    face_layer, face_material = _split_code(codes)
    street = {}
    if streets is not None:
        # The streets and paths on their own sheet, under a canal bridge too:
        # what was read along the water just above is the bank's there.
        from .street_sheet import seat_ground

        fixed = None
        if laid is not None:
            step = np.array([xs[1] - xs[0], ys[1] - ys[0]])
            node = np.rint(points / step).astype(np.int64)
            col = np.clip(node[:, 0], 0, len(xs) - 1)
            row = np.clip(node[:, 1], 0, len(ys) - 1)
            fixed = np.asarray(laid, dtype=bool)[row, col]
        z, street = seat_ground(
            streets, points + [ox, oy], z, loops, sizes, np.isin(face_layer, (ROAD, MOTORWAY, WALKWAY)),
            road=np.isin(face_layer, (ROAD, MOTORWAY)), stairs=stairs_of(areas), survey_at=ground_at, fixed=fixed,
        )
    if margins is not None:
        z = _on_the_margins(points + [ox, oy], z, loops, sizes, np.asarray(codes) == WALL_CODE, margins)
    # The terrain wears a material only where the BGT names it; the water's
    # bed, the walls' drop and what the BGT names nothing wear the aerial.
    named = np.isin(face_material, [MATERIAL_NAMES.index(m) for m in TERRAIN_MATERIALS])
    face_material = np.where((face_layer == TERRAIN) & ~named, -1, face_material)
    face_layer, cliffs = _no_kerb_down_a_cliff(points, z, loops, sizes, face_layer)
    face_layer, necks = _no_kerb_in_a_neck(points, loops, sizes, face_layer)
    face_layer, face_material, blunted = _blunt_walkway_tips(
        points, loops, sizes, face_layer, face_material,
    )

    # ---- the holes: built as regions, so their edges are the mesh's; gone --
    hole_face = np.asarray(codes) == HOLE_CODE
    opened, opened_m2 = None, 0.0
    if hole_face.any():
        opened, opened_m2 = _opened(points + [ox, oy], loops, sizes, hole_face)
        points, z, loops, sizes, (face_layer, face_material, face_part) = _without_faces(
            points, z, loops, sizes, hole_face, face_layer, face_material, face_part,
        )

    vertices = np.column_stack([points[:, 0] + ox, points[:, 1] + oy, z])
    edges, edge_on, vertex_on = _layer_outlines(loops, sizes, face_layer, len(points))
    mesh = TerrainMesh(
        vertices=vertices,
        measured_z=z.copy(),
        face_sizes=sizes.astype(np.int32),
        face_loops=loops,
        face_kind=face_layer.astype(np.int8),
        face_part=np.asarray(face_part, dtype=np.int8),
        vertex_on=vertex_on,
        edges=edges,
        edge_on=edge_on,
        grid_m=float(terrain.grid_m),
        locator_cell=8.0,
    )
    if opened is not None:
        # What was left out, so a check of the ground as one closed sheet can
        # tell a hole made on purpose from a crack.
        mesh.opened = opened
        mesh.mouths_m2 = opened_m2

    # ---- objects, named and grouped as the modellers do --------------------
    face_object, names, object_layer = _objects(face_layer, prefix=prefix)
    top = dict(lift)
    top[WALKWAY] = lift[WALKWAY] + float(walkway_raise_m)

    # ---- how well it fits -------------------------------------------------
    locator = mesh.locator()
    drawn = locator.interpolate(mesh.vertices[:, 2], grid_xy[:, 0] + ox, grid_xy[:, 1] + oy)
    error = np.abs(drawn - grid_z)
    # Under water the terrain is carved below the survey on purpose.
    wet = np.zeros(len(grid_xy), dtype=bool)
    if bodies:
        wet_area = shapely.union_all(np.array([b for b, _ in bodies], dtype=object))
        shapely.prepare(wet_area)
        wet = shapely.intersects_xy(wet_area, grid_xy[:, 0], grid_xy[:, 1])
    error = error[np.isfinite(error) & ~wet]
    quads = int((sizes == 4).sum())
    stats = {
        "faces": int(len(sizes)),
        "vertices": int(len(points)),
        "quad_share": round(quads / max(len(sizes), 1), 3),
        "tolerance_m": float(tolerance_m),
        "grid_error_max_m": round(float(error.max()), 3) if len(error) else 0.0,
        "grid_error_p95_m": round(float(np.percentile(error, 95)), 3) if len(error) else 0.0,
        "walkway_hairpins_removed": int(hairpins),
        "walkway_tips_blunted": int(blunted),
        "walkway_faces_down_a_cliff": int(cliffs),
        "walkway_faces_in_a_neck": int(necks),
        "holes_faces_left_out": int(hole_face.sum()),
        "holes_m2": round(float(opened_m2), 2),
        "retaining_walls": len(wall_bands),
        "wall_edge_points_set": int(walled),
        "points_under_bridges_set": int(shaded),
        "water_bodies": int(len(bodies)),
        **street,
        **mesh_stats,
        "faces_by_layer": {
            LAYER_NAMES[k]: int((face_layer == k).sum()) for k in LAYER_NAMES
        },
        "objects": {name: int((face_object == i).sum()) for i, name in enumerate(names)},
        "parts_on_bridges_or_tunnels": int(skipped_levels),
        **({"kerbs": kerbs} if kerbs is not None else {}),
        **timings,
        "seconds": round(time.time() - started, 1),
    }
    mesh.stats = dict(stats)
    LOG.info(
        "layered ground: terrain %d faces (%d%% quads), %d vertices, every grid node "
        "within %.2f m (95%% within %.2f m); %d objects; %s",
        len(sizes), round(100 * stats["quad_share"]), len(points),
        stats["grid_error_max_m"], stats["grid_error_p95_m"], len(names),
        ", ".join(f"{v} {k}" for k, v in stats["faces_by_layer"].items() if v),
    )
    return LayeredGround(
        mesh=mesh,
        face_material=face_material.astype(np.int64),
        face_object=face_object,
        object_names=names,
        object_layer=object_layer,
        terrain_name=f"{prefix}_Terrein",
        lift={k: float(v) for k, v in lift.items()},
        top={k: float(v) for k, v in top.items()},
        origin=(ox, oy),
        stats=stats,
    )


def _opened(xy, loops, sizes, faces):
    """The faces marked in `faces` as one shapely geometry, and their area."""
    import shapely

    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    polygons = [
        shapely.make_valid(shapely.Polygon(xy[loops[starts[f]: starts[f] + sizes[f]]]))
        for f in np.flatnonzero(faces)
    ]
    area = float(sum(p.area for p in polygons))
    return shapely.union_all(np.array(polygons, dtype=object)), area


def _without_faces(points, z, loops, sizes, drop, *per_face):
    """The mesh with the `drop` faces left out, and the points nothing uses
    any more; `per_face` arrays (or None) cut down to match."""
    keep = ~np.asarray(drop, dtype=bool)
    loops = np.asarray(loops)[np.repeat(keep, sizes)]
    sizes = np.asarray(sizes)[keep]
    used = np.zeros(len(points), dtype=bool)
    used[loops] = True
    remap = np.cumsum(used) - 1
    kept = tuple(None if a is None else np.asarray(a)[keep] for a in per_face)
    return points[used], np.asarray(z)[used], remap[loops], sizes, kept


def _on_the_margins(xy, z, loops, sizes, on_wall, margins):
    """The heights `z` with the corners of the faces on the yard's `margins`
    at the beds' height. Not those on a wall (`_wall_edges`), nor those a
    street or other ground beside the yard has as well."""
    import shapely

    xy = np.asarray(xy, dtype=np.float64)[:, :2]
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    centre = np.column_stack([np.bincount(face_of, xy[loops, k], len(sizes)) for k in (0, 1)])
    centre /= np.maximum(sizes, 1)[:, None]
    mine = shapely.contains_xy(margins.margins, centre[:, 0], centre[:, 1]) & ~on_wall
    corner = np.zeros(len(xy), dtype=bool)
    corner[loops[mine[face_of]]] = True
    other = np.zeros(len(xy), dtype=bool)
    other[loops[~mine[face_of]]] = True
    z = np.asarray(z, dtype=np.float64).copy()
    rows = np.flatnonzero(corner & ~other)
    bed = margins.margin_at(xy[rows, 0], xy[rows, 1])
    z[rows] = np.where(np.isfinite(bed), bed, z[rows])
    return z


def _wall_edges(xy, z, loops, sizes, on_wall, ground_at, *, reach_m: float = 0.8):
    """Every point of a retaining wall's region at the ground beside it.

    A point on the wall's edge is shared with the ground on one side: the
    street or the wharf. It takes that ground's height, read `reach_m` out
    towards each face beside it that is not wall, from the survey at its own
    half metre: the grid the mesher reads smooths a four-metre step into a
    slope. A point inside the region, shared with nothing else, takes the
    highest of its neighbours: it is under the wall's top. Returns the heights
    and how many points were set.
    """
    xy = np.asarray(xy, dtype=np.float64)[:, :2]
    z = np.asarray(z, dtype=np.float64).copy()
    sizes = np.asarray(sizes, dtype=np.int64)
    loops = np.asarray(loops, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    on_wall = np.asarray(on_wall, dtype=bool)
    centroids = np.zeros((len(sizes), 2))
    np.add.at(centroids, face_of, xy[loops])
    centroids /= sizes[:, None]
    wall_points = np.unique(loops[on_wall[face_of]])
    if not len(wall_points):
        return z, 0
    # For each wall point, the faces round it that are not wall.
    beside: dict[int, list[int]] = {}
    for loop in np.flatnonzero(np.isin(loops, wall_points) & ~on_wall[face_of]).tolist():
        beside.setdefault(int(loops[loop]), []).append(int(face_of[loop]))
    readings = []
    for point, faces in beside.items():
        out = centroids[faces] - xy[point]
        norm = np.hypot(out[:, 0], out[:, 1])
        out = out / np.maximum(norm, 1e-9)[:, None]
        at = xy[point] + out * reach_m
        readings.append((point, at, faces))
    if readings:
        flat = np.vstack([at for _, at, _ in readings])
        values = np.asarray(ground_at(flat[:, 0], flat[:, 1]), dtype=np.float64)
        k = 0
        for point, at, faces in readings:
            v = values[k:k + len(at)]
            k += len(at)
            if np.isfinite(v).any():
                z[point] = float(np.nanmedian(v))
            else:
                # No survey there: the ground's own points round it, off the wall.
                others = np.unique(np.concatenate([loops[starts[f]:starts[f] + sizes[f]] for f in faces]))
                others = others[~np.isin(others, wall_points)]
                if len(others):
                    z[point] = float(np.median(z[others]))
    inside = np.setdiff1d(wall_points, np.fromiter(beside.keys(), dtype=np.int64))
    for point in inside.tolist():
        faces = face_of[loops == point]
        near = np.unique(np.concatenate([loops[starts[f]:starts[f] + sizes[f]] for f in faces]))
        near = near[near != point]
        if len(near):
            z[point] = float(np.max(z[near]))
    return z, len(beside) + len(inside)


def _no_kerb_down_a_cliff(points, z, loops, sizes, face_layer, *, rounds: int = 12):
    """Walkway faces whose outline falls more than `CLIFF_M` at more than
    `CLIFF_GRADE` become road, in their own paving: what drops like that is a
    flight of steps or a bank, with no kerb down it.

    Between two planters by Utrecht Centraal a path 1 m wide falls 1.4 m in
    0.65 m, and the kerb's corner there stood a metre over the path. Round
    again, since the face beside may have the same cliff for an edge.
    Returns the layers and how many faces changed.
    """
    sizes, loops = np.asarray(sizes, dtype=np.int64), np.asarray(loops, dtype=np.int64)
    face_layer = np.asarray(face_layer, dtype=np.int64).copy()
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    after = np.arange(len(loops)) + 1
    after[starts + sizes - 1] = starts
    a, b = loops, loops[after]
    xy, z = np.asarray(points, dtype=np.float64)[:, :2], np.asarray(z, dtype=np.float64)
    fall = np.abs(z[a] - z[b])
    cliff = (fall > CLIFF_M) & (fall > CLIFF_GRADE * np.hypot(*(xy[a] - xy[b]).T))
    _, edge = np.unique(np.sort(np.column_stack([a, b]), axis=1), axis=0, return_inverse=True)
    edge, changed = edge.ravel(), 0
    for _ in range(rounds):
        walk = face_layer[face_of] == WALKWAY
        outline = walk & (np.bincount(edge[walk], minlength=int(edge.max()) + 1)[edge] == 1)
        faces = np.unique(face_of[outline & cliff])
        if not len(faces):
            break
        face_layer[faces] = ROAD
        changed += len(faces)
    return face_layer, changed


def _no_kerb_in_a_neck(points, loops, sizes, face_layer, *, rounds: int = 12):
    """Walkway faces at a corner whose kerb has no room become road, in their
    own paving.

    The curb generator sets the kerb's inner edge `SLIVER_M` in from the
    outline, mitred at a corner: off a street's corner that points into the
    walkway it lies further in, 0.63 m at one of 57 degrees. Where the edge of
    the model by the Maastunnel cuts the pavement round such a corner down to
    0.2 m, the kerb stood 0.42 m past it. A corner whose mitre lands more than
    `NECK_PAST_M` outside the walkway is one. Round again, since the outline
    left is a new one. Returns the layers and how many faces changed.
    """
    import shapely

    sizes, loops = np.asarray(sizes, dtype=np.int64), np.asarray(loops, dtype=np.int64)
    face_layer = np.asarray(face_layer, dtype=np.int64).copy()
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    after = np.arange(len(loops)) + 1
    after[starts + sizes - 1] = starts
    xy = np.asarray(points, dtype=np.float64)[:, :2]
    count, changed = len(xy), 0
    for _ in range(rounds):
        faces = np.flatnonzero(face_layer == WALKWAY)
        if not len(faces):
            break
        # The outline, walkway on the left, and its corners: one way in and one
        # way out. Two walkways meeting at a point are not one corner.
        walk = face_layer[face_of] == WALKWAY
        a, b = loops[walk], loops[after[walk]]
        edge = ~np.isin(a * count + b, b * count + a)
        a, b = a[edge], b[edge]
        along = xy[b] - xy[a]
        along /= np.maximum(np.hypot(*along.T), 1e-12)[:, None]
        inward = np.column_stack([-along[:, 1], along[:, 0]])
        comes, leaves = np.zeros((count, 2)), np.zeros((count, 2))
        comes[b], leaves[a] = inward, inward
        corner = np.flatnonzero((np.bincount(a, minlength=count) == 1) & (np.bincount(b, minlength=count) == 1))
        first, second = comes[corner], leaves[corner]
        turn = np.maximum(1.0 + (first * second).sum(axis=1), 1e-3)
        mitre = xy[corner] + SLIVER_M * (first + second) / turn[:, None]
        tree = shapely.STRtree(np.array(
            [shapely.Polygon(xy[loops[starts[f]: starts[f] + sizes[f]]]) for f in faces], dtype=object))
        (which, _), past = tree.query_nearest(shapely.points(mitre), return_distance=True, all_matches=False)
        tight = np.zeros(count, dtype=bool)
        tight[corner[which[past > NECK_PAST_M]]] = True
        hit = np.unique(face_of[walk & tight[loops]])
        if not len(hit):
            break
        face_layer[hit] = ROAD
        changed += len(hit)
    return face_layer, changed


def _blunt_walkway_tips(points, loops, sizes, face_layer, face_material, *,
                        limit_deg: float | None = None, rounds: int = 12):
    """Needles and slits in the walkway's outline, taken out after meshing.

    `_without_hairpins` takes the needles out of the BGT's outlines, but the
    mesher makes its own: an outline simplified one way on one side and
    another on the other leaves a wedge between them, and over the
    Ganzenmarkt one 0.6 m wide and 5 m long ended in a 7 degree tip, off
    which the curb generator's mitre flew 4.5 m. A tip is a vertex where the
    walkway's faces meet in less than `limit_deg` all told, and its walkway
    faces become whatever ground shares most edge with them. A slit is the
    same the other way round, a sliver of road into the walkway, and its
    faces become walkway. It goes round again, since the next vertex down
    may be the new tip.
    Returns the layers, the materials and how many faces changed hands.
    """
    limit_deg = HAIRPIN_DEG if limit_deg is None else float(limit_deg)
    sizes = np.asarray(sizes, dtype=np.int64)
    loops = np.asarray(loops, dtype=np.int64)
    face_layer = np.asarray(face_layer, dtype=np.int64).copy()
    face_material = np.asarray(face_material, dtype=np.int64).copy()
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    following = np.arange(len(loops)) + 1
    following[starts + sizes - 1] = starts
    previous = np.arange(len(loops)) - 1
    previous[starts] = starts + sizes - 1
    xy = np.asarray(points, dtype=np.float64)[:, :2]
    # The inside angle of every face at every one of its vertices, past 180
    # where a face is not convex: the turn from the edge in to the edge out,
    # read the way the face winds.
    into = xy[loops] - xy[loops[previous]]
    out = xy[loops[following]] - xy[loops]
    turn = np.arctan2(into[:, 0] * out[:, 1] - into[:, 1] * out[:, 0], (into * out).sum(axis=1))
    cross = xy[loops, 0] * xy[loops[following], 1] - xy[loops[following], 0] * xy[loops, 1]
    winding = np.sign(np.bincount(face_of, weights=cross, minlength=len(sizes)))
    winding[winding == 0] = 1.0
    corner = np.degrees(np.pi - turn * winding[face_of])
    # Each edge, by its two vertices, and the faces either side of it.
    pairs = np.sort(np.column_stack([loops, loops[following]]), axis=1)
    _, edge_id = np.unique(pairs, axis=0, return_inverse=True)
    edge_id = edge_id.ravel()
    order = np.argsort(edge_id, kind="stable")
    total_all = np.bincount(loops, weights=corner, minlength=len(xy))
    # A vertex the faces go all the way round; on the area's edge they do not.
    interior = total_all > 359.0
    changed = 0

    def across(face, want_walkway: bool):
        """(layer, material) of the faces across this face's edges."""
        out = []
        for loop in range(starts[face], starts[face] + sizes[face]):
            same = order[np.searchsorted(edge_id[order], edge_id[loop]):]
            for other in same[:4].tolist():
                if edge_id[other] != edge_id[loop]:
                    break
                neighbour = face_of[other]
                if neighbour != face and (face_layer[neighbour] == WALKWAY) == want_walkway:
                    out.append((int(face_layer[neighbour]), int(face_material[neighbour])))
        return out

    for _ in range(rounds):
        walk = face_layer[face_of] == WALKWAY
        total = np.bincount(loops[walk], weights=corner[walk], minlength=len(xy))
        touched = np.bincount(loops[walk], minlength=len(xy)) > 0
        # A needle of walkway: its faces meet in less than the limit.
        tips = touched & (total < limit_deg)
        # A slit into the walkway, the same needle the other way round: what
        # is not walkway meets in less than the limit, inside the area, and
        # the kerb's mitre runs away up it just the same.
        rest = total_all - total
        slits = touched & interior & (rest > 1e-6) & (rest < limit_deg)
        if not tips.any() and not slits.any():
            break
        moved = 0
        for face in np.unique(face_of[walk & tips[loops]]).tolist():
            found = across(face, want_walkway=False)
            if found:
                values, counts = np.unique(np.array(found), axis=0, return_counts=True)
                face_layer[face], face_material[face] = values[int(np.argmax(counts))]
                moved += 1
        for face in np.unique(face_of[~walk & slits[loops]]).tolist():
            found = across(face, want_walkway=True)
            if found:
                values, counts = np.unique(np.array(found), axis=0, return_counts=True)
                face_layer[face], face_material[face] = values[int(np.argmax(counts))]
                moved += 1
        if not moved:
            break
        changed += moved
    if changed:
        LOG.info("layered ground: %d faces at needle tips and slits in the walkway changed hands", changed)
    return face_layer, face_material, changed


def _simplify(pieces, tolerance_m: float, frame):
    """The outlines simplified together, so a shared edge stays shared."""
    import shapely

    if tolerance_m <= 0 or len(pieces) < 2:
        return pieces
    geoms = np.array([p for p, _ in pieces], dtype=object)
    codes = [k for _, k in pieces]
    try:
        simple = shapely.coverage_simplify(geoms, tolerance_m, simplify_boundary=False)
    except Exception as exc:  # noqa: BLE001 - simplification is an economy
        LOG.debug("layered ground: outlines not simplified: %s", exc)
        return pieces
    simple = shapely.set_precision(simple, GRID_SIZE)
    simple = shapely.orient_polygons(simple)
    out = []
    for polygon, code in zip(simple, codes):
        for part in _parts(polygon):
            if part.area > 1e-3:
                out.append((part, code))
    # Simplifying a valid coverage keeps it one; if it ever did not, the
    # unsimplified pieces are the safe answer.
    covered = float(sum(p.area for p, _ in out))
    if abs(covered - frame.area) > 1e-3 * frame.area:
        LOG.debug("layered ground: simplified outlines lost area; kept the originals")
        return pieces
    return out


def _islands(pieces):
    """Green pieces paving surrounds become islands: raised and kerbed."""
    import shapely

    layers = np.array([k // STRIDE for _, k in pieces])
    paved = np.flatnonzero(np.isin(layers, (ROAD, MOTORWAY, WALKWAY)))
    if not len(paved):
        return pieces
    paved_geoms = np.array([pieces[i][0] for i in paved], dtype=object)
    tree = shapely.STRtree(paved_geoms)
    out = list(pieces)
    for i, (polygon, code) in enumerate(pieces):
        if code // STRIDE != GRASS or polygon.area > ISLAND_MAX_M2:
            continue
        ring = polygon.exterior
        near = tree.query(polygon.buffer(0.05), predicate="intersects")
        if not len(near):
            continue
        around = shapely.union_all(paved_geoms[near]).buffer(0.05)
        if ring.intersection(around).length >= ISLAND_SHARE * ring.length:
            # Raised, in what grows on it.
            out[i] = (polygon, WALKWAY * STRIDE + code % STRIDE)
    return out


HAIRPIN_DEG = 20.0


# ... and how much area taking one corner away may move between pieces: a
# needle or a slit is trimmed, a footpath that tapers over twenty metres is not.
HAIRPIN_MAX_M2 = 2.0
# Below this a corner is trimmed whatever it moves: measured on the curb
# generator, a 2 degree tip throws its kerb 3 m, a 3 degree notch 10 m.
HAIRPIN_ALWAYS_DEG = 6.0
# A walkway narrower than twice this -- the kerb's width -- has no room for a
# kerb on each side; one no larger than SLIVER_MAX_M2 with a corner under
# HAIRPIN_ALWAYS_DEG is a sliver too.
SLIVER_M = 0.3
SLIVER_MAX_M2 = 50.0
# A kerb whose corner would land this far outside its walkway is not built
# (`_no_kerb_in_a_neck`).
NECK_PAST_M = 0.05
# An edge of pavement that falls this far, and steeper than this, has no kerb
# (`_no_kerb_down_a_cliff`).
CLIFF_M = 0.5
CLIFF_GRADE = 1.0


def _hairpins(polygon, limit_deg: float = HAIRPIN_DEG, max_m2: float | None = None) -> set:
    """Grid keys of the corners where an outline turns back on itself.

    With `max_m2`, only those whose triangle with the two corners either side
    -- what taking the corner away moves -- is no larger than that, unless
    the corner is sharper than `HAIRPIN_ALWAYS_DEG`.
    """
    keys = set()
    cos_limit = np.cos(np.radians(limit_deg))
    for ring in [polygon.exterior, *polygon.interiors]:
        c = np.asarray(ring.coords)[:-1, :2]
        if len(c) < 3:
            continue
        back = np.roll(c, 1, axis=0) - c
        ahead = np.roll(c, -1, axis=0) - c
        lengths = np.hypot(*back.T) * np.hypot(*ahead.T)
        cosine = np.where(
            lengths > 0, (back * ahead).sum(axis=1) / np.maximum(lengths, 1e-18), -1.0
        )
        sharp = cosine > cos_limit
        if max_m2 is not None:
            area = 0.5 * np.abs(back[:, 0] * ahead[:, 1] - back[:, 1] * ahead[:, 0])
            sharp &= (area <= max_m2) | (cosine > np.cos(np.radians(HAIRPIN_ALWAYS_DEG)))
        for point in c[sharp]:
            keys.add(tuple(np.rint(point / GRID_SIZE).astype(np.int64)))
    return keys


def _without_hairpins(pieces, limit_deg: float = HAIRPIN_DEG):
    """Walkway corners sharper than `limit_deg` taken out of every piece.

    The curb generator insets its kerb by mitring each corner, and at a
    corner of a few degrees the mitre runs away: at Hazeldonk a kerb vertex
    landed 825 m off a 2.7 degree needle tip in a footpath outline. The tip
    goes from the walkway and from whatever shares it, so the pieces still
    tile the area; the sliver changes hands. Returns the pieces and how many
    corners went.
    """
    import shapely

    def without(polygon, drop):
        rings = []
        for ring in [polygon.exterior, *polygon.interiors]:
            c = np.asarray(ring.coords)[:-1, :2]
            keys = [tuple(k) for k in np.rint(c / GRID_SIZE).astype(np.int64)]
            kept = c[[k not in drop for k in keys]]
            rings.append(kept)
        if len(rings[0]) < 3:
            return None
        made = shapely.Polygon(rings[0], [r for r in rings[1:] if len(r) >= 3])
        return made if made.is_valid and made.area > 0 else None

    removed = 0
    # Taking a needle's tip leaves the corner behind it as the new tip, so
    # this goes round until none is left.
    for _ in range(50):
        drop = set()
        for polygon, code in pieces:
            if code // STRIDE == WALKWAY:
                drop |= _hairpins(polygon, limit_deg, HAIRPIN_MAX_M2)
        if not drop:
            break
        # A corner whose removal would break any piece stays.
        for _ in range(len(drop) + 1):
            out, broken = [], set()
            for polygon, code in pieces:
                corners = {
                    tuple(k) for ring in [polygon.exterior, *polygon.interiors]
                    for k in np.rint(np.asarray(ring.coords)[:, :2] / GRID_SIZE).astype(np.int64)
                }
                if not corners & drop:
                    out.append((polygon, code))
                    continue
                made = without(polygon, drop)
                if made is None:
                    broken |= corners & drop
                out.append((made, code))
            if not broken:
                break
            drop -= broken
        if not drop or broken:
            break
        pieces = out
        removed += len(drop)

    # A walkway still with one, and too thin for a kerb either side -- or
    # small and with a corner sharp enough to throw its kerb -- is a sliver
    # that cannot lose its tip without vanishing: it joins the neighbour it
    # shares most outline with.
    walkways = [
        i for i, (p, k) in enumerate(pieces)
        if k // STRIDE == WALKWAY and _hairpins(p, limit_deg) and (
            shapely.maximum_inscribed_circle(p).length < SLIVER_M
            or (p.area <= SLIVER_MAX_M2 and _hairpins(p, HAIRPIN_ALWAYS_DEG))
        )
    ]
    if walkways:
        others = [i for i, (_, k) in enumerate(pieces) if k // STRIDE != WALKWAY]
        tree = shapely.STRtree(np.array([pieces[i][0] for i in others], dtype=object))
        pieces = list(pieces)
        for i in walkways:
            polygon = pieces[i][0]
            near = tree.query(polygon, predicate="intersects")
            shared = [
                (polygon.boundary.intersection(pieces[others[j]][0].boundary).length, others[j])
                for j in near
            ]
            if shared:
                _, best = max(shared)
                pieces[i] = (polygon, pieces[best][1])
                removed += 1
    return pieces, removed


def _layer_outlines(loops, sizes, face_layer, n_vertices):
    """Edges where the layer changes, tagged with the layers on either side."""
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    following = np.arange(len(loops)) + 1
    following[starts + sizes - 1] = starts
    face_of = np.repeat(np.arange(len(sizes)), sizes)
    pairs = np.sort(np.column_stack([loops, loops[following]]), axis=1)
    key = pairs[:, 0] * n_vertices + pairs[:, 1]
    order = np.argsort(key, kind="stable")
    key_sorted = key[order]
    same_next = np.zeros(len(key), dtype=bool)
    same_next[:-1] = key_sorted[1:] == key_sorted[:-1]
    a = order[:-1][same_next[:-1]]
    b = order[1:][same_next[:-1]]
    la = face_layer[face_of[a]]
    lb = face_layer[face_of[b]]
    differ = la != lb
    edges = pairs[a[differ]]
    # A bit per layer on either side: 1 << layer.
    edge_on = ((1 << la[differ]) | (1 << lb[differ])).astype(np.int32)
    vertex_on = np.zeros(n_vertices, dtype=np.int32)
    np.bitwise_or.at(vertex_on, edges[:, 0], edge_on)
    np.bitwise_or.at(vertex_on, edges[:, 1], edge_on)
    return edges.astype(np.int64), edge_on, vertex_on


def object_name(prefix: str, layer: int) -> str:
    """The one object a layer is: Hazeldonk_Wegen, Hazeldonk_Voetpaden."""
    return f"{prefix}_{LAYER_WORDS[layer]}"


def _objects(face_layer, *, prefix):
    """Which object each face belongs to: one per layer.

    The modellers used to have the ground split into an east and a west half
    round the middle and quadrants beyond, as their hand-made file is. With
    the model in hand they asked for it whole: they divide it themselves, for
    their own culling. The terrain's own faces belong to no layer object (-1).
    """
    names: list[str] = []
    layers: list[int] = []
    face_object = np.full(len(face_layer), -1, dtype=np.int64)
    for layer in (MOTORWAY, ROAD, WALKWAY, GRASS):
        members = np.flatnonzero(face_layer == layer)
        if not len(members):
            continue
        face_object[members] = len(names)
        names.append(object_name(prefix, layer))
        layers.append(layer)
    return face_object, names, layers


__all__ = [
    "FLUSH_BELOW_M",
    "GRASS",
    "GroundArea",
    "LAYER_NAMES",
    "LayeredGround",
    "MATERIAL_NAMES",
    "MOTORWAY",
    "ROAD",
    "STRIDE",
    "TERRAIN",
    "TERRAIN_MATERIALS",
    "WALKWAY",
    "build_layered_ground",
    "flush_walkways",
    "is_stair",
    "object_name",
]
