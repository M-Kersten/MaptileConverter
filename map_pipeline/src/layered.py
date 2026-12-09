"""The ground the way the modellers build it: one sheet, in layers they can grab.

The hand-made Hazeldonk model the modellers work from is built in layers,
each a separate object a person can grab:

* **Terrain**: yards, gravel, sand and bare earth in their own materials,
  and the photo only where the BGT says nothing (under the buildings).
* **Roads, the motorway, walkways and grass**, each a separate set of faces,
  each face in the material the BGT names for it (`classify`).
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
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .elevation import mesh_survey_error
from .harbour import HarbourSet, build_harbour
from .terrain_mesh import (
    GRID_SIZE,
    TerrainMesh,
    _parts,
    _polygonal,
    _regions,
)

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

# The ground's materials, rows of the material table (src/materials.py), in
# the order of their slot in a face code. Beton is also the kerbs'.
MATERIAL_NAMES = (
    "Asfalt", "Bakstenen", "Fietspad", "Verharding", "Beton_Geel", "Beton", "Gras",
    "Klinkers_Grijs", "Grind", "Aarde", "Bosgrond", "Zand", "Beplanting",
)
# A face code is layer * SLOTS + slot: slot 0 is the photo, which only the
# terrain wears where the BGT says nothing, and slot i + 1 MATERIAL_NAMES[i].
SLOTS = 32

# What the BGT's words for a surface are drawn in. The finest word decides:
# plus_fysiek_voorkomen, then fysiek_voorkomen (a water part's type). The
# two that say only how a surface is paved, not with what, are the use's
# (`_PAVED`). Read off the four golden areas and the BGT's lists.
WORD_MATERIALS = {
    "asfalt": "Asfalt", "cementbeton": "Beton", "kunststof": "Verharding",
    "gebakken klinkers": "Bakstenen", "sierbestrating": "Bakstenen",
    "betonstraatstenen": "Klinkers_Grijs", "tegels": "Beton_Geel",
    "beton element": "Beton_Geel",
    "half verhard": "Grind", "grasklinkers": "Grind", "grind": "Grind", "gravel": "Grind",
    "puin": "Grind", "schelpen": "Grind",
    "onverhard": "Aarde", "zand": "Zand", "boomschors": "Beplanting",
    # A yard: on the photo, a tenth as green as the lawns beside it.
    "erf": "Klinkers_Grijs",
    "groenvoorziening": "Gras", "gras- en kruidachtigen": "Gras", "grasland overig": "Gras",
    "grasland agrarisch": "Gras", "fruitteelt": "Gras", "moeras": "Gras",
    "rietland": "Gras", "kwelder": "Gras", "oever, slootkant": "Gras",
    "planten": "Beplanting", "heesters": "Beplanting", "bodembedekkers": "Beplanting",
    "struikrozen": "Beplanting", "struiken": "Beplanting",
    "bosplantsoen": "Bosgrond", "loofbos": "Bosgrond", "naaldbos": "Bosgrond",
    "gemengd bos": "Bosgrond", "houtwal": "Bosgrond", "heide": "Bosgrond",
    "bouwland": "Aarde", "boomteelt": "Aarde", "slik": "Aarde", "duin": "Zand",
}
# Paving the BGT does not name, by what it is for: (closed, open). A street
# is asphalt or concrete pavers, a footpath asphalt or tiles, a forecourt or
# a hard verge the grey of other paving or pavers.
_PAVED = {
    "road": ("Asfalt", "Klinkers_Grijs"),
    "walkway": ("Asfalt", "Beton_Geel"),
    "other": ("Verharding", "Klinkers_Grijs"),
}
# The materials a road is laid out for: rungs straight across, kerb to kerb.
ROADWAY = ("Asfalt", "Bakstenen", "Fietspad", "Klinkers_Grijs", "Beton")
# What grows: drawn on the grass layer wherever the BGT puts it.
GREEN = ("Gras", "Beplanting", "Bosgrond")
FOOTPATH_WORDS = ("voetpad", "voetgangersgebied")

# Which outline wins where two overlap, best first; within a layer, by
# material. The BGT is a partition, so this only settles the slivers where
# two surveys disagree.
LAYER_PRIORITY = (MOTORWAY, ROAD, WALKWAY, GRASS, TERRAIN)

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
# terrain code of its own only so the mesher can tell it apart; it comes out
# as terrain with the photo.
WATER_CODE = TERRAIN * SLOTS + SLOTS - 1
# How far under the water level the bed of a ditch is cut. No water surface
# is drawn over it, so this is the dip itself, not a depth for a plane to
# hide: enough to read as a ditch from the air.
DITCH_DEPTH_M = 0.6


def _code(layer: int, material: str | None = None) -> int:
    return layer * SLOTS + (0 if material is None else 1 + MATERIAL_NAMES.index(material))


def _split_code(code):
    """The layer and the MATERIAL_NAMES index of codes; -1 is the photo."""
    code = np.asarray(code, dtype=np.int64)
    slot = code % SLOTS
    return code // SLOTS, np.where(slot == SLOTS - 1, -1, slot - 1)


def _priority(code: int) -> tuple:
    layer, slot = divmod(code, SLOTS)
    name = MATERIAL_NAMES[slot - 1] if 0 < slot <= len(MATERIAL_NAMES) else ""
    # A road's own paving before a walkway; other paving after it.
    rank = LAYER_PRIORITY.index(layer)
    if layer == ROAD and name not in ROADWAY:
        rank = LAYER_PRIORITY.index(WALKWAY) + 0.5
    if code == WATER_CODE:  # after the paving, so a road over a culvert stays a road
        rank = LAYER_PRIORITY.index(GRASS) - 0.5
    return rank, slot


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


def classify(collection: str, properties: dict, unknown=None) -> tuple[int, str] | None:
    """``(layer, material)`` for one BGT polygon; None leaves it to the terrain.

    The motorway is apart because the modellers keep it apart. Footpaths and
    paved traffic islands are walkways: the curb generator raises them. Green
    traffic islands start as grass and become islands when paving surrounds
    them (`ISLAND_SHARE`). Paving that is no road -- a forecourt, a hard verge
    -- is laid flat with the roads, without kerbs. What is not paved -- a
    yard, gravel, sand, a track -- is the terrain's, in its own material.
    The material is the finest word the BGT gives (`WORD_MATERIALS`); a word
    it has not got is counted into `unknown` and drawn as the use's paving.
    """
    functie = str(properties.get("functie") or "").strip().lower()
    physical = str(properties.get("fysiek_voorkomen") or properties.get("type") or "")
    physical = physical.strip().lower()
    plus = str(properties.get("plus_fysiek_voorkomen") or "").strip().lower()

    if collection == "wegdeel":
        use = "walkway" if any(w in functie for w in FOOTPATH_WORDS) else "road"
        layer = WALKWAY if use == "walkway" else ROAD
        if "rijbaan" in functie and ("autosnelweg" in functie or "autoweg" in functie):
            layer = MOTORWAY
    elif collection == "ondersteunendwegdeel":
        use, layer = ("walkway", WALKWAY) if "verkeerseiland" in functie else ("other", ROAD)
    elif collection == "onbegroeidterreindeel":
        use, layer = "other", ROAD
    elif collection in ("begroeidterreindeel", "ondersteunendwaterdeel"):
        use, layer = "other", GRASS
    else:
        return None
    closed, open_ = _PAVED[use]
    if physical == "gesloten verharding" or physical == "open verharding":
        default = closed if physical == "gesloten verharding" else open_
    elif physical in WORD_MATERIALS:
        default = WORD_MATERIALS[physical]
        # Not paving: green is grass, anything else the terrain's own.
        if collection != "wegdeel" and default in GREEN:
            layer = GRASS
        elif layer != GRASS:
            layer = TERRAIN
    else:
        default = closed
        if unknown is not None:
            unknown[(collection, physical)] += 1
    material = WORD_MATERIALS.get(plus, default) if plus else default
    if plus and plus not in WORD_MATERIALS and unknown is not None:
        unknown[(collection, plus)] += 1
    if "fietspad" in functie and layer == ROAD:
        material = "Fietspad"  # a cycle path is red, whatever it is made of
    return layer, material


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
        return out.reshape(shape)

    def to_npz_fields(self) -> dict:
        fields = self.mesh.to_npz_fields()
        fields.update(
            face_layer=np.asarray(self.mesh.face_kind, dtype=np.int8),
            face_material=self.face_material.astype(np.int16),
            face_object=self.face_object.astype(np.int32),
            # Plain unicode arrays: Blender reads these without pickle.
            object_names=np.array(self.object_names or [""], dtype=str),
            object_layer=np.array(self.object_layer or [0], dtype=np.int8),
            object_lift=np.array(
                [self.lift.get(layer, 0.0) for layer in (self.object_layer or [0])],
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
) -> LayeredGround:
    """The terrain and its layers, from the survey and the BGT areas.

    `tolerance_m` is how far the terrain may be from the survey where it is
    simplified; `outline_m` how far a simplified outline may stray from the
    BGT's. `water` is the WaterBody list: carved into the terrain as ditches
    and canals `ditch_depth_m` below their level. Each layer is one object;
    the modellers divide the model themselves.

    `square_m` is the size of the grid squares and the spacing of the
    stations along every outline (`layered_mesh.NEAR_CELL_M` if not given),
    the same everywhere; a whole number of survey grid squares. The terrain
    is laid out in quads (`layered_mesh`).
    """
    import shapely

    started = time.time()
    lift = {**DEFAULT_OFFSETS, **(lift or {})}
    xs = np.asarray(terrain.xs, dtype=np.float64)
    ys = np.asarray(terrain.ys, dtype=np.float64)
    ox, oy = float(xs[0]), float(ys[0])
    width, height = float(xs[-1] - ox), float(ys[-1] - oy)
    frame = shapely.box(0.0, 0.0, width, height)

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
    layers = [
        (code, _polygonal(shapely.union_all(np.array(by_code[code], dtype=object))))
        for code in sorted(by_code, key=_priority)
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
    points_rd, sizes, loops, codes, face_part, mesh_stats = quad_terrain(
        terrain, pieces, bodies, codes_wet=WATER_CODE,
        depth_m=float(ditch_depth_m), tolerance_m=float(tolerance_m),
        # Roads get rows wide enough to ladder straight across;
        # forecourts and footpaths the grid's, yards and fields the land's.
        paved_codes={_code(layer, m) for layer in (MOTORWAY, ROAD) for m in ROADWAY},
        narrow_codes={_code(WALKWAY, m) for m in MATERIAL_NAMES if m not in GREEN}
        | {_code(ROAD, m) for m in MATERIAL_NAMES if m not in ROADWAY},
        quays=quays,
        **({"near_m": float(square_m)} if square_m else {}),
    )
    timings["terrain_s"] = round(time.time() - t, 1)
    points = points_rd[:, :2] - [ox, oy]
    z = points_rd[:, 2].copy()
    face_layer, face_material = _split_code(codes)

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
        "water_bodies": int(len(bodies)),
        **mesh_stats,
        "faces_by_layer": {
            LAYER_NAMES[k]: int((face_layer == k).sum()) for k in LAYER_NAMES
        },
        "objects": {name: int((face_object == i).sum()) for i, name in enumerate(names)},
        "parts_on_bridges_or_tunnels": int(skipped_levels),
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

    layers = np.array([k // SLOTS for _, k in pieces])
    paved = np.flatnonzero(np.isin(layers, (ROAD, MOTORWAY, WALKWAY)))
    if not len(paved):
        return pieces
    paved_geoms = np.array([pieces[i][0] for i in paved], dtype=object)
    tree = shapely.STRtree(paved_geoms)
    out = list(pieces)
    for i, (polygon, code) in enumerate(pieces):
        if code // SLOTS != GRASS or polygon.area > ISLAND_MAX_M2:
            continue
        ring = polygon.exterior
        near = tree.query(polygon.buffer(0.05), predicate="intersects")
        if not len(near):
            continue
        around = shapely.union_all(paved_geoms[near]).buffer(0.05)
        if ring.intersection(around).length >= ISLAND_SHARE * ring.length:
            out[i] = (polygon, WALKWAY * SLOTS + code % SLOTS)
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
            if code // SLOTS == WALKWAY:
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
        if k // SLOTS == WALKWAY and _hairpins(p, limit_deg) and (
            shapely.maximum_inscribed_circle(p).length < SLIVER_M
            or (p.area <= SLIVER_MAX_M2 and _hairpins(p, HAIRPIN_ALWAYS_DEG))
        )
    ]
    if walkways:
        others = [i for i, (_, k) in enumerate(pieces) if k // SLOTS != WALKWAY]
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


# ---------------------------------------------------------------------------
# The stage, and what it hands the Blender stage
# ---------------------------------------------------------------------------


def build_ground(
    bbox,
    work_dir: Path,
    *,
    layered_cfg: dict,
    surfaces_cfg: dict,
    terrain,
    surfaces,
    level_dsm=None,
) -> tuple[LayeredGround, HarbourSet]:
    """The terrain and ground layers stage, and the harbour along its water.

    The modellers' ground: a coarse terrain within tolerance of the survey,
    the roads, walkways and grass lying on it as objects of their own. Built
    before anything is placed, which then stands on whichever layer is under
    it, so `terrain.mesh` and `terrain.layers` become this ground and both are
    saved. `layered_cfg` and `surfaces_cfg` are the config's sections,
    `level_dsm` the surface model the water levels were read from.
    """
    curb = layered_cfg["curb"]
    ground = build_layered_ground(
        terrain,
        surfaces.areas,
        prefix=str(layered_cfg["prefix"]),
        tolerance_m=float(layered_cfg["tolerance_m"]),
        outline_m=float(layered_cfg["outline_m"]),
        walkway_raise_m=(
            float(curb["height_m"]) - float(curb["height_offset_curb_m"])
            if layered_cfg.get("kerbs", True)
            else 0.0
        ),
        # Carved in as ditches and canals; no water surface is drawn.
        water=surfaces.water,
        quays=surfaces.quays,
        ditch_depth_m=float(layered_cfg["ditch_depth_m"]),
        square_m=float(layered_cfg["square_m"]),
    )
    terrain.mesh = ground.mesh
    terrain.layers = ground
    ground.save(work_dir)
    error = mesh_survey_error(terrain, tolerance_m=float(layered_cfg["tolerance_m"]))
    if error:
        terrain.survey_error = error
        LOG.info(
            "terrain within %.3f m of the survey on 95%% of the ground, %.3f m on 99%%",
            error["p95_m"],
            error["p99_m"],
        )
    terrain.save(work_dir)

    harbour = HarbourSet()
    if surfaces.water and bool(layered_cfg.get("harbour", True)):
        # Quay faces, jetties, pontoons and mooring posts, at the water
        # levels the surfaces read and the ground just built.
        harbour = build_harbour(
            bbox,
            work_dir,
            water=surfaces.water,
            quays=surfaces.quays,
            surface_at=ground.surface_at,
            dsm_path=level_dsm,
            fetch_kwargs={
                "page_limit": int(surfaces_cfg["page_limit"]),
                "timeout": float(surfaces_cfg["timeout_s"]),
                "max_retries": int(surfaces_cfg["max_retries"]),
                "max_pages": int(surfaces_cfg["max_pages"]),
            },
        )
    return ground, harbour


def ground_scene(layered_cfg: dict, ground: LayeredGround, harbour: HarbourSet) -> dict:
    """The `layered` section of `scene.json`: what the Blender stage needs to
    build the ground, the water and the harbour."""
    curb = layered_cfg["curb"]
    return {
        "file": "layered_ground.npz",
        "prefix": str(layered_cfg["prefix"]),
        "kerbs": bool(layered_cfg.get("kerbs", True)),
        # The curb generator's own inputs, by the names its interface uses.
        "curb": {
            "Width": float(curb["width_m"]),
            "Height": float(curb["height_m"]),
            "Height Offset Curb": float(curb["height_offset_curb_m"]),
            "Curb Slant": float(curb["slant"]),
            "Bevel": float(curb["bevel_m"]),
            "Bevel Inner": float(curb["bevel_inner_m"]),
            "Walkway Height Offset": float(curb["walkway_height_offset_m"]),
            "Bevel Curb Outer": bool(curb["bevel_curb_outer"]),
            "Bevel Curb Inner": bool(curb["bevel_curb_inner"]),
            "Smooth by Angle": math.radians(float(curb["smooth_angle_deg"])),
        },
        "water_surface": bool(layered_cfg.get("water_surface", True)),
        "harbour": "harbour.npz" if len(harbour) else "",
        "water_level_offset_m": float(layered_cfg.get("water_level_offset_m", 0.0)),
        "walkway_material": str(curb.get("walkway_material") or ""),
        "curb_material": str(curb.get("curb_material") or "Beton"),
        "stats": {
            k: v for k, v in ground.stats.items()
            if k in ("faces", "vertices", "quad_share", "grid_error_max_m")
        },
    }


__all__ = [
    "GRASS",
    "GroundArea",
    "LAYER_NAMES",
    "LayeredGround",
    "MATERIAL_NAMES",
    "MOTORWAY",
    "ROAD",
    "TERRAIN",
    "WALKWAY",
    "build_ground",
    "build_layered_ground",
    "classify",
    "ground_scene",
    "object_name",
]
