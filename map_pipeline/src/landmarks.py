"""What the registers say a building is: a church, a tower, a monument.

3DBAG gives every building its shape and the BAG its use, and neither says
that one of them is a church. The facade stage then has to guess from height,
age and a missing storey count, and a low church comes out as a row of
houses. Two registers know better:

* **TOP10NL** (Kadaster, CC BY 4.0) types its buildings: kerk, toren,
  klokkentoren, watertoren, kas, parkeergarage, stationsgebouw. Over the
  Utrecht square kilometre 8 churches, 5 towers and the Domtoren by name.
  Its polygons are generalised, though, and a church in a block is often
  drawn as one polygon with the block ("huizenblok|kerk"), so a type only
  passes to a building that is most of its polygon.
* **The national monument register** (Rijksdienst voor het Cultureel
  Erfgoed, CC0) places every rijksmonument with its category: 549 over the
  same square, 21 of them religious buildings. A monument point inside a
  building's footprint is exact where TOP10NL is not.

A building either names says is a church gets the church facade, whatever
its storey count. Every rijksmonument carries its number into the model, as a
custom property next to the BAG id, and keeps a historic wall when the BAG
gives it no year.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geo import BBox
from .kinds import TOP10NL_KINDS

LOG = logging.getLogger(__name__)

TOP10NL_URL = "https://api.pdok.nl/kadaster/brt-top10nl/ogc/v1/collections"
RCE_WFS_URL = "https://data.geo.cultureelerfgoed.nl/openbaar/wfs"
RIVM_WFS_URL = "https://data.rivm.nl/geo/alo/wfs"

# What each TOP10NL type does to a building.
WORSHIP = frozenset({"kerk", "kapel", "moskee", "synagoge", "klooster"})
TOWERS = frozenset({"toren", "klokkentoren", "watertoren", "vuurtoren", "kasteel"})
SHEDS = frozenset({
    "parkeerdak, parkeerdek, parkeergarage", "fabriek", "kas, warenhuis",
    "loods", "silo", "gemaal", "elektriciteitscentrale", "werf",
})
# Every type that says something: those, and every type src/kinds.py names a
# kind for (school, windmill, greenhouse, tank).
SPECIAL = WORSHIP | TOWERS | SHEDS | frozenset({"stationsgebouw", "gemeentehuis"}) | frozenset(TOP10NL_KINDS)

# A building has to be at least this much of a TOP10NL polygon to take its
# type: a church inside a block polygon is not the whole block.
SHARE_OF_POLYGON = 0.5


@dataclass
class Monument:
    xy: tuple[float, float]
    number: int
    category: str
    subcategory: str


@dataclass
class TypedArea:
    polygon: object
    types: tuple[str, ...]
    name: str


@dataclass
class Turbine:
    xy: tuple[float, float]
    hub_m: float
    rotor_m: float
    model: str


@dataclass
class Landmarks:
    areas: list[TypedArea] = field(default_factory=list)
    monuments: list[Monument] = field(default_factory=list)
    turbines: list[Turbine] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.areas or self.monuments or self.turbines)


def parse_top10(features: list[dict]) -> list[TypedArea]:
    import shapely
    from shapely.geometry import shape

    out = []
    for feature in features:
        props = feature.get("properties") or {}
        types = tuple(t.strip() for t in str(props.get("typegebouw") or "").split("|") if t.strip())
        if not any(t in SPECIAL for t in types):
            continue
        try:
            geometry = shape(feature.get("geometry") or {})
        except Exception:  # noqa: BLE001
            continue
        if geometry.is_empty or geometry.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        if not geometry.is_valid:
            geometry = shapely.make_valid(geometry)
        out.append(TypedArea(geometry, types, str(props.get("naam") or "")))
    return out


def parse_monuments(features: list[dict]) -> list[Monument]:
    out = []
    for feature in features:
        props = feature.get("properties") or {}
        coords = (feature.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        try:
            number = int(props.get("rijksmonument_nummer"))
        except (TypeError, ValueError):
            continue
        out.append(
            Monument(
                xy=(float(coords[0]), float(coords[1])),
                number=number,
                category=str(props.get("hoofdcategorie") or ""),
                subcategory=str(props.get("subcategorie") or "").strip(),
            )
        )
    return out


def fetch_landmarks(
    bbox: BBox, *, cache_dir: Path | None = None, timeout: float = 120.0,
    top10_url: str = TOP10NL_URL, rce_url: str = RCE_WFS_URL,
) -> Landmarks:
    """TOP10NL's typed buildings and the rijksmonumenten in `bbox`. Either
    being away costs its improvement and nothing else."""
    import gzip
    import json

    from .http_util import get_with_retry, short_error
    from .ogcapi import fetch_items

    result = Landmarks()
    try:
        features = fetch_items(
            f"{top10_url}/gebouw_vlak/items", bbox, description="TOP10NL buildings",
            timeout=timeout, cache_dir=cache_dir, cache_name="top10nl_gebouw",
        )
        result.areas = parse_top10(features)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("could not read TOP10NL buildings (%s)", short_error(exc))

    cache = None
    if cache_dir is not None:
        key = f"{bbox.xmin:.1f}_{bbox.ymin:.1f}_{bbox.xmax:.1f}_{bbox.ymax:.1f}"
        cache = Path(cache_dir) / f"rce_monuments_{key}.json.gz"
    try:
        if cache is not None and cache.is_file():
            with gzip.open(cache, "rt", encoding="utf-8") as handle:
                features = json.load(handle)
        else:
            response = get_with_retry(
                rce_url,
                params={
                    "service": "WFS", "version": "2.0.0", "request": "GetFeature",
                    "typeNames": "openbaar:rijksmonumentpunten",
                    "outputFormat": "application/json", "srsName": "EPSG:28992",
                    "bbox": f"{bbox.xmin},{bbox.ymin},{bbox.xmax},{bbox.ymax},EPSG:28992",
                    "count": 20000,
                },
                timeout=timeout, max_retries=3, description="monument register",
            )
            features = response.json().get("features") or []
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(cache, "wt", encoding="utf-8") as handle:
                    json.dump(features, handle)
        result.monuments = parse_monuments(features)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("could not read the monument register (%s)", short_error(exc))

    try:
        response = get_with_retry(
            RIVM_WFS_URL,
            params={
                "service": "WFS", "version": "2.0.0", "request": "GetFeature",
                "typeNames": "alo:rivm_windturbines_ashoogte_actueel",
                "outputFormat": "application/json", "srsName": "EPSG:28992",
                "bbox": f"{bbox.xmin},{bbox.ymin},{bbox.xmax},{bbox.ymax},EPSG:28992",
                "count": 2000,
            },
            timeout=timeout, max_retries=3, description="wind turbine register",
        )
        result.turbines = parse_turbines(response.json().get("features") or [])
    except Exception as exc:  # noqa: BLE001
        LOG.warning("could not read the wind turbine register (%s)", short_error(exc))

    LOG.info(
        "landmarks: %d typed buildings in TOP10NL, %d rijksmonumenten, %d wind turbines",
        len(result.areas), len(result.monuments), len(result.turbines),
    )
    return result


def parse_turbines(features: list[dict]) -> list[Turbine]:
    out = []
    for feature in features:
        props = feature.get("properties") or {}
        coords = (feature.get("geometry") or {}).get("coordinates") or []
        try:
            hub, rotor = float(props.get("ash")), float(props.get("diam"))
        except (TypeError, ValueError):
            continue
        if len(coords) < 2 or not (5.0 <= hub <= 250.0) or not (2.0 <= rotor <= 250.0):
            continue
        out.append(Turbine((float(coords[0]), float(coords[1])), hub, rotor, str(props.get("wt_type") or "")))
    return out


# --------------------------------------------------------------------------
# Sails and rotors
# --------------------------------------------------------------------------

# Which way sails and rotors face: into the prevailing south-westerly.
WIND_FROM_DEG = 225.0


def _box(start, end, width: float, depth: float, up) -> np.ndarray:
    """A box from `start` to `end`, `width` across in the `up` x direction
    plane and `depth` along `up`, as twelve outward triangles."""
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    along = end - start
    length = float(np.linalg.norm(along))
    if length < 1e-6:
        return np.zeros((0, 3, 3))
    along /= length
    up = np.asarray(up, dtype=np.float64)
    side = np.cross(up, along)
    if np.linalg.norm(side) < 1e-6:
        side = np.cross([1.0, 0.0, 0.0], along)
    side /= np.linalg.norm(side)
    normal = np.cross(along, side)
    a, b = side * width / 2.0, normal * depth / 2.0
    corners = [start - a - b, start + a - b, start + a + b, start - a + b,
               end - a - b, end + a - b, end + a + b, end - a + b]
    faces = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
    ]
    triangles = np.array([[corners[i], corners[j], corners[k]] for i, j, k in faces])
    # Outward, whatever handedness the frame came out with.
    centre = (start + end) / 2.0
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    flip = ((triangles.mean(axis=1) - centre) * normals).sum(axis=1) < 0
    triangles[flip] = triangles[flip][:, ::-1]
    return triangles


def _rotor_frame():
    facing = np.radians(WIND_FROM_DEG)
    out = np.array([np.sin(facing), np.cos(facing), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    across = np.cross(up, out)
    return out, up, across


def windmill_sails(building) -> np.ndarray:
    """Four sails on a windmill's cap, facing the prevailing wind, at rest in
    a cross. 3DBAG has the body and the cap; nothing scanned the sails."""
    shape = footprint(building)
    if shape is None:
        return np.zeros((0, 3, 3))
    ground, top = float(building.ground_z_nap), float(building.roof_max_nap)
    height = top - ground
    if height < 6.0:
        return np.zeros((0, 3, 3))
    centre = np.array([shape.centroid.x, shape.centroid.y])
    radius_body = float(np.sqrt(shape.area / np.pi))
    out, up, across = _rotor_frame()
    hub = np.array([*(centre + out[:2] * (radius_body + 0.8)), top - 1.5])
    reach = float(np.clip(0.45 * height + 2.0, 6.0, 14.0))
    reach = min(reach, hub[2] - ground - 0.4)
    if reach < 3.0:
        return np.zeros((0, 3, 3))
    pieces = [_box(np.array([*centre, top - 1.5]), hub + out * 0.5, 0.5, 0.5, up)]
    for angle in (45.0, 135.0, 225.0, 315.0):
        direction = np.cos(np.radians(angle)) * across + np.sin(np.radians(angle)) * up
        tip = hub + direction * reach
        pieces.append(_box(hub, tip, 0.35, 0.35, out))
        # The lattice: a narrow board along the outer three quarters, to one
        # side of the stock, as the sail frame is.
        side = np.cross(out, direction)
        base = hub + direction * reach * 0.22 + side * 1.0
        pieces.append(_box(base, tip + side * 1.0, 1.7, 0.08, out))
    return np.concatenate(pieces)


def _cylinder(base, top, r0: float, r1: float, sides: int = 16) -> np.ndarray:
    """A tapered vertical tube, closed at the top, faces outward."""
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    ring = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(sides)])
    low = np.asarray(base, dtype=np.float64) + ring * r0
    high = np.asarray(top, dtype=np.float64) + ring * r1
    triangles = []
    for k in range(sides):
        n = (k + 1) % sides
        triangles.append([low[k], low[n], high[n]])
        triangles.append([low[k], high[n], high[k]])
    for k in range(1, sides - 1):
        triangles.append([high[0], high[k], high[k + 1]])
    return np.asarray(triangles)


def turbine_mesh(turbine: Turbine, ground_nap: float) -> np.ndarray:
    """A tower, a nacelle and three blades, from the register's hub height
    and rotor diameter."""
    out, up, across = _rotor_frame()
    base = np.array([turbine.xy[0], turbine.xy[1], ground_nap])
    hub = base + up * turbine.hub_m
    radius = turbine.rotor_m / 2.0
    tower_r = max(0.6, 0.022 * turbine.hub_m)
    pieces = [
        _cylinder(base, hub - up * radius * 0.03, tower_r, tower_r * 0.6),
        _box(hub - out * radius * 0.1, hub + out * radius * 0.12, radius * 0.06, radius * 0.06, up),
    ]
    face = hub + out * radius * 0.14
    for angle in (90.0, 210.0, 330.0):
        direction = np.cos(np.radians(angle)) * across + np.sin(np.radians(angle)) * up
        pieces.append(_box(face, face + direction * radius, radius * 0.06, radius * 0.015, out))
    return np.concatenate(pieces)


def landmark_meshes(buildings, landmarks: Landmarks, terrain) -> dict[str, np.ndarray]:
    """Windmill sails and wind turbines, as triangles in RD and NAP."""
    sails, turbines = [], []
    for building in getattr(buildings, "buildings", None) or []:
        if getattr(building, "kind", "") == "windmill":
            sails.append(windmill_sails(building))
    for turbine in landmarks.turbines if landmarks else []:
        ground = float(np.asarray(terrain.sample(np.array([turbine.xy[0]]), np.array([turbine.xy[1]])))[0])
        turbines.append(turbine_mesh(turbine, ground))
    out = {}
    if sails and any(len(s) for s in sails):
        out["sails"] = np.concatenate([s for s in sails if len(s)])
    if turbines:
        out["turbines"] = np.concatenate(turbines)
    return out


def footprint(building):
    """A building's footprint, from its roof triangles seen from above."""
    import shapely

    roof = np.asarray(getattr(building, "roof_tris", []), dtype=np.float64)
    if roof.ndim != 3 or not len(roof):
        return None
    triangles = shapely.polygons(roof[:, :, :2])
    triangles = triangles[shapely.area(triangles) > 1e-6]
    if not len(triangles):
        return None
    shape = shapely.union_all(triangles)
    return None if shape.is_empty else shape


class BuildingIndex:
    """The buildings' footprints, indexed: which building a point is in or
    stands against."""

    def __init__(self, owners):
        import shapely

        self.shapes, self.owners = [], []
        for i, building in enumerate(owners):
            shape = footprint(building)
            if shape is not None:
                self.shapes.append(shape)
                self.owners.append(i)
        self.tree = shapely.STRtree(np.array(self.shapes, dtype=object)) if self.shapes else None

    def nearest(self, xy, within: float) -> int:
        """The index of the building nearest `xy`, inside counting as 0 m,
        within `within` metres; -1 for none."""
        import shapely

        point = shapely.Point(float(xy[0]), float(xy[1]))
        hits = self.tree.query(point, predicate="dwithin", distance=within) if self.tree else ()
        if not len(hits):
            return -1
        return self.owners[int(min(hits, key=lambda i: self.shapes[int(i)].distance(point)))]


# A named point with one of these is someone in the building: a shop, a cafe,
# an office, a hotel.
OCCUPANT_KEYS = ("shop", "amenity", "office", "craft", "tourism", "leisure", "healthcare")


def occupant_name(tags: dict) -> str:
    """The name of the business or service an OpenStreetMap point is, or ""."""
    name = str(tags.get("name") or "").strip()
    if name and any(key in tags for key in OCCUPANT_KEYS):
        return name[:64]
    return ""


@dataclass(frozen=True)
class Place:
    """A named point in or against a building: its name, where it is (RD),
    the lowest floor it is on (0 the street's, None where untagged) and the
    building's index."""

    name: str
    xy: tuple
    level: float | None
    building: int


def level_of(tags: dict) -> float | None:
    """The lowest floor an OpenStreetMap `level` names ("0;1" is 0), or None."""
    found = []
    for part in str(tags.get("level") or "").replace(",", ";").split(";"):
        try:
            found.append(float(part))
        except ValueError:
            continue
    return min(found) if found else None


def named_places(osm, index: BuildingIndex, keys, within: float, skip: dict | None = None) -> list[Place]:
    """The named points tagged with one of `keys` in a building or within
    `within` metres of one, each with the nearest; but a value `skip` lists
    for its key (an ATM, a bicycle park), which is no one's name over a door."""
    skip = skip or {}
    out = []
    for node in (getattr(osm, "nodes", None) or []):
        name = str(node.tags.get("name") or "").strip()
        tagged = [key for key in keys if key in node.tags]
        if not name or not tagged or all(node.tags[k] in skip.get(k, ()) for k in tagged):
            continue
        building = index.nearest(node.xy, within)
        if building >= 0:
            out.append(Place(name, (float(node.xy[0]), float(node.xy[1])), level_of(node.tags), building))
    return out


def apply_landmarks(buildings, landmarks: Landmarks | None, osm=None) -> dict:
    """Tell each building what the registers say it is.

    Sets `kind` and `ground_kind` (src/kinds.py), `landmark` (what TOP10NL
    types it), `landmark_name` (what OpenStreetMap or TOP10NL calls it),
    `occupants` (the named shops and offices in it) and `monument` (the
    rijksmonument number). The sources are read most exact first, each
    filling in only what an earlier one left empty: an OpenStreetMap building
    joined on its BAG id, a TOP10NL polygon, a monument point. Points of
    interest inside a building give its ground floor and its occupants.
    """
    import shapely

    from .kinds import (
        bag_key, ground_kind_from_osm, kind_from_monument, kind_from_osm,
        kind_from_top10, stronger_ground,
    )

    stats = {"typed": 0, "monuments": 0, "from_osm": 0, "from_top10nl": 0,
             "from_monuments": 0, "ground_floors": 0, "occupants": 0}
    owners = list(getattr(buildings, "buildings", None) or [])
    if not owners:
        return stats

    # OpenStreetMap buildings, joined on their BAG id: exact, so first.
    tagged = {
        bag_key(way.tags["ref:bag"]): way.tags
        for way in (getattr(osm, "buildings", None) or [])
        if way.tags.get("ref:bag")
    }
    for building in owners:
        tags = tagged.get(bag_key(building.identifier))
        if not tags:
            continue
        kind = kind_from_osm(tags)
        if kind and not building.kind:
            building.kind = kind
            stats["from_osm"] += 1
        ground = ground_kind_from_osm(tags)
        if ground:
            building.ground_kind = stronger_ground(building.ground_kind, ground)
        # The name of what it is: a church, a school, a hotel, a supermarket
        # (`kinds.kind_from_osm`). A building tagged with a shop that is not
        # what it is, a bakery, carries the shop's name: that is what is in it.
        name = str(tags.get("name") or "").strip()[:64]
        if name and (kind or not ground):
            building.landmark_name = building.landmark_name or name
        elif name and name not in building.occupants:
            building.occupants.append(name)

    footprints = BuildingIndex(owners)
    if footprints.tree is None:
        return stats
    tree, shapes, kept = footprints.tree, footprints.shapes, [owners[i] for i in footprints.owners]

    for area in (landmarks.areas if landmarks else []):
        special = [t for t in area.types if t in SPECIAL or kind_from_top10([t])]
        if not special:
            continue
        for index in tree.query(area.polygon, predicate="intersects"):
            shape = shapes[int(index)]
            overlap = shape.intersection(area.polygon).area
            # The building is most of the polygon, or the polygon is most of
            # the building and names nothing else.
            if overlap >= SHARE_OF_POLYGON * area.polygon.area or (
                len(area.types) == len(special) and overlap >= 0.6 * shape.area
            ):
                building = kept[int(index)]
                if not getattr(building, "landmark", ""):
                    building.landmark = special[0]
                    building.landmark_name = building.landmark_name or area.name
                    stats["typed"] += 1
                if not building.kind:
                    kind = kind_from_top10(special)
                    if kind:
                        building.kind = kind
                        stats["from_top10nl"] += 1

    for monument in (landmarks.monuments if landmarks else []):
        found = footprints.nearest(monument.xy, 0.5)
        if found < 0:
            continue
        building = owners[found]
        if getattr(building, "monument", None) is None:
            building.monument = monument.number
            building.monument_category = monument.category
            building.monument_subcategory = monument.subcategory
            stats["monuments"] += 1
            if not building.build_year and monument.category != "Archeologie (N)":
                # A monument the BAG has no year for is old; the historic
                # wall is the right guess.
                building.build_year = 1850
            kind = kind_from_monument(monument.category, monument.subcategory)
            if kind and not building.kind:
                building.kind = kind
                stats["from_monuments"] += 1

    # What the points inside a building say about its ground floor, and who
    # is in it.
    for node in (getattr(osm, "nodes", None) or []):
        ground = ground_kind_from_osm(node.tags)
        name = occupant_name(node.tags)
        if not ground and not name:
            continue
        point = shapely.Point(*node.xy)
        hits = tree.query(point, predicate="within")
        if not len(hits):
            continue
        building = kept[int(hits[0])]
        # The supermarket's own point in the supermarket is the building.
        if name and name not in building.occupants and name != building.landmark_name:
            building.occupants.append(name)
            stats["occupants"] += 1
        if not ground:
            continue
        before = building.ground_kind
        building.ground_kind = stronger_ground(building.ground_kind, ground)
        if building.ground_kind != before:
            stats["ground_floors"] += 1

    LOG.info(
        "building kinds: %d from OpenStreetMap, %d from TOP10NL, %d from the "
        "monument register; %d rijksmonumenten placed; %d ground floors and "
        "%d named occupants from points inside",
        stats["from_osm"], stats["from_top10nl"], stats["from_monuments"],
        stats["monuments"], stats["ground_floors"], stats["occupants"],
    )
    return stats


def save_landmarks(shapes: dict[str, np.ndarray], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{name: tris for name, tris in shapes.items()})
    LOG.info(
        "wrote %s (%s)", path,
        ", ".join(f"{name} {len(tris)} triangles" for name, tris in shapes.items()),
    )
    return path


__all__ = [
    "save_landmarks",
    "Landmarks",
    "Turbine",
    "landmark_meshes",
    "parse_turbines",
    "turbine_mesh",
    "windmill_sails",
    "Monument",
    "SHEDS",
    "TOWERS",
    "TypedArea",
    "WORSHIP",
    "apply_landmarks",
    "BuildingIndex",
    "fetch_landmarks",
    "footprint",
    "level_of",
    "named_places",
    "parse_monuments",
    "parse_top10",
    "Place",
]
