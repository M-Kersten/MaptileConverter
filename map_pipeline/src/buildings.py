"""3DBAG buildings: paginated CityJSON -> semantically split triangle soup.

Three properties of the 3DBAG API shape this module.

The API answers with a FeatureCollection of CityJSONFeature objects, and each
page carries its own ``transform``. Vertices are integer-quantised against that
per-page transform, so pages have to be decoded before they are merged. Merging
the raw pages first and applying one transform afterwards silently warps every
page but the first.

``numberMatched`` and ``numberReturned`` count CityObjects, not features, and a
building contributes one Building plus one BuildingPart per part. Paging is
therefore driven off the ``next`` links rather than off those counts.

LoD2.2 geometry lives on the BuildingPart children, while the useful attributes
(ground level, roof height, storey count) live on the Building parent, so the
two have to be read together.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import requests

from .geo import BBox
from .http_util import (
    ServiceError,
    check_reachable,
    get_with_retry,
    short_error,
)

LOG = logging.getLogger(__name__)

WALL = "WallSurface"
ROOF = "RoofSurface"
GROUND = "GroundSurface"
# 3DBAG also emits OuterFloorSurface for overhanging parts. It faces downward
# and is treated as roof-like so it picks up aerial texture rather than facade.
OUTER_FLOOR = "OuterFloorSurface"

DEFAULT_FLOOR_HEIGHT_M = 3.0


@dataclass
class Building:
    """One 3DBAG building, ready for meshing."""

    identifier: str
    wall_tris: np.ndarray  # (n, 3, 3) float64, RD x / RD y / NAP z
    roof_tris: np.ndarray  # (m, 3, 3) float64
    ground_z_nap: float
    roof_max_nap: float
    floors: int
    # Top of the walls. On a pitched roof this is the eaves, well below the
    # ridge, and it is what the facade has to divide into storeys.
    wall_top_nap: float = 0.0
    build_year: int | None = None
    # BAG function group, when available. Decides which ground storey the
    # building gets, and shifts its wall style.
    function: int | None = None
    # False when 3DBAG has no believable storey count. Empty for towers,
    # churches and halls, which is exactly what marks them out.
    storeys_known: bool = True
    footprint_m2: float = 0.0
    archetype: int = 0
    # What TOP10NL or the monument register says the building is: "kerk",
    # "toren", "parkeerdak, parkeerdek, parkeergarage". Empty for most.
    landmark: str = ""
    # What it is called: OpenStreetMap's name on its BAG id, or TOP10NL's.
    landmark_name: str = ""
    # The names of the shops, cafes and offices OpenStreetMap places in it.
    occupants: list = field(default_factory=list)
    # Its address from the BAG (src/addresses.py) and how many units have one.
    address: str = ""
    address_count: int = 0
    # The rijksmonument number, when the building is one.
    monument: int | None = None
    monument_category: str = ""
    monument_subcategory: str = ""
    # Every BAG function group in the building, and how many units it holds:
    # None when the BAG was not read, 0 for a building with nothing in it.
    functions: frozenset = frozenset()
    units: int | None = None
    # What the building is, from OpenStreetMap, TOP10NL, the monument
    # register, the BAG and its shape (src/kinds.py): "church", "barn".
    kind: str = ""
    # What its ground floor is, from the points inside it: "horeca", "hotel".
    ground_kind: str = ""
    # Filled in when the ground storey is split off; carries its own material.
    ground_wall_tris: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3, 3), dtype=np.float64)
    )
    # The lining of a tunnel through the building where a road or water runs
    # under it: side walls and a ceiling, in concrete (`passages`).
    passage_tris: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3, 3), dtype=np.float64)
    )

    @property
    def height_m(self) -> float:
        return self.roof_max_nap - self.ground_z_nap

    @property
    def wall_height_m(self) -> float:
        return max(self.wall_top_nap - self.ground_z_nap, 0.0)

    @property
    def all_wall_tris(self) -> np.ndarray:
        """Every wall triangle, whichever side of the ground-floor cut it fell.

        After the split the base of the building lives in ``ground_wall_tris``,
        so anything reasoning about where the building meets the ground has to
        look at both.
        """
        chunks = [c for c in (self.wall_tris, self.ground_wall_tris) if len(c)]
        if not chunks:
            return np.zeros((0, 3, 3), dtype=np.float64)
        return np.concatenate(chunks, axis=0)

    @property
    def n_triangles(self) -> int:
        return int(len(self.wall_tris) + len(self.roof_tris))


@dataclass
class BuildingSet:
    """Every building in the area plus the counters used for validation."""

    buildings: list[Building] = field(default_factory=list)
    skipped_no_geometry: int = 0
    skipped_degenerate: int = 0
    degenerate_surfaces: int = 0
    triangulation_failures: int = 0
    pages_fetched: int = 0
    lod: str = "2.2"
    # Which of 3DBAG's two services actually answered. Worth recording: the
    # tiles are a dated release while the API tracks the current one, so a
    # model built during an outage can differ from one built the week before.
    source: str = "api"
    source_version: str = ""
    # How many buildings TOP10NL typed and how many rijksmonumenten were placed.
    landmark_stats: dict = field(default_factory=dict)
    # Where roads and water run under buildings (`passages.PassageStats`).
    passages: object | None = None

    def __len__(self) -> int:
        return len(self.buildings)

    def stats(self) -> dict:
        heights = [b.height_m for b in self.buildings]
        return {
            "count": len(self.buildings),
            "wall_triangles": int(sum(len(b.wall_tris) for b in self.buildings)),
            "roof_triangles": int(sum(len(b.roof_tris) for b in self.buildings)),
            "height_min_m": round(float(min(heights)), 2) if heights else 0.0,
            "height_max_m": round(float(max(heights)), 2) if heights else 0.0,
            "height_mean_m": round(float(np.mean(heights)), 2) if heights else 0.0,
            "pages_fetched": self.pages_fetched,
            "source": self.source,
            **({"source_version": self.source_version} if self.source_version else {}),
            **({"passages": self.passages.summary()} if self.passages is not None else {}),
            "skipped_no_geometry": self.skipped_no_geometry,
            "skipped_degenerate": self.skipped_degenerate,
            "degenerate_source_surfaces": self.degenerate_surfaces,
            "triangulation_failures": self.triangulation_failures,
        }


# --------------------------------------------------------------------------
# API access
# --------------------------------------------------------------------------


def iter_api_pages(
    bbox: BBox,
    *,
    api_url: str,
    page_limit: int = 500,
    timeout: float = 180.0,
    max_retries: int = 4,
    max_pages: int = 2000,
) -> Iterator[dict]:
    """Yield each page of the 3DBAG item response for `bbox`.

    Paging follows the ``next`` links. Repeating URLs are treated as the end of
    the run so a server-side paging quirk cannot spin forever.
    """
    session = requests.Session()
    url: str | None = api_url
    params: dict[str, Any] | None = {
        "bbox": f"{bbox.xmin:.3f},{bbox.ymin:.3f},{bbox.xmax:.3f},{bbox.ymax:.3f}",
        "limit": page_limit,
    }
    seen_urls: set[str] = set()

    for page_index in range(max_pages):
        response = get_with_retry(
            url,
            params=params,
            timeout=timeout,
            max_retries=max_retries,
            session=session,
            description=f"3DBAG page {page_index}",
        )
        try:
            payload = response.json()
        except ValueError as exc:
            raise ServiceError(
                f"3DBAG page {page_index} was not JSON: {response.text[:300]}"
            ) from exc

        yield payload

        next_links = [
            link.get("href")
            for link in payload.get("links", [])
            if link.get("rel") == "next" and link.get("href")
        ]
        if not next_links:
            return
        next_url = next_links[0]
        if next_url in seen_urls:
            LOG.warning("3DBAG paging repeated %s; stopping", next_url)
            return
        seen_urls.add(next_url)
        url, params = next_url, None

    LOG.warning("stopped after %d pages; raise buildings.max_pages if truncated", max_pages)


def decode_vertices(vertices: Sequence[Sequence[float]], transform: dict) -> np.ndarray:
    """Undo CityJSON quantisation into real RD + NAP coordinates.

    Vertices are stored as integers; without the per-page scale and translate
    everything collapses onto a millimetre grid near the origin.
    """
    scale = np.asarray(transform["scale"], dtype=np.float64)
    translate = np.asarray(transform["translate"], dtype=np.float64)
    if not vertices:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(vertices, dtype=np.float64) * scale + translate


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


def _newell_normal(points: np.ndarray) -> np.ndarray:
    """Best-fit polygon normal. Handles non-planar rings, which LoD2.2 has."""
    rolled = np.roll(points, -1, axis=0)
    normal = np.array(
        [
            np.sum((points[:, 1] - rolled[:, 1]) * (points[:, 2] + rolled[:, 2])),
            np.sum((points[:, 2] - rolled[:, 2]) * (points[:, 0] + rolled[:, 0])),
            np.sum((points[:, 0] - rolled[:, 0]) * (points[:, 1] + rolled[:, 1])),
        ]
    )
    length = np.linalg.norm(normal)
    if length < 1e-12:
        return np.array([0.0, 0.0, 1.0])
    return normal / length


def _plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal in-plane axes forming a right-handed frame with `normal`.

    Right-handedness matters: it makes a counter-clockwise ring in 3D project to
    a positively-wound polygon in 2D, which keeps the triangle winding that
    earcut produces pointing the same way as the source surface.
    """
    reference = (
        np.array([1.0, 0.0, 0.0])
        if abs(normal[0]) < 0.9
        else np.array([0.0, 1.0, 0.0])
    )
    u = np.cross(reference, normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    return u, v


def _clean_ring(points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Drop consecutive duplicate vertices, including a repeated closing point."""
    if len(points) < 2:
        return points
    keep = [0]
    for i in range(1, len(points)):
        if np.linalg.norm(points[i] - points[keep[-1]]) > tol:
            keep.append(i)
    cleaned = points[keep]
    # CityJSON rings are implicitly closed; drop an explicit closing vertex.
    if len(cleaned) > 1 and np.linalg.norm(cleaned[0] - cleaned[-1]) <= tol:
        cleaned = cleaned[:-1]
    return cleaned


def is_degenerate_surface(rings: list[np.ndarray]) -> bool:
    """True when a surface has no area to triangulate.

    3DBAG carries a small number of sliver faces whose ring collapses to two
    distinct points once duplicates are removed. They are source-data noise, not
    a triangulation problem, so they are counted separately.
    """
    if not rings:
        return True
    outer = _clean_ring(np.asarray(rings[0], dtype=np.float64))
    return len(outer) < 3


def triangulate_surface(rings: list[np.ndarray]) -> np.ndarray:
    """Triangulate one CityJSON surface into an (n, 3, 3) triangle array.

    The first ring is the outer boundary and the rest are holes. Surfaces are
    projected onto their best-fit plane before earcut runs, so non-planar roof
    faces and rings with holes both work.
    """
    import mapbox_earcut

    cleaned = [_clean_ring(np.asarray(r, dtype=np.float64)) for r in rings]
    cleaned = [r for r in cleaned if len(r) >= 3]
    if not cleaned:
        return np.zeros((0, 3, 3), dtype=np.float64)

    outer = cleaned[0]
    normal = _newell_normal(outer)
    u, v = _plane_basis(normal)
    origin = outer[0]

    flat = np.concatenate(cleaned, axis=0)
    relative = flat - origin
    projected = np.column_stack([relative @ u, relative @ v])

    ring_ends = np.cumsum([len(r) for r in cleaned]).astype(np.uint32)

    try:
        indices = mapbox_earcut.triangulate_float64(projected, ring_ends)
    except Exception as exc:  # noqa: BLE001 - one bad surface must not stop the run
        LOG.debug("earcut failed on a surface with %d rings: %s", len(cleaned), exc)
        return np.zeros((0, 3, 3), dtype=np.float64)

    if len(indices) < 3:
        return np.zeros((0, 3, 3), dtype=np.float64)

    triangles = flat[np.asarray(indices, dtype=np.int64)].reshape(-1, 3, 3)

    # Drop slivers, then align winding with the surface normal so the faces are
    # consistently outward.
    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]
    cross = np.cross(edge1, edge2)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    keep = areas > 1e-9
    triangles = triangles[keep]
    cross = cross[keep]
    if len(triangles) == 0:
        return np.zeros((0, 3, 3), dtype=np.float64)

    flipped = (cross @ normal) < 0
    triangles[flipped] = triangles[flipped][:, ::-1, :]
    return triangles


def _iter_solid_surfaces(
    boundaries: Any, semantics_values: Any
) -> Iterator[tuple[Any, Any]]:
    """Walk a Solid or MultiSurface, pairing each surface with its semantic index.

    A Solid nests one level deeper than a MultiSurface (shells of surfaces), and
    its semantics array nests to match.
    """
    if not boundaries:
        return

    # A Solid's first element is a shell: a list of surfaces, each a list of
    # rings, each a list of vertex indices. Four levels of nesting.
    def depth(node: Any) -> int:
        count = 0
        while isinstance(node, (list, tuple)) and node:
            count += 1
            node = node[0]
        return count

    nesting = depth(boundaries)

    if nesting >= 4:  # Solid (or CompositeSolid flattened one level at a time)
        for shell_index, shell in enumerate(boundaries):
            shell_semantics = (
                semantics_values[shell_index]
                if isinstance(semantics_values, (list, tuple))
                and shell_index < len(semantics_values)
                else None
            )
            for surface_index, surface in enumerate(shell):
                value = (
                    shell_semantics[surface_index]
                    if isinstance(shell_semantics, (list, tuple))
                    and surface_index < len(shell_semantics)
                    else None
                )
                yield surface, value
    else:  # MultiSurface
        for surface_index, surface in enumerate(boundaries):
            value = (
                semantics_values[surface_index]
                if isinstance(semantics_values, (list, tuple))
                and surface_index < len(semantics_values)
                else None
            )
            yield surface, value


def _semantic_type(surfaces: list[dict] | None, value: Any) -> str | None:
    if not surfaces or value is None:
        return None
    if not isinstance(value, int) or not (0 <= value < len(surfaces)):
        return None
    return surfaces[value].get("type")


def _pick_geometry(city_object: dict, lod: str) -> dict | None:
    """Find the geometry at the requested LoD, preferring a Solid."""
    candidates = [
        geometry
        for geometry in city_object.get("geometry", [])
        if str(geometry.get("lod", "")).strip() == lod
    ]
    if not candidates:
        return None
    for geometry in candidates:
        if geometry.get("type") in ("Solid", "CompositeSolid"):
            return geometry
    return candidates[0]


def _extract_feature(
    feature: dict,
    transform: dict,
    lod: str,
    counters: BuildingSet,
    vertices: np.ndarray | None = None,
) -> Building | None:
    """Turn one CityJSONFeature into a :class:`Building`.

    ``vertices`` is for callers that already decoded them. A downloaded tile
    holds one vertex array for every building in it, and decoding that array
    once per building would cost more than the download did.
    """
    city_objects = feature.get("CityObjects", {})
    if not city_objects:
        return None

    if vertices is None:
        vertices = decode_vertices(feature.get("vertices", []), transform)
    if len(vertices) == 0:
        counters.skipped_no_geometry += 1
        return None

    # The Building parent holds the attributes; the BuildingPart children hold
    # the LoD geometry.
    parent_id, parent = None, None
    for object_id, obj in city_objects.items():
        if obj.get("type") == "Building":
            parent_id, parent = object_id, obj
            break
    if parent is None:
        parent_id, parent = next(iter(city_objects.items()))

    attributes = parent.get("attributes", {}) or {}

    part_ids = parent.get("children") or [
        object_id
        for object_id, obj in city_objects.items()
        if obj.get("type") == "BuildingPart"
    ]
    if not part_ids:
        part_ids = [parent_id]

    wall_chunks: list[np.ndarray] = []
    roof_chunks: list[np.ndarray] = []
    saw_geometry = False

    for part_id in part_ids:
        part = city_objects.get(part_id)
        if part is None:
            continue
        geometry = _pick_geometry(part, lod)
        if geometry is None:
            continue
        saw_geometry = True

        semantics = geometry.get("semantics") or {}
        surface_defs = semantics.get("surfaces")
        semantic_values = semantics.get("values")

        for surface, value in _iter_solid_surfaces(
            geometry.get("boundaries"), semantic_values
        ):
            surface_type = _semantic_type(surface_defs, value)

            # The building's own footprint sits under the terrain and is never
            # visible, so it is dropped rather than meshed.
            if surface_type == GROUND:
                continue

            try:
                rings = [vertices[np.asarray(ring, dtype=np.int64)] for ring in surface]
            except (IndexError, TypeError, ValueError):
                counters.triangulation_failures += 1
                continue
            if not rings:
                continue

            if is_degenerate_surface(rings):
                counters.degenerate_surfaces += 1
                continue

            triangles = triangulate_surface(rings)
            if len(triangles) == 0:
                counters.triangulation_failures += 1
                continue

            if surface_type == WALL:
                wall_chunks.append(triangles)
            elif surface_type in (ROOF, OUTER_FLOOR):
                roof_chunks.append(triangles)
            elif surface_type is None:
                # No semantics: fall back to orientation. Near-vertical faces
                # are walls, the rest take aerial texture.
                normal = _newell_normal(rings[0])
                (wall_chunks if abs(normal[2]) < 0.35 else roof_chunks).append(
                    triangles
                )

    if not saw_geometry:
        counters.skipped_no_geometry += 1
        return None

    walls = (
        np.concatenate(wall_chunks, axis=0)
        if wall_chunks
        else np.zeros((0, 3, 3), dtype=np.float64)
    )
    roofs = (
        np.concatenate(roof_chunks, axis=0)
        if roof_chunks
        else np.zeros((0, 3, 3), dtype=np.float64)
    )
    if len(walls) == 0 and len(roofs) == 0:
        counters.skipped_degenerate += 1
        return None

    all_z = np.concatenate(
        [chunk[:, :, 2].ravel() for chunk in (walls, roofs) if len(chunk)]
    )

    ground_z = attributes.get("b3_h_maaiveld")
    ground_z = float(ground_z) if ground_z is not None else float(all_z.min())

    roof_max = attributes.get("b3_h_dak_max")
    roof_max = float(roof_max) if roof_max is not None else float(all_z.max())

    # Storeys are counted against the wall, not the ridge. Using the ridge on a
    # pitched roof stretches the storey height so the top row of windows is cut
    # in half by the eaves.
    wall_top = float(walls[:, :, 2].max()) if len(walls) else roof_max
    wall_height = max(wall_top - ground_z, 0.0)

    storeys = attributes.get("b3_bouwlagen")
    floors = 0
    # Whether the building has a believable storey count at all. A church tower
    # does not: 3DBAG leaves b3_bouwlagen empty for it, and that absence is the
    # clearest signal in the data that a facade should not be a stack of
    # domestic storeys. It is missing for 12% of buildings overall but for
    # nearly every tall monument, including the Dom.
    storeys_known = False
    if storeys is not None and int(storeys) > 0:
        # Trust the BAG storey count only when it implies a believable storey
        # height; it is occasionally set for the whole block rather than a part.
        implied = wall_height / int(storeys)
        if 2.2 <= implied <= 5.0:
            floors = int(storeys)
            storeys_known = True
    if floors == 0:
        floors = max(1, int(round(wall_height / DEFAULT_FLOOR_HEIGHT_M)))

    footprint = attributes.get("b3_opp_grond")
    try:
        footprint = float(footprint) if footprint is not None else 0.0
    except (TypeError, ValueError):
        footprint = 0.0

    build_year = attributes.get("oorspronkelijkbouwjaar")
    try:
        build_year = int(build_year) if build_year else None
    except (TypeError, ValueError):
        build_year = None

    return Building(
        identifier=str(parent_id),
        wall_tris=walls,
        roof_tris=roofs,
        ground_z_nap=ground_z,
        roof_max_nap=roof_max,
        floors=floors,
        wall_top_nap=wall_top,
        build_year=build_year,
        storeys_known=storeys_known,
        footprint_m2=footprint,
    )


def fetch_buildings(
    bbox: BBox, *, buildings_cfg: dict, work_dir: Path | None = None
) -> BuildingSet:
    """Fetch every 3DBAG building over `bbox`, from whichever source answers.

    3DBAG publishes the same LoD2.2 data twice: through ``api.3dbag.nl``, and
    as static CityJSON tiles on ``data.3dbag.nl``. They are separate services,
    and the API is the one that goes down. ``buildings.sources`` is the order
    to try them in; whatever a source raises is logged and the next one is
    tried, so an outage on one of them is not an outage for the pipeline.
    """
    sources = buildings_cfg.get("sources") or ["api", "tiles"]
    sources = [str(s).strip().lower() for s in sources]
    unknown = [s for s in sources if s not in ("api", "tiles")]
    if unknown:
        raise ValueError(
            f"buildings.sources has {unknown}; expected 'api' and/or 'tiles'"
        )

    failures: list[str] = []
    for index, source in enumerate(sources):
        remaining = sources[index + 1 :]
        try:
            if source == "api":
                if remaining and not _api_answers(buildings_cfg):
                    failures.append("api: did not answer the preflight probe")
                    continue
                return _fetch_from_api(bbox, buildings_cfg)
            if work_dir is None:
                failures.append("tiles: no work directory to cache them in")
                continue
            return _fetch_from_tiles(bbox, work_dir, buildings_cfg)
        except ServiceError as exc:
            LOG.warning("3DBAG over %s failed: %s", source, short_error(exc))
            failures.append(f"{source}: {short_error(exc)}")

    raise ServiceError(
        "every 3DBAG source failed. "
        + "; ".join(failures)
        + ". Both are the same dataset from the same project, so this is "
        "usually a network problem at your end rather than an outage."
    )


def _api_answers(buildings_cfg: dict) -> bool:
    """A short knock on the API before committing the full timeout budget.

    Without this a dead API costs timeout x retries -- twelve minutes on the
    defaults -- before the fallback gets a turn, which is long enough that
    people kill the run instead of waiting for it to recover itself.
    """
    probe = str(
        buildings_cfg.get("probe_url") or "https://api.3dbag.nl/collections/pand"
    )
    timeout = float(buildings_cfg.get("probe_timeout_s", 8.0))
    ok, detail = check_reachable(probe, timeout=timeout)
    if not ok:
        LOG.warning(
            "3DBAG API did not answer within %.0fs (%s); using the static "
            "tiles instead",
            timeout,
            detail,
        )
    return ok


def _fetch_from_tiles(bbox: BBox, work_dir: Path, buildings_cfg: dict) -> BuildingSet:
    from .bag3d_tiles import DEFAULT_INDEX_URL, DEFAULT_TILE_URL, DEFAULT_VERSION
    from .bag3d_tiles import fetch_buildings_from_tiles

    return fetch_buildings_from_tiles(
        bbox,
        work_dir,
        lod=str(buildings_cfg["lod"]),
        base_url=str(buildings_cfg.get("tiles_url") or DEFAULT_TILE_URL),
        index_url=str(buildings_cfg.get("tiles_index_url") or DEFAULT_INDEX_URL),
        version=str(buildings_cfg.get("tiles_version") or DEFAULT_VERSION),
        timeout=float(buildings_cfg["timeout_s"]),
        max_retries=int(buildings_cfg["max_retries"]),
    )


def _fetch_from_api(bbox: BBox, buildings_cfg: dict) -> BuildingSet:
    """Fetch and parse every 3DBAG building intersecting `bbox`."""
    lod = str(buildings_cfg["lod"])
    result = BuildingSet(lod=lod)
    seen: set[str] = set()

    LOG.info("querying 3DBAG for %s at LoD %s", bbox, lod)
    for payload in iter_api_pages(
        bbox,
        api_url=str(buildings_cfg["api_url"]),
        page_limit=int(buildings_cfg["page_limit"]),
        timeout=float(buildings_cfg["timeout_s"]),
        max_retries=int(buildings_cfg["max_retries"]),
        max_pages=int(buildings_cfg["max_pages"]),
    ):
        result.pages_fetched += 1

        # Each page carries its own quantisation grid, so it must be decoded
        # with its own transform before anything is merged.
        transform = (payload.get("metadata") or {}).get("transform")
        if not transform:
            raise ServiceError(
                "3DBAG page has no metadata.transform; vertices cannot be decoded"
            )

        for feature in payload.get("features", []):
            feature_id = feature.get("id")
            if feature_id in seen:
                continue
            if feature_id:
                seen.add(feature_id)

            building = _extract_feature(feature, transform, lod, result)
            if building is not None:
                result.buildings.append(building)

        if result.pages_fetched % 5 == 0:
            LOG.info(
                "  %d pages, %d buildings so far", result.pages_fetched, len(result)
            )

    LOG.info(
        "3DBAG returned %d buildings over %d pages",
        len(result),
        result.pages_fetched,
    )
    if not result.buildings:
        raise ServiceError(
            f"3DBAG returned no usable buildings for {bbox} at LoD {lod}; "
            f"check the bbox is over built-up land and in RD New"
        )
    return result


# Facade archetypes. Era decides the material and colour; the archetype decides
# the composition, which is what actually makes a church stop looking like a
# block of flats.
ARCH_HOUSE = 0
ARCH_APARTMENT = 1
ARCH_OFFICE = 2
ARCH_RETAIL = 3
ARCH_INDUSTRIAL = 4
ARCH_MONUMENTAL = 5
ARCH_CHURCH = 6
ARCH_MOSQUE = 7
ARCH_SCHOOL = 8
ARCH_HALL = 9
ARCH_GLASSHOUSE = 10
ARCH_PARKING = 11
ARCH_CLOSED = 12
ARCH_TECHNICAL = 13
ARCH_BARN = 14
ARCH_OUTBUILDING = 15
ARCH_GARAGES = 16

ARCHETYPE_NAMES = {
    ARCH_HOUSE: "house",
    ARCH_APARTMENT: "apartment",
    ARCH_OFFICE: "office",
    ARCH_RETAIL: "retail",
    ARCH_INDUSTRIAL: "industrial",
    ARCH_MONUMENTAL: "monumental",
    ARCH_CHURCH: "church",
    ARCH_MOSQUE: "mosque",
    ARCH_SCHOOL: "school",
    ARCH_HALL: "hall",
    ARCH_GLASSHOUSE: "glasshouse",
    ARCH_PARKING: "parking",
    ARCH_CLOSED: "closed",
    ARCH_TECHNICAL: "technical",
    ARCH_BARN: "barn",
    ARCH_OUTBUILDING: "outbuilding",
    ARCH_GARAGES: "garages",
}

# BAG function groups, matching src/usage.py.
_FN_HOME, _FN_RETAIL, _FN_OFFICE, _FN_INDUSTRY, _FN_PUBLIC = 0, 1, 2, 3, 4
_FN_EDUCATION, _FN_HEALTH, _FN_SPORT, _FN_LODGING, _FN_CELL, _FN_NONE = 6, 7, 8, 9, 10, 11

# What each kind (src/kinds.py) is built as.
KIND_ARCHETYPE = {
    "church": ARCH_CHURCH,
    "mosque": ARCH_MOSQUE,
    "synagogue": ARCH_MONUMENTAL,
    "school": ARCH_SCHOOL,
    "hospital": ARCH_SCHOOL,
    "hall": ARCH_HALL,
    "greenhouse": ARCH_GLASSHOUSE,
    "parking": ARCH_PARKING,
    "water_tower": ARCH_CLOSED,
    "lighthouse": ARCH_CLOSED,
    "chimney": ARCH_CLOSED,
    "windmill": ARCH_CLOSED,
    "fort": ARCH_CLOSED,
    "prison": ARCH_CLOSED,
    "silo": ARCH_TECHNICAL,
    "tank": ARCH_TECHNICAL,
    "bunker": ARCH_TECHNICAL,
    "technical": ARCH_TECHNICAL,
    "fuel_canopy": ARCH_TECHNICAL,
    "canopy": ARCH_TECHNICAL,
    "barn": ARCH_BARN,
    "shed": ARCH_OUTBUILDING,
    "garages": ARCH_GARAGES,
    "industrial": ARCH_INDUSTRIAL,
}
# Kinds that are monumental when old and ordinary when new: a 1900 station
# is a monument, a 1990 one an office block.
OLD_KINDS = frozenset({"tower", "castle", "town_hall", "museum", "station"})
# Kinds whose wall is a modern building type: a school of bands of glass, a
# hall of cladding, a shed of concrete. An old building the registers call a
# school or a warehouse is a canal house used as one: OpenStreetMap tags
# forty medieval houses round the Neude in Utrecht building=industrial and the
# university's seventeenth-century houses on the Drift building=university.
# Those keep the wall of their era.
MODERN_KINDS = frozenset({"school", "hospital", "hall", "parking", "industrial"})
MODERN_FROM_YEAR = 1940

# A building with no units that is smaller than this is a shed or a garage.
SHED_MAX_M2 = 120.0
SHED_MAX_WALL_M = 5.0
# A row of garages: long and low.
GARAGES_MIN_ASPECT = 2.8
# Bigger than a shed, lower than this, and still with nothing in it: a barn,
# a stable, a storage hall.
BARN_MAX_M2 = 2500.0
BARN_MAX_HEIGHT_M = 14.0


def classify_archetype(building: Building) -> int:
    """Work out what kind of building this is, from what the registers say.

    The failure this addresses is that every wall got the same grid of domestic
    windows. The Dom tower came out as thirty-six three-metre storeys, because
    with no storey count recorded the pipeline fell back to dividing its height
    by three. A warehouse got the same treatment.

    The signals are ordered by how much they actually tell us: an absent storey
    count on a tall building is decisive, a huge footprint on a low building is
    nearly so, and the BAG function settles the rest.
    """
    height = building.height_m
    footprint = building.footprint_m2
    function = building.function

    # What the registers say outranks every guess below: a church that is
    # low, has a storey count and is registered as a meeting place is still
    # a church. See src/kinds.py.
    kind = getattr(building, "kind", "")
    old = not building.build_year or building.build_year < 1940
    historic = is_historic(building)
    if kind in KIND_ARCHETYPE and not (kind in MODERN_KINDS and historic):
        return KIND_ARCHETYPE[kind]
    if kind in OLD_KINDS and old and height >= 8.0:
        return ARCH_MONUMENTAL
    # A mast, a chimney, a wind turbine: nobody lives in it, whatever height
    # with no storey count makes of it. An old one is a church's or a town's
    # tower, and stays one.
    if is_slender(building) and not historic:
        return ARCH_CLOSED

    # The BAG's purposes, kept apart now: a school is not a restaurant. Not
    # for an old building, which is a house the school moved into.
    if not historic:
        if function == _FN_EDUCATION:
            return ARCH_SCHOOL
        if function == _FN_HEALTH and footprint >= 1000.0:
            return ARCH_SCHOOL
        if function == _FN_SPORT and footprint >= 600.0 and building.floors <= 3:
            return ARCH_HALL
    if function == _FN_CELL:
        return ARCH_CLOSED

    # No recorded storeys and real height means a building a storey grid does
    # not describe: a tower, spire, church or hall. That catches modern
    # high-rises too, though, since they often carry no storey count either, so
    # era decides between them. Both need to escape the domestic grid; only the
    # old one wants stone and arched openings.
    tower_like = not building.storeys_known and height >= 15.0
    if tower_like and (not building.build_year or building.build_year < 1940):
        return ARCH_MONUMENTAL

    # A public building that is old and tall is a church or civic hall even
    # when a storey count exists; the count tends to describe an annexe.
    if (
        function == _FN_PUBLIC
        and height >= 12.0
        and building.build_year
        and building.build_year < 1900
    ):
        return ARCH_MONUMENTAL

    if function == _FN_INDUSTRY and not historic:
        return ARCH_INDUSTRIAL

    # Registered, and with nothing in it: no one lives, works or shops here.
    # Housing windows on these were the commonest wrong facade in a model. A
    # listed building with no units is a gate, a tower or a chapel, not a shed.
    if (function == _FN_NONE or getattr(building, "units", None) == 0) and not getattr(
        building, "monument", None
    ):
        unitless = unitless_archetype(building)
        if unitless is not None:
            return unitless

    # Big and low is a shed, whatever it is registered as: sports halls,
    # depots and supermarkets all read the same way from outside.
    if footprint >= 2000.0 and building.floors <= 3:
        return ARCH_INDUSTRIAL

    if function == _FN_RETAIL:
        return ARCH_RETAIL
    if function == _FN_OFFICE:
        return ARCH_OFFICE
    if function == _FN_HOME:
        # A terraced house and a block of flats are both housing, and they look
        # nothing alike. Footprint and height separate them.
        return ARCH_HOUSE if (footprint < 250.0 and building.floors <= 4) else ARCH_APARTMENT

    # Nothing recorded: fall back on shape alone. A modern tower with no
    # function lands here rather than being called a church.
    if tower_like or height >= 25.0 or building.floors >= 8:
        return ARCH_APARTMENT
    return ARCH_HOUSE


# A mast, a chimney, a turbine: no more than this footprint, and tall for it.
SLENDER_MAX_M2 = 100.0
SLENDER_MIN_HEIGHT_M = 15.0
SLENDER_RATIO = 8.0


def is_slender(building: Building) -> bool:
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


def is_historic(building: Building) -> bool:
    """Built before the modern building types, or listed: a building whose
    wall comes from its era whatever it is used for now."""
    if getattr(building, "monument", None):
        return True
    return bool(building.build_year) and building.build_year < MODERN_FROM_YEAR


def footprint_shape(building: Building):
    """Length and width of a building's footprint, from its roof triangles."""
    import shapely

    roof = np.asarray(building.roof_tris, dtype=np.float64)
    if roof.ndim != 3 or not len(roof):
        return None
    shape = shapely.union_all(shapely.polygons(roof[:, :, :2]))
    if shape.is_empty:
        return None
    box = np.asarray(shapely.minimum_rotated_rectangle(shape).exterior.coords)[:4]
    sides = np.linalg.norm(np.diff(np.vstack([box, box[:1]]), axis=0), axis=1)[:2]
    return float(max(sides)), float(min(sides))


def unitless_archetype(building: Building) -> int | None:
    """A shed, a row of garages or a barn, for a building with no units; None
    when it is too big or too tall to be any of them."""
    footprint = building.footprint_m2
    wall = building.wall_height_m or building.height_m
    if footprint <= SHED_MAX_M2 and wall <= SHED_MAX_WALL_M:
        dims = footprint_shape(building)
        if dims is not None and footprint >= 30.0:
            length, width = dims
            if width > 0 and length / width >= GARAGES_MIN_ASPECT and wall <= 3.5:
                return ARCH_GARAGES
        return ARCH_OUTBUILDING
    if footprint <= BARN_MAX_M2 and building.height_m <= BARN_MAX_HEIGHT_M:
        return ARCH_BARN
    return None


# A canopy's roof edge, the only wall it has.
CANOPY_FASCIA_M = 0.9
CANOPY_POST_M = 0.4
CANOPY_POST_EVERY_M = 9.0


def _post(x: float, y: float, z0: float, z1: float, side: float) -> np.ndarray:
    h = side / 2.0
    corners = np.array([[x - h, y - h], [x + h, y - h], [x + h, y + h], [x - h, y + h]])
    triangles = []
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        triangles.append([[*a, z0], [*b, z0], [*b, z1]])
        triangles.append([[*a, z0], [*b, z1], [*a, z1]])
    return np.asarray(triangles, dtype=np.float64)


def open_canopy(building: Building) -> bool:
    """Turn a canopy 3DBAG modelled as a closed box into a roof on posts.

    The BAG registers a petrol station's canopy as a building, and 3DBAG
    extrudes it from the ground to its roof: a closed box over the pumps. The
    walls are cut back to the fascia, a soffit closes it underneath, and posts
    hold it up.
    """
    import shapely

    from .landmarks import footprint as _footprint

    if not len(building.wall_tris) or not len(building.roof_tris):
        return False
    top = float(building.wall_top_nap or building.roof_max_nap)
    cut = top - CANOPY_FASCIA_M
    if cut - building.ground_z_nap < 2.2:
        return False
    _below, fascia = split_walls_at_height(building.wall_tris, np.full(len(building.wall_tris), cut))
    shape = _footprint(building)
    if shape is None:
        return False
    # The soffit: the outline at the fascia's foot, facing down.
    soffit = []
    for polygon in shapely.get_parts(shape):
        if polygon.geom_type != "Polygon":
            continue
        triangles = shapely.get_parts(shapely.delaunay_triangles(polygon))
        for triangle in triangles:
            if not polygon.contains(triangle.representative_point()):
                continue
            ring = np.asarray(triangle.exterior.coords)[:3]
            area = (ring[1, 0] - ring[0, 0]) * (ring[2, 1] - ring[0, 1]) - (
                ring[1, 1] - ring[0, 1]) * (ring[2, 0] - ring[0, 0])
            if area > 0:
                ring = ring[::-1]
            soffit.append(np.column_stack([ring, np.full(3, cut)]))
    # Posts along the long axis, set in from the edges.
    box = np.asarray(shapely.minimum_rotated_rectangle(shape).exterior.coords)[:4]
    edges = [box[1] - box[0], box[2] - box[1]]
    long_index = 0 if np.linalg.norm(edges[0]) >= np.linalg.norm(edges[1]) else 1
    along = edges[long_index] / max(np.linalg.norm(edges[long_index]), 1e-6)
    across = edges[1 - long_index] / max(np.linalg.norm(edges[1 - long_index]), 1e-6)
    centre = box.mean(axis=0)
    length = float(np.linalg.norm(edges[long_index]))
    width = float(np.linalg.norm(edges[1 - long_index]))
    count = max(2, int(np.ceil(max(length - 2.0, 1.0) / CANOPY_POST_EVERY_M)) + 1)
    rows = (-1.0, 1.0) if width > 6.0 else (0.0,)
    posts = []
    for t in np.linspace(-(length / 2.0 - 1.0), length / 2.0 - 1.0, count):
        for row in rows:
            p = centre + along * t + across * row * (width / 2.0 - 1.0)
            if shape.contains(shapely.Point(*p)):
                posts.append(_post(float(p[0]), float(p[1]), building.ground_z_nap, cut, CANOPY_POST_M))
    pieces = [fascia] + ([np.asarray(soffit)] if soffit else []) + posts
    building.wall_tris = np.concatenate([p for p in pieces if len(p)])
    building.ground_wall_tris = np.zeros((0, 3, 3), dtype=np.float64)
    return True


def assign_archetypes(buildings: BuildingSet) -> dict[str, int]:
    """Classify every building and report the spread."""
    counts: dict[str, int] = {}
    for building in buildings.buildings:
        building.archetype = classify_archetype(building)
        name = ARCHETYPE_NAMES[building.archetype]
        counts[name] = counts.get(name, 0) + 1
    LOG.info(
        "building archetypes: %s",
        ", ".join(f"{v} {k}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])),
    )
    return counts


def _footprint_center(building: Building) -> tuple[float, float]:
    chunks = [c for c in (building.wall_tris, building.roof_tris) if len(c)]
    points = np.concatenate([c.reshape(-1, 3) for c in chunks])
    return (
        0.5 * (float(points[:, 0].min()) + float(points[:, 0].max())),
        0.5 * (float(points[:, 1].min()) + float(points[:, 1].max())),
    )


def filter_to_bbox(
    buildings: BuildingSet, bbox: BBox, mode: str
) -> tuple[BuildingSet, str]:
    """Decide which of the returned buildings belong to this area.

    The API returns every building that *intersects* the bbox, and it returns
    them whole. Around Utrecht Centraal that pulls in the Jaarbeurs halls, a
    single 296 x 462 m object whose centroid sits 300 m outside the box, which
    on its own stretches the model half a kilometre past the terrain.

    ``centroid`` is the usual tiling rule: a building belongs to the tile
    containing its centre, so each one appears exactly once across adjacent
    tiles and geometry is never cut open. ``intersect`` keeps everything the API
    returned, which gives full coverage at the cost of an unbounded overhang.
    """
    if mode == "intersect":
        return buildings, f"kept all {len(buildings)} buildings that touch the bbox"

    kept = []
    for building in buildings.buildings:
        cx, cy = _footprint_center(building)
        if bbox.xmin <= cx <= bbox.xmax and bbox.ymin <= cy <= bbox.ymax:
            kept.append(building)

    dropped = len(buildings) - len(kept)
    buildings.buildings = kept
    return buildings, (
        f"kept {len(kept)} buildings whose centre is inside the bbox, "
        f"dropped {dropped} that only clip its edge"
    )


def filter_implausible(
    buildings: BuildingSet, *, min_height_m: float, max_height_m: float
) -> tuple[BuildingSet, list[str]]:
    """Drop buildings whose height is outside the plausible range."""
    kept: list[Building] = []
    notes: list[str] = []
    too_low, too_high = 0, 0

    for building in buildings.buildings:
        height = building.height_m
        if height < min_height_m:
            too_low += 1
        elif height > max_height_m:
            too_high += 1
        else:
            kept.append(building)

    if too_low:
        notes.append(f"dropped {too_low} buildings under {min_height_m:.1f} m tall")
    if too_high:
        notes.append(f"dropped {too_high} buildings over {max_height_m:.1f} m tall")

    buildings.buildings = kept
    return buildings, notes


def apply_ground_skirt(
    buildings: BuildingSet,
    terrain_sampler: Callable[[Any, Any], Any],
    *,
    skirt_m: float = 0.5,
) -> int:
    """Push each building's wall base below the terrain under its footprint.

    3DBAG's ground level and the AHN DTM come from the same source data, but the
    DTM has holes wherever a building stands and those holes are filled by
    interpolation. The reconstructed ground can therefore sit slightly above a
    building's base. Since the GroundSurface is dropped, that would show as a
    gap under the walls, so the wall base is extended down past the lowest
    terrain sample under the building.
    """
    adjusted = 0

    for building in buildings.buildings:
        if len(building.wall_tris) == 0:
            continue

        walls = building.wall_tris
        points = walls.reshape(-1, 3)
        base_z = float(points[:, 2].min())

        # Sample terrain on a small grid over the footprint and take the lowest.
        # Five a side, so the middle lines are sampled too: on a building by a
        # canal they cross the bank, and four a side stepped over it.
        xs = np.linspace(points[:, 0].min(), points[:, 0].max(), 5)
        ys = np.linspace(points[:, 1].min(), points[:, 1].max(), 5)
        grid_x, grid_y = np.meshgrid(xs, ys)
        terrain_min = float(np.min(terrain_sampler(grid_x, grid_y)))

        target = min(base_z, terrain_min) - skirt_m
        if target >= base_z - 1e-6:
            continue

        # Only the vertices sitting on the building's base plane move.
        on_base = np.abs(walls[:, :, 2] - base_z) <= 0.05
        if not on_base.any():
            continue
        walls[:, :, 2] = np.where(on_base, target, walls[:, :, 2])
        adjusted += 1

    LOG.info("extended the wall base on %d buildings to meet the terrain", adjusted)
    return adjusted


def split_walls_at_height(
    triangles: np.ndarray, split_z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Cut wall triangles along a horizontal line, returning ``(lower, upper)``.

    A repeating grid of identical windows is the clearest sign a facade was
    generated. Real streets have a different ground storey, and giving it its
    own material means the wall has to be cut at the first-floor line: a
    triangle spanning both storeys cannot switch texture partway through,
    because UVs only exist at its corners.

    Each triangle is clipped against its own building's split height, so the
    cut follows the terrain rather than one global plane.
    """
    if len(triangles) == 0:
        empty = np.zeros((0, 3, 3), dtype=np.float64)
        return empty, empty

    lower: list[np.ndarray] = []
    upper: list[np.ndarray] = []

    for triangle, z_cut in zip(triangles, split_z):
        below = triangle[:, 2] < z_cut
        count = int(below.sum())

        if count == 3:
            lower.append(triangle)
            continue
        if count == 0:
            upper.append(triangle)
            continue

        # One or two corners are below the cut. Interpolate along the two edges
        # that cross it; the result is a triangle on one side and a quad on the
        # other, and the quad becomes two triangles.
        if count == 1:
            lone = int(np.flatnonzero(below)[0])
        else:
            lone = int(np.flatnonzero(~below)[0])

        apex = triangle[lone]
        other_a = triangle[(lone + 1) % 3]
        other_b = triangle[(lone + 2) % 3]

        def crossing(start: np.ndarray, end: np.ndarray) -> np.ndarray:
            span = end[2] - start[2]
            if abs(span) < 1e-12:
                return start.copy()
            t = float(np.clip((z_cut - start[2]) / span, 0.0, 1.0))
            return start + t * (end - start)

        cut_a = crossing(apex, other_a)
        cut_b = crossing(apex, other_b)

        apex_side = lower if count == 1 else upper
        quad_side = upper if count == 1 else lower

        apex_side.append(np.array([apex, cut_a, cut_b]))
        quad_side.append(np.array([cut_a, other_a, other_b]))
        quad_side.append(np.array([cut_a, other_b, cut_b]))

    def stack(chunks: list[np.ndarray]) -> np.ndarray:
        if not chunks:
            return np.zeros((0, 3, 3), dtype=np.float64)
        return np.stack(chunks).astype(np.float64)

    return stack(lower), stack(upper)


# A building no register names, by the archetype its shape gave it.
_ARCHETYPE_LABELS = {
    ARCH_BARN: "schuur of stal", ARCH_OUTBUILDING: "bijgebouw", ARCH_GARAGES: "garageboxen",
}


def kind_label(building: Building) -> str:
    from .kinds import KIND_LABELS

    kind = getattr(building, "kind", "")
    if kind:
        return KIND_LABELS.get(kind, kind)
    return _ARCHETYPE_LABELS.get(getattr(building, "archetype", None), "")


# The names one label lists before it says how many more there are.
MAX_OCCUPANTS = 3


def occupants_label(building: Building) -> str:
    """What is in a building, for whoever clicks on it: "Albert Heijn,
    Kruidvat, HEMA +2"."""
    names = list(getattr(building, "occupants", None) or [])
    label = ", ".join(names[:MAX_OCCUPANTS])
    if len(names) > MAX_OCCUPANTS:
        label += f" +{len(names) - MAX_OCCUPANTS}"
    return label


def save_buildings(
    buildings: BuildingSet,
    path: Path,
    *,
    walls=None,
    roofs=None,
    photo_textures=None,
) -> Path:
    """Write the building set to a compact npz for the Blender stage.

    Triangles are stored as one soup per surface class with a per-triangle
    building index, which keeps the Blender side to array slicing.

    `walls` (`facades.walls.WallMesh`) are the walls cut along their
    openings, each triangle with its material and UVs; without it the walls
    are written as 3DBAG gave them, all on the first wall material.
    `roofs` is ``(material, uv)`` per roof triangle (`facades.roofs`):
    the pitched roofs' row and UVs, -1 for a roof on its photo.
    `photo_textures` (a photo_textures.PhotoTextureSet) gives the walls that
    wear a photo; their triangles get the atlas page they are on and their
    own texture coordinates.
    """
    roof_chunks, roof_owner, passage_chunks, passage_owner = [], [], [], []
    for index, building in enumerate(buildings.buildings):
        if len(building.roof_tris):
            roof_chunks.append(building.roof_tris)
            roof_owner.append(np.full(len(building.roof_tris), index, dtype=np.int32))
        if len(building.passage_tris):
            passage_chunks.append(building.passage_tris)
            passage_owner.append(np.full(len(building.passage_tris), index, dtype=np.int32))

    def stack(chunks: list[np.ndarray]) -> np.ndarray:
        if chunks:
            return np.concatenate(chunks, axis=0).astype(np.float64)
        return np.zeros((0, 3, 3), dtype=np.float64)

    def stack_ids(chunks: list[np.ndarray]) -> np.ndarray:
        if chunks:
            return np.concatenate(chunks, axis=0)
        return np.zeros((0,), dtype=np.int32)

    if walls is None:
        chunks = [b.all_wall_tris for b in buildings.buildings]
        wall_tris = stack([c for c in chunks if len(c)])
        wall_ids = stack_ids([np.full(len(c), i, dtype=np.int32) for i, c in enumerate(chunks) if len(c)])
        wall_material = np.zeros(len(wall_tris), dtype=np.int16)
        wall_uv = np.zeros((len(wall_tris), 3, 2), dtype=np.float32)
    else:
        wall_tris, wall_ids = walls.tris, walls.building.astype(np.int32)
        wall_material, wall_uv = walls.material.astype(np.int16), walls.uv
    roof_tris = stack(roof_chunks)
    if roofs is None:
        roof_material = np.full(len(roof_tris), -1, dtype=np.int16)
        roof_uv = np.zeros((len(roof_tris), 3, 2), dtype=np.float32)
    else:
        roof_material, roof_uv = roofs

    photo_arrays: dict = {}
    if photo_textures is not None and len(photo_textures):
        from .facade_uv import wall_face_keys
        from .photo_textures import triangle_photo_uvs

        face, keys = wall_face_keys(wall_tris, wall_ids)
        page, uv = triangle_photo_uvs(wall_tris, keys[face], photo_textures)
        photo_arrays = {
            "wall_photo_page": page, "wall_photo_uv": uv,
            "ground_wall_photo_page": np.zeros(0, np.int32),
            "ground_wall_photo_uv": np.zeros((0, 3, 2), np.float32),
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **photo_arrays,
        wall_tris=wall_tris,
        wall_building=wall_ids,
        # Per wall triangle: its wall material, an index into scene.json's
        # facade walls, the painted openings after them; and its UVs.
        wall_material=wall_material,
        wall_uv=np.asarray(wall_uv, dtype=np.float32),
        roof_tris=roof_tris,
        roof_building=stack_ids(roof_owner),
        # Per roof triangle: its tiles, an index into scene.json's facade
        # roof_tiles, or -1 for the photo; and the tiles' UVs.
        roof_material=np.asarray(roof_material, dtype=np.int16),
        roof_tile_uv=np.asarray(roof_uv, dtype=np.float32),
        # The lining of the passages under buildings, in a material of its own.
        passage_tris=stack(passage_chunks),
        passage_building=stack_ids(passage_owner),
        build_year=np.array(
            [b.build_year or 0 for b in buildings.buildings], dtype=np.int32
        ),
        archetype=np.array(
            [b.archetype for b in buildings.buildings], dtype=np.int32
        ),
        kind=np.array([getattr(b, "kind", "") for b in buildings.buildings], dtype="U32"),
        # The same in words, for whoever clicks on it; a shed the BAG gives
        # no unit is a shed even when no register says so.
        kind_label=np.array([kind_label(b) for b in buildings.buildings], dtype="U32"),
        function=np.array(
            [-1 if b.function is None else b.function for b in buildings.buildings],
            dtype=np.int32,
        ),
        # Fixed-width unicode rather than object dtype, so loading the archive
        # never needs allow_pickle.
        building_ids=np.array(
            [b.identifier for b in buildings.buildings], dtype="U64"
        ),
        ground_z_nap=np.array(
            [b.ground_z_nap for b in buildings.buildings], dtype=np.float64
        ),
        roof_max_nap=np.array(
            [b.roof_max_nap for b in buildings.buildings], dtype=np.float64
        ),
        height_m=np.array(
            [b.height_m for b in buildings.buildings], dtype=np.float64
        ),
        wall_height_m=np.array(
            [b.wall_height_m for b in buildings.buildings], dtype=np.float64
        ),
        floors=np.array([b.floors for b in buildings.buildings], dtype=np.int32),
        # What the registers say it is and call it, what is in it, its address
        # and its rijksmonument number (0: none), for the Blender stage to
        # carry onto the building's object.
        landmark=np.array(
            [getattr(b, "landmark", "") for b in buildings.buildings], dtype="U64",
        ),
        name=np.array(
            [getattr(b, "landmark_name", "") for b in buildings.buildings], dtype="U64",
        ),
        occupants=np.array(
            [occupants_label(b) for b in buildings.buildings], dtype="U128",
        ),
        address=np.array(
            [getattr(b, "address", "") for b in buildings.buildings], dtype="U200",
        ),
        address_count=np.array(
            [getattr(b, "address_count", 0) for b in buildings.buildings], dtype=np.int32,
        ),
        monument=np.array(
            [getattr(b, "monument", None) or 0 for b in buildings.buildings], dtype=np.int64
        ),
        lod=np.array(buildings.lod),
    )
    LOG.info("wrote %s (%d buildings)", path, len(buildings))
    return path


def build_buildings(
    bbox: BBox,
    work_dir: Path,
    *,
    buildings_cfg: dict,
    terrain_sampler: Callable[[Any, Any], Any] | None = None,
    usage=None,
    passage_areas=None,
    landmarks=None,
    osm=None,
) -> BuildingSet:
    """Fetch, clean and ground the buildings for `bbox`, and say what each is.

    `passage_areas`, the roads and water at ground level
    (`passages.fetch_passage_areas`), get a tunnel through every building
    they run under.

    `landmarks` (`landmarks.fetch_landmarks`) marks the churches, towers and
    rijksmonumenten before the facades are chosen; `osm` (`osm_ways`) gives
    the kinds OpenStreetMap tags on the BAG id.
    """
    result = fetch_buildings(
        bbox, buildings_cfg=buildings_cfg, work_dir=work_dir
    )

    result, note = filter_to_bbox(
        result, bbox, str(buildings_cfg["clip_mode"]).strip().lower()
    )
    LOG.info("%s", note)

    result, notes = filter_implausible(
        result,
        min_height_m=float(buildings_cfg["min_height_m"]),
        max_height_m=float(buildings_cfg["max_height_m"]),
    )
    for note in notes:
        LOG.warning("%s", note)

    if not result.buildings:
        raise ServiceError(
            "every 3DBAG building was filtered out as implausible; "
            "check buildings.min_height_m / max_height_m"
        )

    if terrain_sampler is not None:
        apply_ground_skirt(
            result,
            terrain_sampler,
            skirt_m=float(buildings_cfg["ground_skirt_m"]),
        )

    # After the skirt, which sets how far down a passage's side walls go, and
    # before the ground storey is split off, so a wall is only cut once.
    if passage_areas and terrain_sampler is not None:
        from .passages import cut_passages

        result.passages = cut_passages(
            result, passage_areas, terrain_sampler, buildings_cfg.get("passages")
        )

    if usage is not None and len(usage):
        matched = 0
        for building in result.buildings:
            use = usage.use_for(building.identifier) if hasattr(usage, "use_for") else None
            group = use.group if use is not None else usage.group_for(building.identifier)
            if group is not None:
                building.function = group
                matched += 1
            if use is not None:
                building.functions = use.groups
                building.units = use.units
            units = usage.addresses_for(building.identifier) if hasattr(usage, "addresses_for") else []
            if units:
                from .addresses import format_address

                building.address = format_address(units)
                building.address_count = len(units)
        LOG.info(
            "matched BAG function to %d of %d buildings, %d of them with no units; "
            "%d with an address",
            matched, len(result.buildings),
            sum(1 for b in result.buildings if b.units == 0),
            sum(1 for b in result.buildings if b.address),
        )

    if landmarks or osm:
        from .landmarks import apply_landmarks

        result.landmark_stats = apply_landmarks(result, landmarks, osm=osm)

    assign_archetypes(result)
    opened = sum(
        open_canopy(b) for b in result.buildings
        if getattr(b, "kind", "") in ("fuel_canopy", "canopy")
    )
    if opened:
        LOG.info("opened %d canopies onto their posts", opened)
    years = [b.build_year for b in result.buildings if b.build_year]
    if years:
        LOG.info(
            "construction years on %d/%d buildings, %d to %d",
            len(years),
            len(result.buildings),
            min(years),
            max(years),
        )
    return result


__all__ = [
    "Building",
    "BuildingSet",
    "apply_ground_skirt",
    "split_walls_at_height",
    "build_buildings",
    "decode_vertices",
    "fetch_buildings",
    "filter_implausible",
    "filter_to_bbox",
    "is_degenerate_surface",
    "is_slender",
    "iter_api_pages",
    "save_buildings",
    "triangulate_surface",
]
