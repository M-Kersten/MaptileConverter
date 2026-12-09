"""The facades: what the walls and roofs of the buildings wear (package B).

The pipeline calls `build_facades` once, after every stage that reads the
area, with the buildings as `buildings.build_buildings` left them. It writes
`buildings.npz` into the work dir, the buildings as Blender draws them
(`blender/scene/buildings.py`): triangles, each with a material from the
table and UVs in metres (contract 4.1, 4.3). It returns the `facade` section
of `scene.json`: that file's name and what the buildings came to.

* Walls are facets (`facets.py`), one per plane, each classed `street`,
  `yard`, `blind` or `narrow` by what stands in front of it. A building's
  walls wear one material of its era (`styles.py`); buildings that touch and
  share a build year form a row and wear the same.
* Roofs wear a material by slope and by the aerial photo's colour
  (`roofs.py`). No photo on a roof.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from shapely.affinity import translate

from ..buildings import ARCH_INDUSTRIAL, ARCH_STRUCTURE, ARCHETYPE_NAMES
from ..usage import FUNCTION_NAMES
from .facets import classify, wall_facets, wrap_round
from .roofs import Photo, face_normals, roof_materials, roof_uvs
from .styles import era_of, seed_of, wall_material

LOG = logging.getLogger(__name__)

FILE = "buildings.npz"


def check_settings(settings: dict) -> None:
    """The config's `facade` section: nothing in it is read any more, since
    walls and roofs wear table materials. `src/config.py` still calls this."""


def build_facades(
    buildings,
    *,
    usage,
    surfaces,
    aerial,
    work_dir: Path,
    facade_cfg: dict | None = None,
    buildings_cfg: dict | None = None,
) -> dict:
    """The facade stage: write `buildings.npz`, return the `facade` section.

    `buildings` is the `BuildingSet`, `usage` the `UsageSet` (the function
    is already on each building), `surfaces` the `SurfaceSet` (its BGT road
    polygons are the public ground) and `aerial` the `AerialResult`. The
    config sections are not read.
    """
    items = buildings.buildings
    origins = np.array([_origin(b) for b in items]).reshape(-1, 2)
    footprints = [_footprint(b) for b in items]
    seeds = row_seeds(items, footprints)
    facets = []
    for building, origin, footprint in zip(items, origins, footprints):
        faces = building.wall_face
        if len(faces) != len(building.wall_tris):
            faces = np.arange(len(building.wall_tris))
        mine = wall_facets(_local(building.wall_tris, origin), faces)
        wrap_round(mine, translate(footprint, -origin[0], -origin[1]))
        facets.append(mine)
    classify(facets, origins, footprints, public_ground(surfaces))
    photo = Photo(aerial.path, aerial.bbox) if aerial is not None else None

    tris, uvs, names, owner = [], [], [], []
    walls_worn: Counter = Counter()
    roofs_worn: Counter = Counter()
    for index, (building, origin) in enumerate(zip(items, origins)):
        era = era_of(building.build_year, building.archetype)
        wall = wall_material(era, int(seeds[index]))
        walls_worn[wall] += 1
        for facet in facets[index]:
            local, uv = facet.triangles()
            tris.append(_rd(local, origin))
            uvs.append(np.stack([uv[..., 0] + facet.u_shift, uv[..., 1] - building.ground_z_nap], -1))
            names += [wall] * len(local)
            owner.append(np.full(len(local), index))
        if not len(building.roof_tris):
            continue
        faces = building.roof_face
        if len(faces) != len(building.roof_tris):
            faces = np.arange(len(building.roof_tris))
        local = _local(building.roof_tris, origin)
        normals = face_normals(local, faces)
        if building.archetype == ARCH_STRUCTURE:
            per_face = [wall] * len(normals)
        else:
            per_face = [
                name or wall
                for name in roof_materials(
                    building.roof_tris, faces, normals, photo,
                    industrial=building.archetype == ARCH_INDUSTRIAL,
                )
            ]
        roofs_worn.update(per_face[f] for f in np.unique(faces))
        widest = max(facets[index], key=lambda f: f.width, default=None)
        axis = widest.along if widest is not None else np.array([1.0, 0.0, 0.0])
        tris.append(building.roof_tris)
        uvs.append(roof_uvs(local, faces, normals, axis))
        names += [per_face[f] for f in faces]
        owner.append(np.full(len(faces), index))

    table = sorted(set(names))
    kinds = Counter(f.kind for mine in facets for f in mine)
    path = Path(work_dir) / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        tris=np.concatenate(tris) if tris else np.zeros((0, 3, 3)),
        uvs=(np.concatenate(uvs) if uvs else np.zeros((0, 3, 2))).astype(np.float32),
        material=np.array([table.index(n) for n in names], dtype=np.int16)
        if names else np.zeros(0, dtype=np.int16),
        materials=np.array(table, dtype="U64"),
        owner=np.concatenate(owner).astype(np.int32) if owner else np.zeros(0, np.int32),
        building_ids=np.array([b.identifier for b in items], dtype="U64"),
        build_year=np.array([b.build_year or 0 for b in items], dtype=np.int32),
        height_m=np.array([b.height_m for b in items], dtype=np.float64),
        ground_z_nap=np.array([b.ground_z_nap for b in items], dtype=np.float64),
        function=np.array(
            [FUNCTION_NAMES.get(b.function, "unknown") for b in items], dtype="U32"
        ),
        archetype=np.array([ARCHETYPE_NAMES[b.archetype] for b in items], dtype="U32"),
    )
    LOG.info(
        "facades: %d buildings, %d triangles; facets %s; walls %s; roof faces %s",
        len(items), len(names), dict(kinds), dict(walls_worn), dict(roofs_worn),
    )
    return {
        "file": FILE,
        "triangles": len(names),
        "facets": dict(sorted(kinds.items())),
        # Where B2 puts a front door: a street facet, or a narrow one in front.
        "buildings_on_a_street": sum(any(f.front == "street" for f in mine) for mine in facets),
        "walls": dict(walls_worn.most_common()),
        "roof_faces": dict(roofs_worn.most_common()),
    }


def row_seeds(items, footprints) -> np.ndarray:
    """One seed per building, shared by a row: buildings whose footprints
    touch and that share a build year, joined by union-find. The seed comes
    from the row's lowest BAG id, so it is the same on every run."""
    parent = list(range(len(items)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if items:
        left, right = shapely.STRtree(footprints).query(
            footprints, predicate="dwithin", distance=0.1
        )
        for i, j in zip(left, right):
            year = items[i].build_year
            if i < j and year and items[j].build_year == year:
                parent[root(i)] = root(j)
    lowest: dict[int, str] = {}
    for i, building in enumerate(items):
        r = root(i)
        lowest[r] = min(lowest.get(r, building.identifier), building.identifier)
    return np.array([seed_of(lowest[root(i)]) for i in range(len(items))], dtype=np.int64)


def public_ground(surfaces) -> list:
    """The BGT roads, walkways and cycle paths, as shapely polygons in RD."""
    out = []
    for part in getattr(surfaces, "roads", None) or []:
        rings = [np.asarray(r, dtype=np.float64)[:, :2] for r in part.rings if len(r) >= 3]
        if rings:
            polygon = shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))
            if polygon.area > 0:
                out.append(polygon)
    return out


def _origin(building) -> tuple[float, float]:
    """Where a building's local coordinates start: the middle of its extent."""
    chunks = [c.reshape(-1, 3) for c in (building.wall_tris, building.roof_tris) if len(c)]
    points = np.concatenate(chunks) if chunks else np.zeros((1, 3))
    return tuple(0.5 * (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)))


def _footprint(building):
    """The footprint 3DBAG gave, else the roof seen from above."""
    if building.footprint is not None:
        return building.footprint
    roof = building.roof_tris
    if len(roof):
        shapes = shapely.polygons(roof[:, :, :2])
        return shapely.union_all(shapes[shapely.area(shapes) > 1e-6])
    return shapely.Point(_origin(building)).buffer(0.1)


def _local(tris: np.ndarray, origin) -> np.ndarray:
    return tris - np.array([origin[0], origin[1], 0.0])


def _rd(tris: np.ndarray, origin) -> np.ndarray:
    return tris + np.array([origin[0], origin[1], 0.0])


__all__ = ["build_facades", "check_settings", "public_ground", "row_seeds"]
