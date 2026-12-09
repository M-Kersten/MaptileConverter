"""The buildings: one object `Pand_<BAG id>` each, on table materials.

`build_buildings` gets the whole scene description, the work dir and the
output dir. The facade stage (`src/facades/`) wrote the buildings into the
work dir as triangles, each with its material and UVs in metres; this only
cuts them into one object per building.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scene.common import _weld_corners, build_mesh_object, log
from scene.materials import table_material


def build_buildings(scene: dict, work_dir: Path, out_dir: Path):
    """One object per building, its origin on the ground under its middle."""
    data = np.load(work_dir / scene["facade"]["file"])
    triangles = data["tris"].copy()
    if not len(triangles):
        raise SystemExit("buildings.npz holds no triangles")
    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    triangles -= np.array([origin_x, origin_y, z_offset])
    ground_z = data["ground_z_nap"] - z_offset
    uvs = data["uvs"].astype(np.float64)
    material = data["material"].astype(np.int64)
    materials = [table_material(str(name)) for name in data["materials"]]
    owner = data["owner"].astype(np.int64)

    # The triangles of each building in one sort rather than one search each.
    count = len(data["building_ids"])
    order = np.argsort(owner, kind="stable")
    bounds = np.searchsorted(owner[order], np.arange(count + 1))
    objects = []
    for index in range(count):
        mine = order[bounds[index] : bounds[index + 1]]
        if not len(mine):
            continue
        points, loops = _weld_corners(triangles[mine].reshape(-1, 3))
        slots = sorted(set(material[mine].tolist()))
        slot_of = {m: i for i, m in enumerate(slots)}
        # Standing on its origin, a building snaps to the terrain or swaps for
        # a modelled one without any offset to work out.
        origin = np.array([
            0.5 * (points[:, 0].min() + points[:, 0].max()),
            0.5 * (points[:, 1].min() + points[:, 1].max()),
            float(ground_z[index]),
        ])
        identifier = str(data["building_ids"][index])
        obj = build_mesh_object(
            "Pand_" + identifier.rsplit(".", 1)[-1],
            points - origin,
            loops,
            np.arange(0, len(mine) * 3, 3),
            np.full(len(mine), 3),
            uvs[mine].reshape(-1, 2),
            np.array([slot_of[m] for m in material[mine].tolist()]),
            [materials[m] for m in slots],
            shade_smooth=False,
        )
        obj.location = tuple(origin)
        # User properties in the FBX, for the Unity importer (contract 4.4).
        obj["bag_id"] = identifier
        obj["build_year"] = int(data["build_year"][index])
        obj["height_m"] = round(float(data["height_m"][index]), 2)
        obj["function"] = str(data["function"][index])
        obj["archetype"] = str(data["archetype"][index])
        objects.append(obj)

    log(f"buildings: {len(objects)} objects, {len(triangles)} triangles")
    return objects
