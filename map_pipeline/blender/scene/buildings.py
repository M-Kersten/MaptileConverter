"""The buildings: one object each, with facade and photo material slots.

`build_buildings` gets the whole scene description, the work dir and the
output dir: the facade stage (`src/facades/`) writes what it needs into the
`facade` section and the work dir, and nothing else has to pass it on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scene.common import _weld_corners, build_mesh_object, log, planar_uv
from scene.export import place_texture
from scene.materials import aerial_material, make_textured_material


def wall_uvs(
    u: np.ndarray,
    triangles: np.ndarray,
    building_index: np.ndarray,
    base_z: np.ndarray,
    floor_height: np.ndarray,
) -> np.ndarray:
    """Pair a fitted U with a V that counts storeys from the wall's base.

    V uses an effective storey height of ``height / storeys`` so the top storey
    finishes flush with the eaves instead of being cut mid-window, and measures
    from ``base_z`` rather than from the ground, so a wall sitting on top of a
    split-off ground storey still starts its first row of windows on a line.
    """
    corners = triangles.reshape(-1, 3)
    base_per_corner = np.repeat(base_z[building_index], 3)
    floor_per_corner = np.repeat(floor_height[building_index], 3)
    v = (corners[:, 2] - base_per_corner) / floor_per_corner
    return np.column_stack([u, v])


def facade_materials(scene: dict, work_dir: Path, out_dir: Path) -> tuple[list, list]:
    """The painted walls, one material per facade texture: those of the walls,
    and those of the ground storey, which are written last."""
    facade = scene["facade"]
    normals = facade.get("normal_files") or [None] * len(facade["files"])
    textures = [
        (
            place_texture(work_dir, out_dir, name),
            place_texture(work_dir, out_dir, normal) if normal else None,
        )
        for name, normal in zip(facade["files"], normals)
    ]
    n_ground = int(facade.get("ground_variants", 0))
    walls = textures[: len(textures) - n_ground] if n_ground else textures
    grounds = textures[len(textures) - n_ground :] if n_ground else []
    wall_materials = [
        make_textured_material(
            # Named after the texture, so the slot says which era and which
            # look it is -- "M_facade_04_historic_1" rather than
            # "M_facade_04". With three looks an area carries seventeen wall
            # materials, and a designer reassigning one has to be able to tell
            # them apart in a list.
            "M_facade"
            if len(walls) == 1
            else f"M_facade_{colour.stem.replace('facade_', '')}",
            colour,
            roughness=0.75,
            normal_path=normal,
        )
        for colour, normal in walls
    ]
    ground_materials = [
        make_textured_material(
            f"M_facade_{colour.stem.replace('facade_', '')}",
            colour,
            roughness=0.6,
            normal_path=normal,
        )
        for colour, normal in grounds
    ]
    return wall_materials, ground_materials


def build_buildings(scene: dict, work_dir: Path, out_dir: Path):
    """One object per building, with facade and aerial material slots."""
    wall_materials, ground_materials = facade_materials(scene, work_dir, out_dir)
    photo = aerial_material(scene, out_dir)
    data = np.load(work_dir / scene["buildings"]["file"])
    wall_tris = data["wall_tris"]
    roof_tris = data["roof_tris"]
    wall_owner = data["wall_building"]
    roof_owner = data["roof_building"]
    has_ground = "ground_wall_tris" in data.files and bool(ground_materials)
    ground_tris = data["ground_wall_tris"] if has_ground else np.zeros((0, 3, 3))
    ground_owner = (
        data["ground_wall_building"] if has_ground else np.zeros((0,), dtype=np.int32)
    )
    ground_style = (
        data["ground_style"]
        if "ground_style" in data.files
        else np.zeros(len(data["ground_z_nap"]), dtype=np.int32)
    )
    ground_z_nap = data["ground_z_nap"]
    # Storeys divide the wall, not the roof ridge, so the top row of windows
    # finishes at the eaves instead of being cut in half by them.
    wall_height_m = (
        data["wall_height_m"] if "wall_height_m" in data.files else data["height_m"]
    )
    floors = data["floors"].astype(np.float64)
    style_index = data["style_index"] if "style_index" in data.files else None

    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])
    facade_cfg = scene["facade"]

    def to_local(tris: np.ndarray) -> np.ndarray:
        if len(tris) == 0:
            return np.zeros((0, 3, 3))
        out = tris.copy()
        out[:, :, 0] -= origin_x
        out[:, :, 1] -= origin_y
        out[:, :, 2] -= z_offset
        return out

    walls = to_local(wall_tris)
    roofs = to_local(roof_tris)
    grounds = to_local(ground_tris)
    n_walls, n_roofs, n_grounds = len(walls), len(roofs), len(grounds)
    if n_walls + n_roofs + n_grounds == 0:
        raise SystemExit("buildings.npz holds no triangles")

    ground_z_local = ground_z_nap - z_offset
    nominal_floor = float(facade_cfg["floor_height_m"])
    ground_floor_m = float(facade_cfg.get("ground_floor_height_m", 3.6))

    archetype = (
        data["archetype"]
        if "archetype" in data.files
        else np.zeros(len(ground_z_nap), dtype=np.int32)
    )
    # Matches src/buildings.py.
    ARCH_INDUSTRIAL, ARCH_MONUMENTAL = 4, 5
    special = (archetype == ARCH_MONUMENTAL) | (archetype == ARCH_INDUSTRIAL)

    # Which buildings actually had a ground storey taken off them. A church and
    # a warehouse keep their wall whole, so their base is still the ground.
    was_split = (
        has_ground & ~special & (wall_height_m > ground_floor_m * 1.2)
        if has_ground
        else np.zeros(len(ground_z_nap), dtype=bool)
    )
    cut_m = np.where(was_split, ground_floor_m, 0.0)
    wall_base_z = ground_z_local + cut_m
    # What is left for the storeys above the shopfront.
    upper_height = np.maximum(wall_height_m - cut_m, 0.1)

    # An effective storey height makes the top storey finish flush with the top
    # of the wall rather than being clipped mid-window, and measuring from the
    # first-floor line means the bottom row starts on one too.
    storeys = np.where(was_split, floors - 1.0, floors)
    storeys = np.maximum(storeys, 1.0)
    # A storey of one metre or four means the storey count is wrong, not the
    # height; fall back to dividing by the nominal storey and refit, so the top
    # of the wall still lands on a line.
    implausible = (upper_height / storeys < 1.8) | (upper_height / storeys > 6.0)
    storeys = np.where(
        implausible, np.maximum(1.0, np.round(upper_height / nominal_floor)), storeys
    )
    effective_floor = np.clip(upper_height / storeys, 1.5, 8.0)

    # A church or hall has no storeys to stack, so its wall is divided into a
    # few tall bays instead. Dividing its height by three is what turned the
    # Dom into thirty-six rows of domestic windows.
    if special.any():
        bay_height = np.where(
            archetype == ARCH_INDUSTRIAL,
            float(facade_cfg.get("industrial_bay_m", 6.0)),
            float(facade_cfg.get("monumental_bay_m", 9.0)),
        )
        # One tile per bay, with the bay count rounded so the top of the wall
        # lands on a tile edge.
        bays = np.maximum(1.0, np.round(wall_height_m / bay_height))
        effective_floor = np.where(special, wall_height_m / bays, effective_floor)

    materials = list(wall_materials) + [photo]
    aerial_slot = len(wall_materials)
    ground_slot_base = len(materials)
    if has_ground:
        materials.extend(ground_materials)

    parts = [chunk for chunk in (walls, roofs, grounds) if len(chunk)]
    triangles = np.concatenate(parts, axis=0)

    uv_chunks = []
    if n_walls:
        uv_chunks.append(
            wall_uvs(
                data["wall_u"],
                walls,
                wall_owner,
                wall_base_z,
                effective_floor,
            )
        )
    if n_roofs:
        uv_chunks.append(
            planar_uv(roofs.reshape(-1, 3)[:, :2], scene["aerial"]["bbox_local"])
        )
    if n_grounds:
        # The ground storey gets exactly one tile vertically, so the shopfront
        # spans it instead of repeating inside it.
        storey = np.full(len(ground_z_local), ground_floor_m)
        uv_chunks.append(
            wall_uvs(
                data["ground_wall_u"],
                grounds,
                ground_owner,
                ground_z_local,
                storey,
            )
        )
    uvs = np.concatenate(uv_chunks, axis=0)

    material_indices = np.empty(n_walls + n_roofs + n_grounds, dtype=np.int32)
    if n_walls:
        if style_index is not None and len(wall_materials) > 1:
            material_indices[:n_walls] = np.clip(
                style_index[wall_owner], 0, len(wall_materials) - 1
            )
        else:
            material_indices[:n_walls] = 0
    material_indices[n_walls : n_walls + n_roofs] = aerial_slot
    if n_grounds:
        material_indices[n_walls + n_roofs :] = ground_slot_base + np.clip(
            ground_style[ground_owner], 0, max(0, len(ground_materials) - 1)
        )

    owner = np.concatenate(
        [chunk for chunk, count in ((wall_owner, n_walls), (roof_owner, n_roofs),
                                    (ground_owner, n_grounds)) if count]
    ).astype(np.int64)
    ids = (
        [str(i) for i in data["building_ids"]]
        if "building_ids" in data.files
        else [f"{i:05d}" for i in range(len(ground_z_nap))]
    )
    years = data["build_year"] if "build_year" in data.files else None
    heights = data["height_m"] if "height_m" in data.files else None

    # One object per building, so a building is something you click on, move,
    # delete or swap, and its own GameObject in Unity. The triangles of each
    # are pulled out in one sort rather than one search per building.
    order = np.argsort(owner, kind="stable")
    bounds = np.searchsorted(owner[order], np.arange(len(ground_z_nap) + 1))
    corner_uvs = uvs.reshape(-1, 3, 2)
    objects = []
    for index in range(len(ground_z_nap)):
        mine = order[bounds[index] : bounds[index + 1]]
        if not len(mine):
            continue
        tris = triangles[mine]
        points, loops = _weld_corners(tris.reshape(-1, 3))
        slots = sorted(set(int(m) for m in material_indices[mine]))
        slot_of = {m: i for i, m in enumerate(slots)}
        # The origin on the ground under the middle of the footprint, so the
        # building stands on its origin: snapping it to the terrain, or
        # swapping it for a modelled one, then just works.
        origin = np.array([
            0.5 * (points[:, 0].min() + points[:, 0].max()),
            0.5 * (points[:, 1].min() + points[:, 1].max()),
            float(ground_z_local[index]),
        ])
        identifier = ids[index]
        obj = build_mesh_object(
            "Pand_" + identifier.rsplit(".", 1)[-1],
            points - origin,
            loops,
            np.arange(0, len(mine) * 3, 3),
            np.full(len(mine), 3),
            corner_uvs[mine].reshape(-1, 2),
            np.array([slot_of[int(m)] for m in material_indices[mine]]),
            [materials[m] for m in slots],
            shade_smooth=False,
        )
        obj.location = tuple(origin)
        # Carried into the FBX as user properties, where a Unity asset
        # postprocessor can read them.
        obj["bag_id"] = identifier
        if years is not None:
            obj["build_year"] = int(years[index])
        if heights is not None:
            obj["height_m"] = round(float(heights[index]), 2)
        objects.append(obj)

    log(
        f"buildings: {len(objects)} objects, {n_walls} wall triangles, "
        f"{n_roofs} roof triangles, {n_grounds} ground-storey triangles"
    )
    return objects
