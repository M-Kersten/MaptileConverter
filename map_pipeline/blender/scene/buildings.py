"""The buildings: one object per BAG pand, its walls, roofs and passages, and
the doors of sheds, barns and kiosks.

main.py calls `add_buildings`, which places their textures beside the FBX
and makes their materials.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scene.common import _Layer, _weld_corners, build_mesh_object, log, planar_uv
from scene.export import place_texture
from scene.materials import aerial_material, make_textured_material, table_material
from scene.placed import build_landmarks
from scene.structures import concrete_material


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


def concrete_uvs(triangles: np.ndarray, tile_m: float = 6.0) -> np.ndarray:
    """Metre UVs for a tiling concrete, one pair per corner.

    A ceiling is mapped from above; a wall along itself and up, so the
    shuttering lines of the texture run level along it rather than smeared
    down it, as a top-down map would leave them.
    """
    triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    if not len(triangles):
        return np.zeros((0, 2))
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normal, axis=1)
    length[length == 0] = 1.0
    level = np.abs(normal[:, 2]) / length > 0.7
    # Along a wall: its horizontal direction, from its normal.
    along = np.column_stack([-normal[:, 1], normal[:, 0]])
    norm = np.linalg.norm(along, axis=1)
    norm[norm == 0] = 1.0
    along /= norm[:, None]
    u = np.where(
        level[:, None],
        triangles[:, :, 0],
        triangles[:, :, 0] * along[:, None, 0] + triangles[:, :, 1] * along[:, None, 1],
    )
    v = np.where(level[:, None], triangles[:, :, 1], triangles[:, :, 2])
    return np.column_stack([u.ravel(), v.ravel()]) / float(tile_m)


def roof_atlas_uvs(scene: dict, work_dir: Path, n_roofs: int, n_pages: int):
    """The roof atlas UVs and pages from roofs.npz, or None to use the aerial.

    Per roof triangle in buildings.npz order: three UVs, and the page, -1 for
    a roof left on the aerial. Anything that does not line up with the
    buildings -- a stale file, a page this scene has no material for -- puts
    every roof back on the aerial rather than on the wrong photo.
    """
    name = (scene.get("roofs") or {}).get("file")
    if not name or not n_pages or not (work_dir / name).is_file():
        return None
    data = np.load(work_dir / name)
    uv = np.asarray(data["roof_uv"], dtype=np.float64).reshape(-1, 2)
    page = np.asarray(data["roof_page"], dtype=np.int64)
    if len(page) != n_roofs or len(uv) != 3 * n_roofs or page.max(initial=-1) >= n_pages:
        log(
            f"WARNING: {name} does not match buildings.npz ({len(page)} roof "
            f"triangles against {n_roofs}); the roofs stay on the aerial"
        )
        return None
    return uv, page


def build_buildings(
    scene: dict,
    work_dir: Path,
    facade_materials: list,
    aerial_material,
    ground_materials: list | None = None,
    photo_materials: list | None = None,
    passage_material=None,
    roof_materials: list | None = None,
    report: dict | None = None,
):
    """One object per building, with facade and roof material slots.

    A roof is on its page of the roof atlas when there is one, each triangle
    mapped into its building's rectangle; otherwise on the aerial, as the
    ground is. `report`, when given, is filled with how many went where.

    Walls that wear their own street photos take an atlas page's material
    and the texture coordinates the photo stage worked out for them,
    instead of the facade's.

    A building with a road or a canal under it also carries the tunnel's
    lining (`src/passages.py`) in `passage_material`, the concrete the
    bridges and tunnels are drawn in.
    """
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
    has_passages = (
        "passage_tris" in data.files and len(data["passage_tris"]) > 0
    )
    passage_tris = data["passage_tris"] if has_passages else np.zeros((0, 3, 3))
    passage_owner = (
        data["passage_building"] if has_passages else np.zeros((0,), dtype=np.int32)
    )
    if has_passages and passage_material is None:
        # Only without the concrete texture: the colour of its base.
        passage_material = table_material("M_structure")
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
    passages = to_local(passage_tris)
    n_walls, n_roofs, n_grounds = len(walls), len(roofs), len(grounds)
    n_passages = len(passages)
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
    # The Python side says per building how high one tile is (0: a storey)
    # and where it cut the ground storey off. An older buildings.npz has
    # neither, and only the two archetypes that were special then.
    bay_from_scene = data["bay_height_m"] if "bay_height_m" in data.files else None
    if bay_from_scene is not None:
        special = bay_from_scene > 0
    else:
        special = (archetype == ARCH_MONUMENTAL) | (archetype == ARCH_INDUSTRIAL)

    # Which buildings actually had a ground storey taken off them. A church and
    # a warehouse keep their wall whole, so their base is still the ground.
    if "ground_cut_m" in data.files and has_ground:
        cut_m = np.asarray(data["ground_cut_m"], dtype=np.float64)
        was_split = cut_m > 0
    else:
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
        bay_height = bay_from_scene if bay_from_scene is not None else np.where(
            archetype == ARCH_INDUSTRIAL,
            float(facade_cfg.get("industrial_bay_m", 6.0)),
            float(facade_cfg.get("monumental_bay_m", 9.0)),
        )
        bay_height = np.where(bay_height > 0, bay_height, 1.0)
        # One tile per bay, with the bay count rounded so the top of the wall
        # lands on a tile edge.
        bays = np.maximum(1.0, np.round(wall_height_m / bay_height))
        effective_floor = np.where(special, wall_height_m / bays, effective_floor)

    roof_materials = list(roof_materials or [])
    atlas = roof_atlas_uvs(scene, work_dir, n_roofs, len(roof_materials))
    materials = list(facade_materials) + [aerial_material]
    aerial_slot = len(facade_materials)
    roof_slot_base = len(materials)
    if atlas is not None:
        materials.extend(roof_materials)
    ground_slot_base = len(materials)
    if has_ground:
        materials.extend(ground_materials)
    photo_slot_base = len(materials)
    photo_materials = list(photo_materials or [])
    materials.extend(photo_materials)
    passage_slot = len(materials)
    if n_passages:
        materials.append(passage_material)

    parts = [chunk for chunk in (walls, roofs, grounds, passages) if len(chunk)]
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
        roof_uv = planar_uv(roofs.reshape(-1, 3)[:, :2], scene["aerial"]["bbox_local"])
        if atlas is not None:
            on_atlas = np.repeat(atlas[1] >= 0, 3)
            roof_uv[on_atlas] = atlas[0][on_atlas]
        uv_chunks.append(roof_uv)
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
    if n_passages:
        uv_chunks.append(concrete_uvs(passages))
    uvs = np.concatenate(uv_chunks, axis=0)

    material_indices = np.empty(n_walls + n_roofs + n_grounds + n_passages, dtype=np.int32)
    if n_walls:
        if "wall_style" in data.files and len(facade_materials) > 1:
            # Per wall, where the street photos read walls of one building
            # as different materials; the rest wear their building's style.
            material_indices[:n_walls] = np.clip(
                data["wall_style"], 0, len(facade_materials) - 1
            )
        elif style_index is not None and len(facade_materials) > 1:
            material_indices[:n_walls] = np.clip(
                style_index[wall_owner], 0, len(facade_materials) - 1
            )
        else:
            material_indices[:n_walls] = 0
    material_indices[n_walls : n_walls + n_roofs] = aerial_slot
    if atlas is not None:
        material_indices[n_walls : n_walls + n_roofs] = np.where(
            atlas[1] >= 0, roof_slot_base + atlas[1], aerial_slot
        )
    if report is not None:
        on_atlas = int((atlas[1] >= 0).sum()) if atlas is not None else 0
        report.update({
            "atlas_triangles": on_atlas,
            "aerial_triangles": int(n_roofs - on_atlas),
            "materials": [
                getattr(m, "name", str(m)) for m in roof_materials
            ] if atlas is not None else [],
        })
    if n_grounds:
        material_indices[n_walls + n_roofs : n_walls + n_roofs + n_grounds] = (
            ground_slot_base
            + np.clip(ground_style[ground_owner], 0, max(0, len(ground_materials) - 1))
        )
    if n_passages:
        material_indices[n_walls + n_roofs + n_grounds :] = passage_slot

    # Walls wearing their photos: the atlas page's material and its UVs.
    if photo_materials and "wall_photo_page" in data.files:
        corner_uv = uvs.reshape(-1, 3, 2)
        for page_key, uv_key, offset, count in (
            ("wall_photo_page", "wall_photo_uv", 0, n_walls),
            ("ground_wall_photo_page", "ground_wall_photo_uv", n_walls + n_roofs, n_grounds),
        ):
            if not count or page_key not in data.files:
                continue
            page = data[page_key][:count]
            on = page >= 0
            if not on.any():
                continue
            idx = np.flatnonzero(on) + offset
            material_indices[idx] = photo_slot_base + np.clip(page[on], 0, len(photo_materials) - 1)
            corner_uv[idx] = data[uv_key][:count][on]
        uvs = corner_uv.reshape(-1, 2)

    owner = np.concatenate(
        [chunk for chunk, count in ((wall_owner, n_walls), (roof_owner, n_roofs),
                                    (ground_owner, n_grounds),
                                    (passage_owner, n_passages)) if count]
    ).astype(np.int64)
    ids = (
        [str(i) for i in data["building_ids"]]
        if "building_ids" in data.files
        else [f"{i:05d}" for i in range(len(ground_z_nap))]
    )
    years = data["build_year"] if "build_year" in data.files else None
    heights = data["height_m"] if "height_m" in data.files else None
    landmarks = data["landmark"] if "landmark" in data.files else None
    names = data["name"] if "name" in data.files else None
    occupants = data["occupants"] if "occupants" in data.files else None
    addresses = data["address"] if "address" in data.files else None
    address_counts = data["address_count"] if "address_count" in data.files else None
    monuments = data["monument"] if "monument" in data.files else None
    kind_labels = data["kind_label"] if "kind_label" in data.files else None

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
        # What it is called, where it is and what is in it, for whoever
        # clicks on it: OpenStreetMap or TOP10NL, the BAG's units, and the
        # shops and offices OpenStreetMap places inside.
        if names is not None and str(names[index]):
            obj["building_name"] = str(names[index])
        if addresses is not None and str(addresses[index]):
            obj["address"] = str(addresses[index])
            obj["address_count"] = int(address_counts[index])
        if occupants is not None and str(occupants[index]):
            obj["occupants"] = str(occupants[index])
        if years is not None:
            obj["build_year"] = int(years[index])
        if heights is not None:
            obj["height_m"] = round(float(heights[index]), 2)
        # What TOP10NL types it as ("kerk", "toren"), and its rijksmonument
        # number: a postprocessor can swap a church for a modelled one by this.
        if landmarks is not None and str(landmarks[index]):
            obj["landmark"] = str(landmarks[index])
        if monuments is not None and int(monuments[index]):
            obj["rijksmonument"] = int(monuments[index])
        # What kind of building it is (kerk, school, schuur), from the
        # registers, OpenStreetMap or the BAG's empty units.
        if kind_labels is not None and str(kind_labels[index]):
            obj["kind"] = str(kind_labels[index])
        objects.append(obj)

    log(
        f"buildings: {len(objects)} objects, {n_walls} wall triangles, "
        f"{n_roofs} roof triangles, {n_grounds} ground-storey triangles"
        + (
            f", {n_passages} passage triangles under "
            f"{len(np.unique(passage_owner))} buildings"
            if n_passages else ""
        )
        + (
            f"; {int((atlas[1] >= 0).sum())} roof triangles on "
            f"{len(roof_materials)} roof atlas page(s)"
            if atlas is not None
            else ""
        )
    )
    return objects


# The doors of sheds, barns and kiosks (src/doors.py): part of the buildings.
# By npz key, the object each becomes and its material.
DOOR_OBJECTS = {"doors": "Doors", "steel_doors": "SteelDoors", "door_frames": "DoorFrames"}
DOOR_MATERIALS = {"doors": "Deur", "steel_doors": "Staaldeur", "door_frames": "Kozijn"}


def add_buildings(scene: dict, work_dir: Path, out_dir: Path) -> dict:
    """The buildings and their doors, in the Buildings layer, with their
    materials: the facades, the photo, the roof atlas pages, the pages of the
    walls drawn for themselves or wearing their photos, and the passages'
    concrete. Returns the blocks of the summary they report: where the roofs
    ended up, on the atlas or on the aerial, which the checks read back."""
    facade = scene["facade"]
    normals = facade.get("normal_files") or [None] * len(facade["files"])
    facade_textures = [
        (place_texture(work_dir, out_dir, name), place_texture(work_dir, out_dir, normal))
        for name, normal in zip(facade["files"], normals)
    ]
    # Ground-storey textures are written last, so they are the trailing entries.
    n_ground = int(scene["facade"].get("ground_variants", 0))
    wall_textures = facade_textures[: len(facade_textures) - n_ground] if n_ground else facade_textures
    ground_textures = facade_textures[len(facade_textures) - n_ground :] if n_ground else []

    aerial = aerial_material(scene, out_dir)
    # The roofs' own photo, one material per atlas page, named as the
    # pipeline names them in the metadata; the pages kept in order, as a
    # page's number is its material's.
    roof_pages = []
    roof_files = (scene.get("roofs") or {}).get("textures") or []
    if roof_files and all((work_dir / name).is_file() for name in roof_files):
        roof_pages = [place_texture(work_dir, out_dir, name) for name in roof_files]
    roof_names = (scene.get("roofs") or {}).get("materials") or []
    roof_materials = [
        make_textured_material(
            roof_names[i] if i < len(roof_names) else f"M_roof_{i:02d}",
            page,
            roughness=0.9,
        )
        for i, page in enumerate(roof_pages)
    ]
    facade_materials = [
        make_textured_material(
            # Named after the texture, so the slot says which era and which
            # look it is -- "M_facade_04_historic_1" rather than
            # "M_facade_04". With three looks an area carries seventeen wall
            # materials, and a designer reassigning one has to be able to tell
            # them apart in a list.
            "M_facade"
            if len(wall_textures) == 1
            else f"M_facade_{colour.stem.replace('facade_', '')}",
            colour,
            roughness=0.75,
            normal_path=normal,
        )
        for colour, normal in wall_textures
    ]
    ground_materials = [
        make_textured_material(
            f"M_facade_{colour.stem.replace('facade_', '')}",
            colour,
            roughness=0.6,
            normal_path=normal,
        )
        for colour, normal in ground_textures
    ]
    # Atlas pages of walls drawn for themselves (or wearing their photos),
    # each with its normal map where it has one. One material per page, not
    # per building: a few draw calls for every photographed wall in the area.
    photo_files = facade.get("photo_files", [])
    photo_normals = facade.get("photo_normal_files") or [""] * len(photo_files)
    photo_pages = [place_texture(work_dir, out_dir, name) for name in photo_files]
    photo_normal_pages = [
        place_texture(work_dir, out_dir, name) if name else None for name in photo_normals
    ]
    photo_materials = [
        make_textured_material(f"M_{page.stem}", page, roughness=0.85, normal_path=normal)
        for page, normal in zip(photo_pages, photo_normal_pages)
    ]
    # Cast concrete: the lining of the passages cut under buildings, as the
    # bridges and tunnels are.
    passage_material = concrete_material(scene, work_dir, out_dir)

    roof_report: dict = {}
    with _Layer("Buildings", "Buildings"):
        build_buildings(
            scene, work_dir, facade_materials, aerial, ground_materials,
            photo_materials=photo_materials,
            passage_material=passage_material,
            roof_materials=roof_materials, report=roof_report,
        )
        build_landmarks(scene, work_dir, DOOR_OBJECTS, DOOR_MATERIALS)
    return {"roofs": roof_report}
