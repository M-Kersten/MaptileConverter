"""The buildings: one object per BAG pand, its walls, roofs and passages, and
the doors of sheds, barns and kiosks. Walls and pitched roofs wear table
materials (`src/facades/`), flat roofs their photo.

main.py calls `add_buildings`, which places their textures beside the FBX
and makes their materials.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scene.common import _Layer, _weld_corners, build_mesh_object, log, planar_uv
from scene.export import place_texture
from scene.materials import (
    aerial_material, make_pbr_material, make_textured_material, table_material,
)
from scene.placed import build_landmarks
from scene.structures import concrete_material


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
    wall_materials: list,
    aerial_material,
    *,
    openings_material=None,
    tile_materials: list | None = None,
    photo_materials: list | None = None,
    passage_material=None,
    roof_materials: list | None = None,
    report: dict | None = None,
):
    """One object per building, its walls, roofs and passages on their materials.

    The Python stage gives every wall triangle its material -- an index into
    `wall_materials`, one past them for a painted opening -- and its UVs;
    and every roof triangle its tiles, an index into `tile_materials`, with
    their UVs, or -1 for a roof on its photo: its page of the roof atlas
    when there is one, each triangle mapped into its building's rectangle,
    otherwise the aerial, as the ground is. `report`, when given, is filled
    with how many went where.

    Walls that wear their own street photos take an atlas page's material
    and the texture coordinates the photo stage worked out for them.

    A building with a road or a canal under it also carries the tunnel's
    lining (`src/passages.py`) in `passage_material`, the concrete the
    bridges and tunnels are drawn in.
    """
    data = np.load(work_dir / scene["buildings"]["file"])
    wall_tris = data["wall_tris"]
    roof_tris = data["roof_tris"]
    wall_owner = data["wall_building"]
    roof_owner = data["roof_building"]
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
    ground_z_nap = data["ground_z_nap"]

    origin_x, origin_y = scene["origin_rd"]
    z_offset = float(scene["ground_z_offset_nap"])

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
    passages = to_local(passage_tris)
    n_walls, n_roofs, n_passages = len(walls), len(roofs), len(passages)
    if n_walls + n_roofs == 0:
        raise SystemExit("buildings.npz holds no triangles")
    ground_z_local = ground_z_nap - z_offset

    wall_materials = list(wall_materials) or [table_material(DEFAULT_WALL_MATERIAL)]
    tile_materials = list(tile_materials or [])
    roof_materials = list(roof_materials or [])
    photo_materials = list(photo_materials or [])
    atlas = roof_atlas_uvs(scene, work_dir, n_roofs, len(roof_materials))

    materials = list(wall_materials)
    openings_slot = len(materials)
    materials.append(openings_material if openings_material is not None else wall_materials[0])
    aerial_slot = len(materials)
    materials.append(aerial_material)
    roof_slot_base = len(materials)
    if atlas is not None:
        materials.extend(roof_materials)
    tile_slot_base = len(materials)
    materials.extend(tile_materials)
    photo_slot_base = len(materials)
    materials.extend(photo_materials)
    passage_slot = len(materials)
    if n_passages:
        materials.append(passage_material)

    parts = [chunk for chunk in (walls, roofs, passages) if len(chunk)]
    triangles = np.concatenate(parts, axis=0)

    # Walls: their material and UVs as the Python stage cut them.
    wall_mat = np.asarray(data["wall_material"], dtype=np.int64) if "wall_material" in data.files \
        else np.zeros(n_walls, dtype=np.int64)
    wall_uv = np.asarray(data["wall_uv"], dtype=np.float64).reshape(-1, 3, 2) \
        if "wall_uv" in data.files else np.zeros((n_walls, 3, 2))
    wall_index = np.where(wall_mat >= len(wall_materials), openings_slot,
                          np.clip(wall_mat, 0, len(wall_materials) - 1))

    # Roofs: tiles where the Python stage put them, else the photo.
    tile = np.asarray(data["roof_material"], dtype=np.int64) if "roof_material" in data.files \
        and tile_materials else np.full(n_roofs, -1, dtype=np.int64)
    on_tiles = tile >= 0
    roof_uv = planar_uv(roofs.reshape(-1, 3)[:, :2], scene["aerial"]["bbox_local"]).reshape(-1, 3, 2) \
        if n_roofs else np.zeros((0, 3, 2))
    roof_index = np.full(n_roofs, aerial_slot, dtype=np.int64)
    on_atlas = np.zeros(n_roofs, dtype=bool)
    if atlas is not None:
        on_atlas = (atlas[1] >= 0) & ~on_tiles
        roof_uv[on_atlas] = atlas[0].reshape(-1, 3, 2)[on_atlas]
        roof_index[on_atlas] = roof_slot_base + atlas[1][on_atlas]
    if on_tiles.any():
        roof_uv[on_tiles] = np.asarray(data["roof_tile_uv"], dtype=np.float64)[on_tiles]
        roof_index[on_tiles] = tile_slot_base + np.clip(tile[on_tiles], 0, len(tile_materials) - 1)
    if report is not None:
        report.update({
            "atlas_triangles": int(on_atlas.sum()),
            "tile_triangles": int(on_tiles.sum()),
            "aerial_triangles": int(n_roofs - on_atlas.sum() - on_tiles.sum()),
            "materials": [
                getattr(m, "name", str(m)) for m in roof_materials
            ] if atlas is not None else [],
            "tiles": [getattr(m, "name", str(m)) for m in tile_materials],
        })

    uv_chunks = [wall_uv] if n_walls else []
    if n_roofs:
        uv_chunks.append(roof_uv)
    if n_passages:
        uv_chunks.append(concrete_uvs(passages).reshape(-1, 3, 2))
    corner_uv = np.concatenate(uv_chunks, axis=0)
    material_indices = np.concatenate(
        [chunk for chunk, count in ((wall_index, n_walls), (roof_index, n_roofs),
                                    (np.full(n_passages, passage_slot), n_passages)) if count]
    ).astype(np.int32)

    # Walls wearing their photos: the atlas page's material and its UVs.
    if photo_materials and "wall_photo_page" in data.files and n_walls:
        page = data["wall_photo_page"][:n_walls]
        on = page >= 0
        if on.any():
            idx = np.flatnonzero(on)
            material_indices[idx] = photo_slot_base + np.clip(page[on], 0, len(photo_materials) - 1)
            corner_uv[idx] = data["wall_photo_uv"][:n_walls][on]
    uvs = corner_uv.reshape(-1, 2)

    owner = np.concatenate(
        [chunk for chunk, count in ((wall_owner, n_walls), (roof_owner, n_roofs),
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
        f"buildings: {len(objects)} objects, {n_walls} wall triangles "
        f"({int((wall_index == openings_slot).sum())} painted openings), "
        f"{n_roofs} roof triangles, {int(on_tiles.sum())} of them on tiles"
        + (
            f", {n_passages} passage triangles under "
            f"{len(np.unique(passage_owner))} buildings"
            if n_passages else ""
        )
        + (
            f"; {int(on_atlas.sum())} roof triangles on "
            f"{len(roof_materials)} roof atlas page(s)"
            if atlas is not None
            else ""
        )
    )
    return objects


# A wall with no material of its own: a buildings file written without one.
DEFAULT_WALL_MATERIAL = "Gevel_Baksteen_Rood"

# The doors of sheds, barns and kiosks (src/doors.py): part of the buildings.
# By npz key, the object each becomes and its material.
DOOR_OBJECTS = {"doors": "Doors", "steel_doors": "SteelDoors", "door_frames": "DoorFrames"}
DOOR_MATERIALS = {"doors": "Deur", "steel_doors": "Staaldeur", "door_frames": "Kozijn"}


def table_set_material(entry: dict, work_dir: Path, out_dir: Path):
    """A wall's or a roof's material from its scene entry: the texture set
    beside the FBX, the colour it is multiplied by, metal and smoothness.
    Without its files, the row's flat look."""
    maps = {key: place_texture(work_dir, out_dir, entry.get(key)) for key in ("colour", "normal", "mask")}
    if not all(maps.values()):
        maps = None
    return make_pbr_material(
        entry["name"], entry.get("base_rgb") or (255, 255, 255),
        float(entry.get("metallic", 0.0)), float(entry.get("smoothness", 0.2)), maps,
    )


def add_buildings(scene: dict, work_dir: Path, out_dir: Path) -> dict:
    """The buildings and their doors, in the Buildings layer, with their
    materials: the walls' and the pitched roofs' table materials, the
    painted openings, the photo, the roof atlas pages, the pages of the walls
    wearing their photos, and the passages' concrete. Returns the blocks of
    the summary they report: where the roofs ended up, on tiles, on the
    atlas or on the aerial, which the checks read back."""
    facade = scene["facade"]
    wall_materials = [table_set_material(e, work_dir, out_dir) for e in facade.get("walls") or []]
    tile_materials = [table_set_material(e, work_dir, out_dir) for e in facade.get("roof_tiles") or []]
    openings = facade.get("openings") or {}
    openings_material = (
        table_set_material({**openings, "base_rgb": (255, 255, 255), "metallic": 0.0,
                            "smoothness": 0.35}, work_dir, out_dir)
        if openings.get("name") else None
    )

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
    # Atlas pages of walls wearing their photos, each with its normal map
    # where it has one. One material per page, not per building: a few draw
    # calls for every photographed wall in the area.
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
            scene, work_dir, wall_materials, aerial,
            openings_material=openings_material, tile_materials=tile_materials,
            photo_materials=photo_materials, passage_material=passage_material,
            roof_materials=roof_materials, report=roof_report,
        )
        build_landmarks(scene, work_dir, DOOR_OBJECTS, DOOR_MATERIALS)
    return {"roofs": roof_report}
