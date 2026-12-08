"""Writes metadata.json and the scene description the Blender stage reads.

``metadata.json`` is the contract that lets Unity walk back from a local metre
position to NAP and RD, and from there to WGS84 for GPS tracks or POIs.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .geo import GeoContext, rd_bbox_to_wgs84

LOG = logging.getLogger(__name__)

ATTRIBUTION = {
    "buildings": (
        "3DBAG by the 3D geoinformation research group, TU Delft, and Kadaster "
        "(CC BY 4.0). https://3dbag.nl"
    ),
    "terrain": (
        "AHN (Actueel Hoogtebestand Nederland) via PDOK (CC BY 4.0). "
        "https://www.ahn.nl"
    ),
    "aerial": (
        "Luchtfoto via PDOK / Beeldmateriaal Nederland (CC BY 4.0). "
        "https://www.beeldmateriaal.nl"
    ),
    "bgt": (
        "Trees, water, land cover, road surfaces, railway track, bridges, "
        "tunnels, street furniture, parking bays and mooring posts from the BGT "
        "(Basisregistratie Grootschalige Topografie) via PDOK, CC BY 4.0."
    ),
    "bag": (
        "Building function from the BAG (Basisregistratie Adressen en "
        "Gebouwen) via PDOK, CC BY 4.0."
    ),
    "roads": (
        "Road centrelines and street names from the NWB (Nationaal Wegenbestand) "
        "by Rijkswaterstaat, via PDOK (CC0)."
    ),
    "chargers": (
        "Public charging points from the NDW charging point register, CC0. "
        "https://opendata.ndw.nu"
    ),
    "waterworks": (
        "Bridge clearances and openings, locks and weirs from the water boards' "
        "register (IMWA), Het Waterschapshuis via PDOK, CC BY-SA 4.0. "
        "waterworks.json is shared under the same licence."
    ),
    "top10nl": (
        "Building types (churches, towers, car parks) from BRT TOP10NL, "
        "Kadaster via PDOK, CC BY 4.0."
    ),
    "monuments": (
        "Rijksmonumenten from the national monument register, Rijksdienst "
        "voor het Cultureel Erfgoed. https://monumentenregister.cultureelerfgoed.nl"
    ),
    "turbines": (
        "Wind turbines, hub heights and rotor diameters from RIVM's Atlas "
        "Leefomgeving. https://www.atlasleefomgeving.nl"
    ),
    "textures": (
        "Wall surfaces under the generated facades, the photographed paving, "
        "and the steel, paint, timber and stone of the street furniture, from "
        "Poly Haven (CC0, no attribution required). https://polyhaven.com"
    ),
    "mapillary": (
        "Street-level imagery from Mapillary contributors (CC BY-SA 4.0), used "
        "to read facades. https://www.mapillary.com"
    ),
    "mapillary_objects": (
        "Positions of shop signs, bins, bike racks, lamps and signs from "
        "Mapillary's map features (CC BY-SA 4.0). https://www.mapillary.com"
    ),
    "osm": (
        "Terraces, statues, steps, street furniture, lane counts, crossings, "
        "speed humps, signalled junctions and building kinds from OpenStreetMap: "
        "© OpenStreetMap contributors, available under the Open Database "
        "Licence (ODbL). https://www.openstreetmap.org/copyright"
    ),
    "signs": (
        "Traffic signs from the NDW traffic sign register (Nationaal Dataportaal "
        "Wegverkeer), open data. https://docs.ndw.nu/producten/verkeersborden/"
    ),
    "sign_art": (
        "Traffic sign artwork: the RVV 1990 signs from Wikimedia Commons, public "
        "domain (Auteurswet article 11). https://commons.wikimedia.org"
    ),
}


def roof_material_name(page: int, pages: int) -> str:
    """`M_roof` for one page, `M_roof_00` and up for several, as the facades."""
    return "M_roof" if pages == 1 else f"M_roof_{page:02d}"


def build_metadata(
    *,
    name: str,
    geo: GeoContext,
    terrain,
    aerial,
    buildings,
    facade_cfg: dict,
    lod: str,
    ahn_model: str,
    trees=None,
    extra: dict[str, Any] | None = None,
    roof_files: list[str] | None = None,
) -> dict:
    """Assemble the metadata document.

    `roof_files` names the roof atlas pages when the roofs have their own
    photo, which changes what the materials are for.
    """
    bbox = geo.bbox
    wgs = rd_bbox_to_wgs84(bbox)
    center_lon, center_lat = geo.to_wgs84(*bbox.center)

    metadata: dict[str, Any] = {
        "name": name,
        "crs": "EPSG:28992",
        "bbox_rd": [round(v, 3) for v in bbox.as_list()],
        "origin_rd": [round(geo.origin_x, 3), round(geo.origin_y, 3)],
        "ground_z_offset_nap": round(float(terrain.center_z_nap), 4),
        "size_m": round(0.5 * (bbox.width + bbox.height), 3),
        "ahn_model": ahn_model,
        "aerial_layer": aerial.layer_title,
        "lod": lod,
        "unity_axis": "X=east, Y=up(NAP), Z=north",
        # Everything below is additive: the fields above are the documented
        # contract, these make the output self-describing.
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bbox_wgs84": [round(v, 8) for v in wgs.as_list()],
        "origin_wgs84": [round(center_lon, 8), round(center_lat, 8)],
        "terrain": {
            "coverage": terrain.coverage_id,
            "source_resolution_m": terrain.resolution_m,
            "grid_spacing_m": round(terrain.grid_m, 4),
            **terrain.stats(),
        },
        "aerial": aerial.to_dict(),
        "buildings": {
            **buildings.stats(),
            "lod": lod,
            "ground_surfaces": "dropped (hidden under the terrain)",
        },
        "trees": (
            {
                **trees.stats(),
                "source": "BGT vegetatieobject_punt",
                "heights_from": "AHN DSM minus DTM, local maximum at each point",
                "spawn_list": "trees.json",
            }
            if trees is not None and len(trees)
            else {"count": 0}
        ),
        "materials": {
            "M_aerial": (
                "aerial ortho, top-down planar UV; used on the terrain"
                if roof_files
                else "aerial ortho, top-down planar UV; used on terrain and roofs"
            ),
            **(
                {
                    roof_material_name(i, len(roof_files)): (
                        f"roof atlas {name}: the ortho over each roof at a finer "
                        "resolution than the ground, one rectangle per building "
                        "or terrace, top-down UV into it"
                    )
                    for i, name in enumerate(roof_files)
                }
                if roof_files
                else {}
            ),
            "M_facade": (
                "generated facade, UV in metres: "
                f"{facade_cfg['tile_width_m']} m per tile across, "
                f"one storey up (nominal {facade_cfg['floor_height_m']} m)"
            ),
            **(
                {
                    "M_facade_ground": (
                        "ground storey, one tile over "
                        f"{facade_cfg['ground_floor_height_m']} m"
                    )
                }
                if facade_cfg.get("ground_floor")
                else {}
            ),
            **({"M_tree": "bark and foliage atlas"} if trees and len(trees) else {}),
        },
        "unity_import": {
            "local_to_rd": "rd_x = local_x + origin_rd[0], rd_y = local_z + origin_rd[1]",
            "local_to_nap": "nap = local_y + ground_z_offset_nap",
            "note": (
                "Unity Z is RD northing and Unity Y is NAP height. Import the "
                "FBX with Scale Factor 1 and Convert Units on."
            ),
        },
        "attribution": ATTRIBUTION,
    }

    if extra:
        metadata.update(extra)
    return metadata


def write_metadata(metadata: dict, out_dir: Path, filename: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    LOG.info("wrote %s", path)
    return path


def _atlas_uv() -> dict[str, list[float]]:
    """The furniture atlas as a name to UV-centre map, for the scene file."""
    from .facade import FURNITURE_PATCHES, furniture_uv

    return {name: list(furniture_uv(name)) for name, *_rest in FURNITURE_PATCHES}


def write_scene_description(
    *,
    name: str,
    geo: GeoContext,
    terrain,
    aerial,
    facade_paths: list[tuple[Path, Path | None]],
    facade_cfg: dict,
    buildings_cfg: dict,
    export_cfg: dict,
    work_dir: Path,
    tree_texture: Path | None = None,
    water_texture: Path | None = None,
    furniture_texture: Path | None = None,
    sign_texture: Path | None = None,
    traffic_texture: Path | None = None,
    landmark_file: Path | None = None,
    surfaces_cfg: dict | None = None,
    road_class_names: dict | None = None,
    surface_class_names: dict | None = None,
    furniture_cfg: dict | None = None,
    fence_texture: Path | None = None,
    barriers_cfg: dict | None = None,
    vehicle_texture: Path | None = None,
    vehicles_cfg: dict | None = None,
    rail_texture: Path | None = None,
    rail_kind_names: dict | None = None,
    platform_file: str | None = None,
    structure_texture: Path | None = None,
    structure_brick: tuple[Path, Path] | None = None,
    deck_paving: str | None = None,
    structure_kind_names: dict | None = None,
    passage_texture: Path | None = None,
    car_colours: int = 6,
    ground_variants: int = 0,
    photo_textures: list[Path] | None = None,
    photo_normals: list | None = None,
    layered: dict | None = None,
    roof_atlas=None,
    kit: dict | None = None,
) -> Path:
    """Write scene.json: everything the Blender stage needs, and nothing else.

    Keeping the heavy parsing on this side is what lets ``process.py`` stay a
    thin reader instead of depending on a CityJSON add-on inside Blender.
    """
    local = geo.local_bbox()
    surfaces_cfg = surfaces_cfg or {}
    furniture_cfg = furniture_cfg or {}
    scene = {
        "name": name,
        "origin_rd": [geo.origin_x, geo.origin_y],
        "ground_z_offset_nap": float(terrain.center_z_nap),
        "bbox_rd": geo.bbox.as_list(),
        "bbox_local": local.as_list(),
        "terrain": {
            "file": "terrain_mesh.npz" if getattr(terrain, "mesh", None) is not None
            else "terrain_grid.npz",
        },
        "buildings": {
            "file": "buildings.npz",
            # Concrete for the lining of the passages cut under buildings.
            **({"passage_texture": passage_texture.name} if passage_texture is not None else {}),
        },
        # The roofs' own photo: the pages, and the UVs per roof triangle in
        # buildings.npz order. Empty when the roofs are on the aerial.
        "roofs": (
            {
                "file": "roofs.npz",
                "textures": list(roof_atlas.files),
                "materials": [
                    roof_material_name(i, len(roof_atlas.files))
                    for i in range(len(roof_atlas.files))
                ],
            }
            if roof_atlas is not None and roof_atlas.ok
            else {}
        ),
        "aerial": {
            "file": aerial.path.name,
            "bbox_rd": aerial.bbox.as_list(),
            # The aerial covers exactly the bbox, so its local footprint is the
            # local bbox. Kept explicit so the UV maths has a single source.
            "bbox_local": local.as_list(),
            "size_px": aerial.size_px,
        },
        "facade": {
            "files": [colour.name for colour, _ in facade_paths],
            "normal_files": [
                normal.name if normal else None for _, normal in facade_paths
            ],
            "tile_width_m": float(facade_cfg["tile_width_m"]),
            "floor_height_m": float(facade_cfg["floor_height_m"]),
            "variants": len(facade_paths),
            "ground_floor": bool(facade_cfg.get("ground_floor", False)),
            "ground_variants": int(ground_variants),
            # Atlas pages of walls that wear their own street photos, read by
            # the buildings' per-triangle photo page and UVs.
            "photo_files": [path.name for path in (photo_textures or [])],
            # A normal map per page, or "" for a page of photographs.
            "photo_normal_files": [
                path.name if path else "" for path in (photo_normals or [None] * len(photo_textures or []))
            ],
            "ground_floor_height_m": float(
                facade_cfg.get("ground_floor_height_m", 3.6)
            ),
            "monumental_tile_m": float(facade_cfg.get("monumental_tile_m", 7.0)),
            "monumental_bay_m": float(facade_cfg.get("monumental_bay_m", 9.0)),
            "industrial_tile_m": float(facade_cfg.get("industrial_tile_m", 9.0)),
            "industrial_bay_m": float(facade_cfg.get("industrial_bay_m", 6.0)),
        },
        "trees": (
            {"file": "trees.npz", "texture": tree_texture.name}
            if tree_texture is not None
            else {}
        ),
        "surfaces": (
            {
                "file": "surfaces.npz",
                "texture": water_texture.name,
                "water_depth_m": float(surfaces_cfg.get("water_depth_m", 1.2)),
                "road_geometry": bool(surfaces_cfg.get("road_geometry", True)),
                # Named so the Blender stage can label each road object with
                # what it is rather than with a number.
                "road_class_names": road_class_names or {},
                # And so the terrain's own vertex groups come out called
                # "ground_road_asphalt" rather than "ground_class_1".
                "class_names": surface_class_names or {},
            }
            if water_texture is not None
            else {}
        ),
        "furniture": (
            {
                "file": "furniture.npz",
                "texture": furniture_texture.name,
                "lamp_height_m": float(furniture_cfg.get("lamp_height_m", 5.0)),
                "bollard_height_m": float(furniture_cfg.get("bollard_height_m", 0.9)),
                "bench_length_m": float(furniture_cfg.get("bench_length_m", 1.8)),
                # Where each material sits in the atlas. Passed rather than
                # hard-coded on both sides, because the Blender script only
                # gets what is bundled for it and two copies of a UV table is
                # two copies to get wrong.
                "atlas_uv": _atlas_uv(),
            }
            if furniture_texture is not None
            else {}
        ),
        # Every face on one atlas with real holes round each outline, so a
        # round sign is round and its back is the same shape in aluminium.
        "signs": (
            {"file": "signs.npz", "texture": sign_texture.name}
            if sign_texture is not None
            else {}
        ),
        # Lights, road paint and covers arrive as finished meshes: the
        # Blender stage only moves them to the model's origin. The signs
        # are the signs stage's, above.
        "traffic": (
            {"file": "traffic.npz", "texture": traffic_texture.name}
            if traffic_texture is not None
            else {}
        ),
        # Windmill sails, wind turbines, doors and solar panels, as triangles.
        "landmarks": {"file": landmark_file.name} if landmark_file is not None else {},
        # Barriers share the furniture atlas, so they are gated on the same
        # texture existing rather than on one of their own.
        "barriers": (
            {
                "file": "barriers.npz",
                # The alpha-clipped fence texture, not the furniture atlas:
                # a fence is mostly holes and the atlas has none.
                "texture": fence_texture.name,
                "fence_tile_m": float(
                    (barriers_cfg or {}).get("fence_tile_m", 2.5)
                ),
            }
            if fence_texture is not None
            else {}
        ),
        "vehicles": (
            {
                "file": "vehicles.npz",
                "texture": vehicle_texture.name,
                "car_height_m": float((vehicles_cfg or {}).get("car_height_m", 1.5)),
                "car_colours": int(car_colours),
            }
            if vehicle_texture is not None
            else {}
        ),
        "rails": (
            {
                "file": "rails.npz",
                "texture": rail_texture.name,
                "kind_names": rail_kind_names or {},
                # Metres of track one tile of the atlas covers, which is what
                # puts the sleepers at roughly their real spacing.
                "tile_length_m": 2.0,
            }
            if rail_texture is not None
            else {}
        ),
        # Station platforms (`src/platforms.py`): one object each, in plain
        # materials by name, so a photographed paving of the same name wins.
        "platforms": {"file": platform_file} if platform_file else {},
        "structures": (
            {
                "file": "structures.npz",
                "texture": structure_texture.name,
                "kind_names": structure_kind_names or {},
                # Brick for the sides and arches of bridge bodies, and the
                # ground's own paving for the top of their decks.
                **(
                    {"brick_texture": structure_brick[0].name, "brick_normal": structure_brick[1].name}
                    if structure_brick else {}
                ),
                **({"deck_paving": deck_paving} if deck_paving else {}),
            }
            if structure_texture is not None
            else {}
        ),
        "export": {
            "fbx_name": export_cfg["fbx_name"],
            "aerial_name": export_cfg["aerial_name"],
            "blend_name": export_cfg.get("blend_name", "model.blend"),
            # Physics proxies, off by default: they cost FBX size and most
            # people importing this want a picture. A drone or a vehicle sim
            # wants them, because the thing it needs -- a fence a drone cannot
            # tunnel through -- is not the thing a renderer wants.
            "collision": bool(export_cfg.get("collision", False)),
            "collision_tree_crowns": bool(
                export_cfg.get("collision_tree_crowns", True)
            ),
        },
        # The furniture's and the vehicles' physical materials: texture sets,
        # surfaces and which atlas patch becomes which (src/kit_materials.py).
        # Empty keeps the flat atlases.
        "kit": dict(kit or {}),
    }
    # The modellers' style: the ground is the coarse terrain with roads,
    # walkways and grass as their own objects on it, and the walkways carry
    # the curb generator. Blender builds that instead of the terrain mesh and
    # the street objects.
    if layered:
        scene["style"] = "layered"
        scene["layered"] = dict(layered)

    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "scene.json"
    path.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    LOG.info("wrote %s", path)
    return path


def write_attribution(
    out_dir: Path, *, mapillary: bool = False, mapillary_textures: bool = False,
    osm: bool = False, mapillary_objects: bool = False, chargers: bool = False,
    extra: tuple[str, ...] = (),
) -> Path:
    """Drop the source credits next to the model.

    3DBAG asks for a copyright notice on reuse, and the AHN and aerial layers
    are CC BY 4.0, so the credits travel with the output. Mapillary photos are
    CC BY-SA 4.0 and are credited when a run used them. NDW's charging points,
    the water boards, TOP10NL, the monument register and RIVM's turbines are
    credited when they went in (`chargers`, `extra`).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "ATTRIBUTION.txt"
    lines = [
        "This model was built from open Dutch government data.",
        "",
        f"Buildings: {ATTRIBUTION['buildings']}",
        f"Terrain:   {ATTRIBUTION['terrain']}",
        f"Aerial:    {ATTRIBUTION['aerial']}",
        f"BGT:       {ATTRIBUTION['bgt']}",
        f"BAG:       {ATTRIBUTION['bag']}",
        f"NWB:       {ATTRIBUTION['roads']}",
        *([f"Chargers:  {ATTRIBUTION['chargers']}"] if chargers else []),
        *[
            f"{label:<10} {ATTRIBUTION[key]}"
            for key, label in (
                ("waterworks", "Water:"), ("top10nl", "TOP10NL:"),
                ("monuments", "Monuments:"), ("turbines", "Turbines:"),
            )
            if key in extra
        ],
        f"Textures:  {ATTRIBUTION['textures']}",
        f"Signs:     {ATTRIBUTION['signs']}",
        f"Sign art:  {ATTRIBUTION['sign_art']}",
    ]
    if mapillary:
        lines.append(f"Photos:    {ATTRIBUTION['mapillary']}")
    if mapillary_objects:
        lines.append(f"Objects:   {ATTRIBUTION['mapillary_objects']}")
    if osm:
        lines.append(f"OSM:       {ATTRIBUTION['osm']}")
    if mapillary_textures:
        lines += [
            "",
            "Some walls wear textures made from Mapillary photos. Those textures",
            "(photo_wall_*.jpg, and the model wherever it shows them) are derived",
            "from CC BY-SA 4.0 images: credit the photographers, listed in",
            "photo_credits.json, and share them under the same licence.",
        ]
    lines += [
        "",
        "Keep this notice with the model when you redistribute it.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


__all__ = [
    "ATTRIBUTION",
    "build_metadata",
    "roof_material_name",
    "write_attribution",
    "write_metadata",
    "write_scene_description",
]
