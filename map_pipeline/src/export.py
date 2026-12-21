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
        "Positions of bins, bike racks, lamps and poles from "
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


def build_metadata(
    *,
    name: str,
    geo: GeoContext,
    terrain,
    aerial,
    buildings: dict,
    materials: dict,
    lod: str,
    ahn_model: str,
    trees=None,
    extra: dict[str, Any] | None = None,
) -> dict:
    """Assemble the metadata document.

    `buildings` and `materials` are the buildings' blocks
    (`src.stages.buildings.metadata`): their numbers, and what the photo, the
    roof pages and the facades are for.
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
        "buildings": dict(buildings),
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
            **materials,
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
    from .atlases import FURNITURE_PATCHES, furniture_uv

    return {name: list(furniture_uv(name)) for name, *_rest in FURNITURE_PATCHES}


def write_scene_description(
    *,
    name: str,
    geo: GeoContext,
    terrain,
    aerial,
    export_cfg: dict,
    work_dir: Path,
    tree_texture: Path | None = None,
    furniture_texture: Path | None = None,
    sign_texture: Path | None = None,
    traffic_texture: Path | None = None,
    furniture_cfg: dict | None = None,
    furniture_models: str | None = None,
    kit: dict | None = None,
    buildings: dict | None = None,
    ground: dict | None = None,
) -> Path:
    """Write scene.json: everything the Blender stage needs, and nothing else.

    Keeping the heavy parsing on this side is what lets ``blender/scene/`` stay a
    thin reader instead of depending on a CityJSON add-on inside Blender.

    `buildings` and `ground` are the blocks of the buildings' stages and of
    the ground's (`scene` in `src/stages/`). The buildings' `buildings`,
    `roofs` and `facade` go where Blender has always found them, the rest of
    theirs and the ground's after the street detail, and the ground itself
    (`layered`) last.
    """
    local = geo.local_bbox()
    furniture_cfg = furniture_cfg or {}
    buildings, ground = dict(buildings or {}), dict(ground or {})
    layered = ground.pop("layered", None)
    scene = {
        "name": name,
        "origin_rd": [geo.origin_x, geo.origin_y],
        "ground_z_offset_nap": float(terrain.center_z_nap),
        "bbox_rd": geo.bbox.as_list(),
        "bbox_local": local.as_list(),
        "buildings": buildings.pop("buildings", {}),
        "roofs": buildings.pop("roofs", {}),
        "aerial": {
            "file": aerial.path.name,
            "bbox_rd": aerial.bbox.as_list(),
            # The aerial covers exactly the bbox, so its local footprint is the
            # local bbox. Kept explicit so the UV maths has a single source.
            "bbox_local": local.as_list(),
            "size_px": aerial.size_px,
        },
        "facade": buildings.pop("facade", {}),
        "trees": (
            {"file": "trees.npz", "texture": tree_texture.name}
            if tree_texture is not None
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
                # The kit's modelled pieces, packed (src/kit_models.py); a
                # kind with a model is drawn with it or not at all.
                **({"models": furniture_models} if furniture_models else {}),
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
        # The rest of the buildings' blocks (the landmarks), and the ground's
        # but the ground itself: the barriers, rails, platforms and structures.
        **buildings,
        **ground,
        "export": {
            "fbx_name": export_cfg["fbx_name"],
            "aerial_name": export_cfg["aerial_name"],
            "blend_name": export_cfg.get("blend_name", "model.blend"),
            # Physics proxies, off by default: they cost FBX size and most
            # people importing this want a picture. A drone or a driving sim
            # wants them, because the thing it needs -- a fence a drone cannot
            # tunnel through -- is not the thing a renderer wants.
            "collision": bool(export_cfg.get("collision", False)),
            "collision_tree_crowns": bool(
                export_cfg.get("collision_tree_crowns", True)
            ),
        },
        # The furniture's physical materials: texture sets by texture, and
        # where each atlas patch is (src/kit_materials.py).
        # Empty keeps the flat atlases.
        "kit": dict(kit or {}),
    }
    if layered:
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
    "write_attribution",
    "write_metadata",
    "write_scene_description",
]
