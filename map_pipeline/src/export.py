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

# The version of the output contract (docs/PLAN.md, section 4) this pipeline
# writes.
CONTRACT = 1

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
    "textures": (
        "Wall surfaces under the generated facades from Poly Haven (CC0, no "
        "attribution required). https://polyhaven.com"
    ),
}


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
    materials_used: list[str] = (),
    review_spots: list[dict] = (),
    extra: dict[str, Any] | None = None,
) -> dict:
    """Assemble the metadata document.

    `materials_used` is every material in the model, as the Blender stage
    reported it; `review_spots` the eye-level camera spots of the placements
    stage, `{x, y, z, yaw}` in Unity coordinates.
    """
    bbox = geo.bbox
    wgs = rd_bbox_to_wgs84(bbox)
    center_lon, center_lat = geo.to_wgs84(*bbox.center)

    metadata: dict[str, Any] = {
        "name": name,
        "contract": CONTRACT,
        "crs": "EPSG:28992",
        "bbox_rd": [round(v, 3) for v in bbox.as_list()],
        "origin_rd": [round(geo.origin_x, 3), round(geo.origin_y, 3)],
        "ground_z_offset_nap": round(float(terrain.center_z_nap), 4),
        "size_m": round(0.5 * (bbox.width + bbox.height), 3),
        "ahn_model": ahn_model,
        "aerial_layer": aerial.layer_title,
        "lod": lod,
        "unity_axis": "X=east, Y=up(NAP), Z=north",
        "review_spots": list(review_spots),
        "materials_used": list(materials_used),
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
                "aerial ortho, top-down planar UV; used on terrain and roofs"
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


def write_scene_description(
    *,
    name: str,
    geo: GeoContext,
    terrain,
    aerial,
    export_cfg: dict,
    work_dir: Path,
    facade: dict,
    trees: dict,
    furniture: dict,
    barriers: dict,
    rails: dict,
    structures: dict,
    layered: dict,
) -> Path:
    """Write scene.json: everything the Blender stage needs, and nothing else.

    Keeping the heavy parsing on this side is what lets ``blender/scene/`` stay a
    thin reader instead of depending on a CityJSON add-on inside Blender.

    Each stage makes its own section, and an empty one means the stage made
    nothing: `facade` from `facades.build_facades`, `trees` from
    `trees.tree_scene`, `furniture` from `furniture.furniture_scene`,
    `barriers` from `barriers.barrier_scene`, `rails` from `rails.rail_scene`,
    `structures` from `structures.structure_scene` and `layered` from
    `layered.ground_scene`. The Blender builder of each reads it.
    """
    local = geo.local_bbox()
    scene = {
        "name": name,
        "origin_rd": [geo.origin_x, geo.origin_y],
        "ground_z_offset_nap": float(terrain.center_z_nap),
        "bbox_rd": geo.bbox.as_list(),
        "bbox_local": local.as_list(),
        "buildings": {"file": "buildings.npz"},
        "aerial": {
            "file": aerial.path.name,
            "bbox_rd": aerial.bbox.as_list(),
            # The aerial covers exactly the bbox, so its local footprint is the
            # local bbox. Kept explicit so the UV maths has a single source.
            "bbox_local": local.as_list(),
            "size_px": aerial.size_px,
        },
        "facade": facade,
        "trees": trees,
        "furniture": furniture,
        "barriers": barriers,
        "rails": rails,
        "structures": structures,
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
        "layered": layered,
    }

    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "scene.json"
    path.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    LOG.info("wrote %s", path)
    return path


def write_attribution(out_dir: Path) -> Path:
    """Drop the source credits next to the model.

    3DBAG asks for a copyright notice on reuse, and the AHN and aerial layers
    are CC BY 4.0, so the credits travel with the output.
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
        f"Textures:  {ATTRIBUTION['textures']}",
        "",
        "Keep this notice with the model when you redistribute it.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


__all__ = [
    "ATTRIBUTION",
    "CONTRACT",
    "build_metadata",
    "write_attribution",
    "write_metadata",
    "write_scene_description",
]
