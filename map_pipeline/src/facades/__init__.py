"""The facades: what the walls and roofs of the buildings wear (package B).

The pipeline calls `build_facades` once, after every stage that reads the
area. It gets the buildings as `buildings.build_buildings` left them, the BAG
use, the BGT surfaces (which ground in front of a wall is public), the aerial
photo and the config's `facade` and `buildings` sections, and returns the
`facade` section of `scene.json`. Anything else the Blender stage needs is
written into the work dir: `blender/scene/buildings.py` gets the whole scene
description and the work dir.

Today the walls are painted tiles, one per era and look (`src/facade.py`).
`load_config` checks the `facade` section through `check_settings`.
"""

from __future__ import annotations

import logging
from pathlib import Path

from ..facade import MAX_LOOKS_PER_ERA, LookPlan, generate_facade_textures

LOG = logging.getLogger(__name__)


def check_settings(settings: dict) -> None:
    """Check the config's `facade` section, in place."""
    variants = int(settings["variants"])
    if variants < 1:
        raise ValueError(f"facade.variants must be at least 1, got {variants}")
    settings["variants"] = variants

    looks = int(settings["looks_per_era"])
    if looks < 1:
        raise ValueError(f"facade.looks_per_era must be at least 1, got {looks}")
    if looks > MAX_LOOKS_PER_ERA:
        # Clamped rather than refused: the extra textures would be duplicates
        # of earlier ones, so the only cost of asking for them is memory.
        LOG.warning(
            "facade.looks_per_era %d is above the %d the palettes can fill; using %d",
            looks, MAX_LOOKS_PER_ERA, MAX_LOOKS_PER_ERA,
        )
        looks = MAX_LOOKS_PER_ERA
    settings["looks_per_era"] = looks


def build_facades(
    buildings,
    *,
    usage,
    surfaces,
    aerial,
    work_dir: Path,
    facade_cfg: dict,
    buildings_cfg: dict,
) -> dict:
    """The facade stage: what the buildings wear, as the `facade` section of
    `scene.json`.

    `buildings` is the `BuildingSet`, `usage` the `UsageSet` (empty when the
    BAG is off), `surfaces` the `SurfaceSet` and `aerial` the `AerialResult`.
    """
    settings = dict(facade_cfg)
    settings["ground_by_function"] = bool(len(usage))
    # The look allocation the buildings were numbered against. Generating a
    # different set here would put the wrong wall on every building after the
    # first era whose count changed.
    plan = LookPlan(buildings.facade_looks) if buildings.facade_looks else None
    paths = generate_facade_textures(work_dir, facade_cfg=settings, plan=plan)
    ground_variants = (2 if len(usage) else 1) if facade_cfg["ground_floor"] else 0
    return {
        "files": [colour.name for colour, _ in paths],
        "normal_files": [normal.name if normal else None for _, normal in paths],
        "tile_width_m": float(facade_cfg["tile_width_m"]),
        "floor_height_m": float(facade_cfg["floor_height_m"]),
        "variants": len(paths),
        "ground_floor": bool(facade_cfg.get("ground_floor", False)),
        "ground_variants": int(ground_variants),
        "ground_floor_height_m": float(facade_cfg.get("ground_floor_height_m", 3.6)),
        "monumental_tile_m": float(facade_cfg.get("monumental_tile_m", 7.0)),
        "monumental_bay_m": float(facade_cfg.get("monumental_bay_m", 9.0)),
        "industrial_tile_m": float(facade_cfg.get("industrial_tile_m", 9.0)),
        "industrial_bay_m": float(facade_cfg.get("industrial_bay_m", 6.0)),
    }


__all__ = ["build_facades", "check_settings"]
