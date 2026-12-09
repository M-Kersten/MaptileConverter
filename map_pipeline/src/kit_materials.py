"""Physically described materials for the kit the pipeline builds itself.

The street furniture is drawn on a colour atlas, each face pointing its UVs
at the middle of one flat patch. That keeps the streetscape to a draw call or
two, and it is also why everything in it looked like the same plastic: a lamp
post, a bench and a bollard band differed in colour and in nothing else. What
tells steel from wood from paint on screen is mostly how rough the surface is,
whether it is metal, and the small relief a normal map gives it -- none of
which one colour per face can carry.

So each patch becomes a row of the material table, `M_kit_<patch>`: a
colour, a metalness, a smoothness, and where it is worth it a photographed
texture set sampled at its real size (`src/polyhaven.py`). Rows that only
differ in paint colour share one set: the photograph is reduced to a neutral
grain and the colour goes on the material, so nine paint colours cost one
download.

The FBX carries none of this beyond the colour map, so the Blender stage
swaps each patch for its row's material, writes `materials.json`, and the
Unity importer applies it.
"""

from __future__ import annotations

import logging
from pathlib import Path

from . import polyhaven
from .materials import ROWS

LOG = logging.getLogger(__name__)

KIT_PREFIX = "kit_"
KIT_MATERIAL_PREFIX = "M_kit_"


def build_kit_materials(
    work_dir: Path,
    *,
    furniture_uv: dict[str, list[float]] | None = None,
    size_px: int = 1024,
    photo: bool = True,
    timeout_s: float = 60.0,
) -> dict:
    """Write the kit's texture sets and describe them for scene.json.

    Returns the scene entry: the texture sets by texture, with their files
    and tile size, and the furniture atlas as patch name to UV centre, which
    is how the Blender stage tells which faces become which material.
    """
    if furniture_uv is None:
        from .atlases import FURNITURE_PATCHES, furniture_uv as patch_uv

        furniture_uv = {name: list(patch_uv(name)) for name, *_rest in FURNITURE_PATCHES}
    work_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for row in ROWS if row.name.startswith(KIT_MATERIAL_PREFIX)]
    sets: dict[str, dict] = {}
    drawn: list[str] = []
    for row in rows:
        if row.texture is None or row.texture in sets:
            continue
        sets[row.texture], missed = polyhaven.texture_set(
            row, work_dir, KIT_PREFIX + polyhaven.stem(row.texture),
            size_px=size_px, photo=photo, timeout_s=timeout_s,
        )
        if missed:
            drawn.append(f"{row.texture} ({missed})")
    if drawn:
        LOG.warning(
            "drawing the kit surface for %s; check the network, or set "
            "export.pbr_photo_textures to false to stop trying",
            ", ".join(drawn),
        )
    LOG.info(
        "kit materials: %d surfaces on %d texture sets (%d photographed, %dpx)",
        len(rows), len(sets), sum(1 for s in sets.values() if s["slug"]), size_px,
    )
    return {
        "material_prefix": KIT_MATERIAL_PREFIX,
        "sets": sets,
        "atlases": {"M_furniture": dict(furniture_uv or {})},
    }


__all__ = ["KIT_MATERIAL_PREFIX", "KIT_PREFIX", "build_kit_materials"]
