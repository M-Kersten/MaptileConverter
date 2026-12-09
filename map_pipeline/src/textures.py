"""Photographed wall surfaces under the painted era tiles.

The generated facade gets its *layout* right -- bay spacing, storey lines,
window proportions -- but its wall is value noise, and at street level value
noise reads as noise rather than as brick. A photograph of real brickwork,
sampled at its true size, fixes the part the layout cannot.

Each facade style paints over the photograph of one wall material of the
table (`STYLE_MATERIALS`), fetched by `src/polyhaven.py`. Only the painted
walls use this module; package B builds walls from the table and removes it
with them.

Nothing here is required. A run with no photograph falls back to the
procedural wall, so the pipeline stays repeatable offline.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .http_util import short_error
from .materials import material
from .polyhaven import TextureUnavailable, photograph, tile, tint

LOG = logging.getLogger(__name__)

# One wall material per facade style, by era. Dutch cities are overwhelmingly
# brick, which is why most of these are. Every one covers two metres of wall
# or more: a one-metre texture repeats four times across a four-metre tile,
# and at that rate the eye picks out the repeat before it picks out the brick.
STYLE_MATERIALS: dict[str, str] = {
    "historic": "Gevel_Baksteen_Historisch",
    "interbellum": "Gevel_Baksteen_Paars",
    "postwar": "Gevel_Stuc_Geverfd",
    "modern": "Gevel_Baksteen_Modern",
    "contemporary": "Gevel_Beton_Glad",
    "monumental": "Gevel_Natuursteen",
    # A Dutch bedrijfshal is blockwork far more often than it is sheet metal.
    "industrial": "Gevel_Betonblokken",
    "ground_home": "Gevel_Baksteen_Groot",
    "ground_retail": "Gevel_Beton_Bekisting",
    "church": "Gevel_Baksteen_Historisch",
    "mosque": "Gevel_Stuc_Geverfd",
    "school": "Gevel_Baksteen_Modern",
    "hall": "Gevel_Beton_Bekisting",
    "parking": "Gevel_Beton_Glad",
    "closed": "Gevel_Baksteen_Groot",
    "technical": "Gevel_Beton_Glad",
    "garages": "Gevel_Baksteen_Paars",
    "ground_horeca": "Gevel_Baksteen_Paars",
    "ground_lobby": "Gevel_Beton_Bekisting",
    "ground_closed": "Gevel_Betonblokken",
    "ground_doors": "Gevel_Baksteen_Groot",
}

# Styles drawn on purpose rather than for want of a photograph: boarding and
# glass, which no brick photograph describes.
DRAWN_STYLES = frozenset({"barn", "outbuilding", "glasshouse"})


def wall_base(
    style,
    size_px: int,
    work_dir: Path,
    *,
    tile_width_m: float,
    tile_height_m: float,
    tint_strength: float = 0.6,
    timeout_s: float = 60.0,
) -> np.ndarray:
    """A photographed wall for one style, tiled and tinted to fit its tile.

    Raises :class:`TextureUnavailable` when there is nothing to load, which is
    the caller's cue to draw the procedural wall instead.
    """
    # By era, not by look: a look is the same brick in a different colour, so
    # it shares its era's photograph and only the tint differs below.
    family = getattr(style, "family", None) or style.name
    name = STYLE_MATERIALS.get(family)
    if not name:
        raise TextureUnavailable(f"no wall material is mapped to the {family} style")
    row = material(name)
    pixels = photograph(row.texture, work_dir, timeout_s=timeout_s)
    size_m = max(row.size_m, 0.1)
    tiled = tile(
        pixels,
        size_px,
        repeats_x=max(tile_width_m / size_m, 0.05),
        repeats_y=max(tile_height_m / size_m, 0.05),
    )
    return tint(tiled, style.wall_rgb, tint_strength)


def load_wall_bases(
    styles: list,
    size_px: int,
    work_dir: Path,
    *,
    tile_heights: list[float],
    tint_strength: float = 0.6,
    timeout_s: float = 60.0,
) -> dict[int, np.ndarray]:
    """Fetch what is available, and say plainly what is not.

    Partial success is the normal case worth supporting: one asset moving or
    one request timing out should cost that one style its photograph, not the
    whole run.
    """
    bases: dict[int, np.ndarray] = {}
    missed: list[str] = []

    for index, style in enumerate(styles):
        if getattr(style, "family", style.name) in DRAWN_STYLES:
            continue
        try:
            bases[index] = wall_base(
                style,
                size_px,
                work_dir,
                tile_width_m=style.tile_width_m,
                tile_height_m=tile_heights[index],
                tint_strength=(
                    tint_strength if getattr(style, "tint", None) is None else float(style.tint)
                ),
                timeout_s=timeout_s,
            )
        except TextureUnavailable as exc:
            missed.append(f"{style.name} ({exc})")
        except Exception as exc:  # noqa: BLE001 - never fail a run over a texture
            missed.append(f"{style.name} ({short_error(exc)})")

    if bases:
        LOG.info(
            "photographed wall surfaces for %d of %d styles", len(bases), len(styles)
        )
    if missed:
        LOG.warning(
            "drawing the wall for %s; %s",
            ", ".join(missed),
            "check the network, or set facade.photo_textures to false to stop trying",
        )
    return bases


__all__ = [
    "DRAWN_STYLES",
    "STYLE_MATERIALS",
    "load_wall_bases",
    "wall_base",
]
