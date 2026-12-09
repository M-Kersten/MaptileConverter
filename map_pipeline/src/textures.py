"""Photographed wall surfaces under the painted facade tiles of `src/facade.py`.

Package B of docs/PLAN.md deletes this module together with `src/facade.py`.
The photographs come from Poly Haven through `src/polyhaven.py`, which keeps
them in `work/_textures/` beside the library tool's downloads.

The generated facade gets its *layout* right — bay spacing, storey lines,
window proportions — but its wall is value noise, and at street level value
noise reads as noise rather than as brick. A photograph of real brickwork,
sampled at its true size, fixes the part the layout cannot.

Nothing here is required. The download happens once, the result is cached,
and a run with no network falls back to the procedural wall.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from . import polyhaven
from .http_util import short_error

LOG = logging.getLogger(__name__)

# One surface per facade style, chosen to match what the style is describing.
# Dutch cities are overwhelmingly brick, which is why most of these are.
#
# Every one of these covers about two metres of wall or more. A one-metre
# texture has to repeat four times across a four-metre tile, and at that rate
# the eye picks out the repeat before it picks out the brick.
WALL_TEXTURES: dict[str, str] = {
    "historic": "medieval_red_brick",
    "interbellum": "brick_wall_10",
    "postwar": "painted_plaster_wall",
    "modern": "brick_wall_006",
    "contemporary": "concrete_wall_008",
    "monumental": "sandstone_blocks_04",
    # A Dutch bedrijfshal is blockwork far more often than it is sheet metal.
    "industrial": "concrete_block_wall",
    "ground_home": "large_red_bricks",
    "ground_retail": "concrete_wall_007",
}

# 1k is more than enough under a 512 px tile, and keeps the download to about a
# megabyte per style rather than fifty.
RESOLUTION = "1k"


class TextureUnavailable(RuntimeError):
    """No photograph could be had, so the caller should draw its own wall."""


def _tile_to(pixels: np.ndarray, size_px: int, repeats_x: float, repeats_y: float) -> np.ndarray:
    """Resample a texture so it repeats the given number of times across a tile.

    Sampling with wrapped indices rather than stitching whole copies means a
    fractional repeat count works, which it has to: a 4 m tile over a 3 m
    photograph is 1.33 repeats, not 1 or 2.
    """
    height, width = pixels.shape[:2]
    ys = (np.arange(size_px) * (repeats_y * height / size_px)).astype(int) % height
    xs = (np.arange(size_px) * (repeats_x * width / size_px)).astype(int) % width
    return pixels[np.ix_(ys, xs)]


def _tint(pixels: np.ndarray, target: tuple[int, int, int], strength: float) -> np.ndarray:
    """Pull a photograph towards a style's colour without flattening its grain.

    Each channel is scaled so the mean lands on the target, which moves the
    colour while leaving every brick, joint and stain exactly where it was.
    Blending back towards the original by ``strength`` keeps some of the
    photograph's own character.
    """
    if strength <= 0.0:
        return pixels

    mean = pixels.reshape(-1, 3).mean(axis=0)
    mean[mean < 1.0] = 1.0
    scaled = pixels * (np.asarray(target, dtype=np.float64) / mean)
    return np.clip(pixels * (1.0 - strength) + scaled * strength, 0, 255)


def wall_base(
    style,
    size_px: int,
    work_dir: Path,
    *,
    tile_width_m: float,
    tile_height_m: float,
    tint_strength: float = 0.6,
) -> np.ndarray:
    """A photographed wall for one style, tiled and tinted to fit its tile.

    Raises :class:`TextureUnavailable` when there is nothing to load, which is
    the caller's cue to draw the procedural wall instead.
    """
    # By era, not by look: a look is the same brick in a different colour, so
    # it shares its era's photograph and only the tint differs below.
    family = getattr(style, "family", None) or style.name
    slug = WALL_TEXTURES.get(family)
    if not slug:
        raise TextureUnavailable(f"no texture is mapped to the {family} style")

    from PIL import Image

    # Above the per-area directory: the same brick serves every area.
    cache = work_dir.parent / "_textures"
    path = polyhaven.fetch_map(slug, "Diffuse", RESOLUTION, cache)
    # A sane default beats failing: most wall textures are a couple of metres.
    info = polyhaven.catalogue(cache).get(slug) or {}
    photo_w, photo_h = polyhaven.dimensions_m(info) or (2.0, 2.0)

    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float64)

    tiled = _tile_to(
        pixels,
        size_px,
        repeats_x=max(tile_width_m / max(photo_w, 0.1), 0.05),
        repeats_y=max(tile_height_m / max(photo_h, 0.1), 0.05),
    )
    return _tint(tiled, style.wall_rgb, tint_strength)


def load_wall_bases(
    styles: list,
    size_px: int,
    work_dir: Path,
    *,
    tile_heights: list[float],
    tint_strength: float = 0.6,
) -> dict[int, np.ndarray]:
    """Fetch what is available, and say plainly what is not.

    Partial success is the normal case worth supporting: one asset moving or
    one request timing out should cost that one style its photograph, not the
    whole run.
    """
    bases: dict[int, np.ndarray] = {}
    missed: list[str] = []

    for index, style in enumerate(styles):
        try:
            bases[index] = wall_base(
                style,
                size_px,
                work_dir,
                tile_width_m=style.tile_width_m,
                tile_height_m=tile_heights[index],
                tint_strength=tint_strength,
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
    "RESOLUTION",
    "WALL_TEXTURES",
    "TextureUnavailable",
    "load_wall_bases",
    "wall_base",
]
