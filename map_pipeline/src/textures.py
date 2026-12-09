"""Photographed wall surfaces, fetched once and cached.

The generated facade gets its *layout* right — bay spacing, storey lines,
window proportions — but its wall is value noise, and at street level value
noise reads as noise rather than as brick. A photograph of real brickwork,
sampled at its true size, fixes the part the layout cannot.

Poly Haven is the source because its textures are CC0: no attribution
required, no licence to propagate into whatever the model ends up in, and no
API key to manage. Each asset publishes the real-world size it covers, which
is what makes it possible to sample bricks at 210 mm rather than at whatever
size happens to fill the tile — scale is the first thing the eye catches.

Nothing here is required. The download happens once per area, the result is
cached under the work directory, and a run with no network falls back to the
procedural wall. A run started with --offline stops instead, naming the
texture it does not have.

The fetcher, `fetch_texture`, takes any map at any resolution, and the
material library tool (tools/build_library.py) fetches its sets through it
into the same cache, `work/_textures/`.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from .http_util import ServiceError, get_with_retry, must_reuse, short_error

LOG = logging.getLogger(__name__)

API = "https://api.polyhaven.com"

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
FORMAT = "jpg"

LICENCE = "Poly Haven textures are CC0. https://polyhaven.com/license"


class TextureUnavailable(RuntimeError):
    """No photograph could be had, so the caller should draw its own wall."""


def _cache_dir(work_dir: Path) -> Path:
    # Above the per-area directory: the same brick serves every area, and
    # re-downloading it per run would be rude to a service giving it away.
    return work_dir.parent / "_textures"


def _answer(cache: Path, name: str, query: str, description: str, timeout_s: float) -> dict:
    """An answer of the Poly Haven API, asked once and kept in `cache`."""
    path = cache / name
    if path.is_file() or must_reuse(path):
        return json.loads(path.read_text(encoding="utf-8"))
    answer = get_with_retry(
        f"{API}{query}", timeout=timeout_s, max_retries=2, description=description
    ).json()
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(answer), encoding="utf-8")
    return answer


def catalogue(cache: Path, *, timeout_s: float = 60.0) -> dict:
    """Poly Haven's texture catalogue, `/assets?t=textures`, as `assets.json`.

    Keyed by set id; each entry has the set's `name`, `categories`, `tags`,
    `authors` and `dimensions`, the width and height it covers in mm.
    """
    return _answer(cache, "assets.json", "/assets?t=textures", "texture index", timeout_s)


def _map_entry(files: dict, map_name: str) -> dict:
    """One map of an asset's `/files/<id>` answer: its resolutions.

    The albedo goes by several names. Poly Haven is not consistent: most
    assets expose ``Diffuse``, some only ``diff_png``, a few use ``albedo``.
    """
    names = (map_name,)
    if map_name == "Diffuse":
        names = ("Diffuse", "diffuse", "diff", "diff_png", "albedo", "Albedo")
    for key in names:
        entry = files.get(key)
        if isinstance(entry, dict) and entry:
            return entry
    raise TextureUnavailable(f"asset publishes no {map_name} map")


def _pick_file(entry: dict, resolution: str) -> dict:
    """The file of one map at `resolution`, JPEG first: `url`, `md5`, `size`.

    No other resolution stands in: the cached file is named by the one asked.
    """
    formats = entry.get(resolution) or {}
    for fmt in (FORMAT, "png"):
        spec = formats.get(fmt)
        if isinstance(spec, dict) and spec.get("url"):
            return spec
    raise TextureUnavailable(f"asset publishes no {resolution} file of this map")


def fetch_texture(
    slug: str,
    cache: Path,
    *,
    map_name: str = "Diffuse",
    resolution: str = RESOLUTION,
    timeout_s: float = 60.0,
) -> Path:
    """One map of one set at one resolution, or the copy already in `cache`.

    `map_name` is a key of the `/files/<id>` answer (`Diffuse`, `nor_gl`,
    `arm`, ...). The albedo is kept as `<id>_<resolution>.jpg`, any other map
    as `<id>_<map>_<resolution>.jpg`, beside the answer itself, `<id>.json`.
    """
    stem = slug if map_name == "Diffuse" else f"{slug}_{map_name}"
    for existing in sorted(cache.glob(f"{stem}_{resolution}.*")):
        return existing
    # Offline, with nothing on disk, this ends the run.
    must_reuse(cache / f"{stem}_{resolution}.{FORMAT}")

    files = _answer(cache, f"{slug}.json", f"/files/{slug}",
                    f"texture metadata for {slug}", timeout_s)
    spec = _pick_file(_map_entry(files, map_name), resolution)
    description = f"texture {slug}" + ("" if stem == slug else f" {map_name}")
    response = get_with_retry(
        str(spec["url"]),
        timeout=timeout_s,
        max_retries=2,
        expect_binary=True,
        description=description,
    )
    # A damaged file in the cache would stay there for good.
    if spec.get("md5") and hashlib.md5(response.content).hexdigest() != spec["md5"]:
        raise ServiceError(f"{description} arrived damaged: its md5 is not the one listed")
    path = cache / f"{stem}_{resolution}{Path(str(spec['url'])).suffix or '.jpg'}"
    path.write_bytes(response.content)
    LOG.info("cached %s (%.1f MB)", path.name, len(response.content) / 1e6)
    return path


def texture_size_m(slug: str, cache: Path, *, timeout_s: float = 60.0) -> tuple[float, float]:
    """How much wall the photograph covers, in metres.

    Without this the bricks come out at whatever size fills the tile, which is
    the difference between a wall and a photograph of a wall.
    """
    dimensions = (catalogue(cache, timeout_s=timeout_s).get(slug) or {}).get("dimensions")
    if not dimensions or len(dimensions) < 2:
        # A sane default beats failing: most wall textures are a couple of
        # metres square.
        return 2.0, 2.0
    return float(dimensions[0]) / 1000.0, float(dimensions[1]) / 1000.0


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
    timeout_s: float = 60.0,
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

    cache = _cache_dir(work_dir)
    path = fetch_texture(slug, cache, timeout_s=timeout_s)
    photo_w, photo_h = texture_size_m(slug, cache, timeout_s=timeout_s)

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
        try:
            bases[index] = wall_base(
                style,
                size_px,
                work_dir,
                tile_width_m=style.tile_width_m,
                tile_height_m=tile_heights[index],
                tint_strength=tint_strength,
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
    "LICENCE",
    "RESOLUTION",
    "TextureUnavailable",
    "WALL_TEXTURES",
    "catalogue",
    "fetch_texture",
    "load_wall_bases",
    "texture_size_m",
    "wall_base",
]
