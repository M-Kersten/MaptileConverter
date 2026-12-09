"""Poly Haven textures: fetched once, cached, and made into the sets the model wears.

Poly Haven is the source because its textures are CC0 -- no attribution
required, no licence to carry into whatever the model ends up in -- and its
API needs no key. Each texture publishes the real size it covers, which is
what lets a brick be sampled at 210 mm rather than at whatever size fills a
tile: scale is the first thing the eye catches. The size is kept in the
material table (`src/materials.py`), so a run never needs the catalogue.

Every download goes through `http_util.get_with_retry` into one cache,
`work/_textures/`, shared by every area: a texture's file list as
``<slug>.json`` and each map as ``<slug>_1k.jpg``, ``<slug>_normal_1k.jpg``,
``<slug>_arm_1k.jpg``. A file on disk is never fetched again, and an offline
run reads what is there.

`texture_set` turns a row's texture into the three maps URP's Lit shader
takes, at `export.pbr_texture_px`: colour, a normal map in the OpenGL
convention Unity uses, and a mask with metal in R and smoothness in A
(`MASK_SUFFIX`, the layout the Unity importer expects). A set it cannot have
is drawn instead, so a run without network still finishes, with the same
files.
"""

from __future__ import annotations

import json
import logging
import zlib
from pathlib import Path

import numpy as np

from .http_util import get_with_retry, short_error

LOG = logging.getLogger(__name__)

API = "https://api.polyhaven.com"
# 1k is more than enough for a tile of 512 px or a set of 1024, and keeps a
# download to about a megabyte rather than fifty.
RESOLUTION = "1k"
FORMAT = "jpg"

# The suffixes the Unity importer keys on (TerreinLabNames.cs): a normal map is
# imported as one, a mask map as linear data with its alpha kept.
NORMAL_SUFFIX = "_normal.png"
MASK_SUFFIX = "_ms.png"

# Sets drawn here on purpose rather than photographed, by the name after
# "drawn:" in the material table, with the seed each is drawn with.
DRAWN_PREFIX = "drawn:"
DRAWN = {"leaf": 4109}


class TextureUnavailable(RuntimeError):
    """No photograph could be had, so the caller draws its own surface."""


def cache_dir(work_dir: Path) -> Path:
    # Above the per-area directory: the same brick serves every area, and
    # downloading it again per run would be rude to a service giving it away.
    return Path(work_dir).parent / "_textures"


def stem(texture: str) -> str:
    """The name a texture's files are written under: its slug, or its drawn name."""
    return texture[len(DRAWN_PREFIX):] if texture.startswith(DRAWN_PREFIX) else texture


# Poly Haven is not consistent in naming its maps: most assets expose
# ``Diffuse``, some only ``diff_png``, a few ``albedo``. The normal map wanted
# is the OpenGL one; ``arm`` packs AO, roughness and metal in R, G and B.
_MAP_KEYS = {
    "diffuse": ("Diffuse", "diffuse", "diff", "diff_png", "albedo", "Albedo"),
    "normal": ("nor_gl", "Normal", "normal", "nor"),
    "arm": ("arm", "ARM"),
}


def _pick_file(entry: dict) -> str:
    resolutions = [RESOLUTION] + [r for r in entry if r != RESOLUTION]
    for resolution in resolutions:
        formats = entry.get(resolution) or {}
        for fmt in (FORMAT, "png", "jpg"):
            spec = formats.get(fmt)
            if isinstance(spec, dict) and spec.get("url"):
                return str(spec["url"])
    raise TextureUnavailable("asset publishes no downloadable file")


def fetch_map(slug: str, work_dir: Path, *, kind: str = "diffuse", timeout_s: float = 60.0) -> Path:
    """One map of one texture, from the cache or downloaded into it.

    `kind` is "diffuse", "normal" (OpenGL convention) or "arm" (AO,
    roughness, metal in R, G, B).
    """
    cache = cache_dir(work_dir)
    cache.mkdir(parents=True, exist_ok=True)
    tag = RESOLUTION if kind == "diffuse" else f"{kind}_{RESOLUTION}"
    for existing in cache.glob(f"{slug}_{tag}.*"):
        return existing

    meta_path = cache / f"{slug}.json"
    if meta_path.is_file():
        files = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        response = get_with_retry(
            f"{API}/files/{slug}", timeout=timeout_s, max_retries=2,
            description=f"texture metadata for {slug}",
        )
        files = response.json()
        meta_path.write_text(json.dumps(files), encoding="utf-8")

    entry = next(
        (files[k] for k in _MAP_KEYS[kind] if isinstance(files.get(k), dict) and files[k]), None
    )
    if entry is None:
        raise TextureUnavailable(f"{slug} publishes no {kind} map")
    url = _pick_file(entry)
    path = cache / f"{slug}_{tag}{Path(url).suffix or '.jpg'}"
    response = get_with_retry(
        url, timeout=timeout_s, max_retries=2, expect_binary=True,
        description=f"texture {slug} ({kind})",
    )
    path.write_bytes(response.content)
    LOG.info("cached %s (%.1f MB)", path.name, len(response.content) / 1e6)
    return path


def photograph(slug: str, work_dir: Path, *, timeout_s: float = 60.0) -> np.ndarray:
    """A texture's colour map as float RGB, 0 to 255."""
    from PIL import Image

    with Image.open(fetch_map(slug, work_dir, timeout_s=timeout_s)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64)


def tile(pixels: np.ndarray, size_px: int, repeats_x: float, repeats_y: float) -> np.ndarray:
    """Resample a texture so it repeats the given number of times across a tile.

    Sampling with wrapped indices rather than stitching whole copies means a
    fractional repeat count works, which it has to: a 4 m tile over a 3 m
    photograph is 1.33 repeats, not 1 or 2.
    """
    height, width = pixels.shape[:2]
    ys = (np.arange(size_px) * (repeats_y * height / size_px)).astype(int) % height
    xs = (np.arange(size_px) * (repeats_x * width / size_px)).astype(int) % width
    return pixels[np.ix_(ys, xs)]


def tint(pixels: np.ndarray, target, strength: float) -> np.ndarray:
    """Pull a photograph towards a colour without flattening its grain.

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


# --------------------------------------------------------------------------
# Texture sets for URP's Lit shader
# --------------------------------------------------------------------------


def _load_rgb(path: Path, size_px: int) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(
            image.convert("RGB").resize((size_px, size_px), Image.LANCZOS), dtype=np.float64
        )


def _neutral(pixels: np.ndarray) -> np.ndarray:
    """A photograph as light grey grain, its mean near white.

    The material's colour multiplies this. A mid-grey base would make every
    colour come out a third darker than asked for, so the grain sits round 88%
    and only the scratches and wear go below it.
    """
    lum = pixels @ np.array([0.2126, 0.7152, 0.0722])
    lum = lum / max(float(lum.mean()), 1.0)
    grey = np.clip(225.0 * lum, 0, 255)
    return np.repeat(grey[:, :, None], 3, axis=2)


def _height_to_normal(height: np.ndarray, strength: float) -> np.ndarray:
    """A tangent-space normal map (OpenGL, +Y up the image) from a height field.

    `strength` is the relief as drawn at 1024 px. The slopes are measured per
    texel, so they are scaled by the size, or a small test texture of the
    same pattern would come out ten times as steep.
    """
    strength = strength * height.shape[1] / 1024.0
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
    # Image rows run down the picture, the normal's Y runs up it.
    dy = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) * 0.5
    n = np.dstack([-dx * strength, -dy * strength, np.ones_like(height)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return (n * 0.5 + 0.5) * 255.0


def _mask(metal: np.ndarray, rough: np.ndarray) -> np.ndarray:
    """URP's metallic-smoothness layout: metal in RGB, smoothness in A."""
    smooth = 1.0 - np.clip(rough, 0.0, 1.0)
    metal = np.clip(metal, 0.0, 1.0)
    return np.dstack([metal, metal, metal, smooth]) * 255.0


def _drawn_set(row, size_px: int):
    """Colour, normal and mask drawn in the row's flat look."""
    from .atlases import value_noise as _value_noise
    from .materials import srgb8

    name = stem(row.texture)
    seed = DRAWN.get(name, zlib.crc32(name.encode("utf-8")) % 10000)
    rng = np.random.default_rng(seed)
    broad = _value_noise((size_px, size_px), cells=max(3, size_px // 96), rng=rng)
    fine = _value_noise((size_px, size_px), cells=max(12, size_px // 10), rng=rng)
    if name == "leaf":
        # Leaf clusters: blotchy and deep, the gaps between them darker.
        blot = _value_noise((size_px, size_px), cells=max(16, size_px // 14), rng=rng)
        height = 0.55 * blot + 0.3 * fine + 0.15 * broad
        shade = 0.55 + 0.75 * height
        colour = np.asarray(srgb8(row.rgb), dtype=np.float64)[None, None, :] * shade[:, :, None]
        normal = _height_to_normal(height, 14.0)
        rough = np.clip(row.roughness + 0.15 * (0.5 - fine), 0, 1)
    else:
        height = 0.6 * broad + 0.4 * fine
        hue = np.full(3, 225.0) if row.neutral else np.asarray(srgb8(row.rgb), dtype=np.float64)
        colour = hue[None, None, :] * (0.88 + 0.24 * height)[:, :, None]
        normal = _height_to_normal(height, 3.0)
        rough = np.clip(row.roughness + 0.12 * (fine - 0.5), 0, 1)
    metal = np.full((size_px, size_px), row.metallic)
    return colour, normal, _mask(metal, rough)


def _photo_set(row, size_px: int, work_dir: Path, timeout_s: float):
    """Colour, normal and mask from the Poly Haven asset."""
    slug = row.texture
    colour = _load_rgb(fetch_map(slug, work_dir, timeout_s=timeout_s), size_px)
    if row.neutral:
        colour = _neutral(colour)
    try:
        normal = _load_rgb(fetch_map(slug, work_dir, timeout_s=timeout_s, kind="normal"), size_px)
    except Exception as exc:  # noqa: BLE001 - a flat normal beats no surface
        LOG.info("no normal map for %s (%s); flat", slug, short_error(exc))
        normal = np.zeros((size_px, size_px, 3)) + np.array([128.0, 128.0, 255.0])
    try:
        # AO, roughness, metal in R, G, B: one download for both maps.
        arm = _load_rgb(fetch_map(slug, work_dir, timeout_s=timeout_s, kind="arm"), size_px) / 255.0
        rough = arm[:, :, 1]
        # A metal set's photograph says where it is bare and where painted or
        # dirty; anything else is no metal at all, whatever the map's noise.
        metal = arm[:, :, 2] if row.metallic > 0 else np.zeros_like(rough)
    except Exception as exc:  # noqa: BLE001
        LOG.info("no roughness map for %s (%s); constant", slug, short_error(exc))
        rough = np.full((size_px, size_px), row.roughness)
        metal = np.full((size_px, size_px), row.metallic)
    return colour, normal, _mask(metal, rough)


def _save(pixels: np.ndarray, path: Path, mode: str) -> None:
    from PIL import Image

    Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode=mode).save(path)


def texture_set(
    row, work_dir: Path, file_stem: str, *, size_px: int, photo: bool = True, timeout_s: float = 60.0
) -> tuple[dict, str | None]:
    """The row's texture as colour, normal and mask maps, written to `work_dir`.

    Files are ``<file_stem>.png``, ``<file_stem>_normal.png`` and
    ``<file_stem>_ms.png``, `size_px` square. Photographed when `photo` and
    the photograph can be had, drawn in the row's flat look otherwise.
    Returns the scene entry -- the files, the metres one tile covers, and the
    slug only when the photograph is what was written -- and, for a
    photograph that could not be had, why.
    """
    made, missed = None, None
    if photo and not row.texture.startswith(DRAWN_PREFIX):
        try:
            made = _photo_set(row, size_px, work_dir, timeout_s)
        except TextureUnavailable as exc:
            missed = str(exc)
        except Exception as exc:  # noqa: BLE001 - never fail a run over a texture
            missed = short_error(exc)
    photographed = made is not None
    if made is None:
        made = _drawn_set(row, size_px)
    colour, normal, mask = made
    files = {
        "colour": f"{file_stem}.png",
        "normal": f"{file_stem}{NORMAL_SUFFIX}",
        "mask": f"{file_stem}{MASK_SUFFIX}",
    }
    _save(colour, work_dir / files["colour"], "RGB")
    _save(normal, work_dir / files["normal"], "RGB")
    _save(mask, work_dir / files["mask"], "RGBA")
    # The credits and the log should not name an asset the files do not contain.
    return {**files, "tile_m": round(row.size_m, 3), "slug": row.texture if photographed else None}, missed


__all__ = [
    "API", "DRAWN", "DRAWN_PREFIX", "MASK_SUFFIX", "NORMAL_SUFFIX", "RESOLUTION",
    "TextureUnavailable", "cache_dir", "fetch_map", "photograph", "stem", "texture_set",
    "tile", "tint",
]
