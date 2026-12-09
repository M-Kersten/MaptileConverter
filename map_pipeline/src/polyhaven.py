"""Poly Haven textures: the catalogue and the map files, fetched once and cached.

Poly Haven's textures are CC0 and its API needs no key. Each texture
publishes the real size it covers (`dimensions`, in mm), which is what lets a
brick be shown at the size it was scanned.

Everything is cached in one directory, `work/_textures/`, shared by every area
and by `tools/build_library.py`: the catalogue as `assets.json`, a texture's
file list as `<id>.json`, and each map under the name Poly Haven gives it
(`brick_wall_10_diff_1k.jpg`). A file on disk is never fetched again.
"""

from __future__ import annotations

import json
from pathlib import Path

from .http_util import get_with_retry

API = "https://api.polyhaven.com"
TIMEOUT_S = 60.0


def _write(path: Path, data: bytes) -> None:
    # Through a temporary name, so an interrupted download leaves no half file
    # that the next run would take for a cached one.
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".part")
    staging.write_bytes(data)
    staging.replace(path)


def _cached_json(path: Path, url: str, description: str) -> dict:
    if not path.is_file():
        response = get_with_retry(url, timeout=TIMEOUT_S, max_retries=2,
                                  description=description)
        _write(path, response.content)
    return json.loads(path.read_text(encoding="utf-8"))


def catalogue(cache: Path) -> dict[str, dict]:
    """Every texture on Poly Haven by id: name, categories, tags, dimensions, authors."""
    return _cached_json(cache / "assets.json", f"{API}/assets?t=textures",
                        "texture catalogue")


def dimensions_m(info: dict) -> tuple[float, float] | None:
    """Width and height one repeat covers, in metres; None when not published."""
    dimensions = info.get("dimensions") or []
    if len(dimensions) < 2:
        return None
    return float(dimensions[0]) / 1000.0, float(dimensions[1]) / 1000.0


def fetch_map(slug: str, map_name: str, resolution: str, cache: Path) -> Path:
    """One map of one texture as a jpg, from the cache or downloaded into it.

    `map_name` is Poly Haven's key: `Diffuse`, `nor_gl` (normal, OpenGL
    convention) or `arm` (occlusion, roughness, metallic). `resolution` is
    `1k`, `2k` and so on. Every texture publishes every map as a jpg; the png
    is ten times the bytes and Unity compresses the texture again anyway.
    """
    files = _cached_json(cache / f"{slug}.json", f"{API}/files/{slug}",
                         f"texture files for {slug}")
    try:
        url = str(files[map_name][resolution]["jpg"]["url"])
    except (KeyError, TypeError):
        raise LookupError(
            f"Poly Haven publishes no {map_name} map of {slug} at {resolution} as jpg"
        ) from None
    path = cache / url.rsplit("/", 1)[-1]
    if not path.is_file():
        response = get_with_retry(url, timeout=TIMEOUT_S, max_retries=2,
                                  expect_binary=True,
                                  description=f"texture {slug} {map_name}")
        _write(path, response.content)
    return path


__all__ = ["API", "catalogue", "dimensions_m", "fetch_map"]
