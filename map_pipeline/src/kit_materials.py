"""Physically described materials for the kit the pipeline builds itself.

The street furniture, the cars and the boats were drawn on two colour atlases,
each face pointing its UVs at the middle of one flat patch. That keeps the
streetscape to a draw call or two, and it is also why everything in it looked
like the same plastic: a lamp post, a bench and a bollard band differed in
colour and in nothing else. What tells steel from wood from paint on screen is
mostly how rough the surface is, whether it is metal, and the small relief a
normal map gives it -- none of which one colour per face can carry.

So each patch becomes a *surface*: a colour, a metalness, a smoothness, and
where it is worth it a photographed texture set -- colour, normal and
roughness/metal -- sampled at its real size. Surfaces that only differ in paint
colour share one set: the photograph is reduced to a neutral grain and the
colour goes on the material, so nine paint colours cost one download.

Poly Haven is the source for the same reasons as for the walls (see
`src/textures.py`): CC0, no key, and each asset publishes the size it covers.
Every set has a drawn fallback, so a run without network still finishes, and
with the same files.

The maps are written for URP's Lit shader, which is what the trailer is shot
in: normals in the OpenGL convention Unity uses, and a metallic-smoothness map
with metal in R and smoothness in A (`KIT_MASK_SUFFIX`). The FBX carries none
of this beyond the colour map, so the Blender stage writes `materials.json`
and the Unity importer applies it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .http_util import short_error

LOG = logging.getLogger(__name__)

# The suffixes the Unity importer keys on (TerreinLabNames.cs): a normal map is
# imported as one, a mask map as linear data with its alpha kept.
KIT_NORMAL_SUFFIX = "_normal.png"
KIT_MASK_SUFFIX = "_ms.png"
KIT_PREFIX = "kit_"
KIT_MATERIAL_PREFIX = "M_kit_"


@dataclass(frozen=True)
class TextureSet:
    """One photographed (or drawn) surface, shared by every material wearing it.

    `neutral` sets are reduced to a light grey grain so the material's colour
    decides the hue: paint, linen and wicker come in many colours and one
    photograph each. The others keep the photograph's own colour, because the
    colour of wood or granite is part of what makes it read as wood or granite.
    """

    slug: str | None
    neutral: bool
    # What a drawn fallback (and a set without a map for it) uses.
    colour: tuple[int, int, int]
    roughness: float
    metallic: float
    # Metres one tile covers when Poly Haven does not say, or the set is drawn.
    tile_m: float = 1.0


# Chosen by looking at them on a sphere: smooth enough at the size of a lamp
# post that the pattern does not read as a pattern. metal_plate_02, the obvious
# name, has panel seams every half metre, which on a bollard look like a fault.
TEXTURE_SETS: dict[str, TextureSet] = {
    "steel": TextureSet("blue_metal_plate", True, (150, 152, 156), 0.42, 1.0),
    "paint": TextureSet("green_metal_rust", True, (200, 200, 200), 0.5, 0.0),
    "wood": TextureSet("weathered_brown_planks", False, (124, 92, 58), 0.8, 0.0, 1.8),
    "brick": TextureSet("brick_wall_10", False, (146, 96, 78), 0.85, 0.0, 1.9),
    "concrete": TextureSet("brushed_concrete", False, (166, 164, 158), 0.9, 0.0, 2.5),
    "stone": TextureSet("granite_tile", False, (150, 146, 138), 0.6, 0.0, 2.3),
    "linen": TextureSet("rough_linen", True, (222, 216, 200), 0.95, 0.0, 0.27),
    "weave": TextureSet("hessian_230", True, (156, 118, 74), 0.9, 0.0, 0.3),
    "clay": TextureSet("clay_plaster", True, (176, 98, 66), 0.9, 0.0, 2.0),
    # A clipped hedge is leaves at a size no photograph of one leaf describes;
    # drawn blotches with real relief read better from the pavement.
    "leaf": TextureSet(None, False, (74, 102, 54), 0.75, 0.0, 1.2),
}


@dataclass(frozen=True)
class Surface:
    """One material of the kit: a texture set (or none) and how it is worn."""

    texture: str | None
    colour: tuple[int, int, int]
    metallic: float
    # Used where the set has no map for it, and for sets of none.
    smoothness: float


def _paint(colour: tuple[int, int, int]) -> Surface:
    return Surface("paint", colour, 0.0, 0.5)


# Every patch of the furniture atlas (`FURNITURE_PATCHES` in src/facade.py) by
# name, and the car, hull and post patches of the vehicle atlas.
SURFACES: dict[str, Surface] = {
    # Galvanised and stainless: lamp posts, bollards, sign posts.
    "metal": Surface("steel", (168, 170, 174), 1.0, 0.55),
    "wood": Surface("wood", (255, 255, 255), 0.0, 0.2),
    "brick": Surface("brick", (255, 255, 255), 0.0, 0.15),
    "concrete": Surface("concrete", (255, 255, 255), 0.0, 0.1),
    "hedge": Surface("leaf", (255, 255, 255), 0.0, 0.25),
    # Railings: the dark grey-green of most Dutch street steelwork.
    "paint": _paint((70, 84, 78)),
    "stone": Surface("stone", (255, 255, 255), 0.0, 0.4),
    # Shelter and kiosk glass: dark, and nearly a mirror.
    "glass": Surface(None, (40, 52, 58), 0.0, 0.94),
    "bronze": Surface("steel", (150, 112, 64), 1.0, 0.5),
    "canvas": Surface("linen", (222, 216, 200), 0.0, 0.05),
    "rattan": Surface("weave", (166, 126, 80), 0.0, 0.1),
    "terracotta": Surface("clay", (182, 102, 70), 0.0, 0.1),
    "red": _paint((178, 42, 38)),
    "white": _paint((226, 226, 222)),
    "black": _paint((34, 35, 37)),
    "water": Surface(None, (40, 66, 74), 0.0, 0.92),
    "green": _paint((32, 84, 58)),
    "blue": _paint((30, 70, 140)),
    "yellow": _paint((226, 182, 40)),
    "grey": _paint((120, 124, 126)),
    "orange": _paint((238, 112, 22)),
    # Boats: a painted hull, and the timber of the posts they are tied to.
    "hull": _paint((214, 216, 214)),
    "post": Surface("wood", (200, 190, 180), 0.0, 0.2),
}


def car_surface(slot: int) -> str:
    """The surface name of one car colour."""
    return f"car_{slot}"


def car_surfaces(car_paint) -> dict[str, Surface]:
    """Car paint: smooth and a little metallic, with no texture to tile.

    A car seen from a few metres is the reflection in it before it is anything
    else, and a texture at paint's scale is invisible.
    """
    surfaces = {}
    for slot, colour in enumerate(car_paint):
        # The grey and silver ones are the metallic paints.
        spread = max(colour) - min(colour)
        metallic = 0.6 if spread < 12 and 90 < np.mean(colour) < 210 else 0.15
        surfaces[car_surface(slot)] = Surface(None, tuple(int(c) for c in colour), metallic, 0.86)
    return surfaces


def vehicle_atlas_uv(n_colours: int) -> dict[str, list[float]]:
    """Where each surface sits on the vehicle atlas (`build_vehicles` in process.py)."""
    table = {car_surface(slot): [(slot + 0.5) / n_colours, 0.75] for slot in range(n_colours)}
    table["hull"] = [0.25, 0.25]
    table["post"] = [0.75, 0.25]
    return table


# --------------------------------------------------------------------------
# Texture sets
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


def _drawn_set(name: str, spec: TextureSet, size_px: int, seed: int):
    """Colour, normal and metal/roughness for a set with no photograph."""
    from .facade import _value_noise

    rng = np.random.default_rng(seed)
    broad = _value_noise((size_px, size_px), cells=max(3, size_px // 96), rng=rng)
    fine = _value_noise((size_px, size_px), cells=max(12, size_px // 10), rng=rng)
    if name == "leaf":
        # Leaf clusters: blotchy and deep, the gaps between them darker.
        blot = _value_noise((size_px, size_px), cells=max(16, size_px // 14), rng=rng)
        height = 0.55 * blot + 0.3 * fine + 0.15 * broad
        shade = 0.55 + 0.75 * height
        colour = np.asarray(spec.colour, dtype=np.float64)[None, None, :] * shade[:, :, None]
        normal = _height_to_normal(height, 14.0)
        rough = np.clip(spec.roughness + 0.15 * (0.5 - fine), 0, 1)
    else:
        height = 0.6 * broad + 0.4 * fine
        base = 225.0 if spec.neutral else 1.0
        tint = np.full(3, base) if spec.neutral else np.asarray(spec.colour, dtype=np.float64)
        colour = tint[None, None, :] * (0.88 + 0.24 * height)[:, :, None]
        normal = _height_to_normal(height, 3.0)
        rough = np.clip(spec.roughness + 0.12 * (fine - 0.5), 0, 1)
    metal = np.full((size_px, size_px), spec.metallic)
    return colour, normal, _mask(metal, rough)


def _mask(metal: np.ndarray, rough: np.ndarray) -> np.ndarray:
    """URP's metallic-smoothness layout: metal in RGB, smoothness in A."""
    smooth = 1.0 - np.clip(rough, 0.0, 1.0)
    metal = np.clip(metal, 0.0, 1.0)
    return np.dstack([metal, metal, metal, smooth]) * 255.0


def _photo_set(spec: TextureSet, size_px: int, work_dir: Path, timeout_s: float):
    """Colour, normal and metal/roughness from a Poly Haven asset."""
    from .textures import fetch_texture

    colour = _load_rgb(fetch_texture(spec.slug, work_dir, timeout_s=timeout_s), size_px)
    if spec.neutral:
        colour = _neutral(colour)
    try:
        normal = _load_rgb(
            fetch_texture(spec.slug, work_dir, timeout_s=timeout_s, kind="normal"), size_px
        )
    except Exception as exc:  # noqa: BLE001 - a flat normal beats no surface
        LOG.info("no normal map for %s (%s); flat", spec.slug, short_error(exc))
        normal = np.zeros((size_px, size_px, 3)) + np.array([128.0, 128.0, 255.0])
    try:
        # AO, roughness, metal in R, G, B: one download for both maps.
        arm = _load_rgb(
            fetch_texture(spec.slug, work_dir, timeout_s=timeout_s, kind="arm"), size_px
        ) / 255.0
        rough = arm[:, :, 1]
        # A metal set's photograph says where it is bare and where painted or
        # dirty; anything else is no metal at all, whatever the map's noise.
        metal = arm[:, :, 2] if spec.metallic > 0 else np.zeros_like(rough)
    except Exception as exc:  # noqa: BLE001
        LOG.info("no roughness map for %s (%s); constant", spec.slug, short_error(exc))
        rough = np.full((size_px, size_px), spec.roughness)
        metal = np.full((size_px, size_px), spec.metallic)
    return colour, normal, _mask(metal, rough)


def _save(pixels: np.ndarray, path: Path, mode: str) -> None:
    from PIL import Image

    Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode=mode).save(path)


def build_kit_materials(
    work_dir: Path,
    *,
    car_paint=(),
    furniture_uv: dict[str, list[float]] | None = None,
    size_px: int = 1024,
    photo: bool = True,
    timeout_s: float = 60.0,
) -> dict:
    """Write the kit's texture sets and describe its materials for scene.json.

    Returns the scene entry: the texture sets with their files and tile size,
    every surface with its colour, metalness and smoothness, and the two
    atlases as surface name to UV centre, which is how the Blender stage tells
    which faces become which material.
    """
    from .textures import TextureUnavailable, texture_size_m

    if furniture_uv is None:
        from .facade import FURNITURE_PATCHES, furniture_uv as patch_uv

        furniture_uv = {name: list(patch_uv(name)) for name, *_rest in FURNITURE_PATCHES}
    work_dir.mkdir(parents=True, exist_ok=True)
    sets: dict[str, dict] = {}
    drawn: list[str] = []
    for index, (name, spec) in enumerate(TEXTURE_SETS.items()):
        tile_m = spec.tile_m
        made = None
        photographed = False
        if photo and spec.slug:
            try:
                made = _photo_set(spec, size_px, work_dir, timeout_s)
                width_m, _height_m = texture_size_m(spec.slug, work_dir, timeout_s=timeout_s)
                tile_m = max(0.1, float(width_m))
                photographed = True
            except TextureUnavailable as exc:
                drawn.append(f"{name} ({exc})")
            except Exception as exc:  # noqa: BLE001 - never fail a run over a texture
                drawn.append(f"{name} ({short_error(exc)})")
        if made is None:
            made = _drawn_set(name, spec, size_px, seed=4100 + index)
        colour, normal, mask = made

        stem = f"{KIT_PREFIX}{name}"
        files = {
            "colour": f"{stem}.png",
            "normal": f"{stem}{KIT_NORMAL_SUFFIX}",
            "mask": f"{stem}{KIT_MASK_SUFFIX}",
        }
        _save(colour, work_dir / files["colour"], "RGB")
        _save(normal, work_dir / files["normal"], "RGB")
        _save(mask, work_dir / files["mask"], "RGBA")
        sets[name] = {
            **files,
            "tile_m": round(tile_m, 3),
            # Only when the photograph is what was written: the credits and
            # the log should not name an asset the files do not contain.
            "slug": spec.slug if photographed else None,
        }

    surfaces = {**SURFACES, **car_surfaces(car_paint)}
    if drawn:
        LOG.warning(
            "drawing the kit surface for %s; check the network, or set "
            "export.pbr_photo_textures to false to stop trying",
            ", ".join(drawn),
        )
    LOG.info(
        "kit materials: %d surfaces on %d texture sets (%d photographed, %dpx)",
        len(surfaces), len(sets), sum(1 for s in sets.values() if s["slug"]), size_px,
    )
    return {
        "material_prefix": KIT_MATERIAL_PREFIX,
        "sets": sets,
        "surfaces": {
            name: {
                "set": surface.texture,
                "colour": list(surface.colour),
                "metallic": surface.metallic,
                "smoothness": surface.smoothness,
            }
            for name, surface in surfaces.items()
        },
        "atlases": {
            "M_furniture": dict(furniture_uv or {}),
            "M_vehicle": vehicle_atlas_uv(max(1, len(car_paint))),
        },
    }


__all__ = [
    "KIT_MASK_SUFFIX",
    "KIT_MATERIAL_PREFIX",
    "KIT_NORMAL_SUFFIX",
    "SURFACES",
    "TEXTURE_SETS",
    "build_kit_materials",
    "car_surfaces",
    "vehicle_atlas_uv",
]
