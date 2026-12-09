"""Build the material library that Unity dresses the model with (docs/PLAN.md, 4.2).

A development and setup tool: the pipeline does not call it and runs without
the library. Run it from `map_pipeline/`:

    .venv/bin/python tools/build_library.py               # 1k maps
    .venv/bin/python tools/build_library.py --size 2k
    .venv/bin/python tools/build_library.py --list brick  # search Poly Haven
    .venv/bin/python tools/build_library.py --print-colours

It writes `library/` (not in git), one file set per texture of the material
table in `src/materials.py`:

    library/materials.json               the table, as data, with the file names
    library/textures/<set>_albedo.jpg    a png with alpha for a drawn cutout
    library/textures/<set>_normal.png    OpenGL convention, as Unity wants it
    library/textures/<set>_mask.png      R metallic, G occlusion, B 0, A smoothness
    library/ATTRIBUTION.txt

Sets come from Poly Haven (CC0) through `src/polyhaven.py`, which caches every
download in `work/_textures/`, so a second run downloads nothing. The two
cutout patterns, the mesh fence and the railing, are drawn here.

`--print-colours` reads a built library and prints each textured row's mean
albedo (linear, times the tint) and mean roughness: the flat look in Blender.
Copy what should change into the table by hand.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import polyhaven  # noqa: E402
from src.materials import ROWS  # noqa: E402

LIBRARY = ROOT / "library"
CACHE = ROOT / "work" / "_textures"


# ---- Poly Haven sets

def mask_from_arm(arm: np.ndarray) -> np.ndarray:
    """Unity's mask map from Poly Haven's `arm` (occlusion, roughness, metallic in R, G, B).

    R metallic, G occlusion, B free (0), A smoothness, which is 1 - roughness.
    """
    occlusion, roughness, metallic = arm[..., 0], arm[..., 1], arm[..., 2]
    return np.dstack([metallic, occlusion, np.zeros_like(occlusion), 255 - roughness])


def write_polyhaven_set(slug: str, resolution: str, textures: Path, cache: Path) -> None:
    def fetch(map_name):
        return polyhaven.fetch_map(slug, map_name, resolution, cache)

    # The jpg as published: decoding and saving it again would only lose detail.
    shutil.copyfile(fetch("Diffuse"), textures / f"{slug}_albedo.jpg")
    with Image.open(fetch("nor_gl")) as normal:
        normal.convert("RGB").save(textures / f"{slug}_normal.png")
    with Image.open(fetch("arm")) as arm:
        mask = mask_from_arm(np.asarray(arm.convert("RGB")))
    Image.fromarray(mask, "RGBA").save(textures / f"{slug}_mask.png")


# ---- drawn cutouts

def _normal_from_height(height: np.ndarray, pixel_m: float) -> np.ndarray:
    """A tangent-space normal map (OpenGL: green up) from a height field in metres.

    Differences wrap round the edges, so a tiling height gives a tiling map.
    Row 0 is the top of the picture, where v is largest.
    """
    du = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / (2 * pixel_m)
    dv = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) / (2 * pixel_m)
    normal = np.dstack([-du, -dv, np.ones_like(height)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return np.round((normal + 1.0) * 127.5).astype(np.uint8)


def _uv(px: int, size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Metres across (u) and up (v) at each pixel centre, v up."""
    centres = (np.arange(px) + 0.5) * (size_m / px)
    return np.meshgrid(centres, centres[::-1])


def _wire(offset: np.ndarray, radius: float, pixel_m: float):
    """Coverage (0 to 1, a pixel's worth of soft edge) and height of a round wire.

    `offset` is the distance from the wire's axis in metres.
    """
    coverage = np.clip((radius - np.abs(offset)) / pixel_m + 0.5, 0.0, 1.0)
    height = np.sqrt(np.clip(radius**2 - offset**2, 0.0, None))
    return coverage, height


def _cutout(rgb_srgb, coverage, height, occlusion, smoothness, px, size_m):
    """Albedo with alpha, normal and mask of a drawn pattern, as uint8 arrays."""
    albedo = np.empty((px, px, 4), dtype=np.uint8)
    # Every pixel carries the colour, so filtering never pulls in a dark fringe.
    albedo[..., :3] = rgb_srgb
    albedo[..., 3] = np.round(coverage * 255)
    normal = _normal_from_height(height, size_m / px)
    occ = np.round(np.clip(occlusion, 0.0, 1.0) * 255).astype(np.uint8)
    mask = np.dstack([np.zeros_like(occ), occ, np.zeros_like(occ),
                      np.full_like(occ, round(smoothness * 255))])
    return albedo, normal, mask


CHAIN_LINK_MESH_M = 0.05     # between parallel wires: the common Dutch gaas
CHAIN_LINK_WIRE_M = 0.003    # coated wire
CHAIN_LINK_SRGB = (47, 69, 56)  # RAL 6005 moss green, the usual coating


def draw_chain_link(px: int, size_m: float):
    """A chain-link fence: diagonal wires, woven, in diamonds of 50 mm.

    Each wire runs over and under the ones it crosses in turn, which is what
    the height and occlusion show.
    """
    u, v = _uv(px, size_m)
    # Wires at 45 degrees, so a mesh of 50 mm is 71 mm along u; a whole
    # number of diamonds per tile, so the tile repeats.
    pitch = size_m / max(round(size_m / (CHAIN_LINK_MESH_M * np.sqrt(2))), 1)
    pixel_m = size_m / px
    radius = CHAIN_LINK_WIRE_M / 2
    # The weave: along a wire the crossings come every half pitch in u, and the
    # two wires of a crossing sit on opposite sides.
    weave = 0.6 * radius * np.cos(2 * np.pi * u / pitch)
    coverages, heights = [], []
    for along, lift in ((u + v, weave), (u - v, -weave)):
        offset = (((along / pitch) + 0.5) % 1.0 - 0.5) * pitch / np.sqrt(2)
        coverage, height = _wire(offset, radius, pixel_m)
        coverages.append(coverage)
        heights.append(np.where(coverage > 0, height + lift + radius, 0.0))
    coverage = np.maximum(*coverages)
    height = np.maximum(*heights)
    # The lower wire of a crossing is shaded by the one over it.
    occlusion = 1.0 - 0.35 * np.minimum(*coverages)
    return _cutout(CHAIN_LINK_SRGB, coverage, height, occlusion, 0.5, px, size_m)


RAILING_BAR_SPACING_M = 0.12  # a gap of 100 mm, the most building rules allow
RAILING_BAR_M = 0.02
RAILING_SRGB = (40, 41, 45)   # black-grey powder coat


def draw_railing(px: int, size_m: float):
    """A railing: round vertical bars, 20 mm thick, 120 mm apart."""
    u, _ = _uv(px, size_m)
    pitch = size_m / max(round(size_m / RAILING_BAR_SPACING_M), 1)
    offset = (((u / pitch) + 0.5) % 1.0 - 0.5) * pitch
    coverage, height = _wire(offset, RAILING_BAR_M / 2, size_m / px)
    return _cutout(RAILING_SRGB, coverage, height, np.ones_like(u), 0.5, px, size_m)


DRAWN = {"drawn_chain_link": draw_chain_link, "drawn_railing": draw_railing}


def write_drawn_set(slug: str, size_m: float, px: int, textures: Path) -> None:
    albedo, normal, mask = DRAWN[slug](px, size_m)
    Image.fromarray(albedo, "RGBA").save(textures / f"{slug}_albedo.png")
    Image.fromarray(normal, "RGB").save(textures / f"{slug}_normal.png")
    Image.fromarray(mask, "RGBA").save(textures / f"{slug}_mask.png")


# ---- the library

def set_files(slug: str) -> dict[str, str]:
    """The three files of a set, relative to the library directory."""
    albedo = "png" if slug in DRAWN else "jpg"
    return {
        "albedo": f"textures/{slug}_albedo.{albedo}",
        "normal": f"textures/{slug}_normal.png",
        "mask": f"textures/{slug}_mask.png",
    }


def materials_json(resolution: str) -> dict:
    """The table as data: every field of every row, and a textured row's file names."""
    rows = []
    for row in ROWS:
        entry = row._asdict()
        files = set_files(row.texture) if row.texture else {}
        entry.update({key: files.get(key) for key in ("albedo", "normal", "mask")})
        rows.append(entry)
    return {"version": 1, "resolution": resolution, "materials": rows}


def attribution(slugs: list[str], catalogue: dict) -> str:
    lines = [
        "Textures of the TerreinLab material library",
        "",
        "From Poly Haven, CC0 1.0 (public domain): https://polyhaven.com/license",
        "No attribution is needed. The sets and their authors are named as thanks.",
        "",
    ]
    for slug in slugs:
        if slug not in DRAWN:
            authors = ", ".join((catalogue.get(slug) or {}).get("authors") or {})
            lines.append(f"{slug:28s} https://polyhaven.com/a/{slug}  {authors}")
    lines += ["", "Drawn by tools/build_library.py, CC0 as well:", ""]
    lines += [f"{slug:28s} {DRAWN[slug].__doc__.splitlines()[0]}" for slug in slugs
              if slug in DRAWN]
    return "\n".join(lines) + "\n"


def build(out: Path, cache: Path, resolution: str) -> list[str]:
    """Write the whole library into `out`; returns the sets in table order."""
    textures = out / "textures"
    shutil.rmtree(textures, ignore_errors=True)  # a set gone from the table goes too
    textures.mkdir(parents=True)
    px = int(resolution.rstrip("k")) * 1024
    slugs = list(dict.fromkeys(row.texture for row in ROWS if row.texture))
    for number, slug in enumerate(slugs, 1):
        start = time.perf_counter()
        if slug in DRAWN:
            size_m = next(row.size_m for row in ROWS if row.texture == slug)
            write_drawn_set(slug, size_m, px, textures)
        else:
            write_polyhaven_set(slug, resolution, textures, cache)
        print(f"[{number:2d}/{len(slugs)}] {slug} {time.perf_counter() - start:.1f} s",
              flush=True)
    (out / "materials.json").write_text(
        json.dumps(materials_json(resolution), indent=1) + "\n", encoding="utf-8")
    catalogue = polyhaven.catalogue(cache)
    (out / "ATTRIBUTION.txt").write_text(attribution(slugs, catalogue), encoding="utf-8")
    return slugs


# ---- looking things up

def list_sets(word: str, cache: Path) -> None:
    """Print the Poly Haven textures whose id, name, tags or categories hold `word`."""
    word = word.lower()
    found = 0
    for slug, info in sorted(polyhaven.catalogue(cache).items()):
        categories = info.get("categories") or []
        text = " ".join([slug, info.get("name", ""), *categories, *(info.get("tags") or [])])
        if word not in text.lower():
            continue
        found += 1
        size = polyhaven.dimensions_m(info)
        if size is None:
            size_text = "?"
        elif abs(size[0] - size[1]) < 0.005:
            size_text = f"{size[0]:g}"
        else:
            size_text = f"{size[0]:g} x {size[1]:g}"
        print(f"{slug:32s} {size_text:>12s} m  {', '.join(categories)}")
    print(f"{found} textures hold {word!r}. Pictures: https://polyhaven.com/a/<id>")


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def set_colour(out: Path, slug: str) -> tuple[np.ndarray, float]:
    """Mean albedo (linear RGB) and mean roughness of a built set.

    A cutout's mean is taken over what is there: weighted by its alpha.
    """
    files = set_files(slug)
    with Image.open(out / files["albedo"]) as image:
        rgba = np.asarray(image.convert("RGBA"), dtype=np.float64) / 255.0
    with Image.open(out / files["mask"]) as image:
        smoothness = np.asarray(image.convert("RGBA"), dtype=np.float64)[..., 3] / 255.0
    weight = rgba[..., 3]
    total = weight.sum()
    rgb = (_srgb_to_linear(rgba[..., :3]) * weight[..., None]).sum(axis=(0, 1)) / total
    return rgb, 1.0 - float((smoothness * weight).sum() / total)


def print_colours(out: Path) -> None:
    print(f"{'row':24s} {'table rgb':>24s} {'rough':>5s}   {'library rgb':>24s} {'rough':>5s}")
    for row in ROWS:
        if not row.texture:
            continue
        rgb, roughness = set_colour(out, row.texture)
        rgb = tuple(round(float(c * t), 3) for c, t in zip(rgb, row.tint))
        print(f"{row.name:24s} {row.rgb!s:>24s} {row.roughness:5.2f}   "
              f"{rgb!s:>24s} {roughness:5.2f}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--size", choices=("1k", "2k"), default="1k",
                        help="resolution of every map (default 1k)")
    parser.add_argument("--list", metavar="WORD",
                        help="search the Poly Haven catalogue and stop")
    parser.add_argument("--print-colours", action="store_true",
                        help="print the flat colours of a built library and stop")
    args = parser.parse_args(argv)
    if args.list:
        list_sets(args.list, CACHE)
    elif args.print_colours:
        print_colours(LIBRARY)
    else:
        start = time.perf_counter()
        slugs = build(LIBRARY, CACHE, args.size)
        files = [path for path in LIBRARY.rglob("*") if path.is_file()]
        megabytes = sum(path.stat().st_size for path in files) / 1e6
        print(f"{len(slugs)} sets, {len(files)} files, {megabytes:.1f} MB in {LIBRARY}, "
              f"{time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
