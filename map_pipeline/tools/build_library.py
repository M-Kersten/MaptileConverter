"""Build the material library: the textures Unity dresses the model with.

A development tool (docs/PLAN.md, section 4.2): the pipeline never calls it
and no area's output depends on it. It reads the material table,
src/materials.py, and writes one library that every area shares:

    library/
      materials.json              the table as data, with the file names of each set
      textures/<set>_albedo.jpg   as Poly Haven serves it; a tint stays in materials.json
      textures/<set>_normal.png   OpenGL convention, as Unity wants it
      textures/<set>_mask.png     R metallic, G occlusion, B 0, A smoothness
      ATTRIBUTION.txt

    .venv/bin/python tools/build_library.py [--size 2k] [--offline]
    .venv/bin/python tools/build_library.py --list grass

The sets come from Poly Haven (CC0) through src/textures.py, which keeps the
downloads in work/_textures/: a second run reads them from there, and with
--offline it sends no request and stops at the first file it lacks. The mask
is packed from the set's `arm` map (occlusion, roughness, metallic in R, G,
B). The two cutout sets, the mesh fence and the railing bars, are drawn here
at their real size. --list searches the catalogue for a word, so that a set
can be picked by looking at it.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

# Run as a script from anywhere, the pipeline's modules are found beside it.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import http_util
from src.export import CONTRACT
from src.materials import TABLE
from src.textures import LICENCE, catalogue, fetch_texture

LIBRARY = ROOT / "library"
CACHE = ROOT / "work" / "_textures"
SIZES = {"1k": 1024, "2k": 2048}
# The maps of a Poly Haven set, by their key in its `/files/<id>` answer.
MAPS = ("Diffuse", "nor_gl", "arm")

# The cutout sets drawn here, at their real size: metres between neighbouring
# wires or bars, metres of wire or bar, and whether the wires cross at 45
# degrees (chain-link diamonds) or the bars stand upright. The table's size_m
# is the tile, a whole number of repeats.
DRAWN = {
    "hek_gaas": (0.05, 0.003, True),
    "hek_spijlen": (0.12, 0.02, False),
}


def mask_from_arm(arm: np.ndarray) -> np.ndarray:
    """Unity's mask from Poly Haven's `arm` (R occlusion, G roughness, B
    metallic): R metallic, G occlusion, B 0, A smoothness, 1 - roughness."""
    mask = np.zeros(arm.shape[:2] + (4,), dtype=np.uint8)
    mask[..., 0] = arm[..., 2]
    mask[..., 1] = arm[..., 0]
    mask[..., 3] = 255 - arm[..., 1]
    return mask


def _lines(across: np.ndarray, period: float, width: float) -> np.ndarray:
    """Coverage of parallel lines `period` pixels apart and `width` pixels
    wide, at `across` pixels across them; an edge fades over one pixel."""
    distance = np.abs(across - np.round(across / period) * period)
    return np.clip(width / 2.0 - distance + 0.5, 0.0, 1.0)


def draw_pattern(set_id: str, px: int, size_m: float) -> np.ndarray:
    """The alpha of a drawn set over a tile `size_m` metres and `px` pixels
    square: 1 on wire or bar, 0 in the holes.

    The tile holds a whole number of repeats, so it meets the next tile
    without a seam.
    """
    spacing, width, diagonal = DRAWN[set_id]
    # One repeat along the tile's edge: wires at 45 degrees cross it every
    # sqrt(2) spacings.
    along = spacing * math.sqrt(2.0) if diagonal else spacing
    period = px / max(1, round(size_m / along))
    width_px = width / size_m * px
    centres = np.arange(px, dtype=np.float64) + 0.5
    x, y = np.meshgrid(centres, centres)
    if not diagonal:
        return _lines(x, period, width_px)
    s = math.sqrt(0.5)
    return np.maximum(
        _lines((x + y) * s, period * s, width_px), _lines((x - y) * s, period * s, width_px)
    )


def _srgb8(linear: float) -> int:
    """One channel of a linear colour as an 8-bit sRGB value."""
    c = 12.92 * linear if linear <= 0.0031308 else 1.055 * linear ** (1.0 / 2.4) - 0.055
    return int(round(min(max(c, 0.0), 1.0) * 255.0))


def _write_drawn(set_id: str, row, px: int, textures: Path) -> dict[str, str]:
    """A drawn cutout set in its row's colour and look. The colour fills the
    holes too, so no dark fringe bleeds into the wire when Unity filters it."""
    files = {k: f"{set_id}_{k}.png" for k in ("albedo", "normal", "mask")}
    albedo = np.empty((px, px, 4), dtype=np.uint8)
    albedo[..., :3] = [_srgb8(c) for c in row.rgb]
    albedo[..., 3] = np.round(draw_pattern(set_id, px, row.size_m) * 255.0)
    Image.fromarray(albedo, "RGBA").save(textures / files["albedo"])
    flat = np.empty((px, px, 3), dtype=np.uint8)
    flat[...] = (128, 128, 255)
    Image.fromarray(flat, "RGB").save(textures / files["normal"])
    mask = np.empty((px, px, 4), dtype=np.uint8)
    mask[...] = (round(row.metallic * 255), 255, 0, round(row.smoothness * 255))
    Image.fromarray(mask, "RGBA").save(textures / files["mask"])
    return files


def _write_set(set_id: str, sources: dict[str, Path], textures: Path) -> dict[str, str]:
    """A Poly Haven set: its albedo as served, the normal map, the mask."""
    albedo = sources["Diffuse"]
    files = {
        "albedo": f"{set_id}_albedo{albedo.suffix}",
        "normal": f"{set_id}_normal.png",
        "mask": f"{set_id}_mask.png",
    }
    shutil.copyfile(albedo, textures / files["albedo"])
    with Image.open(sources["nor_gl"]) as image:
        image.convert("RGB").save(textures / files["normal"])
    with Image.open(sources["arm"]) as image:
        arm = np.asarray(image.convert("RGB"))
    Image.fromarray(mask_from_arm(arm), "RGBA").save(textures / files["mask"])
    return files


def _size_warnings(index: dict) -> list[str]:
    """Rows whose set is missing from the catalogue, is not square or covers
    another size than the row says: bricks at the wrong scale."""
    warnings = []
    for row in TABLE:
        if not row.texture or row.texture in DRAWN:
            continue
        dims = (index.get(row.texture) or {}).get("dimensions") or ()
        if len(dims) < 2:
            warnings.append(f"{row.name}: {row.texture} is not in the catalogue")
            continue
        w, h = (float(d) / 1000.0 for d in dims[:2])
        if abs(w - h) > 0.01 * w or abs(w - row.size_m) > 0.01 * w:
            warnings.append(
                f"{row.name}: size_m {row.size_m} but {row.texture} covers {w:g} x {h:g} m"
            )
    return warnings


def _attribution(sets: list[str], index: dict, size: str) -> str:
    lines = [
        f"TerreinLab material library at {size}, written by tools/build_library.py",
        "from the material table, src/materials.py.",
        "",
        f"Textures from Poly Haven, https://polyhaven.com. {LICENCE}",
        "No attribution is required; the authors are named with thanks.",
        "",
    ]
    for set_id in sets:
        if set_id not in DRAWN:
            entry = index.get(set_id) or {}
            authors = ", ".join(entry.get("authors") or {}) or "unknown"
            name = str(entry.get("name") or set_id).strip()
            lines.append(f"{set_id}: {name}, by {authors}. https://polyhaven.com/a/{set_id}")
    drawn = [set_id for set_id in sets if set_id in DRAWN]
    lines += ["", f"Drawn by tools/build_library.py, CC0: {', '.join(drawn)}."]
    return "\n".join(lines) + "\n"


def build(out: Path, cache: Path, size: str = "1k") -> dict:
    """Write the library into `out`, from the sets in `cache` and what has to
    be fetched into it. Returns what was written.

    Every source is found or fetched before anything is written, so a run
    that stops (offline, at the first file it lacks) leaves `out` as it was.
    """
    index = catalogue(cache)
    rows = {}
    for row in TABLE:
        if row.texture:
            rows.setdefault(row.texture, row)
    sources = {
        set_id: {name: fetch_texture(set_id, cache, map_name=name, resolution=size) for name in MAPS}
        for set_id in rows
        if set_id not in DRAWN
    }

    textures = out / "textures"
    textures.mkdir(parents=True, exist_ok=True)
    files = {
        set_id: _write_drawn(set_id, row, SIZES[size], textures)
        if set_id in DRAWN
        else _write_set(set_id, sources[set_id], textures)
        for set_id, row in rows.items()
    }
    written = {name for names in files.values() for name in names.values()}
    for path in sorted(textures.iterdir()):
        if path.name not in written:  # a set the table no longer names
            path.unlink()

    materials = []
    for row in TABLE:
        entry = row._asdict()
        names = files.get(row.texture, {})
        for key in ("albedo", "normal", "mask"):
            entry[key] = f"textures/{names[key]}" if key in names else ""
        materials.append(entry)
    document = {"contract": CONTRACT, "resolution": size, "materials": materials}
    (out / "materials.json").write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    (out / "ATTRIBUTION.txt").write_text(_attribution(list(rows), index, size), encoding="utf-8")

    paths = [out / "materials.json", out / "ATTRIBUTION.txt"] + [textures / n for n in sorted(written)]
    return {
        "sets": len(rows),
        "drawn": sum(1 for set_id in rows if set_id in DRAWN),
        "files": len(paths),
        "bytes": sum(path.stat().st_size for path in paths),
        "warnings": _size_warnings(index),
    }


def list_sets(word: str, index: dict) -> list[str]:
    """The sets whose id, name, categories or tags hold `word`, one line
    each: id, the size it covers in metres, categories."""
    word = word.lower()
    found = []
    for set_id, entry in sorted(index.items()):
        categories = [str(c) for c in entry.get("categories") or ()]
        words = [set_id, str(entry.get("name") or ""), *categories, *map(str, entry.get("tags") or ())]
        if not any(word in w.lower() for w in words):
            continue
        dims = list(entry.get("dimensions") or ())[:2]
        if len(dims) < 2:
            size = "?"
        else:
            w, h = (round(float(d) / 1000.0, 3) for d in dims)
            size = f"{w:g} m" if w == h else f"{w:g} x {h:g} m"
        found.append(f"{set_id:<32} {size:>15}  {', '.join(categories)}")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the material library of docs/PLAN.md, section 4.2."
    )
    parser.add_argument("--size", choices=sorted(SIZES), default="1k",
                        help="resolution of every map (default 1k)")
    parser.add_argument("--out", default=str(LIBRARY), help="the library folder")
    parser.add_argument("--list", metavar="WORD",
                        help="print the catalogue's sets that mention WORD, and stop")
    parser.add_argument("--offline", action="store_true",
                        help="use work/_textures/ alone; stop at the first file it lacks")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    http_util.OFFLINE = args.offline

    if args.list:
        lines = list_sets(args.list, catalogue(CACHE))
        print("\n".join(lines) if lines else f"no set mentions {args.list!r}")
        return 0

    started = time.time()
    out = Path(args.out)
    summary = build(out, CACHE, args.size)
    for warning in summary["warnings"]:
        print(f"warning: {warning}")
    print(
        f"{summary['sets']} sets ({summary['drawn']} drawn), {summary['files']} files, "
        f"{summary['bytes'] / 1e6:.1f} MB in {out}, {time.time() - started:.1f} s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
