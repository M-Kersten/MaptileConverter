"""The texture sets of the wall and roof rows the model wears.

Each row's set is written once (`polyhaven.texture_set`): colour, OpenGL
normal and the metal-smoothness mask, named after the row. A tinted wall
material shares its row's normal and mask; a photographed row gets a colour
map of its own, the photograph's channels scaled to the wall colour
(`polyhaven.tint`), and a neutral row (render, steel cladding) keeps its grey
grain and takes the colour as its base colour.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .. import polyhaven
from ..materials import material as table_row, srgb8
from .materials import TINT_STRENGTH, WallMaterial

LOG = logging.getLogger(__name__)


def write_sets(work_dir: Path, wall_materials: list[WallMaterial], roof_rows: list[str], *,
               size_px: int = 1024, photo: bool = True) -> list[dict]:
    """Every wall and roof material as a scene entry: its name, row, files,
    the colour its map is multiplied by (sRGB 0 to 255), metal and
    smoothness."""
    work_dir = Path(work_dir)
    sets: dict[str, dict] = {}
    missed = []
    wanted = [m.row for m in wall_materials] + list(roof_rows)
    for row_name in dict.fromkeys(wanted):
        row = table_row(row_name)
        sets[row_name], why = polyhaven.texture_set(row, work_dir, row_name, size_px=size_px, photo=photo)
        if why:
            missed.append(f"{row_name} ({why})")
    if missed:
        LOG.warning("drawing the surface of %s; check the network, or set "
                    "facade.photo_textures to false to stop trying", ", ".join(missed))

    from PIL import Image

    entries = []
    plain = [WallMaterial(r, None) for r in roof_rows]
    for m in list(wall_materials) + plain:
        row = table_row(m.row)
        files = dict(sets[m.row])
        base = (255, 255, 255)
        if row.neutral:
            base = tuple(int(v) for v in (m.tint or srgb8(row.rgb)))
        elif m.tint is not None:
            # The photograph scaled to the wall colour, written beside its row's.
            with Image.open(work_dir / files["colour"]) as image:
                pixels = np.asarray(image.convert("RGB"), dtype=np.float64)
            tinted = polyhaven.tint(pixels, m.tint, TINT_STRENGTH)
            files["colour"] = f"{m.name}.png"
            Image.fromarray(np.clip(tinted, 0, 255).astype(np.uint8), mode="RGB").save(
                work_dir / files["colour"])
        entries.append({
            "name": m.name, "row": m.row, "colour": files["colour"], "normal": files["normal"],
            "mask": files["mask"], "base_rgb": list(base), "metallic": float(row.metallic),
            "smoothness": float(row.smoothness), "tile_m": float(row.size_m),
            "slug": files.get("slug"),
        })
    LOG.info("wall and roof materials: %d on %d texture sets (%d photographed)",
             len(entries), len(sets), sum(1 for s in sets.values() if s.get("slug")))
    return entries


__all__ = ["write_sets"]
