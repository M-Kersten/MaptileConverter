"""The painted openings: one small atlas the panels of the openings wear.

Every opening is geometry (`reveals`): a hole in the wall, its reveal, and
a panel at the back. Until package B3 builds frames, glass, mullions and
door leaves in front of it, the panel wears a painting of what fills the
opening. The paintings are few and the same in every area: a window of each
glazing (sash, casement, plain) in each frame colour and three proportions,
a door of each colour with or without a fanlight, a shop door, a shop
front's glass, a shed's roller door, an office's window band, a church's
lancet, an arched window and glasshouse glass. Each is drawn at its usual
size in metres, so a frame comes out about as thick on a real opening as it
is drawn. A shop's sign board and a car park's open deck are not painted:
their panels wear table rows (`walls.panel_material`).

The atlas is one colour page, its normal map from the drawn relief (glass
behind the frame) and a mask with the glass smooth, as URP reads it:
`M_facade_openings`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..facade_layout import ERAS

# Drawn at this many pixels a metre.
PX_PER_M = 90.0
PAD_PX = 4
PAGE_W = 2048

FRAMES = ((236, 233, 224), (226, 214, 190), (56, 74, 62), (120, 104, 92), (70, 74, 78))
DOORS = ((40, 58, 46), (52, 38, 32), (30, 32, 36), (96, 36, 32), (34, 48, 74))
GLASS = (40, 52, 64)
# A shop's glass: its lit inside, warmer and lighter than a window's.
SHOP_GLASS = (104, 98, 86)
STONE = (196, 190, 176)
# Window proportions: width over height below 0.8 is tall, above 1.4 wide.
ASPECTS = (("tall", 1.1, 2.0), ("square", 1.4, 1.4), ("wide", 2.2, 1.3))
PANES = ("sash", "casement", "plain")

# Relief, 0 deepest: glass sits behind its frame.
RELIEF_FRAME, RELIEF_GLASS, RELIEF_LEAF = 0.6, 0.25, 0.45
SMOOTH_GLASS, SMOOTH_FRAME = 0.85, 0.35


def _cells() -> list[tuple[str, tuple, float, float]]:
    """Every painting: (kind, style, width m, height m), in atlas order."""
    cells = []
    for panes in PANES:
        for frame in range(len(FRAMES)):
            for aspect, w, h in ASPECTS:
                cells.append(("window", (panes, frame, aspect), w, h))
    for colour in range(len(DOORS)):
        cells.append(("door", ("house", colour), 1.05, 2.5))
        cells.append(("door", ("plain", colour), 1.05, 2.3))
    cells += [
        ("door", ("glass", 4), 1.8, 2.4),
        ("door", ("shop", 4), 1.1, 3.0),
        ("shop", (), 2.2, 2.8),
        ("roller", (), 4.0, 4.2),
        ("band", (4,), 1.7, 1.6),
        ("band", (0,), 1.7, 1.6),
        ("lancet", (), 1.6, 7.0),
        ("arched", (), 1.4, 3.5),
        ("glass", (), 3.0, 3.0),
    ]
    return cells


CELLS = _cells()
CELL_INDEX = {(kind, style): i for i, (kind, style, _w, _h) in enumerate(CELLS)}


def _nearest(palette, rgb) -> int:
    rgb = np.asarray(rgb, dtype=np.float64)
    return int(np.argmin([float(((np.asarray(p) - rgb) ** 2).sum()) for p in palette]))


def panes_of(era: str) -> str:
    return next((e.panes for e in ERAS if e.name == era), "plain")


@dataclass
class OpeningAtlas:
    """Where each painting lies on the page, in UV (v up)."""

    size: tuple[int, int] = (PAGE_W, PAGE_W)
    rects: list = field(default_factory=list)  # (x, y, w, h) px, y down
    used: dict = field(default_factory=dict)

    def cell_for(self, opening, layout, era: str) -> int:
        """The painting an opening of a wall wears."""
        kind = opening.kind
        if kind == "window":
            panes = panes_of(era)
            if panes == "ribbon":
                panes = "plain"
            ratio = opening.width_m / max(opening.height_m, 1e-6)
            aspect = "tall" if ratio < 0.8 else ("square" if ratio < 1.4 else "wide")
            style = (panes, _nearest(FRAMES, layout.frame_rgb), aspect)
        elif kind == "door":
            if opening.width_m > 1.5:
                style = ("glass", 4)
            elif layout.ground == "shop":
                style = ("shop", 4)
            else:
                style = ("house" if layout.ground == "house" else "plain",
                         _nearest(DOORS, layout.door_rgb))
        elif kind == "band":
            style = (4 if _nearest(FRAMES, layout.frame_rgb) >= 2 else 0,)
        else:
            style = ()
        index = CELL_INDEX.get((kind, style), CELL_INDEX[("glass", ())])
        self.used[index] = self.used.get(index, 0) + 1
        return index

    def cell_uv(self, index: int) -> tuple[float, float, float, float]:
        """``(u0, v0, u1, v1)`` of a painting, half a pixel in from its edge."""
        x, y, w, h = self.rects[index]
        pw, ph = self.size
        return ((x + 0.5) / pw, 1.0 - (y + h - 0.5) / ph,
                (x + w - 0.5) / pw, 1.0 - (y + 0.5) / ph)


def layout_atlas() -> OpeningAtlas:
    """Shelf-pack the paintings at `PX_PER_M`: the same page every run."""
    atlas = OpeningAtlas()
    x = y = shelf = 0
    for _kind, _style, w_m, h_m in CELLS:
        w = int(round(w_m * PX_PER_M))
        h = int(round(h_m * PX_PER_M))
        if x + w + 2 * PAD_PX > PAGE_W:
            x, y, shelf = 0, y + shelf, 0
        atlas.rects.append((x + PAD_PX, y + PAD_PX, w, h))
        x += w + 2 * PAD_PX
        shelf = max(shelf, h + 2 * PAD_PX)
    height = y + shelf
    atlas.size = (PAGE_W, int(np.ceil(height / 64.0)) * 64)
    return atlas


def _box(canvas, relief, smooth, x0, y0, x1, y1, rgb, depth, gloss):
    canvas[y0:y1, x0:x1] = rgb
    relief[y0:y1, x0:x1] = depth
    smooth[y0:y1, x0:x1] = gloss


def _glass(canvas, relief, smooth, x0, y0, x1, y1, rgb=GLASS, ramp=(1.45, 0.7)):
    """Glass with the sky in its upper part."""
    if x1 <= x0 or y1 <= y0:
        return
    shade = np.linspace(ramp[0], ramp[1], y1 - y0)[:, None, None]
    canvas[y0:y1, x0:x1] = np.clip(np.asarray(rgb, np.float32) * shade, 0, 255)
    relief[y0:y1, x0:x1] = RELIEF_GLASS
    smooth[y0:y1, x0:x1] = SMOOTH_GLASS


def draw_cell(kind: str, style: tuple, w: int, h: int):
    """One painting, ``(rgb, relief, smoothness)``, row 0 at its top."""
    px = lambda m: max(1, int(round(m * PX_PER_M)))  # noqa: E731
    canvas = np.zeros((h, w, 3), np.float32)
    relief = np.full((h, w), RELIEF_FRAME, np.float32)
    smooth = np.full((h, w), SMOOTH_FRAME, np.float32)
    f, bar = px(0.06), px(0.04)
    if kind in ("window", "band"):
        if kind == "window":
            panes, frame_i, _aspect = style
        else:
            panes, frame_i = "plain", style[0]
        frame = np.asarray(FRAMES[frame_i], np.float32)
        _box(canvas, relief, smooth, 0, 0, w, h, frame, RELIEF_FRAME, SMOOTH_FRAME)
        _glass(canvas, relief, smooth, f, f, w - f, h - f)
        if panes in ("sash", "casement") and w > 6 * bar:
            c = w // 2 - bar // 2
            _box(canvas, relief, smooth, c, f, c + bar, h - f, frame, RELIEF_FRAME, SMOOTH_FRAME)
        if panes == "sash":
            r = h // 2 - bar // 2
            _box(canvas, relief, smooth, f, r, w - f, r + bar, frame, RELIEF_FRAME, SMOOTH_FRAME)
        elif panes == "casement":
            r = f + int(0.3 * (h - 2 * f))
            _box(canvas, relief, smooth, f, r, w - f, r + bar, frame, RELIEF_FRAME, SMOOTH_FRAME)
    elif kind == "door":
        which, colour = style
        frame = np.asarray(FRAMES[0] if which == "house" else FRAMES[4], np.float32)
        _box(canvas, relief, smooth, 0, 0, w, h, frame, RELIEF_FRAME, SMOOTH_FRAME)
        if which == "glass":
            _glass(canvas, relief, smooth, f, f, w - f, h, ramp=(1.3, 0.8))
            c = w // 2 - bar // 2
            _box(canvas, relief, smooth, c, f, c + bar, h, frame, RELIEF_FRAME, SMOOTH_FRAME)
        elif which == "shop":
            # A glazed door under a fanlight, a push bar across it.
            fan = h - px(2.3)
            _glass(canvas, relief, smooth, f, f, w - f, fan, rgb=SHOP_GLASS, ramp=(1.5, 1.1))
            _box(canvas, relief, smooth, 0, fan, w, fan + f, frame, RELIEF_FRAME, SMOOTH_FRAME)
            _glass(canvas, relief, smooth, 2 * f, fan + 2 * f, w - 2 * f, h - 2 * f, rgb=SHOP_GLASS,
                   ramp=(1.25, 0.8))
            y = h - px(1.05)
            _box(canvas, relief, smooth, 2 * f, y, w - 2 * f, y + bar, (150, 152, 154), RELIEF_FRAME, 0.6)
        else:
            top = f
            if which == "house":
                fan = px(0.4)
                _glass(canvas, relief, smooth, f, f, w - f, fan)
                top = fan + f
            leaf = np.asarray(DOORS[colour], np.float32)
            _box(canvas, relief, smooth, f, top, w - f, h, leaf, RELIEF_LEAF, 0.3)
            # Two panels, a shade darker round their edges.
            for y0, y1 in ((top + px(0.15), top + (h - top) // 2 - px(0.08)),
                           (top + (h - top) // 2 + px(0.08), h - px(0.15))):
                x0, x1 = f + px(0.12), w - f - px(0.12)
                if x1 - x0 > 4 and y1 - y0 > 4:
                    canvas[y0:y1, x0:x1] = leaf * 0.82
                    relief[y0:y1, x0:x1] = RELIEF_LEAF - 0.08
    elif kind == "shop":
        # One pane in a slim anthracite frame under a transom, the shop lit
        # behind it; the bays are the wall's piers.
        frame = np.asarray(FRAMES[4], np.float32)
        _box(canvas, relief, smooth, 0, 0, w, h, frame, RELIEF_FRAME, 0.4)
        transom = px(0.55)
        _glass(canvas, relief, smooth, f, f, w - f, transom, rgb=SHOP_GLASS, ramp=(1.5, 1.1))
        _glass(canvas, relief, smooth, f, transom + f, w - f, h - f, rgb=SHOP_GLASS, ramp=(1.3, 0.85))
    elif kind == "roller":
        grey = np.asarray((168, 172, 174), np.float32)
        _box(canvas, relief, smooth, 0, 0, w, h, grey, RELIEF_LEAF, 0.45)
        rib = px(0.08)
        for y in range(0, h, 2 * rib):
            canvas[y:y + rib // 2] = grey * 0.84
            relief[y:y + rib // 2] = RELIEF_LEAF - 0.1
        _box(canvas, relief, smooth, 0, 0, w, px(0.12), grey * 0.7, RELIEF_FRAME, 0.4)
    elif kind in ("lancet", "arched"):
        stone = np.asarray(STONE, np.float32)
        _box(canvas, relief, smooth, 0, 0, w, h, stone, RELIEF_FRAME, 0.2)
        _glass(canvas, relief, smooth, f, f, w - f, h - f, rgb=(54, 62, 72), ramp=(1.3, 0.75))
        # The head: stone outside the arch, round or pointed.
        rise = w * (np.sqrt(3.0) / 2.0 if kind == "lancet" else 0.5)
        rows = np.arange(min(h, int(rise) + f))[:, None]
        cols = np.arange(w)[None, :]
        x = (cols + 0.5) / w
        y = (rise + f - rows) / max(w, 1)
        if kind == "lancet":
            outside = ((x - 1.0) ** 2 + y ** 2 > 1.0) | (x ** 2 + y ** 2 > 1.0)
        else:
            outside = (x - 0.5) ** 2 + y ** 2 > 0.25
        block = canvas[: len(rows)]
        block[outside] = stone
        relief[: len(rows)][outside] = RELIEF_FRAME
        smooth[: len(rows)][outside] = 0.2
        # Lead cames across the glass.
        for y0 in range(int(rise) + f + px(0.6), h - f, px(0.6)):
            canvas[y0:y0 + max(1, bar // 2), f:w - f] = (70, 70, 72)
    else:  # glasshouse glass
        alu = np.asarray((214, 218, 220), np.float32)
        _box(canvas, relief, smooth, 0, 0, w, h, alu, RELIEF_FRAME, 0.5)
        _glass(canvas, relief, smooth, bar, bar, w - bar, h - bar, rgb=(150, 170, 172), ramp=(1.1, 0.85))
        for c in range(px(0.6), w, px(0.6)):
            _box(canvas, relief, smooth, c, 0, c + bar, h, alu, RELIEF_FRAME, 0.5)
    return np.clip(canvas, 0, 255).astype(np.uint8), relief, smooth


def write_atlas(atlas: OpeningAtlas, work_dir: Path, stem: str = "facade_openings") -> dict:
    """Draw every painting onto the page and write colour, normal and mask
    beside the other textures. Returns their file names."""
    from PIL import Image

    from ..polyhaven import MASK_SUFFIX, NORMAL_SUFFIX

    pw, ph = atlas.size
    colour = np.zeros((ph, pw, 3), np.uint8)
    relief = np.full((ph, pw), RELIEF_FRAME, np.float32)
    smooth = np.full((ph, pw), SMOOTH_FRAME, np.float32)
    for (kind, style, _w, _h), (x, y, w, h) in zip(CELLS, atlas.rects):
        rgb, rel, sm = draw_cell(kind, style, w, h)
        # Each painting's edge carried into its padding, so a mipmap does not
        # read its neighbour.
        pad = ((PAD_PX, PAD_PX), (PAD_PX, PAD_PX))
        colour[y - PAD_PX:y + h + PAD_PX, x - PAD_PX:x + w + PAD_PX] = np.pad(rgb, pad + ((0, 0),), mode="edge")
        relief[y - PAD_PX:y + h + PAD_PX, x - PAD_PX:x + w + PAD_PX] = np.pad(rel, pad, mode="edge")
        smooth[y - PAD_PX:y + h + PAD_PX, x - PAD_PX:x + w + PAD_PX] = np.pad(sm, pad, mode="edge")
    # Relief in metres, about 6 cm from frame to glass, as a normal map
    # (OpenGL, green up; row 0 is the top of the page).
    height = relief * 0.1
    d_dy, d_dx = np.gradient(height, 1.0 / PX_PER_M)
    normal = np.stack([-d_dx, d_dy, np.ones_like(height)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = np.clip((normal * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    mask = np.zeros((ph, pw, 4), np.uint8)
    mask[:, :, 3] = np.clip(smooth * 255.0, 0, 255).astype(np.uint8)
    files = {"colour": f"{stem}.png", "normal": f"{stem}{NORMAL_SUFFIX}", "mask": f"{stem}{MASK_SUFFIX}"}
    work_dir = Path(work_dir)
    Image.fromarray(colour, mode="RGB").save(work_dir / files["colour"])
    Image.fromarray(normal, mode="RGB").save(work_dir / files["normal"])
    Image.fromarray(mask, mode="RGBA").save(work_dir / files["mask"])
    return files


__all__ = ["CELLS", "OpeningAtlas", "draw_cell", "layout_atlas", "write_atlas"]
