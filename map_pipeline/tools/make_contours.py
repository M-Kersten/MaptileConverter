"""Draw the contour-line texture the web app lays behind its pages.

A development tool, run once by hand; the app only reads its output:

    .venv/Scripts/python.exe tools/make_contours.py --out ui/contours.svg

The lines are made up, not taken from a map: a height field built from sine
waves whose frequencies are whole numbers over the tile, so the field at the
right edge is the field at the left edge, and the tile repeats without a seam.
Marching squares on that field, wrapping round at the edges, gives the lines.

The SVG is black strokes on nothing. The page uses it as a mask, so each place
that shows it chooses its own colour and strength in CSS.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def height_field(n: int, seed: int, modes: int, falloff: float) -> np.ndarray:
    """A periodic field on an n x n grid: random waves, long ones strongest."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * (2 * np.pi / n)
    x, y = np.meshgrid(t, t)
    field = np.zeros((n, n))
    for _ in range(modes):
        kx, ky = rng.integers(-6, 7, size=2)
        k = np.hypot(kx, ky)
        if k == 0:
            continue
        phase = rng.uniform(0, 2 * np.pi)
        field += np.cos(kx * x + ky * y + phase) / k**falloff
    return (field - field.min()) / np.ptp(field)


def march(field: np.ndarray, level: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Line segments where the field crosses level, one or two per grid cell.

    Each corner's right and lower neighbour wraps round, so the cells along
    the far edges close the tile."""
    n = field.shape[0]
    a = field                                   # top left
    b = np.roll(field, -1, axis=1)              # top right
    c = np.roll(b, -1, axis=0)                  # bottom right
    d = np.roll(field, -1, axis=0)              # bottom left
    case = (a > level) * 8 + (b > level) * 4 + (c > level) * 2 + (d > level) * 1

    def lerp(p, q):
        return (level - p) / np.where(q == p, 1e-12, q - p)

    segs = []
    rows, cols = np.nonzero((case != 0) & (case != 15))
    for i, j in zip(rows, cols):
        va, vb, vc, vd = a[i, j], b[i, j], c[i, j], d[i, j]
        # The crossing on each cell edge, as (x, y) in grid units.
        top = (j + lerp(va, vb), i)
        right = (j + 1, i + lerp(vb, vc))
        bottom = (j + lerp(vd, vc), i + 1)
        left = (j, i + lerp(va, vd))
        k = case[i, j]
        centre_high = (va + vb + vc + vd) / 4 > level
        pairs = {
            1: [(left, bottom)], 14: [(left, bottom)],
            2: [(bottom, right)], 13: [(bottom, right)],
            3: [(left, right)], 12: [(left, right)],
            4: [(top, right)], 11: [(top, right)],
            6: [(top, bottom)], 9: [(top, bottom)],
            7: [(left, top)], 8: [(left, top)],
            # Saddles: the cell centre says which way the lines bend.
            5: [(left, top), (bottom, right)] if not centre_high else [(left, bottom), (top, right)],
            10: [(left, bottom), (top, right)] if not centre_high else [(left, top), (bottom, right)],
        }[k]
        segs.extend(pairs)
    return segs


def chain(segs, ndigits: int = 4) -> list[list[tuple[float, float]]]:
    """Join segments that share an end into polylines, so the path is short."""
    key = lambda p: (round(p[0], ndigits), round(p[1], ndigits))  # noqa: E731
    ends: dict[tuple, list[int]] = {}
    for idx, (p, q) in enumerate(segs):
        ends.setdefault(key(p), []).append(idx)
        ends.setdefault(key(q), []).append(idx)
    used = [False] * len(segs)

    def walk(line, tail):
        while True:
            nxt = next((s for s in ends.get(key(tail), []) if not used[s]), None)
            if nxt is None:
                return
            used[nxt] = True
            p, q = segs[nxt]
            tail = q if key(p) == key(tail) else p
            line.append(tail)

    lines = []
    for idx, (p, q) in enumerate(segs):
        if used[idx]:
            continue
        used[idx] = True
        fwd = [p, q]
        walk(fwd, q)
        back = [p]
        walk(back, p)
        lines.append(back[::-1][:-1] + fwd)
    return lines


def svg(field: np.ndarray, size: int, levels: int, stroke: float) -> str:
    n = field.shape[0]
    scale = size / n
    paths = []
    for level in np.linspace(0, 1, levels + 2)[1:-1]:
        for line in chain(march(field, level)):
            pts = [(x * scale, y * scale) for x, y in line]
            if len(pts) < 3:
                continue
            d = f"M{pts[0][0]:.1f} {pts[0][1]:.1f}" + "".join(f"L{x:.1f} {y:.1f}" for x, y in pts[1:])
            paths.append(d)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
        f'<path fill="none" stroke="#000" stroke-width="{stroke}" stroke-linejoin="round" '
        f'stroke-linecap="round" d="{"".join(paths)}"/></svg>\n'
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "ui" / "contours.svg")
    ap.add_argument("--size", type=int, default=800, help="tile size in CSS pixels")
    ap.add_argument("--grid", type=int, default=200, help="field samples along one side")
    ap.add_argument("--levels", type=int, default=22, help="how many contour lines")
    ap.add_argument("--stroke", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    field = height_field(args.grid, args.seed, modes=60, falloff=1.6)
    text = svg(field, args.size, args.levels, args.stroke)
    args.out.write_text(text, encoding="utf-8")
    print(f"{args.out}  {len(text) / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
