"""Drawn atlases that are not facades, and the helpers they share with them.

Trees, concrete structures, rails, fences and street furniture each wear one
small atlas drawn here with Pillow, so a whole class of objects costs one
material. They lived in `src/facade.py`; they are apart so the facade work
(package B) and the ground and structures work (package A) do not edit the
same file. `value_noise` and `relief_to_normal_map` are shared with the
facade tiles.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)


def value_noise(shape: tuple[int, int], cells: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth tiling noise in 0..1, used to break up flat colour."""
    coarse = rng.random((cells, cells))
    # Wrap one row and column so the upsampled result tiles seamlessly.
    wrapped = np.pad(coarse, ((0, 1), (0, 1)), mode="wrap")

    ys = np.linspace(0, cells, shape[0], endpoint=False)
    xs = np.linspace(0, cells, shape[1], endpoint=False)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    ty = (ys - y0)[:, None]
    tx = (xs - x0)[None, :]
    # Smoothstep keeps the interpolation from looking like a grid of ramps.
    ty = ty * ty * (3 - 2 * ty)
    tx = tx * tx * (3 - 2 * tx)

    v00 = wrapped[np.ix_(y0, x0)]
    v01 = wrapped[np.ix_(y0, x0 + 1)]
    v10 = wrapped[np.ix_(y0 + 1, x0)]
    v11 = wrapped[np.ix_(y0 + 1, x0 + 1)]

    return (
        v00 * (1 - tx) * (1 - ty)
        + v01 * tx * (1 - ty)
        + v10 * (1 - tx) * ty
        + v11 * tx * ty
    )


# How far the relief actually stands out, in tile-widths. Small: a facade is
# nearly flat, and overdoing this makes windows look like portholes.
RELIEF_DEPTH = 0.035


def relief_to_normal_map(relief: np.ndarray, depth: float = RELIEF_DEPTH) -> np.ndarray:
    """Turn a relief field into a tangent-space normal map.

    Uses the OpenGL convention, green pointing up, which is what Blender and
    Unity both expect. Gradients wrap, so the normal map tiles exactly like the
    colour it came from.
    """
    scale = depth * relief.shape[0]
    # np.roll wraps, which keeps the seams of a tiling texture consistent.
    d_dx = (np.roll(relief, -1, axis=1) - np.roll(relief, 1, axis=1)) * 0.5 * scale
    d_dy = (np.roll(relief, -1, axis=0) - np.roll(relief, 1, axis=0)) * 0.5 * scale

    # Surface normal of a height field is (-dz/dx, -dz/dy, 1), normalised.
    normal = np.stack([-d_dx, -d_dy, np.ones_like(relief)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)

    return np.clip((normal * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)


def generate_tree_texture(work_dir: Path, size_px: int = 512, seed: int = 7) -> Path:
    """One atlas holding bark and foliage, so all trees cost a single material.

    The left half is bark and the right half foliage. Trunk UVs sample the left,
    canopy UVs the right, which keeps every tree in the scene on one draw call.
    """
    from PIL import Image

    rng = np.random.default_rng(seed)
    half = size_px // 2
    canvas = np.zeros((size_px, size_px, 3), dtype=np.float64)

    # Bark: brown with vertical grain.
    bark = np.zeros((size_px, half, 3), dtype=np.float64)
    bark[:, :] = (96, 72, 54)
    streaks = value_noise((size_px, half), cells=max(4, half // 6), rng=rng)
    fine = value_noise((size_px, half), cells=max(8, half // 2), rng=rng)
    bark *= 1.0 + 0.30 * ((0.7 * streaks + 0.3 * fine) - 0.5)[:, :, None] * 2.0
    canvas[:, :half] = bark

    # Foliage: mottled green, darker low down so a canopy reads as rounded.
    leaf = np.zeros((size_px, size_px - half, 3), dtype=np.float64)
    leaf[:, :] = (78, 108, 56)
    blobs = value_noise((size_px, size_px - half), cells=max(5, half // 10), rng=rng)
    speckle = value_noise((size_px, size_px - half), cells=max(10, half // 3), rng=rng)
    leaf *= 1.0 + 0.34 * ((0.6 * blobs + 0.4 * speckle) - 0.5)[:, :, None] * 2.0
    shade = np.linspace(0.72, 1.16, size_px)[:, None, None]
    leaf *= shade
    canvas[:, half:] = leaf

    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "tree.png"
    Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)[::-1], mode="RGB").save(
        path, format="PNG"
    )
    LOG.info("wrote %s (bark and foliage atlas, %dpx)", path.name, size_px)
    return path


def generate_structure_texture(
    work_dir: Path, size_px: int = 256, seed: int = 77
) -> Path:
    """Concrete for bridge decks, piers and tunnel walls.

    One tiling surface rather than four: everything here is cast concrete, and
    telling a deck from a pier is what the separate objects are for.
    """
    from PIL import Image

    rng = np.random.default_rng(seed)
    canvas = np.zeros((size_px, size_px, 3), dtype=np.float64)
    canvas[:, :] = (150, 148, 144)

    broad = value_noise((size_px, size_px), cells=max(3, size_px // 64), rng=rng)
    grit = value_noise((size_px, size_px), cells=max(12, size_px // 6), rng=rng)
    canvas *= 1.0 + 0.16 * (broad - 0.5)[:, :, None] * 2.0
    canvas *= 1.0 + 0.10 * (grit - 0.5)[:, :, None] * 2.0

    # Shutter lines, the one thing that says cast concrete rather than stone.
    for offset in range(0, size_px, max(8, size_px // 4)):
        band = max(1, size_px // 128)
        canvas[offset : offset + band, :] *= 0.92

    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "structure.png"
    Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB").save(path)
    LOG.info("wrote %s (concrete, %dpx)", path.name, size_px)
    return path


def generate_rail_texture(
    work_dir: Path, size_px: int = 256, seed: int = 63
) -> Path:
    """Atlas for track: ballast with sleepers on the left, rail steel right.

    The sleepers live here rather than in the geometry. There are 38 km of
    track within a kilometre of Utrecht Centraal, which at one sleeper per
    600 mm would be 63,000 boxes; as bands in a texture repeating along the
    track they cost nothing. The tile covers 2 m of track, so three bands put
    them at roughly the real spacing.
    """
    from PIL import Image

    rng = np.random.default_rng(seed)
    half = size_px // 2
    canvas = np.zeros((size_px, size_px, 3), dtype=np.float64)

    # Ballast: coarse grey stone. High-frequency noise, because crushed rock
    # is the one surface out here with no structure at all.
    ballast = np.zeros((size_px, half, 3), dtype=np.float64)
    ballast[:, :] = (128, 124, 118)
    coarse = value_noise((size_px, half), cells=max(8, half // 6), rng=rng)
    fine = value_noise((size_px, half), cells=max(16, half // 2), rng=rng)
    ballast *= 1.0 + 0.42 * ((0.45 * coarse + 0.55 * fine) - 0.5)[:, :, None] * 2.0

    # Sleepers across the tile: three bands over the two metres it covers.
    sleepers = 3
    band = max(2, int(round(size_px * 0.09)))
    for index in range(sleepers):
        centre = int((index + 0.5) * size_px / sleepers)
        low, high = max(0, centre - band // 2), min(size_px, centre + band // 2)
        timber = np.zeros((high - low, half, 3), dtype=np.float64)
        timber[:, :] = (74, 62, 52)
        grain = value_noise((high - low, half), cells=max(3, half // 8), rng=rng)
        timber *= 1.0 + 0.22 * (grain - 0.5)[:, :, None] * 2.0
        ballast[low:high] = timber
    canvas[:, :half] = ballast

    # Rail steel: dark, with a worn bright crown along the running surface.
    steel = np.zeros((size_px, size_px - half, 3), dtype=np.float64)
    steel[:, :] = (86, 84, 86)
    rust = value_noise((size_px, size_px - half), cells=max(4, half // 6), rng=rng)
    steel *= 1.0 + 0.20 * (rust - 0.5)[:, :, None] * 2.0
    crown = np.linspace(0, 1, size_px - half)
    polish = np.exp(-((crown - 0.5) ** 2) / 0.02)[None, :, None]
    steel = steel * (1 - 0.55 * polish) + np.array([196, 198, 200]) * 0.55 * polish
    canvas[:, half:] = steel

    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "rail.png"
    Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB").save(path)
    LOG.info("wrote %s (ballast with sleepers, and rail steel, %dpx)", path.name, size_px)
    return path


# The furniture atlas is a 5x5 grid of flat patches, addressed by the UV centre
# of a cell rather than by a real mapping: every piece of street detail is a
# handful of boxes and none of them wants a unique texture. One atlas means one
# material, and one material means a couple of thousand objects cost one draw
# call.
#
# Order is (column, row) from the top left. Changing it changes every UV in the
# Blender stage, so the names are the contract, not the numbers.
FURNITURE_PATCHES = (
    ("metal", (62, 64, 68), 0.16, 8),        # lampposts, bollards, sign posts
    ("wood", (124, 92, 58), 0.26, 4),        # benches, picnic tables
    ("brick", (146, 96, 78), 0.20, 6),       # garden walls
    ("concrete", (166, 164, 158), 0.12, 6),  # quay walls, noise barriers
    ("hedge", (74, 102, 54), 0.34, 3),       # clipped hedges
    ("paint", (96, 112, 104), 0.14, 8),      # railings and fences
    ("stone", (150, 146, 138), 0.18, 5),     # monuments and art
    ("glass", (128, 150, 160), 0.10, 10),    # shelters, ad columns
    ("bronze", (70, 60, 40), 0.14, 6),       # statues
    ("canvas", (222, 216, 200), 0.08, 6),    # parasols
    ("rattan", (156, 118, 74), 0.30, 12),    # terrace chairs
    ("terracotta", (158, 92, 62), 0.16, 6),  # planters
    ("red", (178, 42, 38), 0.08, 8),         # post boxes, bollard bands
    ("white", (226, 226, 222), 0.05, 8),     # sign faces, table tops
    ("black", (32, 33, 35), 0.12, 8),        # bike racks, bicycles, bins
    ("water", (64, 104, 118), 0.10, 10),     # fountain basins
    # Colours for the BGT objects the furniture stage added: the green
    # toilet and bin, the orange post box, the grey cabinet and meter.
    ("green", (32, 84, 58), 0.10, 6),        # fir-green bins and toilets
    ("blue", (30, 70, 140), 0.06, 6),        # bicycle frames, info boards
    ("yellow", (226, 182, 40), 0.08, 6),     # hydrant marks
    ("grey", (120, 124, 126), 0.10, 6),      # cabinets, meters, lockers
    ("orange", (238, 112, 22), 0.06, 6),     # post boxes
)

FURNITURE_COLUMNS = 5
FURNITURE_ROWS = 5


def furniture_uv(name: str) -> tuple[float, float]:
    """The UV centre of one atlas patch, by name.

    V counts up from the bottom of the image, as Blender reads it, while the
    rows above are counted down from the top, as the image is written. Counted
    from the same end, every lookup read the patch from the other row: metal
    came out hedge green -- a green roof on every station canopy -- hedges
    dark metal and quay walls glass.
    """
    for index, (patch, *_rest) in enumerate(FURNITURE_PATCHES):
        if patch == name:
            column = index % FURNITURE_COLUMNS
            row = index // FURNITURE_COLUMNS
            return (
                (column + 0.5) / FURNITURE_COLUMNS,
                1.0 - (row + 0.5) / FURNITURE_ROWS,
            )
    raise KeyError(f"no furniture atlas patch named {name!r}")


def generate_fence_texture(
    work_dir: Path, size_px: int = 256, seed: int = 71
) -> Path:
    """A fence, with the gaps actually transparent.

    Written as RGBA and read through an alpha-clipped material, because a fence
    is mostly holes: drawn as a solid slab it reads as a hoarding, and a hedge
    and a railing come out the same object. The pattern is a palisade -- a top
    and bottom rail with uprights between them -- which covers the Dutch park
    railing, the industrial mesh and the garden fence well enough at the
    distance any of them are seen from.

    Tiled along the run rather than stretched, so the uprights stay the same
    width whether the fence is four metres long or four hundred.
    """
    from PIL import Image

    rng = np.random.default_rng(seed)
    canvas = np.zeros((size_px, size_px, 4), dtype=np.float64)

    bar = np.array([108, 116, 112], dtype=np.float64)
    grain = value_noise((size_px, size_px), cells=max(4, size_px // 16), rng=rng)
    colour = bar[None, None, :] * (1.0 + 0.18 * (grain - 0.5)[:, :, None] * 2.0)
    canvas[:, :, :3] = colour

    # Eight uprights across the tile, each an eighth of its spacing wide, and
    # rails across the top and the bottom. Row 0 is the top of the fence.
    uprights = 8
    pitch = size_px / uprights
    columns = np.arange(size_px)
    on_upright = (columns % pitch) < max(2.0, pitch * 0.18)
    alpha = np.zeros((size_px, size_px), dtype=np.float64)
    alpha[:, on_upright] = 1.0

    rail = max(3, size_px // 22)
    alpha[:rail, :] = 1.0                       # top rail
    alpha[-rail * 2 :, :] = 1.0                 # bottom rail, a little deeper
    alpha[int(size_px * 0.45) : int(size_px * 0.45) + rail, :] = 1.0   # mid rail

    canvas[:, :, 3] = alpha * 255.0
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "fence.png"
    Image.fromarray(
        np.clip(canvas, 0, 255).astype(np.uint8), mode="RGBA"
    ).save(path)
    LOG.info(
        "wrote %s (palisade, %.0f%% open, %dpx)",
        path.name, 100.0 * (1.0 - alpha.mean()), size_px,
    )
    return path


def generate_furniture_texture(
    work_dir: Path, size_px: int = 256, seed: int = 33
) -> Path:
    """Atlas for street furniture and barriers, one flat patch per material."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    canvas = np.zeros((size_px, size_px, 3), dtype=np.float64)
    cell_w = size_px // FURNITURE_COLUMNS
    cell_h = size_px // FURNITURE_ROWS

    for index, (_name, colour, strength, cells) in enumerate(FURNITURE_PATCHES):
        column = index % FURNITURE_COLUMNS
        row = index // FURNITURE_COLUMNS
        x0, y0 = column * cell_w, row * cell_h
        patch = np.zeros((cell_h, cell_w, 3), dtype=np.float64)
        patch[:, :] = colour
        grain = value_noise(
            (cell_h, cell_w), cells=max(2, min(cells, cell_w // 4)), rng=rng
        )
        patch *= 1.0 + strength * (grain - 0.5)[:, :, None] * 2.0
        canvas[y0 : y0 + cell_h, x0 : x0 + cell_w] = patch

    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "furniture.png"
    Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB").save(path)
    LOG.info(
        "wrote %s (%d-patch furniture atlas, %dpx)",
        path.name, len(FURNITURE_PATCHES), size_px,
    )
    return path
