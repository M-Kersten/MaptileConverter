"""The painted era walls the street photo textures are filled in with.

A wall wearing its street photos (`photos.textures`, `src/photo_textures.py`)
shows the generated wall wherever the photos did not reach: a storey tile of
its era (`STYLES`), with the ground storey's (`GROUND_STYLES`) below it, as
`render_facade_layers` paints it. The styles also give a wall nothing
measured its colour (`facades.walls.era_colour`) and the observed styles
their era (`facade_observed`). The model's own walls are table materials
(`src/facades/`).
"""

from __future__ import annotations

import colorsys
import logging
from dataclasses import dataclass

import numpy as np

from .atlases import value_noise as _value_noise

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class FacadeStyle:
    """One facade look: wall colour, window layout, trim."""

    name: str
    wall_rgb: tuple[int, int, int]
    trim_rgb: tuple[int, int, int]
    glass_rgb: tuple[int, int, int]
    windows_across: int
    window_width_frac: float
    window_height_frac: float
    sill_frac: float
    grain: float
    # Newest construction year this style covers. 3DBAG carries the original
    # build year on every building, and era predicts how a facade looks far
    # better than height does: a 1890s canal house and a 1970s office block can
    # be the same height and look nothing alike.
    era_until: int = 3000
    label: str = ""
    # Draw the horizontal band between storeys. Off for buildings that have no
    # storeys to divide.
    storey_band: bool = True
    # Metres of wall one tile covers. Wide for industrial bays, narrow for a
    # house front.
    tile_width_m: float = 4.0
    # Metres of wall one tile covers vertically. Only used where the facade is
    # not divided into storeys.
    tile_height_m: float = 0.0
    # Other wall and trim colours the same era genuinely comes in. One colour
    # per era is what makes a street of twelve houses read as one house drawn
    # twelve times: they are the same age, so they all picked the same style,
    # and then they all got the same pixels. See `looks_for_style`.
    #
    # Hand-picked rather than jittered, for the same reason the base colour is:
    # Dutch brick runs red to purple-brown to yellow IJsselsteen, which is a
    # range with gaps in it, and a random walk through RGB lands in the gaps.
    wall_alternates: tuple[tuple[int, int, int], ...] = ()
    trim_alternates: tuple[tuple[int, int, int], ...] = ()
    # The era this is a look of, when it is one. Anything keyed by style --
    # the photographed wall surface, above all -- has to resolve a look back
    # to its era, or `historic_1` finds no photograph and one house in three
    # comes out with drawn brick next to its neighbours' real grain.
    base_name: str = ""
    # How hard the photographed wall surface is pulled to `wall_rgb`, when
    # this style wants other than the run's setting. A style measured from
    # street photos wants its colour to show.
    tint: float | None = None
    # One window across the whole tile, edge to edge, so the windows of one
    # tile run into the next: a school's or a hospital's ribbon of glass, a
    # glasshouse's wall, a car park's open deck.
    band: bool = False
    # Glazing bars across a band, per tile.
    mullions: int = 2
    # "roller": a roller door filling the tile, ribbed; one per garage.
    door: str = ""

    @property
    def family(self) -> str:
        """The name to look this style up by: its era, not its look."""
        return self.base_name or self.name

# Ordered oldest to newest. A building picks the first style whose era covers
# its construction year.
STYLES: tuple[FacadeStyle, ...] = (
    FacadeStyle(
        name="historic",
        label="pre-1920 brick, tall narrow windows",
        era_until=1920,
        wall_rgb=(138, 84, 68),
        trim_rgb=(232, 230, 224),
        glass_rgb=(58, 72, 84),
        windows_across=2,
        window_width_frac=0.26,
        window_height_frac=0.56,
        sill_frac=0.18,
        grain=0.13,
        # Red brick, yellow IJsselsteen and the darker purple-brown that
        # Amsterdam and Utrecht canal fronts actually run through.
        wall_alternates=((152, 78, 60), (186, 162, 122), (112, 72, 64)),
        # White, cream, and the dark green that half the pre-war window
        # frames in the country are painted.
        trim_alternates=((226, 214, 190), (56, 74, 62)),
    ),
    FacadeStyle(
        name="interbellum",
        label="1920-1945 brick",
        era_until=1945,
        wall_rgb=(158, 102, 82),
        trim_rgb=(226, 224, 218),
        glass_rgb=(66, 82, 94),
        windows_across=2,
        window_width_frac=0.31,
        window_height_frac=0.46,
        sill_frac=0.22,
        grain=0.10,
        # Amsterdam School brick: orange-red, purple-brown, and a lighter red.
        wall_alternates=((174, 104, 74), (126, 84, 80), (182, 128, 104)),
        trim_alternates=((226, 214, 190), (56, 74, 62)),
    ),
    FacadeStyle(
        name="postwar",
        label="1945-1975 plaster and concrete",
        era_until=1975,
        wall_rgb=(196, 188, 174),
        trim_rgb=(238, 236, 232),
        glass_rgb=(74, 88, 100),
        windows_across=3,
        window_width_frac=0.26,
        window_height_frac=0.50,
        sill_frac=0.20,
        grain=0.06,
        # Grey concrete, pale yellow render, pale green panel.
        wall_alternates=((178, 176, 170), (208, 198, 164), (178, 188, 176)),
        trim_alternates=((210, 210, 208),),
    ),
    FacadeStyle(
        name="modern",
        label="1975-2000 brick and panel",
        era_until=2000,
        wall_rgb=(170, 148, 130),
        trim_rgb=(214, 214, 212),
        glass_rgb=(64, 80, 94),
        windows_across=3,
        window_width_frac=0.28,
        window_height_frac=0.54,
        sill_frac=0.16,
        grain=0.07,
        # Brown brick, grey-brown panel, red brick.
        wall_alternates=((150, 120, 102), (158, 148, 140), (168, 112, 94)),
        trim_alternates=((208, 206, 202), (118, 104, 94)),
    ),
    FacadeStyle(
        name="contemporary",
        label="2000 onwards, glass and panel",
        era_until=3000,
        wall_rgb=(112, 122, 132),
        trim_rgb=(152, 160, 168),
        glass_rgb=(86, 110, 128),
        windows_across=3,
        window_width_frac=0.30,
        window_height_frac=0.66,
        sill_frac=0.10,
        grain=0.03,
        # Charcoal, warm grey, and the dark brick that newer Dutch housing
        # uses to sit next to older streets.
        wall_alternates=((84, 88, 94), (134, 130, 124), (104, 76, 70)),
        trim_alternates=((96, 100, 104),),
    ),
)
# The ground storey is what makes a street read as a street: shopfronts and
# doors rather than another row of the same windows. It is a separate material
# because a wall has to be split at the first-floor line to use it.
#
# Which one a building gets comes from its BAG function. Shopfronts along a
# residential street look as wrong as a blank wall along a shopping street, so
# housing gets a door-and-window ground floor instead.
GROUND_STYLES: tuple[FacadeStyle, ...] = (
    FacadeStyle(
        name="ground_home",
        label="ground floor, doors and windows",
        wall_rgb=(146, 116, 96),
        trim_rgb=(228, 226, 220),
        glass_rgb=(56, 68, 78),
        windows_across=2,
        window_width_frac=0.26,
        window_height_frac=0.46,
        sill_frac=0.20,
        grain=0.09,
    ),
    FacadeStyle(
        name="ground_retail",
        label="ground floor, shopfronts",
        wall_rgb=(150, 142, 134),
        trim_rgb=(224, 222, 216),
        glass_rgb=(58, 70, 80),
        windows_across=2,
        window_width_frac=0.40,
        window_height_frac=0.66,
        sill_frac=0.05,
        grain=0.05,
    ),
    # A cafe or restaurant: dark timber frames, glass nearly to the pavement.
    FacadeStyle(
        name="ground_horeca",
        label="ground floor, cafe and restaurant fronts",
        wall_rgb=(96, 62, 46),
        trim_rgb=(52, 40, 32),
        glass_rgb=(70, 66, 58),
        windows_across=2,
        window_width_frac=0.42,
        window_height_frac=0.70,
        sill_frac=0.04,
        grain=0.06,
    ),
    # A hotel: a lobby glazed floor to ceiling.
    FacadeStyle(
        name="ground_lobby",
        label="ground floor, glazed lobby",
        wall_rgb=(120, 118, 114),
        trim_rgb=(70, 72, 74),
        glass_rgb=(66, 84, 96),
        windows_across=1,
        window_width_frac=1.0,
        window_height_frac=0.86,
        sill_frac=0.02,
        grain=0.03,
        band=True,
        mullions=3,
    ),
    # A supermarket: blank wall, a band of glass along the top.
    FacadeStyle(
        name="ground_closed",
        label="ground floor, closed with a high band of glass",
        wall_rgb=(156, 150, 140),
        trim_rgb=(196, 196, 192),
        glass_rgb=(70, 86, 98),
        windows_across=1,
        window_width_frac=1.0,
        window_height_frac=0.2,
        sill_frac=0.66,
        grain=0.05,
        band=True,
        mullions=2,
    ),
    # A fire station or a workshop: roller doors.
    FacadeStyle(
        name="ground_doors",
        label="ground floor, roller doors",
        wall_rgb=(150, 104, 84),
        trim_rgb=(186, 34, 30),
        glass_rgb=(44, 48, 52),
        windows_across=0,
        window_width_frac=0.0,
        window_height_frac=0.0,
        sill_frac=0.0,
        grain=0.08,
        door="roller",
        tile_width_m=4.0,
    ),
)

# The ground storey each street use gets, by index into GROUND_STYLES.
GROUND_HOME, GROUND_RETAIL, GROUND_HORECA, GROUND_LOBBY, GROUND_CLOSED, GROUND_DOORS = range(6)


def _shade(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    """Lighten or darken a colour while keeping its hue."""
    h, l, s = colorsys.rgb_to_hls(*[c / 255.0 for c in rgb])
    l = float(np.clip(l * factor, 0.0, 1.0))
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return (int(r * 255), int(g * 255), int(b * 255))


# Relief heights for the normal map, 0 = deepest. Glass sits behind its frame,
# the storey band and the sills stand proud of the wall.
RELIEF_WALL = 0.50
RELIEF_BAND = 0.62
RELIEF_FRAME = 0.45
RELIEF_GLASS = 0.28
RELIEF_SILL = 0.60


def render_facade_layers(
    style: FacadeStyle,
    size_px: int,
    seed: int = 0,
    base: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render one storey of facade as ``(rgb, relief)``.

    The tile wraps in both directions: windows sit inside the tile with a margin,
    and the storey band runs along the bottom edge, so repeating the image in U
    and V produces a continuous wall. The relief channel drives the normal map,
    so both come out of the same geometry and stay in register.

    ``base`` replaces the flat colour and its noise with a picture of the
    wall, already tiled to this style's tile.
    """
    rng = np.random.default_rng(seed)
    height = width = size_px

    canvas = np.zeros((height, width, 3), dtype=np.float64)
    relief = np.full((height, width), RELIEF_WALL, dtype=np.float64)

    if base is not None:
        canvas[:, :] = base[:height, :width]
    else:
        canvas[:, :] = style.wall_rgb
        # Wall grain, standing in for the masonry a photograph would show.
        noise = _value_noise((height, width), cells=max(4, size_px // 32), rng=rng)
        fine = _value_noise((height, width), cells=max(8, size_px // 8), rng=rng)
        combined = 0.65 * noise + 0.35 * fine
        canvas *= 1.0 + style.grain * (combined - 0.5)[:, :, None] * 2.0

    # Storey band along the bottom edge, which becomes the line between floors.
    if style.storey_band:
        band_px = max(2, int(round(0.055 * height)))
        # Shading the wall in place keeps the band made of the same brick,
        # instead of laying a flat stripe over a photograph.
        canvas[:band_px, :] = np.clip(canvas[:band_px, :] * 0.80, 0, 255)
        lip = band_px + max(1, band_px // 2)
        canvas[band_px:lip, :] = np.clip(canvas[band_px:lip, :] * 1.10, 0, 255)
        relief[:band_px, :] = RELIEF_BAND

    if style.door == "roller":
        # A roller door across most of the tile, ribbed, under a lintel.
        x0, x1 = int(round(width * 0.08)), int(round(width * 0.92))
        y0, y1 = 0, int(round(height * 0.82))
        canvas[y0:y1, x0:x1] = style.trim_rgb
        relief[y0:y1, x0:x1] = RELIEF_FRAME
        rib = max(2, int(round(height * 0.035)))
        for y in range(y0, y1, rib * 2):
            canvas[y : y + rib, x0:x1] = _shade(style.trim_rgb, 0.86)
            relief[y : y + rib, x0:x1] = RELIEF_GLASS
        lintel = max(2, int(round(height * 0.04)))
        canvas[y1 : y1 + lintel, x0 - 2 : x1 + 2] = _shade(style.wall_rgb, 0.75)
        relief[y1 : y1 + lintel, x0 - 2 : x1 + 2] = RELIEF_SILL

    if style.windows_across <= 0:
        return np.clip(canvas, 0, 255).astype(np.uint8), relief

    # Windows.
    cell_width = width / style.windows_across
    # Capped against the cell so windows always keep a wall margin, which is
    # what makes the tile wrap seamlessly. A band runs to the tile's edges on
    # purpose: the next tile carries it on.
    win_w = width if style.band else min(style.window_width_frac * width, cell_width * 0.8)
    win_h = style.window_height_frac * height
    sill = style.sill_frac * height
    frame_px = max(1, int(round(0.012 * size_px)))

    for column in range(style.windows_across):
        cx = (column + 0.5) * cell_width
        x0 = int(round(cx - win_w / 2))
        x1 = int(round(cx + win_w / 2))
        y0 = int(round(sill))
        y1 = int(round(sill + win_h))
        x0, x1 = max(0, x0), min(width, x1)
        y0, y1 = max(0, y0), min(height, y1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue

        # Frame first, then glass inset into it.
        canvas[y0:y1, x0:x1] = style.trim_rgb
        relief[y0:y1, x0:x1] = RELIEF_FRAME
        gx0, gx1 = x0 + frame_px, x1 - frame_px
        gy0, gy1 = y0 + frame_px, y1 - frame_px
        if gx1 - gx0 < 2 or gy1 - gy0 < 2:
            continue

        glass = np.zeros((gy1 - gy0, gx1 - gx0, 3), dtype=np.float64)
        glass[:, :] = style.glass_rgb
        # A vertical gradient reads as sky reflected in the upper pane.
        ramp = np.linspace(1.35, 0.72, gy1 - gy0)[::-1][:, None, None]
        glass *= ramp
        # Faint per-window variation so a wall is not a perfect grid.
        glass *= 1.0 + 0.06 * (rng.random() - 0.5)
        canvas[gy0:gy1, gx0:gx1] = glass
        relief[gy0:gy1, gx0:gx1] = RELIEF_GLASS

        if style.band:
            # Glazing bars across the ribbon, and none at the seam: the frame
            # at the tile's edge is the bar between this tile and the next.
            for k in range(1, max(1, style.mullions)):
                bar = x0 + int(round(k * (x1 - x0) / style.mullions))
                canvas[gy0:gy1, bar : bar + frame_px] = style.trim_rgb
                relief[gy0:gy1, bar : bar + frame_px] = RELIEF_FRAME
            sill_y0 = max(0, y0 - max(1, frame_px))
            canvas[sill_y0:y0, x0:x1] = _shade(style.trim_rgb, 0.88)
            relief[sill_y0:y0, x0:x1] = RELIEF_SILL
            continue
        # Mullion splitting the pane, skipped when the window is small.
        if gx1 - gx0 > 8 * frame_px:
            mid = (gx0 + gx1) // 2
            canvas[gy0:gy1, mid : mid + frame_px] = style.trim_rgb
            relief[gy0:gy1, mid : mid + frame_px] = RELIEF_FRAME
        if gy1 - gy0 > 8 * frame_px:
            mid = (gy0 + gy1) // 2
            canvas[mid : mid + frame_px, gx0:gx1] = style.trim_rgb
            relief[mid : mid + frame_px, gx0:gx1] = RELIEF_FRAME

        # Sill under the window.
        sill_y0 = max(0, y0 - max(1, frame_px))
        canvas[sill_y0:y0, x0:x1] = _shade(style.trim_rgb, 0.88)
        relief[sill_y0:y0, x0:x1] = RELIEF_SILL


    return np.clip(canvas, 0, 255).astype(np.uint8), relief


def style_for_building(
    height_m: float, build_year: int | None, n_variants: int
) -> int:
    """Pick a facade style for one building.

    Construction year decides it when 3DBAG supplies one, which it does for
    every building in practice. Height is only the fallback, and a poor proxy:
    era is what actually determines whether a wall is dark brick or glass.
    """
    if n_variants <= 1:
        return 0

    if build_year:
        for index, style in enumerate(STYLES[:n_variants]):
            if build_year <= style.era_until:
                return index
        return n_variants - 1

    thresholds = (9.0, 18.0, 32.0)
    return int(min(sum(height_m >= t for t in thresholds), n_variants - 1))


__all__ = [
    "FacadeStyle",
    "GROUND_CLOSED",
    "GROUND_DOORS",
    "GROUND_HOME",
    "GROUND_HORECA",
    "GROUND_LOBBY",
    "GROUND_RETAIL",
    "GROUND_STYLES",
    "STYLES",
    "render_facade_layers",
    "style_for_building",
]
