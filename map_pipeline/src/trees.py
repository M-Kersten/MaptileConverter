"""Trees: BGT tree points, given real heights by AHN.

Two national sources combine into something neither has on its own. The BGT
registers individual trees as points with authoritative positions but no height.
AHN has height everywhere but does not say what is a tree. Subtracting the DTM
from the DSM leaves a canopy height model, and sampling that at each BGT point
gives every tree its own measured height.

The BGT API returns the full version history of each object, so a naive read
finds 4834 "trees" in a square kilometre of Utrecht where 1488 stand: the rest
are superseded versions stacked on the same spots. Only the current version of
each object is kept.
"""

from __future__ import annotations

import logging
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import requests

from .elevation import NODATA_CUTOFF, fetch_dtm_geotiff
from .geo import BBox
from .http_util import ServiceError, get_with_retry

LOG = logging.getLogger(__name__)

RD_URI = "http://www.opengis.net/def/crs/EPSG/0/28992"


@dataclass
class Tree:
    """One tree, positioned in RD with a height measured from AHN."""

    x: float
    y: float
    ground_z_nap: float
    height_m: float
    crown_radius_m: float
    trunk_height_m: float
    measured: bool  # False when AHN had nothing usable and a default was used
    # True when the canopy model found it rather than the BGT registering it.
    # The detector is good, not perfect, so these stay separable all the way
    # to the FBX and a bad patch can be deleted as a group.
    detected: bool = False

    def to_dict(self) -> dict:
        return {
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "ground_z_nap": round(self.ground_z_nap, 3),
            "height_m": round(self.height_m, 2),
            "crown_radius_m": round(self.crown_radius_m, 2),
            "trunk_height_m": round(self.trunk_height_m, 2),
            "height_measured": bool(self.measured),
            "detected": bool(self.detected),
        }


@dataclass
class TreeSet:
    trees: list[Tree] = field(default_factory=list)
    pages_fetched: int = 0
    raw_features: int = 0
    superseded_dropped: int = 0
    outside_bbox_dropped: int = 0
    on_deck: int = 0
    deck_dropped: int = 0
    # Canopy peaks left out because nothing grows there (`build_trees`, `keep_off`).
    kept_off: int = 0

    def __len__(self) -> int:
        return len(self.trees)

    def stats(self) -> dict:
        if not self.trees:
            return {"count": 0}
        heights = np.array([t.height_m for t in self.trees])
        measured = sum(1 for t in self.trees if t.measured)
        return {
            "count": len(self.trees),
            "height_min_m": round(float(heights.min()), 2),
            "height_max_m": round(float(heights.max()), 2),
            "height_median_m": round(float(np.median(heights)), 2),
            "heights_measured": measured,
            "heights_defaulted": len(self.trees) - measured,
            "registered": sum(1 for t in self.trees if not t.detected),
            "detected": sum(1 for t in self.trees if t.detected),
            "on_deck": self.on_deck,
            "deck_dropped": self.deck_dropped,
            "kept_off": self.kept_off,
            "raw_features": self.raw_features,
            "superseded_dropped": self.superseded_dropped,
            "pages_fetched": self.pages_fetched,
        }


def iter_bgt_pages(
    bbox: BBox,
    *,
    api_url: str,
    page_limit: int = 1000,
    timeout: float = 120.0,
    max_retries: int = 4,
    max_pages: int = 100,
) -> Iterator[dict]:
    """Page through a BGT collection over `bbox`, in RD.

    ``bbox-crs`` and ``crs`` both have to be set: the OGC API default is
    lon/lat, and an RD bbox read as degrees selects nothing at all rather than
    failing.
    """
    session = requests.Session()
    url: str | None = api_url
    params: dict[str, Any] | None = {
        "bbox": f"{bbox.xmin:.3f},{bbox.ymin:.3f},{bbox.xmax:.3f},{bbox.ymax:.3f}",
        "bbox-crs": RD_URI,
        "crs": RD_URI,
        "limit": page_limit,
        "f": "json",
    }
    seen: set[str] = set()

    for page_index in range(max_pages):
        response = get_with_retry(
            url,
            params=params,
            timeout=timeout,
            max_retries=max_retries,
            session=session,
            description=f"BGT page {page_index}",
        )
        try:
            payload = response.json()
        except ValueError as exc:
            raise ServiceError(
                f"BGT page {page_index} was not JSON: {response.text[:300]}"
            ) from exc

        yield payload

        next_links = [
            link.get("href")
            for link in payload.get("links", [])
            if link.get("rel") == "next" and link.get("href")
        ]
        if not next_links:
            return
        next_url = next_links[0]
        if next_url in seen:
            LOG.warning("BGT paging repeated a URL; stopping")
            return
        seen.add(next_url)
        url, params = next_url, None

    LOG.warning("stopped after %d BGT pages", max_pages)


def _load_ndsm(
    bbox: BBox, work_dir: Path, dtm_geotiff: Path, trees_cfg: dict, terrain
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Canopy height model: DSM minus DTM, on the DTM's own grid.

    Both come from the same AHN service, so requesting the DSM over the DTM
    raster's exact bounds lines the two grids up cell for cell.
    """
    import rasterio

    with rasterio.open(dtm_geotiff) as dataset:
        dtm = dataset.read(1).astype(np.float64)
        bounds = (
            dataset.bounds.left,
            dataset.bounds.bottom,
            dataset.bounds.right,
            dataset.bounds.top,
        )
        # Taken from the raster rather than from config, so the DSM request is
        # split into exactly the same tiles the DTM was and the two grids line
        # up cell for cell.
        resolution = float(dataset.res[0])

    dsm_path = work_dir / "ahn_dsm.tif"
    fetch_dtm_geotiff(
        BBox(*bounds),
        dsm_path,
        wcs_url=str(trees_cfg["wcs_url"]),
        ahn_model="DSM",
        resolution_m=resolution,
        timeout=float(trees_cfg["timeout_s"]),
        max_retries=int(trees_cfg["max_retries"]),
        verify_capabilities=False,
    )

    with rasterio.open(dsm_path) as dataset:
        dsm = dataset.read(1).astype(np.float64)

    if dsm.shape != dtm.shape:
        raise ServiceError(
            f"DSM raster {dsm.shape} does not match the DTM raster {dtm.shape}; "
            f"the two AHN grids must line up to subtract them"
        )

    # Against the terrain the model already stands on, not against the raw
    # download. This matters more than it sounds: the bare-earth DTM arrives
    # only 51% measured over this square kilometre, and its holes are exactly
    # under dense canopy, because dense canopy is what stops a ground return
    # reaching the lidar. Differencing the two rasters therefore leaves the
    # canopy model undefined in the middle of a wood -- which is the one place
    # it is most wanted. The terrain stage has already filled and smoothed that
    # surface, so using it takes the model from 51% coverage to 96% and costs
    # nothing, and the trees end up standing on the ground everything else is
    # draped on.
    rows, cols = dsm.shape
    left, bottom, right, top = bounds
    xs = left + (np.arange(cols) + 0.5) * (right - left) / cols
    ys = top - (np.arange(rows) + 0.5) * (top - bottom) / rows
    grid_x, grid_y = np.meshgrid(xs, ys)
    ground = np.asarray(
        terrain.sample(grid_x.ravel(), grid_y.ravel()), dtype=np.float64
    ).reshape(dsm.shape)

    valid = dsm < NODATA_CUTOFF
    ndsm = np.where(valid, dsm - ground, np.nan)
    LOG.info(
        "canopy height model over %d x %d cells, %.1f%% usable "
        "(the bare-earth grid alone would give %.1f%%)",
        ndsm.shape[1],
        ndsm.shape[0],
        100.0 * valid.mean(),
        100.0 * (valid & (dtm < NODATA_CUTOFF)).mean(),
    )
    return ndsm, bounds


def _rasterize_buildings(
    buildings, bounds: tuple[float, float, float, float], shape: tuple[int, int]
) -> np.ndarray:
    """Mark every raster cell covered by a building roof.

    Without this, a tree standing a few metres from a wall takes the local
    maximum off the roof next to it and comes out as tall as the building. The
    canopy model is only meaningful away from buildings, so they are cut out of
    it before any tree is sampled.
    """
    left, bottom, right, top = bounds
    rows, cols = shape
    cell_x = (right - left) / cols
    cell_y = (top - bottom) / rows
    mask = np.zeros(shape, dtype=bool)

    for building in buildings.buildings:
        for triangle in building.roof_tris:
            # Raster coordinates of the triangle, y flipped for row order.
            px = (triangle[:, 0] - left) / cell_x
            py = (top - triangle[:, 1]) / cell_y

            col0 = max(0, int(np.floor(px.min())))
            col1 = min(cols - 1, int(np.ceil(px.max())))
            row0 = max(0, int(np.floor(py.min())))
            row1 = min(rows - 1, int(np.ceil(py.max())))
            if col1 < col0 or row1 < row0:
                continue

            cc, rr = np.meshgrid(
                np.arange(col0, col1 + 1) + 0.5, np.arange(row0, row1 + 1) + 0.5
            )
            # Barycentric test against the projected triangle.
            x1, y1 = px[0], py[0]
            x2, y2 = px[1], py[1]
            x3, y3 = px[2], py[2]
            denom = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
            if abs(denom) < 1e-12:
                continue
            a = ((y2 - y3) * (cc - x3) + (x3 - x2) * (rr - y3)) / denom
            b = ((y3 - y1) * (cc - x3) + (x1 - x3) * (rr - y3)) / denom
            c = 1.0 - a - b
            inside = (a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9)
            mask[row0 : row1 + 1, col0 : col1 + 1] |= inside

    LOG.info("masked %.1f%% of the canopy model as buildings", 100.0 * mask.mean())
    return mask


def _max_in_radius(
    grid: np.ndarray,
    bounds: tuple[float, float, float, float],
    xs: np.ndarray,
    ys: np.ndarray,
    radius_m: float,
) -> np.ndarray:
    """Highest value within `radius_m` of each point.

    A BGT tree point marks the trunk, but the canopy top is metres away from it,
    so a point sample lands on whatever the ground happens to be beside the tree
    and reads far too low. Taking the local maximum finds the crown.
    """
    left, bottom, right, top = bounds
    rows, cols = grid.shape
    cell_x = (right - left) / cols
    cell_y = (top - bottom) / rows

    col = np.clip(((xs - left) / cell_x).astype(np.int64), 0, cols - 1)
    row = np.clip(((top - ys) / cell_y).astype(np.int64), 0, rows - 1)

    radius_cells = max(1, int(round(radius_m / min(cell_x, cell_y))))
    best = np.full(len(xs), np.nan)

    for dy in range(-radius_cells, radius_cells + 1):
        for dx in range(-radius_cells, radius_cells + 1):
            if dx * dx + dy * dy > radius_cells * radius_cells:
                continue
            sample = grid[
                np.clip(row + dy, 0, rows - 1), np.clip(col + dx, 0, cols - 1)
            ]
            best = np.fmax(best, sample)

    return best


def _dilate(mask: np.ndarray, cells: int) -> np.ndarray:
    """Grow a boolean mask by `cells`. No scipy in this project, so: shifts."""
    out = mask.copy()
    for _ in range(max(0, cells)):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def _roughness(grid: np.ndarray, radius: int) -> np.ndarray:
    """How far the surface departs from its own local mean, per cell.

    The one measurement that tells a crown from roof clutter once the building
    footprints are already masked. Over a square kilometre of Utrecht the
    roughness at a registered tree runs to a median of 3.1 m against 0.67 m on
    a roof, so scaffolding, roof plant and the odd parked lorry come out on the
    right side of it.

    Summed-area tables, so the window size costs nothing.
    """
    valid = np.isfinite(grid)
    filled = np.where(valid, grid, 0.0)
    rows, cols = grid.shape

    def integral(values):
        out = np.zeros((rows + 1, cols + 1))
        out[1:, 1:] = values.cumsum(0).cumsum(1)
        return out

    sum_x = integral(filled)
    sum_xx = integral(filled * filled)
    sum_n = integral(valid.astype(np.float64))

    r0 = np.clip(np.arange(rows) - radius, 0, rows)
    r1 = np.clip(np.arange(rows) + radius + 1, 0, rows)
    c0 = np.clip(np.arange(cols) - radius, 0, cols)
    c1 = np.clip(np.arange(cols) + radius + 1, 0, cols)

    def window(table):
        return (
            table[np.ix_(r1, c1)] - table[np.ix_(r0, c1)]
            - table[np.ix_(r1, c0)] + table[np.ix_(r0, c0)]
        )

    count = np.maximum(window(sum_n), 1.0)
    mean = window(sum_x) / count
    variance = window(sum_xx) / count - mean * mean
    return np.where(window(sum_n) > 0, np.sqrt(np.maximum(variance, 0.0)), np.nan)


def _local_peaks(grid: np.ndarray, radius: int) -> np.ndarray:
    """Cells no lower than anything within `radius`, as a boolean mask.

    One seed per crown rather than one per cell. Without it the greedy pass
    below would have a third of a million candidates to sort through instead of
    a few thousand.
    """
    best = np.where(np.isfinite(grid), grid, -np.inf)
    peak = best.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.full_like(best, -np.inf)
            ys = slice(max(0, dy), best.shape[0] + min(0, dy))
            xs = slice(max(0, dx), best.shape[1] + min(0, dx))
            yt = slice(max(0, -dy), best.shape[0] + min(0, -dy))
            xt = slice(max(0, -dx), best.shape[1] + min(0, -dx))
            shifted[yt, xt] = best[ys, xs]
            peak = np.maximum(peak, shifted)
    return np.isfinite(grid) & (best >= peak)


def detect_trees(
    ndsm: np.ndarray,
    bounds: tuple[float, float, float, float],
    *,
    registered_xy: np.ndarray,
    registered_reach: np.ndarray | None = None,
    bbox: BBox | None = None,
    building_mask: np.ndarray | None = None,
    water_mask: np.ndarray | None = None,
    road_mask: np.ndarray | None = None,
    flat_top_mask: np.ndarray | None = None,
    flat_top_share: float = 0.15,
    flat_top_tolerance_m: float = 0.25,
    flat_top_window_m: float = 4.5,
    min_height_m: float = 2.5,
    max_height_m: float = 30.0,
    crown_radius_ratio: float = 0.25,
    min_roughness_m: float = 0.4,
    eaves_clearance_m: float = 2.0,
    clearance_per_metre: float = 0.15,
    min_spacing_m: float = 3.0,
    min_crown_fill: float = 0.0,
    min_crown_texture: float = 0.0,
    shoulder_m: float = 0.0,
    shoulder_rise_m: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Find tree crowns the BGT never registered. Returns `(xy, heights)`.

    The BGT registers street trees, which is a municipal asset register, not a
    survey of vegetation. Over one square kilometre of Utrecht centre 45% of the
    canopy above 2.5 m is nowhere near a registered tree, and that is the good
    case -- the register is at its best in a city centre and knows nothing about
    private gardens.

    Colour would be the obvious second opinion and it is not available: Dutch
    national orthos are flown deliberately leaf-off in early spring so the
    ground and the buildings are visible, and measured over the same square the
    infrared ortho gives park trees an NDVI of +0.08 against -0.18 for a roof.
    A quarter of an index point is not a detector. Height is the signal here.
    """
    left, bottom, right, top = bounds
    rows, cols = ndsm.shape
    cell_x = (right - left) / cols
    cell_y = (top - bottom) / rows
    cell = min(cell_x, cell_y)

    candidate = np.isfinite(ndsm) & (ndsm > min_height_m) & (ndsm <= max_height_m)
    if building_mask is not None:
        # Dilated, because a roof overhangs its own footprint and the eaves
        # otherwise read as a line of trees along every terrace.
        #
        # And dilated further for taller candidates, which is not a hunch: over
        # the Utrecht square, 65% of detections above 25 m sat within 5 m of a
        # building against 32% of those under 10 m, and the tallest were one
        # tight cluster around a tower the BGT footprint does not cover. The
        # taller a thing is, the likelier it is part of the building it is
        # standing against, so it has to stand further off to be believed.
        near = _dilate(building_mask, int(round(eaves_clearance_m / cell)))
        candidate &= ~near
        if clearance_per_metre > 0:
            reach = eaves_clearance_m
            step = max(cell, 1.0)
            while reach < eaves_clearance_m + clearance_per_metre * max_height_m:
                reach += step
                near = _dilate(near, int(round(step / cell)))
                # Everything this close to a roof must be shorter than the
                # clearance it has earned.
                too_tall = (reach - eaves_clearance_m) / clearance_per_metre
                candidate &= ~(near & (ndsm > too_tall))
    if water_mask is not None:
        # Lidar does not reflect off water, and the returns that do come back
        # scatter over six metres. Noise that high would be a forest.
        candidate &= ~water_mask
    if road_mask is not None:
        # A tall rough thing standing on a carriageway is a lorry, a bus or
        # scaffolding far more often than a tree: 9.5% of everything found over
        # a square kilometre of Gelderland was standing on one.
        candidate &= ~road_mask
    if not candidate.any():
        return np.zeros((0, 2)), np.zeros(0)

    if min_roughness_m > 0:
        candidate &= _roughness(ndsm, max(1, int(round(2.5 / cell)))) > min_roughness_m
    if not candidate.any():
        return np.zeros((0, 2)), np.zeros(0)

    # One seed per crown. The window is sized for the smallest tree worth
    # finding, so two trees closer than that merge -- which is the right answer
    # for a hedge row read as one crown.
    seed_radius = max(1, int(round(crown_radius_ratio * min_height_m / cell)))
    peaks = _local_peaks(np.where(candidate, ndsm, np.nan), seed_radius)
    seed_rows, seed_cols = np.nonzero(peaks)
    if not len(seed_rows):
        return np.zeros((0, 2)), np.zeros(0)
    peak_count = len(seed_rows)

    if flat_top_mask is not None and flat_top_share > 0:
        # On a yard, a crown has to look like one. Done on the seeds rather
        # than the candidates, so a trailer refused here does not then hold
        # off the real tree beside it in the spacing pass below.
        keep = _not_flat_topped(
            ndsm, seed_rows, seed_cols, flat_top_mask,
            share=flat_top_share,
            tolerance_m=flat_top_tolerance_m,
            half_cells=max(1, int(round(flat_top_window_m / 2.0 / cell))),
        )
        if not keep.all():
            LOG.info(
                "dropped %d flat-topped canopy peaks on yards and paving "
                "(parked trailers, containers, vans)",
                int((~keep).sum()),
            )
        seed_rows, seed_cols = seed_rows[keep], seed_cols[keep]
        if not len(seed_rows):
            return np.zeros((0, 2)), np.zeros(0)

    if min_crown_fill > 0 or min_crown_texture > 0 or shoulder_m > 0:
        # Also on the seeds, before the spacing pass, so a mast refused here
        # does not hold off the real crown beside it.
        keep, reasons = _crown_checks(
            ndsm, seed_rows, seed_cols,
            cell=cell,
            building_mask=building_mask,
            min_height_m=min_height_m,
            max_height_m=max_height_m,
            crown_radius_ratio=crown_radius_ratio,
            min_fill=min_crown_fill,
            min_texture=min_crown_texture,
            shoulder_m=shoulder_m,
            shoulder_rise_m=shoulder_rise_m,
        )
        if not keep.all():
            LOG.info(
                "dropped %d canopy peaks that are not a crown of their own: "
                "%d too thin (poles, masts, lamp posts), %d too smooth (roofs, "
                "domes, canopies), %d on the flank of a higher crown",
                int((~keep).sum()), reasons["thin"], reasons["smooth"],
                reasons["shoulder"],
            )
        seed_rows, seed_cols = seed_rows[keep], seed_cols[keep]
        if not len(seed_rows):
            return np.zeros((0, 2)), np.zeros(0)

    heights = ndsm[seed_rows, seed_cols]
    xs = left + (seed_cols + 0.5) * cell_x
    ys = top - (seed_rows + 0.5) * cell_y

    # Tallest first, so where two seeds compete the real crown wins and the
    # shoulder beside it is the one dropped.
    order = np.argsort(-heights)
    xs, ys, heights = xs[order], ys[order], heights[order]

    spacing = np.maximum(crown_radius_ratio * heights, min_spacing_m)
    grid_size = max(
        float(spacing.max()),
        float(np.max(registered_reach)) if registered_reach is not None
        and len(np.atleast_1d(registered_reach)) else 0.0,
        min_spacing_m,
        cell,
    )
    taken: dict = {}

    def claim(x, y, reach, force=False):
        key = (int(x // grid_size), int(y // grid_size))
        if not force:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for ox, oy, oreach in taken.get((key[0] + dx, key[1] + dy), ()):
                        if np.hypot(x - ox, y - oy) < max(reach, oreach):
                            return False
        taken.setdefault(key, []).append((x, y, reach))
        return True

    # Registered trees are placed first and never displaced: where the BGT has
    # surveyed a trunk, that position is better than anything a raster peak can
    # offer, and a detected twin beside it would be one tree drawn twice.
    #
    # Each reserves its own crown, not a flat radius. A fifteen-metre tree is
    # four metres across, and its canopy peak sits nowhere near the surveyed
    # trunk -- which is why a flat three-metre reservation left a quarter of
    # the detections sitting inside a tree that was already there.
    #
    # And every one of them reserves, inside another's reservation or not: all
    # of them stay in the model. Made to claim its spot the way a seed does,
    # the second of two registered trees 2.77 m apart in central Arnhem lost
    # to the first and reserved nothing, and the detector found its crown
    # again 0.77 m from its trunk.
    fixed = np.asarray(registered_xy, dtype=np.float64).reshape(-1, 2)
    if registered_reach is None:
        reserved = np.full(len(fixed), min_spacing_m)
    else:
        reserved = np.maximum(
            np.asarray(registered_reach, dtype=np.float64).ravel(), min_spacing_m
        )
    #
    # Forced, every one of them. Two registered trees often stand inside each
    # other's crowns -- a row planted 2 m apart -- and when the second had to
    # pass the same test as a found peak it failed, reserved nothing, and left
    # its spot open: a found tree 0.64 m from a surveyed one at Utrecht, 0.81 m
    # at Arnhem.
    for (x, y), reach in zip(fixed, reserved):
        claim(float(x), float(y), float(reach), force=True)

    keep_x, keep_y, keep_h = [], [], []
    for x, y, height, reach in zip(xs, ys, heights, spacing):
        if not claim(float(x), float(y), float(reach)):
            continue
        keep_x.append(float(x))
        keep_y.append(float(y))
        keep_h.append(float(height))

    xy = np.column_stack([keep_x, keep_y]) if keep_x else np.zeros((0, 2))
    found_h = np.asarray(keep_h)

    # Cut to the area. The canopy model covers whatever raster the AHN service
    # returned, which need not stop where the bbox does, and a tree outside the
    # terrain is a tree standing on nothing -- it also drags the model's own
    # bounding box out with it, which is what the span check measures.
    if bbox is not None and len(xy):
        inside = (
            (xy[:, 0] >= bbox.xmin) & (xy[:, 0] <= bbox.xmax)
            & (xy[:, 1] >= bbox.ymin) & (xy[:, 1] <= bbox.ymax)
        )
        if not inside.all():
            LOG.info("dropped %d detected trees outside the bbox",
                     int((~inside).sum()))
        xy, found_h = xy[inside], found_h[inside]

    LOG.info(
        "detected %d trees the register does not have, from %d canopy peaks",
        len(xy),
        peak_count,
    )
    return xy, found_h


# How far a cell has to stand off the median of its 3 x 3 neighbourhood to
# count as leafy. Lidar falls into a crown to different depths from one return
# to the next, so a crown is a speckle at half-metre scale; a roof, a dome or a
# platform canopy is a surface, which only departs from its neighbours at an
# edge or a skylight.
CROWN_SPECKLE_M = 0.3
# The smallest crown the checks measure over, so a young tree still has a few
# cells of crown to judge.
CROWN_MIN_RADIUS_M = 1.0


def _crown_measures(
    ndsm, rows, cols, *, cell, building_mask, min_height_m, max_height_m,
    crown_radius_ratio, shoulder_m,
):
    """Fill, texture and shoulder rise of each seed, as three arrays.

    See `_crown_checks` for what each one is and why.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    count = len(rows)
    fill = np.zeros(count)
    texture = np.zeros(count)
    rise = np.full(count, -np.inf)
    n_rows, n_cols = ndsm.shape
    shoulder_cells = int(np.ceil(shoulder_m / cell)) if shoulder_m > 0 else 0

    for index, (row, col) in enumerate(zip(rows, cols)):
        height = float(ndsm[row, col])
        radius = max(crown_radius_ratio * height, CROWN_MIN_RADIUS_M)
        reach = max(int(np.ceil(radius / cell)), shoulder_cells) + 1
        r0, r1 = max(0, row - reach), min(n_rows, row + reach + 1)
        c0, c1 = max(0, col - reach), min(n_cols, col + reach + 1)
        window = ndsm[r0:r1, c0:c1]
        yy, xx = np.mgrid[r0:r1, c0:c1]
        distance = np.hypot(yy - row, xx - col) * cell

        if shoulder_cells:
            near = distance <= shoulder_m
            if building_mask is not None:
                near &= ~building_mask[r0:r1, c0:c1]
            values = window[near]
            values = values[np.isfinite(values) & (values <= max_height_m)]
            if len(values):
                rise[index] = float(values.max()) - height

        z = np.nan_to_num(window, nan=0.0)
        disk = distance <= radius
        leafy = disk & (z > min_height_m)
        if building_mask is not None:
            # A roof is not crown, and the step off its edge is as speckled
            # as any leaf: counted in, it passes a gutter as a tree.
            roof = building_mask[r0:r1, c0:c1]
            disk &= ~roof
            leafy &= ~roof
        fill[index] = leafy.sum() / max(int(disk.sum()), 1)
        if leafy.any():
            padded = np.pad(z, 1, mode="edge")
            median = np.median(
                sliding_window_view(padded, (3, 3)).reshape(*z.shape, 9), axis=-1
            )
            texture[index] = float(
                (np.abs(z - median)[leafy] > CROWN_SPECKLE_M).mean()
            )
    return fill, texture, rise


def _crown_checks(
    ndsm, rows, cols, *, cell, building_mask, min_height_m, max_height_m,
    crown_radius_ratio, min_fill, min_texture, shoulder_m, shoulder_rise_m,
):
    """Which seeds look like a crown of their own. Returns (keep, reasons).

    Three things a canopy peak has to show, fill and texture measured over the
    crown the tree would be drawn with (its height times the crown ratio, at
    least CROWN_MIN_RADIUS_M):

    * Fill. Enough of that disk stands above the detection floor. A lamp
      post, a catenary mast or a flagpole is one or two cells: rough enough
      and tall enough, but with nothing around it.
    * Texture. Enough of the crown is speckled (see CROWN_SPECKLE_M). This is
      what catches the roofs the building footprints miss -- station
      canopies, the domes of a shopping centre, a deck -- whose edges pass
      the roughness test.
    * Shoulder. No cell within `shoulder_m` stands more than
      `shoulder_rise_m` above the peak. A peak with something clearly higher
      right beside it is the flank of a crown whose top was refused or
      reserved -- by the road under it, the eaves beside it, the registered
      tree it belongs to -- and drawing it gives that crown a second tree at
      its edge. Cells above the height cap do not count, so a beech that tops
      the cap is not held against the tree beside it, and nor do buildings: a
      tree beside a taller roof is still a tree.
    """
    fill, texture, rise = _crown_measures(
        ndsm, rows, cols, cell=cell, building_mask=building_mask,
        min_height_m=min_height_m, max_height_m=max_height_m,
        crown_radius_ratio=crown_radius_ratio, shoulder_m=shoulder_m,
    )
    shoulder = (rise > shoulder_rise_m) if shoulder_m > 0 else np.zeros(len(rows), bool)
    thin = ~shoulder & (fill < min_fill)
    smooth = ~shoulder & ~thin & (texture < min_texture)
    keep = ~(shoulder | thin | smooth)
    reasons = {
        "thin": int(thin.sum()),
        "smooth": int(smooth.sum()),
        "shoulder": int(shoulder.sum()),
    }
    return keep, reasons


def _not_flat_topped(ndsm, rows, cols, mask, *, share, tolerance_m, half_cells):
    """False for each seed on `mask` whose top is flat rather than a crown.

    Flat means more than `share` of the square window around the peak lies
    within `tolerance_m` of the peak's height. A tree crown is round, so only
    the peak itself is that high: about 1% of a 4.5 m window over the
    Hazeldonk and Hoek van Holland squares. A trailer, a container or a van
    roof is a plateau: 20% at the median, 56% at the 90th percentile.
    """
    keep = np.ones(len(rows), dtype=bool)
    n_rows, n_cols = ndsm.shape
    for index, (row, col) in enumerate(zip(rows, cols)):
        if not mask[row, col]:
            continue
        window = ndsm[
            max(0, row - half_cells) : min(n_rows, row + half_cells + 1),
            max(0, col - half_cells) : min(n_cols, col + half_cells + 1),
        ]
        valid = np.isfinite(window)
        if not valid.any():
            continue
        near_top = np.abs(window[valid] - ndsm[row, col]) < tolerance_m
        if near_top.mean() > share:
            keep[index] = False
    return keep


def build_trees(
    bbox: BBox,
    work_dir: Path,
    *,
    trees_cfg: dict,
    terrain,
    buildings=None,
    surfaces=None,
    deck_at=None,
    keep_off=None,
) -> TreeSet:
    """Fetch BGT trees over `bbox` and give each one a height from AHN.

    `deck_at(x, y)` is the top of a bridge deck there, NaN off one. A tree in
    a planter on a deck stands on the deck: see `_on_decks`. `keep_off` is a
    list of shapely outlines no tree is found in: a harbour crane is thirty
    metres of rough returns, which is what the detector takes a tree for,
    and so is the ragged edge of a container stack, or of the roof over a
    station platform (`platforms.no_trees`). Found, not registered: a tree
    the BGT has there stays.
    """
    result = TreeSet()

    LOG.info("querying BGT trees for %s", bbox)
    points: list[tuple[float, float]] = []
    seen_ids: set[str] = set()
    seen_spots: set[tuple[float, float]] = set()

    for payload in iter_bgt_pages(
        bbox,
        api_url=str(trees_cfg["api_url"]),
        page_limit=int(trees_cfg["page_limit"]),
        timeout=float(trees_cfg["timeout_s"]),
        max_retries=int(trees_cfg["max_retries"]),
        max_pages=int(trees_cfg["max_pages"]),
    ):
        result.pages_fetched += 1
        for feature in payload.get("features", []):
            result.raw_features += 1
            properties = feature.get("properties", {}) or {}

            # Every past version of an object is returned alongside the current
            # one. A closed registration means this row has been superseded.
            if properties.get("eind_registratie"):
                result.superseded_dropped += 1
                continue

            identifier = properties.get("lokaal_id")
            if identifier:
                if identifier in seen_ids:
                    result.superseded_dropped += 1
                    continue
                seen_ids.add(identifier)

            geometry = feature.get("geometry") or {}
            if geometry.get("type") != "Point":
                continue
            x, y = geometry["coordinates"][:2]

            if not (bbox.xmin <= x <= bbox.xmax and bbox.ymin <= y <= bbox.ymax):
                result.outside_bbox_dropped += 1
                continue
            # The same tree registered twice under two identifiers, at the
            # same spot to the centimetre: two at Utrecht Centraal. Two trees
            # in one place is one tree drawn twice, crowns through each other.
            spot = (round(float(x), 2), round(float(y), 2))
            if spot in seen_spots:
                result.superseded_dropped += 1
                continue
            seen_spots.add(spot)
            points.append((float(x), float(y)))

    LOG.info(
        "BGT returned %d features, %d are current trees inside the bbox",
        result.raw_features,
        len(points),
    )
    coords = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(coords):
        LOG.warning("no BGT trees found for %s", bbox)

    want_detect = bool(trees_cfg.get("detect", True))
    if not len(coords) and not want_detect:
        return result

    min_h = float(trees_cfg["min_height_m"])
    max_h = float(trees_cfg["max_height_m"])
    default_h = float(trees_cfg["default_height_m"])
    crown_ratio = float(trees_cfg["crown_radius_ratio"])
    trunk_ratio = float(trees_cfg["trunk_height_ratio"])

    ndsm, bounds = _load_ndsm(
        bbox, work_dir, terrain.geotiff_path, trees_cfg, terrain
    )
    # Kept rather than blanked, because the detector needs to know where the
    # roofs are in order to stay off them and their eaves, and blanking loses
    # that. Only the registered-tree sampling wants them out of the way.
    building_mask = (
        _rasterize_buildings(buildings, bounds, ndsm.shape)
        if buildings is not None and len(buildings)
        else None
    )
    off_buildings = ndsm if building_mask is None else np.where(building_mask, np.nan, ndsm)

    def add(x, y, height, ground_z, measured, detected):
        height = float(np.clip(height, min_h, max_h))
        result.trees.append(
            Tree(
                x=float(x),
                y=float(y),
                ground_z_nap=float(ground_z),
                height_m=height,
                # Urban crowns run about a quarter of the tree's height across,
                # bounded so a young tree still reads as a tree.
                crown_radius_m=float(np.clip(crown_ratio * height, 0.8, 7.0)),
                trunk_height_m=float(np.clip(trunk_ratio * height, 0.6, 6.0)),
                measured=measured,
                detected=detected,
            )
        )

    if len(coords):
        canopy = _max_in_radius(
            off_buildings, bounds, coords[:, 0], coords[:, 1],
            float(trees_cfg["crown_search_m"]),
        )
        ground = np.asarray(
            terrain.surface(coords[:, 0], coords[:, 1]), dtype=np.float64
        )
        for index, (x, y) in enumerate(coords):
            raw = canopy[index]
            measured = bool(np.isfinite(raw) and min_h <= raw <= max_h)
            add(x, y, raw if measured else default_h, ground[index], measured, False)

    if want_detect:
        water_mask = _rasterize_water(surfaces, bounds, ndsm.shape)
        road_mask = _rasterize_roads(
            surfaces, bounds, ndsm.shape,
            _road_classes(trees_cfg.get("detect_off_surfaces")),
        )
        found, heights = detect_trees(
            ndsm,
            bounds,
            registered_xy=coords,
            bbox=bbox,
            registered_reach=np.array(
                [t.crown_radius_m for t in result.trees], dtype=np.float64
            ),
            building_mask=building_mask,
            water_mask=water_mask,
            road_mask=road_mask,
            flat_top_mask=_class_mask(
                surfaces, bbox, bounds, ndsm.shape,
                _road_classes(trees_cfg.get("detect_flat_top_on")),
            ),
            flat_top_share=float(trees_cfg.get("detect_flat_top_share", 0.15)),
            flat_top_tolerance_m=float(
                trees_cfg.get("detect_flat_top_tolerance_m", 0.25)
            ),
            flat_top_window_m=float(trees_cfg.get("detect_flat_top_window_m", 4.5)),
            min_height_m=float(trees_cfg.get("detect_min_height_m", 2.5)),
            max_height_m=float(trees_cfg.get("detect_max_height_m", 30.0)),
            crown_radius_ratio=crown_ratio,
            min_roughness_m=float(trees_cfg.get("detect_min_roughness_m", 0.4)),
            eaves_clearance_m=float(trees_cfg.get("detect_eaves_clearance_m", 2.0)),
            clearance_per_metre=float(
                trees_cfg.get("detect_clearance_per_metre", 0.15)
            ),
            min_spacing_m=float(trees_cfg.get("detect_min_spacing_m", 3.0)),
            min_crown_fill=float(trees_cfg.get("detect_min_crown_fill", 0.15)),
            min_crown_texture=float(trees_cfg.get("detect_min_crown_texture", 0.4)),
            shoulder_m=float(trees_cfg.get("detect_shoulder_m", 1.5)),
            shoulder_rise_m=float(trees_cfg.get("detect_shoulder_rise_m", 1.0)),
        )
        if len(found) and keep_off:
            import shapely

            taken = shapely.contains_xy(
                shapely.union_all(np.array(list(keep_off), dtype=object)),
                found[:, 0], found[:, 1],
            )
            if taken.any():
                result.kept_off = int(taken.sum())
                LOG.info(
                    "dropped %d canopy peaks where no tree stands: on a harbour crane, "
                    "a container stack, a train platform or a track bed", result.kept_off,
                )
                found, heights = found[~taken], np.asarray(heights)[~taken]
        if len(found):
            ground = np.asarray(
                terrain.surface(found[:, 0], found[:, 1]), dtype=np.float64
            )
            for index, (x, y) in enumerate(found):
                add(x, y, heights[index], ground[index], True, True)

    if not result.trees:
        return result

    if deck_at is not None:
        result.trees, result.on_deck, result.deck_dropped = _on_decks(
            result.trees, deck_at, min_height_m=min_h, default_height_m=default_h,
            crown_ratio=crown_ratio, trunk_ratio=trunk_ratio,
        )

    LOG.info("%s", _summary_line(result))
    save_trees(result, work_dir / "trees.npz")
    return result


# A deck has to be this far above the ground to count: closer, and the tree is
# as good as on the ground either way. Under a deck by more than this, a tree
# is one growing beneath the bridge, and stays where it is.
DECK_CLEAR_M = 1.0
UNDER_DECK_M = 1.0
# A tree in a planter on a deck is a small tree. A "tree" found on a deck that
# reaches higher than this above it is a roof or a mast over the deck.
DECK_TREE_MAX_M = 15.0


def _on_decks(trees, deck_at, *, min_height_m, default_height_m, crown_ratio, trunk_ratio):
    """Trees on a deck stood on it. Returns (trees kept, stood on a deck, dropped).

    Every tree is measured from the ground the terrain gives: the AHN ground
    model, which runs on under a bridge. A tree planted on a station deck was
    therefore stood on the street under the deck, its height the deck plus the
    tree, or -- where the crown search saw only the deck -- the deck alone: a
    tree whose top just touched the underside of the deck it should stand on.

    On a deck, a registered tree stands on it and its height is what it
    reaches above the deck; where that is nothing, the canopy was too small
    for the survey to see apart from the deck, and it gets the default
    height. A tree whose top stays clearly below the deck is under the
    bridge, and stays.

    A tree the canopy model *found* on a deck has to show a crown above it.
    One that reaches no higher than the deck was the deck: 286 of them over
    Utrecht Centraal, each stood on the tracks under the station deck with
    its top against the underside. One reaching far above it was the roof
    over the deck. Both are dropped.
    """
    if not trees:
        return trees, 0, 0
    xs = np.array([t.x for t in trees], dtype=np.float64)
    ys = np.array([t.y for t in trees], dtype=np.float64)
    deck = np.asarray(deck_at(xs, ys), dtype=np.float64).reshape(xs.shape)
    kept, moved, dropped = [], 0, 0
    for tree, top_of_deck in zip(trees, deck):
        if not np.isfinite(top_of_deck) or top_of_deck < tree.ground_z_nap + DECK_CLEAR_M:
            kept.append(tree)
            continue
        top = tree.ground_z_nap + tree.height_m
        if tree.measured and top < top_of_deck - UNDER_DECK_M:
            kept.append(tree)
            continue
        above = top - top_of_deck
        measured = bool(tree.measured and above >= min_height_m)
        if tree.detected and (not measured or above > DECK_TREE_MAX_M):
            dropped += 1
            continue
        height = above if measured else default_height_m
        tree.ground_z_nap = float(top_of_deck)
        tree.height_m = float(height)
        tree.measured = measured
        tree.crown_radius_m = float(np.clip(crown_ratio * height, 0.8, 7.0))
        tree.trunk_height_m = float(np.clip(trunk_ratio * height, 0.6, 6.0))
        kept.append(tree)
        moved += 1
    return kept, moved, dropped


def _road_classes(names) -> set[int]:
    """Surface-class codes from the names used in the config and the FBX.

    Named rather than numbered, because "cycle_path" survives someone reading
    it a year later and 7 does not, and because these are the same names the
    road objects already carry in the model.
    """
    from .surfaces import CLASS_NAMES

    if names is None:
        return set()
    by_name = {str(label): int(code) for code, label in CLASS_NAMES.items()}
    wanted: set[int] = set()
    for name in names:
        code = by_name.get(str(name))
        if code is None:
            LOG.warning(
                "trees.detect_off_surfaces names %r, which is not a surface "
                "class; known names are %s",
                name, ", ".join(sorted(by_name)),
            )
            continue
        wanted.add(code)
    return wanted


def _rasterize_polygons(polygons, bounds, shape) -> np.ndarray:
    """Even-odd scanline fill of polygons, each a list of rings, holes cut out.

    A polygon's outline and its holes are filled together, so what is inside
    a hole stays empty. That matters most for water: a fortress moat is one
    ring of water round the whole town, and filling its outline alone put
    92.7% of Bourtange under water, every tree on its square with it.
    """
    left, bottom, right, top = bounds
    rows, cols = shape
    cell_x = (right - left) / cols
    cell_y = (top - bottom) / rows
    mask = np.zeros(shape, dtype=bool)

    for polygon in polygons:
        edges = []
        for ring in polygon:
            ring = np.asarray(ring, dtype=np.float64)
            if ring.ndim != 2 or len(ring) < 3:
                continue
            ring = ring[:, :2]
            if not np.array_equal(ring[0], ring[-1]):
                ring = np.vstack([ring, ring[:1]])
            px = (ring[:, 0] - left) / cell_x
            py = (top - ring[:, 1]) / cell_y
            edges.append(np.column_stack([px[:-1], py[:-1], px[1:], py[1:]]))
        if not edges:
            continue
        ax, ay, bx, by = np.concatenate(edges).T
        low = min(ay.min(), by.min())
        high = max(ay.max(), by.max())
        for row in range(max(0, int(np.floor(low))), min(rows, int(np.ceil(high)) + 1)):
            centre = row + 0.5
            straddles = (ay > centre) != (by > centre)
            if not straddles.any():
                continue
            t = (centre - ay[straddles]) / (by[straddles] - ay[straddles])
            crossings = np.sort(ax[straddles] + t * (bx[straddles] - ax[straddles]))
            for start, end in zip(crossings[0::2], crossings[1::2]):
                col0 = max(0, int(np.ceil(start - 0.5)))
                col1 = min(cols - 1, int(np.floor(end - 0.5)))
                if col1 >= col0:
                    mask[row, col0 : col1 + 1] = True
    return mask


def _class_mask(surfaces, bbox, bounds, shape, classes) -> np.ndarray | None:
    """Cells of the canopy raster whose land cover is one of `classes`.

    Read off the land-cover grid rather than the BGT polygons, because the
    terrain-type polygons (yards, paving) are only kept as that grid. The grid
    spans the bbox with both edges on it and row 0 at the southern edge.
    """
    grid = getattr(surfaces, "class_grid", None) if surfaces is not None else None
    if grid is None or not classes or bbox is None:
        return None
    grid = np.asarray(grid)
    n_rows, n_cols = grid.shape
    left, bottom, right, top = bounds
    rows, cols = shape
    xs = left + (np.arange(cols) + 0.5) * (right - left) / cols
    ys = top - (np.arange(rows) + 0.5) * (top - bottom) / rows
    gc = np.rint((xs - bbox.xmin) / (bbox.xmax - bbox.xmin) * (n_cols - 1)).astype(int)
    gr = np.rint((ys - bbox.ymin) / (bbox.ymax - bbox.ymin) * (n_rows - 1)).astype(int)
    inside_c = (gc >= 0) & (gc < n_cols)
    inside_r = (gr >= 0) & (gr < n_rows)
    picked = grid[np.clip(gr, 0, n_rows - 1)[:, None], np.clip(gc, 0, n_cols - 1)[None, :]]
    mask = np.isin(picked, list(classes)) & inside_r[:, None] & inside_c[None, :]
    if not mask.any():
        return None
    LOG.info(
        "%.1f%% of the canopy model is yard or paving, where a found tree "
        "needs a crown rather than a flat top", 100.0 * mask.mean(),
    )
    return mask


def _rasterize_water(surfaces, bounds, shape) -> np.ndarray | None:
    """Mark the cells covered by water, so lidar noise is not read as forest.

    Lidar does not reflect off water: the returns that do come back scatter
    over six metres, and six metres of scatter above the ground is a tree as
    far as any height threshold can tell.
    """
    bodies = getattr(surfaces, "water", None) if surfaces is not None else None
    if not bodies:
        return None

    mask = _rasterize_polygons(
        (list(getattr(body, "rings", ()) or ()) for body in bodies), bounds, shape,
    )
    LOG.info("masked %.1f%% of the canopy model as water", 100.0 * mask.mean())
    return mask


def _rasterize_roads(surfaces, bounds, shape, classes) -> np.ndarray | None:
    """Mark the cells covered by the road classes a tree has no business on.

    A tall rough thing standing on a carriageway is a lorry, a bus, scaffolding
    or a crane far more often than it is a tree. Over a square kilometre of
    Gelderland 9.5% of everything the canopy model found was standing on a
    drivable surface, which is a lot of parked traffic to hand a level designer
    as woodland.

    Avenues do exist, and this does cost the odd real one -- a street tree
    whose crown leans far enough over the carriageway for its peak to land
    there. That trade is worth it at ten to one, and it is only applied to what
    the detector found: where the BGT has surveyed a trunk, the trunk is there,
    whatever surface the survey says it stands on.

    Footpaths are in the default set too, on second thoughts. They were left
    out to protect the tree in a pit on a pedestrianised street -- but a
    surveyed tree is never filtered by this at all, so the exclusion protected
    nothing and cost a great deal: footpath is 305 of the 871 road parts over
    the Gelderland square, and in a park every winding path through the lawns
    is one.
    """
    parts = getattr(surfaces, "roads", None) if surfaces is not None else None
    if not parts or not classes:
        return None

    wanted = set(classes)
    polygons = [
        list(getattr(part, "rings", ()) or ())
        for part in parts
        if int(getattr(part, "surface_class", -1)) in wanted
        and int(getattr(part, "level", 0)) <= 0
    ]
    if not any(polygons):
        return None

    mask = _rasterize_polygons(polygons, bounds, shape)
    LOG.info(
        "masked %.1f%% of the canopy model as road a tree would not stand on",
        100.0 * mask.mean(),
    )
    return mask


def _summary_line(result: TreeSet) -> str:
    stats = result.stats()
    return (
        f"{stats['count']} trees, heights {stats['height_min_m']}-"
        f"{stats['height_max_m']} m (median {stats['height_median_m']} m), "
        f"{stats['heights_measured']} measured from AHN, "
        f"{stats['heights_defaulted']} defaulted; "
        f"{stats['registered']} from the BGT register, "
        f"{stats['detected']} found in the canopy model"
        + (f"; {stats['on_deck']} stand on a deck" if stats["on_deck"] else "")
        + (
            f"; {stats['deck_dropped']} found on a deck were the deck or a roof over it"
            if stats["deck_dropped"] else ""
        )
        + (
            f"; {stats['kept_off']} found where no tree stands were left out"
            if stats["kept_off"] else ""
        )
    )


def save_trees(trees: TreeSet, path: Path) -> Path:
    """Write the tree set for the Blender stage."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        xy=np.array([[t.x, t.y] for t in trees.trees], dtype=np.float64).reshape(-1, 2),
        ground_z_nap=np.array([t.ground_z_nap for t in trees.trees], dtype=np.float64),
        height_m=np.array([t.height_m for t in trees.trees], dtype=np.float64),
        crown_radius_m=np.array(
            [t.crown_radius_m for t in trees.trees], dtype=np.float64
        ),
        trunk_height_m=np.array(
            [t.trunk_height_m for t in trees.trees], dtype=np.float64
        ),
        # So the Blender stage can split them into two objects. The detector is
        # good, not perfect, and a bad patch has to be deletable as a group.
        detected=np.array([t.detected for t in trees.trees], dtype=bool),
    )
    LOG.info("wrote %s (%d trees)", path, len(trees))
    return path


# What a tree stands in, for picking a species where nobody says which it is.
# The BGT registers a tree's position and nothing about it, and the canopy
# model sees a crown, not a leaf. What the ground under it is, and how close
# its neighbours stand, is what tells an avenue plane from a willow on a bank
# or a birch in a wood -- the choice Unity's tree palette makes from these.
TREE_SETTINGS = ("street", "park", "water", "forest", "yard")

# A tree within this of open water is a waterside tree.
SETTING_WATER_REACH_M = 6.0
# This many other crowns within FOREST_RADIUS_M, on unpaved or green ground,
# is a wood rather than a park: avenue trees stand 8 to 12 m apart, a wood's
# a few metres.
FOREST_NEIGHBOURS = 5
FOREST_RADIUS_M = 8.0


def _neighbour_counts(xy: np.ndarray, radius: float) -> np.ndarray:
    """How many other trees stand within `radius` of each, by binning.

    Cells of the radius's size, so every neighbour is in the cell or one of
    the eight round it; thousands of trees cost a few array passes, not a
    distance matrix.
    """
    counts = np.zeros(len(xy), dtype=np.int64)
    if len(xy) < 2:
        return counts
    cells = np.floor((xy - xy.min(axis=0)) / radius).astype(np.int64)
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    keys = cells[order]
    buckets: dict[tuple[int, int], np.ndarray] = {}
    starts = np.flatnonzero(np.r_[True, np.any(keys[1:] != keys[:-1], axis=1)])
    ends = np.r_[starts[1:], len(keys)]
    for start, end in zip(starts, ends):
        buckets[(int(keys[start, 0]), int(keys[start, 1]))] = order[start:end]
    r2 = radius * radius
    for (cx, cy), members in buckets.items():
        near = [buckets[(cx + dx, cy + dy)] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                if (cx + dx, cy + dy) in buckets]
        others = np.concatenate(near)
        d2 = ((xy[members, None, :] - xy[None, others, :]) ** 2).sum(axis=2)
        counts[members] = (d2 <= r2).sum(axis=1) - 1
    return counts


def tree_settings(trees: TreeSet, class_grid: np.ndarray | None, bbox: BBox | None) -> list[str]:
    """Street, park, water, forest or yard for every tree (`TREE_SETTINGS`).

    From the surface class map (row 0 the south edge, covering `bbox`) where
    there is one; without it every tree is a street tree, which is what most
    registered trees are.
    """
    if not trees.trees:
        return []
    xy = np.array([(t.x, t.y) for t in trees.trees], dtype=np.float64)
    crowded = _neighbour_counts(xy, FOREST_RADIUS_M) >= FOREST_NEIGHBOURS
    if class_grid is None or bbox is None:
        return ["forest" if c else "street" for c in crowded]

    from .surfaces import CLASS_GREEN, CLASS_NONE, CLASS_UNPAVED, CLASS_WATER

    rows, cols = class_grid.shape
    cell_x = bbox.width / cols
    cell_y = bbox.height / rows
    col = np.clip(((xy[:, 0] - bbox.xmin) / cell_x).astype(int), 0, cols - 1)
    row = np.clip(((xy[:, 1] - bbox.ymin) / cell_y).astype(int), 0, rows - 1)
    under = class_grid[row, col]

    # Water within reach: the largest class in a small window round each tree.
    reach = max(1, int(np.ceil(SETTING_WATER_REACH_M / min(cell_x, cell_y))))
    water = class_grid == CLASS_WATER
    near_water = np.zeros(len(xy), dtype=bool)
    if water.any():
        for index in range(len(xy)):
            r0, r1 = max(0, row[index] - reach), min(rows, row[index] + reach + 1)
            c0, c1 = max(0, col[index] - reach), min(cols, col[index] + reach + 1)
            near_water[index] = bool(water[r0:r1, c0:c1].any())

    settings = []
    for index in range(len(xy)):
        soft = under[index] in (CLASS_GREEN, CLASS_UNPAVED)
        if near_water[index]:
            settings.append("water")
        elif crowded[index] and soft:
            settings.append("forest")
        elif under[index] == CLASS_GREEN:
            settings.append("park")
        elif under[index] == CLASS_NONE:
            # Unclassified ground is mostly private: gardens and yards.
            settings.append("yard")
        else:
            settings.append("street")
    return settings


def write_tree_list(
    trees: TreeSet,
    geo,
    out_dir: Path,
    filename: str = "trees.json",
    *,
    class_grid: np.ndarray | None = None,
    bbox: BBox | None = None,
) -> Path:
    """Write the spawn list Unity can instantiate prefabs from.

    Positions are given in the model's local frame as well as in RD, so a prefab
    can be dropped straight in without the caller redoing the origin shift.
    Each tree also says what it stands in (`tree_settings`), which is what the
    Unity importer's tree palette picks a species by.
    """
    import json

    settings = tree_settings(trees, class_grid, bbox)
    records = []
    for index, tree in enumerate(trees.trees):
        local_x, local_y = geo.rd_to_local(tree.x, tree.y)
        record = tree.to_dict()
        record["setting"] = settings[index]
        record["local"] = {
            "x": round(local_x, 3),
            # Unity Z is RD northing; Y comes from the ground height.
            "z": round(local_y, 3),
        }
        records.append(record)

    payload = {
        "count": len(records),
        "crs": "EPSG:28992",
        "note": (
            "local.x / local.z are metres in the model frame; add "
            "ground_z_nap minus metadata.ground_z_offset_nap for local Y"
        ),
        "source": "BGT vegetatieobject_punt, heights from AHN DSM minus DTM",
        "settings": list(TREE_SETTINGS),
        "trees": records,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    LOG.info("wrote %s", path)
    return path


# How far past the crown radius the shade reaches, as a fraction of it. A
# canopy does not end at a line: the outer branches thin out, and the sky
# reaches further in under the edge than under the middle, so the ground under
# a crown edge is already half lit.
#
# Chosen by looking at it. At 0.35 the mark is a disk, and a disk on grass
# reads as paint rather than as shade. At 1.1 an avenue merges into one
# continuous band and the individual trees above it stop lining up with
# anything. 0.7 keeps a tree a tree.
#
# It scales with the crown rather than being a fixed distance, which is also
# roughly how it scales with height: the crown radius here is already derived
# from the tree's height.
SHADE_FEATHER = 0.7

# Rows of aerial handled at once, matching the surface detail pass. A 16384 px
# ortho is 800 MB as float32 and the strip keeps it to tens of megabytes.
SHADE_STRIP_PX = 512


def bake_canopy_shade(
    aerial_path: Path,
    trees: TreeSet,
    bbox: BBox,
    *,
    strength: float = 0.35,
) -> bool:
    """Darken the aerial under every canopy the model draws, in place.

    Dutch orthos are flown leaf-off on purpose, so the ground is photographed
    in full sun through bare branches -- which is what makes the aerial usable
    as a ground texture at all, and what the tree detector relies on. The model
    then stands a leafy tree over that lit pavement, and the eye reads a tree
    that is not touching the ground.

    What is missing is **ambient occlusion**, and deliberately not a sun
    shadow. AO is how much sky a patch of ground can see, so it is correct
    under any lighting and composes with a real-time shadow instead of
    fighting it: bake a sun shadow at one angle and every engine lighting the
    scene from another gets two shadows pointing different ways, which is
    worse than none. It is also what a drone sim needs, where the time of day
    is the user's to set.

    The shade comes from the trees that are actually drawn, not from the
    canopy height model they were found in, so the mark on the ground and the
    thing above it cannot disagree.
    """
    if strength <= 0 or not len(trees):
        return False

    from PIL import Image

    from .imagery import _allow_large_images

    _allow_large_images()
    with Image.open(aerial_path) as opened:
        image = opened.convert("RGB")
    width, height = image.size
    if width < 2 or height < 2:
        return False

    px_per_m_x = width / bbox.width
    px_per_m_y = height / bbox.height

    # Pixel centres, so a tree at a pixel's middle lands on that pixel.
    cx = (np.array([t.x for t in trees.trees]) - bbox.xmin) * px_per_m_x - 0.5
    # North is up in the image, so the row axis runs the other way.
    cy = (bbox.ymax - np.array([t.y for t in trees.trees])) * px_per_m_y - 0.5
    radius = np.array([t.crown_radius_m for t in trees.trees])
    rx = np.maximum(radius * px_per_m_x, 0.5)
    ry = np.maximum(radius * px_per_m_y, 0.5)
    reach = 1.0 + SHADE_FEATHER

    strips = -(-height // SHADE_STRIP_PX)
    LOG.info(
        "shading the ground under %d canopies into %d x %d px, in %d strips",
        len(trees),
        width,
        height,
        strips,
    )

    columns = np.arange(width, dtype=np.float64)
    for strip_index in range(strips):
        top = strip_index * SHADE_STRIP_PX
        bottom = min(height, top + SHADE_STRIP_PX)
        rows = np.arange(top, bottom, dtype=np.float64)

        # Only the trees whose shade can reach this strip.
        near = (cy + ry * reach >= top) & (cy - ry * reach < bottom)
        if not near.any():
            continue

        cover = np.zeros((bottom - top, width), dtype=np.float32)
        for index in np.flatnonzero(near):
            # The box this one tree can touch, so a 4 m crown costs a 40 px
            # patch rather than a pass over the whole strip.
            x0 = max(0, int(np.floor(cx[index] - rx[index] * reach)))
            x1 = min(width, int(np.ceil(cx[index] + rx[index] * reach)) + 1)
            y0 = max(top, int(np.floor(cy[index] - ry[index] * reach)))
            y1 = min(bottom, int(np.ceil(cy[index] + ry[index] * reach)) + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            dx = (columns[x0:x1] - cx[index]) / rx[index]
            dy = (rows[y0 - top : y1 - top] - cy[index]) / ry[index]
            distance = np.sqrt(dx[None, :] ** 2 + dy[:, None] ** 2)
            # Solid to the crown radius, fading to nothing over the feather.
            # Smoothstep rather than linear: a linear edge leaves a visible
            # ring where the gradient stops.
            t = np.clip((reach - distance) / SHADE_FEATHER, 0.0, 1.0)
            patch = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
            np.maximum(
                cover[y0 - top : y1 - top, x0:x1], patch,
                out=cover[y0 - top : y1 - top, x0:x1],
            )

        if not cover.any():
            continue

        block = np.asarray(image.crop((0, top, width, bottom)), dtype=np.float32)
        # `maximum` above, not a sum: two overlapping crowns are one canopy
        # with one sky above it, and adding them drives a copse to black.
        block *= (1.0 - float(strength) * cover)[:, :, None]
        image.paste(
            Image.fromarray(np.clip(block, 0, 255).astype(np.uint8), mode="RGB"),
            (0, top),
        )

    image.save(aerial_path)
    LOG.info("shaded the ground under the canopies in %s", aerial_path.name)
    return True


__all__ = [
    "SHADE_FEATHER",
    "SHADE_STRIP_PX",
    "bake_canopy_shade",
    "detect_trees",
    "Tree",
    "TreeSet",
    "build_trees",
    "iter_bgt_pages",
    "save_trees",
    "write_tree_list",
]
