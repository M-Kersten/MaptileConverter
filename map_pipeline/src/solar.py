"""Solar panels: the parks in the fields and the arrays on the roofs.

From the aerial a solar park is a field painted dark blue: flat, and from
any angle but straight down, wrong. OpenStreetMap maps them, and in the
Netherlands often row by row:

* ``power=generator`` with ``generator:source=solar`` is a row of panels, or
  a whole field of them, or an array on a roof
  (``generator:location=roof``);
* ``power=plant`` with ``plant:source=solar`` is the park's fence line.

Each becomes tables on posts, standing on the surveyed ground:

* **A mapped row** (no wider than `ROW_MAX_WIDTH_M`) is one table. Its shape
  says which kind: a row running east-west is tilted to the south, a row
  running north-south is an east-west "tent", two panels leaning on one ridge,
  which is how the newer Dutch parks are built.
* **A park with no rows mapped in it**, or a generator area too wide to be a
  row, is filled with south-facing rows of our own, inside the fence.
* **A roof array** lies on the roof 3DBAG measured, a hand above the tiles,
  bending over the ridge where it crosses one.

What OSM leaves out stays as the aerial shows it: a roof with panels nobody
mapped keeps them in its photo only.
"""

from __future__ import annotations

import logging
import math

import numpy as np

LOG = logging.getLogger(__name__)

# Wider than this, a generator area is a field of panels rather than a row.
ROW_MAX_WIDTH_M = 12.0
# Smaller than this, it is a mapping slip or a garden-shed panel.
MIN_AREA_M2 = 2.0

# A south-facing table: its low edge, its tilt, and how high it may reach.
SOUTH_LOW_M = 0.8
SOUTH_TILT_DEG = 20.0
SOUTH_MAX_TOP_M = 3.2
# An east-west tent: both edges low, a shallow ridge down the middle.
TENT_LOW_M = 0.6
TENT_TILT_DEG = 10.0

PANEL_THICKNESS_M = 0.06
POST_SPACING_M = 4.0
POST_SIZE_M = 0.1
# A long table is cut into pieces no longer than this, so it follows the
# ground instead of cutting through a rise.
SEGMENT_M = 20.0

# Rows we lay ourselves in a park: their depth in plan, the distance from one
# row to the next, and how far the outer rows keep from the fence.
FILL_DEPTH_M = 3.8
FILL_PITCH_M = 6.0
FILL_INSET_M = 4.0
FILL_MIN_LENGTH_M = 3.0

# A roof array: above the tiles by this much, in cells this size.
ROOF_GAP_M = 0.15
ROOF_THICKNESS_M = 0.04
ROOF_CELL_M = 2.0


def is_solar(tags: dict) -> bool:
    """A solar generator or a solar park."""
    power = tags.get("power")
    if power == "generator":
        return tags.get("generator:source") == "solar"
    if power == "plant":
        return tags.get("plant:source") == "solar"
    return False


def on_roof(tags: dict) -> bool:
    return tags.get("generator:location") in ("roof", "rooftop") or tags.get("location") in ("roof", "rooftop")


# --------------------------------------------------------------------------
# Shapes
# --------------------------------------------------------------------------


def row_frame(polygon):
    """A row's rectangle: its centre, the unit along its length, its length
    and its width. From the smallest rectangle round it, so a row drawn a
    little skew is still read as a row."""
    rect = polygon.minimum_rotated_rectangle
    corners = np.asarray(rect.exterior.coords, dtype=np.float64)[:4]
    edge_a, edge_b = corners[1] - corners[0], corners[2] - corners[1]
    len_a, len_b = float(np.linalg.norm(edge_a)), float(np.linalg.norm(edge_b))
    if len_a >= len_b:
        along, length, width = edge_a / max(len_a, 1e-9), len_a, len_b
    else:
        along, length, width = edge_b / max(len_b, 1e-9), len_b, len_a
    return corners.mean(axis=0), along, length, width


def row_kind(along) -> str:
    """"tent" for a row running north-south, its panels facing east and
    west; "south" for one running east-west."""
    return "tent" if abs(float(along[1])) > math.sqrt(0.5) else "south"


def _to_sun(along) -> np.ndarray:
    """The unit across a row that points to the southern side."""
    across = np.array([-along[1], along[0]])
    return across if across[1] <= 0 else -across


def _ground(terrain_sample, xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return np.asarray(terrain_sample(xy[:, 0], xy[:, 1]), dtype=np.float64).reshape(-1)


def _slab(top: np.ndarray, thickness: float) -> np.ndarray:
    """A thin box under four top corners (in order round the quad), as twelve
    outward triangles."""
    top = np.asarray(top, dtype=np.float64)
    bottom = top - np.array([0.0, 0.0, thickness])
    corners = np.vstack([bottom, top])
    faces = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
    ]
    triangles = corners[np.array(faces)]
    centre = corners.mean(axis=0)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    flip = ((triangles.mean(axis=1) - centre) * normals).sum(axis=1) < 0
    triangles[flip] = triangles[flip][:, ::-1]
    return triangles


def _posts(feet: np.ndarray, tops: np.ndarray) -> np.ndarray:
    """Square posts from each foot up to its top: four sides each, no caps,
    which nobody sees under a table."""
    half = POST_SIZE_M / 2.0
    ring = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    out = []
    for foot, top in zip(feet, tops):
        if top[2] - foot[2] < 0.05:
            continue
        low = np.column_stack([foot[:2] + ring, np.full(4, foot[2])])
        high = np.column_stack([foot[:2] + ring, np.full(4, top[2])])
        for k in range(4):
            n = (k + 1) % 4
            out.append([low[k], low[n], high[n]])
            out.append([low[k], high[n], high[k]])
    return np.asarray(out, dtype=np.float64).reshape(-1, 3, 3)


def table_mesh(centre, along, length: float, width: float, kind: str, terrain_sample):
    """One row of panels on posts, as (panel triangles, post triangles).

    `kind` "south" tilts the whole width to the south, low edge to the sun;
    "tent" lays two halves on a ridge down the middle. Heights are above the
    ground under each corner, so a long row follows the field.
    """
    centre = np.asarray(centre, dtype=np.float64)
    along = np.asarray(along, dtype=np.float64)
    sun = _to_sun(along)
    if kind == "tent":
        rise = (width / 2.0) * math.tan(math.radians(TENT_TILT_DEG))
        # Across the row, from the north/west edge to the other: height at each.
        profile = [(-width / 2.0, TENT_LOW_M), (0.0, TENT_LOW_M + rise), (width / 2.0, TENT_LOW_M)]
    else:
        tilt = min(
            math.radians(SOUTH_TILT_DEG),
            math.atan((SOUTH_MAX_TOP_M - SOUTH_LOW_M) / max(width, 1e-6)),
        )
        # The northern edge high, the southern (+sun) edge low.
        profile = [(-width / 2.0, SOUTH_LOW_M + width * math.tan(tilt)), (width / 2.0, SOUTH_LOW_M)]

    pieces = max(1, int(math.ceil(length / SEGMENT_M)))
    cuts = np.linspace(-length / 2.0, length / 2.0, pieces + 1)
    panels, posts = [], []
    for u0, u1 in zip(cuts[:-1], cuts[1:]):
        for (v0, h0), (v1, h1) in zip(profile[:-1], profile[1:]):
            plan = np.array([
                centre + along * u0 + sun * v0, centre + along * u1 + sun * v0,
                centre + along * u1 + sun * v1, centre + along * u0 + sun * v1,
            ])
            ground = _ground(terrain_sample, plan)
            heights = np.array([h0, h0, h1, h1])
            panels.append(_slab(np.column_stack([plan, ground + heights]), PANEL_THICKNESS_M))

    # Posts under every edge and ridge, a post spacing apart, inset from the ends.
    n_posts = max(2, int(round(length / POST_SPACING_M)) + 1)
    inset = min(0.5, length / 4.0)
    us = np.linspace(-length / 2.0 + inset, length / 2.0 - inset, n_posts)
    feet, tops = [], []
    profile_v = [v for v, _ in profile]
    profile_h = [h for _, h in profile]
    for v, _ in profile:
        v_in = float(np.clip(v, -width / 2.0 + 0.3, width / 2.0 - 0.3)) if width > 0.6 else 0.0
        # The panel's height over the inset point, on its slope.
        h = float(np.interp(v_in, profile_v, profile_h))
        xy = centre + np.outer(us, along) + sun * v_in
        ground = _ground(terrain_sample, xy)
        feet.append(np.column_stack([xy, ground]))
        tops.append(np.column_stack([xy, ground + h - PANEL_THICKNESS_M]))
    posts.append(_posts(np.vstack(feet), np.vstack(tops)))
    return np.concatenate(panels), np.concatenate(posts) if posts else np.zeros((0, 3, 3))


# --------------------------------------------------------------------------
# Filling a park
# --------------------------------------------------------------------------


def _intervals(shape, y: float, xmin: float, xmax: float) -> list[tuple[float, float]]:
    """Where a horizontal line at `y` runs inside `shape`, as x intervals."""
    from shapely.geometry import LineString

    cut = shape.intersection(LineString([(xmin - 1.0, y), (xmax + 1.0, y)]))
    parts = getattr(cut, "geoms", [cut])
    out = []
    for part in parts:
        if part.is_empty or part.geom_type != "LineString":
            continue
        xs = [c[0] for c in part.coords]
        out.append((min(xs), max(xs)))
    return sorted(out)


def _overlap(a: list, b: list) -> list[tuple[float, float]]:
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def fill_rows(park) -> list[tuple[np.ndarray, np.ndarray, float, float]]:
    """South-facing rows across a park, inside its fence: (centre, along,
    length, width) for each. A row is laid where its whole depth is inside,
    so a slanting fence cuts it short rather than through."""
    inner = park.buffer(-FILL_INSET_M)
    if inner.is_empty:
        return []
    xmin, ymin, xmax, ymax = inner.bounds
    rows = []
    y = ymin
    while y + FILL_DEPTH_M <= ymax:
        chords = None
        for line_y in (y, y + FILL_DEPTH_M / 2.0, y + FILL_DEPTH_M):
            found = _intervals(inner, line_y, xmin, xmax)
            chords = found if chords is None else _overlap(chords, found)
        for x0, x1 in chords or []:
            if x1 - x0 >= FILL_MIN_LENGTH_M:
                centre = np.array([(x0 + x1) / 2.0, y + FILL_DEPTH_M / 2.0])
                rows.append((centre, np.array([1.0, 0.0]), x1 - x0, FILL_DEPTH_M))
        y += FILL_PITCH_M
    return rows


# --------------------------------------------------------------------------
# On a roof
# --------------------------------------------------------------------------


def roof_heights(roof_tris: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """The roof's height over each point, the highest where layers overlap;
    NaN where no roof triangle is over it."""
    tris = np.asarray(roof_tris, dtype=np.float64)
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    v0, v1 = (b - a)[:, :2], (c - a)[:, :2]
    det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    ok = np.abs(det) > 1e-9
    rel = xy[:, None, :] - a[None, :, :2]  # (p, m, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (rel[..., 0] * v1[None, :, 1] - rel[..., 1] * v1[None, :, 0]) / det[None]
        t = (v0[None, :, 0] * rel[..., 1] - v0[None, :, 1] * rel[..., 0]) / det[None]
    inside = ok[None] & (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6)
    z = a[None, :, 2] + s * (b - a)[None, :, 2] + t * (c - a)[None, :, 2]
    z = np.where(inside, z, -np.inf)
    best = z.max(axis=1)
    return np.where(np.isfinite(best), best, np.nan)


def roof_array_mesh(polygon, roof_tris: np.ndarray) -> np.ndarray:
    """An array lying on the roof: the polygon's rectangle cut into cells,
    each cell whose centre is in the polygon and over the roof laid a hand
    above the tiles. Corners shared between cells share their height, so the
    array bends over a ridge rather than breaking at it."""
    centre, along, length, width = row_frame(polygon)
    across = np.array([-along[1], along[0]])
    nu = max(1, int(math.ceil(length / ROOF_CELL_M)))
    nv = max(1, int(math.ceil(width / ROOF_CELL_M)))
    us = np.linspace(-length / 2.0, length / 2.0, nu + 1)
    vs = np.linspace(-width / 2.0, width / 2.0, nv + 1)
    grid = centre + us[:, None, None] * along + vs[None, :, None] * across  # (nu+1, nv+1, 2)
    heights = roof_heights(roof_tris, grid.reshape(-1, 2)).reshape(nu + 1, nv + 1)

    import shapely

    mids = (grid[:-1, :-1] + grid[1:, 1:]) / 2.0
    keep = shapely.contains_xy(polygon, mids[..., 0], mids[..., 1])
    out = []
    for i in range(nu):
        for j in range(nv):
            if not keep[i, j]:
                continue
            quad = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            z = np.array([heights[p] for p in quad])
            if np.isnan(z).all():
                continue
            z = np.where(np.isnan(z), np.nanmax(z), z)
            plan = np.array([grid[p] for p in quad])
            out.append(_slab(np.column_stack([plan, z + ROOF_GAP_M + ROOF_THICKNESS_M]), ROOF_THICKNESS_M))
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


# --------------------------------------------------------------------------
# All of them
# --------------------------------------------------------------------------


def _polygon(way):
    from shapely.geometry import Polygon

    points = np.asarray(way.points, dtype=np.float64)
    if len(points) < 4 or np.linalg.norm(points[0] - points[-1]) > 1e-6:
        return None
    shape = Polygon(points)
    if not shape.is_valid:
        shape = shape.buffer(0)
    if shape.is_empty or shape.area < MIN_AREA_M2:
        return None
    return shape


def solar_meshes(osm, buildings, terrain, bbox) -> tuple[dict[str, np.ndarray], dict]:
    """Every solar panel OSM maps inside `bbox`, as panel and post triangles
    in RD and NAP, and what was made of them."""
    from shapely.geometry import box

    stats = {"rows_mapped": 0, "rows_laid": 0, "parks_filled": 0, "roof_arrays": 0}
    areas = [a for a in (getattr(osm, "areas", None) or []) if is_solar(a.tags)]
    if not areas:
        return {}, stats
    area_box = box(bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax)

    roofs_by_building = []
    from .landmarks import footprint

    for building in getattr(buildings, "buildings", None) or []:
        shape = footprint(building)
        if shape is not None:
            roofs_by_building.append((shape, np.asarray(building.roof_tris, dtype=np.float64)))

    rows, fields, parks, roof_arrays = [], [], [], []
    for area in areas:
        shape = _polygon(area)
        if shape is None or not shape.intersects(area_box):
            continue
        point = shape.representative_point()
        under = [tris for foot, tris in roofs_by_building if foot.contains(point)]
        if on_roof(area.tags) or (area.tags.get("power") == "generator" and under):
            if under:
                roof_arrays.append((shape, np.concatenate(under)))
            continue
        if area.tags.get("power") == "plant":
            parks.append(shape)
            continue
        frame = row_frame(shape)
        (rows if frame[3] <= ROW_MAX_WIDTH_M else fields).append((shape, frame))

    panels, posts = [], []
    sample = terrain.sample

    def add(centre, along, length, width, kind):
        # A row belongs to the model whose area its middle is in.
        if not (bbox.xmin <= centre[0] <= bbox.xmax and bbox.ymin <= centre[1] <= bbox.ymax):
            return
        p, q = table_mesh(centre, along, length, width, kind, sample)
        panels.append(p)
        posts.append(q)

    for _, (centre, along, length, width) in rows:
        add(centre, along, length, width, row_kind(along))
        stats["rows_mapped"] += 1

    # A park is filled only where nobody mapped its rows; a field of panels
    # mapped as one generator always is.
    row_points = [shape.representative_point() for shape, _ in rows]
    to_fill = [shape for shape, _ in fields] + [
        park for park in parks if not any(park.contains(p) for p in row_points)
    ]
    for shape in to_fill:
        laid = fill_rows(shape.intersection(area_box))
        for centre, along, length, width in laid:
            add(centre, along, length, width, "south")
        stats["rows_laid"] += len(laid)
        stats["parks_filled"] += int(bool(laid))

    for shape, tris in roof_arrays:
        mesh = roof_array_mesh(shape, tris)
        if len(mesh):
            panels.append(mesh)
            stats["roof_arrays"] += 1

    out = {}
    if panels:
        out["solar_panels"] = np.concatenate(panels)
    if posts and any(len(p) for p in posts):
        out["solar_posts"] = np.concatenate([p for p in posts if len(p)])
    if out:
        LOG.info(
            "solar panels: %d mapped rows, %d rows laid in %d parks, %d roof arrays",
            stats["rows_mapped"], stats["rows_laid"], stats["parks_filled"], stats["roof_arrays"],
        )
    return out, stats


__all__ = [
    "fill_rows",
    "is_solar",
    "on_roof",
    "roof_array_mesh",
    "roof_heights",
    "row_frame",
    "row_kind",
    "solar_meshes",
    "table_mesh",
]
