"""What each pixel of a Mapillary photo shows, from Mapillary's segmentation.

Mapillary segments every photo it serves: a person, a car, a pole, a tree,
the sky, a building, each an outline in the photo. A wall straightened from
a photo (`facade_capture.rectify_view`) used to take a cyclist or a lamp post
in front of it as part of the wall; with the segmentation, those pixels count
for little (`facade_capture.MASKED_WEIGHT`) and another photo's view of the
same spot wins.

Each photo's segmentation is kept as a picture beside it, one label a pixel
(`LABELS`), `<id>.mask.png`: the photo at any size reads the same mask, as a
pixel's place in it is a share of its width and height.

The outlines come as a Mapbox vector tile each, base64; `rings` reads one.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)

OTHER, BUILDING, SKY, IN_FRONT, GROUND, CEILING = 0, 1, 2, 3, 4, 5
# What a Mapillary class is, by the start of its name: the first that fits.
# A shop's sign and an advert hang on the wall, part of what it looks like.
LABELS: tuple[tuple[str, int], ...] = (
    ("construction--structure--building", BUILDING),
    ("construction--structure--bridge", CEILING),
    ("construction--structure--tunnel", CEILING),
    ("nature--sky", SKY),
    ("human--", IN_FRONT),
    ("object--vehicle--", IN_FRONT),
    ("object--support--", IN_FRONT),
    ("object--street-light", IN_FRONT),
    ("object--traffic-sign", IN_FRONT),
    ("object--traffic-light", IN_FRONT),
    ("object--bike-rack", IN_FRONT),
    ("object--bench", IN_FRONT),
    ("object--trash-can", IN_FRONT),
    ("object--fire-hydrant", IN_FRONT),
    ("object--junction-box", IN_FRONT),
    ("object--mailbox", IN_FRONT),
    ("object--parking-meter", IN_FRONT),
    ("construction--barrier--fence", IN_FRONT),
    ("construction--barrier--temporary", IN_FRONT),
    ("nature--vegetation", IN_FRONT),
    ("void--ego-vehicle", IN_FRONT),
    ("construction--flat--", GROUND),
    ("nature--terrain", GROUND),
    ("marking--", GROUND),
)
# What is drawn last wins where two outlines overlap: a cyclist over the road.
DRAW_ORDER = (OTHER, GROUND, BUILDING, CEILING, SKY, IN_FRONT)
# The masks are kept this wide; plenty for a lamp post at 2048 px.
MASK_WIDTH = 1024


def label_of(value: str) -> int:
    """The label of a Mapillary class (`LABELS`)."""
    return next((label for start, label in LABELS if value.startswith(start)), OTHER)


def _varint(data: bytes, i: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[i]
        i += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return value, i


def _fields(data: bytes):
    """A protobuf message's ``(field, value)``s; bytes for what has a length."""
    i = 0
    while i < len(data):
        key, i = _varint(data, i)
        number, kind = key >> 3, key & 7
        if kind == 0:
            value, i = _varint(data, i)
        elif kind == 2:
            n, i = _varint(data, i)
            value, i = data[i:i + n], i + n
        elif kind == 5:
            value, i = data[i:i + 4], i + 4
        elif kind == 1:
            value, i = data[i:i + 8], i + 8
        else:
            return
        yield number, value


def rings(tile: bytes) -> list[np.ndarray]:
    """The rings of a vector tile's polygons, as shares of its extent:
    0 at the photo's left and top, 1 at its right and bottom."""
    out: list[np.ndarray] = []
    for number, layer in _fields(tile):
        if number != 3:
            continue
        extent, features = 4096, []
        for key, value in _fields(layer):
            if key == 5:
                extent = value
            elif key == 2:
                features.append(value)
        for feature in features:
            for key, value in _fields(feature):
                if key != 4:
                    continue
                commands, i = [], 0
                while i < len(value):
                    v, i = _varint(value, i)
                    commands.append(v)
                x = y = k = 0
                ring: list[tuple[int, int]] = []
                while k < len(commands):
                    command, count = commands[k] & 7, commands[k] >> 3
                    k += 1
                    if command == 7:
                        if len(ring) >= 3:
                            out.append(np.asarray(ring, dtype=np.float64) / extent)
                        ring = []
                        continue
                    for _ in range(count):
                        dx, dy = commands[k], commands[k + 1]
                        k += 2
                        x += (dx >> 1) ^ -(dx & 1)
                        y += (dy >> 1) ^ -(dy & 1)
                        if command == 1 and ring:
                            if len(ring) >= 3:
                                out.append(np.asarray(ring, dtype=np.float64) / extent)
                            ring = []
                        ring.append((x, y))
                if len(ring) >= 3:
                    out.append(np.asarray(ring, dtype=np.float64) / extent)
    return out


def labels_from_detections(detections: list[dict], width: int, height: int) -> np.ndarray:
    """A photo's segmentation, ``{"value", "geometry"}`` as Mapillary sends
    it, as a (height, width) picture of labels."""
    from PIL import Image, ImageDraw

    picture = Image.new("L", (int(width), int(height)), OTHER)
    draw = ImageDraw.Draw(picture)
    shapes = []
    for detection in detections:
        try:
            tile = base64.b64decode(detection.get("geometry") or "")
        except (ValueError, TypeError):
            continue
        label = label_of(str(detection.get("value", "")))
        shapes += [(label, ring) for ring in rings(tile)]
    for label in DRAW_ORDER:
        for mine, ring in shapes:
            if mine == label:
                draw.polygon([(float(u) * width, float(v) * height) for u, v in ring], fill=label)
    return np.asarray(picture, dtype=np.uint8)


def mask_path(image_path) -> Path:
    """Where the mask of the photo in `image_path` is kept: beside it, by
    the photo's id, whatever size the photo was fetched at."""
    path = Path(image_path)
    return path.with_name(f"{path.stem.split('_')[0]}.mask.png")


def load_mask(image_path) -> np.ndarray | None:
    """The labels of the photo in `image_path`, or None without a mask."""
    from PIL import Image

    path = mask_path(image_path)
    if not path.is_file():
        return None
    with Image.open(path) as picture:
        return np.asarray(picture, dtype=np.uint8)


def download_masks(paths: dict[str, str], *, session, api_url: str, timeout: float = 60.0,
                   max_retries: int = 4) -> int:
    """Fetch and keep the masks of the photos in `paths` (``{mapillary id:
    image path}``) that have none yet. Returns how many were kept; a photo
    Mapillary has no segmentation for gets an empty mask, so it is not asked
    for again."""
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    from .http_util import ServiceError, get_with_retry

    wanted = {pid: path for pid, path in paths.items() if not mask_path(path).is_file()}

    def fetch(item) -> bool:
        pid, path = item
        try:
            response = get_with_retry(
                f"{api_url.rstrip('/')}/{pid}/detections",
                params={"fields": "value,geometry"},
                timeout=timeout, max_retries=max_retries, session=session,
                description="Mapillary segmentation",
            )
            detections = response.json().get("data") or []
        except (ServiceError, ValueError) as exc:
            LOG.debug("no segmentation for %s: %s", pid, exc)
            return False
        with Image.open(path) as image:
            width, height = image.size
        labels = labels_from_detections(detections, MASK_WIDTH, max(1, round(MASK_WIDTH * height / width)))
        Image.fromarray(labels).save(mask_path(path))
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        kept = sum(pool.map(fetch, wanted.items()))
    if wanted:
        LOG.info("segmentation: %d of %d photos' masks fetched", kept, len(wanted))
    return kept


__all__ = [
    "BUILDING",
    "CEILING",
    "GROUND",
    "IN_FRONT",
    "LABELS",
    "OTHER",
    "SKY",
    "download_masks",
    "label_of",
    "labels_from_detections",
    "load_mask",
    "mask_path",
    "rings",
]
