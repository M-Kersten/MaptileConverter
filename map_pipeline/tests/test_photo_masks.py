"""Tests for src/photo_masks.py: Mapillary's segmentation of a photo, read
from its vector tiles into a picture of what each pixel shows."""

import base64
import unittest

import numpy as np


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _field(number: int, payload: bytes) -> bytes:
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _zigzag(v: int) -> int:
    return (v << 1) ^ (v >> 31)


def _tile(ring, extent=4096) -> str:
    """One polygon as Mapillary sends a detection: a vector tile, base64."""
    commands, x, y = [1 << 3 | 1], 0, 0
    commands += [_zigzag(ring[0][0] - x), _zigzag(ring[0][1] - y)]
    x, y = ring[0]
    commands.append(len(ring) - 1 << 3 | 2)
    for px, py in ring[1:]:
        commands += [_zigzag(px - x), _zigzag(py - y)]
        x, y = px, py
    commands.append(1 << 3 | 7)
    geometry = b"".join(_varint(c) for c in commands)
    feature = _varint(3 << 3) + _varint(3) + _field(4, geometry)
    layer = _field(1, b"mpy-or") + _field(2, feature) + _varint(5 << 3) + _varint(extent)
    return base64.b64encode(_field(3, layer)).decode()


class TestMasks(unittest.TestCase):
    def test_a_detection_is_drawn_where_it_is_in_the_photo(self):
        """A cyclist over the photo's top-left quarter."""
        from src.photo_masks import IN_FRONT, labels_from_detections

        detections = [{"value": "human--rider--bicyclist",
                       "geometry": _tile([(0, 0), (2048, 0), (2048, 2048), (0, 2048)])}]
        labels = labels_from_detections(detections, 16, 8)
        self.assertEqual(labels.shape, (8, 16))
        self.assertTrue((labels[:3, :7] == IN_FRONT).all())
        self.assertTrue((labels[5:, :] != IN_FRONT).all())
        self.assertTrue((labels[:, 9:] != IN_FRONT).all())

    def test_what_stands_in_front_of_a_wall_and_what_hangs_on_it(self):
        from src.photo_masks import BUILDING, IN_FRONT, SKY, label_of

        for value in ("human--person--individual", "object--vehicle--car", "object--support--pole",
                      "object--street-light", "nature--vegetation", "object--traffic-sign--front",
                      "construction--barrier--fence", "object--bike-rack"):
            self.assertEqual(label_of(value), IN_FRONT, value)
        self.assertEqual(label_of("construction--structure--building"), BUILDING)
        self.assertEqual(label_of("nature--sky"), SKY)
        # A shop's sign is on its wall, part of what the wall looks like.
        self.assertNotEqual(label_of("object--sign--store"), IN_FRONT)
        self.assertNotEqual(label_of("void--unlabeled"), IN_FRONT)


if __name__ == "__main__":
    unittest.main()
