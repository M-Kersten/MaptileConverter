"""Tests for the live services: PDOK and 3DBAG, over the network.

Skipped when TERREINLAB_OFFLINE is set.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.geo import BBox
from tests.helpers import RUN_NETWORK

# Photographs whose catalogue size is not what they show, and the size their
# courses measure (src/materials.py says how).
MEASURED_SIZE_M = {"brick_wall_001": 1.0, "brick_wall_003": 1.05}


@unittest.skipUnless(RUN_NETWORK, "network tests disabled with TERREINLAB_OFFLINE")
class TestLiveServices(unittest.TestCase):
    """Checks against the real services, for the assumptions that can drift."""

    def test_wms_layer_title_resolves_to_name(self):
        from src.config import DEFAULTS
        from src.imagery import resolve_layer_name

        name, title = resolve_layer_name(
            DEFAULTS["aerial"]["wms_url"], "Luchtfoto Actueel Ortho 8cm RGB"
        )
        self.assertEqual(name, "Actueel_orthoHR")
        self.assertEqual(title, "Luchtfoto Actueel Ortho 8cm RGB")

    def test_ahn_still_offers_the_expected_coverages(self):
        from src.config import DEFAULTS
        from src.elevation import discover_coverages

        coverages = discover_coverages(DEFAULTS["terrain"]["wcs_url"])
        self.assertIn("dtm_05m", coverages)
        self.assertIn("dsm_05m", coverages)

    def test_wmts_fallback_produces_a_usable_image(self):
        """The fallback only runs when WMS fails, so exercise it directly."""
        from PIL import Image

        from src.config import DEFAULTS
        from src.imagery import fetch_aerial_wmts

        bbox = BBox(136200, 455200, 136500, 455500)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "wmts.png"
            fetch_aerial_wmts(
                bbox,
                out,
                layer_name="Actueel_orthoHR",
                size_px=512,
                wmts_url=DEFAULTS["aerial"]["wmts_url"],
            )
            with Image.open(out) as image:
                self.assertEqual(image.size, (512, 512))
                self.assertGreater(np.asarray(image.convert("RGB")).std(), 5.0)

    def test_3dbag_pages_decode_with_their_own_transform(self):
        """Each page carries its own quantisation grid, and it does differ."""
        from src.buildings import iter_api_pages
        from src.config import DEFAULTS

        cfg = DEFAULTS["buildings"]
        translates = []
        for index, page in enumerate(
            iter_api_pages(
                BBox(136000, 455000, 136100, 455100),
                api_url=cfg["api_url"],
                page_limit=2,
                max_pages=4,
            )
        ):
            translates.append(tuple(page["metadata"]["transform"]["translate"]))
            if index >= 2:
                break

        self.assertGreater(len(translates), 1)
        self.assertGreater(
            len(set(translates)),
            1,
            "pages shared a transform; merging raw pages would be safe, but the "
            "pipeline no longer assumes that",
        )

    def test_every_texture_of_the_material_table_is_on_poly_haven_at_its_size(self):
        """The table keeps each photograph's real size so a run never needs the
        catalogue; this is where a slug that moved, or a size that was misread,
        shows."""
        from src.http_util import get_with_retry
        from src.materials import ROWS
        from src.polyhaven import API, DRAWN_PREFIX

        catalogue = get_with_retry(f"{API}/assets?t=textures", timeout=60).json()
        for row in ROWS:
            if not row.texture or row.texture.startswith(DRAWN_PREFIX):
                continue
            with self.subTest(material=row.name, texture=row.texture):
                self.assertIn(row.texture, catalogue)
                if row.texture in MEASURED_SIZE_M:
                    # The catalogue's size is not the photograph's: measured.
                    self.assertEqual(row.size_m, MEASURED_SIZE_M[row.texture])
                    continue
                width_mm = float(catalogue[row.texture]["dimensions"][0])
                self.assertAlmostEqual(row.size_m, width_mm / 1000.0, delta=0.01 * row.size_m)
