"""Tests of src/http_util.py and the offline switch it holds for every stage."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.geo import tile_edges
from src.http_util import extract_service_exception, looks_like_xml


class TestImagery(unittest.TestCase):
    def test_tiles_cover_every_pixel_exactly_once(self):
        for total, cap in ((4096, 2000), (8192, 2000), (1000, 2000), (2500, 2500)):
            spans = tile_edges(total, cap)
            self.assertEqual(spans[0][0], 0)
            self.assertEqual(spans[-1][1], total)
            for a, b in zip(spans, spans[1:]):
                self.assertEqual(a[1], b[0])
            self.assertTrue(all(end - start <= cap for start, end in spans))

    def test_service_exception_is_recognised(self):
        payload = (
            b'<?xml version="1.0"?>\n<ServiceExceptionReport version="1.3.0">'
            b"<ServiceException>image size too large</ServiceException>"
            b"</ServiceExceptionReport>"
        )
        self.assertTrue(looks_like_xml(payload))
        self.assertEqual(extract_service_exception(payload), "image size too large")

    def test_jpeg_is_not_mistaken_for_xml(self):
        self.assertFalse(looks_like_xml(b"\xff\xd8\xff\xe0\x00\x10JFIF"))


class TestServiceFailures(unittest.TestCase):
    """A dead service should be cheap to discover and obvious to read."""

    def test_connect_is_bounded_separately_from_read(self):
        """One shared timeout makes a dead host cost the whole read budget."""
        from src.http_util import CONNECT_TIMEOUT_S

        self.assertLessEqual(CONNECT_TIMEOUT_S, 15.0)
        # At the configured 180 s read budget, four attempts against a host
        # that is not listening must not run into the minutes.
        worst_case = 4 * CONNECT_TIMEOUT_S + (2 + 4 + 8)
        self.assertLess(worst_case, 60.0)

    def test_unreachable_is_told_apart_from_a_refusal(self):
        import requests

        from src.http_util import is_unreachable

        self.assertTrue(is_unreachable(requests.ConnectionError("boom")))
        self.assertTrue(is_unreachable(requests.ConnectTimeout("boom")))
        # A refusal reached a server, so it is a different kind of problem.
        self.assertFalse(is_unreachable(requests.HTTPError("400")))
        self.assertFalse(is_unreachable(ValueError("nope")))

    def test_error_text_is_readable(self):
        from src.http_util import short_error

        raw = (
            "HTTPSConnectionPool(host='api.3dbag.nl', port=443): Max retries "
            "exceeded with url: /collections/pand/items (Caused by "
            "ConnectTimeoutError(<HTTPSConnection object at 0x10a41c690>, "
            "'Connection to api.3dbag.nl timed out. (connect timeout=180.0)'))"
        )
        self.assertEqual(short_error(Exception(raw)), "connection timed out")
        self.assertEqual(
            short_error(Exception("HTTPSConnectionPool(...): Read timed out.")),
            "connected, but the server never replied",
        )
        self.assertEqual(
            short_error(Exception("Connection reset by peer")),
            "connection reset by the server",
        )
        # Anything unrecognised still comes through, just bounded.
        self.assertLess(len(short_error(Exception("x" * 500))), 165)

    def test_host_is_extracted_for_the_message(self):
        from src.http_util import host_of

        self.assertEqual(host_of("https://api.3dbag.nl/collections/pand"), "api.3dbag.nl")

    def test_preflight_reports_every_service_that_is_down(self):
        from src import http_util

        original = http_util.check_reachable
        try:
            http_util.check_reachable = lambda url, timeout=8.0: (
                ("3dbag" not in url), "connection timed out"
            )
            down = http_util.preflight(
                {
                    "buildings (3DBAG)": "https://api.3dbag.nl/collections/pand/items",
                    "AHN terrain (PDOK)": "https://service.pdok.nl/rws/ahn/wcs/v1_0",
                }
            )
        finally:
            http_util.check_reachable = original

        self.assertEqual(len(down), 1)
        self.assertIn("api.3dbag.nl", down[0])
        self.assertIn("buildings (3DBAG)", down[0])


class TestOffline(unittest.TestCase):
    """--offline builds from what earlier runs left and stops at the first gap."""

    def setUp(self):
        from src import http_util

        http_util.OFFLINE = True
        self.addCleanup(setattr, http_util, "OFFLINE", False)

    def test_nothing_is_requested(self):
        from src.http_util import check_reachable, get_with_retry

        with self.assertRaises(SystemExit) as caught:
            get_with_retry("https://api.pdok.nl/x", description="BGT page 0")
        self.assertIn("api.pdok.nl", str(caught.exception))
        self.assertEqual(
            check_reachable("https://api.3dbag.nl/collections/pand"), (False, "offline")
        )

    def test_a_kept_answer_is_read_and_a_missing_one_named(self):
        from src import bgt, http_util
        from src.geo import BBox

        bbox = BBox(136500, 455700, 136900, 456100)
        with tempfile.TemporaryDirectory() as tmp:
            bgt.use_cache(Path(tmp))
            self.addCleanup(bgt.use_cache, None)
            with self.assertRaises(SystemExit) as caught:
                bgt.cached("wegdeel", bbox, lambda: self.fail("fetched offline"))
            self.assertIn(str(bgt.cache_path("wegdeel", bbox)), str(caught.exception))

            http_util.OFFLINE = False
            bgt.cached("wegdeel", bbox, lambda: {"features": [1]})
            http_util.OFFLINE = True
            self.assertEqual(
                bgt.cached("wegdeel", bbox, lambda: self.fail("fetched offline")),
                {"features": [1]},
            )

    def test_a_raster_is_used_as_it_is_or_named(self):
        from src.elevation import fetch_dtm_geotiff
        from src.geo import BBox

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ahn_dtm.tif"

            def fetch():
                return fetch_dtm_geotiff(
                    BBox(0, 0, 10, 10), path, wcs_url="https://service.pdok.nl/x"
                )

            with self.assertRaises(SystemExit) as caught:
                fetch()
            self.assertIn(str(path), str(caught.exception))
            path.write_bytes(b"kept")
            self.assertEqual(fetch(), path)
            self.assertEqual(path.read_bytes(), b"kept")

    def test_the_aerial_is_used_as_an_earlier_run_fetched_it(self):
        from src.geo import BBox
        from src.imagery import build_aerial, write_world_file

        bbox = BBox(0, 0, 10, 10)
        cfg = {"size_px": 4, "timeout_s": 1, "max_retries": 1, "layer": "Actueel"}
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with self.assertRaises(SystemExit) as caught:
                build_aerial(bbox, work, aerial_cfg=cfg)
            self.assertIn("aerial.png", str(caught.exception))
            (work / "aerial.png").write_bytes(b"photo")
            write_world_file(work / "aerial.png", bbox, 4)
            result = build_aerial(bbox, work, aerial_cfg=cfg)
            self.assertEqual((work / "aerial.png").read_bytes(), b"photo")
            self.assertEqual((result.layer_title, result.source), ("Actueel", "kept"))
            # Kept for another size or another area, it is not this run's photo.
            with self.assertRaises(SystemExit):
                build_aerial(bbox, work, aerial_cfg={**cfg, "size_px": 8})
            with self.assertRaises(SystemExit):
                build_aerial(BBox(10, 0, 20, 10), work, aerial_cfg=cfg)

    def test_a_missing_tile_is_named(self):
        from src.bag3d_tiles import ensure_tile

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as caught:
                ensure_tile("10/490/596", Path(tmp))
        self.assertIn("10-490-596.city.json.gz", str(caught.exception))


class TestServiceExceptionDetail(unittest.TestCase):
    """The reason a request was refused must survive into the error."""

    def test_the_ogc_exception_text_is_not_cut_off_by_the_xml_preamble(self):
        from src.http_util import extract_service_exception, looks_like_xml

        # The body the AHN WCS actually returned, preamble and all.
        body = (
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            b'<ows:ExceptionReport xmlns:ows="http://www.opengis.net/ows/2.0" '
            b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" version="2.0.1" '
            b'xml:lang="en-US" xsi:schemaLocation="http://www.opengis.net/ows/2.0 '
            b'http://schemas.opengis.net/ows/2.0/owsExceptionReport.xsd">\n'
            b'  <ows:Exception exceptionCode="InvalidParameterValue" locator="size">\n'
            b"    <ows:ExceptionText>msWCSGetCoverage20(): WCS server error. "
            b"Raster size out of range, width and height of resulting coverage "
            b"must be no more than MAXSIZE=4000.</ows:ExceptionText>\n"
            b"  </ows:Exception>\n</ows:ExceptionReport>\n"
        )
        self.assertTrue(looks_like_xml(body))

        # Truncating the body at 400 characters stopped at "msWCS", which is
        # what hid the limit.
        self.assertNotIn("MAXSIZE", body.decode()[:400])

        detail = extract_service_exception(body)
        self.assertIn("MAXSIZE=4000", detail)
