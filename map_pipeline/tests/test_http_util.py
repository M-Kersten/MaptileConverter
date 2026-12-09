"""Tests for src/http_util.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.geo import BBox, tile_edges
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


class TestOfflineBuilds(unittest.TestCase):
    """`--offline` builds from what an earlier run downloaded, or stops."""

    URL = "https://api.3dbag.nl/collections/pand/items"

    def setUp(self):
        import unittest.mock as mock

        from src import http_util

        self.http_util = http_util
        self.addCleanup(http_util.keep_downloads, None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.network = mock.patch.object(http_util.requests, "get").start()
        self.addCleanup(mock.patch.stopall)

    def _serve(self, body: bytes):
        import requests

        response = requests.Response()
        response.status_code = 200
        response._content = body
        self.network.return_value = response

    def test_a_download_is_kept_and_read_back_offline(self):
        http_util = self.http_util
        self._serve(b'{"features": [1, 2]}')
        http_util.keep_downloads(self.tmp)
        http_util.get_with_retry(self.URL, params={"limit": 2}, description="3DBAG page 0")

        self.network.reset_mock()
        http_util.keep_downloads(self.tmp, offline=True)
        response = http_util.get_with_retry(
            self.URL, params={"limit": 2}, description="3DBAG page 0"
        )
        self.assertEqual(response.json(), {"features": [1, 2]})
        self.network.assert_not_called()
        # Another page of the same service is another download, not this one.
        with self.assertRaises(SystemExit):
            http_util.get_with_retry(
                self.URL, params={"limit": 2, "offset": 2}, description="3DBAG page 0"
            )

    def test_a_missing_download_stops_the_build_and_names_the_file(self):
        """A stage that carries on without its download online must not
        offline: the model would quietly differ from the online one."""
        from src.elevation import ensure_dsm

        self.http_util.keep_downloads(self.tmp, offline=True)
        with self.assertRaises(SystemExit) as caught:
            ensure_dsm(
                BBox(136500, 455700, 136900, 456100),
                self.tmp,
                wcs_url="https://service.pdok.nl/rws/ahn/wcs/v1_0",
            )
        message = str(caught.exception)
        self.assertIn(str(self.tmp / "_downloads" / "AHN_WCS_GetCoverage"), message)
        self.assertIn("without --offline", message)
        self.network.assert_not_called()

    def test_offline_never_asks_whether_a_service_answers(self):
        """Offline, the 3DBAG probe must not send the buildings to the tiles,
        whose downloads an online run through the API never kept."""
        self.http_util.keep_downloads(self.tmp, offline=True)
        ok, _ = self.http_util.check_reachable(self.URL)
        self.assertTrue(ok)
        self.network.assert_not_called()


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
