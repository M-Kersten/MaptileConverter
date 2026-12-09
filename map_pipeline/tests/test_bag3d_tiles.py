"""Tests of src/bag3d_tiles.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path


class TestBag3dTiles(unittest.TestCase):
    """The way round an api.3dbag.nl outage."""

    def test_a_tile_id_becomes_its_path(self):
        from src.bag3d_tiles import tile_url

        self.assertEqual(
            tile_url(
                "10/490/596",
                base_url="https://data.3dbag.nl/{version}/tiles",
                version="v20250903",
            ),
            "https://data.3dbag.nl/v20250903/tiles/10/490/596/"
            "10-490-596.city.json.gz",
        )

    def test_a_malformed_tile_id_is_refused(self):
        from src.bag3d_tiles import tile_url

        with self.assertRaises(ValueError):
            tile_url("10/490", base_url="x/{version}", version="v1")

    def test_the_cache_is_shared_between_areas(self):
        """The point of it: one build warms the cache for the next."""
        from src.bag3d_tiles import cache_dir_for

        dom = cache_dir_for(Path("work/utrecht_dom"), "v20250903")
        cs = cache_dir_for(Path("work/utrecht_cs"), "v20250903")
        self.assertEqual(dom, cs)
        self.assertEqual(dom.name, "v20250903")

    def test_versions_do_not_share_a_cache(self):
        from src.bag3d_tiles import cache_dir_for

        self.assertNotEqual(
            cache_dir_for(Path("work/a"), "v20250903"),
            cache_dir_for(Path("work/a"), "v20241216"),
        )

    def test_buildings_outside_the_bbox_are_skipped_on_their_extent(self):
        """A tile covers far more than the bbox; parsing it all is the cost."""
        from src.bag3d_tiles import _extent_misses
        from src.geo import BBox

        bbox = BBox(136000, 455000, 137000, 456000)
        inside = [136400, 455400, 0.0, 136420, 455430, 12.0]
        overlapping = [136990, 455400, 0.0, 137400, 455430, 12.0]
        east = [137200, 455400, 0.0, 137300, 455430, 12.0]
        south = [136400, 454000, 0.0, 136420, 454500, 12.0]
        self.assertFalse(_extent_misses(inside, bbox))
        self.assertFalse(_extent_misses(overlapping, bbox))
        self.assertTrue(_extent_misses(east, bbox))
        self.assertTrue(_extent_misses(south, bbox))
        # No extent means it cannot be ruled out, so it has to be parsed.
        self.assertFalse(_extent_misses(None, bbox))

    def test_an_unknown_source_name_is_refused(self):
        from src.buildings import fetch_buildings
        from src.geo import BBox

        with self.assertRaises(ValueError) as caught:
            fetch_buildings(
                BBox(136000, 455000, 137000, 456000),
                buildings_cfg={"lod": "2.2", "sources": ["api", "smoke-signal"]},
            )
        self.assertIn("smoke-signal", str(caught.exception))

    def test_the_default_order_tries_the_api_then_the_tiles(self):
        from src.config import DEFAULTS

        self.assertEqual(DEFAULTS["buildings"]["sources"], ["api", "tiles"])

    def test_the_shared_vertex_array_is_used_as_given(self):
        """Decoding a tile's vertices once per building costs more than the
        download, so _extract_feature has to accept them pre-decoded."""
        import inspect

        from src.buildings import _extract_feature

        self.assertIn("vertices", inspect.signature(_extract_feature).parameters)

    def test_a_tile_reads_whether_or_not_it_arrived_gzipped(self):
        """data.3dbag.nl sends tiles with Content-Encoding: gzip, so requests
        unpacks them and the cache holds plain JSON under the .gz name. Read
        offline, from the caches alone."""
        import gzip
        import json

        from src import bgt, http_util
        from src.bag3d_tiles import cache_dir_for, fetch_buildings_from_tiles
        from src.geo import BBox

        tile = {
            "transform": {"scale": [1.0, 1.0, 1.0], "translate": [136400.0, 455400.0, 0.0]},
            "vertices": [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
                         [0, 0, 6], [10, 0, 6], [10, 10, 6], [0, 10, 6]],
            "CityObjects": {"b1": {
                "type": "Building",
                "geographicalExtent": [136400, 455400, 0, 136410, 455410, 6],
                "geometry": [{
                    "type": "MultiSurface", "lod": "2.2",
                    "boundaries": [[[4, 5, 6, 7]], [[0, 1, 5, 4]]],
                    "semantics": {
                        "surfaces": [{"type": "RoofSurface"}, {"type": "WallSurface"}],
                        "values": [0, 1],
                    },
                }],
            }},
        }
        payload = json.dumps(tile).encode()
        bbox = BBox(136000, 455000, 137000, 456000)
        self.addCleanup(bgt.use_cache, None)
        self.addCleanup(setattr, http_util, "OFFLINE", False)
        triangles = []
        for data in (payload, gzip.compress(payload)):
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp) / "area"
                bgt.use_cache(work)
                http_util.OFFLINE = False
                bgt.cached("3dbag_tiles_v1", bbox, lambda: ["10/490/596"])
                path = cache_dir_for(work, "v1") / "10-490-596.city.json.gz"
                path.parent.mkdir(parents=True)
                path.write_bytes(data)
                http_util.OFFLINE = True
                result = fetch_buildings_from_tiles(bbox, work, version="v1")
                triangles.append([b.n_triangles for b in result.buildings])
        self.assertEqual(triangles, [[4], [4]])
