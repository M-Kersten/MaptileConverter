"""Tests for src/sources.py."""

import unittest


class TestSourceRegistry(unittest.TestCase):
    """One registry drives the preflight and the UI's source picker."""

    def setUp(self):
        import copy

        from src.config import DEFAULTS

        self.config = copy.deepcopy(DEFAULTS)

    def test_structural_sources_cannot_be_turned_off(self):
        from src.sources import SOURCES, apply_selection, enabled_sources

        required = {s.id for s in SOURCES if s.required}
        self.assertEqual(required, {"terrain", "aerial", "buildings"})

        # Selecting nothing still leaves the three a model cannot do without.
        apply_selection(self.config, set())
        self.assertEqual(
            {s.id for s in enabled_sources(self.config)}, required
        )

    def test_selection_flips_the_matching_config_keys(self):
        from src.sources import apply_selection, enabled_sources

        apply_selection(self.config, {"trees", "water"})
        self.assertTrue(self.config["trees"]["enabled"])
        self.assertTrue(self.config["surfaces"]["water"])
        self.assertFalse(self.config["surfaces"]["land_cover"])
        self.assertFalse(self.config["furniture"]["enabled"])
        self.assertFalse(self.config["usage"]["enabled"])

        self.assertEqual(
            {s.id for s in enabled_sources(self.config)},
            {"terrain", "aerial", "buildings", "trees", "water"},
        )

    def test_shared_hosts_are_probed_once(self):
        """Eight BGT layers behind one host must not look like eight outages."""
        from src.sources import health_targets

        targets = health_targets(self.config)
        bgt = [ids for url, ids in targets.items() if "bgt" in url]
        self.assertEqual(len(bgt), 1)
        self.assertEqual(
            set(bgt[0].split(",")),
            {"trees", "water", "land_cover", "furniture", "barriers",
             "rails", "structures", "signals", "covers",
             # NDW's fallback is the BGT's own sign posts.
             "signs"},
        )

    def test_disabled_sources_are_not_checked(self):
        from src.sources import apply_selection, enabled_sources, health_targets

        apply_selection(self.config, set())
        targets = health_targets(self.config, enabled_sources(self.config))
        joined = " ".join(targets)
        self.assertNotIn("/bgt/", joined)
        # "bag" is a substring of "3dbag", so match the BAG service path.
        self.assertNotIn("/lv/bag/", joined)
        self.assertIn("api.3dbag.nl", joined)
        # Terrain, aerial, and both of the buildings services.
        self.assertIn("data.3dbag.nl", joined)
        self.assertEqual(len(targets), 4)

    def test_the_3dbag_api_being_down_does_not_block_a_run(self):
        """It is the outage the fallback exists for, so it must not abort."""
        from src.sources import BY_ID, down_sources

        buildings = BY_ID["buildings"]
        api, tiles = buildings.probes(self.config)
        blocked = down_sources(self.config, {api: False, tiles: True}, [buildings])
        self.assertEqual(blocked, [])

    def test_both_3dbag_services_down_does_block(self):
        from src.sources import BY_ID, down_sources

        buildings = BY_ID["buildings"]
        api, tiles = buildings.probes(self.config)
        blocked = down_sources(self.config, {api: False, tiles: False}, [buildings])
        self.assertEqual([s.id for s in blocked], ["buildings"])

    def test_a_source_with_one_service_still_blocks_on_it(self):
        from src.sources import BY_ID, down_sources

        terrain = BY_ID["terrain"]
        self.assertEqual(len(terrain.probes(self.config)), 1)
        blocked = down_sources(
            self.config, {terrain.probes(self.config)[0]: False}, [terrain]
        )
        self.assertEqual([s.id for s in blocked], ["terrain"])

    def test_every_source_can_name_its_service(self):
        from src.sources import SOURCES

        for source in SOURCES:
            self.assertTrue(
                source.url(self.config).startswith("http"),
                f"{source.id} has no service URL",
            )
            self.assertTrue(
                source.probe(self.config).startswith("http"),
                f"{source.id} has nothing to probe",
            )
            self.assertTrue(source.contributes, f"{source.id} says nothing")

    def test_reachability_does_not_ask_for_the_whole_national_dataset(self):
        """A feature endpoint with no bbox enumerates the country.

        3DBAG takes fourteen seconds to answer that and the probe gives up
        after six, so the check reported an outage on a service that was up.
        """
        from src.sources import BY_ID, health_targets

        buildings = BY_ID["buildings"]
        self.assertTrue(buildings.url(self.config).endswith("/items"))
        self.assertFalse(buildings.probe(self.config).endswith("/items"))

        self.assertIn(buildings.probe(self.config), health_targets(self.config))
