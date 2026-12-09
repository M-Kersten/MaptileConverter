"""Tests for src/facade.py."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config import load_config
from src.facade import STYLES, render_facade_tile, style_for_height
from tests.helpers import REPO_ROOT


class TestEraStyles(unittest.TestCase):
    def test_build_year_picks_the_era(self):
        from src.facade import STYLES, style_for_building

        n = len(STYLES)
        self.assertEqual(style_for_building(12.0, 1890, n), 0)   # historic
        self.assertEqual(style_for_building(12.0, 1935, n), 1)   # interbellum
        self.assertEqual(style_for_building(12.0, 1960, n), 2)   # postwar
        self.assertEqual(style_for_building(12.0, 1985, n), 3)   # modern
        self.assertEqual(style_for_building(12.0, 2015, n), 4)   # contemporary

    def test_same_height_different_era_gives_different_styles(self):
        from src.facade import STYLES, style_for_building

        n = len(STYLES)
        self.assertNotEqual(
            style_for_building(20.0, 1890, n), style_for_building(20.0, 2015, n)
        )

    def test_missing_year_falls_back_to_height(self):
        from src.facade import STYLES, style_for_building

        n = len(STYLES)
        self.assertEqual(style_for_building(4.0, None, n), 0)
        self.assertGreater(style_for_building(40.0, None, n), 0)

    def test_single_variant_collapses_to_one_style(self):
        from src.facade import style_for_building

        self.assertEqual(style_for_building(40.0, 2015, 1), 0)


class TestFacadeLooks(unittest.TestCase):
    """A street is not one house drawn twelve times, and it was.

    Era decides the character of a facade and that part was right -- build year
    predicts a wall far better than height does. But era also decided the
    pixels, so every building of an age shared one texture and a terrace came
    out identical along its whole length. Each era now has several looks, and a
    building picks one from its own BAG identifier.
    """

    @staticmethod
    def _distinct(styles):
        """How many of these differ in something other than their name."""
        import dataclasses

        seen = set()
        for style in styles:
            fields = dataclasses.asdict(style)
            fields.pop("name")
            fields.pop("base_name")
            seen.add(tuple(sorted((k, str(v)) for k, v in fields.items())))
        return len(seen)

    def test_one_look_is_the_era_untouched(self):
        """`looks_per_era: 1` has to give exactly what it gave before any of
        this existed, or every area built so far changes under its owner."""
        from src.facade import STYLES, looks_for_style

        for style in STYLES:
            looks = looks_for_style(style, 1)
            self.assertEqual(len(looks), 1)
            self.assertIs(looks[0], style)

    def test_look_zero_is_always_the_era_itself(self):
        from src.facade import STYLES, looks_for_style

        for style in STYLES:
            self.assertIs(looks_for_style(style, 5)[0], style)

    def test_the_looks_of_one_era_differ(self):
        """Not just in name: a texture is generated per look, so two looks
        that agree on every field are two copies of one image."""
        from src.facade import STYLES, looks_for_style

        for style in STYLES:
            looks = looks_for_style(style, 3)
            self.assertEqual(
                self._distinct(looks), 3,
                f"the three {style.name} looks are not three looks",
            )

    def test_every_field_meant_to_vary_actually_varies(self):
        """Recolouring alone does not break up a terrace: the window rhythm is
        what the eye reads as "the same house again". Each field is checked on
        its own, because a tuple of three only has to differ in one of them --
        freezing any two of these passed a combined check.
        """
        from src.facade import STYLES, looks_for_style

        for field in ("wall_rgb", "trim_rgb", "windows_across",
                      "window_width_frac", "window_height_frac", "sill_frac",
                      "tile_width_m"):
            for style in STYLES:
                looks = looks_for_style(style, 4)
                seen = {
                    getattr(s, field) if not isinstance(getattr(s, field), float)
                    else round(getattr(s, field), 6)
                    for s in looks
                }
                self.assertGreater(
                    len(seen), 1,
                    f"all four {style.name} looks share one {field}: {seen}",
                )

    def test_a_look_is_not_one_change_away_from_its_neighbour(self):
        """Three cycles of different lengths -- walls 4, trims 2 or 3,
        geometry 3 -- so consecutive looks differ in more than one thing."""
        from src.facade import STYLES, looks_for_style

        for style in STYLES:
            looks = looks_for_style(style, 4)
            for a, b in zip(looks, looks[1:]):
                changed = sum((
                    a.wall_rgb != b.wall_rgb,
                    a.trim_rgb != b.trim_rgb,
                    (a.windows_across, a.tile_width_m)
                    != (b.windows_across, b.tile_width_m),
                ))
                self.assertGreaterEqual(
                    changed, 2,
                    f"{a.name} and {b.name} differ in only {changed} of "
                    f"wall, trim and layout",
                )

    def test_nothing_repeats_before_the_palette_runs_out(self):
        """Four wall colours against a three-entry geometry table gives
        twelve. A four-entry table would turn over in step with the colours
        and look 4 would be look 0 in a different window frame."""
        from src.facade import MAX_LOOKS_PER_ERA, STYLES, looks_for_style

        self.assertEqual(MAX_LOOKS_PER_ERA, 12)
        for style in STYLES:
            looks = looks_for_style(style, MAX_LOOKS_PER_ERA)
            self.assertEqual(
                self._distinct(looks), MAX_LOOKS_PER_ERA,
                f"{style.name} runs out of looks before {MAX_LOOKS_PER_ERA}",
            )

    def test_every_era_carries_enough_colours_to_fill_them(self):
        from src.facade import STYLES

        for style in STYLES:
            self.assertGreaterEqual(
                len(style.wall_alternates), 3,
                f"{style.name} has no alternative wall colours",
            )
            self.assertGreaterEqual(
                len(style.trim_alternates), 1,
                f"{style.name} has no alternative trim colours",
            )

    def test_the_slot_layout_holds(self):
        """Blender addresses a style by index, so the layout is a contract:
        era * looks + look, then the two specials. An extra look must not move
        an era, and an extra era must not move the specials."""
        from src.facade import SPECIAL_ORDER, style_for_archetype, wall_styles

        ARCH_INDUSTRIAL, ARCH_MONUMENTAL = 4, 5
        for variants in (1, 3, 5):
            for looks in (1, 2, 4):
                styles = wall_styles(variants, looks)
                self.assertEqual(len(styles), variants * looks + len(SPECIAL_ORDER))
                monumental = style_for_archetype(
                    ARCH_MONUMENTAL, variants, looks
                )
                industrial = style_for_archetype(
                    ARCH_INDUSTRIAL, variants, looks
                )
                self.assertEqual(styles[monumental].name, "monumental")
                self.assertEqual(styles[industrial].name, "industrial")
                self.assertIsNone(style_for_archetype(0, variants, looks))

    def test_the_old_two_argument_calls_still_work(self):
        """Both functions are called with one argument elsewhere, and a
        default of one look is what keeps that meaning the same thing."""
        from src.facade import SPECIAL_ORDER, style_for_archetype, wall_styles

        self.assertEqual(len(wall_styles(5)), 5 + len(SPECIAL_ORDER))
        self.assertEqual(style_for_archetype(5, 5), 5)
        self.assertEqual(style_for_archetype(4, 5), 6)

    def test_a_building_keeps_its_look(self):
        """From the identifier, not a counter, so re-running an area or
        fetching it in another order does not reshuffle the street."""
        from src.facade import look_for_building

        identifier = "NL.IMBAG.Pand.0362100012345678"
        first = look_for_building(identifier, 3)
        for _ in range(5):
            self.assertEqual(look_for_building(identifier, 3), first)

    def test_the_look_survives_a_fresh_process(self):
        """`hash()` is salted per process, so a style index built with it
        would differ between two runs of the same pipeline -- and the textures
        are generated once and referred to by index."""
        import subprocess

        code = (
            "import sys; sys.path.insert(0, '.');"
            "from src.facade import look_for_building;"
            "print([look_for_building(f'NL.IMBAG.Pand.{n}', 3) for n in range(12)])"
        )
        runs = {
            subprocess.run(
                [sys.executable, "-c", code], cwd=REPO_ROOT,
                capture_output=True, text=True, check=True,
                env={**os.environ, "PYTHONHASHSEED": seed},
            ).stdout.strip()
            for seed in ("0", "1", "random")
        }
        self.assertEqual(
            len(runs), 1, f"the look depends on the hash seed: {runs}"
        )

    def test_a_terrace_does_not_all_get_the_same_look(self):
        """The whole point. Twelve neighbours of one era, twelve identifiers
        a digit apart."""
        from src.facade import look_for_building

        ids = [f"NL.IMBAG.Pand.03621000{n:06d}" for n in range(12)]
        looks = [look_for_building(i, 3) for i in ids]
        self.assertGreater(
            len(set(looks)), 1, f"a whole terrace took one look: {looks}"
        )

    def test_the_looks_are_used_about_evenly(self):
        """A hash that piles 90% of buildings onto one look has broken up
        nothing. Not a uniformity proof -- just a check that it is not
        lopsided."""
        from src.facade import look_for_building

        for n_looks in (2, 3, 5):
            counts = [0] * n_looks
            for n in range(3000):
                counts[look_for_building(f"NL.IMBAG.Pand.{n}", n_looks)] += 1
            share = min(counts) / 3000.0
            self.assertGreater(
                share, 0.5 / n_looks,
                f"with {n_looks} looks the rarest got {share:.1%}: {counts}",
            )

    def test_one_look_means_slot_zero(self):
        from src.facade import look_for_building

        for identifier in ("NL.IMBAG.Pand.1", "NL.IMBAG.Pand.2", None, ""):
            self.assertEqual(look_for_building(identifier, 1), 0)

    def test_a_building_with_no_identifier_still_gets_one(self):
        """3DBAG supplies an identifier for everything in practice, but a
        missing one must not put every nameless building on look 0."""
        from src.facade import look_for_building

        self.assertEqual(look_for_building(None, 3, fallback=4), 1)
        self.assertEqual(look_for_building("", 3, fallback=5), 2)

    def test_every_look_resolves_to_its_era_photograph(self):
        """The photographed wall surface is keyed by style, and a look is a
        new style name. Before `family` existed, `historic_1` found no
        photograph and fell back to drawn brick -- so one house in three had
        real grain and its neighbours did not."""
        from src.facade import GROUND_STYLES, wall_styles
        from src.textures import DRAWN_STYLES, STYLE_MATERIALS

        for style in list(wall_styles(5, 4)) + list(GROUND_STYLES):
            if style.family in DRAWN_STYLES:
                continue  # planks and glass are drawn, not photographed
            self.assertIn(
                style.family, STYLE_MATERIALS,
                f"{style.name} resolves to {style.family!r}, which has no "
                f"photographed wall",
            )

    def test_the_texture_loader_resolves_a_look_to_its_era(self):
        """The map having the right keys is not the same as `wall_base` using
        them. It asks by style, and a look is a new style name -- checking the
        map alone left that unexercised."""
        import tempfile

        from src.facade import STYLES, looks_for_style
        from src.materials import material
        from src.polyhaven import TextureUnavailable
        from src.textures import STYLE_MATERIALS, wall_base

        reached = []

        def fake_photograph(slug, work_dir, *, timeout_s=60.0):
            reached.append(slug)
            raise TextureUnavailable("stopped before the network")

        import src.textures as textures_module

        real = textures_module.photograph
        textures_module.photograph = fake_photograph
        try:
            with tempfile.TemporaryDirectory() as tmp:
                for look in looks_for_style(STYLES[0], 4):
                    reached.clear()
                    with self.assertRaises(TextureUnavailable):
                        wall_base(
                            look, 64, Path(tmp),
                            tile_width_m=look.tile_width_m, tile_height_m=3.0,
                        )
                    # It got as far as asking for the era's photograph, rather
                    # than giving up because "historic_1" is not in the map.
                    self.assertEqual(
                        reached, [material(STYLE_MATERIALS["historic"]).texture],
                        f"{look.name} asked for {reached} instead of its "
                        f"era's brick",
                    )
        finally:
            textures_module.photograph = real

    def test_a_look_borrows_its_era_brick(self):
        from src.facade import STYLES, looks_for_style

        for style in STYLES:
            for look in looks_for_style(style, 4)[1:]:
                self.assertEqual(look.family, style.name)
                self.assertNotEqual(look.name, style.name)
        # An era is its own family, so nothing else has to special-case it.
        for style in STYLES:
            self.assertEqual(style.family, style.name)

    def test_the_textures_really_are_different_images(self):
        """Different parameters are not different pixels. Measured: looks of
        one era differ by 19-52 mean absolute levels, where two completely
        different eras differ by 50."""
        import tempfile

        from PIL import Image

        from src.config import DEFAULTS
        from src.facade import generate_facade_textures

        cfg = dict(
            DEFAULTS["facade"], texture_px=128, looks_per_era=3,
            photo_textures=False, normal_map=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_facade_textures(Path(tmp), facade_cfg=cfg)
            images = {
                colour.stem: np.asarray(Image.open(colour), dtype=np.float64)
                for colour, _ in paths
            }
            for era in ("historic", "postwar", "contemporary"):
                names = sorted(k for k in images if era in k)
                self.assertEqual(len(names), 3, f"{era} did not get 3 looks")
                base = next(k for k in names if k.endswith(era))
                for other in names:
                    if other == base:
                        continue
                    gap = float(np.abs(images[base] - images[other]).mean())
                    self.assertGreater(
                        gap, 8.0,
                        f"{other} is the same image as {base} (gap {gap:.1f})",
                    )

    def test_each_texture_gets_its_own_noise(self):
        """Two looks differ in colour and layout, but the grain is noise and
        with one seed they would share it, so a street would repeat a brick
        pattern it never repeats in life. The seed advances per slot."""
        from src.facade import STYLES, render_facade_layers

        first, _ = render_facade_layers(STYLES[0], 96, seed=100)
        second, _ = render_facade_layers(STYLES[0], 96, seed=101)
        gap = float(np.abs(first.astype(float) - second.astype(float)).mean())
        self.assertGreater(
            gap, 0.5, "the seed does not change the texture at all"
        )

        import inspect

        from src import facade

        source = inspect.getsource(facade.generate_facade_textures)
        self.assertIn("seed=seed + index", source)

    def test_the_texture_set_is_the_size_the_slots_expect(self):
        """One texture per slot, in slot order, or a building wears the wrong
        wall."""
        import tempfile

        from src.config import DEFAULTS
        from src.facade import generate_facade_textures, wall_styles

        for looks in (1, 3):
            cfg = dict(
                DEFAULTS["facade"], texture_px=64, looks_per_era=looks,
                photo_textures=False, normal_map=False,
            )
            with tempfile.TemporaryDirectory() as tmp:
                paths = generate_facade_textures(Path(tmp), facade_cfg=cfg)
            # The walls, plus one ground storey.
            self.assertEqual(len(paths), len(wall_styles(5, looks)) + 1)

    @staticmethod
    def _buildings(spec):
        """A BuildingSet from (identifier, year, archetype) triples."""
        from src.buildings import Building, BuildingSet

        tri = np.zeros((1, 3, 3))
        return BuildingSet(buildings=[
            Building(
                identifier=ident, wall_tris=tri, roof_tris=tri,
                ground_z_nap=0.0, roof_max_nap=9.0, floors=3,
                wall_top_nap=7.0, build_year=year, archetype=arch,
            )
            for ident, year, arch in spec
        ])

    def test_buildings_spread_one_era_across_its_looks(self):
        """`assign_facade_slots` is where the slot is actually chosen, and a
        test of `look_for_building` alone says nothing about whether it is
        used. This calls the real rule."""
        from src.buildings import assign_facade_slots

        terrace = self._buildings([
            (f"NL.IMBAG.Pand.03621000{n:06d}", 1890, 0) for n in range(300)
        ])
        slots, plan = assign_facade_slots(
            terrace, 5, {"looks_per_era": 12, "buildings_per_look": 80}
        )
        self.assertEqual(len(slots), 300)
        # 300 buildings at 80 apiece is four looks, all inside era 0.
        self.assertEqual(plan.per_era[0], 4)
        self.assertEqual(set(np.unique(slots).tolist()), {0, 1, 2, 3})

    def test_the_looks_go_where_the_buildings_are(self):
        """The whole point of allocating rather than spreading evenly. Over
        the real Bronbeek mix -- 73% of 1322 buildings interbellum -- an even
        allocation spends a dozen textures on sixteen pre-1920 houses and
        still leaves the interbellum era repeating."""
        from src.buildings import assign_facade_slots
        from src.facade import SPECIAL_ORDER

        # The measured Bronbeek era counts.
        mix = []
        for era_year, count in ((1890, 16), (1933, 967), (1960, 240),
                                (1985, 27), (2010, 72)):
            mix += [
                (f"NL.IMBAG.Pand.{era_year}{n:07d}", era_year, 0)
                for n in range(count)
            ]
        slots, plan = assign_facade_slots(
            self._buildings(mix), 5,
            {"looks_per_era": 12, "buildings_per_look": 80},
        )
        self.assertEqual(
            plan.per_era, (1, 12, 3, 1, 1),
            "the looks were not allocated by how many buildings wear them",
        )
        # 18 era looks, not the 60 a flat twelve would cost, and the walls
        # of the buildings that are something else.
        self.assertEqual(plan.total_slots, 18 + len(SPECIAL_ORDER))
        busiest = max(np.bincount(slots))
        self.assertLess(
            busiest, 120,
            f"the busiest wall is still worn by {busiest} buildings",
        )

    def test_a_sparse_era_is_not_given_looks_it_cannot_use(self):
        from src.buildings import assign_facade_slots
        from src.facade import SPECIAL_ORDER

        # Three pre-1920 houses and nothing else.
        _, plan = assign_facade_slots(
            self._buildings([
                (f"NL.IMBAG.Pand.{n}", 1890, 0) for n in range(3)
            ]),
            5, {"looks_per_era": 12, "buildings_per_look": 80},
        )
        self.assertEqual(plan.per_era, (1, 1, 1, 1, 1))
        self.assertEqual(plan.total_slots, 5 + len(SPECIAL_ORDER))

    def test_an_archetype_special_takes_no_era_look(self):
        """A church does not make the houses around it repeat less."""
        from src.buildings import assign_facade_slots

        ARCH_MONUMENTAL = 5
        mix = [(f"NL.IMBAG.Pand.h{n}", 1933, 0) for n in range(160)]
        mix += [(f"NL.IMBAG.Pand.church{n}", 1450, ARCH_MONUMENTAL)
                for n in range(40)]
        slots, plan = assign_facade_slots(
            self._buildings(mix), 5,
            {"looks_per_era": 12, "buildings_per_look": 80},
        )
        # 160 houses is two looks; the 40 churches must not buy a third.
        self.assertEqual(plan.per_era[1], 2)
        self.assertEqual(
            set(slots[160:].tolist()), {plan.archetype_slot(ARCH_MONUMENTAL)},
            "the monumental buildings did not all land on the monumental slot",
        )

    def test_the_slots_index_the_textures_that_get_generated(self):
        """A building carries a slot number, not a style. Generating a
        different set of textures than the slots were numbered against puts
        the wrong wall on every building after the first era whose count
        changed -- and nothing would look broken, just wrong."""
        import tempfile

        from src.buildings import assign_facade_slots
        from src.config import DEFAULTS
        from src.facade import generate_facade_textures

        mix = []
        for era_year, count in ((1890, 16), (1933, 400), (1960, 90)):
            mix += [(f"NL.IMBAG.Pand.{era_year}{n:07d}", era_year, 0)
                    for n in range(count)]
        slots, plan = assign_facade_slots(
            self._buildings(mix), 5,
            {"looks_per_era": 12, "buildings_per_look": 80},
        )
        cfg = dict(DEFAULTS["facade"], texture_px=64, photo_textures=False,
                   normal_map=False, ground_floor=False)
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_facade_textures(
                Path(tmp), facade_cfg=cfg, plan=plan
            )
        self.assertEqual(
            len(paths), plan.total_slots,
            "the texture set is not the size the slots address",
        )
        self.assertLess(
            int(slots.max()), len(paths),
            f"slot {slots.max()} addresses a texture that was never written",
        )

    def test_both_allocation_levers_do_something(self):
        """The cap and the budget are separate knobs and every test here used
        one setting of each, so freezing either passed. The cap only binds
        once an era is dense enough to ask for more than it allows."""
        from src.facade import LookPlan

        # 2000 buildings in one era: 25 looks at a budget of 80, which the
        # cap has to cut down.
        dense = [0, 2000, 0, 0, 0]
        self.assertEqual(LookPlan.from_counts(dense, cap=12, target=80).per_era[1], 12)
        self.assertEqual(LookPlan.from_counts(dense, cap=4, target=80).per_era[1], 4)
        self.assertEqual(LookPlan.from_counts(dense, cap=1, target=80).per_era[1], 1)

        # The budget decides it below the cap.
        moderate = [0, 480, 0, 0, 0]
        for target, expect in ((40, 12), (80, 6), (120, 4), (240, 2), (960, 1)):
            self.assertEqual(
                LookPlan.from_counts(moderate, cap=12, target=target).per_era[1],
                expect,
                f"480 buildings at {target} apiece should be {expect} looks",
            )

    def test_the_cap_cannot_exceed_what_the_palettes_fill(self):
        """Past twelve the looks repeat, so the textures would be duplicates
        taking a material slot each."""
        from src.facade import MAX_LOOKS_PER_ERA, LookPlan

        plan = LookPlan.from_counts([0, 100000, 0, 0, 0], cap=500, target=1)
        self.assertEqual(plan.per_era[1], MAX_LOOKS_PER_ERA)

    def test_the_shipped_budget_is_the_measured_one(self):
        """80 is not arbitrary: it is what puts the busiest Bronbeek wall on
        81 of 1322 buildings rather than 967, at 18 era textures."""
        from src.config import DEFAULTS
        from src.facade import SPECIAL_ORDER, LookPlan

        budget = DEFAULTS["facade"]["buildings_per_look"]
        self.assertEqual(budget, 80)
        plan = LookPlan.from_counts(
            [16, 967, 240, 27, 72],
            cap=DEFAULTS["facade"]["looks_per_era"], target=budget,
        )
        self.assertEqual(plan.per_era, (1, 12, 3, 1, 1))
        self.assertEqual(plan.total_slots, 18 + len(SPECIAL_ORDER))
        self.assertLess(max(967 / 12, 240 / 3), 100)

    def test_the_pipeline_hands_the_plan_to_the_texture_stage(self):
        """Both sides have to use one allocation. The buildings stage
        measures it; the facade stage has to be given it rather than
        recomputing from config and hoping they agree."""
        import inspect

        from src.stages import buildings

        source = inspect.getsource(buildings.facade_textures)
        self.assertIn("LookPlan(buildings.facade_looks)", source)
        self.assertIn("plan=plan", source)

    def test_build_buildings_uses_the_shared_rule(self):
        import inspect

        from src import buildings

        source = inspect.getsource(buildings.build_buildings)
        self.assertIn("assign_facade_slots(", source)
        self.assertIn("result.facade_looks = plan.per_era", source)

    def test_the_count_is_clamped_to_what_the_palettes_fill(self):
        from src.facade import MAX_LOOKS_PER_ERA, looks_per_era

        self.assertEqual(looks_per_era({}), 1, "the default here is one look")
        self.assertEqual(looks_per_era({"looks_per_era": 3}), 3)
        self.assertEqual(looks_per_era({"looks_per_era": 0}), 1)
        self.assertEqual(looks_per_era({"looks_per_era": -4}), 1)
        self.assertEqual(
            looks_per_era({"looks_per_era": 99}), MAX_LOOKS_PER_ERA
        )

    def test_the_config_default_asks_for_more_than_one(self):
        """Shipping the feature switched off would be shipping nothing."""
        from src.config import DEFAULTS

        self.assertGreater(DEFAULTS["facade"]["looks_per_era"], 1)

    def test_the_config_rejects_nonsense_and_clamps_excess(self):
        import tempfile

        from src.facade import MAX_LOOKS_PER_ERA

        def load(looks):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "c.json"
                path.write_text(json.dumps({
                    "name": "t",
                    "bbox": {"xmin": 136000, "ymin": 455000,
                             "xmax": 137000, "ymax": 456000},
                    "facade": {"looks_per_era": looks},
                }))
                return load_config(path)

        self.assertEqual(load(4).facade["looks_per_era"], 4)
        self.assertEqual(
            load(500).facade["looks_per_era"], MAX_LOOKS_PER_ERA
        )
        with self.assertRaises(ValueError):
            load(0)


class TestFacade(unittest.TestCase):
    def test_tile_wraps_seamlessly(self):
        """A wall repeats the tile, so opposite edges have to match."""
        tile = render_facade_tile(STYLES[0], 128, seed=7).astype(int)
        left_gap = np.abs(tile[:, 0] - tile[:, -1]).mean()
        self.assertLess(left_gap, 12.0, "left and right edges do not match")

    def test_styles_scale_with_height(self):
        self.assertEqual(style_for_height(6.0, 4), 0)
        self.assertEqual(style_for_height(40.0, 4), 3)
        # With a single variant every building shares the one material.
        self.assertEqual(style_for_height(40.0, 1), 0)

    def test_windows_are_darker_than_wall(self):
        tile = render_facade_tile(STYLES[0], 256, seed=3).astype(float)
        self.assertLess(tile.min(), tile.mean())

    def test_normal_map_is_mostly_flat_and_tiles(self):
        from src.atlases import relief_to_normal_map
        from src.facade import render_facade_layers

        _, relief = render_facade_layers(STYLES[0], 128, seed=5)
        normal = relief_to_normal_map(relief)

        # A facade is nearly flat, so the map sits close to (128, 128, 255).
        means = normal.reshape(-1, 3).mean(axis=0)
        self.assertAlmostEqual(means[0], 127.5, delta=6)
        self.assertAlmostEqual(means[1], 127.5, delta=6)
        self.assertGreater(means[2], 235)

        # Gradients wrap, so the normal map tiles as exactly as the colour does.
        left_right = np.abs(normal[:, 0].astype(int) - normal[:, -1].astype(int))
        top_bottom = np.abs(normal[0].astype(int) - normal[-1].astype(int))
        self.assertEqual(left_right.max(), 0)
        self.assertEqual(top_bottom.max(), 0)

    def test_relief_and_colour_stay_in_register(self):
        from src.facade import render_facade_layers

        rgb, relief = render_facade_layers(STYLES[0], 128, seed=9)
        self.assertEqual(rgb.shape[:2], relief.shape)
        # The recessed glass must be the deepest thing in the tile.
        self.assertLess(relief.min(), 0.4)
        self.assertGreater(relief.max(), 0.55)

    def test_normal_map_written_alongside_colour(self):
        from src.facade import SPECIAL_ORDER, generate_facade_textures

        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "texture_px": 64, "variants": 1, "seed": 1,
                "normal_map": True, "relief_depth": 0.035,
                "ground_floor": False,
            }
            pairs = generate_facade_textures(Path(tmp), facade_cfg=cfg)
            # One era variant, plus the walls of churches, schools, sheds and
            # the other buildings that every run carries.
            self.assertEqual(len(pairs), 1 + len(SPECIAL_ORDER))
            colour, normal = pairs[0]
            self.assertTrue(colour.is_file())
            self.assertIsNotNone(normal)
            # Unity keys off the _normal suffix to set the texture type.
            self.assertTrue(normal.name.endswith("_normal.png"))

            cfg["normal_map"] = False
            _, without = generate_facade_textures(Path(tmp), facade_cfg=cfg)[0]
            self.assertIsNone(without)

    def test_ground_floor_texture_is_written_last(self):
        """The Blender stage addresses it as the trailing material slot."""
        from src.facade import SPECIAL_ORDER, generate_facade_textures

        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "texture_px": 64, "variants": 2, "seed": 1,
                "normal_map": False, "relief_depth": 0.035,
                "ground_floor": True,
            }
            pairs = generate_facade_textures(Path(tmp), facade_cfg=cfg)
            # Two era variants, the archetype styles, then the ground.
            self.assertEqual(len(pairs), 2 + len(SPECIAL_ORDER) + 1)
            self.assertEqual(pairs[-1][0].name, "facade_ground.png")


class TestArchedOpenings(unittest.TestCase):
    """A rounded head is the clearest sign a wall is not a stack of storeys."""

    @staticmethod
    def _monumental():
        from src.facade import EXTRA_STYLES

        return EXTRA_STYLES["monumental"]

    def test_the_arch_is_widest_at_the_springing_and_closes_at_the_crown(self):
        from src.facade import render_facade_layers

        style = self._monumental()
        pixels, relief = render_facade_layers(style, 256, seed=1)

        # Glass sits deepest in the relief, so it marks the opening.
        opening = relief < 0.35
        rows = np.flatnonzero(opening.any(axis=1))
        self.assertTrue(len(rows) > 10, "no opening was drawn")

        widths = opening.sum(axis=1)[rows]
        # Row 0 is the bottom of the tile, so the last rows are the crown.
        self.assertGreater(
            widths[: len(widths) // 3].mean(),
            widths[-3:].mean(),
            "the arch is upside down: it narrows towards the sill, not the head",
        )

    def test_the_crown_is_narrower_than_the_opening_below_it(self):
        from src.facade import render_facade_layers

        _, relief = render_facade_layers(self._monumental(), 256, seed=1)
        opening = relief < 0.35
        rows = np.flatnonzero(opening.any(axis=1))
        top_row, mid_row = rows[-1], rows[len(rows) // 2]
        self.assertLess(opening[top_row].sum(), opening[mid_row].sum())

    def test_an_unarched_style_has_square_openings(self):
        from src.facade import STYLES, render_facade_layers

        _, relief = render_facade_layers(STYLES[0], 256, seed=1)
        opening = relief < 0.35
        rows = np.flatnonzero(opening.any(axis=1))
        widths = opening.sum(axis=1)[rows]
        # Every row of a rectangular window is the same width.
        self.assertEqual(len(set(widths.tolist())), 1)
