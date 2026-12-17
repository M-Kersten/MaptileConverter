"""The plan: the BGT read once, and what each part is for."""

import unittest

from src.geo import BBox
from src.plan import Plan


def _box(x0, y0, x1, y1):
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def _part(geometry, **properties):
    return {"geometry": geometry, "properties": properties}


BBOX = BBox(0.0, 0.0, 100.0, 100.0)


class TestRoles(unittest.TestCase):
    def test_a_pand_over_a_flight_of_steps_is_the_stairs(self):
        """The BAG registers the frame over the stairs by Utrecht Centraal as a
        pand, and it was drawn as a house with windows."""
        plan = Plan.of(BBOX, {
            "pand": [
                _part(_box(10, 10, 20, 20), bag_pnd="0344100000149167"),
                _part(_box(50, 50, 60, 60), bag_pnd="0344100000000001"),
            ],
            "wegdeel": [
                _part(_box(10, 10, 20, 17), functie="voetpad op trap"),
                # A footpath, no steps, under the other pand.
                _part(_box(50, 50, 60, 60), functie="voetpad"),
            ],
        })
        self.assertEqual(plan.bag_ids("stairs"), {"0344100000149167"})

    def test_a_track_bed_on_a_deck_is_not_a_street(self):
        plan = Plan.of(BBOX, {
            "overbruggingsdeel": [_part(_box(0, 40, 100, 60), relatieve_hoogteligging=1)],
            "wegdeel": [
                _part(_box(0, 42, 100, 58), functie="spoorbaan", relatieve_hoogteligging=1),
                # On the ground beside the deck: an ordinary track bed.
                _part(_box(0, 70, 100, 80), functie="spoorbaan"),
            ],
        })
        beds = plan.role("track_bed_on_deck")
        self.assertEqual(len(beds), 1)
        self.assertEqual(beds[0].level, 1)

    def test_a_cycle_path_under_a_railway_deck_is_an_underpass(self):
        """The plan's own example: the cycle path under the tracks west of
        Utrecht Centraal is a passage, with the deck it goes under."""
        plan = Plan.of(BBOX, {
            "overbruggingsdeel": [_part(_box(40, 0, 60, 100), relatieve_hoogteligging=1)],
            "wegdeel": [
                _part(_box(0, 45, 100, 50), functie="fietspad"),
                # The water under the deck goes under a bridge, not a passage.
                _part(_box(0, 20, 30, 25), functie="fietspad"),
            ],
            "waterdeel": [_part(_box(0, 60, 100, 70), type="waterloop")],
        })
        underpasses = plan.role("underpass")
        self.assertEqual([p.kind for p in underpasses], ["fietspad"])
        self.assertEqual([d.level for d in plan.partners("underpass", underpasses[0])], [1])

    def test_a_path_under_the_water_is_no_way_under_the_bridge(self):
        """The BGT has a footpath at level -2 under the Catharijnesingel; a
        path along the water at level -1, under the same bridge, is walked."""
        plan = Plan.of(BBOX, {
            "overbruggingsdeel": [_part(_box(40, 0, 60, 100), relatieve_hoogteligging=1)],
            "wegdeel": [
                _part(_box(0, 62, 100, 66), functie="voetpad", relatieve_hoogteligging=-2),
                _part(_box(0, 69, 100, 73), functie="voetpad", relatieve_hoogteligging=-1),
            ],
            "waterdeel": [_part(_box(0, 60, 100, 70), type="waterloop")],
        })
        self.assertEqual([p.level for p in plan.role("underpass")], [-1])

    def test_a_fence_on_the_ground_across_a_path_is_marked(self):
        """The railway's fences west of Utrecht Centraal, at level 0, run
        across the cycle path under the tracks; a fence along a path, or one
        that clips its corner, does not cross it."""
        line = lambda *xy: {"type": "LineString", "coordinates": [list(p) for p in xy]}  # noqa: E731
        plan = Plan.of(BBOX, {
            "wegdeel": [_part(_box(0, 45, 100, 50), functie="fietspad")],
            "scheiding_lijn": [
                _part(line((50, 40), (50, 55)), plus_type="hek", lokaal_id="across"),
                _part(line((0, 44.9), (100, 44.9)), plus_type="hek", lokaal_id="along"),
                _part(line((99, 40), (99, 55)), plus_type="hek", lokaal_id="corner"),
                _part(line((60, 40), (60, 55)), plus_type="hek", lokaal_id="raised",
                      relatieve_hoogteligging=1),
            ],
        })
        self.assertEqual(plan.idents("across_way"), {"across"})

    def test_each_collection_is_read_once(self):
        calls = []

        def fetch(collection, bbox, **_kwargs):
            calls.append(collection)
            return [], None

        plan = Plan.of(BBOX, fetch)
        plan.features("wegdeel")
        plan.features("bord")
        plan.features("bord")
        self.assertEqual(calls.count("wegdeel"), 1)
        self.assertEqual(calls.count("bord"), 1)


if __name__ == "__main__":
    unittest.main()
