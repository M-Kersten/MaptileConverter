"""The plan: what the model is built from, read once, in two dimensions.

Each step of the pipeline builds on what the steps before it made, and none
reads the registers again. The BGT comes from here: every collection is read
once (`Plan.features`), and the parts the model's shape depends on become
`Part`s, with what the BGT calls each (`kind`), its relative level, and its
outline.

What a part is *for* follows from how it lies against the others, and that
is worked out once, from a table (`RULES`), not by each step on its own:

* a BAG building over a flight of steps is the stairs' frame, not a house;
* a track bed on a deck is ballast, not a street drawn over the track;
* a road or path under a deck runs through an underpass;
* a fence the BGT puts on the ground across a road or path is the deck's
  over it: the railway's fences crossed the cycle path under the tracks.

The steps after read the roles (`Plan.role`) and the parts each was found
against (`Plan.partners`). There are no heights here: those are the
profiles' (`track_profile`), which build on this.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .bgt import fetch_current
from .config import BBox

LOG = logging.getLogger(__name__)

# The collections whose parts the rules look at. The rest are read the first
# time a step asks for them (`Plan.features`), and kept.
PART_COLLECTIONS = (
    "wegdeel",
    "ondersteunendwegdeel",
    "waterdeel",
    "overbruggingsdeel",
    "tunneldeel",
    "scheiding_vlak",
    "scheiding_lijn",
    "spoor",
    "pand",
)

# The property that says what a part is, in the order the BGT fills them.
KIND_FIELDS = ("functie", "type_overbruggingsdeel", "type", "plus_type", "fysiek_voorkomen")

# Shared edge shorter than this is a corner, not a border (`beside`).
TOUCH_M = 0.05

# Carriageways, and everything a person goes along, by the start of the
# BGT's name for them ("rijbaan lokale weg", "fietspad", "voetpad op trap").
DRIVEN = ("rijbaan", "ov-baan", "busbaan")
TRAVELLED = DRIVEN + ("fietspad", "voetpad", "voetgangersgebied", "woonerf", "ruiterpad")


@dataclass(frozen=True)
class Part:
    """One BGT part: where it lies (RD, shapely) and what it is."""

    collection: str
    kind: str
    level: int
    shape: object
    ident: str
    bag: str | None = None  # a building's BAG pand number


@dataclass(frozen=True)
class Pick:
    """Which parts a rule means: by collection, by the start of their kind
    (None: any kind), and by level: "ground" (0), "raised" (1 and up),
    "below" (under 0) or "any"."""

    collections: tuple[str, ...]
    kinds: tuple[str, ...] | None = None
    levels: str = "any"

    def takes(self, part: Part) -> bool:
        if part.collection not in self.collections:
            return False
        if self.kinds is not None and not part.kind.startswith(self.kinds):
            return False
        return {
            "any": True, "ground": part.level == 0, "raised": part.level > 0, "below": part.level < 0,
        }[self.levels]


@dataclass(frozen=True)
class Rule:
    """A part (`what`) takes `role` when it lies so against `other` parts:

    * ``covered_by``: at least `least` of it (a share) under them, any level;
    * ``on``: as much on them at its own level, as a street on its deck;
    * ``under``: as much under them at a higher level;
    * ``across``: one of them at its level cut in two by it, the smaller
      piece at least `least` of that one;
    * ``beside``: a border of at least `least` metres with them.

    Not where more than half of what lies so lies under `beneath` too, parts
    at a higher level than its own.
    """

    role: str
    what: Pick
    relation: str
    other: Pick
    least: float
    beneath: Pick | None = None


RULES = (
    # The BAG registers the frame round a public flight of steps as a pand:
    # drawn as a house it stood on the stairs by Utrecht Centraal, windows
    # and all. The stairs are drawn as stairs (`stairs.public_flight`).
    Rule("stairs", Pick(("pand",)), "covered_by",
         Pick(("wegdeel", "ondersteunendwegdeel"), ("voetpad op trap",)), 0.5),
    # A track bed on a deck carries the track's ballast. Drawn as a street on
    # the deck (`deck_storey`) it lay over the ballast wherever the track
    # dips below the deck's level, and the track looked cut.
    Rule("track_bed_on_deck", Pick(("wegdeel",), ("spoorbaan",), "raised"), "on",
         Pick(("overbruggingsdeel",), None, "raised"), 0.5),
    # A road or path under a deck goes through it: the cycle path under the
    # tracks west of Utrecht Centraal, the buses under the Stationsplein. Not
    # one under the water the deck crosses: the footpath the BGT has at level
    # -2 under the Catharijnesingel opened the bridge's foot on the quay.
    Rule("underpass", Pick(("wegdeel",), TRAVELLED), "under", Pick(("overbruggingsdeel",)), 0.05,
         beneath=Pick(("waterdeel",))),
    # No fence stands across a road: one the BGT puts on the ground across
    # it stands on the deck over it (`barriers`). The fences along the
    # tracks west of Utrecht Centraal, at level 0, closed the cycle path
    # under them; a gate with no deck over it stays a gate.
    Rule("across_way", Pick(("scheiding_lijn", "scheiding_vlak"), None, "ground"), "across",
         Pick(("wegdeel",), TRAVELLED, "ground"), 0.05),
    # Track in a road is set in it, flush, with no ballast (`rails`): the
    # fast tram along the bus lanes by Utrecht Centraal had its ballast drawn
    # in patches under the asphalt, which the road owns.
    Rule("street_track", Pick(("spoor",), None, "ground"), "on", Pick(("wegdeel",), DRIVEN, "ground"), 0.5),
    # And up on a viaduct, in a bus lane there: planned with its deck as a
    # track on a bridge is (`track_profile`), and drawn set in the lane, with
    # no bed (`rails`). The fast tram over the Westplein viaduct had a
    # ballast bed 3.3 m wide down the middle of the buses' lane.
    Rule("raised_street_track", Pick(("spoor",), None, "raised"), "on",
         Pick(("wegdeel",), DRIVEN, "raised"), 0.5),
)


def ident_of(feature: dict) -> str:
    """The BGT's id of a feature, as its `Part` has it."""
    properties = feature.get("properties") or {}
    return str(properties.get("lokaal_id") or feature.get("id") or "")


def _kind(properties: dict) -> str:
    for name in KIND_FIELDS:
        value = properties.get(name)
        if value and str(value).lower() != "waardeonbekend":
            return str(value).strip().lower()
    return ""


def _level(properties: dict) -> int:
    try:
        return int(properties.get("relatieve_hoogteligging") or 0)
    except (TypeError, ValueError):
        return 0


def _measure(geometry) -> float:
    """Area for an area, length for a line."""
    return float(geometry.area) if geometry.area > 0 else float(geometry.length)


@dataclass
class Plan:
    """The BGT for one area, read once, with the role of each part."""

    bbox: BBox
    fetched: dict[str, list[dict]] = field(default_factory=dict)
    fetch_kwargs: dict = field(default_factory=dict)
    parts: list[Part] = field(default_factory=list)
    roles: dict[str, list[int]] = field(default_factory=dict)
    links: dict[str, dict[int, list[int]]] = field(default_factory=dict)
    # Where the features come from instead of the BGT, as a test gives them:
    # a dict by collection, or a function like `bgt.fetch_current`.
    source: object = None

    @classmethod
    def read(cls, bbox: BBox, fetch_kwargs: dict | None = None) -> Plan:
        """Read the BGT for `bbox` and work out the roles."""
        plan = cls(bbox, fetch_kwargs=dict(fetch_kwargs or {}))
        plan._find_roles()
        return plan

    @classmethod
    def of(cls, bbox: BBox, source) -> Plan:
        """A plan of given features, as a test builds one: `source` is a dict
        of them by collection, or a function like `bgt.fetch_current`."""
        plan = cls(bbox, source=source)
        plan._find_roles()
        return plan

    def features(self, collection: str) -> list[dict]:
        """The current features of one collection, fetched the first time."""
        if collection not in self.fetched:
            if isinstance(self.source, dict):
                self.fetched[collection] = list(self.source.get(collection, ()))
            else:
                fetch = self.source or fetch_current
                try:
                    self.fetched[collection] = list(fetch(collection, self.bbox, **self.fetch_kwargs)[0])
                except Exception as exc:  # noqa: BLE001 - one missing collection is not fatal
                    LOG.warning("could not read BGT %s: %s", collection, exc)
                    self.fetched[collection] = []
        return self.fetched[collection]

    def role(self, name: str) -> list[Part]:
        return [self.parts[i] for i in self.roles.get(name, ())]

    def partners(self, name: str, part: Part) -> list[Part]:
        """The parts `part` was found against for `name`: an underpass's decks."""
        index = next((i for i in self.roles.get(name, ()) if self.parts[i] is part), None)
        return [self.parts[j] for j in self.links.get(name, {}).get(index, ())]

    def bag_ids(self, name: str) -> set[str]:
        return {p.bag for p in self.role(name) if p.bag}

    def idents(self, name: str) -> set[str]:
        """The BGT ids of the parts with role `name` (`ident_of` a feature)."""
        return {p.ident for p in self.role(name)}

    def union(self, name: str):
        """The outline of every part with role `name`, as one shapely shape."""
        import shapely

        shapes = [p.shape for p in self.role(name)]
        return shapely.union_all(np.array(shapes, dtype=object)) if shapes else shapely.Polygon()

    def _read_parts(self) -> None:
        import shapely

        for collection in PART_COLLECTIONS:
            for feature in self.features(collection):
                properties = feature.get("properties") or {}
                try:
                    shape = shapely.make_valid(shapely.geometry.shape(feature.get("geometry")))
                except Exception:  # noqa: BLE001 - one bad outline is not fatal
                    continue
                if shape.is_empty:
                    continue
                bag = properties.get("bag_pnd") or properties.get("identificatie_bag_pnd")
                self.parts.append(Part(
                    collection, _kind(properties), _level(properties), shape,
                    ident_of(feature) or str(len(self.parts)),
                    str(bag) if bag else None,
                ))

    def _find_roles(self) -> None:
        import shapely

        self._read_parts()
        tree = shapely.STRtree([p.shape for p in self.parts])
        for rule in RULES:
            found, links = [], {}
            for i, part in enumerate(self.parts):
                if not rule.what.takes(part):
                    continue
                near = [j for j in tree.query(part.shape, predicate="intersects") if j != i]
                others = [j for j in near if rule.other.takes(self.parts[j]) and self._levels_fit(rule, part, self.parts[j])]
                if (others and self._holds(rule, part, others)
                        and not self._beneath(rule, part, others, near)):
                    found.append(i)
                    links[i] = others
            self.roles[rule.role], self.links[rule.role] = found, links
        LOG.info("plan: %d BGT parts; %s", len(self.parts),
                 ", ".join(f"{len(v)} {k.replace('_', ' ')}" for k, v in self.roles.items()))

    @staticmethod
    def _levels_fit(rule: Rule, part: Part, other: Part) -> bool:
        if rule.relation == "on":
            return other.level == part.level
        if rule.relation == "under":
            return other.level > part.level
        if rule.relation == "across":
            return other.level == part.level
        return True

    def _beneath(self, rule: Rule, part: Part, others: list[int], near: list[int]) -> bool:
        """Whether what lies against `others` is mostly under the rule's
        `beneath` (`Rule`)."""
        import shapely

        if rule.beneath is None:
            return False
        over = [self.parts[j].shape for j in near
                if rule.beneath.takes(self.parts[j]) and self.parts[j].level > part.level]
        if not over:
            return False
        others = shapely.union_all(np.array([self.parts[j].shape for j in others], dtype=object))
        inside = part.shape.intersection(others)
        covered = inside.intersection(shapely.union_all(np.array(over, dtype=object)))
        return _measure(covered) > 0.5 * _measure(inside)

    def _holds(self, rule: Rule, part: Part, others: list[int]) -> bool:
        import shapely

        shapes = np.array([self.parts[j].shape for j in others], dtype=object)
        if rule.relation == "beside":
            border = part.shape.boundary.intersection(shapely.union_all(shapely.buffer(shapes, TOUCH_M)))
            return float(border.length) >= rule.least
        if rule.relation == "across":
            pieces = shapely.difference(shapes, part.shape.buffer(TOUCH_M))
            return any(
                np.sort(shapely.area(shapely.get_parts(cut)))[-2:].min() >= rule.least * shape.area
                for cut, shape in zip(pieces, shapes) if len(shapely.get_parts(cut)) >= 2
            )
        whole = _measure(part.shape)
        if whole <= 0.0:
            return False
        inside = part.shape.intersection(shapely.union_all(shapes))
        return _measure(inside) / whole >= rule.least


__all__ = ["DRIVEN", "PART_COLLECTIONS", "Part", "Pick", "Plan", "RULES", "Rule", "TRAVELLED", "ident_of"]
