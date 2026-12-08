"""Addresses from the BAG.

A pand has no address of its own; its units do. Every verblijfsobject carries
its street, house number and postcode, and the id of the pand it is in, so
read over the area and grouped on that id they give each building its
address -- or, for a block of flats, the run of numbers it has along each
street and how many there are.

One record per unit, so a city is three times the records of the pand layer:
5,238 units against 1,693 buildings over a square kilometre west of the Dom
in Utrecht, six pages of a thousand. A failed read costs the addresses and
nothing else.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import requests

from .geo import BBox
from .http_util import short_error

LOG = logging.getLogger(__name__)

# A unit at the very edge of the area can sit in a building the area clips.
EDGE_M = 30.0

# The streets one label lists before it says how many more there are.
MAX_STREETS = 3

# Units that are not, or are no longer, there.
_GONE = ("ingetrokken", "niet gerealiseerd", "ten onrechte")


@dataclass(frozen=True)
class Unit:
    """One addressed unit in a building."""

    street: str
    number: int
    letter: str = ""
    addition: str = ""
    postcode: str = ""
    place: str = ""

    @property
    def house(self) -> str:
        """The house number as it is written: 12, 12A, 12-2."""
        return f"{self.number}{self.letter}" + (f"-{self.addition}" if self.addition else "")


def parse_unit(properties: dict) -> tuple[list[str], Unit] | None:
    """One verblijfsobject as (the ids of its panden, its address), or None
    when it has no address or is no longer there."""
    status = str(properties.get("status") or "").lower()
    if any(word in status for word in _GONE):
        return None
    street = str(properties.get("openbare_ruimte") or "").strip()
    try:
        number = int(properties.get("huisnummer"))
    except (TypeError, ValueError):
        return None
    # A unit spread over several buildings lists all of them.
    panden = [
        p.strip() for p in str(properties.get("pandidentificatie") or "").replace(";", ",").split(",")
        if p.strip()
    ]
    if not street or not panden:
        return None
    return panden, Unit(
        street=street,
        number=number,
        letter=str(properties.get("huisletter") or "").strip(),
        addition=str(properties.get("toevoeging") or "").strip(),
        postcode=str(properties.get("postcode") or "").strip().upper(),
        place=str(properties.get("woonplaats") or "").strip(),
    )


def format_postcode(code: str) -> str:
    """1012JS as it is written: 1012 JS."""
    code = code.replace(" ", "")
    return f"{code[:4]} {code[4:]}" if len(code) == 6 else code


def format_address(units: list[Unit]) -> str:
    """One line for a building's units.

    One unit is its address: "Dam 1, 1012 JS Amsterdam". More are each
    street's run of numbers, the count and the place: "Oudegracht 12–30;
    Lijnmarkt 1–5 (20 adressen), Utrecht", the postcode only when they share
    one.
    """
    if not units:
        return ""
    by_street: dict[tuple[str, str], list[Unit]] = {}
    for unit in units:
        by_street.setdefault((unit.street, unit.place), []).append(unit)
    # The street most of the building is on first.
    streets = sorted(by_street.items(), key=lambda item: (-len(item[1]), item[0]))

    pieces = []
    for (street, place), mine in streets[:MAX_STREETS]:
        numbers = sorted({u.number for u in mine})
        if len(mine) == 1:
            run = mine[0].house
        elif len(numbers) == 1:
            run = str(numbers[0])
        else:
            run = f"{numbers[0]}–{numbers[-1]}"
        pieces.append((f"{street} {run}", place))
    if len(streets) > MAX_STREETS:
        pieces.append((f"+{len(streets) - MAX_STREETS} straten", ""))

    count = f" ({len(units)} adressen)" if len(units) > 1 else ""
    places = list(dict.fromkeys(place for (_, place) in by_street if place))
    if len(places) <= 1:
        postcodes = {u.postcode for u in units if u.postcode}
        tail = " ".join(
            part for part in (
                format_postcode(postcodes.pop()) if len(postcodes) == 1 else "",
                places[0] if places else "",
            ) if part
        )
        text = "; ".join(piece for piece, _ in pieces) + count
        return f"{text}, {tail}" if tail else text
    # A building on a municipal border: each street with its own place.
    return "; ".join(f"{piece}, {place}" if place else piece for piece, place in pieces) + count


def fetch_addresses(
    bbox: BBox,
    *,
    usage_cfg: dict,
    session: requests.Session | None = None,
) -> dict[str, list[Unit]]:
    """The addressed units over `bbox`, keyed on the id of their pand.
    Empty, with a warning, when the BAG cannot be read."""
    from .usage import bag_features

    out: dict[str, list[Unit]] = {}
    read = 0
    try:
        for properties in bag_features(
            "bag:verblijfsobject",
            "identificatie,status,openbare_ruimte,huisnummer,huisletter,toevoeging,"
            "postcode,woonplaats,pandidentificatie",
            bbox.buffered(EDGE_M),
            usage_cfg=usage_cfg,
            session=session,
        ):
            parsed = parse_unit(properties)
            if parsed is None:
                continue
            panden, unit = parsed
            read += 1
            for pand in panden:
                out.setdefault(pand, []).append(unit)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        LOG.warning("could not read the BAG addresses (%s); buildings get none", short_error(exc))
        return {}
    LOG.info("BAG addresses: %d units in %d buildings", read, len(out))
    return out


__all__ = [
    "Unit",
    "fetch_addresses",
    "format_address",
    "format_postcode",
    "parse_unit",
]
