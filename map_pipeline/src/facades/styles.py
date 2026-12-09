"""The facade style table (plan, Appendix B), as data.

A building's era comes from its build year, with the year boundaries the
painted facades had; three archetypes have an era of their own. Per era: the
wall materials, one of which a row of buildings wears (picked by the row's
seed), the frames, and the sizes the openings are laid out with. Values are
starting points, tuned on the review pictures.

A real Dutch brick is 210 by 100 by 50 mm, a course with its joint about
62.5 mm. The library sets keep the brick size they were scanned at: tiling
by `1 / size_m` shows them at true scale.
"""

from __future__ import annotations

from typing import NamedTuple
from zlib import crc32

from ..buildings import ARCH_INDUSTRIAL, ARCH_MONUMENTAL, ARCH_STRUCTURE


class Style(NamedTuple):
    """How one era builds its walls, in metres."""

    until: int  # the newest build year of the era; 0 for an archetype's own
    ground_storey_m: float
    storey_m: float
    bay_m: float  # 0: no bays (a shed)
    window_w_m: float  # a shed: its roller door
    window_h_m: float
    sill_m: float
    reveal_m: float


STYLES: dict[str, Style] = {
    "historic": Style(1920, 3.4, 3.0, 1.6, 1.05, 2.0, 0.7, 0.10),
    "interbellum": Style(1945, 3.0, 3.0, 2.2, 1.3, 1.7, 0.8, 0.10),
    "postwar": Style(1975, 2.8, 2.8, 3.0, 2.0, 1.5, 0.85, 0.08),
    "modern": Style(2000, 2.7, 2.7, 2.7, 1.8, 1.5, 0.85, 0.08),
    "contemporary": Style(9999, 3.0, 3.0, 3.0, 1.8, 2.3, 0.1, 0.12),
    "monumental": Style(0, 5.0, 5.0, 3.0, 1.2, 3.5, 1.5, 0.25),
    "industrial": Style(0, 5.0, 5.0, 0.0, 4.0, 4.2, 0.0, 0.05),
    "structure": Style(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
}

# The walls an era is built in. A row of buildings picks one by its seed.
WALL_MATERIALS: dict[str, tuple[str, ...]] = {
    "historic": ("Gevel_Baksteen_Oud", "Gevel_Baksteen_Bruin", "Gevel_Stuc"),
    "interbellum": ("Gevel_Baksteen_Rood", "Gevel_Baksteen_Bruin"),
    "postwar": ("Gevel_Baksteen_Geel", "Gevel_Baksteen_Rood", "Gevel_Beton"),
    "modern": ("Gevel_Baksteen_Bruin", "Gevel_Baksteen_Rood", "Gevel_Baksteen_Paars"),
    "contemporary": ("Gevel_Baksteen_Paars", "Gevel_Baksteen_Grijs", "Gevel_Stuc"),
    "monumental": ("Gevel_Baksteen_Oud", "Gevel_Natuursteen"),
    "industrial": ("Gevel_Damwand", "Gevel_Beton"),
    # A mast, a chimney or a turbine, roof and all.
    "structure": ("Beton", "Staal"),
}

FRAME_MATERIALS: dict[str, tuple[str, ...]] = {
    "historic": ("Kozijn_Wit",),
    "interbellum": ("Kozijn_Wit",),
    "postwar": ("Kozijn_Wit",),
    "modern": ("Kozijn_Hout", "Kozijn_Wit"),
    "contemporary": ("Kozijn_Donker",),
    "monumental": ("Kozijn_Wit",),
    "industrial": ("Kozijn_Donker",),
    "structure": (),
}

# Archetypes that build in an era of their own.
ARCHETYPE_ERAS = {
    ARCH_INDUSTRIAL: "industrial", ARCH_MONUMENTAL: "monumental", ARCH_STRUCTURE: "structure",
}

# Without a build year, which 3DBAG has for nearly every building.
DEFAULT_ERA = "modern"


def era_of(build_year: int | None, archetype: int) -> str:
    """The era a building builds in: its archetype's own, else by build year.

    A shed from before the war builds in its era: steel cladding is
    post-war, and a 1911 workshop in Utrecht's centre is brick.
    """
    old_shed = archetype == ARCH_INDUSTRIAL and build_year and build_year <= STYLES["interbellum"].until
    if archetype in ARCHETYPE_ERAS and not old_shed:
        return ARCHETYPE_ERAS[archetype]
    if not build_year:
        return DEFAULT_ERA
    return next(name for name, style in STYLES.items() if build_year <= style.until)


def seed_of(identifier: str) -> int:
    """A stable number for a BAG id, the same on every run and machine."""
    return crc32(str(identifier).encode("utf-8"))


def wall_material(era: str, seed: int) -> str:
    """The wall material of an era for a row with this seed."""
    choices = WALL_MATERIALS[era]
    return choices[seed % len(choices)]


__all__ = [
    "ARCHETYPE_ERAS",
    "FRAME_MATERIALS",
    "STYLES",
    "Style",
    "WALL_MATERIALS",
    "era_of",
    "seed_of",
    "wall_material",
]
