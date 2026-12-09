"""Street furniture: the small things a street is not a street without.

None of this is structurally important, and that is rather the point. A street
with nothing on it reads as a model; the same street with lampposts along the
kerb and benches by the water reads as a place.

The BGT gives a position and a type for each piece and nothing else: no size,
no heading. Each type maps to a kind (`WANTED`), and each kind is a key of the
placement manifest, `furniture.<kind>` (`src/placements.py`), which also
gives it a heading. The model carries a simple stand-in per kind
(`blender/scene/placed.py`) until Unity has a prefab for it.

Over one square kilometre of Utrecht centre the BGT has 1058 lampposts, 918
bollards and 148 benches, alongside 50 playgrounds, 41 waste collection
points, 40 tram catenary masts, 8 art objects, 6 advertising columns, 51
electrical cabinets, 3 bus shelters, a memorial monument, a picnic table and
exactly one flagpole.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bgt import fetch_current
from .geo import BBox

LOG = logging.getLogger(__name__)

# Which BGT collection and plus_type becomes which kind. The kinds are the
# furniture keys of `placements.FURNITURE_KINDS`.
#
# "niet-bgt" appears throughout the BGT and means the surveyor recorded an
# object the standard has no type for. It is deliberately not mapped: drawing
# something specific for "unknown" is how a model ends up with 70 identical
# sheds in it.
WANTED: dict[str, dict[str, str]] = {
    "paal": {
        "lichtmast": "lamppost",
        "afsluitpaal": "bollard",
        "poller": "bollard",
        "verkeersbordpaal": "sign",
        "verkeersregelinstallatiepaal": "sign",
        "vlaggenmast": "flagpole",
    },
    "straatmeubilair": {
        "bank": "bench",
        "zitelement": "bench",
        "abri": "bus_shelter",
        "reclamezuil": "ad_column",
        "kunstobject": "art_object",
        "herdenkingsmonument": "monument",
        "speelvoorziening": "playground",
        "speeltoestel": "playground",
        "picknicktafel": "picnic_table",
    },
    "kast": {"elektrakast": "cabinet"},
    "bak": {
        "afval apart plaats": "waste_point",
        "afvalbak": "waste_point",
    },
    "mast": {
        "bovenleidingmast": "catenary_mast",
        "hoogspanningsmast": "pylon",
    },
}

# The height of each kind, in metres: the BGT gives none, so it is the kind's
# usual one, and the height its stand-in is drawn to.
HEIGHTS_M = {
    "lamppost": 5.0, "bollard": 0.9, "bench": 0.85, "waste_point": 1.1,
    "cabinet": 1.26, "playground": 2.27, "catenary_mast": 7.5, "pylon": 40.0,
    "bus_shelter": 2.51, "ad_column": 2.98, "art_object": 2.6, "monument": 2.7,
    "sign": 2.2, "flagpole": 7.1, "picnic_table": 0.775,
}


@dataclass
class FurnitureSet:
    """Positions, kinds and BGT ids of the street furniture, in RD."""

    xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    ground_z_nap: np.ndarray = field(default_factory=lambda: np.zeros(0))
    kind: list[str] = field(default_factory=list)
    # The BGT's own id of each piece (`lokaal_id`), empty where it has none.
    source_id: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return int(len(self.xy))

    @property
    def counts(self) -> dict[str, int]:
        return {kind: self.kind.count(kind) for kind in HEIGHTS_M if kind in self.kind}

    def stats(self) -> dict:
        return {"count": len(self), **self.counts}


def build_furniture(
    bbox: BBox,
    work_dir: Path,
    *,
    furniture_cfg: dict,
    terrain,
) -> FurnitureSet:
    """Fetch poles and street furniture, and put them on the terrain."""
    points: list[tuple[float, float]] = []
    kinds: list[str] = []
    ids: list[str] = []

    fetch_kwargs = {
        "page_limit": int(furniture_cfg["page_limit"]),
        "timeout": float(furniture_cfg["timeout_s"]),
        "max_retries": int(furniture_cfg["max_retries"]),
        "max_pages": int(furniture_cfg["max_pages"]),
    }

    for collection, mapping in WANTED.items():
        try:
            features, _ = fetch_current(
                collection, bbox, class_field="plus_type", **fetch_kwargs
            )
        except Exception as exc:  # noqa: BLE001 - one empty collection is not fatal
            # kast, bak and mast are often empty outside a town centre, and a
            # street with no lampposts because the bin collection failed would
            # be a poor trade.
            LOG.warning("could not read BGT %s: %s", collection, exc)
            continue
        for feature in features:
            properties = feature.get("properties") or {}
            kind = mapping.get(str(properties.get("plus_type") or ""))
            geometry = feature.get("geometry") or {}
            if kind is None or geometry.get("type") != "Point":
                continue
            x, y = geometry["coordinates"][:2]
            if not (bbox.xmin <= x <= bbox.xmax and bbox.ymin <= y <= bbox.ymax):
                continue
            points.append((float(x), float(y)))
            kinds.append(kind)
            ids.append(str(properties.get("lokaal_id") or ""))

    if not points:
        LOG.info("no street furniture found")
        return FurnitureSet()

    xy = np.asarray(points, dtype=np.float64)
    result = FurnitureSet(
        xy=xy,
        ground_z_nap=np.asarray(terrain.surface(xy[:, 0], xy[:, 1]), dtype=np.float64),
        kind=kinds,
        source_id=ids,
    )
    LOG.info(
        "street furniture: %s",
        ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in result.counts.items()),
    )
    return result


def furniture_scene(furniture: FurnitureSet, work_dir: Path, furniture_cfg: dict) -> dict:
    """The `furniture` section of `scene.json`: the manifest the stand-ins
    are built from (contract 4.5), or empty when the area has none."""
    from .placements import FILE_NAME

    return {"placements": FILE_NAME} if len(furniture) else {}


__all__ = ["HEIGHTS_M", "WANTED", "FurnitureSet", "build_furniture", "furniture_scene"]
