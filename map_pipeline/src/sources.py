"""The data sources a model can be built from.

One registry, used by everything that needs to know what a run depends on: the
pipeline checks the enabled sources are reachable before it starts, and the UI
lists them with their live status. Before this the service list was written out
once in the preflight and again as checkboxes in the page, which is exactly the
sort of duplication that goes stale without anyone noticing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Source:
    """One dataset the pipeline can pull in."""

    id: str
    label: str
    provider: str
    contributes: str
    # Config keys to flip, as a path into the config dict. Empty for sources
    # that are always on.
    toggles: tuple[tuple[str, ...], ...] = ()
    # Where in the config the service URL lives, for the reachability check.
    url_path: tuple[str, ...] = ()
    # Used when the URL is not in the config.
    fallback_url: str = ""
    required: bool = False
    note: str = ""
    # What to ask when only checking the service is alive. A feature endpoint
    # without a bbox asks the server to enumerate a whole national dataset:
    # 3DBAG takes fourteen seconds to answer that, which a reachability probe
    # reads as an outage. The collection metadata answers in three.
    probe_url: str = ""
    # A second service carrying the same data, which the stage falls back to on
    # its own. The source is only down when neither answers -- treating the
    # first as decisive would abort runs that would have finished.
    backup_probe_url: str = ""
    # A source whose outage should not stop a run: it adds detail to a model
    # that is complete without it, and its stage carries on when it fails.
    soft: bool = False
    # Whether a run asked for without saying starts with this source on. Off
    # for a source that needs something of the person first, such as a key.
    default_on: bool = True

    def url(self, config: dict) -> str:
        node: Any = config
        for key in self.url_path:
            if not isinstance(node, dict) or key not in node:
                return self.fallback_url
            node = node[key]
        return str(node) if self.url_path else self.fallback_url

    def probe(self, config: dict) -> str:
        return self.probe_url or self.url(config)

    def probes(self, config: dict) -> tuple[str, ...]:
        """Every URL that would satisfy this source, best first."""
        return tuple(u for u in (self.probe(config), self.backup_probe_url) if u)


# Ordered as they appear in a run.
SOURCES: tuple[Source, ...] = (
    Source(
        id="terrain",
        label="Terrain (AHN)",
        provider="PDOK",
        contributes="ground heights, and the canopy model trees are measured against",
        url_path=("terrain", "wcs_url"),
        required=True,
    ),
    Source(
        id="aerial",
        label="Aerial imagery",
        provider="PDOK / Beeldmateriaal",
        contributes="the photo draped over the ground and the roofs",
        url_path=("aerial", "wms_url"),
        required=True,
    ),
    Source(
        id="buildings",
        label="Buildings (3DBAG)",
        provider="TU Delft / Kadaster",
        contributes="building geometry at LoD 2.2, with real roof shapes",
        url_path=("buildings", "api_url"),
        required=True,
        probe_url="https://api.3dbag.nl/collections/pand",
        # The API being down is not the same as the buildings being
        # unavailable: the identical LoD2.2 data is published as static tiles
        # on a different host, and the run falls through to those on its own.
        backup_probe_url="https://data.3dbag.nl/api/BAG3D/wfs",
    ),
    Source(
        id="usage",
        label="Building function (BAG)",
        provider="PDOK",
        contributes="what each building is for, which picks its ground storey, and its address",
        toggles=(("usage", "enabled"),),
        fallback_url="https://service.pdok.nl/lv/bag/wfs/v2_0",
    ),
    Source(
        id="trees",
        label="Trees (BGT)",
        provider="PDOK",
        contributes="tree positions, given heights from AHN",
        toggles=(("trees", "enabled"),),
        url_path=("trees", "api_url"),
    ),
    Source(
        id="water",
        label="Water surfaces (BGT)",
        provider="PDOK",
        contributes="canal outlines, replacing the interpolated bulge in the DTM",
        toggles=(("surfaces", "water"),),
        url_path=("trees", "api_url"),
        note="same service as the other BGT layers",
    ),
    Source(
        id="land_cover",
        label="Land cover (BGT)",
        provider="PDOK",
        contributes="road, green and paved classes, exported and blended into the aerial",
        toggles=(("surfaces", "land_cover"),),
        url_path=("trees", "api_url"),
    ),
    Source(
        id="furniture",
        label="Street furniture (BGT)",
        provider="PDOK",
        contributes=(
            "lampposts, bollards, sign posts, benches, bus shelters, "
            "advertising columns, art and monuments, playgrounds, cabinets, "
            "waste points, flagpoles and catenary masts, litter bins, "
            "containers, cameras, direction signs, billboards, parking "
            "meters, toilets, fountains and lamps on facades; bicycle racks, "
            "post boxes and the rest from OpenStreetMap where the BGT has none"
        ),
        toggles=(("furniture", "enabled"),),
        url_path=("trees", "api_url"),
    ),
    Source(
        id="osm",
        label="Street details (OpenStreetMap)",
        provider="OpenStreetMap",
        contributes=(
            "café terraces, statues and memorials, flights of steps, and the "
            "benches, bins, bicycle racks, fountains and post boxes a "
            "municipality does not register"
        ),
        toggles=(("furniture", "osm"),),
        url_path=("furniture", "osm_url"),
        fallback_url="https://api.openstreetmap.org/api/0.6/map",
        probe_url="https://api.openstreetmap.org/api/0.6/capabilities",
        note="© OpenStreetMap contributors, ODbL",
        soft=True,
    ),
    Source(
        id="signs",
        label="Traffic signs (NDW)",
        provider="NDW",
        contributes=(
            "every traffic sign with its code, its number and the plates "
            "under it, on rebuilt poles, turned to face its own road"
        ),
        toggles=(("signs", "enabled"),),
        url_path=("signs", "api_url"),
        # The bare endpoint streams every sign in the country; a municipality
        # that does not exist answers in a second.
        probe_url=(
            "https://data.ndw.nu/api/rest/static-road-data/traffic-signs/v5/"
            "current-state?countyCode=GM0000"
        ),
        # Without NDW the furniture stage's BGT sign posts stay, bare. The
        # same URL the other BGT layers probe, so the host is asked once.
        backup_probe_url=(
            "https://api.pdok.nl/lv/bgt/ogc/v1/collections/vegetatieobject_punt/items"
        ),
        note="sign artwork from Wikimedia Commons, drawn here when that is unreachable",
    ),
    Source(
        id="markings",
        label="Lanes and crossings (OpenStreetMap)",
        provider="OpenStreetMap",
        contributes=(
            "lane lines from the lane count, zebras and dashed crossings, "
            "and the white blocks on speed humps"
        ),
        toggles=(("traffic", "markings"),),
        fallback_url="https://api.openstreetmap.org/api/0.6/map",
        probe_url="https://api.openstreetmap.org/api/0.6/capabilities",
        soft=True,
        note="ODbL: credited in ATTRIBUTION.txt when used",
    ),
    Source(
        id="signals",
        label="Traffic lights (BGT)",
        provider="PDOK",
        contributes=(
            "a signal head on every surveyed signal pole, and on the junctions "
            "OpenStreetMap tags as signalled where none was surveyed"
        ),
        toggles=(("traffic", "signals"),),
        url_path=("trees", "api_url"),
    ),
    Source(
        id="covers",
        label="Manholes and gullies (BGT)",
        provider="PDOK",
        contributes="manhole lids and gully grates, flat on the road",
        toggles=(("traffic", "covers"),),
        url_path=("trees", "api_url"),
    ),
    Source(
        id="chargers",
        label="Charging points (NDW)",
        provider="NDW",
        contributes="public charging points, one pillar per two connectors",
        toggles=(("furniture", "chargers"),),
        fallback_url="https://opendata.ndw.nu/charging_point_locations.geojson.gz",
        # The file is five megabytes; the directory listing answers the same
        # question in a few kilobytes.
        probe_url="https://opendata.ndw.nu/",
        soft=True,
    ),
    Source(
        id="barriers",
        label="Walls, fences and hedges (BGT)",
        provider="PDOK",
        contributes=(
            "garden walls, fences, quay walls, noise barriers, hedges, "
            "entrance steps, awnings and small outbuildings"
        ),
        toggles=(("barriers", "enabled"),),
        url_path=("trees", "api_url"),
    ),
    Source(
        id="vehicles",
        label="Cars and boats (BGT)",
        provider="PDOK",
        contributes=(
            "cars laid out in the parking bays, boats moored between the "
            "mooring posts"
        ),
        toggles=(("vehicles", "cars"), ("vehicles", "boats")),
        url_path=("trees", "api_url"),
        note="boats need water surfaces on too",
    ),
    Source(
        id="structures",
        label="Bridges and tunnels (BGT)",
        provider="PDOK",
        contributes=(
            "bridge decks and the piers under them, and tunnels below ground"
        ),
        toggles=(("structures", "bridges"), ("structures", "tunnels")),
        url_path=("trees", "api_url"),
        note="deck heights come from the AHN surface model",
    ),
    Source(
        id="waterworks",
        label="Bridges, locks and weirs (water boards)",
        provider="Het Waterschapshuis",
        contributes=(
            "the underside height, opening and material of every bridge the "
            "water boards register, so masonry bridges get their arches; lock "
            "gates and weirs"
        ),
        toggles=(("structures", "water_boards"),),
        fallback_url="https://api.pdok.nl/hwh/waterschappen-kunstwerken-imwa/ogc/v2",
        soft=True,
    ),
    Source(
        id="landmarks",
        label="Churches and monuments (TOP10NL, RCE)",
        provider="Kadaster / Rijksdienst voor het Cultureel Erfgoed",
        contributes=(
            "which buildings are churches, towers and car parks, and which are "
            "rijksmonumenten, so they get the facade that fits"
        ),
        toggles=(("facade", "landmarks"),),
        fallback_url="https://api.pdok.nl/kadaster/brt-top10nl/ogc/v1",
        soft=True,
    ),
    Source(
        id="rails",
        label="Railways (BGT)",
        provider="PDOK",
        contributes="railway, tram and metro track, on its own ballast bed",
        toggles=(("rails", "enabled"),),
        url_path=("trees", "api_url"),
    ),
    Source(
        id="mapillary",
        label="Street photos (Mapillary)",
        provider="Mapillary",
        contributes=(
            "street-level photos that show what each facade looks like: how "
            "many storeys and windows, what colour; the paving's colour; and "
            "the shop signs, bins, bike racks and signs its detectors found"
        ),
        toggles=(("photos", "mapillary"),),
        url_path=("photos", "mapillary_url"),
        fallback_url="https://graph.mapillary.com",
        note=(
            "needs a free access token in MAPILLARY_TOKEN; photos are "
            "CC BY-SA 4.0"
        ),
        soft=True,
        default_on=False,
    ),
)

BY_ID = {source.id: source for source in SOURCES}


def enabled_sources(config: dict) -> list[Source]:
    """Which sources a config actually uses."""
    active = []
    for source in SOURCES:
        if source.required or not source.toggles:
            active.append(source)
            continue
        if any(_read(config, path) for path in source.toggles):
            active.append(source)
    return active


def _read(config: dict, path: tuple[str, ...]) -> Any:
    node: Any = config
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def apply_selection(config: dict, selected: set[str]) -> dict:
    """Turn the optional sources on or off to match `selected`.

    Required sources are left alone: a model without terrain, imagery or
    buildings is not a model.
    """
    for source in SOURCES:
        if source.required or not source.toggles:
            continue
        wanted = source.id in selected
        for path in source.toggles:
            node = config
            for key in path[:-1]:
                node = node.setdefault(key, {})
            node[path[-1]] = wanted
    return config


def health_targets(config: dict, sources: list[Source] | None = None) -> dict[str, str]:
    """Distinct URLs to probe, keyed by the sources that depend on each.

    Five of the eight sources sit behind the same two hosts, so probing per
    source would ask the same server the same question repeatedly and make an
    outage look like several separate failures.
    """
    targets: dict[str, list[str]] = {}
    for source in sources if sources is not None else list(SOURCES):
        for url in source.probes(config):
            targets.setdefault(url, []).append(source.id)
    return {url: ",".join(ids) for url, ids in targets.items()}


def down_sources(
    config: dict, reachable: dict[str, bool], sources: list[Source] | None = None
) -> list[Source]:
    """The sources with nothing left to fall back on.

    A source with a backup is only down when both are, which is the difference
    between "3DBAG's API is down" and "you cannot build buildings today".
    """
    out = []
    for source in sources if sources is not None else list(SOURCES):
        urls = source.probes(config)
        if urls and not any(reachable.get(url, False) for url in urls):
            out.append(source)
    return out


__all__ = [
    "BY_ID",
    "SOURCES",
    "Source",
    "apply_selection",
    "down_sources",
    "enabled_sources",
    "health_targets",
]
