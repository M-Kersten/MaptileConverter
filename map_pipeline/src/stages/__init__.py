"""The stages the work packages own, and the run they share.

`pipeline.py` keeps the order of the stages, their timings and the inputs
several of them read. What a stage of the ground and its structures does
(package A) is a call into `ground.py` or `structures.py` here; what a stage
of the buildings does (package B) is a call into `buildings.py`. Each call
gets one argument, the `Run`, reads what it needs off it and sets what it
makes on it, for the stages after it and for the checks (`src/checks/`,
which read the run too). Each package's `scene` and `metadata` (in
`ground.py` and `buildings.py`) return its blocks of `scene.json` and
`metadata.json`, which the pipeline writes without looking inside, and its
`credits` the sources its stages drew from.

What a run makes is kept in five records, one for each layer of the model,
and each layer builds on the ones before it: the `Survey` (what was
measured), the `Layout` (the plan in two dimensions, and the tracks' beds),
the `Ground`, the `Works` (walls, bridges, tunnels, rails and platforms) and
the `Objects` (buildings, trees, signs and the rest). Inside the `Ground` the
streets' heights come first (`streets.py`): the grid, the surfaces and the
decks over water are all laid to them, and the buildings only then. Each
field starts as what a run with its stage off has. A stage that makes
something new adds a field to its layer's record; a name that is in none of
them is an error, not a new field.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable

from ..barriers import BarrierSet
from ..furniture import FurnitureSet
from ..guardrails import GuardrailSet
from ..harbour import HarbourSet
from ..platforms import PlatformSet, StationPlan
from ..rails import RailSet
from ..roofs import RoofAtlas
from ..signs import SignSet
from ..street_photos import StreetPhotoResult
from ..structures import StructureSet
from ..traffic import TrafficSet
from ..trees import TreeSet
from ..usage import UsageSet

if TYPE_CHECKING:
    import argparse

    from ..buildings import BuildingSet
    from ..config import PipelineConfig
    from ..elevation import TerrainResult
    from ..facade_observed import ObservedPlan
    from ..facades.parts import PartMesh
    from ..facades.walls import WallMesh, WallPlan
    from ..imagery import AerialResult
    from ..layered import LayeredGround
    from ..osm import OsmSet
    from ..osm_ways import OsmData
    from ..plan import Plan
    from ..structures import DeckPlan
    from ..street_sheet import StreetSheet
    from ..surfaces import SurfaceSet
    from ..track_profile import TrackProfiles
    from ..tunnels import TunnelPlan
    from ..werf import WerfSet


@dataclass(slots=True)
class Survey:
    """What was measured or mapped, as it was read."""

    terrain: TerrainResult | None = None  # the AHN's bare earth
    aerial: AerialResult | None = None
    surface_at: Callable | None = None  # the AHN surface model's sampler
    level_dsm: Path | None = None  # the surface model the water levels are read off
    street_osm: OsmData | None = None  # OpenStreetMap's roads, nodes and buildings
    osm: OsmSet | None = None  # OpenStreetMap's street furniture
    street_photos: StreetPhotoResult = field(default_factory=StreetPhotoResult)


@dataclass(slots=True)
class Layout:
    """The plan in two dimensions, read once, and the profiles along it."""

    bgt: Plan | None = None  # the BGT, with the role of each part
    usage: UsageSet = field(default_factory=UsageSet)  # the BAG's use of each building
    track_profiles: TrackProfiles | None = None  # the tracks' beds
    plan_tracks: Callable | None = None  # plans them again, with the decks as built


@dataclass(slots=True)
class Ground:
    """The ground and what lies on it: roads, paving, green and water."""

    surfaces: SurfaceSet | None = None
    canal_decks: tuple = ()  # the decks over water, for the ground under them
    streets: StreetSheet | None = None  # the heights of the streets and the decks they cross
    held: list = field(default_factory=list)  # the walls the ground drops at (`profiles.holding_walls`)
    laid_at: Callable | None = None  # the ground as laid where the survey saw none (`ground._laid_at`)
    ground_layers: LayeredGround | None = None
    harbour: HarbourSet = field(default_factory=HarbourSet)
    werf: WerfSet | None = None
    guardrails: GuardrailSet = field(default_factory=GuardrailSet)
    mouths_cut: dict | None = None  # the tunnel mouths cut into the ground
    paving_seen: dict = field(default_factory=dict)  # the paving's colours in the street photos
    paving_entry: dict = field(default_factory=dict)


@dataclass(slots=True)
class Works:
    """Walls, bridges, tunnels, rails and platforms."""

    early_tunnels: TunnelPlan | None = None  # planned before the ground, round their mouths
    approaches: dict = field(default_factory=dict)  # dug into the survey, which predates them
    bridge_parts: list = field(default_factory=list)  # the BGT's decks and piers, read once
    deck_plan: DeckPlan | None = None
    deck_at: Callable | None = None  # the decks' top (`DeckPlan.at`)
    barriers: BarrierSet = field(default_factory=BarrierSet)
    fence_texture: Path | None = None
    structures: StructureSet = field(default_factory=StructureSet)
    rails: RailSet = field(default_factory=RailSet)
    rail_texture: Path | None = None
    station: StationPlan = field(default_factory=StationPlan)
    platforms: PlatformSet = field(default_factory=PlatformSet)


@dataclass(slots=True)
class Objects:
    """What stands on the rest: buildings, trees, signs, lights and furniture."""

    buildings: BuildingSet | None = None
    landmarks: list | None = None
    landmark_shapes: dict = field(default_factory=dict)
    landmark_file: Path | None = None
    roof_atlas: RoofAtlas = field(
        default_factory=lambda: RoofAtlas(None, note="switched off (buildings.roof_cm is 0)")
    )
    roof_colours: list = field(default_factory=list)
    observed_plan: ObservedPlan | None = None
    photo_textures: dict | None = None
    passage_texture: Path | None = None
    facades: dict | None = None
    wall_plan: WallPlan | None = None
    walls: WallMesh | None = None
    parts: PartMesh | None = None
    wall_faces: list | None = None
    trees: TreeSet = field(default_factory=TreeSet)
    signs: SignSet = field(default_factory=SignSet)
    traffic: TrafficSet = field(default_factory=TrafficSet)
    furniture: FurnitureSet = field(default_factory=FurnitureSet)
    furniture_texture: Path | None = None


@dataclass(slots=True)
class Run:
    """One run of the pipeline, as its stages share it: the settings, where
    it works, which optional stages run (`want.trees`, `want.structures` and
    the rest), the five layers' records, and the material tables the stages
    have made (`structures.table_set`)."""

    config: PipelineConfig
    args: argparse.Namespace
    work_dir: Path
    out_dir: Path
    want: SimpleNamespace = field(default_factory=SimpleNamespace)
    survey: Survey = field(default_factory=Survey)
    layout: Layout = field(default_factory=Layout)
    ground: Ground = field(default_factory=Ground)
    works: Works = field(default_factory=Works)
    objects: Objects = field(default_factory=Objects)
    table_sets: dict = field(default_factory=dict)


__all__ = ["Ground", "Layout", "Objects", "Run", "Survey", "Works"]
