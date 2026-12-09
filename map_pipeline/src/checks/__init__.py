"""Headless checks over the pipeline output.

Nearly everything that goes wrong in a geometric pipeline is a coordinate or a
scale mistake, and those always show up in the numbers. These checks run without
anyone looking at the model, so a bad run reports itself.

Each module holds the checks on one subject, and `report` the report they all
write into. Each lists in `CHECKS` how the pipeline runs its checks: pairs
of a rank and a call that gets the report and the run (`src.stages.Run`) and
reads off the run what it checks and whether it applies. `run_checks` finds
them all and runs them in order of rank, which is their order in
validation.json; a check added to a module's list, or a new module here,
runs without an edit anywhere else.
"""

from __future__ import annotations

import importlib
import pkgutil

from .aerial import check_aerial
from .barriers import check_barriers
from .buildings import check_buildings, check_buildings_on_terrain, check_passages
from .export import check_export, check_fbx_reimport, check_web_view
from .furniture import check_furniture
from .guardrails import check_guardrails
from .harbour import check_harbour
from .layered import check_layered
from .photos import check_photo_textures, check_street_photos
from .platforms import check_platforms
from .rails import check_rails
from .report import Check, CheckReport, write_report
from .roofs import check_roof_atlas
from .signs import check_signs
from .structures import check_structures
from .surfaces import check_surfaces
from .terrain import check_bbox, check_built_terrain, check_terrain, check_terrain_mesh
from .traffic import check_traffic
from .trees import check_trees


def run_checks(report: CheckReport, run) -> CheckReport:
    """Every check the modules here list, in order of rank."""
    found = []
    for info in pkgutil.iter_modules(__path__):
        module = importlib.import_module(f"{__name__}.{info.name}")
        found.extend(getattr(module, "CHECKS", ()))
    for _, check in sorted(found, key=lambda pair: pair[0]):
        check(report, run)
    return report


__all__ = [
    "Check", "CheckReport", "run_checks", "write_report", "check_aerial", "check_barriers",
    "check_bbox", "check_buildings", "check_buildings_on_terrain",
    "check_built_terrain", "check_export", "check_fbx_reimport", "check_furniture",
    "check_guardrails", "check_harbour", "check_layered", "check_passages",
    "check_photo_textures", "check_platforms", "check_rails", "check_roof_atlas",
    "check_signs", "check_street_photos", "check_structures", "check_surfaces",
    "check_terrain", "check_terrain_mesh", "check_traffic", "check_trees",
    "check_web_view",
]
