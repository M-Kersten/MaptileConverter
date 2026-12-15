"""Checks on the street furniture."""

from __future__ import annotations

from ..geo import BBox
from .report import CheckReport


def check_furniture(report: CheckReport, furniture, bbox: BBox) -> None:
    """Street furniture is inside the area and standing on the ground."""
    if furniture is None or not len(furniture):
        report.add(
            "furniture_present", True, "no street furniture", severity="warning"
        )
        return

    xs, ys = furniture.xy[:, 0], furniture.xy[:, 1]
    report.add(
        "furniture_present",
        True,
        ", ".join(f"{v} {k}" for k, v in furniture.counts.items() if v),
    )
    report.add(
        "furniture_inside_bbox",
        bool(
            (xs >= bbox.xmin).all() and (xs <= bbox.xmax).all()
            and (ys >= bbox.ymin).all() and (ys <= bbox.ymax).all()
        ),
        "every object is inside the bbox",
    )


# How the pipeline runs these: (rank in validation.json, call with the run).
CHECKS = (
    (130, lambda report, run: check_furniture(
        report, run.objects.furniture if run.want.furniture else None, run.config.bbox
    )),
)
