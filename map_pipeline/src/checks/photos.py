"""Checks on the street photos and the walls that wear them."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .report import CheckReport


def check_street_photos(report: CheckReport, result) -> None:
    """Warnings only: the photos add detail to a model complete without them.

    A pose is checked for being believable -- on the ground, upright -- since
    a photo placed in the wrong spot does not fail, it quietly reads the
    wrong wall.
    """
    for problem in result.problems:
        report.add("street_photos_source", False, problem, severity="warning")
    report.add(
        "street_photos_found",
        bool(result.photos),
        f"{len(result.photos)} photos around the area",
        severity="warning",
    )
    if not result.photos:
        return

    # Upright: a camera's image-down axis should point mostly down. A pose
    # with it pointing sideways or up is a rotation read the wrong way round.
    downs = np.array([p.rotation[1] for p in result.photos])
    tilted = int((downs[:, 2] > -0.5).sum())
    report.add(
        "street_photos_upright",
        tilted == 0,
        f"{tilted} of {len(result.photos)} cameras are tilted more than 60 "
        f"degrees off upright",
        severity="warning",
    )
    unplaced = [p.id for p in result.photos if "no terrain under the camera" in p.notes]
    report.add(
        "street_photos_on_ground",
        not unplaced,
        f"{len(unplaced)} photos have no terrain under them"
        + (f": {', '.join(unplaced[:5])}" if unplaced else ""),
        severity="warning",
    )
    if result.coverage is None:
        return
    stats = result.coverage.stats()
    report.add(
        "street_photos_see_walls",
        stats["photos_seeing_a_wall"] > 0,
        f"{stats['photos_seeing_a_wall']} of {stats['photos']} photos see a wall; "
        f"{100 * stats['share_measurable']:.0f}% of the exposed wall area can be "
        f"measured, {100 * stats['share_texture_ready']:.0f}% can wear a photo",
        severity="warning",
    )


def check_photo_textures(report: CheckReport, textures, out_dir: Path, work_dir: Path) -> None:
    """The walls that wear their photos: pages beside the model, UVs on them.

    A UV off its page shows the next wall's photo, or black; a page left
    behind in work/ leaves the FBX pointing at nothing.
    """
    if textures is None or not len(textures):
        return
    missing = [p.name for p in textures.pages if not (out_dir / p.name).is_file()]
    report.add(
        "photo_texture_pages_exported",
        not missing,
        f"{len(textures.pages)} atlas pages"
        + (f"; missing beside the model: {', '.join(missing)}" if missing else " beside the model"),
    )
    data_path = work_dir / "buildings.npz"
    if not data_path.is_file():
        return
    data = np.load(data_path)
    if "wall_photo_page" not in data.files:
        report.add("photo_texture_uvs", False, "no photo UVs in buildings.npz")
        return
    pages = np.concatenate([data["wall_photo_page"], data["ground_wall_photo_page"]])
    uv = np.concatenate([data["wall_photo_uv"], data["ground_wall_photo_uv"]])[pages >= 0]
    off = int((((uv < -1e-3) | (uv > 1 + 1e-3)).any(axis=(1, 2))).sum()) if len(uv) else 0
    report.add(
        "photo_texture_uvs",
        off == 0 and int((pages >= 0).sum()) > 0,
        f"{int((pages >= 0).sum())} wall triangles wear a photo; {off} have "
        f"texture coordinates off their page",
    )


# How the pipeline runs these: (rank in validation.json, call with the run).
def _street_photos(report: CheckReport, run) -> None:
    if run.want.photos:
        check_street_photos(report, run.survey.street_photos)


def _photo_textures(report: CheckReport, run) -> None:
    if run.want.photos and not run.args.skip_blender:
        check_photo_textures(report, run.objects.photo_textures, run.out_dir, run.work_dir)


CHECKS = ((210, _street_photos), (220, _photo_textures))
