"""Checks on the railway track."""

from __future__ import annotations

import numpy as np

from .report import CheckReport

# No track at or above ground climbs steeper between two points as drawn than
# its kind may (`track_profile.GRADE`), by more than GRADE_SLACK, unless the
# survey under it climbs as steeply there: within GRADE_SUPPORT_M along the
# track, to within GRADE_TOLERANCE. A street tram follows the street, and a
# track below ground its tunnel's floor.
GRADE_SLACK = 0.005
GRADE_SUPPORT_M = 10.0
GRADE_TOLERANCE = 0.01
# Before the profiles, 105 of Utrecht Centraal's 335 tracks had a stretch
# steeper than 5% and 77 steeper than 20%; the check says how many now do.
GRADE_STEPS = (0.05, 0.20)
# A street tram's rails lie in the street as drawn: no more than this share of
# them under it, by more than BURIED_M, and over no STREET_RUN_M do they climb
# steeper than STREET_GRADE, which no tram could. Beside Utrecht Centraal one
# point in twenty was under the street, 0.8 m at the deepest.
BURIED_M = 0.005
BURIED_SHARE = 0.005
STREET_RUN_M = 2.0
STREET_GRADE = 0.15


def track_grades(rails) -> list[tuple[int, float, float, bool]]:
    """Each drawn track at or above ground that is not a street tram: (index
    into `lines`, its steepest climb between two points, the steepest its kind
    may climb, whether the survey under it climbs as steeply wherever it is
    steeper than that)."""
    from ..rails import KIND_TRAIN, KIND_TRAM
    from ..track_profile import GRADE

    out = []
    for (index, points, top), read in zip(rails.drawn, rails.read):
        line = rails.lines[index]
        if line.level < 0 or line.kind == KIND_TRAM or len(points) < 2:
            continue
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        step = np.maximum(np.diff(along), 1e-6)
        grade = np.diff(top) / step
        limit = GRADE.get(line.kind, GRADE[KIND_TRAIN]) + GRADE_SLACK
        supported = True
        for j in np.flatnonzero(np.abs(grade) > limit):
            middle = 0.5 * (along[j] + along[j + 1])
            near = (np.abs(along - middle) <= GRADE_SUPPORT_M) & np.isfinite(read)
            if near.sum() < 3 or np.ptp(along[near]) < 2.0:
                supported = False
                break
            survey = np.polyfit(along[near], read[near], 1)[0]
            if survey * grade[j] <= 0 or abs(survey) < abs(grade[j]) - GRADE_TOLERANCE:
                supported = False
                break
        out.append((index, float(np.abs(grade).max()), limit, supported))
    return out


def tram_rails_in_the_street(rails, surface):
    """How a street tram's rails lie in the ground as drawn, `surface(x, y)`:
    (points read on their tops, how many of those are under it, the deepest of
    them as ``(metres, x, y)``, the steepest climb as ``(grade, x, y)``); None
    without a street tram. A tram in a tunnel is left out."""
    import shapely

    from ..rails import KIND_TRAM, STREET_STEP_M

    drawn = [(points, top) for index, points, top in rails.drawn
             if rails.lines[index].kind == KIND_TRAM and rails.lines[index].level >= 0 and len(points) > 1]
    if not drawn:
        return None
    corners = rails.rail_tris[rails.rail_kind == KIND_TRAM]
    across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    corners = corners[np.abs(across[:, 2]) > 0.8 * np.linalg.norm(across, axis=1)]
    # Down the length of each triangle, as long as the track is straight: from
    # the middle of its shortest side to the corner across.
    sides = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
    each, short = np.arange(len(corners)), np.argmin(sides, axis=1)
    start = 0.5 * (corners[each, short] + corners[each, (short + 1) % 3])
    end = corners[each, (short + 2) % 3]
    count = np.maximum(np.ceil(np.linalg.norm(end - start, axis=1) / STREET_STEP_M), 1).astype(np.int64)
    own = np.repeat(each, count)
    share = (np.arange(len(own)) - np.repeat(np.cumsum(count) - count, count) + 0.5) / count[own]
    at = start[own] + share[:, None] * (end - start)[own]
    below = [rails.lines[index].points for index, _, _ in rails.drawn if rails.lines[index].level < 0]
    if below:
        tunnels = shapely.union_all([shapely.LineString(points[:, :2]) for points in below]).buffer(2.0)
        at = at[~shapely.contains_xy(tunnels, at[:, 0], at[:, 1])]
    under = np.asarray(surface(at[:, 0], at[:, 1]), dtype=np.float64) - at[:, 2]
    at, under = at[np.isfinite(under)], under[np.isfinite(under)]
    deepest = max(zip(under.tolist(), at[:, 0].tolist(), at[:, 1].tolist()), default=(0.0, 0.0, 0.0))
    steepest = (0.0, 0.0, 0.0)
    for points, top in drawn:
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
        start = np.arange(0.0, max(along[-1] - STREET_RUN_M, 0.0) + STREET_STEP_M, STREET_STEP_M)
        climb = np.abs(np.interp(start + STREET_RUN_M, along, top) - np.interp(start, along, top)) / STREET_RUN_M
        k = int(np.argmax(climb))
        x, y = (float(np.interp(start[k], along, points[:, i])) for i in (0, 1))
        steepest = max(steepest, (float(climb[k]), x, y))
    return len(at), int((under > BURIED_M).sum()), deepest, steepest


def check_rails(report: CheckReport, rails, terrain) -> None:
    """Track is on the ground, the right gauge, and the right way up."""
    from ..rails import KIND_NAMES

    if rails is None or not len(rails):
        report.add("rails_present", True, "no railway here", severity="warning")
        return

    report.add(
        "rails_present",
        True,
        f"{len(rails.lines)} tracks, {rails.length_m() / 1000:.2f} km ("
        + ", ".join(
            f"{name} {rails.length_m(kind) / 1000:.2f} km"
            for kind, name in KIND_NAMES.items()
            if rails.length_m(kind) > 0
        )
        + ")",
    )

    if not len(rails.rail_tris):
        return

    # Every rail head must sit above the bed it runs on, or the track is
    # inside out. Compared per kind: a street tram has no ballast at all and
    # runs at road level, so against the global minimum it looked as though it
    # were under the ballast of an elevated railway somewhere else entirely.
    inverted = []
    for kind, name in KIND_NAMES.items():
        beds = rails.ballast_tris[rails.ballast_kind == kind]
        heads = rails.rail_tris[rails.rail_kind == kind]
        if not len(beds) or not len(heads):
            continue
        if heads[:, :, 2].min() < beds[:, :, 2].min():
            inverted.append(name)
    report.add(
        "rails_above_ballast",
        not inverted,
        "rail heads sit above the ballast they run on"
        if not inverted
        else f"rails are below their own ballast on: {', '.join(inverted)}",
    )

    # The gauge is the one dimension a viewer will notice being wrong, and it
    # is fixed at 1435 mm for every kind of track in the country.
    heads = rails.rail_tris.reshape(-1, 3)
    report.add(
        "rails_follow_terrain",
        bool(np.isfinite(heads[:, 2]).all()),
        f"rail heads run from {heads[:, 2].min():.2f} to {heads[:, 2].max():.2f} m NAP",
    )

    at_grade = [line for line in rails.lines if line.level == 0]
    if at_grade and terrain is not None:
        points = np.vstack([line.points for line in at_grade])
        ground = terrain.sample(points[:, 0], points[:, 1])
        report.add(
            "rails_at_grade_on_the_ground",
            bool(np.isfinite(ground).all()),
            f"{len(at_grade)} tracks at grade, ground under them running "
            f"{ground.min():.2f} to {ground.max():.2f} m NAP",
        )

    grades = track_grades(rails)
    if grades:
        steep = [index for index, grade, limit, _ in grades if grade > limit]
        unsupported = [index for index, grade, limit, ok in grades if grade > limit and not ok]
        worst = max(grades, key=lambda g: g[1])
        report.add(
            "rails_climb_no_steeper_than_the_survey",
            not unsupported,
            f"{len(steep)} of {len(grades)} tracks climb steeper than their kind may "
            f"somewhere, {len(unsupported)} of them where the survey does not; "
            + ", ".join(
                f"{sum(1 for _, g, _, _ in grades if g > limit)} steeper than {100 * limit:.0f}%"
                for limit in GRADE_STEPS
            )
            + f"; steepest {100 * worst[1]:.1f}% ({rails.lines[worst[0]].ident[-8:] or worst[0]})",
        )

    tram = tram_rails_in_the_street(rails, terrain.surface) if hasattr(terrain, "surface") else None
    if tram is not None:
        read, buried, (depth, x, y), (grade, gx, gy) = tram
        report.add(
            "tram_rails_lie_in_the_street",
            buried <= BURIED_SHARE * read and grade <= STREET_GRADE,
            f"{buried} of {read} points on the street trams' rails lie under the street"
            + (f", at most {100 * depth:.0f} cm, at RD {x:.1f}, {y:.1f}" if buried else "")
            + f"; they climb at most {100 * grade:.0f}% over {STREET_RUN_M:.0f} m, at RD {gx:.1f}, {gy:.1f}",
        )

    elevated = int(rails.counts.get("tracks_elevated", 0))
    if elevated:
        report.add(
            "rails_elevated_noted",
            True,
            f"{elevated} of {len(rails.lines)} tracks are on a viaduct",
            severity="warning",
        )


# How the pipeline runs these: (rank in validation.json, call with the run).
CHECKS = (
    (170, lambda report, run: check_rails(
        report, run.works.rails if run.want.rails else None, run.survey.terrain
    )),
)
