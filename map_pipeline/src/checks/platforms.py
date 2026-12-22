"""Checks on the station platforms."""

from __future__ import annotations

import numpy as np

from .report import CheckReport


# How far the ballast beside a platform may sit off the survey: a median
# within the survey's own few centimetres, and most of it within a hand.
STATION_TRACK_MEDIAN_M = 0.05
STATION_TRACK_P90_M = 0.15


def check_platforms(report: CheckReport, platforms, terrain, *, furniture=None) -> None:
    """A platform stands its height over the rail, and the ground under it,
    and what stands on it stands on its top."""
    if platforms is None or not len(platforms):
        return
    counts = platforms.counts
    report.add(
        "platforms_built",
        True,
        f"{len(platforms)} platforms, {counts.get('area_m2', 0):.0f} m2 and "
        f"{counts.get('edge_m', 0):.0f} m of edge; "
        f"{counts.get('built_on_a_viaduct', 0)} of them on a viaduct and "
        f"{counts.get('tram_stops_built', 0)} tram stops; "
        f"{counts.get('skipped_no_train_track', 0)} outlines with no track "
        f"beside them, {counts.get('skipped_not_at_grade', 0)} below the ground",
    )
    # The step from the platform into the train: the one height that matters
    # to anyone getting on.
    step = np.asarray(platforms.edge_top, dtype=np.float64) - np.asarray(
        platforms.edge_rail_top, dtype=np.float64
    )
    if len(step):
        # Each its own: a tram stop stands lower over its rail than a train's.
        wanted = np.asarray(getattr(platforms, "edge_above", ()), dtype=np.float64)
        if len(wanted) != len(step):
            wanted = np.full(len(step), float(platforms.above_rail_m))
        off = np.abs(step - wanted)
        heights = " and ".join(f"{h:.2f}" for h in sorted(set(np.round(wanted, 2))))
        report.add(
            "platforms_above_rail",
            bool(np.isfinite(step).all() and (off <= 0.02).all()),
            f"edge {np.nanmax(off):.3f} m at most off the height over the rail top beside it, "
            f"{heights} m, at {len(step)} points",
        )
    # The track beside the platforms on the survey: the bed's top is what the
    # survey sees there. Read afresh at the track, so a profile that drifted
    # off it, or a track laid on the ground as drawn after all, shows.
    drawn = np.asarray(platforms.track_rail_top, dtype=np.float64)
    survey = np.asarray(platforms.track_survey, dtype=np.float64)
    if len(drawn):
        from ..rails import KIND_TRAIN, PROFILES

        gap = drawn - PROFILES[KIND_TRAIN].rail_height - survey
        known = np.isfinite(gap)
        if known.any():
            off = np.abs(gap[known])
            median, p90 = float(np.median(off)), float(np.percentile(off, 90))
            report.add(
                "station_track_on_survey",
                median <= STATION_TRACK_MEDIAN_M and p90 <= STATION_TRACK_P90_M,
                f"the ballast beside the platforms is {np.median(gap[known]):+.2f} m off the "
                f"survey (median), {median:.2f} m either way, {p90:.2f} m at the 90th "
                f"percentile, at {int(known.sum())} points",
            )
    # Nothing of the survey's old bump through the top or the ballast.
    xy = np.asarray(platforms.probe_xy, dtype=np.float64).reshape(-1, 2)
    if len(xy) and terrain is not None:
        shown = np.asarray(terrain.surface(xy[:, 0], xy[:, 1]), dtype=np.float64)
        over = shown - np.asarray(platforms.probe_limit, dtype=np.float64)
        # Behind a tunnel's mouth there is no ground drawn to show through:
        # what is read there is the hole's lid (`tunnels.hole_lid`), for
        # standing things on, which the platforms do not lower.
        opened = getattr(getattr(terrain, "mesh", None), "opened", None)
        holed = np.zeros(len(xy), dtype=bool)
        if opened is not None:
            import shapely

            holed = shapely.contains_xy(opened, xy[:, 0], xy[:, 1])
            over[holed] = np.nan
        # Over a tunnel the ground stops at its ceiling: where the track runs
        # lower than that, it shows through the bed on purpose, rather than
        # inside the tube. Said, with how far, not failed.
        held = np.asarray(getattr(platforms, "probe_held", ()), dtype=bool)
        held = held if len(held) == len(xy) else np.zeros(len(xy), dtype=bool)
        held &= np.isfinite(over)
        held_through = over[held]
        over[held] = np.nan
        known = np.isfinite(over)
        through = int((over[known] > 0.01).sum())
        unread = int(holed.sum())
        notes = []
        if unread:
            notes.append(f"{unread} points over a tunnel mouth, where no ground is drawn")
        if held.any():
            shows = held_through[held_through > 0.01]
            notes.append(
                f"{int(held.sum())} points over a tunnel, where the ground stops at its ceiling"
                + (f" and shows through the bed at {len(shows)}, by up to {shows.max():.2f} m"
                   if len(shows) else "")
            )
        report.add(
            "ground_under_platforms",
            through == 0,
            (
                f"the ground stays under the platform tops and the ballast beside them at "
                f"{int(known.sum())} points"
                if through == 0
                else f"the ground shows through at {through} of {int(known.sum())} points, "
                f"by up to {over[known].max():.2f} m"
            )
            + (f" ({'; '.join(notes)})" if notes else ""),
        )
    # Benches, bins and lamps on the platform's top, not in it or over it.
    if furniture is not None and len(furniture) and hasattr(platforms, "top_at"):
        xy = np.asarray(furniture.xy, dtype=np.float64).reshape(-1, 2)
        top = platforms.top_at(xy[:, 0], xy[:, 1])
        on = np.isfinite(top)
        if on.any():
            off = np.abs(np.asarray(furniture.ground_z_nap, dtype=np.float64)[on] - top[on])
            report.add(
                "furniture_on_platforms",
                bool((off <= 0.01).all()),
                f"{int(on.sum())} objects on the platforms, within {off.max():.2f} m of the top",
            )


# How the pipeline runs these: (rank in validation.json, call with the run).
CHECKS = (
    (180, lambda report, run: check_platforms(
        report, run.works.platforms if run.want.platforms else None, run.survey.terrain,
        furniture=run.objects.furniture if run.want.furniture else None,
    )),
)
