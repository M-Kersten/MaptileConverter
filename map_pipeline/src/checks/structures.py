"""Checks on the bridges and tunnels."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .report import CheckReport

# The share of the decks' ends that has to meet the street (`decks.END_MET_M`).
END_MET_SHARE = 0.95


def ground_under_decks(terrain, x, y) -> np.ndarray:
    """The ground a deck crosses, at RD points: the bare-earth survey where it
    saw the ground there, and where it did not, the ground as built.

    The survey sees no ground under a bridge. Its grid is drawn in across the
    gap from the streets either side, a ridge at street height over the
    canal; at the Oudegracht's bridges that ridge stood 0.6 m over decks
    whose height the surface model confirms, four metres above the canal bed
    the model has under them, and the check failed on it at 96.2 %. Where
    the survey did see the ground, a deck under it is buried.
    """
    from ..elevation import raster_sampler

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    seen = np.full(len(x), np.nan)
    path = getattr(terrain, "geotiff_path", None)
    if path is not None and Path(path).is_file():
        seen = np.asarray(raster_sampler(path)(x, y), dtype=np.float64)
    drawn = np.asarray(terrain.ground(x, y), dtype=np.float64)
    return np.where(np.isfinite(seen), seen, drawn)


def ground_through_decks(tops, layers) -> tuple[float, float]:
    """The m2 of the decks' tops the ground as built comes up through, and of
    all of them: `tops` are the decks' own triangles that look up, and the
    streets on them are `layers.storey`. Read at three points in each. The
    terrain and the grass: a street that lies over a deck's end is that street."""
    from ..layered import GRASS, TERRAIN

    tops = [np.asarray(tops, dtype=np.float64).reshape(-1, 3, 3)]
    storey = getattr(layers, "storey", None)
    if storey is not None and len(storey):
        own = np.vstack([layers.mesh.vertices, storey.vertices])
        faces = np.where(storey.faces >= 0, storey.faces, len(layers.mesh.vertices) - 1 - storey.faces)
        tops.append(own[faces])
    tops = np.concatenate(tops)
    ab, ac = tops[:, 1] - tops[:, 0], tops[:, 2] - tops[:, 0]
    area = 0.5 * np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
    through = 0.0
    bare = np.isin(np.asarray(layers.mesh.face_kind), (TERRAIN, GRASS))
    locator, (_, owner) = layers.mesh.locator(), layers.mesh.triangles()
    for weights in np.full((3, 3), 1.0 / 6.0) + 0.5 * np.eye(3):
        at = np.einsum("k,nkj->nj", weights, tops)
        with np.errstate(invalid="ignore"):
            up = np.asarray(layers.surface_at(at[:, 0], at[:, 1])) > at[:, 2] + 0.01
        found, _ = locator.locate(at[:, 0], at[:, 1])
        up &= (found >= 0) & bare[owner[found]]
        through += float(area[up].sum()) / 3.0
    return through, float(area.sum())


def check_structures(report: CheckReport, structures, terrain) -> None:
    """Bridges are above what they cross; tunnels are below it."""
    from ..structures import (
        KIND_DECK, KIND_PIER, KIND_TUNNEL_ROAD, KIND_TUNNEL_WALL,
    )

    if structures is None or not len(structures):
        report.add(
            "structures_present", True, "no bridges or tunnels here",
            severity="warning",
        )
        return

    report.add(
        "structures_present",
        True,
        f"{structures.count_of(KIND_DECK)} decks, "
        f"{structures.count_of(KIND_PIER)} piers, "
        f"{structures.count_of(KIND_TUNNEL_ROAD)} tunnel parts",
    )

    measured = int(structures.counts.get("decks_measured_from_dsm", 0))
    guessed = int(structures.counts.get("decks_without_a_reading", 0))
    if measured or guessed:
        report.add(
            "deck_heights_measured",
            guessed == 0,
            f"{measured} decks took their height from the surface model, "
            f"{guessed} fell back to the ordinal level",
            severity="warning",
        )

    # The reason this exists: a canal bridge stood on a step off the street at
    # its ends, up to 0.8 m, and the Viebrug's deck 0.2 m under one of its
    # streets and over the other.
    ends = float(structures.counts.get("deck_end_m", 0.0))
    if ends > 0:
        met = float(structures.counts.get("deck_end_met_m", 0.0))
        report.add(
            "deck_ends_meet_the_street",
            met >= END_MET_SHARE * ends,
            f"{met:.0f} of {ends:.0f} m of the decks' ends ({100 * met / ends:.1f}%) meet the "
            f"street within 5 cm; the largest step is "
            f"{float(structures.counts.get('deck_end_step_max_m', 0.0)):.2f} m",
        )
    # And this: where the water reached under a deck's end, its railing
    # crossed the street, 15 m of it over a bus lane, a cycle path and a road.
    if "railing_m" in structures.counts:
        across = float(structures.counts.get("railing_across_streets_m", 0.0))
        report.add(
            "no_railing_across_a_street",
            across <= 0.0,
            f"{across:.1f} m of the {float(structures.counts['railing_m']):.0f} m of railing "
            f"along the decks stands across a street",
        )

    if not len(structures.tris):
        return

    decks = structures.tri_kind == KIND_DECK
    # The top of each deck only: its underside sits a deck's depth lower and
    # is meant to be in the ground where the ground rises to an abutment.
    tris = structures.tris
    normal_z = (
        (tris[:, 1, 0] - tris[:, 0, 0]) * (tris[:, 2, 1] - tris[:, 0, 1])
        - (tris[:, 1, 1] - tris[:, 0, 1]) * (tris[:, 2, 0] - tris[:, 0, 0])
    )
    decks &= normal_z > 1e-9
    if decks.any():
        z = structures.tris[decks][:, :, 2]
        centre = structures.tris[decks].reshape(-1, 3)
        ground = ground_under_decks(terrain, centre[:, 0], centre[:, 1])
        # The reason this exists: draping a deck on the terrain sank the
        # Erasmusbrug into the Maas.
        above = float((centre[:, 2] >= ground - 0.5).mean())
        report.add(
            "decks_above_the_ground_they_cross",
            above > 0.98,
            f"{100 * above:.1f}% of deck geometry sits at or above the ground "
            f"under it (as surveyed, or as built where the survey saw none), "
            f"spanning {z.min():.2f} to {z.max():.2f} m NAP",
        )
        layers = getattr(terrain, "layers", None)
        if layers is not None:
            # The reason this exists: the ends of the viaduct over the
            # Maasdeltatunnel's ramp are 3 m deep, and the ground under them came
            # up through the road.
            through, whole = ground_through_decks(structures.tris[decks], layers)
            report.add(
                "the_ground_stays_under_the_decks",
                through <= 2.0,
                f"the ground comes up through {through:.1f} of {whole:.0f} m2 of deck",
                severity="warning",
            )

    tunnels = (structures.tri_kind == KIND_TUNNEL_ROAD)
    if tunnels.any():
        corners = structures.tris[tunnels].reshape(-1, 3)
        ground = terrain.sample(corners[:, 0], corners[:, 1])
        below = ground - corners[:, 2]
        report.add(
            "tunnel_runs_below_the_ground",
            bool((below >= -0.5).all()),
            f"tunnel road runs {below.min():.2f} to {below.max():.2f} m below "
            f"the surface (a drawn profile, not a survey)",
        )

    plan = getattr(structures, "tunnels", None)
    if plan is not None and len(plan):
        mouths = [(t, p) for t in plan.tunnels for p in t.portals]
        report.add(
            "tunnel_mouths_read",
            bool(mouths),
            f"{len(plan)} tunnels, {len(mouths)} mouths read from the survey "
            "(a tunnel cut by the edge of the area has none there)",
            severity="warning",
        )
        if mouths:
            # The reason this exists: the first tunnels started at ground
            # level, eight metres above the measured ramp running into them.
            worst = 0.0
            for tunnel, portal in mouths:
                z = tunnel.floor_at(portal.points[:, 0], portal.points[:, 1])
                z = z[np.isfinite(z)]
                if len(z):
                    worst = max(worst, float(np.abs(z - portal.floor_nap).max()))
            report.add(
                "tunnel_floor_meets_its_mouths",
                worst < 0.5,
                f"the floor at every mouth is within {worst:.2f} m of the cutting "
                "floor the survey read in front of it",
            )

    walls = structures.tri_kind == KIND_TUNNEL_WALL
    if walls.any() and tunnels.any():
        report.add(
            "tunnel_walls_reach_the_road",
            bool(
                structures.tris[walls][:, :, 2].min()
                <= structures.tris[tunnels][:, :, 2].min() + 0.5
            ),
            "tunnel walls run down to the road they enclose",
        )


def check_tracks_over_tunnels(report: CheckReport, rails, plan, profiles) -> None:
    """Every rail head over a tunnel lies on its track's bed as planned
    (`track_profile`), and the tunnel stays a deck under it.

    The reason this exists: over the passage under Utrecht Centraal the
    tracks were laid on the ground as drawn, which the passage's roof had
    lifted a metre over them in a strip across the yard.
    """
    from ..rails import PROFILES
    from ..tunnels import MIN_ROOF_M

    if rails is None or plan is None or not len(plan) or profiles is None:
        return
    off, deck, points = 0.0, np.inf, 0
    for index, xy, top in rails.drawn:
        line = rails.lines[index]
        if line.level != 0 or not profiles.has(index):
            continue
        ceiling = plan.ceiling_at(xy[:, 0], xy[:, 1])
        over = np.isfinite(ceiling)
        if not over.any():
            continue
        shape = PROFILES[line.kind]
        bed = profiles.ground_on(index, xy[over]) + shape.ballast_lift
        off = max(off, float(np.abs(top[over] - shape.rail_height - bed).max()))
        deck = min(deck, float((bed - ceiling[over]).min()))
        points += int(over.sum())
    if not points:
        return
    report.add(
        "tracks_over_tunnels_on_their_beds",
        off < 0.01 and deck >= MIN_ROOF_M,
        f"{points} points of track over a tunnel, at most {off:.3f} m off their bed as "
        f"planned, with at least {deck:.2f} m of deck between the bed and the ceiling",
    )


# How the pipeline runs these: (rank in validation.json, call with the run).
CHECKS = (
    (190, lambda report, run: check_structures(
        report, run.works.structures if run.want.structures else None, run.survey.terrain
    )),
    (191, lambda report, run: check_tracks_over_tunnels(
        report, run.works.rails if run.want.rails else None,
        run.works.structures.tunnels if run.want.structures else None, run.layout.track_profiles,
    )),
)
