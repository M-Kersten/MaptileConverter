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
`credits` the sources its stages drew from. A stage that needs one more
input reads it off the run; one that makes something new sets it there, and
in its package's `start` when the run reads it whether the stage ran or not.
Neither needs an edit to `pipeline.py`.
"""

from __future__ import annotations

from types import SimpleNamespace


class Run(SimpleNamespace):
    """One run of the pipeline, as its stages share it.

    The pipeline sets `config`, `args`, `work_dir`, `out_dir` and `want`
    (which optional stages run: `want.trees`, `want.structures` and the rest),
    then what its own stages make as they make it: `terrain`, `aerial`,
    `street_osm` (OpenStreetMap's roads, nodes and buildings, or None),
    `surface_at` (the surface model's sampler, or None), `trees`,
    `street_photos`, `signs`, `traffic`, `furniture`, `furniture_texture`
    and `osm`. What the packages set is listed in their modules.
    """


__all__ = ["Run"]
