"""Checks for the parts that are easy to get subtly wrong.

One file per source module: `src/<m>.py` in `test_<m>.py`, `src/checks/<m>.py`
in `test_checks_<m>.py`, `blender/scene/<m>.py` in `test_scene_<m>.py`. What
several files share is in `helpers.py`.

Run everything (network tests included), from map_pipeline/:

    python -m unittest discover -s tests -t .

Run only the offline tests:

    TERREINLAB_OFFLINE=1 python -m unittest discover -s tests -t .

Run one file:

    python -m unittest tests.test_layered
"""
