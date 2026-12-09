"""Headless checks over the pipeline output.

Nearly everything that goes wrong in a geometric pipeline is a coordinate or a
scale mistake, and those always show up in the numbers. These checks run without
anyone looking at the model, so a bad run reports itself.

Each module holds the checks on one subject, and `report` the report they
all write into. `pipeline.py` runs them in turn.
"""
