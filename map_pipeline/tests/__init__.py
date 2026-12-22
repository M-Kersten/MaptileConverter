"""Checks for the parts that are easy to get subtly wrong.

One file per module under test; what more than one file uses is in
helpers.py. Run everything, from map_pipeline/ (network tests included):

    python -m unittest discover -s tests -t .

Run only the offline tests:

    TERREINLAB_OFFLINE=1 python -m unittest discover -s tests -t .
"""
