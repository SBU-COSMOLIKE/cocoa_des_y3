r"""Check pinned inputs and replay saved focused N-models draws.

From Cocoa/ with the Cocoa environment active:
    python projects/des_y3/tests/check_frozen_inputs.py \
        --replay-focused-draws example2
    python projects/des_y3/tests/check_frozen_inputs.py \
        --check-baseline-yamls
    python projects/des_y3/tests/check_frozen_inputs.py \
        --report-baseline-yamls --report-output \
        projects/des_y3/chains/baseline_yamls/report.tsv
"""

import os

# Match the project tests before importing code that can initialize OpenMP.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cocoa_test_utils as u
from shared_test_units.freeze import check_frozen_inputs_main


if "__main__" == __name__:
    sys.exit(check_frozen_inputs_main(u=u))
