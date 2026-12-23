"""Check the frozen cosmic-shear, 3×2pt and 2×2pt likelihood examples.

Each class evaluates one frozen example (tests/frozen/), with NLA and
with TATT, and runs two checks per model:

  - chi2 test: the chi2 at the frozen fiducial must lie within
    CHI2_TOLERANCE (0.2) of the stored reference chi2;
  - race test: the fiducial evaluated fresh and as the 10th of 10
    cosmologies in one process must agree within RACE_TOLERANCE (1e-4).

The 3x2pt class also checks two additional frozen points: the strong TATT
point and the higher-order point (the comment above TestExample2ThreeXTwo).

Why: the chi2 test catches a change of the code or of the inputs that
moves the likelihood; the race test catches state that one evaluation
leaves for the next, such as a cache that is not rebuilt or a race
between OpenMP threads. A failure prints both chi2 values and the
tolerance.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest ./projects/des_y3/tests/data_vector/test_examples.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys
import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# Unit tests 1-4: the cosmic-shear likelihood on the frozen test data.
#
# Cosmic shear is the correlation of galaxy shape distortions produced by
# weak gravitational lensing; here it is the des_y3.cosmic_shear
# likelihood, evaluated on the frozen copy of example1's configuration
# (see cocoa_test_utils for what "frozen" means and why). The four tests:
#
#   1. chi2 at the frozen fiducial point, within CHI2_TOLERANCE (0.2) of
#      the frozen reference value.
#   2. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations or OpenMP threads raced.
#   3. the same comparison as test 1 with the TATT intrinsic-alignment
#      model (IA_model: 1) and DES_A2_1 = 0.05, DES_BTA_1 = 0.05,
#      DES_A2_2 = -1.51541 replacing the NLA point's values (which NLA
#      does not use).
#   4. the same race check as test 2 with the TATT model.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line, up
# to the IA model: the factory appends ", NLA)" or ", TATT)", which closes
# the parenthesis.
TestExample1CosmicShear = u.example_suite(
    u,
    name="TestExample1CosmicShear",
    example="example1",
    label="example1 (cosmic shear",
    numbers=("1", "2"),
    tatt_numbers=("3", "4"),
)


# Unit tests 5-8: the 3x2pt likelihood on the frozen test data.
#
# 3x2pt combines three two-point correlations: cosmic shear, galaxy
# clustering, and galaxy-galaxy lensing; here it is the
# des_y3.combo_3x2pt likelihood, evaluated on the frozen copy of
# example2's configuration (see cocoa_test_utils for what "frozen"
# means and why). The four tests:
#
#   5. chi2 at the frozen fiducial point, within CHI2_TOLERANCE (0.2) of
#      the frozen reference value.
#   6. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations or OpenMP threads raced.
#   7. the same comparison as test 5 with the TATT intrinsic-alignment
#      model (IA_model: 1) and DES_A2_1 = 0.05, DES_BTA_1 = 0.05,
#      DES_A2_2 = -1.51541 replacing the NLA point's values (which NLA
#      does not use).
#   8. the same race check as test 6 with the TATT model.
#
# The class also checks two additional frozen points of example2, each in
# a process of its own (cocoa_test_utils describes both points):
#   - test_strong_tatt_frozen_point: TATT at the strong TATT point, the
#     DES Y6 cosmic-shear MAP point (tests/frozen/strong_tatt_example2.json);
#     the weak TATT_POINT of tests 7-8 checks the tidal second-order terms
#     only weakly;
#   - test_higher_order_frozen_point: NLA with nonzero b2, magnification
#     in the non-Limber galaxy-shear and point masses
#     (tests/frozen/higher_order_example2.json).
# Each passes when two numbers stay below CHI2_TOLERANCE (0.2):
#   - |chi2 - reference|, with the reference_chi2.json entry of the point;
#   - (d - d_ref)^T C^-1 (d - d_ref), with d the full predicted data
#     vector, d_ref its saved copy (frozen/data/<point>.modelvector) and
#     C^-1 the masked inverse covariance.
# The data sets were not generated at these points, so their chi2 is far
# from zero and responds linearly to small changes. The vector distance
# measures the change of the prediction itself: it is zero when the code
# and inputs reproduce the saved vector.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line.
TestExample2ThreeXTwo = u.example_suite(
    u,
    name="TestExample2ThreeXTwo",
    example="example2",
    label="example2 (3x2pt",
    numbers=("5", "6"),
    tatt_numbers=("7", "8"),
)


# Unit tests 11-14: the 2x2pt likelihood on the frozen test data.
#
# 2x2pt combines two of example2's three two-point correlations: galaxy
# clustering and galaxy-galaxy lensing (cosmic shear is dropped). The
# frozen configuration is example2's with the likelihood renamed to
# des_y3.combo_2x2pt: same options, same data files, same evaluation
# point; only the probe selection inside cosmolike changes. The four
# tests mirror tests 5-8 (see cocoa_test_utils for what "frozen" means):
#
#  11. chi2 at the frozen fiducial point, within CHI2_TOLERANCE (0.2) of
#      the frozen reference value.
#  12. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4).
#  13. the same comparison as test 11 with the TATT intrinsic-alignment
#      model (IA_model: 1) and DES_A2_1 = 0.05, DES_BTA_1 = 0.05,
#      DES_A2_2 = -1.51541.
#  14. the same race check as test 12 with the TATT model.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line.
TestExample2TwoXTwo = u.example_suite(
    u,
    name="TestExample2TwoXTwo",
    example="example2_2x2pt",
    label="example2 (2x2pt",
    numbers=("x11", "x12"),
    tatt_numbers=("x13", "x14"),
)


if "__main__" == __name__:
    unittest.main(verbosity=2)
