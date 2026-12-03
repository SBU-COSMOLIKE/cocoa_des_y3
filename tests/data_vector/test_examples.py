"""Likelihood predictions for the frozen example configurations."""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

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
#   1. chi2 at the frozen fiducial point, against the synthetic NLA
#      data vector generated at that point (so the chi2 sits at its
#      minimum), within CHI2_TOLERANCE (0.2) of the frozen reference
#      value.
#   2. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations or OpenMP threads raced (wrote shared memory in an
#      order that changes from run to run).
#   3. the same comparison as test 1 with the TATT intrinsic-alignment
#      model (IA_model: 1), against the TATT-generated data vector,
#      with DES_A2_1 = 0.05, DES_BTA_1 = 0.05 and DES_A2_2 = -1.51541
#      (all three are zero at the NLA point).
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
# methods and the printed reports; the label opens every report line.
TestExample1CosmicShear = u.example_suite(
    u,
    name="TestExample1CosmicShear",
    example="example1",
    label="des_y3 example1 (cosmic shear",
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
#   5. chi2 at the frozen fiducial point, against the synthetic NLA
#      data vector generated at that point (so the chi2 sits at its
#      minimum), within CHI2_TOLERANCE (0.2) of the frozen reference
#      value.
#   6. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations or OpenMP threads raced (wrote shared memory in an
#      order that changes from run to run).
#   7. the same comparison as test 5 with the TATT intrinsic-alignment
#      model (IA_model: 1), against the TATT-generated data vector,
#      with DES_A2_1 = 0.05, DES_BTA_1 = 0.05 and DES_A2_2 = -1.51541
#      (all three are zero at the NLA point).
#   8. the same race check as test 6 with the TATT model.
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
    label="des_y3 example2 (3x2pt",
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
#  11. chi2 at the frozen fiducial point, against the synthetic NLA
#      data vector generated at that point (so the chi2 sits at its
#      minimum), within CHI2_TOLERANCE (0.2) of the frozen reference
#      value.
#  12. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked
#      between evaluations or OpenMP threads raced (wrote shared memory
#      in an order that changes from run to run).
#  13. the same comparison as test 11 with the TATT intrinsic-alignment
#      model (IA_model: 1), against the TATT-generated data vector,
#      with DES_A2_1 = 0.05, DES_BTA_1 = 0.05 and DES_A2_2 = -1.51541
#      (all three are zero at the NLA point).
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
    label="des_y3 example2 (2x2pt",
    numbers=("x11", "x12"),
    tatt_numbers=("x13", "x14"),
)


# Unit tests 15-18: the cosmic-shear likelihood on the frozen DES-Y1 data.
#
# Cosmic shear is the correlation of galaxy shape distortions produced by
# weak gravitational lensing; here it is the des_y3.cosmic_shear
# likelihood evaluated on the frozen copy of example3's configuration:
# the same likelihood class as tests 1-4, pointed at the DES-Y1 data
# (des_y1_real.dataset, with its own data vector, covariance, masks, and
# n(z) tables) instead of the DES-Y3 data (see cocoa_test_utils for what
# "frozen" means and for the Y1/Y3 split). The four tests:
#
#  15. chi2 at the frozen fiducial point, against the synthetic NLA
#      data vector generated at that point (so the chi2 sits at its
#      minimum), within CHI2_TOLERANCE (0.2) of the frozen reference
#      value.
#  16. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations or OpenMP threads raced (wrote shared memory in an
#      order that changes from run to run).
#  17. the same comparison as test 15 with the TATT intrinsic-alignment
#      model (IA_model: 1), against the TATT-generated data vector,
#      with DES_A2_1 = 0.05, DES_BTA_1 = 0.05 and DES_A2_2 = -1.51541
#      (all three are zero at the NLA point).
#  18. the same race check as test 16 with the TATT model.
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
TestExample3CosmicShear = u.example_suite(
    u,
    name="TestExample3CosmicShear",
    example="example3",
    label="des_y1 (cosmic shear",
    numbers=("x15", "x16"),
    tatt_numbers=("x17", "x18"),
)


# Unit tests 19-22: the 3x2pt likelihood on the frozen DES-Y1 data.
#
# 3x2pt combines three two-point correlations: cosmic shear, galaxy
# clustering, and galaxy-galaxy lensing; here it is the
# des_y3.combo_3x2pt likelihood evaluated on the frozen copy of
# example4's configuration: the same likelihood class as tests 5-8,
# pointed at the DES-Y1 data (des_y1_real.dataset, with its own data
# vector, covariance, masks, and n(z) tables) instead of the DES-Y3
# data (see cocoa_test_utils for what "frozen" means and for the Y1/Y3
# split). The four tests:
#
#  19. chi2 at the frozen fiducial point, against the synthetic NLA
#      data vector generated at that point (so the chi2 sits at its
#      minimum), within CHI2_TOLERANCE (0.2) of the frozen reference
#      value.
#  20. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked between
#      evaluations or OpenMP threads raced (wrote shared memory in an
#      order that changes from run to run).
#  21. the same comparison as test 19 with the TATT intrinsic-alignment
#      model (IA_model: 1), against the TATT-generated data vector,
#      with DES_A2_1 = 0.05, DES_BTA_1 = 0.05 and DES_A2_2 = -1.51541
#      (all three are zero at the NLA point).
#  22. the same race check as test 20 with the TATT model.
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
TestExample4ThreeXTwo = u.example_suite(
    u,
    name="TestExample4ThreeXTwo",
    example="example4",
    label="des_y1 (3x2pt",
    numbers=("x19", "x20"),
    tatt_numbers=("x21", "x22"),
)


# Unit tests 23-26: the 2x2pt likelihood on the frozen DES-Y1 data.
#
# 2x2pt combines two of example4's three two-point correlations: galaxy
# clustering and galaxy-galaxy lensing (cosmic shear is dropped). The
# frozen configuration is example4's with the likelihood renamed to
# des_y3.combo_2x2pt: same options, same DES-Y1 data files
# (des_y1_real.dataset), same evaluation point; only the probe
# selection inside cosmolike changes. The four tests mirror tests 19-22
# (see cocoa_test_utils for what "frozen" means and for the Y1/Y3
# split):
#
#  23. chi2 at the frozen fiducial point, against the synthetic NLA
#      data vector generated at that point (so the chi2 sits at its
#      minimum), within CHI2_TOLERANCE (0.2) of the frozen reference
#      value.
#  24. race check: on one model, the fiducial evaluated fresh and again
#      as the 10th of 10 cosmologies in a row must agree to
#      RACE_TOLERANCE (1e-4). A disagreement means state leaked
#      between evaluations or OpenMP threads raced (wrote shared memory
#      in an order that changes from run to run).
#  25. the same comparison as test 23 with the TATT intrinsic-alignment
#      model (IA_model: 1), against the TATT-generated data vector,
#      with DES_A2_1 = 0.05, DES_BTA_1 = 0.05 and DES_A2_2 = -1.51541
#      (all three are zero at the NLA point).
#  26. the same race check as test 24 with the TATT model.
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
TestExample4TwoXTwo = u.example_suite(
    u,
    name="TestExample4TwoXTwo",
    example="example4_2x2pt",
    label="des_y1 (2x2pt",
    numbers=("x23", "x24"),
    tatt_numbers=("x25", "x26"),
)


if "__main__" == __name__:
    unittest.main(verbosity=2)
