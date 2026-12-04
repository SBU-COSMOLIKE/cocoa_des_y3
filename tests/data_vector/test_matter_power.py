"""Matter-power models, baryonic feedback and numerical accuracy."""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys
import unittest
from pathlib import Path

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# Baryonic feedback accuracy checks BF0-BF7: default vs high accuracy.
#
# The class these checks live in is built by the shared factory
# baryon_accuracy_suite (cosmolike_core/shared_test_units/suites.py), and
# what each check means physically is documented in the cosmolike_core
# README's shared data-vector checks, baryonic-feedback section. In
# short: each check evaluates this project's example1 configuration
# (cosmic shear, NLA) with the bfmt theory block computing one feedback
# method and reports the advisory delta
#
#     delta chi2 = chi2(high accuracy) - chi2(default)
#
# against a vector the default-settings model generated on the fly, and
# BF0 scans the accuracy knobs one at a time with the Akino SP(k)
# method on. The methods and their fixed parameter points live in
# cocoa_test_utils.BARYON_METHODS and BARYON_POINT_OVERRIDES.
#
# This file adds to test_accuracy.py and does not replace or modify
# it. Two evaluations per check, one of them at high accuracy: expect
# minutes per check. To run only this file (from the Cocoa/ folder,
# cocoa environment active, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_matter_power.py::TestBaryonAccuracyAdvisory

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
TestBaryonAccuracyAdvisory = u.baryon_accuracy_suite(u)


# Baryonic feedback drift tests BD1-BD7: frozen-vector pinning.
#
# The class these tests live in is built by the shared factory
# baryon_drift_suite (cosmolike_core/shared_test_units/suites.py), and what
# each test means physically is documented in the cosmolike_core
# README's shared data-vector checks, baryonic-feedback section. In
# short: each test evaluates this project's example1 configuration
# (cosmic shear, NLA) with the bfmt theory block computing one feedback
# method, against that method's frozen data vector (written at freeze
# time by generate_frozen_reference.py --baryons, when the chi2 against
# it was zero by construction), so the assertion
#
#     chi2 <= chi2_tolerance
#
# pins the whole feedback pipeline against drift. The methods and their
# fixed parameter points live in cocoa_test_utils.BARYON_METHODS and
# BARYON_POINT_OVERRIDES.
#
# One evaluation per test: expect minutes per test. To run only this
# file (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_matter_power.py::TestBaryonDrift

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
TestBaryonDrift = u.baryon_drift_suite(u)


# Unit test 30: the OpenMP race check with EuclidEmulator2 on.
#
# Cocoa pins a modified EuclidEmulator2 (the EE2_GIT_COMMIT of
# set_installation_options.sh): OpenMP threading, a 1,010-redshift
# capacity, the get_boost2 API with a pre-built emulator, memory-leak
# fixes, and a bilinear interpolation with a border fix (the
# repository's README, external_modules/code/euclidemu2/README.md,
# documents them).
#
# The standard race checks (the test_example*.py files) run with the
# nonlinear P(k) from CAMB's HMCode2020 (halofit_version mead2020;
# non_linear_emul: 2, the setting of the frozen configurations), so
# EE2's compute never executes
# inside them, and a race in it would go unseen. A race is a bug where
# OpenMP threads write shared memory in an order that changes from run to
# run. This test repeats
# the race check on the DES-Y3 cosmic-shear configuration with the
# nonlinear P(k) from EE2 (non_linear_emul: 1): the fiducial
# evaluated fresh and again as the 10th of 10 cosmologies on one
# model instance. EE2's compute is OpenMP-threaded, so leaked state
# or a thread race inside it shifts the second fiducial value; the
# two must agree within RACE_TOLERANCE (1e-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_matter_power.py::TestEE2Race

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestEE2Race = u.ee2_suite(
    u,
    name="TestEE2Race",
    race=(
        'test_x30_ee2_race_ten_in_a_row',
        30,
        'example1',
        'des_y3 example1 (cosmic shear, NLA+EE2)',
    ),
)


# Unit tests 27-29: cfastpt vs python FAST-PT, compared directly.
#
# Cosmolike offers two implementations of the perturbation-theory
# integrals that the TATT intrinsic-alignment model needs: cfastpt, a C
# implementation built into the cosmolike interface (`IA_code: 0`, the
# default), and the python FAST-PT package used through the fastpt
# theory block (`IA_code: 1`).
#
# 27. example1 (cosmic shear): the same 30 hard-coded points
#      across the intrinsic-alignment prior (FASTPT_COMPARISON_POINTS:
#      20 drawn across the prior boxes plus a one-parameter-at-a-time
#      family; cosmology fixed at the frozen fiducial) evaluated three
#      times: with cfastpt, with FASTPT at the pass configuration
#      (FASTPT_LOW_SETTINGS, written out in cocoa_test_utils), and with
#      FASTPT at the doubled boosts (FASTPT_HIGH_SETTINGS). Every block
#      prints its theory vector at every point (a block is one
#      configuration), and the CFASTPT vector is the fiducial of that
#      point: its own chi2 against it is zero by construction, so the
#      pass rule is the chi2 of the FASTPT(low) vector against it
#      (delta^T C^-1 delta, a pure second-order deviation; a chi2
#      difference against the shipped data would instead follow the
#      first-order slope of the chi2, since the point is far from the
#      best fit). FASTPT(high)'s deviation is printed as the advisory
#      FAST-PT grid response. Each configuration runs in its own
#      subprocess, so no cache survives from one block to the next;
#      inside a block the shared cosmology makes CAMB run once and the
#      30 points cheap.
# 28. example2 (3x2pt): the same three-block sweep as test 27 on the
#      3x2pt likelihood, so the TATT terms are also scored inside
#      galaxy-galaxy lensing and under the 3x2pt covariance. The
#      frozen configuration fixes the one-loop bias amplitudes
#      (DES_B2_*) at zero, so the one-loop galaxy-bias tables both
#      implementations compute multiply by zero here: this sweep
#      compares the intrinsic-alignment tables only, on the wider
#      data vector.
# 29. example2_2x2pt (2x2pt): the same sweep on the 2x2pt likelihood
#      (galaxy clustering plus galaxy-galaxy lensing, cosmic shear
#      dropped). Clustering carries no intrinsic alignment, so here
#      the TATT tables are scored through galaxy-galaxy lensing
#      alone, under the 2x2pt covariance; DES_B2_* stays zero as in
#      test 28.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_matter_power.py::TestCfastptVsFastptSweep
#
# --high=1 repeats every block at the pushed camb/cosmolike settings
# of the low-vs-high accuracy checks; the full comparison is one run
# without the option and one with it:
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_matter_power.py::TestCfastptVsFastptSweep --high=1
#
# The tests also read the --mask option (see conftest.py):
# --mask=frozen (the default) keeps the baseline mask of the frozen
# configuration, and --mask=ones keeps every data point (no scale cuts),
# the strictest comparison; the 0.2 pass rule applies unchanged:
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_matter_power.py::TestCfastptVsFastptSweep --mask=ones
#
# The design and the point values are shared with lsst_y1's tests
# 15-17; see that project's tests/README.md for the full discussion.

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestCfastptVsFastptSweep = u.fastpt_sweep_suite(
    u,
    name="TestCfastptVsFastptSweep",
    cases=(
        (
            'test_x27_cfastpt_vs_fastpt_sweep',
            27,
            'example1',
            'example1 (cosmic shear',
        ),
        (
            'test_x28_cfastpt_vs_fastpt_sweep_3x2pt',
            28,
            'example2',
            'example2 (3x2pt',
        ),
        (
            'test_x29_cfastpt_vs_fastpt_sweep_2x2pt',
            29,
            'example2_2x2pt',
            'example2_2x2pt (2x2pt',
        ),
    ),
)


# Advisory checks NL1-NL2: Halofit vs EuclidEmulator2.
#
# The likelihoods can source the nonlinear matter power from CAMB's
# nonlinear model, HMCode2020 (halofit_version mead2020;
# non_linear_emul: 2, the setting of the frozen configurations), or
# from EuclidEmulator2 (EE2, non_linear_emul: 1),
# which emulates the ratio of nonlinear to linear power and is applied
# to CAMB's linear spectrum below z = 10. NL1 evaluates
# the DES-Y3 cosmic-shear data vector (example1) and NL2 the DES-Y3
# 3x2pt data vector (example2) with both sources at ten fixed
# cosmologies across the omegam/ns/As space
# (NONLINEAR_COMPARISON_POINTS; every other parameter stays at the
# frozen fiducial) and reports, at each cosmology, the chi2 of the
# Halofit vector against the EE2 vector (delta^T C^-1 delta; the EE2
# vector is that cosmology's fiducial, so the baseline is zero by
# construction).
#
# There is no pass/fail: the numbers say how much of the statistical
# error budget the Halofit-vs-emulator difference consumes under the
# chosen scale cuts, which answers whether Halofit is good enough for a
# real-data analysis with that mask. The checks read the --mask option
# of the comparison sweeps (conftest.py): --mask=frozen (the mask of the
# frozen configuration, the default) or --mask=ones (every data point
# kept).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_matter_power.py::TestHalofitVsEE2
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_matter_power.py::TestHalofitVsEE2 --mask=ones

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestHalofitVsEE2 = u.nonlinear_suite(
    u,
    name="TestHalofitVsEE2",
    cases=(
        (
            'test_nl1_halofit_vs_ee2_cosmic_shear',
            'NL1',
            'example1',
            'example1 (cosmic shear',
        ),
        (
            'test_nl2_halofit_vs_ee2_3x2pt',
            'NL2',
            'example2',
            'example2 (3x2pt',
        ),
    ),
)


if "__main__" == __name__:
    if "--ee2-benchmark" in sys.argv[1:] or "--redraw-ee2" in sys.argv[1:]:
        from shared_test_units.ee2_benchmark import main

        main(u, sys.argv[1:])
    elif "--redraw" in sys.argv[1:]:
        import argparse
        from shared_test_units.figures import redraw_nonlinear_comparison

        parser = argparse.ArgumentParser(description="Redraw the nonlinear comparison.")
        parser.add_argument(
            "--redraw",
            type=Path,
            required=True,
            metavar="TABLE_DIRECTORY",
        )
        print(redraw_nonlinear_comparison(directory=parser.parse_args().redraw))
    else:
        unittest.main(verbosity=2)
