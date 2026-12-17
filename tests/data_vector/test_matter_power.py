"""Check the matter-power models, baryonic feedback and their numerical accuracy.

The classes and the function of this file, each documented next to it:

  - TestBaryonAccuracyAdvisory (BF0-BF7): default against high accuracy
    for each baryonic-feedback method, advisory;
  - TestBaryonDrift and test_emul2_applies_external_baryon_suppression:
    each feedback method against its frozen data vector, and the way the
    likelihood applies a suppression table supplied by a theory block;
  - TestEE2Race (test 19): the OpenMP race check with the Cocoa version
    of EuclidEmulator2 (EE2) on;
  - TestCfastptVsFastptSweep (tests 15-17): the C FAST-PT code built
    into cosmolike against the Python FAST-PT package, on the tables of
    the TATT intrinsic-alignment model;
  - TestHalofitVsEE2 (NL1, NL2): CAMB's HMCode2020 prescriptions
    against the EE2 gravity-only reference.

Why: the nonlinear matter power enters every prediction, so a change of
a model, or of its numerical accuracy, must show up as a delta chi2. A
failing check names the method or the cosmology and its delta chi2.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/des_y3/tests/data_vector/test_matter_power.py

Started as a script, the file runs one of three modes instead:

    --ee2-benchmark NEW_FOLDER [--dry-run] [--install]
        compare the installed EE2 with the original code on the survey's
        own inputs and time the boost call alone
        (shared_test_units/ee2_benchmark.py); --dry-run checks the inputs
        without building EE2, --install publishes the records;
    --redraw-ee2 RESULT_FOLDER
        redraw the EE2 figures from a saved benchmark;
    --redraw TABLE_FOLDER
        redraw the NL1/NL2 comparison from its saved tables, no model.
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys
from pathlib import Path
import unittest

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
#     delta chi2 = (m_default - m_high)^T C^-1 (m_default - m_high),
#
# using the same survey inverse covariance for both predictions, and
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


# Baryonic feedback drift tests and the EMUL2 provider check.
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
# The EMUL2 check uses an injected theory block to isolate how the likelihood
# applies the factors to nonlinear power and handles an invalid result.
#
# One evaluation per drift test: expect minutes per test. To run only this
# file (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_matter_power.py -k "TestBaryonDrift or test_emul2_applies_external_baryon_suppression"

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
TestBaryonDrift = u.baryon_drift_suite(u)


def test_emul2_applies_external_baryon_suppression():
    """Check the DES Y3 shear likelihood with known nonlinear power ratios.

    The test provider supplies unity or a ratio that varies across the
    requested grid. At fixed cosmology the factor at a chosen node must
    scale nonlinear power and leave linear power unchanged. A zero factor
    must raise before CosmoLike's tables are updated.
    """
    import numpy as np
    import pytest
    from cobaya.model import get_model
    from cobaya.theory import Theory
    from cobaya.yaml import yaml_load_file
    import cosmolike_des_y3_interface as ci

    class FixedSuppression(Theory):
        """Supply known power ratios on the grid requested by the likelihood.

        A minimal Cobaya theory block. Cobaya calls must_provide with what
        the likelihood requests (here the z and k nodes of the table),
        get_can_provide to learn what the block supplies, and calculate at
        every new point. params declares the block's one input parameter,
        feedback_factor, which Cobaya passes to calculate.
        """

        params = {"feedback_factor": None}

        def must_provide(self, **requirements):
            """Store the redshifts and wavenumbers passed by Cobaya."""
            super().must_provide(**requirements)
            self.grid = requirements["baryon_suppression"]

        def get_can_provide(self):
            """Advertise the product the likelihood reads."""
            return ["baryon_suppression"]

        def calculate(
            self,
            state,  # Cobaya state receiving the baryon-suppression table
            want_derived=True,  # Cobaya derived-output request, unused here
            **params_values_dict,  # sampled feedback_factor used to construct the table
        ):
            """Write the sampled factor's table into the Cobaya state.

            Arguments:
              state              = Cobaya's dictionary of results for this
                                   point; the table goes into
                                   state["baryon_suppression"].
              want_derived       = Cobaya's request for derived parameters;
                                   this block has none.
              params_values_dict = the input parameters, collected by
                                   ** into a dictionary; feedback_factor
                                   sets the table.

            Side effects:
              state["baryon_suppression"] = {z node: ratio at the k nodes}.
            """
            factor = params_values_dict["feedback_factor"]
            rows = {}
            k = self.grid["k"]
            # factor 1 gives exactly one (no feedback); any other factor a
            # ratio that varies with z and k, so a table read at the wrong
            # node gives a wrong expected value below
            for z in self.grid["z"]:
                if 1.0 == factor:
                    rows[z] = np.ones_like(k)
                else:
                    rows[z] = factor * (1.0 + 0.005 * z + 0.02 * np.log10(k))
            state["baryon_suppression"] = rows

    project = Path(__file__).resolve().parents[2]
    info = yaml_load_file(str(project / "EXAMPLE_EMUL2_EVALUATE1.yaml"))
    point = info.pop("sampler")["evaluate"]["override"]
    info.pop("output")
    # the zero factor must reach pytest as a ValueError: with
    # stop_at_error False, Cobaya would turn the error into a rejected
    # point. The example ships True; the line keeps the test independent
    # of that choice.
    info["stop_at_error"] = True
    info["likelihood"]["des_y3.cosmic_shear"]["external_baryon_suppression"] = True
    # "external" lets Cobaya take the class itself instead of a module name
    info["theory"]["fixed_suppression"] = {"external": FixedSuppression}
    info["params"]["feedback_factor"] = {"prior": {"min": -0.5, "max": 1.5}}
    point["feedback_factor"] = 1.0

    with get_model(info) as model:
        assert "camb" not in model.theory
        likelihood = model.likelihood["des_y3.cosmic_shear"]
        grid = likelihood.get_requirements()["baryon_suppression"]
        # Any interior node serves. With the grids of this example
        # (accuracyboost 1 and refinements 1, from the class yaml) the node
        # is z = 25/35 ~ 0.71 and log10(k Mpc) ~ -0.39, k ~ 0.41/Mpc: a
        # mildly nonlinear scale inside the range cosmic shear probes.
        redshift = grid["z"][25]
        k_index = 987
        # Convert the requested node to CosmoLike's (c/H0)^-1 units.
        k = grid["k"][k_index] * 299792.458 / point["H0"]
        a = 1.0 / (1.0 + redshift)
        unity = model.logposterior(point, cached=False)
        assert np.isfinite(unity.logpost)
        linear = ci.p_lin(k=k, a=a)
        nonlinear = ci.Pdelta(k=k, a=a)

        point["feedback_factor"] = 0.8
        suppressed = model.logposterior(point, cached=False)
        assert np.isfinite(suppressed.logpost)
        assert ci.p_lin(k=k, a=a) == linear
        rows = model.provider.get_result("baryon_suppression")
        expected = rows[redshift][k_index] * nonlinear
        scaled_power = ci.Pdelta(k=k, a=a)
        np.testing.assert_allclose(scaled_power, expected)
        assert scaled_power != nonlinear
        assert not np.array_equal(suppressed.loglikes, unity.loglikes)

        point["feedback_factor"] = 0.0
        with pytest.raises(ValueError, match="Invalid baryon suppression"):
            model.logposterior(point, cached=False)
        assert ci.Pdelta(k=k, a=a) == scaled_power

        point["feedback_factor"] = 1.0
        restored = model.logposterior(point, cached=False)
        np.testing.assert_array_equal(restored.loglikes, unity.loglikes)
        assert ci.Pdelta(k=k, a=a) == nonlinear


# Unit test 19: the OpenMP race check with EuclidEmulator2 on.
#
# Cocoa pins a modified EuclidEmulator2 (the EE2_GIT_COMMIT of
# set_installation_options.sh): OpenMP threading, a 1,010-redshift
# capacity, the get_boost2 API with a pre-built emulator, memory-leak
# fixes, and a bilinear interpolation with a border fix (the
# repository's README, external_modules/code/euclidemu2/README.md,
# documents them).
#
# The test is the race check with EE2 on: the fiducial evaluated
# fresh and again as the 10th of 10 cosmologies on one model
# instance, with the nonlinear P(k) from EE2 (non_linear_emul: 1).
# EE2's compute is OpenMP-threaded, so leaked state or a thread race
# inside it shifts the second fiducial value; the two must agree
# within RACE_TOLERANCE (1e-4).
#
# The physics gate on the modifications (the unmodified build compiled
# side by side at test time and scored against the installed one) runs
# as test 18 of the lsst_y1 project (its tests/data_vector/test_matter_power.py);
# the EE2 code is the same in every project, so it is not repeated as a
# test here. The script mode --ee2-benchmark (module docstring) compares
# the two builds on this survey's own inputs.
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
        'test_x19_ee2_race_ten_in_a_row',
        19,
        'example1',
        'example1 (cosmic shear, NLA+EE2)',
    ),
)


# Unit tests 15-17: cfastpt vs python FAST-PT, compared directly.
#
# Cosmolike offers two implementations of the perturbation-theory
# integrals that the TATT intrinsic-alignment model needs: cfastpt, a C
# implementation built into the cosmolike interface (`IA_code: 0`, the
# default), and the python FAST-PT package used through the fastpt
# theory block (`IA_code: 1`).
#
# 15. example1 (cosmic shear): the same 30 hard-coded points
#      across the intrinsic-alignment prior (FASTPT_COMPARISON_POINTS:
#      20 drawn across the prior boxes plus a one-parameter-at-a-time
#      family; cosmology fixed at the frozen fiducial) evaluated three
#      times: with cfastpt, with FASTPT at the pass configuration
#      (FASTPT_LOW_SETTINGS, hard-coded), and with FASTPT at the
#      doubled boosts (FASTPT_HIGH_SETTINGS). Every block prints its
#      theory vector at every point, and the CFASTPT vector is the fiducial of that
#      point: its own chi2 against it is zero by construction, so the
#      pass rule is the chi2 of the FASTPT(low) vector against it
#      (delta^T C^-1 delta, a pure second-order deviation; a chi2
#      difference against the shipped data would ride the slope
#      instead). FASTPT(high)'s deviation is printed as the advisory
#      FAST-PT grid response. Each configuration runs in its own
#      subprocess, so no cache survives from one block to the next;
#      inside a block the shared cosmology makes CAMB run once and the
#      30 points cheap.
# 16. example2 (3x2pt): the same three-block sweep as test 15 on the
#      3x2pt likelihood, so the TATT terms are also scored inside
#      galaxy-galaxy lensing and under the 3x2pt covariance. The
#      frozen configuration fixes the one-loop bias amplitudes
#      (DES_B2_*) at zero, so the one-loop galaxy-bias tables both
#      implementations compute multiply by zero here: this sweep
#      compares the intrinsic-alignment tables only, on the wider
#      data vector.
# 17. example2_2x2pt (2x2pt): the same sweep on the 2x2pt likelihood
#      (galaxy clustering plus galaxy-galaxy lensing, cosmic shear
#      dropped). Clustering carries no intrinsic alignment, so here
#      the TATT tables are scored through galaxy-galaxy lensing
#      alone, under the 2x2pt covariance; DES_B2_* stays zero as
#      in test 16.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_matter_power.py::TestCfastptVsFastptSweep
#
# --high=1 repeats every block at the pushed camb/cosmolike settings
# of the low-vs-high accuracy checks; the full comparison is one run
# without the option and one with it.
#
# The tests also read the --mask option (see conftest.py):
# --mask=frozen (the default) keeps the frozen contract's
# 3x2pt_baseline.mask scale cuts, and --mask=ones keeps every data point
# (no scale cuts), the strictest comparison; the 0.2 pass rule
# applies unchanged:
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
            'test_x15_cfastpt_vs_fastpt_sweep',
            15,
            'example1',
            'example1 (cosmic shear',
        ),
        (
            'test_x16_cfastpt_vs_fastpt_sweep_3x2pt',
            16,
            'example2',
            'example2 (3x2pt',
        ),
        (
            'test_x17_cfastpt_vs_fastpt_sweep_2x2pt',
            17,
            'example2_2x2pt',
            'example2_2x2pt (2x2pt',
        ),
    ),
)


# Advisory checks NL1-NL2: Halofit vs EuclidEmulator2.
#
# The likelihood can source the nonlinear matter power from CAMB's
# Halofit class, here HMCode2020 (halofit_version: mead2020;
# non_linear_emul: 2, the frozen contract's setting) or from
# EuclidEmulator2 (non_linear_emul: 1). Each check evaluates its data
# vector with both at ten fixed cosmologies across the omegam/ns/As
# space (NONLINEAR_COMPARISON_POINTS; every other parameter stays at the
# frozen fiducial) and reports, at each cosmology, the chi2 of the
# Halofit vector against the EE2 vector (delta^T C^-1 delta; the EE2
# vector is that cosmology's fiducial, so the baseline is zero by
# construction).
#
# NL1. example1 (cosmic shear): the comparison under the cosmic-shear
#      masked inverse covariance.
# NL2. example2 (3x2pt): the same comparison on the 3x2pt likelihood,
#      so the nonlinear power is also scored inside galaxy clustering
#      and galaxy-galaxy lensing, under the 3x2pt covariance.
#
# There is no pass/fail: the numbers say how much of the statistical
# error budget the Halofit-vs-emulator difference consumes under the
# chosen scale cuts, that is, whether Halofit can be used in a real-data
# analysis with this mask. The checks read the --mask option of the
# comparison sweeps (conftest.py): --mask=frozen (the default) keeps
# the frozen contract's 3x2pt_baseline.mask scale cuts, --mask=ones keeps
# every data point (no scale cuts).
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


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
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
