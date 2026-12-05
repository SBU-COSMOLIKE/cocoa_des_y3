"""Check the accuracy of the DES Y3 and Y1 data-vector predictions.

A0 changes one numerical control at a time. A1–A6 compare ordinary
and refined DES Y3 shear, 2×2pt and 3×2pt predictions for NLA and
TATT. A7–A12 repeat this comparison for DES Y1. At a common physical
point, the distance is delta.T @ precision @ delta on the retained rows.

AX99 compares ordinary and pushed predictions at the 50 named DES Y3
joint-prior draws. The native quadrature check holds CAMB fixed and
compares 17 numerical settings with level 7 at ten of those draws;
independent level-7 local grids validate its reference.
It uses six DES Y3 probe/IA configurations and tests delta chi2 < 0.2
in every case. These are comparisons between model vectors. The
published survey measurements are kept as supplied.
"""

import os
import sys

if "--native-mpi" in sys.argv:
    os.environ["COBAYA_NOMPI"] = "1"
    os.environ["COCOA_NATIVE_MPI"] = "1"
if sys.argv[1:2] == ["diagnose"]:
    os.environ["COBAYA_NOMPI"] = "1"
if "__main__" == __name__:
    launched_ranks = 1
    for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
        launched_ranks = max(launched_ranks, int(os.environ.get(key, "1")))
    if 1 < launched_ranks:
        native_mpi = sys.argv[1:2] == ["--native-mpi"]
        diagnostic_mpi = sys.argv[1:2] == ["diagnose"] and "--mpi" in sys.argv
        if not native_mpi and not diagnostic_mpi:
            raise SystemExit("MPI launch requires --native-mpi or diagnose --mpi.")

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import unittest
import pytest

# This mode measures one target vector and never runs a race or timing test.
# The shared harness otherwise requires at least two OpenMP threads.
if (sys.argv[1:2] == ["diagnose"] and
        "--reference-only-local" in sys.argv and
        os.environ.get("COCOA_TEST_OMP_THREADS") == "1"):
    os.environ["COCOA_ACCURACY_ONLY_SINGLE_THREAD"] = "1"

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
import numpy as np
import shared_test_units as cct
from shared_test_units import projection_suites
from shared_test_units.suites import nmodels_draw

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the advisory class; assigning its return value to the usual
# module-level name is what makes pytest collect it here, with
# unchanged test ids. Each roster row is (method name, advisory
# label, example, TATT flag, report label); knob_scan binds the
# example the one-knob-at-a-time scan evaluates.
TestAccuracyAdvisory = u.accuracy_suite(
    u,
    name="TestAccuracyAdvisory",
    checks=(
        (
            "test_a1_cosmic_shear_nla",
            "A1",
            "example1",
            False,
            "des_y3 example1 (cosmic shear, NLA)",
        ),
        (
            "test_a2_cosmic_shear_tatt",
            "A2",
            "example1",
            True,
            "des_y3 example1 (cosmic shear, TATT)",
        ),
        (
            "test_a3_2x2pt_nla",
            "A3",
            "example2_2x2pt",
            False,
            "des_y3 example2_2x2pt (2x2pt, NLA)",
        ),
        (
            "test_a4_2x2pt_tatt",
            "A4",
            "example2_2x2pt",
            True,
            "des_y3 example2_2x2pt (2x2pt, TATT)",
        ),
        (
            "test_a5_3x2pt_nla",
            "A5",
            "example2",
            False,
            "des_y3 example2 (3x2pt, NLA)",
        ),
        (
            "test_a6_3x2pt_tatt",
            "A6",
            "example2",
            True,
            "des_y3 example2 (3x2pt, TATT)",
        ),
        (
            "test_a7_cosmic_shear_nla_y1",
            "A7",
            "example3",
            False,
            "des_y1 example3 (cosmic shear, NLA)",
        ),
        (
            "test_a8_cosmic_shear_tatt_y1",
            "A8",
            "example3",
            True,
            "des_y1 example3 (cosmic shear, TATT)",
        ),
        (
            "test_a9_2x2pt_nla_y1",
            "A9",
            "example4_2x2pt",
            False,
            "des_y1 example4_2x2pt (2x2pt, NLA)",
        ),
        (
            "test_ax10_2x2pt_tatt_y1",
            "A10",
            "example4_2x2pt",
            True,
            "des_y1 example4_2x2pt (2x2pt, TATT)",
        ),
        (
            "test_ax11_3x2pt_nla_y1",
            "A11",
            "example4",
            False,
            "des_y1 example4 (3x2pt, NLA)",
        ),
        (
            "test_ax12_3x2pt_tatt_y1",
            "A12",
            "example4",
            True,
            "des_y1 example4 (3x2pt, TATT)",
        ),
    ),
    knob_scan="example2",
)

# The six likelihoods, in the order of the A-checks. Each entry names its
# frozen configuration (a key of u.EXAMPLES, which holds the MCMC example
# settings), the intrinsic-alignment model (tatt False = NLA, True = TATT)
# and the label of the figure.
NATIVE_FAMILIES = {
    "shear_nla": {
        "example": "example1",
        "tatt": False,
        "label": "cosmic shear, NLA",
    },
    "shear_tatt": {
        "example": "example1",
        "tatt": True,
        "label": "cosmic shear, TATT",
    },
    "2x2pt_nla": {
        "example": "example2_2x2pt",
        "tatt": False,
        "label": "2x2pt, NLA",
    },
    "2x2pt_tatt": {
        "example": "example2_2x2pt",
        "tatt": True,
        "label": "2x2pt, TATT",
    },
    "3x2pt_nla": {
        "example": "example2",
        "tatt": False,
        "label": "3x2pt, NLA",
    },
    "3x2pt_tatt": {
        "example": "example2",
        "tatt": True,
        "label": "3x2pt, TATT",
    },
}


def _native_points():
    """Choose physical tails and two measured accuracy failures in DES Y3.

    All fifty DES Y3 draws vary the cosmology and nuisances. Select the five
    largest fiducial-normalized galaxy clustering amplitudes, then the three
    largest NLA redshift exponents, then the two largest complete-model
    prediction distances among the remaining points. The last two retain
    known broad-prior failures in the native-only scan. Stable sorting breaks
    ties by original row order. The focused input pins the score-file hash.
    """
    points, held = nmodels_draw(u=u, example="example2")
    assert 50 == len(points) and not any(held)
    table, _ = u.NMODELS_POINT_TABLES["example2"]
    with np.load(os.path.join(u.TESTS_DIR, table), allow_pickle=False) as saved:
        seeds = saved["seeds"].copy()
    score_file = os.path.join(
        u.TESTS_DIR, u.EXAMPLES["example2"]["nmodels_broad_scores"],
    )
    focused_file, focused_hash = u.NMODELS_FOCUSED_POINT_TABLES["example2"]
    focused_path = os.path.join(u.TESTS_DIR, focused_file)
    assert u.sha256_of(focused_path) == focused_hash
    with np.load(focused_path, allow_pickle=False) as saved:
        assert saved["broad_scores_sha256"].item() == u.sha256_of(score_file)
    scores = np.loadtxt(score_file, ndmin=2)
    assert scores.shape == (50, 3) and np.isfinite(scores).all()
    assert np.all(scores[:, 2] >= 0)
    np.testing.assert_array_equal(scores[:, 0], [point["omegam"] for point in points])
    fiducial = u.load_frozen_point("example2")
    amplitudes = [
        cct.largest_amplitude_ratio(point=point, fiducial=fiducial)
        for point in points
    ]
    np.testing.assert_allclose(scores[:, 1], amplitudes, rtol=1e-12)
    rows = sorted(range(len(points)), key=amplitudes.__getitem__, reverse=True)[:5]
    remaining = [index for index in range(len(points)) if index not in rows]
    exponents = [point["DES_A1_2"] for point in points]
    remaining.sort(key=exponents.__getitem__, reverse=True)
    rows.extend(remaining[:3])
    remaining = [index for index in range(len(points)) if index not in rows]
    remaining.sort(key=lambda index: scores[index, 2], reverse=True)
    rows.extend(remaining[:2])
    selected = []
    for index in rows:
        selected.append((int(seeds[index]), points[index]))
    return selected


def plot_native_integration(directory):
    """The plotter redraws the DES quadrature figure from saved survey tables.

    The six family tables contain the measured distances and times, so a
    figure edit does not require another likelihood run.

    Arguments:
      directory = folder holding the six measured native tables and selection.

    Returns:
      None. The function writes native_integration_candidates.png there.
    """
    from shared_test_units.figures import plot_native_integration as draw

    draw(
        directory=directory,
        families=NATIVE_FAMILIES,
        n_candidates=None,
        tolerance=u.CHI2_TOLERANCE,
    )


TestNativeIntegrationAccuracy = projection_suites.native_integration_suite(
    u=u,
    survey="DES Y3 real space",
    families=NATIVE_FAMILIES,
    select_points=_native_points,
    candidates=projection_suites.NATIVE_EXTENDED_CANDIDATES,
    reference_setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
    finer_setting=projection_suites.NATIVE_EXTENDED_FINER,
)


_FOCUSED_NATIVE_BANKS = {
    "shear_nla": ("", "nla_projection", "7379e3f2515ad07b2cc4740fd53af36d857a0d01a72f0f86fbbfd1a195c1dca3"),
    "shear_tatt": ("", "", "fddfd6e8b77014f156983b0c5248ac8f9acd0fc278e6f3f5c8a7e22bde5078e3"),
    "3x2pt_nla": ("3x2pt", "nla_projection", "5a799dc484dd49a9ad6fa3e8c98094b91d325c87b30b45efc38284e0a72a0fcf"),
    "3x2pt_tatt": ("3x2pt", "", "2d27cef7d28b818b7467ebcd4599ad717bf555302ec010fdf6cec11b2614c2a3"),
}


@pytest.mark.parametrize("family", tuple(_FOCUSED_NATIVE_BANKS))
def test_focused_native_accuracy(family):
    """Compare all 25 published joint Fisher draws with fixed CAMB grids."""
    probe_dir, ia_dir, table_hash = _FOCUSED_NATIVE_BANKS[family]
    directory = os.path.join(u.TESTS_DIR, "fisher_reference", probe_dir, ia_dir)
    projection_suites.check_focused_native_accuracy(
        u=u,
        family=family,
        config=NATIVE_FAMILIES[family],
        directory=directory,
        table_hash=table_hash,
        reference_setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
    )


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    if sys.argv[1:2] == ["--native-mpi"]:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--native-mpi", action="store_true", required=True)
        parser.add_argument("--native-output", required=True, metavar="FRESH_DIRECTORY")
        args = parser.parse_args()
        test = TestNativeIntegrationAccuracy("test_native_integration_accuracy")
        test.native_output = args.native_output
        suite = unittest.TestSuite()
        suite.addTest(test)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
    elif sys.argv[1:2] == ["diagnose"]:
        from shared_test_units.accuracy_diagnostic import main

        main(u=u, argv=sys.argv[2:], extended=True)
    elif sys.argv[1:2] == ["--redraw-native"]:
        import argparse

        parser = argparse.ArgumentParser(description="Redraw the DES Y3 native integration comparison.")
        parser.add_argument("--redraw-native", required=True, metavar="TABLE_DIRECTORY")
        args = parser.parse_args()
        plot_native_integration(directory=args.redraw_native)
    else:
        unittest.main(verbosity=2)
