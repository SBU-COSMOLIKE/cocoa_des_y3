"""Check the non-Limber clustering and galaxy-galaxy lensing predictions.

Below a multipole cap (lmax_nonlimber), the clustering spectra C_l^gg
and the galaxy-galaxy lensing spectra C_l^gs are computed without the
Limber approximation, which fails at low l for kernels that overlap in
redshift. The tests, each documented next to its class or function:

  - TestNonLimberGG, TestNonLimberGGL: each Limber flag reaches the C
    code and changes only its own block of the data vector;
  - TestNonLimberLowrankGG: the FKEM and low-rank SVD clustering engines
    agree at the frozen fiducial;
  - TestNonLimberTolerance: the early-exit tolerance, the FKEM hand-off
    and the noise they put into finite-difference derivatives;
  - TestWggScaleCut: the UV-fraction scale cut of w(theta);
  - test_focused_projection_tolerance,
    test_svd_nonlinear_bias_white_noise_window,
    test_quadratic_bias_zero_crossing and the test_bias_* functions: the
    quadratic-bias engine study (nonlimber_bias.py);
  - test_scan_*, test_selected_settings_report: the selection and record
    rules of the settings scans, on synthetic numbers (no model).

A failed class test means that a non-Limber setting does not reach the
C code, changes the wrong block, leaves state behind, or moves the
frozen chi2. A failed rule test means that a selection or record rule
of the scans changed. Each message names the setting or the rule.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/des_y3/tests/data_vector/test_nonlimber.py

Started as a script with --bias-study STAGE, the file runs one stage of
the quadratic-bias engine study instead (nonlimber_bias.py lists the
stages and the MPI command); without --bias-study, unittest runs the
test classes.
"""

import os
import sys

# The bias study with --mpi splits its points over MPI ranks with mpi4py.
# COBAYA_NOMPI=1 makes Cobaya behave as if it ran in one process: each
# rank builds and evaluates its own model, and Cobaya's own MPI handling
# (meant for its samplers) never runs. Cobaya reads the variable when it
# is imported, so it is set here, before any import that loads Cobaya.
# sys.argv[1:] is the list of command-line arguments after the script.
if "--bias-study" in sys.argv[1:] and "--mpi" in sys.argv[1:]:
    os.environ["COBAYA_NOMPI"] = "1"

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
import cosmolike_des_y3_interface as ci
from pathlib import Path

# Unit test: non-Limber galaxy clustering (adopt_limber_gg).
#
# The galaxy clustering (gg) spectrum C_l^gg enters the data vector
# through w(theta) in real space and directly in Fourier space. The
# likelihood yaml key adopt_limber_gg chooses how it is computed:
#
#   adopt_limber_gg: 0 - below l = 225 the exact projection, computed by
#       cosmolike's C_cl_tomo with the split of Fang, Krause, Eifler &
#       MacCrann (arXiv:1911.11947): an FFTLog integral of the linear
#       power spectrum plus, in Limber, what linear theory misses. In
#       Fourier space each band center takes the Limber value plus the
#       non-Limber correction interpolated between integer multipoles.
#   adopt_limber_gg: 1 - Limber approximation at every multipole.
#
# This project's default is adopt_limber_gg: 0 (non-Limber). The
# lens galaxy redshift distributions are narrow, so the Limber
# approximation fails at low l for the clustering auto spectra; this
# test measures by how much.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in one
# process: the default, the other setting, the default again, and
# computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(non-Limber) - dv(Limber),
#
# with C^-1 the masked inverse covariance: the chi2 a Limber model would
# score against a data set generated with non-Limber clustering. It
# prints the total and the contribution of each lens bin (the bin's own
# block of delta, cross-covariance with other bins ignored).
#
# Assertions:
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C code
#      and the clustering cache notices the change (a cache that misses
#      the change gives zero);
#   2. only clustering entries change: cosmic shear, galaxy-galaxy
#      lensing, and every other block are bitwise equal between the two
#      evaluations;
#   3. switching back to the default reproduces the first data vector
#      bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the default evaluation reproduces the frozen reference chi2
#      (checked last, so an out-of-date snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberGG

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGG = u.nonlimber_suite(
    u,
    name="TestNonLimberGG",
    kind="gg",
    # Limber-vs-exact delta chi2 at the frozen 3x2pt fiducial (NLA)
    measured=9.364795751,
    default=0,
)


# Unit test: non-Limber galaxy-galaxy lensing (adopt_limber_gs).
#
# The galaxy-galaxy lensing (ggl) spectrum C_l^gs enters the data vector
# through gamma_t(theta) in real space and directly in Fourier space. The
# likelihood yaml key adopt_limber_gs chooses how it is computed:
#
#   adopt_limber_gs: 1 (the default) - Limber approximation at every
#       multipole.
#   adopt_limber_gs: 0 - below l = 225 the exact projection, computed by
#       cosmolike's C_gs_tomo with the split of Fang, Krause, Eifler &
#       MacCrann (arXiv:1911.11947): an FFTLog integral of the linear
#       power spectrum plus, in Limber, what linear theory misses. In
#       Fourier space each band center takes the Limber value plus the
#       non-Limber correction interpolated between integer multipoles.
#
# This project defaults to Limber for ggl because its lensing kernel is
# broad (galaxy clustering has its own key, adopt_limber_gg; see
# test_nonlimber.py). The Limber approximation fails at low l for the
# lens-source pairs whose kernels overlap in redshift (lens bin = source
# bin, or the source bin in front of the lens bin, where the signal is
# the intrinsic alignment of the sources times the lens density). This
# test measures what the Limber default costs;
# galaxy_shear_limber_scan.py scores the same choice at the 25 focused
# and 50 broad N-models points.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in
# one process: Limber, non-Limber, Limber again, and computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(non-Limber) - dv(Limber),
#
# with C^-1 the masked inverse covariance: the chi2 the Limber model
# would score against a data set generated with non-Limber ggl. It prints
# the total and the contribution of each lens-source pair (the pair's own
# block of delta, cross-covariance with other pairs ignored).
#
# Assertions:
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C code
#      and the ggl cache notices the change (a cache that misses the
#      change gives zero);
#   2. only ggl entries change: cosmic shear, clustering, and every other
#      block are bitwise equal between the two evaluations;
#   3. switching back to the default (Limber) reproduces the first data
#      vector bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the default (Limber) evaluation reproduces the frozen
#      reference chi2 (checked last, so an out-of-date snapshot cannot
#      hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberGGL

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGGL = u.nonlimber_suite(
    u,
    name="TestNonLimberGGL",
    kind="ggl",
    # exact-vs-Limber delta chi2 at the frozen 3x2pt fiducial (NLA)
    measured=0.0168509716177,
    default=1,
)


# Unit test: FKEM vs low-rank SVD non-Limber clustering.
#
# The likelihood yaml key nonlimber_lowrank_gg picks the engine behind
# the non-Limber galaxy clustering C_l^gg (active when
# adopt_limber_gg: 0):
#
#   nonlimber_lowrank_gg: 0 - FKEM (Fang, Krause, Eifler & MacCrann,
#       arXiv:1911.11947): an FFTLog integral of the separable linear
#       spectrum plus, in Limber, what linear theory misses. The
#       default of every project.
#   nonlimber_lowrank_gg: 1 - the low-rank SVD engine
#       (C_cl_tomo_lowrank in cosmo2D.c): the full nonlinear sqrt(P_g)
#       decomposed into a short sum of separable terms, each projected
#       by FFTLog, so the density-density term needs no Limber hand-off
#       at any multipole. Built for thin spectroscopic lens bins; on
#       this project's wide bins it is a consistency check.
#
# Both are exact low-l projections, so the engine difference is small -
# the SVD's rank truncation against FKEM's Limber hand-off of the
# nonlinear density term - and the runtimes are comparable (wide bins
# bring few rank rows). This test freezes both statements.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in one
# process (FKEM, SVD, FKEM again) and computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(FKEM) - dv(SVD),
#
# with C^-1 the masked inverse covariance. It also reports each
# engine's steady-state evaluation time (informational).
#
# Assertions (the shared factory's five checks):
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C
#      code and the clustering cache notices the change;
#   2. only clustering entries change: cosmic shear, galaxy-galaxy
#      lensing, and every other block are bitwise equal;
#   3. switching back to FKEM reproduces the first data vector bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 10%: a change in either non-Limber
#      engine, the kernels, or the covariance shows up here;
#   5. the FKEM default reproduces the frozen reference chi2 (checked
#      last, so an out-of-date snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG

# The engine delta chi2 of this project's frozen 3x2pt fiducial (NLA),
# measured at OMP 5 with SVD rank 5 and cap 150 and FKEM cap 225 (the
# class yaml values): see assertion 4 above.
DCHI2_MEASURED = 5.64951842783e-05

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberLowrankGG = u.lowrank_gg_suite(
    u,
    name="TestNonLimberLowrankGG",
    measured=DCHI2_MEASURED,
)


# Unit test: the non-Limber early-exit tolerance, the FKEM hand-off
# and the noise of the low-rank (SVD) engine.
#
# The non-Limber real-space C_l switch a lens bin (gg) or a lens-source
# pair (gs) to Limber once they agree with Limber within a tolerance; the
# switch multipole moves with the parameters and puts steps into
# finite-difference derivatives. init_nonlimber_tolerance sets the
# tolerances (core defaults 0.002 for gg and 0.01 for gs; 0 = no early
# exit). The benchmark (w0 = -1, wa = 0) pins both likelihood tolerances
# at the class-yaml values (0.001 for gg, 0.0002 for gs;
# _benchmark_nonlimber_settings reads them). The suite compares
# the exits-off and core-default settings. The
# shared factory (shared_test_units/projection_suites.py) documents these
# checks. They run at the CPL benchmark fiducial:
#
#     This project's 3x2pt data vector is in real space: w(theta)
#     (and gamma_t where adopt_limber_gs = 0) runs the non-Limber
#     path with the early exit, so tests 3 and 4 measure what the
#     tolerance does here.
#
# The stencil noise is the whitened fourth difference of five evaluations
# (cosmolike_notebook_utils.fisher.get_stencil_noise, step h = 0.025) of
# the physical w0, wa and DES_B1_5 columns of the CPL 3x2pt benchmark.
#
# At the stored fiducial, the hand-off check compares FKEM caps 150 and
# 200 with the numerical bounds supplied below. Its one-sided fourth-
# difference bound is a regression diagnostic, not a proof that a hand-off
# contribution is absent. Smooth fourth-order curvature also contributes.
#
# The SVD comparison sets the same galaxy-shear FKEM cap in both runs:
# only the galaxy-clustering engine changes. The measured fourth differences
# must satisfy this project's relative margin and absolute floor.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance -s

def _ordinary_nonlimber_inputs(
    example,  # path of the CPL benchmark relative to the project's tests folder
    tatt,  # always False: the benchmark runs its own IA model (TATT here)
):
    """Read the CPL 3x2pt fiducial at ordinary likelihood and CAMB settings.

    The shared tolerance suite calls this function for the configuration
    and the point it evaluates.

    Arguments:
      example = path of the CPL benchmark yaml, relative to the project's
                tests folder.
      tatt    = True would ask for the suite's TATT variant; the benchmark
                already runs its own IA model (TATT, IA_model 1), so True
                fails the assertion below.

    Returns:
      (info, point): the Cobaya input dictionary without its sampler
      block, and the {parameter: value} point of its evaluate override.
    """
    from cobaya.yaml import yaml_load_file

    assert not tatt
    # the run's copy in a run of run_end_to_end.sh (its selections write
    # the benchmark there), else the committed benchmark
    path = u.test_input(example)
    info = yaml_load_file(str(path))
    point = info.pop("sampler")["evaluate"]["override"]
    return info, point


def _benchmark_nonlimber_settings():
    """Return the non-Limber settings the 3x2pt benchmark runs with.

    The focused non-Limber selection of a test run writes the chosen
    tolerances into the run's copy of this benchmark (u.test_input), so the
    expected values are read here, not written as literals: a new default
    needs no edit of this file.

    Returns:
      ((gg tolerance, gs tolerance), lmax_nonlimber) of the benchmark's
      likelihood block.
    """
    from cobaya.yaml import yaml_load_file

    path = u.test_input("fisher_reference/3x2pt/benchmark.yaml")
    block = yaml_load_file(str(path))["likelihood"]["des_y3.combo_3x2pt"]
    tolerances = (block["nonlimber_tolerance_gg"], block["nonlimber_tolerance_gs"])
    return tolerances, block["lmax_nonlimber"]


_EXPECTED_TOLERANCES, _EXPECTED_LMAX_NONLIMBER = _benchmark_nonlimber_settings()

TestNonLimberTolerance = u.nonlimber_tolerance_suite(
    u,
    name="TestNonLimberTolerance",
    example="fisher_reference/3x2pt/benchmark.yaml",
    bias_parameter="DES_B1_5",
    expected_defaults=_EXPECTED_TOLERANCES,
    expected_lmax_nonlimber=_EXPECTED_LMAX_NONLIMBER,
    evaluate_inputs=_ordinary_nonlimber_inputs,
    interface=ci,
    change_bound=0.1,
    noise_bound=0.002,
    handoff_margin=0.1,
    svd_rule='not_larger',
    svd_margin=0.4,
)


# Unit test: the UV-fraction scale cut of w(theta) (cosmo2D_scuts).
#
# The scale cut of arXiv:2603.13031 splits each galaxy clustering
# spectrum C_l into the part sourced by modes below a cut k_max/D(z)
# (the IR part) and the rest (the UV part), projects both with the
# bin-averaged Legendre kernel of w(theta), and keeps an angular bin
# while the UV fraction |w_UV|/(|w_UV| + |w_IR|) stays below alpha =
# 0.05. k_max is quoted at z = 0 in h/Mpc, and D is the linear growth
# factor with D(0) = 1. Scanning from the largest angle down, the kept
# bins of a lens bin are a suffix in theta; its smallest angle is
# theta_min(k_max).
#
# The checks (the shared factory w_gg_scale_cut_suite of
# cosmolike_core/shared_test_units/suites.py), on the frozen 3x2pt
# fiducial, run on each clustering projection the cut can follow: Limber
# at every multipole, the FKEM non-Limber split and the low-rank (SVD)
# non-Limber engine:
#   1. window off, the scale-cut driver against w_gg_tomo: bit for bit
#      on the Limber path, within a stated tolerance on the non-Limber
#      engines (the driver has no early exit there);
#   2. w_IR + w_UV = w;
#   3. on the Limber path, w_IR agrees with a reference summed from the
#      exact Limber C_l at every integer multipole;
#   4. at k_max = 20 h/Mpc the UV fraction is below alpha in every bin;
#   5. theta_min does not increase with k_max, and the kept bins form
#      nested suffixes in theta;
# and the next ordinary evaluation after the cut gives the data vector
# of before bit for bit.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/des_y3/tests/data_vector/test_nonlimber.py::TestWggScaleCut

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here.
TestWggScaleCut = u.w_gg_scale_cut_suite(
    u,
    name="TestWggScaleCut",
    example="example2",
)


def test_focused_projection_tolerance():
    """A broad disagreement is advisory and a focused value at the limit fails."""
    import numpy as np
    import pytest
    from nonlimber_bias import check_focused_agreement

    groups = np.repeat(["prior", "focused"], 25)
    distances = np.zeros(len(groups))
    distances[0] = 1.
    check_focused_agreement(
        distances=distances,
        groups=groups,
        limit=.2,
    )
    distances[-1] = .2
    with pytest.raises(ValueError, match="strictly below"):
        check_focused_agreement(
            distances=distances,
            groups=groups,
            limit=.2,
        )


def test_svd_nonlinear_bias_white_noise_window():
    """Split the SVD white-noise term at high k and recover ordinary clustering.

    With nonzero quadratic bias, k_cut = 4 h/Mpc and the study's multipole
    cap of 225, this projection samples spherical Bessel functions far above the
    turning point in their argument. Check both the spectrum near the cap
    and the angular correlation that sums all retained multipoles.
    """
    import numpy as np
    from nonlimber_bias import configuration, model_at_center, prediction
    from shared_test_units.projection_suites import W_GG_SCALE_CUT_PARTITION_RTOL

    (
        info,
        center,
        _,
    ) = configuration(u, mode="svd16")
    (
        model,
        ordinary,
        _,
    ) = model_at_center(
        u=u,
        ci=ci,
        info=info,
        center=center,
    )
    with model:
        # Orders below 224 enter the Bessel table; 224–226 straddle the splice.
        ells = np.array([
            100.,
            223.,
            224.,
            225.,
            226.,
        ])
        for observable in ("spectrum", "angular correlation"):
            pieces = []
            for cut, keep_ir in (
                (-1., 1),
                (4., 1),
                (4., 0),
            ):
                if observable == "spectrum":
                    part, _ = ci.C_gg_kwindow_tomo_ells(
                        kmax=cut,
                        keep_ir=keep_ir,
                        ells=ells,
                    )
                else:
                    part = ci.w_gg_kwindow_tomo(kmax=cut, keep_ir=keep_ir)
                assert np.isfinite(part).all(), observable
                pieces.append(part)
            (
                full,
                infrared,
                ultraviolet,
            ) = pieces
            scale = np.abs(infrared) + np.abs(ultraviolet)
            residual = np.abs(infrared + ultraviolet - full)
            assert np.all(residual <= W_GG_SCALE_CUT_PARTITION_RTOL * scale), observable
        np.testing.assert_array_equal(
            ordinary,
            prediction(
                model=model,
                ci=ci,
                point=center,
            ),
        )



def _settings_scan():
    """Import nonlimber_settings_scan and undo its environment settings.

    The module sets OpenMP, BLAS and Cobaya variables when it loads (it
    is a run script); the environment is saved before the import and
    written back after it, so the other tests of this process keep their
    environment.

    Returns:
      the imported module nonlimber_settings_scan.
    """
    saved = dict(os.environ)
    try:
        import nonlimber_settings_scan
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return nonlimber_settings_scan


def test_scan_reference_stability():
    """Cap 800 is the reference; the cap-600 row is reported without a verdict."""
    import numpy as np

    scan = _settings_scan()
    assert 800 == scan.REFERENCE_CAP and 600 == scan.STABILITY_CAP
    settings, reference_index = scan.build_settings(space="real")
    assert {"cap": 800, "gg_tol": 0.0, "gs_tol": 0.0} == settings[reference_index]
    # the two reference caps come last in the cheapest-first order
    order = scan.selection_order(settings=settings)
    caps = [settings[index]["cap"] for index in order[-2:]]
    assert [600, 800] == caps
    stability = settings.index({"cap": 600, "gg_tol": 0.0, "gs_tol": 0.0})
    held = np.array([False, True, False])
    deltas = np.zeros((3, len(settings)))
    deltas[:, stability] = [0.001, 0.5, 0.005]
    lines = scan.reference_stability(settings=settings, deltas=deltas, held=held)
    # the largest value, the median and every point, with no verdict
    assert 2 == len(lines)
    assert "maximum delta chi2 0.5 over the 3 points, median 0.005" in lines[0]
    assert lines[1].endswith("0.001 0.5h 0.005")
    for word in ("passed", "FAILED", "limit"):
        assert word not in " ".join(lines)


def test_scan_postprocessing_fallback():
    """None passes: broad takes the smallest largest, focused the smallest median."""
    import numpy as np

    scan = _settings_scan()
    settings, _ = scan.build_settings(space="real")
    # the loosest example: every row is eligible on the broad sample too
    example = {"cap": min(setting["cap"] for setting in settings),
               "gg_tol": max(setting["gg_tol"] for setting in settings),
               "gs_tol": max(setting["gs_tol"] for setting in settings)}
    order = scan.selection_order(settings=settings)
    held = np.array([False, False, True])
    deltas = np.ones((3, len(settings)))
    # the first row of the order has the smallest median but the largest
    # value 5; the second and third share the largest value 0.3 and the
    # third has the smaller median
    deltas[:, order[0]] = [5.0, 0.01, 0.01]
    deltas[:, order[1]] = [0.3, 0.3, 0.3]
    deltas[:, order[2]] = [0.3, 0.25, 0.25]
    broad = scan.choose_setting(settings=settings, deltas=deltas, held=held,
                                example=example, bank="broad")
    assert order[2] == broad["chosen"]
    assert "smallest largest delta chi2" in broad["warning"][0]
    # the MCMC rule on the focused sample stays the smallest median
    focused = scan.choose_setting(settings=settings, deltas=deltas, held=held,
                                  example=example, bank="focused")
    assert order[0] == focused["chosen"]
    assert "smallest median delta chi2" in focused["warning"][0]


def test_selected_settings_report(tmp_path):
    """Report mode writes no yaml; --from-report applies it or refuses an edited file.

    Arguments:
      tmp_path = a new empty folder for this test. pytest passes it
                 because the argument has this name (a pytest fixture).
    """
    from apply_selected_settings import apply_report, apply_settings

    block = ("likelihood", "des_y3.combo_3x2pt")
    camb = ("theory", "camb", "extra_args")
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    for path in (first, second):
        path.write_text("theory:\n  camb:\n    extra_args:\n      kmax: 10.0\n"
                        "likelihood:\n  des_y3.combo_3x2pt:\n"
                        "    lmax_nonlimber: 225  # the cap\n")
    original = first.read_text()
    report = tmp_path / "recommended_settings.tsv"
    for path in (first, second):
        changes = apply_settings(path, block, {"lmax_nonlimber": 300}, "unit test",
                                 report, False)
        assert [("lmax_nonlimber", "225", "300")] == changes
    # a CAMB row, as the w0wa selection reports it
    changes = apply_settings(first, camb, {"kmax": 20.0}, "unit test", report, False)
    assert [("kmax", "10.0", "20.0")] == changes
    assert original == first.read_text()
    assert original == second.read_text()
    lines = report.read_text().splitlines()
    assert "file\tblock\tkey\tcurrent\trecommended\tselection" == lines[0]
    assert 4 == len(lines)
    # an edit after the run: that file is refused and left as edited,
    # the other file is written (both blocks)
    edited = original.replace("225", "250")
    second.write_text(edited)
    made, refused = apply_report(report=report, change_log=tmp_path / "log.tsv")
    assert [str(second)] == refused
    assert edited == second.read_text()
    assert 2 == len(made)
    assert "lmax_nonlimber: 300  # the cap" in first.read_text()
    assert "kmax: 20.0" in first.read_text()
    # applying again: the yaml already holds every recommendation of
    # first, which is not a refusal; second is still refused
    made, refused = apply_report(report=report)
    assert [] == made
    assert [str(second)] == refused


def test_bias_compare_caps():
    """The study compares FKEM and SVD at the MCMC cap and at the scan caps 600 and 800."""
    import numpy as np
    import nonlimber_bias
    from shared_test_units.nonlimber_bias import projection_distances

    scan = _settings_scan()
    assert (scan.STABILITY_CAP, scan.REFERENCE_CAP) == nonlimber_bias.SCAN_REFERENCE_CAPS
    caps = nonlimber_bias.compare_caps()
    assert caps == nonlimber_bias.study.compare_caps
    assert nonlimber_bias.STUDY_CAP == nonlimber_bias.study.cap
    assert nonlimber_bias.STUDY_CAP not in caps
    assert caps[-2:] == (600, 800) and len(set(caps)) == len(caps)
    if nonlimber_bias.selected_cap() not in (nonlimber_bias.STUDY_CAP, 600, 800):
        assert nonlimber_bias.selected_cap() == caps[0]
    # synthetic layout: shear, galaxy-shear and clustering blocks of two
    sizes = (2, 2, 2)
    base = np.ones((50, 6))
    full = {}
    for suffix, gs in (("", 0.0), ("_cap600", 0.1), ("_cap800", 0.2)):
        for mode, gg in (("fkem", 0.0), ("svd5", 0.01), ("svd16", 0.01)):
            vector = base.copy()
            vector[:, 2:4] += gs
            vector[:, 4:] += gg
            full[mode + suffix] = vector
    pairs, scores, records = projection_distances(
        full=full,
        sizes=sizes,
        precision=np.eye(6),
        compare_caps=(600, 800),
    )
    assert 15 == len(pairs) == len(scores)
    np.testing.assert_allclose(records["fkem_cap800_svd16_cap800"]["focused_max"], 2e-4)
    np.testing.assert_allclose(records["fkem_fkem_cap600"]["focused_max"], 0.02)


def test_bias_cap_figures(tmp_path):
    """Install publishes the per-cap figures; seeding never copies them.

    Arguments:
      tmp_path = a new empty folder for this test (pytest fixture).
    """
    from shared_test_units.nonlimber_bias import STUDY_INSTALLED, install_study, seed_study

    published = tmp_path / "published"
    run = tmp_path / "run"
    published.mkdir()
    run.mkdir()
    for name in ("fisher.npz", "bias_comparison_cap999.png"):
        (published / name).write_text(name)
    for name in (*STUDY_INSTALLED, "bias_comparison_cap600.png",
                 "bias_comparison_cap600.pdf"):
        (run / name).write_text(name)
    install_study(output=run, published=published)
    assert (published / "bias_comparison_cap600.pdf").is_file()
    assert not (published / "bias_comparison_cap999.png").exists()
    seed_study(output=tmp_path / "seeded", published=published)
    seeded = sorted(path.name for path in (tmp_path / "seeded").iterdir())
    assert ["fisher.npz"] == seeded


def test_quadratic_bias_zero_crossing():
    """A free b_2 must not switch its coevolution tidal term at zero.

    The prediction at the bias-study center is evaluated with the first
    quadratic bias at -1e-5, 0 and +1e-5. The even part of the response,
    (d(-) + d(+))/2 - d(0), measures a jump at b_2 = 0 (a smooth response
    is linear there); its delta^T C^-1 delta must stay below 1e-6.
    """
    import numpy as np
    from nonlimber_bias import configuration, model_at_center, prediction, study

    (
        info,
        center,
        _,
    ) = configuration(u, mode="fkem")
    (
        model,
        _,
        precision,
    ) = model_at_center(
        u=u,
        ci=ci,
        info=info,
        center=center,
    )
    vectors = []
    with model:
        for value in (-1e-5, 0.0, 1e-5):
            point = dict(center)
            point[study.bias_names[0]] = value
            vectors.append(
                prediction(
                    model=model,
                    ci=ci,
                    point=point,
                ),
            )
    even_residual = 0.5 * (vectors[0] + vectors[2]) - vectors[1]
    # "@" is the matrix product: even_residual^T C^-1 even_residual
    distance = float(even_residual @ precision @ even_residual)
    assert np.isfinite(distance)
    assert 1e-6 > distance


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    if "--bias-study" in sys.argv[1:]:
        from nonlimber_bias import main

        main(
            u=u,
            ci=ci,
            argv=sys.argv[1:],
        )
    else:
        unittest.main(verbosity=2)
