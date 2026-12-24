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
#       (C_cl_tomo_lowrank in cosmo2D_nonlimber_svd.c): the full nonlinear sqrt(P_g)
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

import nonlimber_bias
from shared_test_units.nonlimber_checks import build_nonlimber_checks

_checks = build_nonlimber_checks(
    u=u, ci=ci, bias=nonlimber_bias, likelihood="des_y3.combo_3x2pt",
)
_ordinary_nonlimber_inputs = _checks["ordinary_inputs"]
_benchmark_nonlimber_settings = _checks["settings"]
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
    shear_checks=True,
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


test_focused_projection_tolerance = _checks["focused_projection_tolerance"]
test_svd_nonlinear_bias_white_noise_window = _checks["svd_nonlinear_bias_white_noise_window"]
test_scan_reference_stability = _checks["scan_reference_stability"]
test_scan_postprocessing_fallback = _checks["scan_postprocessing_fallback"]
test_selected_settings_report = _checks["selected_settings_report"]
test_bias_compare_caps = _checks["bias_compare_caps"]
test_bias_cap_figures = _checks["bias_cap_figures"]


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
