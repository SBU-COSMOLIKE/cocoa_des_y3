"""Scan the non-Limber early exit and multipole cap on the N-random-models points.

What is scanned. Below a multipole cap, lmax_nonlimber, cosmolike computes
the galaxy clustering spectrum C_l^gg (and, where adopt_limber_gs is 0, the
galaxy-galaxy lensing spectrum C_l^gs) with the exact non-Limber projection;
above the cap it uses the Limber approximation. In real space the
non-Limber C_l are computed in blocks of 16 multipoles, and a lens bin
(clustering) or a lens-source pair (lensing) whose C_l agrees with the
Limber C_l within a tolerance at the end of a block takes the Limber
values from there on: the early exit. The likelihood keys
nonlimber_tolerance_gg and nonlimber_tolerance_gs set the two tolerances,
and 0 removes the exit. The Fourier-space data vectors never take the exit,
so in Fourier space only the cap is scanned.

The grid combines both caps, radial boosts and tolerance pairs. The
reference has cap 400, radial boost 4 and both exits off.

The points are the 50 broad prior draws or the 25 focused joint Fisher
draws of the DES Y3 N-random-models check, selected by --bank.

The statistic. At each point and setting

    delta chi2 = (d_setting - d_ref)^T C^-1 (d_setting - d_ref),

with d the masked theory data vector and C^-1 the masked inverse
covariance of the example's data set: the chi2 a model computed with the
setting would score against data computed with the reference. It is the
statistic of the N-random-models check.

The settings everything else runs at. The model is the N-models example
exactly as the N-models check evaluates it: the example yaml as its
samplers run it (projects whose N-models check reads the live yaml), or the
frozen example configuration (projects whose check reads tests/frozen/).
Only the cap, radial boost and two tolerances change between evaluations.

How one model serves every setting. The likelihood sends the cap and the
tolerances to cosmolike once, when it initializes. This script then changes
them directly with the compiled setters (init_lmax_nonlimber,
init_nonlimber_accuracy_boost, init_nonlimber_tolerance) and asks for the
cosmology already loaded: CAMB runs once per point, not once per setting.
init_lmax_nonlimber also draws a new table nonce (Ntable.random, the number
every cosmolike table cache compares to decide whether to rebuild), so
every setting is computed from rebuilt tables, as at a new MCMC step. After
the scan of a point, the likelihood's own settings are restored and the
data vector must equal the one of the full Cobaya evaluation bit for bit:
this shows that the setter path reproduces the likelihood and that no
setting leaks into the next point.

The time. The cosmolike time per evaluation is the wall time of one
data-vector computation after the table refresh, averaged over the chosen
points. Every setting is timed at the same points, in the same process,
with the same OpenMP thread count; the order of the settings rotates from
point to point, and the first point of each process runs one untimed pass
over all settings first (the warm-up), so first-time memory allocations do
not enter the timings. The time leaves out the part of an evaluation that
does not depend on these settings (CAMB and the transfer of the cosmology
into cosmolike).
With --benchmark-full-cost, the script instead times complete evaluations
at the same saved points for the MCMC setting or either exit-off candidate.
Each candidate builds a fresh model; its JSON record includes the point-table
and configuration hashes.

The ranking compares the sampled settings against this finite reference:
  1. a setting passes when its largest delta chi2 over all points is at
     most DELTA_CHI2_LIMIT;
  2. the fastest passing setting (lowest mean time) is found;
  3. a passing setting ties with it when their mean time difference over
     the same points is within TIE_STANDARD_ERRORS standard errors of that
     paired difference (measurement noise);
  4. among the tied settings choose the stricter cap, radial boost and
     tolerance: the extra accuracy has no measured runtime penalty.
The reference passes with delta chi2 = 0, so the rule always chooses a
setting; when no nonzero tolerance passes it chooses the exit off.

The focused check returns status 1 if the shipped MCMC setting fails at
any focused point. The broad ranking guides postprocessing and does not
reject the MCMC setting.
The reference agrees with itself by construction. Its physical accuracy
requires an independent comparison with higher caps at the same points.
A tolerance is compared only where it reaches the data
vector: the clustering tolerance in real space with adopt_limber_gg 0, the
lensing tolerance in real space with adopt_limber_gs 0. The cap is always
compared.

Output: a text record, tests/data_vector/nonlimber_settings_scan.txt, with
the settings of the run, the table and the choice. A companion NPZ stores
the named coordinates, per-setting prediction vectors, common precision,
distances, timings and source settings. Use --output to choose their location.

Run from the Cocoa/ folder, with the cocoa environment active and
start_cocoa.sh sourced, either in one process or with the points split over
MPI processes:

    python projects/<project>/tests/data_vector/nonlimber_settings_scan.py
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/<project>/tests/data_vector/nonlimber_settings_scan.py --mpi
"""

import os

# OpenMP and OpenBLAS read these when the compiled libraries load, so they
# are set before numpy, Cobaya or cosmolike is imported. The likelihood
# reads OMP_NUM_THREADS at import too, so the Cobaya evaluations and the
# timed data-vector calls run with the same OpenMP team. BLAS stays at one
# thread so it never competes with cosmolike's OpenMP threads.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
# Cobaya's own MPI stays off: with --mpi this script splits the points
# itself, and each process builds its own model.
os.environ["COBAYA_NOMPI"] = "1"

import argparse
from ctypes import CDLL
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

# The tests folder is not a package; put it on the import path so the
# project's harness (tests/cocoa_test_utils.py) imports from any folder.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
import cocoa_test_utils as u

import numpy as np
from shared_test_units.freeze import _CAMB_FREEZE_PINS
from shared_test_units.suites import (
    nmodels_current_info,
    nmodels_draw,
    nmodels_focused_points,
)
# _interface imports the project's compiled interface; _masked_vector_fn
# returns the function that reads the masked theory vector the likelihood
# scores (the Fourier and gg-cross layouts included); _native_space says
# whether that vector is in real or Fourier space. They are the functions
# the N-random-models check uses.
from shared_test_units.projection_suites import (
    _interface,
    _masked_vector_fn,
    _native_space,
)

# ---- the scan ---------------------------------------------------------------

# 0.2 is the chi2 band of the reference tests and of the MCMC accuracy rule:
# a setting is good enough when no point moves by more.
DELTA_CHI2_LIMIT = 0.2

# Compare the proposed analysis cap with a higher cap at the same points.
LMAX_NONLIMBER_CAPS = (
    150,
    225,
    400,
)
RADIAL_BOOSTS = (1.0, 4.0)

# The pairs are (gs, gg): the DES Y3 class tolerances and exit off.
# The galaxy–shear Limber flag determines whether the gs exit is active.
TOLERANCE_PAIRS = (
    (0.01, 0.002),
    (0.0005, 0.0005),
    (0.0001, 0.0001),
    (0.0, 0.0),
)

# The reference retains the exact projection through multipole 400.
REFERENCE_CAP = 400
REFERENCE_PAIR = (0.0, 0.0)
REFERENCE_RADIAL = 4.0

# Two settings tie in time when the mean of their per-point time difference
# is within two standard errors of that mean: a difference the paired
# measurements cannot tell from zero at about 95% confidence.
TIE_STANDARD_ERRORS = 2.0

# The physics every configuration this run reads must have (golden rule 13
# of the Cocoa maintenance rules): HMCode2020 nonlinear power and N_eff =
# 3.046 (CAMB's own default is 3.044).
REQUIRED_CAMB_PHYSICS = {
    "halofit_version": "mead2020",
    "nnu": 3.046,
    "standard_neutrino_neff": 3.046,
    "AccuracyBoost": 1.05,
    "k_per_logint": 10,
    "kmax": 10,
}

# The likelihood keys the selection compares with the class yaml.
SHIPPED_KEYS = (
    "lmax_nonlimber",
    "nonlimber_accuracyboost",
    "nonlimber_tolerance_gs",
    "nonlimber_tolerance_gg",
)

# The likelihood settings printed in the record, read back from the
# initialized likelihood (the values the example runs with).
RECORDED_LIKELIHOOD_KEYS = (
    "accuracyboost",
    "integration_accuracy",
    "integration_accuracy_ss",
    "integration_accuracy_gs",
    "integration_accuracy_gg",
    "nonlimber_zmax",
    "nonlimber_accuracyboost",
    "adopt_limber_gg",
    "adopt_limber_gs",
    "nonlimber_lowrank_gg",
    "lmax_nonlimber",
    "nonlimber_tolerance_gs",
    "nonlimber_tolerance_gg",
)

# The record, next to this script; rewritten by every complete run.
RECORD_FILE = os.path.join(
    TESTS_DIR,
    "data_vector",
    "nonlimber_settings_scan.txt",
)


def sha256_of_file(path):
    """Return the SHA-256 digest of a file, so the record names its points.

    Arguments:
      path = the file to fingerprint.

    Returns:
      the hexadecimal digest string.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        # read in 1 MB pieces; an empty piece means the end of the file
        piece = f.read(1 << 20)
        while 0 < len(piece):
            digest.update(piece)
            piece = f.read(1 << 20)
    return digest.hexdigest()


def project_relative(path):
    """Return a path relative to the project folder, for the record.

    The record must not carry the user's local folders.

    Arguments:
      path = an absolute path inside the project.

    Returns:
      the path relative to projects/<project>/.
    """
    project_dir = os.path.dirname(TESTS_DIR)
    return os.path.relpath(path, project_dir)


# ---- the project bindings ----------------------------------------------------
#
# The functions of this block are the only place the script meets the
# project's test harness; everything after them is the same in every project.


def prepare_environment():
    """Check the Cocoa environment and move to ROOTDIR.

    The yaml paths (the data sets, CAMB's folder) are relative to ROOTDIR,
    the Cocoa/ folder start_cocoa.sh exports.

    Returns:
      nothing; the working directory becomes ROOTDIR.

    Raises:
      RuntimeError when ROOTDIR is not exported.
    """
    u.require_cocoa_environment()


def build_model(info):
    """Build the Cobaya model of the N-models example.

    Arguments:
      info = the Cobaya input dictionary of load_scan_inputs.

    Returns:
      the Cobaya model, usable in a with-statement that closes it.
    """
    return u.make_model(info)


def evaluate_point(
    model,  # the Cobaya model
    point,  # {sampled name: value}
):
    """Run the full evaluation (CAMB, then the likelihood) at one point.

    Arguments:
      model = the Cobaya model.
      point = {sampled name: value}.

    Returns:
      the chi2; cosmolike now holds the point's cosmology and nuisance
      parameters.

    Raises:
      AssertionError when the chi2 is not finite.
    """
    return u.evaluate_chi2(model, point)


def vector_reader(model):
    """Return what the scan needs to read and score the data vector.

    Arguments:
      model = the Cobaya model (unused here; the harness functions read the
              compiled interface directly).

    Returns:
      (ci, read_vector, precision, space): the compiled interface; a
      zero-argument function returning the masked theory vector (masked
      entries 0) of the state loaded in cosmolike; the (n, n) masked
      inverse covariance; "real" or "fourier".
    """
    ci = _interface(u)
    read_vector = _masked_vector_fn(u, ci)
    precision = np.array(ci.get_inv_cov_masked(), dtype="float64")
    space = _native_space(u, ci)
    return ci, read_vector, precision, space


def load_scan_inputs(bank="broad"):
    """Load the N-models configuration and its broad or focused point bank.

    The configuration is the one the N-random-models check builds its
    ordinary model from: the example yaml as its samplers run it
    (NMODELS_CURRENT_PRIOR projects) or the frozen example configuration.
    The points are the values of the checksum-verified N-models input table;
    the archive's "held" flags mark the points drawn with Omega_m, A_s and
    the lens biases at the fiducial (all False when the project has none).

    Returns:
      dict with
        "example"        = the EXAMPLES key of the N-models check;
        "info"           = the Cobaya input dictionary;
        "likelihood"     = the likelihood name, e.g. "des_y3.combo_3x2pt";
        "configuration"  = the configuration file, relative to the project;
        "archive"        = the archive path, relative to the project;
        "archive_sha256" = the archive's SHA-256 digest;
        "points"         = list of 50 {sampled name: value} dictionaries;
        "held"           = boolean array (50,), True for a held point.

    Raises:
      FileNotFoundError when the archive is missing;
      ValueError when the archive's arrays have inconsistent shapes.
    """
    # NMODELS_EXAMPLES holds (example key, display label) pairs; the
    # N-models check of every project scans one example
    example = u.NMODELS_EXAMPLES[0][0]
    likelihood_name = u.EXAMPLES[example]["likelihood"]
    current_prior = getattr(
        u,
        "NMODELS_CURRENT_PRIOR",
        False,
    )
    if current_prior:
        # the example yaml with every Cobaya default filled in; the second
        # return value (the evaluate point) is not needed here
        info, unused_fiducial = nmodels_current_info(
            u=u,
            example=example,
            high_accuracy=False,
        )
        configuration = u.EXAMPLES[example]["provenance"]
    else:
        # the frozen configuration is checked against the SHA-256 manifest
        # of tests/frozen/ before it is used
        u.verify_frozen()
        info = u.load_frozen_info(
            example,
            tatt=False,
            high_accuracy=False,
        )
        configuration = os.path.join(
            "tests",
            "frozen",
            u.EXAMPLES[example]["frozen_module"],
        )
    if bank == "focused":
        points, held = nmodels_focused_points(u=u, example=example)
        table_name, _ = u.NMODELS_FOCUSED_POINT_TABLES[example]
    elif bank == "broad":
        points, held = nmodels_draw(u=u, example=example)
        table_name, _ = u.NMODELS_POINT_TABLES[example]
    else:
        raise ValueError(f"Unknown point bank {bank}")
    archive = os.path.join(TESTS_DIR, table_name)
    return {
        "example": example,
        "info": info,
        "likelihood": likelihood_name,
        "configuration": configuration,
        "archive": project_relative(archive),
        "archive_sha256": sha256_of_file(archive),
        "bank": bank,
        "points": points,
        "held": np.asarray(held, dtype=bool),
    }


def check_camb_physics(
    info,  # the Cobaya input dictionary the model is built from
    configuration,  # its file name, for the error message
):
    """Refuse a configuration off the current physics standard.

    Golden rule 13: every configuration a long run reads is checked before
    the run starts. The CAMB block must state HMCode2020 and N_eff = 3.046
    explicitly; a missing key is an error, never replaced by CAMB's default.

    Arguments:
      info          = the Cobaya input dictionary the model is built from.
      configuration = its file name, for the error message.

    Returns:
      dict {key: value} of the checked CAMB settings, for the record.

    Raises:
      ValueError naming the key, its value and the required value.
    """
    extra_args = info["theory"]["camb"]["extra_args"]
    needed = set(_CAMB_FREEZE_PINS) | REQUIRED_CAMB_PHYSICS.keys() | {
        "num_massive_neutrinos",
        "dark_energy_model",
        "accurate_massive_neutrino_transfers",
        "lens_potential_accuracy",
    }
    missing = sorted(needed - extra_args.keys())
    if missing:
        raise ValueError(f"{configuration}: missing explicit CAMB controls {missing}")
    for key in REQUIRED_CAMB_PHYSICS:
        required = REQUIRED_CAMB_PHYSICS[key]
        if key not in extra_args:
            raise ValueError(
                f"{configuration}: the CAMB extra_args do not state {key}; "
                f"the run requires {key}: {required} written explicitly",
            )
        if extra_args[key] != required:
            raise ValueError(
                f"{configuration}: CAMB {key} = {extra_args[key]!r}, the run "
                f"requires {required!r}; move the configuration to the "
                "current physics before scanning",
            )
    return dict(extra_args)


def read_shipped_values(likelihood_name):
    """Read the cap and the tolerances the likelihood class yaml ships.

    Arguments:
      likelihood_name = the Cobaya likelihood name, e.g.
                        "des_y3.combo_3x2pt"; its class yaml is
                        likelihood/combo_3x2pt.yaml.

    Returns:
      (values, path): {key: value} for SHIPPED_KEYS, and the yaml path
      relative to the project.

    Raises:
      KeyError naming a key the class yaml does not declare.
    """
    from cobaya.yaml import yaml_load_file

    # "des_y3.combo_3x2pt" -> "combo_3x2pt": the text after the last dot
    module_name = likelihood_name.split(".")[-1]
    path = os.path.join(
        os.path.dirname(TESTS_DIR),
        "likelihood",
        module_name + ".yaml",
    )
    declared = yaml_load_file(path)
    values = {}
    for key in SHIPPED_KEYS:
        if key not in declared:
            raise KeyError(
                f"{path} does not declare {key}; every class yaml states "
                "every CosmoLike option its likelihood reads",
            )
        values[key] = declared[key]
    return values, project_relative(path)


def build_settings(space):
    """List the scanned settings, the reference included.

    Arguments:
      space = "real" or "fourier", the space of the scored data vector.
              Fourier-space vectors never take the early exit, so there the
              only tolerance pair is the reference pair.

    Returns:
      (settings, reference_index): a list of dictionaries {"cap", "gs_tol",
      "gg_tol"} in construction-cost order (cap ascending, then the
      TOLERANCE_PAIRS order), and the position of the reference.
    """
    if "fourier" == space:
        pairs = (REFERENCE_PAIR,)
    else:
        pairs = TOLERANCE_PAIRS
    settings = []
    reference_index = None
    for cap in LMAX_NONLIMBER_CAPS:
        for radial in RADIAL_BOOSTS:
            for pair in pairs:
                if (REFERENCE_CAP == cap and REFERENCE_RADIAL == radial
                        and REFERENCE_PAIR == pair):
                    reference_index = len(settings)
                settings.append({"cap": cap, "radial": radial,
                                 "gs_tol": pair[0], "gg_tol": pair[1]})
    return settings, reference_index


def apply_setting(
    ci,  # the project's compiled interface
    setting,  # {"cap", "gs_tol", "gg_tol"}
):
    """Send one cap and one tolerance pair to cosmolike.

    The cap goes last on purpose: init_lmax_nonlimber draws a new table
    nonce (Ntable.random), so every cosmolike table rebuilds at the next
    data-vector request, whatever changed. That makes each timed call a
    full rebuild, as at a new MCMC step, and makes the timings of different
    settings comparable.

    Arguments:
      ci      = the project's compiled interface.
      setting = {"cap": lmax_nonlimber, "gs_tol": gamma_t tolerance,
                 "gg_tol": w(theta) tolerance}.

    Returns:
      nothing; cosmolike's global settings change.
    """
    ci.init_nonlimber_tolerance(
        gg_tol=setting["gg_tol"],
        gs_tol=setting["gs_tol"],
    )
    ci.init_nonlimber_accuracy_boost(nonlimber_boost=setting["radial"])
    ci.init_lmax_nonlimber(lmax=setting["cap"])


def scan_point(
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    read_vector,  # zero-argument function returning the masked theory vector
    precision,  # (n, n) masked inverse covariance
    point,  # {sampled name: value}
    settings,  # the list of build_settings
    reference_index,  # position of the reference in settings
    production,  # the likelihood's own setting, {"cap", "gs_tol", "gg_tol"}
    rotation,  # position of the first timed setting
    threads,  # OpenMP threads of the timed calls
    warm_up,  # True runs one untimed pass over the settings first
):
    """Evaluate one point once with Cobaya, then every setting without CAMB.

    Arguments:
      model           = the Cobaya model of the example.
      ci              = the project's compiled interface.
      read_vector     = zero-argument function returning the masked theory
                        vector of the cosmology loaded in cosmolike.
      precision       = (n, n) masked inverse covariance.
      point           = {sampled name: value}.
      settings        = the list of build_settings.
      reference_index = position of the reference in settings.
      production      = the likelihood's own setting.
      rotation        = position of the first timed setting; rotating it
                        from point to point spreads any order effect over
                        all settings.
      threads         = OpenMP threads of the timed calls.
      warm_up         = True runs one untimed pass over the settings first.

    Returns:
      (deltas, seconds, predictions): the distances, evaluation times [s],
      and masked vectors in the order of the scanned settings.

    Raises:
      AssertionError when a vector is not finite or has the wrong length,
      or when the likelihood's settings, restored after the scan, do not
      give back the Cobaya vector bit for bit.
    """
    n_settings = len(settings)
    # the full evaluation (CAMB, then the likelihood) at the likelihood's
    # own settings; it also loads the cosmology the scan reuses
    apply_setting(
        ci=ci,
        setting=production,
    )
    evaluate_point(
        model=model,
        point=point,
    )
    cobaya_vector = np.array(read_vector(), dtype="float64")
    if cobaya_vector.shape != (len(precision),):
        raise AssertionError(
            f"the masked vector has {cobaya_vector.shape} entries, the "
            f"masked inverse covariance {len(precision)} rows",
        )
    if warm_up:
        for index in range(n_settings):
            apply_setting(
                ci=ci,
                setting=settings[index],
            )
            read_vector()
    vectors = [None] * n_settings
    seconds = np.zeros(n_settings)
    for step in range(n_settings):
        index = (rotation + step) % n_settings
        apply_setting(
            ci=ci,
            setting=settings[index],
        )
        # some libraries reset the process-wide OpenMP team; every timed
        # call starts from the same thread count
        ci.set_omp_threads(n=threads)
        start = time.perf_counter()
        vector = read_vector()
        seconds[index] = time.perf_counter() - start
        vector = np.array(vector, dtype="float64")
        if not np.isfinite(vector).all():
            raise AssertionError(
                f"setting {settings[index]}: the data vector has non-finite "
                f"entries at {point}",
            )
        vectors[index] = vector
    # back to the likelihood's settings: the vector must be the one of the
    # Cobaya evaluation, bit for bit, or the setter path does not reproduce
    # the likelihood (and the next point would start from a wrong state)
    apply_setting(
        ci=ci,
        setting=production,
    )
    returned = np.array(read_vector(), dtype="float64")
    if not np.array_equal(returned, cobaya_vector):
        largest = float(np.max(np.abs(returned - cobaya_vector)))
        raise AssertionError(
            "after the scan, the likelihood's own settings "
            f"{production} gave another vector than the Cobaya evaluation "
            f"(largest difference {largest:.3e}) at {point}: the compiled "
            "setters do not reproduce the likelihood, so the scan is not valid",
        )
    reference = vectors[reference_index]
    deltas = np.zeros(n_settings)
    for index in range(n_settings):
        difference = vectors[index] - reference
        deltas[index] = float(difference @ precision @ difference)
    return deltas, seconds, np.stack(vectors)


def group_statistics(
    deltas,  # (n_points,) delta chi2 of one setting
    selected,  # (n_points,) boolean, the points of the group
):
    """Return the largest, the median and the count above the limit.

    Arguments:
      deltas   = (n_points,) delta chi2 of one setting.
      selected = (n_points,) boolean, the points of the group.

    Returns:
      (largest, median, above, count); largest and median are None for an
      empty group.
    """
    values = deltas[selected]
    count = len(values)
    if 0 == count:
        return None, None, 0, 0
    above = int(np.sum(values > DELTA_CHI2_LIMIT))
    return float(np.max(values)), float(np.median(values)), above, count


def choose_setting(
    settings,  # the list of build_settings
    deltas,  # (n_points, n_settings) delta chi2
    seconds,  # (n_points, n_settings) time per evaluation [s]
):
    """Apply the selection rule of the module docstring.

    Arguments:
      settings = the list of build_settings, in construction-cost order.
      deltas   = (n_points, n_settings) delta chi2 against the reference.
      seconds  = (n_points, n_settings) time per evaluation [s].

    Returns:
      (chosen, passing, tied, fastest): the chosen index, the list of
      passing indices, the list of indices tied with the fastest, and the
      index of the fastest passing setting.
    """
    n_points = deltas.shape[0]
    passing = []
    for index in range(len(settings)):
        if DELTA_CHI2_LIMIT >= float(np.max(deltas[:, index])):
            passing.append(index)
    # the reference has delta chi2 = 0 at every point, so passing is never
    # empty
    fastest = passing[0]
    for index in passing:
        if np.mean(seconds[:, index]) < np.mean(seconds[:, fastest]):
            fastest = index
    tied = []
    for index in passing:
        # paired difference: the same points in the same process, so the
        # point-to-point spread of the evaluation time cancels
        difference = seconds[:, index] - seconds[:, fastest]
        mean_difference = float(np.mean(difference))
        standard_error = float(np.std(difference, ddof=1)) / np.sqrt(n_points)
        if mean_difference <= TIE_STANDARD_ERRORS * standard_error:
            tied.append(index)
    # An accuracy improvement with no measurable time cost is worth keeping.
    chosen = max(tied, key=lambda index: (
        settings[index]["cap"], settings[index]["radial"],
        -settings[index]["gg_tol"], -settings[index]["gs_tol"],
    ))
    return chosen, passing, tied, fastest


def compared_keys(
    space,  # "real" or "fourier"
    likelihood_values,  # the recorded likelihood settings
):
    """Return the shipped keys whose value reaches the data vector.

    Arguments:
      space             = "real" or "fourier".
      likelihood_values = the recorded likelihood settings; their
                          adopt_limber_gg and adopt_limber_gs say which
                          tolerance is in use.

    Returns:
      (keys, notes): the SHIPPED_KEYS the check compares, and one sentence
      per key it does not compare, saying why.
    """
    keys = ["lmax_nonlimber", "nonlimber_accuracyboost"]
    notes = []
    if "fourier" == space:
        notes.append(
            "the tolerances are not compared: the Fourier-space data vector "
            "never takes the early exit")
        return keys, notes
    if 0 == int(likelihood_values["adopt_limber_gs"]):
        keys.append("nonlimber_tolerance_gs")
    else:
        notes.append(
            "nonlimber_tolerance_gs is not compared: gamma_t is Limber "
            "(adopt_limber_gs 1), so it does not reach the data vector")
    if 0 == int(likelihood_values["adopt_limber_gg"]):
        keys.append("nonlimber_tolerance_gg")
    else:
        notes.append(
            "nonlimber_tolerance_gg is not compared: w(theta) is Limber "
            "(adopt_limber_gg 1), so it does not reach the data vector")
    return keys, notes


def format_number(value):
    """Format a statistic for the table; None prints as "-".

    Arguments:
      value = a float or None.

    Returns:
      the formatted text.
    """
    if value is None:
        return "-"
    return f"{value:.3g}"


def write_record(
    output,  # path of the text record
    header,  # list of header lines (settings of the run)
    settings,  # the list of build_settings
    in_use,  # list of (gg, gs) tolerances in use per setting, or None
    deltas,  # (n_points, n_settings) delta chi2
    seconds,  # (n_points, n_settings) time per evaluation [s]
    held,  # (n_points,) boolean held flags
    selection,  # the return value of choose_setting
    reference_index,  # position of the reference in settings
    footer,  # list of lines after the table (choice and verdict)
):
    """Print the table and write it to the selected output path.

    Arguments:
      header          = list of header lines (settings of the run).
      settings        = the list of build_settings.
      in_use          = list of (gg, gs) tolerances in use per setting (they
                        differ from the settings above accuracyboost 1), or
                        None in Fourier space.
      deltas          = (n_points, n_settings) delta chi2.
      seconds         = (n_points, n_settings) time per evaluation [s].
      held            = (n_points,) boolean held flags.
      selection       = the return value of choose_setting.
      reference_index = position of the reference in settings.
      footer          = list of lines after the table.

    Returns:
      nothing. The output text file contains the table and verdict.
    """
    (
        chosen,
        passing,
        tied,
        fastest,
    ) = selection
    n_points = deltas.shape[0]
    drawn = np.logical_not(held)
    everything = np.ones(n_points, dtype=bool)
    lines = []
    for line in header:
        lines.append("# " + line)
    lines.append("")
    lines.append(
        "| cap | radial boost | tol gs | tol gg | tol in use gg/gs "
        "| held: max / median / > 0.2 "
        "| drawn: max / median / > 0.2 "
        "| all: max | time [ms] | passes | note |",
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for index in range(len(settings)):
        setting = settings[index]
        column = deltas[:, index]
        held_stats = group_statistics(
            deltas=column,
            selected=held,
        )
        drawn_stats = group_statistics(
            deltas=column,
            selected=drawn,
        )
        all_stats = group_statistics(
            deltas=column,
            selected=everything,
        )
        if 0 == held_stats[3]:
            held_text = "no held points"
        else:
            held_text = (f"{format_number(held_stats[0])} / "
                         f"{format_number(held_stats[1])} / "
                         f"{held_stats[2]} of {held_stats[3]}")
        drawn_text = (f"{format_number(drawn_stats[0])} / "
                      f"{format_number(drawn_stats[1])} / "
                      f"{drawn_stats[2]} of {drawn_stats[3]}")
        milliseconds = 1000.0 * seconds[:, index]
        error = float(np.std(milliseconds, ddof=1)) / np.sqrt(n_points)
        time_text = f"{np.mean(milliseconds):.1f} +- {error:.1f}"
        if in_use is None:
            in_use_text = "-"
        else:
            in_use_text = f"{in_use[index][0]:g}/{in_use[index][1]:g}"
        notes = []
        if index == reference_index:
            notes.append("reference")
        if index == fastest:
            notes.append("fastest passing")
        if index in tied and index != fastest:
            notes.append("ties in time")
        if index == chosen:
            notes.append("NATIVE-TIME CHOICE")
        passes = "no"
        if index in passing:
            passes = "yes"
        lines.append(
            f"| {setting['cap']} | {setting['radial']:g} | {setting['gs_tol']:g} | "
            f"{setting['gg_tol']:g} | {in_use_text} | {held_text} | "
            f"{drawn_text} | {format_number(all_stats[0])} | {time_text} | "
            f"{passes} | {', '.join(notes)} |",
        )
    lines.append("")
    for line in footer:
        lines.append("# " + line)
    # "\n".join puts one newline between the lines; the last one ends the file
    text = "\n".join(lines) + "\n"
    print(text, flush=True)
    output.write_text(text, encoding="utf-8")
    print(f"record written: {output}", flush=True)


def scan_local_points(
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    read_vector,  # zero-argument function returning the masked theory vector
    precision,  # (n, n) masked inverse covariance
    points,  # all stored points
    settings,  # the list of build_settings
    reference_index,  # position of the reference in settings
    production,  # the likelihood's own setting
    threads,  # OpenMP threads of the timed calls
    rank,  # this process's MPI rank (0 without MPI)
    size,  # number of MPI processes (1 without MPI)
    camb_physics,  # dict of checked CAMB settings, completed here
):
    """Scan this process's share of the points: rank, rank + size, ...

    After the first point it checks what the run itself applied: the
    OpenMP maximum and the transfer accuracy, k range and N_eff from CAMB.

    Arguments:
      model, ci, read_vector, precision, settings, reference_index,
      production, threads = as in scan_point.
      points       = all stored points; this process takes every size-th
                     one starting at rank.
      rank, size   = the MPI rank and the number of processes.
      camb_physics = dict of source CAMB settings; the applied transfer settings
                     and N_eff are added under "runtime".

    Returns:
      {point index: (deltas, seconds, predictions)} for this process's points.

    Raises:
      ValueError if CAMB applied different accuracy controls or N_eff.
      AssertionError for unexpected OpenMP allocation or an invalid vector.
    """
    local = {}
    first = True
    for index in range(rank, len(points), size):
        start = time.perf_counter()
        (
            deltas,
            seconds,
            predictions,
        ) = scan_point(
            model=model,
            ci=ci,
            read_vector=read_vector,
            precision=precision,
            point=points[index],
            settings=settings,
            reference_index=reference_index,
            production=production,
            rotation=index % len(settings),
            threads=threads,
            warm_up=first,
        )
        if first:
            # CDLL opens the compiled library already loaded in this
            # process, so omp_get_max_threads reports the team in use
            native_threads = CDLL(ci.__file__).omp_get_max_threads()
            if native_threads != threads:
                raise AssertionError(
                    f"cosmolike runs {native_threads} OpenMP threads, "
                    f"OMP_NUM_THREADS asks for {threads}",
                )
            # the first return value (CAMB's results object) is not needed
            unused_results, transfer = (
                model.theory["camb.transfers"].get_CAMB_transfers()
            )
            params = transfer.Params
            applied = {
                "nnu": float(params.N_eff),
                "AccuracyBoost": float(params.Accuracy.AccuracyBoost),
                "k_per_logint": int(params.Transfer.k_per_logint),
                "kmax": float(params.Transfer.kmax),
            }
            for key, value in applied.items():
                if not np.isclose(value, camb_physics[key], rtol=0, atol=1e-6):
                    raise ValueError(
                        f"rank {rank}: CAMB applied {key}={value}; "
                        f"expected {camb_physics[key]}"
                    )
            camb_physics["runtime"] = applied
            print(
                f"rank {rank}: initialized CAMB {applied}, "
                f"native OpenMP maximum {native_threads}",
                flush=True,
            )
            first = False
        local[index] = (deltas, seconds, predictions)
        print(
            f"  rank {rank}: point {index + 1}/{len(points)} "
            f"({time.perf_counter() - start:.1f} s)",
            flush=True,
        )
    return local


def summarize_scan(
    output,  # text record and filename stem of the companion prediction archive
    precision,  # masked inverse covariance, stored once for all points and settings
    gathered,  # results, error, CAMB settings and precision digest for each rank
    inputs,  # the return value of load_scan_inputs
    settings,  # the list of build_settings
    reference_index,  # position of the reference in settings
    in_use,  # list of (gg, gs) tolerances in use per setting, or None
    recorded,  # the likelihood settings the example runs with
    space,  # "real" or "fourier"
    shipped,  # {key: value} of the class yaml
    class_yaml,  # the class yaml path, relative to the project
    threads,  # OpenMP threads per process
    size,  # number of processes
    camb_physics,  # dict of checked CAMB settings of this process
):
    """Assemble the results, choose the setting, write the record.

    Arguments:
      gathered        = results, optional error, effective CAMB settings and
                        precision digest from each process. Each point carries
                        its distances, timings and masked predictions.
      inputs          = the return value of load_scan_inputs.
      settings        = the list of build_settings.
      reference_index = position of the reference in settings.
      in_use          = list of (gg, gs) tolerances in use per setting, or
                        None in Fourier space.
      recorded        = the likelihood settings the example runs with.
      space           = "real" or "fourier".
      shipped         = {key: value} of the class yaml.
      class_yaml      = the class yaml path, relative to the project.
      threads         = OpenMP threads per process.
      size            = number of processes.
      camb_physics    = dict of checked CAMB settings of this process.

    Returns:
      0 when the class yaml ships the chosen values, 1 otherwise.

    Raises:
      RuntimeError when a process failed or a point has no result.
    """
    points = inputs["points"]
    held = inputs["held"]
    n_points = len(points)
    status = 0
    failures = []
    deltas = np.zeros((n_points, len(settings)))
    seconds = np.zeros((n_points, len(settings)))
    filled = np.zeros(n_points, dtype=bool)
    predictions = np.empty((n_points, len(settings), len(precision)), dtype=np.float64)
    precision_hash = hashlib.sha256(precision.tobytes()).hexdigest()
    for part in gathered:
        (
            part_results,
            part_failure,
            part_physics,
            part_precision_hash,
        ) = part
        if part_failure is not None:
            failures.append(part_failure)
            continue
        if part_physics != camb_physics or part_precision_hash != precision_hash:
            raise ValueError("MPI ranks used different CAMB settings or precision matrices")
        for index in part_results:
            if not 0 <= index < n_points or filled[index]:
                raise ValueError(f"Invalid or duplicate scan point index {index}")
            deltas[index] = part_results[index][0]
            seconds[index] = part_results[index][1]
            predictions[index] = part_results[index][2]
            filled[index] = True
    if 0 < len(failures):
        raise RuntimeError("the scan failed:\n  " + "\n  ".join(failures))
    if not filled.all():
        raise RuntimeError(
            f"{int(np.sum(~filled))} of {n_points} points have no result",
        )
    selection = choose_setting(
        settings=settings,
        deltas=deltas,
        seconds=seconds,
    )
    chosen = settings[selection[0]]
    chosen_values = {
        "lmax_nonlimber": chosen["cap"],
        "nonlimber_accuracyboost": chosen["radial"],
        "nonlimber_tolerance_gs": chosen["gs_tol"],
        "nonlimber_tolerance_gg": chosen["gg_tol"],
    }
    (
        keys,
        notes,
    ) = compared_keys(
        space=space,
        likelihood_values=recorded,
    )
    mismatches = []
    for key in keys:
        if float(shipped[key]) != float(chosen_values[key]):
            mismatches.append(
                f"{key}: shipped {shipped[key]}, chosen {chosen_values[key]:g}",
            )
    n_held = int(np.sum(held))
    project = os.path.basename(os.path.dirname(TESTS_DIR))
    camb_text = []
    for key in camb_physics:
        camb_text.append(f"{key} {camb_physics[key]}")
    likelihood_text = []
    for key in recorded:
        likelihood_text.append(f"{key} {recorded[key]}")
    shipped_text = []
    for key in SHIPPED_KEYS:
        shipped_text.append(f"{key} {shipped[key]}")
    header = [
        f"Non-Limber settings scan: {project} {inputs['example']} "
        f"({space} space)",
        "script: tests/data_vector/nonlimber_settings_scan.py",
        f"configuration: {inputs['configuration']}, the N-random-models "
        "example as that check evaluates it",
        f"points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), "
        f"{n_points} points: {n_points - n_held} drawn, {n_held} held",
        "CAMB: " + ", ".join(camb_text),
        "likelihood as run: " + ", ".join(likelihood_text),
        f"threads: {threads} OpenMP per process, {size} process(es)",
        f"reference: lmax_nonlimber {REFERENCE_CAP}, radial boost {REFERENCE_RADIAL:g}, tolerances (gs, gg) = "
        f"({REFERENCE_PAIR[0]:g}, {REFERENCE_PAIR[1]:g}), the exit off",
        "delta chi2 = (d - d_ref)^T C^-1 (d - d_ref), C^-1 the masked "
        f"inverse covariance; '> 0.2' counts the points above {DELTA_CHI2_LIMIT}",
        "time: one cosmolike data-vector computation after a table "
        f"refresh, mean +- standard error over the {n_points} points",
    ]
    footer = [
        "rule: the fastest setting whose largest delta chi2 over all "
        f"{n_points} points is <= {DELTA_CHI2_LIMIT}; settings within "
        f"{TIE_STANDARD_ERRORS:g} standard errors of its time (paired "
        "over the points) tie; choose the stricter tied setting",
        f"time-ranked setting: lmax_nonlimber {chosen['cap']}, radial boost {chosen['radial']:g}, nonlimber_tolerance_gs "
        f"{chosen['gs_tol']:g}, nonlimber_tolerance_gg {chosen['gg_tol']:g}",
        f"shipped ({class_yaml}): " + ", ".join(shipped_text),
    ]
    for note in notes:
        footer.append(note)
    if inputs["bank"] == "focused":
        shipped_index = next((index for index, setting in enumerate(settings)
                              if all(float(setting[name]) == float(shipped[key])
                                     for name, key in (("cap", "lmax_nonlimber"),
                                                       ("gs_tol", "nonlimber_tolerance_gs"),
                                                       ("gg_tol", "nonlimber_tolerance_gg"),
                                                       ("radial", "nonlimber_accuracyboost")))), None)
        if shipped_index is None:
            raise ValueError("The shipped setting is missing from the focused scan")
        shipped_max = float(np.max(deltas[:, shipped_index]))
        status = int(not shipped_max < DELTA_CHI2_LIMIT)
        footer.append(f"focused MCMC maximum delta chi2: {shipped_max:.9g}")
        footer.append("verdict: " + ("PASS" if status == 0 else "FAIL") +
                      f", shipped setting on all {n_points} focused points")
    else:
        footer.append("broad-prior ranking guides postprocessing; "
                      "the focused bank decides MCMC acceptance")
        if mismatches:
            footer.append("native-time choice differs from MCMC setting: " +
                          "; ".join(mismatches))
        footer.append("verdict: COMPLETE, all broad points scored")
    # Store points in their original table order. A new reference can then be
    # compared with every saved vector using this single survey precision.
    archive = Path(u.TESTS_DIR).parent / inputs["archive"]
    if sha256_of_file(archive) != inputs["archive_sha256"]:
        raise ValueError(f"Point table changed during the scan: {archive}")
    with np.load(archive, allow_pickle=False) as bank:
        names = bank["names"]
        values = np.empty((len(points), len(names)), dtype=np.float64)
        for row, point in enumerate(points):
            for column, name in enumerate(names):
                values[row, column] = point[name]
        np.testing.assert_array_equal(values, bank["values"])
        np.savez_compressed(
            output.with_suffix(".npz"),
            predictions=predictions,
            precision=precision,
            names=names,
            values=values,
            point_ids=bank["seeds"] if "seeds" in bank else bank["proposal_indices"],
            point_id_kind="seed" if "seeds" in bank else "proposal_index",
            point_bank=inputs["bank"],
            held=held,
            caps=[setting["cap"] for setting in settings],
            radial_boost=[setting["radial"] for setting in settings],
            gs_tolerance=[setting["gs_tol"] for setting in settings],
            gg_tolerance=[setting["gg_tol"] for setting in settings],
            reference_index=reference_index,
            delta_chi2=deltas,
            seconds=seconds,
            configuration=inputs["configuration"],
            configuration_sha256=sha256_of_file(
                Path(u.TESTS_DIR).parent / inputs["configuration"]
            ),
            point_table_sha256=inputs["archive_sha256"],
            likelihood=inputs["likelihood"],
            likelihood_settings_json=json.dumps(recorded, sort_keys=True),
            camb_settings_json=json.dumps(camb_physics, sort_keys=True),
            omp_threads=threads,
            mpi_ranks=size,
        )
    write_record(
        output=output,
        header=header,
        settings=settings,
        in_use=in_use,
        deltas=deltas,
        seconds=seconds,
        held=held,
        selection=selection,
        reference_index=reference_index,
        footer=footer,
    )
    return status


def main():
    """Run the scan, choose the setting, write the record, check the yaml.

    Returns:
      the process exit status: 0 when the class yaml ships the chosen
      values, 1 otherwise.
    """
    parser = argparse.ArgumentParser(
        description="Scan the non-Limber early exit and cap on the "
                    "N-random-models points",
    )
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="split the points over the MPI processes of mpirun",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(RECORD_FILE),
        help="text record path (.txt); the prediction archive uses the same stem (.npz)",
    )
    parser.add_argument("--bank", choices=("broad", "focused"), default="broad",
                        help="the 50 broad or 25 focused N-models points")
    parser.add_argument(
        "--benchmark-full-cost", action="store_true",
        help="time complete evaluations at the selected bank; --output must end in .json",
    )
    parser.add_argument(
        "--benchmark-setting", choices=("mcmc", "cap225_off", "cap400_off"),
        default="mcmc", help="setting for --benchmark-full-cost",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    wanted_suffix = ".json" if args.benchmark_full_cost else ".txt"
    if output.suffix != wanted_suffix or not output.parent.is_dir():
        parser.error(f"--output requires a {wanted_suffix} path in an existing directory")
    if args.benchmark_full_cost and args.mpi:
        parser.error("--benchmark-full-cost runs in one process; omit --mpi")
    if not args.benchmark_full_cost and args.benchmark_setting != "mcmc":
        parser.error("--benchmark-setting requires --benchmark-full-cost")
    communicator = None
    rank = 0
    size = 1
    if args.mpi:
        from mpi4py import MPI

        communicator = MPI.COMM_WORLD
        rank = communicator.Get_rank()
        size = communicator.Get_size()
    elif 1 < int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")):
        parser.error("use --mpi under mpirun, or every process repeats the scan")
    threads = int(os.environ["OMP_NUM_THREADS"])

    # every check below runs before the model is built; it also moves the
    # process to ROOTDIR, the folder the yaml paths are relative to
    prepare_environment()
    inputs = load_scan_inputs(bank=args.bank)
    camb_physics = check_camb_physics(
        info=inputs["info"],
        configuration=inputs["configuration"],
    )
    (
        shipped,
        class_yaml,
    ) = read_shipped_values(likelihood_name=inputs["likelihood"])
    points = inputs["points"]

    if args.benchmark_full_cost:
        benchmark_setting = {
            "mcmc": {},
            "cap225_off": {
                "lmax_nonlimber": 225,
                "nonlimber_accuracyboost": 1,
                "nonlimber_tolerance_gg": 0,
                "nonlimber_tolerance_gs": 0,
            },
            "cap400_off": {
                "lmax_nonlimber": 400,
                "nonlimber_accuracyboost": 1,
                "nonlimber_tolerance_gg": 0,
                "nonlimber_tolerance_gs": 0,
            },
        }[args.benchmark_setting]
        inputs["info"]["likelihood"][inputs["likelihood"]].update(benchmark_setting)
        elapsed = []
        with build_model(info=inputs["info"]) as model:
            sampled = set(model.parameterization.sampled_params())
            if sampled != set(points[0]):
                raise AssertionError("the saved point bank does not match the live model")
            for index, point in enumerate(points):
                start = time.perf_counter()
                evaluate_point(model, point)
                elapsed.append(time.perf_counter() - start)
                print(f"full evaluation {index + 1}/{len(points)}: {elapsed[-1]:.3f} s", flush=True)
        result = {
            "script": "tests/data_vector/nonlimber_settings_scan.py --benchmark-full-cost",
            "configuration": inputs["configuration"],
            "configuration_sha256": sha256_of_file(
                Path(u.TESTS_DIR).parent / inputs["configuration"]
            ),
            "point_bank": inputs["bank"],
            "point_table": inputs["archive"],
            "point_table_sha256": inputs["archive_sha256"],
            "point_count": len(points),
            "omp_threads": threads,
            "camb_settings": camb_physics,
            "benchmark_setting": args.benchmark_setting,
            "likelihood_overrides": benchmark_setting,
            "seconds": elapsed,
            "mean_seconds": float(np.mean(elapsed)),
            "standard_error_seconds": float(np.std(elapsed, ddof=1) / np.sqrt(len(elapsed))),
        }
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"record written: {output}", flush=True)
        return 0

    if 0 == rank:
        print(
            f"building the model of {inputs['example']} "
            f"({inputs['configuration']}) in {size} process(es) ...",
            flush=True,
        )
    local = {}
    failure = None
    with build_model(info=inputs["info"]) as model:
        like = model.likelihood[inputs["likelihood"]]
        sampled = set(model.parameterization.sampled_params())
        if sampled != set(points[0]):
            raise AssertionError(
                "the stored points and the model sample different parameters:\n"
                f"  only in the model: {sorted(sampled - set(points[0]))}\n"
                f"  only in the points: {sorted(set(points[0]) - sampled)}\n"
                "check the named point table against the live sampled parameters",
            )
        recorded = {}
        for key in RECORDED_LIKELIHOOD_KEYS:
            if not hasattr(like, key):
                raise AttributeError(
                    f"the likelihood {inputs['likelihood']} has no {key}; "
                    f"declare it in {class_yaml}",
                )
            recorded[key] = getattr(like, key)
        production = {
            "cap": int(recorded["lmax_nonlimber"]),
            "radial": float(recorded["nonlimber_accuracyboost"]),
            "gs_tol": float(recorded["nonlimber_tolerance_gs"]),
            "gg_tol": float(recorded["nonlimber_tolerance_gg"]),
        }
        (
            ci,
            read_vector,
            precision,
            space,
        ) = vector_reader(model=model)
        (
            settings,
            reference_index,
        ) = build_settings(space=space)

        # the tolerances in use (divided by 1 + 2 (accuracyboost - 1) above
        # accuracyboost 1), read back from cosmolike for every real-space
        # setting
        in_use = None
        if "real" == space:
            in_use = []
            for setting in settings:
                apply_setting(
                    ci=ci,
                    setting=setting,
                )
                effective = ci.get_nonlimber_tolerance()
                in_use.append((float(effective[0]), float(effective[1])))

        try:
            local = scan_local_points(
                model=model,
                ci=ci,
                read_vector=read_vector,
                precision=precision,
                points=points,
                settings=settings,
                reference_index=reference_index,
                production=production,
                threads=threads,
                rank=rank,
                size=size,
                camb_physics=camb_physics,
            )
        except Exception as error:
            if communicator is None:
                raise
            # under MPI every process must reach the gather below, or the
            # others wait forever; rank 0 raises the error after it
            traceback.print_exc()
            failure = f"rank {rank}: {type(error).__name__}: {error}"

    # Keep one precision matrix on rank zero. A digest verifies that the
    # other ranks used the same matrix without transferring it over MPI.
    part = (
        local,
        failure,
        camb_physics,
        hashlib.sha256(precision.tobytes()).hexdigest(),
    )
    if communicator is not None:
        gathered = communicator.gather(part, root=0)
    else:
        gathered = [part]
    status = 0
    summary_error = None
    if 0 == rank:
        try:
            status = summarize_scan(
                output=output,
                precision=precision,
                gathered=gathered,
                inputs=inputs,
                settings=settings,
                reference_index=reference_index,
                in_use=in_use,
                recorded=recorded,
                space=space,
                shipped=shipped,
                class_yaml=class_yaml,
                threads=threads,
                size=size,
                camb_physics=camb_physics,
            )
        except Exception:
            if communicator is None:
                raise
            # the other processes wait in the broadcast below; they leave
            # with this error instead of waiting forever
            traceback.print_exc()
            summary_error = "rank 0 could not summarize the scan (traceback above)"
    if communicator is not None:
        # every process leaves with rank 0's verdict
        (
            status,
            summary_error,
        ) = communicator.bcast(
            (status, summary_error),
            root=0,
        )
        if summary_error is not None:
            raise RuntimeError(summary_error)
    return status


if "__main__" == __name__:
    sys.exit(main())
