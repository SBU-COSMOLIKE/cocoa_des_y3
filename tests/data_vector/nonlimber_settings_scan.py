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

Words used below. A setting is one row of the scan: a cap and a pair of
tolerances. The test sample is the set of points the run evaluates;
--bank names it:
  - the focused sample: 25 points near the fiducial cosmology, where the
    chains spend their time (tests/nmodels_focused_example2.npz: 13
    inside the joint 68% region of the Fisher approximation of cosmology
    and nuisance parameters, 12 between its 68% and 95% regions);
  - the broad sample: 50 points drawn over the whole prior, far from the
    fiducial cosmology included (tests/nmodels_points_example2.npz).

What the scan decides. On the focused sample it chooses the MCMC
setting, the default the Lambda-CDM class yamls ship (golden rule 1: the
cheapest setting accurate enough where the chains spend their time).
Every row is eligible, the shipped setting included: the selection can
lower the default as well as raise it. --apply-selection then writes the
choice into the class yamls of NONLIMBER_DEFAULTS and into every example
or benchmark yaml that pins the keys. On the broad sample it reports the
error of every setting and chooses the postprocessing setting: the
setting used to evaluate chain samples again after an MCMC (for example
with Cobaya's post), when only the accuracy changes. The broad points
never set the MCMC setting. A postprocessing setting must be at least as
strict as the MCMC setting it follows, so only those rows can be chosen
(selection rule, step 1). Run the focused sample first: the broad
selection reads the MCMC setting the class yaml ships.

The grid. At cap 225 the two exits are tested independently and together.
Caps 300, 400, 600 and 800 are evaluated with both exits disabled. The
reference is the exit off, tolerances (0, 0), at the cap REFERENCE_CAP
(800); it is itself one of the scanned settings.

The reference stability. The row at STABILITY_CAP (600, both exits off)
is also scored against the reference, as a measure of the error of the
reference itself. It is reported only: the record lists the largest
value, the median and the value at every point, with no limit and no
verdict, and it changes neither the selection nor the exit status.

The points. The 25 focused or the 50 broad points of the project's
N-random-models check, independent of the reference vectors. In projects
that draw part of the broad points with Omega_m, A_s and the lens biases
held at the fiducial (the archive's "held" flags), the held and the drawn
points are reported separately; the focused points have no held points.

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
Only the cap and the two tolerances change between evaluations.

How one model serves every setting. The likelihood sends the cap and the
tolerances to cosmolike once, when it initializes. This script then changes
them directly with the compiled setters (init_lmax_nonlimber,
init_nonlimber_tolerance) and asks cosmolike for the data vector of the
cosmology already loaded: CAMB runs once per point, not once per setting.
init_lmax_nonlimber also draws a new table nonce (Ntable.random, the number
every cosmolike table cache compares to decide whether to rebuild), so
every setting is computed from rebuilt tables, as at a new MCMC step. After
the scan of a point, the likelihood's own settings are restored and the
data vector must equal the one of the full Cobaya evaluation bit for bit:
this shows that the setter path reproduces the likelihood and that no
setting leaks into the next point.

The time. The cosmolike time per evaluation is the wall time of one
data-vector computation after the table refresh, averaged over the
points. Every setting is timed at the same points, in the same process,
with the same OpenMP thread count; the order of the settings rotates from
point to point, and the first point of each process runs one untimed pass
over all settings first (the warm-up), so first-time memory allocations do
not enter the timings. The time leaves out the part of an evaluation that
does not depend on these settings (CAMB and the transfer of the cosmology
into cosmolike). The times are reported in the record for information
only: the selection rule below never reads them, because a timing changes
with the load of the machine and a rerun must select the same setting.

The selection rule, the same on both samples except step 1:
  1. on the focused sample every setting is eligible. On the broad sample
     a setting is eligible when it is at least as strict as the setting
     the Lambda-CDM example ships: cap >= the example's cap, gg tolerance
     <= the example's, gs tolerance <= the example's (0, the exit off, is
     the strictest tolerance). Looser settings stay in the table with their
     errors but are never chosen;
  2. the selection order lists the eligible settings cheapest first,
     sorted by the key (number of zero tolerances, cap, -tol_gg, -tol_gs).
     A zero tolerance never takes the early exit, so fewer zeros is
     cheaper; a lower cap projects fewer multipoles with the non-Limber
     projection; a larger tolerance exits earlier. The gg tolerance is
     compared before the gs tolerance because the clustering non-Limber
     block costs most;
  3. a setting passes when its delta chi2 is below DELTA_CHI2_LIMIT at
     every point of the sample;
  4. the selected setting is the first passing setting of the selection
     order;
  5. when no eligible setting passes, the selected setting is, on the
     broad sample (postprocessing), the eligible one with the smallest
     largest delta chi2 over the points (a tie goes to the smaller median,
     then to the earlier setting of the order): postprocessing must bring
     down the largest error. On the focused sample (MCMC) it is the
     eligible one with the smallest median (a tie goes to the earlier
     setting). A warning that lists every point at or above
     DELTA_CHI2_LIMIT for that setting is printed and written to the
     record. The script still selects; it does not fail.
The reference (cap REFERENCE_CAP, both exits off) is eligible on the
focused sample, and on the broad sample whenever the example's cap is at
most REFERENCE_CAP; it has delta chi2 = 0 at every point, so step 4 then
always finds a setting (at worst the reference); step 5 keeps the rule
the same as in the other accuracy scans of the project. The script stops
before the scan when no row is eligible.

The exit status. On the focused sample it is 0 when a setting passes at
every focused point (the reference always does) and 1 otherwise. On the
broad sample it is 0 once every point has a result: broad-point failures
are reported, they do not reject the MCMC setting. Both records also state the measured errors of the shipped Lambda-CDM
example setting.

The reference vectors. The reference row of every point (cap
REFERENCE_CAP, both exits off) is the most expensive row of the scan, and
it does not depend on the MCMC setting the scan selects. It is kept in
the project's reference store, tests/data_vector/references/
(shared_test_units.reference_store): one entry per sample, keyed by the
example's likelihood, the full resolved setting of the reference, the
points and the computation identity (the source files of the computation
and the model physics). When the entry exists the scan reuses it and
skips the reference row (its time is then reported as stored, not
measured); otherwise the scan computes the row and writes the entry.
--recompute-references computes it again. The record lists the entry and
whether it was reused.

Output: a text record with the settings of the run, the table and the
choice; the same text is printed. The default record of each sample:
tests/data_vector/nonlimber_settings_scan_focused.txt (focused) and
tests/data_vector/nonlimber_settings_scan.txt (broad); --record PATH
writes another file (for example in a run folder).

Publishing without a copy step (no scan, no model):
  - --apply-selection PATH: compares the MCMC setting of a focused record
    with the default. By default it only reports: every yaml line the
    selection would change (the class yamls of NONLIMBER_DEFAULTS and
    every example or benchmark yaml that pins the keys;
    apply_selected_settings.apply_defaults with write=False) is printed
    on a line that starts with "RECOMMENDED" and logged with
    --change-log FILE; no yaml and no record is written. With
    --write-yamls the setting becomes the default: the lines are written
    (the w0wa examples and the snapshots of PINNED_EXCLUDED keep their
    values), each change logged with --change-log FILE, and the record is
    copied onto the focused record. A changed default prints a line that
    starts with "CHANGED".
  - --install-record PATH: copies a broad record onto --record (default
    the committed broad record) and prints whether the postprocessing
    choice changed (a line that starts with "CHANGED"). The postprocessing
    setting is not a yaml default: the installed record is its published
    place, and the README (the non-Limber early-exit section) quotes it.

Run from the Cocoa/ folder, with the cocoa environment active and
start_cocoa.sh sourced, either in one process or with the points split over
MPI processes:

    python projects/des_y3/tests/data_vector/nonlimber_settings_scan.py \\
        --bank focused
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/des_y3/tests/data_vector/nonlimber_settings_scan.py \\
        --mpi --bank broad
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
import sys
import time
import traceback

# The tests folder is not a package; put it on the import path so the
# project's harness (tests/cocoa_test_utils.py) imports from any folder.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
import cocoa_test_utils as u

import numpy as np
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

# Each row lists (cap, gg tolerance, gs tolerance). The five exact-cap
# rows separate an early exit from a change in the FKEM–Limber hand-off;
# caps 600 and 800 are the stability row and the reference.
# Independent gg and gs exits isolate clustering and galaxy–galaxy lensing.
# The record's table keeps this order; the selection walks the rows in the
# cheapest-first order of selection_order instead.
SCAN_SETTINGS = (
    (225, 0.0, 0.0),
    (300, 0.0, 0.0),
    (400, 0.0, 0.0),
    (600, 0.0, 0.0),
    (800, 0.0, 0.0),
    (225, 0.001, 0.0),
    (225, 0.0005, 0.0),
    (225, 0.0001, 0.0),
    (225, 0.0, 0.001),
    (225, 0.0, 0.0005),
    (225, 0.0, 0.0001),
    (225, 0.0005, 0.0005),
    (225, 0.0002, 0.0002),
    (225, 0.0001, 0.0001),
    (225, 0.001, 0.0002),
    (225, 0.0005, 0.0001),
)
REFERENCE_CAP = 800
REFERENCE_PAIR = (0.0, 0.0)
# The reference stability: the row at STABILITY_CAP, both exits off, is
# scored against the reference and reported (no limit, no verdict).
STABILITY_CAP = 600

# The physics every configuration this run reads must have (golden rule 13
# of the Cocoa maintenance rules): HMCode2020 nonlinear power and N_eff =
# 3.046 (CAMB's own default is 3.044).
REQUIRED_CAMB_PHYSICS = {
    "halofit_version": "mead2020",
    "nnu": 3.046,
    "standard_neutrino_neff": 3.046,
}

# The likelihood keys the selection compares with the class yaml.
SHIPPED_KEYS = (
    "lmax_nonlimber",
    "nonlimber_tolerance_gs",
    "nonlimber_tolerance_gg",
)

# The likelihood settings printed in the record, read back from the
# initialized likelihood (the values the example runs with).
RECORDED_LIKELIHOOD_KEYS = (
    "accuracyboost",
    "integration_accuracy",
    "nonlimber_accuracyboost",
    "adopt_limber_gg",
    "adopt_limber_gs",
    "nonlimber_lowrank_gg",
    "lmax_nonlimber",
    "nonlimber_tolerance_gs",
    "nonlimber_tolerance_gg",
)

# The published record of each test sample, next to this script.
RECORD_FILES = {
    "focused": os.path.join(
        TESTS_DIR,
        "data_vector",
        "nonlimber_settings_scan_focused.txt",
    ),
    "broad": os.path.join(
        TESTS_DIR,
        "data_vector",
        "nonlimber_settings_scan.txt",
    ),
}
# The record line that names the choice of each test sample.
SELECTION_PREFIXES = {
    "focused": "# selected MCMC setting: ",
    "broad": "# selected postprocessing setting: ",
}
# The likelihood classes whose MCMC default the focused selection sets: the
# classes of the scanned N-models example (combo_3x2pt) and the 2x2pt class,
# which runs the same non-Limber clustering and lensing blocks. The cosmic
# shear class has no non-Limber spectrum, so its values are left as they are.
NONLIMBER_DEFAULTS = (
    "des_y3.combo_3x2pt",
    "des_y3.combo_2x2pt",
)


def install_record(
    source,  # a record of a broad scan (for example in a run folder)
    target,  # the record it replaces (by default the committed one)
):
    """Copy a broad scan record onto the published one and compare the choices.

    Arguments:
      source = path of a broad scan record (for example in a run folder).
      target = path of the record it replaces (by default the committed
               one).

    Returns:
      0; a changed choice (or a replaced record that named none) is
      printed on a line that starts with "CHANGED".

    Raises:
      ValueError when source names no selected postprocessing setting.
    """
    import shutil

    new = recorded_selection(path=source, bank="broad")
    if new is None:
        raise ValueError(f"{source} names no selected postprocessing setting")
    old = recorded_selection(path=target, bank="broad")
    if os.path.abspath(source) != os.path.abspath(target):
        shutil.copyfile(source, target)
        print(f"Installed {target}", flush=True)
    if new == old:
        print(f"Postprocessing setting unchanged: {new}", flush=True)
        return 0
    print(f"CHANGED: postprocessing setting {new}; replaced record: {old}. "
          "The README non-Limber early-exit section quotes it.", flush=True)
    return 0


def recorded_selection(
    path,  # a record of this script
    bank="broad",  # the test sample of the record
):
    """Return the selected setting of a record, or None.

    Arguments:
      path = a record of this script.
      bank = "focused" (the MCMC setting) or "broad" (the postprocessing
             setting).

    Returns:
      the text after SELECTION_PREFIXES[bank] (for example
      "lmax_nonlimber 225, nonlimber_tolerance_gs 0.0001,
      nonlimber_tolerance_gg 0.0001"), or None when the file is missing
      or has no line that starts with SELECTION_PREFIXES[bank].
    """
    prefix = SELECTION_PREFIXES[bank]
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        for line in handle:
            if line.startswith(prefix):
                return line[len(prefix):].strip()
    return None


def parse_selection(text):
    """Turn the text of a selected setting into likelihood values.

    Arguments:
      text = "lmax_nonlimber 225, nonlimber_tolerance_gs 0.0001,
             nonlimber_tolerance_gg 0.0001" (recorded_selection).

    Returns:
      {key: value} for SHIPPED_KEYS: the cap as int, the tolerances as
      float.

    Raises:
      ValueError when a key of SHIPPED_KEYS is missing or repeated.
    """
    values = {}
    for item in text.split(","):
        # each item is "<key> <value>"; split() drops the spaces around it
        words = item.split()
        if 2 != len(words) or words[0] not in SHIPPED_KEYS or words[0] in values:
            raise ValueError(
                f"cannot read the setting {text!r}: one '<key> <value>' item "
                f"per key of {SHIPPED_KEYS} is required")
        if "lmax_nonlimber" == words[0]:
            values[words[0]] = int(words[1])
        else:
            values[words[0]] = float(words[1])
    if len(values) != len(SHIPPED_KEYS):
        raise ValueError(f"the setting {text!r} lacks a key of {SHIPPED_KEYS}")
    return values


def apply_selection(
    source,  # a focused record (for example in a run folder)
    target,  # the published focused record
    project,  # project folder whose yamls are written
    change_log,  # tab-separated log of every yaml change, or None
    write=False,  # True writes the yamls; False only reports
    yamls=None,  # the working copies of a test run to write instead, or None
):
    """Make the MCMC setting of a focused record the default, then publish it.

    With yamls (a test run) the selection goes into the working copies of
    the run (apply_selected_settings.apply_working) and nothing is
    published: the record stays in the run folder.

    Steps:
      1. read the selected MCMC setting of source;
      2. write it into the class yamls of NONLIMBER_DEFAULTS and into
         every example or benchmark yaml that pins one of the keys
         (apply_selected_settings.apply_defaults), or with write=False
         only report those changes;
      3. with write=True, copy source onto target (a record that is not
         the default is not published).

    Arguments:
      source     = path of a focused record (for example in a run folder).
      target     = path of the published focused record.
      project    = project folder whose yamls are written.
      change_log = path of the tab-separated log of every yaml change, or
                   None (no log).
      write      = True writes the yamls and publishes source; False only
                   reports the lines that would change.
      yamls      = folder of the working copies of a test run, written in
                   place of the project's yamls; None writes the
                   project's yamls.

    Returns:
      0; a changed default prints a line that starts with "CHANGED", a
      recommended one a line that starts with "RECOMMENDED".

    Raises:
      ValueError when source names no selected MCMC setting.
    """
    import shutil

    # apply_selected_settings.py sits next to this script (the folder
    # Python puts first on the import path when it runs a script)
    from apply_selected_settings import apply_defaults

    text = recorded_selection(path=source, bank="focused")
    if text is None:
        raise ValueError(f"{source} names no selected MCMC setting")
    values = parse_selection(text)
    if yamls is not None:
        from apply_selected_settings import apply_working

        made = apply_working(
            folder=yamls,
            likelihoods=NONLIMBER_DEFAULTS,
            values=values,
            selection="nonlimber_settings_scan.py --bank focused",
            change_log=change_log,
        )
        print(f"working copies: MCMC non-Limber default {text} ({len(made)} yaml "
              f"lines changed in {yamls})", flush=True)
        # in a test run the record goes into the run's copy of the published
        # file (RUN/tests/...), where publish --kind run finds it; never
        # into tests/
        from shared_test_units.baseline_yamls import run_tests_dir

        if run_tests_dir() is not None:
            relative = os.path.relpath(RECORD_FILES["focused"], TESTS_DIR)
            run_record = os.path.join(run_tests_dir(), relative)
            os.makedirs(os.path.dirname(run_record), exist_ok=True)
            shutil.copyfile(source, run_record)
            print(f"Installed {run_record}", flush=True)
        return 0
    made = apply_defaults(
        project=project,
        likelihoods=NONLIMBER_DEFAULTS,
        values=values,
        selection="nonlimber_settings_scan.py --bank focused",
        change_log=change_log,
        write=write,
    )
    if not write:
        if made:
            print(f"RECOMMENDED: MCMC non-Limber default {text} ({len(made)} yaml "
                  "lines, not written; --write-yamls writes them)", flush=True)
        else:
            print(f"MCMC non-Limber default unchanged: {text}", flush=True)
        return 0
    if os.path.abspath(source) != os.path.abspath(target):
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        shutil.copyfile(source, target)
        print(f"Installed {target}", flush=True)
    if made:
        print(f"CHANGED: MCMC non-Limber default is now {text} ({len(made)} yaml "
              "lines). The README non-Limber early-exit section quotes it.",
              flush=True)
    else:
        print(f"MCMC non-Limber default unchanged: {text}", flush=True)
    return 0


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
      the path relative to projects/des_y3/.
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


def load_scan_inputs(
    bank,  # the test sample: "focused" or "broad"
):
    """Load the N-models example configuration and the points of one sample.

    The configuration is the one the N-random-models check builds its
    ordinary model from: the example yaml as its samplers run it
    (NMODELS_CURRENT_PRIOR projects) or the frozen example configuration.
    The points are the values of a pinned N-models point table: the 25
    focused points (NMODELS_FOCUSED_POINT_TABLES, read and checked by
    nmodels_focused_points) or the 50 broad points of the AX99 input
    table (NMODELS_POINT_TABLES). The broad table's "held" flags mark
    the points drawn with Omega_m, A_s and the lens biases at the fiducial
    (all False when the project has none, and for the focused points).

    Arguments:
      bank = "focused" or "broad", the value of the --bank option.

    Returns:
      dict with
        "example"        = the EXAMPLES key of the N-models check;
        "info"           = the Cobaya input dictionary;
        "likelihood"     = the likelihood name, e.g. "des_y3.combo_3x2pt";
        "configuration"  = the configuration file, relative to the project;
        "archive"        = the archive path, relative to the project;
        "archive_sha256" = the archive's SHA-256 digest;
        "bank"           = the test sample, "focused" or "broad";
        "points"         = list of {sampled name: value} dictionaries, 25
                           (focused) or 50 (broad);
        "held"           = boolean array (n_points,), True for a held point.

    Raises:
      ValueError when bank is neither "focused" nor "broad";
      FileNotFoundError when the archive is missing;
      ValueError when the archive's arrays have inconsistent shapes.
    """
    # refuse an unknown sample before the configuration is loaded
    if bank not in ("focused", "broad"):
        raise ValueError(
            f"unknown test sample {bank!r}; --bank takes focused or broad",
        )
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
        # the committed name of the yaml (a run's working copy is labelled
        # as its baseline yaml), so the record does not name a job folder
        from shared_test_units.baseline_yamls import stable_path

        # realpath: stable_path resolves symbolic links, so the project
        # folder is resolved too
        project_dir = os.path.realpath(os.path.dirname(TESTS_DIR))
        configuration = os.path.relpath(
            stable_path(os.path.join(project_dir, u.EXAMPLES[example]["provenance"])),
            project_dir,
        )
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
    info["theory"]["camb"]["extra_args"].update(u.NATIVE_SCAN_CAMB)
    shipped, _ = read_shipped_values(likelihood_name=likelihood_name)
    info["likelihood"][likelihood_name].update(shipped)
    # each table entry is (file name, pin); the point readers verify the
    # pin, so only the name is needed here
    if "focused" == bank:
        points, held = nmodels_focused_points(
            u=u,
            example=example,
        )
        table_name, _ = u.NMODELS_FOCUSED_POINT_TABLES[example]
    else:
        points, held = nmodels_draw(
            u=u,
            example=example,
        )
        table_name, _ = u.NMODELS_POINT_TABLES[example]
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
    checked = {}
    for key, required in (REQUIRED_CAMB_PHYSICS | u.NATIVE_SCAN_CAMB).items():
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
        checked[key] = extra_args[key]
    return checked


def read_shipped_values(likelihood_name):
    """Read the cap and tolerances of the Lambda-CDM example under test.

    Arguments:
      likelihood_name = the Cobaya likelihood name, e.g. "des_y3.combo_3x2pt";
                        its class yaml is likelihood/combo_3x2pt.yaml.

    Returns:
      (values, paths): {key: value} for SHIPPED_KEYS, and the class and
      example yaml paths relative to the project.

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
    example = u.NMODELS_EXAMPLES[0][0]
    source_path = os.path.join(os.path.dirname(TESTS_DIR),
                               u.EXAMPLES[example]["provenance"])
    source = yaml_load_file(source_path)["likelihood"][likelihood_name]
    for key in SHIPPED_KEYS:
        if key in source:
            values[key] = source[key]
    # the committed name of the yaml (a run's working copy is labelled as
    # its baseline yaml), so the record does not name a job folder;
    # realpath: stable_path resolves symbolic links
    from shared_test_units.baseline_yamls import stable_path

    project_dir = os.path.realpath(os.path.dirname(TESTS_DIR))
    source_label = os.path.relpath(stable_path(source_path), project_dir)
    return values, project_relative(path) + " + " + source_label


def build_settings(space):
    """List the scanned settings, the reference included.

    Arguments:
      space = "real" or "fourier", the space of the scored data vector.
              Fourier-space vectors never take the early exit, so there the
              only tolerance pair is the reference pair.

    Returns:
      (settings, reference_index): a list of dictionaries {"cap", "gs_tol",
      "gg_tol"} in SCAN_SETTINGS order, and the position of the reference.
    """
    settings = []
    for cap, gg_tol, gs_tol in SCAN_SETTINGS:
        if space == "real" or (gg_tol == 0.0 and gs_tol == 0.0):
            settings.append({"cap": cap, "gg_tol": gg_tol, "gs_tol": gs_tol})
    reference = {"cap": REFERENCE_CAP, "gg_tol": 0.0, "gs_tol": 0.0}
    return settings, settings.index(reference)


def reference_entry(
    inputs,  # the return value of load_scan_inputs
    recompute,  # True computes the reference again (--recompute-references)
):
    """Open the reference store and look up the reference of this sample.

    The key: the name of the example and its likelihood, the resolved
    likelihood block (Cobaya's update_info fills every class default)
    with the reference cap and both tolerances 0, the CAMB extra_args,
    the points of the sample and the computation identity. The MCMC cap
    and tolerances the likelihood is built with do not enter: the
    reference row sets its own with the compiled setters.

    Arguments:
      inputs    = the return value of load_scan_inputs.
      recompute = True turns the lookup into a miss.

    Returns:
      (store, key, entry): the store context, the key and the stored
      entry, or None when the reference is computed in this run.
    """
    from copy import deepcopy
    from cobaya.input import update_info
    from shared_test_units import reference_store

    store = reference_store.open_store(
        tests_dir=TESTS_DIR,
        producer=os.path.abspath(__file__),
        recompute=recompute,
    )
    resolved = update_info(deepcopy(inputs["info"]))
    block = resolved["likelihood"][inputs["likelihood"]]
    block["lmax_nonlimber"] = REFERENCE_CAP
    block["nonlimber_tolerance_gg"] = REFERENCE_PAIR[1]
    block["nonlimber_tolerance_gs"] = REFERENCE_PAIR[0]
    key = reference_store.reference_key(
        context=store,
        name=(f"nonlimber_settings_scan/{inputs['example']}/"
              f"{inputs['likelihood']}/reference"),
        setting={
            "likelihood": block,
            "camb": resolved["theory"]["camb"]["extra_args"],
        },
        points=inputs["points"],
        physics_sha256=reference_store.physics_digest(
            info=resolved,
            cocoa_root=store["cocoa_root"],
        ),
    )
    entry = reference_store.lookup(context=store, key=key)
    print(f"reference store ({inputs['bank']} sample): {key['reason']}", flush=True)
    return store, key, entry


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
      setting = {"cap": lmax_nonlimber, "gs_tol": gamma_t tolerance, "gg_tol":
                w(theta) tolerance}.

    Returns:
      nothing; cosmolike's global settings change.
    """
    ci.init_nonlimber_tolerance(
        gg_tol=setting["gg_tol"],
        gs_tol=setting["gs_tol"],
    )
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
    stored_reference=None,  # the stored reference vector of the point, or None
):
    """Evaluate one point once with Cobaya, then every setting without CAMB.

    Arguments:
      model            = the Cobaya model of the example.
      ci               = the project's compiled interface.
      read_vector      = zero-argument function returning the masked theory
                         vector of the cosmology loaded in cosmolike.
      precision        = (n, n) masked inverse covariance.
      point            = {sampled name: value}.
      stored_reference = the reference vector of this point from the reference
                         store; the reference row is then not computed and its
                         time is NaN.

      settings         = the list of build_settings.
      reference_index  = position of the reference in settings.
      production       = the likelihood's own setting.

      rotation         = position of the first timed setting; rotating it from
                         point to point spreads any order effect over all
                         settings.
      threads          = OpenMP threads of the timed calls.
      warm_up          = True runs one untimed pass over the settings first.

    Returns:
      (deltas, seconds, reference): float arrays (n_settings,) of delta
      chi2 against the reference and of the time of one data-vector
      computation [s], and the reference vector (n_data,).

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
    # a stored reference row is neither warmed up nor computed
    skipped = -1
    if stored_reference is not None:
        skipped = reference_index
    if warm_up:
        for index in range(n_settings):
            if index == skipped:
                continue
            apply_setting(
                ci=ci,
                setting=settings[index],
            )
            read_vector()
    vectors = [None] * n_settings
    seconds = np.zeros(n_settings)
    if stored_reference is not None:
        vectors[reference_index] = np.array(stored_reference, dtype="float64")
        seconds[reference_index] = np.nan
    for step in range(n_settings):
        index = (rotation + step) % n_settings
        if index == skipped:
            continue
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
    return deltas, seconds, reference


def group_statistics(
    deltas,  # (n_points,) delta chi2 of one setting
    selected,  # (n_points,) boolean, the points of the group
):
    """Return the largest, the median and the count at or above the limit.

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
    # a point fails at delta chi2 >= limit, the same test as choose_setting
    above = int(np.sum(values >= DELTA_CHI2_LIMIT))
    return float(np.max(values)), float(np.median(values)), above, count


def example_setting(shipped):
    """Return the Lambda-CDM example's setting in the form of a scan row.

    Arguments:
      shipped = {key: value} for SHIPPED_KEYS, from read_shipped_values.

    Returns:
      dict {"cap", "gg_tol", "gs_tol"}, the form of build_settings.
    """
    return {
        "cap": shipped["lmax_nonlimber"],
        "gg_tol": shipped["nonlimber_tolerance_gg"],
        "gs_tol": shipped["nonlimber_tolerance_gs"],
    }


def reference_stability(
    settings,  # the list of build_settings
    deltas,  # (n_points, n_settings) delta chi2 against the reference
    held,  # (n_points,) boolean held flags
):
    """Score the STABILITY_CAP row against the reference, as a report.

    Arguments:
      settings = the list of build_settings.
      deltas   = (n_points, n_settings) delta chi2 against the reference.
      held     = (n_points,) boolean, True for a held point; it labels the
                 values of the second line.

    Returns:
      lines: the record lines, the largest value and the median of the
      STABILITY_CAP row (both exits off), then its value at every point
      in point order (h after a held point's value).

    Raises:
      ValueError when the scan has no STABILITY_CAP row.
    """
    row = {"cap": STABILITY_CAP, "gg_tol": 0.0, "gs_tol": 0.0}
    if row not in settings:
        raise ValueError(
            f"the scan has no row (cap {STABILITY_CAP}, both exits off); "
            "add it to SCAN_SETTINGS",
        )
    column = deltas[:, settings.index(row)]
    n_points = len(column)
    values = []
    for point in range(n_points):
        mark = ""
        if held[point]:
            mark = "h"
        values.append(f"{float(column[point]):.4g}{mark}")
    lines = [
        f"reference stability: cap {STABILITY_CAP} against the reference cap "
        f"{REFERENCE_CAP} (both exits off): maximum delta chi2 "
        f"{float(np.max(column)):.4g} over the {n_points} points, median "
        f"{float(np.median(column)):.4g}",
        f"reference stability: delta chi2 per point (h = held): {' '.join(values)}",
    ]
    return lines


def eligible_positions(
    settings,  # the list of build_settings
    example,  # the example's setting, {"cap", "gg_tol", "gs_tol"}
    bank="broad",  # the test sample: "focused" or "broad"
):
    """Return the positions of the settings the selection may choose.

    On the focused sample every setting is eligible: the selection
    chooses the MCMC setting itself, so it may be looser or stricter than
    the one the example ships today. On the broad sample the scan chooses
    the postprocessing setting, which evaluates chain samples again after
    an MCMC run with the example's setting; a looser postprocessing
    setting would be less accurate than the run it checks.
    A setting is at least as strict when its cap is not lower and neither
    tolerance is larger. A tolerance of 0 disables the early exit and is
    the strictest value, so the plain numerical comparison is right for it
    too.

    Arguments:
      settings = the list of build_settings.
      example  = the example's setting, from example_setting.
      bank     = "focused" (every setting) or "broad" (at least as strict as
                 the example).

    Returns:
      list of positions in settings, in scan order.

    Raises:
      ValueError when no setting is at least as strict as the example.
    """
    eligible = []
    if "focused" == bank:
        for index in range(len(settings)):
            eligible.append(index)
        return eligible
    for index in range(len(settings)):
        setting = settings[index]
        if (setting["cap"] >= example["cap"]
                and setting["gg_tol"] <= example["gg_tol"]
                and setting["gs_tol"] <= example["gs_tol"]):
            eligible.append(index)
    if 0 == len(eligible):
        raise ValueError(
            f"no scanned setting is at least as strict as the Lambda-CDM "
            f"example's (cap {example['cap']}, tolerances gg "
            f"{example['gg_tol']:g}, gs {example['gs_tol']:g}): add such a "
            "row to SCAN_SETTINGS, or raise REFERENCE_CAP to at least the "
            "example's cap",
        )
    return eligible


def selection_order(settings):
    """Return the positions of the settings, cheapest setting first.

    The selection walks the settings in this order and stops at the first
    one that passes, so the order states which setting costs least. The
    key of a setting is

        (number of zero tolerances, cap, -gg tolerance, -gs tolerance)

    and Python compares two keys entry by entry, like words in a
    dictionary: a later entry matters only when all earlier entries are
    equal. The entries, in that order:
      - a zero tolerance never takes the early exit, so it computes every
        block of 16 multipoles up to the cap; fewer zeros is cheaper;
      - a lower cap computes fewer multipoles with the non-Limber
        projection;
      - a larger tolerance exits earlier, so the tolerances enter with a
        minus sign (the larger tolerance sorts first);
      - the gg tolerance comes before the gs tolerance because the
        clustering non-Limber block costs most.
    The key uses only the settings, never a measured time, so every run
    walks the same order. The record's table keeps the SCAN_SETTINGS
    order; only the selection walks this one.

    Arguments:
      settings = the list of build_settings, dictionaries {"cap", "gg_tol",
                 "gs_tol"}.

    Returns:
      list of positions in settings, cheapest setting first.

    Raises:
      AssertionError when the sorted positions are not every position of
      settings exactly once.
    """
    keys = []
    for index in range(len(settings)):
        setting = settings[index]
        # count the tolerances that disable the early exit (value 0)
        zeros = 0
        if 0.0 == setting["gg_tol"]:
            zeros += 1
        if 0.0 == setting["gs_tol"]:
            zeros += 1
        # the position goes last: it only separates two identical rows, so
        # it never changes the order the four cost entries give
        key = (
            zeros,
            setting["cap"],
            -setting["gg_tol"],
            -setting["gs_tol"],
            index,
        )
        keys.append(key)
    # sorted returns a new list with the keys in ascending order, compared
    # entry by entry as described above
    keys = sorted(keys)
    order = []
    for key in keys:
        # the last entry of each key is the position of its setting
        order.append(key[-1])
    # every setting must appear exactly once, or a setting could be skipped
    # or tried twice by the selection
    if sorted(order) != list(range(len(settings))):
        raise AssertionError(
            f"the selection order {order} is not a permutation of the "
            f"{len(settings)} settings; check selection_order",
        )
    return order


def choose_setting(
    settings,  # the list of build_settings
    deltas,  # (n_points, n_settings) delta chi2
    held,  # (n_points,) boolean held flags
    example,  # the example's setting, {"cap", "gg_tol", "gs_tol"}
    bank="broad",  # the test sample: "focused" or "broad"
):
    """Choose the setting of one test sample by the rule of the module docstring.

    Keeps the eligible settings (eligible_positions: every setting on the
    focused sample, those at least as strict as the example's on the
    broad sample), walks them in the cheapest-first order of
    selection_order and selects the first whose delta chi2 is below
    DELTA_CHI2_LIMIT at every point. When none passes, it still selects:
    on the broad sample the eligible setting with the smallest largest
    delta chi2 over the points (ties: the smaller median, then the earlier
    setting of the order), on the focused sample the one with the smallest
    median (ties: the earlier setting), together with a warning that lists
    every point at or above the limit for the selected setting. The times
    are not an argument: the selection must not depend on the load of the
    machine.

    Arguments:
      settings = the settings in the declared scan order.
      deltas   = (n_points, n_settings) delta chi2 against the reference.
      held     = (n_points,) boolean, True for a point drawn with Omega_m, A_s
                 and the lens biases held at the fiducial; it only labels the
                 points of the warning.
      example  = the Lambda-CDM example's setting, from example_setting.
      bank     = "focused" or "broad".

    Returns:
      dict with
        "eligible" = list of the eligible positions, in scan order;
        "order"    = the eligible positions, cheapest first;
        "passing"  = list of the positions that pass, in scan order (looser
                     settings included, for the table);
        "chosen"   = the position of the selected setting;
        "chosen_note" = the table note of the selected row;
        "warning"  = list of warning lines, empty when a setting passes.

    Raises:
      ValueError when no setting is at least as strict as the example.
    """
    n_points = deltas.shape[0]
    eligible = eligible_positions(
        settings=settings,
        example=example,
        bank=bank,
    )
    # the cheapest-first order of all settings, then only the eligible ones
    # in that order; looser settings are never walked
    full_order = selection_order(settings=settings)
    order = []
    for index in full_order:
        if index in eligible:
            order.append(index)

    # a setting passes when its largest delta chi2 over the points is below
    # the limit, i.e. every point is below it
    passing = []
    for index in range(len(settings)):
        largest = float(np.max(deltas[:, index]))
        if DELTA_CHI2_LIMIT > largest:
            passing.append(index)

    # the first passing setting of the cheapest-first order
    chosen = None
    for index in order:
        if index in passing:
            chosen = index
            break

    warning = []
    if chosen is None:
        # no setting passes. Broad sample (postprocessing): the smallest
        # largest delta chi2, the pair (largest, median) compared as a
        # whole so the median only breaks a tie. Focused sample (MCMC): the
        # smallest median. The strict < keeps the earlier setting of the
        # order on a full tie.
        best = None
        for index in order:
            largest = float(np.max(deltas[:, index]))
            median = float(np.median(deltas[:, index]))
            key = (median,)
            if "broad" == bank:
                key = (largest, median)
            if best is None or key < best:
                chosen = index
                best = key
        setting = settings[chosen]
        statistic = f"smallest median delta chi2 over the points, {best[0]:.4g}"
        if "broad" == bank:
            statistic = (f"smallest largest delta chi2 over the points, {best[0]:.4g} "
                         f"(median {best[1]:.4g})")
        warning.append(
            f"WARNING: no eligible setting has delta chi2 < {DELTA_CHI2_LIMIT} "
            f"at every one of the {n_points} points; selected the {statistic}, at "
            f"lmax_nonlimber {setting['cap']}, nonlimber_tolerance_gs "
            f"{setting['gs_tol']:g}, nonlimber_tolerance_gg "
            f"{setting['gg_tol']:g}",
        )
        warning.append(
            f"WARNING: points with delta chi2 >= {DELTA_CHI2_LIMIT} at the "
            "selected setting (point number in the archive, from 1):",
        )
        for point in range(n_points):
            value = float(deltas[point, chosen])
            if DELTA_CHI2_LIMIT <= value:
                group = "drawn"
                if held[point]:
                    group = "held"
                warning.append(
                    f"WARNING:   point {point + 1} of {n_points} ({group}): "
                    f"delta chi2 {value:.4g}",
                )
    chosen_note = "selected for postprocessing"
    if "focused" == bank:
        chosen_note = "selected for MCMC"
    return {
        "eligible": eligible,
        "order": order,
        "passing": passing,
        "chosen": chosen,
        "chosen_note": chosen_note,
        "warning": warning,
    }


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
    header,  # list of header lines (settings of the run)
    settings,  # the list of build_settings
    in_use,  # list of (gg, gs) tolerances in use per setting, or None
    deltas,  # (n_points, n_settings) delta chi2
    seconds,  # (n_points, n_settings) time per evaluation [s]
    held,  # (n_points,) boolean held flags
    selection,  # the return value of choose_setting
    reference_index,  # position of the reference in settings
    footer,  # list of lines after the table (choice and verdict)
    record,  # path of the record to write
):
    """Print the table and write it to record.

    Arguments:
      settings        = the list of build_settings.
      in_use          = list of (gg, gs) tolerances in use per setting (they
                        differ from the settings above accuracyboost 1), or
                        None in Fourier space.
      deltas          = (n_points, n_settings) delta chi2.
      seconds         = (n_points, n_settings) time per evaluation [s].
      held            = (n_points,) boolean held flags.
      selection       = the dictionary choose_setting returns; its "chosen" and
                        "passing" fill the last two columns.
      reference_index = position of the reference in settings.

      header          = list of header lines (settings of the run).
      footer          = list of lines after the table.

      record          = path of the record (default: RECORD_FILES[bank]).

    Returns:
      nothing. Side effect: record is rewritten.
    """
    chosen = selection["chosen"]
    passing = selection["passing"]
    n_points = deltas.shape[0]
    drawn = np.logical_not(held)
    everything = np.ones(n_points, dtype=bool)
    lines = []
    for line in header:
        lines.append("# " + line)
    lines.append("")
    lines.append(
        "| cap | tol gs | tol gg | tol in use gg/gs "
        "| held: max / median / >= 0.2 "
        "| drawn: max / median / >= 0.2 "
        "| all: max | time [ms] | passes | note |",
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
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
        if np.isnan(milliseconds).all():
            # a reference row reused from the reference store is not timed
            time_text = "stored, not timed"
        else:
            error = float(np.std(milliseconds, ddof=1)) / np.sqrt(n_points)
            time_text = f"{np.mean(milliseconds):.1f} +- {error:.1f}"
        if in_use is None:
            in_use_text = "-"
        else:
            in_use_text = f"{in_use[index][0]:g}/{in_use[index][1]:g}"
        notes = []
        if index == reference_index:
            notes.append("reference")
        if index not in selection["eligible"]:
            notes.append("looser than the example, not eligible")
        if index == chosen:
            notes.append(selection["chosen_note"])
        passes = "no"
        if index in passing:
            passes = "yes"
        lines.append(
            f"| {setting['cap']} | {setting['gs_tol']:g} | "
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
    with open(record, "w") as f:
        f.write(text)
    print(f"record written: {project_relative(record)}", flush=True)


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
    stored=None,  # reference_store entry of the sample, or None
):
    """Scan this process's share of the points: rank, rank + size, ...

    After the first point it checks what the run itself applied: the
    OpenMP team of the compiled library and the N_eff CAMB computed with.

    Arguments:
      model           = the Cobaya model of the example.
      ci              = the project's compiled interface.
      read_vector     = zero-argument function returning the masked theory
                        vector.
      precision       = (n, n) masked inverse covariance.

      points          = all stored points; this process takes every size-th
                        one starting at rank.
      settings        = the list of build_settings.
      reference_index = position of the reference in settings.
      production      = the likelihood's own setting.
      stored          = the stored reference entry of the sample (its row i
                        is the reference vector of point i), or None.

      threads         = OpenMP threads of the timed calls.
      rank            = this process's MPI rank (0 without MPI).
      size            = the number of MPI processes (1 without MPI).

      camb_physics    = dict of checked CAMB settings; the applied N_eff is
                        added to it.

    Returns:
      {point index: (deltas, seconds, reference vector)} for this
      process's points.

    Raises:
      AssertionError when the OpenMP team or CAMB's N_eff differs from the
      requested one, or when scan_point refuses a point.
    """
    local = {}
    first = True
    for index in range(rank, len(points), size):
        start = time.perf_counter()
        stored_reference = None
        if stored is not None:
            stored_reference = stored["vectors"][index]
        (
            deltas,
            seconds,
            reference,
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
            stored_reference=stored_reference,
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
            neff = float(transfer.Params.N_eff)
            if 1e-6 < abs(neff - REQUIRED_CAMB_PHYSICS["nnu"]):
                raise AssertionError(
                    f"CAMB ran with N_eff = {neff}, the run requires "
                    f"{REQUIRED_CAMB_PHYSICS['nnu']}",
                )
            camb_physics["N_eff applied"] = round(neff, 6)
            first = False
        local[index] = (deltas, seconds, reference)
        print(
            f"  rank {rank}: point {index + 1}/{len(points)} "
            f"({time.perf_counter() - start:.1f} s)",
            flush=True,
        )
    return local


def summarize_scan(
    gathered,  # one (results, failure, CAMB settings) tuple per process
    inputs,  # the return value of load_scan_inputs
    settings,  # the list of build_settings
    reference_index,  # position of the reference in settings
    in_use,  # list of (gg, gs) tolerances in use per setting, or None
    recorded,  # the likelihood settings the example runs with
    space,  # "real" or "fourier"
    shipped,  # effective Lambda-CDM example controls
    class_yaml,  # class and example yaml paths, relative to the project
    threads,  # OpenMP threads per process
    size,  # number of processes
    camb_physics,  # dict of checked CAMB settings of this process
    record,  # path of the record to write
    reference_store_use,  # (store, key, entry, precision) of the reference
):
    """Assemble the results, choose the setting, write the record.

    Arguments:
      gathered            = one (results, failure, CAMB settings) tuple per
                            process; results is {point index: (deltas, seconds,
                            reference vector)} and failure None or the text of
                            a process's error.
      inputs              = the return value of load_scan_inputs.
      settings            = the list of build_settings.
      reference_index     = position of the reference in settings.
      in_use              = list of (gg, gs) tolerances in use per setting, or
                            None in Fourier space.
      reference_store_use = (store, key, entry, precision): the store context,
                            the key of the sample's reference, its stored entry
                            (None: the reference vectors of this run are
                            written into the store here) and the precision
                            matrix of the run.

      recorded            = the likelihood settings the example runs with.
      space               = "real" or "fourier".
      shipped             = effective Lambda-CDM example controls.
      class_yaml          = class and example yaml paths, relative to the
                            project.
      camb_physics        = dict of checked CAMB settings of this process.

      threads             = OpenMP threads per process.
      size                = number of processes.

      record              = path of the record to write.

    Returns:
      the exit status: on the focused sample 0 when a setting passes at
      every focused point, 1 otherwise; on the broad sample 0.

    Raises:
      RuntimeError when a process failed or a point has no result.
    """
    bank = inputs["bank"]
    points = inputs["points"]
    held = inputs["held"]
    n_points = len(points)
    status = 0
    failures = []
    deltas = np.zeros((n_points, len(settings)))
    seconds = np.zeros((n_points, len(settings)))
    references = [None] * n_points
    filled = np.zeros(n_points, dtype=bool)
    for part in gathered:
        (
            part_results,
            part_failure,
            part_physics,
        ) = part
        if part_failure is not None:
            failures.append(part_failure)
        for index in part_results:
            deltas[index] = part_results[index][0]
            seconds[index] = part_results[index][1]
            references[index] = part_results[index][2]
            filled[index] = True
        if "N_eff applied" in part_physics:
            camb_physics = part_physics
    if 0 < len(failures):
        raise RuntimeError("the scan failed:\n  " + "\n  ".join(failures))
    if not filled.all():
        raise RuntimeError(
            f"{int(np.sum(~filled))} of {n_points} points have no result",
        )
    # a reference computed in this run enters the store (rank 0 only)
    (
        store,
        store_key,
        store_entry,
        precision,
    ) = reference_store_use
    if store_entry is None:
        from shared_test_units import reference_store

        reference_store.save(
            context=store,
            key=store_key,
            vectors=np.vstack(references),
            precision=precision,
            mask=reference_store.mask_from_precision(precision=precision),
        )
    # the selection reads only the delta chi2 values; the times go to the
    # table for information
    shipped_setting = example_setting(shipped=shipped)
    selection = choose_setting(
        settings=settings,
        deltas=deltas,
        held=held,
        example=shipped_setting,
        bank=bank,
    )
    chosen = settings[selection["chosen"]]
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
    # the eligible settings in the order the selection walks them, written
    # in the order of a SCAN_SETTINGS row: (cap, gg tolerance, gs tolerance)
    order_text = []
    for index in selection["order"]:
        setting = settings[index]
        order_text.append(
            f"({setting['cap']}, {setting['gg_tol']:g}, {setting['gs_tol']:g})",
        )
    if "focused" == bank:
        purpose = [
            f"Non-Limber settings scan: {project} {inputs['example']} "
            f"({space} space): errors at the focused points and the MCMC "
            "setting",
            "this scan chooses the MCMC setting the class yamls ship "
            "(--apply-selection writes it); every row is eligible",
        ]
        eligible_text = "eligible: every row (the MCMC setting itself is chosen)"
        chosen_label = "selected MCMC setting"
    else:
        purpose = [
            f"Non-Limber settings scan: {project} {inputs['example']} "
            f"({space} space): errors at the broad points and the "
            "postprocessing setting",
            "the MCMC setting is chosen on the focused points (--bank focused), "
            "not here; this scan reports broad-point errors and chooses the "
            "postprocessing setting among the rows at least as strict as the "
            "example's",
        ]
        eligible_text = (
            f"eligible: cap >= {shipped_setting['cap']}, tol gg <= "
            f"{shipped_setting['gg_tol']:g}, tol gs <= {shipped_setting['gs_tol']:g} "
            "(at least as strict as the Lambda-CDM example)")
        chosen_label = "selected postprocessing setting"
    header = purpose + [
        "script: tests/data_vector/nonlimber_settings_scan.py",
        f"configuration: {inputs['configuration']}, the N-random-models "
        "example as that check evaluates it",
        f"points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), "
        f"{n_points} points: {n_points - n_held} drawn, {n_held} held",
        "CAMB: " + ", ".join(camb_text),
        "likelihood before the trial setters: " + ", ".join(likelihood_text),
        f"threads: {threads} OpenMP per process, {size} process(es)",
        f"reference: lmax_nonlimber {REFERENCE_CAP}, tolerances (gs, gg) = "
        f"({REFERENCE_PAIR[0]:g}, {REFERENCE_PAIR[1]:g}), the exit off",
        "delta chi2 = (d - d_ref)^T C^-1 (d - d_ref), C^-1 the masked "
        f"inverse covariance; '>= 0.2' counts the points at or above {DELTA_CHI2_LIMIT}",
        "time: one cosmolike data-vector computation after a table "
        f"refresh, mean +- standard error over the {n_points} points; "
        "reported only, the selection does not read it",
        eligible_text,
        "selection order of the eligible rows, cheapest first, as "
        "(cap, tol gg, tol gs): " + ", ".join(order_text),
    ]
    # every CosmoLike and CAMB setting of the scanned configuration, class
    # defaults included, before the trial setters change the cap and the
    # tolerances of each row
    header.extend(u.settings_lines(
        info=inputs["info"],
        likelihood_name=inputs["likelihood"],
    ))
    fallback = ("the smallest median delta chi2 over the points (a tie goes "
                "to the earlier row of the order)")
    if "broad" == bank:
        fallback = ("the smallest largest delta chi2 over the points (a tie goes "
                    "to the smaller median, then to the earlier row of the order)")
    footer = [
        "rule: walk the selection order of the eligible rows and select the "
        f"first with delta chi2 < {DELTA_CHI2_LIMIT} at every one of the "
        f"{n_points} points; when none passes, select the eligible row with "
        f"{fallback} and warn",
        f"{chosen_label}: lmax_nonlimber "
        f"{chosen['cap']}, nonlimber_tolerance_gs {chosen['gs_tol']:g}, "
        f"nonlimber_tolerance_gg {chosen['gg_tol']:g}",
    ]
    # the warning of choose_setting (empty when a setting passes) goes into
    # the record right after the selected setting it explains
    for line in selection["warning"]:
        footer.append(line)
    # the reference-store entry of the reference rows, reused or written
    from shared_test_units.reference_store import usage_lines

    for line in usage_lines(context=store):
        footer.append(line)
    footer.append(
        f"Lambda-CDM example, the shipped MCMC setting ({class_yaml}): "
        + ", ".join(shipped_text),
    )
    # the shipped setting's errors are stated for information; they set
    # the exit status of neither sample
    if shipped_setting not in settings:
        footer.append("Lambda-CDM example setting: not one of the scanned rows")
    else:
        shipped_index = settings.index(shipped_setting)
        largest = float(deltas[:, shipped_index].max())
        footer.append(f"Lambda-CDM example setting: maximum delta chi2 {largest:.4g} "
                      f"over the {n_points} {bank} points against cap "
                      f"{REFERENCE_CAP} with both exits off")
    # the reference itself: the STABILITY_CAP row against it (a report)
    stability_lines = reference_stability(
        settings=settings,
        deltas=deltas,
        held=held,
    )
    for line in stability_lines:
        footer.append(line)
    if "focused" == bank:
        # 1 when no row passes and choose_setting selected the eligible
        # row with the smallest median instead (the warning above)
        status = int(selection["chosen"] not in selection["passing"])
    write_record(
        header=header,
        settings=settings,
        in_use=in_use,
        deltas=deltas,
        seconds=seconds,
        held=held,
        selection=selection,
        reference_index=reference_index,
        footer=footer,
        record=record,
    )
    return status


def main():
    """Run the scan, choose the setting and write the record, or publish one.

    Returns:
      the process exit status: on the focused sample 0 when a setting
      passes at every focused point, 1 otherwise; 0 on the broad sample
      and for --apply-selection and --install-record.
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
        "--bank",
        choices=("broad", "focused"),
        default="broad",
        help="the test sample: the 50 broad (postprocessing setting) or the "
             "25 focused N-models points (MCMC setting)",
    )
    parser.add_argument(
        "--record",
        default=None,
        help="record to write (default tests/data_vector/"
             "nonlimber_settings_scan_focused.txt for --bank focused, "
             "nonlimber_settings_scan.txt for --bank broad)",
    )
    parser.add_argument(
        "--install-record",
        metavar="PATH",
        default=None,
        help="no scan: copy the broad record PATH onto --record and print "
             "whether the postprocessing choice changed",
    )
    parser.add_argument(
        "--apply-selection",
        metavar="PATH",
        default=None,
        help="no scan: report the yaml lines the MCMC setting of the focused "
             "record PATH changes in the class yamls and every pinning yaml; "
             "with --write-yamls write them and copy PATH onto --record "
             "(default the published focused record)",
    )
    parser.add_argument(
        "--change-log",
        default=None,
        help="--apply-selection: tab-separated log of every yaml change "
             "(or recommendation)",
    )
    parser.add_argument(
        "--write-yamls",
        action="store_true",
        help="--apply-selection: write the yamls and publish the record "
             "(default: report the changes only)",
    )
    parser.add_argument(
        "--project",
        default=None,
        help="--apply-selection: project folder to write (default this "
             "project; a copy in dry runs)",
    )
    parser.add_argument(
        "--yamls",
        default=None,
        metavar="WORKING_COPIES",
        help="--apply-selection: write the working copies of a test run "
             "(RUN/yamls) instead; nothing is published",
    )
    parser.add_argument(
        "--recompute-references",
        action="store_true",
        help="scan: compute the reference rows again and rewrite their "
             "reference-store entry",
    )
    args = parser.parse_args()
    if args.install_record is not None and args.apply_selection is not None:
        parser.error("--install-record and --apply-selection are separate steps")
    if args.install_record is not None:
        if "broad" != args.bank:
            parser.error("--install-record publishes a broad record; a focused "
                         "record is published by --apply-selection")
        target = args.record
        if target is None:
            target = RECORD_FILES["broad"]
        return install_record(source=args.install_record, target=target)
    if args.apply_selection is not None:
        project = args.project
        if project is None:
            project = os.path.dirname(TESTS_DIR)
        target = args.record
        if target is None:
            target = os.path.join(project, os.path.relpath(RECORD_FILES["focused"],
                                                           os.path.dirname(TESTS_DIR)))
        if args.yamls is not None and (args.write_yamls or args.project is not None):
            parser.error("--yamls writes only the working copies; drop "
                         "--write-yamls and --project")
        return apply_selection(source=args.apply_selection, target=target,
                               project=project, change_log=args.change_log,
                               write=args.write_yamls, yamls=args.yamls)
    if (args.change_log is not None or args.project is not None or args.write_yamls
            or args.yamls is not None):
        parser.error("--change-log, --project, --write-yamls and --yamls belong "
                     "to --apply-selection")
    if args.recompute_references and (args.install_record is not None
                                      or args.apply_selection is not None):
        parser.error("--recompute-references belongs to a scan")
    record = args.record
    if record is None:
        record = RECORD_FILES[args.bank]
    communicator = None
    rank = 0
    size = 1
    if args.mpi:
        from mpi4py import MPI

        communicator = MPI.COMM_WORLD
        rank = communicator.Get_rank()
        size = communicator.Get_size()
    else:
        # the launchers of Open MPI, MPICH, PMIx and MVAPICH set one of
        # these variables; without --mpi every process would repeat the scan
        launched = 1
        for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE",
                    "MV2_COMM_WORLD_SIZE"):
            launched = max(launched, int(os.environ.get(key, "1")))
        if 1 < launched:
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
    # the stored reference rows: rank 0 opens the store and looks up the
    # entry, then every process receives it
    store = None
    store_key = None
    stored = None
    if 0 == rank:
        (
            store,
            store_key,
            stored,
        ) = reference_entry(
            inputs=inputs,
            recompute=args.recompute_references,
        )
    if communicator is not None:
        stored = communicator.bcast(stored, root=0)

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
                "regenerate the archive with generate_frozen_reference.py "
                "--nmodels",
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
        # stop before the hours of scanning when no row could be chosen;
        # every MPI process raises here alike, so none waits in the gather
        eligible_positions(
            settings=settings,
            example=example_setting(shipped=shipped),
            bank=args.bank,
        )
        if stored is not None:
            # a stored reference belongs to this run's precision, mask
            # and points; check_entry stops every process alike otherwise
            from shared_test_units import reference_store

            reference_store.check_entry(
                entry=stored,
                precision=precision,
                mask=reference_store.mask_from_precision(precision=precision),
                count=len(points),
            )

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
                stored=stored,
            )
        except Exception as error:
            if communicator is None:
                raise
            # under MPI every process must reach the gather below, or the
            # others wait forever; rank 0 raises the error after it
            traceback.print_exc()
            failure = f"rank {rank}: {type(error).__name__}: {error}"

    if communicator is not None:
        gathered = communicator.gather(
            (local, failure, camb_physics),
            root=0,
        )
    else:
        gathered = [(local, failure, camb_physics)]
    status = 0
    summary_error = None
    if 0 == rank:
        try:
            status = summarize_scan(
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
                record=os.path.abspath(record),
                reference_store_use=(store, store_key, stored, precision),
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
