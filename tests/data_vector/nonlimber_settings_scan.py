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
choice; the same text is printed. The default records are in
chains/nonlimber_settings_scan/; --record PATH writes another file
(for example in a run folder).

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
from shared_test_units.nonlimber_scan_common import (
    apply_setting,
    eligible_positions,
    example_setting,
    format_number,
    selection_order,
    sha256_of_file,
)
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

# Published records are separate from the default scan output.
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
SCAN_RECORD_DIR = os.path.join(
    os.path.dirname(TESTS_DIR), "chains", "nonlimber_settings_scan",
)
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


from shared_test_units.nonlimber_real_settings_driver import RealSettingsScan


_driver = RealSettingsScan(
    source_file=__file__,
    module_doc=__doc__,
    TESTS_DIR=TESTS_DIR,
    u=u,
    DELTA_CHI2_LIMIT=DELTA_CHI2_LIMIT,
    SCAN_SETTINGS=SCAN_SETTINGS,
    REFERENCE_CAP=REFERENCE_CAP,
    REFERENCE_PAIR=REFERENCE_PAIR,
    STABILITY_CAP=STABILITY_CAP,
    REQUIRED_CAMB_PHYSICS=REQUIRED_CAMB_PHYSICS,
    SHIPPED_KEYS=SHIPPED_KEYS,
    RECORDED_LIKELIHOOD_KEYS=RECORDED_LIKELIHOOD_KEYS,
    SCAN_OUTPUT=None,
    RECORD_FILES=RECORD_FILES,
    SELECTION_PREFIXES=SELECTION_PREFIXES,
    NONLIMBER_DEFAULTS=NONLIMBER_DEFAULTS,
)
recorded_selection = _driver.recorded_selection
parse_selection = _driver.parse_selection
apply_selection = _driver.apply_selection
prepare_environment = _driver.prepare_environment
build_model = _driver.build_model
evaluate_point = _driver.evaluate_point
vector_reader = _driver.vector_reader
check_camb_physics = _driver.check_camb_physics
build_settings = _driver.build_settings
reference_entry = _driver.reference_entry
scan_point = _driver.scan_point
group_statistics = _driver.group_statistics
reference_stability = _driver.reference_stability
choose_setting = _driver.choose_setting
scan_local_points = _driver.scan_local_points
summarize_scan = _driver.summarize_scan


def project_relative(path):
    """Return a path relative to the project folder, for the record.

    The record must not carry the user's local folders.

    Arguments:
      path = an absolute path inside the project.

    Returns:
      the path relative to projects/des_y3/.
    """

    return _driver.project_relative(
        path=path,
    )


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

    return _driver.load_scan_inputs(
        bank=bank,
    )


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

    return _driver.read_shipped_values(
        likelihood_name=likelihood_name,
    )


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

      record          = path of the record selected by --record or the
                        default chains output.

    Returns:
      nothing. Side effect: record is rewritten.
    """

    return _driver.write_record(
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
        help="record to write (default chains/nonlimber_settings_scan/"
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
        os.makedirs(SCAN_RECORD_DIR, exist_ok=True)
        record = os.path.join(SCAN_RECORD_DIR,
                              os.path.basename(RECORD_FILES[args.bank]))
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


if __name__ == "__main__":
    sys.exit(main())
