"""Scan the non-Limber early exit and multipole cap on the N-random-models points.

How to read this file
---------------------
Start with the candidate settings and NONLIMBER_DEFAULTS below.
The configured RealSettingsScan at the end of this file supplies
those DES Y3 inputs to the shared scan. Follow its main method in
shared_test_units/nonlimber_scans.py to see how the two point samples
are checked and the setting is chosen.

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
points and the model physics. The source files are not in the key: after
a change of the sources, the scan reuses an entry only when a recorded
one-row check (checks.json) passed under today's sources; the scan runs
no such check itself. When the entry exists the scan reuses it and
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

import sys

# The tests folder is not a package; put it on the import path so the
# project's harness (tests/cocoa_test_utils.py) imports from any folder.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
import cocoa_test_utils as u

# The reference and boost scans import this wrapper as "scan" and use
# its ordering, number formatting and file hashes alongside the local settings.
from shared_test_units.nonlimber_checks import (
    format_number,
    selection_order,
    sha256_of_file,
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
    "adopt_limber_ss",
    "nonlimber_tolerance_ss",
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
        "figures",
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


from shared_test_units.nonlimber_scans import RealSettingsScan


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
    SCAN_OUTPUT=SCAN_RECORD_DIR,
    RECORD_FILES=RECORD_FILES,
    SELECTION_PREFIXES=SELECTION_PREFIXES,
    NONLIMBER_DEFAULTS=NONLIMBER_DEFAULTS,
    default_bank="broad",
)
# These method names expose the configured scan to project tests and plots.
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


# Keep the module-level helper names used by project scripts and tests. The
# driver owns their implementations and the command-line scan.
project_relative = _driver.project_relative
load_scan_inputs = _driver.load_scan_inputs
read_shipped_values = _driver.read_shipped_values
write_record = _driver.write_record
install_record = _driver.install_record
main = _driver.main


if __name__ == "__main__":
    sys.exit(main())
