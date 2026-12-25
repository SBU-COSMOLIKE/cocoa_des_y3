"""Shared harness for the des_y3 unit tests: the project's data
bound to the shared Cocoa test machinery.

The machinery itself (frozen-state verification, the chi2 pipeline,
worker-subprocess isolation, the race and baryon checks, the
CFASTPT-vs-FASTPT comparison, the N-random-models check, the EE2
modification comparison, and the terminal reports) lives in
external_modules/code/cosmolike_core/shared_test_units/. This file
carries what is des_y3's alone: the examples table (cosmic shear,
the 3x2pt/2x2pt combinations and the two EMUL2 emulator
configurations on the DES Y3 data, and the cosmic shear and 3x2pt/2x2pt
configurations of the DES Y1 data, examples 7 and 8), the TATT point,
the accuracy knobs, the dataset names and their synthetic data vectors, the scale-cut mask variants, and the CFASTPT-vs-FASTPT
comparison contract (tolerance and pinned FAST-PT settings). It binds
them to a single shared_test_units.CocoaTestHarness instance and
re-exports the instance's methods, and the core's functions, as
module-level names, so the test modules and generate_frozen_reference.py
import everything from this module.

Frozen state: everything a test evaluates lives under tests/frozen/,
pinned byte for byte by tests/manifest_sha256.json and verified before
any model is built; refreshing the frozen state is a deliberate
maintainer action (generate_frozen_reference.py --overwrite).
"""

import copy
import os
import sys

# ---- tests/ paths -----------------------------------------------------------

# Everything the tests read or write lives relative to this folder, so
# the suite works no matter which directory pytest is launched from
# (__file__ is this module's own path; dirname strips the file name).
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- the shared machinery ---------------------------------------------------

# The import is path-based (tests/ is three levels below Cocoa/, which
# holds external_modules/code/cosmolike_core) so it works before
# start_cocoa.sh's python-path setup runs.
_CORE_DIR = os.path.abspath(
    os.path.join(
        TESTS_DIR,
        "..",
        "..",
        "..",
        "external_modules",
        "code",
        "cosmolike_core",
    ),
)
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)
import shared_test_units as _cct
# shared_test_units.suites holds the factories that build whole shared
# test classes bound to this module; the project's test files assign
# their return values to the module-level names pytest collects
from shared_test_units import suites as _cct_suites
# shared_test_units.freeze is the shared machinery behind the
# maintainer tool generate_frozen_reference.py
from shared_test_units import freeze as _cct_freeze
# shared_test_units.baseline_yamls checks the baseline yamls of the
# tests (tests/baseline_yamls/) and compares them with the examples
from shared_test_units import baseline_yamls as _cct_baseline


def test_input(
    relative,  # a path relative to tests/
):
    """Return the run's copy of a published file, else the committed one.

    In a run of run_end_to_end.sh (COCOA_TEST_RUN names its folder) a
    published file the run copied or wrote lives in RUN/tests/<relative>;
    everywhere else the committed tests/<relative> is read
    (shared_test_units.baseline_yamls.test_input).

    Arguments:
      relative = the path relative to tests/.

    Returns:
      the absolute path (str).
    """
    return _cct_baseline.test_input(
        tests_dir=TESTS_DIR,
        relative=relative,
    )


def test_output(
    relative,  # a path relative to tests/
):
    """Return where a writer puts a published file: RUN/tests/ in a test run.

    In a run of run_end_to_end.sh (COCOA_TEST_RUN) always
    RUN/tests/<relative>, existing or not, so a run never writes into
    tests/; tests/<relative> otherwise
    (shared_test_units.baseline_yamls.test_output).

    Arguments:
      relative = the path relative to tests/.

    Returns:
      the absolute path (str).
    """
    return _cct_baseline.test_output(
        tests_dir=TESTS_DIR,
        relative=relative,
    )


# The frozen state (tests/frozen/, pinned by manifest_sha256.json): in a
# test run its copy in RUN/tests/, where the N-models vectors are written.
# Resolve the run's copy without creating folders when a check only
# reads inputs. The writers create directories when they save files.
_RUN_TESTS = _cct_baseline.run_tests_dir() or TESTS_DIR
FROZEN_DIR = os.path.join(_RUN_TESTS, "frozen")
MANIFEST_FILE = os.path.join(_RUN_TESTS, "manifest_sha256.json")
REFERENCE_FILE = os.path.join(FROZEN_DIR, "reference_chi2.json")

# ---- the project data ------------------------------------------------------

# ---- TATT -------------------------------------------------------------------

# TATT (Tidal Alignment and Tidal Torquing) is an intrinsic-alignment
# model with tidal second-order terms. The frozen configurations use the
# power-law redshift evolution (IA_redshift_evolution 3) with CosmoLike's
# pivot redshift z_piv = 0.62:
#   - A1(z) = A1_1 ((1+z)/1.62)^A1_2, the tidal-alignment amplitude, the
#     only term of NLA;
#   - A2(z) = A2_1 ((1+z)/1.62)^A2_2, the tidal-torquing amplitude;
#   - b_TA = BTA_1, the density weighting of the alignment term, the same
#     at every redshift.
# Under NLA the A2 and b_TA terms are zero, whatever values the point holds.
#
# TATT_POINT is the weak TATT point. The TATT tests write these values
# over the frozen point; A1 keeps its frozen value. The DES Y3 frozen
# points hold nonzero A2_1, A2_2 and BTA_1, which NLA does not use; the
# DES Y1 configurations fix all three at zero. A2_1 and BTA_1 are small
# here (0.05), so the tidal second-order terms change the prediction only
# a little: an error in them can stay inside the 0.2 chi2 band of the
# TATT tests.
#
# TATT_POINT is also the anchor of the TATT Fisher work. The TATT chi2
# references, the TATT data vectors (SYNTHETIC_VECTORS below) and the
# TATT rows of the native-integration accuracy checks, whose focused
# points take their TATT coefficients from it, all start from it. It
# therefore stays as it is, and the strong TATT point below checks the
# second-order terms.
TATT_POINT = {
    "DES_A2_1": 0.05,
    "DES_BTA_1": 0.05,
    "DES_A2_2": -1.51541,
}

# The strong TATT point is a separate record,
# tests/frozen/strong_tatt_example2.json, with its saved vector in
# frozen/data/strong_tatt_example2.modelvector; the test
# test_strong_tatt_frozen_point of data_vector/test_examples.py reads it.
# Its values are the maximum a posteriori (MAP) point, the sample with the
# largest posterior, of a DES Y6 LCDM cosmic-shear chain of the TATT-4
# model, in which bias_ta = 1 is fixed:
# 12pt_wolensbin2_lin_lcdm_DV0723_R0723.txt, row 18771.
#
# DES writes each amplitude as A_DES ((1+z)/1.3)^alpha, with the pivot
# z = 0.3. The same A(z) at every redshift z needs the same exponent alpha
# and the amplitude A_CL = A_DES (1.62/1.3)^alpha at the CosmoLike pivot.
# The five values, with the DES values they come from:
#   - DES_A1_1  = +0.600526  (a1 = +0.565909)
#   - DES_A1_2  = +0.269801  (alpha1)
#   - DES_A2_1  = -0.937845  (a2 = -0.856641)
#   - DES_A2_2  = +0.411545  (alpha2)
#   - DES_BTA_1 = 1.0        (bias_ta, which has no redshift dependence)
# The test writes all five over the TATT variant of the frozen example2
# point, so A1 changes as well. Here |A2| and b_TA are about 20 times their
# values at TATT_POINT, so the tidal terms weigh far more in the data vector.

# The TATT variants evaluate against a data vector generated with TATT
# itself at the fiducial point (written by the generator into
# frozen/data/tatt_des_y3.modelvector and named on the data_file line
# of this ".dataset" file). Reason: against an NLA-based vector the
# TATT chi2 sits away from its minimum, where it responds linearly (not
# quadratically) to tiny numerical changes: harmless rounding-level
# shifts would eat much of the 0.2 chi2 band the reference tests allow.
# The DES Y3 combinations share one data set, so a single full-length
# vector generated from the example2 TATT model serves every DES Y3
# configuration (the other probes' masks select their sections); the
# DES Y1 examples have their own (SYNTHETIC_VECTORS below).
TATT_DATASET = "tatt_des_y3.dataset"

# This project's shipped data_files are real data (the DES Y3 and
# DES Y1 measurements), and the example cosmology is not a best fit of
# either: the chi2 sits far from the minimum (hundreds to thousands),
# where it responds linearly to tiny theory changes. The NLA variants
# therefore also evaluate against synthetic data vectors, generated
# with the NLA model at the fiducial point during the freeze, one per
# data set, like the TATT vectors: at its own minimum the chi2
# response is quadratic and stable. Every generated vector:
# {".dataset" file name: (source example, TATT?)}, where TATT? is True
# for a vector generated with the TATT model; each EXAMPLES entry names
# its two (tatt_dataset, nla_dataset).
SYNTHETIC_VECTORS = {
    "synthetic_des_y3.dataset": ("example2", False),
    TATT_DATASET: ("example2", True),
    "synthetic_des_y1.dataset": ("example8", False),
    "tatt_des_y1.dataset": ("example8", True),
}

# The comparison sweeps can rerun under a different scale-cut mask
# (the --mask option): each entry names a frozen TATT ".dataset" file
# identical to TATT_DATASET except for its mask_file line, following
# the harness naming rule "<tatt_dataset stem>_<name>.dataset".
# "frozen" is the baseline mask of the frozen configuration, and
# "ones" keeps every point (no scale cuts), the strictest comparison:
# the small angular scales the shipped mask removes are exactly where
# the perturbation-theory tables matter most. This project ships no
# other scale-cut masks.
FASTPT_MASK_DATASETS = {
    "frozen": TATT_DATASET,
    "ones": "tatt_des_y3_ones.dataset",
}

# ---- the higher-order point -------------------------------------------------

# The higher-order point is a second separate record,
# tests/frozen/higher_order_example2.json, with its saved vector in
# frozen/data/higher_order_example2.modelvector; the test
# test_higher_order_frozen_point of data_vector/test_examples.py reads it.
# It evaluates the frozen DES Y3 3x2pt example2 with NLA and sets three
# terms, each to one value for all lens bins:
#   - DES_B2_1 to DES_B2_5, the quadratic galaxy bias b2, zero at every
#     other frozen point;
#   - DES_BMAG_1 to DES_BMAG_5, the magnification bias b_mag, here in
#     galaxy-shear (gs, galaxy-galaxy lensing) computed without the Limber
#     approximation: the record sets adopt_limber_gs: 0 for this point
#     only. The DES Y3 frozen points also carry a nonzero b_mag, but every
#     frozen configuration computes gs with Limber (adopt_limber_gs: 1);
#   - DES_PM1 to DES_PM5, the point masses, zero at every other frozen
#     point: amplitudes, in 10^13 Msun/h, of a 1/theta^2 term that only the
#     real-space gamma_t(theta) carries.
# The values differ from survey to survey.

# ---- configurations ---------------------------------------------------------

# The frozen configurations. Field meanings:
#   "likelihood"        = the cobaya component name, needed to reach that
#                         block inside the loaded info dictionary;
#   "provenance"        = the evaluate yaml of the configuration, relative
#                         to the project: the baseline copy of the
#                         example (test_yaml below: tests/baseline_yamls/,
#                         or the working copies of a test run), never the user's
#                         example; the freeze, the N-models check, the
#                         native and non-Limber scans and the cost
#                         diagnostic read it;
#   "nmodels_fisher"    = contours.json of the matching hybrid-emulator
#                         benchmark (tests/fisher_reference/); its saved
#                         Omega_m-10^9 A_s Fisher contours are drawn on the
#                         N-random-models figure;
#   "frozen_module"     = the file, under frozen/, holding the frozen
#                         configuration and point;
#   "source_likelihood" = when the frozen configuration is derived from an
#                         example that ships a different likelihood (the
#                         2x2pt entry reuses example2 with the likelihood
#                         swapped), the generator renames this block;
#   "tatt_dataset"      = the data set the TATT variant evaluates against;
#   "nla_dataset"       = the data set the NLA variant evaluates against
#                         (the synthetic vector of SYNTHETIC_VECTORS);
#   "emulator"          = an EMUL2 configuration: machine-learning
#                         emulators replace the Boltzmann code. These are
#                         advisory (no pass/fail; see test_emul2.py);
#                         "exact_example" names the non-emulated
#                         counterpart whose frozen layout the harness
#                         copies, and "exact_reference" the non-emulated
#                         reference chi2 their agreement is judged
#                         against.
# The N-random-models check (test_accuracy.py, test_ax99_nmodels): the
# default settings against the pushed accuracy settings at 50 fixed
# points of the prior (seed 137 + m for model m).
# generate_frozen_reference.py --nmodels stores the pushed vectors in
# frozen/nmodels_<example>.npz and reads these same draw settings.
NMODELS_EXAMPLES = (("example2", "DES Y3 - 3x2pt"),)
# None keeps the check advisory: it reports every delta and draws the
# figure, and fails only on a non-finite delta
NMODELS_LIMIT = None
# The live examples impose Omega_m < 0.475. Above 0.5 the pushed
# settings move the 3x2pt chi2 by up to 10^3 against the fiducial
# covariance (tests/data_vector/README.md, the N-random-models check).
# They also keep w0 + wa >= -3, below which the early phantom regime
# needs a costlier CAMB. The frozen configurations carry these boxes
# as their priors, so the draw needs no box override.
NMODELS_BOX = None
# every odd model holds Omega_m, A_s (the primordial amplitude) and the
# lens biases at the fiducial (the clustering amplitude A_s b_i^2 with
# them), so its delta chi2 shows what the other parameters do to the
# accuracy
NMODELS_HOLD = (
    "omegam",
    "As_1e9",
    "DES_B1_",
)
# every drawn lens bin keeps (A_s/A_s,fid)(b_i/b_i,fid)^2 <= 8, the
# amplitude cut of the examples' prior and of every project
NMODELS_AMPLITUDE_CUT = 8.0
# the intrinsic-alignment plane of the N-models figure: the tidal-alignment
# amplitude A_1 and its redshift slope eta_1 of the source bins
NMODELS_IA_PAIR = ("DES_A1_1", "DES_A1_2")

# AX99 and its reference generator read the same 50 cosmologies. The input
# table records which prior-compatible rows were retained and both seeds
# for each replacement. The three separate boundary probes are excluded.
# Resolve ordinary and pushed physics from the active Evaluate configuration.
NMODELS_CURRENT_PRIOR = True
# ---- focused-sample pins ----------------------------------------------------

# The focused samples and the Fisher summary that defines them are pinned
# by digests kept in one small committed file, tests/fisher_reference/
# pins.json: {path relative to tests/: SHA-256 digest}. The generators
# write it (tests/fisher_region.py summarize --install and draw,
# generate_frozen_reference.py --write-focused-draws); the readers below
# take their pins from it and refuse a table whose digest differs. A
# summary and the broad N-models table are pinned by their file bytes; a
# focused table (.npz) by the
# digest of its payload (names, values, seed;
# shared_test_units.common.focused_table_digest), because its receipts
# may change while the points stay the same.
# In a test run the run's copy of the pin file (test_input): the focused
# redraw of the run writes its pins there.
FOCUSED_PINS_FILE = os.path.join(_RUN_TESTS, "fisher_reference", "pins.json")


def read_focused_pins(
    path=FOCUSED_PINS_FILE,  # pin file; another path in dry runs
):
    """Return the pins of a pin file as {relative path: digest}.

    Arguments:
      path = the pin file (JSON object of strings); a missing file means that
             no table is pinned yet.

    Returns:
      a dict; empty when the file does not exist.

    Raises:
      ValueError when the file is not an object of strings.
    """
    import json

    if not os.path.isfile(path):
        return {}
    with open(path) as handle:
        pins = json.load(handle)
    if not isinstance(pins, dict):
        raise ValueError(f"{path} must hold one JSON object")
    for key, value in pins.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"{path}: every pin is a string path and digest")
    return pins


def focused_pin(
    relative,  # table path relative to tests/
    path=FOCUSED_PINS_FILE,  # pin file
):
    """Return the pinned digest of one table, or a text that never matches.

    A table without a pin gets "unpinned:<relative>", which no SHA-256
    digest equals, so every reader refuses it and names the table.
    """
    return read_focused_pins(path=path).get(relative, "unpinned:" + relative)


def write_focused_pin(
    relative,  # table path relative to tests/
    digest,  # its new digest
    path=FOCUSED_PINS_FILE,  # pin file; another path in dry runs
):
    """Set one pin and rewrite the pin file (sorted keys, one per line).

    Side effects:
      Writes the pin file through a temporary file and a rename, so an
      interrupted write never leaves half a file; prints the old and
      new pin.
    """
    import json

    pins = read_focused_pins(path=path)
    old = pins.get(relative, "none")
    pins[relative] = digest
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        handle.write(json.dumps(pins, indent=1, sort_keys=True) + "\n")
    os.replace(temporary, path)
    print(f"Pinned {relative} in {path}: {old} -> {digest}", flush=True)


# The focused table (13 rows inside the joint 68% Fisher region, 12
# between 68% and 95%) is pinned by the digest of its payload (names,
# values, seed; shared_test_units.common.focused_table_digest), not of the
# .npz bytes.
NMODELS_FOCUSED_POINT_TABLES = {
    "example2": (
        "nmodels_focused_example2.npz",
        focused_pin("nmodels_focused_example2.npz"),
    ),
}
# The Fisher summary (names, center, conditional precision) that defines
# the focused region of each N-models example, pinned by its file digest.
# tests/fisher_region.py summarize writes it from a Fisher calculation.
NMODELS_FOCUSED_FISHER = {
    "example2": (
        "fisher_reference/lcdm_forecast/3x2pt.json",
        focused_pin("fisher_reference/lcdm_forecast/3x2pt.json"),
    ),
}
# The 50 broad points, pinned by the SHA-256 of the file bytes in the pin
# file.
NMODELS_POINT_TABLES = {
    "example2": (
        "nmodels_points_example2.npz",
        focused_pin("nmodels_points_example2.npz"),
    ),
}

def test_yaml(
    relative,  # the example's path relative to the project
):
    """Return the yaml the tests read for one example, relative to the project.

    The baseline copy tests/baseline_yamls/<relative>, or, when the
    environment variable COCOA_TEST_YAMLS names the working copies of a
    test run (chains/data_vector_tests/<run>/yamls/), the working copy there
    (shared_test_units.baseline_yamls.yaml_path). The path is relative to
    the project, so a record that prints it holds no machine folder.

    Arguments:
      relative = the example's path relative to the project.

    Returns:
      the path relative to the project folder (str).
    """
    path = _cct_baseline.yaml_path(
        tests_dir=TESTS_DIR,
        relative=relative,
    )
    return os.path.relpath(path, os.path.dirname(TESTS_DIR))


# example1, example2 (with its 2x2pt reduction) and the two EMUL2
# configurations evaluate the DES Y3 data; example7 and example8 (with
# its 2x2pt reduction) evaluate the DES Y1 data through the same
# des_y3.* likelihood classes.
EXAMPLES = {
    "example1": {
        "frozen_module": "frozen_config_example1.py",
        "provenance": test_yaml("EXAMPLE_EVALUATE1.yaml"),
        "likelihood": "des_y3.cosmic_shear",
        "tatt_dataset": TATT_DATASET,
        "nla_dataset": "synthetic_des_y3.dataset",
    },
    "example2": {
        "frozen_module": "frozen_config_example2.py",
        "provenance": test_yaml("EXAMPLE_EVALUATE2.yaml"),
        "nmodels_fisher": "fisher_reference/3x2pt/contours.json",
        "nmodels_focused_fisher": "fisher_reference/3x2pt/lcdm_accuracy_contours.json",
        "nmodels_broad_scores": "data_vector/accuracy_nmodels_example2_seed137.txt",
        "likelihood": "des_y3.combo_3x2pt",
        "tatt_dataset": TATT_DATASET,
        "nla_dataset": "synthetic_des_y3.dataset",
    },
    "example2_2x2pt": {
        "frozen_module": "frozen_config_example2_2x2pt.py",
        "provenance": test_yaml("EXAMPLE_EVALUATE2.yaml"),
        "source_likelihood": "des_y3.combo_3x2pt",
        "likelihood": "des_y3.combo_2x2pt",
        "tatt_dataset": TATT_DATASET,
        "nla_dataset": "synthetic_des_y3.dataset",
    },
    "emul2_example1": {
        "frozen_module": "frozen_config_emul2_example1.py",
        "provenance": test_yaml("EXAMPLE_EMUL2_EVALUATE1.yaml"),
        "likelihood": "des_y3.cosmic_shear",
        "nla_dataset": "synthetic_des_y3.dataset",
        "emulator": True,
        "exact_example": "example1",
        "exact_reference": "example1_nla",
    },
    "emul2_example2": {
        "frozen_module": "frozen_config_emul2_example2.py",
        "provenance": test_yaml("EXAMPLE_EMUL2_EVALUATE2.yaml"),
        "likelihood": "des_y3.combo_3x2pt",
        "nla_dataset": "synthetic_des_y3.dataset",
        "emulator": True,
        "exact_example": "example2",
        "exact_reference": "example2_nla",
    },
    "example7": {
        "frozen_module": "frozen_config_example7.py",
        "provenance": test_yaml("EXAMPLE_EVALUATE7.yaml"),
        "likelihood": "des_y3.cosmic_shear",
        "tatt_dataset": "tatt_des_y1.dataset",
        "nla_dataset": "synthetic_des_y1.dataset",
    },
    "example8": {
        "frozen_module": "frozen_config_example8.py",
        "provenance": test_yaml("EXAMPLE_EVALUATE8.yaml"),
        "likelihood": "des_y3.combo_3x2pt",
        "tatt_dataset": "tatt_des_y1.dataset",
        "nla_dataset": "synthetic_des_y1.dataset",
    },
    "example8_2x2pt": {
        "frozen_module": "frozen_config_example8_2x2pt.py",
        "provenance": test_yaml("EXAMPLE_EVALUATE8.yaml"),
        "source_likelihood": "des_y3.combo_3x2pt",
        "likelihood": "des_y3.combo_2x2pt",
        "tatt_dataset": "tatt_des_y1.dataset",
        "nla_dataset": "synthetic_des_y1.dataset",
    },
}

# ---- baseline yamls ---------------------------------------------------------

# The examples the tests start from, as paths relative to the project.
# The user may edit an example; the tests read its baseline copy,
# tests/baseline_yamls/<the same path>, which states every CosmoLike
# option of the likelihood class yaml and the example's pinned CAMB block
# (shared_test_units/baseline_yamls.py). The copies are committed and
# change only by reviewed developer edits; no test run and no user script
# writes them.
BASELINE_YAMLS = (
    "EXAMPLE_EVALUATE1.yaml",
    "EXAMPLE_EVALUATE2.yaml",
    "EXAMPLE_EVALUATE5.yaml",
    "EXAMPLE_EVALUATE6.yaml",
    "EXAMPLE_EMUL2_EVALUATE1.yaml",
    "EXAMPLE_EMUL2_EVALUATE2.yaml",
    "EXAMPLE_EMUL2_EVALUATE3.yaml",
    "EXAMPLE_EMUL2_EVALUATE4.yaml",
    "EXAMPLE_EMUL2_EVALUATE5.yaml",
    "EXAMPLE_EMUL2_EVALUATE6.yaml",
    "EXAMPLE_EVALUATE7.yaml",
    "EXAMPLE_EVALUATE8.yaml",
    "mcmc/EXAMPLE_MCMC1.yaml",
    "mcmc/EXAMPLE_MCMC2.yaml",
    "mcmc/EXAMPLE_MCMC3.yaml",
    "mcmc/EXAMPLE_MCMC4.yaml",
    "mcmc/EXAMPLE_EMUL2_MCMC1.yaml",
    "mcmc/EXAMPLE_EMUL2_MCMC2.yaml",
    "mcmc/EXAMPLE_EMUL2_MCMC3.yaml",
    "mcmc/EXAMPLE_EMUL2_MCMC4.yaml",
    "mcmc/EXAMPLE_EMUL2_MCMC5.yaml",
    "mcmc/EXAMPLE_EMUL2_MCMC6.yaml",
)
# The folder of the committed copies (the tests read test_yaml(), which
# a test run points at its working copies).
BASELINE_DIR = os.path.join(TESTS_DIR, "baseline_yamls")

# ---- accuracy knobs ---------------------------------------------------------

# CAMB accuracy held fixed in the two scans of native integration settings.
PAIRED_COST_DIAGNOSTIC = True
NATIVE_SCAN_CAMB = {"AccuracyBoost": 1.05, "k_per_logint": 10, "kmax": 10.0}

# High-accuracy settings for the accuracy advisory checks
# (test_accuracy.py): the same physics evaluated with the numerical
# knobs pushed far beyond the defaults.
HIGH_ACCURACY_LIKELIHOOD = {
    "adopt_limber_ss": 0,
    "nonlimber_tolerance_ss": 0.0,
    # boost 3 is the highest value that stays healthy in every project
    # scanned (desy1xplanck breaks down above it), so the all-knobs
    # check compares the default against 3; the one-at-a-time scan
    # keeps 5 as a deliberate stress knob
    "accuracyboost": 3.0,       # default 1.0
    "internal_accuracyboost": 2.0, # default 1.0 (denser convolution grid)
    "integration_accuracy": 10,  # ordinary level 0
    "lmax": 200000,             # default 50000-60000
    "kmax_boltzmann": 40.0,     # default 5.0-7.5
}

# The one-at-a-time scan of test_accuracy.py: each entry is (label,
# likelihood overrides, camb extra_args overrides), evaluated alone on
# the example2 NLA configuration before the all-knobs checks, so a
# large all-knobs delta can be attributed to the knob causing it. The
# accuracyboost=5 entry is a stress knob: it exceeds what measuring
# the default numerics needs, and it is kept because it exposed an
# interface breakdown (a suspected fixed-size table) in desy1xplanck.
# Investigation order when several knobs move the chi2: raise the
# cosmolike accuracyboost first (cheap), then camb k_per_logint, and
# only then camb AccuracyBoost (expensive at run time): an apparent
# CAMB sensitivity can masquerade as unresolved cosmolike-side
# resolution, so the cheap knobs must be settled before the expensive
# one is blamed. kmax_boltzmann and camb kmax are one physical cutoff
# seen from the two sides, so the scan moves them together.
ACCURACY_KNOBS = [
    (
        "accuracyboost 1->3",
        {"accuracyboost": 3.0},
        {},
    ),
    (
        "accuracyboost 1->5 (stress)",
        {"accuracyboost": 5.0},
        {},
    ),
    (
        "internal_accuracyboost 1->2",
        {"internal_accuracyboost": 2.0},
        {},
    ),
    (
        "integration_accuracy 0->10",
        {"integration_accuracy": 10},
        {},
    ),
    (
        "lmax 50000->200000",
        {"lmax": 200000},
        {},
    ),
    (
        "kmax_boltzmann -> 40 + camb kmax -> 50",
        {"kmax_boltzmann": 40.0},
        {"kmax": 50.0},
    ),
    (
        "camb AccuracyBoost 1.05->2",
        {},
        {"AccuracyBoost": 2.0},
    ),
    (
        "camb k_per_logint 10->50",
        {},
        {"k_per_logint": 50},
    ),
]

# Pass limit on the covariance-weighted difference of the two TATT
# implementations: at each point both blocks print their theory data
# vector, and the tested number is delta^T C^-1 delta with
# delta = dv(FASTPT low) - dv(CFASTPT) and C^-1 the masked inverse
# covariance: the chi2 of the implementation difference, zero when the
# vectors agree. The raw chi2 values are printed only as information:
# across the IA prior they are large, so their difference rides the
# local chi2 slope and measures the distance from the data, not the
# numerics. 0.2 is the chi2 band of the reference tests
# (CHI2_TOLERANCE), reachable because FASTPT_LOW_SETTINGS carries the
# converged two-grid configuration (this project's sweep: max delta
# chi2 0.000948 with it, 4.3 across the prior with a single grid).
FASTPT_COMPARISON_TOLERANCE = 0.2

# The python FAST-PT side has numerical settings of its own, read by
# the fastpt theory block from its extra_args block
# (external_modules/code/PyFAST-PT/fastpt.py, symlinked into cobaya
# as theories/fastpt). The block computes on two grids: accuracyboost
# multiplies the density of the output table cosmolike reads with
# linear interpolation (the accuracy driver), and
# internal_accuracyboost the density of the internal grid the FFTLog
# convolutions run on; a cubic spline in log k upsamples the terms
# from one grid onto the other. Both boosts default to 1.0 = the
# converged configuration, so the low settings are the defaults; they
# are written out here so the test keeps evaluating this exact
# configuration even if the defaults later move. High doubles both
# boosts, so the advisory column shows the residual grid response of
# low.
FASTPT_LOW_SETTINGS = {
    "accuracyboost": 1.0,
    "internal_accuracyboost": 1.0,
    "kmax_boltzmann": 7.5,
    "extrap_kmax": 250.0,
}

FASTPT_HIGH_SETTINGS = {
    "accuracyboost": 2.0,
    "internal_accuracyboost": 2.0,
    "kmax_boltzmann": 7.5,
    "extrap_kmax": 250.0,
}

# ---- project-independent constants ------------------------------------------

# These are identical in every project and live in the core module.
REQUIRED_OMP_THREADS = _cct.REQUIRED_OMP_THREADS
CHI2_TOLERANCE = _cct.CHI2_TOLERANCE
RACE_TOLERANCE = _cct.RACE_TOLERANCE
RACE_PERTURBATIONS = _cct.RACE_PERTURBATIONS
HIGH_ACCURACY_CAMB_EXTRA_ARGS = _cct.HIGH_ACCURACY_CAMB_EXTRA_ARGS
BARYON_METHODS = _cct.BARYON_METHODS
BARYON_POINT_OVERRIDES = _cct.BARYON_POINT_OVERRIDES
RANDOM_MODEL_SEED = _cct.RANDOM_MODEL_SEED
FASTPT_FROZEN_SETTINGS = _cct.FASTPT_FROZEN_SETTINGS

# The 30 CFASTPT-vs-FASTPT comparison points under this project's
# sampled-parameter prefix; the values are identical in every project.
FASTPT_COMPARISON_POINTS = _cct.fastpt_comparison_points("DES")

# The 10 Halofit-vs-EE2 comparison cosmologies (omegam/ns/As draws,
# no project prefix); the values are identical in every project.
NONLINEAR_COMPARISON_POINTS = _cct.NONLINEAR_COMPARISON_POINTS

# ---- the harness -----------------------------------------------------------

# A single instance binds the shared machinery to this project's data;
# the assignments below re-export its methods, and the core's
# functions, under the module-level names the test modules import.
_H = _cct.CocoaTestHarness(
    worker_file=__file__,
    interface_module="cosmolike_des_y3_interface",
    examples=EXAMPLES,
    tatt_point=TATT_POINT,
    accuracy_knobs=ACCURACY_KNOBS,
    high_accuracy_likelihood=HIGH_ACCURACY_LIKELIHOOD,
    fastpt_low_settings=FASTPT_LOW_SETTINGS,
    fastpt_high_settings=FASTPT_HIGH_SETTINGS,
    fastpt_points=FASTPT_COMPARISON_POINTS,
    # the masks the CFASTPT-vs-FASTPT sweeps can run under (the --mask
    # option of the tests), keys of FASTPT_MASK_DATASETS above; every
    # non-"frozen" name selects the harness's dataset-variant rule
    # "<tatt_dataset stem>_<name>.dataset"
    fastpt_masks=tuple(FASTPT_MASK_DATASETS),
)

# ---- module functions re-exported from the core (no project state) ----------
require_cocoa_environment = _cct.require_cocoa_environment
assert_omp_threads = _cct.assert_omp_threads
sha256_of = _cct.sha256_of
make_model = _cct.make_model
evaluate_chi2 = _cct.evaluate_chi2
_evaluate_cached = _cct._evaluate_cached
_load_datavector = _cct._load_datavector
_baryon_method = _cct._baryon_method
_baryon_dataset = _cct._baryon_dataset
build_original_ee2 = _cct.build_original_ee2
report_chi2_test = _cct.report_chi2_test
report_race_test = _cct.report_race_test
report_accuracy = _cct.report_accuracy
report_knob = _cct.report_knob
report_fastpt_comparison = _cct.report_fastpt_comparison
report_fastpt_test = _cct.report_fastpt_test
report_nonlinear_comparison = _cct.report_nonlinear_comparison
report_random_model = _cct.report_random_model
report_random_model_summary = _cct.report_random_model_summary
report_emul2_advisory = _cct.report_emul2_advisory
report_emul2_race = _cct.report_emul2_race

# ---- bound methods of the harness (the machinery, project-bound) ------------
compute_manifest = _H.compute_manifest
verify_frozen = _H.verify_frozen
load_reference = _H.load_reference
_frozen_module = _H._frozen_module
load_frozen_info = _H.load_frozen_info
load_frozen_point = _H.load_frozen_point
build_point = _H.build_point
_single_model_chi2_impl = _H._single_model_chi2_impl
_ten_in_a_row_impl = _H._ten_in_a_row_impl
_baryon_accuracy_delta_impl = _H._baryon_accuracy_delta_impl
_baryon_drift_chi2_impl = _H._baryon_drift_chi2_impl
single_model_chi2 = _H.single_model_chi2
ten_in_a_row_chi2 = _H.ten_in_a_row_chi2
baryon_accuracy_delta = _H.baryon_accuracy_delta
baryon_drift_chi2 = _H.baryon_drift_chi2
draw_uniform_point = _H.draw_uniform_point
nmodels_points = _H.nmodels_points
nmodels_config_hash = _H.nmodels_config_hash
ee2_original_vs_cocoa_dchi2s = _H.ee2_original_vs_cocoa_dchi2s
_ee2_comparison_block = _H._ee2_comparison_block


def _worker(function, example, tatt, high_accuracy, knob, baryon,
            result_path, reference_path=""):
    """Use the same extended FKEM grid for all pushed fiducial predictions."""
    harness = _H
    if function == "prediction" and high_accuracy == "1":
        # Shifted DES Y1 sources reach z = 4.0415632. Keep the grid extension
        # local to A1-A12 so the stored N-models and FAST-PT inputs stay fixed.
        harness = copy.copy(_H)
        harness.high_accuracy_likelihood = dict(
            HIGH_ACCURACY_LIKELIHOOD, nonlimber_zmax=4.5,
        )
    return harness._worker(
        function, example, tatt, high_accuracy, knob, baryon,
        result_path, reference_path,
    )


# the setting-sequence worker (setting_sequence_suite spawns it)
_sequence_worker = _H._sequence_worker
_run_isolated = _H._run_isolated
_fastpt_comparison_info = _H._fastpt_comparison_info
_fastpt_comparison_block = _H._fastpt_comparison_block
_run_fastpt_comparison_worker = _H._run_fastpt_comparison_worker
cfastpt_vs_fastpt_chi2s = _H.cfastpt_vs_fastpt_chi2s
_nonlinear_comparison_block = _H._nonlinear_comparison_block
halofit_vs_ee2_dchi2s = _H.halofit_vs_ee2_dchi2s

# ---- shared test-class factories (bound by the test files) ------------------
example_suite = _cct_suites.example_suite
accuracy_suite = _cct_suites.accuracy_suite
fastpt_reference_suite = _cct_suites.fastpt_reference_suite
fastpt_sweep_suite = _cct_suites.fastpt_sweep_suite
ee2_suite = _cct_suites.ee2_suite
nonlinear_suite = _cct_suites.nonlinear_suite
photoz_conventions_suite = _cct_suites.photoz_conventions_suite
nonlimber_suite = _cct_suites.nonlimber_suite
lowrank_gg_suite = _cct_suites.lowrank_gg_suite
w_gg_scale_cut_suite = _cct_suites.w_gg_scale_cut_suite
cache_ladder_suite = _cct_suites.cache_ladder_suite
setting_sequence_suite = _cct_suites.setting_sequence_suite
common_sequences = _cct_suites.common_sequences
nonlimber_tolerance_suite = _cct_suites.nonlimber_tolerance_suite
baryon_accuracy_suite = _cct_suites.baryon_accuracy_suite
baryon_drift_suite = _cct_suites.baryon_drift_suite
freeze_main = _cct_freeze.freeze_main
baseline_main = _cct_baseline.baseline_main
settings_lines = _cct_baseline.settings_lines
