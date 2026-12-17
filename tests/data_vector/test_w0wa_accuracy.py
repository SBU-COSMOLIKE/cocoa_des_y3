"""Select the numerical settings of the des_y3 w0wa MCMC examples by golden rule 1.

What the script decides. The w0wa examples (mcmc/EXAMPLE_MCMC3.yaml for
cosmic shear, mcmc/EXAMPLE_MCMC4.yaml for 3x2pt) compute the theory with
CAMB and CosmoLike. The script computes with their baseline copies
(tests/baseline_yamls/mcmc/), which a user's edit of an example does not
change; it never writes a baseline copy. Both codes have accuracy
controls: stricter values give
a more accurate data vector and cost more time. The script chooses the
values the MCMC examples ship, and the values a postprocessing run (the
chains evaluated again, for example with Cobaya's post) should use.

Terms.
  - Focused points: 25 parameter points drawn inside the joint 95% region
    of the Fisher forecast of the example, where the chains spend their
    time (focused_25_joint.txt in the Fisher reference folder): 13
    inside the joint 68% region, 12 between 68% and 95%.
  - Broad points: 25 parameter points drawn from the MCMC prior, far from
    the fiducial cosmology included (prior_25.txt in the same folder).
  - Candidate ladder: a fixed order of numerical settings, each stricter
    than the one before it (candidates()). The first candidate is the
    setting of the LCDM examples. The last candidate ("high") and one
    stricter setting after it ("finer") are the references.
  - Prediction distance: at one point, with d the data vector of a
    candidate and d_ref the data vector of the reference,

        delta chi2 = (d - d_ref)^T C^-1 (d - d_ref),

    where C^-1 is the inverse of the full covariance of the data points
    the scale cuts retain, so the correlations between data points count.
    It is the chi2 that a model computed with the candidate scores against
    data computed with the reference.
  - Base: the first candidate of the ladder whose delta chi2 is below
    LIMIT at every focused point.

The selection rule (golden rule 1).
  1. The MCMC setting is the base, unless a later candidate passes at
     every focused point too and has both properties below:
       - small cost: its added time over the base is under 10% of the
         base time or under 0.01 s per evaluation, for CosmoLike and for
         CAMB each, from the recorded times in timing.json;
       - large gain: the base median delta chi2 minus its own median, over
         the focused or over the broad points (the larger of the two), is
         at least GAIN_LIMIT.
     When several candidates qualify, the last in ladder order is chosen.
  2. The postprocessing setting is the first candidate, from the selected
     one toward stricter ones, whose delta chi2 is below LIMIT at every
     broad point. When no candidate passes, it is the candidate with the
     smallest largest broad delta chi2 (ties: the smaller median, then the
     earlier candidate), and a warning lists the broad points still at or
     above LIMIT.
Step 1 reads the recorded times of timing.json, never a measurement made
during --run, so a rerun selects the same settings.

Stages, each from Cocoa/ after `source start_cocoa.sh`, with the same
OMP_NUM_THREADS=T in every stage (T enters the timing provenance):

  1. --preflight: determinism checks of every candidate (MPI allowed).
  2. --retime: paired CosmoLike and CAMB times for this run (MPI allowed).
  3. --run: focused and broad prediction distances and the selection
     (MPI allowed; results.json and reference_stability.txt).
--run requires the preflight receipt and timing.json of the same
computation identity (computation_identity: the compiled code, the
likelihood, the data, the candidate ladder and the thread counts). The
timing record belongs to the run folder. The end-to-end script measures
it before scoring and never publishes it. A receipt is the JSON record
of a passed stage for the current sources and settings:
preflight/runtime_preflight.json and the timing.json of --retime.
--check-receipts prints "match" or "repeat" per receipt (no model).

The references of --run (high and finer at the focused points, finer at
the broad points, which also serves the postprocessing choice) come from
the project's reference store, tests/data_vector/references/
(shared_test_units.reference_store), when an entry with the same key
exists: the same likelihood, the same full setting, the same points and
the same computation identity (the source files of the computation and
the prior and physics hash; not the candidate ladder and not the thread
count). Otherwise --run computes them and writes the entries.
--recompute-references computes every reference again. results.json
lists each entry it used ('reference_store') and whether it was reused.

The test_* functions are pytest unit tests of the selection logic; they
build no model:
  python -m pytest projects/des_y3/tests/data_vector/test_w0wa_accuracy.py

MPI launch (N ranks with T threads each; mpi4py aborts every rank when one
fails). macOS:
  OMP_NUM_THREADS=T mpirun -n N --bind-to none python -m mpi4py \
      projects/des_y3/tests/data_vector/test_w0wa_accuracy.py --probe P --run --mpi
Linux (each rank and its worker processes keep their own T cores):
  OMP_NUM_THREADS=T "${CONDA_PREFIX}"/bin/mpirun -n N --oversubscribe \
      --mca pml ob1 --mca btl vader,tcp,self \
      --bind-to core:overload-allowed --map-by numa:pe=T python -m mpi4py \
      projects/des_y3/tests/data_vector/test_w0wa_accuracy.py --probe P --run --mpi

python -m mpi4py makes an uncaught exception on one rank abort every rank;
without it the other ranks would wait forever at the next collective call
(a call that every rank must reach, see evaluate_all). On Linux,
--map-by numa:pe=T gives each rank T cores of one NUMA domain (cores that
share one memory controller), so its T OpenMP threads run on distinct
cores; _check_worker_places() checks this.

Other modes: --dry-run prints the configuration and the ladder and
evaluates nothing; --points rebuilds the point banks from a certified Fisher
reference (--fisher-input); --plot draws the LCDM and w0wa 3x2pt records
(the records on disk; a record that differs from the last commit gets a
warning);
--validate-production checks that the user's example yaml
(mcmc/EXAMPLE_MCMC<n>.yaml) still holds the committed selection;
--apply-selection reports the selected controls of
the record of --output (for example a new --run) that differ from the
example yaml (lines that start with "RECOMMENDED"; --change-log FILE logs
them), and with --write-yamls writes them into the example yaml (--yaml
PATH for another file), since the selection is the new MCMC default;
--replay rebuilds the
focused and broad banks from the certified reference and checks them
against the committed banks (no model);
--cosmolike-postprocessing runs the CosmoLike postprocessing scan at the
broad points (cosmolike_post_settings; MPI allowed; it writes
cosmolike_postprocessing.txt and .json and never a yaml). The records go to
w0wa_accuracy/<probe>/ (--output); the evaluation files of --preflight,
--retime and --run go to chains/w0wa_accuracy/<probe>/ (--work).

Model inputs: --pairs "x1:y1,x2:y2" names the parameter planes of the
record contours and of --plot (shared_test_units.figures.resolve_pairs;
default omegam:As_1e9,w:wa, keeping the planes the points carry);
--lcdm-example replaces the LCDM example (the baseline copy of
EXAMPLE_MCMC1/2) whose fixed
values define the LCDM timing rows and whose controls start the ladder.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

# This driver uses MPI (--mpi). Cobaya in the driver and in every worker
# process it starts must not initialize MPI again; the workers inherit this.
os.environ['COBAYA_NOMPI'] = '1'

# Under `python -m mpi4py` __file__ is the path as typed; resolve it once.
SCRIPT = Path(__file__).resolve()
# PROJECT = projects/des_y3 (three folders above this file); TESTS = its
# tests/ folder; COCOA = the Cocoa/ folder, where every worker process runs
# and against which provenance paths are written.
PROJECT = SCRIPT.parents[2]
TESTS = PROJECT / 'tests'
COCOA = PROJECT.parents[1]
# Certified Fisher reference of each probe (subfolder shear/ or 3x2pt/):
# Fisher matrix, bounded covariance, the focused and broad point banks, and
# reference.json with the hashes that bank() checks.
REFERENCE = TESTS / 'fisher_reference' / 'mcmc_w0wa'
# Default --output folder, next to this script; one subfolder per probe.
# It holds only the records (results.json, the preflight
# receipt, reference_stability.txt).
OUTPUT = SCRIPT.with_name('w0wa_accuracy')
# Default --work folder: the data-vector file of every evaluation job, which
# the worker processes write and the driver reads back. These files are not
# records; chains/ keeps them out of git. One subfolder per probe.
WORK = PROJECT / 'chains' / 'w0wa_accuracy'
if os.environ.get('COCOA_TEST_RUN'):
    WORK = Path(os.environ['COCOA_TEST_RUN']).resolve() / 'w0wa_accuracy'
# Probe name -> number n of its w0wa example, mcmc/EXAMPLE_MCMC<n>.yaml
# (read from its baseline copy, test_yaml()).
PROBES = {'shear': 3, '3x2pt': 4}
# Probe name -> number n of its LCDM example, mcmc/EXAMPLE_MCMC<n>.yaml:
# the first candidate's controls and the LCDM timing rows come from it
# (--lcdm-example replaces it).
LCDM_PROBES = {'shear': 1, '3x2pt': 2}
# The plane of the record key 'omega_as_contours' (results.json and
# lcdm_record()); the contours of any other first --pairs plane are saved
# under 'pair_contours' together with its two names.
OMEGA_AS_CONTOURS = ('omegam', 'As_1e9')
# The intrinsic-alignment plane the LCDM-vs-w0wa figure adds to its default
# planes: the tidal-alignment amplitude A_1 and its redshift slope eta_1.
IA_PAIR = ('DES_A1_1', 'DES_A1_2')
# Axis labels of the record figure for the standard names (in the form of
# a Cobaya params block, read by resolve_pairs); the nuisance names take
# the latex of the project's params yamls (record_labels).
RECORD_LABELS = {
    'omegam': {'latex': r'\Omega_m'},
    'As_1e9': {'latex': r'10^9 A_s'},
}
# MCMC accuracy limit: a setting passes at a point when its delta chi2
# against the reference is below 0.2, small against the chi2 differences
# that move a posterior.
LIMIT = 0.2
# The "high" against "finer" distance at every focused point (the error of
# the reference itself) is reported in reference_stability.txt and
# results.json, with no limit and no verdict.
# Golden rule 1: a stricter candidate must lower the median prediction
# distance (base median minus candidate median) by at least this much,
# over the focused or over the broad rows.
GAIN_LIMIT = 0.1
# Build products and caches change with every compile; the timing record
# hashes only the sources that set the numbers.
BUILD_SUFFIXES = ('.so', '.o', '.a', '.dylib', '.pyc', '.mod')

# Every CosmoLike numerical control of the likelihood; --validate-production
# requires each to equal the committed selection.
NATIVE_NUMERICAL = (
    'accuracyboost', 'internal_accuracyboost', 'integration_accuracy',
    'integration_accuracy_ss', 'integration_accuracy_gs', 'integration_accuracy_gg',
    'nonlimber_accuracyboost', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs',
    'lmax_nonlimber', 'lmax', 'kmax_boltzmann', 'pk_z_refinement',
    'pk_k_refinement', 'fastpt_refinement', 'lensing_efficiency_refinement',
    'nonlimber_zmax',
)
# CosmoLike controls of the first candidate of the ladder. Their values are
# read from the LCDM example (EXAMPLE_MCMC1/2 with the class yaml defaults,
# lcdm_start_controls), so the ladder starts where the LCDM examples run,
# also after a new MCMC default of the class yaml (the native and
# non-Limber selections of run_end_to_end.sh). lmax is set per probe
# (50000 shear, 50000 3x2pt: the value every des_y3 example pins).
LCDM_START_KEYS = (
    'accuracyboost',
    'internal_accuracyboost',
    'integration_accuracy',
    'integration_accuracy_ss',
    'integration_accuracy_gs',
    'integration_accuracy_gg',
    'nonlimber_accuracyboost',
    'nonlimber_tolerance_gg',
    'nonlimber_tolerance_gs',
    'lmax_nonlimber',
    'kmax_boltzmann',
    'pk_z_refinement',
    'pk_k_refinement',
    'fastpt_refinement',
    'lensing_efficiency_refinement',
    'nonlimber_zmax',
)
# CAMB controls of the same LCDM examples (theory.camb.extra_args), the CAMB
# part of the first candidate; also checked by verify_lcdm_start().
LCDM_CAMB = {'AccuracyBoost': 1.05, 'k_per_logint': 10, 'kmax': 10}
# The native reference pair of this project's test_accuracy.py, written as
# (integration_accuracy, then the ss, gs and gg multipliers). The CosmoLike
# postprocessing scan (--cosmolike-postprocessing) scores its candidates
# against NATIVE_REFERENCE; NATIVE_FINER only reports the stability of that
# reference.
NATIVE_REFERENCE = (7, 2.0, 2.0, 2.0)
NATIVE_FINER = (7, 4.0, 4.0, 4.0)
# The non-Limber caps of the 3x2pt rows of the CosmoLike postprocessing
# scan (lmax_nonlimber, the largest multipole of the non-Limber
# projection); the largest is the cap of its 3x2pt references.
POST_NONLIMBER_CAPS = (400, 600, 800)

# LCDM postprocessing records written by the active end-to-end run.
LCDM_POST_RECORDS = (
    'data_vector/figures/native_integration_selection.txt',
    'data_vector/figures/nonlimber_settings_scan.txt',
    'data_vector/figures/nonlimber_boost_scan.txt',
)


def digest(path):
    """Return the SHA-256 digest of the bytes of one file.

    Provenance and certification checks compare these digests, so one
    changed byte in a source or reference file is detected.

    Arguments:
      path = file to read (str or Path).

    Returns:
      the digest as a 64-character hexadecimal string.
    """
    return sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    """Return the SHA-256 digest of a value written as JSON with sorted keys.

    sort_keys=True writes dictionary keys in sorted order, so two dicts with
    the same entries give the same text and the same digest, whatever their
    insertion order. default=str writes values that JSON cannot store (for
    example a Path) as their string form. The records use the digest to
    identify a setting, a list of rows or a mask.

    Arguments:
      value = dict, list or scalar to identify.

    Returns:
      the digest as a 64-character hexadecimal string.
    """
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def dependencies():
    """Import the test helpers, numpy and the Cobaya pieces of this script.

    The project's interface folder (or COCOA_TEST_INTERFACE_DIR when set)
    and tests/ must be on sys.path before cocoa_test_utils and the test
    modules can be imported, so the imports run here and not at the top.

    Returns:
      (u, np, update_info, yaml_load_file, Parameterization, Prior), in
      this order:
        u = the project's cocoa_test_utils module;
        np = numpy;
        update_info = Cobaya function that fills the defaults of an input;
        yaml_load_file = Cobaya yaml reader;
        Parameterization, Prior = Cobaya classes that rebuild the MCMC prior.

    Side effects: puts the interface folder and tests/ at the front of
    sys.path (once per call).
    """
    interface = Path(os.environ.get('COCOA_TEST_INTERFACE_DIR', PROJECT / 'interface'))
    sys.path.insert(0, str(interface))
    sys.path.insert(0, str(TESTS))
    import cocoa_test_utils as u
    import numpy as np
    from cobaya.input import update_info
    from cobaya.yaml import yaml_load_file
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    return u, np, update_info, yaml_load_file, Parameterization, Prior


def configuration(probe, path=None):
    """Read the w0wa example of one probe and check its physics choices.

    Reads the baseline copy test_yaml('mcmc/EXAMPLE_MCMC<n>.yaml') (n
    from PROBES), or path when given, removes the sampler and
    output blocks, turns on Cobaya's timers (the workers read per-component
    times from them) and fills the defaults with update_info. The physics
    must be the one the selection is made for: one survey likelihood, CAMB
    with HMCode2020 (mead2020) and N_eff = 3.046, no emulator, TATT (the
    intrinsic-alignment model of the des_y3 w0wa examples, cases 3 and 4).

    Arguments:
      probe = 'shear' or '3x2pt'.
      path  = another yaml of the same probe (the --yaml target of
              --apply-selection), or None for the baseline copy.

    Returns:
      (info, name): the full Cobaya input dict and the likelihood name.

    Raises:
      ValueError when the example has more than one likelihood, no CAMB, or
      a different nonlinear model, N_eff, emulator or IA choice; KeyError
      when a checked CAMB key is missing.
    """
    (
        u,
        np,
        update_info,
        load,
        parameterization,
        prior,
    ) = dependencies()
    source = test_yaml(f'mcmc/EXAMPLE_MCMC{PROBES[probe]}.yaml')
    if path is not None:
        source = Path(path).resolve()
    info = load(str(source))
    info.pop('sampler', None)
    info.pop('output', None)
    info['timing'] = True
    info = update_info(info)
    if 1 != len(info['likelihood']) or 'camb' not in info['theory']:
        raise ValueError('Require one survey likelihood and CAMB')
    name = next(iter(info['likelihood']))
    extra = info['theory']['camb']['extra_args']
    for key, expected in {'halofit_version': 'mead2020', 'nnu': 3.046,
                          'standard_neutrino_neff': 3.046}.items():
        if expected != extra[key]:
            raise ValueError(f'{source}: {key} must equal {expected}')
    like = info['likelihood'][name]
    if (0 != like['use_emulator'] or 2 != like['non_linear_emul'] or
        1 != like['IA_model']):
        raise ValueError('Require CAMB with HMCode2020 and TATT')
    return info, name


def lcdm_start_controls(probe, path=None):
    """Read the CosmoLike controls the LCDM example runs with.

    The LCDM example (EXAMPLE_MCMC1 shear, EXAMPLE_MCMC2 3x2pt, or
    --lcdm-example) is resolved with Cobaya's update_info, so a control it
    leaves to the likelihood class yaml gets the class default.

    Arguments:
      probe = 'shear' or '3x2pt'.
      path  = the --lcdm-example yaml, or None (lcdm_example()).

    Returns:
      {key: value} for LCDM_START_KEYS.

    Raises:
      KeyError naming a key the resolved likelihood block lacks.
    """
    (
        u,
        np,
        update_info,
        load,
        parameterization,
        prior,
    ) = dependencies()
    source = lcdm_example(probe, path)
    current = load(str(source))
    current.pop('sampler', None)
    current.pop('output', None)
    current = update_info(current)
    like = next(iter(current['likelihood'].values()))
    controls = {}
    for key in LCDM_START_KEYS:
        if key not in like:
            raise KeyError(f'{source}: the resolved likelihood block lacks {key}')
        controls[key] = like[key]
    return controls


def candidates(info, like, probe, lcdm_path=None):
    """Build the candidate ladder and the finer reference setting.

    Each candidate is a pair of dicts: the likelihood options and the CAMB
    extra_args. The ladder starts at the LCDM example setting and raises
    the controls cumulatively, so every candidate is at least as strict as
    the one before it:
      base            the LCDM example's controls (lcdm_start_controls),
                      LCDM_CAMB, lmax by probe;
      zero_early_exit (3x2pt only) non-Limber early exit off;
      cap400          (3x2pt only) non-Limber multipole cap 400;
      kmax10          CosmoLike kmax_boltzmann 10;
      camb2           CAMB AccuracyBoost 2, k_per_logint 50, kmax 50;
      high            CosmoLike boosts, integration level, lmax, kmax raised.
    "high" is the last candidate and the stability reference. "finer"
    raises kmax, the per-probe integration accuracy and CAMB once more; every
    candidate is scored against it.

    Arguments:
      info      = Cobaya input from configuration().
      like      = likelihood name from configuration().
      probe     = 'shear' or '3x2pt'.
      lcdm_path = the --lcdm-example yaml, or None (lcdm_example()).

    Returns:
      (ladder, finer): ladder = list of (name, setting) pairs in the order
      above, setting = {'likelihood': dict, 'camb': dict}; finer = the
      reference setting.
    """
    base = {'likelihood': deepcopy(info['likelihood'][like]),
            'camb': deepcopy(info['theory']['camb']['extra_args'])}
    base['likelihood'].update(lcdm_start_controls(probe, lcdm_path))
    base['likelihood']['lmax'] = 50000
    base['camb'].update(LCDM_CAMB)
    ladder = [('base', deepcopy(base))]
    if '3x2pt' == probe:
        base['likelihood']['nonlimber_tolerance_gg'] = 0.0
        base['likelihood']['nonlimber_tolerance_gs'] = 0.0
        ladder.append(('zero_early_exit', deepcopy(base)))
        base['likelihood']['lmax_nonlimber'] = 400
        ladder.append(('cap400', deepcopy(base)))
    base['likelihood']['kmax_boltzmann'] = 10.0
    ladder.append(('kmax10', deepcopy(base)))
    base['camb'].update(AccuracyBoost=2, k_per_logint=50, kmax=50)
    ladder.append(('camb2', deepcopy(base)))
    base['likelihood'].update(accuracyboost=3, internal_accuracyboost=2,
                              integration_accuracy=10, lmax=200000,
                              kmax_boltzmann=40)
    for key in ('ss', 'gs', 'gg'):
        base['likelihood']['integration_accuracy_' + key] = 1.0
    ladder.append(('high', deepcopy(base)))
    finer = deepcopy(base)
    finer['likelihood']['kmax_boltzmann'] = 60.0
    for key in ('ss', 'gs', 'gg'):
        finer['likelihood']['integration_accuracy_' + key] = 2.0
    finer['camb'].update(AccuracyBoost=3, k_per_logint=70, kmax=70)
    return ladder, finer


def test_yaml(relative):
    """Return the yaml the tests read for one example.

    The baseline copy tests/baseline_yamls/<relative>, or the working copy
    of a test run when COCOA_TEST_YAMLS names one (run_end_to_end.sh sets
    it; shared_test_units.baseline_yamls.yaml_path). Never the user's
    example <relative> itself.

    Arguments:
      relative = the example's path relative to the project, for example
                 'mcmc/EXAMPLE_MCMC3.yaml'.

    Returns:
      the Path of the yaml.
    """
    # dependencies() puts cosmolike_core (shared_test_units) on the path
    dependencies()
    from shared_test_units.baseline_yamls import yaml_path
    return Path(yaml_path(tests_dir=TESTS, relative=relative))

# a path helper, not a test: pytest must not collect it
test_yaml.__test__ = False


def test_input(relative):
    """Return the run's copy of a published file, else the committed one.

    RUN/tests/<relative> in a run of run_end_to_end.sh (COCOA_TEST_RUN)
    when that file exists, tests/<relative> otherwise
    (shared_test_units.baseline_yamls.test_input).

    Arguments:
      relative = the path relative to tests/.

    Returns:
      the Path of the file.
    """
    # dependencies() puts cosmolike_core (shared_test_units) on the path
    dependencies()
    from shared_test_units.baseline_yamls import test_input as run_first
    return Path(run_first(tests_dir=TESTS, relative=relative))

# a path helper, not a test: pytest must not collect it
test_input.__test__ = False


def camb_theory_options(info):
    """Return the CAMB theory options of a configuration, extra_args left out.

    The candidate settings of the record hold the CAMB extra_args; the
    other options of the CAMB block (path, stop_at_error, the Cobaya
    defaults update_info filled in) complete the list of CAMB settings.

    Arguments:
      info = Cobaya input from configuration().

    Returns:
      {option: value} of theory.camb without extra_args; a value JSON
      cannot store is written as its text (default=str), so the record
      write after a long --run never fails on it.
    """
    options = {}
    for key, value in info['theory']['camb'].items():
        if 'extra_args' != key:
            text = json.dumps(value, default=str)
            options[key] = json.loads(text)
    return options


def lcdm_example(probe, path=None):
    """Return the path of the LCDM example of one probe.

    Arguments:
      probe = 'shear' or '3x2pt'.
      path  = the --lcdm-example yaml; None selects the baseline copy
              test_yaml('mcmc/EXAMPLE_MCMC<n>.yaml') with n from LCDM_PROBES.

    Returns:
      Path of the yaml.
    """
    if path is not None:
        return Path(path).resolve()
    return test_yaml(f'mcmc/EXAMPLE_MCMC{LCDM_PROBES[probe]}.yaml')


def lcdm_twin_values(probe, info, path=None):
    """Return the fixed values that turn a w0wa point into its LCDM twin.

    The LCDM timing rows are the focused w0wa rows with every coordinate
    that the w0wa example samples and the LCDM example fixes set to the
    LCDM value (for the des_y3 examples w = -1 and w0pwa = -1, that is
    w0 = -1 and wa = 0). The names come from the two yamls, so another
    dark-energy model needs only its own LCDM example (--lcdm-example).

    Arguments:
      probe = 'shear' or '3x2pt'.
      info  = Cobaya input of the w0wa example (configuration()).
      path  = the --lcdm-example yaml, or None (lcdm_example()).

    Returns:
      {name: value} of the coordinates to fix.

    Raises:
      ValueError when the LCDM example fixes none of the w0wa sampled names.
    """
    (
        u,
        np,
        update_info,
        load,
        parameterization,
        prior,
    ) = dependencies()
    source = lcdm_example(probe, path)
    current = load(str(source))
    current.pop('sampler', None)
    current.pop('output', None)
    current = update_info(current)
    # Cobaya's sampled names of the w0wa example and fixed values of the
    # LCDM example (constant_params: {name: value})
    sampled = parameterization(info['params']).sampled_params()
    fixed = parameterization(current['params']).constant_params()
    twin = {}
    for name in sampled:
        if name in fixed:
            twin[name] = float(fixed[name])
    if not twin:
        raise ValueError(f'{source} fixes none of the sampled w0wa parameters '
                         f'{list(sampled)}; pass the LCDM example with --lcdm-example')
    return twin


def verify_lcdm_start(probe, path=None):
    """Check that the LCDM example still holds the first candidate's controls.

    The ladder starts at the LCDM example's CosmoLike controls
    (lcdm_start_controls, read from the example) and at LCDM_CAMB, written
    in this file. When the LCDM example (EXAMPLE_MCMC1 shear, EXAMPLE_MCMC2
    3x2pt) changes its CAMB settings, the ladder no longer starts where the
    LCDM examples run, so the script stops.

    Arguments:
      probe = 'shear' or '3x2pt'.
      path  = the --lcdm-example yaml, or None (lcdm_example()).

    Returns:
      {'source': yaml path, 'native': CosmoLike controls with lmax,
      'CAMB': LCDM_CAMB}, printed by --dry-run.

    Raises:
      ValueError naming the first control that differs.
    """
    (
        u,
        np,
        update_info,
        load,
        parameterization,
        prior,
    ) = dependencies()
    source = lcdm_example(probe, path)
    current = load(str(source))
    current.pop('sampler', None)
    current.pop('output', None)
    current = update_info(current)
    like = next(iter(current['likelihood'].values()))
    expected = lcdm_start_controls(probe, path)
    expected['lmax'] = 50000
    for key, value in expected.items():
        if like[key] != value:
            raise ValueError(f'{source}: LCDM {key} differs from its frozen starting control')
    for key, value in LCDM_CAMB.items():
        if current['theory']['camb']['extra_args'][key] != value:
            raise ValueError(f'{source}: LCDM CAMB {key} differs from its frozen control')
    return {'source': str(source), 'native': expected, 'CAMB': LCDM_CAMB}


def bank(probe, info):
    """Load the focused and broad points and prove they are the certified ones.

    The points are read from the Fisher reference folder, never drawn here.
    Before they are used, every input they depend on is checked: the
    certification of the Fisher reference, the hashes of the MCMC prior and
    physics, of the benchmark, Fisher matrix, covariance and convergence
    record, the Fisher center, the prior of every row, and the 95% radius
    of every focused row.

    Both banks are then drawn again from their fixed seeds and must come
    out identical, rejection counts included, so the stored files cannot
    differ from the documented procedure.

    Arguments:
      probe = 'shear' or '3x2pt'.
      info  = Cobaya input from configuration(); its params and prior blocks
              rebuild the MCMC prior.

    Returns:
      {'focused': 25 dicts {name: value}, 'broad': 25 dicts,
       'metadata': the reference.json contents}.

    Raises:
      ValueError naming the failed check; AssertionError when a redrawn
      bank differs from the stored rows.
    """
    (
        u,
        np,
        update_info,
        load,
        Parameterization,
        Prior,
    ) = dependencies()
    root = REFERENCE / probe
    metadata = json.loads((root / 'reference.json').read_text())
    from mcmc_w0wa_fisher import USABLE_QUALITIES, check_certification
    check_certification(reference=root, metadata=metadata)
    if metadata['quality'] not in USABLE_QUALITIES:
        raise ValueError(f'{root}: Fisher reference quality must be one of {USABLE_QUALITIES}')
    from mcmc_w0wa_fisher import mcmc_support_hash
    if mcmc_support_hash(probe) != metadata['mcmc_support_sha256']:
        raise ValueError('Matched MCMC priors or physics changed; rebuild Fisher reference')
    if digest(root / 'benchmark.yaml') != metadata['benchmark_sha256']:
        raise ValueError('Matched Fisher benchmark hash changed')
    prior = Prior(parameterization=Parameterization(info_params=info['params']),
                  info_prior=info.get('prior'))
    names = metadata['names']
    prior_names = list(prior.params)
    if set(names) != set(prior_names) or len(names) != len(prior_names):
        raise ValueError('Fisher names must contain every sampled MCMC name exactly once')
    prior_order = []
    for name in prior_names:
        prior_order.append(names.index(name))
    if not metadata['sampling_valid']:
        raise ValueError('Fisher sampling has not been certified')
    for filename, key in [('fisher.txt', 'fisher_sha256'),
                          ('bounded_covariance.txt', 'covariance_sha256')]:
        if digest(root / filename) != metadata[key]:
            raise ValueError(f'Matched reference bytes changed: {filename}')
    gate = root / 'fisher' / 'fom_accuracy.tsv'
    if digest(gate) != metadata['convergence_sha256']:
        raise ValueError('Fisher convergence record differs from its certification')
    bank_metadata = metadata['bank_metadata']
    if (25 != len(bank_metadata['proposal_indices']) or
        len(set(bank_metadata['proposal_indices'])) != 25):
        raise ValueError('Require 25 distinct accepted proposal indices')
    # the Fisher center must be the fiducial of the matched benchmark, its
    # evaluate override, at every Fisher name
    benchmark = load(str(root / 'benchmark.yaml'))
    override = benchmark['sampler']['evaluate']['override']
    for index, key in enumerate(names):
        value = override.get(key)
        if value != metadata['center'][index]:
            raise ValueError(f'Fisher center {key} must equal the benchmark value '
                             f'{value}')
    result = {}
    for label, filename, count in [('focused', 'focused_25_joint.txt', 25),
                                    ('broad', 'prior_25.txt', 25)]:
        path = root / filename
        table = np.loadtxt(path, ndmin=2, dtype=np.float64)
        header = path.read_text().splitlines()[0].lstrip('# ').split()
        if header != names or (count, len(names)) != table.shape:
            raise ValueError(f'{path}: require complete ordered names and {count} rows')
        if not np.isfinite(table).all() or count != len(np.unique(table, axis=0)):
            raise ValueError(f'{path}: rows must be finite and unique')
        for index, row in enumerate(table):
            if not np.isfinite(prior.logps(x=row[prior_order])).all():
                raise ValueError(f'{path}: row {index} violates the actual MCMC prior')
        if 'focused' == label:
            # Joint 95% test: with C = L L^T (Cholesky), z = L^-1 (x - center)
            # has unit covariance, so z^T z is the squared Fisher distance of
            # the row; it must not exceed the chi2 quantile of the 95% region.
            covariance = np.loadtxt(root / 'bounded_covariance.txt', ndmin=2)
            root_matrix = np.linalg.cholesky(covariance)
            offsets = table - np.asarray(metadata['center'])
            normalized = np.linalg.solve(root_matrix, offsets.T).T
            radii = np.sum(normalized * normalized, axis=1)
            from shared_test_units.common import FOCUSED_RADIUS_TOLERANCE
            outer = bank_metadata['joint_95_limit'] * (1 + FOCUSED_RADIUS_TOLERANCE)
            if np.any(radii > outer):
                raise ValueError('Focused bank contains a row outside joint Fisher 95%')
            # 13 rows inside the joint 68% region, 12 between 68% and 95%
            inner_rows = int(np.sum(
                radii <= bank_metadata['inner_limit'] * (1 + FOCUSED_RADIUS_TOLERANCE)))
            if (bank_metadata['inner_count'], bank_metadata['shell_count']) != (13, 12) \
                    or 13 != inner_rows:
                raise ValueError('Focused sample needs 13 inner and 12 shell rows')
            np.testing.assert_array_equal(table, bank_metadata['focused_rows'])
        result[label] = []
        for row in table:
            # dict(zip(...)) pairs the i-th name with the i-th value:
            # {name: value} for one point, the form Cobaya evaluates
            result[label].append(dict(zip(names, row.tolist())))
    # Fixed seeds per probe; the broad bank uses seed + 10000.
    seed = 314159 if 'shear' == probe else 271828
    if seed != bank_metadata['seed'] or seed + 10000 != bank_metadata['broad_seed']:
        raise ValueError('Point-bank seeds differ from the fixed probe seeds')
    # Broad bank replay: draw 25 prior points with the N-models generator and
    # compare them, in the Fisher name order, with the stored rows.
    from shared_test_units.common import draw_nmodels_prior_rows
    drawn_names, drawn = draw_nmodels_prior_rows(
        info=info, n_models=25, seed=seed + 10000)
    draw_order = []
    for name in names:
        draw_order.append(list(drawn_names).index(name))
    expected_broad = []
    for point in result['broad']:
        # the values of one point, listed in the Fisher name order
        expected_broad.append([point[name] for name in names])
    np.testing.assert_array_equal(drawn[:, draw_order], expected_broad)
    # Focused bank replay: redraw the focused points with the same function
    # and seed that wrote them (shared_test_units.common.draw_focused_rows:
    # 13 inside the joint 68% Fisher region, 12 between 68% and 95%). The
    # rows, their proposal indices and the rejection counts must all match.
    from shared_test_units.common import draw_focused_rows
    covariance = np.loadtxt(root / 'bounded_covariance.txt', ndmin=2)
    root_matrix = np.linalg.cholesky(covariance)

    def check_row(row):
        """Return '' when the row (Fisher name order) is inside the MCMC prior, else 'prior'.

        Arguments:
          row = 1D array of parameter values in the Fisher name order.

        Returns:
          '' (accepted) or 'prior', the rejection reason that
          draw_focused_rows counts.
        """
        if not np.isfinite(prior.logps(x=row[prior_order])).all():
            return 'prior'
        return ''

    drawn = draw_focused_rows(
        proposal={'kind': 'gaussian', 'center': metadata['center'],
                  'root': root_matrix, 'root_of': 'covariance'},
        check_row=check_row, seed=seed)
    # rows to FOCUSED_REPLAY_RTOL (BLAS builds round center + L g by
    # ~1e-14); the proposal indices and rejection counts stay exact
    from shared_test_units.common import FOCUSED_REPLAY_RTOL
    np.testing.assert_allclose(drawn['rows'], bank_metadata['focused_rows'],
                               rtol=FOCUSED_REPLAY_RTOL, atol=0)
    if (drawn['proposal_indices'] != bank_metadata['proposal_indices']
            or drawn['rejected'] != bank_metadata['rejected']):
        raise ValueError('Fisher proposal indices or rejection accounting differs')
    result['metadata'] = metadata
    return result


def provenance(probe, info, ladder, finer):
    """Fingerprint every file and setting that can change the numbers.

    The record lists the SHA-256 digest of every source file of the
    project, CosmoLike, Cobaya, CAMB and the des_y3 data, build products
    and caches excluded (BUILD_SUFFIXES, .git, build/, __pycache__).

    The project yamls go to a separate 'raw_sources' entry:
    computation_identity() drops it, so editing a yaml comment does not
    void the recorded times, while 'prior_physics_sha256' still catches a
    change of priors or physics. The candidate hashes and the thread counts
    complete the record.

    Arguments:
      probe  = 'shear' or '3x2pt'.
      info   = Cobaya input (not read; kept for the call signature).
      ladder = (name, setting) pairs from candidates().
      finer  = the finer reference setting.

    Returns:
      {'raw_sources': {path: digest}, 'files': {path: digest},
       'prior_physics_sha256', 'candidates', 'finer', 'omp_threads',
       'blas_threads'}, paths relative to COCOA.

    Raises:
      ValueError when a source folder is missing or holds no files.
    """
    from mcmc_w0wa_fisher import mcmc_support_hash
    paths = [SCRIPT, TESTS / 'cocoa_test_utils.py',
             TESTS / 'mcmc_w0wa_fisher.py']
    for root in [PROJECT / 'likelihood', PROJECT / 'interface', PROJECT / 'mcmc',
                 REFERENCE / probe,
                 COCOA / 'external_modules/code/cosmolike_core/shared_test_units',
                 COCOA / 'external_modules/code/cosmolike_core/cosmolike_notebook_utils',
                 COCOA / 'external_modules/code/cosmolike_core/cosmolike',
                 COCOA / 'external_modules/code/cosmolike_core/cfastpt',
                 COCOA / 'external_modules/code/cosmolike_core/theory',
                 COCOA / 'cobaya/cobaya',
                 COCOA / 'external_modules/code/CAMB',
                 COCOA / 'external_modules/data/des_y3']:
        if not root.exists():
            raise ValueError(f'Required provenance source missing: {root}')
        count = 0
        for path in sorted(root.rglob('*')):
            # Test the parts below the root, so the checkout's own folder
            # names (for example /scratch/build/cocoa) never matter.
            parts = path.relative_to(root).parts
            skip = ('.git' in parts or '__pycache__' in parts or 'build' in parts
                    or 'Releaselib' in parts or path.suffix in BUILD_SUFFIXES)
            for part in parts:
                if part.endswith('.egg-info'):
                    skip = True
            if path.is_file() and not skip:
                paths.append(path)
                count += 1
        if 0 == count:
            raise ValueError(f'Provenance source has no files: {root}')
    files = {}
    raw_sources = {}
    for path in paths:
        relative = str(path.relative_to(COCOA))
        if path.suffix in ('.yaml', '.yml') and PROJECT in path.parents:
            raw_sources[relative] = digest(path)
        else:
            files[relative] = digest(path)
    return {'raw_sources': raw_sources, 'files': files,
            'prior_physics_sha256': mcmc_support_hash(probe),
            'candidates': canonical(ladder), 'finer': canonical(finer),
            'omp_threads': int(os.environ['OMP_NUM_THREADS']), 'blas_threads': 1}


# Sources of the computation itself, relative to Cocoa: the compiled
# CosmoLike code and interface, the likelihood, Cobaya, CAMB and the data.
# A race condition or a cost lives here; the test scripts and their comments
# change neither, so editing them keeps the preflight and the timings valid.
COMPUTATION_ROOTS = ('projects/des_y3/likelihood/',
                     'projects/des_y3/interface/',
                     'external_modules/code/cosmolike_core/cosmolike/',
                     'external_modules/code/cosmolike_core/cfastpt/',
                     'external_modules/code/cosmolike_core/theory/',
                     'cobaya/cobaya/',
                     'external_modules/code/CAMB/',
                     'external_modules/data/des_y3/')
# The 3PCF sources inside the CosmoLike folder, left out of the identity.
THREE_POINT_ROOT = 'external_modules/code/cosmolike_core/cosmolike/3pcf/'


def computation_identity(record):
    """Return the part of a provenance record the computation depends on.

    Arguments:
      record = a provenance() record.

    Returns:
      a new dict with the digests of the files under COMPUTATION_ROOTS, the
      prior and physics hash and the candidate and finer settings. The test
      scripts, shared_test_units, the 3PCF sources, the point samples, the
      project yaml text and the thread counts are left out: the preflight
      and the recorded times are checked against this part only (a record
      keeps its thread counts; timing_problem compares the timing count).
    """
    files = {}
    for path in sorted(record['files']):
        # the three-point (3PCF) module computes no two-point data vector,
        # so its sources are left out (as in common.computation_sources_digest)
        if path.startswith(COMPUTATION_ROOTS) and not path.startswith(THREE_POINT_ROOT):
            files[path] = record['files'][path]
    return {'files': files,
            'prior_physics_sha256': record['prior_physics_sha256'],
            'candidates': record['candidates'],
            'finer': record['finer']}


# The (threads, places, binding) values already printed by this process:
# _check_worker_places prints them once per process, not once per model.
_reported_places = set()


def _check_worker_places(ci):
    """Check that the OpenMP threads of this rank have a core each (Linux only).

    OpenMP "places" are the sets of CPUs to which the runtime may bind its
    threads; with OMP_PLACES=cores each place is one core. When the MPI
    launcher binds a rank to fewer cores than OMP_NUM_THREADS, the threads
    share cores and every time measured on that rank is too long. The
    check runs on Linux only: macOS does not bind threads to cores.

    Arguments:
      ci = the compiled interface module (its __file__ is the .so).

    Returns:
      nothing. Prints the thread count, place count and binding once per
      process, on MPI rank 0 only. Returns at once on macOS, or when the
      OpenMP runtime has no omp_get_num_places (a function of OpenMP 4.5).

    Raises:
      RuntimeError when the threads are bound, OMP_PLACES=cores and there
      are fewer places than threads.
    """
    if not sys.platform.startswith('linux'):
        return
    from ctypes import CDLL

    # CDLL opens the interface library that Python already loaded (the
    # loader returns that same copy). Its omp_* symbols resolve to the
    # OpenMP runtime the library links, the one CosmoLike's loops use.
    runtime = CDLL(ci.__file__)
    expected = int(os.environ['OMP_NUM_THREADS'])
    if not hasattr(runtime, 'omp_get_num_places'):
        return
    places = runtime.omp_get_num_places()
    # 0 when the threads are not bound to places (omp_proc_bind_false),
    # else the binding policy (1 true, 2 primary, 3 close, 4 spread)
    bound = runtime.omp_get_proc_bind()
    # Every worker validates its own team. Report the normal count once.
    # Open MPI sets OMPI_COMM_WORLD_RANK in each rank's environment; a
    # process started without mpirun has no such variable and counts as 0.
    if not _reported_places and os.getenv('OMPI_COMM_WORLD_RANK', '0') == '0':
        print(f'MPI work for {Path(sys.argv[0]).name}: OpenMP threads {expected}, '
              f'places {places}, binding {bound}', flush=True)
        _reported_places.add((expected, places, bound))
    if bound and 0 < places < expected and 'cores' == os.getenv('OMP_PLACES'):
        raise RuntimeError(
            f'OpenMP has {places} places for {expected} threads. '
            'Check the MPI core binding and OMP_PLACES=cores before timing.')


# Name of the preflight method, written into every receipt entry. In this
# method only CosmoLike changes its thread count (CAMB always keeps the
# allocated team); an entry with another name came from another check,
# and receipt_problem asks to repeat --preflight.
PREFLIGHT_METHOD = 'cosmolike_threads_v1'


def worker(
    request,  # one setting, its ordered points and optional CosmoLike thread count
    output,  # path of the result archive
):
    """Evaluate one setting at a list of points in this process and save it.

    Each call builds a fresh Cobaya model for the setting on this MPI rank.
    The warm-up point runs first and is neither timed nor saved: the first
    evaluation of a model pays one-time set-up costs. The rows then run in
    order; each gets its data vector and its CosmoLike and CAMB times.

    Ordinary evaluation (no 'threads' key): model.logposterior(point,
    cached=False) ignores every stored result, so CAMB and CosmoLike run
    in full at every row.

    Preflight (a 'threads' key): Cobaya may reuse CAMB at a repeated
    cosmology, but the likelihood cache is emptied, so CosmoLike runs at
    every row with 'threads' OpenMP threads. The rows A, A, B, A test that
    a repeat and a revisit give the vector of A bit for bit; a single row A
    with one thread tests the thread count.

    Trials (a 'trials' key): other integration multipliers, evaluated at
    each row on the CAMB output of that row
    (shared_test_units.w0wa_jobs.integration_sweep); one archive per trial.

    Arguments:
      request = {'probe', 'setting', 'rows', 'warmup'} read from the JSON
                request file. Optional keys: 'threads', the CosmoLike team
                of a preflight check (CAMB keeps the full team), and
                'trials', a list of (archive path, {multiplier key: value}).
      output  = .npz file to write.

    Returns:
      nothing. Writes output with vectors (rows x N), precision (N x N),
      costs (rows x 2: CosmoLike and CAMB seconds), mask (N) and readback
      (JSON text: the controls read back from the running likelihood and
      from CAMB). N is the length of the full data vector; the precision
      (masked inverse covariance) is zero in the rows and columns of the
      masked entries.

    Raises:
      ValueError when a check fails (nonfinite prediction, readback or shape
      differs, wrong nonlinear model or N_eff, malformed preflight request);
      AssertionError when the mask changes between rows or a preflight
      vector differs; RuntimeError when the OpenMP or BLAS team differs.
    """
    # dependencies() returns (u, np, update_info, yaml_load_file,
    # Parameterization, Prior); the worker needs only the first two.
    loaded = dependencies()
    u = loaded[0]
    np = loaded[1]
    # _interface imports the compiled interface module (ci);
    # _masked_vector_fn returns read(), which returns the masked theory
    # vector of the last evaluation; _check_native_threads checks the
    # OpenMP team size and one thread per BLAS pool.
    from shared_test_units.projection_suites import (
        _interface, _masked_vector_fn, _check_native_threads)
    ci = _interface(u)
    _check_worker_places(ci)
    read = _masked_vector_fn(u, ci)
    # Step 1: the request. allocated_threads is the OpenMP team of this
    # rank; CAMB always runs with it.
    allocated_threads = int(os.environ['OMP_NUM_THREADS'])
    preflight_threads = request.get('threads')
    trials = request.get('trials', [])
    # trial archive path -> (vectors, times), filled row by row by
    # integration_sweep
    extra = {}
    if trials:
        from shared_test_units.w0wa_jobs import integration_sweep
        if preflight_threads is not None:
            raise ValueError('Thread checks require independent predictions.')
        for target, rule in trials:
            extra[target] = ([], [])
    # A preflight request is either the cache check (rows A, A, B, A with
    # the full team) or the thread check (row A with one thread); the
    # warm-up is A in both.
    if preflight_threads is not None:
        rows = request['rows']
        if 2 > allocated_threads or len(rows) not in (1, 4):
            raise ValueError('Preflight needs a team of at least two threads '
                             'and either four cache rows or one comparison row.')
        expected = 1 if 1 == len(rows) else allocated_threads
        if expected != preflight_threads or request['warmup'] != rows[0]:
            raise ValueError(f'Preflight needs {expected} CosmoLike threads '
                             'and the first focused point as warm-up.')
        if 4 == len(rows) and (rows[0] != rows[1] or rows[0] != rows[3]
                              or rows[2] == rows[0]):
            raise ValueError('Preflight requires the ordered points A, A, B, A.')
    # Step 2: the Cobaya input of the example with this setting's CosmoLike
    # controls and CAMB extra_args written over it.
    info, like_name = configuration(request['probe'])
    setting = request['setting']
    info['likelihood'][like_name].update(setting['likelihood'])
    info['theory']['camb']['extra_args'].update(setting['camb'])
    # One entry per row, in row order. Preflight only: native_maxima and
    # before_theory hold the OpenMP team size read during each call,
    # camb_counts the number of calls of each CAMB component.
    vectors = []
    costs = []
    native_maxima = []
    before_theory = []
    camb_counts = {}
    if preflight_threads is not None:
        # runtime.omp_get_max_threads() reads the team size of the OpenMP
        # runtime CosmoLike uses (see _check_worker_places for CDLL).
        from ctypes import CDLL
        runtime = CDLL(ci.__file__)
    # The model is a context manager: leaving the with block, also through
    # an exception, closes its likelihood and theory components.
    with u.make_model(info) as model:
        like = model.likelihood[like_name]
        # Cobaya runs CAMB as two theory components, 'camb' and
        # 'camb.transfers' (the transfer functions). The CAMB time of a
        # row is the sum of their timers (configuration() turns timing
        # on): timer.time_sum accumulates seconds, timer.n counts calls.
        camb_parts = []
        for name, component in model.theory.items():
            if 'camb' == name or name.startswith('camb.'):
                camb_parts.append(component)
        if not camb_parts:
            raise ValueError('CAMB timers missing')
        if preflight_threads is not None:
            # Cobaya can reuse CAMB at repeated cosmologies. Its likelihood
            # cache must stay empty so the repeat and revisit reach CosmoLike.
            # The likelihood's with_omp_threads wrapper reads
            # _cosmolike_omp_threads and sets that CosmoLike team before
            # every set_cosmo_related (likelihood/_cosmolike_prototype_base.py).
            like.set_cache_size(0)
            like._cosmolike_omp_threads = preflight_threads

        def predict(point):
            """Evaluate one point; in preflight, also capture its vector.

            Ordinary mode: cached=False recomputes every component; the
            caller reads the vector after its timers.

            Preflight mode: the full team is set before the call, so CAMB
            runs with allocated_threads; the likelihood's wrapper then
            switches CosmoLike to preflight_threads. The vector is read
            before the finally block gives the full team back to CAMB, and
            its chi2 must equal -2 log L of the same call.

            Arguments:
              point = {name: value} of the sampled parameters.

            Returns:
              (result, vector): Cobaya's LogPosterior (logpost, loglikes)
              and the masked theory vector (None in ordinary mode).
            """
            if preflight_threads is None:
                return model.logposterior(point, cached=False), None

            # Only the first visit to each cosmology should call CAMB.
            # The likelihood's wrapper sets its own team after CAMB finishes.
            ci.set_omp_threads(n=allocated_threads)
            try:
                # before_theory: the team the call starts with (CAMB's)
                _check_native_threads(ci=ci, expected=allocated_threads)
                before_theory.append(runtime.omp_get_max_threads())
                result = model.logposterior(point, cached=True)
                if not np.isfinite(result.logpost):
                    raise ValueError('Nonfinite preflight prediction')
                # native_maxima: the CosmoLike team, still set after the
                # call and after the vector read
                _check_native_threads(ci=ci, expected=preflight_threads)
                native_maxima.append(runtime.omp_get_max_threads())
                vector = np.array(read(), dtype=np.float64)
                _check_native_threads(ci=ci, expected=preflight_threads)
                native_maxima.append(runtime.omp_get_max_threads())
                # the vector read is the one the likelihood scored: its chi2
                # equals -2 log L (one likelihood, loglikes[0])
                np.testing.assert_allclose(
                    ci.compute_chi2(vector),
                    -2. * result.loglikes[0],
                    rtol=1.e-12,
                    atol=1.e-9,
                )
                return result, vector
            finally:
                # runs also after an exception: the rank gets its full team
                # back before anything else
                ci.set_omp_threads(n=allocated_threads)
                _check_native_threads(ci=ci, expected=allocated_threads)

        # Step 3: the warm-up (not timed, not saved), then the data set:
        # precision = masked inverse covariance (N x N), mask = 1 for a
        # kept entry and 0 for a cut one (N).
        warm, warm_vector = predict(request['warmup'])
        if not np.isfinite(warm.logpost):
            raise ValueError('Nonfinite warm-up prediction')
        _check_native_threads(ci=ci, expected=allocated_threads)
        precision = np.asarray(ci.get_inv_cov_masked())
        mask = np.asarray(ci.get_mask())
        if (mask.ndim != 1 or not np.isin(mask, [0, 1]).all()
                or precision.shape != (len(mask), len(mask))
                or not np.isfinite(precision).all()):
            raise ValueError('Runtime mask and retained precision shape disagree')
        # Readback: every listed control of the running likelihood must
        # equal the requested value, so the archive belongs to the setting
        # it is scored as.
        controls = ('accuracyboost', 'internal_accuracyboost', 'integration_accuracy',
                    'integration_accuracy_ss', 'integration_accuracy_gs',
                    'integration_accuracy_gg', 'lmax', 'kmax_boltzmann',
                    'pk_z_refinement', 'pk_k_refinement', 'fastpt_refinement',
                    'lensing_efficiency_refinement',
                    'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs',
                    'lmax_nonlimber', 'use_emulator', 'non_linear_emul', 'IA_model',
                    'data_file', 'path')
        for key in controls:
            value = setting['likelihood'][key]
            if getattr(like, key) != value:
                raise ValueError(f'Likelihood readback differs: {key}')
        # Grid readback: each refinable grid must hold the node count that
        # its controls require (the rules test_grid_refinements.py checks;
        # dyadic = the boost rounded up to a power of two, at most 16).
        boost = float(like.accuracyboost)
        dyadic = int(min(2**np.ceil(np.log2(max(1.0, boost))), 16))
        lensing_base = 256
        if boost > 1.0:
            lensing_nodes = (lensing_base - 1)*dyadic*int(
                like.lensing_efficiency_refinement) + 1
        else:
            lensing_nodes = (int(np.ceil(lensing_base*boost)) - 1)*int(
                like.lensing_efficiency_refinement) + 1
        fastpt_boost = int(boost - 1.0) if boost > 1.0 else 0
        expected_nodes = {
            'pk_z': 209*dyadic*int(like.pk_z_refinement) + 1,
            'pk_k': (int(1250 + 250*boost) - 1)*int(like.pk_k_refinement) + 1,
            'fastpt': (1100 + 200*fastpt_boost)*int(like.fastpt_refinement),
            'lensing_efficiency': lensing_nodes,
        }
        grid_nodes = {
            'pk_z': len(like.z_interp_2D),
            'pk_k': len(like.log10k_interp_2D),
            'fastpt': ci.get_fastpt_nodes(),
            'lensing_efficiency': ci.get_lensing_efficiency_nodes(),
        }
        if grid_nodes != expected_nodes:
            raise ValueError(f'Grid node readback {grid_nodes} differs from '
                             f'the controls that require {expected_nodes}')
        # CAMB's own result object of the last transfer computation; its
        # Params hold the values CAMB used. The effective kmax may exceed
        # the requested one (Cobaya raises it to the largest k a likelihood
        # asks for), so only a smaller kmax fails.
        _, transfer = model.theory['camb.transfers'].get_CAMB_transfers()
        params = transfer.Params
        if (params.Accuracy.AccuracyBoost != setting['camb']['AccuracyBoost'] or
            params.Transfer.k_per_logint != setting['camb']['k_per_logint'] or
            params.Transfer.kmax < setting['camb']['kmax']):
            raise ValueError('CAMB numerical readback differs')
        # Step 4: the rows in order. A row's CosmoLike time is the growth of
        # the likelihood timer's total across the call, its CAMB time the
        # growth of the CAMB timers (sum(... for ...) adds the totals of the
        # two components): pair = [CosmoLike, CAMB] seconds.
        for index, point in enumerate(request['rows']):
            native_before = like.timer.time_sum
            camb_before = sum(part.timer.time_sum for part in camb_parts)
            result, vector = predict(point)
            pair = [like.timer.time_sum - native_before,
                    sum(part.timer.time_sum for part in camb_parts) - camb_before]
            # Ordinary mode reads the vector here, outside the timed call.
            # In preflight the first row repeats the warm-up point A, so
            # its vector must equal the warm-up vector bit for bit.
            if preflight_threads is None:
                vector = np.asarray(read(), dtype=np.float64)
            elif 0 == index:
                np.testing.assert_array_equal(warm_vector, vector)
            if not np.isfinite(result.logpost) or not np.isfinite(vector).all():
                raise ValueError(f'Nonfinite prediction at exact row {index}: {point}')
            if not np.array_equal(precision, np.asarray(ci.get_inv_cov_masked())):
                raise ValueError('Survey precision changed across rows')
            if vector.shape != (len(mask),):
                raise ValueError('Runtime full vector shape differs from the mask')
            np.testing.assert_array_equal(mask, np.asarray(ci.get_mask()))
            vectors.append(vector.copy())
            costs.append(pair)
            # Trials: CosmoLike again at this row with each other rule, on
            # the same CAMB output; integration_sweep then restores the
            # original rule and checks that its vector comes back unchanged.
            if trials:
                integration_sweep(
                    ci=ci,
                    like=like,
                    read=read,
                    baseline=vectors[-1],
                    trials=trials,
                    extra=extra,
                    precision=precision,
                )
        # With trials, each CAMB component ran once per row plus the
        # warm-up: the trials reused CAMB and never called it.
        if trials:
            for component in camb_parts:
                if component.timer.n != len(request['rows']) + 1:
                    raise ValueError('Unexpected CAMB call count in integration scan.')
            np.testing.assert_array_equal(mask, ci.get_mask())
            np.testing.assert_array_equal(precision, ci.get_inv_cov_masked())
        # Preflight call counts for the receipt, warm-up included
        # (_validate_preflight_readback states the expected values).
        if preflight_threads is not None:
            native_count = like.timer.n
            for name, component in model.theory.items():
                if 'camb' == name or name.startswith('camb.'):
                    camb_counts[name] = component.timer.n
    # Step 5: the readback saved with the vectors: the CosmoLike controls,
    # the CAMB values read from CAMB itself and the OpenMP team. The run
    # must also use the physics the selection is made for: N_eff = 3.046
    # (setting['camb']['nnu']) and HMCode2020 (mead2020).
    readback = {'native': {}, 'CAMB': {
        'AccuracyBoost': params.Accuracy.AccuracyBoost,
        'k_per_logint': params.Transfer.k_per_logint,
        'effective_kmax': params.Transfer.kmax,
        'nnu': params.N_eff,
        'nonlinear_model': str(type(params.NonLinearModel)),
        'halofit_version': params.NonLinearModel.halofit_version},
        'omp_threads': int(os.environ['OMP_NUM_THREADS']),
        'grid_nodes': grid_nodes}
    if not np.isclose(params.N_eff, setting['camb']['nnu'], rtol=0, atol=1.e-12):
        raise ValueError('Runtime CAMB neutrino convention differs')
    if params.NonLinearModel.halofit_version != 'mead2020':
        raise ValueError('Runtime CAMB nonlinear route differs from HMCode2020')
    for key in controls:
        readback['native'][key] = getattr(like, key)
    if preflight_threads is not None:
        readback.update({
            'method': PREFLIGHT_METHOD,
            'allocated_threads': allocated_threads,
            'cosmolike_threads': preflight_threads,
            'native_maxima': native_maxima,
            'before_theory': before_theory,
            'native_calls': native_count,
            'camb_calls': camb_counts,
        })
        _validate_preflight_readback(
            readback=readback,
            cosmolike_threads=preflight_threads,
            allocated_threads=allocated_threads,
        )
    # One compressed .npz archive; the readback is stored as a JSON string
    # (a 0-d text array). Then one archive per trial: the same precision and
    # mask, the trial's vectors and times (CAMB time 0), and a readback with
    # the trial's multipliers and shared_camb = True.
    np.savez_compressed(output, vectors=vectors, precision=precision, costs=costs,
                        mask=mask, readback=json.dumps(readback))
    for target, rule in trials:
        other = deepcopy(readback)
        other['native'].update(rule)
        other['shared_camb'] = True
        predictions, times = extra[target]
        np.savez_compressed(
            target,
            vectors=predictions,
            precision=precision,
            costs=times,
            mask=mask,
            readback=json.dumps(other),
        )


def evaluate(probe, setting, rows, target, warmup=None, threads=None,
             read_result=True, run_model=worker, trials=None):
    """Build one model, run the ordered rows and optionally read the saved arrays.

    The request is written to <target>.json, and run_model receives it
    after a JSON round trip (json.dumps, then json.loads), so the worker
    sees exactly what the file holds. The last row warms up the model
    unless warmup is given. MPI batches (evaluate_all) call this with
    read_result=False and read the archives once all ranks finish.

    Arguments:
      probe       = 'shear' or '3x2pt'.
      setting     = {'likelihood': dict, 'camb': dict} of one candidate.
      rows        = ordered list of points {name: value}.
      target      = .npz path of the result (a Path).
      warmup      = untimed first point; None selects rows[-1].
      threads     = CosmoLike team of a preflight check; None for an
                    ordinary evaluation.
      trials      = list of (archive path, {multiplier key: value}): other
                    quadrature rules sharing this setting's CAMB output;
                    None for none.

      read_result = True reads the archive back and returns it.
      run_model   = the function that evaluates the request (worker; a unit
                    test passes a recorder).

    Returns:
      {array name: numpy array} of the archive when read_result is True,
      else None.

    Side effects:
      writes <target>.json and, through run_model, target.
    """
    if warmup is None:
        warmup = rows[-1]
    request = {'probe': probe, 'setting': setting,
               'rows': rows, 'warmup': warmup}
    if threads is not None:
        request['threads'] = threads
    # an absolute path, still valid after the chdir below
    target = target.resolve()
    if trials:
        request['trials'] = trials
    # The worker receives the request after a JSON round trip, exactly as
    # the .json file holds it (a tuple, for example, arrives as a list).
    payload = json.dumps(request)
    target.with_suffix('.json').write_text(payload)
    # chdir(COCOA) makes Cocoa/ the working folder inside the with block
    # (the yamls give their data paths relative to it) and restores the
    # previous folder at its end.
    from contextlib import chdir
    with chdir(COCOA):
        run_model(json.loads(payload), target)
    if read_result:
        import numpy as np
        # allow_pickle=False reads plain arrays only; the dict comprehension
        # copies every array out before the with block closes the file
        with np.load(target, allow_pickle=False) as saved:
            return {key: saved[key] for key in saved.files}


def test_evaluate_worker_environment(tmp_path):
    """Every job stays on its rank and passes only its CosmoLike thread count.

    evaluate() calls a recording function in place of worker() three times
    (ordinary, one-thread comparison, ordinary). Each call must run in
    Cocoa/ with the environment unchanged and receive the request that its
    JSON file holds; the working folder and the environment must be
    restored afterwards.

    Arguments:
      tmp_path = pytest fixture: a fresh empty folder for this test.
    """
    original = os.environ.copy()
    original_cwd = Path.cwd()
    calls = []

    def direct(request, target):
        """Record one worker request and check its folder and environment.

        Arguments:
          request = the request dict that evaluate() passes to run_model.
          target  = the .npz path that evaluate() passes.
        """
        assert Path.cwd() == COCOA
        assert os.environ == original
        assert json.loads(target.with_suffix('.json').read_text()) == request
        calls.append((target.name, request.get('threads'), request['warmup']))

    for threads, name in ((None, 'first'), (1, 'comparison'), (None, 'last')):
        evaluate(
            probe='shear', setting={}, rows=[{'x': 1}],
            target=tmp_path / f'{name}.npz',
            threads=threads,
            run_model=direct,
            read_result=False,
        )
    assert calls == [('first.npz', None, {'x': 1}),
                     ('comparison.npz', 1, {'x': 1}),
                     ('last.npz', None, {'x': 1})]
    assert os.environ == original
    assert Path.cwd() == original_cwd


def evaluate_all(jobs, mpi_comm=None, root_only=False, owners=None):
    """Run evaluate() for every job, split over MPI ranks, and read all results.

    Each rank runs the jobs it owns, one after another, and writes one
    archive per job. The ranks then exchange their outcomes with allgather,
    a collective call: every rank sends one value and receives the list of
    the values of all ranks.

    A collective call returns only when every rank has reached it. So a
    failing job is caught and reported, never raised at once: a rank that
    left early would never reach the call, and the other ranks would wait
    for it forever.

    A failed speculative job (a broad evaluation started before the
    selection knows whether it needs that setting) is deferred: its
    result is {'deferred_error': message}, which w0wa_jobs.prediction()
    raises only if the selection asks for the setting. Any other failure
    stops the batch on all ranks.

    Rank 0 then reads the archives in request order, and bcast (broadcast)
    sends its outcome to every rank.

    Arguments:
      jobs      = keyword arguments of evaluate(), one dict per evaluation;
                  each names its own output file. An optional 'speculative'
                  key marks a deferrable job.
      mpi_comm  = MPI communicator, or None for serial execution.
      root_only = True returns the results on rank 0 only (None on the
                  others), so the large arrays are not sent to every rank.
      owners    = rank of each job, or None for round-robin assignment.

    Returns:
      list of evaluate() results in job order (dicts of arrays, or
      {'deferred_error': text}); None on ranks other than 0 when root_only.

    Raises:
      ValueError when owners does not give one valid rank per job;
      RuntimeError on every rank when a required evaluation or a read fails.
    """
    import time
    import numpy as np
    rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
    size = 1 if mpi_comm is None else mpi_comm.Get_size()
    # round robin: job i goes to rank i mod size
    if owners is None:
        owners = [index % size for index in range(len(jobs))]
    if len(owners) != len(jobs) or any(not 0 <= owner < size for owner in owners):
        raise ValueError('Each evaluation job needs one owner within the MPI communicator.')
    # time.monotonic() is a wall clock that never jumps when the system
    # clock is reset. rows counts the rows this rank evaluates; problem
    # keeps the first failure of a required job; deferred maps the target
    # of a failed speculative job to its message.
    start = time.monotonic()
    rows = 0
    problem = None
    from shared_test_units.w0wa_jobs import worker_jobs
    deferred = {}
    # worker_jobs yields the jobs this rank owns; jobs that share one CAMB
    # output (an 'integration_group') arrive as one job with 'trials'.
    for job in worker_jobs(jobs=jobs, owners=owners, rank=rank):
        speculative = job.pop('speculative', False)
        try:
            began = time.monotonic()
            # CPU seconds of the whole process, all threads together:
            # CPU/wall near the thread count means the team was busy
            cpu_start = time.process_time()
            evaluate(**job, read_result=False)
            trial_count = 1 + len(job.get('trials', []))
            rows += trial_count * len(job['rows'])
            elapsed = time.monotonic() - began
            usage = ''
            if elapsed > 0:
                usage = f", CPU/wall {(time.process_time() - cpu_start) / elapsed:.2f}"
            if trial_count > 1:
                usage += f", {trial_count} rules per CAMB prediction"
            print(f"MPI work for {job['probe']}/{job['target'].stem} on rank {rank}: "
                  f"{len(job['rows'])} rows in {elapsed:.2f} s{usage}", flush=True)
        except Exception as failure:
            # Catch every error: this rank must still reach the allgather
            # below, or the other ranks would wait for it forever.
            message = f'{job["target"].name}: {failure}'
            if speculative:
                deferred[job['target']] = message
                print(f'Deferred broad evaluation error: {message}', flush=True)
                continue
            problem = message
            break
    # Stop the clock before the first collective, not after the slowest rank.
    timing = (rows, round(time.monotonic() - start, 2))
    # allgather: every rank sends its (problem, timing, deferred) and
    # receives the list of the values of all ranks, in rank order.
    if mpi_comm is not None:
        reports = mpi_comm.allgather((problem, timing, deferred))
        if 0 == rank:
            timings = [item[1] for item in reports]
            print(f'MPI work for {jobs[0]["target"].stem if jobs else "empty batch"} '
                  f'(rows, seconds) by rank: {timings}', flush=True)
        for _, _, failures in reports:
            deferred.update(failures)
        errors = [item[0] for item in reports if item[0] is not None]
        if errors:
            raise RuntimeError('; '.join(errors))
    elif problem is not None:
        raise RuntimeError(problem)

    # Rank 0 reads every archive in request order; a deferred job gives
    # {'deferred_error': message} in its place.
    results = []
    if 0 == rank:
        # probe -> the first precision matrix read for it
        precisions = {}
        try:
            for job in jobs:
                if job['target'] in deferred:
                    results.append({'deferred_error': deferred[job['target']]})
                    continue
                with np.load(job['target'], allow_pickle=False) as saved:
                    result = {key: saved[key] for key in saved.files}
                # Retain one copy of a common precision without hiding a mismatch.
                # setdefault stores the first precision of each probe and
                # returns it; an equal later one is replaced by that same
                # array object, so the N x N matrix is held once in memory.
                # A different one stays, and distances() refuses the pair.
                first = precisions.setdefault(job['probe'], result['precision'])
                if np.array_equal(first, result['precision']):
                    result['precision'] = first
                results.append(result)
        except Exception as failure:
            problem = f'Cannot read {job["target"]}: {failure}'
    # bcast sends the value of rank 0 to every rank, so a read failure on
    # rank 0 stops all ranks together.
    if mpi_comm is not None:
        problem = mpi_comm.bcast(problem, root=0)
    if problem is not None:
        raise RuntimeError(problem)
    if root_only:
        return results if 0 == rank else None
    if mpi_comm is not None:
        return mpi_comm.bcast(results, root=0)
    return results


def _row_cost(job):
    """Estimate the relative work of one evaluation, for MPI placement only.

    The weights only balance the load of the ranks; they never enter a
    score or a selection, so a rough fixed estimate is enough (a poor
    weight only leaves some ranks idle for longer).

    One ordinary evaluation costs about 1. The raised CAMB settings
    (AccuracyBoost 2 or 3) dominate where present; with CAMB at the MCMC
    setting the cost grows with the radial nodes of the projection
    integrals (accuracyboost times the node counts of the integration
    setting) and, for 3x2pt, with the non-Limber cap lmax_nonlimber.

    Arguments:
      job = evaluate() keyword dict; reads job['probe'] and the controls of
            job['setting'].

    Returns:
      the work of one row relative to one ordinary evaluation (float > 0).
    """
    controls = job['setting']['likelihood']
    camb = job['setting']['camb']
    # Relative to one ordinary evaluation. The high reference asks CAMB
    # for a wider k range than the trial changing only its sampling.
    if 3 <= camb['AccuracyBoost']:
        return 45.
    if 2 <= camb['AccuracyBoost']:
        if 40 <= controls['kmax_boltzmann']:
            return 14.
        return 7.

    # With CAMB fixed, longer radial sums dominate the high-level rows.
    suites = native_helpers()
    # (level, m_ss, m_gs, m_gg) of this job: the generator inside tuple()
    # reads one control per key of NATIVE_KEYS
    setting = tuple(controls[key] for key in suites.NATIVE_KEYS)
    boost = controls['accuracyboost']
    # Count panels as well as per-panel nodes. The longer non-Limber
    # sum magnifies the cost of the most accurate galaxy quadratures.
    # galaxy, shear = Gauss-Legendre node counts of the galaxy rules (gs
    # plus gg) and of the shear rule, each divided below by the count of
    # the finest level ([-1]). The weights 0.14, 0.6 and 0.8 are fixed
    # rough ratios: they only decide which rank gets which job.
    galaxy, shear = suites._native_node_counts(setting=setting)
    work = 1. + 0.14 * boost * shear / suites.NATIVE_SHEAR_NODES[-1]
    if '3x2pt' == job['probe']:
        nodes = suites.NATIVE_GGL_NODES[-1] + suites.NATIVE_CLUSTERING_NODES[-1]
        radial = 0.6 + 0.8 * controls['lmax_nonlimber'] / 800
        work += radial * boost * galaxy / nodes
    return work


def evaluate_all_rows(jobs, mpi_comm=None, root_only=False):
    """Distribute ordered accuracy rows with one original warm-up per group.

    evaluate_row_jobs (shared_test_units.row_evaluations) splits the rows
    of a job into strided groups when ranks would otherwise sit idle; each
    group starts with the job's own warm-up point (its warmup, else its
    last row). The groups are placed by the fixed weights of _row_cost,
    and rank 0 puts the rows back in their original order.

    Arguments:
      jobs      = evaluate() keyword dicts, each with ordered rows and its
                  own target.
      mpi_comm  = MPI communicator, or None.
      root_only = True returns the results on rank 0 only; only rank 0
                  needs the large CosmoLike postprocessing batch.

    Returns:
      list of evaluate() results in job order; None on the other ranks
      when root_only.
    """
    from shared_test_units.row_evaluations import evaluate_row_jobs
    return evaluate_row_jobs(
        jobs=jobs,
        mpi_comm=mpi_comm,
        run_jobs=evaluate_all,
        costs=[_row_cost(job) for job in jobs],
        root_only=root_only,
    )


def distances(candidate, reference):
    """Return the prediction distance delta chi2 of a candidate at every row.

    delta chi2_i = r_i^T C^-1 r_i with r_i = candidate vector minus reference
    vector at row i and C^-1 the retained precision matrix (the full matrix,
    not its diagonal). Both evaluations must use the same mask and
    precision, or the comparison would mix different data sets.

    Arguments:
      candidate = evaluate() result of the candidate.
      reference = evaluate() result of the reference, same rows.

    Returns:
      1-D float array, one delta chi2 per row.

    Raises:
      ValueError when masks, precisions or shapes differ, or a distance is
      nonfinite or negative.
    """
    import numpy as np
    if not np.array_equal(candidate['mask'], reference['mask']):
        raise ValueError('Candidate and reference retained masks differ')
    if not np.array_equal(candidate['precision'], reference['precision']):
        raise ValueError('Candidate and reference precision differ')
    if candidate['vectors'].shape != reference['vectors'].shape:
        raise ValueError('Candidate and reference vector shapes differ')
    residual = candidate['vectors'] - reference['vectors']
    precision = reference['precision']
    if residual.ndim != 2 or precision.shape != (residual.shape[1],)*2:
        raise ValueError('Prediction vector or precision shape differs')
    # einsum computes, for every row i, sum_jk residual[i,j] P[j,k] residual[i,k]
    scores = np.einsum('ij,jk,ik->i', residual, precision, residual)
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Prediction distances must be finite and nonnegative')
    return scores


# The references of --run, as (label, points): the stability reference
# "high" and the scoring reference "finer" at the focused points, and
# "finer" at the broad points (it scores the broad rows and the
# postprocessing walk). The label names the store entry and the file of a
# new evaluation (<label>.npz in the output folder).
REFERENCE_JOBS = (
    ('high', 'focused'),
    ('finer', 'focused'),
    ('broad_finer', 'broad'),
)


def stored_references(probe, like, ladder, finer, points, store):
    """Look up the three references of --run in the project's reference store.

    The key of each reference (shared_test_units.reference_store) is the
    likelihood name with the label, the full setting (the resolved
    likelihood block and CAMB extra_args of candidates()), the points and
    the computation identity: the source files of the computation and the
    prior and physics hash of the example (provenance_support).

    The candidate ladder and the thread count are not part of the key, so
    a change of the LCDM default that changes the ladder keeps the
    references.

    Arguments:
      probe  = 'shear' or '3x2pt'.
      like   = likelihood name, from configuration().
      ladder = (name, setting) pairs from candidates(); the last is "high".
      finer  = the finer reference setting.
      points = {'focused': rows, 'broad': rows} from bank().
      store  = the store context (reference_store.open_store).

    Returns:
      {label: {'key', 'entry', 'setting', 'rows'}} for the labels of
      REFERENCE_JOBS; 'entry' is the stored entry or None (compute it).
    """
    from shared_test_units import reference_store
    physics = provenance_support(probe)
    settings = {'high': ladder[-1][1], 'finer': finer, 'broad_finer': finer}
    references = {}
    for label, rows in REFERENCE_JOBS:
        key = reference_store.reference_key(
            context=store,
            name=f'test_w0wa_accuracy/{probe}/{like}/{label}',
            setting=settings[label],
            points=points[rows],
            physics_sha256=physics,
        )
        entry = reference_store.lookup(context=store, key=key)
        references[label] = {'key': key, 'entry': entry, 'setting': settings[label],
                             'rows': rows}
    return references


def reused_reference(probe, like, label, setting, rows, old_rows, store, work,
                     mpi_comm=None, root=True):
    """Return a broad reference from the rows an older bank shares, plus the new rows.

    With --reuse-rows-from, a broad bank in which some rows were replaced
    takes the stored reference vectors of its kept rows from the entry of
    the old bank. Steps:
      1. evaluate the rows the old bank does not hold, split over the
         ranks; their result gives the precision and mask of this run;
      2. reference_store.reuse_rows looks up the old entry and returns its
         vectors of the kept rows (an entry computed with other sources is
         first checked by computing one old row again, evaluate_old_row);
      3. without a usable entry, evaluate the kept rows too; with one,
         require its precision digest and mask to equal those of step 1;
      4. merge the vectors in the row order of this bank.

    Arguments:
      probe, like    = as in stored_references.
      label          = the reference label ('broad_finer', 'post_reference',
                       ...).
      setting        = the reference setting.
      rows           = the broad points of this run.
      old_rows       = the broad points of the old bank.
      store          = the store context.
      work           = folder of the evaluation files.
      mpi_comm, root = as in evaluate_all.

    Returns:
      {'vectors', 'precision', 'mask'} as evaluate() returns them.

    Raises:
      ValueError when the new rows give another precision or mask than the
      stored entry.
    """
    import numpy as np
    from shared_test_units import reference_store
    rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
    size = 1 if mpi_comm is None else mpi_comm.Get_size()

    def evaluate_rows(indices, tag):
        """Evaluate the given rows, split over the MPI ranks.

        Arguments:
          indices = indices into rows of the points to evaluate.
          tag     = text in the archive names: 'new_rows' or 'kept_rows'.

        Returns:
          ({row index: data vector}, the first job's evaluate() result,
          which carries the precision matrix and the mask).
        """
        jobs = []
        chunks = []
        for part in range(size):
            # indices[part::size] takes every size-th entry from position
            # part: the rows are dealt round robin, one job per rank
            chunk = indices[part::size]
            if chunk:
                chunks.append(chunk)
                jobs.append({'probe': probe, 'setting': setting,
                             'rows': [rows[index] for index in chunk],
                             'target': work / f'{label}_{tag}_{part}.npz'})
        measured = evaluate_all(jobs, mpi_comm)
        # zip pairs each chunk with its result; position is the place of
        # a row inside its job
        vectors = {}
        for chunk, result in zip(chunks, measured):
            for position, index in enumerate(chunk):
                vectors[index] = result['vectors'][position]
        return vectors, measured[0]

    # Step 1: the rows of this bank that the old bank does not hold (the
    # points are compared as {name: value} dicts)
    missing = []
    for index, point in enumerate(rows):
        if dict(point) not in [dict(old) for old in old_rows]:
            missing.append(index)
    vectors, first = evaluate_rows(missing, 'new_rows')

    def evaluate_old_row(row):
        """Return the reference vector at one old point (each rank writes its own file).

        reuse_rows runs on every rank, so every rank may call this.

        Arguments:
          row = index of the point in old_rows.

        Returns:
          the data vector of that point (1D array).
        """
        result = evaluate(probe, setting, [old_rows[row]],
                          work / f'{label}_check_rank{rank}.npz')
        return result['vectors'][0]

    # Step 2: the key the reference had at the old points (same name,
    # setting and physics as in this run)
    old_key = reference_store.reference_key(
        context=store, name=f'test_w0wa_accuracy/{probe}/{like}/{label}',
        setting=setting, points=old_rows, physics_sha256=provenance_support(probe))
    reused = reference_store.reuse_rows(
        context=store, old_key=old_key, old_points=old_rows, new_points=rows,
        precision=first['precision'], evaluate_row=evaluate_old_row, write=root)
    if root:
        count = 0 if reused is None else len(reused['rows'])
        print(f'reference {label}: {len(missing)} new rows evaluated, {count} rows '
              f'reused from the old bank ({old_key["reason"]})', flush=True)
    # Step 3: no usable old entry: evaluate the kept rows too. Else the old
    # entry must belong to the same data: its precision digest and its mask
    # (stored as int8) must equal those of step 1.
    if reused is None:
        kept = [index for index in range(len(rows)) if index not in vectors]
        if kept:
            more, _ = evaluate_rows(kept, 'kept_rows')
            vectors.update(more)
    else:
        if (reference_store.precision_digest(precision=first['precision'])
                != reused['precision_sha256']
                or not np.array_equal(np.asarray(first['mask']).astype('int8'),
                                      reused['mask'])):
            raise ValueError(f'{label}: {reused["file"]} belongs to other data')
        vectors.update(reused['rows'])
    # Step 4: one array (rows, N) in the row order of this bank
    merged = np.array([vectors[index] for index in range(len(rows))])
    return {'vectors': merged, 'precision': first['precision'], 'mask': first['mask']}


def reference_result(reference, measured, anchor, store, root):
    """Return one reference as an evaluate() result, from the store or measured.

    A stored reference has no precision and mask of its own: it takes those
    of a candidate measured in the same run (anchor), after
    reference_store.check_entry has compared the stored precision digest,
    mask and row count with them. A measured reference is written into the
    store by rank 0.

    Arguments:
      reference = one value of stored_references().
      measured  = the evaluate() result of the reference, or None when it is
                  stored.
      anchor    = an evaluate() result of a candidate at the same rows.
      store     = the store context.
      root      = True on MPI rank 0 (the only rank that writes).

    Returns:
      {'vectors', 'precision', 'mask'} as distances() reads them.

    Raises:
      ValueError from reference_store.check_entry when the stored entry
      does not belong to this run's data.
    """
    from shared_test_units import reference_store
    entry = reference['entry']
    if entry is not None:
        # An entry found in an earlier successful test run ('previous', set
        # by w0wa_jobs.previous_references) is checked and copied into this
        # run's store by rank 0; any other stored entry is only checked.
        if reference.get('previous') and root:
            reference_store.save_previous_entry(
                context=store,
                key=reference['key'],
                entry=entry,
                precision=anchor['precision'],
                mask=anchor['mask'],
                count=len(anchor['vectors']),
            )
        else:
            reference_store.check_entry(
                entry=entry,
                precision=anchor['precision'],
                mask=anchor['mask'],
                count=len(anchor['vectors']),
            )
        return {'vectors': entry['vectors'], 'precision': anchor['precision'],
                'mask': anchor['mask']}
    if root:
        reference_store.save(
            context=store,
            key=reference['key'],
            vectors=measured['vectors'],
            precision=measured['precision'],
            mask=measured['mask'],
        )
    return measured


def preflight_jobs(probe, ladder, finer, points, output):
    """Build the two independent jobs for each setting of this probe.

    For every ladder setting and for finer:
      - the cache job evaluates the focused points A, A, B, A (A = the
        first focused point, B = the second) with the full team as the
        CosmoLike team: the repeat and the revisit must give the vector of
        A bit for bit, and B must differ;
      - the thread job evaluates A once with a CosmoLike team of one
        thread: its vector must equal the first vector of the cache job.
    The four calls of the cache check stay together in one job, so one
    model on one worker sees the whole sequence.

    Arguments:
      probe  = 'shear' or '3x2pt'.
      ladder = (name, setting) pairs from candidates().
      finer  = the finer reference setting.
      points = bank() result; its first two focused points are used.
      output = folder of the job files (created when missing).

    Returns:
      (jobs, other_threads): the evaluate() keyword dicts, two per setting
      (<name>.npz, then <name>_other_threads.npz), and the CosmoLike team
      of the thread jobs (1).

    Raises:
      ValueError when OMP_NUM_THREADS is below 2 (the check needs two
      different team sizes).
    """
    allocated_threads = int(os.environ['OMP_NUM_THREADS'])
    if 2 > allocated_threads:
        raise ValueError('Preflight needs OMP_NUM_THREADS at least 2 to compare '
                         'distinct CosmoLike teams; increase the MPI allocation')
    output.mkdir(parents=True, exist_ok=True)
    # No job sets 'warmup': evaluate() then warms up with the last row,
    # which is A in both jobs, as worker() requires.
    first = points['focused'][0]
    sequence = [first, first, points['focused'][1], first]
    other_threads = 1
    settings = ladder + [('finer', finer)]
    # Keep both complete sequences. Their names identify the results.
    jobs = []
    for name, setting in settings:
        cache_job = {'probe': probe, 'setting': setting, 'rows': sequence,
                     'target': output / (name + '.npz'),
                     'threads': allocated_threads}
        thread_job = {'probe': probe, 'setting': setting, 'rows': [first],
                      'target': output / (name + '_other_threads.npz'),
                      'threads': other_threads}
        jobs.append(cache_job)
        jobs.append(thread_job)
    return jobs, other_threads


def _validate_preflight_readback(
    readback,  # measured counts from this independent model
    cosmolike_threads,  # one for the comparison or the allocated count
    allocated_threads,  # OpenMP threads available to CAMB
):
    """Require actual evaluations of A, A, A, B, A or A, A including warm-up.

    The counts include the warm-up. A cache job (CosmoLike team =
    allocated_threads) sees A (warm-up), A, A, B, A: five CosmoLike calls
    and two CAMB calls, since Cobaya reuses CAMB at the repeated A. A
    thread job (team 1) sees A (warm-up), A: two CosmoLike calls and one
    CAMB call.

    Every call must start with the full team (before_theory, the team CAMB
    gets) and run CosmoLike with the requested team (two readings per call
    in native_maxima).

    Arguments:
      readback          = the readback dict of one preflight archive.
      cosmolike_threads = CosmoLike team of that job: 1, or allocated_threads.
      allocated_threads = OpenMP threads of the rank (the team of CAMB), >= 2.

    Returns:
      nothing when every count matches.

    Raises:
      ValueError naming the first count that differs.
    """
    if not isinstance(allocated_threads, int) or 2 > allocated_threads:
        raise ValueError('Preflight requires at least two allocated threads')
    native_calls = 2 if 1 == cosmolike_threads else 5
    camb_calls = 1 if 1 == cosmolike_threads else 2
    if readback.get('before_theory') != [allocated_threads] * native_calls:
        raise ValueError('Preflight did not restore the allocated OpenMP team')
    if readback.get('method') != PREFLIGHT_METHOD:
        raise ValueError('Preflight readback method differs')
    if (readback.get('allocated_threads') != allocated_threads or
            readback.get('omp_threads') != allocated_threads or
            readback.get('cosmolike_threads') != cosmolike_threads):
        raise ValueError('Preflight allocated or CosmoLike thread readback differs')
    maxima = readback.get('native_maxima')
    if (not isinstance(maxima, list) or len(maxima) != 2 * native_calls or
            any(value != cosmolike_threads for value in maxima)):
        raise ValueError('Preflight native team readback differs')
    if readback.get('native_calls') != native_calls:
        raise ValueError('Preflight CosmoLike call count differs')
    nodes = readback.get('grid_nodes')
    if (not isinstance(nodes, dict) or
            set(nodes) != {'pk_z', 'pk_k', 'fastpt', 'lensing_efficiency'} or
            any(not isinstance(value, int) or value < 2 for value in nodes.values())):
        raise ValueError('Preflight grid node readback is incomplete')
    counts = readback.get('camb_calls')
    if (not isinstance(counts, dict) or
            set(counts) != {'camb', 'camb.transfers'} or
            any(value != camb_calls for value in counts.values())):
        raise ValueError('Preflight CAMB component call counts differ')


def preflight_results(settings, jobs, measured, other_threads):
    """Check the repeat, revisit and other-thread predictions for one probe.

    For every setting: B differs from A; the repeat (row 1) and the
    revisit (row 3) equal row 0 bit for bit; the one-thread vector equals
    row 0; the precision and the mask agree between the two jobs and
    across settings; both readbacks pass _validate_preflight_readback.

    Arguments:
      settings      = (name, setting) pairs: the ladder, then ('finer', finer).
      jobs          = the preflight_jobs() list of this probe.
      measured      = the evaluate() results of jobs, in the same order.
      other_threads = CosmoLike team of the thread jobs (1).

    Returns:
      {name: receipt entry}: settings hash, method, both readbacks, mask
      hash, vector shape and the two bitwise verdicts (True: a failed check
      raises before).

    Raises:
      ValueError or AssertionError at the first failed check.
    """
    import numpy as np

    # file name -> result, so each check finds its job whatever the order
    results = {}
    for index in range(len(jobs)):
        results[jobs[index]['target'].name] = measured[index]
    baseline = None
    records = {}
    for name, setting in settings:
        result = results[name + '.npz']
        other = results[name + '_other_threads.npz']
        if np.array_equal(result['vectors'][0], result['vectors'][2]):
            raise ValueError(f'{name}: changed point B produced the same vector as A')
        # check 1: the repeat (row 1) and the revisit (row 3) equal row 0
        for row in (1, 3):
            np.testing.assert_array_equal(result['vectors'][0], result['vectors'][row])
        # check 2: the other thread count gives the same first vector
        np.testing.assert_array_equal(result['vectors'][:1], other['vectors'])
        np.testing.assert_array_equal(result['precision'], other['precision'])
        np.testing.assert_array_equal(result['mask'], other['mask'])
        # every setting shares the data mask and the precision matrix
        if baseline is not None:
            np.testing.assert_array_equal(result['precision'], baseline['precision'])
            np.testing.assert_array_equal(result['mask'], baseline['mask'])
        baseline = result
        readback = json.loads(str(result['readback']))
        other_readback = json.loads(str(other['readback']))
        allocated = readback.get('allocated_threads')
        if not isinstance(allocated, int) or 2 > allocated:
            raise ValueError(f'{name}: invalid allocated thread readback')
        _validate_preflight_readback(
            readback=readback,
            cosmolike_threads=allocated,
            allocated_threads=allocated,
        )
        _validate_preflight_readback(
            readback=other_readback,
            cosmolike_threads=other_threads,
            allocated_threads=allocated,
        )
        records[name] = {'settings_sha256': canonical(setting),
                         'method': PREFLIGHT_METHOD,
                         'readback': readback,
                         'other_readback': other_readback,
                         'mask_sha256': canonical(result['mask'].tolist()),
                         'vector_shape': list(result['vectors'].shape),
                         'repeat_change_revisit_bitwise': True,
                         'cross_thread_bitwise': True,
                         'other_threads': other_threads}
    return records


def run_preflight(args, mpi_comm):
    """Schedule both probes together without splitting a cache sequence.

    Each probe keeps its own input bank, controls and receipt. The jobs of
    both probes share one MPI batch, placed by fixed weights. Only rank
    zero reads the output arrays, verifies them and writes the receipts.

    Arguments:
      args     = parsed options; reads probe, lcdm_example, work and output.
      mpi_comm = MPI communicator, or None.

    Returns:
      nothing.

    Side effects:
      writes the job files under <work>/<probe>/preflight/ and, on rank 0,
      <output>/<probe>/preflight/runtime_preflight.json.
    """
    probes = tuple(PROBES) if args.probe == 'both' else (args.probe,)
    if mpi_comm is None or 0 == mpi_comm.Get_rank():
        count = int(os.environ['OMP_NUM_THREADS'])
        print(f'      CAMB keeps {count} threads and reuses repeated cosmologies. '
              'CosmoLike recomputes each prediction.', flush=True)
    jobs = []
    checks = []
    for probe in probes:
        info, like = configuration(probe)
        ladder, finer = candidates(info, like, probe, args.lcdm_example)
        verify_lcdm_start(probe, args.lcdm_example)
        points = bank(probe, info)
        source = provenance(probe, info, ladder, finer)
        folder = args.work.resolve() / probe / 'preflight'
        batch, threads = preflight_jobs(probe, ladder, finer, points, folder)
        checks.append((probe, source, ladder + [('finer', finer)], batch, threads))
        jobs.extend(batch)

    # Fixed weights for placing the jobs. The sequence job makes 2 CAMB and
    # 5 CosmoLike calls. Its one-thread partner makes 1 CAMB call and 2
    # CosmoLike calls, each counted as OMP_NUM_THREADS calls: one thread
    # does the work of the whole team.
    from shared_test_units.row_evaluations import _plan_row_jobs
    size = 1 if mpi_comm is None else mpi_comm.Get_size()
    costs = []
    for job in jobs:
        if 4 == len(job['rows']):
            calls = 2 + 5
        else:
            calls = 1 + 2 * int(os.environ['OMP_NUM_THREADS'])
        costs.append(calls * _row_cost(job))
    # counts of 1: _plan_row_jobs never splits a job, so a cache sequence
    # stays on one rank; group[0] is the rank of each job
    plan = _plan_row_jobs(counts=[1] * len(jobs), costs=costs, size=size)
    measured = evaluate_all(
        jobs=jobs,
        mpi_comm=mpi_comm,
        root_only=True,
        owners=[group[0] for group in plan],
    )
    if mpi_comm is not None and 0 != mpi_comm.Get_rank():
        return
    # measured follows the order of jobs, probe after probe; [start:stop]
    # is the part of one probe
    start = 0
    for probe, source, settings, batch, threads in checks:
        stop = start + len(batch)
        runtime = preflight_results(settings, batch, measured[start:stop], threads)
        start = stop
        receipt = {'provenance': source, 'runtime': runtime}
        path = args.output / probe / 'preflight' / 'runtime_preflight.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt, indent=2) + '\n')
        print(f'      {probe} settings: {len(settings)} checked, '
              f'{len(settings)} passed, 0 failed', flush=True)


def validate_production(probe, info, like, record, mcmc=None):
    """Check that the shipped example still runs the committed selection.

    Compares every CosmoLike control of NATIVE_NUMERICAL and every CAMB key
    of LCDM_CAMB in the example yaml with 'selected_controls' of the record,
    and the prior and physics hash with the one the selection was scored on.

    Arguments:
      probe  = 'shear' or '3x2pt'.
      info   = Cobaya input of the example, from configuration().
      like   = likelihood name, from configuration().
      record = the committed results.json contents.
      mcmc   = the yaml of info (--yaml, for example the user's example), whose
               prior and physics hash is compared; None for the baseline copy
               (the default).

    Returns:
      nothing when everything matches.

    Raises:
      ValueError naming the first control, or the prior/physics hash, that
      differs.
    """
    differences = selection_differences(info, like, record)
    if differences:
        block, key, _, _ = differences[0]
        raise ValueError(f'Production {block} {key} differs from the saved selection')
    from mcmc_w0wa_fisher import mcmc_support_hash
    shipped = mcmc_support_hash(probe, mcmc=mcmc)
    if record['provenance']['prior_physics_sha256'] != shipped:
        raise ValueError('Production prior or physics differs from the scored model')


def selection_differences(info, like, record):
    """List the controls of the example yaml that differ from a selection.

    Arguments:
      info   = Cobaya input of the example, from configuration().
      like   = likelihood name, from configuration().
      record = a results.json of --run (its 'selected_controls').

    Returns:
      a list of (yaml block, key, value in the example, selected value);
      empty when the example runs the selection. The yaml block is
      'likelihood: <like>' for a CosmoLike control and
      'theory: camb: extra_args' for a CAMB one.
    """
    current = info['likelihood'][like]
    selected = record['selected_controls']
    differences = []
    for key in NATIVE_NUMERICAL:
        if current[key] != selected['likelihood'][key]:
            differences.append(('likelihood: ' + like, key, current[key],
                                selected['likelihood'][key]))
    for key in LCDM_CAMB:
        shipped = info['theory']['camb']['extra_args'][key]
        if shipped != selected['camb'][key]:
            differences.append(('theory: camb: extra_args', key, shipped,
                                selected['camb'][key]))
    return differences


def provenance_support(probe):
    """Return the hash of the prior and physics of the probe's w0wa example.

    mcmc_support_hash() digests the example's params, prior, likelihood
    options and CAMB block with every numerical accuracy control removed, so
    the hash changes with the model and not with the settings scanned here.

    Arguments:
      probe = 'shear' or '3x2pt'.

    Returns:
      the digest as a 64-character hexadecimal string.
    """
    from mcmc_w0wa_fisher import mcmc_support_hash
    return mcmc_support_hash(probe)


def committed(path):
    """Check that a file on disk equals its version in the last commit.

    --validate-production compares the example with the committed
    selection only, so the shipped example is checked against a fixed,
    reviewed record; warn_if_uncommitted uses the same comparison to
    print a warning. git show HEAD:<path> prints the committed bytes,
    which must equal the bytes on disk.

    Arguments:
      path = file inside the git repository that holds PROJECT.

    Returns:
      nothing when the bytes match.

    Raises:
      ValueError when the bytes differ (or path is outside the repository);
      subprocess.CalledProcessError when git does not know the file at HEAD.
    """
    root = subprocess.check_output(
        ['git', 'rev-parse', '--show-toplevel'],
        cwd=PROJECT,
        text=True,
        stderr=subprocess.PIPE,
    ).strip()
    relative = path.resolve().relative_to(Path(root))
    saved = subprocess.check_output(
        ['git', 'show', 'HEAD:' + str(relative)],
        cwd=root,
        stderr=subprocess.PIPE,
    )
    if saved != path.read_bytes():
        raise ValueError(f'{relative} differs from its version in the last commit (HEAD)')


def warn_if_uncommitted(path):
    """Print a warning when a record differs from its version in the last commit.

    The plots use generated records under the active run's tests folder.
    Only independent project inputs have a committed version to compare.

    Arguments:
      path = file inside the git repository that holds PROJECT.

    Returns:
      True for an expected run output or a matching file, False on warning.
    """
    run = os.environ.get('COCOA_TEST_RUN')
    if run and path.resolve().is_relative_to(Path(run).resolve() / 'tests'):
        return True
    try:
        committed(path)
    except (OSError, ValueError, subprocess.CalledProcessError):
        print(f'WARNING: Could not verify {path} against Git. '
              'The plot uses the file on disk.', flush=True)
        return False
    return True


def receipt_problem(receipt_path, source, ladder, finer):
    """Return why the runtime preflight receipt does not cover this computation.

    Arguments:
      receipt_path = preflight/runtime_preflight.json of the probe.
      source       = provenance() of the current computation.
      ladder       = (name, setting) pairs from candidates().
      finer        = the finer reference setting.

    Returns:
      None when the receipt has the computation identity of source and a
      passing determinism entry with the same settings for every
      candidate and for finer; otherwise the reason (text), which names
      the stage to repeat.
    """
    if not receipt_path.is_file():
        return f'{receipt_path} does not exist; run --preflight'
    receipt = json.loads(receipt_path.read_text())
    if computation_identity(receipt['provenance']) != computation_identity(source):
        return 'Runtime preflight provenance differs; repeat --preflight'
    for name, setting in ladder + [('finer', finer)]:
        checked = receipt['runtime'].get(name)
        if checked is None:
            return f'{name}: no runtime preflight entry; repeat --preflight'
        if (checked['settings_sha256'] != canonical(setting)
                or not checked['repeat_change_revisit_bitwise']
                or not checked['cross_thread_bitwise']):
            return f'{name}: matching runtime and determinism preflight required'
        if checked.get('method') != PREFLIGHT_METHOD or checked.get('other_threads') != 1:
            return f'{name}: missing thread comparison, repeat --preflight'
        allocated = receipt['provenance'].get('omp_threads')
        try:
            for key, count in (('readback', allocated), ('other_readback', 1)):
                report = checked.get(key)
                if not isinstance(report, dict):
                    return f'{name}: missing {key}, repeat --preflight'
                _validate_preflight_readback(
                    readback=report,
                    cosmolike_threads=count,
                    allocated_threads=allocated,
                )
        except ValueError as problem:
            return f'{name}: {problem}, repeat --preflight'
    return None


def test_preflight_receipt_threads(tmp_path):
    """Reject lost thread or call counts, even with matching physics.

    A receipt entry with the counts of a five-thread rank passes
    receipt_problem; the same entry without its method name, with an
    unknown one, or with one wrong count in the thread-check readback is
    refused.

    Arguments:
      tmp_path = pytest fixture: a fresh empty folder for this test.
    """
    source = {
        'files': {},
        'prior_physics_sha256': 'model',
        'candidates': 'ladder',
        'finer': 'finer',
        'omp_threads': 5,
    }
    check = {
        'settings_sha256': canonical({}),
        'method': PREFLIGHT_METHOD,
        'repeat_change_revisit_bitwise': True,
        'cross_thread_bitwise': True,
        'other_threads': 1,
    }
    # The two components of CAMB both run once per distinct cosmology.
    for key, team, calls, theories in (
        ('readback', 5, 5, 2),
        ('other_readback', 1, 2, 1),
    ):
        check[key] = {
            'method': PREFLIGHT_METHOD,
            'allocated_threads': 5,
            'omp_threads': 5,
            'cosmolike_threads': team,
            'before_theory': [5] * calls,
            'native_maxima': [team] * (2 * calls),
            'native_calls': calls,
            'grid_nodes': {'pk_z': 210, 'pk_k': 1500,
                           'fastpt': 1100, 'lensing_efficiency': 256},
            'camb_calls': {'camb': theories, 'camb.transfers': theories},
        }
    path = tmp_path / 'preflight.json'

    def problem(record):
        """Check a single setting through the reader used by the scoring run.

        Arguments:
          record = the receipt entry of the setting 'finer'.

        Returns:
          the answer of receipt_problem: None, or the reason text.
        """
        receipt = {'provenance': source, 'runtime': {'finer': record}}
        path.write_text(json.dumps(receipt))
        return receipt_problem(
            receipt_path=path,
            source=source,
            ladder=[],
            finer={},
        )

    assert problem(check) is None
    broken = deepcopy(check)
    del broken['method']
    assert problem(broken)
    broken['method'] = 'unrecognized'
    assert problem(broken)
    for key, value in (
        ('native_calls', 1),
        ('before_theory', [1, 1]),
        ('native_maxima', [1, 1, 1, 5]),
        ('camb_calls', {'camb': 1, 'camb.transfers': 2}),
    ):
        broken = deepcopy(check)
        broken['other_readback'][key] = value
        assert problem(broken)


def paired_owners(
    count,  # number of points measured by this group
    size,  # total MPI ranks
    group=0,  # first or second independent set of measurements
    groups=1,  # two when measuring both probes or both Table 1 samples
):
    """Assign each point to one rank for the duration of the comparison.

    The ranks are cut into `groups` contiguous blocks, block g holding the
    ranks from g*size//groups up to (g+1)*size//groups - 1 (// is integer
    division); the points of group g are dealt round robin over its block.
    Separate groups therefore use disjoint ranks when possible. With 18
    ranks each probe gets nine for its ten timing points. A single process
    handles both groups in order.

    Arguments:
      count  = number of points measured by this group.
      size   = total number of MPI ranks.
      group  = index of this group, 0 <= group < groups.
      groups = number of groups (two when timing both probes).

    Returns:
      list of count rank numbers: the rank of each point.

    Raises:
      ValueError when group is outside [0, groups) or groups > size.
    """
    if 1 == size:
        return [0] * count
    if not 0 <= group < groups <= size:
        raise ValueError(f'Cannot assign group {group} of {groups} to {size} ranks.')
    first = group * size // groups
    stop = (group + 1) * size // groups
    return [first + index % (stop - first) for index in range(count)]


def test_paired_owners():
    """Use both rank groups for ten timing points and for the 25-point samples."""
    for size in (1, 2, 9, 18):
        for count in (10, 25):
            first = paired_owners(count=count, size=size, group=0, groups=2)
            second = paired_owners(count=count, size=size, group=1, groups=2)
            assert count == len(first) == len(second)
            assert set(range(size)) == set(first + second)
            if 1 < size:
                assert set(first).isdisjoint(second)
    assert [0, 1, 2, 3, 4, 5, 6, 7, 8, 0] == paired_owners(
        count=10,
        size=18,
        groups=2,
    )


def evaluate_pairs(
    jobs,  # ordered settings with a fixed warm-up and point list
    owners,  # original rank of each point, once per job
    mpi_comm,  # MPI communicator or None
):
    """Return complete ordered measurements on rank zero, and None elsewhere.

    evaluate_row_jobs groups the rows of each job by their owner rank;
    each group starts with the warm-up point of the job, then runs its rows
    in order. Rank 0 puts the rows back in their original order.

    Arguments:
      jobs     = evaluate() keyword dicts with 'rows', 'warmup' and 'target'.
      owners   = one list per job: the rank of each row (paired_owners).
      mpi_comm = MPI communicator, or None.

    Returns:
      list of evaluate() results in job order on rank 0; None elsewhere.
    """
    from shared_test_units.row_evaluations import evaluate_row_jobs

    return evaluate_row_jobs(
        jobs=jobs,
        mpi_comm=mpi_comm,
        run_jobs=evaluate_all,
        row_owners=owners,
        root_only=True,
    )


def run_retime(
    args,  # probe, optional ΛCDM example, work and output directories
    mpi_comm,  # MPI communicator or None
):
    """Time paired ΛCDM and w0wa predictions for selection on this machine.

    The first 11 focused points are used: point 0 warms each model up
    (untimed), points 1-10 are timed. Their ΛCDM twins are the same points
    with the dark-energy coordinates at their ΛCDM values
    (lcdm_twin_values).

    A point stays on one rank across the whole ladder, including its ΛCDM
    twin, so a cost difference between candidates is not a difference
    between ranks. Each model on that rank gets the original untimed
    point. Only the measured rows enter the two ordered ten-by-two time
    arrays ([CosmoLike, CAMB] seconds) of each candidate.

    Arguments:
      args     = parsed options; reads probe ('shear', '3x2pt' or 'both'),
                 lcdm_example, work and output.
      mpi_comm = MPI communicator, or None.

    Returns:
      nothing.

    Raises:
      RuntimeError when OMP_NUM_THREADS is not the timing thread count;
      ValueError when the preflight receipt does not match
      (receipt_problem) or the measured times fail timing_problem.

    Side effects:
      writes the timing.json of each probe (paired_timing_path) on rank 0,
      through a temporary file renamed into place.
    """
    probes = tuple(PROBES) if args.probe == 'both' else (args.probe,)
    size = 1 if mpi_comm is None else mpi_comm.Get_size()
    jobs = []
    owners = []
    checks = []
    for group, probe in enumerate(probes):
        info, like = configuration(probe)
        from shared_test_units.common import require_timing_threads

        # Times compare only at one fixed thread count, TIMING_OMP_THREADS
        # (five, or every core of a smaller machine).
        require_timing_threads(threads=os.environ['OMP_NUM_THREADS'])
        ladder, finer = candidates(
            probe=probe,
            info=info,
            like=like,
            lcdm_path=args.lcdm_example,
        )
        verify_lcdm_start(probe, args.lcdm_example)
        points = bank(probe, info)['focused']
        source = provenance(probe, info, ladder, finer)
        # times are measured only after the preflight passed for these
        # exact sources and settings
        receipt = args.output / probe / 'preflight' / 'runtime_preflight.json'
        problem = receipt_problem(receipt, source, ladder, finer)
        if problem is not None:
            raise ValueError(problem)
        path = paired_timing_path(probe=probe, work=args.work)
        work = args.work.resolve() / probe
        work.mkdir(parents=True, exist_ok=True)
        twin = lcdm_twin_values(probe, info, args.lcdm_example)
        # deepcopy makes independent copies, so the update below leaves
        # the w0wa points as they are
        lcdm = deepcopy(points[:11])
        for point in lcdm:
            point.update(twin)
        # the rank of each of the ten timed points, inside the block of
        # ranks of this probe; every job of the probe uses this list
        ranks = paired_owners(
            count=10,
            size=size,
            group=group,
            groups=len(probes),
        )
        checks.append((path, source, ladder, points, ranks))
        # two jobs per candidate: the w0wa points, then their LCDM twins
        for name, setting in ladder:
            for prefix, sample in (('timing_', points), ('timing_lcdm_', lcdm)):
                jobs.append({
                    'probe': probe,
                    'setting': setting,
                    'rows': sample[1:11],
                    'warmup': sample[0],
                    'target': work / (prefix + name + '.npz'),
                })
                owners.append(ranks)

    measured = evaluate_pairs(
        jobs=jobs,
        owners=owners,
        mpi_comm=mpi_comm,
    )
    # only rank 0 receives the results and writes the files
    if measured is None:
        return
    # measured follows the order of jobs: per probe, per candidate, the
    # w0wa job then the LCDM job; index walks it two at a time
    index = 0
    for path, source, ladder, points, ranks in checks:
        timing = {
            'provenance': source,
            'mpi_ranks': size,
            'rank_by_point': ranks,
            'candidates': {},
        }
        for name, setting in ladder:
            timing['candidates'][name] = {
                'settings_sha256': canonical(setting),
                'timing_rows_sha256': canonical(points[1:11]),
                'warmup_sha256': canonical(points[0]),
                'component_order': ['CosmoLike', 'CAMB'],
                'paired_seconds': measured[index]['costs'].tolist(),
                'lcdm_paired_seconds': measured[index + 1]['costs'].tolist(),
            }
            index += 2
        problem = timing_problem(
            timing=timing,
            source=source,
            ladder=ladder,
            focused=points,
        )
        if problem is not None:
            raise ValueError(problem)
        # Write a temporary file, then rename it over timing.json: the
        # rename is one atomic step, so a reader never sees half a file.
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(timing, indent=2) + '\n')
        temporary.replace(path)


def paired_timing_path(
    probe,  # shear or 3x2pt
    work,  # standalone directory of temporary evaluation files
):
    """Keep the timing handoff outside the records published from tests/.

    The times belong to the machine that measured them, so they stay out of
    tests/, whose records are published: in a run of run_end_to_end.sh
    (COCOA_TEST_RUN set) under <run>/w0wa_timings/, else under work.

    Arguments:
      probe = 'shear' or '3x2pt'.
      work  = folder of the temporary evaluation files (--work).

    Returns:
      the resolved Path <folder>/<probe>/timing.json.

    Raises:
      ValueError when that path lies inside tests/ or inside the tests/
      copy of the run.
    """
    run = os.environ.get('COCOA_TEST_RUN')
    folder = Path(work).resolve()
    if run:
        folder = Path(run).resolve() / 'w0wa_timings'
    path = (folder / probe / 'timing.json').resolve()
    if (path.is_relative_to(TESTS)
            or (run and path.is_relative_to(Path(run).resolve() / 'tests'))):
        raise ValueError('Choose --work outside tests/ for the local timing files.')
    return path


def read_paired_timings(
    path,  # timing file written by --retime for this probe
    source,  # provenance of the check
    ladder,  # ordered (candidate name, controls) pairs
    focused,  # warm-up point followed by the ten changing timing points
    mpi_comm=None,  # optional communicator for the scoring step
):
    """Read the measured costs once and give the same decision inputs to all ranks.

    Rank 0 (or the single process) reads and checks the file
    (timing_problem); bcast then sends (costs, problem) to every rank, so
    all ranks make the same selection, and a read failure reaches all
    ranks before scoring.

    Arguments:
      path     = timing.json of this probe (paired_timing_path).
      source   = provenance() of the current computation.
      ladder   = (name, setting) pairs from candidates().
      focused  = the focused points: the warm-up, then the ten timed points.
      mpi_comm = MPI communicator, or None.

    Returns:
      (costs, None) when the file matches, with costs = {candidate name:
      timing entry}; else (None, the reason to repeat the measurement).
    """
    costs = None
    problem = None
    if mpi_comm is None or 0 == mpi_comm.Get_rank():
        try:
            timing = json.loads(path.read_text())
            problem = timing_problem(
                timing=timing,
                source=source,
                ladder=ladder,
                focused=focused,
            )
            if problem is None:
                costs = timing['candidates']
        except (OSError, ValueError, TypeError, KeyError, AttributeError,
                OverflowError) as error:
            problem = f'Cannot read paired times in {path} ({error}). Repeat --retime.'
    if mpi_comm is not None:
        return mpi_comm.bcast((costs, problem), root=0)
    return costs, problem


def timing_problem(
    timing,  # single-rank measurement for the current run
    source,  # provenance of this computation
    ladder,  # candidate controls in the fixed selection order
    focused,  # points of the probe being scored
):
    """Require ten positive time pairs per model on the same points and settings.

    The record must have the computation identity of source, the timing
    thread count with one BLAS thread and, for every candidate, the
    current settings hash, the same warm-up and ten timed points, and ten
    positive [CosmoLike, CAMB] pairs for the w0wa rows and for the LCDM
    rows, in that component order.

    Arguments:
      timing  = the timing.json contents.
      source  = provenance() of the current computation.
      ladder  = (name, setting) pairs from candidates().
      focused = the focused points of the probe (warm-up first).

    Returns:
      None when everything matches, else the reason (text ending in
      "Repeat --retime.").
    """
    import numpy as np
    from shared_test_units.common import TIMING_OMP_THREADS

    measured = timing['provenance']
    if computation_identity(measured) != computation_identity(source):
        return 'Timing inputs differ. Repeat --retime.'
    if (str(measured['omp_threads']) != TIMING_OMP_THREADS
            or 1 != measured['blas_threads']):
        return 'Timing thread counts differ. Repeat --retime.'
    for name, setting in ladder:
        record = timing['candidates'].get(name)
        if record is None or canonical(setting) != record.get('settings_sha256'):
            return f'{name} needs timings for the current settings. Repeat --retime.'
        if (canonical(focused[0]) != record.get('warmup_sha256')
                or canonical(focused[1:11]) != record.get('timing_rows_sha256')):
            return f'{name} used different timing points. Repeat --retime.'
        for key in ('paired_seconds', 'lcdm_paired_seconds'):
            # dtype.kind: 'f' float, 'i' signed and 'u' unsigned integer
            costs = np.asarray(record[key])
            if (costs.shape != (10, 2) or costs.dtype.kind not in 'fiu'
                    or not np.isfinite(costs).all() or (costs <= 0).any()):
                return f'{name} needs ten positive pairs in {key}. Repeat --retime.'
        if record['component_order'] != ['CosmoLike', 'CAMB']:
            return f'{name} timing component order differs. Repeat --retime.'
    return None


def affordable(scores, timing, ladder):
    """Return the base and the later candidates that pass and cost little.

    Arguments:
      scores = focused prediction distances of every candidate.
      timing = recorded paired CosmoLike and CAMB seconds of every candidate.
      ladder = (name, setting) pairs in the fixed order of the script.

    The base is the first candidate that passes at every focused row. A later
    candidate qualifies when it also passes and adds, in CosmoLike time and in
    CAMB time each, under 10% of the base or under 0.01 s per evaluation. The
    ladder raises controls cumulatively, so each candidate is stricter than
    the base.

    Returns:
      (base, cheap): the base name and the qualifying later names, in ladder
      order.
    """
    import numpy as np
    passing = []
    for name, setting in ladder:
        if np.all(np.asarray(scores[name]) < LIMIT):
            passing.append(name)
    if not passing:
        failing = {}
        for name, setting in ladder:
            failing[name] = np.flatnonzero(np.asarray(scores[name]) >= LIMIT).tolist()
        raise ValueError(
            'No candidate passes every focused row (rows of focused_25_joint.txt); '
            f'failing rows per candidate: {failing}. Add a stricter candidate to '
            'candidates() or check the reference stability.')
    base = passing[0]
    baseline = np.mean(timing[base]['paired_seconds'], axis=0)
    cheap = []
    for name in passing[1:]:
        incremental = np.mean(timing[name]['paired_seconds'], axis=0) - baseline
        if np.all((incremental < .1 * baseline) | (incremental < .01)):
            cheap.append(name)
    return base, cheap


def test_local_paired_times(tmp_path):
    """Only matching points and two complete sets of measurements can select.

    A timing file of two candidates is read and passed to affordable(): an
    upgrade at no extra cost qualifies, one with 50% more CosmoLike time
    does not. Changing one field of the record (warm-up, timed points,
    settings, a missing LCDM row, a zero time) makes the reader ask for
    --retime.

    Arguments:
      tmp_path = pytest fixture: a fresh empty folder for this test.
    """
    from shared_test_units.common import TIMING_OMP_THREADS

    source = {
        'files': {},
        'prior_physics_sha256': 'physics',
        'candidates': 'candidates',
        'finer': 'reference',
        'omp_threads': int(TIMING_OMP_THREADS),
        'blas_threads': 1,
    }
    focused = [{'x': index} for index in range(11)]
    ladder = [('base', {}), ('higher', {'accuracyboost': 2})]
    timing = {'provenance': source, 'candidates': {}}
    for name, setting in ladder:
        timing['candidates'][name] = {
            'settings_sha256': canonical(setting),
            'warmup_sha256': canonical(focused[0]),
            'timing_rows_sha256': canonical(focused[1:]),
            'component_order': ['CosmoLike', 'CAMB'],
            'paired_seconds': [[1., 2.]] * 10,
            'lcdm_paired_seconds': [[1., 2.]] * 10,
        }
    path = tmp_path / 'timing.json'

    def read():
        """Exercise the same serial reader as the MPI root."""
        return read_paired_timings(
            path=path,
            source=source,
            ladder=ladder,
            focused=focused,
        )

    assert read()[0] is None
    path.write_text(json.dumps(timing))
    costs, problem = read()
    assert problem is None
    scores = {'base': [0.15], 'higher': [0.01]}
    assert affordable(scores, costs, ladder) == ('base', ['higher'])
    timing['candidates']['higher']['paired_seconds'] = [[1.5, 2.]] * 10
    path.write_text(json.dumps(timing))
    costs, problem = read()
    assert problem is None
    assert affordable(scores, costs, ladder) == ('base', [])
    for field, value in (
        ('warmup_sha256', 'different'),
        ('timing_rows_sha256', 'different'),
        ('settings_sha256', 'different'),
        ('lcdm_paired_seconds', [[1., 1.]] * 9),
        ('paired_seconds', [[1., 0.]] * 10),
    ):
        broken = deepcopy(timing)
        broken['candidates']['base'][field] = value
        path.write_text(json.dumps(broken))
        costs, problem = read()
        assert costs is None and '--retime' in problem


def median_gain(scores, broad_scores, base, name):
    """Larger of the focused and broad median gains of one candidate.

    Arguments:
      scores       = focused prediction distances of every candidate.
      broad_scores = broad prediction distances of the base and the candidate.
      base         = name of the base candidate.
      name         = name of the candidate.

    Returns:
      The base's median prediction distance minus the candidate's, over the
      same rows, taking the larger of the focused and the broad value.
    """
    import numpy as np
    focused = np.median(scores[base]) - np.median(scores[name])
    broad = np.median(broad_scores[base]) - np.median(broad_scores[name])
    return float(max(focused, broad))


def select(scores, broad_scores, base, cheap):
    """Return the selected candidate by golden rule 1.

    Arguments:
      scores       = focused prediction distances of every candidate.
      broad_scores = broad prediction distances of the base and of every
                     candidate in cheap.
      base         = name of the base candidate (see affordable).
      cheap        = affordable candidates, in ladder order (see affordable).

    Returns:
      The last candidate in cheap whose median gain reaches GAIN_LIMIT, or
      the base when none does. This script holds the example's only
      selection, and the ladder starts at the LCDM setting, so the base is
      the LCDM start whenever that setting passes; rule 1's shared budget
      equals the per-candidate cost test, and the selected setting already
      passed at every focused row.
    """
    selected = base
    for name in cheap:
        if GAIN_LIMIT <= median_gain(scores, broad_scores, base, name):
            selected = name
    return selected


def postprocessing(probe, ladder, selected, points, broad_reference, broad_scores,
                   broad_costs, out, mpi_comm=None, prepared=None):
    """Choose the postprocessing setting: the first in ladder order below LIMIT.

    Under MPI, prepared maps filenames to broad results computed ahead
    of the walk. Only a requested setting can affect the verdict.
    Stop at the first setting that passes all broad points. Only distances
    determine the choice.

    Arguments:
      probe           = 'shear' or '3x2pt'.
      ladder          = (name, setting) pairs, cheapest first (candidates()).
      selected        = the MCMC setting chosen by select().
      points          = the focused and broad rows (bank()).
      broad_reference = the finer setting evaluated on the broad rows.

      broad_scores    = broad distances by name, filled in place.
      broad_costs     = the matching measured seconds, filled in place.
      out             = folder of the evaluation files.

      mpi_comm        = MPI communicator, or None for serial execution.
      prepared        = {archive name: evaluate() result} of the broad
                        evaluations run ahead of the walk, or None to
                        evaluate a missing candidate here.

    Returns:
      (name, warning). When no candidate passes, name has the smallest
      largest broad distance (the candidate whose worst broad row is the
      least bad; ties: smaller median, then earlier) and warning lists the
      rows still at or above LIMIT.
    """
    import numpy as np
    settings = dict(ladder)
    order = list(settings)
    order = order[order.index(selected):]
    for name in order:
        if name not in broad_scores:
            job = {
                'probe': probe,
                'setting': settings[name],
                'rows': points['broad'],
                'target': out / (name + '_broad.npz'),
            }
            if prepared is None:
                result = evaluate_all_rows(jobs=[job], mpi_comm=mpi_comm)[0]
            else:
                from shared_test_units.w0wa_jobs import prediction
                result = prediction(prepared[job['target'].name])
            broad_scores[name] = distances(result, broad_reference)
            broad_costs[name] = result['costs']
        if np.all(broad_scores[name] < LIMIT):
            return name, ''
    # No candidate passes: the smallest largest broad distance. The pair
    # (largest, median) is compared as a whole, so the median only breaks a
    # tie; a strict < keeps the earlier candidate on a full tie.
    best = None
    for name in order:
        key = (float(np.max(broad_scores[name])), float(np.median(broad_scores[name])))
        if best is None or key < best_key:
            best = name
            best_key = key
    # list every failing broad row with its distance, as rule 1 asks
    failing = []
    for row in np.flatnonzero(broad_scores[best] >= LIMIT):
        failing.append(f'{int(row)}: {float(broad_scores[best][row]):.3g}')
    warning = (f'WARNING: no candidate brings every broad row below {LIMIT:g}; '
               f'postprocessing uses {best} (smallest largest delta chi2), which still '
               f'fails at '
               f'broad rows (counted from 0, with delta chi2) {", ".join(failing)}')
    return best, warning


def test_ladder_postprocessing_fallback():
    """The --run postprocessing walk: first passing candidate, else smallest largest."""
    import numpy as np
    ladder = [('base', {}), ('kmax10', {}), ('camb2', {}), ('high', {})]
    # every candidate already scored, so the walk evaluates nothing
    scores = {'base': np.array([0.5, 0.01, 0.01]),
              'kmax10': np.array([0.3, 0.3, 0.3]),
              'camb2': np.array([0.1, 0.1, 0.1]),
              'high': np.array([0.0, 0.0, 0.0])}
    name, warning = postprocessing('shear', ladder, 'kmax10', {'broad': []}, None,
                                   scores, {}, None)
    assert 'camb2' == name and '' == warning
    # none passes: base has the smallest median but the larger largest
    # value; kmax10 and camb2 share the largest value 0.3 and camb2 has the
    # smaller median; high comes later with the same pair as camb2
    scores['camb2'] = np.array([0.3, 0.05, 0.05])
    scores['high'] = np.array([0.3, 0.05, 0.05])
    name, warning = postprocessing('shear', ladder, 'base', {'broad': []}, None,
                                   scores, {}, None)
    assert 'camb2' == name
    assert warning.startswith('WARNING') and 'smallest largest' in warning
    assert '0: 0.3' in warning


def native_helpers():
    """Import the native integration grid and its ordering helpers.

    The unit test runs without cocoa_test_utils, which otherwise puts the
    cosmolike_core folder on sys.path; this function puts it there itself
    (once), as figure_helpers() does.

    Returns:
      the module shared_test_units.projection_suites, whose
      NATIVE_EXTENDED_CANDIDATES is the 20-setting grid of the native scan.
    """
    core = str(COCOA / 'external_modules/code/cosmolike_core')
    if core not in sys.path:
        sys.path.insert(0, core)
    from shared_test_units import projection_suites
    return projection_suites


def post_rung(mcmc, changes):
    """Return the MCMC setting with some CosmoLike controls changed.

    The likelihood asks CAMB for k up to kmax_boltzmann x accuracyboost.
    kmax_boltzmann is set to the MCMC k range divided by the new
    accuracyboost, so a raised boost leaves the CAMB request, and what
    CAMB computes, the same as in the MCMC setting.

    Arguments:
      mcmc    = the MCMC setting {'likelihood': dict, 'camb': dict}.
      changes = {likelihood key: value} to apply.

    Returns:
      a new setting.

    Raises:
      ValueError when the new kmax_boltzmann does not give back the MCMC
      k range exactly.
    """
    setting = deepcopy(mcmc)
    setting['likelihood'].update(changes)
    k_range = mcmc['likelihood']['kmax_boltzmann'] * mcmc['likelihood']['accuracyboost']
    kmax = k_range / setting['likelihood']['accuracyboost']
    if kmax * setting['likelihood']['accuracyboost'] != k_range:
        raise ValueError(f'kmax_boltzmann {kmax} does not reproduce the MCMC k range')
    setting['likelihood']['kmax_boltzmann'] = kmax
    return setting


def set_integration(setting, row):
    """Write one integration setting (level, m_ss, m_gs, m_gg) into a setting.

    The level is an integer and the multipliers are floats, as the yamls
    write them.

    Arguments:
      setting = {'likelihood': dict, 'camb': dict}; changed in place.
      row     = (level, m_ss, m_gs, m_gg) in the order of NATIVE_KEYS: the
                integration level and the node multipliers of the shear,
                galaxy-galaxy lensing and clustering rules.

    Returns:
      nothing.
    """
    keys = native_helpers().NATIVE_KEYS
    setting['likelihood'][keys[0]] = int(row[0])
    for index in range(1, len(keys)):
        setting['likelihood'][keys[index]] = float(row[index])


def nonlimber_controls(cap):
    """Return the non-Limber controls of one cap with both early exits off.

    Arguments:
      cap = lmax_nonlimber, the largest multipole of the non-Limber projection.

    Returns:
      {'lmax_nonlimber': cap, 'nonlimber_tolerance_gg': 0.0,
       'nonlimber_tolerance_gs': 0.0}: a zero tolerance never takes the
      early exit.
    """
    return {'lmax_nonlimber': cap, 'nonlimber_tolerance_gg': 0.0,
            'nonlimber_tolerance_gs': 0.0}


def selected_post_line(path):
    """Return {key: text value} of the "# selected postprocessing setting" line.

    The non-Limber settings scan and the radial-density scan write their
    choice as one line, "# selected postprocessing setting: key value,
    key value".

    Arguments:
      path = the record.

    Returns:
      {key: value as written}.

    Raises:
      ValueError when the record has no such line, or two.
    """
    prefix = '# selected postprocessing setting:'
    found = []
    for line in path.read_text().splitlines():
        if line.startswith(prefix):
            found.append(line[len(prefix):])
    if 1 != len(found):
        raise ValueError(f'{path}: expected one line "{prefix}", found {len(found)}; '
                         'run its scan again')
    values = {}
    for pair in found[0].split(','):
        words = pair.split()
        if 2 != len(words):
            raise ValueError(f'{path}: cannot read "{pair.strip()}" as "key value"')
        values[words[0]] = words[1]
    return values


def lcdm_post_record_values(probe, records):
    """Read the keys the LCDM postprocessing records select.

      - the four integration keys: the selected row of the native
        integration selection (one choice for every likelihood);
      - 3x2pt only: lmax_nonlimber, nonlimber_tolerance_gg and
        nonlimber_tolerance_gs from the non-Limber settings scan, and
        nonlimber_accuracyboost from the radial-density scan. Cosmic
        shear has no non-Limber term, so its floor has no non-Limber key.

    Arguments:
      probe   = 'shear' or '3x2pt'.
      records = the three record paths, in the order of LCDM_POST_RECORDS
                (shear reads only the first).

    Returns:
      {key: value}: the integration level and lmax_nonlimber as ints,
      every other value as a float.

    Raises:
      ValueError naming the record that is missing or cannot be read.
    """
    suites = native_helpers()
    records = [Path(record) for record in records]
    # shear reads only the native integration selection
    needed = records
    if 'shear' == probe:
        needed = records[:1]
    for record in needed:
        if not record.is_file():
            raise ValueError(f'The LCDM postprocessing record {record} is missing; '
                             'the w0wa floor is read from it')
    # Step 1: the integration keys, from the table row with selected = 1.
    # The column names are the '#' line that starts with the first key.
    columns = None
    selected = []
    for line in records[0].read_text().splitlines():
        if line.startswith('# ' + suites.NATIVE_KEYS[0] + ' '):
            columns = line[2:].split()
        elif line.strip() and not line.startswith('#'):
            selected.append(line.split())
    if columns is None or 'selected' not in columns:
        raise ValueError(f'{records[0]}: no column line with "selected"; run the '
                         'native integration selection again')
    rows = []
    for words in selected:
        if len(columns) != len(words):
            raise ValueError(f'{records[0]}: a row has {len(words)} columns, the '
                             f'header {len(columns)}')
        if '1' == words[columns.index('selected')]:
            rows.append(words)
    if 1 != len(rows):
        raise ValueError(f'{records[0]}: expected one row with selected = 1, found '
                         f'{len(rows)}')
    floor = {}
    for key in suites.NATIVE_KEYS:
        if key not in columns:
            raise ValueError(f'{records[0]}: the table has no column {key}')
        floor[key] = float(rows[0][columns.index(key)])
    floor[suites.NATIVE_KEYS[0]] = abs(int(floor[suites.NATIVE_KEYS[0]]))
    # Step 2 (3x2pt): the non-Limber keys of the two scans
    if '3x2pt' == probe:
        nonlimber = selected_post_line(records[1])
        nonlimber.update(selected_post_line(records[2]))
        for key in ('lmax_nonlimber', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs',
                    'nonlimber_accuracyboost'):
            if key not in nonlimber:
                raise ValueError(f'{records[1]} and {records[2]} select no {key}')
            floor[key] = float(nonlimber[key])
        floor['lmax_nonlimber'] = int(floor['lmax_nonlimber'])
    return floor


def lcdm_post_floor(probe, path=None, records=None):
    """Read the LCDM postprocessing setting, the floor of the w0wa scan.

    The values come from the committed records of LCDM_POST_RECORDS (the
    copy of a run_end_to_end.sh run first, test_input), never from this
    file (lcdm_post_record_values). Every other CosmoLike key of
    NATIVE_NUMERICAL keeps its value of the LCDM example
    (verify_lcdm_start): the LCDM postprocessing setting changes only the
    keys of the records.

    Arguments:
      probe   = 'shear' or '3x2pt'.
      path    = the --lcdm-example yaml, or None (lcdm_example()).
      records = the three record paths, or None (LCDM_POST_RECORDS).

    Returns:
      {key: value}: the integration level, lmax_nonlimber, lmax and
      pk_z_refinement as ints, every other value as a float.

    Raises:
      ValueError naming the record that is missing or cannot be read.
    """
    if records is None:
        records = []
        run = os.environ.get('COCOA_TEST_RUN')
        for relative in LCDM_POST_RECORDS:
            if run:
                records.append(Path(run).resolve() / 'tests' / relative)
            else:
                records.append(test_input(relative))
    floor = lcdm_post_record_values(probe, records)
    # every other key at its LCDM example value (shear: no non-Limber key)
    example = verify_lcdm_start(probe, path)['native']
    for key in NATIVE_NUMERICAL:
        if key in floor or key not in example:
            continue
        if 'shear' == probe and 'nonlimber' in key:
            continue
        floor[key] = float(example[key])
        if key in ('lmax', 'pk_z_refinement'):
            floor[key] = int(example[key])
    return floor


def lcdm_floor_problems(likelihood, floor):
    """List the keys in which a setting is looser than the LCDM floor.

    A larger value is stricter, except for the two early-exit tolerances,
    where a smaller value is stricter (0, the exit off, is the strictest).
    The integration level is compared as an absolute value, as cosmo2D.c
    reads it. kmax_boltzmann is compared as the k range asked of CAMB,
    kmax_boltzmann x accuracyboost: the scan lowers kmax_boltzmann where it
    raises accuracyboost and keeps that range (post_rung).

    Arguments:
      likelihood = the likelihood block of one setting.
      floor      = lcdm_post_floor().

    Returns:
      list of 'key value (floor value)', empty when the setting is at least
      as strict as the floor in every key.
    """
    problems = []
    for key in floor:
        value = float(likelihood[key])
        limit = float(floor[key])
        if 'integration_accuracy' == key:
            value = abs(value)
        if 'kmax_boltzmann' == key:
            value = value * float(likelihood['accuracyboost'])
            limit = limit * float(floor['accuracyboost'])
        loose = value < limit
        if key.startswith('nonlimber_tolerance'):
            loose = value > limit
        if loose:
            problems.append(f'{key} {likelihood[key]} (floor {floor[key]})')
    return problems


def cosmolike_post_settings(info, like, probe, finer):
    """Build the settings of the CosmoLike postprocessing scan.

    The scan repeats the native integration study of test_accuracy.py at
    the broad w0wa points. Every setting starts from the MCMC setting of
    the w0wa example (its resolved likelihood block and CAMB extra_args),
    and CAMB computes the same thing in every row and in both references
    (post_rung keeps kmax_boltzmann x accuracyboost).
      - Grid rows: the 20 settings of the native scan
        (NATIVE_EXTENDED_CANDIDATES). Each changes only the integration
        level and the ss, gs and gg multipliers of the MCMC setting.
      - Rungs, after the grid rows in this fixed order: accuracyboost 2,
        accuracyboost of finer (3), internal_accuracyboost of finer (2),
        lmax of finer (200000), then the three of finer together ("all
        three"). Each rung keeps the MCMC integration setting.
      - Combined rows: "all three" with each of the 20 grid settings, so a
        tail that needs both a raised control and more integration nodes
        is found.
      - 3x2pt only, non-Limber rows: the non-Limber cap c of
        POST_NONLIMBER_CAPS with both early exits off, alone on the MCMC
        setting, then "all three" + that cap with each grid setting. A
        cap below the MCMC cap is left out.
    The rows above keep the MCMC non-Limber cap and early exits.
      - Reference: every CosmoLike control of NATIVE_NUMERICAL at its
        value in finer (boosts, lmax), the integration setting
        NATIVE_REFERENCE and, for 3x2pt, the largest cap of
        POST_NONLIMBER_CAPS with both early exits off.
      - Finer reference: the reference with NATIVE_FINER, for the
        stability report only.

    Arguments:
      info  = Cobaya input from configuration().
      like  = likelihood name from configuration().
      probe = 'shear' or '3x2pt'.
      finer = the finer setting of the w0wa ladder (candidates()).

    Returns:
      {'keys': the four integration keys, 'grid': list of (level, m_ss,
       m_gs, m_gg) in the native row order, 'candidates': one setting per
       grid row, 'rungs': list of (label, setting) in the rung order,
       'three': {key: value} of "all three", 'combined': list of (label,
       setting), one per grid row in the native row order, 'caps': the
       non-Limber caps of the scan (empty for shear), 'nonlimber': list
       of (label, setting), one per cap, 'nonlimber_combined': list of
       (label, setting), the grid rows of each cap in turn, 'mcmc',
       'reference', 'finer_reference': settings {'likelihood': dict,
       'camb': dict}, 'floor': the MCMC integration controls, level as
       absolute value}.
    """
    suites = native_helpers()
    keys = suites.NATIVE_KEYS
    mcmc = {'likelihood': deepcopy(info['likelihood'][like]),
            'camb': deepcopy(info['theory']['camb']['extra_args'])}
    raised = {}
    for key in NATIVE_NUMERICAL:
        raised[key] = finer['likelihood'][key]
    # 3x2pt: the non-Limber caps of the scan (none below the MCMC cap) and
    # the reference cap, the largest, both with the early exits off
    caps = []
    if '3x2pt' == probe:
        for cap in POST_NONLIMBER_CAPS:
            if cap >= mcmc['likelihood']['lmax_nonlimber']:
                caps.append(cap)
        raised.update(nonlimber_controls(max(POST_NONLIMBER_CAPS)))
    settings = {}
    for label, row in [('reference', NATIVE_REFERENCE), ('finer_reference', NATIVE_FINER)]:
        setting = post_rung(mcmc, raised)
        # a reference never loosens a control of the candidates: a larger
        # value is stricter, except for the early-exit tolerances
        for key in ('lmax', 'accuracyboost', 'internal_accuracyboost',
                    'nonlimber_accuracyboost', 'pk_z_refinement', 'nonlimber_zmax',
                    'lmax_nonlimber', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs'):
            value = setting['likelihood'][key]
            loose = value > mcmc['likelihood'][key]
            if not key.startswith('nonlimber_tolerance'):
                loose = value < mcmc['likelihood'][key]
            if loose:
                raise ValueError(f'{label}: {key} = {value} is looser than the MCMC value '
                                 f'{mcmc["likelihood"][key]}; raise it in finer')
        set_integration(setting, row)
        settings[label] = setting
    grid = []
    candidates = []
    for row in suites.NATIVE_EXTENDED_CANDIDATES:
        grid.append(tuple(row))
        setting = deepcopy(mcmc)
        set_integration(setting, row)
        candidates.append(setting)
    # the single-control rungs, then the three controls of finer together;
    # a label lists the changed controls as key=value joined by '+'
    three = {}
    for key in ('accuracyboost', 'internal_accuracyboost', 'lmax'):
        three[key] = finer['likelihood'][key]
    rungs = []
    for changes in [{'accuracyboost': 2},
                    {'accuracyboost': three['accuracyboost']},
                    {'internal_accuracyboost': three['internal_accuracyboost']},
                    {'lmax': three['lmax']},
                    three]:
        label = '+'.join(f'{key}={value}' for key, value in changes.items())
        rungs.append((label, post_rung(mcmc, changes)))
    # "all three" with every grid setting, in the grid row order
    combined = []
    for row in grid:
        setting = post_rung(mcmc, three)
        set_integration(setting, row)
        combined.append(('all three + ' + suites._native_setting_text(setting=row),
                         setting))
    # 3x2pt: each non-Limber cap alone, then with "all three" on every grid
    # setting, cap by cap
    nonlimber = []
    nonlimber_combined = []
    for cap in caps:
        nonlimber.append((f'non-Limber {cap}', post_rung(mcmc, nonlimber_controls(cap))))
    for cap in caps:
        changes = dict(three)
        changes.update(nonlimber_controls(cap))
        for row in grid:
            setting = post_rung(mcmc, changes)
            set_integration(setting, row)
            nonlimber_combined.append(
                (f'all three + non-Limber {cap} + '
                 + suites._native_setting_text(setting=row), setting))
    # no row is stricter than the reference it is scored against: a larger
    # value is stricter, except for the early-exit tolerances
    for label, setting in rungs + combined + nonlimber + nonlimber_combined:
        for key in ('lmax', 'accuracyboost', 'internal_accuracyboost',
                    'nonlimber_accuracyboost', 'pk_z_refinement', 'nonlimber_zmax',
                    'lmax_nonlimber', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs'):
            value = setting['likelihood'][key]
            limit = settings['reference']['likelihood'][key]
            strict = value < limit
            if not key.startswith('nonlimber_tolerance'):
                strict = value > limit
            if strict:
                raise ValueError(f'row {label}: {key} = {value} is stricter than the '
                                 f'reference value {limit}; raise it in finer')
    floor = [abs(int(mcmc['likelihood'][keys[0]]))]
    for key in keys[1:]:
        floor.append(float(mcmc['likelihood'][key]))
    return {'keys': list(keys), 'grid': grid, 'candidates': candidates,
            'rungs': rungs, 'three': three, 'combined': combined, 'caps': caps,
            'nonlimber': nonlimber, 'nonlimber_combined': nonlimber_combined,
            'mcmc': mcmc,
            'reference': settings['reference'],
            'finer_reference': settings['finer_reference'], 'floor': tuple(floor)}


def cosmolike_post_choice(scores, grid, floor, groups=(), strict=None):
    """Choose the CosmoLike postprocessing setting from the broad distances.

    A row is eligible when no integration control is below the MCMC floor
    and, with strict, it is at least as strict as the LCDM postprocessing
    setting. The rows are walked in a fixed node order (grid first, then each
    group) and the first eligible row below LIMIT at every broad row is
    chosen; otherwise the eligible row with the smallest largest distance,
    with a warning. Timings never enter.

    Arguments:
      scores = array (rows, broad rows) of delta chi2, grid rows first.
      grid   = list of (level, m_ss, m_gs, m_gg), one per grid row.
      floor  = the MCMC integration controls in the same order.
      groups = list of (name, rows, node_order) of the other row groups.
      strict = one bool per row (lcdm_floor_problems), or None.

    Returns:
      (order, eligible, passes, chosen, warning).

    Raises:
      ValueError when no row reaches the floor or the shapes differ.
    """
    import numpy as np
    suites = native_helpers()
    scores = np.asarray(scores)
    count = len(grid)
    for _, rows, _ in groups:
        count += len(rows)
    if scores.ndim != 2 or scores.shape[0] != count:
        raise ValueError('Require one row of distances per grid row and per group row')
    if strict is None:
        strict = [True] * count
    if len(strict) != count:
        raise ValueError(f'Require one strict flag per row: {len(strict)} flags for '
                         f'{count} rows')
    order = suites._native_selection_order(candidates=grid)
    labels = []
    integrations = []
    for row in grid:
        labels.append(suites._native_setting_text(setting=row))
        integrations.append(row)
    for _, rows, node_order in groups:
        start = len(labels)
        for label, row in rows:
            labels.append(label)
            integrations.append(row)
        walk = range(len(rows))
        if node_order:
            walk = suites._native_selection_order(candidates=[row for _, row in rows])
        for index in walk:
            order.append(start + index)
    eligible = []
    passes = []
    for row in range(len(labels)):
        at_floor = bool(suites._native_at_least_floor(setting=integrations[row],
                                                      floor=floor))
        eligible.append(at_floor and bool(strict[row]))
        passes.append(eligible[row] and bool(np.all(scores[row] < LIMIT)))
    if not any(eligible):
        raise ValueError(f'No row reaches the MCMC floor {floor} and the LCDM '
                         'postprocessing floor')
    for row in order:
        if passes[row]:
            return order, eligible, passes, row, ''
    # (largest, median) of each row, compared as a pair: the median only
    # breaks a tie of the largest values; a strict < keeps the earlier row
    chosen = None
    for row in order:
        key = (float(np.max(scores[row])), float(np.median(scores[row])))
        if eligible[row] and (chosen is None or key < best):
            chosen = row
            best = key
    failing = []
    for column in np.flatnonzero(scores[chosen] >= LIMIT):
        failing.append(f'{int(column)}: {float(scores[chosen][column]):.3g}')
    tried = f'the {len(grid)} integration settings of the grid'
    for name, rows, _ in groups:
        tried += f', {name} ({len(rows)} rows)'
    warning = (f'WARNING: no row tried ({tried}) brings every broad row below '
               f'{LIMIT:g}; postprocessing uses {labels[chosen]} (smallest largest '
               f'delta chi2), '
               f'which still fails at broad rows (counted from 0, with delta chi2) '
               f'{", ".join(failing)}; a control outside the rows tried limits them')
    return order, eligible, passes, chosen, warning


def cosmolike_post_rows(scan):
    """Return the rows of the CosmoLike postprocessing scan in the row order.

    The row order is the grid rows, then the rungs, the combined rows, the
    non-Limber caps alone and the non-Limber combined rows cap by cap; the
    record blocks 'candidates', 'rungs', 'combined', 'nonlimber' and
    'nonlimber_combined' hold the rows in this order.

    Arguments:
      scan = cosmolike_post_settings().

    Returns:
      {'names': evaluation file per row, 'settings': setting per row,
       'labels': label per row, 'integrations': (level, m_ss, m_gs, m_gg)
       per row, 'row_keys': record block per row, 'groups': the groups of
       cosmolike_post_choice}.
    """
    keys = scan['keys']
    # the grid rows, then the groups after the grid in the walk order:
    # (record key, name in the warning, rows, node order); the non-Limber
    # combined rows form one group per cap, in cap order
    walk = [('rungs', 'the single controls', scan['rungs'], False),
            ('combined', 'all three + a grid setting', scan['combined'], True),
            ('nonlimber', 'the non-Limber caps', scan['nonlimber'], False)]
    size = len(scan['grid'])
    for index, cap in enumerate(scan['caps']):
        walk.append(('nonlimber_combined',
                     f'all three + non-Limber {cap} + a grid setting',
                     scan['nonlimber_combined'][index * size:(index + 1) * size], True))
    # one evaluation file, setting, label, integration setting and record
    # key per row, in the row order
    names = []
    settings = []
    labels = []
    integrations = []
    row_keys = []
    for row in range(size):
        names.append(f'candidate_{row:02d}.npz')
        settings.append(scan['candidates'][row])
        labels.append(native_helpers()._native_setting_text(setting=scan['grid'][row]))
        integrations.append(scan['grid'][row])
        row_keys.append('candidates')
    groups = []
    for record_key, name, group_rows, node_order in walk:
        entries = []
        for label, setting in group_rows:
            names.append(f'{record_key}_{len(names):03d}.npz')
            settings.append(setting)
            labels.append(label)
            integrations.append(tuple(setting['likelihood'][key] for key in keys))
            row_keys.append(record_key)
            entries.append((label, integrations[-1]))
        if entries:
            groups.append((name, entries, node_order))
    return {'names': names, 'settings': settings, 'labels': labels,
            'integrations': integrations, 'row_keys': row_keys, 'groups': groups}


def cosmolike_post_pick(scan, layout, scores):
    """Apply the eligibility rules and the walk to the distances of every row.

    A row is eligible when it reaches the MCMC floor (scan['floor']) and is
    at least as strict as the LCDM postprocessing setting in every key
    (scan['lcdm_floor'], lcdm_floor_problems), so the w0wa choice also
    serves LCDM chains.

    Arguments:
      scan   = cosmolike_post_settings() with 'lcdm_floor'.
      layout = cosmolike_post_rows(scan).
      scores = array (rows, broad rows) of delta chi2 in the row order.

    Returns:
      (order, eligible, passes, chosen, warning) of cosmolike_post_choice.
    """
    strict = []
    for setting in layout['settings']:
        problems = lcdm_floor_problems(setting['likelihood'], scan['lcdm_floor'])
        strict.append(not problems)
    return cosmolike_post_choice(scores, scan['grid'], scan['floor'], layout['groups'],
                                 strict=strict)


def cosmolike_post_reselect(probe, scan, rows, path):
    """Pick the postprocessing row again from the distances of a stored scan.

    No model runs. The stored distances are reused only when the record holds
    the same scan (probe, settings, references, caps, floor, points and rows);
    the current rules then choose again (cosmolike_post_pick).

    Arguments:
      probe = 'shear' or '3x2pt'.
      scan  = cosmolike_post_settings() with 'lcdm_floor'.
      rows  = the broad points (bank()['broad']).
      path  = the stored cosmolike_postprocessing.json.

    Returns:
      the record with the new flags, choice, 'lcdm_floor' and 'reselected'
      (the sha256 of the stored record).

    Raises:
      ValueError when the record is missing or holds another scan.
    """
    import numpy as np
    if not path.is_file():
        raise ValueError(f'{path} is missing; run --cosmolike-postprocessing without '
                         '--reselect')
    source = digest(path)
    record = json.loads(path.read_text())
    layout = cosmolike_post_rows(scan)
    # Step 1: the record must hold the current scan
    problems = []
    if probe != record['probe']:
        problems.append(f'probe {record["probe"]}')
    for key, current in [('keys', scan['keys']),
                         ('mcmc_controls', scan['mcmc']),
                         ('reference_controls', scan['reference']),
                         ('finer_controls', scan['finer_reference']),
                         ('three', scan['three']),
                         ('caps', scan['caps']),
                         ('floor', list(scan['floor'])),
                         ('points', rows)]:
        if canonical(record[key]) != canonical(current):
            problems.append(key)
    stored = list(record['candidates'])
    for block in ('rungs', 'combined', 'nonlimber', 'nonlimber_combined'):
        stored += record[block]
    if len(stored) != len(layout['settings']):
        problems.append(f'{len(stored)} rows for {len(layout["settings"])}')
    else:
        for index in range(len(stored)):
            label = stored[index].get('control', layout['labels'][index])
            integration = [float(value) for value in stored[index]['integration']]
            current = [float(value) for value in layout['integrations'][index]]
            if label != layout['labels'][index] or integration != current:
                problems.append(f'row {index} ({label})')
            elif len(rows) != len(stored[index]['delta_chi2']):
                problems.append(f'row {index}: {len(stored[index]["delta_chi2"])} '
                                f'distances for {len(rows)} broad points')
            elif ('cap' in stored[index] and stored[index]['cap']
                  != layout['settings'][index]['likelihood']['lmax_nonlimber']):
                problems.append(f'row {index}: cap {stored[index]["cap"]}')
        # the full setting of the stored choice, the one row whose setting
        # the record holds
        chosen = layout['settings'][record['post']]
        if canonical(record['post_controls']) != canonical(chosen):
            problems.append(f'post_controls of row {record["post"]}')
    if LIMIT != record['threshold']:
        problems.append(f'threshold {record["threshold"]}')
    if problems:
        raise ValueError(f'{path} holds another scan ({", ".join(problems)}); run '
                         '--cosmolike-postprocessing without --reselect')
    # Step 2: the current rules on the stored distances
    scores = []
    for row in stored:
        scores.append(row['delta_chi2'])
    scores = np.asarray(scores)
    order, eligible, passes, chosen, warning = cosmolike_post_pick(scan, layout, scores)
    for index in range(len(stored)):
        stored[index]['eligible'] = eligible[index]
        stored[index]['passes'] = passes[index]
    record.update({'order': order, 'lcdm_floor': scan['lcdm_floor'],
                   'post': chosen, 'post_label': layout['labels'][chosen],
                   'post_integration': stored[chosen]['integration'],
                   'post_controls': layout['settings'][chosen],
                   'post_warning': warning,
                   'reselected': {'from_sha256': source}})
    return record


def cosmolike_post_scan(probe, like, scan, rows, store, work, mpi_comm=None, root=True,
                        old_rows=None):
    """Evaluate the CosmoLike postprocessing scan at the broad rows.

    The two references come from the reference store when their key matches,
    otherwise rank 0 writes them; every row of scan runs in one batch.

    Arguments:
      probe    = 'shear' or '3x2pt'.
      like     = likelihood name, from configuration().
      scan     = cosmolike_post_settings() with 'lcdm_floor'.
      rows     = the broad points (bank()['broad']).
      store    = the store context (reference_store.open_store).
      old_rows = the broad points of an older bank (--reuse-rows-from), or
                 None.

      mpi_comm = MPI communicator, or None for serial execution.
      root     = True on MPI rank 0 (the only rank that prints and writes).

      work     = folder of the evaluation files.

    Returns:
      the record (see main): per-row distances and times, the choice of
      cosmolike_post_choice and the reference stability.
    """
    import numpy as np
    from shared_test_units import reference_store
    physics = provenance_support(probe)
    keys = scan['keys']
    references = {}
    from shared_test_units import w0wa_jobs
    jobs = []
    for label, setting in [('post_reference', scan['reference']),
                           ('post_finer', scan['finer_reference'])]:
        key = reference_store.reference_key(
            context=store,
            name=f'test_w0wa_accuracy/{probe}/{like}/{label}',
            setting=setting,
            points=rows,
            physics_sha256=physics,
        )
        entry = reference_store.lookup(context=store, key=key)
        references[label] = {'key': key, 'entry': entry, 'measured': None,
                             'setting': setting}
    # A reference missing from this run's store may come from an earlier
    # successful test run (marked 'previous' and checked later against the
    # precision and mask of this run); rank 0 looks, every rank gets the plan.
    references = w0wa_jobs.previous_references(
        references=references,
        store=store,
        step=f'w0wa_cosmolike_post_{probe}',
        comm=mpi_comm,
    )
    for label, current in references.items():
        setting = current['setting']
        key = current['key']
        entry = current['entry']
        if root:
            print(f'reference {label} (broad rows): {key["reason"]}', flush=True)
        if entry is None and old_rows is not None:
            references[label]['measured'] = reused_reference(
                probe, like, label, setting, rows, old_rows, store, work, mpi_comm, root)
        if entry is None and references[label]['measured'] is None:
            jobs.append({'probe': probe, 'setting': setting, 'rows': rows,
                         'target': work / (label + '.npz')})
    # one evaluation file, setting, label, integration setting and record
    # key per row, in the row order
    layout = cosmolike_post_rows(scan)
    size = len(scan['grid'])
    names = layout['names']
    settings = layout['settings']
    labels = layout['labels']
    integrations = layout['integrations']
    row_keys = layout['row_keys']
    for index in range(len(names)):
        jobs.append({'probe': probe, 'setting': settings[index], 'rows': rows,
                     'target': work / names[index]})
    # evaluate_pool runs the most expensive jobs first; post=True puts the
    # rows that differ only in their integration multipliers on one rank,
    # where one CAMB output serves all of them (the 'trials' of worker()).
    measured = w0wa_jobs.evaluate_pool(
        jobs=jobs,
        comm=mpi_comm,
        cost=_row_cost,
        evaluate=evaluate_all,
        root_only=True,
        post=True,
    )
    # Compare the saved mask and precision with the live likelihood.
    # All ranks participate in a replacement if the earlier data differ.
    retry = []
    if root:
        # the first grid row: the row jobs follow the reference jobs
        first = measured[len(jobs) - len(names)]
        for label, current in references.items():
            if not w0wa_jobs.previous_matches(reference=current, anchor=first):
                retry.append({'probe': probe, 'setting': current['setting'],
                              'rows': rows, 'target': work / (label + '.npz')})
    if mpi_comm is not None:
        retry = mpi_comm.bcast(retry, root=0)
    if retry:
        more = evaluate_all_rows(retry, mpi_comm, root_only=True)
        if root:
            jobs.extend(retry)
            measured.extend(more)
    if not root:
        return None
    # output file name -> result, so each reference finds its job
    results = {}
    for index in range(len(jobs)):
        results[jobs[index]['target'].name] = measured[index]
    # the first grid row lends a stored reference its precision and mask
    anchor = results[names[0]]
    for label in ('post_reference', 'post_finer'):
        if references[label]['measured'] is None:
            references[label]['measured'] = results.get(label + '.npz')
    reference = reference_result(references['post_reference'],
                                 references['post_reference']['measured'], anchor, store,
                                 root)
    refined = reference_result(references['post_finer'],
                               references['post_finer']['measured'], anchor, store, root)
    stability = distances(reference, refined)
    scores = []
    seconds = []
    for name in names:
        scores.append(distances(results[name], reference))
        # column 0 of costs is the CosmoLike time of each row
        seconds.append(float(np.mean(results[name]['costs'][:, 0])))
    scores = np.asarray(scores)
    order, eligible, passes, chosen, warning = cosmolike_post_pick(scan, layout, scores)
    table = []
    for row in range(len(scores)):
        entry = {'integration': list(integrations[row]),
                 'max_delta_chi2': float(np.max(scores[row])),
                 'median_delta_chi2': float(np.median(scores[row])),
                 'failures': int(np.count_nonzero(scores[row] >= LIMIT)),
                 'cosmolike_seconds': seconds[row],
                 'eligible': eligible[row], 'passes': passes[row],
                 'delta_chi2': scores[row].tolist()}
        if row >= size:
            entry['control'] = labels[row]
        if row_keys[row].startswith('nonlimber'):
            entry['cap'] = settings[row]['likelihood']['lmax_nonlimber']
        table.append(entry)
    record = {'probe': probe, 'keys': keys, 'threshold': LIMIT,
              'points': rows, 'floor': list(scan['floor']),
              'lcdm_floor': scan['lcdm_floor'], 'order': order}
    # the rows of each record key, in the row order
    for record_key in ('candidates', 'rungs', 'combined', 'nonlimber',
                       'nonlimber_combined'):
        record[record_key] = []
        for row in range(len(table)):
            if record_key == row_keys[row]:
                record[record_key].append(table[row])
    record.update({'three': scan['three'], 'caps': scan['caps'],
                   'post': chosen, 'post_label': labels[chosen],
                   'post_integration': table[chosen]['integration'],
                   'post_controls': settings[chosen], 'post_warning': warning,
                   'mcmc_controls': scan['mcmc'], 'reference_controls': scan['reference'],
                   'finer_controls': scan['finer_reference'],
                   'reference_integration': list(NATIVE_REFERENCE),
                   'finer_integration': list(NATIVE_FINER),
                   'reference_stability': stability.tolist(),
                   'omp_threads': int(os.environ['OMP_NUM_THREADS']),
                   'reference_store': store['used']})
    return record


def cosmolike_post_lines(record):
    """Return the text record of the CosmoLike postprocessing scan.

    Arguments:
      record = the record of cosmolike_post_scan().

    Returns:
      list of lines: '#' header lines (what was compared, the reference
      and its stability, the store entries, the order, the floor and the
      rule), one table row per grid row in the native row order, then one
      block per group (rungs, combined rows and, for 3x2pt, the non-Limber
      rows alone and combined), and the choice with its warning.
    """
    import numpy as np
    from shared_test_units import reference_store
    suites = native_helpers()
    keys = record['keys']
    # text(setting=row) writes an integration setting as '(0,4,1,1)'
    text = suites._native_setting_text

    def changed(setting):
        """Return 'key value, ...' for every control that differs from the MCMC setting.

        Arguments:
          setting = {'likelihood': dict, 'camb': dict}.

        Returns:
          the differing controls as one comma-separated string.
        """
        words = []
        for block in ('likelihood', 'camb'):
            for key in sorted(setting[block]):
                if setting[block][key] != record['mcmc_controls'][block].get(key):
                    words.append(f'{key} {setting[block][key]}')
        return ', '.join(words)

    def numbers(row):
        """Return the record columns after the controls, shared by every block.

        Arguments:
          row = one table entry of the record.

        Returns:
          six strings: maximum and median delta chi2, number of failing
          broad points, CosmoLike seconds, eligible (0/1), passes (0/1).
        """
        return [f'{row["max_delta_chi2"]:.6g}', f'{row["median_delta_chi2"]:.6g}',
                str(row['failures']), f'{row["cosmolike_seconds"]:.6g}',
                str(int(row['eligible'])), str(int(row['passes']))]

    stability = np.asarray(record['reference_stability'])
    # the k range asked of CAMB, the same in every row (post_rung keeps it)
    k_range = (record['mcmc_controls']['likelihood']['kmax_boltzmann']
               * record['mcmc_controls']['likelihood']['accuracyboost'])
    limit = f'{record["threshold"]:g}'
    three = ', '.join(f'{key} {value}' for key, value in record['three'].items())
    # header: what was compared, the reference and its stability
    lines = [
        f'# {PROJECT.name} w0wa CosmoLike postprocessing scan, {record["probe"]}: the '
        'native integration grid, single-control rungs, the grid combined with '
        'the raised controls and, for 3x2pt, the non-Limber caps alone and combined, '
        f'at the {len(record["points"])} broad w0wa points, scored against the '
        'reference',
        f'# reference: {changed(record["reference_controls"])}; every other control '
        'and CAMB at the MCMC setting of the w0wa example (in every row too)',
        '# the k range asked of CAMB, kmax_boltzmann x accuracyboost, is '
        f'{k_range:g} in every row and in both references (kmax_boltzmann is '
        'lowered where accuracyboost is raised), so CAMB computes the same in all',
        '# reference stability (report only, no limit): the reference against '
        f'{text(setting=record["finer_integration"])}: maximum delta chi2 '
        f'{float(np.max(stability)):.6g}, median {float(np.median(stability)):.6g}',
        '# reference stability per broad row: '
        + ' '.join(f'{value:.6g}' for value in stability),
    ]
    # one '#' line per store entry used (reused or written)
    for line in reference_store.usage_lines(context={'used': record['reference_store']}):
        lines.append('# ' + line)
    if 'reselected' in record:
        source = record['reselected']['from_sha256']
        lines.append('# choice reselected (--reselect, no model evaluated) from the '
                     'stored distances of cosmolike_postprocessing.json (sha256 '
                     f'{source}) with the current eligibility rules; distances, '
                     'times and references are those of that run')
    # every row in the row order of cosmolike_post_rows; record['order']
    # and record['post'] are indices into this list
    blocks = ('rungs', 'combined', 'nonlimber', 'nonlimber_combined')
    rows = list(record['candidates'])
    for block in blocks:
        rows += record[block]
    labels = []
    for row in rows:
        labels.append(row.get('control', text(setting=row['integration'])))
    # the walk order, the floors and the rule, then the grid table
    lines += [
        '# selection order: the grid rows with the fewest galaxy-rule then shear-rule '
        'Gauss-Legendre nodes first, then the rungs, then the combined rows in the '
        'grid order, then (3x2pt) the non-Limber caps in ascending order, then '
        'the non-Limber combined rows cap by cap in the grid order: '
        + ' | '.join(labels[row] for row in record['order']),
        f'# MCMC floor, the integration controls of the w0wa example (level as absolute '
        f'value): {text(setting=record["floor"])}; a row below it in any control '
        'is not eligible',
        '# LCDM postprocessing floor: '
        + ', '.join(f'{key} {value}' for key, value in record['lcdm_floor'].items())
        + '; read from ' + ', '.join(Path(name).name for name in LCDM_POST_RECORDS)
        + ' (the other keys at the LCDM example); a row looser than it in any key is '
        'not eligible (the tolerances no larger, kmax_boltzmann compared as '
        'kmax_boltzmann x accuracyboost)',
        f'# rule: the first eligible row of the selection order with delta chi2 < '
        f'{limit} at every broad point; if none passes, the eligible row of all of '
        'them with the smallest largest delta chi2 (ties: the smaller median, then '
        'the earlier row), with a warning',
        '# time_s = mean CosmoLike time per evaluation over the broad points '
        f'({record["omp_threads"]} OpenMP threads; MPI ranks share the machine); '
        'for information only, the rule never reads it',
        '# for 3x2pt the grid, rung and combined rows keep the MCMC non-Limber cap '
        'and early exits; the non-Limber rows set the cap with both early exits off',
        '# grid rows: the integration setting on the MCMC setting',
        '# ' + ' '.join(keys) + ' max_delta_chi2 median_delta_chi2 '
        f'points_ge_{limit} time_s eligible passes selected',
    ]
    # one line per grid row; the last column is 1 for the selected row
    for index, row in enumerate(record['candidates']):
        values = [f'{float(value):g}' for value in row['integration']]
        values += numbers(row) + [str(int(index == record['post']))]
        lines.append(' '.join(values))
    # first = index of the current row in the full row list
    first = len(record['candidates'])
    for block, title in [
            ('rungs', '# rungs: single CosmoLike controls changed on the MCMC setting, '
                      'in this order (accuracyboost lowers kmax_boltzmann as above); '
                      f'the last is all three: {three}'),
            ('combined', f'# combined rows: all three ({three}) with each grid '
                         'setting, in the grid row order'),
            ('nonlimber', '# non-Limber rows: one cap with both early exits off on '
                          'the MCMC setting, caps ascending'),
            ('nonlimber_combined', f'# non-Limber combined rows: all three ({three}) '
                                   '+ one cap with both early exits off, with each '
                                   'grid setting; caps ascending, grid row order')]:
        # an empty group (shear has no non-Limber rows) gets no table
        if not record[block]:
            continue
        lines += [title,
                  '# control integration max_delta_chi2 median_delta_chi2 '
                  f'points_ge_{limit} time_s eligible passes selected']
        for row in record[block]:
            # 'all three + (0,1,1,1)' -> 'all_three+(0,1,1,1)': one column
            values = [row['control'].replace(' + ', '+').replace(' ', '_'),
                      text(setting=row['integration'])]
            values += numbers(row) + [str(int(first == record['post']))]
            lines.append(' '.join(values))
            first += 1
    lines.append(f'# selected: {record["post_label"]}')
    if record['post_warning']:
        lines.append('# ' + record['post_warning'])
    return lines


def test_cosmolike_post_choice():
    """The postprocessing choice: walk order, MCMC floor, smallest-largest fallback."""
    import numpy as np
    import pytest
    # level 1; MCMC (0,1,1,1); shear multiplier 4; shear multiplier 0.5
    grid = [(1, 1.0, 1.0, 1.0), (0, 1.0, 1.0, 1.0), (0, 4.0, 1.0, 1.0),
            (0, 0.5, 1.0, 1.0)]
    floor = (0, 1.0, 1.0, 1.0)
    scores = np.array([[0.01, 0.01, 0.01],
                       [0.5, 0.01, 0.01],
                       [0.1, 0.1, 0.1],
                       [0.0, 0.0, 0.0]])
    order, eligible, passes, chosen, warning = cosmolike_post_choice(scores, grid, floor)
    # equal galaxy-rule nodes at level 0, so the shear nodes order them;
    # level 1 doubles the galaxy-rule nodes and comes last
    assert [3, 1, 2, 0] == order
    # the shear multiplier 0.5 is below the floor: never chosen
    assert [True, True, True, False] == eligible
    assert [True, False, True, False] == passes
    assert 2 == chosen and '' == warning
    # two rungs after the grid rows: a passing grid row wins over them
    rungs = [('the rungs', [('accuracyboost=2', floor), ('lmax=200000', floor)], False)]
    with_rungs = np.vstack([scores, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    order, eligible, passes, chosen, warning = cosmolike_post_choice(
        with_rungs, grid, floor, rungs)
    assert [3, 1, 2, 0, 4, 5] == order and 2 == chosen and '' == warning
    # no grid row passes: the first passing rung in rung order
    with_rungs[0] = [0.3, 0.3, 0.01]
    with_rungs[2] = [0.3, 0.05, 0.05]
    with_rungs[4] = [0.25, 0.0, 0.0]
    order, eligible, passes, chosen, warning = cosmolike_post_choice(
        with_rungs, grid, floor, rungs)
    assert 5 == chosen and '' == warning
    # no row passes: the smallest largest value. Row 1 has the smallest
    # median but the larger largest value, so it is not picked; rows 2 and
    # 4 share the largest value 0.25 and row 2 has the smaller median
    with_rungs[1] = [0.5, 0.05, 0.05]
    with_rungs[2] = [0.25, 0.1, 0.1]
    with_rungs[4] = [0.25, 0.25, 0.25]
    with_rungs[5] = [0.3, 0.06, 0.06]
    order, eligible, passes, chosen, warning = cosmolike_post_choice(
        with_rungs, grid, floor, rungs)
    assert 2 == chosen and not any(passes)
    assert warning.startswith('WARNING') and '0: 0.25' in warning
    assert 'the rungs (2 rows)' in warning
    # an equal largest value and median: the earlier row in the walk
    with_rungs[4] = [0.25, 0.1, 0.1]
    order, eligible, passes, chosen, warning = cosmolike_post_choice(
        with_rungs, grid, floor, rungs)
    assert 2 == chosen
    with pytest.raises(ValueError):
        cosmolike_post_choice(with_rungs, grid, (8, 1.0, 1.0, 1.0), rungs)


def test_cosmolike_post_reselect(tmp_path):
    """--reselect: the stored distances, the LCDM floor, a refused other scan.

    Arguments:
      tmp_path = pytest fixture: a fresh empty folder for this test.
    """
    import pytest
    likelihood = {'accuracyboost': 1.0, 'internal_accuracyboost': 1.0,
                  'integration_accuracy': 0, 'integration_accuracy_ss': 1.0,
                  'integration_accuracy_gs': 1.0, 'integration_accuracy_gg': 1.0,
                  'nonlimber_accuracyboost': 1.0, 'nonlimber_tolerance_gg': 0.001,
                  'nonlimber_tolerance_gs': 0.0002, 'lmax_nonlimber': 225,
                  'lmax': 50000, 'kmax_boltzmann': 5.0, 'pk_z_refinement': 1,
                  'pk_k_refinement': 1, 'fastpt_refinement': 1,
                  'lensing_efficiency_refinement': 1,
                  'nonlimber_zmax': 4.5}
    info = {'likelihood': {'like': likelihood},
            'theory': {'camb': {'extra_args': {'kmax': 10}}}}
    finer = {'likelihood': dict(likelihood, accuracyboost=3, internal_accuracyboost=2,
                                lmax=200000, kmax_boltzmann=60.0)}
    scan = cosmolike_post_settings(info, 'like', 'shear', finer)
    scan['lcdm_floor'] = {'integration_accuracy': 0, 'integration_accuracy_ss': 4.0,
                          'integration_accuracy_gs': 1.0, 'integration_accuracy_gg': 1.0}
    layout = cosmolike_post_rows(scan)
    points = [{'w': -1.0}, {'w': -0.9}]
    # every row fails but (0,1,1,1), which sits below the LCDM floor and
    # is therefore ineligible, and the combined (0,4,1,1) row; the stored
    # record claims row 0, (0,1,1,1), so --reselect must move the choice
    # to the eligible passing row
    record = {'probe': 'shear', 'keys': scan['keys'], 'mcmc_controls': scan['mcmc'],
              'reference_controls': scan['reference'],
              'finer_controls': scan['finer_reference'], 'three': scan['three'],
              'caps': scan['caps'], 'floor': list(scan['floor']), 'points': points,
              'threshold': LIMIT, 'post': 0, 'post_controls': layout['settings'][0]}
    for block in ('candidates', 'rungs', 'combined', 'nonlimber', 'nonlimber_combined'):
        record[block] = []
    for index in range(len(layout['settings'])):
        distance = [0.5, 0.5]
        if layout['labels'][index] in ('(0,1,1,1)', 'all three + (0,4,1,1)'):
            distance = [0.1, 0.1]
        row = {'integration': list(layout['integrations'][index]),
               'delta_chi2': distance, 'eligible': True, 'passes': False}
        if index >= len(scan['grid']):
            row['control'] = layout['labels'][index]
        record[layout['row_keys'][index]].append(row)
    path = tmp_path / 'cosmolike_postprocessing.json'
    path.write_text(json.dumps(record))
    result = cosmolike_post_reselect('shear', scan, points, path)
    assert 'all three + (0,4,1,1)' == result['post_label']
    assert '' == result['post_warning']
    assert digest(path) == result['reselected']['from_sha256']
    # other broad points, or a row of another scan: refused
    with pytest.raises(ValueError):
        cosmolike_post_reselect('shear', scan, points[:1], path)
    # another threshold, or another setting of the stored choice: refused
    record['threshold'] = 0.1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        cosmolike_post_reselect('shear', scan, points, path)
    record['threshold'] = LIMIT
    record['post_controls'] = layout['settings'][1]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        cosmolike_post_reselect('shear', scan, points, path)
    record['post_controls'] = layout['settings'][0]
    record['combined'][0]['control'] = 'another row'
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        cosmolike_post_reselect('shear', scan, points, path)


def test_lcdm_post_record_values(tmp_path):
    """The LCDM records: one selected row and one selected line, else refused.

    Arguments:
      tmp_path = pytest fixture: a fresh empty folder for this test.
    """
    import pytest
    native = tmp_path / 'native_integration_selection.txt'
    nonlimber = tmp_path / 'nonlimber_settings_scan.txt'
    boost = tmp_path / 'nonlimber_boost_scan.txt'
    header = ('# integration_accuracy integration_accuracy_ss integration_accuracy_gs '
              'integration_accuracy_gg max_delta_chi2 passes selected\n')
    native.write_text(header + '0 1 1 1 3.1 0 0\n0 4 1 1 0.01 1 1\n')
    nonlimber.write_text('# selected postprocessing setting: lmax_nonlimber 225, '
                         'nonlimber_tolerance_gs 0.0002, nonlimber_tolerance_gg 0.0002\n')
    boost.write_text('# selected postprocessing setting: nonlimber_accuracyboost 1\n')
    records = [native, nonlimber, boost]
    values = lcdm_post_record_values('3x2pt', records)
    assert (0, 4.0, 1.0, 1.0) == (values['integration_accuracy'],
                                  values['integration_accuracy_ss'],
                                  values['integration_accuracy_gs'],
                                  values['integration_accuracy_gg'])
    assert 225 == values['lmax_nonlimber'] and 0.0002 == values['nonlimber_tolerance_gg']
    assert 1.0 == values['nonlimber_accuracyboost']
    # shear: no non-Limber key, and the non-Limber records are not read
    shear = lcdm_post_record_values('shear', [native, tmp_path / 'none', boost])
    for key in values:
        if 'nonlimber' in key:
            assert key not in shear
    # zero or two selected rows, or no selected line: refused
    for table in ('0 4 1 1 0.01 1 0\n', '0 1 1 1 3.1 0 1\n0 4 1 1 0.01 1 1\n'):
        native.write_text(header + table)
        with pytest.raises(ValueError):
            lcdm_post_record_values('3x2pt', records)
    native.write_text(header + '0 4 1 1 0.01 1 1\n')
    boost.write_text('# no selection\n')
    with pytest.raises(ValueError):
        lcdm_post_record_values('3x2pt', records)


def test_lcdm_floor_problems():
    """The LCDM floor: larger is stricter, but the tolerances and the k range."""
    floor = {'integration_accuracy': 0, 'integration_accuracy_ss': 4.0,
             'nonlimber_tolerance_gg': 0.0002, 'lmax_nonlimber': 225,
             'accuracyboost': 1.0, 'kmax_boltzmann': 5.0}
    likelihood = {'integration_accuracy': -3, 'integration_accuracy_ss': 4.0,
                  'nonlimber_tolerance_gg': 0.0, 'lmax_nonlimber': 400,
                  'accuracyboost': 3, 'kmax_boltzmann': 5.0 / 3}
    # exits off, a larger cap, the same k range at a raised accuracyboost
    assert [] == lcdm_floor_problems(likelihood, floor)
    likelihood['nonlimber_tolerance_gg'] = 0.001
    likelihood['integration_accuracy_ss'] = 2.0
    likelihood['kmax_boltzmann'] = 1.0
    problems = lcdm_floor_problems(likelihood, floor)
    assert 3 == len(problems)
    assert problems[0].startswith('integration_accuracy_ss')


def test_cosmolike_post_choice_combined():
    """Combined rows: walked in grid node order; the smallest largest of all rows."""
    import numpy as np
    grid = [(1, 1.0, 1.0, 1.0), (0, 1.0, 1.0, 1.0), (0, 4.0, 1.0, 1.0),
            (0, 0.5, 1.0, 1.0)]
    floor = (0, 1.0, 1.0, 1.0)
    combined = []
    for row in grid:
        combined.append(('all three + ' + str(row), row))
    groups = [('the single controls',
               [('accuracyboost=3', floor), ('lmax=200000', floor)], False),
              ('all three + a grid setting', combined, True)]
    # an intrinsic-alignment tail: every grid row and rung fails with a
    # large largest value; the grid alone would pick row 2 (largest 9e3),
    # the controls alone the rung 4 (largest 30)
    scores = np.array([[1e4, 1.0, 1.0], [1e4, 1.0, 1.0], [9e3, 1.0, 1.0],
                       [1e4, 1.0, 1.0], [30.0, 0.1, 0.1], [1e4, 1.0, 1.0],
                       [0.1, 0.01, 0.01],   # all three + level 1: passes
                       [35.0, 0.1, 0.1],    # all three + (0,1,1,1)
                       [0.3, 0.01, 0.01],   # all three + (0,4,1,1)
                       [0.0, 0.0, 0.0]])    # all three + (0,0.5,1,1): below the floor
    order, eligible, passes, chosen, warning = cosmolike_post_choice(
        scores, grid, floor, groups)
    # the combined rows follow the rungs in the node order of the grid
    assert [3, 1, 2, 0, 4, 5, 9, 7, 8, 6] == order
    assert not eligible[9]
    assert 6 == chosen and '' == warning
    # nothing passes: the combined row with the smallest largest value of
    # all rows wins over the grid-alone pick (row 2) and the rungs
    scores[6] = [0.5, 0.01, 0.01]
    order, eligible, passes, chosen, warning = cosmolike_post_choice(
        scores, grid, floor, groups)
    assert 8 == chosen and not any(passes)
    assert 'all three + a grid setting (4 rows)' in warning and '0: 0.3' in warning


def test_cosmolike_post_choice_nonlimber():
    """Non-Limber rows: caps alone in their order, then cap by cap in node order."""
    import numpy as np
    grid = [(1, 1.0, 1.0, 1.0), (0, 1.0, 1.0, 1.0)]
    floor = (0, 1.0, 1.0, 1.0)
    caps = [('non-Limber 400', floor), ('non-Limber 800', floor)]
    groups = [('the non-Limber caps', caps, False)]
    for cap in (400, 800):
        rows = [(f'all three + non-Limber {cap} + {row}', row) for row in grid]
        groups.append((f'all three + non-Limber {cap} + a grid setting', rows, True))
    # rows: grid 0-1, caps alone 2-3, cap 400 combined 4-5, cap 800
    # combined 6-7; only the cap-800 combined rows pass
    scores = np.array([[9.0] * 3, [9.0] * 3, [5.0] * 3, [4.0] * 3,
                       [0.5] * 3, [0.6] * 3, [0.1] * 3, [0.05] * 3])
    order, eligible, passes, chosen, warning = cosmolike_post_choice(
        scores, grid, floor, groups)
    # level 0 before level 1 inside each grid block; caps ascending
    assert [1, 0, 2, 3, 5, 4, 7, 6] == order
    assert 7 == chosen and '' == warning
    # nothing passes: the smallest largest value over every row
    scores[6] = [0.3] * 3
    scores[7] = [0.25, 0.3, 0.3]
    order, eligible, passes, chosen, warning = cosmolike_post_choice(
        scores, grid, floor, groups)
    assert 7 == chosen and 'the non-Limber caps (2 rows)' in warning


def test_cosmolike_post_settings_nonlimber_caps():
    """3x2pt: reference cap 800 with the exits off; caps below the MCMC cap left out."""
    import pytest
    likelihood = {'accuracyboost': 1.0, 'internal_accuracyboost': 1.0,
                  'integration_accuracy': 0, 'integration_accuracy_ss': 1.0,
                  'integration_accuracy_gs': 1.0, 'integration_accuracy_gg': 1.0,
                  'nonlimber_accuracyboost': 1.0, 'nonlimber_tolerance_gg': 0.001,
                  'nonlimber_tolerance_gs': 0.0002, 'lmax_nonlimber': 500,
                  'lmax': 50000, 'kmax_boltzmann': 5.0, 'pk_z_refinement': 1,
                  'pk_k_refinement': 1, 'fastpt_refinement': 1,
                  'lensing_efficiency_refinement': 1,
                  'nonlimber_zmax': 4.5}
    info = {'likelihood': {'like': likelihood},
            'theory': {'camb': {'extra_args': {'kmax': 10}}}}
    finer = {'likelihood': dict(likelihood, accuracyboost=3, internal_accuracyboost=2,
                                lmax=200000, kmax_boltzmann=60.0)}
    scan = cosmolike_post_settings(info, 'like', '3x2pt', finer)
    for label in ('reference', 'finer_reference'):
        controls = scan[label]['likelihood']
        assert (max(POST_NONLIMBER_CAPS), 0.0, 0.0) == (
            controls['lmax_nonlimber'], controls['nonlimber_tolerance_gg'],
            controls['nonlimber_tolerance_gs'])
    # the caps at least the MCMC cap 500, alone and with every grid row
    caps = [cap for cap in POST_NONLIMBER_CAPS if cap >= 500]
    assert caps == scan['caps']
    assert len(caps) == len(scan['nonlimber'])
    assert len(caps) * len(scan['grid']) == len(scan['nonlimber_combined'])
    assert 0.0 == scan['nonlimber'][0][1]['likelihood']['nonlimber_tolerance_gg']
    # shear: no non-Limber rows, the reference keeps the MCMC cap
    shear = cosmolike_post_settings(info, 'like', 'shear', finer)
    assert [] == shear['caps'] and [] == shear['nonlimber_combined']
    assert 500 == shear['reference']['likelihood']['lmax_nonlimber']
    # an MCMC cap above the reference cap: the reference would be looser
    likelihood['lmax_nonlimber'] = max(POST_NONLIMBER_CAPS) + 200
    with pytest.raises(ValueError):
        cosmolike_post_settings(info, 'like', '3x2pt', finer)


def lcdm_record():
    """Build a plot record of the saved LCDM 3x2pt accuracy scores.

    The LCDM scores are read from the saved N-models score table
    (data_vector/accuracy_nmodels75_example2_seed137.txt, or the run's copy):
    75 rows, first the 50 broad/held points, then the 25 focused points;
    column 0 is Omega_m (checked against the point files) and column 2 the
    delta chi2.

    The record has the layout of results.json, so plot_records() draws the
    LCDM and w0wa rows the same way. The inputs are read as they are on
    disk; one that differs from the last commit gets a warning.

    Returns:
      dict with 'model_label', 'points', 'broad_label', 'selected',
      'focused_delta_chi2', 'broad' and 'omega_as_contours'.

    Raises:
      ValueError when the score table is not 75 x 4, or the scores and
      points are in a different order.
    """
    import numpy as np
    # the run's copies in a run of run_end_to_end.sh (stage 4 writes the
    # scores there), else the committed files
    relative = 'data_vector/accuracy_nmodels75_example2_seed137.txt'
    run = os.environ.get('COCOA_TEST_RUN')
    if run:
        source = Path(run).resolve() / 'tests' / relative
    else:
        source = TESTS / relative
    broad_path = test_input('nmodels_points_example2.npz')
    focused_path = test_input('nmodels_focused_example2.npz')
    contour_path = test_input('fisher_reference/3x2pt/lcdm_accuracy_contours.json')
    for path in (source, broad_path, focused_path, contour_path):
        warn_if_uncommitted(path)
    scores = np.loadtxt(source, ndmin=2)
    if (75, 4) != scores.shape:
        raise ValueError('LCDM saved scores require 75 rows and four columns')
    points = {}
    for label, path in [('broad', broad_path), ('focused', focused_path)]:
        with np.load(path, allow_pickle=False) as saved:
            names = saved['names'].tolist()
            points[label] = []
            for row in saved['values']:
                # {name: value} of one point (i-th name with i-th value)
                points[label].append(dict(zip(names, row.tolist())))
    for index, point in enumerate(points['broad'] + points['focused']):
        if point['omegam'] != scores[index, 0]:
            raise ValueError(f'LCDM score/point ordering differs at row {index}')
    contours = json.loads(contour_path.read_text())['panels']['omegam']
    return {'model_label': 'LCDM 3x2pt', 'points': points,
            'broad_label': 'broad / held mixture', 'selected': 'stored',
            'focused_delta_chi2': {'stored': scores[50:, 2].tolist()},
            'broad': {'selected': {'delta_chi2': scores[:50, 2].tolist()}},
            'omega_as_contours': {'95': contours[0][0], '68': contours[1][0]}}


def control_label(record, label):
    """Return a text label that lists the numerical controls of one setting.

    Arguments:
      record = a results.json record.
      label  = 'selected' or 'post'; the controls are read from record[label +
               '_controls'].

    Returns:
      a three-line string: the label, the global CosmoLike and CAMB controls,
      then the per-probe integration levels, the non-Limber cap and the two
      early-exit tolerances. Records without controls (the saved LCDM
      record) give label + ' (saved ordinary LCDM)'.
    """
    if label + '_controls' not in record:
        return label + ' (saved ordinary LCDM)'
    setting = record[label + '_controls']
    native = setting['likelihood']
    camb = setting['camb']
    controls = (native['accuracyboost'], native['internal_accuracyboost'],
                native['integration_accuracy'], native['lmax'],
                native['kmax_boltzmann'], camb['AccuracyBoost'],
                camb['k_per_logint'], camb['kmax'])
    local = (native['integration_accuracy_ss'], native['integration_accuracy_gs'],
             native['integration_accuracy_gg'], native['lmax_nonlimber'],
             native['nonlimber_tolerance_gg'], native['nonlimber_tolerance_gs'])
    return (label + '\nboost/internal/level/lmax/kmax; CAMB boost/grid/kmax='
            + str(controls) + '\nss/gs/gg/cap/tol_gg/tol_gs=' + str(local))


def figure_helpers():
    """Import the shared plane helpers of shared_test_units.figures.

    --plot runs without cocoa_test_utils, which otherwise puts the
    cosmolike_core folder on sys.path; this function puts it there itself
    (once) before the import.

    Returns:
      (resolve_pairs, pair_coordinates).
    """
    core = str(COCOA / 'external_modules/code/cosmolike_core')
    if core not in sys.path:
        sys.path.insert(0, core)
    from shared_test_units.figures import pair_coordinates, resolve_pairs
    return resolve_pairs, pair_coordinates


def record_labels():
    """Return the axis labels of the record figures, as Cobaya params blocks.

    The latex of every parameter of the project's params yamls
    (likelihood/params_*.yaml), updated with RECORD_LABELS, so no axis
    shows a raw parameter name.
    """
    from cobaya.yaml import yaml_load_file

    labels = {}
    for path in sorted((PROJECT / 'likelihood').glob('params_*.yaml')):
        for name, block in (yaml_load_file(str(path)) or {}).items():
            if isinstance(block, dict) and 'latex' in block:
                labels[name] = {'latex': block['latex']}
    labels.update(RECORD_LABELS)
    return labels


def record_planes(records, pairs=None):
    """Resolve the --pairs planes on the points of every record.

    Arguments:
      records = list of record dicts (results.json or lcdm_record()).
      pairs   = the --pairs text; None selects the default planes, keeping
                those every record's points can build.

    Returns:
      list, one entry per plane: {'tokens': (x, y), 'labels': (x label,
      y label), 'per_record': [resolve_pairs entry of each record]}.

    Raises:
      ValueError when a given pairs text does not resolve on a record, or
      no plane is left.
    """
    resolve_pairs, _ = figure_helpers()
    resolved = []
    for record in records:
        names = list(record['points']['focused'][0])
        resolved.append(resolve_pairs(names=names, spec=pairs, params_info=record_labels()))
    planes = []
    for plane in resolved[0]:
        per_record = []
        for record_planes_list in resolved:
            for candidate in record_planes_list:
                if candidate['tokens'] == plane['tokens']:
                    per_record.append(candidate)
        if len(per_record) == len(records):
            planes.append({'tokens': plane['tokens'], 'labels': plane['labels'],
                           'per_record': per_record})
    if not planes:
        raise ValueError(f'No --pairs plane resolves on the points of every '
                         f'record ({pairs})')
    return planes


def record_point_values(points, names):
    """Return the 2D array (points, names) of a list of {name: value} points.

    Arguments:
      points = list of {name: value} dicts.
      names  = parameter names, in the column order wanted.

    Returns:
      float64 array of shape (len(points), len(names)).
    """
    import numpy as np
    rows = []
    for point in points:
        rows.append([point[name] for name in names])
    return np.asarray(rows, dtype=np.float64)


def saved_record_contours(record):
    """Return {(x, y): {'68': ..., '95': ...}} of the contours a record holds.

    Arguments:
      record = a results.json record or lcdm_record().

    Returns:
      one entry for 'omega_as_contours' (the plane OMEGA_AS_CONTOURS) and
      one for 'pair_contours', when present; {} when the record has none.
    """
    saved = {}
    if 'omega_as_contours' in record:
        saved[OMEGA_AS_CONTOURS] = record['omega_as_contours']
    if 'pair_contours' in record:
        saved[tuple(record['pair_contours']['tokens'])] = record['pair_contours']
    return saved


def plot_records(paths, output, pairs=None):
    """Draw the delta chi2 of each record against x and in each parameter plane.

    One figure row per record. Left panel: delta chi2 of the broad points
    (circles, MCMC setting; squares, postprocessing setting) and of the
    focused points (triangles) against the horizontal coordinate x of the
    first plane, log scale, with LIMIT as a dashed line. Then one panel
    per plane of --pairs (record_planes; default (Omega_m, 10^9 A_s), the
    only default plane the LCDM points carry): the same points colored by
    delta chi2, with the 68% and 95% Fisher contours when the record holds
    them for that plane. The legend sits above the left panel; the script
    fails if it overlaps it.

    Arguments:
      paths  = list of results.json paths (read as they are on disk; one that
               differs from the last commit gets a warning); None = the saved
               LCDM record (lcdm_record()).
      output = figure file to write.
      pairs  = the --pairs text, or None for the default planes.

    Returns:
      nothing. Writes output.

    Raises:
      ValueError when a score is nonfinite or negative, the point counts differ, a plane does not resolve, or the
      legend covers the data.
    """
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm
    _, pair_coordinates = figure_helpers()

    matplotlib.rcParams['mathtext.fontset'] = 'stix'
    matplotlib.rcParams['font.family'] = 'STIXGeneral'
    matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
    matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
    matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
    matplotlib.rcParams['xtick.bottom'] = True
    matplotlib.rcParams['xtick.top'] = False
    matplotlib.rcParams['ytick.right'] = False
    matplotlib.rcParams['axes.edgecolor'] = 'black'
    matplotlib.rcParams['axes.linewidth'] = '1.0'
    matplotlib.rcParams['axes.labelsize'] = 'medium'
    matplotlib.rcParams['axes.grid'] = True
    matplotlib.rcParams['grid.linewidth'] = '0.0'
    matplotlib.rcParams['grid.alpha'] = '0.18'
    matplotlib.rcParams['grid.color'] = 'lightgray'
    matplotlib.rcParams['legend.labelspacing'] = 0.77
    matplotlib.rcParams['savefig.bbox'] = 'tight'
    matplotlib.rcParams['savefig.format'] = 'pdf'
    records = []
    values = []
    for path in paths:
        if path is None:
            record = lcdm_record()
        else:
            warn_if_uncommitted(path)
            record = json.loads(path.read_text())
        records.append(record)
        for label in record['broad']:
            values.extend(record['broad'][label]['delta_chi2'])
        values.extend(record['focused_delta_chi2'][record['selected']])
    values = np.asarray(values)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Plot scores must be finite and nonnegative')
    planes = record_planes(records, pairs)
    floor = max(min(float(values.min()), LIMIT) / 3, 1.e-12)
    ceiling = max(float(values.max()), LIMIT) * 3
    # the shared delta chi2 color scale of the accuracy figures
    # (record_planes above put cosmolike_core on the path)
    from shared_test_units.figures import DELTA_CHI2_COLOR_RANGE
    norm = LogNorm(vmin=DELTA_CHI2_COLOR_RANGE[0], vmax=DELTA_CHI2_COLOR_RANGE[1])
    # one score column and one column per plane; the width per column is
    # that of the two-column figure
    ncols = 1 + len(planes)
    fig, axes = plt.subplots(len(records), ncols,
                             figsize=(11.25 * ncols / 2, 4.17 * len(records)),
                             squeeze=False, constrained_layout=True)
    for row, record in enumerate(records):
        points = record['points']
        focused = points['focused']
        broad = points['broad']
        names = list(focused[0])
        broad_values = record_point_values(broad, names)
        focused_values = record_point_values(focused, names)
        # the horizontal coordinate of the score panel: x of the first plane
        first = planes[0]['per_record'][row]
        broad_x, _ = pair_coordinates(pair=first, values=broad_values)
        focused_x, _ = pair_coordinates(pair=first, values=focused_values)
        focused_scores = record['focused_delta_chi2'][record['selected']]
        for label, marker in [('selected', 'o'), ('post', 's')]:
            if label not in record['broad']:
                continue
            scores = np.asarray(record['broad'][label]['delta_chi2'])
            if (len(broad),) != scores.shape or 25 != len(focused):
                raise ValueError('Score plot requires 25 focused rows and one score per broad row')
            axes[row, 0].scatter(broad_x, np.maximum(scores, floor), c=scores,
                                 norm=norm, cmap='viridis', marker=marker,
                                 label=(record.get('broad_label', 'Broad prior') +
                                        (' (MCMC)' if label == 'selected'
                                         else ' (postprocess)')))
        # one 1-D array in the order broad, then focused
        all_scores = np.concatenate([record['broad']['selected']['delta_chi2'],
                                     focused_scores])
        axes[row, 0].scatter(focused_x, np.maximum(focused_scores, floor),
                             c=focused_scores, marker='^', norm=norm, cmap='viridis',
                             label='Fisher-focused (MCMC)')
        saved = saved_record_contours(record)
        for column, plane in enumerate(planes, start=1):
            entry = plane['per_record'][row]
            end = len(broad) + len(focused)
            for start, stop, marker, shown in [(0, len(broad), 'o', broad_values),
                                               (len(broad), end, '^', focused_values)]:
                # (x, y) of every shown point in the plane
                x, y = pair_coordinates(pair=entry, values=shown)
                colored = axes[row, column].scatter(
                    x, y, c=all_scores[start:stop], norm=norm, cmap='viridis',
                    marker=marker)
            contour = saved.get(tuple(plane['tokens']))
            if contour is not None:
                for probability, style in [('68', '-'), ('95', '--')]:
                    line = np.asarray(contour[probability])
                    axes[row, column].plot(line[:, 0], line[:, 1], color='black',
                                           linewidth=1.8, linestyle=style)
            axes[row, column].set_ylabel(plane['labels'][1], fontsize=24)
            axes[row, column].set_xlabel(plane['labels'][0], fontsize=24)
        axes[row, 0].axhline(LIMIT, color='black', linestyle='--')
        axes[row, 0].set_yscale('log')
        axes[row, 0].set_ylim(floor, ceiling)
        axes[row, 0].set_ylabel(r'$\Delta\chi^2$', fontsize=24)
        axes[row, 0].set_title(record['model_label'], fontsize=19)
        axes[row, 0].set_xlabel(planes[0]['labels'][0], fontsize=24)
        for axis in axes[row]:
            axis.tick_params(axis='both', labelsize=19)
        legend = axes[row, 0].legend(loc='lower center', bbox_to_anchor=(.5, 1.06),
                                     frameon=False, fontsize=12, ncol=3)
        fig.canvas.draw()
        if legend.get_window_extent().overlaps(axes[row, 0].get_window_extent()):
            raise ValueError('Legend overlaps the score panel')
    fig.colorbar(colored, ax=axes[:, 1:], label=r'$\Delta\chi^2$', extend='both')
    fig.savefig(output, dpi=180)
    plt.close(fig)


def record_contours(probe, metadata, pairs=None):
    """Return the record entry with the Fisher ellipses of the first plane.

    The plane is the first one of --pairs that the Fisher names build
    (resolve_pairs; default omegam:As_1e9). Its ellipses are saved under
    'omega_as_contours' for the plane OMEGA_AS_CONTOURS, else under
    'pair_contours' together with the two names.

    Arguments:
      probe    = 'shear' or '3x2pt'.
      metadata = reference.json contents (names and center).
      pairs    = the --pairs text, or None for the default planes.

    Returns:
      {'omega_as_contours': contours} or {'pair_contours': {'tokens':
      [x, y], '68': ..., '95': ...}}; {} when no plane resolves.
    """
    resolve_pairs, _ = figure_helpers()
    planes = resolve_pairs(names=metadata['names'], spec=pairs)
    if not planes:
        return {}
    plane = planes[0]
    ellipses = contours(probe, metadata, plane)
    if OMEGA_AS_CONTOURS == tuple(plane['tokens']):
        return {'omega_as_contours': ellipses}
    ellipses['tokens'] = list(plane['tokens'])
    return {'pair_contours': ellipses}


def contours(probe, metadata, plane=None):
    """Return the 68% and 95% Fisher ellipses in one parameter plane.

    Takes the 2 x 2 block C of the bounded Fisher covariance for the two
    columns of the plane, mapped to the plotted coordinates as T C T^T
    (resolve_pairs; T is the identity for two plain columns, so the block
    is used as it is).

    Taking the block of the covariance marginalizes over every other
    parameter: for a Gaussian, the marginal covariance of two parameters
    is their block of the full covariance. The inverse of the 2 x 2 block
    of the Fisher matrix would instead fix the others.

    With that matrix = L L^T (Cholesky), the points center + r L u, u on
    the unit circle, form the ellipse of squared distance r^2; r^2 is the
    chi2 quantile with two degrees of freedom (2.28 at 68%, 5.99 at 95%).

    Arguments:
      probe    = 'shear' or '3x2pt'.
      metadata = reference.json contents (names and center).
      plane    = one entry of resolve_pairs on metadata['names']; None selects
                 (omegam, As_1e9).

    Returns:
      {'68': 257 [x, y] pairs, '95': 257 pairs}; the first and last pair
      coincide, so the curve is closed.
    """
    import numpy as np
    from scipy.stats import chi2
    resolve_pairs, _ = figure_helpers()
    names = metadata['names']
    if plane is None:
        plane = resolve_pairs(names=names, spec=':'.join(OMEGA_AS_CONTOURS))[0]
    covariance = np.loadtxt(REFERENCE / probe / 'bounded_covariance.txt')
    indices = list(plane['columns'])
    # np.ix_ selects the rows and the columns in indices: the 2 x 2 block
    covariance = covariance[np.ix_(indices, indices)]
    center = np.asarray(metadata['center'])[indices]
    transform = plane['transform']
    if not np.array_equal(transform, np.eye(2)):
        # a plane with an alias: the plotted covariance and center
        covariance = transform @ covariance @ transform.T
        center = transform @ center
    angle = np.linspace(0, 2 * np.pi, 257)
    circle = np.array([np.cos(angle), np.sin(angle)])
    root = np.linalg.cholesky(covariance)
    result = {}
    for probability in ('68', '95'):
        radius2 = chi2.ppf(float(probability) / 100, df=2)
        ellipse = center[:, None] + np.sqrt(radius2) * root @ circle
        result[probability] = ellipse.T.tolist()
    return result


def main():
    """Parse the options and run one stage (see the module docstring).

    Order of the work:
      - --worker runs at once; then come the MPI checks, --plot and the
        thread checks;
      - --retime and --preflight run with their own preparation
        (run_retime, run_preflight); --points writes the point banks;
      - the other modes read the configuration and the ladder;
        --validate-production, --apply-selection, --check-receipts and
        --replay end there or after reading the banks, --dry-run after the
        LCDM start check;
      - the rest reads the banks and the provenance and runs
        --cosmolike-postprocessing (no receipt needed) or --run, which
        checks the preflight receipt and the run's own paired measurements;
        --check-receipts only reports whether these two match.

    Returns:
      nothing. With MPI, only rank 0 writes files and prints.

    Raises:
      SystemExit (argparse) for an invalid option combination; ValueError
      when a thread variable, the preflight receipt or the recorded timings
      fail their checks.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', choices=(*PROBES, 'both'), default='shear',
                        help='Use both with --preflight or --retime to share the MPI allocation')
    modes = parser.add_mutually_exclusive_group(required=True)
    for option in ('dry-run', 'preflight', 'points', 'retime', 'run', 'plot',
                   'validate-production', 'apply-selection', 'replay',
                   'check-receipts', 'cosmolike-postprocessing'):
        modes.add_argument('--' + option, action='store_true')
    modes.add_argument('--worker', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--work', type=Path, default=WORK,
                        help='Temporary vectors under the active run, or '
                             'chains/w0wa_accuracy for standalone commands')
    parser.add_argument('--fisher-input', type=Path)
    parser.add_argument('--lcdm-record', type=Path)
    parser.add_argument('--lcdm-example', type=Path, default=None,
                        help='LCDM example yaml (default the baseline yamls '
                             'tests/baseline_yamls/mcmc/EXAMPLE_MCMC1.yaml shear, '
                             'EXAMPLE_MCMC2.yaml 3x2pt)')
    parser.add_argument('--pairs', default=None,
                        help='Parameter planes x:y,... of the records and the --plot '
                             'figure (default omegam:As_1e9,w:wa; planes the points '
                             'lack are left out)')
    parser.add_argument('--mpi', action='store_true',
                        help='Distribute preflight, paired timing, scoring or postprocessing')
    parser.add_argument('--yaml', type=Path, default=None,
                        help='--apply-selection: yaml to report on or write (default '
                             'the user\'s example mcmc/EXAMPLE_MCMC3.yaml shear, '
                             'EXAMPLE_MCMC4.yaml 3x2pt; never a baseline yaml); '
                             '--validate-production: yaml to check (default the '
                             'baseline copy)')
    parser.add_argument('--change-log', type=Path, default=None,
                        help='--apply-selection: tab-separated log of every change '
                             '(or recommendation)')
    parser.add_argument('--write-yamls', action='store_true',
                        help='--apply-selection: write the yaml (default: report '
                             'the changes only)')
    parser.add_argument('--reuse-rows-from', type=Path, default=None,
                        help='--run and --cosmolike-postprocessing: the previous broad '
                             'bank (prior_25.txt); a missing broad reference reuses the '
                             'stored rows of that bank and evaluates only the new rows')
    parser.add_argument('--reselect', action='store_true',
                        help='--cosmolike-postprocessing: no model; pick the row again '
                             'from the distances of the stored '
                             'cosmolike_postprocessing.json with the current eligibility '
                             'rules and rewrite the records')
    parser.add_argument('--recompute-references', action='store_true',
                        help='--run and --cosmolike-postprocessing: compute their '
                             'references again and rewrite their entries of the '
                             'reference store')
    args = parser.parse_args()
    if args.recompute_references and not (args.run or args.cosmolike_postprocessing):
        parser.error('--recompute-references belongs to --run and '
                     '--cosmolike-postprocessing')
    if args.reselect and not args.cosmolike_postprocessing:
        parser.error('--reselect belongs to --cosmolike-postprocessing')
    if args.reselect and (args.mpi or args.recompute_references or args.reuse_rows_from):
        parser.error('--reselect evaluates nothing: no --mpi, --recompute-references '
                     'or --reuse-rows-from')
    if args.write_yamls and not args.apply_selection:
        parser.error('--write-yamls belongs to --apply-selection')
    # A worker process evaluates one request and never touches MPI; it can
    # inherit the launcher's variables, so it runs before the MPI checks.
    if args.worker:
        worker(json.loads(args.worker.read_text()), args.output)
        return
    mpi_comm = None
    if args.mpi:
        # importing mpi4py.MPI starts MPI; COMM_WORLD holds every rank
        # that mpirun started
        from mpi4py import MPI
        mpi_comm = MPI.COMM_WORLD
    # rank 0 (or the single process) prints and writes the files
    root = mpi_comm is None or 0 == mpi_comm.Get_rank()
    # MPI launchers put the number of ranks in each rank's environment:
    # Open MPI (OMPI_COMM_WORLD_SIZE), MPICH and Intel MPI (PMI_SIZE), PMIx
    # (PMIX_SIZE), MVAPICH2 (MV2_COMM_WORLD_SIZE). Several ranks without
    # --mpi would each run the whole stage.
    launched = 1
    for key in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'PMIX_SIZE', 'MV2_COMM_WORLD_SIZE'):
        launched = max(launched, int(os.environ.get(key, '1')))
    if mpi_comm is None and 1 < launched:
        parser.error('Use --mpi when the script runs under mpirun')
    if args.mpi and not (args.preflight or args.retime or args.run
                         or args.cosmolike_postprocessing):
        parser.error('--mpi requires --preflight, --retime, --run '
                     'or --cosmolike-postprocessing')
    if args.plot:
        if '3x2pt' != args.probe:
            parser.error('--plot currently compares tracked 3x2pt LCDM and w0wa records')
        plot_records([args.lcdm_record, args.output / args.probe / 'results.json'],
                     args.output / args.probe / 'lcdm_w0wa_accuracy.png',
                     pairs=args.pairs)
        return
    # One BLAS thread per rank: OpenBLAS, MKL, Accelerate (veclib) and
    # numexpr would otherwise start thread pools beside the OpenMP team.
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                'NUMEXPR_NUM_THREADS'):
        if '1' != os.environ.get(key):
            raise ValueError(f'Set {key}=1 before starting Python')
    if 1 > int(os.environ['OMP_NUM_THREADS']):
        raise ValueError('OMP_NUM_THREADS must be positive')
    if args.probe == 'both' and (not (args.preflight or args.retime)
                                 or args.lcdm_example is not None):
        parser.error('--probe both requires --preflight or --retime with baseline examples')
    if args.retime:
        run_retime(args=args, mpi_comm=mpi_comm)
        return
    if args.preflight:
        run_preflight(args, mpi_comm)
        return
    if args.points:
        if args.fisher_input is None:
            parser.error('--points requires --fisher-input with a certified reference')
        dependencies()
        from mcmc_w0wa_fisher import bank as build_bank
        build_bank(probe=args.probe, reference=args.fisher_input,
                   output=REFERENCE / args.probe)
        return
    info, like = configuration(args.probe)
    ladder, finer = candidates(info, like, args.probe, args.lcdm_example)
    if args.validate_production:
        record_path = args.output / args.probe / 'results.json'
        committed(record_path)
        # the baseline copy (info) by default, the yaml the records were
        # made with; --yaml checks another file, such as the user's
        # example mcmc/EXAMPLE_MCMC<n>.yaml
        production_info = info
        if args.yaml is not None:
            production_info, _ = configuration(args.probe, args.yaml)
        validate_production(args.probe, production_info, like,
                            json.loads(record_path.read_text()), args.yaml)
        print('Production numerical controls equal the committed selection')
        return
    if args.apply_selection:
        # the record of --output, committed or not (a new --run): its
        # selected controls are the new defaults of the w0wa example
        from apply_selected_settings import apply_settings
        record_path = args.output / args.probe / 'results.json'
        record = json.loads(record_path.read_text())
        target = args.yaml
        if target is None:
            target = PROJECT / 'mcmc' / f'EXAMPLE_MCMC{PROBES[args.probe]}.yaml'
        # the target's own values (resolved with its class yaml) decide
        # which controls change; the baseline copy the selection computed
        # with is not the file written
        target_info, _ = configuration(args.probe, target)
        # only the controls whose selected value differs from the value the
        # target runs with (its own or the class yaml default) are written;
        # a control left to the class yaml stays there when it is unchanged
        native = {}
        camb = {}
        for block, key, _, selected in selection_differences(target_info, like, record):
            if block.startswith('likelihood'):
                native[key] = selected
            else:
                camb[key] = selected
        selection = f'test_w0wa_accuracy.py --run ({args.probe})'
        if not native and not camb:
            print(f'{target} runs the selection of {record_path}')
        # without --write-yamls the changes are only reported (RECOMMENDED)
        if native:
            apply_settings(target, ('likelihood', like), native, selection, args.change_log,
                           args.write_yamls)
        if camb:
            apply_settings(target, ('theory', 'camb', 'extra_args'), camb, selection,
                           args.change_log, args.write_yamls)
        return
    if args.check_receipts:
        # Check the current local measurements without starting a model.
        source = provenance(args.probe, info, ladder, finer)
        out = args.output.resolve() / args.probe
        points = bank(args.probe, info)
        _, timing_error = read_paired_timings(
            path=paired_timing_path(probe=args.probe, work=args.work),
            source=source,
            ladder=ladder,
            focused=points['focused'],
        )
        checks = [('preflight', receipt_problem(
                       out / 'preflight' / 'runtime_preflight.json', source, ladder,
                       finer)),
                  ('timing', timing_error)]
        for label, problem in checks:
            if problem is None:
                print(f'w0wa receipts {args.probe}: {label} match')
            else:
                print(f'w0wa receipts {args.probe}: {label} repeat: {problem}')
        return
    if args.replay:
        # bank() redraws both banks from the certified reference with the
        # shared draw and requires the committed rows (no model runs)
        points = bank(args.probe, info)
        print(f'{args.probe}: reproduced {len(points["focused"])} Fisher-region and '
              f'{len(points["broad"])} broad-prior points')
        return
    lcdm_start = verify_lcdm_start(args.probe, args.lcdm_example)
    if args.dry_run:
        print(json.dumps({'configuration': info, 'candidates': ladder, 'finer': finer,
                          'frozen_lcdm_start': lcdm_start,
                          'cosmolike_postprocessing': cosmolike_post_settings(
                              info, like, args.probe, finer),
                          'lcdm_postprocessing_floor_records': list(LCDM_POST_RECORDS)},
                         indent=2, default=str))
        return
    points = bank(args.probe, info)
    source = provenance(args.probe, info, ladder, finer)
    if args.cosmolike_postprocessing:
        # The scan reports a postprocessing setting and never writes a yaml.
        scan = cosmolike_post_settings(info, like, args.probe, finer)
        # the LCDM postprocessing setting, read from its committed records,
        # is a floor of every row of the scan
        scan['lcdm_floor'] = lcdm_post_floor(args.probe, args.lcdm_example)
        out = args.output.resolve() / args.probe
        if args.reselect:
            # no model: the stored distances with the current rules
            record = cosmolike_post_reselect(args.probe, scan, points['broad'],
                                             out / 'cosmolike_postprocessing.json')
        else:
            # the references are reused from the store when their key matches
            from shared_test_units import reference_store
            store = reference_store.open_store(tests_dir=TESTS, producer=SCRIPT,
                                               recompute=args.recompute_references)
            work = args.work.resolve() / args.probe / 'cosmolike_postprocessing'
            work.mkdir(parents=True, exist_ok=True)
            old_rows = None
            if args.reuse_rows_from is not None:
                old_rows = reference_store.read_point_table(args.reuse_rows_from)
            record = cosmolike_post_scan(args.probe, like, scan, points['broad'], store,
                                         work, mpi_comm, root, old_rows)
            if root:
                record['provenance'] = source
        if root:
            out.mkdir(parents=True, exist_ok=True)
            (out / 'cosmolike_postprocessing.json').write_text(
                json.dumps(record, indent=2) + '\n')
            text = '\n'.join(cosmolike_post_lines(record)) + '\n'
            (out / 'cosmolike_postprocessing.txt').write_text(text)
            if 'COCOA_TEST_RUN' in os.environ:
                # every row of the record in row order: the two for clauses
                # nest as loops do, blocks outside and rows inside
                rows = [row for block in ('candidates', 'rungs', 'combined', 'nonlimber',
                                          'nonlimber_combined') for row in record[block]]
                selected = rows[record['post']]
                print(f'      Selected postprocessing setting: {record["post_label"]}')
                print(f'      {len(selected["delta_chi2"])} broad points · maximum Δχ² '
                      f'{selected["max_delta_chi2"]:.3g} · '
                      f'{selected["failures"]} at or above {LIMIT:g}', flush=True)
                if record['post_warning']:
                    print(record['post_warning'], flush=True)
            else:
                print(text, flush=True)
        return
    out = args.output.resolve() / args.probe
    timing_path = paired_timing_path(probe=args.probe, work=args.work)
    receipt_path = args.output / args.probe / 'preflight' / 'runtime_preflight.json'
    problem = receipt_problem(receipt_path, source, ladder, finer)
    if problem is not None:
        raise ValueError(problem)
    if args.run:
        costs_by_setting, problem = read_paired_timings(
            path=timing_path,
            source=source,
            ladder=ladder,
            focused=points['focused'],
            mpi_comm=mpi_comm,
        )
        if problem is not None:
            raise ValueError(problem)
    out.mkdir(parents=True, exist_ok=True)
    # the evaluation files of --retime and --run (not records)
    work = args.work.resolve() / args.probe
    work.mkdir(parents=True, exist_ok=True)
    # The references: reused from the project's store when their key
    # matches, otherwise evaluated below and written into the store.
    from shared_test_units import reference_store
    store = reference_store.open_store(tests_dir=TESTS, producer=SCRIPT,
                                       recompute=args.recompute_references)
    from shared_test_units import w0wa_jobs
    references = stored_references(args.probe, like, ladder, finer, points, store)
    references = w0wa_jobs.previous_references(
        references=references,
        store=store,
        step=f'w0wa_run_{args.probe}',
        comm=mpi_comm,
    )
    if root:
        for label, rows in REFERENCE_JOBS:
            print(f'reference {label} ({rows} rows): {references[label]["key"]["reason"]}',
                  flush=True)
    # Focused rows: the high and finer references (when not stored) and
    # every ladder candidate. The last ladder entry is the high reference.
    jobs = []
    for label, rows in REFERENCE_JOBS:
        if 'focused' == rows and references[label]['entry'] is None:
            jobs.append({'probe': args.probe, 'setting': references[label]['setting'],
                         'rows': points['focused'], 'target': work / (label + '.npz')})
    for name, setting in ladder[:-1]:
        jobs.append({'probe': args.probe, 'setting': setting, 'rows': points['focused'],
                     'target': work / (name + '.npz')})
    # A broad comparison can start while the focused candidates run.
    # On one rank keep the early stop. A partial row replacement also
    # keeps its own ordered check of the old and new rows.
    pooled = (mpi_comm is not None and mpi_comm.Get_size() > 1
              and args.reuse_rows_from is None)
    if pooled:
        if references['broad_finer']['entry'] is None:
            jobs.append({'probe': args.probe, 'setting': finer,
                         'rows': points['broad'], 'target': work / 'broad_finer.npz'})
        for name, setting in ladder:
            jobs.append({'probe': args.probe, 'setting': setting,
                         'rows': points['broad'], 'target': work / (name + '_broad.npz'),
                         'speculative': True})
        measured = w0wa_jobs.evaluate_pool(
            jobs=jobs,
            comm=mpi_comm,
            cost=_row_cost,
            evaluate=evaluate_all,
        )
    else:
        measured = evaluate_all_rows(jobs, mpi_comm)

    # Output file name -> result, so each reference finds its job.
    focused_results = {}
    for index in range(len(jobs)):
        focused_results[jobs[index]['target'].name] = measured[index]
    # the base candidate is always measured: it lends a stored reference
    # its precision and mask after the stored digests are checked
    anchor = focused_results[ladder[0][0] + '.npz']
    for label in ('high', 'finer', 'broad_finer'):
        current = references[label]
        if not w0wa_jobs.previous_matches(reference=current, anchor=anchor):
            job = {'probe': args.probe, 'setting': current['setting'],
                   'rows': points[current['rows']], 'target': work / (label + '.npz')}
            if pooled or label != 'broad_finer':
                retry = evaluate_all_rows(jobs=[job], mpi_comm=mpi_comm)
                focused_results[job['target'].name] = retry[0]
    reference = reference_result(references['high'], focused_results.get('high.npz'),
                                 anchor, store, root)
    refined = reference_result(references['finer'], focused_results.get('finer.npz'),
                               anchor, store, root)
    stability = distances(reference, refined)
    import numpy as np
    if root:
        np.savetxt(out / 'reference_stability.txt', stability, fmt='%.17g')
        # a report only: the selection does not read it
        print(f'reference stability (high against finer): maximum delta chi2 '
              f'{float(np.max(stability)):.4g}, median {float(np.median(stability)):.4g} '
              f'over the {len(stability)} focused rows (every row: '
              f'{out / "reference_stability.txt"})', flush=True)
    scores = {}
    for name, setting in ladder[:-1]:
        scores[name] = distances(focused_results[name + '.npz'], refined).tolist()
    scores[ladder[-1][0]] = stability.tolist()
    # Broad rows for the base and every affordable candidate decide the
    # median gain; postprocessing() then walks the ladder for the post setting.
    base, cheap = affordable(scores, costs_by_setting, ladder)
    # dict() of (name, setting) pairs gives the lookup table {name: setting}
    settings = dict(ladder)
    broad_names = [base] + cheap
    broad_measured = None
    if references['broad_finer']['entry'] is None and args.reuse_rows_from is not None:
        broad_measured = reused_reference(
            args.probe, like, 'broad_finer', finer, points['broad'],
            reference_store.read_point_table(args.reuse_rows_from), store, work,
            mpi_comm, root)
    if pooled:
        broad_results = focused_results
        for name in broad_names:
            w0wa_jobs.prediction(broad_results[name + '_broad.npz'])
    else:
        jobs = []
        if references['broad_finer']['entry'] is None and broad_measured is None:
            jobs.append({'probe': args.probe, 'setting': finer, 'rows': points['broad'],
                         'target': work / 'broad_finer.npz'})
        for name in broad_names:
            jobs.append({'probe': args.probe, 'setting': settings[name],
                         'rows': points['broad'], 'target': work / (name + '_broad.npz')})
        measured = evaluate_all_rows(jobs, mpi_comm)
        broad_results = {}
        for index in range(len(jobs)):
            broad_results[jobs[index]['target'].name] = measured[index]
    if broad_measured is None:
        broad_measured = broad_results.get('broad_finer.npz')
    broad_reference = reference_result(
        references['broad_finer'], broad_measured,
        broad_results[base + '_broad.npz'], store, root)
    broad_scores = {}
    broad_costs = {}
    for name in broad_names:
        broad_scores[name] = distances(broad_results[name + '_broad.npz'], broad_reference)
        broad_costs[name] = broad_results[name + '_broad.npz']['costs']
    selected = select(scores, broad_scores, base, cheap)
    post, post_warning = postprocessing(
        args.probe, ladder, selected, points, broad_reference, broad_scores,
        broad_costs, work, mpi_comm, prepared=broad_results if pooled else None)
    if root and post_warning:
        print(post_warning)
    gains = {}
    for name in cheap:
        gains[name] = median_gain(scores, broad_scores, base, name)
    broad = {}
    for label, name in [('base', base), ('selected', selected), ('post', post)]:
        distance = broad_scores[name]
        broad[label] = {'delta_chi2': distance.tolist(),
                        'failures': int(np.count_nonzero(distance >= LIMIT)),
                        'paired_seconds': broad_costs[name].tolist()}
    lcdm_base = np.mean(costs_by_setting['base']['lcdm_paired_seconds'], axis=0)
    lcdm_selected = np.mean(
        costs_by_setting[selected]['lcdm_paired_seconds'], axis=0)
    report = {'model_label': 'w0wa ' + args.probe,
              'points': {'focused': points['focused'], 'broad': points['broad']},
              # the contours of the first --pairs plane, under the key
              # record_contours chooses ('omega_as_contours' by default);
              # ** copies the one entry of the returned dict into this one
              **record_contours(args.probe, points['metadata'], args.pairs),
              'lcdm_selected_over_base_component_cost':
              (lcdm_selected / lcdm_base).tolist(),
              'provenance': source, 'base': base, 'selected': selected,
              # every CosmoLike and CAMB setting of every candidate and of
              # the finer reference, class defaults included (the
              # likelihood block is resolved by update_info), and the CAMB
              # theory options outside extra_args
              'candidate_settings': settings, 'finer_setting': finer,
              'camb_theory_options': camb_theory_options(info),
              'selected_controls': settings[selected], 'post': post,
              'post_controls': settings[post], 'post_warning': post_warning,
              'focused_delta_chi2': scores, 'broad': broad,
              'affordable': cheap, 'median_gain': gains, 'gain_limit': GAIN_LIMIT,
              'reference_stability': stability.tolist(), 'threshold': LIMIT,
              # every store entry of the references, reused or written
              'reference_store': store['used']}
    if root:
        (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
        if 'COCOA_TEST_RUN' in os.environ:
            maximum = max(scores[selected])
            count = len(scores[selected])
            failed = sum(value >= LIMIT for value in scores[selected])
            print(f'      Selected w0wa setting: {selected}')
            print(f'      Focused points: {count} checked, {count - failed} passed, '
                  f'{failed} failed · maximum Δχ² {maximum:.3g} (limit {LIMIT:g})')
            print(f'      {len(broad_scores[selected])} broad points · maximum Δχ² '
                  f'{max(broad_scores[selected]):.3g} · '
                  f'{broad["selected"]["failures"]} at or above {LIMIT:g}', flush=True)


if '__main__' == __name__:
    main()
