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
    time (focused_25_joint.txt in the Fisher reference folder).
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
  2. --retime: CosmoLike and CAMB times, in one process (timing.json).
  3. --run: focused and broad prediction distances and the selection
     (MPI allowed; results.json and reference_stability.txt).
--run requires the preflight receipt and timing.json of the same
computation identity (computation_identity: the compiled code, the
likelihood, the data, the candidate ladder and the thread counts). It
reads them whether or not they are committed and prints a warning for a
file that differs from the last commit; commit the reviewed records.
--check-receipts (no model) prints, per receipt, "match" or "repeat" with
the reason: run_end_to_end.sh repeats --preflight and --retime only when
it reads "repeat".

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

MPI launch (N ranks with T threads each; mpi4py aborts every rank when one
fails). macOS:
  OMP_NUM_THREADS=T mpirun -n N --bind-to none python -m mpi4py \
      projects/des_y3/tests/data_vector/test_w0wa_accuracy.py --probe P --run --mpi
Linux (each rank and its worker processes keep their own T cores):
  OMP_NUM_THREADS=T "${CONDA_PREFIX}"/bin/mpirun -n N --oversubscribe \
      --mca pml ob1 --mca btl vader,tcp,self \
      --bind-to core:overload-allowed --map-by numa:pe=T python -m mpi4py \
      projects/des_y3/tests/data_vector/test_w0wa_accuracy.py --probe P --run --mpi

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
# It holds only the records (results.json, timing.json, the preflight
# receipt, reference_stability.txt).
OUTPUT = SCRIPT.with_name('w0wa_accuracy')
# Default --work folder: the data-vector file of every evaluation job, which
# the worker processes write and the driver reads back. These files are not
# records; chains/ keeps them out of git. One subfolder per probe.
WORK = PROJECT / 'chains' / 'w0wa_accuracy'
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
    'lmax_nonlimber', 'lmax', 'kmax_boltzmann', 'pk_z_refinement', 'nonlimber_zmax',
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
      path = another yaml of the same probe (the --yaml target of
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
      path = the --lcdm-example yaml, or None (lcdm_example()).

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
      info = Cobaya input from configuration().
      like = likelihood name from configuration().
      probe = 'shear' or '3x2pt'.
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
      path = the --lcdm-example yaml; None selects the baseline copy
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
      info = Cobaya input of the w0wa example (configuration()).
      path = the --lcdm-example yaml, or None (lcdm_example()).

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
      path = the --lcdm-example yaml, or None (lcdm_example()).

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
    of every focused row. Both banks are then drawn again from their fixed
    seeds and must come out identical, rejection counts included, so the
    stored files cannot differ from the documented procedure.

    Arguments:
      probe = 'shear' or '3x2pt'.
      info = Cobaya input from configuration(); its params and prior blocks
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
        # "" when the row (Fisher name order) is inside the MCMC prior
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
    and caches excluded (BUILD_SUFFIXES, .git, build/, __pycache__). The
    project yamls go to a separate 'raw_sources' entry: computation_identity()
    drops it, so editing a yaml comment does not void the recorded times,
    while 'prior_physics_sha256' still catches a change of priors or
    physics. The candidate hashes and the thread counts complete the record.

    Arguments:
      probe = 'shear' or '3x2pt'.
      info = Cobaya input (not read; kept for the call signature).
      ladder = (name, setting) pairs from candidates().
      finer = the finer reference setting.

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


def computation_identity(record):
    """Return the part of a provenance record the computation depends on.

    Arguments:
      record = a provenance() record.

    Returns:
      a new dict with the digests of the files under COMPUTATION_ROOTS, the
      prior and physics hash, the candidate and finer settings and the
      thread counts. The test scripts, shared_test_units, the point samples
      and the project yaml text are left out: the preflight and the
      recorded times are checked against this part only.
    """
    files = {}
    for path in sorted(record['files']):
        if path.startswith(COMPUTATION_ROOTS):
            files[path] = record['files'][path]
    return {'files': files,
            'prior_physics_sha256': record['prior_physics_sha256'],
            'candidates': record['candidates'],
            'finer': record['finer'],
            'omp_threads': record['omp_threads'],
            'blas_threads': record['blas_threads']}


def worker(request, output):
    """Evaluate one setting at a list of points in this process and save it.

    Runs in a fresh process started by evaluate(), so every setting starts
    with empty CosmoLike and CAMB caches. Builds the Cobaya model with the
    setting, runs one warm-up evaluation (first-time allocations stay out of
    the timings), and checks the OpenMP thread count, the mask and the
    precision matrix, and that the likelihood and CAMB really run with the
    requested controls (readback). Then evaluates every row with
    cached=False and records the data vector and the pair (CosmoLike
    seconds, CAMB seconds) from Cobaya's timers.

    Arguments:
      request = {'probe', 'setting', 'rows', 'warmup'} read from the JSON
                request file; rows = list of {name: value} points.
      output = .npz file to write.

    Returns:
      nothing. Writes output with vectors (rows x N), precision (N x N),
      costs (rows x 2, seconds), mask (N) and readback (JSON text).

    Raises:
      ValueError when a check fails (nonfinite prediction, readback or shape
      differs, wrong nonlinear model or N_eff); AssertionError when the mask
      changes between rows.
    """
    # dependencies() returns (u, np, update_info, yaml_load_file,
    # Parameterization, Prior); the worker needs only the first two.
    loaded = dependencies()
    u = loaded[0]
    np = loaded[1]
    from shared_test_units.projection_suites import (
        _interface, _masked_vector_fn, _check_native_threads)
    ci = _interface(u)
    read = _masked_vector_fn(u, ci)
    info, like_name = configuration(request['probe'])
    setting = request['setting']
    info['likelihood'][like_name].update(setting['likelihood'])
    info['theory']['camb']['extra_args'].update(setting['camb'])
    vectors = []
    costs = []
    with u.make_model(info) as model:
        like = model.likelihood[like_name]
        camb_parts = []
        for name, component in model.theory.items():
            if 'camb' == name or name.startswith('camb.'):
                camb_parts.append(component)
        if not camb_parts:
            raise ValueError('CAMB timers missing')
        warm = model.logposterior(request['warmup'], cached=False)
        if not np.isfinite(warm.logpost):
            raise ValueError('Nonfinite warm-up prediction')
        _check_native_threads(ci=ci, expected=int(os.environ['OMP_NUM_THREADS']))
        precision = np.asarray(ci.get_inv_cov_masked())
        mask = np.asarray(ci.get_mask())
        if (mask.ndim != 1 or not np.isin(mask, [0, 1]).all()
                or precision.shape != (len(mask), len(mask))
                or not np.isfinite(precision).all()):
            raise ValueError('Runtime mask and retained precision shape disagree')
        controls = ('accuracyboost', 'internal_accuracyboost', 'integration_accuracy',
                    'integration_accuracy_ss', 'integration_accuracy_gs',
                    'integration_accuracy_gg', 'lmax', 'kmax_boltzmann',
                    'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs',
                    'lmax_nonlimber', 'use_emulator', 'non_linear_emul', 'IA_model',
                    'data_file', 'path')
        for key in controls:
            value = setting['likelihood'][key]
            if getattr(like, key) != value:
                raise ValueError(f'Likelihood readback differs: {key}')
        _, transfer = model.theory['camb.transfers'].get_CAMB_transfers()
        params = transfer.Params
        if (params.Accuracy.AccuracyBoost != setting['camb']['AccuracyBoost'] or
            params.Transfer.k_per_logint != setting['camb']['k_per_logint'] or
            params.Transfer.kmax < setting['camb']['kmax']):
            raise ValueError('CAMB numerical readback differs')
        for index, point in enumerate(request['rows']):
            # Cobaya timers accumulate (time_sum); the time of this row is the
            # difference of the sums before and after it. CAMB time adds every
            # CAMB component (sum over a generator of the parts' sums).
            native_before = like.timer.time_sum
            camb_before = sum(part.timer.time_sum for part in camb_parts)
            result = model.logposterior(point, cached=False)
            pair = [like.timer.time_sum - native_before,
                    sum(part.timer.time_sum for part in camb_parts) - camb_before]
            vector = np.asarray(read(), dtype=np.float64)
            if not np.isfinite(result.logpost) or not np.isfinite(vector).all():
                raise ValueError(f'Nonfinite prediction at exact row {index}: {point}')
            if not np.array_equal(precision, np.asarray(ci.get_inv_cov_masked())):
                raise ValueError('Survey precision changed across rows')
            if vector.shape != (len(mask),):
                raise ValueError('Runtime full vector shape differs from the mask')
            np.testing.assert_array_equal(mask, np.asarray(ci.get_mask()))
            vectors.append(vector.copy())
            costs.append(pair)
    readback = {'native': {}, 'CAMB': {
        'AccuracyBoost': params.Accuracy.AccuracyBoost,
        'k_per_logint': params.Transfer.k_per_logint,
        'effective_kmax': params.Transfer.kmax,
        'nnu': params.N_eff,
        'nonlinear_model': str(type(params.NonLinearModel)),
        'halofit_version': params.NonLinearModel.halofit_version},
        'omp_threads': int(os.environ['OMP_NUM_THREADS'])}
    if not np.isclose(params.N_eff, setting['camb']['nnu'], rtol=0, atol=1.e-12):
        raise ValueError('Runtime CAMB neutrino convention differs')
    if params.NonLinearModel.halofit_version != 'mead2020':
        raise ValueError('Runtime CAMB nonlinear route differs from HMCode2020')
    for key in controls:
        readback['native'][key] = getattr(like, key)
    np.savez_compressed(output, vectors=vectors, precision=precision, costs=costs,
                        mask=mask, readback=json.dumps(readback))


def evaluate(probe, setting, rows, target, warmup=None, threads=None):
    """Evaluate one setting at a list of points in a new Python process.

    Writes the request next to target (same name, .json), runs this script
    with --worker from COCOA, waits for it, and reads its .npz output. A new
    process per setting means no cache or static state of one setting can
    reach the next one.

    Arguments:
      probe = 'shear' or '3x2pt'.
      setting = {'likelihood': dict, 'camb': dict} from candidates().
      rows = list of {name: value} points.
      target = .npz path the worker writes.
      warmup = point of the untimed warm-up evaluation; None = last row.
      threads = OMP_NUM_THREADS of the worker; None = inherit.

    Returns:
      {'vectors', 'precision', 'costs', 'mask', 'readback'} as numpy arrays
      (see worker()).

    Raises:
      subprocess.CalledProcessError when the worker fails.
    """
    request = target.with_suffix('.json')
    if warmup is None:
        warmup = rows[-1]
    request.write_text(json.dumps({'probe': probe, 'setting': setting,
                                   'rows': rows, 'warmup': warmup}))
    environment = os.environ.copy()
    if threads is not None:
        environment['OMP_NUM_THREADS'] = str(threads)
    subprocess.run([sys.executable, str(SCRIPT), '--worker', str(request),
                    '--output', str(target)], cwd=COCOA, check=True, env=environment)
    import numpy as np
    with np.load(target, allow_pickle=False) as saved:
        # one entry per array in the file; .copy() keeps the data readable
        # after the with block closes the file
        return {key: saved[key].copy() for key in saved.files}


def evaluate_all(jobs, mpi_comm=None, root_only=False):
    """Run evaluate() for every job, split over MPI ranks, and read all results.

    Arguments:
      jobs = keyword arguments of evaluate(), one dict per evaluation; each
             names its own output file.
      mpi_comm = MPI communicator, or None for serial execution.
      root_only = only rank zero reads the files for a distributed row join.

    Rank r runs jobs r, r + size, r + 2 size, ... in order. After every rank
    finishes, each rank reads the full outputs unless rank zero will
    combine the row groups. A rank whose job fails skips its remaining jobs; the
    other ranks finish theirs, and the failure then stops every rank at the
    exchange of the error messages.
    """
    import time
    import numpy as np
    rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
    size = 1 if mpi_comm is None else mpi_comm.Get_size()
    start = time.monotonic()
    rows = 0
    error = None
    for index, job in enumerate(jobs):
        if rank != index % size:
            continue
        try:
            # ** passes the dict entries as keyword arguments:
            # evaluate(probe=..., setting=..., rows=..., target=..., ...)
            evaluate(**job)
            rows += len(job['rows'])
        except Exception as failure:
            error = f'{job["target"].name}: {failure}'
            break
    errors = [error]
    if mpi_comm is not None:
        errors = mpi_comm.allgather(error)
    # keep only the ranks that reported a failure
    errors = [message for message in errors if message is not None]
    if errors:
        raise RuntimeError('; '.join(errors))
    if mpi_comm is not None:
        timing = (rows, round(time.monotonic() - start, 2))
        timings = mpi_comm.gather(timing, root=0)
        if 0 == rank:
            print(f'MPI work for {jobs[0]["target"].stem if jobs else "empty batch"} '
                  f'(rows, seconds) by rank: {timings}', flush=True)
    if root_only and 0 != rank:
        return None
    results = []
    for job in jobs:
        with np.load(job['target'], allow_pickle=False) as saved:
            # one entry per array in the file, copied out before it closes
            results.append({key: saved[key].copy() for key in saved.files})
    return results


def evaluate_all_rows(jobs, mpi_comm=None):
    """Evaluate independent 25-row jobs with shared MPI row distribution.

    When there are fewer jobs than ranks, the shared helper divides each
    point bank among ranks and joins vectors and costs by original row index.
    Preflight and retiming call evaluate_all directly because their worker
    sequences and timing conditions must stay intact.

    Arguments:
      jobs = ordered evaluate() keyword dictionaries, one per setting.
      mpi_comm = MPI communicator, or None for serial execution.

    Returns:
      evaluate() results in the same job and point-bank order.
    """
    from shared_test_units.row_evaluations import evaluate_row_jobs
    return evaluate_row_jobs(
        jobs=jobs,
        mpi_comm=mpi_comm,
        run_jobs=evaluate_all,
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
    prior and physics hash of the example (provenance_support). The
    candidate ladder and the thread count are not part of it, so a new
    LCDM default that changes the ladder keeps the references.

    Arguments:
      probe = 'shear' or '3x2pt'.
      like = likelihood name, from configuration().
      ladder = (name, setting) pairs from candidates(); the last is "high".
      finer = the finer reference setting.
      points = {'focused': rows, 'broad': rows} from bank().
      store = the store context (reference_store.open_store).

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


def reference_result(reference, measured, anchor, store, root):
    """Return one reference as an evaluate() result, from the store or measured.

    A stored reference has no precision and mask of its own: it takes those
    of a candidate measured in the same run (anchor), after
    reference_store.check_entry has compared the stored precision digest,
    mask and row count with them. A measured reference is written into the
    store by rank 0.

    Arguments:
      reference = one value of stored_references().
      measured = the evaluate() result of the reference, or None when it
                 is stored.
      anchor = an evaluate() result of a candidate at the same rows.
      store = the store context.
      root = True on MPI rank 0 (the only rank that writes).

    Returns:
      {'vectors', 'precision', 'mask'} as distances() reads them.

    Raises:
      ValueError from reference_store.check_entry when the stored entry
      does not belong to this run's data.
    """
    from shared_test_units import reference_store
    entry = reference['entry']
    if entry is not None:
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

    Keep all four calls of the cache check together on the same worker.
    The other job checks the first vector with a different thread count.
    """
    output.mkdir(parents=True, exist_ok=True)
    first = points['focused'][0]
    sequence = [first, first, points['focused'][1], first]
    other_threads = 1
    if 1 == int(os.environ['OMP_NUM_THREADS']):
        other_threads = 2
    settings = ladder + [('finer', finer)]
    # Two jobs per setting. evaluate_all gives job j to rank j % size, so
    # the order inside each pair alternates with the setting index: every
    # rank then receives about the same number of slow single-thread jobs.
    jobs = []
    for index in range(len(settings)):
        name = settings[index][0]
        setting = settings[index][1]
        cache_job = {'probe': probe, 'setting': setting, 'rows': sequence,
                     'target': output / (name + '.npz')}
        thread_job = {'probe': probe, 'setting': setting, 'rows': [first],
                      'target': output / (name + '_other_threads.npz'),
                      'threads': other_threads}
        if 0 == index % 2:
            jobs.append(cache_job)
            jobs.append(thread_job)
        else:
            jobs.append(thread_job)
            jobs.append(cache_job)
    return jobs, other_threads


def preflight_results(settings, jobs, measured, other_threads):
    """Check the repeat, revisit and other-thread predictions for one probe."""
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
        records[name] = {'settings_sha256': canonical(setting),
                         'readback': json.loads(str(result['readback'])),
                         'mask_sha256': canonical(result['mask'].tolist()),
                         'vector_shape': list(result['vectors'].shape),
                         'repeat_change_revisit_bitwise': True,
                         'cross_thread_bitwise': True,
                         'other_threads': other_threads}
    return records


def run_preflight(args, mpi_comm):
    """Schedule both probes together without splitting a cache sequence.

    Each probe keeps its own input bank, controls and receipt. Only rank
    zero reads the output arrays, verifies them and writes the receipts.
    """
    probes = tuple(PROBES) if args.probe == 'both' else (args.probe,)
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

    measured = evaluate_all(jobs, mpi_comm, root_only=True)
    if mpi_comm is not None and 0 != mpi_comm.Get_rank():
        return
    start = 0
    for probe, source, settings, batch, threads in checks:
        stop = start + len(batch)
        runtime = preflight_results(settings, batch, measured[start:stop], threads)
        start = stop
        receipt = {'provenance': source, 'runtime': runtime}
        path = args.output / probe / 'preflight' / 'runtime_preflight.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt, indent=2) + '\n')
        print(f'{probe}: cache and thread checks passed for {len(settings)} settings',
              flush=True)


def validate_production(probe, info, like, record, mcmc=None):
    """Check that the shipped example still runs the committed selection.

    Compares every CosmoLike control of NATIVE_NUMERICAL and every CAMB key
    of LCDM_CAMB in the example yaml with 'selected_controls' of the record,
    and the prior and physics hash with the one the selection was scored on.

    Arguments:
      probe = 'shear' or '3x2pt'.
      info = Cobaya input of the example, from configuration().
      like = likelihood name, from configuration().
      record = the committed results.json contents.
      mcmc = the yaml of info (the user's example), whose prior and
             physics hash is compared; None for the baseline copy.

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
      info = Cobaya input of the example, from configuration().
      like = likelihood name, from configuration().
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
    root = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'],
                                   cwd=PROJECT, text=True).strip()
    relative = path.resolve().relative_to(Path(root))
    saved = subprocess.check_output(['git', 'show', 'HEAD:' + str(relative)], cwd=root)
    if saved != path.read_bytes():
        raise ValueError(f'{relative} differs from its version in the last commit (HEAD)')


def warn_if_uncommitted(path):
    """Print a warning when a record differs from its version in the last commit.

    A run reads the records it or an earlier step wrote (timing.json, the
    LCDM scores, results.json) whether or not they are committed: the
    identity checks decide whether a record belongs to this computation.
    The warning reminds the user that the record still needs a review and
    a commit.

    Arguments:
      path = file inside the git repository that holds PROJECT.

    Returns:
      True when the bytes on disk equal the committed ones, else False
      (the warning names the reason). It never raises.
    """
    try:
        committed(path)
    except Exception as error:
        print(f'WARNING: {path} is read as it is on disk, not as committed '
              f'({type(error).__name__}: {error}); review and commit it.',
              flush=True)
        return False
    return True


def receipt_problem(receipt_path, source, ladder, finer):
    """Return why the runtime preflight receipt does not cover this computation.

    Arguments:
      receipt_path = preflight/runtime_preflight.json of the probe.
      source = provenance() of the current computation.
      ladder = (name, setting) pairs from candidates().
      finer = the finer reference setting.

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
    return None


def timing_problem(timing_path, source, ladder):
    """Return why timing.json does not hold the times of this computation.

    Arguments:
      timing_path = timing.json of the probe.
      source = provenance() of the current computation.
      ladder = (name, setting) pairs from candidates().

    Returns:
      None when the file has the computation identity of source and ten
      positive (CosmoLike, CAMB) pairs at w0wa and at the LCDM twins for
      every candidate, with the same settings; otherwise the reason
      (text), which names the stage to repeat.
    """
    import numpy as np
    if not timing_path.is_file():
        return f'{timing_path} does not exist; run --retime'
    timing = json.loads(timing_path.read_text())
    if computation_identity(timing['provenance']) != computation_identity(source):
        return 'Timing provenance differs; use explicit --retime stage'
    for name, setting in ladder:
        record = timing['candidates'].get(name)
        if record is None:
            return f'{name}: no timing entry; repeat --retime'
        if canonical(setting) != record['settings_sha256']:
            return f'Timing settings hash differs: {name}'
        for component_key in ('paired_seconds', 'lcdm_paired_seconds'):
            costs = np.asarray(record[component_key])
            if ((10, 2) != costs.shape or not np.isfinite(costs).all()
                    or (costs <= 0).any()):
                return f'{name}: require ten positive component pairs'
        if record['component_order'] != ['CosmoLike', 'CAMB']:
            return f'{name}: timing component order differs'
        # The record names the warm-up and timing rows it was measured on
        # (warmup_sha256, timing_rows_sha256). They are not checked: a
        # candidate's cost depends on the code and the settings, and every
        # candidate was timed on the same rows, so a new focused sample
        # does not require new timings.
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


def median_gain(scores, broad_scores, base, name):
    """Larger of the focused and broad median gains of one candidate.

    Arguments:
      scores = focused prediction distances of every candidate.
      broad_scores = broad prediction distances of the base and the candidate.
      base = name of the base candidate.
      name = name of the candidate.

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
      scores = focused prediction distances of every candidate.
      broad_scores = broad prediction distances of the base and of every
                     candidate in cheap.
      base = name of the base candidate (see affordable).
      cheap = affordable candidates, in ladder order (see affordable).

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
                   broad_costs, out, mpi_comm=None):
    """Choose the postprocessing setting: the first in ladder order below LIMIT.

    Arguments:
      probe = 'shear' or '3x2pt'.
      ladder = (name, setting) pairs, cheapest first (candidates()).
      selected = the MCMC setting chosen by select(); the walk starts there,
                 so the postprocessing setting is never looser than it.
      points = the focused and broad rows (bank()).
      broad_reference = the finer setting evaluated on the broad rows.
      broad_scores = broad prediction distances already measured, by name;
                     filled in place for every candidate this walk evaluates.
      broad_costs = the matching measured seconds, filled in place.
      out = folder of the evaluation files.
      mpi_comm = MPI communicator, or None for serial execution.

    Returns:
      (name, warning). name is the first ladder candidate whose broad
      distance is below LIMIT at every broad row. When none is, name is the
      candidate with the smallest largest broad distance (ties: the smaller
      median, then the earlier candidate) and warning lists the rows still
      at or above LIMIT; otherwise warning is empty. Postprocessing must
      bring down the largest error, whatever it costs.

    The walk evaluates missing candidates in ladder order, as many at once
    as there are MPI ranks, and stops at the first that passes. The choice
    depends only on the distances, never on run times.
    """
    import numpy as np
    size = 1 if mpi_comm is None else mpi_comm.Get_size()
    settings = dict(ladder)
    # Only the selected setting and the stricter rungs after it are candidates;
    # the ladder raises controls cumulatively.
    order = []
    for pair in ladder:
        order.append(pair[0])
    order = order[order.index(selected):]
    for position in range(len(order)):
        name = order[position]
        if name not in broad_scores:
            # Evaluate the next missing candidates, one per rank.
            batch = []
            for later in order[position:]:
                if later not in broad_scores and len(batch) < size:
                    batch.append(later)
            jobs = []
            for later in batch:
                jobs.append({'probe': probe, 'setting': settings[later],
                             'rows': points['broad'],
                             'target': out / (later + '_broad.npz')})
            measured = evaluate_all_rows(jobs, mpi_comm)
            for index in range(len(batch)):
                broad_scores[batch[index]] = distances(measured[index], broad_reference)
                broad_costs[batch[index]] = measured[index]['costs']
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
      mcmc = the MCMC setting {'likelihood': dict, 'camb': dict}.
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
    write them. The setting is changed in place.
    """
    keys = native_helpers().NATIVE_KEYS
    setting['likelihood'][keys[0]] = int(row[0])
    for index in range(1, len(keys)):
        setting['likelihood'][keys[index]] = float(row[index])


def nonlimber_controls(cap):
    """Return the non-Limber controls of one cap with both early exits off.

    Arguments:
      cap = lmax_nonlimber, the largest multipole of the non-Limber
            projection.

    Returns:
      {'lmax_nonlimber': cap, 'nonlimber_tolerance_gg': 0.0,
       'nonlimber_tolerance_gs': 0.0}: a zero tolerance never takes the
      early exit.
    """
    return {'lmax_nonlimber': cap, 'nonlimber_tolerance_gg': 0.0,
            'nonlimber_tolerance_gs': 0.0}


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
      info = Cobaya input from configuration().
      like = likelihood name from configuration().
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


def cosmolike_post_choice(scores, grid, floor, groups=()):
    """Choose the CosmoLike postprocessing setting from the broad distances.

    The rule of the native scan, for one likelihood:
      1. A row is eligible when no integration control is below the MCMC
         floor (the level compared as an absolute value).
      2. The rows are walked in a fixed order: the grid rows in the order
         of the native scan, fewest galaxy-rule, then shear-rule
         Gauss-Legendre nodes first (projection_suites
         ._native_selection_order), then each further group in turn: a
         group of single settings in its own order, a group of grid
         settings with other controls in the same node order as the grid.
         The choice is the first eligible row with delta chi2 < LIMIT at
         every broad row.
      3. When none passes, the choice is the eligible row, among all of
         them, with the smallest largest delta chi2 over the broad rows; on
         a tie the smaller median, then the earlier row in the order.
         Postprocessing must bring down the largest error, whatever it
         costs. A warning names the rows tried and the failing broad rows:
         another control limits them.
    Timings never enter, so the same distances give the same choice.

    Arguments:
      scores = array (rows, broad rows) of delta chi2: one row per grid
               entry, then one per row of each group, in the group order.
      grid = list of (level, m_ss, m_gs, m_gg), one per grid row.
      floor = the MCMC integration controls in the same order.
      groups = list of (name, rows, node_order): name = the group in the
               warning; rows = list of (label, (level, m_ss, m_gs, m_gg));
               node_order = True walks the rows in grid node order, False
               in the given order. Empty for the grid rows alone.

    Returns:
      (order, eligible, passes, chosen, warning): order = row indices in
      the walk order; eligible and passes = one bool per row (steps 1 and
      2); chosen = the chosen row; warning = '' when the choice passes at
      every broad row.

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
        eligible.append(bool(suites._native_at_least_floor(setting=integrations[row],
                                                           floor=floor)))
        passes.append(eligible[row] and bool(np.all(scores[row] < LIMIT)))
    if not any(eligible):
        raise ValueError(f'No row reaches the MCMC floor {floor}')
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


def cosmolike_post_scan(probe, like, scan, rows, store, work, mpi_comm=None, root=True):
    """Evaluate the CosmoLike postprocessing scan at the broad rows.

    The two references come from the project's reference store when an
    entry with the same key exists (names test_w0wa_accuracy/<probe>/
    <like>/post_reference and post_finer); otherwise they are evaluated
    with the rows and written into the store by rank 0. Every row of scan
    (grid, rungs, combined and, for 3x2pt, the non-Limber rows) runs in one
    batch.

    Arguments:
      probe = 'shear' or '3x2pt'.
      like = likelihood name, from configuration().
      scan = cosmolike_post_settings().
      rows = the broad points (bank()['broad']).
      store = the store context (reference_store.open_store).
      work = folder of the evaluation files.
      mpi_comm = MPI communicator, or None for serial execution.
      root = True on MPI rank 0 (the only rank that prints and writes).

    Returns:
      the record (see main): per row the distances, their maximum,
      median and count at or above LIMIT and the mean CosmoLike seconds
      per evaluation; the choice of cosmolike_post_choice over all rows;
      the reference stability
      (reference against the finer reference, no limit).
    """
    import numpy as np
    from shared_test_units import reference_store
    physics = provenance_support(probe)
    keys = scan['keys']
    references = {}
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
        references[label] = {'key': key, 'entry': entry}
        if root:
            print(f'reference {label} (broad rows): {key["reason"]}', flush=True)
        if entry is None:
            jobs.append({'probe': probe, 'setting': setting, 'rows': rows,
                         'target': work / (label + '.npz')})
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
    for index in range(len(names)):
        jobs.append({'probe': probe, 'setting': settings[index], 'rows': rows,
                     'target': work / names[index]})
    measured = evaluate_all_rows(jobs, mpi_comm)
    # output file name -> result, so each reference finds its job
    results = {}
    for index in range(len(jobs)):
        results[jobs[index]['target'].name] = measured[index]
    # the first grid row lends a stored reference its precision and mask
    anchor = results[names[0]]
    reference = reference_result(references['post_reference'],
                                 results.get('post_reference.npz'), anchor, store, root)
    refined = reference_result(references['post_finer'],
                               results.get('post_finer.npz'), anchor, store, root)
    stability = distances(reference, refined)
    scores = []
    seconds = []
    for name in names:
        scores.append(distances(results[name], reference))
        # column 0 of costs is the CosmoLike time of each row
        seconds.append(float(np.mean(results[name]['costs'][:, 0])))
    scores = np.asarray(scores)
    order, eligible, passes, chosen, warning = cosmolike_post_choice(
        scores, scan['grid'], scan['floor'], groups)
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
              'points': rows, 'floor': list(scan['floor']), 'order': order}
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
    text = suites._native_setting_text

    def changed(setting):
        # 'key value' of every control that differs from the MCMC setting
        words = []
        for block in ('likelihood', 'camb'):
            for key in sorted(setting[block]):
                if setting[block][key] != record['mcmc_controls'][block].get(key):
                    words.append(f'{key} {setting[block][key]}')
        return ', '.join(words)

    def numbers(row):
        # the columns after the controls, shared by every block
        return [f'{row["max_delta_chi2"]:.6g}', f'{row["median_delta_chi2"]:.6g}',
                str(row['failures']), f'{row["cosmolike_seconds"]:.6g}',
                str(int(row['eligible'])), str(int(row['passes']))]

    stability = np.asarray(record['reference_stability'])
    k_range = (record['mcmc_controls']['likelihood']['kmax_boltzmann']
               * record['mcmc_controls']['likelihood']['accuracyboost'])
    limit = f'{record["threshold"]:g}'
    three = ', '.join(f'{key} {value}' for key, value in record['three'].items())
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
    for line in reference_store.usage_lines(context={'used': record['reference_store']}):
        lines.append('# ' + line)
    blocks = ('rungs', 'combined', 'nonlimber', 'nonlimber_combined')
    rows = list(record['candidates'])
    for block in blocks:
        rows += record[block]
    labels = []
    for row in rows:
        labels.append(row.get('control', text(setting=row['integration'])))
    lines += [
        '# selection order: the grid rows with the fewest galaxy-rule then shear-rule '
        'Gauss-Legendre nodes first, then the rungs, then the combined rows in the '
        'grid order, then (3x2pt) the non-Limber caps in ascending order, then '
        'the non-Limber combined rows cap by cap in the grid order: '
        + ' | '.join(labels[row] for row in record['order']),
        f'# MCMC floor, the integration controls of the w0wa example (level as absolute '
        f'value): {text(setting=record["floor"])}; a row below it in any control '
        'is not eligible',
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
    for index, row in enumerate(record['candidates']):
        values = [f'{float(value):g}' for value in row['integration']]
        values += numbers(row) + [str(int(index == record['post']))]
        lines.append(' '.join(values))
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
                  'lmax': 65000, 'kmax_boltzmann': 5.0, 'pk_z_refinement': 1,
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

    The LCDM scores come from an earlier N-models accuracy run: 75 rows,
    first the 50 broad/held points, then the 25 focused points; column 0 is
    Omega_m (checked against the point files) and column 2 the delta chi2.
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
    source = test_input('data_vector/accuracy_nmodels75_example2_seed137.txt')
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
      label = 'selected' or 'post'; the controls are read from
              record[label + '_controls'].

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
      pairs = the --pairs text; None selects the default planes, keeping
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
    """Return the 2D array (points, names) of a list of {name: value} points."""
    import numpy as np
    rows = []
    for point in points:
        rows.append([point[name] for name in names])
    return np.asarray(rows, dtype=np.float64)


def saved_record_contours(record):
    """Return {(x, y): {'68': ..., '95': ...}} of the contours a record holds."""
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
      paths = list of results.json paths (read as they are on disk; one
              that differs from the last commit gets a warning); None = the
              saved LCDM record (lcdm_record()).
      output = figure file to write.
      pairs = the --pairs text, or None for the default planes.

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
      probe = 'shear' or '3x2pt'.
      metadata = reference.json contents (names and center).
      pairs = the --pairs text, or None for the default planes.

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
    is used as it is). With that matrix = L L^T (Cholesky), the points
    center + r L u, u on the unit circle, form the ellipse of squared
    distance r^2; r^2 is the chi2 quantile with two degrees of freedom
    (2.28 at 68%, 5.99 at 95%).

    Arguments:
      probe = 'shear' or '3x2pt'.
      metadata = reference.json contents (names and center).
      plane = one entry of resolve_pairs on metadata['names']; None
              selects (omegam, As_1e9).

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

    Order of the work: the worker mode returns at once; then the MPI and
    thread checks; --plot, --points and --validate-production return early;
    otherwise the configuration, the ladder, the LCDM start check, the point
    banks and the provenance are prepared, and --cosmolike-postprocessing
    (no receipt needed), --preflight, --retime or --run follows. --run
    requires the preflight receipt and timing.json of the same computation
    identity (committed or not; a warning names a file that differs from
    the last commit). --check-receipts prints
    whether each receipt matches the current computation and returns.

    Returns:
      nothing. With MPI, only rank 0 writes files and prints.

    Raises:
      SystemExit (argparse) for an invalid option combination; ValueError
      when a thread variable, the preflight receipt or the recorded timings
      fail their checks.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', choices=(*PROBES, 'both'), default='shear',
                        help='Use both only with --preflight to share the MPI allocation')
    modes = parser.add_mutually_exclusive_group(required=True)
    for option in ('dry-run', 'preflight', 'points', 'retime', 'run', 'plot',
                   'validate-production', 'apply-selection', 'replay',
                   'check-receipts', 'cosmolike-postprocessing'):
        modes.add_argument('--' + option, action='store_true')
    modes.add_argument('--worker', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--work', type=Path, default=WORK,
                        help='Folder of the evaluation files of --preflight, --retime, '
                             '--run and --cosmolike-postprocessing (default '
                             'chains/w0wa_accuracy, outside git)')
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
                        help='Split --preflight and --run evaluations over MPI ranks')
    parser.add_argument('--yaml', type=Path, default=None,
                        help='--apply-selection: yaml to report on or write (default '
                             'the user\'s example mcmc/EXAMPLE_MCMC3.yaml shear, '
                             'EXAMPLE_MCMC4.yaml 3x2pt; never a baseline yaml)')
    parser.add_argument('--change-log', type=Path, default=None,
                        help='--apply-selection: tab-separated log of every change '
                             '(or recommendation)')
    parser.add_argument('--write-yamls', action='store_true',
                        help='--apply-selection: write the yaml (default: report '
                             'the changes only)')
    parser.add_argument('--recompute-references', action='store_true',
                        help='--run and --cosmolike-postprocessing: compute their '
                             'references again and rewrite their entries of the '
                             'reference store')
    args = parser.parse_args()
    if args.recompute_references and not (args.run or args.cosmolike_postprocessing):
        parser.error('--recompute-references belongs to --run and '
                     '--cosmolike-postprocessing')
    if args.write_yamls and not args.apply_selection:
        parser.error('--write-yamls belongs to --apply-selection')
    # A worker process evaluates one request and never touches MPI; it can
    # inherit the launcher's variables, so it runs before the MPI checks.
    if args.worker:
        worker(json.loads(args.worker.read_text()), args.output)
        return
    mpi_comm = None
    if args.mpi:
        from mpi4py import MPI
        mpi_comm = MPI.COMM_WORLD
    root = mpi_comm is None or 0 == mpi_comm.Get_rank()
    launched = 1
    for key in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'PMIX_SIZE', 'MV2_COMM_WORLD_SIZE'):
        launched = max(launched, int(os.environ.get(key, '1')))
    if mpi_comm is None and 1 < launched:
        parser.error('Use --mpi when the script runs under mpirun')
    if args.mpi and not (args.preflight or args.run or args.cosmolike_postprocessing):
        parser.error('--mpi splits only --preflight, --run and '
                     '--cosmolike-postprocessing; --retime runs in one '
                     'process so no other rank shares the machine while the '
                     'times are measured')
    if args.plot:
        if '3x2pt' != args.probe:
            parser.error('--plot currently compares tracked 3x2pt LCDM and w0wa records')
        plot_records([args.lcdm_record, args.output / args.probe / 'results.json'],
                     args.output / args.probe / 'lcdm_w0wa_accuracy.png',
                     pairs=args.pairs)
        return
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                'NUMEXPR_NUM_THREADS'):
        if '1' != os.environ.get(key):
            raise ValueError(f'Set {key}=1 before starting Python')
    if 1 > int(os.environ['OMP_NUM_THREADS']):
        raise ValueError('OMP_NUM_THREADS must be positive')
    if args.probe == 'both' and (not args.preflight or args.lcdm_example is not None):
        parser.error('--probe both needs --preflight and the separate baseline examples')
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
        # the user's example, not its baseline copy: this mode checks the
        # file the user runs
        production = PROJECT / 'mcmc' / f'EXAMPLE_MCMC{PROBES[args.probe]}.yaml'
        production_info, _ = configuration(args.probe, production)
        validate_production(args.probe, production_info, like,
                            json.loads(record_path.read_text()), production)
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
        # no model runs: the provenance of the current computation is
        # compared with the identity recorded in each receipt; the two
        # lines are read by run_end_to_end.sh ("match" or "repeat")
        source = provenance(args.probe, info, ladder, finer)
        out = args.output.resolve() / args.probe
        checks = [('preflight', receipt_problem(
                       out / 'preflight' / 'runtime_preflight.json', source, ladder,
                       finer)),
                  ('timing', timing_problem(out / 'timing.json', source, ladder))]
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
        print(f'{args.probe}: replayed {len(points["focused"])} focused and '
              f'{len(points["broad"])} broad rows of the committed banks')
        return
    lcdm_start = verify_lcdm_start(args.probe, args.lcdm_example)
    if args.dry_run:
        print(json.dumps({'configuration': info, 'candidates': ladder, 'finer': finer,
                          'frozen_lcdm_start': lcdm_start,
                          'cosmolike_postprocessing': cosmolike_post_settings(
                              info, like, args.probe, finer)},
                         indent=2, default=str))
        return
    points = bank(args.probe, info)
    source = provenance(args.probe, info, ladder, finer)
    if args.cosmolike_postprocessing:
        # The scan reports a postprocessing setting and never writes a yaml.
        # Its references are reused from the store when their key matches.
        from shared_test_units import reference_store
        store = reference_store.open_store(tests_dir=TESTS, producer=SCRIPT,
                                           recompute=args.recompute_references)
        work = args.work.resolve() / args.probe / 'cosmolike_postprocessing'
        work.mkdir(parents=True, exist_ok=True)
        record = cosmolike_post_scan(args.probe, like,
                                     cosmolike_post_settings(info, like, args.probe, finer),
                                     points['broad'], store, work, mpi_comm, root)
        record['provenance'] = source
        if root:
            out = args.output.resolve() / args.probe
            out.mkdir(parents=True, exist_ok=True)
            (out / 'cosmolike_postprocessing.json').write_text(
                json.dumps(record, indent=2) + '\n')
            text = '\n'.join(cosmolike_post_lines(record)) + '\n'
            (out / 'cosmolike_postprocessing.txt').write_text(text)
            print(text, flush=True)
        return
    out = args.output.resolve() / args.probe
    # --retime writes this file under the same --output folder
    timing_path = out / 'timing.json'
    receipt_path = args.output / args.probe / 'preflight' / 'runtime_preflight.json'
    problem = receipt_problem(receipt_path, source, ladder, finer)
    if problem is not None:
        raise ValueError(problem)
    if args.run:
        # the identity check decides; an uncommitted file only warns
        problem = timing_problem(timing_path, source, ladder)
        if problem is not None:
            raise ValueError(problem)
        warn_if_uncommitted(timing_path)
        timing = json.loads(timing_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    # the evaluation files of --retime and --run (not records)
    work = args.work.resolve() / args.probe
    work.mkdir(parents=True, exist_ok=True)
    if args.retime:
        timing = {'provenance': source, 'candidates': {}}
        # The same ten rows at w0wa and at their LCDM twins (w0 = -1, wa = 0:
        # the values the LCDM example fixes, lcdm_twin_values), each after
        # one warm-up; every setting gives two timing jobs.
        twin = lcdm_twin_values(args.probe, info, args.lcdm_example)
        lcdm = deepcopy(points['focused'][1:11])
        for point in lcdm:
            point.update(twin)
        lcdm_warmup = deepcopy(points['focused'][0])
        lcdm_warmup.update(twin)
        jobs = []
        for name, setting in ladder:
            jobs.append({'probe': args.probe, 'setting': setting,
                         'rows': points['focused'][1:11],
                         'target': work / ('timing_' + name + '.npz'),
                         'warmup': points['focused'][0]})
            jobs.append({'probe': args.probe, 'setting': setting, 'rows': lcdm,
                         'target': work / ('timing_lcdm_' + name + '.npz'),
                         'warmup': lcdm_warmup})
        measured = evaluate_all(jobs, mpi_comm)
        import numpy as np
        for index, (name, setting) in enumerate(ladder):
            costs = measured[2 * index]['costs']
            lcdm_result = measured[2 * index + 1]
            if ((10, 2) != costs.shape or not np.isfinite(costs).all()
                    or (costs <= 0).any()):
                raise ValueError(f'{name}: require ten positive component pairs')
            timing['candidates'][name] = {
                'settings_sha256': canonical(setting),
                'timing_rows_sha256': canonical(points['focused'][1:11]),
                'warmup_sha256': canonical(points['focused'][0]),
                'component_order': ['CosmoLike', 'CAMB'],
                'paired_seconds': costs.tolist(),
                'lcdm_paired_seconds': lcdm_result['costs'].tolist(),
            }
        if root:
            (out / 'timing.json').write_text(json.dumps(timing, indent=2) + '\n')
        return
    # The references: reused from the project's store when their key
    # matches, otherwise evaluated below and written into the store.
    from shared_test_units import reference_store
    store = reference_store.open_store(tests_dir=TESTS, producer=SCRIPT,
                                       recompute=args.recompute_references)
    references = stored_references(args.probe, like, ladder, finer, points, store)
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
    measured = evaluate_all_rows(jobs, mpi_comm)
    # output file name -> result, so each reference finds its job
    focused_results = {}
    for index in range(len(jobs)):
        focused_results[jobs[index]['target'].name] = measured[index]
    # the base candidate is always measured: it lends a stored reference
    # its precision and mask after the stored digests are checked
    anchor = focused_results[ladder[0][0] + '.npz']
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
    base, cheap = affordable(scores, timing['candidates'], ladder)
    # dict() of (name, setting) pairs gives the lookup table {name: setting}
    settings = dict(ladder)
    broad_names = [base] + cheap
    jobs = []
    if references['broad_finer']['entry'] is None:
        jobs.append({'probe': args.probe, 'setting': finer, 'rows': points['broad'],
                     'target': work / 'broad_finer.npz'})
    for name in broad_names:
        jobs.append({'probe': args.probe, 'setting': settings[name],
                     'rows': points['broad'], 'target': work / (name + '_broad.npz')})
    measured = evaluate_all_rows(jobs, mpi_comm)
    broad_results = {}
    for index in range(len(jobs)):
        broad_results[jobs[index]['target'].name] = measured[index]
    broad_reference = reference_result(
        references['broad_finer'], broad_results.get('broad_finer.npz'),
        broad_results[base + '_broad.npz'], store, root)
    broad_scores = {}
    broad_costs = {}
    for name in broad_names:
        broad_scores[name] = distances(broad_results[name + '_broad.npz'], broad_reference)
        broad_costs[name] = broad_results[name + '_broad.npz']['costs']
    selected = select(scores, broad_scores, base, cheap)
    post, post_warning = postprocessing(
        args.probe, ladder, selected, points, broad_reference, broad_scores,
        broad_costs, work, mpi_comm)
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
    lcdm_base = np.mean(timing['candidates']['base']['lcdm_paired_seconds'], axis=0)
    lcdm_selected = np.mean(
        timing['candidates'][selected]['lcdm_paired_seconds'], axis=0)
    report = {'model_label': 'w0wa ' + args.probe,
              'points': {'focused': points['focused'], 'broad': points['broad']},
              # the contours of the first --pairs plane, under the key
              # record_contours chooses ('omega_as_contours' by default)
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


if '__main__' == __name__:
    main()
