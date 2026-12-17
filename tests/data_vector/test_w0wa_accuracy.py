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

# Name of the preflight method, written into every receipt entry. In this
# method only CosmoLike changes its thread count (CAMB always keeps the
# allocated team); an entry with another name came from another check,
# and receipt_problem asks to repeat --preflight.
PREFLIGHT_METHOD = 'cosmolike_threads_v1'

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

sys.path.insert(0, str(COCOA / 'external_modules/code/cosmolike_core'))
from shared_test_units.w0wa_accuracy_driver import W0waAccuracyDriver

class ProjectW0waAccuracy(W0waAccuracyDriver):
    BROAD_SEED_REPLACEMENTS = False
    DATA_NAME = 'des_y3'
    LMAX_BY_PROBE = {'shear': 50000, '3x2pt': 50000}
    EXTRA_READBACK_KEYS = ('pk_z_refinement', 'pk_k_refinement',
                           'fastpt_refinement', 'lensing_efficiency_refinement')
    IA_MODEL = 1
    IA_NAME = 'TATT'
    BUILD_SUFFIXES = BUILD_SUFFIXES
    COCOA = COCOA
    COMPUTATION_ROOTS = COMPUTATION_ROOTS
    GAIN_LIMIT = GAIN_LIMIT
    IA_PAIR = IA_PAIR
    LCDM_CAMB = LCDM_CAMB
    LCDM_POST_RECORDS = LCDM_POST_RECORDS
    LCDM_PROBES = LCDM_PROBES
    LCDM_START_KEYS = LCDM_START_KEYS
    LIMIT = LIMIT
    NATIVE_FINER = NATIVE_FINER
    NATIVE_NUMERICAL = NATIVE_NUMERICAL
    NATIVE_REFERENCE = NATIVE_REFERENCE
    OMEGA_AS_CONTOURS = OMEGA_AS_CONTOURS
    OUTPUT = OUTPUT
    POST_NONLIMBER_CAPS = POST_NONLIMBER_CAPS
    PREFLIGHT_METHOD = PREFLIGHT_METHOD
    PROBES = PROBES
    PROJECT = PROJECT
    RECORD_LABELS = RECORD_LABELS
    REFERENCE = REFERENCE
    REFERENCE_JOBS = REFERENCE_JOBS
    SCRIPT = SCRIPT
    TESTS = TESTS
    THREE_POINT_ROOT = THREE_POINT_ROOT
    WORK = WORK

    def configuration(self, probe, path=None):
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
        return super().configuration(probe, path)

    def candidates(self, info, like, probe, lcdm_path=None):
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
        base['likelihood'].update(self.lcdm_start_controls(probe, lcdm_path))
        base['likelihood']['lmax'] = 50000
        base['camb'].update(self.LCDM_CAMB)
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

    def lcdm_twin_values(self, probe, info, path=None):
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
        return super().lcdm_twin_values(probe, info, path)

    def verify_lcdm_start(self, probe, path=None):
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
        return super().verify_lcdm_start(probe, path)

    def bank(self, probe, info):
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
        return super().bank(probe, info)

    def provenance(self, probe, info, ladder, finer):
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
        return super().provenance(probe, info, ladder, finer)

    def grid_node_readback(self, like, ci, np):
        """Check every refinable DES grid against its requested node count.

        Arguments:
          like = initialized DES likelihood with the requested controls.
          ci   = compiled DES interface exposing native grid counts.
          np   = the NumPy module used by the active worker.

        Returns:
          grid name to observed node count for the runtime readback.
        """
        # Dyadic grid growth rounds the boost to a power of two, at most 16.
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
        return grid_nodes

    def validate_grid_readback(self, readback):
        """Require all DES grid node counts in each preflight archive.

        Arguments:
          readback = decoded archive readback dictionary.

        Returns:
          nothing when every grid count is present and valid.
        """
        nodes = readback.get('grid_nodes')
        if (not isinstance(nodes, dict) or
                set(nodes) != {'pk_z', 'pk_k', 'fastpt', 'lensing_efficiency'} or
                any(not isinstance(value, int) or value < 2 for value in nodes.values())):
            raise ValueError('Preflight grid node readback is incomplete')


    def reused_reference(self, probe, like, label, setting, rows, old_rows, store, work,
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
        return super().reused_reference(probe, like, label, setting, rows, old_rows, store, work, mpi_comm, root)

    def reference_result(self, reference, measured, anchor, store, root):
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
        return super().reference_result(reference, measured, anchor, store, root)


    def validate_production(self, probe, info, like, record, mcmc=None):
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
        return super().validate_production(probe, info, like, record, mcmc)

    def test_preflight_receipt_threads(self, tmp_path):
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
            'settings_sha256': self.canonical({}),
            'method': self.PREFLIGHT_METHOD,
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
                'method': self.PREFLIGHT_METHOD,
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
            return self.receipt_problem(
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

    def select(self, scores, broad_scores, base, cheap):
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
        return super().select(scores, broad_scores, base, cheap)

    def test_ladder_postprocessing_fallback(self):
        """The --run postprocessing walk: first passing candidate, else smallest largest."""
        import numpy as np
        ladder = [('base', {}), ('kmax10', {}), ('camb2', {}), ('high', {})]
        # every candidate already scored, so the walk evaluates nothing
        scores = {'base': np.array([0.5, 0.01, 0.01]),
                  'kmax10': np.array([0.3, 0.3, 0.3]),
                  'camb2': np.array([0.1, 0.1, 0.1]),
                  'high': np.array([0.0, 0.0, 0.0])}
        name, warning = self.postprocessing('shear', ladder, 'kmax10', {'broad': []}, None,
                                       scores, {}, None)
        assert 'camb2' == name and '' == warning
        # none passes: base has the smallest median but the larger largest
        # value; kmax10 and camb2 share the largest value 0.3 and camb2 has the
        # smaller median; high comes later with the same pair as camb2
        scores['camb2'] = np.array([0.3, 0.05, 0.05])
        scores['high'] = np.array([0.3, 0.05, 0.05])
        name, warning = self.postprocessing('shear', ladder, 'base', {'broad': []}, None,
                                       scores, {}, None)
        assert 'camb2' == name
        assert warning.startswith('WARNING') and 'smallest largest' in warning
        assert '0: 0.3' in warning

    def lcdm_post_record_values(self, probe, records):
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
        return super().lcdm_post_record_values(probe, records)

    def lcdm_post_floor(self, probe, path=None, records=None):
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
            for relative in self.LCDM_POST_RECORDS:
                if run:
                    records.append(Path(run).resolve() / 'tests' / relative)
                else:
                    records.append(self.test_input(relative))
        floor = self.lcdm_post_record_values(probe, records)
        # every other key at its LCDM example value (shear: no non-Limber key)
        example = self.verify_lcdm_start(probe, path)['native']
        for key in self.NATIVE_NUMERICAL:
            if key in floor or key not in example:
                continue
            if 'shear' == probe and 'nonlimber' in key:
                continue
            floor[key] = float(example[key])
            if key in ('lmax', 'pk_z_refinement'):
                floor[key] = int(example[key])
        return floor

    def cosmolike_post_settings(self, info, like, probe, finer):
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
        return super().cosmolike_post_settings(info, like, probe, finer)

    def cosmolike_post_scan(self, probe, like, scan, rows, store, work, mpi_comm=None, root=True,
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
        return super().cosmolike_post_scan(probe, like, scan, rows, store, work, mpi_comm, root, old_rows)

    def test_cosmolike_post_choice(self):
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
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(scores, grid, floor)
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
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs)
        assert [3, 1, 2, 0, 4, 5] == order and 2 == chosen and '' == warning
        # no grid row passes: the first passing rung in rung order
        with_rungs[0] = [0.3, 0.3, 0.01]
        with_rungs[2] = [0.3, 0.05, 0.05]
        with_rungs[4] = [0.25, 0.0, 0.0]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs)
        assert 5 == chosen and '' == warning
        # no row passes: the smallest largest value. Row 1 has the smallest
        # median but the larger largest value, so it is not picked; rows 2 and
        # 4 share the largest value 0.25 and row 2 has the smaller median
        with_rungs[1] = [0.5, 0.05, 0.05]
        with_rungs[2] = [0.25, 0.1, 0.1]
        with_rungs[4] = [0.25, 0.25, 0.25]
        with_rungs[5] = [0.3, 0.06, 0.06]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs)
        assert 2 == chosen and not any(passes)
        assert warning.startswith('WARNING') and '0: 0.25' in warning
        assert 'the rungs (2 rows)' in warning
        # an equal largest value and median: the earlier row in the walk
        with_rungs[4] = [0.25, 0.1, 0.1]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs)
        assert 2 == chosen
        with pytest.raises(ValueError):
            self.cosmolike_post_choice(with_rungs, grid, (8, 1.0, 1.0, 1.0), rungs)

    def test_cosmolike_post_reselect(self, tmp_path):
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
        scan = self.cosmolike_post_settings(info, 'like', 'shear', finer)
        scan['lcdm_floor'] = {'integration_accuracy': 0, 'integration_accuracy_ss': 4.0,
                              'integration_accuracy_gs': 1.0, 'integration_accuracy_gg': 1.0}
        layout = self.cosmolike_post_rows(scan)
        points = [{'w': -1.0}, {'w': -0.9}]
        # every row fails but (0,1,1,1), which sits below the LCDM floor and
        # is therefore ineligible, and the combined (0,4,1,1) row; the stored
        # record claims row 0, (0,1,1,1), so --reselect must move the choice
        # to the eligible passing row
        record = {'probe': 'shear', 'keys': scan['keys'], 'mcmc_controls': scan['mcmc'],
                  'reference_controls': scan['reference'],
                  'finer_controls': scan['finer_reference'], 'three': scan['three'],
                  'caps': scan['caps'], 'floor': list(scan['floor']), 'points': points,
                  'threshold': self.LIMIT, 'post': 0, 'post_controls': layout['settings'][0]}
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
        result = self.cosmolike_post_reselect('shear', scan, points, path)
        assert 'all three + (0,4,1,1)' == result['post_label']
        assert '' == result['post_warning']
        assert self.digest(path) == result['reselected']['from_sha256']
        # other broad points, or a row of another scan: refused
        with pytest.raises(ValueError):
            self.cosmolike_post_reselect('shear', scan, points[:1], path)
        # another threshold, or another setting of the stored choice: refused
        record['threshold'] = 0.1
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            self.cosmolike_post_reselect('shear', scan, points, path)
        record['threshold'] = self.LIMIT
        record['post_controls'] = layout['settings'][1]
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            self.cosmolike_post_reselect('shear', scan, points, path)
        record['post_controls'] = layout['settings'][0]
        record['combined'][0]['control'] = 'another row'
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            self.cosmolike_post_reselect('shear', scan, points, path)

    def test_cosmolike_post_settings_nonlimber_caps(self):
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
        scan = self.cosmolike_post_settings(info, 'like', '3x2pt', finer)
        for label in ('reference', 'finer_reference'):
            controls = scan[label]['likelihood']
            assert (max(self.POST_NONLIMBER_CAPS), 0.0, 0.0) == (
                controls['lmax_nonlimber'], controls['nonlimber_tolerance_gg'],
                controls['nonlimber_tolerance_gs'])
        # the caps at least the MCMC cap 500, alone and with every grid row
        caps = [cap for cap in self.POST_NONLIMBER_CAPS if cap >= 500]
        assert caps == scan['caps']
        assert len(caps) == len(scan['nonlimber'])
        assert len(caps) * len(scan['grid']) == len(scan['nonlimber_combined'])
        assert 0.0 == scan['nonlimber'][0][1]['likelihood']['nonlimber_tolerance_gg']
        # shear: no non-Limber rows, the reference keeps the MCMC cap
        shear = self.cosmolike_post_settings(info, 'like', 'shear', finer)
        assert [] == shear['caps'] and [] == shear['nonlimber_combined']
        assert 500 == shear['reference']['likelihood']['lmax_nonlimber']
        # an MCMC cap above the reference cap: the reference would be looser
        likelihood['lmax_nonlimber'] = max(self.POST_NONLIMBER_CAPS) + 200
        with pytest.raises(ValueError):
            self.cosmolike_post_settings(info, 'like', '3x2pt', finer)

    def lcdm_record(self):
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
            source = self.TESTS / relative
        broad_path = self.test_input('nmodels_points_example2.npz')
        focused_path = self.test_input('nmodels_focused_example2.npz')
        contour_path = self.test_input('fisher_reference/3x2pt/lcdm_accuracy_contours.json')
        for path in (source, broad_path, focused_path, contour_path):
            self.warn_if_uncommitted(path)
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

    def control_label(self, record, label):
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
        return super().control_label(record, label)

    def record_planes(self, records, pairs=None):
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
        return super().record_planes(records, pairs)

    def plot_records(self, paths, output, pairs=None):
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
        return super().plot_records(paths, output, pairs)

    def contours(self, probe, metadata, plane=None):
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
        return super().contours(probe, metadata, plane)

    def dry_run_floor(self, probe, lcdm_example):
        """List the project records that define the LCDM floor.

        Arguments:
          probe        = 'shear' or '3x2pt'.
          lcdm_example = optional LCDM example yaml path.

        Returns:
          one report entry with the paths of the floor records.
        """
        return {'lcdm_postprocessing_floor_records': list(self.LCDM_POST_RECORDS)}



accuracy_driver = ProjectW0waAccuracy()

digest = accuracy_driver.digest
canonical = accuracy_driver.canonical
dependencies = accuracy_driver.dependencies
configuration = accuracy_driver.configuration
lcdm_start_controls = accuracy_driver.lcdm_start_controls
candidates = accuracy_driver.candidates
camb_theory_options = accuracy_driver.camb_theory_options
lcdm_example = accuracy_driver.lcdm_example
lcdm_twin_values = accuracy_driver.lcdm_twin_values
verify_lcdm_start = accuracy_driver.verify_lcdm_start
bank = accuracy_driver.bank
provenance = accuracy_driver.provenance
computation_identity = accuracy_driver.computation_identity
_check_worker_places = accuracy_driver._check_worker_places
worker = accuracy_driver.worker
evaluate = accuracy_driver.evaluate
evaluate_all = accuracy_driver.evaluate_all
_row_cost = accuracy_driver._row_cost
evaluate_all_rows = accuracy_driver.evaluate_all_rows
distances = accuracy_driver.distances
stored_references = accuracy_driver.stored_references
reused_reference = accuracy_driver.reused_reference
reference_result = accuracy_driver.reference_result
preflight_jobs = accuracy_driver.preflight_jobs
_validate_preflight_readback = accuracy_driver._validate_preflight_readback
preflight_results = accuracy_driver.preflight_results
run_preflight = accuracy_driver.run_preflight
validate_production = accuracy_driver.validate_production
selection_differences = accuracy_driver.selection_differences
provenance_support = accuracy_driver.provenance_support
committed = accuracy_driver.committed
warn_if_uncommitted = accuracy_driver.warn_if_uncommitted
receipt_problem = accuracy_driver.receipt_problem
paired_owners = accuracy_driver.paired_owners
evaluate_pairs = accuracy_driver.evaluate_pairs
run_retime = accuracy_driver.run_retime
paired_timing_path = accuracy_driver.paired_timing_path
read_paired_timings = accuracy_driver.read_paired_timings
timing_problem = accuracy_driver.timing_problem
affordable = accuracy_driver.affordable
median_gain = accuracy_driver.median_gain
select = accuracy_driver.select
postprocessing = accuracy_driver.postprocessing
native_helpers = accuracy_driver.native_helpers
post_rung = accuracy_driver.post_rung
set_integration = accuracy_driver.set_integration
nonlimber_controls = accuracy_driver.nonlimber_controls
selected_post_line = accuracy_driver.selected_post_line
lcdm_post_record_values = accuracy_driver.lcdm_post_record_values
lcdm_post_floor = accuracy_driver.lcdm_post_floor
lcdm_floor_problems = accuracy_driver.lcdm_floor_problems
cosmolike_post_settings = accuracy_driver.cosmolike_post_settings
cosmolike_post_choice = accuracy_driver.cosmolike_post_choice
cosmolike_post_rows = accuracy_driver.cosmolike_post_rows
cosmolike_post_pick = accuracy_driver.cosmolike_post_pick
cosmolike_post_reselect = accuracy_driver.cosmolike_post_reselect
cosmolike_post_scan = accuracy_driver.cosmolike_post_scan
cosmolike_post_lines = accuracy_driver.cosmolike_post_lines
lcdm_record = accuracy_driver.lcdm_record
control_label = accuracy_driver.control_label
figure_helpers = accuracy_driver.figure_helpers
record_labels = accuracy_driver.record_labels
record_planes = accuracy_driver.record_planes
record_point_values = accuracy_driver.record_point_values
saved_record_contours = accuracy_driver.saved_record_contours
plot_records = accuracy_driver.plot_records
record_contours = accuracy_driver.record_contours
contours = accuracy_driver.contours
main = accuracy_driver.main
def test_yaml(relative):
    return accuracy_driver.test_yaml(relative)

def test_input(relative):
    return accuracy_driver.test_input(relative)

def test_evaluate_worker_environment(tmp_path):
    return accuracy_driver.test_evaluate_worker_environment(tmp_path)

def test_preflight_receipt_threads(tmp_path):
    return accuracy_driver.test_preflight_receipt_threads(tmp_path)

def test_paired_owners():
    return accuracy_driver.test_paired_owners()

def test_local_paired_times(tmp_path):
    return accuracy_driver.test_local_paired_times(tmp_path)

def test_ladder_postprocessing_fallback():
    return accuracy_driver.test_ladder_postprocessing_fallback()

def test_cosmolike_post_choice():
    return accuracy_driver.test_cosmolike_post_choice()

def test_cosmolike_post_reselect(tmp_path):
    return accuracy_driver.test_cosmolike_post_reselect(tmp_path)

def test_lcdm_post_record_values(tmp_path):
    return accuracy_driver.test_lcdm_post_record_values(tmp_path)

def test_lcdm_floor_problems():
    return accuracy_driver.test_lcdm_floor_problems()

def test_cosmolike_post_choice_combined():
    return accuracy_driver.test_cosmolike_post_choice_combined()

def test_cosmolike_post_choice_nonlimber():
    return accuracy_driver.test_cosmolike_post_choice_nonlimber()

def test_cosmolike_post_settings_nonlimber_caps():
    return accuracy_driver.test_cosmolike_post_settings_nonlimber_caps()


test_yaml.__test__ = False
test_input.__test__ = False

if __name__ == '__main__':
    main()
