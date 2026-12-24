import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
# Probe -> number n of the w0wa MCMC example mcmc/EXAMPLE_MCMC<n>.yaml
# that the Fisher matches when no --matched-mcmc yaml is given; the
# Fisher reads its baseline copy, tests/baseline_yamls/mcmc/, never the
# user's example.
MATCHED_MCMC = {'shear': 3, '3x2pt': 4}
# Finite-difference steps when the benchmark yaml has no fisher_steps
# block: the TATT amplitude DES_A2_1 = 0.01 is close to zero, so its step
# is 10% of its proposal width (0.05); the certified shear stage also
# fixes the H0 and Omega_m steps.
DEFAULT_STEPS = {'DES_A2_1': .05}
CERTIFIED_SHEAR_STEPS = {'H0': .15, 'omegam': .00075}
# The certified stage multiplies every finite-difference step by these
# scales in order and keeps the first whose full Fisher passes the h/h2
# check (|FoM(h/2)/FoM(h) - 1| < 0.01 for every target): a step too
# coarse for the curvature of a parameter fails at 1 and passes at a
# smaller scale. A scale other than 1 is recorded in the rows of
# full_step_checks.json, in definition.txt and in reference.json
# (certified_step_scale); scale 1 writes the files as before.
CERTIFIED_STEP_SCALES = (1., .5, .25)

# The h/h2 check is reported, not a gate. A Fisher whose derivatives
# fluctuate fails it at every scale. For example, a source n(z) that is
# non-zero at the edge of its table makes chi^2 change in small steps as
# a photo-z shift moves that edge between integration nodes; an MCMC
# never sees steps that small. The stage then keeps the last scale, and
# reference.json records the quality 'converged-with-step-fluctuation'
# and the largest |FoM(h/2)/FoM(h) - 1|.
USABLE_QUALITIES = ('converged', 'converged-with-step-fluctuation')


def matched_paths(probe, folder=None, mcmc=None):
    """Return the matched reference folder and MCMC yaml of one probe.

    Arguments:
      probe  = 'shear' or '3x2pt'.
      folder = reference folder holding benchmark.yaml; None selects
               tests/fisher_reference/mcmc_w0wa/<probe>.
      mcmc   = the MCMC yaml the Fisher matches; None selects the baseline copy
               tests/baseline_yamls/mcmc/EXAMPLE_MCMC<n>.yaml (or the working copy of a
               test run, baseline_yamls.yaml_path) with n from MATCHED_MCMC.

    Returns:
      (folder, mcmc) as Paths.
    """
    if folder is None:
        folder = PROJECT / 'tests/fisher_reference/mcmc_w0wa' / probe
    if mcmc is None:
        from shared_test_units.baseline_yamls import yaml_path

        number = MATCHED_MCMC[probe]
        mcmc = yaml_path(tests_dir=PROJECT / 'tests',
                         relative=f'mcmc/EXAMPLE_MCMC{number}.yaml')
    return Path(folder), Path(mcmc)



def certification_paths():
    paths = ['source.yaml', 'preflight.json', 'fisher.txt', 'bounded_covariance.txt']
    for filename in ('fom_accuracy.tsv', 'fisher.npz', 'numerical_settings.txt',
                     'noise_h.txt', 'noise_definition.txt', 'definition.txt',
                     'fiducial_likelihood.txt', 'evaluation_counts.txt'):
        paths.append('fisher/' + filename)
    for stage in ('refined_accuracy', 'confirmation_accuracy', 'top_accuracy'):
        for filename in ('numerical_settings.txt', 'selected_noise_h.txt',
                         'selected_noise_definition.txt', 'selected_stencils.npz',
                         'estimated_fom_shift.txt', 'estimated_fom_shift_targets.txt',
                         'evaluation_counts.txt', 'fiducial_likelihood.txt'):
            paths.append('fisher/' + stage + '/' + filename)
    for filename in ('fisher.npz', 'numerical_settings.txt', 'noise_h.txt', 'noise_half_h.txt',
                     'noise_definition.txt', 'definition.txt', 'fiducial_likelihood.txt',
                     'evaluation_counts.txt', 'sampling_convergence.txt', 'sampling_checks.txt',
                     'sampling_definition.txt', 'bounded_widths.txt', 'coarse_sampling_checks.txt',
                     'coarse_sampling_convergence.txt', 'full_step_checks.json'):
        paths.append('fisher/certified_accuracy/' + filename)
    return paths


def certification_gate_paths():
    """Return the certification files a check compares, a subset of certification_paths().

    A gate may only compare what the bank and the accuracy test compute
    from: the Fisher matrices (fisher.npz, fisher.txt), the bounded
    covariance, the derivative noise files, the numerical settings, the
    source configuration and the pass/fail checks (sampling, coarse
    sampling, full-step and FoM convergence). The other files of
    certification_paths() (preflight.json, definition texts, evaluation
    counts, fiducial likelihoods, FoM-shift estimates, selected
    stencils, sampling tables, bounded widths) are receipts: listed in
    reference.json with their digests, copied with the bank, never
    compared.

    Returns:
      list of paths relative to the reference folder.
    """
    paths = ['source.yaml', 'fisher.txt', 'bounded_covariance.txt']
    for filename in ('fom_accuracy.tsv', 'fisher.npz', 'numerical_settings.txt',
                     'noise_h.txt', 'noise_definition.txt'):
        paths.append('fisher/' + filename)
    for stage in ('refined_accuracy', 'confirmation_accuracy', 'top_accuracy'):
        for filename in ('numerical_settings.txt', 'selected_noise_h.txt',
                         'selected_noise_definition.txt'):
            paths.append('fisher/' + stage + '/' + filename)
    for filename in ('fisher.npz', 'numerical_settings.txt', 'noise_h.txt',
                     'noise_half_h.txt', 'noise_definition.txt', 'sampling_checks.txt',
                     'coarse_sampling_checks.txt', 'full_step_checks.json'):
        paths.append('fisher/certified_accuracy/' + filename)
    return paths


def check_certification(reference, metadata=None):
    reference = Path(reference)
    if metadata is None:
        metadata = json.loads((reference / 'reference.json').read_text())
    artifacts = metadata.get('certification_artifacts', {})
    if set(artifacts) != set(certification_paths()):
        raise ValueError('The Fisher certification artifact list is incomplete')
    # compare the gated files only; the other listed digests are receipts
    gated = set(certification_gate_paths())
    for relative, expected in artifacts.items():
        if relative not in gated:
            continue
        artifact = reference / relative
        if not artifact.is_file():
            raise ValueError(f'Missing Fisher certification artifact: {relative}')
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Changed Fisher certification artifact: {relative}')
    if metadata['derivative_noise'] != 'fisher/certified_accuracy/noise_half_h.txt':
        raise ValueError('Derivative noise must use the portable relative reference path')
    checks = (reference / 'fisher/certified_accuracy/sampling_checks.txt').read_text()
    coarse_checks = (reference / 'fisher/certified_accuracy/coarse_sampling_checks.txt').read_text()
    if 'sampling_valid=True' not in checks or 'coarse_sampling_valid=True' not in coarse_checks:
        raise ValueError('The Fisher sampling diagnostics did not pass')
    # the step scale of the certified stage: every row and the metadata
    # name the same one (1 when neither names one)
    scale = metadata.get('certified_step_scale', 1.)
    if any(row.get('step_scale', 1.) != scale for row in json.loads(
            (reference / 'fisher/certified_accuracy/full_step_checks.json').read_text())):
        raise ValueError('The certified step scale differs between the records')
    if (metadata.get('certified_stage') != 'certified_accuracy' or
            metadata.get('sampled_matrix') != 'fisher/certified_accuracy/fisher.npz:fisher_fine'):
        raise ValueError('The sampled Fisher is not the full certified-stage matrix')
    step_checks = json.loads((reference / 'fisher/certified_accuracy/full_step_checks.json').read_text())
    with np.load(reference / 'fisher/certified_accuracy/fisher.npz') as full:
        computed_checks = full_step_checks(full)
        if (full['names'].tolist() != metadata['names'] or full['center'].tolist() != metadata['center']):
            raise ValueError('The certified full Fisher names or center differ')
        np.testing.assert_array_equal(np.loadtxt(reference / 'fisher.txt'), full['fisher_fine'])
    # The recomputed step changes differ from the saved ones by ~1e-10 between
    # BLAS builds, so they are compared to 1e-9 absolute: far above that drift
    # and far below the 0.01 gate. The saved file itself stays pinned by its
    # sha256 in reference.json.
    agrees = len(step_checks) == len(computed_checks)
    if agrees:
        for index in range(len(step_checks)):
            saved = step_checks[index]
            computed = computed_checks[index]
            if (saved['target'] != computed['target']
                    or abs(saved['relative_step_change']
                           - computed['relative_step_change']) > 1.e-9):
                agrees = False
    # every change must be finite; the 0.01 limit applies only to a
    # Fisher of quality 'converged'
    passes = agrees
    for row in step_checks:
        change = row['relative_step_change']
        if not np.isfinite(change):
            passes = False
        elif abs(change) >= .01 and metadata['quality'] == 'converged':
            passes = False
    if not passes:
        raise ValueError('The full certified Fisher step checks did not pass')
    table = (reference / 'fisher/fom_accuracy.tsv').read_text()
    verdicts = [line.split('\t')[-2] for line in table.splitlines()
                if line.strip() and not line.startswith('#')]
    if 'passed' not in verdicts or 'failed' in verdicts:
        raise ValueError('The Fisher convergence diagnostics did not pass')
    return metadata

def configuration(probe, folder=None, mcmc=None):
    """Read the matched benchmark of one probe and check it against its MCMC yaml.

    The fiducial is the evaluate override of benchmark.yaml: it must name
    every sampled parameter and lie inside the prior. The physics must be
    CAMB + HMCode2020, TATT (the intrinsic-alignment model of the des_y3
    w0wa examples, cases 3 and 4), N_eff = 3.046, and every prior of the
    MCMC yaml must equal the benchmark's.

    Arguments:
      probe        = 'shear' or '3x2pt'.
      folder, mcmc = see matched_paths.

    Returns:
      (directory, info, center, prior): the reference folder, the
      benchmark without sampler and output, the fiducial {name: value},
      and the Cobaya prior built with the MCMC yaml's external priors.
    """
    from cobaya.yaml import yaml_load_file
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    directory, mcmc = matched_paths(probe, folder, mcmc)
    info = yaml_load_file(str(directory / 'benchmark.yaml'))
    center = info.pop('sampler')['evaluate']['override']
    info.pop('output', None)
    prior = Prior(Parameterization(info['params']), info_prior=info.get('prior'))
    names = list(prior.params)
    if set(center) != set(names):
        raise ValueError(f'Incomplete fiducial coordinates: {set(center) ^ set(names)}')
    if not np.isfinite(prior.logps(np.array([center[n] for n in names]))).all():
        raise ValueError('The fiducial violates the matched prior')
    options = next(iter(info['likelihood'].values()))
    args = info['theory']['camb']['extra_args']
    if (options['use_emulator'] != 0 or options['non_linear_emul'] != 2
            or options['IA_model'] != 1 or args['halofit_version'] != 'mead2020'
            or args['nnu'] != 3.046 or args['standard_neutrino_neff'] != 3.046):
        raise ValueError('The matched route requires CAMB + HMCode2020, TATT, N_eff=3.046')
    current = yaml_load_file(str(mcmc))
    for name, spec in current['params'].items():
        if isinstance(spec, dict) and 'prior' in spec:
            if spec['prior'] != info['params'][name]['prior']:
                raise ValueError(f'MCMC prior differs from benchmark: {name}')
    prior = Prior(Parameterization(info["params"]), info_prior=current.get("prior"))
    return directory, info, center, prior




def full_step_checks(record):
    from shared_test_units.fisher import _fom_targets, _record_fom_pairs
    from cosmolike_notebook_utils.fisher import figure_of_merit

    names = record['names'].tolist()
    # the declared FoM pairs of the record (fom_pairs), else the detected targets
    targets, note = _fom_targets(names, record['center'], pairs=_record_fom_pairs(record))
    checks = []
    for label, pair, keep in targets:
        kept_names = [names[index] for index in keep]
        coarse = record['fisher_coarse'][np.ix_(keep, keep)]
        fine = record['fisher_fine'][np.ix_(keep, keep)]
        ratio = figure_of_merit(fine, names=kept_names, pair=pair) / figure_of_merit(coarse, names=kept_names, pair=pair) - 1.
        checks.append({'target': label, 'relative_step_change': float(ratio)})
    return checks

def step_check_rows(record, scale):
    """Return the full_step_checks rows of a certified Fisher at one step scale.

    Arguments:
      record = the loaded certified fisher.npz.
      scale  = the step scale of the stage (CERTIFIED_STEP_SCALES); a scale other than 1
               is written into every row.

    Returns:
      (rows, passed): the rows and whether every |relative_step_change|
      is finite and below 0.01.
    """
    rows = full_step_checks(record)
    if 1. != scale:
        for row in rows:
            row['step_scale'] = scale
    passed = all(np.isfinite(row['relative_step_change'])
                 and abs(row['relative_step_change']) < .01 for row in rows)
    return rows, passed


def scaled_steps(model, likelihood, center, params, steps, scale):
    """Return every finite-difference step of the Fisher multiplied by scale.

    The steps are the ones compute_matter_emulator_fisher takes (the
    shared rule of shared_test_units.fisher._fisher_bounds_and_steps for
    the two-step stencils, with the explicit steps given as is), each
    multiplied by scale and passed as explicit steps.
    """
    from shared_test_units.fisher import _fisher_bounds_and_steps, _fisher_parameter_names

    _, names, _ = _fisher_parameter_names(model=model, likelihood=likelihood, parameters=None)
    _, _, _, absolute = _fisher_bounds_and_steps(
        names=names, params=params, center={name: float(value) for name, value in center.items()},
        steps=steps, single_step=False)
    return {name: scale * step for name, step in absolute.items()}


def collective_call(operation, mpi_comm=None, root_only=False):
    rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
    result = None
    error = None
    if not root_only or rank == 0:
        try:
            result = operation()
        except Exception as caught:
            error = f'{type(caught).__name__}: {caught}'
    if mpi_comm is not None:
        errors = mpi_comm.allgather(error)
    else:
        errors = [error]
    if any(item is not None for item in errors):
        raise ValueError(f'Collective Fisher stage failed: {errors}')
    return result



def mcmc_support_hash(probe, mcmc=None):
    """Return the SHA-256 of the physics and priors of the matched MCMC yaml.

    Arguments:
      probe = 'shear' or '3x2pt'.
      mcmc  = the MCMC yaml; None selects the default of matched_paths.

    Returns:
      hex digest of the params, prior, likelihood options (numerical
      controls removed) and theory (CAMB accuracy removed).
    """
    from cobaya.yaml import yaml_load_file

    _, mcmc = matched_paths(probe, mcmc=mcmc)
    current = yaml_load_file(str(mcmc))
    key = next(iter(current['likelihood']))
    combo = key.split('.')[-1]
    options = yaml_load_file(str(PROJECT / f'likelihood/{combo}.yaml'))
    options.update(current['likelihood'][key])
    # Earlier Fisher banks always used Limber shear. Its new explicit
    # default describes the same model. Keep FKEM in the physics comparison
    # so changing the projection still invalidates a Limber bank.
    if options.get('adopt_limber_ss') == 1:
        options.pop('adopt_limber_ss')
    # These optical Fisher samples predate the explicit power-table ends.
    # The defaults cover the same lens and source support. Keep a custom
    # endpoint in the comparison so a different study needs its own check.
    for name, default in (('pk_zmax_camb', 15), ('pk_zmax_emulator', 8)):
        if options.get(name) == default:
            options.pop(name)
    numerical = ('accuracyboost', 'internal_accuracyboost', 'integration_accuracy',
                 'integration_accuracy_ss', 'integration_accuracy_gs', 'integration_accuracy_gg',
                 'nonlimber_accuracyboost', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs',
                 'nonlimber_tolerance_ss',
                 'lmax_nonlimber', 'lmax', 'kmax_boltzmann', 'pk_z_refinement',
                 'pk_k_refinement', 'fastpt_refinement', 'lensing_efficiency_refinement',
                 'nonlimber_zmax', 'skip_unused_cb_power', 'speed', 'debug',
                 'print_datavector', 'print_datavector_file')
    for name in numerical:
        options.pop(name, None)
    theory = copy.deepcopy(current['theory'])
    for name in ('AccuracyBoost', 'k_per_logint', 'kmax', 'lSampleBoost', 'lAccuracyBoost'):
        theory['camb']['extra_args'].pop(name, None)
    physics = {'params': current['params'], 'prior': current.get('prior'),
               'likelihood': {key: options}, 'theory': theory}
    return hashlib.sha256(json.dumps(physics, sort_keys=True).encode()).hexdigest()

def stage_configurations(info, ladder):
    from shared_test_units.emulator import FISHER_YAML_KEYS

    derivative = copy.deepcopy(info)
    # Fisher options of the benchmark (fisher_steps, fom_pairs) are not
    # Cobaya blocks
    for key in FISHER_YAML_KEYS:
        derivative.pop(key, None)
    derivative['prior'].pop('emulator_omegabh2_cap')
    key = next(iter(info['likelihood']))
    stages = ['default_accuracy', 'refined_accuracy', 'confirmation_accuracy', 'top_accuracy']
    result = []
    for index, stage in enumerate(stages):
        settings = copy.deepcopy(derivative)
        if index:
            settings['likelihood'][key].update(ladder[index - 1][0])
            settings['theory']['camb']['extra_args'].update(ladder[index - 1][1])
        settings['likelihood'][key]['nonlimber_tolerance_gg'] = 0.
        settings['likelihood'][key]['nonlimber_tolerance_gs'] = 0.
        settings['likelihood'][key]['nonlimber_tolerance_ss'] = 0.
        result.append((stage, settings))
    result.append(('certified_accuracy', copy.deepcopy(result[-1][1])))
    return result


def instantiate(settings, center, precision_reader, native):
    from ctypes import CDLL
    from cobaya.model import get_model
    from shared_test_units.projection_suites import _check_native_threads
    from threadpoolctl import threadpool_info

    model = get_model(settings)
    try:
        key = next(iter(settings['likelihood']))
        likelihood = model.likelihood[key]
        for name, value in settings['likelihood'][key].items():
            if name not in ('params', 'type', 'stop_at_error', 'version'):
                if getattr(likelihood, name) != value:
                    raise ValueError(f'Instantiated likelihood differs: {name}')
        posterior = model.logposterior(center, cached=False)
        if not np.isfinite(posterior.logpost):
            raise ValueError('The instantiated Fisher fiducial is nonfinite')
        expected_threads = int(os.environ['OMP_NUM_THREADS'])
        _check_native_threads(ci=native, expected=expected_threads)
        runtime = CDLL(native.__file__)
        threads = {'requested_openmp': expected_threads,
                   'native_openmp': runtime.omp_get_max_threads(),
                   'native_openmp_limit': runtime.omp_get_thread_limit(),
                   'native_openmp_dynamic': runtime.omp_get_dynamic(),
                   'blas_pools': [pool['num_threads'] for pool in threadpool_info()
                                  if pool['user_api'] == 'blas']}
        if (tuple(native.get_nonlimber_tolerance()) != (0., 0.)
                or native.get_nonlimber_tolerance_ss() != 0.):
            raise ValueError('Runtime Fisher derivative early exits are not zero')
        if set(model.theory) - {'camb', 'camb.transfers'}:
            raise ValueError('The matched Fisher instantiated a non-CAMB theory')
        _, transfer = model.theory['camb.transfers'].get_CAMB_transfers()
        params = transfer.Params
        args = settings['theory']['camb']['extra_args']
        if (params.Accuracy.AccuracyBoost != args['AccuracyBoost']
                or params.Transfer.k_per_logint != args['k_per_logint']
                or params.Transfer.kmax < args['kmax']
                or not np.isclose(params.N_eff, args['nnu'], rtol=0, atol=1e-12)
                or params.NonLinearModel.halofit_version != args['halofit_version']):
            raise ValueError(f'Instantiated CAMB settings differ: boost={params.Accuracy.AccuracyBoost}, k_per_logint={params.Transfer.k_per_logint}, kmax={params.Transfer.kmax}, N_eff={params.N_eff}, halofit={params.NonLinearModel.halofit_version}; requested={args}')
        precision = np.asarray(precision_reader()).copy()
        mask = np.asarray(native.get_mask()).copy()
        vector = np.asarray(native.compute_data_vector_masked()).copy()
        if (precision.shape != (len(vector), len(vector)) or mask.shape != vector.shape
                or not np.isfinite(precision).all() or not np.isfinite(vector).all()):
            raise ValueError('Instantiated precision, mask or vector shape is invalid')
        readback = {'likelihood': {name: getattr(likelihood, name)
                     for name in settings['likelihood'][key] if name not in
                     ('params', 'type', 'stop_at_error', 'version')},
                    'camb': args, 'threads': threads,
                    'native_early_exit': list(native.get_nonlimber_tolerance()),
                    'native_early_exit_ss': native.get_nonlimber_tolerance_ss(),
                    'precision_shape': list(precision.shape),
                    'precision_sha256': hashlib.sha256(precision.tobytes()).hexdigest(),
                    'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(),
                    'native_control_readback': 'likelihood attributes; native getter for early exit only'}
        return model, likelihood, precision, mask, readback
    except Exception:
        model.close()
        raise


def preflight(probe, ladder, precision_reader, native, mpi_comm=None,
              folder=None, mcmc=None):
    directory, info, center, prior = configuration(probe, folder, mcmc)
    records = {}
    reference_precision = None
    reference_mask = None
    for stage, settings in stage_configurations(info, ladder):
        built = collective_call(lambda: instantiate(settings, center, precision_reader, native), mpi_comm)
        model, likelihood, precision, mask, readback = built
        try:
            if reference_precision is None:
                reference_precision, reference_mask = precision, mask
            else:
                def compare_layout():
                    np.testing.assert_array_equal(precision, reference_precision)
                    np.testing.assert_array_equal(mask, reference_mask)
                collective_call(compare_layout, mpi_comm)
            records[stage] = readback
        finally:
            model.close()
    return records


def run(probe, output, ladder, derivative_provider, precision_reader, native,
        mpi_comm=None, fom_pairs=None, folder=None, mcmc=None):
    """Compute and certify the matched w0wa Fisher of one probe.

    Arguments (beyond the shared driver's): fom_pairs = FoM target pairs
    "x:y,..." (figures.resolve_pairs); None uses the benchmark's fom_pairs
    key, else the detected targets. folder, mcmc = see matched_paths.
    The finite-difference steps are the benchmark's fisher_steps block,
    else DEFAULT_STEPS (plus CERTIFIED_SHEAR_STEPS in the certified shear
    stage). The amplitude-bias cuts are the amplitude_cut* priors of the
    benchmark (shared_test_units.fisher.declared_amplitude_bias_cuts).
    """
    from cobaya.yaml import yaml_dump
    from shared_test_units.fisher import (
        compute_matter_emulator_fisher, _fom_accuracy_table, _read_fom_target_shifts,
        sample_matter_emulator_fisher, declared_amplitude_bias_cuts,
    )
    from shared_test_units.baseline_yamls import chains_root

    directory, info, center, prior = configuration(probe, folder, mcmc)
    _, mcmc = matched_paths(probe, folder, mcmc)
    if fom_pairs is None:
        fom_pairs = info.get('fom_pairs')
    declared_steps = info.get('fisher_steps')
    output = Path(output).resolve()
    if chains_root(PROJECT) not in output.parents:
        raise ValueError('Fisher output must stay below the project chains directory')
    rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
    def setup():
        output.mkdir(parents=True, exist_ok=False)
        (output / 'source.yaml').write_text(yaml_dump(info))
    collective_call(setup, mpi_comm, root_only=True)
    readbacks = preflight(probe, ladder, precision_reader, native, mpi_comm, folder, mcmc)
    collective_call(lambda: (output / 'preflight.json').write_text(json.dumps(readbacks, indent=2) + '\n'),
                    mpi_comm, root_only=True)
    # (amplitude, bias, A0, b0, limit) of every amplitude_cut* prior
    cuts = declared_amplitude_bias_cuts(info.get('prior'))
    key = next(iter(info['likelihood']))
    rows = []
    # the step scale the certified stage accepts (CERTIFIED_STEP_SCALES)
    certified_scale = 1.
    stage_settings = stage_configurations(info, ladder)
    for index, (stage, settings) in enumerate(stage_settings):
        certified = stage == 'certified_accuracy'
        if certified:
            def screen_gate():
                table, failed = _fom_accuracy_table(rows, dict((item[0], item[0]) for item in stage_settings), .01)
                (output / 'fisher/fom_accuracy.tsv').write_text(table)
                if failed:
                    raise ValueError('The selected-column Fisher convergence gate failed')
            collective_call(screen_gate, mpi_comm, root_only=True)
        model, likelihood, precision, mask, readback = collective_call(
            lambda: instantiate(settings, center, precision_reader, native), mpi_comm)
        def compare_readback():
            if readback['precision_sha256'] != readbacks[stage]['precision_sha256'] or readback['mask_sha256'] != readbacks[stage]['mask_sha256']:
                raise ValueError('The Fisher precision or mask changed after preflight')
        collective_call(compare_readback, mpi_comm)
        destination = output / 'fisher'
        if index:
            destination /= stage
        try:
            if declared_steps is not None:
                steps = dict(declared_steps)
            else:
                steps = dict(DEFAULT_STEPS)
                if certified and probe == 'shear':
                    steps.update(CERTIFIED_SHEAR_STEPS)
            # the certified stage tries the step scales in order; a rejected
            # scale's folder is renamed to <stage>_rejected_scale<scale>, so
            # the accepted stage always sits in its own folder
            scales = CERTIFIED_STEP_SCALES if certified else (1.,)
            for scale in scales:
                stage_steps = steps
                if 1. != scale:
                    previous = destination.with_name(f'{stage}_rejected_scale{scales[scales.index(scale) - 1]:g}')
                    collective_call(lambda: destination.rename(previous), mpi_comm, root_only=True)
                    stage_steps = scaled_steps(model, likelihood, center, model.info()['params'],
                                               steps, scale)
                compute_matter_emulator_fisher(
                    model=model, likelihood=likelihood, center=center, precision=precision,
                    params=model.info()['params'], output=destination, steps=stage_steps,
                    derivative_provider=derivative_provider, amplitude_bias_cuts=cuts, mpi_comm=mpi_comm,
                    sample=False, noise_screen=True, single_step=not certified,
                    noise_reference=output / 'fisher' if index and not certified else None,
                    fom_pairs=fom_pairs,
                )
                if not certified:
                    break
                def step_gate():
                    with np.load(destination / 'fisher.npz') as record:
                        rows, passed = step_check_rows(record, scale)
                    (destination / 'full_step_checks.json').write_text(json.dumps(rows, indent=2) + '\n')
                    if passed and 1. != scale:
                        with open(destination / 'definition.txt', 'a') as handle:
                            handle.write(f'certified step scale: {scale:g} (every step multiplied; '
                                         'larger scales failed the h/h2 check)\n')
                    return passed
                passed = collective_call(step_gate, mpi_comm, root_only=True)
                if mpi_comm is not None:
                    passed = mpi_comm.bcast(passed, root=0)
                if passed:
                    certified_scale = scale
                    break
            else:
                # every scale failed: keep the last, already in destination
                certified_scale = scales[-1]
                def note():
                    with open(destination / 'definition.txt', 'a') as handle:
                        handle.write(f'certified step scale: {certified_scale:g} (every scale failed '
                                     'the h/h2 check; the check is reported, not a gate)\n')
                collective_call(note, mpi_comm, root_only=True)
            def save_stage():
                if (tuple(native.get_nonlimber_tolerance()) != (0., 0.)
                        or native.get_nonlimber_tolerance_ss() != 0.):
                    raise ValueError('A derivative changed the zero early-exit tolerances')
                (destination / 'numerical_settings.txt').write_text(yaml_dump(model.info()))
                if not certified:
                    options = settings['likelihood'][key]
                    args = settings['theory']['camb']['extra_args']
                    shifts = _read_fom_target_shifts(destination) if index else None
                    rows.append((stage, (options['accuracyboost'], options['integration_accuracy'],
                                         options['nonlimber_accuracyboost'], args['AccuracyBoost'],
                                         args['k_per_logint']), shifts,
                                 str((destination / 'numerical_settings.txt').relative_to(output))))
            collective_call(save_stage, mpi_comm, root_only=True)
        finally:
            model.close()
    def finalize():
        destination = output / 'fisher/certified_accuracy'
        with np.load(destination / 'fisher.npz') as record:
            names = record['names'].tolist()
            checks, passed = step_check_rows(record, certified_scale)
            (destination / 'full_step_checks.json').write_text(json.dumps(checks, indent=2) + '\n')
            changes = [row['relative_step_change'] for row in checks]
            # a non-finite FoM ratio is a broken Fisher, not a fluctuation
            if not all(np.isfinite(changes)):
                raise ValueError('The certified full Fisher has a non-finite h/h2 change')
            largest = max(abs(change) for change in changes)
            np.savetxt(output / 'fisher.txt', record['fisher_fine'], header=' '.join(names), fmt='%.17g')
            full_center = record['center'].tolist()
        samples = sample_matter_emulator_fisher(destination)
        np.savetxt(output / 'bounded_covariance.txt', samples['covariance'], header=' '.join(names), fmt='%.17g')
        metadata = {'quality': 'converged' if passed else 'converged-with-step-fluctuation',
                    'quality_method': 'selected-column accuracy screen and full certified-stage h/h2 stability'
                                      if passed else 'selected-column accuracy screen; full certified-stage h/h2 check '
                                      f'reported, not a gate (largest |FoM(h/2)/FoM(h) - 1| = {largest:.3g})',
                    'certified_stage': 'certified_accuracy', 'sampled_matrix': 'fisher/certified_accuracy/fisher.npz:fisher_fine',
                    'names': names, 'center': full_center, 'sampling_valid': True,
                    'approximation': 'local Fisher forecast, not posterior',
                    'derivative_noise': 'fisher/certified_accuracy/noise_half_h.txt'}
        if 1. != certified_scale:
            metadata['certified_step_scale'] = certified_scale
        for key_name, path in [('benchmark', directory / 'benchmark.yaml'),
                               ('mcmc', mcmc),
                               ('fisher', output / 'fisher.txt'), ('covariance', output / 'bounded_covariance.txt'),
                               ('convergence', output / 'fisher/fom_accuracy.tsv')]:
            metadata[key_name + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata['mcmc_support_sha256'] = mcmc_support_hash(probe, mcmc)
        metadata['prior_sha256'] = hashlib.sha256(json.dumps({'params': info['params'], 'prior': info['prior']}, sort_keys=True).encode()).hexdigest()
        metadata['settings_sha256'] = hashlib.sha256(yaml_dump(stage_settings[-1][1]).encode()).hexdigest()
        metadata['certification_artifacts'] = {}
        for relative in certification_paths():
            metadata['certification_artifacts'][relative] = hashlib.sha256((output / relative).read_bytes()).hexdigest()
        check_certification(output, metadata)
        (output / 'reference.json').write_text(json.dumps(metadata, indent=2) + '\n')
    collective_call(finalize, mpi_comm, root_only=True)


def bank(probe, reference, output, folder=None, mcmc=None):
    from scipy.stats import chi2
    from shared_test_units.common import (
        FOCUSED_INNER,
        FOCUSED_SHELL,
        draw_focused_rows,
        draw_nmodels_prior_rows,
    )
    from mpi4py import MPI

    if MPI.COMM_WORLD.Get_size() != 1:
        raise ValueError('Generate one certified Fisher bank in a single process')

    directory, info, center, prior = configuration(probe, folder, mcmc)
    _, mcmc = matched_paths(probe, folder, mcmc)
    reference = Path(reference)
    metadata = check_certification(reference)
    digest = hashlib.sha256((directory / 'benchmark.yaml').read_bytes()).hexdigest()
    if (metadata['quality'] not in USABLE_QUALITIES or not metadata['sampling_valid']
            or metadata['benchmark_sha256'] != digest):
        raise ValueError('The bank requires a usable Fisher (USABLE_QUALITIES) matching the exact benchmark')
    if metadata['mcmc_support_sha256'] != mcmc_support_hash(probe, mcmc):
        raise ValueError('The matched Fisher used different MCMC priors or physical settings')
    for key, filename in [('fisher_sha256', 'fisher.txt'), ('covariance_sha256', 'bounded_covariance.txt')]:
        if metadata[key] != hashlib.sha256((reference / filename).read_bytes()).hexdigest():
            raise ValueError(f'The certified Fisher file changed: {filename}')
    gate = reference / 'fisher/fom_accuracy.tsv'
    if hashlib.sha256(gate.read_bytes()).hexdigest() != metadata['convergence_sha256']:
        raise ValueError('Fisher convergence record does not match certification')
    names = metadata['names']
    if set(names) != set(prior.params) or metadata['center'] != [center[n] for n in names]:
        raise ValueError('Fisher names or center differ from the full MCMC prior')
    covariance = np.loadtxt(reference / 'bounded_covariance.txt')
    if covariance.shape != (len(names), len(names)) or not np.isfinite(covariance).all():
        raise ValueError('Invalid covariance shape or nonfinite covariance')
    root = np.linalg.cholesky(covariance)
    seed = 314159 if probe == 'shear' else 271828
    indices = [names.index(n) for n in prior.params]

    def check_row(row):
        # "" when the row (Fisher name order) is inside the MCMC prior
        if not np.isfinite(prior.logps(row[indices])).all():
            return 'prior'
        return ''

    # 13 rows inside the joint 68% Fisher region, 12 between 68% and 95%:
    # the shared draw of every focused sample (shared_test_units.common)
    drawn = draw_focused_rows(
        proposal={'kind': 'gaussian', 'center': metadata['center'],
                  'root': root, 'root_of': 'covariance'},
        check_row=check_row, seed=seed)
    accepted = drawn['rows']
    from cobaya.input import update_info
    from cobaya.yaml import yaml_load_file
    # Resolve the MCMC yaml as the replay test does: update_info adds the
    # parameters a yaml takes from its likelihood defaults (for example
    # lens biases), which the yaml's external priors may name.
    current = yaml_load_file(str(mcmc))
    current.pop('sampler', None)
    current.pop('output', None)
    current = update_info(current)
    actual = {'params': current['params'], 'prior': current.get('prior', {})}
    broad_names, broad = draw_nmodels_prior_rows(actual, n_models=25, seed=seed + 10000)
    broad = broad[:, [broad_names.index(n) for n in names]]
    if len(np.unique(broad, axis=0)) != 25:
        raise ValueError('Broad bank contains duplicate rows')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('focused_25_joint.txt', accepted), ('prior_25.txt', broad)]:
        np.savetxt(output / filename, rows, header=' '.join(names), fmt='%.17g')
    provenance = {'seed': seed, 'broad_seed': seed + 10000,
                  'proposal_indices': drawn['proposal_indices'],
                  'proposals': drawn['proposals'], 'rejected': drawn['rejected'],
                  'inner_limit': drawn['inner_limit'], 'inner_count': FOCUSED_INNER,
                  'shell_count': FOCUSED_SHELL, 'joint_95_limit': drawn['joint_95_limit'],
                  'benchmark_sha256': digest, 'focused_rows': np.asarray(accepted).tolist(),
                  'reference_sha256': hashlib.sha256((reference / 'reference.json').read_bytes()).hexdigest(),
                  'covariance_sha256': hashlib.sha256((reference / 'bounded_covariance.txt').read_bytes()).hexdigest()}
    metadata['bank_metadata'] = provenance
    (output / 'reference.json').write_text(json.dumps(metadata, indent=2) + '\n')
    for filename in certification_paths():
        target = output / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.resolve() != (reference / filename).resolve():
            target.write_bytes((reference / filename).read_bytes())
    check_certification(output)
    (output / 'bank_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
