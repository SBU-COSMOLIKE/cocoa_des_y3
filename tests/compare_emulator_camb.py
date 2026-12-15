"""Compare the candidate matter emulator with CAMB at saved DES Y3 cosmologies.

Run from activated Cocoa (one project at a time):
    python projects/des_y3/tests/compare_emulator_camb.py
    mpirun -n 2 --bind-to none python -m mpi4py \
      projects/des_y3/tests/compare_emulator_camb.py --mpi

MPI assigns independent parameter points or Fisher columns to each rank;
OpenMP accelerates each rank's model evaluations. Keep BLAS at one thread.

The shared Cocoa test uses the numbered example's cosmological priors,
restricted to 0.2 < Omega_m < 0.475 and 0.89 <= ns <= 1.04. The physical
baryon density satisfies Omega_b*(H0/100)^2 < 0.035, with mnu fixed at
0.06 eV. Each saved point varies cosmology and nuisance parameters
together. Both calculations use plain mead2020 (the HMCode2020
nonlinear model) as the nonlinear matter power. The EMUL2 candidate
uses emulated distances and spectra.

At each cosmology both routes predict the masked data vector m. The
score is the prediction distance

    delta_chi2 = (m_EMUL2 - m_CAMB)^T C^-1 (m_EMUL2 - m_CAMB),

with C the benchmark covariance (only the rows kept by the mask
count): the error of the emulated prediction in units of the
measurement noise. It is not the difference between two
fits to the measured data. A point passes when delta_chi2 < --limit
(default 1). Failed and nonfinite points are kept and counted, never
redrawn. With the default arguments the points are the saved tables in
the probe's folder of tests/fisher_reference/: prior_25_joint.txt (25 broad
points drawn from the prior) and focused_25_joint.txt (25 joint draws from
the saved bounded Fisher Gaussian, retaining nuisance correlations).

Use EMULATOR_CODE_DIR and EMULATOR_DATA_DIR to select candidate checkouts.
COCOA_TEST_INTERFACE_DIR optionally selects an independently built native
interface. Results, including failed points, go under chains/.

The normal command compares fixed broad and focused cosmologies and uses a
saved Fisher reference for the contour when available. The vector test is
independent of the Fisher diagnostic. Run check_fom_convergence.py
separately to assess CAMB Fisher numerical settings.

The process exits with status 1 when any comparison failed, else 0.
With --advisory, large delta_chi2 values are only reported, and the run
fails only on an incomplete calculation (a missing CAMB prediction, no
valid vector, or an incomplete Fisher calculation). Look
first at status.txt and summary.txt in the run folder below chains/.
The procedure itself is shared_test_units.run_matter_emulator_prior_check
(cosmolike_core); this file only selects the project's benchmark.
"""

import argparse
import os
from pathlib import Path
import sys

# Set thread ownership before NumPy, TensorFlow or the native library loads.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

project = Path(__file__).resolve().parents[1]
root = project.parents[1]
core = root / "external_modules/code/cosmolike_core"
interface = Path(os.environ.get("COCOA_TEST_INTERFACE_DIR", project / "interface"))
sys.path.insert(0, str(core))
sys.path.insert(0, str(interface))
sys.path.insert(0, str(root / "cobaya"))

from shared_test_units import (
    run_matter_emulator_prior_check,
    plot_matter_emulator_fisher,
)
from shared_test_units.emulator import fisher_yaml_options
from shared_test_units.fisher import declared_amplitude_bias_cuts


def fisher_calibration_columns(
    model,  # initialized Cobaya model at the fiducial point
    likelihood,  # DES likelihood supplying the shear layout
    center,  # sampled parameter values at the fiducial point
    steps,  # requested parameters mapped to their absolute stencil steps
    mpi_comm=None,  # MPI communicator accepted by the driver, unused here
):
    """Return exact derivatives of cosmic shear with respect to m_i.

    m_i is the multiplicative shear calibration of source bin i: the
    pair (i, j) of xi+ and xi- is multiplied by (1 + m_i)(1 + m_j), so
    its derivative with respect to m_i is xi_ij/(1 + m_i), twice that
    for the auto-pair i = j. The shared Fisher driver calls this at
    the fiducial state, so the native vector read here is the fiducial
    prediction and no CAMB call is made. The DES_M<i> columns then
    replace five-point stencils.

    Only the cosmic-shear likelihood (probe "xi") without baryon
    principal components qualifies: in the other probes, and with the
    additive baryon PCs, the calibration factor does not multiply the
    whole vector. Those cases return {} and keep numerical derivatives.

    Arguments:
      model, likelihood = the initialized Cobaya model and its likelihood.
      center = the sampled fiducial point.
      steps = {name: absolute step} of the derivatives requested.
      mpi_comm = unused; part of the shared driver's call signature.

    Returns:
      {name: (derivative, derivative)}: the h and h/2 slots of the
      shared driver hold the same exact column.
    """
    if ("xi" != likelihood.probe or likelihood.use_baryon_pca
            or likelihood.create_baryon_pca):
        return {}
    import cosmolike_des_y3_interface as ci
    from cosmolike_notebook_utils.fisher import shear_calibration_derivatives

    # Canonical ordering matters: to_input(dict) changes Cobaya's ordering.
    inputs = model.parameterization.to_input(
        sampled_params_values=model.parameterization.check_sampled(center),
    )
    names = ["DES_M" + str(i + 1) for i in range(likelihood.source_ntomo)]
    columns = shear_calibration_derivatives(
        vector=ci.compute_data_vector_masked(),
        calibration=[inputs[name] for name in names],
        nangular=likelihood.ntheta,
        real_space=True,
    )
    # The exact derivative does not depend on the step, so the h and h/2
    # slots hold the same column; every other column keeps the shared
    # numerical derivative and its step check.
    return {name: (columns[:, i], columns[:, i])
            for i, name in enumerate(names) if name in steps}


# Each probe has its own saved benchmark folder: "shear" is
# tests/fisher_reference/, "3x2pt" is tests/fisher_reference/3x2pt/ (in a
# run of run_end_to_end.sh the run's copy, reference_folder()).
BENCHMARK_PROBES = ("shear", "3x2pt")


def reference_folder():
    """Return tests/fisher_reference, or its copy in a test run (RUN/tests/).

    The run's copy holds the benchmark yamls the run's selections wrote
    (baseline_yamls.test_input), so E5 and the FoM screens compute at
    the run's MCMC settings.

    Returns:
      the folder (Path).
    """
    from shared_test_units.baseline_yamls import test_input

    return Path(test_input(
        tests_dir=project / "tests",
        relative="fisher_reference",
    ))


# The finite-difference step of the standard benchmarks: their TATT
# amplitude DES_A2_1 = 0.01 is close to zero, so its step is 10% of the
# benchmark proposal width (0.05) instead of a step relative to the
# fiducial. A configuration with a top-level fisher_steps block
# (shared_test_units.emulator.FISHER_YAML_KEYS) uses that block instead.
STANDARD_FISHER_STEPS = {"DES_A2_1": 0.05}


# E5 compares only points whose CAMB sigma8 lies in this window, the
# fiducial region the samplers reach: random and focused points outside
# it are drawn again; rows of a --points table outside it are not scored.
SIGMA8_WINDOW = (0.6, 1.0)


def standard_fisher_center(
    probe,  # "shear" or "3x2pt"
):
    """Return the center of the standard FoM screen of one probe.

    The screen opens the dark-energy coordinates at the Evaluate fiducial
    (w0 = -1, wa = 0): the benchmark's evaluate override, updated with the
    Evaluate example's override and its fixed w and w0pwa. The example is
    read from its baseline copy (tests/baseline_yamls/, or the working
    copy of a test run: baseline_yamls.yaml_path), so an edit of the
    user's example does not move the center. Its full CPL matrix also gives
    the conditional LCDM amplitude-matter target.

    Arguments:
      probe = "shear" (tests/baseline_yamls/EXAMPLE_EVALUATE1.yaml) or "3x2pt"
              (tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml).

    Returns:
      {parameter name: value} of the center.
    """
    from cobaya.yaml import yaml_load_file

    benchmark_yaml = reference_folder() / "benchmark.yaml"
    if "shear" != probe:
        benchmark_yaml = reference_folder() / probe / "benchmark.yaml"
    number = 1 if "shear" == probe else 2
    from shared_test_units.baseline_yamls import yaml_path

    evaluate_yaml = yaml_path(
        tests_dir=project / "tests",
        relative=f"EXAMPLE_EVALUATE{number}.yaml",
    )
    evaluate = yaml_load_file(str(evaluate_yaml))
    settings = yaml_load_file(str(benchmark_yaml))
    center = dict(settings["sampler"]["evaluate"]["override"])
    center.update(evaluate["sampler"]["evaluate"]["override"])
    for name in ("w", "w0pwa"):
        center[name] = float(evaluate["params"][name]["value"])
    return center


def standard_fom_inputs(
    probe,  # "shear" or "3x2pt"
    ladder,  # the accuracy ladder of the screen (check_fom_convergence.JOINT_LADDER)
):
    """Return what the standard FoM screen of one probe is computed from.

    No model is built. The inputs are those main() passes to the Fisher
    check for the standard benchmark: the resolved benchmark input
    (Cobaya's update_info fills every class default, so a new MCMC
    default of the class yaml shows here), the finite-difference steps,
    the FoM pairs, the center, the declared amplitude-bias cuts and the
    accuracy ladder. A test driver hashes them into the receipt of the
    published screen (fisher_region.py).

    Arguments:
      probe = "shear" or "3x2pt".
      ladder = the (likelihood, CAMB) settings of the three stages.

    Returns:
      dict {"info", "fisher_steps", "fom_pairs", "center",
      "amplitude_bias_cuts", "ladder"}.
    """
    from cobaya.input import update_info
    from cobaya.yaml import yaml_load_file

    benchmark_yaml = reference_folder() / "benchmark.yaml"
    if "shear" != probe:
        benchmark_yaml = reference_folder() / probe / "benchmark.yaml"
    info = yaml_load_file(str(benchmark_yaml))
    info.pop("sampler", None)
    info.pop("output", None)
    yaml_options = fisher_yaml_options(benchmark_yaml)
    steps = yaml_options.get("fisher_steps", STANDARD_FISHER_STEPS)
    return {
        "info": update_info(info),
        "fisher_steps": steps,
        "fom_pairs": yaml_options.get("fom_pairs"),
        "center": standard_fisher_center(probe=probe),
        "amplitude_bias_cuts": declared_amplitude_bias_cuts(
            yaml_load_file(str(benchmark_yaml)).get("prior")),
        "ladder": ladder,
    }


def fisher_settings(
    filename,  # survey example or Fisher benchmark
    lcdm,  # True when preparing the fixed-dark-energy copy
):
    """Use the same lens-bin boundaries in Cobaya and the Fisher contours."""
    from cobaya.yaml import yaml_load_file

    settings = yaml_load_file(str(filename))
    prior = settings.get("prior")
    if lcdm and prior and "max(" in str(prior.get("amplitude_cut", "")):
        from fisher_region import split_amplitude_cut

        for name in prior:
            if name.startswith("amplitude_cut_"):
                raise ValueError(
                    f"Both amplitude_cut and {name} in {filename}. "
                    "Use one combined cut or one cut per lens bin."
                )
        settings["prior"] = split_amplitude_cut(prior=prior)
    return settings


def write_lcdm_input(
    settings,  # private copy returned by fisher_settings
    destination,  # temporary YAML for this Fisher calibration
):
    """Fix both dark-energy coordinates in the Fisher input and write it.

    Arguments:
      settings    = survey input with its individual amplitude cuts.
      destination = path of the temporary YAML.
    Side effects:
      Update the sampled point and parameter definitions in this copy only.
    """
    from cobaya.yaml import yaml_dump

    params = settings["params"]
    override = settings["sampler"]["evaluate"]["override"]
    for name in ("w", "w0pwa"):
        override.pop(name, None)
    # w0pwa stays a fixed, dropped parameter: the EMUL2 support cut
    # emulator_w0pwa_cap of the matched example reads its value
    params["w0pwa"] = {"value": -1.0, "drop": True}
    params["w"] = {"value": -1.0, "latex": params["w"].get("latex", "w_0")}
    params["wa"] = {"value": 0.0, "latex": params["wa"].get("latex", "w_a")}
    destination.write_text(yaml_dump(settings))


def main(
    *,
    fisher=False,  # True runs the CAMB Fisher convergence check
    ladders=None,  # named accuracy ladders available to the Fisher check
):
    """Parse the command line and run the shared comparison for this project.

    Arguments:
      fisher = False for the emulator comparison (this file's command);
        True for the CAMB-only FoM convergence check that
        check_fom_convergence.py runs. The two modes share the benchmark
        and the MPI split. The Fisher mode adds --validate-fisher-steps
        and --save-fisher-contours; the comparison adds --no-fisher,
        --fisher-reference and --plot-only.

    Exits the process with status 1 when any comparison failed, else 0.
    """
    description = (
        "Screen the CAMB Fisher FoM with one fixed stencil spacing."
        if fisher else __doc__
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--configuration", default=None)
    parser.add_argument("--mcmc-w0wa", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--bank-reference", type=Path)
    parser.add_argument(
        "--matched-folder",
        type=Path,
        default=None,
        help="--mcmc-w0wa: reference folder with benchmark.yaml (default "
             "tests/fisher_reference/mcmc_w0wa/<probe>)",
    )
    parser.add_argument(
        "--matched-mcmc",
        type=Path,
        default=None,
        help="--mcmc-w0wa: the MCMC yaml the Fisher matches (default the "
             "baseline yamls tests/baseline_yamls/mcmc/EXAMPLE_MCMC3.yaml "
             "shear, EXAMPLE_MCMC4.yaml 3x2pt)",
    )
    parser.add_argument(
        "--fom-pairs",
        default=None,
        help="FoM target pairs x:y,... (default: the configuration's fom_pairs "
             "key, else the detected CPL and (As_1e9, omegam) targets)",
    )
    parser.add_argument(
        "--pairs",
        default=None,
        help="Planes x:y,... added to the figure and saved contours "
             "(default omegam:As_1e9,w:wa; planes the data lack are left out)",
    )
    parser.add_argument(
        "--probe",
        choices=BENCHMARK_PROBES,
        default="shear",
        help="Select the saved cosmic shear or full 3×2pt benchmark",
    )
    parser.add_argument(
        "--models",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=137,
    )
    parser.add_argument(
        "--limit",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--points",
        type=Path,
        help="Named-column parameter table instead of random draws",
    )
    parser.set_defaults(
        no_fisher=False,
        fisher_reference=None,
        plot_only=None,
        validate_fisher_steps=False,
        save_fisher_contours=False,
    )
    if fisher:
        parser.add_argument(
            "--validate-fisher-steps",
            action="store_true",
            help="Explicitly audit full h/h2 and higher-accuracy grids",
        )
        parser.add_argument(
            "--save-fisher-contours",
            action="store_true",
            help="Also integrate bounded contours for future plots",
        )
    else:
        parser.add_argument(
            "--no-fisher",
            action="store_true",
            help="Omit the saved Fisher contour",
        )
        parser.add_argument(
            "--fisher-reference",
            type=Path,
            help="Use a different saved Fisher reference directory",
        )
    parser.add_argument(
        "--output",
        type=Path,
        help="New result directory below project chains/",
    )
    if not fisher:
        parser.add_argument(
            "--plot-only",
            type=Path,
            help="Redraw a completed comparison directory",
        )
    parser.add_argument(
        "--fisher-sample-power",
        type=int,
        default=18,
        help="log2 bounded-Fisher proposals per repetition",
    )
    parser.add_argument(
        "--advisory",
        action="store_true",
        help="Report error sizes; fail only incomplete calculations",
    )
    parser.add_argument(
        "--local-points",
        type=Path,
        default=None,
        help="Named-column table replacing the generated local comparison points",
    )
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="Distribute points and Fisher columns across MPI ranks",
    )
    parser.set_defaults(ladder=None, lcdm=False)
    if fisher and ladders:
        parser.add_argument(
            "--ladder",
            choices=ladders,
            help="Run this accuracy ladder of check_fom_convergence.py",
        )
    if fisher:
        parser.add_argument(
            "--lcdm",
            action="store_true",
            help="Fix w0 = -1 and wa = 0 (the benchmark samples w0 and wa)",
        )
    args = parser.parse_args()
    if args.ladder and args.validate_fisher_steps:
        parser.error("--ladder belongs to the cheap screen, not --validate-fisher-steps.")
    if args.mcmc_w0wa:
        if not fisher or args.lcdm or args.configuration or args.ladder or args.validate_fisher_steps:
            parser.error("--mcmc-w0wa requires the matched w0wa Fisher screen")
        from mcmc_w0wa_fisher import configuration, bank, run, preflight
        # the matched folder and MCMC yaml; None keeps the defaults of
        # mcmc_w0wa_fisher.matched_paths
        matched = {
            "folder": args.matched_folder,
            "mcmc": args.matched_mcmc,
        }
        if args.bank_reference:
            if args.mpi or int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
                parser.error("Bank generation requires one process without --mpi")
            if args.output is None:
                parser.error("Bank generation requires --output")
            bank(args.probe, args.bank_reference, args.output, **matched)
            return
        if args.output is None and not args.preflight:
            parser.error("--mcmc-w0wa requires --output")
        import cosmolike_des_y3_interface as ci
        mpi_comm = None
        if args.mpi:
            from mpi4py import MPI
            mpi_comm = MPI.COMM_WORLD
        elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
            parser.error("Use --mpi with mpirun")
        os.chdir(root)
        if args.preflight:
            import json
            records = preflight(args.probe, ladders["joint"], ci.get_inv_cov_masked, ci,
                                mpi_comm, **matched)
            if mpi_comm is None or mpi_comm.Get_rank() == 0:
                print(json.dumps(records, indent=2))
            return
        run(args.probe, args.output, ladders["joint"], fisher_calibration_columns,
            ci.get_inv_cov_masked, ci, mpi_comm, fom_pairs=args.fom_pairs, **matched)
        return
    if args.preflight or args.bank_reference:
        parser.error("--preflight/--bank-reference require --mcmc-w0wa")
    if args.matched_folder is not None or args.matched_mcmc is not None:
        parser.error("--matched-folder/--matched-mcmc require --mcmc-w0wa")
    import cosmolike_des_y3_interface as ci
    benchmark = reference_folder()
    if "shear" != args.probe:
        benchmark /= args.probe
    benchmark_yaml = benchmark / "benchmark.yaml"
    if args.configuration is None:
        args.configuration = str(benchmark_yaml)
    # Both sides resolved: tests/fisher_reference may be a symbolic link,
    # and the resolved configuration path never contains one.
    configuration_path = (project / args.configuration).resolve()
    standard_configuration = configuration_path == benchmark_yaml.resolve()
    # Each rank owns its Cobaya model and native state. The shared test
    # distributes different jobs and lets rank zero write combined results.
    # Cobaya's own MPI remains disabled; this driver owns the work split.
    mpi_comm = None
    if args.mpi:
        from mpi4py import MPI
        mpi_comm = MPI.COMM_WORLD
    elif 1 < int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")):
        parser.error("Use --mpi with mpirun to distribute work without duplicate writes.")
    if 1 > args.models or 0 >= args.limit:
        parser.error("models and limit must be positive")
    points_file = args.points.resolve() if args.points is not None else None
    title = "DES Y3 - Cosmic shear" if "shear" == args.probe else "DES Y3 - 3x2pt"
    if not fisher and (mpi_comm is None or 0 == mpi_comm.Get_rank()):
        import matplotlib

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
        matplotlib.rcParams['axes.labelsize'] = 24
        matplotlib.rcParams['xtick.labelsize'] = 22
        matplotlib.rcParams['ytick.labelsize'] = 19
        matplotlib.rcParams['legend.fontsize'] = 22
        matplotlib.rcParams['figure.titlesize'] = 26
    if args.plot_only is not None:
        if mpi_comm is not None and 0 != mpi_comm.Get_rank():
            sys.exit(0)
        output = args.plot_only.resolve()
        saved = output / "source.yaml"
        if saved.is_file():
            from cobaya.yaml import yaml_load_file

            survey = next(iter(yaml_load_file(str(saved))["likelihood"]))
            titles = {
                "des_y3.cosmic_shear": "DES Y3 - Cosmic shear",
                "des_y3.combo_3x2pt": "DES Y3 - 3x2pt",
            }
            title = titles.get(survey, "DES Y3")
        local = output / "local"
        plot_matter_emulator_fisher(
            output=output / "fisher",
            points_file=output / "points.txt",
            distances_file=output / "distances.txt",
            project_name=title,
            local_points_file=local / "points.txt" if local.is_dir() else None,
            local_distances_file=local / "distances.txt" if local.is_dir() else None,
            pairs=args.pairs,
        )
        sys.exit(0)
    output_dir = args.output.resolve() if args.output is not None else None
    local_points = args.local_points.resolve() if args.local_points is not None else None
    # The standard run (benchmark YAML, 25 models, seed 137, no
    # --points table) reads the saved point tables instead of drawing.
    official = (standard_configuration and 25 == args.models
                and 137 == args.seed and points_file is None)
    fisher_reference = args.fisher_reference
    if fisher_reference is not None:
        fisher_reference = fisher_reference.resolve()
    # A fresh Fisher calibration generates its own broad and focused points.
    if official and not fisher:
        points_file = benchmark / "prior_25_joint.txt"
        if local_points is None:
            local_points = benchmark / "focused_25_joint.txt"
        for required_table in (points_file, local_points):
            if not required_table.is_file():
                parser.error(f"Required benchmark table is missing: {required_table}")
    if standard_configuration and fisher_reference is None:
        fisher_reference = benchmark
    # The Fisher options of the configuration (fisher_steps, fom_pairs),
    # read before the --lcdm copy below is written
    yaml_options = fisher_yaml_options(project / args.configuration)
    cuts = {}
    if fisher:
        # A 3x2pt configuration keeps the clustering amplitude of every
        # lens bin bounded with one prior per bin,
        # (A_s/A_s,fid)(b_i/b_i,fid)^2 <= limit (10^9 A_s = As_1e9, b_i =
        # DES_B1_i). The shared Fisher refuses an external prior it is
        # not told about, so each amplitude_cut* prior of the yaml is
        # read into the declared form (amplitude, bias, reference
        # 10^9 A_s, fiducial b_i, limit) and kept as a hard boundary of
        # the bounded Fisher contours.
        settings = fisher_settings(
            filename=project / args.configuration,
            lcdm=args.lcdm,
        )
        cuts = declared_amplitude_bias_cuts(settings.get("prior"))
    fisher_steps = None
    if fisher and standard_configuration:
        fisher_steps = STANDARD_FISHER_STEPS
    if fisher and "fisher_steps" in yaml_options:
        fisher_steps = yaml_options["fisher_steps"]
    fom_pairs = yaml_options.get("fom_pairs")
    if args.fom_pairs is not None:
        fom_pairs = args.fom_pairs
    fisher_center = None
    if (fisher and standard_configuration
            and not args.save_fisher_contours and not args.lcdm):
        # The notebooks open the dark-energy coordinates at the Evaluate
        # fiducial. Its full CPL matrix also gives the conditional ΛCDM
        # amplitude–matter target when w0 = -1 and wa = 0.
        fisher_center = standard_fisher_center(probe=args.probe)
    if args.lcdm:
        # The CPL benchmark samples w0 and wa (fiducial w0 = -1, wa = 0),
        # so its Fisher matrix marginalizes over them; the LCDM FoM target
        # has w0 = -1 and wa = 0 fixed. This run fixes them in a temporary
        # copy of the configuration; its folder is removed when the
        # process ends.
        from tempfile import TemporaryDirectory

        scratch = TemporaryDirectory(prefix=f"{project.name}_lcdm_")
        lcdm_configuration = Path(scratch.name) / Path(args.configuration).name
        write_lcdm_input(settings=settings, destination=lcdm_configuration)
        args.configuration = str(lcdm_configuration)
    os.chdir(root)
    # A forecast starts at the ordinary benchmark and raises global controls
    # in three stages. Only selected derivative columns run at these settings;
    # the local-multiplier runtime search belongs to ordinary predictions.
    higher = (None, None)
    confirmation = None
    top = None
    if (fisher and standard_configuration and args.ladder is None
            and not args.validate_fisher_steps):
        higher, confirmation, top = ladders["joint"]
    failed = run_matter_emulator_prior_check(
        sigma8_window=SIGMA8_WINDOW,
        project=project,
        project_name=title,
        mpi_comm=mpi_comm,
        configuration=args.configuration,
        get_precision=ci.get_inv_cov_masked,
        n_models=args.models,
        seed=args.seed,
        limit=args.limit,
        fisher=fisher,
        fisher_center=fisher_center,
        fisher_accuracy_likelihood=higher[0],
        fisher_accuracy_camb=higher[1],
        fisher_confirmation_settings=confirmation,
        fisher_top_settings=top,
        fisher_accuracy_ladder=ladders[args.ladder] if args.ladder else None,
        fisher_steps=fisher_steps,
        fisher_fom_pairs=fom_pairs if fisher else None,
        plot_pairs=args.pairs,
        validate_fisher_steps=args.validate_fisher_steps,
        save_fisher_contours=args.save_fisher_contours,
        fisher_reference=None if args.no_fisher else fisher_reference,
        focused_models=25 if official or local_points is not None else 0,
        output_dir=output_dir,
        fisher_sample_power=args.fisher_sample_power,
        points_file=points_file,
        advisory=args.advisory,
        local_points_file=local_points,
        derivative_provider=fisher_calibration_columns,
        amplitude_bias_cuts=cuts,
    )
    sys.exit(1 if failed else 0)

if "__main__" == __name__:
    main()
