"""Fiducial accuracy checks A0–A12, N-random-models check AX99, native quadrature.

Each check scores two predictions of the same point with
delta chi2 = (v_pushed - v_ordinary)^T P (v_pushed - v_ordinary), where
P is the inverse covariance of the masked data vector (the survey
precision). Each fiducial check runs its model in a separate worker
process, which captures the theory vector at full precision, including
the NLA or TATT prescription of that check. The frozen observed-data
score only verifies that the captured vector reproduces the worker's
likelihood; it does not enter the prediction distance.

A0 changes one entry of ACCURACY_KNOBS at a time for the 3x2pt NLA
configuration. A1/A2 evaluate cosmic shear, A3/A4 2x2pt and A5/A6
3x2pt; A7-A12 repeat the six on the DES Y1 examples (example7 and
example8), each against its own synthetic data vectors. In each pair
the first uses NLA and the second TATT. The pushed settings are
HIGH_ACCURACY_LIKELIHOOD and HIGH_ACCURACY_CAMB_EXTRA_ARGS. For A1-A12
the worker of tests/cocoa_test_utils.py also sets nonlimber_zmax = 4.5 in
a private copy of HIGH_ACCURACY_LIKELIHOOD, because the shifted DES Y1
source distributions reach z = 4.04, above the shipped endpoint 4. The
ordinary predictions, A0 and AX99 keep the shipped value.

AX99 is the N-random-models check: it evaluates the MCMC setting at the
50 broad and held points of tests/nmodels_points_example2.npz and the 25
focused points of tests/nmodels_focused_example2.npz, against the stored
pushed vectors of tests/frozen/.

The native integration checks compare quadrature settings with level 7
(probe multipliers 2; the finer reference has multipliers 4):
  - at the 25 focused points of each probe, drawn from its CPL Fisher
    benchmark (test_focused_native_accuracy, --select-focused-native).
    The MCMC native setting (the integration_accuracy level and probe
    multipliers the class yamls ship) is the first candidate, in
    node-count order, with delta chi2 < 0.2 at every focused point;
  - at the 25 broad points of fisher_reference/3x2pt/prior_25_joint.txt
    (TestNativeIntegrationAccuracy, --native-mpi): the postprocessing
    setting.
The references come from the project's reference store,
tests/data_vector/references/ (shared_test_units.reference_store), when
an entry with the same key exists; otherwise they are computed and
written into it (--recompute-references computes them again). Rules and
results: tests/data_vector/README.md.

The A checks, AX99 and the native scan are advisory: they print delta
chi2 and do not fail on its size. test_focused_native_accuracy fails
when the MCMC quadrature differs from level 7 by delta chi2 of 0.2 or
more at a focused point. Any check fails when a point table or a stored
reference no longer matches its pin. The message names the point and
the setting.

Run the tests from the Cocoa/ folder (start_cocoa.sh sourced). A
high-accuracy evaluation takes minutes, not seconds, so the file is far
slower than the rest of the suite; the native integration scan takes
hours, and pytest skips it unless COCOA_TEST_NATIVE_SCAN=1:

    python -m pytest -s ./projects/des_y3/tests/data_vector/test_accuracy.py

To run the rest of the suite without this file:

    python -m pytest ./projects/des_y3/tests --ignore \\
        ./projects/des_y3/tests/data_vector/test_accuracy.py

The cost search times a refinement with the timing thread count (five
OpenMP threads, or every core of a machine with fewer than five;
shared_test_units.common.TIMING_OMP_THREADS) and single-threaded BLAS:

    OMP_NUM_THREADS=5 COCOA_NATIVE_COST_SEARCH=1 \\
        python -m pytest -s \\
        projects/des_y3/tests/data_vector/test_accuracy.py -k native_cost_search

It uses 25 focused and 25 broad joint cosmology and nuisance rows. If
level zero and unit local factors cover both groups, it stops.
Otherwise it measures the relevant shear, galaxy–shear and clustering
factors separately, then tries combined local factors and a global
refinement as needed. Each stage ranks passing choices by their measured
mean native time on ten changing points. The focused rows set the ordinary
accuracy requirement. Results for the broader prior are saved separately
under chains/native_integration.

Started as a script, the first argument selects one mode (the end-to-end
scripts run_numerical_accuracy.sh and check_end_to_end.sh run them in
order); probe P is shear or 3x2pt:

    python projects/des_y3/tests/data_vector/test_accuracy.py MODE ...

    --native-mpi --native-output NEW_FOLDER [--recompute-references]
        the native integration scan on MPI ranks (TestNativeIntegrationAccuracy);
    --install-native SCAN_FOLDER [--figures FOLDER]
        copy a scan's records into tests/data_vector/figures and print
        whether the postprocessing setting changed;
    --redraw-native TABLE_FOLDER
        redraw the native figure from saved tables, without a model;
    --select-focused-native --probe P --output NEW_FOLDER [--mpi] \\
        [--recompute-references]
        select the MCMC native setting of P on its 25 focused points
        (--mpi splits the rows of every trial over MPI ranks);
    --apply-focused-native NEW_FOLDER --probe P [--change-log FILE] \\
        [--write-yamls]
        report the yaml lines the selection changes in the class yamls
        and in every example or benchmark yaml that pins the keys (lines
        that start with "RECOMMENDED"; nothing is written); --write-yamls
        writes them and publishes the records into
        tests/data_vector/figures/;
    --cost-seed NATIVE_3X2PT_NLA_RECORD
        print the seed of the native point with the largest 3x2pt NLA
        delta chi2 at level 0 (cost_diagnostic_seed);
    --check-reference-store [--dry-run]
        recompute the first row of one stored reference and compare it
        with the store (--dry-run checks the stored files only, no model);
    diagnose [--mpi] [--cost-point largest | --seed N] ...
        the cost diagnostic (shared_test_units/accuracy_and_grid.py);
        --cost-point largest picks the broad point with the largest MCMC
        delta chi2 of the N-random-models record.

A mode on MPI ranks starts with mpirun (README.md of this folder gives
the Linux binding options):

    mpirun -n 2 python -m mpi4py \\
        projects/des_y3/tests/data_vector/test_accuracy.py \\
        --native-mpi --native-output NEW_FOLDER
"""

import os
import sys

# The MPI modes split their work over MPI ranks with mpi4py.
# COBAYA_NOMPI=1 makes Cobaya behave as if it ran in one process: each
# rank builds and evaluates its own model, and Cobaya's own MPI handling
# (meant for its samplers) never runs. Cobaya reads the variable when it
# is imported, so it is set here, before any import that loads Cobaya.
# COCOA_NATIVE_MPI=1 tells the shared native suite
# (shared_test_units/native_integration.py) to use MPI.COMM_WORLD.
if "--native-mpi" in sys.argv:
    os.environ["COBAYA_NOMPI"] = "1"
    os.environ["COCOA_NATIVE_MPI"] = "1"
# sys.argv[1:2] is a list holding the first argument, or an empty list
# when there is none (a slice never raises IndexError). The two modes may
# run on MPI ranks (with --mpi); on one process the variable is harmless.
if sys.argv[1:2] in (["diagnose"], ["--select-focused-native"]):
    os.environ["COBAYA_NOMPI"] = "1"

# A mode without MPI support, started by mpirun on R ranks, would run R
# identical copies that write the same files; stop such a launch. An MPI
# launcher puts the number of ranks into the environment before Python
# starts, so no mpi4py import is needed to read it: OMPI_COMM_WORLD_SIZE
# (Open MPI), PMI_SIZE (MPICH and Intel MPI), PMIX_SIZE (PMIx launchers,
# such as Slurm's srun) and MV2_COMM_WORLD_SIZE (MVAPICH2). The check runs
# only when the file is started as a script; pytest imports it.
if "__main__" == __name__:
    launched_ranks = 1
    for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
        launched_ranks = max(launched_ranks, int(os.environ.get(key, "1")))
    if 1 < launched_ranks:
        native_mpi = sys.argv[1:2] == ["--native-mpi"]
        parallel = sys.argv[1:2] in (["diagnose"], ["--select-focused-native"])
        if not native_mpi and not (parallel and "--mpi" in sys.argv):
            raise SystemExit(
                "MPI launch requires --native-mpi, diagnose --mpi or "
                "--select-focused-native --mpi."
            )

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")


# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units import accuracy_and_grid as native_accuracy
from shared_test_units.survey_reporting import PINNED_EXCLUDED
from shared_test_units.suites import nmodels_draw
from shared_test_units import projection_suites
import shared_test_units as cct
import numpy as np

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the advisory class; assigning its return value to the usual
# module-level name is what makes pytest collect it here, with
# unchanged test ids. Each roster row is (method name, advisory
# label, example, TATT flag, report label); knob_scan binds the
# example the one-knob-at-a-time scan evaluates.
TestAccuracyAdvisory = u.accuracy_suite(
    u,
    name="TestAccuracyAdvisory",
    checks=(
        (
            "test_a1_cosmic_shear_nla",
            "A1",
            "example1",
            False,
            "example1 (cosmic shear, NLA)",
        ),
        (
            "test_a2_cosmic_shear_tatt",
            "A2",
            "example1",
            True,
            "example1 (cosmic shear, TATT)",
        ),
        (
            "test_a3_2x2pt_nla",
            "A3",
            "example2_2x2pt",
            False,
            "example2_2x2pt (2x2pt, NLA)",
        ),
        (
            "test_a4_2x2pt_tatt",
            "A4",
            "example2_2x2pt",
            True,
            "example2_2x2pt (2x2pt, TATT)",
        ),
        (
            "test_a5_3x2pt_nla",
            "A5",
            "example2",
            False,
            "example2 (3x2pt, NLA)",
        ),
        (
            "test_a6_3x2pt_tatt",
            "A6",
            "example2",
            True,
            "example2 (3x2pt, TATT)",
        ),
        # the DES Y1 examples (cases 7 and 8) on the same likelihood
        # classes, each against its own synthetic data vectors
        (
            "test_a7_cosmic_shear_nla_y1",
            "A7",
            "example7",
            False,
            "example7 (DES Y1 cosmic shear, NLA)",
        ),
        (
            "test_a8_cosmic_shear_tatt_y1",
            "A8",
            "example7",
            True,
            "example7 (DES Y1 cosmic shear, TATT)",
        ),
        (
            "test_a9_2x2pt_nla_y1",
            "A9",
            "example8_2x2pt",
            False,
            "example8_2x2pt (DES Y1 2x2pt, NLA)",
        ),
        (
            "test_ax10_2x2pt_tatt_y1",
            "A10",
            "example8_2x2pt",
            True,
            "example8_2x2pt (DES Y1 2x2pt, TATT)",
        ),
        (
            "test_ax11_3x2pt_nla_y1",
            "A11",
            "example8",
            False,
            "example8 (DES Y1 3x2pt, NLA)",
        ),
        (
            "test_ax12_3x2pt_tatt_y1",
            "A12",
            "example8",
            True,
            "example8 (DES Y1 3x2pt, TATT)",
        ),
    ),
    knob_scan="example2",
)

TestAccuracyBoundaries = native_accuracy.boundary_suite(script=__file__)
NATIVE_FAMILIES = native_accuracy.NATIVE_FAMILIES
NATIVE_REFERENCE = projection_suites.NATIVE_EXTENDED_REFERENCE
NATIVE_FINER = projection_suites.NATIVE_EXTENDED_FINER

FOCUSED_NATIVE_DEFAULTS = {
    "shear": ("des_y3.cosmic_shear",),
    "3x2pt": ("des_y3.combo_3x2pt", "des_y3.combo_2x2pt"),
}


def _native_reference(
    example,  # example key selecting the probe's Fisher reference
):
    """Return the directory and pin of the probe's 25 saved joint draws.

    The pin keeps every quadrature candidate at the same cosmologies and
    nuisance parameters. It is the digest of the table's payload (names,
    values, seed; shared_test_units.common.focused_table_digest), not of
    its file bytes. The returned directory holds the full draws and the
    Fisher summary (reference.json, bounded_covariance.txt) that defines
    their region; tests/fisher_region.py draw writes the draws and their
    pins into tests/fisher_reference/pins.json.

    Arguments:
      example = the frozen example of the probe, example1 (shear) or
                example2 (3x2pt).

    Returns:
      (directory, pin): fisher_reference/ for shear, fisher_reference/
      3x2pt/ for 3x2pt (the run's copy in a run of run_end_to_end.sh),
      and the pin of its focused_nuisance_25.npz.
    """
    # the run's copy in a run of run_end_to_end.sh (its benchmark yamls
    # follow the run's selections), else the committed folder
    directory = u.test_input("fisher_reference")
    if "example2" == example:
        return (
            os.path.join(directory, "3x2pt"),
            u.focused_pin("fisher_reference/3x2pt/focused_nuisance_25.npz"),
        )
    assert "example1" == example
    return (
        directory,
        u.focused_pin("fisher_reference/focused_nuisance_25.npz"),
    )


def cost_diagnostic_seed(
    record,  # the installed native record of 3x2pt NLA (native_integration_3x2pt_nla.txt)
):
    """Return the seed of the point the complete-model cost diagnostic studies.

    The rule: among the native stress points, the one with the largest 3x2pt
    NLA delta chi2 at level 0 with unit multipliers (the row 0 1 1 1 of the
    record); a tie goes to the lowest seed. The native scan of the end-to-end
    run writes the record, so the point follows the current point table.

    Arguments:
      record = path of native_integration_3x2pt_nla.txt.

    Returns:
      the seed, an int.

    Raises:
      ValueError when the record has no column header or no row 0 1 1 1.
    """
    names = None
    with open(record) as handle:
        for line in handle:
            words = line.split()
            if 2 <= len(words) and "#" == words[0] and "integration_accuracy" == words[1]:
                names = words[1:]
            elif names is not None and words and not line.startswith("#"):
                if [0, 1, 1, 1] == [int(float(word)) for word in words[:4]]:
                    best = None
                    for name, value in zip(names, words, strict=True):
                        if not name.startswith("delta_chi2_seed"):
                            continue
                        seed = int(name[len("delta_chi2_seed"):])
                        # largest value; on a tie the lowest seed
                        if (best is None or float(value) > best[0]
                                or (float(value) == best[0] and seed < best[1])):
                            best = (float(value), seed)
                    if best is not None:
                        return best[1]
    raise ValueError(f"{record} has no column header or no row 0 1 1 1.")


# The stored reference the agreement check recomputes: the level-7
# reference of cosmic shear with TATT on its 25 focused points. TATT is
# the family whose vectors differ most between two processes (FAST-PT
# amplifies the last bits of CAMB's linear power), and cosmic shear is
# the cheapest probe to evaluate.
def validate_cost_scores(scores, points, center):
    """Require finite distances for the same ordered model rows as the point bank.

    Arguments:
      scores = (n_points, 3) array of the broad score record: Omega_m,
               the largest amplitude ratio (A_s/A_s,fid)(b_i/b_i,fid)^2
               over the lens bins i, and the delta chi2 of the MCMC
               settings, one row per point.
      points = the broad points in bank order (nmodels_draw).
      center = the fiducial of example2 (nmodels_current_info), from
               which the amplitude ratios are computed.

    Raises:
      ValueError when the shape differs, a value is not finite, a delta
      chi2 is negative, or a row does not match its point's coordinates.
    """
    if scores.shape != (len(points), 3):
        raise ValueError(f"Expected {len(points)} broad rows and 3 columns, "
                         f"got {scores.shape}. Rerun Stage 4.")
    if not np.isfinite(scores).all() or np.any(scores[:, 2] < 0):
        raise ValueError("Invalid broad model scores. Rerun Stage 4.")
    for index, point in enumerate(points):
        ratio = cct.largest_amplitude_ratio(point=point, fiducial=center)
        if scores[index, 0] != point["omegam"] or scores[index, 1] != ratio:
            raise ValueError(f"Broad score row {index} differs from its model "
                             "coordinates. Rerun Stage 4.")


def cost_point_seed(
    rule,  # a name of COST_POINT_RULES
):
    """Return the seed of the cost-diagnostic point that a rule selects.

    The record is the broad score record of the N-random-models check; its
    row i belongs to the broad point of seed seeds[i], and its third column
    is the delta chi2 of the MCMC settings.

    Arguments:
      rule = "largest": the row with the largest delta chi2 (first on a tie).

    Returns:
      (seed, row, delta chi2, record path relative to tests/).

    Raises:
      ValueError for an unknown rule or inconsistent scores and points.
      FileNotFoundError if this run has no broad score record.
    """
    from shared_test_units.baseline_yamls import tests_path
    from shared_test_units.suites import nmodels_current_info

    if rule not in COST_POINT_RULES:
        raise ValueError(f"unknown --cost-point rule {rule!r}; use one of {COST_POINT_RULES}")

    relative = u.EXAMPLES["example2"]["nmodels_broad_scores"]
    # The cost search must read this run's measured scores, even on resume.
    path = u.test_output(relative)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {path}. Run the Stage 4 N-models check first.")
    scores = np.loadtxt(path, ndmin=2)
    table = tests_path(u, u.NMODELS_POINT_TABLES["example2"][0])
    with np.load(table, allow_pickle=False) as saved:
        seeds = saved["seeds"].tolist()
    points, _ = nmodels_draw(u=u, example="example2")
    _, center = nmodels_current_info(u=u, example="example2")
    validate_cost_scores(scores=scores, points=points, center=center)
    row = int(np.argmax(scores[:, 2]))
    return int(seeds[row]), row, float(scores[row, 2]), relative


study = native_accuracy.NativeAccuracy(
    u=u,
    script=__file__,
    defaults=FOCUSED_NATIVE_DEFAULTS,
    reference=NATIVE_REFERENCE,
    finer=NATIVE_FINER,
    excluded=PINNED_EXCLUDED,
    joint_reference=_native_reference,
    cost_seed=cost_point_seed,
    diagnostic_seed=cost_diagnostic_seed,
    install_pdf=True,
    check_timing=False,
)
_native_points = study._native_points
_open_reference_store = study._open_reference_store
plot_native_integration = study.plot_native_integration
NATIVE_PUBLISHED = study.published
_native_selected_setting = study._native_selected_setting
install_native = study.install_native
check_reference_store = study.check_reference_store
select_focused_native = study.select_focused_native
apply_focused_native = study.apply_focused_native
test_focused_native_accuracy, test_native_cost_search = (
    native_accuracy.native_pytest_functions(study))
test_native_cost_ranking = native_accuracy.test_native_cost_ranking
COST_POINT_RULES = native_accuracy.COST_POINT_RULES

TestNativeIntegrationAccuracy = projection_suites.native_integration_suite(
    u=u,
    survey="DES Y3",
    families=NATIVE_FAMILIES,
    select_points=_native_points,
    candidates=projection_suites.NATIVE_EXTENDED_CANDIDATES,
    reference_setting=NATIVE_REFERENCE,
    finer_setting=NATIVE_FINER,
    # the finer reference of each family comes from the reference store
    reference_producer=os.path.abspath(__file__),
    reuse_camb=True,
)


if __name__ == "__main__":
    study.main(native_suite=TestNativeIntegrationAccuracy)
