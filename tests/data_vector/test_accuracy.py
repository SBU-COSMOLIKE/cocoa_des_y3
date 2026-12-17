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
HIGH_ACCURACY_LIKELIHOOD and HIGH_ACCURACY_CAMB_EXTRA_ARGS.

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
        the cost diagnostic (shared_test_units/accuracy_diagnostic.py);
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

import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units.worker_process import run_worker
# cocoa_test_utils put the core folder on the import path, so the
# shared package (largest_amplitude_ratio) resolves here
from shared_test_units import reference_store
from shared_test_units.suites import nmodels_draw
from shared_test_units import projection_suites
import shared_test_units as cct
import numpy as np
import pytest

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


class TestAccuracyBoundaries(unittest.TestCase):
    """Check the accepted range of integration_accuracy, with no cosmology.

    integration_accuracy is an accuracy level, not a node count. Every
    quadrature of the shared core reads its magnitude |level| and picks
    a fixed number of Gauss-Legendre nodes from a table; level 0 already
    uses a nonzero number of nodes. Negative levels are accepted because
    the emulated-vector route of the likelihood (use_emulator = 1) asks
    for level -1, which therefore behaves as level 1.

    Most node tables stop growing at level 7 (8192 nodes). The rule of
    the cross-bin galaxy-clustering pairs grows more slowly, 128 + 64
    |level| nodes per panel, and reaches the same 8192-node cap at level
    126. init_accuracy_boost (cosmolike_core, generic_interface.cpp)
    therefore accepts [-126, 126] and exits the process outside it.

    Each trial imports the compiled project library in a separate
    process, so a refused level ends that process and not pytest.
    A failure means that guard changed: an accepted level exits, or
    +-127 is accepted or exits without the "must be in [-126, 126]"
    message.
    """

    def test_integration_levels(self):
        """Accept every level in [-126, 126]; refuse +-127 with the message."""
        from pathlib import Path

        interface = Path(__file__).resolve().parents[2] / "interface"
        code = (
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[2] "
            "/ 'external_modules/code/cosmolike_core'))\n"
            "from shared_test_units.worker_process import RANK_CPUS\n"
            "import cosmolike_des_y3_interface as ci\n"
            "ci.initial_setup()\n"
            "ci.init_accuracy_boost(accuracy_boost=1.0, "
            "integration_accuracy=int(sys.argv[2]))\n"
        )
        for level in (
            -1,
            0,
            10,
            62,
            126,
            -126,
            127,
            -127,
        ):
            with self.subTest(level=level):
                result = run_worker(
                    args=[
                        sys.executable,
                        "-c",
                        code,
                        str(interface),
                        str(level),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if 126 >= abs(level):
                    self.assertEqual(
                        result.returncode,
                        0,
                        result.stderr,
                    )
                    print(f"  PASS integration_accuracy={level}: accepted", flush=True)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        "must be in [-126, 126]",
                        result.stdout + result.stderr,
                    )
                    print(f"  PASS integration_accuracy={level}: rejected; "
                          "message confirms the allowed interval [-126, 126]",
                          flush=True)


# The six likelihoods, in the order of the A-checks. Each entry names its
# frozen configuration (a key of u.EXAMPLES, which holds the MCMC example
# settings), the intrinsic-alignment model (tatt False = NLA, True = TATT)
# and the label of the figure.
NATIVE_FAMILIES = {
    "shear_nla": {
        "example": "example1",
        "tatt": False,
        "label": "cosmic shear, NLA",
    },
    "shear_tatt": {
        "example": "example1",
        "tatt": True,
        "label": "cosmic shear, TATT",
    },
    "2x2pt_nla": {
        "example": "example2_2x2pt",
        "tatt": False,
        "label": "2x2pt, NLA",
    },
    "2x2pt_tatt": {
        "example": "example2_2x2pt",
        "tatt": True,
        "label": "2x2pt, TATT",
    },
    "3x2pt_nla": {
        "example": "example2",
        "tatt": False,
        "label": "3x2pt, NLA",
    },
    "3x2pt_tatt": {
        "example": "example2",
        "tatt": True,
        "label": "3x2pt, TATT",
    },
}


def _native_points():
    """Return the 25 broad points of the native check.

    The points are the rows of fisher_reference/3x2pt/prior_25_joint.txt,
    the broad table of the hybrid-emulator check and Figure 1 of the
    README, checked against the SHA-256 that joint_points.json records.
    Their ids are 1000 + the row number (1001 to 1025). Each likelihood
    keeps only the parameters it samples (projection_suites._family_point):
    the native models are LCDM, so the rows' w and w0pwa are not used.

    Returns:
      25 (id, point) pairs in table order.
    """
    import json

    folder = os.path.join(u.test_input("fisher_reference"), "3x2pt")
    table = os.path.join(folder, "prior_25_joint.txt")
    with open(os.path.join(folder, "joint_points.json")) as stream:
        expected = json.load(stream)["sha256"]["prior_25_joint.txt"]
    if expected != u.sha256_of(table):
        raise ValueError(f"{table} differs from the digest of joint_points.json.")
    with open(table) as stream:
        names = stream.readline().removeprefix("#").split()
    rows = np.loadtxt(table, ndmin=2)
    if rows.shape != (25, len(names)):
        raise ValueError(f"{table} must hold 25 rows of {len(names)} columns.")
    selected = []
    print("\n  Native integration points: the 25 broad points", flush=True)
    for row, values in enumerate(rows, start=1):
        point = {}
        for name, value in zip(names, values, strict=True):
            point[name] = float(value)
        print(f"    broad row {row} (id {1000 + row}): Omega_m "
              f"{point['omegam']:.4f}, n_s {point['ns']:.4f}", flush=True)
        selected.append((1000 + row, point))
    return selected


def _open_reference_store(
    recompute=False,  # True computes every reference again
):
    """Return the context of the project's reference store.

    Opening the store hashes the source files of the computation (a few
    seconds); each command opens it once.

    Arguments:
      recompute = True turns every lookup into a miss (--recompute-references).

    Returns:
      the context of shared_test_units.reference_store.open_store.
    """
    return reference_store.open_store(
        tests_dir=u.TESTS_DIR,
        producer=os.path.abspath(__file__),
        recompute=recompute,
    )


def plot_native_integration(directory):
    """Redraw the native quadrature figure from saved survey results.

    Arguments:
      directory = folder of the saved per-likelihood tables.

    Side effects:
      writes the figure into directory.
    """
    from shared_test_units.figures import plot_native_integration as draw

    draw(
        directory=directory,
        families=NATIVE_FAMILIES,
        n_candidates=None,
        tolerance=u.CHI2_TOLERANCE,
    )


TestNativeIntegrationAccuracy = projection_suites.native_integration_suite(
    u=u,
    survey="DES Y3",
    families=NATIVE_FAMILIES,
    select_points=_native_points,
    candidates=projection_suites.NATIVE_EXTENDED_CANDIDATES,
    reference_setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
    finer_setting=projection_suites.NATIVE_EXTENDED_FINER,
    # the finer reference of each family comes from the reference store
    reference_producer=os.path.abspath(__file__),
    reuse_camb=True,
)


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


# The published place of the native scan records (Figure 1 of the README);
# in a run of run_end_to_end.sh its copy in RUN/tests/ (u.test_output).
NATIVE_PUBLISHED = u.test_output("data_vector/figures")


def _native_selected_setting(
    path,  # a native_integration_selection.txt
):
    """Return the selected native setting of a selection table, or None.

    The table has one row per candidate: the controls first (one column
    per name of the header line), the last column the selected flag (1
    for the postprocessing choice).

    Arguments:
      path = the selection table.

    Returns:
      the controls of the selected row as a tuple of floats, or None
      when the file is missing or does not select exactly one row.
    """
    import numpy as np

    if not os.path.isfile(path):
        return None
    table = np.atleast_2d(np.loadtxt(path, comments="#"))
    chosen = np.flatnonzero(1 == table[:, -1])
    if 1 != len(chosen):
        return None
    count = len(projection_suites.NATIVE_EXTENDED_REFERENCE)
    return tuple(float(value) for value in table[chosen[0], :count])


def install_native(
    directory,  # folder of a completed native scan (--native-output)
    published=NATIVE_PUBLISHED,  # folder of the published records
):
    """Install a native scan's records and compare its postprocessing choice.

    Steps:
      1. read the published selection (the gray band of Figure 1);
      2. copy the six per-likelihood tables, the selection table and
         the figure (png, pdf) from directory into published;
      3. compare the new selected setting with the one of step 1.

    The selected setting is a postprocessing setting, not a yaml default:
    the installed selection table is its record (the cost diagnostic
    reads it with --native-selection; the README conclusion of "The
    17-setting scan" quotes it).

    Arguments:
      directory = folder of a completed native scan (--native-output).
      published = folder of the published records (default:
                  NATIVE_PUBLISHED, tests/data_vector/figures or its copy
                  in a test run).

    Returns:
      0. A changed setting is printed on a line that starts with
      "CHANGED" (git diff shows the new records).

    Raises:
      FileNotFoundError when a record of the scan is missing.
    """
    import shutil

    names = []
    for family in NATIVE_FAMILIES:
        names.append(f"native_integration_{family}.txt")
    for name in ("native_integration_selection.txt",
                 "native_integration_candidates.png",
                 "native_integration_candidates.pdf"):
        names.append(name)
    for name in names:
        if not os.path.isfile(os.path.join(directory, name)):
            raise FileNotFoundError(f"{directory} lacks {name}; rerun the native scan.")
    selection = "native_integration_selection.txt"
    old = _native_selected_setting(os.path.join(published, selection))
    new = _native_selected_setting(os.path.join(directory, selection))
    if new is None:
        raise ValueError(f"{directory}/{selection} has no selected row.")
    os.makedirs(published, exist_ok=True)
    for name in names:
        shutil.copyfile(os.path.join(directory, name), os.path.join(published, name))
        print(f"Installed {os.path.join(published, name)}", flush=True)
    keys = ("integration_accuracy", "integration_accuracy_ss",
            "integration_accuracy_gs", "integration_accuracy_gg")
    if old == new:
        print(f"Native postprocessing setting unchanged: {dict(zip(keys, new))}",
              flush=True)
        return 0
    print(
        "CHANGED: native postprocessing setting "
        f"{dict(zip(keys, new))}; previously {old}. The README conclusion of "
        "'The 17-setting scan' quotes the setting.",
        flush=True,
    )
    return 0


@pytest.mark.parametrize(
    "family",
    [
        "shear_nla",
        "shear_tatt",
        "3x2pt_nla",
        "3x2pt_tatt",
    ],
)
def test_focused_native_accuracy(
    family,  # survey probe and intrinsic-alignment prescription
):
    """Require ordinary quadrature to agree with level seven on the 25 full draws.

    Each probe uses its own CPL Fisher calibration. NLA and TATT compare the
    same cosmologies and nuisances, with the extra TATT coefficients fixed at
    the project's test values.

    Arguments:
      family = a key of NATIVE_FAMILIES; pytest runs the function once
               per entry of the parametrize list above.
    """
    directory, table_hash = _native_reference(NATIVE_FAMILIES[family]["example"])
    projection_suites.check_focused_native_accuracy(
        u=u,
        family=family,
        config=NATIVE_FAMILIES[family],
        directory=directory,
        table_hash=table_hash,
        reference_setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
        finer_setting=projection_suites.NATIVE_EXTENDED_FINER,
        store=_open_reference_store(),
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
AGREEMENT_FAMILY = "shear_tatt"
# A recomputed row must agree with the stored row to delta chi2 below this
# value: far above the noise between two processes (about 1e-11 for TATT)
# and far below the 0.2 accuracy limit of the tests.
AGREEMENT_LIMIT = 1.e-4


def check_reference_store(
    dry_run=False,  # True checks the stored files only (no model)
):
    """Recompute the first row of one stored reference and compare it with the store.

    A reused reference must give the numbers a new computation gives.
    This check reads the stored level-7 reference of AGREEMENT_FAMILY on
    its focused points (when the store holds one with today's key),
    evaluates its first point again in this process, and prints

        delta chi2 = (v_new - v_stored)^T C^-1 (v_new - v_stored)

    for that row. Before that, and alone with dry_run, every manifest
    entry is checked against its file without any model
    (reference_store.verify_store); an entry that would not be reused
    (a Git LFS pointer, other numbers) is listed, not counted as a
    failure: the run computes it again.

    Arguments:
      dry_run = True checks the stored files only.

    Returns:
      0 when the row agrees to delta chi2 < AGREEMENT_LIMIT, when the
      store holds no entry with today's key (nothing to compare), or with
      dry_run; 1 when the row differs by more.

    Raises:
      ValueError when the manifest cannot be read or the stored entry
      does not belong to today's precision and mask.
    """
    store_path = os.path.join(u.TESTS_DIR, reference_store.STORE_SUBFOLDER)
    checked, problems = reference_store.verify_store(path=store_path)
    print(f"reference store: {checked} entries hold the numbers of the manifest",
          flush=True)
    for line in problems:
        print(f"  not reusable (computed again when needed): {line}", flush=True)
    if dry_run:
        return 0
    family = AGREEMENT_FAMILY
    config = NATIVE_FAMILIES[family]
    directory, table_hash = _native_reference(config["example"])
    common, _ = projection_suites._focused_native_inputs(
        u=u,
        family=family,
        config=config,
        directory=directory,
        table_hash=table_hash,
    )
    store = _open_reference_store()
    setting = projection_suites.NATIVE_EXTENDED_REFERENCE
    key = projection_suites._native_reference_key(
        store=store,
        u=u,
        config=config,
        expected_camb=common["expected_camb"],
        family=family,
        setting=setting,
        points=common["points"],
        inputs=common["inputs"],
    )
    entry = reference_store.lookup(context=store, key=key)
    if entry is None:
        print(f"reference store agreement: no entry for {key['name']} "
              f"({key['reason']}); nothing to compare", flush=True)
        return 0
    # the same trial at the first focused point only
    first = dict(common)
    first["points"] = common["points"][:1]
    vectors, _, precision = projection_suites._native_trial(
        setting=setting,
        expected_precision=None,
        **first,
    )
    reference_store.check_entry(
        entry=entry,
        precision=precision,
        mask=reference_store.mask_from_precision(precision=precision),
        count=len(common["points"]),
    )
    difference = vectors[0] - entry["vectors"][0]
    delta = float(difference @ precision @ difference)
    row_id = common["points"][0][0]
    print(f"reference store agreement: {family} {setting}, Fisher row {row_id}: "
          f"delta chi2 {delta:.3g} between the stored and the new vector "
          f"(limit {AGREEMENT_LIMIT:g}; {entry['file']})", flush=True)
    if not delta < AGREEMENT_LIMIT:
        return 1
    return 0


# The likelihood classes whose MCMC native default each probe's focused
# selection sets. The 2x2pt class follows the 3x2pt selection: it runs the
# same galaxy-galaxy lensing and clustering rules, and it has no focused
# sample of its own.
FOCUSED_NATIVE_DEFAULTS = {
    "shear": ("des_y3.cosmic_shear",),
    "3x2pt": ("des_y3.combo_3x2pt", "des_y3.combo_2x2pt"),
}


def select_focused_native(
    probe,  # "shear" or "3x2pt"
    output,  # new folder receiving the records
    recompute_references=False,  # True computes the stored references again
    mpi_comm=None,  # distribute the rows of every trial over these ranks
):
    """Select the MCMC native setting of one probe on its 25 focused points.

    The NLA and TATT families of the probe walk the candidates of
    projection_suites.NATIVE_EXTENDED_CANDIDATES in node-count order and
    stop at the first one with delta chi2 < 0.2 at every focused point,
    against level 7 with multipliers 2 and against the finer reference
    (multipliers 4) (projection_suites.select_focused_native_setting).
    Both references come from the project's reference store when their
    key matches, and are written into it otherwise
    (recompute_references=True computes them again).

    With MPI, rank 0 walks the candidates and the other ranks evaluate
    the rows rank 0 sends them.

    Arguments:
      probe                = shear or 3x2pt; the NLA and TATT families
                             of that probe are selected together.
      output               = new folder that receives the records.
      recompute_references = True computes the stored level-7 references
                             again and rewrites their store entries.
      mpi_comm             = MPI communicator whose ranks share the rows
                             of every trial, or None for one process.

    Returns:
      0. The records go to output (focused_native_selection_<probe>.txt,
      focused_<family>.txt); apply_focused_native reports the selection
      (or, with write=True, writes it into the yamls).

    Raises:
      RuntimeError when the reference is unstable or no candidate passes.
    """
    families = {}
    for ia in ("nla", "tatt"):
        family = f"{probe}_{ia}"
        families[family] = NATIVE_FAMILIES[family]
    directory, table_hash, store = None, None, None
    root = mpi_comm is None or 0 == mpi_comm.Get_rank()
    error = None
    if root:
        try:
            directory, table_hash = _native_reference(families[f"{probe}_nla"]["example"])
            store = _open_reference_store(recompute=recompute_references)
        except Exception as caught:
            error = str(caught)
    # Only rank 0 reads the table and opens the store. If it failed alone,
    # the other ranks would wait forever for its first request. bcast is
    # a collective call: every rank calls it, and every rank receives
    # rank 0's value of error (None on success), so all ranks stop
    # together with the same message.
    if mpi_comm is not None:
        error = mpi_comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(error)
    setting = projection_suites.select_focused_native_setting(
        u=u,
        label=probe,
        families=families,
        directory=directory,
        table_hash=table_hash,
        candidates=projection_suites.NATIVE_EXTENDED_CANDIDATES,
        reference_setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
        finer_setting=projection_suites.NATIVE_EXTENDED_FINER,
        output=output,
        store=store,
        mpi_comm=mpi_comm,
    )
    if root:
        print(f"{probe}: selected MCMC native setting {setting}", flush=True)
    return 0


def apply_focused_native(
    directory,  # folder of a completed selection (--select-focused-native)
    probe,  # "shear" or "3x2pt"
    project=None,  # project folder to write; None = this project
    figures=None,  # published records folder; None = <project>/tests/data_vector/figures
    change_log=None,  # tab-separated log of every yaml change, or None
    write=False,  # True writes the yamls and the records; False only reports
    yamls=None,  # the working copies of a test run to write instead, or None
):
    """Make a focused native selection the MCMC default and publish its records.

    With write=False (the default) steps 2 and 3 only report: the yaml
    lines are printed as recommendations and logged, and nothing is
    written. With yamls (a test run), step 2 writes the working copies of
    the run instead (apply_selected_settings.apply_working) and step 3 is
    left out: the records stay in the run folder.

    Steps:
      1. read the selected setting of directory/focused_native_selection_
         <probe>.txt;
      2. write it into the class yamls of FOCUSED_NATIVE_DEFAULTS[probe]
         and into every example or benchmark yaml that pins one of the
         keys for those classes (apply_selected_settings.apply_defaults;
         the w0wa examples and the snapshots of PINNED_EXCLUDED keep
         their values);
      3. copy the selection record and the per-family records into
         figures (the README links figures/focused_<family>.txt).

    Arguments:
      directory  = folder of a completed selection
                   (--select-focused-native --output).
      probe      = shear or 3x2pt.
      project    = project folder whose yamls are written; None means
                   this project.
      figures    = folder of the published records; None means
                   <project>/tests/data_vector/figures.
      change_log = tab-separated file that logs every yaml change (or
                   recommendation), or None.
      write      = True writes the yamls and publishes the records;
                   False only reports the changes.
      yamls      = folder of the working copies of a test run (RUN/yamls)
                   to write instead, or None; the records then go into
                   the run's copy of the figures folder, never into
                   tests/.

    Returns:
      0. A changed default is printed on a line that starts with
      "CHANGED"; git diff shows the yamls.

    Raises:
      ValueError when the record names no selected setting or a record
      file is missing.
    """
    import shutil

    from apply_selected_settings import apply_defaults

    if project is None:
        project = os.path.dirname(u.TESTS_DIR)
    if figures is None:
        figures = os.path.join(project, "tests", "data_vector", "figures")
    record = os.path.join(directory, f"focused_native_selection_{probe}.txt")
    names = [os.path.basename(record)]
    for ia in ("nla", "tatt"):
        names.append(f"focused_{probe}_{ia}.txt")
    # validate every input before the first write
    for name in names:
        if not os.path.isfile(os.path.join(directory, name)):
            raise ValueError(f"{directory} lacks {name}; rerun --select-focused-native.")
    setting = projection_suites.read_focused_native_selection(record)
    if setting is None:
        raise ValueError(f"{record} names no selected MCMC setting.")
    values = {}
    for key, value in zip(projection_suites.NATIVE_KEYS, setting, strict=True):
        values[key] = value
    if yamls is not None:
        from apply_selected_settings import apply_working

        made = apply_working(
            folder=yamls,
            likelihoods=FOCUSED_NATIVE_DEFAULTS[probe],
            values=values,
            selection=f"test_accuracy.py --select-focused-native ({probe})",
            change_log=change_log,
        )
        print(f"working copies: MCMC native default of {probe} {values} "
              f"({len(made)} yaml lines changed in {yamls})", flush=True)
        # in a test run the records go into the run's copy of the published
        # folder (RUN/tests/data_vector/figures), where publish --kind run
        # finds them; never into tests/
        from shared_test_units.baseline_yamls import run_tests_dir

        if run_tests_dir() is not None:
            run_figures = os.path.join(run_tests_dir(), "data_vector", "figures")
            os.makedirs(run_figures, exist_ok=True)
            for name in names:
                shutil.copyfile(os.path.join(directory, name),
                                os.path.join(run_figures, name))
                print(f"Installed {os.path.join(run_figures, name)}", flush=True)
        return 0
    made = apply_defaults(
        project=project,
        likelihoods=FOCUSED_NATIVE_DEFAULTS[probe],
        values=values,
        selection=f"test_accuracy.py --select-focused-native ({probe})",
        change_log=change_log,
        write=write,
    )
    if not write:
        if made:
            print(f"RECOMMENDED: MCMC native default of {probe} {values} "
                  f"({len(made)} yaml lines, not written; --write-yamls writes "
                  "them and publishes the records)", flush=True)
        else:
            print(f"MCMC native default of {probe} unchanged: {values}", flush=True)
        return 0
    os.makedirs(figures, exist_ok=True)
    for name in names:
        shutil.copyfile(os.path.join(directory, name), os.path.join(figures, name))
        print(f"Installed {os.path.join(figures, name)}", flush=True)
    if made:
        print(f"CHANGED: MCMC native default of {probe} is now {values} "
              f"({len(made)} yaml lines). The README quotes the MCMC settings.",
              flush=True)
    else:
        print(f"MCMC native default of {probe} unchanged: {values}", flush=True)
    return 0


@pytest.mark.skipif(
    "1" != os.environ.get("COCOA_NATIVE_COST_SEARCH"),
    reason="set COCOA_NATIVE_COST_SEARCH=1 to time quadrature refinements",
)
@pytest.mark.parametrize("probe", ["shear", "3x2pt"])
def test_native_cost_search(
    probe,  # survey data vector, evaluated under NLA and TATT
):
    """Measure only settings required to find ordinary and broad-prior accuracy.

    Arguments:
      probe = shear or 3x2pt; pytest runs the function once per value.
    """
    families = {}
    for ia in ("nla", "tatt"):
        family = f"{probe}_{ia}"
        families[family] = NATIVE_FAMILIES[family]
    directory, table_hash = _native_reference(families[f"{probe}_nla"]["example"])
    active = ("integration_accuracy_ss",)
    if "3x2pt" == probe:
        active = projection_suites.NATIVE_KEYS[1:]
    projection_suites.search_native_integration_cost(
        u=u,
        families=families,
        active_keys=active,
        directory=directory,
        table_hash=table_hash,
    )


def test_native_cost_ranking():
    """A faster local refinement can beat the first passing setting."""
    unit = (0, 1, 1, 1)
    shear = (0, 2, 1, 1)
    clustering = (0, 1, 1, 2)
    # Each record gives max focused, max broad, and summed mean times in seconds.
    measured = {unit: (0.05, 0.3, 1.5)}
    assert unit == projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=False,
    )
    assert None is projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=True,
    )
    measured[shear] = (0.05, 0.1, 1.2)
    measured[clustering] = (0.05, 0.2, 0.8)
    assert clustering == projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=False,
    )
    assert shear == projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=True,
    )
    assert None is projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.04,
        include_broad=False,
    )
    for seconds in (0.0, float("nan")):
        with pytest.raises(ValueError, match="invalid measured likelihood time"):
            projection_suites._cheapest_native_setting(
                measured={unit: (0.05, 0.05, seconds)},
                tolerance=0.2,
                include_broad=False,
            )


# The rules of diagnose --cost-point. "largest": the broad N-models point
# with the largest delta chi2 of the MCMC settings against the pushed
# settings, in the score record the diagnosis itself reads.
COST_POINT_RULES = ("largest",)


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


if "__main__" == __name__:
    if sys.argv[1:2] == ["--native-mpi"]:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--native-mpi", action="store_true", required=True)
        parser.add_argument("--native-output", required=True, metavar="FRESH_DIRECTORY")
        parser.add_argument("--recompute-references", action="store_true",
                            help="compute the finer references again and rewrite "
                                 "their reference-store entries")
        args = parser.parse_args()
        # One instance of the test class, for one method. The test method
        # reads native_output and recompute_references from its instance,
        # the way this script passes the options; a set native_output also
        # lifts the skip that pytest applies to the hours-long scan.
        test = TestNativeIntegrationAccuracy("test_native_integration_accuracy")
        test.native_output = args.native_output
        test.recompute_references = args.recompute_references
        suite = unittest.TestSuite()
        suite.addTest(test)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
    elif sys.argv[1:2] == ["diagnose"]:
        from shared_test_units.accuracy_diagnostic import main

        # --cost-point RULE: the point chosen by a rule (cost_point_seed),
        # passed on to the diagnosis as --seed
        argv = sys.argv[2:]
        if "--cost-point" in argv:
            if "--seed" in argv:
                raise SystemExit("Use --cost-point or --seed, not both.")
            position = argv.index("--cost-point")
            if position + 1 == len(argv):
                raise SystemExit(f"--cost-point needs a rule: {COST_POINT_RULES}")
            rule = argv[position + 1]
            seed, row, value, record = cost_point_seed(rule=rule)
            print(f"cost-diagnostic point: --cost-point {rule} is seed {seed} (broad "
                  f"row {row}, MCMC delta chi2 {value:.3g} in {record})", flush=True)
            # the slice assignment replaces the two entries
            # "--cost-point RULE" of argv, in place, by "--seed SEED"
            argv[position:position + 2] = ["--seed", str(seed)]
        main(u=u, argv=argv)
    elif sys.argv[1:2] == ["--redraw-native"]:
        import argparse
        from shared_test_units.figures import plot_native_integration

        parser = argparse.ArgumentParser(description="Redraw the native integration comparison.")
        parser.add_argument("--redraw-native", required=True, metavar="TABLE_DIRECTORY")
        args = parser.parse_args()
        plot_native_integration(
            directory=args.redraw_native,
            families=NATIVE_FAMILIES,
            n_candidates=None,
            tolerance=0.2,
        )
    elif sys.argv[1:2] == ["--install-native"]:
        import argparse

        parser = argparse.ArgumentParser(
            description="Install a native scan's records into tests/data_vector/"
                        "figures and print whether its postprocessing setting "
                        "changed.")
        parser.add_argument("--install-native", required=True, metavar="SCAN_DIRECTORY")
        parser.add_argument("--figures", default=NATIVE_PUBLISHED,
                            help="published folder (default tests/data_vector/figures)")
        args = parser.parse_args()
        raise SystemExit(install_native(directory=args.install_native,
                                        published=args.figures))
    elif sys.argv[1:2] == ["--select-focused-native"]:
        import argparse

        parser = argparse.ArgumentParser(
            description="Select the MCMC native setting of a probe on its 25 "
                        "focused points (first passing candidate in node-count "
                        "order).")
        parser.add_argument("--select-focused-native", action="store_true", required=True)
        parser.add_argument("--mpi", action="store_true",
                            help="split the focused points across MPI ranks")
        parser.add_argument("--probe", choices=tuple(FOCUSED_NATIVE_DEFAULTS), required=True)
        parser.add_argument("--output", required=True, metavar="FRESH_DIRECTORY")
        parser.add_argument("--recompute-references", action="store_true",
                            help="compute the level-7 references again and rewrite "
                                 "their reference-store entries")
        args = parser.parse_args()
        comm = None
        if args.mpi:
            from mpi4py import MPI
            comm = MPI.COMM_WORLD
        raise SystemExit(select_focused_native(
            mpi_comm=comm,
            probe=args.probe,
            output=args.output,
            recompute_references=args.recompute_references,
        ))
    elif sys.argv[1:2] == ["--apply-focused-native"]:
        import argparse

        parser = argparse.ArgumentParser(
            description="Report (default) or write (--write-yamls) a focused "
                        "native selection in the class yamls and every pinning "
                        "example or benchmark yaml; --write-yamls also publishes "
                        "its records.")
        parser.add_argument("--apply-focused-native", required=True,
                            metavar="SELECTION_DIRECTORY")
        parser.add_argument("--probe", choices=tuple(FOCUSED_NATIVE_DEFAULTS), required=True)
        parser.add_argument("--project", default=None,
                            help="project folder to write (default this project; "
                                 "a copy in dry runs)")
        parser.add_argument("--figures", default=None,
                            help="published records folder (default "
                                 "<project>/tests/data_vector/figures)")
        parser.add_argument("--change-log", default=None,
                            help="tab-separated log of every yaml change "
                                 "(or recommendation)")
        parser.add_argument("--write-yamls", action="store_true",
                            help="write the yamls and publish the records "
                                 "(default: report the changes only)")
        parser.add_argument("--yamls", default=None, metavar="WORKING_COPIES",
                            help="write the working copies of a test run "
                                 "(RUN/yamls) instead; no record is published")
        args = parser.parse_args()
        if args.yamls is not None and (args.write_yamls or args.project is not None
                                       or args.figures is not None):
            parser.error("--yamls writes only the working copies; drop "
                         "--write-yamls, --project and --figures")
        raise SystemExit(apply_focused_native(
            directory=args.apply_focused_native,
            probe=args.probe,
            project=args.project,
            figures=args.figures,
            change_log=args.change_log,
            write=args.write_yamls,
            yamls=args.yamls,
        ))
    elif sys.argv[1:2] == ["--cost-seed"]:
        import argparse

        parser = argparse.ArgumentParser(
            description="Print the seed of the cost-diagnostic point: the native "
                        "point with the largest 3x2pt NLA delta chi2 at level 0.")
        parser.add_argument("--cost-seed", required=True, metavar="NATIVE_3X2PT_NLA_RECORD")
        args = parser.parse_args()
        print(cost_diagnostic_seed(record=args.cost_seed))
    elif sys.argv[1:2] == ["--check-reference-store"]:
        import argparse

        parser = argparse.ArgumentParser(
            description="Recompute the first row of one stored reference and "
                        "compare it with the reference store.")
        parser.add_argument("--check-reference-store", action="store_true", required=True)
        parser.add_argument("--dry-run", action="store_true",
                            help="check the stored files against the manifest only "
                                 "(no model)")
        args = parser.parse_args()
        raise SystemExit(check_reference_store(dry_run=args.dry_run))
    else:
        unittest.main(verbosity=2)
