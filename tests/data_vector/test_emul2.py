"""EMUL2 frozen-regression, repeatability and prediction-accuracy checks.

EMUL2 supplies the theory spectra and background using trained emulators.
CosmoLike computes the survey prediction and log likelihood. At the frozen
cosmic-shear (E1) and 3x2pt (E3) fiducials, a change in observed-data chi2
from the same EMUL2 configuration's stored score must remain below the
project's regression tolerance. E2 and E4 return to each original point
after nine intervening cosmologies and check repeatability.

E5 runs tests/compare_emulator_camb.py once per probe (cosmic shear
and full 3×2pt). At 25 saved broad-prior points and 25 saved focused
points, each varying cosmology and nuisance parameters together, it scores each emulated prediction
against a fresh CAMB prediction with the prediction distance
delta_chi2 = (m_EMUL2 - m_CAMB)^T C^-1 (m_EMUL2 - m_CAMB), where m is
the masked data vector and C the benchmark covariance. The saved
Fisher contours of each probe only draw the figure. Outputs go under
chains/hybrid_emulator_tests/.

Two cheap checks need no emulator and build no model.
TestEmul2YamlsUseOnlyEmulators parses every EXAMPLE_EMUL2_*.yaml the
tests read and requires that none can call CAMB: no camb block, the
distances from emulbaosn, the linear power, the boost and sigma8 from
emulmps. TestBenchmarkTables requires that the saved
point tables of both probes hold exactly 25 broad and 25 focused
rows, and that every row lies inside the emulator-test box that E5
itself builds from the probe's benchmark.yaml (support caps included),
with omegab h^2 < 0.035. A row outside that box makes E5 stop before
any comparison, and a table with another row count silently changes
the benchmark.

The runtime-provider checks also build and evaluate the Evaluate and
MCMC yamls the tests read. They verify that the actual theory objects supply
the requested quantities; every EMUL2 yaml of this project samples H0
directly (it ships no joint CMB/BAO/SN example). An additional sigma8_z(0)
request exercises the normalization of the matter emulator after each
original graph has been evaluated.

The emulator fixes neutrino mass internally. E5 matches the physical
assumptions of the two predictions before measuring their distance. The
weights in external_modules/data/emultrf are pinned by the installation
options. A change to those weights can change a frozen EMUL2 score even
when the YAML and data files agree. The frozen configurations use the CPU.

A failure of E1-E4 means that the emulated likelihood moved from its
frozen score or depends on the evaluations before it; a failure of a
yaml or table check names the file and the condition it breaks. E5
reports large distances without failing; it fails when a point table
lacks rows, a CAMB prediction is missing, or no valid vector remains.

Which yamls. Every check reads the baseline copies of the examples,
tests/baseline_yamls/, so a result in tests/data_vector/ can always be
reproduced from the yaml that made it. The pytest option --yamls FOLDER
reads another folder with the same layout instead; the project folder
itself tests the user's own examples:

    python -m pytest ./projects/des_y3/tests/data_vector/test_emul2.py \
      --yamls ./projects/des_y3

To run (from the Cocoa/ folder, cocoa environment active,
start_cocoa.sh sourced):

    python -m pytest ./projects/des_y3/tests/data_vector/test_emul2.py

and, for the yaml check or the point-table check alone:

    python -m pytest ./projects/des_y3/tests/data_vector/test_emul2.py \
      -k only_emulators

    python -m pytest ./projects/des_y3/tests/data_vector/test_emul2.py \
      -k TestBenchmarkTables
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
# E5 may use one thread; the race methods still check their required count.
os.environ.setdefault(
    "OMP_NUM_THREADS", "4")

import sys
import unittest
from pathlib import Path

import pytest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
# insert(0, ...) puts the folder first in the search order, ahead of
# every other place a same-named module could hide.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# The E5 benchmark folders: (probe name of compare_emulator_camb.py
# --probe, folder below tests/ holding benchmark.yaml and the two point
# tables). Cosmic shear sits at the top of fisher_reference/, 3x2pt in
# its own subfolder.
E5_BENCHMARKS = (
    ("shear", "fisher_reference"),
    ("3x2pt", "fisher_reference/3x2pt"),
)

# The saved point tables of every benchmark and the number of rows each
# must hold: 25 broad points drawn from the prior and 25 focused points
# drawn near the fiducial. E5 scores exactly these points, so a changed
# count changes the benchmark itself.
E5_TABLES = (
    ("prior_25_joint.txt", 25),
    ("focused_25_joint.txt", 25),
)


# The folders that may hold EMUL2 yamls, relative to the folder of the
# yamls the tests read (u.test_yaml: the baseline copies, or --yamls):
# the EXAMPLE_EMUL2_EVALUATE files at the top (which the min/ and prof/
# drivers also read) and the sampler folders.
EMUL2_YAML_FOLDERS = (
    ".",
    "mcmc",
    "min",
    "prof",
    "poly",
)


class TestEmul2YamlsUseOnlyEmulators(unittest.TestCase):
    """Check statically that no EMUL2 yaml of the project can call CAMB.

    EMUL2 (use_emulator: 2) means CAMB is out of the run: the emulators
    give the matter power, the distances and sigma8. This check parses
    every EXAMPLE_EMUL2_*.yaml of the project (no model is built, no
    library is loaded) and requires, for each file:

      - no camb theory block;
      - emulbaosn provides comoving_radial_distance, so the distances
        come from the emulator;
      - emulmps takes both the linear power and its nonlinear boost from
        the emulator (lin_source and boost_source "emul"; a missing key
        means the default, "emul");
      - emulmps provides sigma8, so no derived sigma8 can request CAMB
        transfer functions.

    A failure names the file and the condition it breaks.
    """

    def test_every_root_emul2_example_has_a_baseline_copy(self):
        """Every EXAMPLE_EMUL2_*.yaml of the project has a baseline copy.

        The checks read the baseline copies (u.BASELINE_YAMLS), so a new
        example without a copy would go untested.
        """
        from pathlib import Path

        project = Path(__file__).resolve().parents[2]
        missing = []
        for folder in EMUL2_YAML_FOLDERS:
            for filename in sorted((project / folder).glob("EXAMPLE_EMUL2_*.yaml")):
                relative = os.path.relpath(filename, project)
                if relative not in u.BASELINE_YAMLS:
                    missing.append(relative)
        self.assertEqual(
            [],
            missing,
            msg="examples without a baseline copy (add them to BASELINE_YAMLS "
                "and write their copies in tests/baseline_yamls/)",
        )

    def test_numbered_emul2_theory_uses_only_emulators(self):
        """Every EXAMPLE_EMUL2_*.yaml: emulator theory blocks only."""
        from pathlib import Path

        from cobaya.yaml import yaml_load_file

        project = Path(__file__).resolve().parents[2]
        inputs = []
        for folder in EMUL2_YAML_FOLDERS:
            # sorted(...) gives a fixed order, so a failure report is
            # reproducible
            yamls = project / u.test_yaml(folder)
            for filename in sorted(yamls.glob("EXAMPLE_EMUL2_*.yaml")):
                inputs.append(filename)
        self.assertTrue(
            len(inputs) > 0,
            msg=f"no EXAMPLE_EMUL2_*.yaml found under {project / u.test_yaml('.')}",
        )
        for filename in inputs:
            # relpath, not relative_to: a --yamls folder may lie outside
            # the project
            label = os.path.relpath(filename, project)
            with self.subTest(yaml=label):
                # cobaya's loader, because the yamls may use its !defaults tag
                theory = yaml_load_file(str(filename))["theory"]
                self.assertNotIn(
                    "camb",
                    theory,
                    msg=f"{label} has a camb theory block",
                )
                # .get(key, []) returns an empty list when the block
                # declares no provides, so the assertion names the file
                distances = theory["emulbaosn"].get("provides", [])
                self.assertIn(
                    "comoving_radial_distance",
                    distances,
                    msg=f"{label}: emulbaosn must provide the distances",
                )
                matter = theory["emulmps"].get("extra_args", {})
                # get(key, "emul"): a missing key means the default,
                # the emulator
                lin_source = matter.get("lin_source", "emul")
                boost_source = matter.get("boost_source", "emul")
                self.assertEqual(
                    "emul",
                    lin_source,
                    msg=f"{label}: emulmps lin_source is {lin_source}; "
                        "EMUL2 needs emul",
                )
                self.assertEqual(
                    "emul",
                    boost_source,
                    msg=f"{label}: emulmps boost_source is {boost_source}; "
                        "EMUL2 needs emul",
                )
                self.assertIn(
                    "sigma8",
                    theory["emulmps"].get("provides", []),
                    msg=f"{label}: emulmps must provide sigma8",
                )


@pytest.mark.parametrize(
    "filename",
    [f"EXAMPLE_EMUL2_EVALUATE{i}.yaml" for i in range(1, 7)]
    + [f"mcmc/EXAMPLE_EMUL2_MCMC{i}.yaml" for i in range(1, 7)],
)
def test_emul2_runtime_providers(filename):
    """Evaluate the published graph, then request sigma8 at z=0 on the same model.

    The Evaluate files give the point explicitly. For MCMC, use Cobaya's
    finite reference draw with the hybrid launcher's seed. The original
    likelihood, numerical precision and all sampled priors are retained.
    Both checks inspect the actual supplier of each required quantity and
    whether a nested CAMB backend was constructed during evaluation.

    Arguments:
      filename = the yaml, relative to the project folder; pytest runs the
                 function once per entry of the parametrize list.
    """
    from ctypes import CDLL

    import cosmolike_des_y3_interface as ci
    import numpy as np
    from cobaya.yaml import yaml_load_file
    from shared_test_units.emulator import check_emul2_providers

    u.require_cocoa_environment()
    project = Path(__file__).resolve().parents[2]
    # filename is relative to the project; u.test_yaml returns the
    # baseline copy (or the --yamls file) the tests read
    info = yaml_load_file(str(project / u.test_yaml(filename)))
    sampler = info.pop("sampler")
    info.pop("output", None)
    expected_threads = int(os.environ["OMP_NUM_THREADS"])
    # CDLL opens the loaded interface a second time (the loader returns
    # the copy already in memory), so omp_get_max_threads reports the
    # OpenMP thread count the interface's next parallel region will use
    get_threads = CDLL(ci.__file__).omp_get_max_threads
    with u.make_model(info) as model:
        thread_counts = [get_threads()]
        original = check_emul2_providers(model)
        # emulbaosn itself requests rdrag. This project ships no joint
        # CMB/BAO/SN example, so every yaml samples H0 directly.
        assert "emulrdrag" == original["rdrag"]
        assert "input" == original["H0"]
        if "evaluate" in sampler:
            point = sampler["evaluate"]["override"]
            posterior = model.logposterior(point, cached=False)
        else:
            point, posterior = model.get_valid_point(
                max_tries=50 * model.prior.d(),
                random_state=np.random.default_rng(42),
            )
        assert np.isfinite(posterior.logpost), f"{filename}: nonfinite posterior"
        thread_counts.append(get_threads())
        assert original == check_emul2_providers(model)

        # The published configurations advertise sigma8. Request its z=0 value
        # explicitly after the unmodified graph has completed a finite evaluation.
        model.add_requirements({"sigma8_z": {"z": [0.0]}})
        assert "emulmps" == check_emul2_providers(model)["sigma8_z"]
        posterior = model.logposterior(point, cached=False)
        assert np.isfinite(posterior.logpost), f"{filename}: nonfinite sigma8 check"
        thread_counts.append(get_threads())
        assert "emulmps" == check_emul2_providers(model)["sigma8_z"]
        sigma8 = np.asarray(model.provider.get_sigma8_z([0.0]))
        assert (1,) == sigma8.shape and np.isfinite(sigma8[0]) and 0 < sigma8[0]
        print(f"{filename}: {original}; sigma8_z(0) = {sigma8[0]:.4f}; "
              f"native OpenMP after build and both evaluations = {thread_counts}")
        # The likelihood restores its OpenMP setting immediately before each
        # native evaluation. A cold model build may finish at one thread.
        assert thread_counts[1:] == [expected_threads] * 2


class TestBenchmarkTables(unittest.TestCase):
    """Check the saved E5 point tables: row counts and the emulator box.

    E5 compares the emulated and the CAMB predictions on fixed tables of
    cosmologies, so every candidate emulator is tested on the same
    points. Before any model is built, the comparison
    (shared_test_units.run_matter_emulator_prior_check) refuses a supplied
    row that leaves the emulator-test box. This check applies the same
    two conditions without CAMB or emulators, in about a second:

      - every parameter of the row lies inside the bounds that
        shared_test_units._matter_emulator_configuration builds from the
        probe's benchmark.yaml: the sampled priors, the w0 + wa < -0.4
        cut, and the emulator support caps written in that yaml's prior
        block (n_s <= 1.0625, w0 >= -1.35, w0 + wa <= -0.7);
      - omegab h^2 < 0.035, with h = H0/100, the baryon-density cap of
        the emulators.

    A failure names the table, the row and the parameter outside its
    bound. The fix is a regenerated benchmark (README section
    "Regenerating the saved reference"), never an edited table.
    """

    def test_tables_hold_25_joint_points_inside_the_box(self):
        """Both probes: two sets of 25 joint rows inside the emulator-test box."""
        from pathlib import Path

        import numpy as np
        from cobaya.parameterization import Parameterization
        from cobaya.prior import Prior
        # cocoa_test_utils (imported above) put cosmolike_core on the
        # import path; these two functions are the ones E5 itself uses
        from shared_test_units import (
            _emulator_baryon_density_allowed,
            _matter_emulator_configuration,
        )

        tests_dir = Path(__file__).resolve().parents[1]
        for probe, folder in E5_BENCHMARKS:
            benchmark = tests_dir / folder
            # The function returns five values; this check needs the
            # fiducial point (the yaml's evaluate override), the box
            # {parameter: (lower, upper)} and the fixed omegab and H0
            # of a benchmark that does not sample them.
            (
                info,
                base_point,
                test_bounds,
                fixed_baryon_coordinates,
                _,
            ) = _matter_emulator_configuration(benchmark / "benchmark.yaml")
            prior = Prior(
                parameterization=Parameterization(info_params=info["params"]),
                info_prior=info.get("prior"),
            )
            self.assertEqual(set(prior.params), set(base_point))
            for name, count in E5_TABLES:
                path = benchmark / name
                with self.subTest(probe=probe, table=name):
                    # keep the non-empty lines that are not "#" comments:
                    # one line per saved cosmology
                    rows = []
                    for line in path.read_text().splitlines():
                        if line.strip() and not line.startswith("#"):
                            rows.append(line)
                    self.assertEqual(
                        len(rows),
                        count,
                        msg=f"{path} holds {len(rows)} points; the saved "
                            f"benchmark table must hold {count}",
                    )

                    # Read the table as the comparison does: names=True
                    # takes the column names from the "# name ..." header,
                    # and each row overrides the yaml fiducial point.
                    # atleast_1d keeps a one-row table iterable.
                    table = np.atleast_1d(np.genfromtxt(path, names=True))
                    self.assertEqual(set(table.dtype.names), set(base_point))
                    if "focused_25_joint.txt" == name:
                        # 13 rows inside the joint 68% Fisher region and 12
                        # between 68% and 95% (reference.json center and
                        # bounded_covariance.txt of the benchmark folder)
                        from shared_test_units.common import (
                            check_reference_focused_table,
                        )
                        check_reference_focused_table(table=path, reference=benchmark)
                    for key in base_point:
                        # the joint Fisher draw varies every coordinate,
                        # the TATT ones included (a TATT benchmark)
                        self.assertGreater(np.ptp(table[key]), 0, f"{path}: fixed {key}")
                    for index, row in enumerate(table):
                        point = dict(base_point)
                        for column in table.dtype.names:
                            point[column] = float(row[column])
                        ordered = np.array([point[key] for key in prior.params])
                        self.assertTrue(
                            np.isfinite(prior.logps(x=ordered)).all(),
                            f"{path} row {index}: outside the joint analysis prior",
                        )
                        for parameter, (lower, upper) in test_bounds.items():
                            if parameter not in point:
                                continue
                            value = point[parameter]
                            self.assertTrue(
                                lower <= value <= upper,
                                msg=f"{path} row {index}: {parameter} = "
                                    f"{value} is outside the emulator-test "
                                    f"bounds [{lower}, {upper}]",
                            )
                        # a | b is a new dictionary in which b's entries
                        # win: the row's omegab and H0 when it has them,
                        # else the benchmark's fixed values
                        trial = fixed_baryon_coordinates | point
                        omegabh2 = trial["omegab"]*(trial["H0"]/100.0)**2
                        self.assertTrue(
                            _emulator_baryon_density_allowed(
                                trial["omegab"],
                                trial["H0"],
                            ),
                            msg=f"{path} row {index}: omegab h^2 = "
                                f"{omegabh2} is not below 0.035",
                        )


class TestEmul2Advisory(unittest.TestCase):
    """Compare each frozen EMUL2 score with its reference and test repeatability."""

    # the classmethod decorator hands the method the class itself
    # (cls), not an instance; unittest calls setUpClass once before
    # the first test of the class
    @classmethod
    def setUpClass(cls):
        """Move to ROOTDIR, verify the frozen state, load the references."""
        u.require_cocoa_environment()
        u.verify_frozen()
        cls.reference = u.load_reference()

    def _accuracy_check(
        self,
        name,  # advisory identifier printed in the report
        example,  # emulator configuration key in EXAMPLES
        label,  # description of the emulated configuration
    ):
        """Compare an EMUL2 fiducial score with its own frozen regression value.

        Arguments:
          name    = the advisory label (E1 or E3) for the report.
          example = a key of cocoa_test_utils.EXAMPLES with the "emulator" flag.
          label   = one line naming the emulated configuration.

        Returns:
          nothing; a drift of CHI2_TOLERANCE or more fails the test.
        """
        chi2 = u.single_model_chi2(example, tatt=False)
        frozen_ref = self.reference[f"{example}_nla"]
        drift = u.report_chi2_test(
            number=name,
            label=label,
            chi2=chi2,
            ref=frozen_ref,
            tol=u.CHI2_TOLERANCE,
        )
        self.assertLess(drift, u.CHI2_TOLERANCE, msg=f"{example}: frozen EMUL2 drift")

    def _race_check(
        self,
        name,  # advisory identifier printed in the report
        example,  # emulator configuration key in EXAMPLES
        label,  # description of the emulated configuration
    ):
        """Require repeatability after changing and restoring emulator inputs.

        Arguments:
          name    = the advisory label (E2 or E4) for the report.
          example = a key of cocoa_test_utils.EXAMPLES with the "emulator" flag.
          label   = one line naming the emulated configuration.

        Returns:
          nothing; a difference above RACE_TOLERANCE fails the test.
        """
        u.assert_omp_threads()
        # the function returns a (fresh, tenth) pair; the assignment
        # unpacks it into the two names
        fresh, tenth = u.ten_in_a_row_chi2(example, tatt=False)
        u.report_emul2_race(
            f"{name}: {label}",
            fresh,
            tenth,
        )
        # Emulator accuracy against CAMB is advisory; identical inputs
        # must still give a repeatable numerical likelihood.
        self.assertLess(
            abs(tenth - fresh),
            u.RACE_TOLERANCE,
            msg="The emulated likelihood changed after returning "
                "to its fiducial point.",
        )

    def test_e1_emul2_example1_accuracy(self):
        """emul2 example1: recover its frozen EMUL2 likelihood score."""
        self._accuracy_check(
            "E1",
            "emul2_example1",
            "example1 (cosmic shear, emulated)",
        )

    def test_e2_emul2_example1_race(self):
        """emul2 example1: 10-in-a-row race check, required repeatability."""
        self._race_check(
            "E2",
            "emul2_example1",
            "example1 (cosmic shear, emulated) race check",
        )

    def test_e3_emul2_example2_accuracy(self):
        """emul2 example2: recover its frozen EMUL2 likelihood score."""
        self._accuracy_check(
            "E3",
            "emul2_example2",
            "example2 (3x2pt, emulated)",
        )

    def test_e4_emul2_example2_race(self):
        """emul2 example2: 10-in-a-row race check, required repeatability."""
        self._race_check(
            "E4",
            "emul2_example2",
            "example2 (3x2pt, emulated) race check",
        )


class TestHybridEmulator(unittest.TestCase):
    """E5: cosmic shear and full 3×2pt, each with a separate saved Fisher.

    Unlike E1-E4, E5 reads no frozen reference chi2. Its inputs are the
    saved benchmark of each probe (tests/fisher_reference/ and its 3x2pt/
    folder: the YAML, the point tables and the Fisher contours), and its
    reference is a fresh CAMB prediction at every point.

    It runs only when the candidate code and networks are installed;
    otherwise it is skipped. Large prediction distances and individual
    nonfinite candidate predictions are reported, not failed (the
    comparison runs with --advisory). A missing CAMB prediction or a
    comparison with no valid vector fails the test: look first at the
    status.txt and summary.txt of the run folder the failure names. The
    saved Fisher contours only draw the figure and never change the
    verdict.
    """

    def test_e5_hybrid_emulator_accuracy(self):
        """Compare 25 broad and 25 focused joint parameter points per probe.

        The point tables are counted before the run: a missing row would
        change the fraction of passing points even when CAMB succeeds.
        """
        from datetime import datetime, timezone
        from pathlib import Path
        from shared_test_units.worker_process import run_worker

        project = Path(__file__).resolve().parents[2]
        root = project.parents[1]
        code = Path(
            os.environ.get(
                "EMULATOR_CODE_DIR",
                root / "external_modules/code/emulators/emultrf",
            ),
        )
        data = Path(
            os.environ.get(
                "EMULATOR_DATA_DIR",
                root / "external_modules/data/emultrf",
            ),
        )
        # The CLI uses the installed linear network and the selected hybrid
        # nonlinear network. Missing installations are a skip, while an
        # installed but broken numerical pipeline is a failed test.
        linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
        nonlinear = data / "emulmps/w0wa_mead2020"
        required = [
            code / "emulmps/emulmps.py",
            code / "emulmps/emulmps_emul/emulmps_w0wa.py",
            linear / "emulator_npce.keras",
            linear / "metadata.joblib",
            nonlinear / "emulator_mead2020.keras",
            nonlinear / "metadata.joblib",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            self.skipTest(
                "Hybrid emulator inputs are not installed: " + ", ".join(missing),
            )

        # Each invocation gets its own output folder. Earlier scientific
        # results are retained, including failed draws and their provenance.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = project / "chains/hybrid_emulator_tests" / (stamp + "_" + str(
            os.getpid(),
        ))
        environment = os.environ.copy()
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        environment["VECLIB_MAXIMUM_THREADS"] = "1"
        frozen = project / "tests/fisher_reference"
        for probe, benchmark in (("shear", frozen), ("3x2pt", frozen / "3x2pt")):
            with self.subTest(probe=probe):
                prior = benchmark / "prior_25_joint.txt"
                focused = benchmark / "focused_25_joint.txt"
                # A missing row changes the denominator even when CAMB succeeds.
                for path, count in ((prior, 25), (focused, 25)):
                    rows = [s for s in path.read_text().splitlines()
                            if s.strip() and not s.startswith("#")]
                    self.assertEqual(
                        len(rows),
                        count,
                        str(path),
                    )
                destination = output.with_name(f"{output.name}-{probe}")
                print(
                    "E5 hybrid emulator vector accuracy:",
                    destination,
                    flush=True,
                )
                result = run_worker(
                    [
                        sys.executable,
                        str(project / "tests/compare_emulator_camb.py"),
                        "--probe",
                        probe,
                        "--advisory",
                        "--output",
                        str(destination),
                    ],
                    cwd=root,
                    env=environment,
                    check=False,
                )
                self.assertEqual(
                    result.returncode,
                    0,
                    "Emulator vector comparison failed; inspect " + str(destination),
                )

# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest

if "__main__" == __name__:
    unittest.main(verbosity=2)
