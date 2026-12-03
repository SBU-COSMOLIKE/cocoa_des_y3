"""E5: hybrid matter-emulator comparison and bounded Fisher accuracy plot.

Run from activated Cocoa with python -m pytest and this file's path.
For cosmic shear (benchmark from EXAMPLE_EVALUATE1) and full 3x2pt, the
test runs tests/compare_emulator_camb.py on that probe's saved benchmark:
fifty broad points of the prior and twenty-five focused points near the
fiducial, drawn from the saved Fisher forecast. At each point it scores
the emulated prediction against a fresh CAMB prediction with
delta_chi2 = (m_EMUL2 - m_CAMB)^T C^-1 (m_EMUL2 - m_CAMB), where m is
the masked data vector and C the benchmark covariance. Both routes fix
the neutrino mass and use the same nonlinear model, as the comparison
CLI documents. Every invocation retains its vectors, diagnostics and
figure under chains/hybrid_emulator_tests/. It uses saved benchmark
priors and does not change frozen regression data. Missing emulator
installations skip this test; installed numerical-pipeline failures
fail it. Accuracy exceedances in the broad prior sample remain advisory.
"""

import os
import sys
import unittest


class TestHybridEmulator(unittest.TestCase):
    """Compare the hybrid matter emulator on fixed survey benchmarks.

    E5 reads no frozen reference chi2. Its inputs are the saved
    benchmark of each probe in tests/fisher_reference/ (the YAML, the
    point tables and the Fisher contours), and its reference is a fresh
    CAMB prediction at every point.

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
        """Compare the cosmic-shear benchmark."""
        self._compare_hybrid_emulator("shear")

    def test_e5_hybrid_emulator_3x2pt(self):
        """Compare the full 3×2pt benchmark."""
        self._compare_hybrid_emulator("3x2pt")

    def _compare_hybrid_emulator(self, probe):
        """Run the fixed 50 broad and 25 focused points for one probe.

        Arguments:
          probe = "shear" or "3x2pt": the benchmark folder of
                  tests/fisher_reference/ and the --probe of the CLI.

        The point tables are counted before the run: a missing row would
        change the fraction of passing points even when CAMB succeeds.
        """
        from datetime import datetime, timezone
        from pathlib import Path
        import subprocess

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
                "Hybrid emulator inputs are not installed: " + ", ".join(
                    missing,
                ),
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
        print(
            f"E5 hybrid emulator vector accuracy ({probe}):",
            output,
            flush=True,
        )
        frozen = project / "tests/fisher_reference"
        if probe == "3x2pt":
            frozen /= "3x2pt"
        prior = frozen / "prior_50.txt"
        focused = frozen / "focused_25.txt"
        # A missing row changes the denominator even when CAMB itself succeeds.
        for path, count in ((prior, 50), (focused, 25)):
            rows = [
                s
                for s in path.read_text().splitlines()
                if s.strip() and not s.startswith("#")
            ]
            self.assertEqual(
                len(rows),
                count,
                str(path),
            )
        result = subprocess.run(
            [
                sys.executable,
                str(project / "tests/compare_emulator_camb.py"),
                "--probe",
                probe,
                "--advisory",
                "--output",
                str(output),
            ],
            cwd=root,
            env=environment,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            "Emulator vector comparison failed; inspect " + str(output),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
