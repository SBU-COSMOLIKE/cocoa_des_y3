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
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u
from shared_test_units.small_suites import build_emul2_tests

def _load_interface():
    import cosmolike_des_y3_interface as ci
    return ci


# The published Evaluate and MCMC examples use these numbered files.
RUNTIME_FILES = (
    [f"EXAMPLE_EMUL2_EVALUATE{i}.yaml" for i in range(1, 7)]
    + [f"mcmc/EXAMPLE_EMUL2_MCMC{i}.yaml" for i in range(1, 7)]
)
(
    TestEmul2YamlsUseOnlyEmulators,
    test_emul2_runtime_providers,
    TestBenchmarkTables,
    TestEmul2Advisory,
    TestHybridEmulator,
) = build_emul2_tests(
    u,
    test_file=__file__,
    interface_loader=_load_interface,
    runtime_files=RUNTIME_FILES,
    e5_benchmarks=(("shear", "fisher_reference"),
                   ("3x2pt", "fisher_reference/3x2pt")),
    e5_tables=(("prior_25_joint.txt", 25), ("focused_25_joint.txt", 25)),
    yaml_folders=(".", "mcmc", "min", "prof", "poly"),
    cmb_provider_file=None,
    fixed_focused_params=(),
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
