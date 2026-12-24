"""Score Limber at every multipole, per observable, on the N-random-models points.

Each optical observable has a Limber switch: 1 uses Limber at every multipole,
0 keeps the non-Limber calculation. The scan tests the switches of the blocks
that the likelihood computes. The scanned 3x2pt example has all three:
adopt_limber_gs (galaxy-galaxy lensing), adopt_limber_gg (galaxy clustering)
and adopt_limber_ss (cosmic shear).

The baseline d is the MCMC prediction with every tested switch 0. With cosmic
shear, d also has nonlimber_tolerance_ss = 0 (no shear early exit) and
lmax_nonlimber at least 400. These two values serve only the comparison. The
row of one observable sets only its switch to 1, scored with
delta chi2 = (d_Limber - d)^T C^-1 (d_Limber - d), C^-1 the masked inverse
covariance. An observable needs the non-Limber calculation in MCMC when
delta chi2 >= 0.2 at any focused point (--bank focused), and in postprocessing
when it fails at any broad point (--bank broad) or MCMC needs it.

With cosmic shear, a separate joint check also scores every combination of the
switches against d, so the cross terms between blocks enter. A combination with
non-Limber shear uses the example's nonlimber_tolerance_ss. Two combinations
must have delta chi2 < 0.2 at every point, or the run stops before it writes
the record: every switch 0 and the selected switches. Any thread count gives
the same record. The script never edits a yaml.

Outputs in --output-dir (default projects/des_y3/chains/nonlimber_limber_scan/):
nonlimber_limber_scan_focused.txt and nonlimber_limber_scan.txt. --install
copies both into tests/data_vector/figures/ and prints whether a decision
changed. Rules and results: the README section "Limber at every
multipole".

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    python projects/des_y3/tests/data_vector/nonlimber_limber_scan.py \\
        --bank focused --dry-run
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/des_y3/tests/data_vector/nonlimber_limber_scan.py \\
        --mpi --bank focused
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/des_y3/tests/data_vector/nonlimber_limber_scan.py \\
        --mpi --bank broad
    python projects/des_y3/tests/data_vector/nonlimber_limber_scan.py --install
"""


import os

# Set thread controls before the project harness imports compiled libraries.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nonlimber_settings_scan as scan

# Other survey scripts import these helpers from this file. Keeping the
# names here lets those scripts use the same settings as this command.
from shared_test_units.nonlimber_scans import (
    OBSERVABLES,
    LIMBER_RECORDED_KEYS as RECORDED_KEYS,
    LIMBER_RECORD_NAMES as RECORD_NAMES,
    SELECTION_PREFIXES,
    LimberScan,
)


_driver = LimberScan(
    scan=scan,
    project_name="des_y3",
    source_file=__file__,
    module_doc=__doc__,
)
# These method names expose the configured scan to project tests and plots.
set_limber = _driver.set_limber
scan_point = _driver.scan_point
decide = _driver.decide
format_selection = _driver.format_selection
parse_selection = _driver.parse_selection
recorded_selection = _driver.recorded_selection
install = _driver.install
mcmc_bound = _driver.mcmc_bound
write_record = _driver.write_record
summarize = _driver.summarize
main = _driver.main


if __name__ == "__main__":
    sys.exit(main())
