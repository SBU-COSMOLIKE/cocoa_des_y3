"""Scan nonlimber_accuracyboost on the N-random-models points.

nonlimber_accuracyboost sets the density of the radial chi grid of the
non-Limber spectra: NL_Nchi = 511 m + 1 nodes, with m = accuracyboost x
nonlimber_accuracyboost rounded up to a power of two (cosmolike
set_nl_nchi). The candidates 1, 2 and 4
and the reference 8 (finer reference 16) differ only in that key, at the
example's MCMC settings, and are scored with
delta chi2 = (d - d_ref)^T C^-1 (d - d_ref). --bank focused (25 focused
N-models points) chooses the MCMC setting: the first candidate with
delta chi2 < 0.2 at every point. --bank broad (50 broad points) chooses
the postprocessing setting: the first at least as large that passes every
point. Times are reported, never used to select.

Outputs: the records in --output-dir and the references 8 and 16 in the
reference store (--recompute-references computes them again).
--apply-selection RECORD --yamls DIR writes the MCMC setting into the
working copies of a test run. Rules and results: the radial grid density
section of tests/data_vector/README.md.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    OMP_NUM_THREADS=5 python \\
        projects/des_y3/tests/data_vector/nonlimber_boost_scan.py \\
        --bank focused --dry-run
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/des_y3/tests/data_vector/nonlimber_boost_scan.py \\
        --mpi --bank broad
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
    CANDIDATES,
    REFERENCE,
    FINER,
    FINER_BANKS,
    BOOST_RECORDED_KEYS as RECORDED_KEYS,
    BOOST_RECORD_NAMES as RECORD_NAMES,
    MCMC_PREFIX,
    BoostScan,
)


_driver = BoostScan(
    scan=scan,
    project_name="des_y3",
    source_file=__file__,
    module_doc=__doc__,
)
# These method names expose the configured scan to project tests and plots.
vector_at = _driver.vector_at
check_leftover_state = _driver.check_leftover_state
scan_point = _driver.scan_point
select_boost = _driver.select_boost
apply_selection = _driver.apply_selection
mcmc_lower_bound = _driver.mcmc_lower_bound
reference_key = _driver.reference_key
write_record = _driver.write_record
summarize = _driver.summarize
dry_run = _driver.dry_run
main = _driver.main


if __name__ == "__main__":
    sys.exit(main())
