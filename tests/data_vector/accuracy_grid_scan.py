"""Scan one CosmoLike grid refinement on the points of the native check.

An effect is one grid key r that multiplies the number of grid intervals
with the endpoints fixed (r = 1 equals accuracyboost 1 bit for bit): pk_z,
pk_k, lensing_efficiency, or fastpt (with internal_accuracyboost).
Candidates 1, 2 and 4 are scored against the reference 8 (finer reference
16) with delta chi2 = (d - d_ref)^T C^-1 (d - d_ref) at the focused or
broad points of the native check. The MCMC setting is the first candidate
with delta chi2 < 0.2 at every focused point; the postprocessing setting
the first at or after it that passes every broad point. Times are
reported, never used to select.

Outputs in --output-dir (default chains/accuracy_grid_scan): the record
<effect>_<probe>_<bank>.txt and the vectors .npz. --install DIR copies the
records into tests/data_vector/figures/; --apply-selection RECORD --yamls
DIR writes the MCMC setting into the working copies of a test run. Rules
and results: the grid-check section of tests/data_vector/README.md.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    OMP_NUM_THREADS=5 python \\
        projects/des_y3/tests/data_vector/accuracy_grid_scan.py \\
        --effect pk_z --likelihood 3x2pt --bank focused --dry-run
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/des_y3/tests/data_vector/accuracy_grid_scan.py \\
        --mpi --effect pk_z --likelihood 3x2pt --bank focused
"""

import os

# OpenMP and BLAS read these when the compiled libraries load, so they are
# set before numpy, Cobaya or cosmolike is imported; BLAS keeps one thread
# so it never competes with cosmolike's team. Cobaya's own MPI stays
# off: with --mpi this script splits the points.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "5")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parents[1]))
import cocoa_test_utils as u
# Other survey scripts import these helpers from this file. Keeping the
# names here lets those scripts use the same settings as this command.
from shared_test_units.accuracy_and_grid import (
    EFFECTS, FAMILIES, GridScan, check_leftover_state, delta_text, dry_run,
    mcmc_lower_bound, production_setting, refresh, row_name, scan_point,
    select_setting, set_setting, setting_text, statistics, vector_at,
)

# The likelihood classes whose working copies take a probe's MCMC setting
# (--apply-selection); the 2x2pt class follows 3x2pt, as in the native check.
SELECTION_LIKELIHOODS = {
    "shear": ("des_y3.cosmic_shear",),
    "3x2pt": ("des_y3.combo_3x2pt", "des_y3.combo_2x2pt"),
}


def _reference(example):
    """Read this run's full TATT point bank, including nuisance coordinates."""
    from data_vector.test_accuracy import _native_reference

    return _native_reference(example=example)


scan = GridScan(
    u=u,
    likelihoods=SELECTION_LIKELIHOODS,
    description=__doc__.splitlines()[0],
    reference=_reference,
)
# These method names expose the configured scan to project tests and plots.
load_inputs = scan.load_inputs
broad_points = scan.broad_points
nla_null_check = scan.nla_null_check
summarize = scan.summarize
apply_selection = scan.apply_selection
install = scan.install
main = scan.main


if __name__ == "__main__":
    raise SystemExit(main())
