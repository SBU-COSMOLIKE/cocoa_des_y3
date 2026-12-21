"""Check the n(z) reader caches and the histogram reconstruction.

The redshift distributions n(z) of the source and lens bins are read
from histogram files and turned into smooth curves: a midpoint curve,
or the histogram prepared as 3, 5 or 7 constant cells per input cell
(the preparation factor) and interpolated with Akima splines. The
compiled library caches these curves. Two kinds of checks, all on
synthetic histograms, with no cosmology:

  - the round trips (shared core,
    cosmolike_core/shared_test_units/redshift_checks.py): live flips of
    the z-column reading (Z_LOW left edges, Z_MID sample points), of the
    reconstruction, of the preparation factor and of the stage-1
    interpolant must take effect on the very next query, and restore
    every value bit for bit when the original selection returns. This
    file only binds those checks to this project's compiled interface,
    so the checks are identical in every project;
  - test_histogram_reader_refinement: a higher accuracy_boost and a
    different OpenMP thread count must leave the reconstructed curve
    unchanged.

Why: a cache that misses a change returns the curve of the previous
selection, and every prediction built on it is wrong without an error.
A failure names the selection or the setting whose values differ.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/des_y3/tests/data_vector/test_nz_cache_roundtrip.py

OMP_NUM_THREADS sets the thread count of the parallel trial (8 when
unset).
"""

import sys
from pathlib import Path

# The compiled interface lives in the project's interface/ folder.
# start_cocoa.sh puts that folder on the import path only for projects
# enabled in set_installation_options.sh, and this check must run for
# any compiled project, so resolve the interface folder and the shared
# core from this file's own location (tests/data_vector sits four
# levels below Cocoa/, which holds external_modules/code).
_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[2] / "interface"))
_CORE_DIR = str(_HERE.parents[4] / "external_modules" / "code"
                / "cosmolike_core")
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

from shared_test_units.redshift_checks import build_nz_cache_tests
import cosmolike_des_y3_interface as ci

# pytest collects these module-level names (a name starting with test_
# is a test); each callable carries its parametrization from the shared
# builder.
_suite = build_nz_cache_tests(ci)
test_post_load_boost = _suite["post_load_boost"]
test_zmid_convention_round_trip = _suite["zmid_convention"]
test_reconstruction_round_trip = _suite["reconstruction"]
test_interpolant_round_trip = _suite["interpolant"]
test_histogram_reader_refinement = _suite["histogram_refinement"]
