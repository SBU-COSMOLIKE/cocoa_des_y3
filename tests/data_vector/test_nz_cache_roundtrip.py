"""Check the n(z) reader caches and the histogram reconstruction.

The redshift distributions n(z) of the source and lens bins are read
from histogram files and turned into smooth curves: a midpoint curve,
or the histogram prepared as 3, 5 or 7 constant cells per input cell
(the preparation factor) and interpolated with Akima splines. The
compiled library caches these curves. Two kinds of checks, all on
synthetic histograms, with no cosmology:

  - the round trips (shared core,
    cosmolike_core/shared_test_units/redshift_cache.py): live flips of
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

from shared_test_units.redshift_cache import build_nz_cache_tests
import cosmolike_des_y3_interface as ci

# pytest collects these module-level names (a name starting with test_
# is a test); each callable carries its parametrization from the shared
# builder.
_suite = build_nz_cache_tests(ci)
test_zmid_convention_round_trip = _suite["zmid_convention"]
test_reconstruction_round_trip = _suite["reconstruction"]
test_interpolant_round_trip = _suite["interpolant"]


# The Akima reconstruction is fixed when only lookup accuracy is increased.
#
# Synthetic uniform and irregular histograms exercise source/lens tables and
# serial and parallel preparation (OMP_NUM_THREADS threads, 8 when unset).
# The survey test covers the live mode round trip. Runtime values come from the
# compiled production readers, with no diagnostic C API.

import ctypes
import os

import numpy as np
import pytest



@pytest.mark.parametrize("preparation_factor", (
    3,
    5,
    7,
))
@pytest.mark.parametrize("irregular", (False, True))
def test_histogram_reader_refinement(
    irregular,  # True uses irregularly spaced redshift bin centers
    preparation_factor,  # refinement factor for the redshift histogram reconstruction
    tmp_path,  # temporary directory supplied by pytest
):
    """Lookup refinement and thread count preserve the same reconstructed curve.

    Each trial loads the same two-bin histogram as source and lens sample
    and reads both curves at 2001 redshifts with the production C
    readers. accuracy_boost 2, 3 and 4 may refine the lookup, never the
    reconstruction, so their curves must equal the boost-1 curve up to
    rounding (2e-13). The parallel trial must equal the one-thread trial
    bit for bit: the reconstruction must not depend on how OpenMP splits
    the work.

    Arguments:
      irregular          = True uses the irregular redshift nodes below,
                           False nine nodes 0.1 apart.
      preparation_factor = constant cells per input cell of the Akima
                           reconstruction (3, 5 or 7).
      tmp_path           = a new empty folder for the histogram file
                           (pytest fixture).

    Side effects:
      changes the OpenMP thread count and the redshift tables of the
      compiled library; the finally block restores the thread count and
      calls initial_setup.
    """
    # ctypes.CDLL opens the compiled interface (the .so file that Python
    # imported as ci) a second time. The dynamic loader returns the copy
    # already in memory, so the C functions reached through library work
    # on the same global tables that ci fills.
    library = ctypes.CDLL(str(Path(ci.__file__).resolve()))
    # omp_set_num_threads and omp_get_max_threads belong to the OpenMP
    # runtime the library links to. argtypes and restype tell ctypes the
    # C types of the arguments and of the return value.
    library.omp_set_num_threads.argtypes = [ctypes.c_int]
    library.omp_get_max_threads.restype = ctypes.c_int
    previous_threads = library.omp_get_max_threads()
    parallel_threads = int(os.environ.get("OMP_NUM_THREADS", "8"))
    # the z column of the histogram file: nine nodes 0.1 apart
    z = np.arange(9, dtype=float) * .1 + .05
    if irregular:
        z = np.array([
            .05,
            .11,
            .18,
            .24,
            .39,
            .42,
            .61,
            .76,
            .85,
        ])
    heights = np.array([
        0.,
        .2,
        .7,
        1.,
        .4,
        .6,
        .1,
        0.,
        0.,
    ])
    # The file layout of a histogram: column 0 holds z, then one column
    # per tomographic bin. Bin 1 is bin 0 reversed (heights[::-1]), so
    # the two bins differ.
    table = np.column_stack((
        z,
        heights,
        heights[::-1],
    ))
    filename = tmp_path / "histogram.nz"
    np.savetxt(fname=filename, X=table)
    # query redshifts from below the first node to beyond the last one,
    # so the reader is also checked at the edges of the table
    query = np.linspace(
        start=.025,
        stop=1.0,
        num=2001,
    )
    results = {}
    try:
        # (accuracy_boost, OpenMP threads): four lookup refinements on one
        # thread, then boost 1 on parallel_threads threads. Each trial
        # starts from a fresh setup and loads the histogram again.
        for boost, threads in (
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (1, parallel_threads),
        ):
            ci.initial_setup()
            library.omp_set_num_threads(threads)
            ci.init_accuracy_boost(accuracy_boost=boost, integration_accuracy=0)
            ci.init_photoz_histogram_akima(
                enabled=1,
                preparation_factor=preparation_factor,
            )
            ci.init_redshift_distributions_from_files(
                lens_multihisto_file=str(filename),
                lens_ntomo=2,
                source_multihisto_file=str(filename),
                source_ntomo=2,
            )
            values = []
            for sample in ("source", "lens"):
                # the C reader nz_source_photoz or nz_lens_photoz, found by
                # name in the library; its C signature is
                # double f(double z, int bin)
                reader = getattr(library, "nz_" + sample + "_photoz")
                reader.argtypes = [ctypes.c_double, ctypes.c_int]
                reader.restype = ctypes.c_double
                for tomo in range(2):
                    # np.fromiter fills a float array from a generator: the
                    # expression in parentheses calls the C reader once per
                    # query redshift; count lets numpy allocate it at once
                    values.append(
                        np.fromiter(
                            (reader(float(x), tomo) for x in query),
                            dtype=float,
                            count=query.size,
                        ),
                    )
            # shape (4, 2001): source bins 0 and 1, then lens bins 0 and 1
            results[boost, threads] = np.asarray(values)
        for boost in (
            2,
            3,
            4,
        ):
            np.testing.assert_allclose(
                actual=results[boost, 1],
                desired=results[1, 1],
                rtol=2.e-13,
                atol=2.e-13,
            )
        np.testing.assert_array_equal(results[1, parallel_threads], results[1, 1])
        print(f"  PASS {'irregular' if irregular else 'uniform'} histogram: "
              f"preparation factor {preparation_factor}, lookup refinements agree "
              f"at rtol=atol=2e-13; requested thread limits 1 and "
              f"{parallel_threads} give exactly equal results",
              flush=True)
    finally:
        # the next test starts with the thread count and the default state
        # it had before this one
        library.omp_set_num_threads(previous_threads)
        ci.initial_setup()
