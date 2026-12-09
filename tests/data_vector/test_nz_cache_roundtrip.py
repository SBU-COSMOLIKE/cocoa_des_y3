"""Redshift histogram reconstruction and cache invalidation after a convention change."""

# n(z) selection cache round-trip checks (shared core suite).
#
# The checks live in cosmolike_core/shared_test_units/redshift_cache.py: live
# flips of the z-column reading (Z_LOW left edges, Z_MID sample points),
# the reconstruction (midpoint curve, histogram plus Akima), the
# preparation factor and the stage-1 interpolant must take effect on the
# very next query and restore every value bit for bit when the original
# selection returns. This stub only binds those checks to this project's
# compiled interface: the machinery under test is the shared core, so
# the checks are identical in every project.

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

import cosmolike_des_y3_interface as ci
from shared_test_units.redshift_cache import build_nz_cache_tests

# pytest collects these module-level names; each callable carries its
# parametrization from the shared builder.
_suite = build_nz_cache_tests(ci)
test_zmid_convention_round_trip = _suite["zmid_convention"]
test_reconstruction_round_trip = _suite["reconstruction"]
test_interpolant_round_trip = _suite["interpolant"]


# The Akima reconstruction is fixed when only lookup accuracy is increased.
#
# Synthetic uniform and irregular histograms exercise source/lens tables and
# serial and parallel preparation (eight workers unless explicitly overridden).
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
    """Lookup refinement and thread count preserve the same reconstructed curve."""
    library = ctypes.CDLL(str(Path(ci.__file__).resolve()))
    library.omp_set_num_threads.argtypes = [ctypes.c_int]
    library.omp_get_max_threads.restype = ctypes.c_int
    previous_threads = library.omp_get_max_threads()
    parallel_threads = int(os.environ.get("COCOA_TEST_OMP_THREADS", "8"))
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
    table = np.column_stack((
        z,
        heights,
        heights[::-1],
    ))
    filename = tmp_path / "histogram.nz"
    np.savetxt(fname=filename, X=table)
    query = np.linspace(
        start=.025,
        stop=1.0,
        num=2001,
    )
    results = {}
    try:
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
                reader = getattr(library, "nz_" + sample + "_photoz")
                reader.argtypes = [ctypes.c_double, ctypes.c_int]
                reader.restype = ctypes.c_double
                for tomo in range(2):
                    values.append(
                        np.fromiter(
                            (reader(float(x), tomo) for x in query),
                            dtype=float,
                            count=query.size,
                        ),
                    )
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
        library.omp_set_num_threads(previous_threads)
        ci.initial_setup()
