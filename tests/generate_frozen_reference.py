"""Maintainer tool for replacing the frozen test reference.

These modes replace the inputs or predictions used by the tests.
Review the generated values before committing them.
The implementation lives in cosmolike_core/shared_test_units/freeze.py.

From Cocoa/ with the Cocoa environment active:
    python projects/des_y3/tests/generate_frozen_reference.py --overwrite

Maintainer modes:
  --overwrite                     rebuild and pin the frozen reference
  --tatt-masks                    rewrite and pin per-mask descriptors
  --baryons                       regenerate and pin feedback vectors
  --refreeze EXAMPLE              refreeze one example from its declared source YAML
  --nmodels [EXAMPLE ...] [--mpi] compute stored N-models vectors
                                  (--changed-rows: changed points only)
  --nmodels-focused example2 [--mpi]  add the 25 focused reference vectors
  --write-focused-draws example2  draw and pin the focused point table
  --replace-nmodels-rows example2 replace broad rows outside SIGMA8_WINDOW
  --draw-nmodels-gaussians example2 draw Gaussian-prior columns
  --draw-nmodels-points example2  draw and pin the broad point table
  --write-baseline-yamls          create the baseline copies once
"""

import os

# The references must be produced under the same OpenMP thread count
# the tests enforce, and before any cobaya/cosmolike import.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys

# __file__ is this script's own path; insert(0, ...) puts the tests/
# folder first on the module search path, so the import below finds
# the shim no matter where the script was launched from
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cocoa_test_utils as u

# The data vectors --overwrite regenerates:
# {descriptor dataset: (generating example, TATT flag)}, the synthetic
# NLA and TATT vectors of the DES Y3 and DES Y1 data sets
# (cocoa_test_utils.SYNTHETIC_VECTORS).
VECTORS = u.SYNTHETIC_VECTORS

# The --mask reruns of the comparison sweeps read one frozen TATT
# dataset descriptor per scale-cut mask: identical to the base TATT
# descriptor except for its mask_file line (the entries of
# cocoa_test_utils.FASTPT_MASK_DATASETS). variant -> (base, mask).
TATT_MASK_VARIANTS = {
    "tatt_des_y3_ones.dataset": ("tatt_des_y3.dataset", "ones.mask"),
}


def draw_nmodels_points(example):
    """Draw and pin the 50 broad points of the N-random-models check.

    The design is the box-prior stress sample of the shared harness
    (CocoaTestHarness.nmodels_points), drawn from the baseline copy of
    the example yaml instead of the frozen configuration:
      1. model m (0 <= m < 50) seeds numpy.random.default_rng(137 + m)
         (RANDOM_MODEL_SEED + m);
      2. in sorted name order, every sampled parameter with a uniform
         box prior is drawn uniformly in its box; a Gaussian-prior
         parameter (photo-z shifts, shear calibrations) keeps its
         fiducial value (the evaluate override);
      3. a point outside the external priors (the emulator baryon cap,
         the amplitude cut) or above NMODELS_AMPLITUDE_CUT is replaced
         by the next draw of the same generator;
      4. every odd model resets the NMODELS_HOLD parameters (Omega_m,
         A_s, the lens biases) to the fiducial.
    No row is selected from an older archive: every row is a fresh draw,
    so seeds equal original_seeds and no row is a replacement. The
    source fields name the yaml the prior comes from: source_sha256 is
    the SHA-256 of its bytes and source_revision its git object id (the
    output of git hash-object), so equal yamls give equal files.

    Arguments:
      example = a key of NMODELS_POINT_TABLES (example2).

    Returns:
      0; the table is written and its pin set (printed).
    """
    import hashlib
    from pathlib import Path

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    from shared_test_units.common import (
        NMODELS_COUNT,
        NMODELS_MAX_DRAWS,
        RANDOM_MODEL_SEED,
        held_parameter,
        largest_amplitude_ratio,
        save_npz_deterministic,
    )
    from shared_test_units.suites import nmodels_current_info

    # Step 0: the live prior and fiducial of the example
    info, fiducial = nmodels_current_info(u=u, example=example)
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    names = sorted(prior.params)
    hold = u.NMODELS_HOLD
    cut = u.NMODELS_AMPLITUDE_CUT

    def draw(rng):
        point = {}
        for name in names:
            box = info["params"][name]["prior"]
            if "min" in box and "max" in box:
                point[name] = float(rng.uniform(box["min"], box["max"]))
            else:
                point[name] = float(fiducial[name])
        return point

    def rejected(point):
        if cut is not None and largest_amplitude_ratio(point, fiducial) > cut:
            return True
        row = np.array([point[name] for name in prior.params], dtype=float)
        return not np.isfinite(prior.logps(x=row)).all()

    # Steps 1-4: one generator per model, redraws from the same generator
    seeds = RANDOM_MODEL_SEED + np.arange(NMODELS_COUNT, dtype=np.int64)
    values = np.empty((NMODELS_COUNT, len(names)))
    held = np.zeros(NMODELS_COUNT, dtype=bool)
    for m in range(NMODELS_COUNT):
        rng = np.random.default_rng(int(seeds[m]))
        point = draw(rng)
        draws = 1
        while rejected(point):
            if draws >= NMODELS_MAX_DRAWS:
                raise RuntimeError(f"model {m}: no draw inside the priors and cuts")
            point = draw(rng)
            draws += 1
        if hold is not None and 1 == m % 2:
            held[m] = True
            for name in names:
                if held_parameter(name, hold):
                    point[name] = float(fiducial[name])
        values[m] = [point[name] for name in names]

    # The source record: the yaml the prior comes from
    source = Path(u.TESTS_DIR).parent / u.EXAMPLES[example]["provenance"]
    data = source.read_bytes()
    revision = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    proposal = (
        f"Fresh draws from the {source.name} prior with "
        f"default_rng({RANDOM_MODEL_SEED} + m), m = 0..{NMODELS_COUNT - 1}: "
        "uniform box-prior parameters, Gaussian nuisance coordinates fixed at "
        f"the fiducial, odd models hold {', '.join(hold)}, external priors and "
        f"amplitude cut {cut}; rejected draws are redrawn from the same "
        "generator. No archive rows are retained."
    )
    table, _ = u.NMODELS_POINT_TABLES[example]
    path = Path(u.TESTS_DIR) / table
    save_npz_deterministic(path, {
        "names": np.array(names),
        "values": values,
        "held": held,
        "seeds": seeds,
        "source_rows": np.arange(NMODELS_COUNT, dtype=np.int64),
        "source_sha256": np.array(hashlib.sha256(data).hexdigest()),
        "source_revision": np.array(revision),
        "original_seeds": seeds.copy(),
        "replacement": np.zeros(NMODELS_COUNT, dtype=bool),
        "proposal": np.array(proposal),
    })
    print(f"Wrote {path}: {NMODELS_COUNT} rows, {len(names)} columns, "
          f"{int(held.sum())} held", flush=True)
    u.write_focused_pin(table, u.sha256_of(str(path)))
    return 0


if "__main__" == __name__:
    sys.exit(
        u.freeze_main(
            u,
            script_file=__file__,
            usage=__doc__,
            vectors=VECTORS,
            mask_variants=TATT_MASK_VARIANTS,
            draw_nmodels_points=draw_nmodels_points,
            # the real-data FITS files and the Finder metadata of data/
            # are not copied into the frozen state
            data_ignore=(".DS_Store", "*.fits"),
        ),
    )
