"""Measure the DES Y3 galaxy-galaxy lensing Limber choice on the N-models points.

What is measured. The class yaml computes galaxy-galaxy lensing (gamma_t)
with the Limber approximation at every multipole (adopt_limber_gs 1).
The exact alternative, adopt_limber_gs 0, computes its C_l below the cap
lmax_nonlimber with the non-Limber projection. At each point this script
computes the masked data vector both ways and scores the difference:

    delta chi2 = (d_Limber - d_exact)^T C^-1 (d_Limber - d_exact),

with d the masked theory data vector and C^-1 the masked inverse
covariance of the example's data set. Everything else stays at the
example's MCMC values: the cosmology of the point, the CAMB settings, the
cap and the covariance.

The same Limber vector is also compared with two other exact vectors,
with the same C^-1:
  - shear only: cosmic shear with the non-Limber FKEM projection
    (adopt_limber_ss 0) and its early exit off (nonlimber_tolerance_ss 0);
    gamma_t stays Limber;
  - joint: that exact cosmic shear and the exact gamma_t together.
The example must ship Limber for both projections (adopt_limber_gs 1 and
adopt_limber_ss 1); otherwise the script stops before it builds the model.

The points. The 50 broad points (drawn over the whole prior,
tests/nmodels_points_example2.npz; every odd one holds Omega_m, A_s and
the lens biases at the fiducial, NMODELS_HOLD, and counts as a broad
point like the others) and the 25 focused points (near the fiducial
cosmology, tests/nmodels_focused_example2.npz) of the N-random-models
check of example2 (EXAMPLE_EVALUATE2.yaml).

The verdict and the postprocessing choice. The Limber choices are the
MCMC setting, so the galaxy-galaxy lensing, shear-only and joint delta
chi2 must each stay below DELTA_CHI2_LIMIT at every focused point;
otherwise the script writes its records and exits with status 1. The
postprocessing value of adopt_limber_gs follows the selection rule of the
other accuracy scans: of the two settings, the cheaper (1, Limber) is
taken when it passes at every broad point, otherwise the exact one (0),
which has delta chi2 = 0 by construction. This choice reads only the
galaxy-galaxy lensing delta chi2.

Output: the JSON record named by --output, and an NPZ file with the same
name stem holding the difference vectors and their products with C^-1.

Run from Cocoa/ with the cocoa environment active and start_cocoa.sh
sourced:

    python projects/des_y3/tests/data_vector/galaxy_shear_limber_scan.py \\
        --output projects/des_y3/chains/<folder>/galaxy_shear_limber_scan.json

The published record is tests/data_vector/figures/galaxy_shear_limber_scan.json;
run_end_to_end.sh writes it into the run folder, and publish --kind run
copies it into tests/.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

# OpenMP reads the thread count when the compiled library loads, so it is
# set before numpy or the project's harness is imported; the test harness
# names it OMP_NUM_THREADS
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["COBAYA_NOMPI"] = "1"

# The tests folder is not a package; put it on the import path so the
# project's harness (tests/cocoa_test_utils.py) imports from any folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u
import numpy as np
# _check_fixed_physics stops unless the CAMB block states HMCode2020 and
# N_eff = 3.046; _interface imports the project's compiled interface
from shared_test_units.projection_suites import _check_fixed_physics, _interface
from shared_test_units.suites import (
    nmodels_current_info,
    nmodels_draw,
    nmodels_focused_points,
)


# The N-random-models example whose points and configuration are used.
EXAMPLE = "example2"

# Accuracy target: 0.2 is the chi2 band of the MCMC accuracy rule; a
# setting passes when every point stays below it.
DELTA_CHI2_LIMIT = 0.2

# The number of points of each test sample (golden rule 1: 25 focused;
# the N-random-models check: 50 broad).
N_BROAD = 50
N_FOCUSED = 25


def file_digest(path):
    """Return the SHA-256 digest of a file, so the record names its input.

    Arguments:
      path = pathlib.Path of the file.

    Returns:
      the hexadecimal digest string.
    """
    return sha256(Path(path).read_bytes()).hexdigest()


def measure(output, comm=None):
    """Score the Limber choice at every point and write the records.

    Arguments:
      output = pathlib.Path of the JSON record; the NPZ goes next to it with the
               same name stem.
      comm   = optional MPI communicator for distributing the saved points.

    Returns:
      0 when the Limber choice passes at every focused point, 1 otherwise.

    Raises:
      ValueError when the example is not the configuration this
      measurement assumes (adopt_limber_gs 1, IA_model 0 or 1) or the point
      tables do not have the expected sizes;
      AssertionError when a point or a vector is not valid, or when the
      Limber vector does not come back bit for bit after the exact one.
    """
    u.require_cocoa_environment()
    # the example yaml with every Cobaya default filled in; the second
    # return value (the evaluate point) is not needed here
    info, unused_fiducial = nmodels_current_info(
        u=u,
        example=EXAMPLE,
        high_accuracy=False,
    )
    _check_fixed_physics(info)
    broad, held = nmodels_draw(
        u=u,
        example=EXAMPLE,
    )
    focused, focused_held = nmodels_focused_points(
        u=u,
        example=EXAMPLE,
    )
    # validate every input before the model is built
    if N_BROAD != len(broad) or N_FOCUSED != len(focused):
        raise ValueError(
            f"expected {N_BROAD} broad and {N_FOCUSED} focused points, "
            f"found {len(broad)} broad and {len(focused)} focused",
        )
    like_name = u.EXAMPLES[EXAMPLE]["likelihood"]
    block = info["likelihood"][like_name]
    if 1 != int(block["adopt_limber_gs"]):
        raise ValueError(
            f"adopt_limber_gs is {block['adopt_limber_gs']}; this script "
            "measures the Limber choice, so the example must ship 1",
        )
    if 1 != int(block["adopt_limber_ss"]):
        raise ValueError(
            f"adopt_limber_ss is {block['adopt_limber_ss']}; this script "
            "measures the Limber choice, so the example must ship 1",
        )
    ia_model = int(block["IA_model"])
    if ia_model not in (0, 1):
        raise ValueError(f"IA_model is {ia_model}; expected 0 (NLA) or 1 (TATT)")
    ia_label = "NLA"
    if 1 == ia_model:
        ia_label = "TATT"
    # (group, points, held flags): a held flag only labels its row
    groups = (
        ("broad", broad, held),
        ("focused", focused, focused_held),
    )

    ci = _interface(u)
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    scores = []
    deltas = []
    shear_deltas = []
    joint_deltas = []
    with u.make_model(info) as model:
        sampled = set(model.parameterization.sampled_params())
        precision = np.asarray(ci.get_inv_cov_masked(), dtype=float)
        if not np.isfinite(precision).all():
            raise AssertionError("the masked inverse covariance is not finite")
        shear_size = int(ci.compute_data_vector_3x2pt_real_sizes()[0])
        for group, points, flags in groups:
            for index in range(rank, len(points), size):
                point = points[index]
                row = index + 1
                if set(point) != sampled:
                    raise AssertionError(
                        f"{group} row {row}: the point and the model sample "
                        "different parameters",
                    )
                # the full evaluation (CAMB, then the likelihood) loads the
                # point's cosmology into cosmolike
                result = model.logposterior(point, cached=False)
                if not np.isfinite(result.logpost):
                    raise AssertionError(f"{group} row {row}: non-finite posterior")
                default = np.asarray(ci.compute_data_vector_masked(), dtype=float)
                # Keep the original GGL-only comparison. Also score exact
                # shear alone and both exact projections against the same
                # Limber vector and full masked covariance.
                try:
                    ci.init_adopt_limber_gs(adopt_limber_gs=0)
                    exact = np.asarray(ci.compute_data_vector_masked(), dtype=float)
                    ci.init_nonlimber_tolerance_ss(ss_tol=0.0)
                    ci.init_adopt_limber_ss(adopt_limber_ss=0)
                    exact_joint = np.asarray(ci.compute_data_vector_masked(), dtype=float)
                    ci.init_adopt_limber_gs(adopt_limber_gs=1)
                    exact_shear = np.asarray(ci.compute_data_vector_masked(), dtype=float)
                finally:
                    ci.init_adopt_limber_gs(adopt_limber_gs=1)
                    ci.init_adopt_limber_ss(adopt_limber_ss=int(block["adopt_limber_ss"]))
                    ci.init_nonlimber_tolerance_ss(
                        ss_tol=float(block.get("nonlimber_tolerance_ss", 0.0002)))
                restored = np.asarray(ci.compute_data_vector_masked(), dtype=float)
                np.testing.assert_array_equal(default, restored)
                if any(vector.shape != default.shape for vector in
                       (exact, exact_shear, exact_joint)):
                    raise AssertionError(
                        f"{group} row {row}: projection vector shapes differ",
                    )
                np.testing.assert_array_equal(exact[:shear_size], default[:shear_size])
                np.testing.assert_array_equal(exact_shear[shear_size:], default[shear_size:])
                delta = default - exact
                shear_delta = default - exact_shear
                joint_delta = default - exact_joint
                if not all(np.isfinite(vector).all() for vector in
                           (delta, shear_delta, joint_delta)):
                    raise AssertionError(f"{group} row {row}: non-finite difference")
                # "@" is the matrix product: delta^T C^-1 delta
                distance = float(delta @ precision @ delta)
                shear_distance = float(shear_delta @ precision @ shear_delta)
                joint_distance = float(joint_delta @ precision @ joint_delta)
                if not all(np.isfinite(value) and value >= 0 for value in
                           (distance, shear_distance, joint_distance)):
                    raise AssertionError(
                        f"{group} row {row}: delta chi2 is not a "
                        "finite non-negative number",
                    )
                scores.append({
                    "group": group,
                    "row": row,
                    "held": bool(flags[index]),
                    "delta_chi2": distance,
                    "shear_only_delta_chi2": shear_distance,
                    "joint_delta_chi2": joint_distance,
                })
                deltas.append(delta)
                shear_deltas.append(shear_delta)
                joint_deltas.append(joint_delta)
                print(f"{group} {row}/{len(points)}: {distance:.7g}", flush=True)

    if comm is not None:
        parts = comm.gather((scores, deltas, shear_deltas, joint_deltas,
                             sha256(precision.tobytes()).digest()), root=0)
        if 0 != rank:
            return 0
        ordered = {}
        for records, vectors, shear_vectors, joint_vectors, digest in parts:
            if digest != parts[0][4]:
                raise ValueError("Ranks used different masked precision matrices.")
            for score, delta, shear_delta, joint_delta in zip(
                    records, vectors, shear_vectors, joint_vectors, strict=True):
                key = (score["group"], score["row"])
                if key in ordered:
                    raise ValueError(f"Duplicate Limber result for {key}.")
                ordered[key] = (score, delta, shear_delta, joint_delta)
        scores, deltas, shear_deltas, joint_deltas = [], [], [], []
        for group, points, flags in groups:
            for row in range(1, len(points) + 1):
                score, delta, shear_delta, joint_delta = ordered[group, row]
                scores.append(score)
                deltas.append(delta)
                shear_deltas.append(shear_delta)
                joint_deltas.append(joint_delta)

    # one row per point, broad first; products[i] = C^-1 delta_i, the
    # vector that turns a later reference difference into a chi2
    deltas = np.asarray(deltas)
    products = deltas @ precision
    shear_deltas = np.asarray(shear_deltas)
    joint_deltas = np.asarray(joint_deltas)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output.with_suffix(".npz"),
        deltas=deltas,
        precision_products=products,
        shear_only_deltas=shear_deltas,
        shear_only_precision_products=shear_deltas @ precision,
        joint_deltas=joint_deltas,
        joint_precision_products=joint_deltas @ precision,
    )

    # the largest delta chi2 and the rows at or above the limit, per group
    summary = {}
    for group, unused_points, unused_flags in groups:
        largest = 0.0
        shear_largest = 0.0
        joint_largest = 0.0
        failing_rows = []
        joint_failing_rows = []
        count = 0
        for score in scores:
            if group != score["group"]:
                continue
            count += 1
            largest = max(largest, score["delta_chi2"])
            shear_largest = max(shear_largest, score["shear_only_delta_chi2"])
            joint_largest = max(joint_largest, score["joint_delta_chi2"])
            if DELTA_CHI2_LIMIT <= score["delta_chi2"]:
                failing_rows.append(score["row"])
            if DELTA_CHI2_LIMIT <= score["joint_delta_chi2"]:
                joint_failing_rows.append(score["row"])
        summary[group] = {
            "count": count,
            "maximum_delta_chi2": largest,
            "rows_above_threshold": failing_rows,
            "shear_only_maximum_delta_chi2": shear_largest,
            "joint_maximum_delta_chi2": joint_largest,
            "joint_rows_above_threshold": joint_failing_rows,
        }

    # postprocessing: the cheaper Limber choice (1) when it passes at every
    # broad point, otherwise the exact projection (0)
    postprocessing = 0
    if 0 == len(summary["broad"]["rows_above_threshold"]):
        postprocessing = 1

    camb_args = info["theory"]["camb"]["extra_args"]
    broad_table = Path(u.test_input(u.NMODELS_POINT_TABLES[EXAMPLE][0]))
    focused_table = Path(u.test_input(u.NMODELS_FOCUSED_POINT_TABLES[EXAMPLE][0]))
    record = {
        "survey": f"DES Y3 3x2pt {ia_label}",
        "IA_model": ia_model,
        "comparison": "adopt_limber_gs=1 versus 0, all other MCMC controls fixed",
        "joint_reference": {"adopt_limber_gs": 0, "adopt_limber_ss": 0,
                            "nonlimber_tolerance_ss": 0.0},
        "lmax_nonlimber": int(block["lmax_nonlimber"]),
        "camb": {
            "halofit_version": camb_args["halofit_version"],
            "nnu": camb_args["nnu"],
            "standard_neutrino_neff": camb_args["standard_neutrino_neff"],
        },
        "broad_table_sha256": file_digest(broad_table),
        "focused_table_sha256": file_digest(focused_table),
        "precision_sha256": sha256(precision.tobytes()).hexdigest(),
        "threshold_delta_chi2": DELTA_CHI2_LIMIT,
        "groups": summary,
        "rows": scores,
        "postprocessing_adopt_limber_gs": postprocessing,
        "deltas_and_precision_products": output.with_suffix(".npz").name,
    }
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"saved {output}", flush=True)

    focused_max = summary["focused"]["maximum_delta_chi2"]
    focused_shear = summary["focused"]["shear_only_maximum_delta_chi2"]
    focused_joint = summary["focused"]["joint_maximum_delta_chi2"]
    focused_failure = max(focused_max, focused_shear, focused_joint)
    if DELTA_CHI2_LIMIT <= focused_failure:
        print(
            f"FAIL: the Limber choices reach delta chi2 "
            f"{focused_failure:.4g} "
            f"at a focused point (required < {DELTA_CHI2_LIMIT})",
            flush=True,
        )
        return 1
    return 0


def main():
    """Read the command line and run the measurement.

    Returns:
      the exit status of measure.
    """
    parser = argparse.ArgumentParser(
        description="Measure the DES Y3 galaxy-galaxy lensing Limber choice "
                    "on the N-models points",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSON record path; the NPZ uses the same name stem",
    )
    parser.add_argument("--mpi", action="store_true", help="Distribute the 75 points")
    args = parser.parse_args()
    if ".json" != args.output.suffix:
        parser.error(f"--output {args.output}: requires a .json path")
    comm = None
    if args.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    return measure(output=args.output, comm=comm)


if "__main__" == __name__:
    sys.exit(main())
