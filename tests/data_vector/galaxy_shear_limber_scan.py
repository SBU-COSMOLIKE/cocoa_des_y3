"""Measure the DES Y3 galaxy–shear Limber choice on current 3x2pt draws.

Run from Cocoa/ with its environment active. The scan keeps the current
MCMC cosmology, CAMB settings, non-Limber cap and covariance fixed, and
changes only adopt_limber_gs for each of the 50 broad and 25 focused rows.
"""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u
import numpy as np
from shared_test_units.projection_suites import _check_fixed_physics, _interface
from shared_test_units.suites import nmodels_current_info, nmodels_draw, nmodels_focused_points


def measure(output: Path) -> None:
    u.require_cocoa_environment()
    example = "example2"
    info, _ = nmodels_current_info(u=u, example=example, high_accuracy=False)
    _check_fixed_physics(info)
    broad, held = nmodels_draw(u=u, example=example)
    focused, _ = nmodels_focused_points(u=u, example=example)
    assert len(broad) == 50 and not any(held) and len(focused) == 25
    like_name = u.EXAMPLES[example]["likelihood"]
    block = info["likelihood"][like_name]
    assert block["adopt_limber_gs"] == 1 and block["lmax_nonlimber"] == 225
    ia_model = int(block["IA_model"])
    if ia_model not in (0, 1):
        raise ValueError(f"Unexpected IA_model {ia_model}")
    ia_label = "NLA" if ia_model == 0 else "TATT"
    ci = _interface(u)
    scores = []
    deltas = []
    with u.make_model(info) as model:
        sampled = set(model.parameterization.sampled_params())
        precision = np.asarray(ci.get_inv_cov_masked(), dtype=float)
        assert np.isfinite(precision).all()
        for group, points in (("broad", broad), ("focused", focused)):
            for index, point in enumerate(points, start=1):
                assert set(point) == sampled
                result = model.logposterior(point, cached=False)
                assert np.isfinite(result.logpost), (group, index)
                default = np.asarray(ci.compute_data_vector_masked(), dtype=float)
                ci.init_adopt_limber_gs(adopt_limber_gs=0)
                exact = np.asarray(ci.compute_data_vector_masked(), dtype=float)
                ci.init_adopt_limber_gs(adopt_limber_gs=1)
                restored = np.asarray(ci.compute_data_vector_masked(), dtype=float)
                np.testing.assert_array_equal(default, restored)
                delta = default - exact
                assert np.isfinite(delta).all()
                distance = float(delta @ precision @ delta)
                assert np.isfinite(distance) and distance >= 0
                scores.append({"group": group, "row": index, "delta_chi2": distance})
                deltas.append(delta)
                print(f"{group} {index}/{len(points)}: {distance:.7g}", flush=True)
    deltas = np.asarray(deltas)
    products = deltas @ precision
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_suffix(".npz"),
                        deltas=deltas, precision_products=products)
    digest = lambda path: sha256(Path(path).read_bytes()).hexdigest()
    broad_table = Path(u.TESTS_DIR) / u.NMODELS_POINT_TABLES[example][0]
    focused_table = Path(u.TESTS_DIR) / u.NMODELS_FOCUSED_POINT_TABLES[example][0]
    record = {
        "survey": f"DES Y3 3x2pt {ia_label}",
        "IA_model": ia_model,
        "comparison": "adopt_limber_gs=1 versus 0, all other MCMC controls fixed",
        "lmax_nonlimber": 225,
        "camb": {key: info["theory"]["camb"]["extra_args"][key]
                 for key in ("halofit_version", "nnu", "standard_neutrino_neff")},
        "broad_table_sha256": digest(broad_table),
        "focused_table_sha256": digest(focused_table),
        "precision_sha256": sha256(precision.tobytes()).hexdigest(),
        "threshold_delta_chi2": 0.2,
        "groups": {
            group: {
                "count": sum(row["group"] == group for row in scores),
                "maximum_delta_chi2": max(row["delta_chi2"] for row in scores if row["group"] == group),
                "rows_above_threshold": [row["row"] for row in scores
                                         if row["group"] == group and row["delta_chi2"] >= 0.2],
            }
            for group in ("broad", "focused")
        },
        "rows": scores,
        "postprocessing_adopt_limber_gs": 0,
        "deltas_and_precision_products": output.with_suffix(".npz").name,
    }
    focused_max = record["groups"]["focused"]["maximum_delta_chi2"]
    if not focused_max < record["threshold_delta_chi2"]:
        raise AssertionError(f"Focused Limber choice fails: {focused_max}")
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"saved {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    measure(parser.parse_args().output)
