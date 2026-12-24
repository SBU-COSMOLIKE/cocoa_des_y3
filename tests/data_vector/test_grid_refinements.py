"""Check the four grid refinements of the grid checks.

Each refinement r multiplies the intervals of one grid on top of the
global accuracyboost (pk_z, pk_k, lensing_efficiency, fastpt). The checks:
  1. node counts at r = 1 for accuracyboost 1, 2, 3, and at accuracyboost 2
     for each r;
  2. invalid values stop with a message naming the key (C setters run in
     a separate interpreter);
  3. on frozen shear and 3x2pt TATT r = 1, 8, 1 (A/B/A) gives two
     identical vectors and a different one between.

Why: the grid checks raise one grid at a time with these keys, so each
key must act on its own grid, on top of the boost, and leave no state
behind. A failure names the key, the boost and the node count or the
vector that differs.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    python -m pytest -s -v projects/des_y3/tests/data_vector/test_grid_refinements.py
"""

import os
from pathlib import Path
import sys

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units.small_suites import build_grid_tests

import numpy as np
import pytest
from shared_test_units.projection_suites import _interface, _masked_vector_fn

_suite = build_grid_tests(u=u, project=Path(__file__).resolve().parents[2].name)
test_python_pk_z_grid_transition = _suite["transition"]
test_boost_still_raises_every_grid = _suite["boost"]
test_python_refinement_rejects_invalid = _suite["python_invalid"]
test_c_refinement_rejects_invalid = _suite["native_invalid"]


@pytest.mark.parametrize("example", ["example1", "example2"])
def test_refinements_leave_no_state(example):
    """Run the scan's A/B/A check on the frozen shear and 3x2pt TATT models.

    For each effect of accuracy_grid_scan.EFFECTS: A = the likelihood's
    own setting, B = the effect's reference setting, then A again. B must
    change the vector; pk_z and pk_k insert nodes on their own axis of the
    P(k, z) grid only, the C effects leave that grid as it is. The second
    A must give back the first vector bit for bit and the original grids.

    Arguments:
      example = "example1" (cosmic shear) or "example2" (3x2pt), the
                frozen example; pytest runs the function once per entry.
    """
    from data_vector import accuracy_grid_scan as grid

    u.require_cocoa_environment()
    ci = _interface(u)
    read = _masked_vector_fn(u, ci)
    info = u.load_frozen_info(example=example, tatt=True)
    with u.make_model(info) as model:
        like = model.likelihood[u.EXAMPLES[example]["likelihood"]]
        point = u.build_point(model=model, example=example, tatt=True)
        u.evaluate_chi2(model, point)
        baseline = np.array(read(), dtype="float64")
        camb = like.z_interp_2D_camb.copy()
        distances = like.z_interp_1D.copy()
        redshifts = like.z_interp_2D.copy()
        logk = like.log10k_interp_2D.copy()
        # At unit boost and refinement the two grids match at every
        # redshift, including the tail up to the configured CAMB endpoint.
        end = float(like.pk_zmax_camb)
        if end < 5.0:
            intervals = max(4, int(np.ceil(35.0 * end - 1e-12)))
        else:
            max_step = (49.99 - 5.0) / 34
            tail = 0 if end == 5.0 else max(1, int(np.ceil((end - 5.0) / max_step - 1e-12)))
            intervals = 175 + tail
            assert redshifts[175] == 5.0
        assert len(camb) == intervals + 1 and camb[-1] == end
        np.testing.assert_array_equal(redshifts, camb)

        for effect, spec in grid.EFFECTS.items():
            production = grid.production_setting(effect=effect, like=like)
            common = {"effect": effect, "like": like, "ci": ci, "read_vector": read}
            first = grid.vector_at(setting=production, **common)
            reference = spec["reference"]
            other = grid.vector_at(setting=reference, **common)
            assert not np.array_equal(first, other), effect

            # Refining one axis inserts nodes between its original samples.
            rz = reference[0] if effect == "pk_z" else 1
            rk = reference[0] if effect == "pk_k" else 1
            assert len(like.z_interp_2D) == (len(redshifts) - 1) * rz + 1
            assert len(like.log10k_interp_2D) == (len(logk) - 1) * rk + 1
            np.testing.assert_array_equal(like.z_interp_2D[::rz], redshifts)
            np.testing.assert_array_equal(like.log10k_interp_2D[::rk], logk)
            np.testing.assert_array_equal(like.z_interp_2D_camb, camb)
            np.testing.assert_array_equal(like.z_interp_1D, distances)

            again = grid.vector_at(setting=production, **common)
            np.testing.assert_array_equal(first, baseline, err_msg=effect)
            np.testing.assert_array_equal(again, first, err_msg=effect)
            np.testing.assert_array_equal(like.z_interp_2D, redshifts)
            np.testing.assert_array_equal(like.log10k_interp_2D, logk)
