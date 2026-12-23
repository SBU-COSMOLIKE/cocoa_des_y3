"""Check the project's scale-cut mask against covariance rows.

The DES Y3 mask marks the angular bins entering its 3x2pt fit.

Run from Cocoa/:

  python -m pytest projects/des_y3/tests/covariance/test_fom_mask.py
"""

from pathlib import Path
import sys

import numpy as np

# This file is under tests/covariance: parents[2] is the project.
# PROJECT.parents[1] is Cocoa, which contains the shared core.
PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(PROJECT / "interface"))
sys.path.insert(0, str(PROJECT / "covariance"))
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(CORE))

from shared_test_units.common import make_model
from shared_test_units.covariance_suites import assembled
import survey_inputs
import des_y3_covariance as survey
from shared_test_units.covariance_fom_and_checks import _derivative_inputs, _layout, _resolve


def test_des_y3_retained_mask_keeps_observable_identity():
    """Retained rows preserve every observable and angular-bin identity."""
    mask_file = PROJECT / "tests/frozen/data/3x2pt_baseline.mask"
    # Column zero is the native row index; column one selects the bin.
    mask_table = np.loadtxt(mask_file)
    np.testing.assert_array_equal(mask_table[:, 0], np.arange(900))
    mask = mask_table[:, 1].astype(bool)

    ci, _, settings, options = _resolve(project=PROJECT)
    inputs, center, _ = _derivative_inputs(project=PROJECT)
    name, = inputs["likelihood"]
    assert name == "des_y3.combo_3x2pt"
    assert inputs["likelihood"][name]["data_file"] == "des_y3_real.dataset"
    assert len(center) == 30

    with make_model(info=inputs) as model:
        layout = _layout(
            ci=ci,
            like=model.likelihood[name],
            space=options["space"],
            settings=settings,
        )

    assert layout["size"] == 900
    retained = np.flatnonzero(mask[:900])
    assert retained.size == 533
    np.testing.assert_array_equal(layout["native_rows"], retained)
    np.testing.assert_array_equal(layout["covariance_rows"], retained)


def test_assembled_survey_amplitudes(tmp_path):
    assembled.check_assembled_survey_amplitudes(
        survey_inputs.ci, tmp_path,
        lens_stretch=survey_inputs.LENS_STRETCH,
    )


def test_project_fourier_forecast_area_and_signal():
    assembled.check_project_fourier_forecast_area_and_signal(
        survey_inputs.ci, survey,
        expected_area_sr=4143.0*(np.pi/180.0)**2,
    )
