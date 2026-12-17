"""Resolve DES Y3 covariance trials from its pinned high ladder setting.

The ordinary and postprocessing endpoints define the covariance
accuracy ladder; separate halo trials refine mass integration.
The shared profile reader applies these project controls. From
Cocoa/, inspect them through the small profile test:

  python -m pytest projects/des_y3/tests/covariance/test_fom_accuracy.py
"""

import json
from pathlib import Path
import sys

from shared_test_units import covariance_fom_and_checks as common


sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from projects.des_y3.tests.data_vector.test_w0wa_accuracy import accuracy_driver as accuracy


CAMB_ERROR = "Verify the 3x2pt CAMB model, neutrinos and lensing"


def profiles():
    """Build five DES Y3 trials with its measured high setting.

    The covariance uses the high candidate with the pinned numerical overrides.

    Returns:
      Numerical controls by trial name, in reporting order.
    Raises:
      ValueError if the dataset, source setting digest or endpoints change.
    """
    info, like = accuracy.configuration(probe="3x2pt")
    native_mcmc = info["likelihood"][like]
    if native_mcmc["data_file"] != "des_y3_real.dataset":
        raise ValueError("The covariance profiles require DES Y3 3x2pt measurements")
    start = common.table1_controls(
        native=native_mcmc,
        camb=info["theory"]["camb"]["extra_args"],
        error_message=CAMB_ERROR,
    )
    path = Path(__file__).with_name("postprocessing_input.json")
    pin = json.loads(path.read_text())
    ladder, _ = accuracy.candidates(
        info=info,
        like=like,
        probe="3x2pt",
    )
    high = dict(ladder)["high"]
    output_root = path.parents[1] / "data_vector" / "w0wa_accuracy"
    high["camb"]["lAccuracyBoost"] = common.archived_angular(
        output_root=output_root, probe="3x2pt", table1=False,
    )
    high["likelihood"].update(pin["likelihood"])
    high["camb"].update(pin["camb"])
    if accuracy.canonical(high) != pin["source_setting_sha256"]:
        raise ValueError(
            "The DES Y3 high setting changed. Verify postprocessing_input.json."
        )
    end = common.table1_controls(
        native=high["likelihood"],
        camb=high["camb"],
        error_message=CAMB_ERROR,
    )
    expected = {
        "accuracyboost": (1, 3),
        "lmax": (50000, 200000),
        "lmax_nonlimber": (225, 225),
        "nonlimber_accuracyboost": (1, 1),
        "kmax_boltzmann": (5, 40),
        "AccuracyBoost": (1.05, 2),
        "k_per_logint": (10, 50),
        "kmax": (10, 50),
    }
    return common.table1_profiles(
        start=start,
        end=end,
        expected=expected,
        midpoint_nonlimber=225,
        detailed_error=False,
    )
