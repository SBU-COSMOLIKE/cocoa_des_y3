"""Resolve the DES Y3 3x2pt covariance and halo accuracy trials."""

import json
from pathlib import Path
import sys


def _controls(
    native,  # fully resolved DES Y3 likelihood controls
    camb,  # transfer and accuracy settings from CAMB
):
    """Read the numerical controls shared by the likelihood and covariance."""
    if (camb["halofit_version"] != "mead2020"
            or camb["nnu"] != 3.046
            or camb["standard_neutrino_neff"] != 3.046
            or camb["lens_potential_accuracy"] != 1):
        raise ValueError("Verify the 3x2pt CAMB model, neutrinos and lensing")
    return {
        "accuracyboost": native["accuracyboost"],
        "lmax": native["lmax"],
        "lmax_nonlimber": native["lmax_nonlimber"],
        "nonlimber_accuracyboost": native["nonlimber_accuracyboost"],
        "kmax_boltzmann": native["kmax_boltzmann"],
        "AccuracyBoost": camb["AccuracyBoost"],
        "k_per_logint": camb["k_per_logint"],
        "kmax": camb["kmax"],
    }


def profiles():
    """Build the five DES Y3 covariance trials.

    Returns:
      Numerical controls by trial name, in reporting order.
    Raises:
      ValueError if the survey or transfer settings differ, or the reconstructed
      postprocessing row no longer matches the measured Table 1 setting.
    """
    data_vector = Path(__file__).resolve().parents[1] / "data_vector"
    sys.path.insert(0, str(data_vector))
    import test_w0wa_accuracy as accuracy

    info, like = accuracy.configuration(probe="3x2pt")
    native_mcmc = info["likelihood"][like]
    if native_mcmc["data_file"] != "des_y3_real.dataset":
        raise ValueError("The covariance profiles require DES Y3 3x2pt measurements")
    start = _controls(
        native=native_mcmc,
        camb=info["theory"]["camb"]["extra_args"],
    )
    # Only the changed controls need storing. Reconstruct the complete
    # setting before comparing it with the survey's Table 1 digest.
    path = Path(__file__).with_name("postprocessing_input.json")
    pin = json.loads(path.read_text())
    ladder, _ = accuracy.candidates(info=info, like=like, probe="3x2pt")
    high = dict(ladder)["high"]
    high["likelihood"].update(pin["likelihood"])
    high["camb"].update(pin["camb"])
    if accuracy.canonical(high) != pin["source_setting_sha256"]:
        raise ValueError(
            "The DES Y3 Table 1 setting changed. Verify postprocessing_input.json."
        )
    end = _controls(native=high["likelihood"], camb=high["camb"])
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
    middle = {}
    for key, pair in expected.items():
        if (start[key], end[key]) != pair:
            raise ValueError(f"3x2pt {key} endpoints differ from {pair}")
        middle[key] = (start[key] + end[key]) / 2
    middle["lmax_nonlimber"] = 225

    result = {
        "mcmc": start,
        "midpoint": middle,
        "postprocessing": end,
    }
    for level, row in enumerate(result.values(), start=1):
        row["integration_accuracy_limber"] = level
        row["lmax"] = int(row["lmax"])
        row["k_per_logint"] = int(row["k_per_logint"])
        requested = row["kmax_boltzmann"] * row["accuracyboost"]
        row["effective_kmax"] = max(row["kmax"], requested)
        factor = row["accuracyboost"] * row["nonlimber_accuracyboost"]
        radial = 1
        while radial < factor:
            radial *= 2
        row["radial_boost"] = radial
    result["halo_128"] = dict(end, integration_accuracy_halo=1)
    result["halo_256"] = dict(end, integration_accuracy_halo=2)
    return result
