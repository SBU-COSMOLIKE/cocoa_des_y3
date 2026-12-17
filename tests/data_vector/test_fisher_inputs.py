"""Check the prior in the fixed-dark-energy Fisher examples.

A Fisher matrix uses derivatives at a fixed parameter point. These checks
verify the resolved input and its prior before evaluating derivatives.
From an activated Cocoa directory run

    python -m pytest -q projects/des_y3/tests/data_vector/test_fisher_inputs.py
"""

import json
from pathlib import Path

import numpy as np
import pytest

from cobaya.input import update_info
from cobaya.tools import get_external_function
from cobaya.yaml import yaml_dump, yaml_load, yaml_load_file

from compare_emulator_camb import fisher_settings, write_lcdm_input
from shared_test_units.emulator import (
    _matter_emulator_configuration,
    draw_matter_emulator_focused_points,
)
from shared_test_units.fisher import declared_amplitude_bias_cuts


PROJECT = Path(__file__).resolve().parents[2]


def test_lcdm_joint_prior():
    """Each lens bin must independently reproduce the original amplitude bound."""
    filename = PROJECT / "EXAMPLE_EVALUATE6.yaml"
    original = yaml_load_file(str(filename))
    settings = fisher_settings(filename=filename, lcdm=True)
    prior = yaml_load(yaml_dump(settings))["prior"]
    cuts = declared_amplitude_bias_cuts(prior)
    assert 5 == len(cuts)
    assert "amplitude_cut" not in prior
    for name, expression in original["prior"].items():
        if "amplitude_cut" != name:
            assert prior[name] == expression

    combined = get_external_function(original["prior"]["amplitude_cut"])
    center = original["sampler"]["evaluate"]["override"]
    biases = {}
    for index in range(1, 6):
        name = f"DES_B1_{index}"
        biases[name] = center[name]
    for name in biases:
        key = "amplitude_cut_" + name
        single = get_external_function(prior[key])
        assert cuts[key] == ("As_1e9", name, 2.1, biases[name], 8.0)
        # At twice the fiducial bias the cut is saturated for As_1e9 = 4.2.
        point = dict(biases)
        point[name] *= 2
        for amplitude in (4.19, 4.2, 4.21):
            expected = combined(As_1e9=amplitude, **point)
            assert expected == single(amplitude, point[name])
            assert (0.0 == expected) == (amplitude <= 4.2)


def test_lcdm_shear_priors():
    """Neither shear forecast needs a lens-bias cut."""
    for example in (1, 5):
        filename = PROJECT / f"EXAMPLE_EVALUATE{example}.yaml"
        settings = fisher_settings(filename=filename, lcdm=True)
        original = yaml_load_file(str(filename))
        assert settings["prior"] == original["prior"]
        assert not declared_amplitude_bias_cuts(settings["prior"])


def test_lcdm_focused_draw_inherits_lens_parameters(tmp_path):
    """Exercise the last draw using the same LCDM copy as the 3x2pt NLA job.

    A narrow synthetic proposal keeps this check independent of the cost
    of computing a full Fisher matrix. The likelihood supplies the lens
    priors omitted from the top-level Evaluate example.
    """
    filename = PROJECT / "EXAMPLE_EVALUATE6.yaml"
    settings = fisher_settings(filename=filename, lcdm=True)
    source = tmp_path / filename.name
    write_lcdm_input(settings=settings, destination=source)
    info, center, _, _, _ = _matter_emulator_configuration(source=source)
    assert "w" not in center and "w0pwa" not in center
    assert "DES_B1_1" not in info["params"]
    names = list(center)
    summary = {
        "names": names,
        "center": [center[name] for name in names],
        "lower": np.full(len(names), -np.inf),
        "upper": np.full(len(names), np.inf),
        "covariance": np.eye(len(names)) * 1.e-9,
    }
    raw = draw_matter_emulator_focused_points(
        summary=summary,
        destination=tmp_path / "inherited",
        base_point=center,
        prior_info=info,
    )
    expanded = update_info(info)
    assert 5 == len(declared_amplitude_bias_cuts(expanded["prior"]))
    reference = draw_matter_emulator_focused_points(
        summary=summary,
        destination=tmp_path / "explicit",
        base_point=center,
        prior_info=expanded,
    )
    assert raw.read_bytes() == reference.read_bytes()
    assert np.loadtxt(raw).shape == (25, len(names))
    selection = json.loads((raw.parent / "focused_selection.json").read_text())
    assert 13 == sum(selection["inner"])


def test_custom_lcdm_single_cut(tmp_path):
    """A custom single-bin prior may already use the unnumbered key."""
    single = (
        "lambda As_1e9, DES_B1_1: 0.0 if "
        "(As_1e9/2.1)*(DES_B1_1/1.72716)**2 <= 8 else -np.inf"
    )
    filename = tmp_path / "single.yaml"
    prior = {"amplitude_cut": single}
    filename.write_text(yaml_dump({"prior": prior}))
    assert prior == fisher_settings(filename=filename, lcdm=True)["prior"]
    assert 1 == len(declared_amplitude_bias_cuts(prior))

    original = yaml_load_file(str(PROJECT / "EXAMPLE_EVALUATE6.yaml"))
    original["prior"]["amplitude_cut_DES_B1_1"] = single
    filename.write_text(yaml_dump(original))
    with pytest.raises(ValueError, match="amplitude_cut_DES_B1_1"):
        fisher_settings(filename=filename, lcdm=True)
