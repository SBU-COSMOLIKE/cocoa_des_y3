"""Check the prior in the fixed-dark-energy Fisher examples."""

from pathlib import Path

import pytest

from cobaya.tools import get_external_function
from cobaya.yaml import yaml_dump, yaml_load, yaml_load_file

from compare_emulator_camb import fisher_settings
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
