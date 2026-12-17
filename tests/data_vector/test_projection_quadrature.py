"""Check that each per-probe radial multiplier acts on its own probe only.

Each probe XY of the 3x2pt data vector has a likelihood key
integration_accuracy_xy. It multiplies the number of radial
integration nodes of that probe only, on top of the global
integration_accuracy level (see the data-vector README, section
"Native integration accuracy"). The probe codes:
  - ss = cosmic shear (xi_+ and xi_-);
  - gs = galaxy-galaxy lensing (gamma_t);
  - gg = galaxy clustering (w(theta)).

The test uses the frozen 3x2pt configuration (example2, NLA) at its
frozen point. The native accuracy setter, ci.init_accuracy_boost,
changes the integration rules after Cobaya has supplied the power
spectra, so every comparison below uses the same spectra, redshift
distributions and parameters; only the quadrature changes.

What must hold:
  - raising one multiplier to 2 changes that probe's block of the data
    vector and leaves every other block bit for bit unchanged;
  - for each non-Limber probe the multiplier reaches both Limber inputs
    of the FKEM split. The frozen model uses FKEM for gg. A second
    configuration also enables FKEM for gs.
  - resetting the multiplier to 1 gives back the first vector bit for
    bit;
  - setting integration_accuracy_gs: 2 in the likelihood configuration
    and setting the same multiplier through ci.init_accuracy_boost give
    the same vector bit for bit;
  - the setter refuses a multiplier that is zero, negative or not
    finite.

A failure means a multiplier reaches the wrong integral, or a native
cache does not notice a multiplier change.

To run (from the Cocoa/ folder, cocoa environment active,
start_cocoa.sh sourced):

    python -m pytest -s ./projects/des_y3/tests/data_vector/test_projection_quadrature.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ.setdefault(
    "OMP_NUM_THREADS", "4")

from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.probe_quadrature_suite import (
    invalid_probe_quadrature_factor,
    probe_quadrature_round_trip,
)

import numpy as np
import pytest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
# insert(0, ...) puts the folder first in the search order.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u


# Probe order matches compute_data_vector_3x2pt_real_sizes.
PROBES = ('ss', 'gs', 'gg')
FORWARDED = 'gs'
FKEM_PROBES = ('gg',)
INTERFACE_DIR = Path(__file__).resolve().parents[2] / "interface"
INTERFACE_MODULE = "cosmolike_des_y3_interface"

@pytest.mark.parametrize("fkem_gs", [False, True], ids=["frozen", "fkem_gs"])
def test_probe_quadrature_round_trip(fkem_gs):
    """Check probe ownership with the frozen and FKEM gs settings."""
    import cosmolike_des_y3_interface as ci
    probe_quadrature_round_trip(u, ci, PROBES, FORWARDED, FKEM_PROBES,
                                fkem_gs=fkem_gs)

@pytest.mark.parametrize(("keyword", "value"), [("integration_accuracy_ss", "0"),
     ("integration_accuracy_gs", "-1"),
     ("integration_accuracy_gg", "nan"),
     ("integration_accuracy_gs", "inf")])
def test_invalid_probe_quadrature_factor(keyword, value):
    """Check that the native setter rejects a nonpositive or nonfinite factor."""
    invalid_probe_quadrature_factor(INTERFACE_DIR, INTERFACE_MODULE, keyword, value)
