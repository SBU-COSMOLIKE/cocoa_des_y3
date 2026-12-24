"""Check cache invalidation and restoration after changes of likelihood state.

CosmoLike keeps the results of its expensive stages in cached tables and
recomputes a stage only when one of its inputs changes. Two classes test
that rule in one process, each documented below:

  - TestCacheConsistency walks a fixed ladder of parameter changes, one
    parameter sector (cosmology, intrinsic alignment, photo-z shifts,
    shear calibrations) per step, and returns to earlier points;
  - TestSettingSequences changes one kind of setting and compares the
    result with a fresh process that saw only the final settings.

Why: a cache that misses a change returns the value of the previous
state, and the likelihood is wrong without an error; a cache that keeps
state makes a result depend on the order of the evaluations. A failure
names the step or the sequence whose vector differs.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s -v ./projects/des_y3/tests/data_vector/test_cache_consistency.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys
import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# Unit test: sector-wise cache invalidation (the parameter ladder).
#
# cosmolike keeps the result of every expensive stage in memory (a
# cache) and recomputes it only when an input it depends on changed.
# Each group of parameters (a sector) has its own change marker, a key
# the cached tables compare: cosmology (distances, growth,
# power-spectrum tables), intrinsic alignment (FAST-PT tables under
# TATT), photo-z shifts (n(z) splines, lens efficiencies), and the
# shear calibrations (a pure data-vector rescale). Invalidation is the
# step that marks a cached table out of date when its sector changes. A
# partial-invalidation bug (one sector's update path failing to rebuild
# a cached C static variable that another sector reads) produces wrong
# data vectors only in mixed update sequences, which the per-point
# tests never exercise.
#
# The test walks a deterministic ladder in one process, evaluating the
# model after every step (each sector's later steps keep the earlier
# sectors at their last values, so the ladder ends at one well-defined
# point):
#
#     3 x cosmology-only steps   (omegam, H0, As_1e9)
#     3 x IA-only steps          (A1; under TATT also A2 and BTA)
#     3 x source-photo-z steps   (every DZ_S shift)
#     3 x lens-photo-z steps     (every DZ_L shift)
#     3 x shear-calibration steps (every M)
#
# (a sector the configuration samples no parameters in drops out of the
# ladder: separate DZ_L shifts when the lenses are the source sample, IA
# amplitudes where the configuration fixes them; this harness is shared
# with projects where those cases occur)
#
# It records the final data vector, then evaluates one scramble point
# (every sector moved at once, galaxy bias included; the chi2 is
# discarded) and returns to the ladder's final point: the pipeline must
# reproduce the recorded vector bit for bit. A second model instance
# walks the mirrored ladder (M -> DZ_L -> DZ_S -> IA -> cosmology) to
# the same final point: the answer must depend on the point, never on
# the invalidation history.
#
# Assertions, in each intrinsic-alignment model (NLA and TATT; the
# TATT ladder exercises the FAST-PT rebuild machinery NLA never
# touches):
#   1. every ladder step changes the data vector (a dead sector flag
#      would pass the later checks vacuously);
#   2. each M-only step rescales the masked vector by the analytic
#      (1+m_i)(1+m_j) block factors to 1e-12 relative (cosmic shear by
#      both bins' factors, gamma_t by the source factor, w by nothing);
#   3. a no-op update (re-sending the current M values) leaves the
#      vector bitwise unchanged;
#   4. after the scramble, returning to the ladder's final point
#      reproduces the recorded vector and chi2 bit for bit;
#   5. the mirrored-order instance lands on the same final vector bit
#      for bit.
#
# Every evaluation forces a full recomputation (cobaya's cache is
# bypassed), so each assertion tests cosmolike's own invalidation, not
# cobaya's memoization.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest -s -v ./projects/des_y3/tests/data_vector/test_cache_consistency.py::TestCacheConsistency

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestCacheConsistency = u.cache_ladder_suite(
    u, name="TestCacheConsistency", shear_fkem=True)


# Setting sequences: settings changed in one process vs a fresh process.
#
# A notebook changes cosmolike settings between evaluations without
# restarting the kernel. Each sequence below changes one kind of setting
# in one process and compares the result, bit for bit, with a process
# that saw only the final settings, or expects the named error where the
# change is refused. The shared sequences come from common_sequences and
# the class from setting_sequence_suite (both in
# cosmolike_core/shared_test_units/suites.py, which documents every sequence
# and the two worker legs); the project adds the sequences of its own
# features below them.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest -s -v ./projects/des_y3/tests/data_vector/test_cache_consistency.py::TestSettingSequences

# The shared sequences on this project's examples: example 1 computes
# cosmic shear (4 source bins), example 2 has 5 lens bins.
SEQUENCES = u.common_sequences(
    "real",
    shear_example="example1",
    lens_example="example2",
    nsource=4,
    nlens=5,
    tatt=True,
    rebuild_example="example7",
    baryons=("antilles-2", "baryons_logPkR.h5"),
    nonlimber_shear=True,
)

TestSettingSequences = u.setting_sequence_suite(
    u,
    name="TestSettingSequences",
    sequences=SEQUENCES,
)


if "__main__" == __name__:
    unittest.main(verbosity=2)
