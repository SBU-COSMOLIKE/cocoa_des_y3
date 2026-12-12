#!/bin/bash
# ------------------------------------------------------------------------------
# run_hybrid_emulator.sh: the hybrid-emulator test of the des_y3
# end-to-end test run (README section "Hybrid-emulator accuracy test").
# It compares the EMUL2 emulator against CAMB at the
# hybrid-emulator-test points of cosmic shear and 3x2pt, and publishes
# the records into the run's copy of tests/. Its stage:
#   7  hybrid-emulator test: EMUL2 against CAMB
#
# Sourced by run_end_to_end.sh, which first sets up everything the steps
# need: the options, the run folder, the working copies and the helpers
# (run_step, begin_stage, ...). Its header explains the options and the
# words step, stage, setup step and test, progress.txt and run folder.
# ------------------------------------------------------------------------------

# This file holds only the steps of one part; it needs the options, the
# run folder and the helpers that run_end_to_end.sh sets up first.
# run_end_to_end.sh sets RUN_DIR before it sources this part.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

# ------------------------------------------------------------------------------
# STAGE 7: HYBRID-EMULATOR TEST ------------------------------------------------
# ------------------------------------------------------------------------------
# EMUL2 against CAMB at the hybrid-emulator-test points of each probe,
# on the working copies; the text records go to the run's figures/e5_<probe>/.

if begin_stage 7 "hybrid-emulator test: EMUL2 against CAMB"; then

  STEP_THREADS="${THREADS:?}"

  for PROBE in shear 3x2pt; do

    run_step "emulator_${PROBE:?}" \
      "${RANKS:?}" "${TESTS_DIR:?}/compare_emulator_camb.py" \
      --probe "${PROBE:?}" \
      --mpi \
      --advisory \
      --output "${RUN_DIR:?}/e5_${PROBE:?}" \
      || warning "TEST FAILED: emulator_${PROBE}"

  done

fi

# ------------------------------------------------------------------------------
# END OF THIS PART -------------------------------------------------------------
# ------------------------------------------------------------------------------
# Forget the variables of this part; the shared ones belong to
# run_end_to_end.sh, which forgets them at its end.
unset -v PROBE
