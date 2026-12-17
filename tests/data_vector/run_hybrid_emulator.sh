#!/bin/bash
# ------------------------------------------------------------------------------
# run_hybrid_emulator.sh: the hybrid-emulator test of the des_y3
# end-to-end test run (README section "Hybrid-emulator accuracy test").
# It compares the EMUL2 emulator against CAMB at the
# hybrid-emulator-test points of cosmic shear and 3x2pt, and writes the
# records of each probe into the run folder, RUN/e5_<probe>/. It copies
# nothing into tests/: publish_run.sh does that after the run. Its stage:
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
# on the working copies.
#
# --output DIR: compare_emulator_camb.py writes its records into DIR
# (summary.txt, points.txt, distances.txt, local/ and fisher/). DIR must
# be below the project's chains/ folder, and the run folder is:
#   PROBE = shear -> projects/des_y3/chains/data_vector_tests/<run>/e5_shear/
#   PROBE = 3x2pt -> projects/des_y3/chains/data_vector_tests/<run>/e5_3x2pt/
# No later step of the run reads these folders. publish_run.sh copies
# their text records (.txt, .tsv, .yaml, .json) into
# tests/data_vector/figures/e5_<probe>/ when the user publishes the run.
#
# --advisory: report the error of every point, but do not fail on it.
# Without it, the script exits with status 1 when a point has
# delta_chi2 >= --limit (1 by default). With it, the status is 1 only
# when the calculation is incomplete, for example a setup error or a
# point where CAMB gives no finite result. So the warning below means
# "the test did not finish", not "the emulator is not accurate enough";
# the errors are in the step log and in RUN/e5_<probe>/:
#   one point at delta_chi2 = 1.7, every point computed
#     with --advisory -> status 0; without it -> status 1
#   CAMB gives no finite result at one point
#     with --advisory -> status 1 and "TEST FAILED: emulator_<probe>"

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
