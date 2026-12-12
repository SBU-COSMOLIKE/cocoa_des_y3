#!/bin/bash
# ------------------------------------------------------------------------------
# run_fom_convergence.sh: the FoM convergence screens of the des_y3
# end-to-end test run. They recompute the figure of merit (FoM) at the
# Evaluate fiducial and check that it has converged. A full run starts
# this part only with --with-fisher (otherwise the saved FoM records are
# used). Its stage:
#   8  FoM convergence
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
# STAGE 8: FOM CONVERGENCE -----------------------------------------------------
# ------------------------------------------------------------------------------
# The FoM convergence screens at the Evaluate fiducial; the text
# records stay in the run folder, RUN/fom_<probe>/ (publish_run.sh
# copies them into fisher_reference/forecast_<probe>/).

if begin_stage 8 "FoM convergence"; then

  STEP_THREADS="${THREADS:?}"

  for PROBE in shear 3x2pt; do

    run_step "fom_${PROBE:?}" \
      "${RANKS:?}" "${TESTS_DIR:?}/check_fom_convergence.py" \
      --mpi \
      --probe "${PROBE:?}" \
      --output "${RUN_DIR:?}/fom_${PROBE:?}" \
      || warning "TEST FAILED: fom_${PROBE}"

  done

fi

# ------------------------------------------------------------------------------
# END OF THIS PART -------------------------------------------------------------
# ------------------------------------------------------------------------------
# Forget the variables of this part; the shared ones belong to
# run_end_to_end.sh, which forgets them at its end.
unset -v PROBE
