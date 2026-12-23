#!/bin/bash
# Additional LCDM Fisher references; the 3x2pt TATT N-models step is shared.
#
# Each LABEL:EXAMPLE:PROBE entry reads the run's working copy
# RUN/yamls/EXAMPLE_EVALUATE<EXAMPLE>.yaml and writes into
# RUN/survey_fisher/<LABEL>/fom_summary/. The path is absolute, because
# check_fom_convergence.py (main of compare_emulator_camb.py) reads a
# relative --configuration from the project folder, not from the run
# folder.
#
# Examples 5 and 6 are w0wa examples with NLA; --lcdm fixes w0 = -1 and
# wa = 0. The LCDM selections never write their working copies
# (working_excluded in shared_test_units/survey_reporting.py), so example 5
# keeps integration_accuracy: 1.
#
# run_fisher_step (shared_test_units/fisher_resume.sh of cosmolike_core):
#   - complete output with a failed 1% FoM verdict: the step warns and
#     stays unfinished, so the run ends with status 1; a resume reuses
#     this output and does not compute it again;
#   - any other failure ends the run;
#   - on resume, archive_incomplete_step first moves the folder of any
#     other unfinished step to RUN/incomplete/<step>_<YYYYMMDDTHHMMSS>.

source "${CORE_DIR:?}/shared_test_units/archive_incomplete_step.sh" || return 1
source "${CORE_DIR:?}/shared_test_units/fisher_resume.sh" || return 1

if [ "${WITH_FISHER:?}" = 1 ]; then
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  for ENTRY in shear_tatt:1:shear shear_nla:5:shear 3x2pt_nla:6:3x2pt; do
    LABEL="${ENTRY%%:*}"
    REST="${ENTRY#*:}"
    EXAMPLE="${REST%%:*}"
    PROBE="${REST#*:}"
    OUTPUT="${RUN_ABS:?}/survey_fisher/${LABEL}/fom_summary"
    run_fisher_step "fisher_summary_lcdm_${LABEL}" "${OUTPUT}" contours "${RANKS:?}" \
      "${TESTS_DIR:?}/check_fom_convergence.py" \
      --mpi \
      --lcdm \
      --configuration "${RUN_ABS:?}/yamls/EXAMPLE_EVALUATE${EXAMPLE}.yaml" \
      --probe "${PROBE}" \
      --output "${OUTPUT}" \
      --save-fisher-contours \
      || return 1
  done
fi
unset -v ENTRY LABEL REST EXAMPLE PROBE OUTPUT
unset -v RUN_ABS
