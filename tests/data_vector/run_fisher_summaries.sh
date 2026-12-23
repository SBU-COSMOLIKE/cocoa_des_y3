#!/bin/bash
# Additional LCDM Fisher references; the 3x2pt TATT N-models step is shared.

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
