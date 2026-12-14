#!/bin/bash
# Additional LCDM Fisher references; the 3x2pt TATT N-models step is shared.

if [ "${WITH_FISHER:?}" = 1 ]; then
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  for ENTRY in shear_tatt:1:shear shear_nla:5:shear 3x2pt_nla:6:3x2pt; do
    LABEL="${ENTRY%%:*}"
    REST="${ENTRY#*:}"
    EXAMPLE="${REST%%:*}"
    PROBE="${REST#*:}"
    OUTPUT="${RUN_ABS:?}/survey_fisher/${LABEL}"
    run_step "fisher_summary_lcdm_${LABEL}" "${RANKS:?}" \
      "${TESTS_DIR:?}/check_fom_convergence.py" \
      --mpi \
      --lcdm \
      --configuration "${ROOTDIR:?}/${PROJECT_DIR:?}/EXAMPLE_EVALUATE${EXAMPLE}.yaml" \
      --probe "${PROBE}" \
      --output "${OUTPUT}" \
      --save-fisher-contours \
      || { error "STEP FAILED: fisher_summary_lcdm_${LABEL}"; return 1; }
  done
fi
unset -v ENTRY LABEL REST EXAMPLE PROBE OUTPUT
unset -v RUN_ABS
