#!/bin/bash
# ------------------------------------------------------------------------------
# check_end_to_end.sh: the cheap checks of the des_y3 end-to-end run,
# to run before a long run_end_to_end.sh job:
# the run scripts parse, every Python script of the run answers --help,
# the steps that have a no-model mode run it, and the plot scripts draw
# the committed records.
#
# Sourced, never executed, from the Cocoa/ folder after
# `source start_cocoa.sh`:
#
#   source projects/des_y3/tests/data_vector/check_end_to_end.sh
#
# It writes only into projects/des_y3/chains/data_vector_tests/check-<date>/;
# each check writes logs/check-<n>.log there.
# ------------------------------------------------------------------------------

# sourced only: executed, the return lines would not stop it (exit does)
if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
  pfail 'SOURCE (run it with source, not bash)'
  exit 1
fi

# prologue of every installation script: load Cocoa, check its flags
if [ -z "${ROOTDIR:-}" ]; then
  source start_cocoa.sh || { pfail 'ROOTDIR'; return 1; }
fi

( source "${ROOTDIR:?}/installation_scripts/flags_check.sh" ) || return 1;

# the project this script tests; change this line to port the scripts
PROJECT_DIR="projects/des_y3"

# every path below is relative to Cocoa/
if [ ! -d "${PROJECT_DIR:?}/tests" ]; then
  pfail 'PROJECT_DIR (source this script from the Cocoa/ folder)'
  unset -v PROJECT_DIR
  return 1
fi

# unset_env_vars: forget the variables this script defines
unset_env_vars () {
  unset -v PYTHON TESTS_DIR DATA_VECTOR_DIR FIGURES_DIR CORE_DIR
  unset -v CHECK_DIR YAMLS CHECK_COUNT FAILURES SCRIPT PROBE TESTS
  unset -v LONG_CLASSES UNITS STORE_UNITS GUARD_UNITS SEED END_STATUS
}

# unset_env_funcs: forget the functions this script defines
unset_env_funcs () {
  unset -f error check unset_env_vars unset_env_funcs
}

# unset_all [STATUS]: the full cleanup; returns STATUS (default 0)
unset_all () {
  unset_env_vars
  unset_env_funcs
  # PROJECT_DIR is set before unset_env_vars first runs, so it is
  # forgotten here, at the very end
  unset -v PROJECT_DIR
  unset -f unset_all
  return "${1:-0}"
}

# error MESSAGE: fail_script_msg, then the full cleanup
error () {
  fail_script_msg "$(basename "${BASH_SOURCE[0]}")" "${1}"
  unset_all || return 1
}

# check runs one quick check and counts the result. It adds one to
# CHECK_COUNT, runs the command with a few test settings, and writes all
# of the command's output to its own log file, logs/check-N.log. When the
# command fails, check prints the log's path and adds one to FAILURES;
# the script goes on with the next check, and its last line reports the
# totals. The command runs in a subshell (a copy of the shell), so the
# settings exported for it disappear when it ends.
# Arguments: the command and its arguments, for example
#   check "${PYTHON:?}" script.py --help
check () {
  local LOG

  CHECK_COUNT=$((CHECK_COUNT + 1))

  LOG="${CHECK_DIR:?}/logs/check-${CHECK_COUNT}.log"

  if (
      export OMP_NUM_THREADS=4
      # Give BLAS and NumExpr one thread each, as in the batch job.
      # The limits must be in place before Python imports NumPy.
      export OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1
      export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

      # Pytest can initialize MPI during collection, before any test runs.
      # These direct Python calls have no mpirun to supply the Linux
      # transport options used by run_end_to_end.sh.
      if [ "$(uname -s)" = "Linux" ]; then
        unset OMPI_MCA_btl_tcp_if_include
        export OMPI_MCA_pml=ob1 OMPI_MCA_btl=vader,tcp,self
      fi

      export COBAYA_NOMPI=1
      export COCOA_TEST_YAMLS="${YAMLS:?}"
      "$@"
    ) > "${LOG:?}" 2>&1; then
    printf '  Check %s passed\n' "${CHECK_COUNT}"
  else
    echo "   CHECK ${CHECK_COUNT} FAILED: $*"
    echo "     log: ${LOG}"
    FAILURES=$((FAILURES + 1))
  fi
}

# ------------------------------------------------------------------------------
# PLACEMENT AND CHECK FOLDER ---------------------------------------------------
# ------------------------------------------------------------------------------

unset_env_vars || return 1

PYTHON="${ROOTDIR:?}/.local/bin/python"

TESTS_DIR="${PROJECT_DIR:?}/tests"

DATA_VECTOR_DIR="${TESTS_DIR:?}/data_vector"

FIGURES_DIR="${DATA_VECTOR_DIR:?}/figures"

CORE_DIR="external_modules/code/cosmolike_core"

# Each check run keeps its own logs, even within the same minute.
CHECK_DIR="${PROJECT_DIR:?}/chains/data_vector_tests/check-$(date +%m%d-%H%M)"
CHECK_COUNT=1
while [ -e "${CHECK_DIR:?}" ]; do
  CHECK_COUNT=$((CHECK_COUNT + 1))
  CHECK_DIR="${PROJECT_DIR:?}/chains/data_vector_tests/check-$(date +%m%d-%H%M)"
  CHECK_DIR="${CHECK_DIR}-${CHECK_COUNT}"
done

mkdir -p "${CHECK_DIR:?}/logs" || { error "MKDIR ${CHECK_DIR}"; return 1; }

# the checks read a copy of the baseline yamls (COCOA_TEST_YAMLS)
YAMLS="${CHECK_DIR:?}/yamls"

cp -R "${TESTS_DIR:?}/baseline_yamls" "${YAMLS:?}" \
  || { error "CP FOLDER baseline_yamls on ${YAMLS}"; return 1; }

CHECK_COUNT=0

FAILURES=0

echo "CHECK FOLDER: ${CHECK_DIR}"

# ------------------------------------------------------------------------------
# THE RUN SCRIPTS PARSE -------------------------------------------------------
# ------------------------------------------------------------------------------
# run_end_to_end.sh sources four part scripts (numerical accuracy,
# frozen regression, hybrid-emulator test, FoM convergence). bash -n
# reads a script and reports syntax errors without running any of it.

check /bin/bash -n "${CORE_DIR:?}/shared_test_units/run_joint_refinement.sh"

for SCRIPT in run_fisher_summaries.sh run_end_to_end.sh run_numerical_accuracy.sh \
    run_frozen_regression.sh run_hybrid_emulator.sh \
    run_fom_convergence.sh publish_run.sh run_uofa.sbatch; do
  check /bin/bash -n "${DATA_VECTOR_DIR:?}/${SCRIPT:?}"
done

# ------------------------------------------------------------------------------
# EVERY SCRIPT ANSWERS --help --------------------------------------------------
# ------------------------------------------------------------------------------
# --help shows that a script imports and reads its options.

for SCRIPT in fisher_region.py compare_emulator_camb.py \
    check_fom_convergence.py; do

  check "${PYTHON:?}" "${TESTS_DIR:?}/${SCRIPT:?}" \
    --help

done

for SCRIPT in test_accuracy.py test_w0wa_accuracy.py test_nonlimber.py \
    test_matter_power.py test_scale_cut_diagnostics.py \
    generate_photoz_convention_figure.py nonlimber_settings_scan.py \
    galaxy_shear_limber_scan.py nonlimber_joint_refinement.py \
    score_w0wa_broad_baseline.py \
    nonlimber_boost_scan.py nonlimber_limber_scan.py \
    accuracy_grid_scan.py plot_accuracy_grid_scans.py \
    score_w0wa_table1_post.py cost_diagnostic_table.py \
    apply_selected_settings.py; do

  check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/${SCRIPT:?}" \
    --help

done

# ------------------------------------------------------------------------------
# THE NO-MODEL MODES OF THE STEPS ----------------------------------------------
# ------------------------------------------------------------------------------

# stage 0: the baseline yamls, the unit tests, the w0wa replays
check "${PYTHON:?}" "${TESTS_DIR:?}/generate_frozen_reference.py" \
  --check-baseline-yamls \
  --report-output "${CHECK_DIR:?}/baseline_report.tsv"

UNITS="${CORE_DIR:?}/shared_test_units/tests/test_emulator_and_native.py"

STORE_UNITS="${CORE_DIR:?}/shared_test_units/tests/test_reference_and_output.py"

GUARD_UNITS="${CORE_DIR:?}/shared_test_units/tests/test_workers_and_distribution.py"

# env VAR=x COMMAND: COMMAND runs with VAR=x; -p no:cacheprovider: pytest
# writes no cache folder
check env PYTHONPATH="${PWD}/${CORE_DIR:?}:${PYTHONPATH:-}" \
  "${PYTHON:?}" -m pytest \
  -q \
  -p no:cacheprovider \
  "${CORE_DIR:?}/shared_test_units/tests/test_fisher_and_nonlimber.py" \
  "${UNITS:?}" "${STORE_UNITS:?}" "${GUARD_UNITS:?}"

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_accuracy.py" \
  --check-reference-store \
  --dry-run

for PROBE in shear 3x2pt; do

  check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_w0wa_accuracy.py" \
    --probe "${PROBE:?}" \
    --replay

done

# stage 1: the joint points and the focused draws
check "${PYTHON:?}" "${TESTS_DIR:?}/fisher_region.py" joint-points \
  --output "${CHECK_DIR:?}/joint_points"

check "${PYTHON:?}" "${TESTS_DIR:?}/fisher_region.py" dry-run \
  --output "${CHECK_DIR:?}/fisher_region"

# The archived vectors used a different bank. Check the same conditional
# LCDM draws and pins that stage 1 writes, in a private run folder.
mkdir -p "${CHECK_DIR:?}/tests" || { error "MKDIR tests"; return 1; }

cp -R "${TESTS_DIR:?}/frozen" "${TESTS_DIR:?}/fisher_reference" \
  "${TESTS_DIR:?}/manifest_sha256.json" "${CHECK_DIR:?}/tests/" \
  || { error "CP CHECK INPUTS"; return 1; }

check env COCOA_TEST_RUN="${CHECK_DIR:?}" \
  "${PYTHON:?}" "${TESTS_DIR:?}/fisher_region.py" draw \
  --tables nmodels \
  --install

check env COCOA_TEST_RUN="${CHECK_DIR:?}" \
  "${PYTHON:?}" "${TESTS_DIR:?}/generate_frozen_reference.py" \
  --replay-focused-draws example2

# stage 2: the unit tests of the scan reports, the Limber decision and the
# bias-cap comparison; the bias study's points and configurations
TESTS="scan_reference_stability or scan_postprocessing_fallback"
TESTS="${TESTS} or selected_settings_report or bias_compare_caps"
TESTS="${TESTS} or bias_cap_figures"

check "${PYTHON:?}" -m pytest \
  -q \
  -p no:cacheprovider \
  "${DATA_VECTOR_DIR:?}/test_nonlimber.py" \
  -k "${TESTS:?}"

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_nonlimber.py" \
  --bias-study points \
  --output "${CHECK_DIR:?}/bias_points" \
  --seed-published

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_nonlimber.py" \
  --bias-study preflight \
  --output "${CHECK_DIR:?}/bias_preflight"

# stages 3 and 4: pytest finds the tests (--collect-only runs none)
LONG_CLASSES="not TestNativeIntegrationAccuracy"
LONG_CLASSES="${LONG_CLASSES} and not focused_native_accuracy"
LONG_CLASSES="${LONG_CLASSES} and not nmodels and not e5"
LONG_CLASSES="${LONG_CLASSES} and not TestCfastptVsFastptSweep"

check "${PYTHON:?}" -m pytest \
  --collect-only \
  --mpi-classes \
  -q \
  "${DATA_VECTOR_DIR:?}" \
  -k "${LONG_CLASSES:?}"

check "${PYTHON:?}" -m pytest \
  --collect-only \
  --mpi-fastpt \
  -q \
  "${DATA_VECTOR_DIR:?}/test_matter_power.py::TestCfastptVsFastptSweep" \
  --install-records

check "${PYTHON:?}" -m pytest \
  --collect-only \
  --mpi-fastpt \
  -q \
  "${DATA_VECTOR_DIR:?}/test_matter_power.py::TestCfastptVsFastptSweep" \
  --high=1 \
  --install-records

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_matter_power.py" \
  --ee2-benchmark "${CHECK_DIR:?}/ee2" \
  --dry-run

check "${PYTHON:?}" -m pytest \
  --collect-only \
  -q \
  "${DATA_VECTOR_DIR:?}/test_accuracy.py" \
  -k nmodels

# Stage 4 has not produced scores in this input check. Exercise the setup
# at the first saved seed. The full runner selects the largest measured row.
check "${PYTHON:?}" -m pytest -q -p no:cacheprovider \
  "${DATA_VECTOR_DIR:?}/test_run_records.py"

check env COCOA_TEST_RUN="${CHECK_DIR:?}" \
  "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_accuracy.py" diagnose \
  --seed 137 \
  --native-selection "${FIGURES_DIR:?}/native_integration_selection.txt" \
  --dry-run

# stage 6: the unit test of the postprocessing choice, the w0wa setup
TESTS="cosmolike_post_choice or ladder_postprocessing_fallback"

check "${PYTHON:?}" -m pytest \
  -q \
  -p no:cacheprovider \
  "${DATA_VECTOR_DIR:?}/test_w0wa_accuracy.py" \
  -k "${TESTS:?}"

for PROBE in shear 3x2pt; do

  check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_w0wa_accuracy.py" \
    --probe "${PROBE:?}" \
    --dry-run

done

# ------------------------------------------------------------------------------
# THE FIGURES FROM THE COMMITTED RECORDS ---------------------------------------
# ------------------------------------------------------------------------------

check "${PYTHON:?}" "${CORE_DIR:?}/shared_test_units/plot_accuracy_and_points.py" \
  "${FIGURES_DIR:?}/fastpt_grid_comparison.json" \
  "${CHECK_DIR:?}/fastpt_grid_comparison.png"

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/plot_lcdm_w0wa_space.py" \
  --lcdm-points "${CHECK_DIR:?}/tests/nmodels_focused_example2.npz" \
  --output "${CHECK_DIR:?}/lcdm_w0wa_space.png"

# This figure needs both stage 6 records. A partial pair must fail.
if [ -d "${DATA_VECTOR_DIR:?}/w0wa_accuracy" ]; then
  check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/plot_cosmolike_postprocessing.py" \
    --output "${CHECK_DIR:?}/cosmolike_post"
else
  echo "   Postprocessing plot pending the first stage 6 records"
  check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/plot_cosmolike_postprocessing.py" \
    --help
fi

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------

printf 'Checks    %s checked, %s passed, %s failed\n' "${CHECK_COUNT}" \
  "$((CHECK_COUNT - FAILURES))" "${FAILURES}"

END_STATUS=0

if [ "${FAILURES}" != 0 ]; then
  END_STATUS=1
fi

# The status of the last command is the status of the sourced script:
# unset_all forgets everything defined here and returns END_STATUS.
unset_all "${END_STATUS}"
