#!/bin/bash
# ------------------------------------------------------------------------------
# run_frozen_regression.sh: the frozen-regression and likelihood checks
# of the des_y3 end-to-end test run (README section "Regression against
# a frozen snapshot"). It asks whether the real DES data vectors still
# match the frozen snapshot, and draws the photo-z, scale-cut,
# HMCode2020 against EE2 and FAST-PT figures. It reads the working
# copies, so in a full run it follows the numerical accuracy selections.
# Its stages:
#   3  fiducial checks: pytest, FAST-PT, photo-z, HMCode2020 against EE2
#   9  the FAST-PT figure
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

# the scripts the steps of this part run
POWER="${DATA_VECTOR_DIR:?}/test_matter_power.py"

# ------------------------------------------------------------------------------
# STAGE 3: FIDUCIAL CHECKS -----------------------------------------------------
# ------------------------------------------------------------------------------
# The checks at the fiducial point (pytest, FAST-PT, photo-z, scale cuts,
# HMCode2020 against EE2); records and figures go to the run's figures/.

# the pytest classes of the later stages are left out here
LONG_CLASSES="not TestNativeIntegrationAccuracy"
LONG_CLASSES="${LONG_CLASSES} and not focused_native_accuracy"
LONG_CLASSES="${LONG_CLASSES} and not nmodels and not e5"
LONG_CLASSES="${LONG_CLASSES} and not TestCfastptVsFastptSweep"

if begin_stage 3 "fiducial checks"; then

  STEP_THREADS="${THREADS:?}"

  run_step fiducial_pytest "${RANKS:?}" -m pytest \
    --mpi-classes \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}" \
    -k "${LONG_CLASSES:?}" \
    --install-records || warning "TEST FAILED: fiducial_pytest"

  # Either sweep updates the record behind the same figure on resume.
  if step_done plot_fastpt && { ! step_done fastpt_default || ! step_done fastpt_high; }; then
    echo "plot_fastpt 0" >> "${PROGRESS:?}" || { error "WRITE ${PROGRESS}"; return 1; }
  fi

  # the default-settings FAST-PT sweep shares its point comparisons across ranks
  run_step fastpt_default "${RANKS:?}" -m pytest \
    --mpi-fastpt \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}/test_matter_power.py::TestCfastptVsFastptSweep" \
    --install-records || warning "TEST FAILED: fastpt_default"

  # the FAST-PT comparison again at raised CAMB and CosmoLike settings
  run_step fastpt_high "${RANKS:?}" -m pytest \
    --mpi-fastpt \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}/test_matter_power.py::TestCfastptVsFastptSweep" \
    --high=1 \
    --install-records || warning "TEST FAILED: fastpt_high"

  # the photo-z figures and the shear responses at the frozen fiducial
  run_step photoz_figures 1 \
    "${DATA_VECTOR_DIR:?}/generate_photoz_convention_figure.py" \
    --output-dir "${RUN_FIGURES_DIR:?}" || warning "TEST FAILED: photoz_figures"

  run_step scale_cut_figure 1 \
    "${DATA_VECTOR_DIR:?}/test_scale_cut_diagnostics.py" \
    --plot "${RUN_FIGURES_DIR:?}/scale_cut_responses.png" \
    || warning "TEST FAILED: scale_cut_figure"

  # the HMCode2020 against EE2 figure, from the tables of fiducial_pytest
  run_step nonlinear_figure 1 "${POWER:?}" \
    --redraw "${RUN_FIGURES_DIR:?}" || warning "TEST FAILED: nonlinear_figure"

  # the EE2 modification benchmark against the unmodified EE2 code (boost
  # timing up to eight threads within this rank's CPU allocation)
  run_step ee2_benchmark \
    1 "${POWER:?}" \
    --ee2-benchmark "${RUN_DIR:?}/ee2_modifications" \
    --install || warning "TEST FAILED: ee2_benchmark"

fi

# ------------------------------------------------------------------------------
# STAGE 9: PLOTS ---------------------------------------------------------------
# ------------------------------------------------------------------------------
# The FAST-PT figure, drawn from the record of stage 3.

if begin_stage 9 "plots"; then

  STEP_THREADS="${THREADS:?}"

  # the FAST-PT figure, drawn from its record
  run_step plot_fastpt 1 \
    "${CORE_DIR:?}/shared_test_units/plot_fastpt_sweep.py" \
    "${RUN_FIGURES_DIR:?}/fastpt_grid_comparison.json" \
    "${RUN_FIGURES_DIR:?}/fastpt_grid_comparison.png" \
    || warning "TEST FAILED: plot_fastpt"

fi

# ------------------------------------------------------------------------------
# END OF THIS PART -------------------------------------------------------------
# ------------------------------------------------------------------------------
# Forget the variables of this part; the shared ones belong to
# run_end_to_end.sh, which forgets them at its end.
unset -v POWER LONG_CLASSES
