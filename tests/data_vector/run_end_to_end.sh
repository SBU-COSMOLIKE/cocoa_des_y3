#!/bin/bash
# ------------------------------------------------------------------------------
# The des_y3 end-to-end test run: every step of tests/data_vector/README.md,
# in order, with committed scripts only.
#
# Launch it from the activated Cocoa/ folder (source start_cocoa.sh first):
#
#   bash projects/des_y3/tests/data_vector/run_end_to_end.sh          # local
#   sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch          # SLURM
#
# run_uofa.sbatch only maps the SLURM allocation to COCOA_RANKS and
# COCOA_THREADS and calls this script with its own arguments, so a SLURM
# run and a local run execute the same steps.
#
# Options:
#   --dry-run          build no model; check every step (see below)
#   --resume DIR       continue the run in the run folder DIR: run only the
#                      steps without a successful marker, in order
#   --from-step NAME   with --resume: rerun the step NAME even when it
#                      succeeded; every step before it must have a marker
#   --recompute-references
#                      compute every stored reference again (the steps
#                      that read the reference store, see below), rewrite
#                      its entries, and rerun the stages behind a receipt
#                      (cost diagnostic, bias study, FoM screens) and the
#                      w0wa preflight and retime. With --resume it acts
#                      only on the steps that still run (no successful
#                      marker): a full recompute needs a new run folder
#
# Environment (all optional):
#   COCOA_RANKS     MPI ranks of the steps that scale (default 2)
#   COCOA_THREADS   OpenMP threads per rank of those steps (default 5)
#   COCOA_NATIVE_RANKS  MPI ranks of the native scan, which runs at eight
#                   threads per rank (default COCOA_RANKS; at least 2:
#                   the scan's MPI mode needs a coordinating rank)
#   COCOA_RUN_NAME  name of a new run folder (default local-<date>-<pid>;
#                   run_uofa.sbatch passes the SLURM job ID)
#   LAST_STAGE      last stage to run (default 10)
#   DRY_RUN=1       the same as --dry-run
#   RECOMPUTE_FISHER_SUMMARIES=1  recompute the N-models and E5 Fisher
#                   summaries (hours) before the draws; default: the
#                   committed summaries
#   RECOMPUTE_REFERENCES=1  the same as --recompute-references (all or
#                   nothing); a SLURM user sets it at submission:
#                     RECOMPUTE_REFERENCES=1 sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch
#
# Stages (a record "installed" or "published" below goes into the run's
# copy of tests/, RUN/tests/; see "Published files"):
#   0  checks: the baseline yamls of the tests (tests/baseline_yamls/:
#      a missing copy or class option stops the run; the settings in
#      which a user's example differs from its copy are reported only, in
#      baseline_report.tsv), the unit tests of the focused draw, of the
#      reference store and of the interpreter guard, the w0wa bank
#      replays, the reference-store agreement check
#   1  samples: the focused redraws (E5 and N-models) and their pins
#   2  selections: the MCMC defaults on the 25 focused points (the
#      non-Limber cap and tolerances, reporting the cap-600 against
#      cap-800 reference stability, then the native integration setting of
#      cosmic shear and of 3x2pt), each written into the working
#      copies (RUN/yamls/) before the next one runs; then the
#      postprocessing settings at the broad points: the native scan
#      (records installed into tests/data_vector/figures/) and the
#      non-Limber settings scan (record installed into tests/data_vector/);
#      des_y3 only: the Limber galaxy-galaxy lensing check
#      (galaxy_shear_limber_scan.py, record in the run's copy of
#      tests/data_vector/figures/, published by publish --kind run)
#   3  fiducial checks: pytest of tests/data_vector without the long
#      classes, at the settings of the working copies
#   4  the N-random-models check and its figure (Figure 8), after the
#      refined vectors of the frozen state (broad and focused) are
#      recomputed at the working-copy settings; its broad scores are the
#      archived distances the cost diagnostic checks
#   5  accuracy checks: the complete-model cost diagnostic (installed
#      into figures/accuracy_diagnostic/ with its receipt); it runs only
#      when the published receipt differs from today's computation
#   6  LCDM vs w0wa per probe: --preflight and --retime when their
#      receipts no longer match the computation, then --run; the selected
#      MCMC controls are written into the working copies of the w0wa
#      examples; then the
#      CosmoLike postprocessing scan on the broad w0wa
#      points (the native integration grid, CAMB at the MCMC setting; it
#      reports a setting in both modes and installs its records into
#      w0wa_accuracy/<probe>/); then the LCDM baseline on the broad w0wa
#      points (the working copy holds the selection)
#   7  the quadratic-bias engine study: FKEM against SVD with free
#      quadratic biases at the study cap 225, the MCMC cap and the
#      non-Limber scan's caps 600 and 800 (installed into
#      figures/nonlimber_bias225/ with its receipt); it runs only when
#      the published receipt differs from today's computation
#   8  E5: EMUL2 versus CAMB, cosmic shear and 3x2pt (text records
#      published into figures/e5_<probe>/)
#   9  FoM convergence screens (text records published into
#      tests/fisher_reference/forecast_<probe>/ with their receipt); a
#      screen runs only when its published receipt differs from today's
#      computation; the contour calibrations that define the E5 Fisher
#      region are not a step: RECOMPUTE_FISHER_SUMMARIES=1 recomputes
#      that region in stage 1
#   10 the plot scripts on the new records
#
# Working copies. The run computes with copies of the baseline yamls of
# the tests (tests/baseline_yamls/), made in its run folder before the
# first stage: RUN/yamls/. COCOA_TEST_YAMLS names that folder, and every
# test script reads its example yamls from it
# (shared_test_units/baseline_yamls.py yaml_path). No yaml of the
# repository is written. A --resume reuses the working copies of its run
# folder.
#
# Published files. The run writes no file of the repository. Before the
# first stage it copies into RUN/tests/ (the layout of tests/) every
# published file or folder a step writes: frozen/ with manifest_sha256.json,
# fisher_reference/ (the focused draws, their pins, the benchmark yamls
# the selections update, the FoM screens), nmodels_focused_example2.npz,
# data_vector/figures/, data_vector/w0wa_accuracy/ and
# data_vector/nonlimber_settings_scan.txt. COCOA_TEST_RUN names the run
# folder: every test script reads such a file from the run's copy when it
# exists and from tests/ otherwise (baseline_yamls.test_input), and new
# reference-store entries go into RUN/tests/data_vector/references/ (the
# committed store is read second). The end of the run checks that git
# status under tests/ did not change, and prints the developer's command
# that publishes the run: fisher_region.py publish --kind run --run RUN
# copies the run's store entries into the committed store and every new
# or changed file of RUN/tests/ into tests/, listing each file; it refuses
# the files while a working copy or a benchmark copy differs from the
# committed yaml (edit those in a reviewed commit first). A --resume reuses
# RUN/tests/.
#
# Selections. No person chooses a setting: each selection applies its
# fixed rule and writes its choice into the working copies
# (apply_selected_settings.py apply_working; the w0wa selection writes
# RUN/yamls/mcmc/EXAMPLE_MCMC3.yaml and EXAMPLE_MCMC4.yaml), so a later
# step computes with it: the native selection at the non-Limber choice,
# the postprocessing scans and stages 3-9 at the MCMC choices. Every
# working-copy change is logged in RUN/working_changes.tsv. At the end the
# run writes RUN/recommended_settings.tsv, the settings in which the
# working copies differ from the baseline yamls (apply_selected_settings.py
# --compare-yamls), and prints the command that applies it to the
# project yamls (apply_selected_settings.py --from-report, the user's
# step: the class yaml of a key an example leaves to it, else the
# example; it never writes a baseline yaml). A developer who accepts the
# choices for the tests edits tests/baseline_yamls/ in a reviewed commit.
# Postprocessing settings are not yaml defaults: their records are
# installed where the README and the cost diagnostic read them, in the
# run's copy (RUN/tests/). So are the records that set no default: the
# samples and their pins (stage 1), the refined N-models vectors and
# scores (stage 4), the cost diagnostic, the w0wa preflight receipts and
# timings, the bias study, E5, the FoM screens, the figure of
# plot_lcdm_w0wa_space.py and the reference store. A run folder of the
# former apply mode (apply_mode yes), or one without working copies,
# cannot be resumed. The script never commits.
#
# Reference store. The refined reference vectors (the w0wa high and finer
# references, the two references of the w0wa CosmoLike postprocessing
# scan, the level-7 references of the focused native selection, the
# finer reference of the native scan, the reference rows of the
# non-Limber scans and the finer grids of the cost diagnostic) are kept in
# tests/data_vector/references/ (Git LFS; shared_test_units/
# reference_store.py). A step reuses an entry whose key matches (the
# likelihood, the full resolved setting, the points and the computation
# identity: the source files of the computation and the model physics)
# and computes the others, which go into the run's own store
# (RUN/tests/data_vector/references/, read before the committed one). The
# record of each step lists every
# entry it used. Stage 0 recomputes one stored row and checks that it
# agrees with the store to recorded noise, far below every limit.
#
# The key detects changed code, data, settings and samples by itself;
# --recompute-references (RECOMPUTE_REFERENCES=1) is for a change it
# cannot see, for example a rebuild with another compiler. summary.txt
# records the choice of every invocation.
#
# Receipts. The cost diagnostic (stage 4), the quadratic-bias study
# (stage 7) and the FoM screens (stage 9) publish a receipt with their
# records: the digests of the computation identity, the resolved
# numerical settings, the points or Fisher definitions and their
# published inputs. A stage whose receipt equals today's is not run
# (unless --recompute-references); otherwise its steps follow the
# markers as every other step.
#
# What stops the run: a failing step of stages 0 and 1, or a failing
# report or record writer (kind "apply"). A failing test step is recorded
# and the run goes on. A writer whose input step failed is skipped (it
# runs on --resume once that step succeeds).
#
# Records of a run (projects/des_y3/chains/mpi_accuracy/<run>/):
#   summary.txt       one line per executed step: stage, step, status,
#                     seconds; one comment line per invocation with the
#                     recompute-references mode
#   logs/<step>.log   the output of each step (appended on a rerun)
#   markers/<step>    the completion marker: step, status, end time,
#                     sequence number, git revisions of the project and of
#                     cosmolike_core (+dirty when they hold changes)
#   yamls/            the working copies of the baseline yamls
#   working_changes.tsv  file, block, key, old, new, selection: every
#                     change a selection made in the working copies
#   recommended_settings.tsv  example, block, key, baseline, recommended,
#                     selection: the working copies against the baseline
#                     yamls, written at the end of the run
#   baseline_report.tsv  example, block, key, example value, baseline
#                     value: the settings in which a user's example
#                     differs from the baseline yaml the tests use
#   apply_mode        no: a folder of the former apply mode says yes
#
# Resume. A step reruns when it has no marker, when its marker holds a
# non-zero status, or when a step it depends on finished after it. A step
# of stages 0-1 depends on every earlier step of stages 0-1; every other
# step depends on all steps of stages 0-1, on the steps it names with
# "needs" (the steps whose output it reads, and the yaml writers before
# it when it reads a yaml they change) and, after stage 2's default
# writers, on those three writers. The w0wa preflight and retime steps
# also rerun when their receipts no longer match the computation. A
# rerun step whose output folder exists finds the old folder renamed to
# <folder>.attempt-<n>.
#
# The dry run builds no model and writes only its own new run folder. It
# walks every step in order, prints its command (and, with --resume,
# whether the step would run), checks that its script and its input
# files exist (or that an earlier step writes them), runs each script's
# own option check, and runs every cheap path for real: the unit tests,
# the bank replays, the N-models draw with its pins, the figures from the
# committed records, the record installers and the yaml writer on copies,
# with synthetic records. It ends with the number of failures; a check
# that reads committed records which a step of the run rewrites is
# listed as "records out of date" instead.
#
# mpirun binding: Linux keeps each rank on its own cores (--bind-to core
# --map-by numa:pe=T); macOS has no such binding (--bind-to none).
# Project lock: the folder projects/des_y3/chains/.uofa_project_test.lock
# (atomic mkdir); owner.txt in it names the host, process and run. A
# lock of a process that no longer runs on this host is removed; a lock
# of another host is removed by hand after checking that its job ended.
# ------------------------------------------------------------------------------
set -euo pipefail

# ---- options and placement ----------------------------------------------------

usage="Usage: run_end_to_end.sh [--dry-run] [--resume RUN_FOLDER [--from-step NAME]] [--recompute-references]"
dry_run="${DRY_RUN:-0}"
resume=""
from_step=""
# the option of every step that reads the reference store: empty, or
# --recompute-references (one word, so the unquoted expansion below gives
# zero or one word)
recompute_option=""
case "${RECOMPUTE_REFERENCES:-0}" in
  0) ;;
  1) recompute_option="--recompute-references" ;;
  *)
    echo "RECOMPUTE_REFERENCES=${RECOMPUTE_REFERENCES} is not 0 or 1" >&2
    exit 2
    ;;
esac
# The run never writes a yaml: the selections only report. A variable of
# the former apply mode stops the run, so a submission that expects its
# yamls written learns at once that they are not.
if [ -n "${APPLY_SELECTED_SETTINGS:-}" ] && [ "${APPLY_SELECTED_SETTINGS}" != 0 ]; then
  echo "APPLY_SELECTED_SETTINGS is not an option: the run writes no yaml; apply its" >&2
  echo "recommended_settings.tsv with apply_selected_settings.py --from-report" >&2
  exit 2
fi
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)
      dry_run=1
      shift
      ;;
    --resume)
      resume="${2:?$usage}"
      shift 2
      ;;
    --from-step)
      from_step="${2:?$usage}"
      shift 2
      ;;
    --recompute-references)
      recompute_option="--recompute-references"
      shift
      ;;
    *)
      echo "$usage" >&2
      exit 2
      ;;
  esac
done
if [ -n "$from_step" ] && [ -z "$resume" ]; then
  echo "--from-step needs --resume RUN_FOLDER" >&2
  exit 2
fi

if [ ! -f projects/des_y3/tests/data_vector/run_end_to_end.sh ]; then
  echo "Run this script from the Cocoa/ folder" >&2
  exit 2
fi
: "${ROOTDIR:?Source start_cocoa.sh first}"
: "${CONDA_PREFIX:?Activate the Cocoa Conda environment first}"
test -x "$CONDA_PREFIX/bin/mpirun"
# Python runs from the .local virtual environment that start_cocoa.sh
# activates: its interpreter finds Cobaya and the packages Cocoa
# installs. mpirun stays the one of the Conda environment.
python="${ROOTDIR:?}/.local/bin/python"
test -x "$python"
ranks="${COCOA_RANKS:-2}"
threads="${COCOA_THREADS:-5}"
native_ranks="${COCOA_NATIVE_RANKS:-$ranks}"
# the native scan's MPI mode needs at least two ranks (one coordinates)
if [ "$native_ranks" -lt 2 ]; then
  echo "COCOA_NATIVE_RANKS=$native_ranks raised to 2: the native scan needs two MPI ranks"
  native_ranks=2
fi
run_name="${COCOA_RUN_NAME:-local-$(date +%Y%m%d-%H%M%S)-$$}"
last_stage="${LAST_STAGE:-10}"

T="projects/des_y3/tests"
D="$T/data_vector"
F="$D/figures"
core_dir="external_modules/code/cosmolike_core"

# ---- run folder and project lock ----------------------------------------------

# A new run gets a new folder; --resume continues an existing one. A dry
# run always writes its own new folder and reads the markers of --resume.
output_root="$PWD/projects/des_y3/chains/mpi_accuracy"
mkdir -p "$output_root"
if [ -n "$resume" ]; then
  if [ ! -d "$resume/markers" ]; then
    echo "$resume is not a run folder of this script (no markers/)" >&2
    exit 2
  fi
  resume="$(cd "$resume" && pwd)"
fi
if [ "$dry_run" = 1 ]; then
  run_dir="$output_root/dryrun-$(date +%Y%m%d-%H%M%S)-$$"
  mkdir "$run_dir" "$run_dir/logs" "$run_dir/markers"
elif [ -n "$resume" ]; then
  run_dir="$resume"
  run_name="$(basename "$run_dir")"
else
  run_dir="$output_root/$run_name"
  mkdir "$run_dir" "$run_dir/logs" "$run_dir/markers"
fi
marker_dir="$run_dir/markers"
if [ -n "$resume" ]; then
  marker_dir="$resume/markers"
fi
summary="$run_dir/summary.txt"
if [ ! -f "$summary" ]; then
  printf 'stage\tstep\tstatus\tseconds\n' > "$summary"
fi
# one line per invocation: whether it recomputes the stored references
recompute_text="no"
if [ -n "$recompute_option" ]; then
  recompute_text="yes"
fi
# the settings in which the working copies end up differing from the
# baseline yamls (written at the end), and the log of every working-copy
# change
settings_log="$run_dir/recommended_settings.tsv"
working_log="$run_dir/working_changes.tsv"
if [ -n "$resume" ]; then
  # a folder without apply_mode, or with "yes", comes from the former
  # apply mode, whose later steps read yamls it wrote
  resumed_mode="yes"
  if [ -f "$resume/apply_mode" ]; then
    resumed_mode="$(cat "$resume/apply_mode")"
  fi
  if [ "$resumed_mode" != "no" ]; then
    echo "$resume was started in the former apply mode; start a new run" >&2
    exit 2
  fi
fi
# The working copies: made once per run folder, reused by --resume, read
# by every test script through COCOA_TEST_YAMLS
yamls="$run_dir/yamls"
if [ "$dry_run" = 1 ] && [ -n "$resume" ] && [ -d "$resume/yamls" ]; then
  # a dry run of --resume reads the run's working copies (it writes only
  # its own folder)
  yamls="$resume/yamls"
elif [ "$dry_run" != 1 ] && [ -n "$resume" ] && [ ! -d "$yamls" ]; then
  echo "$resume has no working copies (yamls/); start a new run" >&2
  exit 2
fi
if [ ! -d "$yamls" ]; then
  cp -R "$T/baseline_yamls" "$yamls"
fi
export COCOA_TEST_YAMLS="$yamls"
# The run's copies of the published files (see Published files below):
# made once per run folder, reused by --resume; COCOA_TEST_RUN makes every
# test script read and write them (baseline_yamls.test_input) and send
# new reference-store entries into RT/data_vector/references/
RT="$run_dir/tests"
if [ "$dry_run" = 1 ]; then
  # a dry run reads the committed files (it writes only its own folder
  # and runs no step): no copy, and COCOA_TEST_RUN stays unset
  RT="$PWD/$T"
elif [ -n "$resume" ] && [ ! -d "$RT" ]; then
  echo "$resume has no copies of the published files (tests/); start a new run" >&2
  exit 2
elif [ ! -d "$RT" ]; then
  # the state of tests/ before the run, to show at the end that the run
  # changed nothing there
  git -C "$T" status --porcelain -- . > "$run_dir/tests_status_before.txt"
  mkdir -p "$RT/data_vector"
  for item in frozen manifest_sha256.json fisher_reference nmodels_focused_example2.npz \
      data_vector/figures data_vector/w0wa_accuracy data_vector/nonlimber_settings_scan.txt; do
    if [ -e "$T/$item" ]; then
      cp -R "$T/$item" "$RT/$item"
    fi
  done
fi
if [ "$dry_run" != 1 ]; then
  export COCOA_TEST_RUN="$run_dir"
fi
RD="$RT/data_vector"
RF="$RD/figures"
# the folder of every w0wa record of the run (receipts, timings, --run,
# the postprocessing scan): the run's copy of the published folder
w0wa_out="$RD/w0wa_accuracy"
printf 'no\n' > "$run_dir/apply_mode"
printf '# %s recompute-references: %s\n' \
  "$(date +%Y-%m-%dT%H:%M:%S)" "$recompute_text" >> "$summary"
echo "Run folder: $run_dir (working copies of the yamls: $yamls)"

# The tests write project files, so one run per project at a time. mkdir
# is atomic: a second run finds the folder and stops. The dry run writes
# only its run folder and takes no lock.
lock_dir="$PWD/projects/des_y3/chains/.uofa_project_test.lock"
host="$(uname -n)"
take_lock() {
  if mkdir "$lock_dir" 2>/dev/null; then
    printf 'host %s\npid %s\nrun %s\nstarted %s\n' "$host" "$$" "$run_name" \
      "$(date +%Y-%m-%dT%H:%M:%S)" > "$lock_dir/owner.txt"
    return 0
  fi
  return 1
}
if [ "$dry_run" != 1 ]; then
  if ! take_lock; then
    owner_host="$(awk '$1 == "host" { print $2 }' "$lock_dir/owner.txt" 2>/dev/null || true)"
    owner_pid="$(awk '$1 == "pid" { print $2 }' "$lock_dir/owner.txt" 2>/dev/null || true)"
    # a lock of this host whose process is gone is stale (kill -0 only
    # tests that the process exists)
    if [ "$owner_host" = "$host" ] && [ -n "$owner_pid" ] \
        && ! kill -0 "$owner_pid" 2>/dev/null; then
      echo "Removing the stale lock of process $owner_pid on $host"
      rm -rf "$lock_dir"
    fi
    if ! take_lock; then
      echo "Another run of this project holds $lock_dir:" >&2
      cat "$lock_dir/owner.txt" >&2 || true
      echo "Remove the folder by hand only after checking that its run ended." >&2
      exit 2
    fi
  fi
  trap 'rm -rf "$lock_dir"' EXIT
  # bash runs no EXIT trap on an untrapped TERM or INT (a SLURM time
  # limit, a kill): release the lock there too
  trap 'rm -rf "$lock_dir"; exit 143' TERM
  trap 'rm -rf "$lock_dir"; exit 130' INT
fi

# ---- threads and MPI ----------------------------------------------------------

# PYTHONPATH stays as start_cocoa.sh sets it (set -u needs a value)
export PYTHONPATH="${PYTHONPATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export COBAYA_NOMPI=1 OMP_DYNAMIC=FALSE OMP_PLACES=cores
export OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
unset OMPI_MCA_btl_tcp_if_include
system="$(uname -s)"
if [ "$system" = "Darwin" ]; then
  export OMP_PROC_BIND=disabled
else
  export OMP_PROC_BIND=close
fi

# use_threads N: N OpenMP threads per process for the next steps.
use_threads() {
  export OMP_NUM_THREADS="$1" OMP_THREAD_LIMIT="$1" COCOA_TEST_OMP_THREADS="$1"
}

# at_most N: the smaller of N and the scaling rank count.
at_most() {
  if [ "$1" -lt "$ranks" ]; then
    echo "$1"
  else
    echo "$ranks"
  fi
}

# set_launcher R: the mpirun command of R ranks in the array launcher.
set_launcher() {
  launcher=("$CONDA_PREFIX/bin/mpirun" -n "$1" --oversubscribe)
  if [ "$system" = "Darwin" ]; then
    launcher=("${launcher[@]}" --bind-to none)
  else
    launcher=("${launcher[@]}" --mca pml ob1 --mca btl vader,tcp,self
      --mca mpi_yield_when_idle 1 --bind-to core --map-by "numa:pe=${OMP_NUM_THREADS}")
  fi
  launcher=("${launcher[@]}"
    -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR
    -x COBAYA_NOMPI -x COCOA_TEST_OMP_THREADS -x OMP_NUM_THREADS
    -x OMP_THREAD_LIMIT -x OMP_DYNAMIC -x OMP_PROC_BIND -x OMP_PLACES
    -x OPENBLAS_NUM_THREADS -x OPENBLAS_DEFAULT_NUM_THREADS
    -x MKL_NUM_THREADS -x VECLIB_MAXIMUM_THREADS -x BLIS_NUM_THREADS
    -x NUMEXPR_NUM_THREADS -x TF_NUM_INTRAOP_THREADS -x TF_NUM_INTEROP_THREADS
    -x COCOA_TEST_YAMLS -x COCOA_TEST_RUN)
}

# run_mpi R SCRIPT ARGS...: the script under mpi4py on R ranks.
run_mpi() {
  set_launcher "$1"
  shift
  "${launcher[@]}" "$python" -m mpi4py "$@"
}

# ---- markers ------------------------------------------------------------------

# marker_get STEP KEY: a value of the step's marker (empty when absent).
marker_get() {
  if [ -f "$marker_dir/$1" ]; then
    awk -v key="$2" '$1 == key { print $2; exit }' "$marker_dir/$1"
  fi
}

# revision DIR: the git commit of DIR, with +dirty when files changed.
revision() {
  local commit
  commit="$(git -C "$1" rev-parse HEAD 2>/dev/null || echo unknown)"
  if [ "$commit" != "unknown" ] && ! git -C "$1" diff --quiet HEAD 2>/dev/null; then
    commit="$commit+dirty"
  fi
  echo "$commit"
}

# write_marker STEP STATUS: the next sequence number, then the marker.
write_marker() {
  local sequence=0
  if [ -f "$marker_dir/sequence" ]; then
    sequence="$(cat "$marker_dir/sequence")"
  fi
  sequence=$((sequence + 1))
  echo "$sequence" > "$marker_dir/sequence"
  printf 'step %s\nstatus %s\nend %s\nsequence %s\nproject %s\ncore %s\n' \
    "$1" "$2" "$(date +%Y-%m-%dT%H:%M:%S)" "$sequence" \
    "$(revision projects/des_y3)" "$(revision "$core_dir")" > "$marker_dir/$1"
}

# ---- steps, inputs and dry-run checks -----------------------------------------

stage_number=0
failures=0
produced=""
setup_steps=""
step_needs=""
step_fresh=""
step_force=""
standing_needs=""
reached_from=0
reason=""

# begin_stage N TITLE: true when stage N is at most LAST_STAGE.
begin_stage() {
  stage_number="$1"
  if [ "$1" -gt "$last_stage" ]; then
    echo "== stage $1: $2 (after LAST_STAGE, skipped)"
    return 1
  fi
  echo "== stage $1: $2"
  return 0
}

# needs STEP...: the next run_step reads the output of these steps.
needs() {
  step_needs="$*"
}

# fresh FOLDER...: the next run_step writes these new folders; a rerun
# renames an existing one to <folder>.attempt-<n> first.
fresh() {
  step_fresh="$*"
}

# force REASON: the next run_step runs even when its marker says done
# (for example a receipt that no longer matches the computation). Steps
# before --from-step still follow --from-step.
force() {
  step_force="$*"
}

# writes STEP FILE...: the step writes these files (dry-run notes).
writes() {
  local step="$1"
  shift
  local path
  for path in "$@"; do
    produced="$produced$path=$step
"
  done
}

# inputs FILE...: every file must exist, or an earlier step writes it.
inputs() {
  local path writer
  for path in "$@"; do
    if [ -e "$path" ]; then
      continue
    fi
    writer="$(printf '%s' "$produced" | awk -F'=' -v p="$path" '$1 == p { print $2; exit }')"
    if [ -n "$writer" ]; then
      echo "   input $path: written by step $writer"
    elif [ "$dry_run" = 1 ]; then
      echo "   MISSING input $path"
      failures=$((failures + 1))
    else
      echo "Missing input $path" >&2
      exit 2
    fi
  done
}

# check [--records STEP] [--expect TEXT] COMMAND...: dry run only; the
# command must exit with status 0 and, with --expect, print TEXT. Its
# output goes to logs/check-<n>.log. --records STEP marks a check that
# reads committed records which step STEP of the run rewrites: its
# failure is listed as "records out of date", not as a failure (the
# records of the committed state before a run can predate the samples of
# stage 1).
check_count=0
out_of_date=0
check() {
  local records="" expect=""
  if [ "$1" = "--records" ]; then
    records="$2"
    shift 2
  fi
  if [ "$1" = "--expect" ]; then
    expect="$2"
    shift 2
  fi
  if [ "$dry_run" != 1 ]; then
    return 0
  fi
  check_count=$((check_count + 1))
  local log="$run_dir/logs/check-$check_count.log"
  local status
  set +e
  "$@" > "$log" 2>&1
  status=$?
  set -e
  if [ "$status" = 0 ] && [ -n "$expect" ] && ! grep -q -F -e "$expect" "$log"; then
    status="no '$expect' in the output"
  fi
  if [ "$status" = 0 ]; then
    echo "   check $check_count ok: $*"
  elif [ -n "$records" ]; then
    echo "   check $check_count: records out of date (status $status; step $records"
    echo "     rewrites them): $*"
    echo "     log: $log"
    tail -n 2 "$log" | sed 's/^/     | /'
    out_of_date=$((out_of_date + 1))
  else
    echo "   CHECK $check_count FAILED (status $status): $*"
    echo "     log: $log"
    tail -n 5 "$log" | sed 's/^/     | /'
    failures=$((failures + 1))
  fi
}

# must_run STEP DEPENDENCIES: true when the step has to run; sets reason.
must_run() {
  local name="$1" dependencies="$2" status sequence dependency later
  if [ -n "$from_step" ] && [ "$reached_from" = 0 ]; then
    if [ "$name" = "$from_step" ]; then
      reached_from=1
      reason="--from-step"
      return 0
    fi
    if [ ! -f "$marker_dir/$name" ]; then
      echo "--from-step $from_step: the earlier step $name has no marker in" >&2
      echo "$marker_dir (or $from_step is not a step of this script)" >&2
      exit 2
    fi
    reason="before --from-step"
    return 1
  fi
  status="$(marker_get "$name" status)"
  if [ -z "$status" ]; then
    reason="no marker"
    return 0
  fi
  if [ "$status" != 0 ]; then
    reason="its marker holds status $status"
    return 0
  fi
  sequence="$(marker_get "$name" sequence)"
  for dependency in $dependencies; do
    later="$(marker_get "$dependency" sequence)"
    if [ -n "$later" ] && [ "$later" -gt "$sequence" ]; then
      reason="$dependency finished after it"
      return 0
    fi
  done
  reason="done"
  return 1
}

# run_step KIND NAME COMMAND...: run one step (print it in a dry run).
#   KIND setup: stop the run on a non-zero status (stages 0-1);
#        test:  record the status and go on;
#        apply: a yaml or record writer; skipped while a step it needs
#               has not succeeded, and stops the run when it fails.
# The step's dependencies: the earlier steps of stages 0-1, and for test
# and apply steps the steps named by the last "needs" and the standing
# dependencies (standing_needs: the writers of the MCMC defaults, set
# once they have run, so a step that reads a yaml reruns after a new
# default).
run_step() {
  local kind="$1" name="$2"
  shift 2
  local dependencies="$setup_steps"
  local needed="$step_needs"
  if [ "$kind" = "setup" ]; then
    setup_steps="$setup_steps $name"
  else
    dependencies="$dependencies $needed $standing_needs"
  fi
  local folders="$step_fresh"
  local forced="$step_force"
  step_needs=""
  step_fresh=""
  step_force=""
  local word
  for word in "$@"; do
    case "$word" in
      projects/*.py)
        if [ ! -f "$word" ]; then
          echo "   MISSING script $word"
          failures=$((failures + 1))
        fi
        ;;
    esac
  done
  local shown="$*"
  if [ "$1" = "run_mpi" ]; then
    # print the mpirun line that runs
    set_launcher "$2"
    shown="${launcher[*]} $python -m mpi4py ${*:3}"
  fi
  # a forced step runs unless it comes before --from-step
  if [ -n "$forced" ] && { [ -z "$from_step" ] || [ "$reached_from" = 1 ]; }; then
    reason="$forced"
  elif ! must_run "$name" "$dependencies"; then
    echo "-- [$stage_number] $name ($reason, not rerun): $shown"
    return 0
  fi
  echo "-- [$stage_number] $name ($reason): $shown"
  if [ "$dry_run" = 1 ]; then
    return 0
  fi
  local step
  if [ "$kind" = "apply" ]; then
    for step in $needed; do
      if [ "$(marker_get "$step" status)" != 0 ]; then
        echo "   skipped: $step has not succeeded; --resume runs it later"
        printf '%s\t%s\tskipped\t0\n' "$stage_number" "$name" >> "$summary"
        return 0
      fi
    done
  fi
  local folder attempt
  for folder in $folders; do
    if [ -e "$folder" ]; then
      attempt=1
      while [ -e "$folder.attempt-$attempt" ]; do
        attempt=$((attempt + 1))
      done
      mv "$folder" "$folder.attempt-$attempt"
    fi
  done
  local start status
  start="$(date +%s)"
  printf '== %s ==\n' "$(date +%Y-%m-%dT%H:%M:%S)" >> "$run_dir/logs/$name.log"
  set +e
  "$@" 2>&1 | tee -a "$run_dir/logs/$name.log"
  status="${PIPESTATUS[0]}"
  set -e
  write_marker "$name" "$status"
  printf '%s\t%s\t%s\t%s\n' "$stage_number" "$name" "$status" \
    "$(($(date +%s) - start))" >> "$summary"
  if [ "$status" = 0 ]; then
    return 0
  fi
  if [ "$kind" = "setup" ] || [ "$kind" = "apply" ]; then
    echo "Step $name failed (status $status); see $run_dir/logs/$name.log." >&2
    echo "After the fix: bash $D/run_end_to_end.sh --resume $run_dir" >&2
    exit "$status"
  fi
  echo "Step $name failed (status $status); the run goes on." >&2
  return 0
}

# dry_only: true in a dry run. Its fixtures (copies of committed records
# and yamls, synthetic records) and every output of its checks go to the
# folder dry/ of its own run folder; the repository is not written.
dry="$run_dir/dry"
dry_only() {
  [ "$dry_run" = 1 ]
}
if dry_only; then
  mkdir "$dry"
fi

# ---- stage 0: checks ----------------------------------------------------------

if begin_stage 0 "checks"; then
  use_threads 4
  # The baseline yamls of the tests, which every later step reads: a
  # missing copy, a class option a copy leaves out or a CAMB block
  # without the pinned keys stops the run; the settings in which a user's
  # example differs from its copy are printed and tabulated, never a
  # failure (no model is built)
  check "$python" "$T/generate_frozen_reference.py" --check-baseline-yamls \
    --report-output "$dry/baseline_report.tsv"
  run_step setup baseline_yamls "$python" "$T/generate_frozen_reference.py" \
    --check-baseline-yamls --report-output "$run_dir/baseline_report.tsv"
  # the unit tests import shared_test_units from cosmolike_core
  units="$core_dir/shared_test_units/tests/test_matter_emulator_draws.py"
  store_units="$core_dir/shared_test_units/tests/test_reference_store.py"
  # no test driver may launch the Conda interpreter (the guard below)
  guard_units="$core_dir/shared_test_units/tests/test_interpreter_guard.py"
  inputs "$units" "$store_units" "$guard_units"
  check env PYTHONPATH="$PWD/$core_dir:$PYTHONPATH" "$python" -m pytest -q \
    -p no:cacheprovider "$units" "$store_units" "$guard_units"
  run_step setup unit_tests env PYTHONPATH="$PWD/$core_dir:$PYTHONPATH" "$python" \
    -m pytest -q -p no:cacheprovider "$units" "$store_units" "$guard_units"
  # The reference store: every stored file against its manifest (dry run,
  # no model), then the first row of the stored level-7 cosmic-shear TATT
  # reference computed again in this process, which must agree with the
  # store to delta chi2 < 1e-4 (nothing to compare when no entry has
  # today's key).
  check --expect "reference store:" "$python" "$D/test_accuracy.py" \
    --check-reference-store --dry-run
  run_step setup reference_store_agreement "$python" "$D/test_accuracy.py" \
    --check-reference-store
  for probe in shear 3x2pt; do
    inputs "$RT/fisher_reference/mcmc_w0wa/$probe/reference.json" \
      "$RT/fisher_reference/mcmc_w0wa/$probe/focused_25_joint.txt" \
      "$RT/fisher_reference/mcmc_w0wa/$probe/prior_25.txt"
    check "$python" "$D/test_w0wa_accuracy.py" --probe "$probe" --replay
    run_step setup "w0wa_replay_$probe" "$python" "$D/test_w0wa_accuracy.py" \
      --probe "$probe" --replay
  done
fi

# ---- stage 1: samples ---------------------------------------------------------

if begin_stage 1 "samples"; then
  use_threads "$threads"
  if [ "${RECOMPUTE_FISHER_SUMMARIES:-0}" = 1 ]; then
    # The Fisher routes of check_fom_convergence.py; --install replaces the
    # committed summaries and writes their pins.
    set_launcher "$ranks"
    launcher_text="$(printf '%q ' "${launcher[@]}")"
    check "$python" "$T/fisher_region.py" --help
    fresh "$run_dir/fisher_nmodels"
    run_step setup fisher_summary_nmodels "$python" "$T/fisher_region.py" compute \
      --kind nmodels --probe 3x2pt --output "$run_dir/fisher_nmodels" \
      --launcher "$launcher_text" --install
    # --install also writes the summary's Omega_m-10^9 A_s contours
    writes fisher_summary_nmodels "$RT/fisher_reference/lcdm_forecast/3x2pt.json" \
      "$RT/fisher_reference/3x2pt/lcdm_accuracy_contours.json"
    for probe in shear 3x2pt; do
      fresh "$run_dir/fisher_e5_$probe"
      run_step setup "fisher_summary_e5_$probe" "$python" "$T/fisher_region.py" compute \
        --kind e5 --probe "$probe" --output "$run_dir/fisher_e5_$probe" \
        --launcher "$launcher_text" --install
    done
  fi
  # An E5 folder without joint_points.json (the provenance file of its
  # point tables, which the focused redraw updates) gets one from its
  # committed broad table and benchmark (no model); an existing file is
  # never replaced, so a project that has both files runs no step here.
  if [ ! -f "$RT/fisher_reference/joint_points.json" ] \
      || [ ! -f "$RT/fisher_reference/3x2pt/joint_points.json" ]; then
    inputs "$RT/fisher_reference/prior_25_joint.txt" "$RT/fisher_reference/benchmark.yaml" \
      "$RT/fisher_reference/3x2pt/prior_25_joint.txt" "$RT/fisher_reference/3x2pt/benchmark.yaml"
    check "$python" "$T/fisher_region.py" joint-points --output "$dry/joint_points"
    run_step setup joint_points "$python" "$T/fisher_region.py" joint-points
    writes joint_points "$RT/fisher_reference/joint_points.json" \
      "$RT/fisher_reference/3x2pt/joint_points.json"
  fi
  # The focused redraws: E5 builds one CAMB model per probe (sigma8
  # window); N-models runs no model. The new digests go to the pin file.
  inputs "$RT/fisher_reference/reference.json" "$RT/fisher_reference/bounded_covariance.txt" \
    "$RT/fisher_reference/benchmark.yaml" "$RT/fisher_reference/joint_points.json" \
    "$RT/fisher_reference/3x2pt/reference.json" "$RT/fisher_reference/3x2pt/bounded_covariance.txt" \
    "$RT/fisher_reference/3x2pt/benchmark.yaml" "$RT/fisher_reference/3x2pt/joint_points.json" \
    "$RT/fisher_reference/lcdm_forecast/3x2pt.json" "$RT/fisher_reference/pins.json" \
    "$T/nmodels_points_example2.npz"
  check "$python" "$T/fisher_region.py" dry-run --output "$dry/fisher_region"
  run_step setup focused_draws "$python" "$T/fisher_region.py" draw --tables e5,nmodels
  writes focused_draws "$RT/nmodels_focused_example2.npz" \
    "$RT/fisher_reference/focused_nuisance_25.npz" \
    "$RT/fisher_reference/3x2pt/focused_nuisance_25.npz"
  run_step setup nmodels_replay "$python" "$T/generate_frozen_reference.py" \
    --replay-focused-draws example2
fi

# ---- stage 2: selections ------------------------------------------------------

# The MCMC defaults first: the non-Limber setting, then the native
# integration setting of each probe, each the first setting in a fixed
# cost order with delta chi2 < 0.2 at every one of the 25 focused points
# (golden rule 1). Each is reported into recommended_settings.tsv (the
# run writes no yaml), and every later step runs at the settings of the
# baseline yamls of the tests.
if begin_stage 2 "selections"; then
  use_threads "$threads"
  # dry run: a copy of the project's yamls (every yaml outside chains/),
  # into which the default writers below write instead of the project
  if dry_only; then
    mkdir "$dry/project"
    (cd projects/des_y3 && find -L . -name '*.yaml' -not -path './chains/*' -print \
      | tar -cf - -T -) | (cd "$dry/project" && tar -xf -)
    # two more copies: the report mode writes nothing into project_report
    # (compared with project_pristine), then --from-report applies its
    # recommendations there
    cp -R "$dry/project" "$dry/project_report"
    cp -R "$dry/project" "$dry/project_pristine"
  fi
  # The non-Limber MCMC setting on the 25 focused N-models points.
  inputs "$RT/nmodels_focused_example2.npz"
  check "$python" "$D/nonlimber_settings_scan.py" --help
  if dry_only; then
    # a synthetic focused record whose choice (cap 300, both exits off)
    # differs from the shipped setting (cap 225, tolerances gg 0.002 and gs 0.01)
    printf '%s\n' "# selected MCMC setting: lmax_nonlimber 300, nonlimber_tolerance_gs 0, nonlimber_tolerance_gg 0" \
      > "$dry/nonlimber_focused.txt"
  fi
  # the run's step: a recommendation, no yaml written
  check --expect "RECOMMENDED" "$python" "$D/nonlimber_settings_scan.py" \
    --apply-selection "$dry/nonlimber_focused.txt" --project "$dry/project_report" \
    --change-log "$dry/recommended_settings.tsv"
  # the writer on a copy of the project (--write-yamls is never used by
  # the run)
  check --expect "CHANGED" "$python" "$D/nonlimber_settings_scan.py" \
    --apply-selection "$dry/nonlimber_focused.txt" --project "$dry/project" \
    --change-log "$dry/yaml_changes_defaults.tsv" --write-yamls
  check --expect "unchanged" "$python" "$D/nonlimber_settings_scan.py" \
    --apply-selection "$dry/nonlimber_focused.txt" --project "$dry/project" --write-yamls
  # the unit tests of the reference-stability report, the report mode and the
  # engine comparison at several caps (no model)
  check "$python" -m pytest -q -p no:cacheprovider "$D/test_nonlimber.py" \
    -k "scan_reference_stability or scan_postprocessing_fallback or selected_settings_report or bias_compare_caps or bias_cap_figures"
  # a selection that fails stops the run: every later step reads its default
  run_step setup nonlimber_focused run_mpi "$ranks" "$D/nonlimber_settings_scan.py" --mpi \
    --bank focused --record "$run_dir/nonlimber_settings_scan_focused.txt" $recompute_option
  writes nonlimber_focused "$run_dir/nonlimber_settings_scan_focused.txt"
  inputs "$run_dir/nonlimber_settings_scan_focused.txt"
  needs nonlimber_focused
  run_step apply nonlimber_default "$python" "$D/nonlimber_settings_scan.py" \
    --apply-selection "$run_dir/nonlimber_settings_scan_focused.txt" \
    --yamls "$yamls" --change-log "$working_log"
  # The native MCMC setting of each probe on its 25 focused E5 points
  # (NLA and TATT), at the non-Limber default just written.
  inputs "$RT/fisher_reference/focused_nuisance_25.npz" \
    "$RT/fisher_reference/3x2pt/focused_nuisance_25.npz"
  for probe in shear 3x2pt; do
    if dry_only; then
      # a synthetic selection that raises the shear multiplier, with the
      # published per-family records
      mkdir "$dry/native_$probe"
      printf '%s\n' "# selected MCMC setting: (0,2,1,1)" \
        > "$dry/native_$probe/focused_native_selection_$probe.txt"
      cp "$RF/focused_${probe}_nla.txt" "$RF/focused_${probe}_tatt.txt" "$dry/native_$probe/"
    fi
    check --expect "RECOMMENDED" "$python" "$D/test_accuracy.py" --apply-focused-native \
      "$dry/native_$probe" --probe "$probe" --project "$dry/project_report" \
      --change-log "$dry/recommended_settings.tsv"
    check --expect "CHANGED" "$python" "$D/test_accuracy.py" --apply-focused-native \
      "$dry/native_$probe" --probe "$probe" --project "$dry/project" \
      --change-log "$dry/yaml_changes_defaults.tsv" --write-yamls
    check --expect "unchanged" "$python" "$D/test_accuracy.py" --apply-focused-native \
      "$dry/native_$probe" --probe "$probe" --project "$dry/project" --write-yamls
    fresh "$run_dir/focused_native_$probe"
    needs nonlimber_default
    run_step setup "focused_native_$probe" "$python" "$D/test_accuracy.py" \
      --select-focused-native --probe "$probe" --output "$run_dir/focused_native_$probe" \
      $recompute_option
    writes "focused_native_$probe" "$run_dir/focused_native_$probe/focused_native_selection_$probe.txt"
    inputs "$run_dir/focused_native_$probe/focused_native_selection_$probe.txt"
    needs "focused_native_$probe"
    run_step apply "native_default_$probe" "$python" "$D/test_accuracy.py" \
      --apply-focused-native "$run_dir/focused_native_$probe" --probe "$probe" \
      --yamls "$yamls" --change-log "$working_log"
  done
  # dry run: the report mode of the writers wrote no yaml, and their
  # report applies (apply_selected_settings.py --from-report, on the copy)
  check diff -r "$dry/project_pristine" "$dry/project_report"
  check --expect "CHANGED" "$python" "$D/apply_selected_settings.py" \
    --from-report "$dry/recommended_settings.tsv" \
    --change-log "$dry/yaml_changes_from_report.tsv"
  # dry run: the working-copy writer on a copy of the working copies, the
  # comparison with the baseline yamls, and its report applied to a copy
  # of the project (the user's step)
  if dry_only; then
    cp -R "$yamls" "$dry/yamls_copy"
    cp -R "$dry/project_pristine" "$dry/project_from_working"
  fi
  check --expect "working copies" "$python" "$D/nonlimber_settings_scan.py" \
    --apply-selection "$dry/nonlimber_focused.txt" --yamls "$dry/yamls_copy" \
    --change-log "$dry/working_changes.tsv"
  check --expect "differ from the baseline" "$python" "$D/apply_selected_settings.py" \
    --compare-yamls "$dry/yamls_copy" --output "$dry/recommended_working.tsv" \
    --change-log "$dry/working_changes.tsv"
  check --expect "CHANGED" "$python" "$D/apply_selected_settings.py" \
    --from-report "$dry/recommended_working.tsv" --project "$dry/project_from_working"
  # Every later test and writer depends on the three default writers: a
  # rerun of one of them reruns every step that reads the working copies.
  standing_needs="nonlimber_default native_default_shear native_default_3x2pt"

  # des_y3 only: the galaxy-galaxy lensing Limber choice
  # (adopt_limber_gs 1, an MCMC setting no other step covers) against the
  # exact projection at the 25 focused and 50 broad N-models points, at
  # the defaults just written. Its record (the MCMC verdict and the
  # postprocessing choice) goes to the run's copy of
  # tests/data_vector/figures/ (RF); it writes no yaml.
  inputs "$T/nmodels_points_example2.npz" "$T/nmodels_focused_example2.npz"
  check "$python" "$D/galaxy_shear_limber_scan.py" --help
  run_step test galaxy_shear_limber "$python" "$D/galaxy_shear_limber_scan.py" \
    --output "$RF/galaxy_shear_limber_scan.json"
  writes galaxy_shear_limber "$RF/galaxy_shear_limber_scan.json" \
    "$RF/galaxy_shear_limber_scan.npz"

  # The native scan chooses the postprocessing setting at the broad
  # points; it times its candidates at eight threads (NATIVE_TIMING_THREADS).
  use_threads 8
  check "$python" "$D/test_accuracy.py" --native-mpi --help
  fresh "$run_dir/native"
  run_step test native_scan run_mpi "$native_ranks" "$D/test_accuracy.py" --native-mpi \
    --native-output "$run_dir/native" $recompute_option
  writes native_scan "$run_dir/native/native_integration_selection.txt"
  inputs "$run_dir/native/native_integration_selection.txt" \
    "$RF/native_integration_selection.txt"
  # dry run: the figure and the installer on copies of the published
  # records, with a synthetic selection that must be reported as changed
  if dry_only; then
    mkdir "$dry/native_redraw" "$dry/native_published" "$dry/native_synthetic"
    for name in "$F"/native_integration_*.txt "$F"/native_integration_candidates.p*; do
      cp "$name" "$dry/native_redraw/"
      cp "$name" "$dry/native_published/"
      cp "$name" "$dry/native_synthetic/"
    done
    # move the selected flag (last column) to another candidate
    awk '!/^#/ && NF { if (!done && $NF == 0) { $NF = 1; done = 1 } else { $NF = 0 } } { print }' \
      "$RF/native_integration_selection.txt" > "$dry/native_synthetic/native_integration_selection.txt"
  fi
  check "$python" "$D/test_accuracy.py" --redraw-native "$dry/native_redraw"
  check --expect "unchanged" "$python" "$D/test_accuracy.py" --install-native \
    "$dry/native_redraw" --figures "$dry/native_published"
  check --expect "CHANGED" "$python" "$D/test_accuracy.py" --install-native \
    "$dry/native_synthetic" --figures "$dry/native_published"
  needs native_scan
  run_step apply native_install "$python" "$D/test_accuracy.py" --install-native \
    "$run_dir/native"
  # The non-Limber settings scan at the broad points: the postprocessing
  # choice among the rows at least as strict as the new MCMC default; its
  # record goes to the run folder, then to
  # tests/data_vector/nonlimber_settings_scan.txt.
  scan_record="$RD/nonlimber_settings_scan.txt"
  inputs "$T/nmodels_points_example2.npz"
  # the installer checks run on copies of the published record; a project
  # without one (step nonlimber_install writes the first) skips them, and
  # the installer reads a missing published record as "no selection yet"
  if [ -f "$scan_record" ]; then
    if dry_only; then
      # a synthetic record whose choice differs from the committed one
      cp "$scan_record" "$dry/nonlimber_published.txt"
      cp "$scan_record" "$dry/nonlimber_settings_scan.txt"
      # the record may already name its choice: replace that line
      sed --in-place --regexp-extended '/^# selected postprocessing setting:/d' \
        "$dry/nonlimber_settings_scan.txt"
      printf '%s\n' "# selected postprocessing setting: lmax_nonlimber 999, nonlimber_tolerance_gs 0, nonlimber_tolerance_gg 0" \
        >> "$dry/nonlimber_settings_scan.txt"
    fi
    check --expect "CHANGED" "$python" "$D/nonlimber_settings_scan.py" \
      --install-record "$dry/nonlimber_settings_scan.txt" --record "$dry/nonlimber_published.txt"
    check --expect "unchanged" "$python" "$D/nonlimber_settings_scan.py" \
      --install-record "$dry/nonlimber_settings_scan.txt" --record "$dry/nonlimber_published.txt"
  elif dry_only; then
    echo "   no committed $scan_record yet (step nonlimber_install writes it): the installer checks are skipped"
  fi
  run_step test nonlimber_scan run_mpi "$ranks" "$D/nonlimber_settings_scan.py" --mpi \
    --bank broad --record "$run_dir/nonlimber_settings_scan.txt" $recompute_option
  writes nonlimber_scan "$run_dir/nonlimber_settings_scan.txt"
  inputs "$run_dir/nonlimber_settings_scan.txt"
  needs nonlimber_scan
  run_step apply nonlimber_install "$python" "$D/nonlimber_settings_scan.py" \
    --install-record "$run_dir/nonlimber_settings_scan.txt" \
    --record "$RD/nonlimber_settings_scan.txt"
fi

# ---- stage 3: fiducial checks -------------------------------------------------

# The long accuracy classes run in their own stages.
long_classes="not TestNativeIntegrationAccuracy and not focused_native_accuracy"
long_classes="$long_classes and not nmodels and not e5"
if begin_stage 3 "fiducial checks"; then
  use_threads 4
  unset COBAYA_NOMPI
  check "$python" -m pytest --collect-only -q "$D" -k "$long_classes"
  run_step test fiducial_pytest "$python" -m pytest -s -v "$D" -k "$long_classes"
  export COBAYA_NOMPI=1
fi

# ---- stage 4: N-random-models check -------------------------------------------

if begin_stage 4 "N-random-models check"; then
  use_threads 4
  # The refined vectors of the frozen state take the yaml defaults (their
  # pushed configuration starts from them), so they are recomputed after
  # the selections of stage 2: the 50 broad and held rows, then the 25
  # focused rows; both rewrite the manifest.
  inputs "$RT/manifest_sha256.json" "$RT/frozen/nmodels_example2.npz"
  needs $standing_needs
  run_step setup nmodels_frozen_broad "$python" "$T/generate_frozen_reference.py" \
    --nmodels example2
  writes nmodels_frozen_broad "$RT/frozen/nmodels_example2.npz"
  needs nmodels_frozen_broad
  run_step setup nmodels_frozen run_mpi "$ranks" "$T/generate_frozen_reference.py" \
    --nmodels-focused example2 --mpi
  writes nmodels_frozen "$RT/frozen/nmodels_focused_example2.npz"
  needs nmodels_frozen
  inputs "$T/nmodels_points_example2.npz" "$RT/frozen/nmodels_example2.npz" \
    "$RT/frozen/nmodels_focused_example2.npz"
  check "$python" -m pytest --collect-only -q "$D/test_accuracy.py" -k nmodels
  check --records nmodels "$python" "$T/generate_frozen_reference.py" --plot-nmodels \
    example2 --output "$dry/nmodels75.png"
  # The scores and Figure 8 go to tests/data_vector/.
  run_step test nmodels env COCOA_ACCURACY_NMODELS_FIGURES="$RD" \
    "$python" -m pytest -s -v "$D/test_accuracy.py" -k nmodels
fi

# ---- stage 5: accuracy checks -------------------------------------------------

# receipt_state LABEL LOG COMMAND...: run a receipt check (no model) and
# set receipt to "match" when its output holds "LABEL receipt: match",
# else "repeat". A failing check counts as "repeat" (in a dry run also as
# a failure). --recompute-references, and --from-step naming a step of
# the gated stage (listed in gated_steps), also give "repeat".
# receipt_reason forces the gated steps (force "$receipt_reason") only
# when the stage's last step already succeeded in this run folder and the
# receipt still says "repeat": the stage then ran for an older
# computation. After a failure inside the stage it stays empty, so the
# markers resume the stage and finished steps are not repeated.
receipt_state() {
  local label="$1" log="$2"
  shift 2
  receipt="repeat"
  receipt_reason=""
  if ! "$@" > "$log" 2>&1; then
    echo "   $label receipt: the check failed (log: $log); the stage runs"
    if [ "$dry_run" = 1 ]; then
      failures=$((failures + 1))
    fi
    return 0
  fi
  if grep -q -F -e "$label receipt: match" "$log"; then
    receipt="match"
  fi
  if [ -n "$from_step" ] && [ "$reached_from" = 0 ]; then
    case " $gated_steps " in
      *" $from_step "*) receipt="repeat" ;;
    esac
  fi
  if [ -n "$recompute_option" ]; then
    receipt="repeat"
  fi
  if [ "$receipt" = "repeat" ] && [ "$(marker_get "${gated_steps##* }" status)" = 0 ]; then
    receipt_reason="the $label receipt differs from the computation of this run's earlier steps"
  fi
  echo "   $label receipt: $receipt (log: $log)"
}

if begin_stage 5 "accuracy checks"; then
  use_threads 4
  # The complete-model cost diagnostic at the prior-tail point: the cost
  # grid, then the refinement with the installed native selection. The
  # point is the native stress point with the largest 3x2pt NLA delta chi2
  # at level 0 in the native record stage 2 installs (ties: lowest seed;
  # test_accuracy.py --cost-seed). It runs only when its published receipt
  # (figures/accuracy_diagnostic/receipt.json) differs from today's
  # computation.
  inputs "$RT/nmodels_focused_example2.npz" "$RF/native_integration_selection.txt" \
    "$RF/native_integration_3x2pt_nla.txt"
  cost_seed="$("$python" "$D/test_accuracy.py" --cost-seed "$RF/native_integration_3x2pt_nla.txt")"
  echo "   cost-diagnostic point: seed $cost_seed"
  check --expect "cost receipt:" "$python" "$D/test_accuracy.py" diagnose --check-receipt \
    --seed "$cost_seed" --native-selection "$RF/native_integration_selection.txt"
  gated_steps="cost_dry_run cost_base cost_refined cost_plot cost_install"
  receipt_state cost "$run_dir/logs/cost_receipt.log" "$python" "$D/test_accuracy.py" \
    diagnose --check-receipt --seed "$cost_seed" --native-selection "$RF/native_integration_selection.txt"
  # the point comes from the committed native record, which stage 2 rewrites
  check --records native_install "$python" "$D/test_accuracy.py" diagnose \
    --seed "$cost_seed" --native-selection "$RF/native_integration_selection.txt" --dry-run
  if dry_only; then
    mkdir "$dry/accuracy_diagnostic"
    cp -R "$RF/accuracy_diagnostic/." "$dry/accuracy_diagnostic/"
  fi
  check "$python" "$D/test_accuracy.py" diagnose --replot "$dry/accuracy_diagnostic"
  # The refined diagnosis replaces tests/data_vector/figures/
  # accuracy_diagnostic/ (the README links its record and figure); the
  # installer writes the receipt next to it.
  if dry_only; then
    # the published folder holds no complete.rc; the redrawn copy gets
    # the status a finished diagnosis writes, and is installed into a
    # second copy of the published folder
    printf '0\n' > "$dry/accuracy_diagnostic/complete.rc"
    mkdir "$dry/accuracy_diagnostic_published"
    cp -R "$RF/accuracy_diagnostic/." "$dry/accuracy_diagnostic_published/"
  fi
  check --expect "Installed" "$python" "$D/test_accuracy.py" diagnose --install \
    "$dry/accuracy_diagnostic" --published "$dry/accuracy_diagnostic_published"
  if [ "$receipt" = "match" ]; then
    echo "-- [$stage_number] $gated_steps (the published receipt matches today's computation; not run)"
  else
    # the diagnosis checks its ordinary distance against the broad scores
    # the N-models check of stage 4 wrote at today's defaults, and builds
    # its configurations on the native selection of stage 2
    needs nmodels native_install
    force "$receipt_reason"
    run_step test cost_dry_run "$python" "$D/test_accuracy.py" diagnose --seed "$cost_seed" \
      --native-selection "$RF/native_integration_selection.txt" --dry-run
    needs nmodels native_install
    fresh "$run_dir/cost_base"
    force "$receipt_reason"
    run_step test cost_base run_mpi "$ranks" "$D/test_accuracy.py" diagnose --mpi \
      --seed "$cost_seed" --native-selection "$RF/native_integration_selection.txt" \
      --output "$run_dir/cost_base"
    writes cost_base "$run_dir/cost_base/complete.rc"
    inputs "$run_dir/cost_base/complete.rc"
    needs cost_base native_install
    fresh "$run_dir/cost_refined"
    force "$receipt_reason"
    run_step test cost_refined run_mpi "$(at_most 2)" "$D/test_accuracy.py" diagnose --mpi \
      --seed "$cost_seed" --refine-from "$run_dir/cost_base" \
      --native-selection "$RF/native_integration_selection.txt" \
      --output "$run_dir/cost_refined" $recompute_option
    needs cost_refined
    force "$receipt_reason"
    run_step test cost_plot "$python" "$D/test_accuracy.py" diagnose --replot \
      "$run_dir/cost_refined"
    needs cost_plot
    force "$receipt_reason"
    run_step apply cost_install "$python" "$D/test_accuracy.py" diagnose --install \
      "$run_dir/cost_refined" --seed "$cost_seed" \
      --native-selection "$RF/native_integration_selection.txt"
  fi
fi

# ---- stage 6: LCDM vs w0wa ----------------------------------------------------

# receipts_state PROBE: run --check-receipts (no model; it compares the
# computation identity of the preflight receipt and of timing.json with
# the current code, yamls and thread count) and set w0wa_preflight_state
# and w0wa_retime_state to "match" or "repeat". A failing check counts as
# "repeat" for both (in a dry run also as a failure), and so does
# --recompute-references; --from-step naming the preflight or the retime
# step of PROBE gives "repeat" for that step.
receipts_state() {
  local log="$run_dir/logs/w0wa_receipts_$1.log"
  w0wa_preflight_state="repeat"
  w0wa_retime_state="repeat"
  # why a "repeat" step runs (printed by run_step)
  w0wa_preflight_reason="its receipt does not match the current computation"
  w0wa_retime_reason="timing.json does not match the current computation"
  if ! "$python" "$D/test_w0wa_accuracy.py" --probe "$1" --check-receipts \
      --output "$w0wa_out" > "$log" 2>&1; then
    echo "   w0wa receipts $1: the check failed (log: $log); preflight and retime repeat"
    if [ "$dry_run" = 1 ]; then
      failures=$((failures + 1))
    fi
    return 0
  fi
  if grep -q -F -e "w0wa receipts $1: preflight match" "$log"; then
    w0wa_preflight_state="match"
  fi
  if grep -q -F -e "w0wa receipts $1: timing match" "$log"; then
    w0wa_retime_state="match"
  fi
  # under --resume the receipts alone decide, as for the other gated steps
  if [ -n "$recompute_option" ] && [ -z "$resume" ]; then
    w0wa_preflight_state="repeat"
    w0wa_retime_state="repeat"
    w0wa_preflight_reason="--recompute-references"
    w0wa_retime_reason="--recompute-references"
  fi
  if [ -n "$from_step" ] && [ "$reached_from" = 0 ]; then
    if [ "$from_step" = "w0wa_preflight_$1" ]; then
      w0wa_preflight_state="repeat"
      w0wa_preflight_reason="--from-step"
    fi
    if [ "$from_step" = "w0wa_retime_$1" ]; then
      w0wa_retime_state="repeat"
      w0wa_retime_reason="--from-step"
    fi
  fi
  echo "   w0wa receipts $1: preflight $w0wa_preflight_state, timing $w0wa_retime_state (log: $log)"
}

if begin_stage 6 "LCDM vs w0wa"; then
  # The recorded timings were measured at five threads: the thread count
  # is part of their identity. A stage has at most seven jobs.
  use_threads 5
  # the unit test of the CosmoLike postprocessing choice (no model)
  check "$python" -m pytest -q -p no:cacheprovider "$D/test_w0wa_accuracy.py" \
    -k "cosmolike_post_choice or ladder_postprocessing_fallback"
  for probe in shear 3x2pt; do
    record="$RD/w0wa_accuracy/$probe/results.json"
    # the working copy of the w0wa example: the tests compute with it and
    # the w0wa selection writes it
    example="$yamls/mcmc/EXAMPLE_MCMC3.yaml"
    if [ "$probe" = "3x2pt" ]; then
      example="$yamls/mcmc/EXAMPLE_MCMC4.yaml"
    fi
    # the published record and timing.json are outputs of this stage
    # (--retime, --run): a project without them runs the stage
    inputs "$example"
    check "$python" "$D/test_w0wa_accuracy.py" --probe "$probe" --dry-run
    # --preflight (MPI) and --retime (one process, five threads) run only
    # when their receipt no longer matches the computation, for example
    # after the default writers of stage 2 changed the LCDM controls the
    # candidate ladder starts from; --run requires both to match.
    receipts_state "$probe"
    # dry run: the "repeat" answer, from another thread count (part of
    # the computation identity of both receipts)
    check --expect "w0wa receipts $probe: timing repeat" env OMP_NUM_THREADS=4 \
      "$python" "$D/test_w0wa_accuracy.py" --probe "$probe" --check-receipts --output "$w0wa_out"
    if [ "$w0wa_preflight_state" = "repeat" ]; then
      force "$w0wa_preflight_reason"
      run_step test "w0wa_preflight_$probe" run_mpi "$(at_most 7)" "$D/test_w0wa_accuracy.py" \
        --probe "$probe" --preflight --mpi --output "$w0wa_out"
    else
      echo "-- [$stage_number] w0wa_preflight_$probe (receipt matches the current computation; not run)"
    fi
    if [ "$w0wa_retime_state" = "repeat" ]; then
      force "$w0wa_retime_reason"
      needs "w0wa_preflight_$probe"
      run_step test "w0wa_retime_$probe" "$python" "$D/test_w0wa_accuracy.py" \
        --probe "$probe" --retime --output "$w0wa_out"
    else
      echo "-- [$stage_number] w0wa_retime_$probe (timing.json matches the current computation; not run)"
    fi
    # --run reads the receipt and timings of the steps above (or the
    # copies of the committed ones) in the run's folder
    needs "w0wa_preflight_$probe" "w0wa_retime_$probe"
    run_step test "w0wa_run_$probe" run_mpi "$(at_most 7)" "$D/test_w0wa_accuracy.py" \
      --probe "$probe" --run --mpi --output "$w0wa_out" $recompute_option
    writes "w0wa_run_$probe" "$w0wa_out/$probe/results.json"
    # dry run: the yaml writer on a copy of the example, first with the
    # committed record (what a run that selects the same would write),
    # then with a synthetic record that raises one CosmoLike control; a
    # project without a committed record skips these checks
    if dry_only && [ ! -f "$record" ]; then
      echo "   no committed $record yet (step w0wa_run_$probe writes it): the yaml-writer checks are skipped"
    fi
    if [ -f "$record" ]; then
      if dry_only; then
        mkdir -p "$dry/w0wa/$probe" "$dry/w0wa_committed/$probe"
        cp "$record" "$dry/w0wa_committed/$probe/results.json"
        cp "$example" "$dry/w0wa_committed_$probe.yaml"
        cp "$example" "$dry/w0wa_synthetic_$probe.yaml"
        "$python" - "$record" "$dry/w0wa/$probe/results.json" <<'EOF'
import json
import sys
record = json.loads(open(sys.argv[1]).read())
record["selected_controls"]["likelihood"]["integration_accuracy"] += 1
open(sys.argv[2], "w").write(json.dumps(record, indent=2) + "\n")
EOF
      fi
      check "$python" "$D/test_w0wa_accuracy.py" --probe "$probe" --apply-selection \
        --output "$dry/w0wa_committed" --yaml "$dry/w0wa_committed_$probe.yaml" \
        --change-log "$dry/yaml_changes_committed.tsv" --write-yamls
      check --expect "integration_accuracy" "$python" "$D/test_w0wa_accuracy.py" \
        --probe "$probe" --apply-selection --output "$dry/w0wa" \
        --yaml "$dry/w0wa_synthetic_$probe.yaml" --change-log "$dry/yaml_changes.tsv" \
        --write-yamls
      # report mode: the recommendation, and the copy left as it was
      if dry_only; then
        cp "$example" "$dry/w0wa_report_$probe.yaml"
      fi
      check --expect "RECOMMENDED" "$python" "$D/test_w0wa_accuracy.py" \
        --probe "$probe" --apply-selection --output "$dry/w0wa" \
        --yaml "$dry/w0wa_report_$probe.yaml" --change-log "$dry/recommended_w0wa.tsv"
      check cmp "$example" "$dry/w0wa_report_$probe.yaml"
    fi
    needs "w0wa_run_$probe"
    run_step apply "w0wa_apply_$probe" "$python" "$D/test_w0wa_accuracy.py" \
      --probe "$probe" --apply-selection --output "$w0wa_out" --yaml "$example" \
      --write-yamls --change-log "$working_log"
    # The CosmoLike postprocessing scan: the native integration grid at the
    # 25 broad points against a reference with raised integration, boosts
    # and (3x2pt) non-Limber controls; CAMB and kmax_boltzmann stay at the
    # MCMC setting everywhere. It reads the working copy of the example
    # (written by w0wa_apply) and reports a postprocessing setting only,
    # so its records are installed. The dry run prints its settings
    # without a model.
    check --expect "cosmolike_postprocessing" "$python" "$D/test_w0wa_accuracy.py" \
      --probe "$probe" --dry-run
    needs "w0wa_run_$probe" "w0wa_apply_$probe"
    run_step test "w0wa_cosmolike_post_$probe" run_mpi "$ranks" "$D/test_w0wa_accuracy.py" \
      --probe "$probe" --cosmolike-postprocessing --mpi --output "$w0wa_out" \
      $recompute_option
    writes "w0wa_cosmolike_post_$probe" "$w0wa_out/$probe/cosmolike_postprocessing.txt" \
      "$w0wa_out/$probe/cosmolike_postprocessing.json"
    check "$python" "$D/score_w0wa_broad_baseline.py" --help
    # the baseline scores the working copy of the example against the w0wa
    # record of this run (it checks that the copy holds that selection) and
    # writes base_broad_results.json next to the record, in the run folder
    needs "w0wa_run_$probe" "w0wa_apply_$probe"
    run_step test "w0wa_lcdm_baseline_$probe" "$python" "$D/score_w0wa_broad_baseline.py" \
      --probe "$probe" --output "$w0wa_out"
  done
fi

# The working-copy writers of stage 6: the later steps that read the
# working copies depend on them.
yaml_writers="w0wa_apply_shear w0wa_apply_3x2pt"

# ---- stage 7: quadratic-bias engine study -------------------------------------

if begin_stage 7 "quadratic-bias engine study"; then
  use_threads "$threads"
  bias="$run_dir/nonlimber_bias225"
  inputs "$RF/nonlimber_bias225/fisher.npz" "$RF/nonlimber_bias225/fisher_config.yaml" \
    "$RF/nonlimber_bias225/bias_comparison.npz"
  # dry run: the points stage (no model) into a new folder, and the
  # comparison figure on a copy of the published records
  check "$python" "$D/test_nonlimber.py" --bias-study points --output "$dry/bias_points" \
    --seed-published
  if dry_only; then
    mkdir "$dry/bias_published"
    cp -R "$RF/nonlimber_bias225/." "$dry/bias_published/"
  fi
  check "$python" "$D/test_nonlimber.py" --bias-study redraw-comparison \
    --output "$dry/bias_published"
  # the configurations of every compared cap (the study cap 225, the MCMC
  # cap of the class yaml, 600 and 800), resolved without a model
  check --expect "Validated FKEM/SVD caps" "$python" "$D/test_nonlimber.py" \
    --bias-study preflight --output "$dry/bias_preflight"
  # the per-cap figures on a synthetic archive with three caps (the
  # published scores repeated at each cap; the MCMC cap 225 is the study
  # cap)
  if dry_only; then
    mkdir "$dry/bias_caps"
    cp -R "$RF/nonlimber_bias225/." "$dry/bias_caps/"
    "$python" - "$dry/bias_caps/bias_comparison.npz" <<'EOF'
import sys
import numpy as np
with np.load(sys.argv[1]) as saved:
    table = {key: saved[key] for key in saved.files}
caps = [225, 600, 800]
names = ["fkem_svd16", "fkem_svd5", "svd5_svd16"]
scores = list(table["scores"][:3])
for cap in caps[1:]:
    names = names + [f"fkem_cap{cap}_svd16_cap{cap}"]
    scores.append(table["scores"][0])
table["scores"] = np.array(scores)
table["pair_names"] = np.array(names)
table["caps"] = np.array(caps)
np.savez_compressed(sys.argv[1], **table)
EOF
  fi
  check "$python" "$D/test_nonlimber.py" --bias-study redraw-comparison \
    --output "$dry/bias_caps"
  check test -f "$dry/bias_caps/bias_comparison_cap800.png"
  # The study runs only when its published receipt (nonlimber_bias225/
  # receipt.json, written by the installer) differs from today's
  # computation.
  check --expect "bias receipt:" "$python" "$D/test_nonlimber.py" --bias-study check-receipt \
    --output "$RF/nonlimber_bias225"
  gated_steps="bias_points bias_compare bias_install"
  receipt_state bias "$run_dir/logs/bias_receipt.log" "$python" "$D/test_nonlimber.py" \
    --bias-study check-receipt --output "$RF/nonlimber_bias225"
  if [ "$receipt" = "match" ]; then
    echo "-- [$stage_number] $gated_steps (the published receipt matches today's computation; not run)"
  else
    fresh "$bias"
    force "$receipt_reason"
    run_step test bias_points "$python" "$D/test_nonlimber.py" --bias-study points \
      --output "$bias" --seed-published
    needs bias_points
    force "$receipt_reason"
    run_step test bias_compare run_mpi "$ranks" "$D/test_nonlimber.py" --bias-study compare \
      --output "$bias" --mpi
    needs bias_compare
    force "$receipt_reason"
    run_step apply bias_install "$python" "$D/test_nonlimber.py" \
      --bias-study redraw-comparison --output "$bias" --install
  fi
fi

# ---- stage 8: E5 --------------------------------------------------------------

if begin_stage 8 "E5 EMUL2 versus CAMB"; then
  use_threads 4
  inputs "$RT/fisher_reference/prior_25_joint.txt" "$RT/fisher_reference/focused_25_joint.txt" \
    "$RT/fisher_reference/3x2pt/prior_25_joint.txt" "$RT/fisher_reference/3x2pt/focused_25_joint.txt"
  check "$python" "$T/compare_emulator_camb.py" --help
  # dry run: publish a copy of the E5 records the README cites into a
  # new folder (the summary and distances of each comparison)
  if dry_only; then
    mkdir -p "$dry/e5_run/local"
    printf '%s\n' "median=0.1; maximum=0.2" > "$dry/e5_run/summary.txt"
    printf '%s\n' "0.1" > "$dry/e5_run/distances.txt"
    printf '%s\n' "median=0.1; maximum=0.2" > "$dry/e5_run/local/summary.txt"
  fi
  check --expect "Published" "$python" "$T/fisher_region.py" publish --kind e5 \
    --probe shear --run "$dry/e5_run" --published "$dry/e5_published"
  for probe in shear 3x2pt; do
    fresh "$run_dir/e5_$probe"
    needs $yaml_writers
    run_step test "e5_$probe" run_mpi "$ranks" "$T/compare_emulator_camb.py" --probe "$probe" \
      --mpi --advisory --output "$run_dir/e5_$probe"
    # the text records of the comparison go to
    # tests/data_vector/figures/e5_<probe>/ (arrays stay in the run folder)
    needs "e5_$probe"
    run_step apply "e5_publish_$probe" "$python" "$T/fisher_region.py" publish --kind e5 \
      --probe "$probe" --run "$run_dir/e5_$probe"
  done
fi

# ---- stage 9: FoM convergence -------------------------------------------------

if begin_stage 9 "FoM convergence"; then
  # The FoM convergence screens at the Evaluate fiducial. The contour
  # calibrations (check_fom_convergence.py --save-fisher-contours) are no
  # step of this run: they define the E5 Fisher region of the focused
  # draws of stage 1, which RECOMPUTE_FISHER_SUMMARIES=1 recomputes there
  # (tests/fisher_region.py compute).
  use_threads 4
  fom="$T/check_fom_convergence.py"
  check "$python" "$fom" --help
  if dry_only; then
    mkdir -p "$dry/fom_run/fisher"
    printf '%s\n' "stage	fom_change" > "$dry/fom_run/fisher/fom_accuracy.tsv"
  fi
  check --expect "Published" "$python" "$T/fisher_region.py" publish --kind fom \
    --probe shear --run "$dry/fom_run" --published "$dry/fom_published"
  check --expect "fom_shear receipt:" "$python" "$T/fisher_region.py" check-receipt \
    --kind fom --probe shear
  # Each screen runs only when the receipt of its published records
  # (tests/fisher_reference/forecast_<probe>/receipt.json, written by
  # publish) differs from today's computation. The text records go to
  # that folder (fisher.npz stays in the run folder).
  for probe in shear 3x2pt; do
    fom_ranks="$(at_most 7)"
    if [ "$probe" = "3x2pt" ]; then
      fom_ranks="$(at_most 5)"
    fi
    gated_steps="fom_$probe fom_publish_$probe"
    receipt_state "fom_$probe" "$run_dir/logs/fom_receipt_$probe.log" "$python" \
      "$T/fisher_region.py" check-receipt --kind fom --probe "$probe"
    if [ "$receipt" = "match" ]; then
      echo "-- [$stage_number] $gated_steps (the published receipt matches today's computation; not run)"
      continue
    fi
    fresh "$run_dir/fom_$probe"
    needs $yaml_writers
    force "$receipt_reason"
    run_step test "fom_$probe" run_mpi "$fom_ranks" "$fom" --mpi --probe "$probe" \
      --output "$run_dir/fom_$probe"
    needs "fom_$probe"
    force "$receipt_reason"
    run_step apply "fom_publish_$probe" "$python" "$T/fisher_region.py" publish --kind fom \
      --probe "$probe" --run "$run_dir/fom_$probe"
  done
fi

# ---- stage 10: plots ----------------------------------------------------------

if begin_stage 10 "plots"; then
  use_threads 4
  inputs "$RT/fisher_reference/mcmc_w0wa/3x2pt/reference.json" \
    "$RT/fisher_reference/3x2pt/lcdm_accuracy_contours.json" \
    "$w0wa_out/3x2pt/results.json" "$RT/nmodels_focused_example2.npz"
  check "$python" "$D/plot_lcdm_w0wa_space.py" --output "$dry/lcdm_w0wa_space.png"
  run_step test plot_space "$python" "$D/plot_lcdm_w0wa_space.py" \
    --output "$RF/lcdm_w0wa_space.png" --lcdm-points "$RT/nmodels_focused_example2.npz"
  # these two figures read the records on disk (a record that differs
  # from the last commit gets a warning): the N-models scores of stage 5
  # and the w0wa record of stage 6; without a committed w0wa record the
  # dry run skips the first check
  if [ -f "$RD/w0wa_accuracy/3x2pt/results.json" ]; then
    if dry_only; then
      mkdir -p "$dry/w0wa_plot/3x2pt"
      cp "$RD/w0wa_accuracy/3x2pt/results.json" "$dry/w0wa_plot/3x2pt/"
    fi
    check --records nmodels "$python" "$D/test_w0wa_accuracy.py" --probe 3x2pt --plot \
      --output "$dry/w0wa_plot"
  elif dry_only; then
    echo "   no committed w0wa record yet (step w0wa_run_3x2pt writes it): the record-figure check is skipped"
  fi
  # both draw the w0wa record of stage 6 (in the run folder) and write the
  # figure next to it
  needs nmodels w0wa_run_3x2pt
  run_step test plot_w0wa_record "$python" "$D/test_w0wa_accuracy.py" --probe 3x2pt --plot \
    --output "$w0wa_out"
  check --records nmodels "$python" "$D/plot_lcdm_w0wa_accuracy.py" \
    --output "$dry/lcdm_w0wa_accuracy.png"
  needs nmodels w0wa_run_3x2pt
  run_step test plot_lcdm_w0wa "$python" "$D/plot_lcdm_w0wa_accuracy.py" \
    --w0wa-record "$w0wa_out/3x2pt/results.json" \
    --output "$w0wa_out/3x2pt/lcdm_w0wa_accuracy.png"
  # the CosmoLike postprocessing figure, from the records the two scans of
  # stage 6 install in both modes (dry run: drawn from the committed
  # records into the dry folder; a project without them skips the check)
  inputs "$RD/w0wa_accuracy/shear/cosmolike_postprocessing.json" \
    "$RD/w0wa_accuracy/3x2pt/cosmolike_postprocessing.json"
  if [ -f "$RD/w0wa_accuracy/shear/cosmolike_postprocessing.json" ] \
      && [ -f "$RD/w0wa_accuracy/3x2pt/cosmolike_postprocessing.json" ]; then
    check "$python" "$D/plot_cosmolike_postprocessing.py" --output "$dry/cosmolike_post"
  elif dry_only; then
    echo "   no committed cosmolike_postprocessing.json records yet (steps w0wa_cosmolike_post_* write them): the figure check is skipped"
  fi
  needs w0wa_cosmolike_post_shear w0wa_cosmolike_post_3x2pt
  run_step test plot_cosmolike_post "$python" "$D/plot_cosmolike_postprocessing.py" \
    --records "$w0wa_out"
  writes plot_cosmolike_post "$w0wa_out/cosmolike_postprocessing_shear.png" \
    "$w0wa_out/cosmolike_postprocessing_shear.pdf" \
    "$w0wa_out/cosmolike_postprocessing_3x2pt.png" \
    "$w0wa_out/cosmolike_postprocessing_3x2pt.pdf"
fi

# ---- end ----------------------------------------------------------------------

if [ -n "$from_step" ] && [ "$reached_from" = 0 ]; then
  echo "--from-step $from_step: no step of this name in the stages that ran" >&2
  exit 2
fi
if [ "$dry_run" = 1 ]; then
  echo "Dry run: $check_count checks, $failures failure(s), $out_of_date with"
  echo "records out of date; logs in $run_dir/logs"
  if [ "$failures" != 0 ]; then
    exit 1
  fi
  exit 0
fi
echo "Summary ($summary):"
cat "$summary"
# the settings in which the working copies differ from the baseline yamls
"$python" "$D/apply_selected_settings.py" --compare-yamls "$yamls" \
  --output "$settings_log" --change-log "$working_log"
if [ "$(wc -l < "$settings_log")" -gt 1 ]; then
  echo "Recommended settings, not written ($settings_log):"
  cat "$settings_log"
  echo "To write them into the project yamls (from this Cocoa/ folder; review with git diff):"
  echo "  python $D/apply_selected_settings.py --from-report $settings_log --change-log $run_dir/yaml_changes.tsv"
else
  echo "Recommended settings: none (every selection equals the baseline yamls)"
fi
# The run writes only into its folder. A line of git status under tests/
# that was not there when the run folder was made names a file a script
# wrote into the repository: a writer that still needs its target in the
# run folder. The run lists such files and ends with status 1.
git -C "$T" status --porcelain -- . > "$run_dir/tests_status_after.txt"
changed="$(awk 'NR == FNR { before[$0] = 1; next } !($0 in before)' \
  "$run_dir/tests_status_before.txt" "$run_dir/tests_status_after.txt")"
if [ -n "$changed" ]; then
  echo "ERROR: the run changed files under $T (it must write only into $run_dir):"
  echo "$changed"
fi
echo "To publish this run's records into tests/ (the developer's step; review with git diff):"
echo "  python $T/fisher_region.py publish --kind run --run $run_dir"
# the last status of every step, from the markers
failed=""
for marker in "$marker_dir"/*; do
  # an empty marker folder leaves the pattern unexpanded
  [ -e "$marker" ] || continue
  name="$(basename "$marker")"
  if [ "$name" != "sequence" ] && [ "$(marker_get "$name" status)" != 0 ]; then
    failed="$failed $name"
  fi
done
if [ -n "$changed" ]; then
  failed="$failed (files under tests/ changed)"
fi
if [ -n "$failed" ]; then
  echo "Complete with failed steps:$failed ($run_dir)"
  echo "After a fix: bash $D/run_end_to_end.sh --resume $run_dir"
  exit 1
fi
echo "Complete: $run_dir (review with git diff and commit; this script never commits)"
