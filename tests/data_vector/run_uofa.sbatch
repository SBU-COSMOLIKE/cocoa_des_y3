#!/bin/bash
#SBATCH --job-name=DESY3Acc
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=8
#SBATCH --exclusive
#SBATCH --time=48:00:00
#SBATCH --export=ALL

# The des_y3 end-to-end test run on one 96-core node of the University of
# Arizona cluster: 12 MPI ranks x 8 OpenMP threads where a step scales.
# Submit from the activated Cocoa/ folder (source start_cocoa.sh first):
#
#   sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch
#   sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch --dry-run
#   sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch --resume RUN_FOLDER
#   RECOMPUTE_REFERENCES=1 sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch
#   APPLY_SELECTED_SETTINGS=1 sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch
#
# Environment (all optional; --export=ALL passes them to the job):
#   RECOMPUTE_REFERENCES=1  compute every stored reference again and rerun
#                   the stages behind a receipt (run_end_to_end.sh,
#                   --recompute-references); needed after a change the
#                   reference-store key cannot see, for example a rebuild
#                   with another compiler
#   APPLY_SELECTED_SETTINGS=1  write the selected MCMC settings into the
#                   likelihood and example yamls during the run
#                   (run_end_to_end.sh, --apply-selected-settings). This
#                   script never sets it: unless you export it yourself,
#                   the job only reports the settings in
#                   RUN_FOLDER/recommended_settings.tsv
#   RECOMPUTE_FISHER_SUMMARIES=1, LAST_STAGE, COCOA_NATIVE_RANKS: see
#                   the header of run_end_to_end.sh
#
# The steps, options and records are those of run_end_to_end.sh, which a
# local run calls directly. Site lines (module loads, an account or a
# partition) go here, never into run_end_to_end.sh.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the Cocoa/ folder}"
export COCOA_RANKS="${COCOA_RANKS:-${SLURM_NTASKS:?SLURM did not set the task count}}"
export COCOA_THREADS="${COCOA_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export COCOA_RUN_NAME="${COCOA_RUN_NAME:-${SLURM_JOB_ID:?SLURM did not set the job ID}}"
bash projects/des_y3/tests/data_vector/run_end_to_end.sh "$@"
