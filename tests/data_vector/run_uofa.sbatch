#!/bin/bash
#SBATCH --job-name=DESY3Acc
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=8
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --export=ALL

# Submit from activated Cocoa/: sbatch projects/des_y3/tests/data_vector/run_uofa.sbatch
# This requests a 96-core node. Under one hour is a target pending HPC timing.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Cocoa directory}"
: "${ROOTDIR:?Source start_cocoa.sh before submitting}"
: "${CONDA_PREFIX:?Activate the Cocoa Conda environment before submitting}"
: "${SLURM_JOB_ID:?This script must run under SLURM}"
: "${SLURM_NTASKS:?SLURM did not set task count}"
driver="projects/des_y3/tests/data_vector/test_accuracy.py"
test -f "$driver"
test -x "$CONDA_PREFIX/bin/mpirun"

# Every submission gets fresh leaves; neither native nor cost overwrites a prior run.
output_root="$PWD/projects/des_y3/chains/mpi_accuracy"
mkdir -p "$output_root"
output_root="$(cd "$output_root" && pwd -P)"
# Pytest uses project-default output paths, so serialize this project's jobs.
command -v flock >/dev/null || { echo "flock is required for the project lock" >&2; exit 2; }
exec 9>"$PWD/projects/des_y3/chains/.uofa_project_test.lock"
flock -n 9 || { echo "Another job for this project is running" >&2; exit 2; }
run_dir="$output_root/$SLURM_JOB_ID"
mkdir "$run_dir"
echo "Accuracy outputs: $run_dir"

export PYTHONPATH="${PYTHONPATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export COBAYA_NOMPI=1 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
export OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
unset OMPI_MCA_btl_tcp_if_include

run_mpi() {
  local ranks="$1"
  shift
  "$CONDA_PREFIX/bin/mpirun" -n "$ranks" --oversubscribe \
    --mca pml ob1 --mca btl vader,tcp,self --mca mpi_yield_when_idle 1 \
    --bind-to core --map-by "numa:pe=${OMP_NUM_THREADS}" \
    -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
    -x COBAYA_NOMPI -x COCOA_TEST_OMP_THREADS -x OMP_NUM_THREADS \
    -x OMP_THREAD_LIMIT -x OMP_DYNAMIC -x OMP_PROC_BIND -x OMP_PLACES \
    -x OPENBLAS_NUM_THREADS -x OPENBLAS_DEFAULT_NUM_THREADS \
    -x MKL_NUM_THREADS -x VECLIB_MAXIMUM_THREADS -x BLIS_NUM_THREADS \
    -x NUMEXPR_NUM_THREADS -x TF_NUM_INTRAOP_THREADS -x TF_NUM_INTEROP_THREADS \
    python -m mpi4py "$@"
}

# Run the ordinary data-vector suite once; native timing runs below at eight threads.
# Keep the normal four-thread test settings and exclude only its duplicate native class.
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4
unset COBAYA_NOMPI
python -m pytest -s -v projects/des_y3/tests/data_vector \
  -k 'not TestNativeIntegrationAccuracy'
printf '0\n' > "$run_dir/core_suite.rc"
export COBAYA_NOMPI=1

# Twelve ranks times eight OpenMP threads measure the six-family native scan.
export OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8 COCOA_TEST_OMP_THREADS=8
run_mpi "$SLURM_NTASKS" "$driver" --native-mpi --native-output "$run_dir/native"
test -f "$run_dir/native/native_integration_selection.txt"
python "$driver" --redraw-native "$run_dir/native"
test -f "$run_dir/native/native_integration_candidates.png"

# The cost grid keeps ten changing timing rows sequential within each rank.
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4
python "$driver" diagnose --seed 147 --dry-run
run_mpi "$SLURM_NTASKS" "$driver" diagnose --mpi --seed 147 \
  --output "$run_dir/cost_base"
test -f "$run_dir/cost_base/complete.rc"
# DES's finer references are accuracy-only: keep timing comparisons at four threads.
export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 COCOA_TEST_OMP_THREADS=2
python "$driver" diagnose --seed 147 --reference-only-local 4 \
  --dry-run --output "$run_dir/reference_local4"
python "$driver" diagnose --seed 147 --reference-only-local 4 \
  --output "$run_dir/reference_local4"
python "$driver" diagnose --seed 147 --reference-only-local 5 \
  --dry-run --output "$run_dir/reference_local5"
python "$driver" diagnose --seed 147 --reference-only-local 5 \
  --output "$run_dir/reference_local5"
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4

python "$driver" diagnose --seed 147 \
  --refine-from "$run_dir/cost_base" \
  --native-selection "$run_dir/native/native_integration_selection.txt" \
  --accuracy-only-anchor "$run_dir/reference_local4" \
  --accuracy-only-finer "$run_dir/reference_local5" \
  --dry-run --output "$run_dir/cost_refined"
run_mpi 2 "$driver" diagnose --mpi --seed 147 \
  --refine-from "$run_dir/cost_base" \
  --native-selection "$run_dir/native/native_integration_selection.txt" \
  --accuracy-only-anchor "$run_dir/reference_local4" \
  --accuracy-only-finer "$run_dir/reference_local5" \
  --output "$run_dir/cost_refined"
test -f "$run_dir/cost_refined/complete.rc"
python "$driver" diagnose --replot "$run_dir/cost_refined"
test -s "$run_dir/cost_refined/accuracy_cost.png"

# Standard FoM uses the Evaluate fiducial; contour calibration draws at the
# emulator benchmark. Keep separate output directories and four threads/rank.
fom_driver="projects/des_y3/tests/check_fom_convergence.py"
run_mpi 7 "$fom_driver" --mpi --probe shear --output "$run_dir/fom_shear"
test -f "$run_dir/fom_shear/fisher/fom_accuracy.tsv"
run_mpi 5 "$fom_driver" --mpi --probe 3x2pt --output "$run_dir/fom_joint"
test -f "$run_dir/fom_joint/fisher/fom_accuracy.tsv"
run_mpi 7 "$fom_driver" --mpi --probe shear --save-fisher-contours \
  --output "$run_dir/contour_shear"
test -f "$run_dir/contour_shear/fisher/fom_accuracy.tsv"
run_mpi 5 "$fom_driver" --mpi --probe 3x2pt --save-fisher-contours \
  --output "$run_dir/contour_joint"
test -f "$run_dir/contour_joint/fisher/fom_accuracy.tsv"
echo "Complete: $run_dir"
