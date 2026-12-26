"""The joint refinement of the non-Limber cap and the integration level (des_y3).

When the MCMC non-Limber setting of the 3x2pt example is refined, does the
error come from the cap (with its early exits) or from the integration
level? The study lives in the shared module
external_modules/code/cosmolike_core/shared_test_units/nonlimber_checks.py:
its docstring explains the settings, the rows and the records. This driver
gives the project's inputs: the real-space 3x2pt blocks and the projection
the example runs (FKEM clustering, Limber galaxy-galaxy lensing); the
boundary points follow the shared rule (edge_points). The section "The
joint refinement" of tests/data_vector/README.md has the physics and
results.

Outputs in --output-dir (default
projects/des_y3/chains/nonlimber_joint_refinement/):
nonlimber_cap_reference.json, .npz (detail vectors) and .txt (the
tables). The level-7 vectors go to the reference store.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    OMP_NUM_THREADS=5 python \\
        projects/des_y3/tests/data_vector/nonlimber_joint_refinement.py --dry-run
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/des_y3/tests/data_vector/nonlimber_joint_refinement.py --mpi

--dry-run runs the configuration, initialization and A/B/A checks, times
one evaluation of every setting, prints the plan and writes nothing.
"""

import os

# OpenMP and BLAS read these when the compiled libraries load, so they are
# set before numpy, Cobaya or cosmolike is imported. Cobaya's own MPI stays
# off: with --mpi the study splits the points.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import sys

# The tests folder is not a package; put it on the import path so the
# project's harness (tests/cocoa_test_utils.py) imports from any folder.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(TESTS_DIR), "interface"))
import cocoa_test_utils as u

from shared_test_units.nonlimber_checks import JointRefinement, main, selected_split
from shared_test_units.survey_points_and_blocks import OPTICAL_BLOCKS


# The example computes galaxy clustering with FKEM below the cap and
# galaxy-galaxy lensing with Limber at every multipole (adopt_limber_gs 1,
# measured by galaxy_shear_limber_scan.py). Every setting keeps that
# projection: the cap and the gs early exit do not reach gamma_t.
study = JointRefinement(
    project="des_y3",
    probe="3x2pt",
    space="real",
    sizes_getter="compute_data_vector_3x2pt_real_sizes",
    blocks=OPTICAL_BLOCKS,
    split=("gs", "gg"),
    split_loader=selected_split,
    projection={
        "nonlimber_lowrank_gg": 0,
        "adopt_limber_gg": 0,
        "adopt_limber_gs": 1,
    },
    notes=(
        "galaxy-galaxy lensing is Limber at every multipole (adopt_limber_gs 1): "
        "the cap and the gs early exit do not apply to gamma_t",
    ),
)


if "__main__" == __name__:
    sys.exit(main(u=u, study=study, script=__file__))
