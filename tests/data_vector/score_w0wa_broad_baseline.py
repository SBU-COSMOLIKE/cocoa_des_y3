"""Score the Lambda-CDM MCMC controls at the saved broad w0wa draws.

The script reads the w0wa record <output>/<probe>/results.json (default
--output: w0wa_accuracy beside this script) and writes
base_broad_results.json into the work folder <work>/<probe>/ (default
chains/w0wa_accuracy in the project, which git does not track). With
--install it writes the record beside results.json instead, which is the
published place when --output is the committed w0wa_accuracy folder:

    python projects/des_y3/tests/data_vector/score_w0wa_broad_baseline.py \\
        --probe shear --install

Before any evaluation it checks the determinism record of the probe, the
preflight receipt <output>/<probe>/preflight/runtime_preflight.json
(test_w0wa_accuracy.py --preflight), as the scoring run (--run) does.
--dry-run runs the checks and looks up the reference; it evaluates
nothing and writes nothing.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

import test_w0wa_accuracy as accuracy


from shared_test_units import w0wa_broad_baseline as common


def evaluate_broad(probe, setting, rows, work, mpi_comm=None):
    return common.evaluate_broad(accuracy, probe, setting, rows, work, mpi_comm)


def score(probe, output_root, work_root, install, dry_run=False, mpi_comm=None):
    return common.score(accuracy, __file__, probe, output_root, work_root,
                        install, dry_run, mpi_comm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=tuple(accuracy.PROBES), required=True)
    parser.add_argument("--output", type=Path, default=accuracy.OUTPUT,
                        help="Folder of <probe>/results.json (default w0wa_accuracy "
                             "beside this script)")
    parser.add_argument("--work", type=Path, default=accuracy.WORK,
                        help="Evaluation files under the run or chains/w0wa_accuracy")
    parser.add_argument("--install", action="store_true",
                        help="Write base_broad_results.json beside results.json "
                             "in --output instead of the work folder")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run the checks and look up the reference; evaluate "
                             "and write nothing")
    parser.add_argument("--mpi", action="store_true",
                        help="Split broad baseline rows over MPI ranks")
    arguments = parser.parse_args()
    mpi_comm = None
    if arguments.mpi:
        from mpi4py import MPI
        mpi_comm = MPI.COMM_WORLD
    # the launchers of Open MPI, MPICH, PMIx and MVAPICH set one of these;
    # without --mpi every process would repeat the whole run
    launched = 1
    for key in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'PMIX_SIZE', 'MV2_COMM_WORLD_SIZE'):
        launched = max(launched, int(os.environ.get(key, '1')))
    if mpi_comm is None and 1 < launched:
        parser.error('Use --mpi when the script runs under mpirun')
    score(
        probe=arguments.probe,
        output_root=arguments.output,
        work_root=arguments.work,
        install=arguments.install,
        dry_run=arguments.dry_run,
        mpi_comm=mpi_comm,
    )
