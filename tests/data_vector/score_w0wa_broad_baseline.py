"""Score the Lambda-CDM MCMC controls at the saved broad w0wa draws.

The script reads the w0wa record <output>/<probe>/results.json (default
--output, then the local run or the published record) and writes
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

from test_w0wa_accuracy import accuracy_driver as accuracy
from shared_test_units import w0wa_scoring as common


def evaluate_broad(probe, setting, rows, work, mpi_comm=None):
    return common.evaluate_broad(accuracy, probe, setting, rows, work, mpi_comm)


def score(probe, output_root, work_root, install, dry_run=False, mpi_comm=None):
    return common.score_broad_baseline(accuracy, __file__, probe, output_root, work_root,
                        install, dry_run, mpi_comm)


if __name__ == "__main__":
    common.broad_baseline_main(accuracy=accuracy, score=score)
