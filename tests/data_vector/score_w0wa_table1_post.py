"""Score the postprocessing setting of Table 1 as one setting.

The postprocessing column of Table 1 joins two scans: the CosmoLike keys of
the selected row of the CosmoLike postprocessing scan and the CAMB keys of
the "high" candidate of the w0wa scan. It must be at least as strict as the
LCDM postprocessing setting in every key. This script scores it at the 25
broad and 25 focused w0wa points with
delta chi2 = (d - d_finer)^T C^-1 (d - d_finer) against the stored "finer"
reference (it never recomputes a reference), and times the MCMC setting
at the broad points for the time ratios (reported only). With --mpi,
each broad point stays on one rank for both measurements.

Output: w0wa_accuracy/<probe>/table1_postprocessing.txt.

To run (from Cocoa/, start_cocoa.sh sourced, OMP_NUM_THREADS set):

    python projects/des_y3/tests/data_vector/score_w0wa_table1_post.py --probe shear
    python projects/des_y3/tests/data_vector/score_w0wa_table1_post.py --probe 3x2pt

The preflight receipt of the probe must match first. --dry-run builds the
setting, checks the receipt and looks up the references; it writes
nothing. --reuse-rows-from OLD_TABLE keeps the rows of unchanged broad
points.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

import test_w0wa_accuracy as accuracy


from shared_test_units import w0wa_table1_post as common

def table1_setting(probe, ladder, output_root):
    """Return the Table 1 postprocessing setting of one probe.

    Use the selected native controls with the CAMB settings and transfer
    range of "high". The chosen native boost determines kmax_boltzmann.

    Arguments:
      probe       = 'shear' or '3x2pt'.
      ladder      = (name, setting) pairs from accuracy.candidates().
      output_root = the folder of the w0wa records (w0wa_accuracy/).

    Returns:
      (setting, row_label): setting = {'likelihood': dict, 'camb': dict};
      row_label = the label of the selected row in the scan record.

    Raises:
      ValueError if the selection is incomplete, changes a physical
      setting or cannot preserve the CAMB transfer range.
    """
    path = output_root / probe / "cosmolike_postprocessing.json"
    record = json.loads(path.read_text())
    row = record["post_controls"]["likelihood"]
    high = dict(ladder)["high"]
    native = high["likelihood"]
    if set(row) != set(native):
        keys = sorted(set(row) ^ set(native))
        raise ValueError(f"{path}: incompatible likelihood keys {keys}. "
                         "Rerun the CosmoLike postprocessing scan.")
    changes = {}
    for key, value in row.items():
        if key not in accuracy.NATIVE_NUMERICAL:
            if native[key] != value:
                raise ValueError(f"{path}: {key} differs from the high model. "
                                 "Rerun the CosmoLike postprocessing scan.")
        elif key != "kmax_boltzmann":
            changes[key] = value
    setting = accuracy.post_rung(mcmc=high, changes=changes)
    return setting, record["post_label"]


def row_explanation(row_label):
    """Describe the DES native row and preserved CAMB transfer range.

    Arguments:
      row_label = selected CosmoLike postprocessing row label.

    Returns:
      lines for the Table 1 record header.
    """
    return [f"# CosmoLike keys: the selected row of cosmolike_postprocessing.json "
            f"({row_label})",
            "# CAMB settings and transfer range from high, with kmax_boltzmann "
            "adjusted to the selected native boost"]


def summary(distance):
    return common.summary(accuracy, distance)


old_record_rows = common.old_record_rows


def measure_table(probe, points, evaluated, setting, baseline, work, mpi_comm):
    return common.measure_table(accuracy, probe, points, evaluated, setting,
                                baseline, work, mpi_comm)


def score(probe, output_root, work_root, dry_run, old_table=None, mpi_comm=None):
    return common.score(accuracy, __file__, "des_y3", table1_setting,
                        row_explanation,
                        probe, output_root, work_root, dry_run, old_table,
                        mpi_comm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=tuple(accuracy.PROBES), required=True)
    parser.add_argument("--output", type=Path, default=accuracy.OUTPUT)
    parser.add_argument("--work", type=Path, default=accuracy.WORK,
                        help="Evaluation files under the run or chains/w0wa_accuracy")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build the setting and look up the references only")
    parser.add_argument("--reuse-rows-from", type=Path, default=None,
                        help="previous broad bank (prior_25.txt): keep the rows of the "
                             "existing record whose point is unchanged")
    parser.add_argument("--mpi", action="store_true",
                        help="Share postprocessing points across MPI ranks")
    arguments = parser.parse_args()
    comm = None
    # Without --mpi, a run under mpirun stops: the launchers of Open MPI,
    # MPICH, PMIx and MVAPICH set one of the variables below, and any() is
    # True when one of them counts more than one process.
    if arguments.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    elif any(1 < int(os.environ.get(key, "1")) for key in (
            "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE")):
        parser.error("Use --mpi when launching the Table 1 check on multiple ranks")
    score(
        probe=arguments.probe,
        output_root=arguments.output,
        work_root=arguments.work,
        dry_run=arguments.dry_run,
        old_table=arguments.reuse_rows_from,
        mpi_comm=comm,
    )
