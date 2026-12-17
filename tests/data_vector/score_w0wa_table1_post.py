"""Score the combined w0wa postprocessing setting.

The combined setting joins two scans: the CosmoLike keys of
the selected row of the CosmoLike postprocessing scan and the CAMB keys of
the "high" candidate of the w0wa scan, with lAccuracyBoost from the
broad-prior postprocessing choice. It must be at least as strict as the
LCDM postprocessing setting in every key. This script scores it at the 25
broad and 25 focused w0wa points with
delta chi2 = (d - d_finer)^T C^-1 (d - d_finer) against the stored "finer"
reference (it never recomputes a reference), and times the MCMC setting
at the broad points for the time ratios (reported only). With --mpi,
each broad point stays on one rank for both measurements.

The default record is chains/score_w0wa_table1_post/<probe>/table1_postprocessing.txt.

To run (from Cocoa/, start_cocoa.sh sourced, OMP_NUM_THREADS set):

    python projects/des_y3/tests/data_vector/score_w0wa_table1_post.py --probe shear
    python projects/des_y3/tests/data_vector/score_w0wa_table1_post.py --probe 3x2pt

The current w0wa measurements and preflight receipt must match first.
--dry-run builds the
setting, checks the receipt and looks up the references; it writes
nothing. --reuse-rows-from OLD_TABLE keeps the rows of unchanged broad
points.
"""

import json

from test_w0wa_accuracy import accuracy_driver as accuracy
from shared_test_units import w0wa_scoring as common


def table1_setting(probe, ladder, output_root):
    """Return the combined postprocessing setting of one probe.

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
      lines for the combined-setting record header.
    """
    return [f"# CosmoLike keys: the selected row of cosmolike_postprocessing.json "
            f"({row_label})",
            "# CAMB settings and transfer range from high, with kmax_boltzmann "
            "adjusted to the selected native boost",
            "# CAMB lAccuracyBoost comes from the w0wa broad-prior postprocessing choice"]


def summary(distance):
    return common.summary(accuracy, distance)


old_record_rows = common.old_record_rows


def measure_table(probe, points, evaluated, setting, baseline, work, mpi_comm):
    return common.measure_table(accuracy, probe, points, evaluated, setting,
                                baseline, work, mpi_comm)


def score(probe, output_root, work_root, dry_run, old_table=None, mpi_comm=None,
          records_root=None):
    return common.score(accuracy, __file__, "des_y3", table1_setting,
                        row_explanation,
                        probe, output_root, work_root, dry_run, old_table,
                        mpi_comm, records_root=records_root)


if __name__ == "__main__":
    common.main(accuracy=accuracy, score=score)
