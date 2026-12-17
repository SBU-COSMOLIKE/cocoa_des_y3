"""Plot the CosmoLike postprocessing scan of both w0wa probes.

The scan (test_w0wa_accuracy.py --cosmolike-postprocessing) writes
w0wa_accuracy/<probe>/cosmolike_postprocessing.json. This script draws
one figure per probe from those records alone (no likelihood is
evaluated). Each figure has one pair of panels per section of rows:
  - a delta chi2 panel: the largest (large marker) and the median (small
    triangle) delta chi2 over the broad points of each row against the
    reference, joined by a thin gray line (log scale; dashed line = the
    0.2 limit);
  - a time panel: the mean CosmoLike time per evaluation of each row,
    divided by the time of the MCMC setting (the grid row with the MCMC
    integration controls).
The rows are the integration grid (filled markers), the control rungs
(open markers), the combined rows, "all three" raised controls with each
grid setting (open hexagons) and, for 3x2pt, in a second section, the
non-Limber caps alone (open squares) and with all three on each grid
setting (open pentagons); each block of rows after the first follows a
thin divider and is named once above it. The light gray band marks the
row the scan selected.

    python projects/des_y3/tests/data_vector/plot_cosmolike_postprocessing.py \\
      [--records FOLDER] [--output FOLDER]
The input defaults to the active run, the two complete scans in
chains/test_w0wa_accuracy, or the published records. Figures go to
chains/plot_cosmolike_postprocessing by default.
"""

from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parents[4] / "external_modules/code/cosmolike_core"))

from shared_test_units.plot_style import configure_plotting

configure_plotting()

from shared_test_units.plot_accuracy_and_points import load, main, plot, plot_probe, tick_label


if __name__ == "__main__":
    main(SCRIPT)
