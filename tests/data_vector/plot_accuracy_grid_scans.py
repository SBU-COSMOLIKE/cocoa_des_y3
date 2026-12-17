"""Draw the grid checks: the largest delta chi2 of each refinement.

One panel per effect of accuracy_grid_scan.py, with a shared y axis: at a
candidate the largest delta chi2 over the points against the reference,
at the reference its own error against the finer reference. Solid lines
are focused points, dashed lines broad points; the gray line is 0.2.

It reads the records <effect>_<probe>_<bank>.txt of --input (default
projects/des_y3/chains/accuracy_grid_scan) and writes
accuracy_grid_scans.png to --output (default: the same folder). From the
Cocoa/ folder, cocoa environment active:

    python projects/des_y3/tests/data_vector/plot_accuracy_grid_scans.py

To redraw the published figure from the installed records:

    python projects/des_y3/tests/data_vector/plot_accuracy_grid_scans.py \\
        --input projects/des_y3/tests/data_vector/figures --prefix accuracy_grid_ \\
        --output projects/des_y3/tests/data_vector/figures
"""

from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parents[4] / "external_modules/code/cosmolike_core"))

import matplotlib

matplotlib.use("Agg")
# Figure style of the whole notebook: the shared plotting functions never change
# rcParams, so these lines set every font, tick and grid default.
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
matplotlib.rcParams['xtick.bottom'] = True
matplotlib.rcParams['xtick.top'] = False
matplotlib.rcParams['ytick.right'] = False
matplotlib.rcParams['axes.edgecolor'] = 'black'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['axes.labelsize'] = 'medium'
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.linewidth'] = '0.0'
matplotlib.rcParams['grid.alpha'] = '0.18'
matplotlib.rcParams['grid.color'] = 'lightgray'
matplotlib.rcParams['legend.labelspacing'] = 0.77
matplotlib.rcParams['savefig.bbox'] = 'tight'
matplotlib.rcParams['savefig.format'] = 'pdf'

import argparse
from shared_test_units.accuracy_grid_plot import draw, panel_points, read_record

SCAN_DIR = SCRIPT.parents[2] / "chains" / "accuracy_grid_scan"


def main():
    """Draw the figure from the records of a scan folder."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", default=SCAN_DIR, help="folder of the records")
    parser.add_argument("--prefix", default="",
                        help="file-name prefix of the records (installed: accuracy_grid_)")
    parser.add_argument("--output", default=None, help="folder of the figure "
                        "(default: the input folder)")
    args = parser.parse_args()
    draw(args)


if "__main__" == __name__:
    raise SystemExit(main())
