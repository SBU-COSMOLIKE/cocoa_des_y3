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

--records is the folder that holds <probe>/cosmolike_postprocessing.json
(default w0wa_accuracy next to this script); the figures go to
--output/cosmolike_postprocessing_<probe>.png and .pdf (default: --records).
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

from argparse import ArgumentParser
from shared_test_units.postprocessing_plot import load, plot, plot_probe, tick_label

RECORDS = Path(__file__).resolve().with_name("w0wa_accuracy")

if "__main__" == __name__:
    parser = ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--records", type=Path, default=RECORDS,
                        help="folder of <probe>/cosmolike_postprocessing.json "
                             "(default w0wa_accuracy next to this script)")
    parser.add_argument("--output", type=Path, default=None,
                        help="folder of the figure (default: --records)")
    args = parser.parse_args()
    output = args.records if args.output is None else args.output
    plot(args.records, output)
    print(f"wrote {output}/cosmolike_postprocessing_<probe>.png and .pdf")
