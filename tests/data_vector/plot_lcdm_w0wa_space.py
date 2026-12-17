"""Plot DES Y3 LCDM and matched, prior-valid w0wa Fisher projections.

One panel per parameter plane. --pairs names the planes, "x1:y1,x2:y2"
(shared_test_units.figures.resolve_pairs; default omegam:As_1e9,w:wa);
a name is a column of the w0wa Fisher or the alias wa = w0pwa - w.

    python projects/des_y3/tests/data_vector/plot_lcdm_w0wa_space.py \\
      [--pairs omegam:As_1e9,w:wa] [--fisher FOLDER] [--output PATH]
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
from shared_test_units import parameter_space_plot

TESTS = SCRIPT.parents[1]
W0WA_FISHER = TESTS / "fisher_reference" / "mcmc_w0wa" / "3x2pt"


def plot(output, pairs=None, fisher=W0WA_FISHER, lcdm_points=None, lcdm_contours=None):
    """Use the survey's Fisher and focused-point paths unless supplied by the run."""
    parameter_space_plot.plot(
        tests=TESTS,
        survey="DES Y3",
        output=output,
        pairs=pairs,
        fisher=fisher,
        lcdm_points=lcdm_points,
        lcdm_contours=lcdm_contours,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "figures" / "lcdm_w0wa_space.png")
    parser.add_argument("--pairs", default=None,
                        help="Parameter planes x:y,... (default omegam:As_1e9,w:wa)")
    parser.add_argument("--fisher", type=Path, default=W0WA_FISHER,
                        help="Certified w0wa Fisher folder (default "
                             "tests/fisher_reference/mcmc_w0wa/3x2pt)")
    parser.add_argument("--lcdm-points", type=Path, default=None,
                        help="LCDM focused bank "
                             "(default tests/nmodels_focused_example2.npz)")
    parser.add_argument("--lcdm-contours", type=Path, default=None,
                        help="LCDM contours.json (default "
                             "fisher_reference/3x2pt/lcdm_accuracy_contours.json)")
    args = parser.parse_args()
    plot(args.output, pairs=args.pairs, fisher=args.fisher,
         lcdm_points=args.lcdm_points, lcdm_contours=args.lcdm_contours)
