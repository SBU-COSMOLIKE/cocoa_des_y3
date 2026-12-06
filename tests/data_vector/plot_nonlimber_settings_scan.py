"""Plot the saved DES Y3 cap, radial-grid and early-exit comparisons.

Run from Cocoa/ after both banks of nonlimber_settings_scan.py have finished:

    python projects/des_y3/tests/data_vector/plot_nonlimber_settings_scan.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
LIMIT = 0.2


def _grid(path, radial):
    with np.load(path, allow_pickle=False) as saved:
        if saved["point_bank"].item() not in path.stem:
            raise ValueError(f"Point bank and filename disagree: {path}")
        caps = saved["caps"]
        boosts = saved["radial_boost"]
        gg = saved["gg_tolerance"]
        gs = saved["gs_tolerance"]
        scores = saved["delta_chi2"]
        npoints = len(scores)
        expected = 25 if "focused" in path.stem else 50
        if npoints != expected or scores.shape[1] != 24:
            raise ValueError(f"Incomplete cap/tolerance scan: {path}")
        if not np.isfinite(scores).all() or np.any(scores < 0):
            raise ValueError(f"Invalid distances in {path}")
        cap_values = (150, 225, 400)
        tolerance_values = (0.002, 0.0005, 0.0001, 0.0)
        grid = np.empty((len(cap_values), len(tolerance_values)))
        for row, cap in enumerate(cap_values):
            for column, tolerance in enumerate(tolerance_values):
                matches = np.flatnonzero(
                    (caps == cap) & (boosts == radial) & (gg == tolerance)
                    & ((gs == 0.01) if tolerance == 0.002 else (gs == tolerance))
                )
                if len(matches) != 1:
                    raise ValueError(f"Missing or repeated setting at cap={cap}, tolerance={tolerance}")
                grid[row, column] = np.max(scores[:, matches[0]])
        return grid


def main():
    banks = (
        ("Focused, 25 points", FIGURES / "nonlimber_settings_scan_focused.npz"),
        ("Broad prior, 50 points", FIGURES / "nonlimber_settings_scan_broad_refined.npz"),
    )
    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 19}):
        figure, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
        norm = LogNorm(vmin=1e-5, vmax=1.0)
        for row, (bank_name, path) in enumerate(banks):
            for column, radial in enumerate((1, 4)):
                ax = axes[row, column]
                grid = _grid(path, radial)
                image = ax.imshow(np.maximum(grid, 1e-5), norm=norm, cmap="viridis", aspect="auto")
                for i in range(grid.shape[0]):
                    for j in range(grid.shape[1]):
                        value = grid[i, j]
                        color = "black" if value >= 0.05 else "white"
                        ax.text(j, i, f"{value:.2g}", ha="center", va="center",
                                fontsize=18, color=color)
                        if value >= LIMIT:
                            ax.add_patch(Rectangle((j-.48, i-.48), .96, .96,
                                                   fill=False, edgecolor="#D55E00", linewidth=2.5))
                ax.set_xticks(range(4), ("0.002", "0.0005", "0.0001", "0"))
                ax.set_yticks(range(3), ("150", "225", "400"))
                ax.tick_params(labelsize=18)
                ax.set_xlabel(r"Clustering early-exit tolerance", fontsize=20)
                if column == 0:
                    ax.set_ylabel(bank_name + "\nNon-Limber cap $\\ell_{\\max}$", fontsize=20)
                ax.set_title(f"Radial boost {radial:g}", fontsize=21)
        colorbar = figure.colorbar(image, ax=axes, pad=.015, shrink=.83)
        colorbar.set_label(r"Largest $\Delta\chi^2$ against cap 400, radial 4, exit off", fontsize=19)
        colorbar.ax.tick_params(labelsize=17)
        figure.suptitle("DES Y3: non-Limber cap and early-exit convergence", fontsize=23)
        figure.savefig(FIGURES / "nonlimber_settings_scan.png", dpi=180)
        figure.savefig(FIGURES / "nonlimber_settings_scan.pdf")
        plt.close(figure)


if __name__ == "__main__":
    main()
