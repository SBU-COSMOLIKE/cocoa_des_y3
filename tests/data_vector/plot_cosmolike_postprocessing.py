"""Plot the CosmoLike postprocessing scan of both w0wa probes.

The scan (test_w0wa_accuracy.py --cosmolike-postprocessing) writes
w0wa_accuracy/<probe>/cosmolike_postprocessing.json. This script draws
one column per probe (cosmic shear, 3x2pt) from those records alone; no
likelihood is evaluated.
  - Upper panels: the largest (large marker) and the median (small
    triangle) delta chi2 over the broad points of each row against the
    reference, joined by a thin gray line (log scale; dashed line = the
    0.2 limit).
  - Lower panels: the mean CosmoLike time per evaluation of each row,
    divided by the time of the MCMC setting (the grid row with the MCMC
    integration controls).
The rows are the integration grid (filled markers), then the control
rungs when the record has them (open markers, after a thin divider). The
light gray band marks the row the scan selected.

    python projects/des_y3/tests/data_vector/plot_cosmolike_postprocessing.py \
      [--records FOLDER] [--output FOLDER]

--records is the folder that holds <probe>/cosmolike_postprocessing.json
(default w0wa_accuracy next to this script); the figure goes to
--output/cosmolike_postprocessing.png and .pdf (default: --records).
"""

from argparse import ArgumentParser
import json
from pathlib import Path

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
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


RECORDS = Path(__file__).resolve().with_name("w0wa_accuracy")
# probe -> (column title, color, marker); Okabe-Ito colors as in the
# native integration figure
PROBES = {
    "shear": ("cosmic shear", "#0072B2", "o"),
    "3x2pt": (r"3$\times$2pt", "#CC79A7", "D"),
}
# short tick names of the controls a rung changes
SHORT = {"accuracyboost": "boost", "internal_accuracyboost": "internal boost",
         "lmax": "lmax"}


def tick_label(row):
    """Return the x tick text of one table row of a record.

    A grid row reads "(level,ss,gs,gg)". A rung reads its changed controls
    ("boost 2", "lmax 200000"); the rung that changes accuracyboost,
    internal_accuracyboost and lmax together reads "all three", followed
    by "grid best" and the grid setting of the grid walk when it has one.
    """
    if "control" not in row:
        return "(" + ",".join(f"{float(value):g}" for value in row["integration"]) + ")"
    words = []
    grid = ""
    for part in row["control"].split("+"):
        key, value = part.split("=", 1)
        if "grid_best" == key:
            grid = " + grid best " + value
        elif "integration" == key:
            grid = " + " + value
        else:
            words.append(f"{SHORT.get(key, key)} {value}")
    if 3 == len(words):
        return "all three" + grid
    return ", ".join(words) + grid


def load(path):
    """Read one record and return what the figure draws.

    Returns:
      dict with 'labels' (tick texts), 'largest', 'median' and 'time' (one
      value per row: the largest and the median delta chi2 and the time
      over the MCMC time),
      'rungs' (index of the first rung, or None), 'selected' (row index)
      and 'threshold'.

    Raises:
      ValueError when the MCMC integration setting is not a grid row or a
      value is not finite and positive.
    """
    record = json.loads(path.read_text())
    rows = record["candidates"] + record.get("rungs", [])
    mcmc = [float(record["mcmc_controls"]["likelihood"][key]) for key in record["keys"]]
    base = None
    for row in record["candidates"]:
        if [float(value) for value in row["integration"]] == mcmc:
            base = row["cosmolike_seconds"]
    if base is None:
        raise ValueError(f"{path}: no grid row has the MCMC integration setting {mcmc}")
    largest = np.array([row["max_delta_chi2"] for row in rows])
    median = np.array([row["median_delta_chi2"] for row in rows])
    time = np.array([row["cosmolike_seconds"] for row in rows]) / base
    if not (np.isfinite(largest).all() and np.isfinite(median).all()
            and np.isfinite(time).all() and (time > 0).all()):
        raise ValueError(f"{path}: a delta chi2 or a time is not finite and positive")
    rungs = None
    if record.get("rungs"):
        rungs = len(record["candidates"])
    return {"labels": [tick_label(row) for row in rows], "largest": largest,
            "median": median, "time": time, "rungs": rungs, "selected": record["post"],
            "threshold": record["threshold"]}


def log_range(values, include, margin):
    """Return a log-axis range around the values and include, times margin."""
    low = max(min(np.min(values), *include), 1.e-14)
    high = max(np.max(values), *include)
    return low / margin, high * margin


def plot(records, output):
    """Draw the figure from <records>/<probe>/cosmolike_postprocessing.json.

    Writes output/cosmolike_postprocessing.png (180 dpi) and .pdf.

    Raises:
      ValueError when a record fails load() or the legend touches a panel.
    """
    data = {}
    for probe in PROBES:
        data[probe] = load(records / probe / "cosmolike_postprocessing.json")
    count = max(len(entry["labels"]) for entry in data.values())
    figure, axes = plt.subplots(2, len(PROBES), sharey="row",
                                figsize=(1.0 * count, 11.5),
                                gridspec_kw={"hspace": 0.06, "wspace": 0.04})
    upper = np.concatenate([np.concatenate([entry["largest"], entry["median"]])
                            for entry in data.values()])
    lower = np.concatenate([entry["time"] for entry in data.values()])
    threshold = data["shear"]["threshold"]
    handles = []
    for column, (probe, (title, color, marker)) in enumerate(PROBES.items()):
        entry = data[probe]
        x = np.arange(len(entry["labels"]))
        grid = x if entry["rungs"] is None else x[:entry["rungs"]]
        rungs = x[len(grid):]
        for row, values in enumerate((entry["largest"], entry["time"])):
            ax = axes[row, column]
            # the selected row: a light gray band behind the data
            ax.axvspan(entry["selected"] - 0.45, entry["selected"] + 0.45,
                       color="0.9", linewidth=0, zorder=0)
            ax.scatter(grid, values[grid], s=130, marker=marker, color=color,
                       edgecolors=color, linewidths=2.0, zorder=3)
            if len(rungs):
                ax.axvline(len(grid) - 0.5, color="0.5", linewidth=0.8, zorder=1)
                ax.scatter(rungs, values[rungs], s=130, marker=marker,
                           facecolors="white", edgecolors=color, linewidths=2.0,
                           zorder=3)
            if 0 == row:
                # the median of each row: a small triangle, joined to the
                # largest value by a thin gray line, so each row reads as
                # a range
                ax.vlines(x, entry["median"], entry["largest"], color="0.6",
                          linewidth=1.0, zorder=2)
                ax.scatter(grid, entry["median"][grid], s=60, marker="v", color=color,
                           edgecolors=color, linewidths=1.5, zorder=3)
                if len(rungs):
                    ax.scatter(rungs, entry["median"][rungs], s=60, marker="v",
                               facecolors="white", edgecolors=color, linewidths=1.5,
                               zorder=3)
            ax.set_yscale("log")
            ax.set_xlim(-0.6, len(x) - 0.4)
            ax.tick_params(axis="y", labelsize=19)
        axes[0, column].axhline(threshold, color="black", linestyle="--",
                                linewidth=1.5, zorder=2)
        axes[1, column].axhline(1.0, color="0.5", linewidth=1.0, zorder=2)
        axes[0, column].set_title(title, fontsize=24)
        axes[0, column].tick_params(axis="x", labelbottom=False)
        axes[1, column].set_xticks(x)
        axes[1, column].set_xticklabels(entry["labels"], rotation=90, fontsize=17)
        text = "integration setting (level, ss, gs, gg)"
        if len(rungs):
            text += ", then the control rungs"
        axes[1, column].set_xlabel(text, fontsize=22)
        handles.append(Line2D([], [], linestyle="none", marker=marker, markersize=12,
                              color=color, markeredgewidth=2.0,
                              label=f"{title}: integration grid"))
        if len(rungs):
            handles.append(Line2D([], [], linestyle="none", marker=marker,
                                  markersize=12, markerfacecolor="white",
                                  markeredgecolor=color, markeredgewidth=2.0,
                                  label=f"{title}: control rungs"))
    axes[0, 0].set_ylim(*log_range(upper, (threshold,), 2.0))
    axes[1, 0].set_ylim(*log_range(lower, (1.0,), 1.4))
    axes[0, 0].set_ylabel(r"$\Delta\chi^2$ over the broad points", fontsize=24)
    axes[1, 0].set_ylabel("time / MCMC time", fontsize=24)
    # the two statistics, in neutral gray: they mark the statistic, not the probe
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=12,
                          color="0.4", label="largest"))
    handles.append(Line2D([], [], linestyle="none", marker="v", markersize=8.5,
                          color="0.4", label="median"))
    legend = figure.legend(handles=handles, loc="lower center",
                           bbox_to_anchor=(0.5, 0.93), ncol=len(handles),
                           frameon=False, fontsize=20, handletextpad=0.3)
    # the legend sits above the panels: stop when it touches one
    figure.canvas.draw()
    box = legend.get_window_extent()
    for ax in axes.flat:
        if box.overlaps(ax.get_window_extent()) or box.overlaps(
                ax.title.get_window_extent()):
            raise ValueError("The legend touches a panel or its title")
    output.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        figure.savefig(output / ("cosmolike_postprocessing" + suffix), dpi=180)
    plt.close(figure)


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
    print(f"wrote {output / 'cosmolike_postprocessing.png'} and .pdf")
