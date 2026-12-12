"""Print short step reports after tee has saved the full command output."""

import os
import re
import sys
from pathlib import Path


TITLES = {
    "baseline_yamls": "Check baseline settings",
    "unit_tests": "Run unit tests",
    "fisher_summary_tatt_shear": "Cosmic shear Fisher forecast with TATT",
    "fisher_summary_tatt_3x2pt": "3×2pt Fisher forecast with TATT",
    "fisher_summary_nmodels": "3×2pt Fisher forecast for the N-models check",
    "fisher_summary_emulator_shear": "Cosmic shear Fisher forecast for the emulator",
    "fisher_summary_emulator_3x2pt": "3×2pt Fisher forecast for the emulator",
    "focused_draws": "Draw points for the emulator and N-models checks",
    "nmodels_replay": "Verify the saved N-models draws",
    "integration_draws": "Draw points for the native integration checks",
    "nonlimber_focused": "Check non-Limber settings near the forecast center",
    "nonlimber_default": "Apply non-Limber settings to the run copies",
    "nonlimber_scan": "Check non-Limber settings across the prior",
    "bias_windows": "Compute the clustering windows with FKEM and SVD",
    "nmodels_frozen_broad": "Compute the 50 broad and held reference vectors",
    "nmodels_frozen": "Compute the 25 focused reference vectors",
    "nmodels": "Compare all 75 model predictions with their references",
    "fiducial_pytest": "Check the fiducial predictions",
    "w0wa_preflight": "Check cache and thread consistency for both w0wa probes",
    "bias_points": "Select the 50 quadratic-bias study points",
    "integration_focused_shear": "Select cosmic shear integration settings",
    "integration_focused_3x2pt": "Select 3×2pt integration settings",
    "fom_shear": "Check Fisher convergence for cosmic shear",
    "fom_3x2pt": "Check Fisher convergence for 3×2pt",
}


def highlight(
    text,  # label to display
    color="34",  # blue, as in setup_cocoa.sh
):
    """Use color on an interactive terminal. Keep redirected output plain."""
    if sys.stdout.isatty() and not os.getenv("NO_COLOR") and "dumb" != os.getenv("TERM"):
        return f"\033[1;{color}m{text}\033[0m"
    return text


def show_step(
    stage,  # stage number
    name,  # step name in progress.txt
    ranks,  # rank count of the computation
    lines,  # step output from tee
):
    """Show decisions and diagnostics. The log retains every input line."""
    title = TITLES.get(name, name.replace("_", " ").capitalize())
    title = title.replace("3x2pt", "3×2pt").replace("W0wa", "w0wa")
    if 1 < ranks:
        title += f"  ·  {ranks} MPI ranks"
    print(highlight(f"  [{stage}] {title}"))
    fisher = name.startswith(("fisher_summary_", "fom_"))
    changes = []
    failed = False
    seen = set()
    for raw in lines:
        line = raw.rstrip("\n").replace("\033[0m", "")
        if not line or re.fullmatch(r"baseline report: .+ runs the baseline settings", line):
            continue
        if re.fullmatch(r"\[[^]]+\] Rank \d+ bound to (package|socket)\[.+\]", line):
            continue
        if re.fullmatch(r"  rank \d+: point \d+/\d+ \([\d.]+ s\)", line):
            continue
        if line.startswith(("# time: ", "baseline report: 0 setting", "MPI work for ")):
            continue
        if "bias_points" == name and line.startswith("  broad slot "):
            continue
        if re.search(r"\b(warning|error|failed|failure|traceback|exception)\b", line, re.I):
            failed = True
            sys.stdout.write(raw)
            continue
        if name.startswith("nmodels_frozen"):
            if re.match(r"^  model \d+/\d+: .+ vector \([\d.]+ s\)$", line):
                continue
            if line.startswith(("N-models ", "  building the ", "  built in ",
                                "  native controls ", "  CAMB boost=", "  native OpenMP=")):
                continue
        if "bias_windows" == name:
            cut = re.fullmatch(r"(\w+): (\d+)/(\d+), kcut=\S+ (IR|UV)", line)
            if cut:
                if "UV" == cut[4] and cut[2] == cut[3]:
                    print(f"      {cut[1]} complete ({cut[3]} cutoffs)")
                continue
        if name.startswith(("integration_focused_", "grid_", "nonlimber_")):
            if line.startswith(("# selected ", "# Lambda-CDM example setting:",
                                "# reference stability: cap", "# no candidate")):
                if not line.startswith("# selected MCMC setting: ("):
                    print("      " + line[2:])
                continue
            if line.startswith(("# ", "|", "building the model of ", "Installed ")):
                continue
            if "no stored entry with this key" in line or ": building the model at " in line:
                continue
            trial = re.match(r"^  (\w+) \(.+\): (\d+) points on \d+ ranks", line)
            if trial:
                if trial[1] not in seen:
                    seen.add(trial[1])
                    print(f"      Checking {trial[2]} points with {trial[1].split('_')[-1].upper()}")
                continue
            if re.fullmatch(r"  \w+ \(.+\): [\d.]+ s per evaluation \(first .+\)", line):
                continue
            if re.match(r"^\s*\w+: \(.+\) largest focused delta chi2", line):
                continue
        if fisher:
            if line.startswith("Running: ") and "/check_fom_convergence.py " in line:
                continue
            # Rank zero reports only its own job indices, not overall progress.
            if re.fullmatch(r"\d+/\d+ \S+: [\d.]+ s", line):
                continue
            if re.fullmatch(r"\w+_accuracy \(.+\): [\d.]+ s\. Model evaluations "
                            r"per rank: \[[\d, ]+\]; total=\d+\.", line):
                if line.startswith("default_accuracy "):
                    print("      Default matrix complete. Checking higher settings…")
                continue
            check = re.fullmatch(
                r"Estimated FoM shift from .+, selected columns: ([+\-\d.eE]+)%; "
                r"tolerance=([\d.]+)%; passed\.", line,
            )
            if check:
                changes.append(abs(float(check[1])))
                limit = check[2]
                continue
            if line.startswith("selected Fisher setting: "):
                if changes and not failed:
                    print(f"      {len(changes)} FoM checks passed. Largest change "
                          f"{max(changes):.3g}% (limit {limit}%).")
                choice = line.split(": ", 1)[1].split(";", 1)[0].split(" (", 1)[0]
                print("      Fisher setting: " + highlight(choice))
                continue
            total = re.fullmatch(r"Total standalone Fisher calibration: ([\d.]+) s", line)
            if total:
                minutes, seconds = divmod(round(float(total[1])), 60)
                print(f"      Fisher time: {minutes} min {seconds:02d} s")
                continue
            # The driver itself schedules the next draw.
            if line.startswith("Next: fisher_region.py draw --tables "):
                continue

        if line.startswith(("# setting ", "  old payload SHA-256 ", "  new payload SHA-256 ",
                            "Payload SHA-256 of ", "record written: ")):
            continue
        if re.fullmatch(r"Pinned .+ in .+: (none|[a-f0-9]{64}) -> [a-f0-9]{64}", line):
            continue
        if re.fullmatch(r"Wrote .+: SHA-256 [a-f0-9]{64}", line):
            continue
        saved = re.fullmatch(r"Wrote (.+): (\d+) coordinates, SHA-256 [a-f0-9]{64}", line)
        if saved:
            print(f"      Saved {Path(saved[1]).name} ({saved[2]} parameters)")
            continue
        draws = re.fullmatch(r"Wrote (.+): (\d+) inner and (\d+) shell rows.* "
                             r"from (\d+) proposals.*rejections \{.*\}\.", line)
        if draws:
            count = int(draws[2]) + int(draws[3])
            print(f"      {Path(draws[1]).name}  ·  {count} draws from {draws[4]} proposals")
            continue
        if " already holds the selection of " in line:
            continue
        if line.startswith("working copies: "):
            print("      " + line.split(" (", 1)[0])
            continue
        print(line)


if "__main__" == __name__:
    show_step(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.stdin)
