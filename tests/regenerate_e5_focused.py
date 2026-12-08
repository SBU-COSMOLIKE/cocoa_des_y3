"""Redraw DES E5 focused points from a saved Fisher calibration.

The Fisher calibration itself stays fixed. Its summary (the center of
fisher.npz and the weighted covariance of bounded_samples.npz, built by
shared_test_units.emulator.bounded_fisher_summary) defines the focused
region. The shared draw (draw_matter_emulator_focused_points) proposes
seeded Gaussian rows from that summary and keeps 13 rows inside the joint
68% Fisher region and 12 between the joint 68% and 95% regions; every row
passes the benchmark priors, the matched EMUL2 example's support priors and
the CAMB sigma8 window. The command writes a candidate 25-row table,
reference metadata and provenance to --output. Review those files before
publishing them in tests/fisher_reference/.
"""

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys

# Set thread ownership before importing NumPy, Cobaya or the native interface.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
sys.path.insert(0, str(ROOT / "external_modules/code/cosmolike_core"))
sys.path.insert(0, str(Path(os.environ.get(
    "COCOA_TEST_INTERFACE_DIR", PROJECT / "interface",
))))
sys.path.insert(0, str(ROOT / "cobaya"))

from cobaya.model import get_model
from shared_test_units.common import check_reference_focused_table, sha256_of
from shared_test_units.emulator import (
    _inside_sigma8_window,
    _match_matter_emulator_prescription,
    _matter_emulator_configuration,
    _matter_emulator_emul2_example,
    _matter_emulator_support,
    bounded_fisher_summary,
    check_benchmark_physics,
    draw_matter_emulator_focused_points,
)


def main():
    """Write a staged focused table and provenance using saved Fisher draws."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", choices=("shear", "3x2pt"), required=True)
    parser.add_argument("--fisher-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    benchmark = PROJECT / "tests/fisher_reference"
    if args.probe == "3x2pt":
        benchmark /= "3x2pt"
    source = benchmark / "benchmark.yaml"
    info, base_point, _, _, _ = _matter_emulator_configuration(source)
    check_benchmark_physics(info=info, source=source, project=PROJECT)
    likelihood_name = next(iter(info["likelihood"]))
    example_path, example, matched = _matter_emulator_emul2_example(
        PROJECT,
        info,
        likelihood_name,
    )
    if not matched or example_path is None:
        raise ValueError("No matched DES EMUL2 example for the benchmark.")
    cuts = _matter_emulator_support(example, [], info)[1]
    if not cuts:
        raise ValueError("Matched EMUL2 example has no emulator support priors.")
    # the summary reads both files of the calibration
    archive = args.fisher_dir / "bounded_samples.npz"
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if not (args.fisher_dir / "fisher.npz").is_file():
        raise FileNotFoundError(args.fisher_dir / "fisher.npz")
    output = args.output.resolve()
    if output == benchmark.resolve():
        raise ValueError("Stage the redrawn table outside the published reference.")
    output.mkdir(parents=True, exist_ok=True)
    _match_matter_emulator_prescription(info, likelihood_name, True)
    settings = copy.deepcopy(info)
    settings["likelihood"][likelihood_name]["use_emulator"] = 0
    os.chdir(ROOT)
    model = get_model(info_or_yaml_or_file=settings)
    if "sigma8" not in model.parameterization.derived_params():
        model.close()
        raise ValueError("Benchmark does not derive CAMB sigma8.")
    window = (0.6, 1.0)
    discarded = [0]

    def inside_window(point):
        """Use the same CAMB sigma8 screening as the E5 comparison."""
        inside = _inside_sigma8_window(model, point, window)
        if not inside:
            discarded[0] += 1
        return inside

    try:
        # 13 inner and 12 shell rows from the calibration's summary,
        # through the benchmark priors, the EMUL2 support and the window
        table = draw_matter_emulator_focused_points(
            summary=bounded_fisher_summary(args.fisher_dir),
            destination=output,
            seed=10137,
            base_point=base_point,
            prior_info=info,
            support_example=example,
            support_info=info,
            window_check=inside_window,
            window_label=f"CAMB sigma8 in {list(window)}",
        )
    finally:
        model.close()
    rows = np.genfromtxt(table, names=True, dtype=float, encoding=None)
    if rows.shape != (25,):
        raise ValueError(f"Expected 25 focused rows, got {rows.shape}.")
    points = [
        {name: float(row[name]) for name in rows.dtype.names}
        for row in rows
    ]
    inside, checked_cuts = _matter_emulator_support(example, points, info)
    if not inside.all() or checked_cuts != cuts:
        raise ValueError("Focused table failed matched EMUL2 support preflight.")
    # the draw record counts its rejections by reason; a reason that
    # never occurred is absent
    selection = json.loads((output / "focused_selection.json").read_text())
    recorded = selection["rejected"].get("camb_sigma8_window", 0)
    if recorded != discarded[0]:
        raise ValueError(
            f"Focused CAMB sigma8 rejection count is inconsistent: the draw "
            f"record has {recorded}, the window check counted {discarded[0]}.",
        )

    focused_name = "focused_25_joint.txt"
    staged_table = output / focused_name
    shutil.copyfile(table, staged_table)
    broad_name = "prior_25_joint.txt"
    shutil.copyfile(benchmark / broad_name, output / broad_name)
    shutil.copyfile(source, output / "benchmark.yaml")
    # the covariance half of the region's definition (reference.json
    # holds the names, center and bounds); the readers check the focused
    # table against both
    shutil.copyfile(
        benchmark / "bounded_covariance.txt",
        output / "bounded_covariance.txt",
    )
    provenance = {
        "probe": args.probe,
        "seed": 10137,
        "selection": (
            "Gaussian draws from the bounded Fisher summary: 13 inside the "
            "joint 68% region, 12 between 68% and 95%, after the benchmark "
            "priors and the exact matched EMUL2 support cuts"
        ),
        "sample_archive_sha256": sha256_of(archive),
        "benchmark_sha256": sha256_of(source),
        "emul2_example": example_path.relative_to(PROJECT).as_posix(),
        "emul2_example_sha256": sha256_of(example_path),
        "emul2_support": cuts,
        "focused_table_sha256": sha256_of(staged_table),
        "broad_table_sha256": sha256_of(output / broad_name),
        "focused_rows": 25,
        "support_eligible_rows": int(inside.sum()),
        "sigma8_window": list(window),
        "sigma8_window_discarded": discarded[0],
        "selection_record_sha256": sha256_of(output / "focused_selection.json"),
    }
    reference = json.loads((benchmark / "reference.json").read_text())
    if reference.get("physics", {}).get("halofit_version") != "mead2020":
        raise ValueError("Published Fisher reference has unexpected physics.")
    reference["point_tables"][focused_name] = (
        "25 joint Gaussian rows of the bounded Fisher summary (13 inside the "
        "joint 68% region, 12 between 68% and 95%), seed 10137, filtered "
        f"through the matched EMUL2 support cuts {sorted(cuts)} before "
        f"selection; CAMB sigma8 window {window} screened during selection "
        f"({discarded[0]} discarded); calculation failures retained."
    )
    reference["focused_draw"] = provenance
    (output / "reference.json").write_text(
        json.dumps(reference, sort_keys=True, separators=(",", ":")) + "\n"
    )
    (output / "focused_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    # The E5 reader's own check of the staged table: 13 rows inside the
    # joint 68% region of the published summary and 12 between 68% and
    # 95%. A --fisher-dir other than the calibration of the published
    # reference can draw rows that do not split this way; then it raises.
    check_reference_focused_table(table=staged_table, reference=output)
    print(json.dumps(provenance, sort_keys=True))


if __name__ == "__main__":
    main()
