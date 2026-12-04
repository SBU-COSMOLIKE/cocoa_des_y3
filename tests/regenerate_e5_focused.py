"""Redraw DES E5 focused points from a saved bounded Fisher sample.

The Fisher calibration itself stays fixed. This command applies the matched
EMUL2 example's support priors before the seeded weighted draw, then writes a
candidate 25-row table, reference metadata and provenance to --output. Review
those files before publishing them in tests/fisher_reference/.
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
from shared_test_units.common import sha256_of
from shared_test_units.emulator import (
    _inside_sigma8_window,
    _match_matter_emulator_prescription,
    _matter_emulator_configuration,
    _matter_emulator_emul2_example,
    _matter_emulator_support,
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
    archive = args.fisher_dir / "bounded_samples.npz"
    if not archive.is_file():
        raise FileNotFoundError(archive)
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
        table = draw_matter_emulator_focused_points(
            args.fisher_dir,
            n_models=25,
            seed=10137,
            base_point=base_point,
            support_example=example,
            support_info=info,
            destination=output,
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
    selection = json.loads((output / "focused_selection.json").read_text())
    if selection["rejected_camb_sigma8_window"] != discarded[0]:
        raise ValueError("Focused CAMB sigma8 rejection count is inconsistent.")

    focused_name = "focused_25_joint.txt"
    staged_table = output / focused_name
    shutil.copyfile(table, staged_table)
    broad_name = "prior_25_joint.txt"
    shutil.copyfile(benchmark / broad_name, output / broad_name)
    shutil.copyfile(source, output / "benchmark.yaml")
    provenance = {
        "probe": args.probe,
        "seed": 10137,
        "selection": "weighted bounded Fisher draws after exact matched EMUL2 support cuts",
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
        "25 joint weighted bounded Fisher rows, seed 10137, filtered through "
        f"the matched EMUL2 support cuts {sorted(cuts)} before selection; "
        f"CAMB sigma8 window {window} screened during selection "
        f"({discarded[0]} discarded); calculation failures retained."
    )
    reference["focused_draw"] = provenance
    (output / "reference.json").write_text(
        json.dumps(reference, sort_keys=True, separators=(",", ":")) + "\n"
    )
    (output / "focused_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(provenance, sort_keys=True))


if __name__ == "__main__":
    main()
