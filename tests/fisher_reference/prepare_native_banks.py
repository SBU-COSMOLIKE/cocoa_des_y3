"""Build the 25-point native quadrature inputs from pinned E5 Fisher rows.

Run from Cocoa/ with its environment active. The E5 focused bank and its
joint-points record certify the rows before the NLA projection is made.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

from cobaya.input import update_info
from cobaya.parameterization import Parameterization
from cobaya.yaml import yaml_dump, yaml_load_file
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).resolve().parent
CORE = ROOT.parents[1] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(CORE))
from shared_test_units.common import focused_table_digest

COSMOLOGY = ("As_1e9", "ns", "H0", "omegab", "omegam", "w0pwa", "w")
TATT_ONLY = ("DES_A2_1", "DES_BTA_1", "DES_A2_2")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def build(probe: str, nla_example: int,
          output_root: Path) -> None:
    folder = REFERENCE / ("3x2pt" if probe == "3x2pt" else "")
    output_root = output_root.resolve()
    destination = output_root / ("3x2pt" if probe == "3x2pt" else "")
    source = folder / "focused_nuisance_25.npz"
    joint = json.loads((folder / "joint_points.json").read_text())
    full_table = folder / "focused_25_joint.txt"
    if digest(source) != joint["focused"]["source_sha256"]:
        raise ValueError(f"{source} differs from joint_points.json")
    if digest(full_table) != joint["sha256"]["focused_25_joint.txt"]:
        raise ValueError(f"{full_table} differs from joint_points.json")
    pins = json.loads((REFERENCE / "pins.json").read_text())
    relative = str(source.relative_to(REFERENCE.parent))
    if focused_table_digest(source) != pins[relative]:
        raise ValueError(f"{source} differs from its focused pin")
    with full_table.open() as stream:
        table_names = stream.readline().removeprefix("# ").split()
    table = np.loadtxt(full_table)
    with np.load(source, allow_pickle=False) as saved:
        names = saved["names"].tolist()
        values = saved["values"].copy()
        indices = saved["proposal_indices"].copy()
        seed = saved["seed"].copy()
        inner = saved["inner"].copy()
        radius2 = saved["radius2"].copy()
    if indices.shape != (25,) or len(set(indices.tolist())) != 25:
        raise ValueError(f"{source} must hold 25 distinct proposal indices")
    if indices.tolist() != joint["focused"]["proposal_indices"]:
        raise ValueError(f"{source} proposal indices differ from joint_points.json")
    assert set(names) == set(table_names)
    assert values.shape == table.shape == (25, len(names))
    np.testing.assert_array_equal(values, table[:, [table_names.index(n) for n in names]])
    assert np.isfinite(values).all()
    original_cosmology = folder / "focused_25.txt"
    expected_cosmology = joint["focused"]["original_cosmology_table_sha256"]
    if digest(original_cosmology) != expected_cosmology:
        raise ValueError(f"{original_cosmology} differs from joint_points.json")
    np.testing.assert_array_equal(
        np.loadtxt(original_cosmology),
        table[:, [table_names.index(name) for name in COSMOLOGY]],
    )

    destination.mkdir(parents=True, exist_ok=True)
    cosmology = destination / "focused_25.txt"
    if cosmology != original_cosmology:
        shutil.copyfile(original_cosmology, cosmology)
    bank = destination / "focused_nuisance_25.npz"
    if bank != source:
        shutil.copyfile(source, bank)

    nla = update_info(yaml_load_file(str(ROOT / f"EXAMPLE_EVALUATE{nla_example}.yaml")))
    nla_names = list(Parameterization(nla["params"]).sampled_params())
    assert nla_names == [n for n in names if n not in TATT_ONLY]
    assert all(nla["params"][n]["value"] == 0.0 for n in TATT_ONLY)
    nla["sampler"]["evaluate"]["override"] = {
        name: yaml_load_file(str(folder / "benchmark.yaml"))["sampler"]["evaluate"]["override"][name]
        for name in nla_names
    }
    nla_dir = destination / "nla_projection"
    nla_dir.mkdir(exist_ok=True)
    nla_benchmark = nla_dir / "benchmark.yaml"
    nla_benchmark.write_text(yaml_dump(nla))
    nla_cosmology = nla_dir / "focused_25.txt"
    shutil.copyfile(cosmology, nla_cosmology)
    nla_bank = nla_dir / "focused_nuisance_25.npz"
    np.savez_compressed(
        nla_bank, names=nla_names,
        values=values[:, [names.index(n) for n in nla_names]],
        proposal_indices=indices, seed=seed, inner=inner, radius2=radius2,
        original_E5_table_sha256=digest(nla_cosmology),
        parent_bank_sha256=digest(bank), source_sha256=digest(source),
        benchmark_sha256=digest(nla_benchmark),
        nla_extra_json="{}", tatt_extra_json="{}",
    )
    record = {
        "probe": probe, "source_bank": str(source.relative_to(ROOT)),
        "source_sha256": digest(source),
        "published_joint_points_sha256": digest(folder / "joint_points.json"),
        "published_full_table_sha256": digest(full_table),
        "proposal_indices": indices.tolist(),
        "tatt_bank_sha256": digest(bank), "nla_bank_sha256": digest(nla_bank),
        "nla_example": f"EXAMPLE_EVALUATE{nla_example}.yaml",
    }
    (destination / "focused_nuisance_provenance.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    (nla_dir / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(probe, record["tatt_bank_sha256"], record["nla_bank_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        help="folder for the generated banks and provenance")
    parser.add_argument("--install", action="store_true",
                        help="write the banks into tests/fisher_reference")
    options = parser.parse_args()
    if options.install and options.output_dir is not None:
        parser.error("--install and --output-dir select different destinations")
    output_root = REFERENCE
    if not options.install:
        output_root = ROOT / "chains" / "prepare_native_banks"
    if options.output_dir is not None:
        output_root = options.output_dir
    build("shear", 5, output_root)
    build("3x2pt", 6, output_root)
