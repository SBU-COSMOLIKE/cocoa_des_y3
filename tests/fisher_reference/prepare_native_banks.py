"""Build the 25-point native quadrature inputs from published Fisher draws.

Run from Cocoa/ with its environment active. The bounded sample archives in
projects/des_y3/chains are required only to regenerate these compact inputs.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil

from cobaya.input import update_info
from cobaya.parameterization import Parameterization
from cobaya.yaml import yaml_dump, yaml_load_file
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).resolve().parent
COSMOLOGY = ("As_1e9", "H0", "ns", "omegab", "omegam", "w", "w0pwa")
TATT_ONLY = ("DES_A2_1", "DES_BTA_1", "DES_A2_2")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def build(probe: str, source_name: str, nla_example: int) -> None:
    folder = REFERENCE / ("3x2pt" if probe == "3x2pt" else "")
    source = ROOT / "chains" / source_name / "fisher" / "bounded_samples.npz"
    selection = json.loads((folder / "focused_selection.json").read_text())
    provenance = json.loads((folder / "focused_provenance.json").read_text())
    assert digest(source) == selection["bounded_sample_sha256"]
    assert digest(source) == provenance["sample_archive_sha256"]
    full_table = folder / "focused_25_joint.txt"
    assert digest(full_table) == provenance["focused_table_sha256"]
    with full_table.open() as stream:
        table_names = stream.readline().removeprefix("# ").split()
    table = np.loadtxt(full_table)
    indices = np.asarray(selection["selected_archive_indices"], dtype=int)
    assert indices.shape == (25,) and len(set(indices)) == 25
    with np.load(source, allow_pickle=False) as saved:
        names = saved["names"].tolist()
        values = saved["values"][indices].copy()
        weights = saved["weights"][indices].copy()
    assert set(names) == set(table_names)
    assert values.shape == table.shape == (25, len(names))
    np.testing.assert_array_equal(values, table[:, [table_names.index(n) for n in names]])
    assert np.isfinite(values).all() and np.all(weights > 0)

    cosmology = folder / "focused_25.txt"
    np.savetxt(cosmology, table[:, [table_names.index(n) for n in COSMOLOGY]],
               fmt="%.17g", header=" ".join(COSMOLOGY))
    np.testing.assert_array_equal(np.loadtxt(cosmology),
                                  table[:, [table_names.index(n) for n in COSMOLOGY]])
    bank = folder / "focused_nuisance_25.npz"
    np.savez_compressed(
        bank, names=names, values=values, original_indices=indices,
        weights=weights, original_E5_table_sha256=digest(cosmology),
        full_E5_table_sha256=digest(full_table), source_sha256=digest(source),
        benchmark_sha256=digest(folder / "benchmark.yaml"),
        nla_extra_json="{}", tatt_extra_json="{}",
    )

    nla = update_info(yaml_load_file(str(ROOT / f"EXAMPLE_EVALUATE{nla_example}.yaml")))
    nla_names = list(Parameterization(nla["params"]).sampled_params())
    assert nla_names == [n for n in names if n not in TATT_ONLY]
    assert all(nla["params"][n]["value"] == 0.0 for n in TATT_ONLY)
    nla["sampler"]["evaluate"]["override"] = {
        name: yaml_load_file(str(folder / "benchmark.yaml"))["sampler"]["evaluate"]["override"][name]
        for name in nla_names
    }
    nla_dir = folder / "nla_projection"
    nla_dir.mkdir(exist_ok=True)
    nla_benchmark = nla_dir / "benchmark.yaml"
    nla_benchmark.write_text(yaml_dump(nla))
    nla_cosmology = nla_dir / "focused_25.txt"
    shutil.copyfile(cosmology, nla_cosmology)
    nla_bank = nla_dir / "focused_nuisance_25.npz"
    np.savez_compressed(
        nla_bank, names=nla_names,
        values=values[:, [names.index(n) for n in nla_names]],
        original_indices=indices, weights=weights,
        original_E5_table_sha256=digest(nla_cosmology),
        parent_bank_sha256=digest(bank), source_sha256=digest(source),
        benchmark_sha256=digest(nla_benchmark),
        nla_extra_json="{}", tatt_extra_json="{}",
    )
    record = {
        "probe": probe, "source_archive": str(source.relative_to(ROOT)),
        "source_sha256": digest(source),
        "published_selection_sha256": digest(folder / "focused_selection.json"),
        "published_full_table_sha256": digest(full_table),
        "original_indices": indices.tolist(), "positive_weights": True,
        "tatt_bank_sha256": digest(bank), "nla_bank_sha256": digest(nla_bank),
        "nla_example": f"EXAMPLE_EVALUATE{nla_example}.yaml",
    }
    (folder / "focused_nuisance_provenance.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    (nla_dir / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(probe, record["tatt_bank_sha256"], record["nla_bank_sha256"], flush=True)


if __name__ == "__main__":
    build("shear", "fisher_fkem225_tatt_shear_resume", 5)
    build("3x2pt", "fisher_fkem225_tatt_joint", 6)
