"""Check the DES Y3 handoff from broad scores and native scans to later stages.

Later stages read stored rows, masks and numerical settings. These tests
exercise that transfer without running a full survey scan.
From an activated Cocoa directory run

    python -m pytest -q projects/des_y3/tests/data_vector/test_run_records.py
"""

import json
from pathlib import Path

import numpy as np
import pytest


def test_score_writer_and_consumers_share_a_folder(tmp_path):
    """Exercise the actual Stage 4 output location without building a model."""
    import cocoa_test_utils as u
    from shared_test_units.worker_process import run_worker

    runner = Path(__file__).with_name("run_numerical_accuracy.sh")
    script = """
RUN_DIR="$1"
TESTS_DIR="$RUN_DIR/tests"
DATA_VECTOR_DIR="$TESTS_DIR/data_vector"
RUN_DATA_VECTOR_DIR="$DATA_VECTOR_DIR"
RUN_FIGURES_DIR="$RUN_DATA_VECTOR_DIR/figures"
RANKS=2
THREADS=5
begin_stage () { [ "$1" = 4 ]; }
run_step () {
    if [ "$1" = nmodels ]; then
        printf '%s\\n' "${COCOA_ACCURACY_NMODELS_FIGURES:?}"
    fi
}
source "$2"
"""
    run = run_worker(
        ["bash", "-c", script, "test", str(tmp_path), str(runner)],
        capture_output=True,
        text=True,
        check=True,
    )
    expected = tmp_path / "tests" / u.EXAMPLES["example2"]["nmodels_broad_scores"]
    assert Path(run.stdout.strip()) == expected.parent


def test_cost_scores_match_both_coordinates():
    """Held points can share Omega_m, so check their bias ratios too."""
    from test_accuracy import validate_cost_scores

    center = {"As_1e9": 2.0, "DES_B1_1": 1.0}
    points = [
        {"omegam": 0.3, "As_1e9": 2.0, "DES_B1_1": 1.0},
        {"omegam": 0.3, "As_1e9": 2.0, "DES_B1_1": 2.0},
    ]
    scores = np.array([[0.3, 1.0, 0.1], [0.3, 4.0, 0.2]])
    validate_cost_scores(scores=scores, points=points, center=center)
    with pytest.raises(ValueError, match="coordinates"):
        validate_cost_scores(scores=scores[::-1], points=points, center=center)
    for column, value in ((0, 0.2), (2, -1.0), (2, np.nan)):
        invalid = scores.copy()
        invalid[0, column] = value
        with pytest.raises(ValueError):
            validate_cost_scores(scores=invalid, points=points, center=center)


@pytest.mark.parametrize("probe", ["shear", "3x2pt"])
def test_table1_keeps_the_selected_native_row(probe, tmp_path):
    """Combine an actual grid-only selection with the high CAMB transfer range."""
    from test_w0wa_accuracy import accuracy_driver as accuracy
    from score_w0wa_table1_post import table1_setting

    info, like = accuracy.configuration(probe=probe)
    ladder, finer = accuracy.candidates(info=info, like=like, probe=probe)
    scan = accuracy.cosmolike_post_settings(
        info=info, like=like, probe=probe, finer=finer,
    )
    high = dict(ladder)["high"]
    selected = scan["candidates"][0]
    record = {"post_label": "grid", "post_controls": selected}
    path = tmp_path / probe / "cosmolike_postprocessing.json"
    path.parent.mkdir()
    path.write_text(json.dumps(record))
    setting, label = table1_setting(probe=probe, ladder=ladder, output_root=tmp_path)
    assert label == "grid"
    assert setting["camb"] == high["camb"]
    native = setting["likelihood"]
    for key in accuracy.NATIVE_NUMERICAL:
        if key != "kmax_boltzmann":
            assert native[key] == selected["likelihood"][key]
    target = high["likelihood"]
    assert native["accuracyboost"] * native["kmax_boltzmann"] == (
        target["accuracyboost"] * target["kmax_boltzmann"]
    )
    selected["likelihood"]["IA_model"] = -1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="IA_model"):
        table1_setting(probe=probe, ladder=ladder, output_root=tmp_path)
