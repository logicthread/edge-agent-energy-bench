import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def supplement():
    path = Path(__file__).parents[1] / "scripts/build_session_supplement.py"
    spec = importlib.util.spec_from_file_location("session_supplement_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_idle_counter_observation_counts_updates_not_poll_samples(tmp_path, supplement):
    path = tmp_path / "counter.json"
    path.write_text(
        json.dumps(
            {
                "samples": [
                    [0, 10],
                    [0.01, 10],
                    [0.1, 20],
                    [0.11, 20],
                    [0.2, 30],
                    [0.3, 40],
                ]
            }
        )
    )
    observed = supplement.idle_counter_observation(path)
    assert observed["updates"] == 3
    assert observed["median_update_ms"] == pytest.approx(100)
    assert "not external calibration" in observed["interpretation"]


def test_report_refuses_tampered_raw_inputs_and_unaccounted_requests(tmp_path, supplement):
    raw = tmp_path / "raw.jsonl"
    raw.write_text("original measurement")
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    (analysis / "analysis.json").write_text(json.dumps({"valid_configurations": 1}))
    (analysis / "input-manifest.json").write_text(
        json.dumps({"inputs": [{"path": str(raw), "sha256": supplement.sha256(raw)}]})
    )
    pd.DataFrame([{"acquisition_id": "load-1", "repeat_count": 2}]).to_csv(
        analysis / "configurations.csv", index=False
    )
    pd.DataFrame([{"acquisition_id": "load-1"}]).to_csv(analysis / "repeats.csv", index=False)
    with pytest.raises(ValueError, match="Repeat table"):
        supplement.load_analysis(analysis)
    raw.write_text("modified measurement")
    with pytest.raises(ValueError, match="Raw analysis input missing or changed"):
        supplement.load_analysis(analysis)


def test_report_escapes_latex_special_characters(supplement):
    assert supplement.tex("B_4 & 50%") == r"B\_4 \& 50\%"
