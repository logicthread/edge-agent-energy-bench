import csv
import importlib.util
import json
from pathlib import Path

import pytest

from quant_frontier.common import canonical_hash, read_json, write_json


@pytest.fixture
def analyzer():
    path = Path(__file__).resolve().parents[1] / "scripts/analyze_energy_windows.py"
    spec = importlib.util.spec_from_file_location("energy_analysis_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def inputs(tmp_path, analyzer):
    directory = tmp_path / "diagnostic"
    directory.mkdir()
    primary_path = tmp_path / "primary.jsonl"
    case = ["falcon3-3b", "nf4"]
    config = {
        "model": {"id": case[0]},
        "recipe": {"id": case[1]},
        "workload": {"batch_size": 1, "context_length": 512, "new_tokens": 64},
        "source_digest": "frozen-source",
        "runtime": {"torch": "frozen"},
        "device": {"uuid": "uuid"},
    }
    probe = {"available": True, "source": "nvml", "domain": "gpu_device"}
    primary = {
        "configuration": config,
        "configuration_id": canonical_hash(config),
        "task_id": "original-task",
        "status": "complete",
        "energy_isolated": True,
        "energy_probe": probe,
        "measurements": [
            {
                "repeat": i,
                "output_tokens": 64,
                "total_energy": {"valid": True, "raw_j": 2},
                "generated_ids_sha256": canonical_hash(i),
            }
            for i in range(10)
        ],
    }
    primary_path.write_text(json.dumps(primary) + "\n")
    blocks = []
    for index in range(3):
        outer = 11 + index
        requests = [
            {
                "purpose": analyzer.PURPOSE,
                "case": case,
                "block": index,
                "cycle": 0,
                "repeat": i,
                "input_tokens": 512,
                "output_tokens": 64,
                "total_energy": {"valid": True, "raw_j": 1},
                "generated_ids_sha256": canonical_hash(i),
                "generated_ids_match_primary": True,
                "prompt_token_ids_sha256": canonical_hash([i]),
            }
            for i in range(10)
        ]
        blocks.append(
            {
                "purpose": analyzer.PURPOSE,
                "case": case,
                "block": index,
                "status": "complete",
                "requests": requests,
                "energy_isolated": True,
                "outer_duration_s": 6,
                "interrupted_request": False,
                "outer_start_j": 100,
                "outer_end_j": 100 + outer,
                "outer_energy": {"valid": True, "raw_j": outer},
                "completed_requests": 10,
                "completed_cycles": 1,
                "output_tokens_completed_requests": 640,
                "sum_inner_whole_request_j": 10,
                "outer_whole_request_j": outer,
                "sum_inner_whole_request_j_per_output_token": 10 / 640,
                "outer_whole_request_j_per_output_token": outer / 640,
                "outer_minus_inner_j": outer - 10,
                "outer_minus_inner_fraction": (outer - 10) / outer,
                "valid_comparison_block": True,
            }
        )
    result = {
        "case": case,
        "status": "diagnostic_complete",
        "primary_configuration_id": primary["configuration_id"],
        "primary_configuration": config,
        "source_task_id": primary["task_id"],
        "device": {"uuid": "GPU-uuid"},
        "energy_probe": probe,
        "memory": {
            "allocator_peak_bytes": 3 * 1024**3,
            "nvml_sampled_process_peak_bytes": 4 * 1024**3,
        },
        "max_vram_gib": 12,
        "process_isolation_known": True,
        "observed_other_pids": [],
        "prompt_cycle_order": list(range(10)),
        "prompt_token_ids_sha256": {str(i): canonical_hash([i]) for i in range(10)},
    }
    (directory / "results.jsonl").write_text(json.dumps(result) + "\n")
    write_json(directory / "whole-request-blocks.json", blocks)
    write_json(
        directory / "selection.json",
        {
            "purpose": analyzer.PURPOSE,
            "never_pool_with_decode_frontier": True,
            "source_digest": config["source_digest"],
            "runtime": config["runtime"],
            "gpu_uuid": "GPU-uuid",
            "cases": [case],
            "blocks_per_loaded_config": 3,
            "script_sha256": "frozen-helper",
            "points": [
                {"task_id": primary["task_id"], "configuration_id": primary["configuration_id"]}
            ],
        },
    )
    fields = [key for key in blocks[0] if key != "requests"]
    with (directory / "whole-request-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(blocks)
    return directory, primary_path


def test_recomputes_whole_window_arithmetic_and_descriptive_same_load_summary(analyzer, inputs):
    audit = analyzer.analyze(*inputs)
    assert len(audit["blocks"]) == 3
    assert all(row["eligible_descriptive_comparison"] for row in audit["blocks"])
    block = audit["blocks"][0]
    assert block["outer_whole_request_j_per_output_token"] == 11 / 640
    assert block["sum_inner_whole_request_j_per_output_token"] == 10 / 640
    assert block["outer_vs_primary_pct"] == pytest.approx(-45)
    assert block["sum_inner_vs_primary_pct"] == pytest.approx(-50)
    group = audit["configuration_summaries"][0]
    assert group["outer_j_per_output_token_descriptive"]["mean"] == 12 / 640
    assert group["outer_j_per_output_token_descriptive"]["min"] == 11 / 640
    assert group["outer_j_per_output_token_descriptive"]["max"] == 13 / 640
    assert group["all_expected_blocks_eligible"]
    assert "independent model reloads" in analyzer.markdown(audit)
    assert "ci95" not in json.dumps(audit) and "decode_j_per_token" not in json.dumps(audit)


@pytest.mark.parametrize(
    ("field", "value", "issue"),
    [
        ("outer_duration_s", 4.9, "outer_window_short_or_unknown"),
        ("interrupted_request", True, "incomplete_cycle_or_inflight_request"),
        ("energy_isolated", False, "isolation_unverified_or_foreign_context"),
        ("configuration_valid", False, "configuration_marked_invalid"),
        ("outer_end_j", 999, "outer_counter_delta_mismatch_or_missing"),
    ],
)
def test_invalid_or_partial_blocks_are_retained_and_excluded(analyzer, inputs, field, value, issue):
    directory, primary = inputs
    blocks = read_json(directory / "whole-request-blocks.json")
    blocks[0][field] = value
    write_json(directory / "whole-request-blocks.json", blocks)
    audit = analyzer.analyze(directory, primary)
    assert len(audit["blocks"]) == 3
    assert issue in audit["blocks"][0]["issues"]
    assert not audit["blocks"][0]["eligible_descriptive_comparison"]
    assert audit["configuration_summaries"][0]["eligible_blocks"] == 2


def test_output_hash_is_independently_checked_even_when_recorded_match_true(analyzer, inputs):
    directory, primary = inputs
    blocks = read_json(directory / "whole-request-blocks.json")
    blocks[0]["requests"][0]["generated_ids_sha256"] = "different"
    write_json(directory / "whole-request-blocks.json", blocks)
    audit = analyzer.analyze(directory, primary)
    assert not audit["blocks"][0]["output_hashes_match_primary"]
    assert "generated_output_hash_mismatch_or_unknown" in audit["blocks"][0]["issues"]


def test_summary_csv_cannot_silently_disagree(analyzer, inputs):
    directory, primary = inputs
    path = directory / "whole-request-summary.csv"
    text = path.read_text()
    path.write_text(text.replace(str(11 / 640), "100", 1))
    audit = analyzer.analyze(directory, primary)
    assert "csv_summary_missing_or_disagrees" in audit["blocks"][0]["issues"]


def test_foreign_pid_and_exceeded_cap_invalidate_all_blocks_from_load(analyzer, inputs):
    directory, primary = inputs
    path = directory / "results.jsonl"
    result = json.loads(path.read_text())
    result["observed_other_pids"] = [123]
    result["memory"]["nvml_sampled_process_peak_bytes"] = 13 * 1024**3
    path.write_text(json.dumps(result) + "\n")
    audit = analyzer.analyze(directory, primary)
    assert audit["configuration_summaries"][0]["eligible_blocks"] == 0
    assert all("peak_cap_unverified_or_exceeded" in b["issues"] for b in audit["blocks"])


def test_source_identity_mismatch_is_not_paired_with_primary(analyzer, inputs):
    directory, primary = inputs
    selection = read_json(directory / "selection.json")
    selection["source_digest"] = "different"
    write_json(directory / "selection.json", selection)
    audit = analyzer.analyze(directory, primary)
    assert all("source_runtime_or_workload_mismatch" in b["issues"] for b in audit["blocks"])


def test_duplicate_blocks_rejected(analyzer, inputs):
    directory, primary = inputs
    blocks = read_json(directory / "whole-request-blocks.json")
    write_json(directory / "whole-request-blocks.json", blocks + [blocks[0]])
    with pytest.raises(ValueError, match="Duplicate raw block"):
        analyzer.analyze(directory, primary)
