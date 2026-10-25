import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def analyzer():
    spec = importlib.util.spec_from_file_location(
        "mixed_study_analysis",
        Path(__file__).parents[1] / "scripts/analyze_mixed_precision_study.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calibration_rows(tmp_path):
    gib = 2**30
    inventory = [
        {
            "name": f"model.layers.{i}.mlp.up_proj",
            "assigned_format": "nf4",
            "bf16_weight_bytes": gib,
            "weight_and_quant_metadata_bytes": int(fraction * gib),
        }
        for i, fraction in [(0, 0.6), (1, 0.2)]
    ]
    rows = []
    for name, recipe, blocks, nll, peak in [
        ("bf16", "bf16", [], 1.5, 8),
        ("nf4", "nf4", [], 2.0, 4),
        ("b0", "nf4", ["model.layers.0"], 1.8, 6),
        ("b1", "nf4", ["model.layers.1"], 1.7, 5),
    ]:
        row = {
            "task_id": name,
            "study_job_id": name,
            "campaign": "calibration",
            "evaluation_stage": "calibration",
            "status": "complete",
            "configuration": {
                "model": {"id": "falcon3-3b", "weights_sha256": "same"},
                "device": {},
                "runtime": {},
                "workload": {"batch_size": 1, "context_length": 512},
                "quality_protocol": {"arc_limit": 0},
                "source_digest": "same-source",
                "data_sha256": "same-data",
                "recipe": {"id": recipe, "keep_modules": blocks},
            },
            "quality": {
                "ppl": {
                    "nll": nll,
                    "ppl": 2.0,
                    "token_ids_sha256": "same-tokens",
                    "scored_tokens": 2047,
                }
            },
            "applied_policy": {
                "verified": True,
                "requested_keep_modules": blocks,
                "linear_module_inventory": inventory,
            },
            "memory": {
                "allocator_peak_bytes": peak * gib,
                "allocator_peak_reserved_bytes": peak * gib,
                "nvml_sampled_process_peak_bytes": peak * gib,
            },
        }
        path = tmp_path / "jobs" / name / "spec.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "evaluation_stage": "calibration",
                    "corpus_split": "train",
                    "corpus_sha256": "calibration-sha",
                }
            )
        )
        rows.append(row)
    return rows


def test_training_only_ranking_uses_weight_cost_not_nvml_shift_and_proposes_unvalidated_sets(
    tmp_path, analyzer
):
    rows = calibration_rows(tmp_path)
    # Arbitrarily favorable heldout quality cannot affect selection.
    rows.append(
        {
            "evaluation_stage": "heldout",
            "configuration": {"model": {"id": "falcon3-3b"}},
            "quality": {"ppl": {"nll": -1000}},
        }
    )
    ranking, proposal = analyzer.select(
        tmp_path / "results.jsonl",
        rows,
        model="falcon3-3b",
        corpus_sha256="calibration-sha",
        budgets=[5, 6],
        keep_counts=[1, 2],
    )
    assert ranking[0]["block"] == "model.layers.0"
    assert ranking[0]["predicted_additional_resident_weight_bytes"] == 2**30 - int(0.6 * 2**30)
    assert ranking[0]["observed_whole_worker_peak_GiB"] == 6  # Does not become the static cost.
    assert proposal["candidate_policies"][0]["recipe"]["keep_modules"] == ["model.layers.0"]
    assert set(proposal["candidate_policies"][1]["recipe"]["keep_modules"]) == {
        "model.layers.0",
        "model.layers.1",
    }
    assert not proposal["final_selection_frozen"]
    assert not proposal["selection_uses_heldout_test"]
    assert all(
        not p["hard_admission_under_requested_budget_validated"]
        for p in proposal["candidate_policies"]
    )
    assert all(p["predicted_deployment_peak_GiB"] is None for p in proposal["candidate_policies"])


def test_selector_rejects_wrong_training_corpus_and_duplicate_baselines(tmp_path, analyzer):
    rows = calibration_rows(tmp_path)
    with pytest.raises(ValueError, match="provenance"):
        analyzer.select(
            tmp_path / "results.jsonl", rows, model="falcon3-3b", corpus_sha256="test-sha"
        )
    with pytest.raises(ValueError, match="Exactly one fresh"):
        analyzer.select(
            tmp_path / "results.jsonl",
            rows + [rows[0]],
            model="falcon3-3b",
            corpus_sha256="calibration-sha",
        )


def test_skipped_phases_have_no_serving_peak(tmp_path, analyzer):
    rows = calibration_rows(tmp_path)
    rows[0]["phase_memory"] = {
        "performance": {"skipped": True, **rows[0]["memory"]},
        "ppl": rows[0]["memory"],
    }
    acquisitions, phases = analyzer.inventory(tmp_path / "results.jsonl", rows)
    assert acquisitions[0]["request_GPU_J_per_output_token"] is None
    assert next(row for row in phases if row["phase"] == "performance")["peak_GiB"] is None
    assert next(row for row in phases if row["phase"] == "ppl")["peak_GiB"] == 8


def test_gated_shared_train_calibration_has_no_energy_claim_and_requires_proof(tmp_path, analyzer):
    rows = calibration_rows(tmp_path)
    for row in rows:
        row.update(
            energy_isolated=False,
            no_performance_or_energy=True,
            shared_calibration_verified=True,
            measurements=[],
        )
    _ranking, proposal = analyzer.select(
        tmp_path / "results.jsonl",
        rows,
        model="falcon3-3b",
        corpus_sha256="calibration-sha",
        keep_counts=[1, 2],
    )
    assert proposal["shared_TRAIN_calibration_rows"] == 4
    assert not proposal["calibration_energy_or_serving_performance_claimed"]
    rows[-1]["shared_calibration_verified"] = False
    with pytest.raises(ValueError, match="gated shared-TRAIN"):
        analyzer.select(
            tmp_path / "results.jsonl", rows, model="falcon3-3b", corpus_sha256="calibration-sha"
        )
