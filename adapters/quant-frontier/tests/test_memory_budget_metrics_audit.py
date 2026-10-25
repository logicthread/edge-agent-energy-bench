import copy
import csv
import importlib.util
import json
import math
from pathlib import Path

import pytest


@pytest.fixture
def auditor():
    spec = importlib.util.spec_from_file_location(
        "independent_budget_audit",
        Path(__file__).parents[1] / "scripts/audit_memory_budget_metrics.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture_session(tmp_path, auditor):
    session = tmp_path / "session"
    campaign = "model-heldout"
    raw_path = session / "campaigns" / campaign / "results.jsonl"
    csv_path = session / "analysis/model/heldout/acquisitions.csv"
    raw_path.parent.mkdir(parents=True)
    csv_path.parent.mkdir(parents=True)
    rows, tables = [], []
    gib = 2**30
    memory = {
        "allocator_peak_bytes": 2 * gib,
        "allocator_peak_reserved_bytes": 3 * gib,
        "nvml_sampled_process_peak_bytes": 4 * gib,
    }
    items = [
        {
            "id": "a",
            "target": 0,
            "prediction": 0,
            "prediction_norm": 0,
            "correct": True,
            "correct_norm": True,
        },
        {
            "id": "b",
            "target": 1,
            "prediction": 0,
            "prediction_norm": 0,
            "correct": False,
            "correct_norm": False,
        },
    ]
    for kind, nll in (("bf16", 1.0), ("nf4", 1.2)):
        recipe = {"id": kind, "keep_modules": [], "policy_id": "uniform-" + kind}
        config = {
            "model": {"id": "model", "revision": "pinned"},
            "device": {"uuid": "gpu"},
            "runtime": {"torch": "test"},
            "recipe": recipe,
            "workload": {"batch_size": 1, "context_length": 512, "new_tokens": 64},
            "quality_protocol": {"batch_size": 1},
            "source_digest": "same-source",
            "data_sha256": "same-data",
            "corpus": {"split": "test"},
            "applied_policy_hash": "policy-hash",
        }
        row = {
            "campaign": campaign,
            "study_job_id": kind,
            "task_id": kind,
            "evaluation_stage": "heldout",
            "status": "complete",
            "cleanup_verified": True,
            "energy_isolated": True,
            "quality_batch_verified": True,
            "energy_probe": {"available": True},
            "configuration": config,
            "configuration_id": auditor.canonical_hash(config),
            "max_vram_gib": 12,
            "applied_policy": {
                "verified": True,
                "policy_hash": "policy-hash",
                "policy_id": recipe["policy_id"],
                "requested_keep_modules": [],
                "linear_module_inventory": [],
                "module_class_dtype_hash": auditor.canonical_hash([]),
            },
            "memory": memory,
            "phase_memory": {phase: memory for phase in ("load", "performance", "ppl", "arc")},
            "quality": {
                "ppl": {
                    "nll": nll,
                    "ppl": math.exp(nll),
                    "nll_sum": nll * 2,
                    "scored_tokens": 2,
                    "token_ids_sha256": "same-tokens",
                    "blocks": [{"tokens": 2, "nll_sum": nll * 2}],
                },
                "arc": {
                    "acc": 0.5,
                    "acc_norm": 0.5,
                    "items": items,
                    "item_ids_sha256": auditor.canonical_hash(["a", "b"]),
                    "choice_token_ids_sha256": "same-choices",
                    "protocol": "same-protocol",
                },
            },
            "measurements": [
                {"total_energy": {"valid": True, "raw_j": 8}, "output_tokens": 2, "request_s": 1},
                {"total_energy": {"valid": True, "raw_j": 12}, "output_tokens": 8, "request_s": 3},
            ],
        }
        table = {
            "campaign": campaign,
            "study_job_id": kind,
            "evaluation_stage": "heldout",
            "comparison_group": auditor.canonical_hash(auditor.comparison_identity(row)),
            "status": "complete",
            "model_id": "model",
            "source_digest": "same-source",
            "recipe": kind,
            "policy_id": recipe["policy_id"],
            "kept_blocks": "[]",
            "same_checkpoint_baseline_status": "matched",
            "cleanup_verified": True,
            "policy_verified": True,
            "quality_batch_matches_workload": True,
            "nll": nll,
            "ppl": math.exp(nll),
            "scored_tokens": 2,
            "performance_requests": 2,
            "request_GPU_J_per_output_token": 2,
            "request_p50_ms": 2000,
            "actual_admission_cap_GiB": 12,
            "observed_whole_worker_peak_GiB": 4,
            "delta_NLL_vs_same_checkpoint_BF16": nll - 1,
            "delta_PPL_vs_same_checkpoint_BF16": math.exp(nll) - math.e,
        }
        table.update(
            {f"observed_{phase}_peak_GiB": 4 for phase in ("generation", "load", "ppl", "arc")}
        )
        rows.append(row)
        tables.append(table)
    raw_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tables[0]))
        writer.writeheader()
        writer.writerows(tables)
    return session, csv_path, raw_path, tables, rows


def test_independent_recalculation_and_corrupted_csv(auditor, tmp_path):
    session, csv_path, _, tables, _ = fixture_session(tmp_path, auditor)
    result = auditor.Audit(session).run()
    assert result["status"] == "passed", result["failures"]
    assert result["heldout_rows"] == 2
    assert result["independently_recomputed"][0]["metrics"]["request_GPU_J_per_output_token"] == 2
    assert result["independently_recomputed"][0]["metrics"]["request_p50_ms"] == 2000
    tables[1]["request_GPU_J_per_output_token"] = 99
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tables[0]))
        writer.writeheader()
        writer.writerows(tables)
    corrupted = auditor.Audit(session).run()
    assert corrupted["status"] == "failed"
    assert any(f["field"] == "csv.request_GPU_J_per_output_token" for f in corrupted["failures"])


def test_raw_arc_count_and_identity_corruption_are_rejected(auditor, tmp_path):
    session, _, raw_path, _, rows = fixture_session(tmp_path, auditor)
    rows = copy.deepcopy(rows)
    rows[1]["quality"]["arc"]["acc_norm"] = 1
    rows[1]["configuration"]["runtime"] = {"torch": "changed"}
    raw_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    result = auditor.Audit(session).run()
    assert result["status"] == "failed"
    failed = {f["field"] for f in result["failures"]}
    assert {
        "raw.configuration_id",
        "csv.comparison_group",
        "baseline.unique_fresh_bf16",
        "arc.acc_norm",
    } <= failed
