import importlib.util
import json
from pathlib import Path

import pytest

from quant_frontier.common import canonical_hash, file_hash, write_json


@pytest.fixture
def module():
    path = Path(__file__).resolve().parents[1] / "scripts/profile_mixed_diagnostics.py"
    spec = importlib.util.spec_from_file_location("mixed_diagnostic_test", path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


@pytest.fixture
def source(module, tmp_path):
    root = tmp_path / "session"
    root.mkdir()
    campaign = root / "campaigns/falcon3-3b-heldout"
    campaign.mkdir(parents=True)
    (root / "plans").mkdir()
    write_json(
        root / "workflow-state.json",
        {
            "finished_utc": "2030-01-01T00:00:00Z",
            "failure": None,
            "models": [{"model": module.MODEL, "status": "complete"}],
        },
    )
    write_json(root / "status.json", {"state": "done"})
    guard = {
        "cleanup_verified": True,
        "returncode": 0,
        "surviving_processes": [],
        "surviving_gpu_pids": [],
    }
    write_json(root / "controller-guard.json", guard)
    evidence = root / "evidence.json"
    write_json(evidence, {"training_only": True})
    jobs, rows = [], []
    for index, case in enumerate(module.CASES):
        kind = "bf16" if index == 0 else "nf4"
        kept = [] if index < 2 else [f"model.layers.{i}" for i in range(8)]
        recipe = {"id": kind, "keep_modules": kept, "policy_id": case}
        job = {
            "id": case,
            "model": module.MODEL,
            "stage": "heldout",
            "recipe": recipe,
            "policy_origins": [case],
        }
        jobs.append(job)
        folder = campaign / "jobs" / case
        folder.mkdir(parents=True)
        task = str(index + 1) * 64
        artifact = {
            "spec": {"id": module.MODEL},
            "revision": "rev",
            "weights_sha256": "weights",
            "tokenizer_sha256": "tokenizer",
        }
        spec = {
            "task_id": task,
            "recipe": recipe,
            "artifact": artifact,
            "source_digest": module.SOURCE,
            "evaluation_stage": "heldout",
            "corpus_split": "test",
            "corpus_sha256": "test-data",
            "workload": module.WORKLOAD,
            "gpu_uuid": "GPU-test",
            "config": {"quality": module.QUALITY, "repeats": 10, "warmup_requests": 2},
        }
        config = {
            "device": {"uuid": "GPU-test"},
            "model": artifact["spec"]
            | {key: artifact[key] for key in ("revision", "weights_sha256", "tokenizer_sha256")},
            "recipe": recipe,
            "runtime": {"python": "test"},
            "source_digest": module.SOURCE,
            "workload": module.WORKLOAD,
            "quality_protocol": module.QUALITY,
            "corpus": {"split": "test", "sha256": "test-data"},
        }
        applied = {"verified": True, "policy_id": case, "requested_keep_modules": kept}
        applied["policy_hash"] = canonical_hash({"recipe": recipe, "applied": applied})
        row = {
            "task_id": task,
            "study_job_id": case,
            "evaluation_stage": "heldout",
            "status": "complete",
            "cleanup_verified": True,
            "configuration": config,
            "configuration_id": canonical_hash(config),
            "energy_isolated": True,
            "energy_probe": {"available": True},
            "measurements": [{"total_energy": {"valid": True}} for _ in range(10)],
            "quality_batch_verified": True,
            "applied_policy": applied,
            "quality": {
                "ppl": {"scored_tokens": 32767, "token_ids_sha256": "same-tokens"},
                "arc": {"items": [{} for _ in range(128)], "item_ids_sha256": "same-items"},
            },
        }
        rows.append(row)
        write_json(folder / "spec.json", spec)
        write_json(
            folder / "audit.json",
            {"job": job, "source_digest": module.SOURCE, "runtime": {"python": "test"}},
        )
        write_json(folder / "guard.json", guard)
        write_json(folder / "execution.json", {"started_epoch": 1900000000})
    rows[2]["paired_baselines"] = {
        kind: {key: rows[index][key] for key in ("task_id", "configuration_id")}
        for index, kind in enumerate(("bf16", "nf4"))
    }
    plan = {
        "plan_role": "heldout",
        "selection_uses_heldout_test": False,
        "heldout_quality_used_to_modify_policies": False,
        "development_evidence_attached": True,
        "selection_evidence": [{"path": str(evidence), "sha256": file_hash(evidence)}],
        "jobs": jobs,
    }
    plan_path = root / "plans/falcon3-3b-heldout.json"
    write_json(plan_path, plan)
    (campaign / "plan.json").write_bytes(plan_path.read_bytes())
    write_json(
        plan_path.with_suffix(".json.freeze.json"),
        {"plan_sha256": file_hash(plan_path), "prepared_utc": "2020-01-01T00:00:00Z"},
    )
    raw = "".join(json.dumps(row) + "\n" for row in rows)
    (root / "results.jsonl").write_text(raw)
    (campaign / "results.jsonl").write_text(raw)
    return root


def test_select_predeclared_origins_and_exact_copies(module, source, tmp_path):
    points = module.select(source, module.SOURCE, {"python": "test"})
    assert [p["case"] for p in points] == list(module.CASES)
    output = tmp_path / "diagnostics"
    before = (source / "results.jsonl").read_bytes()
    manifest = module.stage(output, points, source, [source], module.SOURCE, {"python": "test"}, {})
    assert (output / "results.jsonl").read_bytes() == before
    assert (source / "results.jsonl").read_bytes() == before
    for point in manifest["points"]:
        assert file_hash(output / "jobs" / (point["task_id"] + ".json")) == point["job_spec_sha256"]
    assert manifest["energy_and_latency_excluded_from_frontier"] is True
    with pytest.raises(ValueError, match="new diagnostic"):
        module.stage(output, points, source, [source], module.SOURCE, {}, {})


def test_matching_eight_block_heuristic_is_not_training_candidate(module):
    assert (
        module.policy_case(
            {
                "recipe": {"id": "nf4", "keep_modules": list(map(str, range(8)))},
                "policy_origins": ["predeclared-first-8-heuristic"],
            }
        )
        is None
    )


def test_source_runtime_and_mutated_selection_are_rejected(module, source):
    with pytest.raises(ValueError, match="runtime"):
        module.select(source, module.SOURCE, {"python": "different"})
    with pytest.raises(ValueError, match="digest"):
        module.select(source, "other-source", {"python": "test"})
    (source / "evidence.json").write_text("modified")
    with pytest.raises(ValueError, match="evidence differs"):
        module.select(source, module.SOURCE, {"python": "test"})


def test_active_workflow_lock_blocks_before_gpu(module, source):
    import fcntl

    with (source / "orchestrator.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="lock held"):
            with module.quiescent([source]):
                pytest.fail("Cannot admit diagnostics while workflow is active")


def test_owned_births_and_process_commands_block(module, source):
    write_json(source / "detached-test.json", {"owned_processes": {"123": 55}})
    with pytest.raises(ValueError, match="Live session producer"):
        module.assert_no_writers([source], {123: {"birth": 55, "state": "S", "command": "python"}})
    module.assert_no_writers([source], {123: {"birth": 56, "state": "S", "command": "unrelated"}})
    with pytest.raises(ValueError, match="Live session producer"):
        module.assert_no_writers(
            [source],
            {456: {"state": "S", "command": f"python run_memory_budget_study.py {source}"}},
        )


def test_explicit_window_and_cleanup_validation(module, tmp_path):
    with pytest.raises(ValueError, match="timezone"):
        module.instant("2030-01-01T18:00:00")
    assert module.validate_window(100, 1000, 1300, 540, now=200) == 740
    with pytest.raises(ValueError, match="Outside slot"):
        module.validate_window(100, 1000, 1300, 540, now=950)
    with pytest.raises(ValueError, match="cleanup incomplete"):
        module.validate_profile_cleanup(tmp_path)
    path = tmp_path / "nsight/task/nsys-guard.json"
    path.parent.mkdir(parents=True)
    write_json(path, {"cleanup_verified": True, "returncode": 0})
    assert len(module.validate_profile_cleanup(tmp_path)) == 1
    write_json(path, {"cleanup_verified": True, "returncode": 124, "timed_out": True})
    with pytest.raises(ValueError, match="cleanup incomplete"):
        module.validate_profile_cleanup(tmp_path)
