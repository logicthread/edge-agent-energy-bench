import fcntl
import importlib.util
import json
import time
from pathlib import Path

import pytest

from quant_frontier.common import canonical_hash, read_json, write_json


@pytest.fixture
def followup():
    path = Path(__file__).resolve().parents[1] / "scripts/profile_precision_followup.py"
    spec = importlib.util.spec_from_file_location("profile_precision_followup_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def session(tmp_path, followup):
    root = tmp_path / "session"
    phase = root / "runs/b1-c512-priority"
    jobs = phase / "jobs"
    jobs.mkdir(parents=True)
    config = {"quality": followup.QUALITY, "warmup_requests": 2, "repeats": 10}
    artifacts = {
        model: {
            "spec": {"id": model},
            "weights_sha256": "weights-" + model,
            "tokenizer_sha256": "tokenizer-" + model,
            "revision": "frozen",
        }
        for model, _ in followup.CASES
    }
    execution = {
        "config": config,
        "artifacts": artifacts,
        "data": {"sha256": "dataset"},
        "source_digest": "frozen-source",
        "device": {"uuid": "GPU-fixture"},
        "packages": {"torch": "frozen"},
        "max_vram_gib": 12,
    }
    run = {"signature": canonical_hash(execution), "execution": execution}
    write_json(phase / "run.json", run)
    rows = []
    for model, recipe in followup.CASES:
        task = canonical_hash(
            {
                "signature": run["signature"],
                "model_id": model,
                "recipe": recipe,
                "workload": followup.WORKLOAD,
            }
        )
        spec = {
            "task_id": task,
            "config": config,
            "artifact": artifacts[model],
            "data": execution["data"],
            "recipe": recipe,
            "workload": followup.WORKLOAD,
            "source_digest": execution["source_digest"],
            "execution_mode": "quiet_cached_artifacts",
            "gpu_uuid": "GPU-fixture",
            "max_vram_gib": 12,
        }
        write_json(jobs / f"{task}.json", spec)
        configuration = {
            "model": {
                "id": model,
                **{
                    k: artifacts[model][k]
                    for k in ["weights_sha256", "tokenizer_sha256", "revision"]
                },
            },
            "recipe": {"id": recipe},
            "workload": followup.WORKLOAD,
            "quality_protocol": followup.QUALITY,
            "data_sha256": "dataset",
            "source_digest": "frozen-source",
            "execution_mode": "quiet_cached_artifacts",
            "device": execution["device"],
            "runtime": execution["packages"],
        }
        rows.append(
            {
                "task_id": task,
                "configuration_id": canonical_hash(configuration),
                "configuration": configuration,
                "status": "complete",
                "energy_isolated": True,
                "measurements": [{"repeat": i} for i in range(10)],
                "quality": {
                    "ppl": {"token_ids_sha256": "tokens-" + model},
                    "arc": {"item_ids_sha256": "arc-ids"},
                },
            }
        )
    (phase / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(root / "controller-identity.json", {"stop_epoch": time.time() + 3600})
    write_json(root / "status.json", {"state": "done"})
    write_json(
        root / "controller-guard.json",
        {"cleanup_verified": True, "surviving_processes": [], "surviving_gpu_pids": []},
    )
    return root


def test_freezes_exact_selected_rows_and_specs_and_rejects_capture_reuse(session, followup):
    destination, manifest = followup.prepare(session)
    assert manifest["selected_cases"] == [list(case) for case in followup.CASES]
    source = session / "runs/b1-c512-priority"
    assert (destination / "results.jsonl").read_bytes() == (source / "results.jsonl").read_bytes()
    for job in (destination / "jobs").glob("*.json"):
        assert job.read_bytes() == (source / "jobs" / job.name).read_bytes()
    assert followup.prepare(session)[1] == manifest
    (destination / "nsight").mkdir()
    with pytest.raises(ValueError, match="Captures already started"):
        followup.prepare(session)


def test_rejects_coherent_but_wrong_workload_before_staging(session, followup):
    source = session / "runs/b1-c512-priority/results.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    rows[0]["configuration"]["workload"] = dict(followup.WORKLOAD, context_length=2048)
    rows[0]["configuration_id"] = canonical_hash(rows[0]["configuration"])
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="C512/B1/64"):
        followup.prepare(session)
    assert not (session / "diagnostics").exists()


def test_rejects_changed_weights_in_frozen_job(session, followup):
    job = next((session / "runs/b1-c512-priority/jobs").glob("*.json"))
    spec = read_json(job)
    spec["artifact"]["weights_sha256"] = "different-weights"
    write_json(job, spec)
    with pytest.raises(ValueError, match="Artifact differs"):
        followup.prepare(session)


def test_owner_lock_and_controller_cleanup_are_required(session, followup):
    with (session / "controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError), followup.ownership(session):
            pytest.fail("An active production owner must not be bypassed")
    write_json(session / "controller-guard.json", {"cleanup_verified": False})
    with pytest.raises(ValueError, match="cleanup is not verified"), followup.ownership(session):
        pytest.fail("Unverified cleanup must not be bypassed")


def test_explicit_deadline_cannot_extend_allocation(session, followup):
    cutoff = read_json(session / "controller-identity.json")["stop_epoch"]
    with pytest.raises(ValueError, match="allocation cutoff"):
        followup.check_deadline(session, cutoff + 1)


def test_outer_execution_uses_independent_existing_guard_and_900_second_cap(
    session, followup, monkeypatch
):
    import quant_frontier.profiling as profiling

    captured = {}

    def guarded(command, directory, name, seconds, env, gpu_uuid, absolute_end_epoch):
        captured.update(command=command, seconds=seconds, uuid=gpu_uuid, end=absolute_end_epoch)
        return {"returncode": 0, "cleanup_verified": True}

    monkeypatch.setattr(profiling, "_run", guarded)
    cutoff = read_json(session / "controller-identity.json")["stop_epoch"]
    followup.main(["--session", str(session), "--absolute-end-epoch", str(cutoff)])
    assert captured["seconds"] == 900
    assert captured["uuid"] == "GPU-fixture"
    assert "--_bounded" in captured["command"]
    child_end = float(captured["command"][captured["command"].index("--absolute-end-epoch") + 1])
    assert child_end < captured["end"] == cutoff
    assert child_end <= time.time() + 900
