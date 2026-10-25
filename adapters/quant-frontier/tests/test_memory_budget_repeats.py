import copy
import fcntl
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def coordinator():
    path = Path(__file__).parents[1] / "scripts/run_memory_budget_repeats.py"
    spec = importlib.util.spec_from_file_location("memory_budget_repeats_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def original(tmp_path, coordinator):
    m = coordinator
    source, project = tmp_path / "original", tmp_path / "project"
    project.mkdir()
    (project / "scripts").mkdir()
    driver = project / "scripts/run_mixed_precision_campaign.py"
    driver.write_text("# synthetic driver; never executed\n")
    source.mkdir()
    runtime = {"python": "fixture", "torch": "fixture"}
    config = {
        "slot_start": "2030-01-01T18:00:00+05:30",
        "gpu_stop": "2030-01-01T19:55:00+05:30",
        "allocation_end": "2030-01-01T20:00:00+05:30",
        "max_vram_gib": 12,
        "device_index": 0,
        "source_digest": m.SOURCE,
        "project_root": str(project),
        "output_root": str(source.parent),
    }
    guard = {"cleanup_verified": True, "returncode": 0, "timed_out": False}
    for name, value in {
        "workflow-config.json": config,
        "workflow-state.json": {
            "finished_utc": "2030-01-01T13:00:00+00:00",
            "failure": "A later, unsupported Qwen job failed",
            "models": [
                {"model": "falcon3-3b", "status": "complete"},
                {"model": "qwen3-4b", "status": "failed"},
            ],
        },
        "controller-guard.json": guard,
        "status.json": {"state": "done"},
    }.items():
        m.write(source / name, value)
    for name in ("orchestrator.lock", "controller.lock", "diagnostic.lock"):
        (source / name).touch()
    model = "falcon3-3b"
    artifact = {
        "spec": {"id": model},
        "revision": "revision",
        "weights_sha256": "weights",
        "tokenizer_sha256": "tokenizer",
    }
    base = {"artifact": artifact, "data": {"sha256": "dataset"}}
    base_path = project / "configs/base.json"
    m.write(base_path, base)
    evidence = source / "analysis/train-evidence.json"
    m.write(evidence, {"split": "train", "heldout_used": False})
    jobs, output = [], []
    for kind, kept in (("bf16", []), ("nf4", []), ("nf4", ["model.layers.1"])):
        policy = "mixed" if kept else "uniform-" + kind
        job = {
            "id": model + "-" + policy,
            "model": model,
            "stage": "heldout",
            "max_vram_gib": 12,
            "budget_seconds": 300,
            "recipe": {"id": kind, "keep_modules": kept, "policy_id": policy},
            "workload": {"batch_size": 1, "context_length": 512, "new_tokens": 64},
        }
        jobs.append(job)
        quality = {"max_tokens": 32768, "stride": 256, "arc_limit": 128, "batch_size": 1}
        config_row = {
            "source_digest": m.SOURCE,
            "runtime": runtime,
            "model": artifact,
            "recipe": job["recipe"],
            "workload": job["workload"],
            "quality_protocol": quality,
        }
        row = {
            "study_job_id": job["id"],
            "task_id": "task-" + policy,
            "configuration_id": m.digest(config_row),
            "configuration": config_row,
            "evaluation_stage": "heldout",
            "status": "complete",
            "cleanup_verified": True,
            "energy_isolated": True,
            "energy_probe": {"available": True},
            "measurements": [{"total_energy": {"valid": True}} for _ in range(10)],
            "applied_policy": {"verified": True},
        }
        output.append(row)
        folder = source / "campaigns" / (model + "-heldout") / "jobs" / job["id"]
        m.write(
            folder / "spec.json",
            {
                "task_id": row["task_id"],
                "evaluation_stage": "heldout",
                "max_vram_gib": 12,
                "source_digest": m.SOURCE,
                "artifact": artifact,
                "data": base["data"],
                "artifacts_root": "/server/artifacts",
                "recipe": job["recipe"],
                "workload": job["workload"],
                "config": {"quality": quality, "repeats": 10, "warmup_requests": 2},
            },
        )
        m.write(
            folder / "audit.json",
            {
                "job": job,
                "runtime": runtime,
                "source_digest": m.SOURCE,
                "base_spec_path": str(base_path),
                "base_spec_sha256": m.file_hash(base_path),
            },
        )
        m.write(folder / "guard.json", guard | {"deadline_epoch": 1000, "finished_epoch": 720})
    plan = {
        "plan_role": "heldout",
        "actual_admission_cap_GiB": 12,
        "selection_uses_heldout_test": False,
        "heldout_quality_used_to_modify_policies": False,
        "development_evidence_attached": True,
        "jobs": jobs,
        "selection_evidence": [{"path": str(evidence), "sha256": m.file_hash(evidence)}],
    }
    path = source / "plans" / (model + "-heldout.json")
    m.write(path, plan)
    sha = m.file_hash(path)
    m.write(
        path.with_suffix(".json.freeze.json"),
        {
            "plan_sha256": sha,
            "bytes": path.stat().st_size,
            "policy_set_sha256": m.digest([j["recipe"] for j in jobs]),
            "fresh_control_order": ["bf16", "nf4"],
            "heldout_quality_used_for_selection": False,
        },
    )
    path.with_suffix(".json.sha256").write_text(sha + "  " + path.name + "\n")
    campaign = source / "campaigns" / (model + "-heldout")
    m.write(campaign / "plan.json", plan)
    m.write(
        campaign / "launcher.json",
        {
            "plan_sha256": sha,
            "runtime": runtime,
            "script_sha256": m.file_hash(driver),
        },
    )
    raw = "".join(json.dumps(row) + "\n" for row in output)
    (campaign / "results.jsonl").write_text(raw)
    (source / "results.jsonl").write_text(raw)
    args = SimpleNamespace(
        source_session=[source],
        session=tmp_path / "new",
        project_root=project,
        slot_start=config["slot_start"],
        gpu_stop="2030-01-01T19:42:00+05:30",
        allocation_end=config["allocation_end"],
        max_vram_gib=12,
        device_index=0,
        expected_source=m.SOURCE,
        execute=False,
        python_executable="/venv/bin/python",
        library_root=project / "library",
    )
    return args, source, path, runtime


def test_preview_is_read_only_and_keeps_campaigns_separate(coordinator, original, monkeypatch):
    args, source, plan_path, _runtime = original
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    monkeypatch.setattr(
        coordinator.subprocess,
        "run",
        lambda *_a, **_k: pytest.fail("CPU preview cannot launch subprocesses"),
    )
    result = coordinator.prepare(args)
    assert not args.session.exists()
    assert before == {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    assert [p["campaign"] for p in result["schedule"]] == ["falcon3-3b-rep02", "falcon3-3b-rep03"]
    assert "qwen3-4b" in result["unavailable_models"]
    assert all(p["plan_sha256"] == coordinator.file_hash(plan_path) for p in result["schedule"])
    commands = [coordinator.command(args, p, plan_path) for p in result["schedule"]]
    assert commands[0] != commands[1]
    assert all(cmd[cmd.index("--lock-root") + 1] == str(source) for cmd in commands)


def test_freeze_and_base_spec_mutations_are_rejected(coordinator, original):
    args, _source, path, _runtime = original
    original_bytes = path.read_bytes()
    plan = coordinator.read(path)
    plan["jobs"][-1]["recipe"]["keep_modules"] = ["model.layers.9"]
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Frozen plan"):
        coordinator.prepare(args)
    path.write_bytes(original_bytes)
    (args.project_root / "configs/base.json").write_text("{}")
    with pytest.raises(ValueError, match="Pinned base"):
        coordinator.prepare(args)


def test_observed_timeout_duration_not_booking_start_controls_admission(coordinator, original):
    args, _source, _path, _runtime = original
    point = coordinator.prepare(args)["schedule"][0]
    # Three guards each ran20s: (3*20)*1.5+60 cleanup/admission margin.
    assert point["required_estimated_seconds"] == 150
    assert coordinator.fits_campaign(point, stop_epoch=1000, now=850)
    assert not coordinator.fits_campaign(point, stop_epoch=1000, now=851)


def test_active_source_orchestration_lock_blocks_execution(coordinator, original):
    _args, source, _path, _runtime = original
    with (source / "orchestrator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError), coordinator.source_locks([source]):
            pytest.fail("Active original orchestration must block repetitions")


def test_recorded_live_orchestrator_is_rejected_even_after_it_releases_lock(coordinator, original):
    _args, source, _path, _runtime = original
    pid = os.getpid()
    birth = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    record = source.parent / ("orchestrator-" + source.name + ".json")
    coordinator.write(record, {"pid": pid, "birth_ticks": birth})
    with pytest.raises(ValueError, match="orchestrator is still alive"):
        coordinator.assert_recorded_orchestrators_stopped([source])


def test_failed_campaign_preserves_state_and_attempts_export_after_unlock(
    coordinator, original, monkeypatch
):
    args, source, _path, runtime = original
    args = copy.copy(args)
    args.execute = True
    monkeypatch.setattr(
        coordinator.time, "time", lambda: coordinator.instant(args.slot_start) + 100
    )
    monkeypatch.setitem(
        sys.modules, "quant_frontier.device", SimpleNamespace(package_versions=lambda: runtime)
    )
    monkeypatch.setitem(
        sys.modules,
        "quant_frontier.runner",
        SimpleNamespace(source_digest=lambda: coordinator.SOURCE),
    )
    calls = []

    def fake_run(_args, cmd, _log):
        calls.append(cmd)
        if cmd[1].endswith("run_mixed_precision_campaign.py"):
            raise ValueError("synthetic driver failure")
        # Export is attempted only after source orchestration lock releases.
        with (source / "orchestrator.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    monkeypatch.setattr(coordinator, "run", fake_run)
    with pytest.raises(ValueError, match="synthetic driver failure"):
        coordinator.execute(args)
    state = coordinator.read(args.session / "workflow-state.json")
    assert state["models"][0]["status"] == "failed"
    assert state["finished_utc"] and state["failure"]
    assert calls[-1][1].endswith("finalize_mixed_precision_export.py")
