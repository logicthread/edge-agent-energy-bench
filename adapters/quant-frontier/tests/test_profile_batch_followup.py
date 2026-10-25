import fcntl
import importlib.util
import json
import time
from pathlib import Path

import pytest

from quant_frontier.common import canonical_hash, read_json, write_json


@pytest.fixture
def helper():
    path = Path(__file__).resolve().parents[1] / "scripts/profile_batch_followup.py"
    spec = importlib.util.spec_from_file_location("profile_batch_followup_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sessions(tmp_path, helper):
    primary, campaign = tmp_path / "primary", tmp_path / "campaign"
    primary.mkdir()
    jobs = campaign / "runs" / helper.SOURCE_PHASE / "jobs"
    jobs.mkdir(parents=True)
    quality = {"batch_size": 4, "max_tokens": 32768, "stride": 256, "arc_limit": 128}
    config = {"quality": quality, "warmup_requests": 2, "repeats": 10}
    artifact = {
        "spec": {"id": "smollm3-3b"},
        "weights_sha256": "weights",
        "tokenizer_sha256": "tokenizer",
        "revision": "frozen",
    }
    execution = {
        "config": config,
        "artifacts": {"smollm3-3b": artifact},
        "data": {"sha256": "data"},
        "source_digest": helper.EXPECTED_SOURCE,
        "device": {"uuid": "GPU-fixture"},
        "packages": {"torch": "frozen"},
        "max_vram_gib": 12,
    }
    run = {"signature": canonical_hash(execution), "execution": execution}
    write_json(jobs.parent / "run.json", run)
    rows = []
    for recipe in helper.CASES:
        task = canonical_hash(
            {
                "signature": run["signature"],
                "model_id": "smollm3-3b",
                "recipe": recipe,
                "workload": helper.WORKLOAD,
            }
        )
        spec = {
            "task_id": task,
            "config": config,
            "artifact": artifact,
            "data": execution["data"],
            "recipe": recipe,
            "workload": helper.WORKLOAD,
            "source_digest": helper.EXPECTED_SOURCE,
            "execution_mode": "quiet_cached_matched_batch_quality",
            "gpu_uuid": "GPU-fixture",
            "max_vram_gib": 12,
        }
        write_json(jobs / (task + ".json"), spec)
        cfg = {
            "model": {
                "id": "smollm3-3b",
                **{
                    key: artifact[key] for key in ("weights_sha256", "tokenizer_sha256", "revision")
                },
            },
            "recipe": {"id": recipe},
            "workload": helper.WORKLOAD,
            "quality_protocol": quality | {"batching_protocol": helper.BATCH_PROTOCOL},
            "data_sha256": "data",
            "source_digest": helper.EXPECTED_SOURCE,
            "execution_mode": spec["execution_mode"],
            "device": {"uuid": "fixture"},
            "runtime": execution["packages"],
        }
        evidence = {
            "actual_forward_batch_sizes": [4, 4],
            "forward_batches": [{"filler_scored_tokens": 0}],
            "token_ids_sha256": "tokens",
            "item_ids_sha256": "items",
        }
        rows.append(
            {
                "task_id": task,
                "status": "complete",
                "energy_isolated": True,
                "measurements": [{"repeat": i} for i in range(10)],
                "configuration": cfg,
                "configuration_id": canonical_hash(cfg),
                "quality": {"ppl": evidence, "arc": evidence},
            }
        )
    (jobs.parent / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    cutoff = time.time() + 3600
    for session in (primary, campaign):
        write_json(session / "status.json", {"state": "done"})
        write_json(
            session / "controller-identity.json",
            {"stop_epoch": cutoff, "primary_session": str(primary)},
        )
        write_json(
            session / "controller-guard.json",
            {"cleanup_verified": True, "surviving_processes": [], "surviving_gpu_pids": []},
        )
    write_json(campaign / "campaign-exit.json", {"returncode": 0, "cleanup_verified": True})
    return primary, campaign, cutoff


def test_exact_b4_source_copies_and_reject_capture_reuse(sessions, helper):
    primary, campaign, _ = sessions
    destination, manifest = helper.prepare(primary, campaign)
    source = campaign / "runs" / helper.SOURCE_PHASE
    assert len(manifest["points"]) == 2
    assert (destination / "results.jsonl").read_bytes() == (source / "results.jsonl").read_bytes()
    for path in (destination / "jobs").glob("*.json"):
        assert path.read_bytes() == (source / "jobs" / path.name).read_bytes()
    (destination / "nsight").mkdir()
    with pytest.raises(ValueError, match="immutable"):
        helper.prepare(primary, campaign)


def test_rejects_false_actual_quality_batch_before_copy(sessions, helper):
    primary, campaign, _ = sessions
    path = campaign / "runs" / helper.SOURCE_PHASE / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["quality"]["ppl"]["actual_forward_batch_sizes"] = [1]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="forward evidence"):
        helper.prepare(primary, campaign)
    assert not (primary / "diagnostics").exists()


def test_deadline_clean_exit_and_shared_lock_admission(sessions, helper):
    primary, campaign, cutoff = sessions
    helper.admission(primary, campaign, cutoff)
    with pytest.raises(ValueError, match="cutoff"):
        helper.admission(primary, campaign, cutoff + 1)
    write_json(campaign / "campaign-exit.json", {"returncode": 7, "cleanup_verified": True})
    with pytest.raises(ValueError, match="cleanly"):
        helper.admission(primary, campaign, cutoff)
    with (primary / "controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError), helper.ownership(primary, campaign):
            pytest.fail("Active owner bypassed")


@pytest.mark.parametrize("systems_only,cap", [(False, 360), (True, 150)])
def test_independent_guard_inherits_locks_and_caps(
    sessions, helper, monkeypatch, systems_only, cap
):
    primary, campaign, cutoff = sessions
    monkeypatch.setattr(helper, "require_runtime", lambda *_: None)
    monkeypatch.setattr(helper, "require_idle", lambda *_: None)
    captured = {}

    class FakeProcess:
        pid = 12345

        def __init__(self, command, **kwargs):
            captured.update(command=command, **kwargs)
            path = Path(command[command.index("--status") + 1])
            write_json(
                path,
                {"cleanup_verified": True, "surviving_processes": [], "surviving_gpu_pids": []},
            )

        def wait(self, timeout):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(helper.subprocess, "Popen", FakeProcess)
    arguments = [
        "--session",
        str(primary),
        "--campaign",
        str(campaign),
        "--absolute-end-epoch",
        str(cutoff),
    ]
    if systems_only:
        arguments.append("--systems-only")
    helper.main(arguments)
    command = captured["command"]
    assert command[0] == "timeout"
    assert command[command.index("--gpu-uuid") + 1] == "GPU-fixture"
    assert len(captured["pass_fds"]) == 3
    assert cap - 10 < float(command[3]) <= cap - 4
    assert ("--systems-only" in command) == systems_only
    destination = primary / "diagnostics/batch-followup"
    assert read_json(destination / "collection-exit.json")["cleanup_verified"]
    assert read_json(destination / "launcher.json")["hard_end_epoch"] <= time.time() + cap


def test_diagnostics_can_follow_finished_campaign_cutoff_within_primary_slot(sessions, helper):
    primary, campaign, primary_cutoff = sessions
    identity_path = campaign / "controller-identity.json"
    identity = read_json(identity_path)
    identity["stop_epoch"] = time.time() - 60
    write_json(identity_path, identity)
    helper.admission(primary, campaign, primary_cutoff)
    with pytest.raises(ValueError, match="Deadline exceeds allocation cutoff"):
        helper.admission(primary, campaign, primary_cutoff + 1)
    identity["stop_epoch"] = primary_cutoff + 1
    write_json(identity_path, identity)
    with pytest.raises(ValueError, match="Campaign production cutoff"):
        helper.admission(primary, campaign, primary_cutoff)


def test_systems_only_runs_exact_workload_and_records_no_compute(sessions, helper, monkeypatch):
    import quant_frontier.profiling as profiling

    primary, campaign, _ = sessions
    destination, _manifest = helper.prepare(primary, campaign)
    monkeypatch.setattr(
        helper.shutil, "which", lambda name: "/fake/nsys" if name == "nsys" else None
    )
    monkeypatch.setattr(
        profiling, "_tool_version", lambda _: {"available": True, "version": "fixture"}
    )
    commands = []

    def run(command, directory, name, seconds, env, gpu_uuid=None, absolute_end_epoch=None):
        commands.append(command)
        assert seconds <= 40
        if name == "nsys":
            spec = read_json(Path(command[command.index("--spec") + 1]))
            source = next(
                row
                for row in map(json.loads, (destination / "results.jsonl").read_text().splitlines())
                if row["task_id"] == spec["task_id"]
            )
            (directory / "timeline.nsys-rep").write_bytes(b"fixture native report")
            write_json(
                directory / "timeline-workload.json",
                {
                    "task_id": spec["task_id"],
                    "recipe": source["configuration"]["recipe"],
                    "workload": spec["workload"],
                    "weights_sha256": spec["artifact"]["weights_sha256"],
                    "device": source["configuration"]["device"],
                    "phase": "all",
                    "decode_steps_profiled": 63,
                    "decode_tokens_profiled": 252,
                    "decode_start_context": 512,
                    "energy_and_latency_excluded_from_frontier": True,
                },
            )
        else:
            for suffix in ("cuda_gpu_kern_sum", "cuda_gpu_mem_time_sum", "nvtx_sum"):
                (directory / ("timeline-summary_" + suffix + ".csv")).write_text(
                    "fixture,header\n1,2\n"
                )
        return {"returncode": 0, "cleanup_verified": True}

    monkeypatch.setattr(profiling, "_run", run)
    helper.profile_systems_only(destination, time.time() + 135)
    profiles = [read_json(path) for path in (destination / "nsight").glob("*/profile.json")]
    assert len(profiles) == 2 and len(commands) == 4
    assert all(command[0] == "/fake/nsys" for command in commands)
    for record in profiles:
        assert record["systems_complete"] and record["systems_stats_complete"]
        assert record["workload_matches_frozen_spec"]
        assert record["ncu"] == {"returncode": None, "reason": "not_requested_time_budget"}
        assert not record["complete"] and record["systems_only"]
        assert record["native_systems_report_sha256"]
        assert len(record["systems_csv_sha256"]) == 3
