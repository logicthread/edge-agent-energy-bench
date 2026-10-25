import fcntl
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from quant_frontier.common import BudgetExpired, canonical_hash, read_json, write_json


@pytest.fixture
def diagnostic(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "energy_windows_test", scripts / "validate_energy_windows.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Clock:
    def __init__(self):
        self.value = 1000.0

    def now(self):
        return self.value


class FakeDeadline:
    def __init__(self, clock, seconds):
        self.clock = clock
        self.end = clock.value + seconds

    @property
    def remaining(self):
        return max(0, self.end - self.clock.value)

    def check(self):
        if self.remaining <= 0:
            raise BudgetExpired("Test allocation ended")


class Probe:
    def __init__(self):
        self.j = 0.0

    def read_joules(self):
        return self.j

    def other_pids(self):
        return []

    def temperature(self):
        return 50


class Backend:
    def __init__(self, clock, probe, duration, interrupt_at=None):
        self.clock, self.probe, self.duration = clock, probe, duration
        self.calls = []
        self.interrupt_at = interrupt_at

    def synchronize(self):
        pass

    def generate(self, rows, tokens, probe, idle, deadline):
        repeat = rows[0][0]
        self.calls.append(repeat)
        self.clock.value += self.duration
        self.probe.j += 1
        if len(self.calls) == self.interrupt_at:
            raise BudgetExpired("Interrupted inside a request")
        return {
            "output_tokens": tokens,
            "decode_tokens": tokens - 1,
            "generated_ids_sha256": str(repeat),
            "total_energy": {"raw_j": 1.0, "valid": True},
            "decode_energy": {"raw_j": 0.7, "valid": True},
            "prefill_energy": {"raw_j": 0.3, "valid": True},
        }


def measure(diagnostic, monkeypatch, tmp_path, duration=0.6, seconds=100, interrupt_at=None):
    clock = Clock()
    probe = Probe()
    backend = Backend(clock, probe, duration, interrupt_at)
    monkeypatch.setattr(diagnostic.time, "time", clock.now)
    monkeypatch.setattr(diagnostic.time, "perf_counter", clock.now)
    result, predicted = diagnostic.measure_block(
        backend,
        probe,
        {repeat: [[repeat] * 512] for repeat in range(10)},
        list(range(10)),
        FakeDeadline(clock, seconds),
        10 * duration,
        tmp_path / "block.json",
        ("smollm3-3b", "bf16"),
        0,
        {repeat: str(repeat) for repeat in range(10)},
    )
    return result, backend, predicted


def test_long_window_uses_full_cycle_and_exact_token_energy_arithmetic(
    diagnostic, monkeypatch, tmp_path
):
    block, backend, _ = measure(diagnostic, monkeypatch, tmp_path)
    assert backend.calls == list(range(10))
    assert block["status"] == "complete" and block["valid_comparison_block"]
    assert block["outer_duration_s"] == pytest.approx(6)
    assert block["output_tokens_completed_requests"] == 640
    assert block["outer_whole_request_j"] == block["sum_inner_whole_request_j"] == 10
    assert block["outer_whole_request_j_per_output_token"] == 10 / 640
    assert block["outer_minus_inner_j"] == 0
    assert all(event["generated_ids_match_primary"] for event in block["requests"])
    assert read_json(tmp_path / "block.json")["completed_cycles"] == 1


def test_fast_config_repeats_whole_cycles_until_five_seconds(diagnostic, monkeypatch, tmp_path):
    block, backend, _ = measure(diagnostic, monkeypatch, tmp_path, duration=0.2)
    assert backend.calls == list(range(10)) * 3
    assert block["completed_cycles"] == 3 and block["outer_duration_s"] >= 5
    assert block["sum_inner_whole_request_j"] == 30
    assert block["valid_comparison_block"]


def test_cycle_not_admitted_without_conservative_remaining_time(diagnostic, monkeypatch, tmp_path):
    block, backend, _ = measure(diagnostic, monkeypatch, tmp_path, seconds=2)
    assert backend.calls == []
    assert block["status"] == "partial" and "Insufficient" in block["reason"]
    assert read_json(tmp_path / "block.json")["requests"] == []
    assert not diagnostic.can_admit_cycle(5, 4)
    assert diagnostic.can_admit_cycle(10, 4)


def test_partial_inflight_request_preserved_without_invalid_token_rate(
    diagnostic, monkeypatch, tmp_path
):
    block, backend, _ = measure(diagnostic, monkeypatch, tmp_path, interrupt_at=4)
    assert len(backend.calls) == 4 and block["completed_requests"] == 3
    assert block["outer_whole_request_j"] == 4 and block["sum_inner_whole_request_j"] == 3
    assert block["interrupted_request"] and not block["cycle_complete"]
    assert block["outer_whole_request_j_per_output_token"] is None
    assert not block["valid_comparison_block"]
    assert len((tmp_path / "block.requests.jsonl").read_text().splitlines()) == 3


def test_configuration_contamination_cannot_reenter_comparison_summary(
    diagnostic, monkeypatch, tmp_path
):
    block, _, _ = measure(diagnostic, monkeypatch, tmp_path)
    block["configuration_valid"] = False
    assert not diagnostic.summarize_block(block)["valid_comparison_block"]


@pytest.mark.parametrize("pids", [[], [os.getpid()]])
def test_worker_allows_own_persistent_cuda_context(diagnostic, monkeypatch, pids):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        SimpleNamespace(
            nvmlInit=lambda: calls.append("init"),
            nvmlShutdown=lambda: calls.append("shutdown"),
            nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
            nvmlDeviceGetComputeRunningProcesses=lambda handle: [
                SimpleNamespace(pid=pid) for pid in pids
            ],
        ),
    )
    proof = diagnostic.require_exclusive_worker("GPU-test")
    assert proof["no_foreign_contexts"] and proof["gpu_compute_pids"] == pids
    assert proof["own_context_present"] == bool(pids)
    assert calls == ["init", "shutdown"]


def test_worker_rejects_foreign_cuda_context_and_shuts_down_nvml(diagnostic, monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        SimpleNamespace(
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: calls.append("shutdown"),
            nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
            nvmlDeviceGetComputeRunningProcesses=lambda handle: [
                SimpleNamespace(pid=os.getpid()),
                SimpleNamespace(pid=os.getpid() + 100000),
            ],
        ),
    )
    with pytest.raises(ValueError, match="Foreign GPU contexts"):
        diagnostic.require_exclusive_worker("GPU-test")
    assert calls == ["shutdown"]


@pytest.fixture
def frozen_session(tmp_path, diagnostic):
    session = tmp_path / "source"
    phase = session / "runs/b1-c512-priority"
    jobs = phase / "jobs"
    jobs.mkdir(parents=True)
    quality = {
        "batch_size": 1,
        "max_tokens": 32768,
        "stride": 256,
        "arc_limit": 128,
        "arc_primary": "acc_norm",
    }
    protocol = {"quality": quality, "warmup_requests": 2, "repeats": 10}
    artifacts = {
        model: {
            "spec": {"id": model},
            "weights_sha256": "weights-" + model,
            "tokenizer_sha256": "tokenizer-" + model,
            "revision": "frozen",
        }
        for model, _ in diagnostic.CASES
    }
    execution = {
        "config": protocol,
        "artifacts": artifacts,
        "data": {"sha256": "data"},
        "source_digest": "source",
        "device": {"uuid": "GPU-test"},
        "packages": {"torch": "exact"},
        "max_vram_gib": 12,
    }
    run = {"signature": canonical_hash(execution), "execution": execution}
    write_json(phase / "run.json", run)
    rows = []
    for model, recipe in diagnostic.CASES:
        task = canonical_hash(
            {
                "signature": run["signature"],
                "model_id": model,
                "recipe": recipe,
                "workload": diagnostic.WORKLOAD,
            }
        )
        spec = {
            "task_id": task,
            "artifact": artifacts[model],
            "config": protocol,
            "data": execution["data"],
            "recipe": recipe,
            "workload": diagnostic.WORKLOAD,
            "source_digest": "source",
            "execution_mode": "quiet_cached_artifacts",
            "gpu_uuid": "GPU-test",
            "max_vram_gib": 12,
        }
        write_json(jobs / f"{task}.json", spec)
        config = {
            "model": {
                "id": model,
                **{
                    key: artifacts[model][key]
                    for key in ("weights_sha256", "tokenizer_sha256", "revision")
                },
            },
            "recipe": {"id": recipe},
            "workload": diagnostic.WORKLOAD,
            "quality_protocol": quality,
            "data_sha256": "data",
            "runtime": execution["packages"],
            "source_digest": "source",
            "device": execution["device"],
            "execution_mode": "quiet_cached_artifacts",
        }
        rows.append(
            {
                "task_id": task,
                "configuration_id": canonical_hash(config),
                "configuration": config,
                "status": "complete",
                "energy_isolated": True,
                "measurements": [{"repeat": i} for i in range(10)],
            }
        )
    (phase / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(session / "controller-identity.json", {"stop_epoch": time.time() + 3600})
    write_json(session / "status.json", {"state": "done"})
    write_json(
        session / "controller-guard.json",
        {"cleanup_verified": True, "surviving_processes": [], "surviving_gpu_pids": []},
    )
    return session


def test_selection_freezes_all_eight_original_specs_and_refuses_source_mutation(
    diagnostic, frozen_session
):
    destination, selection, points = diagnostic.prepare(frozen_session)
    assert len(points) == 8 and selection["never_pool_with_decode_frontier"]
    assert (
        not selection["is_external_calibration"]
        and not selection["validates_phase_separated_decode"]
    )
    for _, _, path in points:
        assert path.read_bytes() == (destination / "jobs" / path.name).read_bytes()
    spec_path = points[0][2]
    changed = read_json(spec_path)
    changed["source_digest"] = "other-source"
    write_json(spec_path, changed)
    with pytest.raises(ValueError, match="source digest"):
        diagnostic.select(frozen_session)


def test_runtime_and_workload_changes_are_refused(diagnostic, frozen_session):
    path = frozen_session / "runs/b1-c512-priority/results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["configuration"]["runtime"] = {"torch": "changed"}
    rows[0]["configuration_id"] = canonical_hash(rows[0]["configuration"])
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Runtime"):
        diagnostic.select(frozen_session)


def test_primary_ownership_lock_prevents_overlap(diagnostic, frozen_session):
    with (frozen_session / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError), diagnostic.ownership(frozen_session):
            pytest.fail("A second diagnostic cannot acquire the active controller lock")


def test_wrapper_passes_absolute_bounded_deadline_to_independent_guard_and_exports(
    diagnostic, frozen_session, monkeypatch
):
    import quant_frontier.exporting as exporting
    import quant_frontier.profiling as profiling
    from quant_frontier.exporting import verify_metrics_zip

    deadline = time.time() + 1000
    captured = []
    events = []

    def bounded_run(command, destination, name, duration, env, **kwargs):
        captured.append((command, duration, kwargs))
        events.append("guardian_exited")
        return {"returncode": 0, "cleanup_verified": True}

    def idle(uuid):
        events.append("strict_idle")

    real_bundle = exporting.bundle_metrics

    def bundle(destination, output):
        proof = read_json(destination / "collection-exit-proof.json")
        assert proof["collection_process_exit_verified"] and proof["gpu_idle"]
        events.append("export")
        return real_bundle(destination, output)

    monkeypatch.setattr(diagnostic, "require_idle", idle)
    monkeypatch.setattr(profiling, "_run", bounded_run)
    monkeypatch.setattr(exporting, "bundle_metrics", bundle)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_energy_windows.py",
            "--session",
            str(frozen_session),
            "--absolute-end-epoch",
            str(deadline),
            "--budget-seconds",
            "600",
        ],
    )
    diagnostic.main()
    command, duration, kwargs = captured[0]
    assert duration <= 600
    assert kwargs["absolute_end_epoch"] == deadline and kwargs["gpu_uuid"] == "GPU-test"
    assert "--_bounded" in command
    assert float(command[command.index("--absolute-end-epoch") + 1]) <= deadline - 10
    archive = frozen_session / "diagnostics/energy-window-validation/metrics.zip"
    assert verify_metrics_zip(archive)["files"]
    assert events == ["strict_idle", "guardian_exited", "strict_idle", "export"]


def test_parent_exports_raw_results_but_rejects_unverified_post_exit_idle(
    diagnostic, frozen_session, monkeypatch
):
    import quant_frontier.profiling as profiling
    from quant_frontier.exporting import verify_metrics_zip

    calls = []

    def idle(uuid):
        calls.append(uuid)
        if len(calls) == 2:
            raise ValueError("Assigned GPU is not idle: [123]")

    monkeypatch.setattr(diagnostic, "require_idle", idle)
    monkeypatch.setattr(
        profiling, "_run", lambda *args, **kwargs: {"returncode": 0, "cleanup_verified": True}
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_energy_windows.py",
            "--session",
            str(frozen_session),
            "--absolute-end-epoch",
            str(time.time() + 1000),
        ],
    )
    with pytest.raises(ValueError, match="strict GPU idle"):
        diagnostic.main()
    destination = frozen_session / "diagnostics/energy-window-validation"
    proof = read_json(destination / "collection-exit-proof.json")
    assert not proof["gpu_idle"] and "not idle" in proof["gpu_idle_error"]
    assert proof["collection_process_exit_verified"]
    assert verify_metrics_zip(destination / "metrics.zip")["files"]


def test_guard_cleanup_exception_preserves_failure_proof_and_raw_archive(
    diagnostic, frozen_session, monkeypatch
):
    import quant_frontier.profiling as profiling
    from quant_frontier.exporting import verify_metrics_zip

    def failed_guard(command, destination, *args, **kwargs):
        write_json(
            destination / "collection-execution.json",
            {
                "returncode": 124,
                "cleanup_verified": False,
                "guard": {"surviving_processes": [123]},
            },
        )
        raise profiling.ProfilingCleanupError("Unverified cleanup")

    monkeypatch.setattr(diagnostic, "require_idle", lambda uuid: None)
    monkeypatch.setattr(profiling, "_run", failed_guard)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_energy_windows.py",
            "--session",
            str(frozen_session),
            "--absolute-end-epoch",
            str(time.time() + 1000),
        ],
    )
    with pytest.raises(profiling.ProfilingCleanupError, match="Unverified"):
        diagnostic.main()
    destination = frozen_session / "diagnostics/energy-window-validation"
    proof = read_json(destination / "collection-exit-proof.json")
    assert proof["gpu_idle"] and not proof["guardian_cleanup_verified"]
    assert not proof["collection_process_exit_verified"]
    assert verify_metrics_zip(destination / "metrics.zip")["files"]
