"""Tests for profiler counters, independent deadlines, and owned process cleanup."""

import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src"


def load_copy(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def profiler():
    return load_copy("quant_frontier.profiling_next_test", ROOT / "quant_frontier/profiling.py")


@pytest.fixture
def guardian():
    return load_copy("profiler_guard_next_test", ROOT / "quant_frontier/profiler_guard.py")


LONG = """==PROF== Connected to process
"ID","Range Name","Metric Name","Metric Unit","Metric Value"
"0","decode","dram__bytes_op_read.sum","byte","1,024"
"0","decode","dram__bytes_op_write.sum","byte","128"
"0","decode","gpu__time_duration.sum","nsecond","512"
"1","decode","dram__bytes_op_read.sum","byte","256"
"""
WIDE = """==PROF== Raw page
"ID","Process ID","dram__bytes_op_read.sum","dram__bytes_op_write.sum","gpu__time_duration.sum"
"","","byte","byte","ns"
"0","1234","1,024","128","512"
"1","1234","256","32","128"
"""


def test_long_and_wide_match_base_units(profiler):
    parsed = profiler.parse_ncu_metrics(LONG)
    assert parsed["layout"] == "long_metric_rows"
    assert parsed["metrics"] == {
        "dram__bytes_op_read.sum": 1280,
        "dram__bytes_op_write.sum": 128,
        "gpu__time_duration.sum": 512,
    }
    wide = profiler.parse_ncu_metrics(WIDE)
    assert wide["layout"] == "raw_wide_columns"
    assert wide["metrics"]["dram__bytes_op_read.sum"] == 1280
    assert wide["metrics"]["gpu__time_duration.sum"] == 640
    assert wide["units"]["gpu__time_duration.sum"] == "ns"


@pytest.mark.parametrize("unit", ["Kbyte", "Mbyte", "cycle", "", "msecond"])
def test_unknown_scaled_or_missing_units_are_unavailable(profiler, unit):
    invalid = LONG.replace('"byte"', f'"{unit}"')
    assert "dram__bytes_op_read.sum" not in profiler.parse_ncu_csv(invalid)
    assert profiler.parse_ncu_metrics(invalid)["errors"]


def test_nonfinite_negative_and_conflicting_units_are_rejected(profiler):
    for invalid in ("nan", "inf", "-1"):
        text = LONG.replace('"1,024"', f'"{invalid}"')
        assert "dram__bytes_op_read.sum" not in profiler.parse_ncu_csv(text)
    assert profiler.parse_ncu_csv("==ERROR== Profiling permission denied") == {}
    assert profiler.parse_ncu_csv(WIDE.replace('"","","byte","byte","ns"\n', "")) == {}


def test_working_ncu_cli_retains_single_cached_step_and_raw_base_output(profiler, tmp_path):
    base = [sys.executable, "scripts/nsight_workload.py", "--spec", "immutable.json"]
    command = profiler.ncu_command("/ncu", base, tmp_path, "read", "write")
    for option in (
        "--target-processes=application-only",
        "--replay-mode=app-range",
        "--nvtx",
        "--nvtx-include=decode/",
        "--disable-extra-suffixes",
        "--import-sass=no",
        "--page=raw",
        "--print-units=base",
        "--phase=decode",
    ):
        assert option in command
    assert "--export" in command and "--launch-count=1" in command
    assert base == command[command.index(sys.executable) : command.index(sys.executable) + 4]


def matching_spec():
    return {
        "task_id": "task",
        "workload": {"batch_size": 2, "new_tokens": 64},
        "artifact": {"weights_sha256": {"model.safetensors": "abc"}},
    }


def test_existing_raw_profiles_are_preserved_without_launching_tools(
    profiler, tmp_path, monkeypatch
):
    (tmp_path / "results.jsonl").write_text('{"status":"complete","task_id":"existing"}\n')
    saved = tmp_path / "nsight/existing/profile.json"
    saved.parent.mkdir(parents=True)
    saved.write_text('{"original":"measurement"}\n')
    before = saved.read_bytes()

    def never_run(*args, **kwargs):
        raise AssertionError("A repeat must not launch profiling or overwrite measurements")

    monkeypatch.setattr(profiler, "_run", never_run)
    monkeypatch.setattr(profiler, "_tool_version", lambda path: {})
    with pytest.raises(ValueError, match="fresh results directory"):
        profiler.profile_completed(tmp_path)
    assert saved.read_bytes() == before


def stage_counter_files(tmp_path, spec):
    (tmp_path / "decode.ncu-rep").write_bytes(b"completed native report")
    (tmp_path / "decode-workload.json").write_text(
        json.dumps(
            {
                "task_id": spec["task_id"],
                "phase": "decode",
                "workload": spec["workload"],
                "weights_sha256": spec["artifact"]["weights_sha256"],
                "decode_steps_profiled": 1,
                "decode_tokens_profiled": spec["workload"]["batch_size"],
                "energy_and_latency_excluded_from_frontier": True,
            }
        )
    )


def test_native_import_recovers_missing_csv_with_sha_provenance(profiler, monkeypatch, tmp_path):
    spec = matching_spec()
    stage_counter_files(tmp_path, spec)
    calls = []

    def fake_run(command, *args, **kwargs):
        calls.append(command)
        Path(command[command.index("--log-file") + 1]).write_text(WIDE)
        return {"returncode": 0, "cleanup_verified": True, "command": command}

    monkeypatch.setattr(profiler, "_run", fake_run)
    record = {"ncu": {"returncode": 0}, "complete": False}
    profiler.recover_counters(
        "ncu",
        tmp_path,
        record,
        spec,
        *("dram__bytes_op_read.sum", "dram__bytes_op_write.sum", time.time() + 20, os.environ),
    )
    assert record["complete"]
    assert record["decode_dram_bytes_per_token"] == (1280 + 160) / 2
    assert record["profiled_range_bandwidth_gb_s"] == (1280 + 160) / 640
    assert record["native_report_sha256"] == hashlib.sha256(b"completed native report").hexdigest()
    assert record["counter_csv_sha256"] == hashlib.sha256(WIDE.encode()).hexdigest()
    assert record["recovery_does_not_execute_gpu"]
    assert "--import" in calls[0] and "--page=raw" in calls[0]
    assert "scripts/nsight_workload.py" not in calls[0]


@pytest.mark.parametrize("failure", ["failed_capture", "mismatched_spec", "wrong_units"])
def test_failed_or_unmatched_counters_never_become_complete(profiler, tmp_path, failure):
    spec = matching_spec()
    stage_counter_files(tmp_path, spec)
    (tmp_path / "decode-counters.csv").write_text(WIDE)
    record = {"ncu": {"returncode": 0}, "complete": False}
    if failure == "failed_capture":
        record["ncu"]["returncode"] = 1
    elif failure == "mismatched_spec":
        spec["task_id"] = "different"
    else:
        (tmp_path / "decode-counters.csv").write_text(WIDE.replace('"ns"', '"cycle"'))
    profiler.recover_counters(
        "ncu",
        tmp_path,
        record,
        spec,
        *("dram__bytes_op_read.sum", "dram__bytes_op_write.sum", time.time() + 1, os.environ),
    )
    assert not record["complete"]
    assert "decode_dram_bytes_per_token" not in record


def test_guard_ownership_excludes_ancestors_and_recycled_unrelated_pids(guardian):
    def row(parent, group, birth):
        return {"parent": parent, "group": group, "birth": birth, "state": "S"}

    table = {
        1: row(0, 1, 1),
        10: row(1, 10, 2),
        11: row(10, 10, 3),
        12: row(11, 10, 4),
        13: row(11, 99, 5),
        20: row(1, 20, 6),
    }
    owned = {}
    guardian.discover_owned(table, owned, 11, 10)
    assert owned == {12: 4, 13: 5}
    table[12]["birth"] = 100
    assert guardian.live_owned(table, owned) == [13]
    assert 10 not in owned and 20 not in owned


def test_guard_waits_for_owned_gpu_context_and_leaves_unrelated_processes(
    guardian, monkeypatch, tmp_path
):
    created = []
    original_popen = guardian.subprocess.Popen

    def launch(command):
        process = original_popen(command)
        created.append(process)
        return process

    polls = []

    def contexts(handle):
        polls.append(time.monotonic())
        if not created:
            return []  # Permission/counter check before target launch.
        foreign = SimpleNamespace(pid=os.getpid())
        if len(polls) < 5:
            return [SimpleNamespace(pid=created[0].pid), foreign]
        return [foreign]

    nv = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
        nvmlDeviceGetComputeRunningProcesses=contexts,
    )
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    monkeypatch.setattr(
        guardian.ctypes, "CDLL", lambda *a, **k: SimpleNamespace(prctl=lambda *a: 0)
    )
    monkeypatch.setattr(guardian.subprocess, "Popen", launch)
    monkeypatch.setattr(guardian.os, "getpgrp", lambda: -1)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    status = tmp_path / "gpu-context-guard.json"
    try:
        result = guardian.supervise(
            [sys.executable, "-c", "pass"], status, time.time() + 3, "GPU-test"
        )
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    record = json.loads(status.read_text())
    assert result == 0
    assert len(polls) >= 5
    assert record["cleanup_verified"]
    assert record["gpu_context_check"] == "verified"
    assert record["unrelated_gpu_pids_not_signaled"] == [os.getpid()]
    assert str(os.getpid()) not in record["owned_processes"]


def test_missing_gpu_cleanup_permission_prevents_any_gpu_launch(guardian, monkeypatch, tmp_path):
    def denied():
        raise RuntimeError("No permission")

    monkeypatch.setitem(sys.modules, "pynvml", SimpleNamespace(nvmlInit=denied))
    monkeypatch.setattr(
        guardian.ctypes, "CDLL", lambda *a, **k: SimpleNamespace(prctl=lambda *a: 0)
    )
    monkeypatch.setattr(
        guardian.subprocess, "Popen", lambda *a, **k: pytest.fail("must not launch")
    )
    status = tmp_path / "denied.json"
    result = guardian.supervise(["ncu"], status, time.time() + 3, "GPU-test")
    assert result == 125
    assert not json.loads(status.read_text())["cleanup_verified"]


def is_running(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_bounded_guard_cleans_forked_cpu_children_before_return(profiler, tmp_path):
    pid_file = tmp_path / "child.pid"
    command = [
        sys.executable,
        "-c",
        (
            "import subprocess,sys; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']);"
            f"open({str(pid_file)!r},'w').write(str(p.pid))"
        ),
    ]
    record = profiler._run(command, tmp_path, "guard-test", 7, dict(os.environ))
    assert record["returncode"] == 0
    assert record["cleanup_verified"]
    assert not is_running(int(pid_file.read_text()))
    assert "--kill-after=3" in record["independent_deadline_command"]


def test_independent_deadline_survives_parent_sigkill(profiler, tmp_path):
    pid_file = tmp_path / "target.pid"
    loader = str(ROOT / "quant_frontier/profiling.py")
    command = [
        sys.executable,
        "-c",
        (f"import os,time;open({str(pid_file)!r},'w').write(str(os.getpid()));time.sleep(30)"),
    ]
    source = (
        "import importlib.util,os;"
        f"s=importlib.util.spec_from_file_location('quant_frontier.profile_child_test',{loader!r});"
        "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
        f"m._run({command!r},m.Path({str(tmp_path)!r}),'parent-death',7,dict(os.environ))"
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    parent = subprocess.Popen([sys.executable, "-c", source], env=env)
    try:
        deadline = time.monotonic() + 5
        while not pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pid_file.is_file()
        target = int(pid_file.read_text())
        parent.kill()
        parent.wait(timeout=1)
        deadline = time.monotonic() + 8
        while is_running(target) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not is_running(target)
    finally:
        if parent.poll() is None:
            os.kill(parent.pid, signal.SIGKILL)
            parent.wait(timeout=1)


def test_cleanup_failure_stops_admissions_records_cause_and_refuses_resume(
    profiler, monkeypatch, tmp_path
):
    slot = load_copy("quant_frontier.slot_next_test", ROOT / "quant_frontier/slot.py")
    calls = []
    detections = []

    def fake_run(config, artifacts, directory, *args, **kwargs):
        calls.append(kwargs["model_ids"])
        directory.mkdir(parents=True)
        (directory / "results.jsonl").write_text(
            json.dumps({"status": "complete", "task_id": "one"}) + "\n"
        )

    def failed_profile(directory, budget_seconds, absolute_end_epoch):
        assert budget_seconds == 360
        assert absolute_end_epoch == spec["benchmark_end_epoch"] - 30
        raise profiler.ProfilingCleanupError("Owned CUDA context still present")

    monkeypatch.setitem(
        sys.modules,
        "quant_frontier.profiling",
        SimpleNamespace(
            profile_completed=failed_profile, ProfilingCleanupError=profiler.ProfilingCleanupError
        ),
    )
    monkeypatch.setattr(slot, "run", fake_run)
    monkeypatch.setattr(slot, "merge_session", lambda session: None)
    monkeypatch.setattr(slot, "detect", lambda: detections.append(True) or {})
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    for model in ("one", "two"):
        (inbox / f"{model}.json").write_text("{}")
    now = time.time()
    spec = {
        "start_epoch": now - 1,
        "end_epoch": now + 7200,
        "benchmark_end_epoch": now + 6000,
        "model_budget_seconds": 900,
        "model_order": ["one", "two", "late"],
        "config": "config.json",
        "artifacts": "artifacts",
        "max_vram_gib": 8,
        "device_index": 0,
        "max_job_seconds": 420,
        "nsight": True,
    }
    slot._consume(spec, tmp_path)
    assert calls == [{"one"}]
    states = json.loads((tmp_path / "model-state.json").read_text())
    assert states["one"]["state"] == "finished"  # Original benchmark metrics remain valid.
    assert states["one"]["profiling_status"] == "cleanup_unverified"
    for model in ("two", "late"):
        assert states[model]["state"] == "skipped_cleanup"
        assert states[model]["reason"] == "profiler-owned CUDA cleanup unverified"
    assert states["two"]["ready_manifest"]
    assert not states["late"]["ready_manifest"]
    assert (tmp_path / "gpu-cleanup-unverified.json").is_file()
    with pytest.raises(RuntimeError, match="fresh session"):
        slot._consume(spec, tmp_path)
    assert calls == [{"one"}] and detections == [True]


def test_stale_guard_success_is_never_reused(profiler, monkeypatch, tmp_path):
    (tmp_path / "stale-guard.json").write_text(
        json.dumps({"cleanup_verified": True, "returncode": 0})
    )

    class FailedGuard:
        def wait(self, timeout):
            return 1

    monkeypatch.setattr(profiler.subprocess, "Popen", lambda *a, **k: FailedGuard())
    with pytest.raises(profiler.ProfilingCleanupError):
        profiler._run(["not-launched"], tmp_path, "stale", 10, dict(os.environ))
    execution = json.loads((tmp_path / "stale-execution.json").read_text())
    assert not execution["cleanup_verified"]
    assert execution["returncode"] == 1
