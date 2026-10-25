"""No-network collection tests: immutable archives, stopped processes and cleanup flags."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from quant_frontier.common import file_hash, write_json
from quant_frontier.exporting import bundle_metrics


@pytest.fixture
def collector():
    path = Path(__file__).parents[1] / "scripts/collect_next_session.py"
    spec = importlib.util.spec_from_file_location("next_collector_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot(
    collector, tmp_path, *, cleanup=True, gpu_pids=(), active=False, stale=False, unknown_gpu=False
):
    expected = time.time() - 100
    session = tmp_path / "remote"
    session.mkdir()
    write_json(session / "launcher.json", {"launcher_pid": 999999991, "start_epoch": expected})
    write_json(session / "controller-identity.json", {"pid": 999999992})
    write_json(session / "watchdog.json", {"pid": 999999993})
    owned = {}
    if active:
        fields = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()
        owned[str(os.getpid())] = int(fields[19])
    write_json(
        session / "controller-guard.json", {"cleanup_verified": cleanup, "owned_processes": owned}
    )
    (session / "metrics.zip").write_bytes(b"archive")
    write_json(
        session / "metrics.zip.json", {"file": "metrics.zip", "bytes": 7, "sha256": "a" * 64}
    )
    os.utime(session / "launcher.json", (expected + 1, expected + 1))
    if stale:
        os.utime(session / "metrics.zip", (expected - 1, expected - 1))
    module = tmp_path / "pynvml.py"
    if unknown_gpu:
        module.write_text("def nvmlInit(): raise RuntimeError('not available')\n")
    else:
        module.write_text(
            "from types import SimpleNamespace\n"
            "def nvmlInit(): pass\n"
            "def nvmlShutdown(): pass\n"
            "def nvmlDeviceGetHandleByIndex(index): return index\n"
            f"def nvmlDeviceGetComputeRunningProcesses(handle): return [SimpleNamespace(pid=p) for p in {list(gpu_pids)!r}]\n"
        )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            collector.REMOTE_PROBE,
            str(session),
            str(expected),
            "0",
            "0",
            "slot-test",
        ],
        env=dict(os.environ, PYTHONPATH=str(tmp_path), PATH=""),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def test_probe_accepts_only_stopped_fresh_session(collector, tmp_path):
    result = snapshot(collector, tmp_path)
    assert result["ready"] and result["cleanup_verified"]
    assert not result["critical_cleanup_unverified"]


@pytest.mark.parametrize("failure", ["active", "stale"])
def test_active_processes_and_stale_archives_wait(collector, tmp_path, failure):
    result = snapshot(collector, tmp_path, **{failure: True})
    assert not result["ready"]


@pytest.mark.parametrize("failure", ["cleanup", "gpu_pids", "unknown_gpu"])
def test_cleanup_warning_never_withholds_stopped_verified_artifact(collector, tmp_path, failure):
    kwargs = (
        {"cleanup": False}
        if failure == "cleanup"
        else {"gpu_pids": [123]}
        if failure == "gpu_pids"
        else {"unknown_gpu": True}
    )
    result = snapshot(collector, tmp_path, **kwargs)
    assert result["ready"]
    assert result["critical_cleanup_unverified"]


def test_fetch_verifies_and_extracts_once_then_reuses_local_archive(
    collector, monkeypatch, tmp_path
):
    remote = tmp_path / "remote-results"
    remote.mkdir()
    write_json(remote / "status.json", {"state": "done"})
    archive = bundle_metrics(remote, remote / "metrics.zip")
    destination = tmp_path / "local"
    destination.mkdir()
    args = SimpleNamespace(
        deadline_epoch=time.time() + 10,
        socket="socket",
        port=22,
        host="host",
        session_id="slot-test",
    )
    snap = {
        "sidecar": {"sha256": file_hash(archive)},
        "remote_session": str(remote),
        "critical_cleanup_unverified": True,
    }
    calls = []

    def fake_scp(command, **kwargs):
        calls.append(command)
        shutil.copy2(command[-2].split(":", 1)[1], command[-1])

    monkeypatch.setattr(collector.subprocess, "run", fake_scp)
    result = collector.fetch(args, snap, destination)
    assert result["critical_cleanup_unverified"]
    assert result["verified_member_count"] == 1
    assert json.loads((destination / "unpacked/status.json").read_text()) == {"state": "done"}
    assert len(calls) == 2
    again = collector.fetch(args, snap, destination)
    assert len(calls) == 2
    assert Path(again["previous_unpacked"]).is_dir()


def test_corrupted_transfer_never_extracts_or_claims_success(collector, monkeypatch, tmp_path):
    destination = tmp_path / "local"
    destination.mkdir()
    args = SimpleNamespace(
        deadline_epoch=time.time() + 10,
        socket="socket",
        port=22,
        host="host",
        session_id="slot-test",
    )
    snap = {
        "sidecar": {"sha256": "a" * 64},
        "remote_session": "remote",
        "critical_cleanup_unverified": False,
    }

    def corrupt(command, **kwargs):
        path = Path(command[-1])
        if path.name == "metrics.zip.partial":
            path.write_bytes(b"wrong")
        else:
            write_json(path, {"bytes": 5, "sha256": "a" * 64})

    monkeypatch.setattr(collector.subprocess, "run", corrupt)
    with pytest.raises(ValueError, match="checksum mismatch"):
        collector.fetch(args, snap, destination)
    assert not (destination / "unpacked").exists()
    assert not (destination / "metrics.zip").exists()
