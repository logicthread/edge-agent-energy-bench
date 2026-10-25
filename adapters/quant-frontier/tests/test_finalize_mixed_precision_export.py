import fcntl
import importlib.util
import os
from pathlib import Path

import pytest

from quant_frontier.common import append_jsonl, file_hash, read_json, write_json


@pytest.fixture
def exporter(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "mixed_export_test", scripts / "finalize_mixed_precision_export.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_known_birth_live_queue_refuses_but_zombie_or_pid_reuse_does_not(exporter, tmp_path):
    session = tmp_path / "slot-20261023-2200"
    session.mkdir()
    write_json(session / "detached-final-queue.json", {"pid": 12345, "birth_ticks": 5678})
    process = {"pid": 12345, "birth": 5678, "state": "S", "command": "python waiting_queue.py"}
    assert exporter.process_evidence(session, {12345: process})["live_writers"]
    assert not exporter.process_evidence(session, {12345: process | {"state": "Z"}})["live_writers"]
    assert not exporter.process_evidence(session, {12345: process | {"birth": 9999}})[
        "live_writers"
    ]


def test_active_launcher_without_birth_uses_session_and_command_identity(exporter, tmp_path):
    session = tmp_path / "slot-20261023-2200"
    session.mkdir()
    write_json(session / "launcher.json", {"launcher_pid": 12345})
    process = {
        "pid": 12345,
        "birth": 5678,
        "state": "S",
        "command": f"python run_frozen_quality_campaign_late.py --session {session}",
    }
    assert exporter.process_evidence(session, {12345: process})["live_writers"]
    assert not exporter.process_evidence(
        session, {12345: process | {"command": "python unrelated.py"}}
    )["live_writers"]


def test_multiset_counts_duplicates_and_preserves_failed_rows_without_rewrite(exporter, tmp_path):
    campaign = tmp_path / "campaigns" / "calibration"
    campaign.mkdir(parents=True)
    row = {"task_id": "a", "status": "unsupported", "reason": "cap"}
    append_jsonl(campaign / "results.jsonl", row)
    append_jsonl(tmp_path / "results.jsonl", row)
    original = file_hash(tmp_path / "results.jsonl")
    assert exporter.canonical_evidence(tmp_path, [campaign])["canonical_multiset_matches"]
    append_jsonl(campaign / "results.jsonl", row)
    proof = exporter.canonical_evidence(tmp_path, [campaign])
    assert not proof["canonical_multiset_matches"] and proof["rows_missing_from_root"] == 1
    assert file_hash(tmp_path / "results.jsonl") == original


def test_held_producer_lock_prevents_final_export(exporter, tmp_path, monkeypatch):
    import quant_frontier.runner as runner

    monkeypatch.setattr(runner, "source_digest", lambda: exporter.SOURCE)
    with (tmp_path / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Producer lock is held"):
            exporter.finalize(tmp_path)
    assert not (tmp_path / "final-export.json").exists()


def test_final_bundle_preserves_bad_jobs_and_does_not_require_foreign_gpu_idle(
    exporter, tmp_path, monkeypatch
):
    import quant_frontier.device as device
    import quant_frontier.runner as runner
    from quant_frontier.exporting import verify_metrics_zip

    campaign = tmp_path / "campaigns" / "quality"
    campaign.mkdir(parents=True)
    row = {"task_id": "bad", "status": "timeout", "measurements": []}
    append_jsonl(tmp_path / "results.jsonl", row)
    append_jsonl(campaign / "results.jsonl", row)
    write_json(
        campaign / "controller-guard.json", {"cleanup_verified": False, "surviving_processes": []}
    )
    monkeypatch.setattr(runner, "source_digest", lambda: exporter.SOURCE)
    monkeypatch.setattr(device, "package_versions", lambda: {"python": "test"})
    monkeypatch.setattr(
        exporter,
        "proc_snapshot",
        lambda root: {os.getpid(): {"state": "R", "birth": 1, "command": "exporter"}},
    )
    monkeypatch.setattr(
        exporter,
        "gpu_observation",
        lambda index: {"pids": [4123937], "foreign_gpu_does_not_block_raw_export": True},
    )
    original = file_hash(tmp_path / "results.jsonl")
    proof = exporter.finalize(tmp_path)
    assert proof["canonical"]["canonical_multiset_matches"]
    assert proof["canonical"]["statuses"] == {"timeout": 1}
    assert proof["gpu"]["pids"] == [4123937]
    assert proof["flags"][0]["code"] == "guard_cleanup_unverified"
    assert file_hash(tmp_path / "results.jsonl") == original
    assert read_json(tmp_path / "final-export.json")["writers_stopped"]
    assert verify_metrics_zip(tmp_path / "metrics.zip")["files"]
