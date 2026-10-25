import fcntl
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from quant_frontier.common import read_json, write_json
from quant_frontier.exporting import verify_metrics_zip


@pytest.fixture
def helper():
    path = Path(__file__).resolve().parents[1] / "scripts/finalize_session_export.py"
    spec = importlib.util.spec_from_file_location("finalize_session_export_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def session(tmp_path, helper, monkeypatch):
    root = tmp_path / "slot-20261018-2200"
    root.mkdir()
    write_json(
        root / "controller-identity.json",
        {"source_digest": helper.EXPECTED_PRIMARY_SOURCE, "stop_epoch": 1792347300, "pid": 900001},
    )
    write_json(
        root / "launcher.json",
        {"start_epoch": 1792341000, "stop_epoch": 1792347300, "launcher_pid": 900002},
    )
    write_json(root / "status.json", {"state": "done"})
    write_json(
        root / "controller-guard.json",
        {
            "cleanup_verified": True,
            "returncode": 0,
            "owned_processes": {"900003": 111},
            "surviving_processes": [],
            "surviving_gpu_pids": [],
        },
    )
    for campaign in (root, root / "campaigns/batch-quality"):
        phase = campaign / "runs/one-phase"
        phase.mkdir(parents=True)
        row = {
            "task_id": campaign.name,
            "status": "complete",
            "configuration": {"source_digest": "source-" + campaign.name},
        }
        (phase / "results.jsonl").write_text(json.dumps(row) + "\n")
        write_json(
            phase / "run.json",
            {"execution": {"source_digest": row["configuration"]["source_digest"]}},
        )
    campaign = root / "campaigns/batch-quality"
    write_json(
        campaign / "controller-identity.json",
        {"primary_session": str(root), "source_digest": "batch-source", "stop_epoch": 1792346100},
    )
    write_json(campaign / "status.json", {"state": "done"})
    write_json(campaign / "controller-guard.json", {"cleanup_verified": True, "returncode": 0})
    write_json(campaign / "campaign-exit.json", {"returncode": 0, "cleanup_verified": True})
    duplicate = root / "diagnostics/precision-followup"
    duplicate.mkdir(parents=True)
    (duplicate / "results.jsonl").write_text((root / "runs/one-phase/results.jsonl").read_text())
    (root / "model.safetensors").write_bytes(b"excluded model bytes")
    monkeypatch.setattr(helper, "proc_snapshot", lambda: {})
    monkeypatch.setattr(
        helper,
        "gpu_snapshot",
        lambda _index: {"method": "fixture", "uuid": "GPU-fixture", "pids": []},
    )
    return root


def test_refuses_outer_zip_writer_even_after_child_cleanup(session, helper, monkeypatch):
    # The energy diagnostic parent has no launcher PID file and can outlive its child guard.
    monkeypatch.setattr(
        helper,
        "proc_snapshot",
        lambda: {
            900004: {
                "pid": 900004,
                "birth": 222,
                "state": "S",
                "command": f"python scripts/validate_energy_windows.py --session {session}",
            }
        },
    )
    with pytest.raises(ValueError, match="writer is still alive"):
        helper.finalize(session)
    assert not (session / "metrics.zip").exists()
    assert not (session / "final-export.json").exists()


def test_owned_birth_reuse_and_zombie_semantics(session, helper):
    table = {
        900003: {
            "pid": 900003,
            "birth": 111,
            "state": "S",
            "command": "unrelated-looking executable",
        }
    }
    assert helper.writer_evidence(session, table, [])["live_writers"]
    table[900003]["birth"] = 112
    assert not helper.writer_evidence(session, table, [])["live_writers"]
    table[900003].update(birth=111, state="Z")
    assert not helper.writer_evidence(session, table, [])["live_writers"]


def test_shared_lock_blocks_export(session, helper):
    with (session / "diagnostic.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Producer lock is held"):
            helper.finalize(session)
    assert not (session / "metrics.zip").exists()


def test_abnormal_campaign_and_foreign_gpu_do_not_withhold_raw_export(session, helper, monkeypatch):
    campaign = session / "campaigns/batch-quality"
    write_json(campaign / "campaign-exit.json", {"returncode": 7, "cleanup_verified": False})
    write_json(campaign / "controller-guard.json", {"cleanup_verified": False, "returncode": 7})
    monkeypatch.setattr(
        helper, "gpu_snapshot", lambda _index: {"method": "fixture", "pids": [76543]}
    )
    result = helper.finalize(session, write_derived=True)
    assert result["canonical_rows"] == 2
    assert {"abnormal_campaign_exit", "foreign_or_residual_gpu_processes_present"}.issubset(
        {f["code"] for f in result["flags"]}
    )
    manifest = verify_metrics_zip(session / "metrics.zip")
    names = {entry["path"] for entry in manifest["files"]}
    assert "final-export.json" in names
    assert "model.safetensors" not in names
    with zipfile.ZipFile(session / "metrics.zip") as archive:
        exported = json.loads(archive.read("final-export.json"))
    assert exported["writers_stopped"] and exported["abnormal_flags_present"]
    derived = [
        json.loads(line) for line in (session / "all-measurements.jsonl").read_text().splitlines()
    ]
    assert len(derived) == 2
    assert {row["campaign"] for row in derived} == {"primary", "campaigns/batch-quality"}
    assert all(set(row) == {"campaign", "result"} for row in derived)


def test_wrong_primary_source_or_dated_cutoff_is_rejected(session, helper):
    identity = read_json(session / "controller-identity.json")
    identity["source_digest"] = "changed"
    write_json(session / "controller-identity.json", identity)
    with pytest.raises(ValueError, match="source digest"):
        helper.finalize(session)
    identity.update(source_digest=helper.EXPECTED_PRIMARY_SOURCE, stop_epoch=1792347301)
    write_json(session / "controller-identity.json", identity)
    with pytest.raises(ValueError, match="23:45"):
        helper.finalize(session)
