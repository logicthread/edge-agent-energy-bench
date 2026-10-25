import datetime as dt
import importlib.util
from pathlib import Path

import pytest

from quant_frontier.common import read_json, read_jsonl, write_json
from quant_frontier.exporting import bundle_metrics, verify_metrics_zip
from quant_frontier.slot import _consume, can_admit, finalize_session, slot_window


def test_ist_slot_and_full_model_admission_boundary():
    start, end = slot_window("2026-10-16")
    assert dt.datetime.fromtimestamp(start, dt.UTC).isoformat() == "2026-10-16T12:30:00+00:00"
    assert dt.datetime.fromtimestamp(end, dt.UTC).isoformat() == "2026-10-16T14:30:00+00:00"
    assert can_admit(1000, 1930, 900)
    assert not can_admit(1001, 1930, 900)


def consumer_spec(tmp_path):
    return {
        "start_epoch": 0,
        "end_epoch": 10000,
        "benchmark_end_epoch": 9000,
        "model_budget_seconds": 120,
        "max_job_seconds": 30,
        "model_order": ["original", "qat"],
        "config": "pilot.json",
        "artifacts": str(tmp_path / "artifacts"),
        "max_vram_gib": 4,
        "device_index": 0,
    }


def test_first_upload_runs_before_second_model_arrives(tmp_path, monkeypatch):
    import quant_frontier.slot as slot

    spec = consumer_spec(tmp_path)
    inbox = tmp_path / "inbox"
    write_json(inbox / "original.json", {"models": {"original": {}}})
    monkeypatch.setattr(slot.time, "time", lambda: 1000)
    monkeypatch.setattr(slot, "detect", lambda: {"gpus": []})
    calls = []

    def run_ready(config, artifacts, directory, *args, **kwargs):
        model = next(iter(kwargs["model_ids"]))
        if model == "original":
            assert not (inbox / "qat.json").exists()
            write_json(inbox / "qat.json", {"models": {"qat": {}}})
            write_json(tmp_path / "uploads-closed.json", {})
        assert Path(kwargs["manifest_path"]).name == f"{model}.json"
        directory.mkdir(parents=True)
        (directory / "results.jsonl").write_text(
            '{"task_id":"' + model + '","status":"unsupported"}\n'
        )
        calls.append(model)

    monkeypatch.setattr(slot, "run", run_ready)
    _consume(spec, tmp_path)
    assert calls == ["original", "qat"]
    assert read_json(tmp_path / "status.json")["state"] == "done"
    assert len(read_jsonl(tmp_path / "results.jsonl")) == 2


def test_ready_model_is_skipped_when_full_budget_does_not_fit(tmp_path, monkeypatch):
    import quant_frontier.slot as slot

    spec = consumer_spec(tmp_path) | {"benchmark_end_epoch": 1100}
    write_json(tmp_path / "inbox/original.json", {})
    monkeypatch.setattr(slot.time, "time", lambda: 1000)
    monkeypatch.setattr(slot, "detect", lambda: {})
    monkeypatch.setattr(
        slot, "run", lambda *args, **kwargs: pytest.fail("GPU work admitted too late")
    )
    _consume(spec, tmp_path)
    assert read_json(tmp_path / "model-state.json")["original"]["state"] == "skipped_budget"


def test_partial_measurements_recover_and_zip_excludes_weights_and_symlinks(tmp_path):
    session = tmp_path / "session"
    jobs = session / "runs/model/jobs"
    write_json(jobs / "job.json", {"task_id": "job", "config": {}, "artifact": {}})
    write_json(
        jobs / "job.result.checkpoint.json",
        {
            "task_id": "job",
            "phase": "performance",
            "measurements": [{"decode_tokens": 7}],
            "status": "running",
        },
    )
    write_json(session / "model-state.json", {"model": {"state": "running"}})
    write_json(session / "artifacts/models/weights.json", {"secret": "exclude"})
    (session / "artifacts/models/model.safetensors").write_bytes(b"weights")
    outside = tmp_path / "outside.json"
    outside.write_text('"private"')
    (session / "linked.json").symlink_to(outside)
    finalize_session(session)
    rows = read_jsonl(session / "results.jsonl")
    assert rows[0]["status"] == "interrupted"
    assert rows[0]["measurements"][0]["decode_tokens"] == 7
    assert read_json(session / "points.json") == []
    bundle = bundle_metrics(session, tmp_path / "metrics.zip")
    files = {entry["path"] for entry in verify_metrics_zip(bundle)["files"]}
    assert "results.jsonl" in files and "points.csv" in files
    assert not any("artifacts/" in name or name == "linked.json" for name in files)
    finalize_session(session)
    assert len(read_jsonl(session / "results.jsonl")) == 1


def test_zip_transport_corruption_is_detected(tmp_path):
    session = tmp_path / "session"
    write_json(session / "results.json", {"energy": 1.5})
    bundle = bundle_metrics(session, tmp_path / "metrics.zip")
    data = bytearray(bundle.read_bytes())
    data[len(data) // 2] ^= 1
    bundle.write_bytes(data)
    with pytest.raises(ValueError, match="checksum"):
        verify_metrics_zip(bundle)


def test_interrupted_jsonl_append_does_not_lose_completed_records(tmp_path):
    from quant_frontier.common import append_jsonl, repair_jsonl_tail

    path = tmp_path / "results.jsonl"
    path.write_bytes(b'{"task_id":"done","status":"unsupported"}\n{"task_id":"cut')
    assert len(read_jsonl(path)) == 1
    repair_jsonl_tail(path)
    append_jsonl(path, {"task_id": "recovered", "status": "interrupted"})
    assert [r["task_id"] for r in read_jsonl(path)] == ["done", "recovered"]
    assert path.with_suffix(".truncated-tail.txt").is_file()


def load_controller():
    spec = importlib.util.spec_from_file_location(
        "slot_controller_test", Path(__file__).parents[1] / "scripts/execute_slot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_local_controller_does_not_connect_before_booking():
    module = load_controller()
    start = dt.datetime.now(dt.UTC).timestamp() + 3600
    with pytest.raises(ValueError, match="not started"):
        module.execute(None, {"start_epoch": start, "end_epoch": start + 7200}, {})


def test_transfer_budget_reserves_publication_execution_and_export_time():
    module = load_controller()
    assert module.copy_budget(1000, 2000, 900) == 10
    assert module.copy_budget(1010, 2000, 900) == 0
    assert module.select_flavor("RTX 5000 Ada CUDA Version: 12.6") == "cu126"
    assert module.select_flavor("RTX PRO 5000 Blackwell CUDA Version: 12.8") == "cu128"
    assert module.select_flavor("Quadro RTX 5000 CUDA Version: 12.2") == "cu118"


def test_existing_runtime_must_match_pins_before_skipping_wheels():
    module = load_controller()
    packages = {
        line.split("==")[0]: line.split("==")[1]
        for line in (module.ROOT / "requirements/runtime.txt").read_text().splitlines()
        if "==" in line
    }
    packages["torch"] = "2.8.0+cu126"
    info = {"python": [3, 12], "packages": packages}
    assert module.compatible_runtime(info, "cu126")
    assert not module.compatible_runtime(info, "cu128")
    packages["transformers"] = "4.40.0"
    assert not module.compatible_runtime(info, "cu126")
