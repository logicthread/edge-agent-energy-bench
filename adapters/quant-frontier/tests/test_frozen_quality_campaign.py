import importlib.util
from pathlib import Path

import pytest

from quant_frontier.common import canonical_hash, file_hash, write_json


@pytest.fixture
def parent(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "frozen_campaign_test", scripts / "run_frozen_quality_campaign.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_policy_order_and_plan_bytes_must_match_receipt(parent, tmp_path):
    plan = {
        "jobs": [
            {"id": "bf16", "stage": "heldout", "model": "falcon3-3b", "recipe": "bf16"},
            {"id": "nf4", "stage": "heldout", "model": "falcon3-3b", "recipe": "nf4"},
        ]
    }
    path, receipt = tmp_path / "plan.json", tmp_path / "receipt.json"
    write_json(path, plan)
    digest = file_hash(path)
    write_json(
        receipt,
        {
            "plan_sha256": digest,
            "heldout_quality_used_for_selection": False,
            "policy_set_sha256": canonical_hash([j["recipe"] for j in plan["jobs"]]),
        },
    )
    assert parent.verify_plan(path, receipt, digest)[0] == plan
    plan["jobs"].reverse()
    write_json(path, plan)
    with pytest.raises(ValueError, match="SHA256 differs"):
        parent.verify_plan(path, receipt, digest)


def test_foreign_disappearance_defers_without_starting_or_waiting(parent, monkeypatch):
    monkeypatch.setattr(parent.time, "time", lambda: parent.STOP_EPOCH - 100)
    monkeypatch.setattr(parent, "snapshot", lambda *args: {"pids": [], "free_bytes": 48 * 1024**3})
    monkeypatch.setattr(
        parent.time, "sleep", lambda seconds: pytest.fail("GPU is idle; do not wait")
    )
    assert (
        parent.admission(0, {"123": 456}, Path("unused"), "GPU", 8, parent.STOP_EPOCH)
        == "defer_to_isolated_benchmark"
    )


def test_low_capacity_waits_but_releases_when_foreign_finishes(parent, monkeypatch):
    clock = [parent.STOP_EPOCH - 100]
    snapshots = iter(
        [{"pids": [123], "free_bytes": 8 * 1024**3}, {"pids": [], "free_bytes": 48 * 1024**3}]
    )
    monkeypatch.setattr(parent.time, "time", lambda: clock[0])
    monkeypatch.setattr(
        parent.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    monkeypatch.setattr(parent, "snapshot", lambda *args: next(snapshots))
    assert (
        parent.admission(0, {"123": 456}, Path("unused"), "GPU", 8, parent.STOP_EPOCH)
        == "defer_to_isolated_benchmark"
    )
    assert clock[0] == parent.STOP_EPOCH - 98


def test_quality_only_result_cannot_contain_performance_energy(parent):
    config = {"source_digest": parent.SOURCE, "runtime": {}, "evaluation_stage": parent.STAGE}
    row = {
        "task_id": "task",
        "configuration": config,
        "configuration_id": canonical_hash(config),
        "no_performance_or_energy": True,
        "measurements": [],
        "energy_isolated": False,
        "quality": {"ppl": {"scored_tokens": 32767}, "arc": {"items": [{}] * 128}},
    }
    parent.verify_result(row, {"task_id": "task"}, {})
    row["measurements"] = [{"request_s": 1}]
    with pytest.raises(ValueError, match="contains performance"):
        parent.verify_result(row, {"task_id": "task"}, {})
