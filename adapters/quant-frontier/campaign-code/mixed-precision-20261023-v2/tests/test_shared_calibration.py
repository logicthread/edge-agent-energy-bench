import copy
import hashlib
import json
from pathlib import Path

import pytest

from quant_frontier.common import Unsupported, canonical_hash
from quant_frontier.runner import SharedCalibrationProbe, shared_calibration_settings


def valid_spec():
    return {
        "allow_shared_calibration": True,
        "evaluation_stage": "calibration",
        "corpus_split": "train",
        "config": {"repeats": 0, "warmup_requests": 0, "quality": {"arc_limit": 0}},
        "allowed_foreign_pid_births": {"123": 456},
    }


@pytest.mark.parametrize("change", ["heldout", "test_split", "performance", "warmup", "arc"])
def test_shared_mode_cannot_escape_train_only_zero_measurement_gate(change):
    spec = valid_spec()
    if change == "heldout":
        spec["evaluation_stage"] = "heldout"
    elif change == "test_split":
        spec["corpus_split"] = "test"
    elif change == "performance":
        spec["config"]["repeats"] = 1
    elif change == "warmup":
        spec["config"]["warmup_requests"] = 1
    else:
        spec["config"]["quality"]["arc_limit"] = 128
    with pytest.raises(ValueError, match="TRAIN calibration"):
        shared_calibration_settings(spec)


def test_valid_sharing_requires_fixed_pid_birth_allowlist():
    assert shared_calibration_settings(valid_spec()) == (True, {"123": 456})
    assert shared_calibration_settings({}) == (False, {})
    with pytest.raises(ValueError, match="allowlist"):
        shared_calibration_settings(valid_spec() | {"allowed_foreign_pid_births": {}})
    with pytest.raises(ValueError, match="boolean"):
        shared_calibration_settings(valid_spec() | {"allow_shared_calibration": "true"})


def test_known_foreign_pid_passes_but_new_or_reused_pid_fails(monkeypatch):
    import quant_frontier.runner as runner

    class Probe:
        pids = [123]

        def other_pids(self):
            return self.pids

    births = {123: 456, 789: 999}
    monkeypatch.setattr(runner, "process_birth", lambda pid: births[pid])
    base = Probe()
    probe = SharedCalibrationProbe(base, {"123": 456})
    assert probe.other_pids() == [123]
    probe.require_valid()
    assert probe.observations[-1]["pid_births"] == {"123": 456}
    with pytest.raises(RuntimeError, match="forbidden"):
        probe.read_joules()
    base.pids = [123, 789]
    probe.other_pids()
    with pytest.raises(Unsupported, match="Unknown/reused"):
        probe.require_valid()
    base.pids = [123]
    births[123] = 457
    reused = SharedCalibrationProbe(base, {"123": 456})
    reused.other_pids()
    assert not reused.observations[-1]["verified"]
    with pytest.raises(Unsupported):
        reused.require_valid()


def test_original_frozen_source_and_other_runtime_modules_are_unchanged():
    fork = Path(__file__).resolve().parents[1] / "src/quant_frontier"
    original = fork.parents[2] / "mixed-precision-20261023/src/quant_frontier"

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    assert (
        canonical_hash(
            {
                str(path.relative_to(original)): digest(path)
                for path in sorted(original.rglob("*.py"))
            }
        )
        == "7d7906b49db9bda3c3894079050b96c4ea34cc082706343b84101f9c628fe13a"
    )
    assert [
        path.name
        for path in sorted(original.glob("*.py"))
        if digest(path) != digest(fork / path.name)
    ] == ["runner.py"]


def test_shared_heldout_is_rejected_before_backend_or_gpu_initialization(tmp_path, monkeypatch):
    import quant_frontier.backend as backend
    from quant_frontier.runner import execute_worker

    def forbidden(*args, **kwargs):
        pytest.fail("Rejected shared heldout must not initialize the GPU backend")

    monkeypatch.setattr(backend, "HFBackend", forbidden)
    corpus = tmp_path / "test.txt"
    corpus.write_text("heldout data")
    spec = copy.deepcopy(valid_spec())
    spec.update(
        evaluation_stage="heldout",
        corpus_split="test",
        corpus_path=str(corpus),
        corpus_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(),
        task_id="fixture",
        artifacts_root=str(tmp_path),
        artifact={},
        workload={},
        budget_seconds=60,
    )
    result = execute_worker(spec, tmp_path / "result.json")
    assert result["status"] == "error" and "TRAIN calibration" in result["reason"]
    assert json.loads((tmp_path / "result.json").read_text())["status"] == "error"
