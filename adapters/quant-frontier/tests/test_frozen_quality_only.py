import importlib.util
import json
from pathlib import Path

import pytest

from quant_frontier.common import canonical_hash, file_hash, write_json


@pytest.fixture
def worker():
    path = Path(__file__).resolve().parents[1] / "scripts/run_frozen_quality_only.py"
    spec = importlib.util.spec_from_file_location("frozen_quality_only_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def frozen(tmp_path, worker):
    root = tmp_path / "artifacts"
    (root / "data").mkdir(parents=True)
    (root / "data/wikitext2-test.txt").write_text("pinned heldout corpus")
    (root / "data/arc-easy-test.json").write_text("[]")
    recipe = {"id": "nf4", "keep_modules": ["model.layers.2"], "policy_id": "frozen2"}
    workload = {"batch_size": 1, "context_length": 512, "new_tokens": 64}
    plan = {
        "plan_role": "heldout",
        "selection_uses_heldout_test": False,
        "heldout_quality_used_to_modify_policies": False,
        "jobs": [
            {
                "id": "frozen-job",
                "recipe": recipe,
                "model": "falcon3-3b",
                "workload": workload,
                "stage": "heldout",
            }
        ],
    }
    path = tmp_path / "plan.json"
    write_json(path, plan)
    receipt = {
        "plan_sha256": file_hash(path),
        "bytes": path.stat().st_size,
        "plan_role": "heldout",
        "heldout_quality_used_for_selection": False,
        "policy_set_sha256": canonical_hash([recipe]),
        "prepared_utc": "2026-10-23T10:00:00+00:00",
    }
    write_json(Path(str(path) + ".freeze.json"), receipt)
    spec = {
        "task_id": "fixture",
        "evaluation_stage": worker.STAGE,
        "config": {"repeats": 0, "warmup_requests": 0, "quality": worker.QUALITY},
        "workload": workload,
        "max_vram_gib": 8,
        "allowed_foreign_pid_births": worker.ALLOWED,
        "source_digest": worker.SOURCE,
        "frozen_plan_path": str(path),
        "frozen_plan_sha256": receipt["plan_sha256"],
        "policy_set_sha256": receipt["policy_set_sha256"],
        "frozen_job_id": "frozen-job",
        "recipe": recipe,
        "artifact": {"spec": {"id": "falcon3-3b"}},
        "artifacts_root": str(root),
        "data": {
            "files": [
                {"path": "data/" + p.name, "sha256": file_hash(p)}
                for p in (root / "data").iterdir()
            ]
        },
        "test_corpus_sha256": file_hash(root / "data/wikitext2-test.txt"),
        "gpu_uuid": "GPU-fixture",
    }
    return spec


def test_exact_frozen_recipe_and_receipt_are_required(worker, frozen):
    proof, _, _ = worker.validate_spec(frozen)
    assert proof["plan_sha256"] == frozen["frozen_plan_sha256"]
    with pytest.raises(ValueError, match="not the frozen"):
        worker.validate_spec(
            frozen | {"recipe": {"id": "nf4", "keep_modules": [], "policy_id": "changed"}}
        )
    with pytest.raises(ValueError, match="plan hash"):
        worker.validate_spec(frozen | {"frozen_plan_sha256": "changed"})


def test_quality_only_protocol_rejects_calibration_or_performance(worker, frozen):
    with pytest.raises(ValueError, match="stage"):
        worker.validate_spec(frozen | {"evaluation_stage": "calibration"})
    config = dict(frozen["config"], repeats=10)
    with pytest.raises(ValueError, match="No generation"):
        worker.validate_spec(frozen | {"config": config})
    with pytest.raises(ValueError, match="approved foreign"):
        worker.validate_spec(frozen | {"allowed_foreign_pid_births": {"9": 10}})


def test_idle_gpu_defers_before_backend_initialization(worker, frozen, tmp_path, monkeypatch):
    import quant_frontier.backend as backend
    import quant_frontier.evaluation as evaluation

    if "mixed-precision-20261023-v2" not in str(Path(evaluation.__file__).resolve()):
        pytest.skip("Requires -o pythonpath=campaign-code/mixed-precision-20261023-v2/src")
    assert hasattr(evaluation, "QUALITY_BATCH_PROTOCOL")

    class IdleProbe:
        observations = []
        violations = []

        def __init__(self, _uuid):
            pass

        def check(self):
            return []

        def free_bytes(self):
            return 48 * 2**30

        def close(self):
            pass

    monkeypatch.setattr(worker, "MemoryOnlyProbe", IdleProbe)
    monkeypatch.setattr(
        backend, "HFBackend", lambda *_args: pytest.fail("Idle defer must not initialize CUDA")
    )
    spec_path, output = tmp_path / "spec.json", tmp_path / "output.json"
    write_json(spec_path, frozen)
    row = worker.execute(spec_path, output)
    assert row["status"] == "defer_to_isolated_benchmark"
    assert row["measurements"] == [] and not row["energy_isolated"]
    assert json.loads(output.read_text())["no_performance_or_energy"]


def test_probe_explicitly_refuses_energy_queries(worker):
    probe = worker.MemoryOnlyProbe.__new__(worker.MemoryOnlyProbe)
    with pytest.raises(RuntimeError, match="forbidden"):
        probe.read_joules()
