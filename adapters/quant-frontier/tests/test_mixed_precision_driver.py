import argparse
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from quant_frontier.common import canonical_hash, file_hash, read_json, read_jsonl, write_json


@pytest.fixture
def driver():
    path = Path(__file__).resolve().parents[1] / "scripts/run_mixed_precision_study.py"
    spec = importlib.util.spec_from_file_location("mixed_driver_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def inputs(tmp_path):
    artifacts = tmp_path / "artifacts"
    (artifacts / "data").mkdir(parents=True)
    test = artifacts / "data/wikitext2-test.txt"
    test.write_text("heldout data")
    train = tmp_path / "calibration-train.txt"
    train.write_text("different training data")
    base = tmp_path / "base.json"
    write_json(
        base,
        {
            "task_id": "old",
            "artifacts_root": str(artifacts),
            "artifact": {
                "spec": {"id": "falcon3-3b"},
                "weights_sha256": "weights",
                "tokenizer_sha256": "tokens",
                "revision": "pinned",
            },
            "data": {
                "sha256": "old-data",
                "files": [{"path": "data/wikitext2-test.txt", "sha256": file_hash(test)}],
            },
            "workload": {"batch_size": 1, "context_length": 512, "new_tokens": 64},
            "config": {
                "quality": {"batch_size": 1, "max_tokens": 32768, "stride": 256, "arc_limit": 128},
                "repeats": 10,
                "warmup_requests": 2,
            },
        },
    )
    plan = {
        "base_specs": {"falcon3-3b": str(base)},
        "training_corpus": {"path": str(train), "sha256": file_hash(train), "split": "train"},
    }
    args = argparse.Namespace(artifacts=None, max_vram_gib=12)
    return plan, args, train, test


def test_dated_cutoff_and_unapproved_cap_rejected(driver):
    driver.validate_window(driver.START_EPOCH, driver.STOP_EPOCH, 12, driver.START_EPOCH + 60)
    with pytest.raises(ValueError, match="12 GiB"):
        driver.validate_window(driver.START_EPOCH, driver.STOP_EPOCH, 40, driver.START_EPOCH + 60)
    with pytest.raises(ValueError, match="Oct23"):
        driver.validate_window(
            driver.START_EPOCH, driver.STOP_EPOCH + 1, 12, driver.START_EPOCH + 60
        )
    with pytest.raises(ValueError, match="Insufficient"):
        driver.validate_window(driver.START_EPOCH, driver.STOP_EPOCH, 12, driver.STOP_EPOCH - 10)


def test_calibration_is_train_only_zero_performance_no_arc(driver, inputs):
    plan, args, train, _ = inputs
    job = {"id": "train", "model": "falcon3-3b", "recipe": "bf16", "stage": "calibration"}
    spec, audit = driver.build_spec(job, plan, args, "new-source", {"torch": "exact"}, "GPU-test")
    assert spec["corpus_path"] == str(train.resolve()) and spec["corpus_split"] == "train"
    assert spec["corpus_sha256"] == file_hash(train)
    assert spec["config"]["repeats"] == spec["config"]["warmup_requests"] == 0
    assert spec["config"]["quality"]["max_tokens"] == 2048
    assert spec["config"]["quality"]["arc_limit"] == 0
    assert audit["source_digest"] == "new-source"


def test_heldout_restores_full_protocol_and_pins_original_corpus(driver, inputs):
    plan, args, _, test = inputs
    job = {
        "id": "final",
        "model": "falcon3-3b",
        "recipe": "nf4",
        "stage": "heldout",
        "quality": {"max_tokens": 2048, "arc_limit": 0},
    }
    spec, _ = driver.build_spec(job, plan, args, "new", {}, "GPU-test")
    assert spec["corpus_split"] == "test" and spec["corpus_sha256"] == file_hash(test)
    assert spec["config"]["quality"]["max_tokens"] == 32768
    assert spec["config"]["quality"]["arc_limit"] == 128
    assert spec["config"]["repeats"] == 10 and spec["config"]["warmup_requests"] == 2


def test_test_corpus_cannot_be_relabelled_as_calibration(driver, inputs):
    plan, args, _, test = inputs
    job = {
        "id": "leak",
        "model": "falcon3-3b",
        "recipe": "nf4",
        "stage": "calibration",
        "corpus_path": str(test),
        "corpus_sha256": file_hash(test),
    }
    with pytest.raises(ValueError, match="differ from heldout"):
        driver.build_spec(job, plan, args, "new", {}, "GPU-test")
    job["corpus_split"] = "test"
    with pytest.raises(ValueError, match="TRAIN"):
        driver.build_spec(job, plan, args, "new", {}, "GPU-test")


def test_baseline_pairing_preserves_data_protocol_but_allows_lower_cap(driver, inputs):
    plan, args, _, _ = inputs
    job = {"id": "base", "model": "falcon3-3b", "recipe": "bf16", "stage": "calibration"}
    base, _ = driver.build_spec(job, plan, args, "new", {}, "GPU-test")
    job.update(
        recipe={"id": "nf4", "keep_modules": ["model.layers.0"], "policy_id": "first"},
        max_vram_gib=5,
    )
    candidate, _ = driver.build_spec(job, plan, args, "new", {}, "GPU-test")
    assert driver.baseline_key(base) == driver.baseline_key(candidate)
    job["quality"] = {"max_tokens": 4096}
    other, _ = driver.build_spec(job, plan, args, "new", {}, "GPU-test")
    assert driver.baseline_key(base) != driver.baseline_key(other)


def test_returned_calibration_result_must_match_source_corpus_and_skip_arc(driver, inputs):
    plan, args, _, _ = inputs
    spec, _ = driver.build_spec(
        {"id": "base", "model": "falcon3-3b", "recipe": "bf16", "stage": "calibration"},
        plan,
        args,
        "new",
        {},
        "GPU-test",
    )
    config = {
        "source_digest": "new",
        "runtime": {},
        "evaluation_stage": "calibration",
        "workload": spec["workload"],
        "corpus": {"sha256": spec["corpus_sha256"], "split": "train"},
        "recipe": {"id": "bf16"},
        "model": {
            k: spec["artifact"][k] for k in ("weights_sha256", "tokenizer_sha256", "revision")
        },
    }
    row = {
        "task_id": spec["task_id"],
        "configuration_id": canonical_hash(config),
        "configuration": config,
        "quality_batch_verified": True,
        "energy_isolated": True,
        "measurements": [],
        "quality": {"ppl": {"scored_tokens": 2047}, "arc": {"skipped": True}},
    }
    driver.validate_complete_result(row, spec, {})
    row["quality"]["arc"]["skipped"] = False
    with pytest.raises(ValueError, match="must not score ARC"):
        driver.validate_complete_result(row, spec, {})
    row["quality"]["arc"]["skipped"] = True
    config["corpus"]["sha256"] = "different"
    row["configuration_id"] = canonical_hash(config)
    with pytest.raises(ValueError, match="corpus identity"):
        driver.validate_complete_result(row, spec, {})


def test_guard_has_independent_timeout_absolute_bound_and_inherited_locks(
    driver, tmp_path, monkeypatch
):
    captured = []
    clock = driver.STOP_EPOCH - 100
    monkeypatch.setattr(driver.time, "time", lambda: clock)
    monkeypatch.setattr(driver.shutil, "which", lambda command: "/usr/bin/timeout")

    class Process:
        pid = 987654

        def __init__(self, command, **kwargs):
            captured.append((command, kwargs))
            write_json(
                tmp_path / "guard.json",
                {"cleanup_verified": True, "surviving_processes": [], "surviving_gpu_pids": []},
            )

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(driver.subprocess, "Popen", Process)
    with (tmp_path / "lock").open("w") as lock:
        result = driver.guarded_worker(
            tmp_path / "spec.json",
            tmp_path / "result.json",
            tmp_path,
            60,
            driver.STOP_EPOCH,
            "GPU-test",
            [lock],
        )
        command, kwargs = captured[0]
        assert command[:3] == ["/usr/bin/timeout", "--signal=TERM", "--kill-after=3"]
        assert kwargs["start_new_session"] and kwargs["pass_fds"] == (lock.fileno(),)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-test"
        assert float(command[command.index("--deadline-epoch") + 1]) == clock + 56
        assert read_json(tmp_path / "execution.json")["hard_end_epoch"] < driver.STOP_EPOCH
        assert result["cleanup_verified"]


def test_foreign_gpu_process_is_rejected_without_any_cuda_initialization(driver, monkeypatch):
    shutdown = []
    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        SimpleNamespace(
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: shutdown.append(True),
            nvmlDeviceGetHandleByIndex=lambda index: index,
            nvmlDeviceGetUUID=lambda handle: "GPU-test",
            nvmlDeviceGetComputeRunningProcesses=lambda handle: [
                SimpleNamespace(pid=os.getpid() + 1)
            ],
        ),
    )
    with pytest.raises(ValueError, match="other compute processes"):
        driver.gpu_snapshot(0)
    assert shutdown == [True]


def test_unverified_worker_cleanup_prevents_every_later_job(driver, inputs, tmp_path, monkeypatch):
    import quant_frontier
    import quant_frontier.device as device
    import quant_frontier.runner as runner

    plan, args, _, _ = inputs
    plan["jobs"] = [
        {"id": f"job-{i}", "model": "falcon3-3b", "recipe": "bf16", "stage": "calibration"}
        for i in range(3)
    ]
    plan_path = tmp_path / "plan.json"
    write_json(plan_path, plan)
    args.__dict__.update(
        session=tmp_path / "new-session",
        campaign="calibration",
        plan=plan_path,
        expected_source="new-source",
        start_epoch=driver.START_EPOCH,
        stop_epoch=driver.STOP_EPOCH,
        device_index=0,
        lock_root=None,
    )
    monkeypatch.setattr(driver.time, "time", lambda: driver.START_EPOCH + 60)
    monkeypatch.setattr(
        quant_frontier, "__file__", "/tmp/mixed-precision-20261023/src/quant_frontier/__init__.py"
    )
    monkeypatch.setattr(runner, "source_digest", lambda: "new-source")
    monkeypatch.setattr(runner, "validate_artifacts", lambda *a, **kw: None)
    monkeypatch.setattr(device, "package_versions", lambda: {})
    monkeypatch.setattr(driver, "gpu_snapshot", lambda *a, **kw: {"uuid": "GPU-test", "pids": []})
    launched = []

    def worker(*a, **kw):
        launched.append(True)
        return {"cleanup_verified": False, "surviving_processes": [123], "surviving_gpu_pids": []}

    monkeypatch.setattr(driver, "guarded_worker", worker)
    with pytest.raises(ValueError, match="cleanup unverified"):
        driver.run_campaign(args)
    rows = read_jsonl(args.session / "results.jsonl")
    assert len(launched) == 1
    assert [row["status"] for row in rows] == [
        "cleanup_unverified",
        "skipped_cleanup",
        "skipped_cleanup",
    ]
    assert (args.session / "metrics.zip").is_file()
    assert read_json(args.session / "status.json")["state"] == "cleanup_unverified"
