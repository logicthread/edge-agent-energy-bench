import subprocess

import pytest

from quant_frontier.common import file_hash, read_json, read_jsonl, write_json
from quant_frontier.runner import run


def prepared(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "weights").write_bytes(b"test")
    (root / "data").write_bytes(b"corpus")
    write_json(
        root / "manifest.json",
        {
            "models": {
                "m": {
                    "ready": True,
                    "files": [
                        {"path": "weights", "bytes": 4, "sha256": file_hash(root / "weights")}
                    ],
                }
            },
            "data": {
                "ready": True,
                "files": [{"path": "data", "sha256": file_hash(root / "data")}],
            },
        },
    )
    config = tmp_path / "config.json"
    write_json(
        config,
        {
            "pairs": [{"models": ["m"], "recipes": ["bf16"]}],
            "workloads": [{"batch_size": 1, "context_length": 512, "new_tokens": 64}],
            "repeats": 3,
        },
    )
    return root, config


def test_worker_failure_is_logged_and_resume_skips_finished_job(tmp_path, monkeypatch):
    import quant_frontier.runner as runner

    root, config = prepared(tmp_path)
    gpu = {"index": "0", "uuid": "GPU-test", "free_bytes": 12000}
    monkeypatch.setattr(runner, "detect", lambda: {"gpus": [gpu]})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = []

    def worker(cmd, **kwargs):
        spec = read_json(cmd[cmd.index("--spec") + 1])
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-test"
        output = cmd[cmd.index("--output") + 1]
        calls.append(cmd)
        write_json(
            output, {"task_id": spec["task_id"], "status": "unsupported", "reason": "test kernel"}
        )
        return subprocess.CompletedProcess(cmd, 2)

    monkeypatch.setattr(runner.subprocess, "run", worker)
    directory = tmp_path / "results"
    run(config, root, directory, 8, 0, 120)
    gpu["free_bytes"] = 11000
    run(config, root, directory, 8, 0, 120)
    assert len(calls) == 1
    assert read_jsonl(directory / "results.jsonl")[0]["status"] == "unsupported"
    changed = read_json(config)
    changed["repeats"] = 5
    write_json(config, changed)
    with pytest.raises(ValueError, match="Resume refused"):
        run(config, root, directory, 8, 0, 120)


def test_hard_worker_timeout_is_retained(tmp_path, monkeypatch):
    import quant_frontier.runner as runner

    root, config = prepared(tmp_path)
    monkeypatch.setattr(runner, "detect", lambda: {"gpus": [{"index": "0", "uuid": "GPU-test"}]})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(runner.subprocess, "run", timeout)
    run(config, root, tmp_path / "results", 8, 0, 120)
    assert read_jsonl(tmp_path / "results/results.jsonl")[0]["status"] == "timeout"


def test_scheduler_gpu_visibility_is_not_overridden(tmp_path, monkeypatch):
    import quant_frontier.runner as runner

    root, config = prepared(tmp_path)
    monkeypatch.setattr(runner, "detect", lambda: {"gpus": [{"index": "0", "uuid": "GPU-test"}]})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(RuntimeError, match="scheduler allocation"):
        run(config, root, tmp_path / "results", 8, 0, 120)


def test_immutable_model_manifest_is_independent_of_later_uploads(tmp_path, monkeypatch):
    import quant_frontier.runner as runner

    root, config = prepared(tmp_path)
    snapshot = tmp_path / "frozen-model.json"
    write_json(snapshot, read_json(root / "manifest.json"))
    write_json(root / "manifest.json", {"models": {}, "data": {"ready": False}})
    monkeypatch.setattr(runner, "detect", lambda: {"gpus": [{"index": "0", "uuid": "GPU-test"}]})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def worker(cmd, **kwargs):
        spec = read_json(cmd[cmd.index("--spec") + 1])
        write_json(
            cmd[cmd.index("--output") + 1], {"task_id": spec["task_id"], "status": "unsupported"}
        )
        return subprocess.CompletedProcess(cmd, 2)

    monkeypatch.setattr(runner.subprocess, "run", worker)
    run(config, root, tmp_path / "results", 4, 0, 120, manifest_path=snapshot)
    assert read_jsonl(tmp_path / "results/results.jsonl")[0]["status"] == "unsupported"
