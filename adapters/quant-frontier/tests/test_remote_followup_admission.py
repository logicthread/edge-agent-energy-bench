import fcntl
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from quant_frontier.common import read_json, write_json


@pytest.fixture
def runner(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "remote_followup_admission_test", scripts / "remote_followup.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import quant_frontier.runner

    monkeypatch.setattr(quant_frontier.runner, "source_digest", lambda: "frozen")
    monkeypatch.setattr(module.time, "time", lambda: 2000)
    return module


@pytest.fixture
def args(tmp_path):
    primary = tmp_path / "primary"
    primary.mkdir()
    write_json(primary / "controller-identity.json", {"stop_epoch": 6000})
    write_json(primary / "launcher.json", {"start_epoch": 1000})
    write_json(primary / "status.json", {"state": "done"})
    write_json(
        primary / "controller-guard.json",
        {"cleanup_verified": True, "surviving_processes": [], "surviving_gpu_pids": []},
    )
    plan = tmp_path / "plan-source.json"
    write_json(
        plan,
        {
            "phases": [
                {
                    "name": "context",
                    "context": 2048,
                    "batch": 1,
                    "models": ["smollm3-3b"],
                    "recipes": ["bf16"],
                    "execution_mode": "quiet_cached_artifacts",
                    "budget_seconds": 600,
                }
            ]
        },
    )
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {})
    return SimpleNamespace(
        session=campaign,
        primary_session=primary,
        plan=plan,
        artifacts=tmp_path / "artifacts",
        manifest=manifest,
        expected_source="frozen",
        start_epoch=1000,
        stop_epoch=5500,
        max_vram_gib=12,
        device_index=0,
    )


def test_primary_must_finish_and_verified_cleanup_cannot_be_skipped(runner, args):
    write_json(args.primary_session / "status.json", {"state": "running"})
    with pytest.raises(ValueError, match="still active"):
        runner.validate_admission(args)
    write_json(args.primary_session / "status.json", {"state": "done"})
    write_json(
        args.primary_session / "controller-guard.json",
        {"cleanup_verified": True, "surviving_processes": [], "surviving_gpu_pids": [123]},
    )
    with pytest.raises(ValueError, match="cleanup is not verified"):
        runner.validate_admission(args)


def test_source_and_primary_cutoff_bound_the_campaign(runner, args):
    args.expected_source = "different"
    with pytest.raises(ValueError, match="source digest"):
        runner.validate_admission(args)
    args.expected_source = "frozen"
    args.stop_epoch = 6001
    with pytest.raises(ValueError, match="allocation cutoff"):
        runner.validate_admission(args)
    args.stop_epoch = float("inf")
    with pytest.raises(ValueError, match="Finite ordered"):
        runner.validate_admission(args)


def test_shared_primary_lock_blocks_a_second_owner(runner, args):
    with (args.primary_session / "controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError), runner.primary_ownership(args):
            pytest.fail("A primary/profile owner must not be bypassed")


def test_empty_recipe_matrix_does_not_silently_expand_to_all_formats(runner, args):
    plan = read_json(args.plan)
    plan["phases"][0]["recipes"] = []
    with pytest.raises(ValueError, match="recipes"):
        runner.validate_plan(plan)


def test_original_source_cannot_claim_matching_batch_quality(runner, args):
    plan = read_json(args.plan)
    plan["phases"][0].update(batch=4, matched_quality_batch=True)
    with pytest.raises(ValueError, match="verified batched-quality"):
        runner.validate_plan(plan)


@pytest.mark.parametrize("child_code,clean", [(0, True), (7, True), (0, False)])
def test_launcher_freezes_plan_passes_lock_and_propagates_child_or_cleanup_failure(
    runner, args, monkeypatch, child_code, clean
):
    captured = {}

    class Process:
        pid = 54321

        def __init__(self, command, **kwargs):
            captured.update(command=command, options=kwargs)

        def wait(self, **kwargs):
            return child_code

        def poll(self):
            return 0

    nv = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetUUID=lambda handle: "GPU-fixture",
    )
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    monkeypatch.setattr(runner, "gpu_idle", lambda index: None)
    monkeypatch.setattr(runner, "consolidate", lambda path: None)
    monkeypatch.setattr(runner.subprocess, "Popen", Process)
    import quant_frontier.exporting

    monkeypatch.setattr(quant_frontier.exporting, "bundle_metrics", lambda *args: None)
    write_json(args.session / "controller-guard.json", {"cleanup_verified": clean})
    original = args.plan.read_bytes()
    with runner.primary_ownership(args) as handle:
        if child_code or not clean:
            with pytest.raises(SystemExit) as error:
                runner.launch(args, handle)
            assert error.value.code == (child_code or 125)
        else:
            runner.launch(args, handle)
        assert captured["options"]["pass_fds"] == (handle.fileno(),)
    assert read_json(args.session / "campaign-exit.json")["cleanup_verified"] is clean
    assert args.plan == args.session / "plan.json"
    assert args.plan.read_bytes() == original
    child = captured["command"]
    assert child[child.index("--primary-session") + 1] == str(args.primary_session)
    assert child[child.index("--plan") + 1] == str(args.plan)
    assert float(child[child.index("--deadline-epoch") + 1]) < args.stop_epoch
