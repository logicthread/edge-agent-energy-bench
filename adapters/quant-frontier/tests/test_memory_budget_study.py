import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def orchestrator():
    path = Path(__file__).resolve().parents[1] / "scripts/run_memory_budget_study.py"
    spec = importlib.util.spec_from_file_location("memory_budget_study_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def example():
    path = Path(__file__).resolve().parents[1] / "configs/memory-budget-study.example.json"
    return json.loads(path.read_text())


def test_default_preview_has_no_gpu_subprocess_or_filesystem_writes(
    orchestrator, example, tmp_path, monkeypatch, capsys
):
    example.update(
        output_root=str(tmp_path / "never-created"),
        artifacts_root=str(tmp_path / "missing-artifacts"),
        library_root=str(tmp_path / "missing-library"),
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(example))
    monkeypatch.setattr(
        orchestrator.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("Preview must not spawn a subprocess or detect GPU"),
    )
    before = set(tmp_path.rglob("*"))
    orchestrator.main(["--config", str(path)])
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "static_preview_only"
    assert (
        not result["filesystem_mutations"] and not result["gpu_detection_or_model_initialization"]
    )
    assert set(tmp_path.rglob("*")) == before
    assert result["source_digest_to_verify_on_execute"] == example["expected_source"]


def test_each_model_finishes_all_stages_before_next_model(orchestrator, example):
    config = orchestrator.normalize(example)
    plan = orchestrator.preview(config)
    assert [(s["model"], s["stage"]) for s in plan["stages"]] == [
        (name, stage)
        for name in ["falcon3-3b", "smollm3-3b"]
        for stage in ["calibration", "development", "heldout"]
    ]
    assert [len(p["jobs"]) for p in plan["calibration_plans"]] == [24, 38]
    for model, calibration in zip(config["models"], plan["calibration_plans"], strict=True):
        assert [j["recipe"]["id"] for j in calibration["jobs"][:2]] == ["bf16", "nf4"]
        assert [j["recipe"]["keep_modules"] for j in calibration["jobs"][2:]] == [
            [f"{model['block_prefix']}.{i}"] for i in range(model["num_blocks"])
        ]


@pytest.mark.parametrize(
    "change",
    [
        "missing_date",
        "naive_date",
        "bad_order",
        "budget_exceeds_cap",
        "same_corpus",
        "unverified_inventory",
    ],
)
def test_invalid_schedule_budget_or_data_is_rejected(orchestrator, example, change):
    config = copy.deepcopy(example)
    if change == "missing_date":
        config.pop("slot_start")
    elif change == "naive_date":
        config["slot_start"] = "2099-01-01T18:00:00"
    elif change == "bad_order":
        config["gpu_stop"] = config["allocation_end"]
    elif change == "budget_exceeds_cap":
        config["budgets_gib"] = [40]
    elif change == "same_corpus":
        config["development"] = config["calibration"]
    else:
        config["models"][0]["inventory_verified"] = False
    with pytest.raises(ValueError):
        orchestrator.normalize(config)


def test_python_virtualenv_symlink_is_not_resolved(orchestrator, example, tmp_path):
    link = tmp_path / "venv-python"
    link.symlink_to("/usr/bin/python3")
    example["python_executable"] = str(link)
    config = orchestrator.normalize(example)
    assert config["python_executable"] == str(link)
    command = orchestrator.driver_command(config, "example", "plan.json", config["gpu_stop"])
    assert command[0] == str(link) and "--slot-start" in command and "--device-index" in command


def test_failed_future_stage_still_attempts_safe_export(
    orchestrator, example, tmp_path, monkeypatch
):
    config = orchestrator.normalize(example | {"output_root": str(tmp_path / "output")})
    monkeypatch.setattr(orchestrator, "verify_execute_inputs", lambda _config: None)
    monkeypatch.setattr(orchestrator, "load_builder", lambda _config: SimpleNamespace())
    monkeypatch.setattr(orchestrator, "remaining", lambda _config: 1e6)
    commands = []

    def run(_config, command, log_path):
        commands.append(command)
        if command[1].endswith("run_mixed_precision_campaign.py"):
            raise ValueError("synthetic stage failure; no GPU was started")

    monkeypatch.setattr(orchestrator, "run_command", run)
    with pytest.raises(ValueError, match="synthetic"):
        orchestrator.execute(config)
    assert commands[-1][1].endswith("finalize_mixed_precision_export.py")
    state = json.loads((orchestrator.session_path(config) / "workflow-state.json").read_text())
    assert state["models"][0]["status"] == "failed"
    assert state["unstarted_models"] == ["smollm3-3b"]
