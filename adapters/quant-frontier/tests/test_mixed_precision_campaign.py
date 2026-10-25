import argparse
import importlib.util
import time
from pathlib import Path

import pytest

from quant_frontier.common import write_json


@pytest.fixture
def driver():
    path = Path(__file__).resolve().parents[1] / "scripts/run_mixed_precision_campaign.py"
    spec = importlib.util.spec_from_file_location("portable_campaign_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_timezone_is_explicit_and_equivalent_instants_compare_correctly(driver):
    assert (
        driver.parse_instant("2030-01-20T18:00:00+05:30").timestamp()
        == driver.parse_instant("2030-01-20T12:30:00Z").timestamp()
    )
    with pytest.raises(ValueError, match="timezone"):
        driver.parse_instant("2030-01-20T18:00:00")
    with pytest.raises(ValueError, match="timezone-aware ISO"):
        driver.parse_instant("2030-01-20T18:00:00+25:00")


def test_past_or_wrong_order_cannot_execute(driver):
    now = time.time()
    with pytest.raises(ValueError, match="Outside the declared slot"):
        driver.validate_window(now - 7200, now - 3600, now - 3000, 12, now)
    with pytest.raises(ValueError, match="start < GPU stop < allocation end"):
        driver.validate_window(now - 60, now + 3600, now + 3600, 12, now)
    with pytest.raises(ValueError, match="start < GPU stop < allocation end"):
        driver.validate_window(now + 3600, now + 60, now + 7200, 12, now)


def test_gpu_admission_reserve_and_explicit_cap(driver):
    now = time.time()
    driver.validate_window(now - 60, now + 3600, now + 3900, 40, now)
    with pytest.raises(ValueError, match="insufficient GPU admission"):
        driver.validate_window(now - 60, now + 29, now + 3600, 12, now)
    with pytest.raises(ValueError, match="positive VRAM"):
        driver.validate_window(now - 60, now + 3600, now + 3900, 0, now)


def test_default_gpu_stop_is_five_minutes_before_end_and_future_preview_allowed(driver):
    args = argparse.Namespace(
        slot_start="2035-01-20T23:00:00+05:30",
        allocation_end="2035-01-21T01:00:00+05:30",
        gpu_stop=None,
        max_vram_gib=8,
        dry_run=True,
    )
    driver.configure_window(args)
    assert args.allocation_end_epoch - args.stop_epoch == 300
    assert args.start_epoch < args.stop_epoch < args.allocation_end_epoch


def test_shared_stage_guard_is_still_train_only_and_eight_gib(driver, tmp_path):
    args = argparse.Namespace(
        allow_shared_calibration=True,
        allowed_foreign_pid=["123:456"],
        max_vram_gib=8,
        stop_epoch=time.time() + 1000,
        session=tmp_path,
    )
    assert driver.configure_shared(args, [{"stage": "calibration"}])[
        "allowed_foreign_pid_births"
    ] == {"123": 456}
    with pytest.raises(ValueError, match="only TRAIN calibration"):
        driver.configure_shared(args, [{"stage": "heldout"}])
    args.max_vram_gib = 9
    with pytest.raises(ValueError, match="8 GiB"):
        driver.configure_shared(args, [{"stage": "calibration"}])


def test_dry_run_never_queries_gpu_starts_process_or_writes_session(driver, tmp_path, monkeypatch):
    import quant_frontier.device as device
    import quant_frontier.runner as runner

    plan = tmp_path / "plan.json"
    write_json(
        plan,
        {
            "base_specs": {"falcon3-3b": "/not-staged/base.json"},
            "jobs": [{"id": "base", "model": "falcon3-3b", "stage": "heldout", "recipe": "bf16"}],
        },
    )
    args = argparse.Namespace(
        session=tmp_path / "future-session",
        campaign="future",
        plan=plan,
        artifacts=None,
        expected_source="source",
        slot_start="2035-01-20T18:00:00+05:30",
        allocation_end="2035-01-20T20:00:00+05:30",
        gpu_stop=None,
        max_vram_gib=12,
        device_index=0,
        dry_run=True,
        allow_shared_calibration=False,
        allowed_foreign_pid=[],
    )
    driver.configure_window(args)
    monkeypatch.setattr(runner, "source_digest", lambda: "source")
    monkeypatch.setattr(device, "package_versions", lambda: {"python": "cpu-only"})
    monkeypatch.setattr(
        driver, "gpu_snapshot", lambda *a: pytest.fail("Dry run must not query GPU")
    )
    monkeypatch.setattr(
        driver.subprocess, "Popen", lambda *a, **k: pytest.fail("Dry run must not launch processes")
    )
    preview = driver.preview(args)
    assert (
        preview["execution_started"] is preview["gpu_queried"] is preview["files_written"] is False
    )
    assert preview["jobs"][0]["preview_status"] == "requires_staged_inputs"
    assert "_worker" in preview["jobs"][0]["worker_command"]
    assert not args.session.exists()
    args.expected_source = "wrong-source"
    with pytest.raises(ValueError, match="Source digest mismatch"):
        driver.preview(args)
