import argparse
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def driver():
    path = Path(__file__).resolve().parents[1] / "scripts/run_mixed_precision_study_v2.py"
    spec = importlib.util.spec_from_file_location("mixed_v2_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shared_configuration_rejects_heldout_and_above_eight_gib(driver, tmp_path):
    args = argparse.Namespace(
        allow_shared_calibration=True,
        allowed_foreign_pid=["4123937:416923110"],
        max_vram_gib=8,
        stop_epoch=driver.STOP_EPOCH,
        session=tmp_path,
    )
    policy = driver.configure_shared(args, [{"stage": "calibration"}])
    assert policy["allowed_foreign_pid_births"] == {"4123937": 416923110}
    with pytest.raises(ValueError, match="TRAIN calibration"):
        driver.configure_shared(args, [{"stage": "heldout"}])
    args.max_vram_gib = 12
    with pytest.raises(ValueError, match="8 GiB"):
        driver.configure_shared(args, [{"stage": "calibration"}])


def test_pid_reuse_or_unknown_pid_is_never_allowlisted(driver, monkeypatch):
    monkeypatch.setattr(driver, "process_birth", lambda pid: {123: 456, 789: 999}[pid])
    assert driver.validate_foreign_processes([123], {"123": 456}) == {"123": 456}
    with pytest.raises(ValueError, match="Unknown or reused"):
        driver.validate_foreign_processes([123], {"123": 455})
    with pytest.raises(ValueError, match="Unknown or reused"):
        driver.validate_foreign_processes([123, 789], {"123": 456})
    assert driver.validate_foreign_processes([], {"123": 456}) == {}


def test_capacity_waits_until_real_headroom_is_available(driver, tmp_path, monkeypatch):
    clock = [driver.START_EPOCH + 60]
    samples = iter([8 * 1024**3, 9 * 1024**3])
    monkeypatch.setattr(driver, "SHARED_POLICY", {"history": tmp_path / "admission.jsonl"})
    monkeypatch.setattr(driver.time, "time", lambda: clock[0])
    monkeypatch.setattr(
        driver.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    monkeypatch.setattr(driver, "gpu_snapshot", lambda *args: {"free_bytes": next(samples)})
    assert driver.wait_for_shared_capacity(0, "GPU", 8, driver.STOP_EPOCH)
    assert clock[0] == driver.START_EPOCH + 62
    assert '"admitted": false' in (tmp_path / "admission.jsonl").read_text()


def test_capacity_never_admits_a_job_after_cutoff_reserve(driver, tmp_path, monkeypatch):
    clock = [driver.STOP_EPOCH - 46]
    monkeypatch.setattr(driver, "SHARED_POLICY", {"history": tmp_path / "admission.jsonl"})
    monkeypatch.setattr(driver.time, "time", lambda: clock[0])
    monkeypatch.setattr(
        driver.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    monkeypatch.setattr(driver, "gpu_snapshot", lambda *args: {"free_bytes": 8 * 1024**3})
    assert not driver.wait_for_shared_capacity(0, "GPU", 8, driver.STOP_EPOCH)
    assert clock[0] == driver.STOP_EPOCH - 45


def test_nonshared_mode_does_not_accept_a_foreign_allowlist(driver, tmp_path):
    args = argparse.Namespace(
        allow_shared_calibration=False, allowed_foreign_pid=["123:456"], session=tmp_path
    )
    with pytest.raises(ValueError, match="requires shared"):
        driver.configure_shared(args, [{"stage": "calibration"}])
