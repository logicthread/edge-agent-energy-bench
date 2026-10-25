"""Collection must refuse live producers and stale snapshots."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from quant_frontier.exporting import bundle_metrics

SPEC = importlib.util.spec_from_file_location(
    "mixed_collection", Path(__file__).parents[1] / "scripts/collect_mixed_precision_results.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def session(tmp_path):
    for name, value in {
        "launcher.json": {"launcher_pid": 123},
        "controller-guard.json": {"cleanup_verified": True},
        "status.json": {"state": "done"},
    }.items():
        (tmp_path / name).write_text(json.dumps(value))
    bundle_metrics(tmp_path, tmp_path / "metrics.zip")
    return tmp_path


def probe(root):
    return subprocess.run(
        [sys.executable, "-c", MODULE.PROBE, str(root)], capture_output=True, text=True, timeout=5
    )


def test_stopped_current_archive_is_collectible(tmp_path):
    result = probe(session(tmp_path))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["guard"]["cleanup_verified"] is True


def test_previous_campaign_archive_is_not_silently_reused(tmp_path):
    root = session(tmp_path)
    (root / "launcher.json").write_text(json.dumps({"launcher_pid": 456}))
    result = probe(root)
    assert result.returncode != 0
    assert "Archive is stale" in result.stderr


def test_held_producer_lock_prevents_collection(tmp_path):
    import fcntl

    root = session(tmp_path)
    with (root / "controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = probe(root)
    assert result.returncode != 0
    assert "BlockingIOError" in result.stderr


def test_nested_next_run_session_location_is_explicit():
    path = "/server/project/results/memory-budget-studies/slot-next"
    assert MODULE.remote_session_directory("/server/project", remote_session_dir=path) == path


def test_collection_does_not_default_to_a_previous_booking():
    import pytest

    with pytest.raises(ValueError, match="explicit"):
        MODULE.remote_session_directory("/server/project")
