"""One GPU consumer; uploaders publish immutable manifests only after full transfer."""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import time
from pathlib import Path
from zoneinfo import ZoneInfo

from .analysis import write_report
from .common import append_jsonl, read_json, read_jsonl, repair_jsonl_tail, write_json
from .device import detect
from .runner import run


def slot_window(day):
    date = dt.date.fromisoformat(day)
    zone = ZoneInfo("Asia/Kolkata")
    return tuple(dt.datetime.combine(date, dt.time(hour), zone).timestamp() for hour in (18, 20))


def can_admit(now, benchmark_end, model_budget, reserve=30):
    return benchmark_end - now >= model_budget + reserve


def merge_session(session):
    session = Path(session)
    rows = [
        row
        for path in sorted((session / "runs").glob("*/results.jsonl"))
        for row in read_jsonl(path)
    ]
    temporary = session / "results.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    temporary.replace(session / "results.jsonl")
    write_report(session)


def finalize_session(session):
    """Recover finished or interrupted workers only after the controller has stopped."""
    session = Path(session)
    for directory in sorted((session / "runs").glob("*")):
        results = directory / "results.jsonl"
        repair_jsonl_tail(results)
        done = {r["task_id"] for r in read_jsonl(results)}
        for spec_path in sorted((directory / "jobs").glob("*.json")):
            spec = read_json(spec_path)
            if "config" not in spec or "artifact" not in spec or spec["task_id"] in done:
                continue
            result_path = spec_path.with_suffix(".result.json")
            checkpoint_path = result_path.with_suffix(".checkpoint.json")
            if result_path.exists():
                row = read_json(result_path)
            else:
                row = (read_json(checkpoint_path) if checkpoint_path.exists() else {}) | {
                    "task_id": spec["task_id"],
                    "status": "interrupted",
                    "reason": "Controller stopped at its allocation boundary or failed; partial checkpoint retained",
                }
            append_jsonl(results, row)
            done.add(spec["task_id"])
    merge_session(session)
    state_path = session / "model-state.json"
    state = read_json(state_path) if state_path.exists() else {}
    for model_id, item in state.items():
        if item.get("state") == "running":
            item["state"] = "interrupted"
            item["job_statuses"] = [
                r["status"] for r in read_jsonl(session / "runs" / model_id / "results.jsonl")
            ]
    write_json(state_path, state)


def consume_uploads(spec_path):
    spec = read_json(spec_path)
    session = Path(spec["session_dir"])
    session.mkdir(parents=True, exist_ok=True)
    with (session / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _consume(spec, session)


def _consume(spec, session):
    start, end = spec["start_epoch"], spec["end_epoch"]
    if not start <= time.time() < end:
        raise ValueError("Server clock is outside the authorized allocation")
    cleanup_halt = session / "gpu-cleanup-unverified.json"
    if cleanup_halt.is_file():
        raise RuntimeError(
            "Session halted because profiler-owned CUDA cleanup is unverified; "
            "verify cleanup and use a fresh session before admitting GPU work"
        )
    write_json(session / "device.json", detect())
    state_path = session / "model-state.json"
    state = read_json(state_path) if state_path.exists() else {}
    events = session / "controller-events.jsonl"
    status_path = session / "status.json"
    terminal = {"finished", "error", "skipped_budget", "skipped_cleanup"}
    halt_reason = None
    try:
        while True:
            remaining = spec["benchmark_end_epoch"] - time.time()
            write_json(
                status_path,
                {"state": "waiting", "remaining_seconds": max(0, remaining), "models": state},
            )
            if not can_admit(
                time.time(), spec["benchmark_end_epoch"], spec["model_budget_seconds"]
            ):
                break
            ready = [
                m
                for m in spec["model_order"]
                if state.get(m, {}).get("state") not in terminal
                and (session / "inbox" / f"{m}.json").is_file()
            ]
            if not ready:
                if (session / "uploads-closed.json").is_file():
                    break
                time.sleep(min(2, max(0, remaining)))
                continue
            model_id = ready[0]
            manifest_path = session / "inbox" / f"{model_id}.json"
            began = time.time()
            state[model_id] = {"state": "running", "started_epoch": began}
            write_json(state_path, state)
            write_json(status_path, {"state": "running", "model": model_id, "models": state})
            append_jsonl(events, {"event": "model_start", "model": model_id, "server_epoch": began})
            abort_gpu_work = False
            try:
                run(
                    spec["config"],
                    spec["artifacts"],
                    session / "runs" / model_id,
                    spec["max_vram_gib"],
                    spec["device_index"],
                    spec["model_budget_seconds"],
                    model_ids={model_id},
                    max_job_seconds=spec["max_job_seconds"],
                    verify_hashes=True,
                    manifest_path=manifest_path,
                    execution_mode="concurrent_model_transfers",
                )
                rows = read_jsonl(session / "runs" / model_id / "results.jsonl")
                if spec.get("nsight", False):
                    from .profiling import ProfilingCleanupError, profile_completed

                    profile_budget = min(
                        360,
                        spec["model_budget_seconds"] - (time.time() - began) - 15,
                        spec["benchmark_end_epoch"] - time.time() - 30,
                    )
                    if profile_budget >= 40:
                        print(
                            f"NSIGHT {model_id}: separate diagnostics ({profile_budget:.0f}s cap)",
                            flush=True,
                        )
                        try:
                            profile_completed(
                                session / "runs" / model_id,
                                profile_budget,
                                absolute_end_epoch=spec["benchmark_end_epoch"] - 30,
                            )
                        except Exception as exc:
                            abort_gpu_work = isinstance(exc, ProfilingCleanupError)
                            if abort_gpu_work:
                                halt_reason = "profiler-owned CUDA cleanup unverified"
                                write_json(
                                    cleanup_halt,
                                    {
                                        "reason": halt_reason,
                                        "model": model_id,
                                        "error": f"{type(exc).__name__}: {exc}",
                                        "server_epoch": time.time(),
                                    },
                                )
                            append_jsonl(
                                events,
                                {
                                    "event": "profiling_error",
                                    "model": model_id,
                                    "reason": f"{type(exc).__name__}: {exc}",
                                    "further_gpu_work_aborted": abort_gpu_work,
                                },
                            )
                state[model_id] = {
                    "state": "finished",
                    "started_epoch": began,
                    "finished_epoch": time.time(),
                    "job_statuses": [r["status"] for r in rows],
                }
                if abort_gpu_work:
                    state[model_id]["profiling_status"] = "cleanup_unverified"
            except Exception as exc:
                state[model_id] = {
                    "state": "error",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "started_epoch": began,
                    "finished_epoch": time.time(),
                }
            write_json(state_path, state)
            merge_session(session)
            append_jsonl(
                events,
                {
                    "event": "model_end",
                    "model": model_id,
                    "server_epoch": time.time(),
                    "result": state[model_id],
                },
            )
            if abort_gpu_work:
                # Do not admit another model when a profiler CUDA context is unverified.
                break
    finally:
        for model_id in spec["model_order"]:
            if halt_reason and state.get(model_id, {}).get("state") not in {"finished", "error"}:
                state[model_id] = {
                    "state": "skipped_cleanup",
                    "reason": halt_reason,
                    "ready_manifest": (session / "inbox" / f"{model_id}.json").is_file(),
                }
            elif model_id not in state:
                state[model_id] = {
                    "state": "skipped_budget"
                    if (session / "inbox" / f"{model_id}.json").is_file()
                    else "not_uploaded"
                }
        write_json(state_path, state)
        merge_session(session)
        write_json(
            status_path,
            {
                "state": "done",
                "models": state,
                "finished_epoch": time.time(),
                "halt_reason": halt_reason,
            },
        )
