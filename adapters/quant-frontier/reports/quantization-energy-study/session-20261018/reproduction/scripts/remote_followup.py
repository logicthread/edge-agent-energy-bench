"""Run an explicit supplemental matrix under an independent absolute deadline.

Use a separate campaign directory and a frozen PYTHONPATH for each source version.
The primary controller and its collector must finish before launching this command.
"""

from __future__ import annotations

import argparse
import fcntl
import inspect
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from remote_next_session import MODELS, RECIPES, configuration, consolidate, gpu_idle

from quant_frontier.common import append_jsonl, file_hash, read_json, write_json


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_plan(plan):
    phases = plan.get("phases", [])
    require(bool(phases), "Supplemental plan has no phases")
    names = set()
    for phase in phases:
        name = phase["name"]
        require(
            isinstance(name, str)
            and bool(name)
            and Path(name).name == name
            and not name.startswith(".")
            and name not in names,
            "Invalid or duplicate phase name",
        )
        names.add(name)
        for key in ("batch", "context"):
            require(
                isinstance(phase[key], int) and not isinstance(phase[key], bool) and phase[key] > 0,
                f"{key} must be a positive integer",
            )
        for key, allowed in (("models", MODELS), ("recipes", RECIPES)):
            values = phase[key]
            require(
                isinstance(values, list)
                and bool(values)
                and len(set(values)) == len(values)
                and set(values).issubset(allowed),
                f"Invalid or empty {key} list",
            )
        require(
            isinstance(phase.get("matched_quality_batch", False), bool),
            "matched_quality_batch must be boolean",
        )
        require(
            isinstance(phase["execution_mode"], str) and bool(phase["execution_mode"]),
            "Explicit execution_mode required",
        )
        for key in ("budget_seconds", "job_seconds"):
            if key in phase:
                require(
                    isinstance(phase[key], (int, float))
                    and not isinstance(phase[key], bool)
                    and math.isfinite(phase[key])
                    and phase[key] >= 60,
                    f"Invalid {key}",
                )
    if any(phase.get("matched_quality_batch") for phase in phases):
        from quant_frontier import evaluation
        from quant_frontier.backend import HFBackend

        require(
            hasattr(HFBackend, "score_windows_batched")
            and hasattr(HFBackend, "choice_window")
            and "quality_batch_size" in inspect.signature(HFBackend.estimate_memory).parameters
            and "batch_size" in inspect.signature(evaluation.evaluate_ppl).parameters
            and "batch_size" in inspect.signature(evaluation.evaluate_arc).parameters
            and hasattr(evaluation, "QUALITY_BATCH_PROTOCOL"),
            "Matched quality requires the verified batched-quality source package",
        )
    return phases


def validate_admission(args, now=None, minimum_remaining=90):
    from quant_frontier.runner import source_digest

    now = time.time() if now is None else now
    require(source_digest() == args.expected_source, "Frozen source digest mismatch")
    require(
        math.isfinite(args.start_epoch)
        and math.isfinite(args.stop_epoch)
        and args.start_epoch < args.stop_epoch,
        "Finite ordered campaign epochs required",
    )
    require(
        math.isfinite(args.max_vram_gib) and args.max_vram_gib > 0,
        "VRAM cap must be finite and positive",
    )
    primary = read_json(args.primary_session / "controller-identity.json")
    require(args.stop_epoch <= primary["stop_epoch"], "Campaign exceeds primary allocation cutoff")
    launcher = args.primary_session / "launcher.json"
    if launcher.is_file():
        require(
            args.start_epoch >= read_json(launcher)["start_epoch"],
            "Campaign starts before the authorized allocation",
        )
    require(
        args.start_epoch <= now < args.stop_epoch - minimum_remaining,
        "Outside the dated supplemental benchmark interval",
    )
    require(
        read_json(args.primary_session / "status.json").get("state") == "done",
        "Primary production controller or collector is still active",
    )
    guard = read_json(args.primary_session / "controller-guard.json")
    require(
        guard.get("cleanup_verified") is True
        and not guard.get("surviving_processes")
        and not guard.get("surviving_gpu_pids"),
        "Primary guardian cleanup is not verified",
    )
    validate_plan(read_json(args.plan))


@contextmanager
def primary_ownership(args):
    # The guardian inherits this open-file lock, so parent SIGKILL cannot release ownership early.
    with (args.primary_session / "controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate_admission(args, minimum_remaining=375)
        yield handle


def child_arguments(args):
    return [
        "--session",
        str(args.session),
        "--primary-session",
        str(args.primary_session),
        "--plan",
        str(args.plan),
        "--artifacts",
        str(args.artifacts),
        "--manifest",
        str(args.manifest),
        "--expected-source",
        args.expected_source,
        "--start-epoch",
        str(args.start_epoch),
        "--stop-epoch",
        str(args.stop_epoch),
        "--max-vram-gib",
        str(args.max_vram_gib),
        "--device-index",
        str(args.device_index),
    ]


def run_phases(args):
    from quant_frontier.runner import run, source_digest

    validate_admission(args)
    with (args.session / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(
            args.session / "controller-identity.json",
            {
                "pid": os.getpid(),
                "source_digest": source_digest(),
                "start_epoch": args.start_epoch,
                "stop_epoch": args.stop_epoch,
                "primary_session": str(args.primary_session),
            },
        )
        phases = read_json(args.plan)["phases"]
        for phase in phases:
            if source_digest() != args.expected_source:
                raise RuntimeError("Frozen source changed between campaign phases")
            remaining = args.stop_epoch - time.time() - 45
            if remaining < 330:
                break
            name = phase["name"]
            if Path(name).name != name or name.startswith("."):
                raise ValueError("Phase names must be plain directory names")
            destination = args.session / "runs" / name
            if destination.exists():
                raise ValueError(f"A fresh campaign phase is required: {destination}")
            gpu_idle(args.device_index)
            config = configuration(
                phase["context"], phase["batch"], phase["models"], phase["recipes"]
            )
            if phase.get("matched_quality_batch"):
                config["quality"]["batch_size"] = phase["batch"]
                config["exploratory_performance_only"] = False
                config["quality_warning"] = None
            config["name"] = name
            config_path = args.session / "configs" / f"{name}.json"
            write_json(config_path, config)
            write_json(args.session / "status.json", {"state": "running", "phase": name})
            append_jsonl(
                args.session / "events.jsonl",
                {"event": "phase_start", "phase": phase, "epoch": time.time()},
            )
            try:
                run(
                    config_path,
                    args.artifacts,
                    destination,
                    args.max_vram_gib,
                    args.device_index,
                    int(min(remaining, phase.get("budget_seconds", remaining))),
                    max_job_seconds=phase.get("job_seconds", 300),
                    verify_hashes=False,
                    manifest_path=args.manifest,
                    execution_mode=phase["execution_mode"],
                )
            except Exception as exc:
                append_jsonl(
                    args.session / "events.jsonl",
                    {"event": "phase_error", "phase": name, "error": repr(exc)},
                )
            gpu_idle(args.device_index)
            consolidate(args.session)
            append_jsonl(
                args.session / "events.jsonl",
                {"event": "phase_end", "phase": name, "epoch": time.time()},
            )
        consolidate(args.session)
        write_json(args.session / "status.json", {"state": "done", "epoch": time.time()})


def launch(args, primary_lock):
    from quant_frontier.runner import source_digest

    if source_digest() != args.expected_source:
        raise RuntimeError("Source digest mismatch before launch")
    require(
        not (args.session / "launcher.json").exists() and not (args.session / "runs").exists(),
        "A fresh campaign directory is required",
    )
    plan_source = args.plan
    args.plan = args.session / "plan.json"
    shutil.copy2(plan_source, args.plan)
    seconds = args.stop_epoch - time.time() - 10
    if time.time() < args.start_epoch or seconds < 330:
        raise RuntimeError("Insufficient time inside the authorized interval")
    gpu_idle(args.device_index)
    import pynvml as nv

    import quant_frontier

    nv.nvmlInit()
    try:
        uuid = nv.nvmlDeviceGetUUID(nv.nvmlDeviceGetHandleByIndex(args.device_index))
    finally:
        nv.nvmlShutdown()
    guardian = Path(quant_frontier.__file__).parent / "profiler_guard.py"
    command = [
        "timeout",
        "--signal=TERM",
        "--kill-after=5",
        str(seconds),
        sys.executable,
        str(guardian),
        "--status",
        str(args.session / "controller-guard.json"),
        "--deadline-epoch",
        str(args.stop_epoch - 10),
        "--gpu-uuid",
        uuid,
        "--",
        sys.executable,
        str(Path(__file__).resolve()),
        *child_arguments(args),
        "--_bounded",
    ]
    write_json(
        args.session / "launcher.json",
        {
            "command": command,
            "launcher_pid": os.getpid(),
            "stop_epoch": args.stop_epoch,
            "source_digest": source_digest(),
            "plan": read_json(args.plan),
            "plan_sha256": file_hash(args.plan),
            "primary_session": str(args.primary_session),
            "python_executable": sys.executable,
            "package_root": str(Path(quant_frontier.__file__).parent.resolve()),
        },
    )
    process = subprocess.Popen(command, start_new_session=True, pass_fds=(primary_lock.fileno(),))
    write_json(args.session / "watchdog.json", {"pid": process.pid})
    code = None
    try:
        code = process.wait(timeout=max(1, args.stop_epoch - time.time()))
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)
        # Preserve the raw campaign even if deriving its summary fails.
        try:
            consolidate(args.session)
        finally:
            from quant_frontier.exporting import bundle_metrics

            guard_path = args.session / "controller-guard.json"
            guard = read_json(guard_path) if guard_path.is_file() else {}
            cleanup_verified = (
                guard.get("cleanup_verified") is True
                and not guard.get("surviving_processes")
                and not guard.get("surviving_gpu_pids")
            )
            write_json(
                args.session / "campaign-exit.json",
                {"returncode": code, "cleanup_verified": cleanup_verified, "epoch": time.time()},
            )
            bundle_metrics(args.session, args.session / "metrics.zip")
    print(f"FOLLOWUP EXIT {code}", flush=True)
    if code or not cleanup_verified:
        raise SystemExit(code or 125)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--primary-session", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--start-epoch", type=float, required=True)
    parser.add_argument("--stop-epoch", type=float, required=True)
    parser.add_argument("--max-vram-gib", type=float, default=12)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--_bounded", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("session", "primary_session", "plan", "artifacts", "manifest"):
        setattr(args, name, Path(os.path.abspath(getattr(args, name))))
    require(args.session != args.primary_session, "Use a separate supplemental campaign directory")
    args.session.mkdir(parents=True, exist_ok=True)
    if args._bounded:
        run_phases(args)
        return
    with primary_ownership(args) as primary_lock:
        launch(args, primary_lock)


if __name__ == "__main__":
    main()
