"""Sequential cached-artifact benchmark, independently bounded by server epoch time."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from quant_frontier.common import append_jsonl, read_json, read_jsonl, write_json

MODELS = [
    "smollm3-3b",
    "falcon3-3b",
    "qwen3-4b",
    "phi4-mini",
    "granite4-micro",
    "gemma3-1b",
    "gemma3-1b-qat",
]
RECIPES = ["bf16", "nf4", "int8", "fp8_dynamic"]


def merged_manifest(artifacts, manifest_dir):
    if (artifacts / "manifest.json").is_file():
        return read_json(artifacts / "manifest.json")
    manifest = {"schema_version": 1, "models": {}}
    for path in sorted(manifest_dir.glob("*.json")):
        item = read_json(path)
        if "models" not in item or "data" not in item:
            continue
        if "data" in manifest and manifest["data"] != item["data"]:
            raise ValueError("Cached manifests disagree on evaluation data")
        manifest["data"] = item["data"]
        manifest["models"].update(item["models"])
    if not manifest.get("data", {}).get("ready"):
        raise ValueError("No staged evaluation data in cached manifests")
    return manifest


def configuration(context, batch, models=None, recipes=None):
    return {
        "schema_version": 1,
        "name": f"quiet-b{batch}-c{context}-r10",
        "backend": "hf",
        "baseline_policy": "native_bf16_required",
        "workloads": [{"batch_size": batch, "context_length": context, "new_tokens": 64}],
        "repeats": 10,
        "warmup_requests": 2,
        "idle_seconds": 1.0,
        "energy_prefill_min_seconds": 2.0,
        "energy_prefill_max_requests": 100,
        "quality": {
            "max_tokens": 32768,
            "stride": 256,
            "arc_limit": 128,
            "arc_primary": "acc_norm",
            "batch_size": 1,
        },
        "pairs": [
            {"models": [model], "recipes": recipes or RECIPES} for model in (models or MODELS)
        ],
        "exploratory_performance_only": batch != 1,
        "quality_warning": "B1 quality excludes B4/B16 points from Pareto frontiers"
        if batch != 1
        else None,
    }


def gpu_idle(device_index, seconds=8):
    """Do not start the next phase until CUDA contexts have actually disappeared."""
    import pynvml as nv

    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByIndex(device_index)
        stop = time.monotonic() + seconds
        while True:
            pids = [item.pid for item in nv.nvmlDeviceGetComputeRunningProcesses(handle)]
            if not pids:
                return
            if time.monotonic() >= stop:
                raise RuntimeError(
                    f"Assigned GPU is not idle; no subsequent phase admitted: {pids}"
                )
            time.sleep(0.2)
    finally:
        nv.nvmlShutdown()


def recover(directory):
    """After worker exit, preserve results and interrupted fixed-protocol checkpoints."""
    from quant_frontier.analysis import write_report
    from quant_frontier.common import repair_jsonl_tail

    directory = Path(directory)
    results = directory / "results.jsonl"
    repair_jsonl_tail(results)
    done = {row["task_id"] for row in read_jsonl(results)}
    for path in sorted((directory / "jobs").glob("*.json")):
        spec = read_json(path)
        if "artifact" not in spec or "config" not in spec or spec["task_id"] in done:
            continue
        output = path.with_suffix(".result.json")
        checkpoint = output.with_suffix(".checkpoint.json")
        row = (
            read_json(output)
            if output.exists()
            else (
                (read_json(checkpoint) if checkpoint.exists() else {})
                | {
                    "task_id": spec["task_id"],
                    "status": "interrupted",
                    "reason": "Session boundary interrupted worker; fixed-protocol checkpoint preserved",
                }
            )
        )
        append_jsonl(results, row)
        done.add(spec["task_id"])
    write_report(directory)


def consolidate(session):
    from quant_frontier.analysis import write_report

    rows = []
    for directory in sorted((session / "runs").glob("*")):
        recover(directory)
        rows.extend(read_jsonl(directory / "results.jsonl"))
    temporary = session / "results.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    temporary.replace(session / "results.jsonl")
    write_report(session)


def run_bounded(args):
    from quant_frontier.runner import run, source_digest

    session = args.session.resolve()
    if not args.start_epoch <= time.time() < args.stop_epoch - 60:
        raise RuntimeError("Server clock is outside the authorized benchmark interval")
    with (session / "controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (session / "controller.pid").write_text(str(os.getpid()) + "\n")
        write_json(
            session / "controller-identity.json",
            {
                "pid": os.getpid(),
                "process_group": os.getpgrp(),
                "source_digest": source_digest(),
                "stop_epoch": args.stop_epoch,
            },
        )
        manifest = merged_manifest(args.artifacts, args.manifest_dir)
        manifest_path = session / "artifact-manifest.json"
        write_json(manifest_path, manifest)
        priority = MODELS[:2]
        phases = [
            ("b1-c512-priority", 1, 512, priority, RECIPES, 1800),
            ("b1-c2048-priority", 1, 2048, priority, ["bf16", "nf4", "fp8_dynamic"], 1800),
            ("b1-c512-remaining", 1, 512, MODELS[2:], RECIPES, 2400),
            ("exploratory-b4-c512", 4, 512, priority, ["bf16", "nf4"], 600),
            ("exploratory-b16-c512", 16, 512, priority, ["bf16", "nf4"], 600),
        ]
        for name, batch, context, models, recipes, phase_cap in phases:
            remaining = args.stop_epoch - time.time() - 45 - (600 if args.nsight else 0)
            if remaining < 330:
                break
            gpu_idle(args.device_index)
            directory = session / "runs" / name
            if directory.exists():
                raise ValueError(f"Fresh phase directory required: {directory}")
            config_path = session / "configs" / f"{name}.json"
            write_json(config_path, configuration(context, batch, models, recipes))
            write_json(
                session / "status.json",
                {"state": "running", "phase": name, "remaining_seconds": remaining},
            )
            append_jsonl(
                session / "events.jsonl",
                {"event": "phase_start", "phase": name, "epoch": time.time()},
            )
            try:
                run(
                    config_path,
                    args.artifacts,
                    directory,
                    args.max_vram_gib,
                    args.device_index,
                    int(min(remaining, phase_cap or remaining)),
                    model_ids=set(models),
                    max_job_seconds=300 if batch == 1 else 180,
                    verify_hashes=False,
                    manifest_path=manifest_path,
                    execution_mode="quiet_cached_artifacts"
                    if batch == 1
                    else "quiet_cached_exploratory_batched_quality_b1",
                )
            except Exception as exc:
                append_jsonl(
                    session / "events.jsonl",
                    {
                        "event": "phase_error",
                        "phase": name,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
            gpu_idle(args.device_index)
            consolidate(session)
            append_jsonl(
                session / "events.jsonl",
                {"event": "phase_end", "phase": name, "epoch": time.time()},
            )
        # Profiles are admitted only after production phases and use a separate directory.
        remaining = args.stop_epoch - time.time() - 45
        if args.nsight and remaining >= 180:
            from quant_frontier.profiling import profile_completed

            source = session / "runs" / "b1-c512-priority"
            rows = [
                r
                for r in read_jsonl(source / "results.jsonl")
                if r.get("status") == "complete"
                and r.get("configuration", {}).get("model", {}).get("id") == "smollm3-3b"
                and r.get("configuration", {}).get("recipe", {}).get("id") in {"bf16", "nf4"}
            ]
            if rows:
                gpu_idle(args.device_index)
                destination = session / "diagnostics" / "smollm3-3b"
                (destination / "jobs").mkdir(parents=True)
                for row in rows:
                    shutil.copy2(source / "jobs" / f"{row['task_id']}.json", destination / "jobs")
                    append_jsonl(destination / "results.jsonl", row)
                write_json(
                    session / "status.json",
                    {
                        "state": "profiling",
                        "purpose": "diagnostic_only_no_frontier_timing_or_energy",
                    },
                )
                profile_completed(
                    destination, min(360, remaining), absolute_end_epoch=args.stop_epoch - 30
                )
                gpu_idle(args.device_index)
        consolidate(session)
        write_json(session / "status.json", {"state": "done", "finished_epoch": time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--start-epoch", type=float, required=True)
    parser.add_argument(
        "--stop-epoch",
        type=float,
        required=True,
        help="Absolute 23:45 IST stop, including the explicit date",
    )
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/slot-20261016-1800"))
    parser.add_argument(
        "--manifest-dir", type=Path, default=Path("results/slot-20261016-1800/inbox")
    )
    parser.add_argument("--max-vram-gib", type=float, default=12)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--nsight", action="store_true")
    parser.add_argument("--_bounded", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.session.mkdir(parents=True, exist_ok=True)
    if args._bounded:
        run_bounded(args)
        return
    if time.time() < args.start_epoch:
        raise RuntimeError("Do not launch before the authorized allocation starts")
    seconds = args.stop_epoch - time.time() - 10
    if seconds < 120:
        raise RuntimeError("Not enough allocation time remains")
    import pynvml as nv

    nv.nvmlInit()
    try:
        uuid = nv.nvmlDeviceGetUUID(nv.nvmlDeviceGetHandleByIndex(args.device_index))
    finally:
        nv.nvmlShutdown()
    guardian = Path(__file__).resolve().parents[1] / "src/quant_frontier/profiler_guard.py"
    if not guardian.is_file():
        raise RuntimeError("The verified owned-process profiler guardian is required")
    command = [
        "timeout",
        "--signal=TERM",
        "--kill-after=5",
        str(seconds),
        sys.executable,
        str(guardian),
        "--status",
        str((args.session / "controller-guard.json").resolve()),
        "--deadline-epoch",
        str(args.stop_epoch - 10),
        "--gpu-uuid",
        uuid,
        "--",
        sys.executable,
        str(Path(__file__).resolve()),
        *sys.argv[1:],
        "--_bounded",
    ]
    write_json(
        args.session / "launcher.json",
        {
            "command": command,
            "start_epoch": args.start_epoch,
            "stop_epoch": args.stop_epoch,
            "launcher_pid": os.getpid(),
        },
    )
    process = subprocess.Popen(command, start_new_session=True)
    write_json(
        args.session / "watchdog.json",
        {
            "pid": process.pid,
            "process_group": process.pid,
            "independent_deadline": args.stop_epoch - 10,
        },
    )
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
        consolidate(args.session)
        from quant_frontier.exporting import bundle_metrics

        bundle_metrics(args.session, args.session / "metrics.zip")
    print(
        f"SESSION EXIT {code}; verified-format metrics archive at {args.session / 'metrics.zip'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
