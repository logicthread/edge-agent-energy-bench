"""Fill missing Gemma diagnostics during upload gaps without delaying ready models."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from datetime import time as datetime_time
from pathlib import Path
from zoneinfo import ZoneInfo

TERMINAL = {"finished", "error", "skipped_budget"}
CASES = [
    ("gemma3-1b", "bf16", "c9c8c54997766aa2cc0c1ec842e5c6bf46cadcfb6bfd16b13884e1036d352b9d"),
    ("gemma3-1b", "nf4", "1416ca6daa56dfa4e66dd425d0e9f777a1141247f595427ca1d84de1c19a1970"),
    ("gemma3-1b-qat", "bf16", "7ac55919937727569fd350b90bd0365c8ee6a5294e6ea09edcfe10360466fc54"),
    ("gemma3-1b-qat", "nf4", "9942aa63b38919851451986b50bc36010d5add679af5e39d4d262d317cce50c7"),
]


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def gpu_pids():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    )
    return [int(pid) for pid in output.splitlines() if pid.strip().isdecimal()]


def pending_models(session, status):
    return [
        path.stem
        for path in (session / "inbox").glob("*.json")
        if status.get("models", {}).get(path.stem, {}).get("state") not in TERMINAL
    ]


def consumer_pid(session):
    leader = int((session / "controller.pid").read_text())
    children = subprocess.check_output(["pgrep", "-P", str(leader)], text=True).split()
    candidates = [
        int(pid)
        for pid in children
        if b"quant_frontier" in Path("/proc", pid, "cmdline").read_bytes()
        and b"stream" in Path("/proc", pid, "cmdline").read_bytes()
    ]
    if len(candidates) != 1:
        raise RuntimeError(f"Unexpected consumers: {candidates}")
    return candidates[0]


def complete_profile(folder):
    for filename in ("profile-recovered.json", "profile.json"):
        path = folder / filename
        if not path.is_file():
            continue
        record = read_json(path)
        if not record.get("complete") or record.get("ncu", {}).get("returncode") != 0:
            continue
        native = folder / record.get("recovered_from_native_report", "decode.ncu-rep")
        if (
            native.is_file()
            and record.get("native_report_sha256")
            == hashlib.sha256(native.read_bytes()).hexdigest()
        ):
            return True
    return False


def event(session, name, **fields):
    row = {"event": name, "server_epoch": time.time(), **fields}
    with (session / "controller-events.jsonl").open("a") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps(row), flush=True)


def cleanup_targets(model, task):
    for pid in gpu_pids():
        try:
            command = Path("/proc", str(pid), "cmdline").read_bytes()
        except FileNotFoundError:
            continue
        if (
            b"nsight_workload.py" in command
            and model.encode() in command
            and task.encode() in command
        ):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    for _ in range(30):
        remaining = gpu_pids()
        if not remaining:
            return
        time.sleep(0.1)
    raise RuntimeError(f"GPU not empty before consumer resume: {remaining}")


def collect(session, model, recipe, task, debug=True):
    pid = consumer_pid(session)
    os.kill(pid, signal.SIGSTOP)
    watchdog = None
    try:
        watchdog = subprocess.Popen(
            [
                sys.executable,
                "-c",
                f"import os,time,signal;time.sleep(225);os.kill({pid},signal.SIGCONT)",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        status = read_json(session / "status.json")
        if status["state"] != "waiting" or pending_models(session, status) or gpu_pids():
            return False
        event(
            session,
            "diagnostic_pause",
            consumer_pid=pid,
            model=model,
            recipe=recipe,
            task_id=task,
            purpose="missing_gemma_compute",
            watchdog_resume_seconds=225,
        )
        folder = session / "runs" / model / "nsight" / task
        retry_name = "retry-app-range-complete" if debug else "retry-app-range-no-debug"
        retry = folder / retry_name
        retry.mkdir(exist_ok=True)
        spec_path = session / "runs" / model / "jobs" / f"{task}.json"
        command = [
            sys.executable,
            "scripts/nsight_retry.py",
            "--spec",
            str(spec_path),
            "--output-dir",
            str(retry),
            "--timeout-seconds",
            "175",
        ]
        if debug:
            command.append("--trace-workload")
        with (retry / "collector.log").open("w") as log:
            subprocess.run(
                command,
                check=True,
                env=dict(os.environ, PYTHONPATH="src", QF_PROFILE_DEBUG="1" if debug else "0"),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=187,
            )
        result = read_json(retry / "profile.json")
        if result.get("complete"):
            record = read_json(folder / "profile.json")
            record["original_ncu"] = record["ncu"]
            record["ncu"] = {
                "returncode": 0,
                "seconds": result["seconds"],
                "log": f"{retry_name}/ncu.log",
                "method": result["method"],
                "retried": True,
            }
            for key in (
                "complete",
                "decode_dram_read_bytes",
                "decode_dram_write_bytes",
                "decode_dram_bytes_per_token",
                "profiled_range_gpu_ns",
                "profiled_range_bandwidth_gb_s",
            ):
                record[key] = result[key]
            record.update(
                method=result["method"],
                replay_mode="app-range",
                recovered_from_native_report=f"{retry_name}/decode.ncu-rep",
                native_report_sha256=hashlib.sha256(
                    (retry / "decode.ncu-rep").read_bytes()
                ).hexdigest(),
                recovered_csv=f"{retry_name}/decode-counters.csv",
                counter_csv_layout="raw_wide_columns",
                recovery_does_not_execute_gpu=True,
                energy_and_latency_excluded_from_frontier=True,
                retry_profile=f"{retry_name}/profile.json",
                range_gpu_duration_contains_interkernel_gaps=True,
                debug_trace_enabled=debug,
            )
            write_json(folder / "profile-recovered.json", record)
        event(
            session,
            "diagnostic_result",
            model=model,
            recipe=recipe,
            task_id=task,
            complete=result.get("complete"),
            seconds=result["seconds"],
            dram_bytes_per_token=result.get("decode_dram_bytes_per_token"),
        )
        return True
    finally:
        cleanup_targets(model, task)
        os.kill(pid, signal.SIGCONT)
        if watchdog is not None:
            watchdog.terminate()
            watchdog.wait(timeout=2)
        event(
            session,
            "diagnostic_resume",
            consumer_pid=pid,
            model=model,
            recipe=recipe,
            task_id=task,
            purpose="missing_gemma_compute",
            gpu_pids=[],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--without-debug", action="store_true")
    parser.add_argument("--original-bf16-only", action="store_true")
    args = parser.parse_args()
    session = Path(args.session)
    spec = read_json(session / "slot.json")
    timezone = ZoneInfo("Asia/Kolkata")
    day = datetime.fromtimestamp(spec["start_epoch"], timezone).date()
    cutoff = datetime.combine(day, datetime_time(19, 30), timezone).timestamp()
    with (session / "diagnostic.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for model, recipe, task in CASES[:1] if args.original_bf16_only else CASES:
            folder = session / "runs" / model / "nsight" / task
            if complete_profile(folder):
                event(session, "diagnostic_skip_complete", model=model, recipe=recipe, task_id=task)
                continue
            while time.time() + 200 < cutoff and not (session / "nsight-idle-stop").exists():
                status = read_json(session / "status.json")
                if status["state"] == "done":
                    return
                if (
                    status["state"] == "waiting"
                    and not pending_models(session, status)
                    and not gpu_pids()
                ):
                    if collect(session, model, recipe, task, debug=not args.without_debug):
                        break
                time.sleep(5)
            else:
                event(
                    session,
                    "diagnostic_queue_stop",
                    model=model,
                    recipe=recipe,
                    reason="cutoff_or_stop_marker",
                )
                return
            # Give the benchmark consumer time to observe newly published manifests.
            time.sleep(3)
        event(session, "diagnostic_queue_complete", purpose="missing_gemma_compute")


if __name__ == "__main__":
    main()
