"""Bound one standalone Nsight Compute retry without changing benchmark sources."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def metric_values(path):
    if not path.is_file():
        return {}
    lines = path.read_text(errors="replace").splitlines()
    start = next(
        (i for i, line in enumerate(lines) if '"Metric Name"' in line or line.startswith('"ID",')),
        None,
    )
    if start is None:
        return {}
    values = {}
    for row in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
        if "Metric Name" not in row:
            if not row.get("ID"):
                continue  # The raw page inserts a separate row containing metric units.
            for name, raw in row.items():
                if "__" not in name:
                    continue
                try:
                    value = float(raw.replace(",", ""))
                except (AttributeError, ValueError):
                    continue
                values[name] = values.get(name, 0) + value
            continue
        name = row.get("Metric Name")
        try:
            value = float(row.get("Metric Value", "").replace(",", ""))
        except ValueError:
            continue
        if name:
            values[name] = values.get(name, 0) + value
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ncu", default="/opt/nvidia/nsight-compute/2026.2.1/ncu")
    parser.add_argument("--timeout-seconds", type=float, default=40)
    parser.add_argument("--trace-workload", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0 < args.timeout_seconds <= 175:
        parser.error("timeout must be greater than zero and at most 175 seconds")
    spec = json.loads(Path(args.spec).read_text())
    directory = Path(args.output_dir)
    read = "dram__bytes_op_read.sum"
    write = "dram__bytes_op_write.sum"
    command = [
        args.ncu,
        "--target-processes=application-only",
        "--replay-mode=app-range",
        "--nvtx",
        "--nvtx-include=decode/",
        "--cache-control=none",
        "--clock-control=none",
        "--disable-extra-suffixes",
        "--import-sass=no",
        "--apply-rules=no",
        "--launch-count=1",
        "--metrics",
        f"{read},{write},gpu__time_duration.sum",
        "--page=raw",
        "--print-units=base",
        "--csv",
        "--log-file",
        str(directory / "decode-counters.csv"),
        "--force-overwrite",
        "--export",
        str(directory / "decode"),
        sys.executable,
        "scripts/nsight_workload.py",
        "--spec",
        args.spec,
        "--phase=decode",
        "--output",
        str(directory / "decode-workload.json"),
    ]
    record = {
        "task_id": spec["task_id"],
        "purpose": "diagnostic_profile_only",
        "energy_and_latency_excluded_from_frontier": True,
        "method": "app-range; NVTX decode/; application-only; compile_threads=1",
        "command": command,
        "timeout_seconds": args.timeout_seconds,
        "max_termination_grace_seconds": 4,
        "complete": False,
    }
    if args.dry_run:
        print(json.dumps(record, indent=2))
        return
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=spec["gpu_uuid"],
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TORCHINDUCTOR_COMPILE_THREADS="1",
        PYTHONUNBUFFERED="1",
        TMPDIR=str(Path.home() / ".tmp"),
    )
    if args.trace_workload:
        env["QF_PROFILE_DEBUG"] = "1"
    Path(env["TMPDIR"]).mkdir(mode=0o700, exist_ok=True)
    started = time.time()
    with (directory / "ncu.log").open("w") as log:
        process = subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        record["process_group_id"] = process.pid
        try:
            record["returncode"] = process.wait(timeout=args.timeout_seconds)
        except subprocess.TimeoutExpired:
            record["timed_out"] = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2)
            record["returncode"] = process.returncode
    record["started_epoch"] = started
    record["finished_epoch"] = time.time()
    record["seconds"] = record["finished_epoch"] - started
    metrics = metric_values(directory / "decode-counters.csv")
    record["metrics_base_units"] = metrics
    record["decode_dram_read_bytes"] = metrics.get(read)
    record["decode_dram_write_bytes"] = metrics.get(write)
    duration = metrics.get("gpu__time_duration.sum")
    record["profiled_range_gpu_ns"] = duration
    complete = record["returncode"] == 0 and all(
        name in metrics for name in (read, write, "gpu__time_duration.sum")
    )
    record["complete"] = complete
    if complete:
        total = metrics[read] + metrics[write]
        record["decode_dram_bytes_per_token"] = total / spec["workload"]["batch_size"]
        record["profiled_range_bandwidth_gb_s"] = total / duration if duration else None
    (directory / "profile.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
