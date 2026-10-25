"""Recover CSV counters from completed native Nsight reports without GPU execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from nsight_retry import metric_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--ncu", default="/opt/nvidia/nsight-compute/2026.2.1/ncu")
    args = parser.parse_args()
    for native in Path(args.session).glob("runs/*/nsight/*/decode.ncu-rep"):
        directory = native.parent
        recovered_path = directory / "profile-recovered.json"
        if recovered_path.is_file():
            existing = json.loads(recovered_path.read_text())
            if existing.get("complete") and existing.get("ncu", {}).get("retried"):
                if not existing.get("method"):
                    existing["method"] = existing["ncu"].get("method")
                    recovered_path.write_text(json.dumps(existing, indent=2) + "\n")
                continue
            if (
                existing.get("complete")
                and existing.get("native_report_sha256")
                == hashlib.sha256(native.read_bytes()).hexdigest()
                and (directory / existing.get("recovered_csv", "missing.csv")).is_file()
                and existing.get("method")
            ):
                continue
        profile_path = directory / "profile.json"
        if not profile_path.is_file():
            continue
        record = json.loads(profile_path.read_text())
        if record.get("ncu", {}).get("returncode") != 0:
            continue
        csv_path = directory / "decode-counters-recovered.csv"
        command = [
            args.ncu,
            "--import",
            str(native),
            "--page=raw",
            "--csv",
            "--print-units=base",
            "--log-file",
            str(csv_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        (directory / "ncu-recovery.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            continue
        values = metric_values(csv_path)
        read = values.get("dram__bytes_op_read.sum", values.get("dram__bytes_read.sum"))
        write = values.get("dram__bytes_op_write.sum", values.get("dram__bytes_write.sum"))
        duration = values.get("gpu__time_duration.sum")
        if read is None or write is None or duration is None:
            continue
        spec = json.loads((directory.parent.parent / "jobs" / f"{directory.name}.json").read_text())
        total = read + write
        record.update(
            complete=True,
            decode_dram_read_bytes=read,
            decode_dram_write_bytes=write,
            decode_dram_bytes_per_token=total / spec["workload"]["batch_size"],
            profiled_range_gpu_ns=duration,
            profiled_range_bandwidth_gb_s=total / duration if duration else None,
            recovered_from_native_report=native.name,
            native_report_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
            recovered_csv=csv_path.name,
            counter_csv_layout="raw_wide_columns",
            recovery_does_not_execute_gpu=True,
            energy_and_latency_excluded_from_frontier=True,
            method="range replay; native report CSV export",
            replay_mode="range",
            range_gpu_duration_contains_interkernel_gaps=True,
        )
        record["ncu"]["method"] = record["method"]
        (directory / "profile-recovered.json").write_text(json.dumps(record, indent=2) + "\n")
    recovered = []
    for path in Path(args.session).glob("runs/*/nsight/*/profile-recovered.json"):
        record = json.loads(path.read_text())
        if not record.get("complete"):
            continue
        if not record.get("method") and record.get("ncu", {}).get("method"):
            record["method"] = record["ncu"]["method"]
            path.write_text(json.dumps(record, indent=2) + "\n")
        recovered.append(record)
    (Path(args.session) / "nsight-counter-recovery.json").write_text(
        json.dumps(recovered, indent=2) + "\n"
    )
    print(json.dumps(recovered, indent=2))


if __name__ == "__main__":
    main()
