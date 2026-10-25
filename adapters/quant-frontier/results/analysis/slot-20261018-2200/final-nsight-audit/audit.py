"""Audit final archived diagnostic artifacts locally; no GPU or native tools required."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import statistics
import zipfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[3]
METRICS = ("dram__bytes_op_read.sum", "dram__bytes_op_write.sum", "gpu__time_duration.sum")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def parse_systems(path):
    data = list(csv.DictReader(io.StringIO(path.read_text())))
    if not data:
        return []
    duration = next(key for key in data[0] if key.startswith("Total Time ("))
    factor = {"ns": 1e-6, "us": 1e-3, "ms": 1, "s": 1000}[
        re.search(r"\(([^)]+)\)", duration).group(1)
    ]
    name = next(key for key in ("Name", "Range", "Operation") if key in data[0])
    count = "Instances" if "Instances" in data[0] else "Count"
    return [
        {
            "name": row[name],
            "instances": int(row[count]),
            "gpu_or_range_ms": float(row[duration]) * factor,
        }
        for row in data
    ]


def emit(name, data):
    if not data:
        return
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def audit(raw):
    checks, profiles, kernels, phases, files, guard_records = [], [], [], [], [], []

    def check(name, condition):
        checks.append({"check": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)

    archive = raw.parent / "metrics.zip"
    sidecar = read(Path(str(archive) + ".json"))
    check(
        "archive_transport_sha256",
        sha(archive) == sidecar["sha256"] and archive.stat().st_size == sidecar["bytes"],
    )
    manifest = read(raw / "bundle-manifest.json")
    with zipfile.ZipFile(archive) as handle:
        check("archive_crc", handle.testzip() is None)
        check(
            "archive_manifest_identity", json.loads(handle.read("bundle-manifest.json")) == manifest
        )
    for entry in manifest["files"]:
        path = raw / entry["path"]
        check(
            "bundle:" + entry["path"],
            sha(path) == entry["sha256"] and path.stat().st_size == entry["bytes"],
        )
    canonical_rows = defaultdict(list)
    sources = [raw, *(raw / "campaigns").glob("*")]
    for root in sources:
        for path in (root / "runs").glob("*/results.jsonl"):
            for row in rows(path):
                canonical_rows[row["task_id"]].append((row, path.parent))
    for path in sorted(raw.rglob("profile.json")):
        if path.parent.parent.name != "nsight":
            continue
        profile, directory = read(path), path.parent
        task, parent = profile["task_id"], path.parent.parent.parent
        label = str(path.relative_to(raw))
        check(label + ":one_canonical_row", len(canonical_rows[task]) == 1)
        row, source = canonical_rows[task][0]
        cfg = row["configuration"]
        copied_rows = [r for r in rows(parent / "results.jsonl") if r["task_id"] == task]
        check(label + ":copied_row", copied_rows == [row])
        spec_path = parent / "jobs" / (task + ".json")
        spec = read(spec_path)
        check(
            label + ":copied_spec",
            spec_path.read_bytes() == (source / "jobs" / spec_path.name).read_bytes(),
        )
        check(label + ":spec_hash", profile["job_spec_sha256"] == sha(spec_path))
        check(
            label + ":configuration",
            profile["configuration_id"] == row["configuration_id"] == canonical(cfg),
        )
        check(label + ":source_identity", cfg["source_digest"] == spec["source_digest"])
        source_paths = {
            "profiling_source_sha256": REPO / "src/quant_frontier/profiling.py",
            "guardian_source_sha256": REPO / "src/quant_frontier/profiler_guard.py",
            "workload_source_sha256": REPO / "scripts/nsight_workload.py",
        }
        if profile.get("systems_helper_source_sha256"):
            source_paths["systems_helper_source_sha256"] = (
                REPO / "scripts/profile_batch_followup.py"
            )
        for key, code_path in source_paths.items():
            check(label + ":" + key, sha(code_path) == profile[key])
        check(
            label + ":warmup",
            profile["warmup_requests"] == spec["config"]["warmup_requests"] == 2
            and profile["warmup_new_tokens"] == spec["workload"]["new_tokens"] == 64,
        )
        check(
            label + ":diagnostic_only", profile["energy_and_latency_excluded_from_frontier"] is True
        )
        for tool, phase, expected_steps in (("nsys", "all", 63), ("ncu", "decode", 1)):
            result = profile.get(tool, {})
            if result.get("returncode") is not None:
                guard = result.get("guard", {})
                guard_records.append(
                    {
                        "profile": label,
                        "tool": tool,
                        "returncode": result.get("returncode"),
                        "timed_out": result.get("timed_out"),
                        "cleanup_verified": result.get("cleanup_verified"),
                        "guard": guard,
                    }
                )
                check(
                    label + ":" + tool + ":cleanup",
                    result.get("cleanup_verified") is True
                    and guard.get("cleanup_verified") is True
                    and not guard.get("surviving_processes")
                    and not guard.get("surviving_gpu_pids"),
                )
                check(
                    label + ":" + tool + ":guard_identity",
                    read(directory / (tool + "-guard.json")) == guard,
                )
                required_flags = (
                    ("--trace=cuda,nvtx", "--capture-range=cudaProfilerApi", "--phase=all")
                    if tool == "nsys"
                    else (
                        "--target-processes=application-only",
                        "--replay-mode=app-range",
                        "--nvtx-include=decode/",
                        "--cache-control=none",
                        "--clock-control=none",
                        "--phase=decode",
                    )
                )
                check(
                    label + ":" + tool + ":capture_method",
                    all(flag in result["command"] for flag in required_flags),
                )
            if result.get("returncode") != 0:
                continue
            workload_path = directory / (
                "timeline-workload.json" if tool == "nsys" else "decode-workload.json"
            )
            workload = read(workload_path)
            check(
                label + ":" + tool + ":workload",
                workload["task_id"] == task
                and workload["recipe"] == cfg["recipe"]
                and workload["workload"] == cfg["workload"] == spec["workload"]
                and workload["weights_sha256"]
                == cfg["model"]["weights_sha256"]
                == spec["artifact"]["weights_sha256"]
                and workload["device"] == cfg["device"]
                and workload["phase"] == phase
                and workload["decode_steps_profiled"] == expected_steps
                and workload["decode_tokens_profiled"]
                == expected_steps * cfg["workload"]["batch_size"]
                and workload["energy_and_latency_excluded_from_frontier"] is True,
            )
        nsys_ok = profile.get("nsys", {}).get("returncode") == 0
        stats_ok = profile.get("nsys_stats", {}).get("returncode") == 0
        if stats_ok:
            stats = profile["nsys_stats"]
            guard = stats.get("guard", {})
            check(
                label + ":stats_cleanup",
                stats.get("cleanup_verified") is True
                and guard.get("cleanup_verified") is True
                and not guard.get("surviving_processes")
                and not guard.get("surviving_gpu_pids")
                and read(directory / "nsys-stats-guard.json") == guard,
            )
        ncu_ok = profile.get("ncu", {}).get("returncode") == 0 and profile.get("complete") is True
        item = {
            "task_id": task,
            "profile_path": label,
            "model": cfg["model"]["id"],
            "recipe": cfg["recipe"]["id"],
            "batch": cfg["workload"]["batch_size"],
            "context": cfg["workload"]["context_length"],
            "source_digest": cfg["source_digest"],
            "quality_protocol_sha256": canonical(cfg["quality_protocol"]),
            "nsys_complete": nsys_ok,
            "nsys_stats_complete": stats_ok,
            "ncu_complete": ncu_ok,
            "ncu_returncode": profile.get("ncu", {}).get("returncode"),
            "ncu_reason": profile.get("ncu", {}).get("reason")
            or ("timed_out_no_range_recorded" if profile.get("ncu", {}).get("timed_out") else ""),
            "dram_read_bytes": None,
            "dram_write_bytes": None,
            "dram_bytes_per_profiled_token": None,
            "ncu_range_span_ms_diagnostic_only": None,
            "kernel_instances_full_request": None,
            "summed_kernel_ms_full_request": None,
            "nsys_prefill_range_ms": None,
            "nsys_decode_range_ms": None,
            "unprofiled_median_request_ms": statistics.median(
                m["request_s"] for m in row["measurements"]
            )
            * 1000,
            "unprofiled_decode_j_per_token_phase_estimate": sum(
                m["decode_energy"]["raw_j"] for m in row["measurements"]
            )
            / sum(m["decode_tokens"] for m in row["measurements"]),
            "unprofiled_whole_request_j_per_output_token": sum(
                m["total_energy"]["raw_j"] for m in row["measurements"]
            )
            / sum(m["output_tokens"] for m in row["measurements"]),
        }
        if nsys_ok:
            native = directory / "timeline.nsys-rep"
            check(label + ":native_systems", native.is_file() and native.stat().st_size > 0)
            if profile.get("native_systems_report_sha256"):
                check(
                    label + ":native_systems_sha",
                    sha(native) == profile["native_systems_report_sha256"],
                )
        if nsys_ok and stats_ok:
            for suffix, output in (("cuda_gpu_kern_sum", kernels), ("nvtx_sum", phases)):
                csv_path = directory / ("timeline-summary_" + suffix + ".csv")
                entries = parse_systems(csv_path)
                for entry in entries:
                    output.append(
                        {
                            "task_id": task,
                            "model": item["model"],
                            "recipe": item["recipe"],
                            "batch": item["batch"],
                            "source_digest": item["source_digest"],
                            **entry,
                        }
                    )
                if suffix == "cuda_gpu_kern_sum":
                    item["kernel_instances_full_request"] = sum(e["instances"] for e in entries)
                    item["summed_kernel_ms_full_request"] = sum(
                        e["gpu_or_range_ms"] for e in entries
                    )
                else:
                    for entry in entries:
                        for phase in ("prefill", "decode"):
                            if entry["name"].lstrip(":") == phase:
                                item["nsys_" + phase + "_range_ms"] = entry["gpu_or_range_ms"]
        if ncu_ok:
            native, counters = (
                directory / profile["native_report"],
                directory / profile["counter_csv"],
            )
            check(label + ":ncu_native_sha", sha(native) == profile["native_report_sha256"])
            check(label + ":ncu_csv_sha", sha(counters) == profile["counter_csv_sha256"])
            lines = counters.read_text().splitlines()
            first = next(i for i, line in enumerate(lines) if line.startswith('"ID"'))
            data = list(csv.DictReader(lines[first:]))
            check(
                label + ":ncu_units",
                len(data) == 2
                and [data[0][metric] for metric in METRICS] == ["byte", "byte", "ns"]
                and data[1]["Kernel Name"] == "range",
            )
            read_bytes, write_bytes, duration_ns = [
                float(data[1][metric].replace(",", "")) for metric in METRICS
            ]
            per_token = (read_bytes + write_bytes) / cfg["workload"]["batch_size"]
            check(
                label + ":ncu_values",
                read_bytes == profile["decode_dram_read_bytes"]
                and write_bytes == profile["decode_dram_write_bytes"]
                and duration_ns == profile["profiled_range_gpu_ns"]
                and per_token == profile["decode_dram_bytes_per_token"],
            )
            item.update(
                dram_read_bytes=read_bytes,
                dram_write_bytes=write_bytes,
                dram_bytes_per_profiled_token=per_token,
                ncu_range_span_ms_diagnostic_only=duration_ns / 1e6,
            )
        for file in sorted(directory.iterdir()):
            if file.is_file():
                files.append(
                    {
                        "path": str(file.relative_to(raw)),
                        "sha256": sha(file),
                        "bytes": file.stat().st_size,
                    }
                )
        profiles.append(item)
    report = {
        "created_utc": datetime.now(UTC).isoformat(),
        "raw_root": str(raw),
        "archive_sha256": sha(archive),
        "all_checks_passed": all(c["passed"] for c in checks),
        "checks": checks,
        "bundle_files_verified": len(manifest["files"]),
        "profiles": profiles,
        "profile_count": len(profiles),
        "systems_successes": sum(p["nsys_complete"] for p in profiles),
        "compute_successes": sum(p["ncu_complete"] for p in profiles),
        "guard_records": guard_records,
        "artifact_hashes": files,
        "limitations": [
            "No NVIDIA native re-import; exported CSV correspondence relies on recorded commands and archive integrity.",
            "Profiler timing is diagnostic; never substitute for unprofiled production latency/energy.",
            "Positive short split-decode energy deltas do not validate physical phase alignment.",
            "Systems kernel summaries include prefill plus63decode steps; summed kernel duration is not request wall time.",
        ],
    }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    emit("profiles.csv", profiles)
    emit("kernels.csv", kernels)
    emit("phases.csv", phases)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "all_checks_passed",
                    "bundle_files_verified",
                    "profile_count",
                    "systems_successes",
                    "compute_successes",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    audit(parser.parse_args().raw.resolve())
