"""Independently audit the two primary Smol Nsight captures; CPU and local files only."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SESSION = REPO / "results/remote/slot-20261018-2200"
RAW = SESSION / "unpacked"
BASE = RAW / "diagnostics/smollm3-3b"
OUT = Path(__file__).resolve().parent
METRICS = ("dram__bytes_op_read.sum", "dram__bytes_op_write.sum", "gpu__time_duration.sum")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def csv_rows(path):
    return list(csv.DictReader(io.StringIO(path.read_text())))


def number(value):
    result = float(value.replace(",", ""))
    assert math.isfinite(result) and result >= 0
    return result


def emit_csv(name, rows):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def kernel_category(name):
    # Lexical categories describe observed kernel symbols, not component energy.
    if "kgemm_4bit" in name:
        return "4-bit GEMM kernel"
    if "kDequantizeBlockwise" in name:
        return "blockwise dequantization kernel"
    if "internal::gemvx::kernel" in name:
        return "cuBLAS GEMV kernel"
    if "flash_fwd" in name:
        return "Flash attention kernel"
    if "cutlass::Kernel" in name or "gemmk1_kernel" in name or "splitKreduce_kernel" in name:
        return "other matrix kernel"
    return "other kernel"


def main():
    checks, hashed, summaries, kernels, categories, commands = [], [], [], [], [], []

    def check(name, ok, detail=None):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"Audit failed: {name}: {detail}")

    archive_metadata = read(SESSION / "primary-only.zip.json")
    archive = SESSION / "primary-only.zip"
    check("downloaded_archive_sha256", sha(archive) == archive_metadata["sha256"])
    check("downloaded_archive_size", archive.stat().st_size == archive_metadata["bytes"])
    with zipfile.ZipFile(archive) as handle:
        check("archive_crc", handle.testzip() is None)

    manifest = read(RAW / "bundle-manifest.json")
    for entry in manifest["files"]:
        path = RAW / entry["path"]
        actual = sha(path)
        check(
            "bundle_file:" + entry["path"],
            actual == entry["sha256"] and path.stat().st_size == entry["bytes"],
        )
        hashed.append({"path": entry["path"], "bytes": path.stat().st_size, "sha256": actual})

    package = REPO / "src/quant_frontier"
    package_digest = canonical(
        {str(p.relative_to(package)): sha(p) for p in sorted(package.rglob("*.py"))}
    )
    diagnostic_rows = [
        json.loads(line) for line in (BASE / "results.jsonl").read_text().splitlines()
    ]
    production_rows = [
        json.loads(line)
        for line in (RAW / "runs/b1-c512-priority/results.jsonl").read_text().splitlines()
    ]
    for path in sorted((BASE / "nsight").glob("*/profile.json")):
        profile, directory = read(path), path.parent
        task, recipe = profile["task_id"], profile["recipe"]
        row = next(row for row in diagnostic_rows if row["task_id"] == task)
        original = next(row for row in production_rows if row["task_id"] == task)
        spec_path = BASE / "jobs" / (task + ".json")
        spec, cfg = read(spec_path), row["configuration"]
        check(recipe + ":copied_production_row", row == original)
        check(
            recipe + ":copied_job_bytes",
            spec_path.read_bytes()
            == (RAW / "runs/b1-c512-priority/jobs" / spec_path.name).read_bytes(),
        )
        check(recipe + ":job_spec_sha256", sha(spec_path) == profile["job_spec_sha256"])
        check(
            recipe + ":source_package_sha256",
            package_digest == spec["source_digest"] == cfg["source_digest"],
        )
        for field, source in {
            "profiling_source_sha256": package / "profiling.py",
            "guardian_source_sha256": package / "profiler_guard.py",
            "workload_source_sha256": REPO / "scripts/nsight_workload.py",
        }.items():
            check(recipe + ":" + field, sha(source) == profile[field])
        check(
            recipe + ":configuration_id",
            canonical(cfg) == row["configuration_id"] == profile["configuration_id"],
        )
        check(
            recipe + ":identity",
            profile["model"] == cfg["model"]["id"] == "smollm3-3b"
            and recipe == cfg["recipe"]["id"] == spec["recipe"],
        )
        check(
            recipe + ":isolated_production",
            row["status"] == "complete"
            and row["energy_isolated"]
            and row["process_isolation"]["isolation_known"],
        )
        check(
            recipe + ":diagnostics_excluded",
            profile["purpose"] == "diagnostic_profile_only"
            and profile["energy_and_latency_excluded_from_frontier"],
        )
        check(
            recipe + ":same_warmup",
            profile["warmup_requests"] == spec["config"]["warmup_requests"] == 2
            and profile["warmup_new_tokens"] == spec["workload"]["new_tokens"] == 64,
        )
        for tool in ("nsys", "ncu", "nsys_stats"):
            record, guard = (
                profile[tool],
                read(directory / (tool.replace("_", "-") + "-guard.json")),
            )
            check(
                recipe + ":" + tool + "_success",
                record["returncode"] == 0
                and not record["timed_out"]
                and record["cleanup_verified"],
            )
            check(
                recipe + ":" + tool + "_guard",
                record["guard"] == guard
                and guard["cleanup_verified"]
                and not guard["surviving_processes"]
                and not guard["surviving_gpu_pids"],
            )
            commands.append(
                {
                    "recipe": recipe,
                    "tool": tool,
                    "command": record["command"],
                    "started_epoch": record["started_epoch"],
                    "finished_epoch": record["finished_epoch"],
                }
            )
        check(
            recipe + ":app_range_method",
            profile["replay_mode"] == "app-range"
            and all(
                flag in profile["ncu"]["command"]
                for flag in (
                    "--replay-mode=app-range",
                    "--nvtx-include=decode/",
                    "--target-processes=application-only",
                    "--cache-control=none",
                    "--clock-control=none",
                    "--phase=decode",
                )
            ),
        )
        check(
            recipe + ":systems_capture_method",
            all(
                flag in profile["nsys"]["command"]
                for flag in ("--trace=cuda,nvtx", "--capture-range=cudaProfilerApi", "--phase=all")
            ),
        )
        for filename, phase, steps in (
            ("decode-workload.json", "decode", 1),
            ("timeline-workload.json", "all", 63),
        ):
            workload = read(directory / filename)
            check(
                recipe + ":" + filename,
                workload["task_id"] == task
                and workload["recipe"] == cfg["recipe"]
                and workload["workload"] == cfg["workload"] == spec["workload"]
                and workload["weights_sha256"]
                == cfg["model"]["weights_sha256"]
                == spec["artifact"]["weights_sha256"]
                and workload["device"] == cfg["device"]
                and workload["phase"] == phase
                and workload["decode_steps_profiled"] == steps
                and workload["decode_tokens_profiled"] == steps
                and workload["decode_start_context"] == 512
                and workload["energy_and_latency_excluded_from_frontier"],
            )
        check(
            recipe + ":native_ncu_sha256",
            sha(directory / profile["native_report"]) == profile["native_report_sha256"],
        )
        check(
            recipe + ":counter_csv_sha256",
            sha(directory / profile["counter_csv"]) == profile["counter_csv_sha256"],
        )
        lines = (directory / profile["counter_csv"]).read_text().splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith('"ID"'))
        raw_rows = list(csv.DictReader(lines[start:]))
        check(
            recipe + ":one_range_and_units",
            len(raw_rows) == 2
            and [raw_rows[0][metric] for metric in METRICS] == ["byte", "byte", "ns"]
            and raw_rows[1]["Kernel Name"] == "range"
            and "decode:" in next(v for k, v in raw_rows[1].items() if "Push/Pop_Range" in k),
        )
        metrics = {metric: number(raw_rows[1][metric]) for metric in METRICS}
        read_bytes, write_bytes, range_ns = [metrics[metric] for metric in METRICS]
        check(
            recipe + ":counter_values",
            metrics == profile["counter_parse"]["metrics"]
            and read_bytes == profile["decode_dram_read_bytes"]
            and write_bytes == profile["decode_dram_write_bytes"]
            and read_bytes + write_bytes == profile["decode_dram_bytes_per_token"]
            and range_ns == profile["profiled_range_gpu_ns"],
        )
        kernel_rows = csv_rows(directory / "timeline-summary_cuda_gpu_kern_sum.csv")
        phase_rows = {
            row["Range"].lstrip(":"): row
            for row in csv_rows(directory / "timeline-summary_nvtx_sum.csv")
        }
        memory_rows = csv_rows(directory / "timeline-summary_cuda_gpu_mem_time_sum.csv")
        grouped = {}
        for kernel in kernel_rows:
            category = kernel_category(kernel["Name"])
            item = {
                "recipe": recipe,
                "category": category,
                "instances": int(kernel["Instances"]),
                "gpu_total_ms": int(kernel["Total Time (ns)"]) / 1e6,
                "kernel": kernel["Name"],
            }
            kernels.append(item)
            aggregate = grouped.setdefault(
                category,
                {"recipe": recipe, "category": category, "instances": 0, "gpu_total_ms": 0.0},
            )
            aggregate["instances"] += item["instances"]
            aggregate["gpu_total_ms"] += item["gpu_total_ms"]
        categories.extend(grouped.values())
        samples = row["measurements"]
        decode_energy = sum(item["decode_energy"]["raw_j"] for item in samples)
        decode_time = sum(item["decode_s"] for item in samples)
        decode_tokens = sum(item["decode_tokens"] for item in samples)
        check(
            recipe + ":production_repeats",
            len(samples) == 10
            and len({s["repeat"] for s in samples}) == 10
            and decode_tokens == 630
            and all(s["decode_energy"]["valid"] for s in samples),
        )
        summary = {
            "recipe": recipe,
            "task_id": task,
            "configuration_id": row["configuration_id"],
            "dram_read_bytes_per_profiled_decode_token": read_bytes,
            "dram_write_bytes_per_profiled_decode_token": write_bytes,
            "dram_bytes_per_profiled_decode_token": read_bytes + write_bytes,
            "ncu_range_span_ms_diagnostic_only": range_ns / 1e6,
            "nsys_kernel_instances_full_request": sum(int(k["Instances"]) for k in kernel_rows),
            "nsys_kernel_gpu_sum_ms_full_request": sum(
                int(k["Total Time (ns)"]) for k in kernel_rows
            )
            / 1e6,
            "nsys_unique_kernel_symbols": len(kernel_rows),
            "nsys_prefill_nvtx_wall_ms": int(phase_rows["prefill"]["Total Time (ns)"]) / 1e6,
            "nsys_decode_nvtx_wall_ms": int(phase_rows["decode"]["Total Time (ns)"]) / 1e6,
            "nsys_memory_operation_instances": sum(int(k["Count"]) for k in memory_rows),
            "nsys_memory_operation_gpu_sum_ms": sum(int(k["Total Time (ns)"]) for k in memory_rows)
            / 1e6,
            "unprofiled_decode_j_per_token": decode_energy / decode_tokens,
            "unprofiled_decode_mean_ms_per_request": decode_time / len(samples) * 1e3,
            "unprofiled_decode_median_ms_per_request": statistics.median(
                s["decode_s"] for s in samples
            )
            * 1e3,
            "unprofiled_decode_aggregate_average_watts": decode_energy / decode_time,
            "unprofiled_request_median_ms": statistics.median(s["request_s"] for s in samples)
            * 1e3,
            "unprofiled_request_mean_j": statistics.mean(
                s["total_energy"]["raw_j"] for s in samples
            ),
            "unprofiled_total_request_j_per_output_token": sum(
                s["total_energy"]["raw_j"] for s in samples
            )
            / 640,
            "unprofiled_decode_energy_cv_percent": statistics.stdev(
                s["decode_energy"]["raw_j"] for s in samples
            )
            / statistics.mean(s["decode_energy"]["raw_j"] for s in samples)
            * 100,
            "unprofiled_prefill_energy_valid_repeats": sum(
                s["prefill_energy"]["valid"] for s in samples
            ),
            "unprofiled_decode_energy_valid_repeats": sum(
                s["decode_energy"]["valid"] for s in samples
            ),
            "idle_watts": row["idle_watts"],
            "idle_estimate_j_per_decode_token": row["idle_watts"] * decode_time / decode_tokens,
            "temperature_min_c": min(s["temperature_c"] for s in samples),
            "temperature_max_c": max(s["temperature_c"] for s in samples),
            "resident_weight_and_quant_metadata_bytes": row["weights"][
                "resident_weight_and_quant_metadata_bytes"
            ],
            "effective_bits_per_weight": row["weights"]["effective_bits_per_weight"],
            "ppl": row["quality"]["ppl"]["ppl"],
            "arc_acc_norm": row["quality"]["arc"]["acc_norm"],
            "native_ncu_sha256": sha(directory / "decode.ncu-rep"),
            "native_systems_sha256": sha(directory / "timeline.nsys-rep"),
        }
        summaries.append(summary)
    check("exactly_bf16_nf4", {r["recipe"] for r in summaries} == {"bf16", "nf4"})
    bf16, nf4 = [
        next(row for row in summaries if row["recipe"] == name) for name in ("bf16", "nf4")
    ]
    changes = {
        key: (nf4[key] / bf16[key] - 1) * 100
        for key in bf16
        if isinstance(bf16[key], (float, int)) and bf16[key] != 0
    }
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "raw_root": str(RAW.relative_to(REPO)),
        "archive_sha256": sha(archive),
        "audit_scope": "Local CPU parsing and hashes; no GPU, SSH, or native-tool re-import executed.",
        "all_checks_passed": all(c["passed"] for c in checks),
        "bundle_files_verified": len(manifest["files"]),
        "checks": checks,
        "source_package_sha256": package_digest,
        "summaries": summaries,
        "nf4_change_percent_vs_bf16": changes,
        "commands": commands,
        "limitations": [
            "One NCU range per recipe; no counter repeat confidence interval.",
            "NCU CSV warns of uncontrolled caches and unmodified clocks.",
            "Systems summaries aggregate prefill plus 63 cached decode steps; no exported SQLite for per-phase kernel attribution.",
            "Systems CSV-to-native correspondence is supported by bundle integrity and recorded stats command, not independently re-imported with NVIDIA tools here.",
            "GPU-device energy is not validated against an external meter; short prefill deltas are often unresolved.",
            "BF16 measured before NF4 at different GPU temperatures; these rows alone do not resolve order and thermal effects.",
            "Lower DRAM traffic and additional kernels are measured; attribution of joules to DRAM, arithmetic, clocks or host gaps is an inference.",
        ],
    }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "verified-inputs.json").write_text(json.dumps(hashed, indent=2) + "\n")
    emit_csv("comparison.csv", summaries)
    emit_csv("kernels.csv", kernels)
    emit_csv("kernel-categories.csv", categories)
    print(
        json.dumps(
            {
                "all_checks_passed": report["all_checks_passed"],
                "checks": len(checks),
                "bundle_files_verified": len(hashed),
                "output": str(OUT),
                "nf4_change_percent_vs_bf16": changes,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
