"""Report an immutable mixed-policy Nsight collection using CPU-only parsers.

Profiler timings remain diagnostic. Unprofiled benchmark metrics are labeled and
joined through the collector's exact task, configuration, row and spec hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_spec = importlib.util.spec_from_file_location(
    "mixed_nsight_parsers", Path(__file__).with_name("report_nsight.py")
)
_parsers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_parsers)

LABELS = {
    "uniform-bf16": "Uniform BF16",
    "uniform-nf4": "Uniform NF4",
    "training-ranked-8": "Mixed: ranked 8 BF16 blocks",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def close(left, right, label):
    require(math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9), f"Metric mismatch: {label}")


def verify_bundle(root):
    manifest = read(root / "bundle-manifest.json")
    entries = manifest["files"]
    names = [entry["path"] for entry in entries]
    require(len(names) == len(set(names)), "Duplicate bundle manifest members")
    for entry in entries:
        path = root / entry["path"]
        require(not Path(entry["path"]).is_absolute(), "Absolute manifest path")
        require(
            path.resolve().is_relative_to(root) and not path.is_symlink(), "Unsafe manifest path"
        )
        require(
            path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"],
            f"Bundle mismatch: {entry['path']}",
        )
    actual = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}
    require(
        actual == set(names) | {"bundle-manifest.json"}, "Unverified extra or missing bundle files"
    )
    completed = read(root / "collection-complete.json")
    require(completed["cleanup_verified"] is True, "Collection cleanup is unverified")
    require(
        completed["energy_and_latency_excluded_from_frontier"] is True, "Profiler exclusion missing"
    )
    require(
        completed["production_measurements_modified"] is False, "Production measurements changed"
    )
    for guard in completed["guards"]:
        path = root / guard["path"]
        require(sha256(path) == guard["sha256"], "Cleanup guard hash differs")
        require(read(path)["cleanup_verified"] is True, "Profiler guard cleanup failed")
    return {
        "manifest_sha256": sha256(root / "bundle-manifest.json"),
        "verified_payload_files": len(entries),
    }


def local_evidence(root, directory, recorded):
    """Rebase a recorded remote native path onto its hash-verified task directory."""
    name = Path(recorded).name
    path = directory / name
    require(
        path.is_file() and path.resolve().is_relative_to(root),
        f"Missing local evidence: {recorded}",
    )
    return path


def summaries(root):
    verification = verify_bundle(root)
    selection = read(root / "selection.json")
    require(
        selection["energy_and_latency_excluded_from_frontier"] is True,
        "Selection permits profiler frontier data",
    )
    raw = {}
    for line in (root / "results.jsonl").read_bytes().splitlines(keepends=True):
        row = json.loads(line)
        task = row["task_id"]
        require(task not in raw, "Duplicate source task")
        raw[task] = row, hashlib.sha256(line).hexdigest()
    require(
        {point["task_id"] for point in selection["points"]} == set(raw),
        "Selection/source roster differs",
    )
    require(
        {point["case"] for point in selection["points"]} == set(LABELS),
        "Expected predeclared three-case roster",
    )
    results, kernel_rows, phase_rows = [], [], []
    for point in selection["points"]:
        task = point["task_id"]
        row, row_hash = raw[task]
        config = row["configuration"]
        directory = root / "nsight" / task
        spec_path = root / "jobs" / (task + ".json")
        spec = read(spec_path)
        profile = read(directory / "profile.json")
        require(row_hash == point["source_row_sha256"], "Exact source JSONL line hash differs")
        require(
            sha256(spec_path) == point["job_spec_sha256"] == profile["job_spec_sha256"],
            "Spec hash mismatch",
        )
        require(
            config["source_digest"] == spec["source_digest"] == selection["source_digest"],
            "Benchmark source differs",
        )
        require(config["runtime"] == selection["runtime"], "Runtime differs")
        require(
            canonical_hash(config)
            == row["configuration_id"]
            == point["configuration_id"]
            == profile["configuration_id"],
            "Configuration identity differs",
        )
        require(spec["task_id"] == profile["task_id"] == task, "Profile/spec task mismatch")
        require(
            profile["model"] == config["model"]["id"]
            and profile["recipe"] == config["recipe"]["id"],
            "Profile checkpoint/recipe differs",
        )
        require(config["workload"] == spec["workload"], "Spec workload differs")
        for field in ("id", "policy_id", "keep_modules"):
            require(
                config["recipe"][field] == spec["recipe"][field], "Spec policy differs: " + field
            )
        require(point["policy_id"] == config["recipe"]["policy_id"], "Selected policy ID differs")
        require(
            sorted(point["keep_modules"]) == sorted(config["recipe"]["keep_modules"]),
            "Selected kept blocks differ",
        )
        require(row["applied_policy"]["verified"] is True, "Policy application unverified")
        require(
            point["applied_policy_hash"]
            == config["applied_policy_hash"]
            == row["applied_policy"]["policy_hash"],
            "Applied policy hash differs",
        )
        require(profile["complete"] is True, "Counters incomplete")
        require(
            profile["energy_and_latency_excluded_from_frontier"] is True, "Profile exclusion absent"
        )
        require(
            profile["hardware_memory_bandwidth_measurement"] is False
            and profile["range_gpu_duration_contains_interkernel_gaps"] is True,
            "App-range duration interpretation differs",
        )
        for tool in ("nsys", "nsys_stats", "ncu"):
            require(
                profile[tool]["returncode"] == 0 and profile[tool]["cleanup_verified"] is True,
                "Profiler run/cleanup failed: " + tool,
            )
        decoded = read(directory / "decode-workload.json")
        timeline = read(directory / "timeline-workload.json")
        for trace in (decoded, timeline):
            require(
                trace["task_id"] == task and trace["workload"] == config["workload"],
                "Trace task/workload differs",
            )
            require(trace["recipe"] == config["recipe"], "Trace policy differs")
            require(
                trace["weights_sha256"] == config["model"]["weights_sha256"],
                "Trace checkpoint differs",
            )
            require(trace["device"] == config["device"], "Trace device differs")
            require(
                trace["energy_and_latency_excluded_from_frontier"] is True,
                "Trace permits production timing",
            )
        require(
            decoded["decode_steps_profiled"] == profile["decode_steps_profiled"] == 1,
            "Counters cover more than first decode step",
        )
        require(
            decoded["decode_tokens_profiled"] == config["workload"]["batch_size"],
            "Counter token denominator differs",
        )
        require(
            timeline["decode_steps_profiled"] == config["workload"]["new_tokens"] - 1,
            "Systems does not cover full generation decode",
        )
        native = local_evidence(root, directory, profile["native_report"])
        counters = local_evidence(root, directory, profile["counter_csv"])
        require(
            sha256(native) == profile["native_report_sha256"]
            and sha256(counters) == profile["counter_csv_sha256"],
            "Native/CSV evidence hash differs",
        )
        values = _parsers.metric_values(counters)
        read_bytes, write_bytes = (
            values["dram__bytes_op_read.sum"],
            values["dram__bytes_op_write.sum"],
        )
        tokens = decoded["decode_tokens_profiled"]
        close(read_bytes, profile["decode_dram_read_bytes"], "DRAM read bytes")
        close(write_bytes, profile["decode_dram_write_bytes"], "DRAM write bytes")
        close(
            (read_bytes + write_bytes) / tokens,
            profile["decode_dram_bytes_per_token"],
            "DRAM bytes/token",
        )
        close(
            values["gpu__time_duration.sum"], profile["profiled_range_gpu_ns"], "App-range GPU span"
        )
        kernels = _parsers.parse_systems_csv(
            (directory / "timeline-summary_cuda_gpu_kern_sum.csv").read_text()
        )
        phases = _parsers.parse_systems_csv(
            (directory / "timeline-summary_nvtx_sum.csv").read_text()
        )
        require(kernels and phases, "Systems summaries are empty")
        phase_totals = {
            phase: sum(p["total_ms"] for p in phases if p["name"].lstrip(":") == phase)
            for phase in ("prefill", "decode")
        }
        require(all(value > 0 for value in phase_totals.values()), "Missing Systems NVTX phase")
        measurements = row["measurements"]
        require(
            row["status"] == "complete"
            and row["cleanup_verified"] is True
            and row["energy_isolated"] is True,
            "Unprofiled reference is incomplete/nonisolated",
        )
        require(
            measurements
            and all(
                m["total_energy"]["valid"] is True and m["output_tokens"] > 0 for m in measurements
            ),
            "Unprofiled request energy invalid",
        )
        result = {
            "case": point["case"],
            "label": LABELS[point["case"]],
            "task_id": task,
            "configuration_id": row["configuration_id"],
            "policy_id": point["policy_id"],
            "keep_modules": json.dumps(point["keep_modules"]),
            "source_digest": config["source_digest"],
            "job_spec_sha256": point["job_spec_sha256"],
            "source_row_sha256": row_hash,
            "model": profile["model"],
            "recipe": profile["recipe"],
            **config["workload"],
            "ncu_decode_steps": 1,
            "ncu_decode_output_tokens": tokens,
            "ncu_first_decode_dram_read_bytes_per_output_token": read_bytes / tokens,
            "ncu_first_decode_dram_write_bytes_per_output_token": write_bytes / tokens,
            "ncu_first_decode_dram_total_bytes_per_output_token": (read_bytes + write_bytes)
            / tokens,
            "ncu_app_range_span_ms_including_gaps": values["gpu__time_duration.sum"] / 1e6,
            "nsys_kernel_calls_full_generation": sum(k["instances"] for k in kernels),
            "nsys_summed_kernel_gpu_ms_full_generation": sum(k["total_ms"] for k in kernels),
            "nsys_prefill_nvtx_wall_ms": phase_totals["prefill"],
            "nsys_decode_nvtx_wall_ms": phase_totals["decode"],
            "nsys_decode_steps": timeline["decode_steps_profiled"],
            "unprofiled_reference_GPU_J_per_output_token": sum(
                m["total_energy"]["raw_j"] for m in measurements
            )
            / sum(m["output_tokens"] for m in measurements),
            "unprofiled_reference_request_p50_ms": statistics.median(
                m["request_s"] for m in measurements
            )
            * 1000,
            "unprofiled_reference_ppl": row["quality"]["ppl"]["ppl"],
            "unprofiled_reference_arc_acc_norm": row["quality"]["arc"]["acc_norm"],
            "diagnostic_timings_excluded_from_frontiers": True,
            "native_report_local": str(native.relative_to(root)),
        }
        results.append(result)
        kernel_rows.extend({"case": point["case"], "task_id": task, **k} for k in kernels)
        phase_rows.extend({"case": point["case"], "task_id": task, **p} for p in phases)
    return results, kernel_rows, phase_rows, verification


def save_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(rows, output):
    directory = output / "figures"
    directory.mkdir()
    labels = [row["label"].replace(": ", ":\n") for row in rows]
    x = list(range(len(rows)))

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(directory / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4.8))
    reads = [r["ncu_first_decode_dram_read_bytes_per_output_token"] / 1e9 for r in rows]
    writes = [r["ncu_first_decode_dram_write_bytes_per_output_token"] / 1e9 for r in rows]
    axis.bar(x, reads, label="DRAM reads", color="#4477aa")
    axis.bar(x, writes, bottom=reads, label="DRAM writes", color="#ee9977")
    for index, (read_value, write_value) in enumerate(zip(reads, writes, strict=True)):
        axis.text(
            index, read_value + write_value + 0.06, f"{read_value + write_value:.3f}", ha="center"
        )
    axis.set(
        xticks=x,
        xticklabels=labels,
        ylabel="DRAM GB / first-decode output token (10⁹ bytes)",
        title="Nsight Compute: one decode step after 512-token prefill",
    )
    axis.legend()
    save(fig, "first-decode-dram-traffic")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for axis, field, ylabel in zip(
        axes,
        ("nsys_kernel_calls_full_generation", "nsys_summed_kernel_gpu_ms_full_generation"),
        ("Kernel calls", "Summed kernel GPU duration (ms)"),
        strict=True,
    ):
        axis.bar(x, [row[field] for row in rows], color=["#4477aa", "#228833", "#aa3377"])
        axis.set(xticks=x, xticklabels=labels, ylabel=ylabel)
    fig.suptitle("Nsight Systems: traced prefill + 63 decode steps, B1/C512/G64")
    save(fig, "systems-kernel-calls-and-time")
    fig, axis = plt.subplots(figsize=(8, 4.8))
    prefills = [r["nsys_prefill_nvtx_wall_ms"] for r in rows]
    axis.bar(x, prefills, label="Prefill NVTX wall range", color="#4477aa")
    axis.bar(
        x,
        [r["nsys_decode_nvtx_wall_ms"] for r in rows],
        bottom=prefills,
        label="Decode NVTX wall range (63 steps)",
        color="#ee9977",
    )
    axis.set(
        xticks=x,
        xticklabels=labels,
        ylabel="Profiled NVTX wall duration (ms)",
        title="Nsight Systems phase diagnostics; instrumented timings",
    )
    axis.legend()
    save(fig, "systems-nvtx-phase-times")


def findings(rows):
    lines = [
        "# Mixed-policy Nsight diagnostics",
        "",
        "Three predeclared Falcon3-3B policies; B1/C512/G64. Exact task, configuration, spec, policy and source-row hashes are retained in the CSV.",
        "",
    ]
    for row in rows:
        lines.append(
            f"- **{row['label']}**: first-decode DRAM traffic {row['ncu_first_decode_dram_total_bytes_per_output_token'] / 1e9:.3f} GB/token; Systems {row['nsys_kernel_calls_full_generation']:,} kernel calls and {row['nsys_summed_kernel_gpu_ms_full_generation']:.2f} ms summed GPU kernel duration; NVTX prefill/decode {row['nsys_prefill_nvtx_wall_ms']:.2f}/{row['nsys_decode_nvtx_wall_ms']:.2f} ms."
        )
    lines += [
        "",
        "The memory counters cover one first decode step, not an average across the complete generation. Systems covers the traced prefill and 63 decode steps after two warmups. Summed kernel durations are diagnostic GPU activity time, not end-to-end latency and may overlap across streams. NVTX ranges are instrumented host wall intervals.",
        "",
        "App-range GPU spans contain launch and instrumentation gaps. No hardware bandwidth or saturation estimate is reported. Caches and clocks were uncontrolled; these are individual diagnostic acquisitions. A lower DRAM byte count alone does not establish lower energy or latency.",
        "",
        "Columns prefixed `unprofiled_reference_` come from exact hash-matched original benchmark rows copied into the diagnostic collection. No profiler energy or timing is added to a benchmark frontier. Production records remain unchanged.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root, output = args.session.resolve(), args.output.resolve()
    require(not output.is_relative_to(root), "Output must be outside immutable raw collection")
    require(not output.exists(), "Choose a fresh output directory")
    rows, kernels, phases, verification = summaries(root)
    output.mkdir(parents=True)
    save_csv(output / "mixed-nsight-summary.csv", rows)
    save_csv(output / "systems-kernels.csv", kernels)
    save_csv(output / "systems-nvtx-phases.csv", phases)
    figures(rows, output)
    (output / "FINDINGS.md").write_text(findings(rows))
    verification.update(
        status="passed",
        cases=len(rows),
        raw_collection=str(root),
        script_sha256=sha256(Path(__file__)),
        parser_sha256=sha256(Path(__file__).with_name("report_nsight.py")),
        metric_parser_sha256=sha256(Path(__file__).with_name("nsight_retry.py")),
        production_measurements_modified=False,
    )
    (output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
