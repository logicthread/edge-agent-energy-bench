"""Summarize separate Nsight diagnostics alongside exactly matched benchmark metrics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_retry_spec = spec_from_file_location(
    "nsight_retry_reporting", Path(__file__).with_name("nsight_retry.py")
)
_retry_module = module_from_spec(_retry_spec)
_retry_spec.loader.exec_module(_retry_module)
metric_values = _retry_module.metric_values

COUNTER_FIELDS = (
    "decode_dram_read_bytes",
    "decode_dram_write_bytes",
    "decode_dram_bytes_per_token",
    "profiled_range_gpu_ns",
    "profiled_range_diagnostic_rate_gb_s",
    "profiled_range_bandwidth_gb_s",
)
COUNTER_PROVENANCE_FIELDS = (
    "counter_csv_layout",
    "native_report",
    "native_report_sha256",
    "counter_csv",
    "counter_csv_sha256",
    "replay_mode",
    "recovered_from_native_report",
    "recovered_csv",
    "recovery_does_not_execute_gpu",
    "job_spec_sha256",
    "profiled_range_rate_definition",
    "hardware_memory_bandwidth_measurement",
    "range_gpu_duration_contains_interkernel_gaps",
)

REPORTS = {
    "kernels": ("cuda_gpu_kern_sum", "kernel", "gpu_total_ms"),
    "transfers": ("cuda_gpu_mem_time_sum", "transfer", "gpu_total_ms"),
    "phases": ("nvtx_sum", "range", "wall_total_ms"),
}
SUMMARY_FIELDS = [
    "task_id",
    "configuration_id",
    "model",
    "recipe",
    "source_digest",
    "quality_protocol_digest",
    "campaign",
    "acquisition_id",
    "benchmark_join_status",
    "nsys_status",
    "nsys_original_status",
    "nsys_source",
    "recovered_from_systems_report",
    "native_systems_report_sha256",
    "recovered_systems_csv_prefix",
    "nsys_complete",
    "nsys_stats_complete",
    "ncu_status",
    "ncu_original_status",
    "counters_complete",
    "counter_source",
    "counter_method",
    "counter_csv_layout",
    "native_report",
    "counter_csv",
    "counter_csv_sha256",
    "replay_mode",
    "job_spec_sha256",
    "profiled_range_rate_definition",
    "hardware_memory_bandwidth_measurement",
    "range_gpu_duration_contains_interkernel_gaps",
    "recovered_from_native_report",
    "native_report_sha256",
    "recovered_csv",
    "recovery_does_not_execute_gpu",
    "batch_size",
    "context_length",
    "new_tokens",
    "decode_steps_profiled",
    "kernel_instances",
    "kernel_gpu_total_ms",
    "transfer_instances",
    "transfer_gpu_total_ms",
    "memset_instances",
    "memset_gpu_total_ms",
    "memory_operation_instances",
    "memory_operation_gpu_total_ms",
    "prefill_nvtx_wall_ms",
    "decode_nvtx_wall_ms",
    "decode_dram_read_bytes",
    "decode_dram_write_bytes",
    "decode_dram_bytes_per_token",
    "profiled_range_gpu_ns",
    "profiled_range_diagnostic_rate_gb_s",
    "unprofiled_decode_j_per_token",
    "unprofiled_request_gpu_j_per_output_token",
    "unprofiled_ttft_p50_ms",
    "unprofiled_request_p50_ms",
    "unprofiled_itl_p95_ms",
    "ppl",
    "delta_ppl",
    "task_acc_norm",
    "reports",
    "warnings",
]


def _number(value):
    try:
        number = float(str(value).replace(",", "").strip())
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _milliseconds(value, header):
    number = _number(value)
    if number is None:
        return None
    units = re.search(r"\(([^)]+)\)", header)
    scale = {"ns": 1e-6, "us": 1e-3, "µs": 1e-3, "μs": 1e-3, "ms": 1, "s": 1000}
    factor = scale.get(units.group(1).strip()) if units else None
    return number * factor if factor is not None else None


def parse_systems_csv(text):
    """Read a stats CSV despite preamble lines; durations retain explicit units."""
    lines = text.lstrip("\ufeff").splitlines()
    for index, line in enumerate(lines):
        headers = next(csv.reader([line]), [])
        headers = [header.strip() for header in headers]
        total = next((h for h in headers if h.startswith("Total Time (")), None)
        name = next((h for h in ("Name", "Range", "Operation") if h in headers), None)
        if total and name:
            start = index
            break
    else:
        return []
    output = []
    for original in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
        row = {(key or "").strip(): value for key, value in original.items()}
        duration = _milliseconds(row.get(total), total)
        if duration is None or not row.get(name):
            continue
        parsed = {"name": row[name], "total_ms": duration}
        for destination, prefix in (("avg_us", "Avg"), ("min_us", "Min"), ("max_us", "Max")):
            header = next((h for h in headers if h.startswith(prefix + " (")), "")
            value = _milliseconds(row.get(header), header)
            parsed[destination] = value * 1000 if value is not None else None
        count = _number(row.get("Instances", row.get("Count")))
        parsed["instances"] = int(count) if count is not None else None
        parsed["time_percent"] = _number(row.get("Time (%)"))
        output.append(parsed)
    return output


def _read_json(path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def _index_unique(rows, key):
    """An ambiguous ID cannot silently select one configuration's measurements."""
    indexed, ambiguous = {}, set()
    for row in rows:
        value = row.get(key)
        if not value:
            continue
        if value in indexed and indexed[value] != row:
            ambiguous.add(value)
        else:
            indexed[value] = row
    return indexed, ambiguous


def _join(profile, raw_by_task, ambiguous_tasks, points, ambiguous_points):
    task_id = profile.get("task_id")
    if task_id in ambiguous_tasks:
        return {}, {}, "ambiguous_task"
    raw = raw_by_task.get(task_id)
    if raw is None:
        return {}, {}, "missing_task"
    configuration_id = raw.get("configuration_id")
    if not configuration_id:
        return raw, {}, "missing_configuration_id"
    if profile.get("configuration_id", configuration_id) != configuration_id:
        return raw, {}, "profile_configuration_mismatch"
    config = raw.get("configuration", {})
    if config.get("model", {}).get("id", profile.get("model")) != profile.get(
        "model"
    ) or config.get("recipe", {}).get("id", profile.get("recipe")) != profile.get("recipe"):
        return raw, {}, "benchmark_identity_mismatch"
    if raw.get("status") != "complete":
        return raw, {}, "benchmark_incomplete"
    if configuration_id in ambiguous_points:
        return raw, {}, "ambiguous_configuration"
    point = points.get(configuration_id)
    if point is None:
        return raw, {}, "missing_point"
    if point.get("model_id", profile.get("model")) != profile.get("model") or point.get(
        "recipe", profile.get("recipe")
    ) != profile.get("recipe"):
        return raw, {}, "point_identity_mismatch"
    return raw, point, "matched"


def _identity_label(row):
    return f"{row['model']} / {row['recipe']} B{row.get('batch_size', '?')}/C{row.get('context_length', '?')}"


def _tool_status(result):
    if not result:
        return "not_collected"
    code = result.get("returncode")
    if code is None:
        return result.get("reason", "not_collected")
    return "complete" if code == 0 else "timed_out" if code == -1 else "failed"


def _diagnostic_rate(record):
    field = "profiled_range_diagnostic_rate_gb_s"
    return _number(
        record[field] if field in record else record.get("profiled_range_bandwidth_gb_s")
    )


def _counter_profile(path, original):
    """Use a proven native-report recovery without replacing benchmark or Systems identity."""
    provenance = {
        "counter_source": "original_profile",
        "counter_method": original.get(
            "method", original.get("ncu", {}).get("method", "recorded profile counters")
        ),
        **{key: original.get(key) for key in COUNTER_PROVENANCE_FIELDS},
    }
    recovered_path = path.with_name("profile-recovered.json")
    if not recovered_path.is_file():
        return original, provenance, []
    try:
        recovered = _read_json(recovered_path, {})
        for key in ("task_id", "model", "recipe", "configuration_id"):
            if key in original and recovered.get(key) != original[key]:
                raise ValueError(f"{key} mismatch")
        if not recovered.get("complete") or _tool_status(recovered.get("ncu")) != "complete":
            raise ValueError("recovered NCU run is incomplete")
        root = path.parent.resolve()
        evidence = {}
        for key in ("recovered_from_native_report", "recovered_csv"):
            relative = Path(recovered.get(key, ""))
            candidate = (root / relative).resolve()
            if (
                relative.is_absolute()
                or not candidate.is_relative_to(root)
                or not candidate.is_file()
            ):
                raise ValueError(f"missing or unsafe {key}")
            evidence[key] = candidate
        with evidence["recovered_from_native_report"].open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != recovered.get("native_report_sha256"):
            raise ValueError("native report SHA256 mismatch")
        metrics = metric_values(evidence["recovered_csv"])
        expected = {
            "decode_dram_read_bytes": metrics.get(
                "dram__bytes_op_read.sum", metrics.get("dram__bytes_read.sum")
            ),
            "decode_dram_write_bytes": metrics.get(
                "dram__bytes_op_write.sum", metrics.get("dram__bytes_write.sum")
            ),
            "profiled_range_gpu_ns": metrics.get("gpu__time_duration.sum"),
        }
        for key, value in expected.items():
            recorded = _number(recovered.get(key))
            if (
                value is None
                or recorded is None
                or recorded < 0
                or not math.isclose(recorded, value, rel_tol=1e-9)
            ):
                raise ValueError(f"recovered CSV mismatch: {key}")
        read, write = expected["decode_dram_read_bytes"], expected["decode_dram_write_bytes"]
        duration = expected["profiled_range_gpu_ns"]
        diagnostic_rate = _diagnostic_rate(recovered)
        per_token = _number(recovered.get("decode_dram_bytes_per_token"))
        if (
            duration <= 0
            or per_token is None
            or per_token <= 0
            or diagnostic_rate is None
            or not math.isclose(diagnostic_rate, (read + write) / duration, rel_tol=1e-6)
        ):
            raise ValueError("inconsistent derived counter values")
        replay_path = evidence["recovered_from_native_report"].with_name("decode-workload.json")
        replay = _read_json(replay_path, {})
        if replay.get("task_id", original.get("task_id")) != original.get("task_id"):
            raise ValueError("counter replay task_id mismatch")
        batch = _number(replay.get("workload", {}).get("batch_size"))
        if batch is not None and (
            batch <= 0 or not math.isclose(per_token, (read + write) / batch, rel_tol=1e-9)
        ):
            raise ValueError("counter token normalization disagrees with replay batch size")
        override = dict(original)
        override.update({key: recovered.get(key) for key in (*COUNTER_FIELDS, "ncu", "complete")})
        override["profiled_range_diagnostic_rate_gb_s"] = diagnostic_rate
        override["profiled_range_bandwidth_gb_s"] = diagnostic_rate
        provenance.update(
            {
                "counter_source": "recovered_native_report",
                "counter_method": recovered.get(
                    "method", recovered.get("ncu", {}).get("method", "native report CSV export")
                ),
                **{key: recovered.get(key) for key in COUNTER_PROVENANCE_FIELDS},
            }
        )
        return (
            override,
            provenance,
            ["NCU counters recovered from verified native report; original status preserved"],
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        return original, provenance, [f"ignored counter recovery: {error}"]


def _systems_profile(path, original):
    provenance = {"nsys_source": "original_profile"}
    csv_prefix = path.parent / "timeline-summary"
    recovered_path = path.with_name("profile-systems-recovered.json")
    if not recovered_path.is_file():
        return original, csv_prefix, provenance, []
    try:
        recovered = _read_json(recovered_path, {})
        for key in ("task_id", "model", "recipe", "configuration_id"):
            if key in original and recovered.get(key) != original[key]:
                raise ValueError(f"{key} mismatch")
        if (
            not recovered.get("systems_complete")
            or _tool_status(recovered.get("nsys")) != "complete"
        ):
            raise ValueError("recovered Systems capture is incomplete")
        root = path.parent.resolve()
        relative = Path(recovered.get("recovered_from_systems_report", ""))
        native = (root / relative).resolve()
        if relative.is_absolute() or not native.is_relative_to(root) or not native.is_file():
            raise ValueError("missing or unsafe recovered Systems report")
        with native.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != recovered.get("native_systems_report_sha256"):
            raise ValueError("native Systems report SHA256 mismatch")
        prefix_relative = Path(recovered.get("recovered_systems_csv_prefix", ""))
        csv_prefix = (root / prefix_relative).resolve()
        if (
            prefix_relative.is_absolute()
            or not csv_prefix.is_relative_to(root)
            or any(character in csv_prefix.name for character in "*?[]")
        ):
            raise ValueError("unsafe recovered Systems CSV prefix")
        replay = _read_json(native.with_name("timeline-workload.json"), {})
        if replay.get("task_id", original.get("task_id")) != original.get("task_id"):
            raise ValueError("Systems replay task_id mismatch")
        override = dict(original)
        override.update({key: recovered.get(key) for key in ("nsys", "nsys_stats")})
        provenance.update(
            {
                "nsys_source": "recovered_systems_report",
                **{
                    key: recovered.get(key)
                    for key in (
                        "recovered_from_systems_report",
                        "native_systems_report_sha256",
                        "recovered_systems_csv_prefix",
                    )
                },
            }
        )
        return (
            override,
            csv_prefix,
            provenance,
            ["Systems capture recovered from verified separate replay; original status preserved"],
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        return (
            original,
            path.parent / "timeline-summary",
            provenance,
            [f"ignored Systems recovery: {error}"],
        )


def _write_csv(path, rows, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _show(value):
    return (
        "unavailable"
        if value is None
        else f"{value:.4g}"
        if isinstance(value, float)
        else str(value)
    )


def _markdown(directory, rows):
    lines = [
        "# Nsight diagnostics",
        "",
        "Systems traces report CUDA kernel and transfer durations and NVTX phase spans. "
        "Kernel and transfer totals sum GPU activities; overlapping activities can make these "
        "totals exceed elapsed time. NVTX spans are host wall time around labeled work, including synchronization.",
        "Memory activity CSV includes memcpy and memset separately. Summary transfer totals include memcpy only.",
        "",
        "Compute DRAM counters describe the first decode step when its counter collection succeeds. "
        "Missing or timed out counters remain unavailable. These separate diagnostic profiles "
        "do not supply timing or energy to the benchmark frontier. Accuracy, energy and latency "
        "below come from the unprofiled benchmark joined by exact task and configuration IDs. "
        "GPU energy covers the device. Pilot accuracy is not a full benchmark score.",
        "Recovered Compute counters are accepted only from matching task identities with verified native-report "
        "SHA256 and CSV values. Counter method, source and original status remain in the summary CSV.",
        "Range replay and app-range replay are different diagnostic methods. Reported range duration can include "
        "interkernel and profiler gaps; its derived GB/s is not production bandwidth or benchmark latency.",
        "",
        "[Summary CSV](nsight-summary.csv) · [Kernel CSV](nsight-kernels.csv) · "
        "[Transfer CSV](nsight-transfers.csv) · [Phase CSV](nsight-phases.csv)",
        "",
        "| Model / recipe / workload | Systems | Compute | PPL / ΔPPL | ARC acc_norm | Request GPU J/output token | Request p50 ms | Task |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {_identity_label(row)} | {row['nsys_status']} | {row['ncu_status']} | "
            f"{_show(row['ppl'])} / {_show(row['delta_ppl'])} | {_show(row['task_acc_norm'])} | "
            f"{_show(row['unprofiled_request_gpu_j_per_output_token'])} | {_show(row['unprofiled_request_p50_ms'])} | "
            f"[{row['task_id'][:10]}]({row['reports']}/profile.json) |"
        )
    lines += [
        "",
        "## Diagnostic activity totals",
        "",
        "| Model / recipe | Kernels ms (calls) | Transfers ms (calls) | NVTX prefill ms | NVTX decode ms | First-step DRAM GB/token | Profiled range diagnostic rate (GB/s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        traffic = row["decode_dram_bytes_per_token"]
        lines.append(
            f"| {_identity_label(row)} | {_show(row['kernel_gpu_total_ms'])} "
            f"({_show(row['kernel_instances'])}) | {_show(row['transfer_gpu_total_ms'])} "
            f"({_show(row['transfer_instances'])}) | {_show(row['prefill_nvtx_wall_ms'])} | "
            f"{_show(row['decode_nvtx_wall_ms'])} | {_show(traffic / 1e9 if traffic is not None else None)} | "
            f"{_show(row['profiled_range_diagnostic_rate_gb_s'])} |"
        )
    warnings = [f"- `{row['task_id']}`: {row['warnings']}" for row in rows if row["warnings"]]
    if warnings:
        lines += ["", "## Collection and matching notes", "", *warnings]
    if not rows:
        lines += ["", "No profile.json files were found; no diagnostic metrics were collected."]
    (directory / "nsight-summary.md").write_text("\n".join(lines) + "\n")


def _plot(directory, rows):
    if not rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("unprofiled_request_gpu_j_per_output_token", "Generation-request GPU: J/output token", 1),
        ("unprofiled_request_p50_ms", "Benchmark request p50: ms", 1),
        ("task_acc_norm", "Benchmark ARC acc_norm: %", 100),
        ("kernel_gpu_total_ms", "Systems cumulative GPU kernels: ms", 1),
        ("decode_nvtx_wall_ms", "Systems NVTX decode wall span: ms", 1),
        ("decode_dram_bytes_per_token", "Compute first-step DRAM: GB/token", 1e-9),
    ]
    labels = [f"{_identity_label(row)} [{row['task_id'][:6]}]" for row in rows]
    fig, axes = plt.subplots(2, 3, figsize=(17, max(6.5, len(rows) * 0.8)), sharey=True)
    for axis, (field, title, factor) in zip(axes.flat, panels, strict=True):
        valid = [(i, row[field] * factor) for i, row in enumerate(rows) if row[field] is not None]
        axis.barh(
            [i for i, _ in valid],
            [value for _, value in valid],
            color=[
                "#2878b5" if rows[i]["recipe"] in ("bf16", "fp16") else "#e88729" for i, _ in valid
            ],
        )
        for i, row in enumerate(rows):
            if row[field] is None:
                axis.text(
                    0.02,
                    i,
                    "unavailable",
                    transform=axis.get_yaxis_transform(),
                    va="center",
                    fontsize=8,
                    color="#777777",
                )
        axis.set_title(title, fontsize=10)
        axis.grid(axis="x", alpha=0.2)
        axis.set_axisbelow(True)
        axis.set_xlim(left=0)
        if not valid:
            axis.set_xticks([])
        axis.set_yticks(range(len(labels)), labels)
        axis.set_ylim(len(rows) - 0.5, -0.5)
    fig.suptitle("Separate Nsight diagnostics and unprofiled benchmark metrics")
    fig.tight_layout()
    fig.savefig(directory / "nsight-overview.png", dpi=180)
    plt.close(fig)


def report(directory, *, plots=True):
    directory = Path(directory).resolve()
    points, ambiguous_points = _index_unique(
        _read_json(directory / "points.json", []), "configuration_id"
    )
    raw_path = directory / "results.jsonl"
    raw = (
        [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
        if raw_path.is_file()
        else []
    )
    raw_by_task, ambiguous_tasks = _index_unique(raw, "task_id")
    detailed = defaultdict(list)
    rows = []
    profiles = sorted(
        set(directory.glob("runs/*/nsight/*/profile.json"))
        | set(directory.glob("nsight/*/profile.json"))
    )
    for path in profiles:
        profile = _read_json(path, {})
        counter_profile, counter_provenance, recovery_notes = _counter_profile(path, profile)
        systems_profile, csv_prefix, systems_provenance, systems_notes = _systems_profile(
            path, profile
        )
        raw_row, point, join_status = _join(
            profile, raw_by_task, ambiguous_tasks, points, ambiguous_points
        )
        task_id = profile.get("task_id", path.parent.name)
        row = {
            "task_id": task_id,
            "configuration_id": raw_row.get("configuration_id"),
            "model": profile.get("model", "unknown"),
            "recipe": profile.get("recipe", "unknown"),
            "benchmark_join_status": join_status,
            "nsys_complete": _tool_status(systems_profile.get("nsys")) == "complete",
            "nsys_original_status": _tool_status(profile.get("nsys")),
            **systems_provenance,
            "ncu_status": _tool_status(counter_profile.get("ncu")),
            "ncu_original_status": _tool_status(profile.get("ncu")),
            **counter_provenance,
            "reports": str(path.parent.relative_to(directory)),
            "source_digest": raw_row.get("configuration", {}).get("source_digest"),
            "quality_protocol_digest": hashlib.sha256(
                json.dumps(
                    raw_row.get("configuration", {}).get("quality_protocol", {}),
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            if raw_row
            else None,
            "campaign": raw_row.get("analysis_campaign"),
            "acquisition_id": raw_row.get("analysis_acquisition_id"),
        }
        notes = [] if join_status == "matched" else [f"benchmark join: {join_status}"]
        notes.extend(recovery_notes)
        notes.extend(systems_notes)
        workload = raw_row.get("configuration", {}).get("workload", {})
        for field in ("batch_size", "context_length", "new_tokens"):
            row[field] = workload.get(field)
        replay_path = csv_prefix.parent / "timeline-workload.json"
        replay = _read_json(replay_path, {})
        if replay.get("task_id") == task_id:
            row["decode_steps_profiled"] = replay.get("decode_steps_profiled")
        else:
            row["decode_steps_profiled"] = None
        stats_ok = (
            row["nsys_complete"] and _tool_status(systems_profile.get("nsys_stats")) == "complete"
        )
        parsed = {}
        for kind, (suffix, label, duration) in REPORTS.items():
            parsed[kind] = []
            if row["nsys_complete"]:
                for csv_path in sorted(csv_prefix.parent.glob(f"{csv_prefix.name}*{suffix}*.csv")):
                    for entry in parse_systems_csv(csv_path.read_text()):
                        parsed[kind].append(entry)
                        detailed[kind].append(
                            {
                                **{
                                    key: row[key]
                                    for key in ("task_id", "configuration_id", "model", "recipe")
                                },
                                label: entry["name"],
                                duration: entry["total_ms"],
                                **{
                                    key: entry[key]
                                    for key in (
                                        "instances",
                                        "avg_us",
                                        "min_us",
                                        "max_us",
                                        "time_percent",
                                    )
                                },
                                "stats_complete": stats_ok,
                                "operation_kind": "memcpy"
                                if "memcpy" in entry["name"]
                                else "memset"
                                if "memset" in entry["name"]
                                else "other",
                                "source": str(csv_path.relative_to(directory)),
                            }
                        )
        has_stats = any(parsed.values())
        row["nsys_stats_complete"] = bool(stats_ok and has_stats)
        row["nsys_status"] = _tool_status(systems_profile.get("nsys"))
        if row["nsys_complete"] and not row["nsys_stats_complete"]:
            row["nsys_status"] = "partial_stats" if has_stats else "trace_only"
            notes.append(
                "Systems summary unavailable or incomplete; native trace may still be usable"
            )
        memory = parsed["transfers"]
        for prefix, entries in (
            ("kernel", parsed["kernels"]),
            ("transfer", [entry for entry in memory if "memcpy" in entry["name"]]),
            ("memset", [entry for entry in memory if "memset" in entry["name"]]),
            ("memory_operation", memory),
        ):
            row[f"{prefix}_gpu_total_ms"] = (
                sum(entry["total_ms"] for entry in entries) if entries else None
            )
            counts = [entry["instances"] for entry in entries]
            row[f"{prefix}_instances"] = (
                sum(counts) if counts and all(count is not None for count in counts) else None
            )
        for phase in ("prefill", "decode"):
            spans = [
                entry["total_ms"]
                for entry in parsed["phases"]
                if entry["name"] in (phase, ":" + phase)
            ]
            row[f"{phase}_nvtx_wall_ms"] = sum(spans) if spans else None
        counters_ok = (
            counter_profile.get("complete", False)
            and row["ncu_status"] == "complete"
            and all(
                _number(counter_profile.get(key)) is not None and _number(counter_profile[key]) >= 0
                for key in COUNTER_FIELDS[:3]
            )
        )
        row["counters_complete"] = bool(counters_ok)
        for field in COUNTER_FIELDS:
            row[field] = _number(counter_profile.get(field)) if counters_ok else None
        diagnostic_rate = _diagnostic_rate(counter_profile) if counters_ok else None
        row["profiled_range_diagnostic_rate_gb_s"] = diagnostic_rate
        row["profiled_range_bandwidth_gb_s"] = diagnostic_rate  # Legacy return-value alias.
        if row["ncu_status"] == "complete" and not counters_ok:
            row["ncu_status"] = "incomplete_counters"
        if not counters_ok:
            notes.append(f"DRAM counters unavailable ({row['ncu_status']})")
        row["unprofiled_decode_j_per_token"] = point.get("decode_j_per_token")
        measurements = raw_row.get("measurements", [])
        request_valid = (
            join_status == "matched"
            and measurements
            and raw_row.get("energy_isolated")
            and raw_row.get("energy_probe", {}).get("available")
            and all(
                item.get("total_energy", {}).get("valid")
                and (_number(item.get("total_energy", {}).get("raw_j")) or 0) > 0
                and (_number(item.get("output_tokens")) or 0) > 0
                for item in measurements
            )
        )
        row["unprofiled_request_gpu_j_per_output_token"] = (
            sum(item["total_energy"]["raw_j"] for item in measurements)
            / sum(item["output_tokens"] for item in measurements)
            if request_valid
            else None
        )
        for destination, source in (
            ("ttft_p50", "ttft_p50_s"),
            ("request_p50", "request_p50_s"),
            ("itl_p95", "itl_p95_s"),
        ):
            value = _number(point.get(source))
            row[f"unprofiled_{destination}_ms"] = value * 1000 if value is not None else None
        for field in ("ppl", "delta_ppl", "task_acc_norm"):
            row[field] = point.get(field)
        row["warnings"] = "; ".join(notes)
        rows.append(row)
    _write_csv(directory / "nsight-summary.csv", rows, SUMMARY_FIELDS)
    for kind, (_, label, duration) in REPORTS.items():
        fields = [
            "task_id",
            "configuration_id",
            "model",
            "recipe",
            label,
            "instances",
            duration,
            "avg_us",
            "min_us",
            "max_us",
            "time_percent",
            "stats_complete",
            "source",
        ]
        if kind == "transfers":
            fields.insert(5, "operation_kind")
        _write_csv(directory / f"nsight-{kind}.csv", detailed[kind], fields)
    _markdown(directory, rows)
    if plots:
        _plot(directory, rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument(
        "--no-plots", action="store_true", help="Write Markdown and CSV without matplotlib"
    )
    args = parser.parse_args()
    rows = report(args.directory, plots=not args.no_plots)
    print(f"Wrote Nsight report for {len(rows)} configurations")
