"""Derived CUDA metrics; keep sequence and individual-task energy boundaries explicit."""

from __future__ import annotations

import math
import statistics
from collections import Counter


def task_group(row):
    if row["source"] == "tau2_bench":
        return "telecom_solo"
    return "bfcl_single" if row["set"].startswith("single_turn") else "bfcl_multi"


def sequence_energy(rows, expected_ids, meta):
    """Use long-window endpoints without imputing invalid individual-task readings.

    The window spans the first task's before-counter to the last task's after-counter.
    It includes inter-task recording, cache resets and GPU idle, excluding load/warmup.
    Only a complete, uncontaminated acquisition with monotonic counters qualifies.
    """
    result = {
        "valid": False,
        "scope": "whole scheduled sequence including inter-task recording/cache-reset gaps; excludes load/warmup and CPU energy",
        "source": "NVML cumulative GPU-device energy",
        "joules": None,
        "joules_per_scheduled_task": None,
        "joules_per_success": None,
    }

    def invalid(reason):
        return {**result, "invalid_reason": reason}

    if not expected_ids:
        return invalid("empty schedule")
    ids = [row["task_id"] for row in rows]
    if len(ids) != len(expected_ids) or len(set(ids)) != len(ids) or set(ids) != set(expected_ids):
        return invalid("incomplete, duplicated or mismatched scheduled task IDs")
    if meta.get("foreign_pids") or meta.get("guard_reason") or meta.get("sampler_errors"):
        return invalid("GPU guard or sampling errors")
    if meta.get("infrastructure_error"):
        return invalid("infrastructure error")
    previous_counter = None
    previous_end = None
    for row in rows:
        energy = row["energy"]
        before, after = energy.get("before_mj"), energy.get("after_mj")
        if before is None or after is None:
            return invalid("missing counter endpoint")
        if after < before or (previous_counter is not None and before < previous_counter):
            return invalid("counter reset or nonmonotonic counter")
        if row.get("foreign_pids"):
            return invalid("foreign GPU work")
        if row["t_end"] < row["t_start"] or (
            previous_end is not None and row["t_start"] < previous_end
        ):
            return invalid("overlapping or unordered task windows")
        previous_counter, previous_end = after, row["t_end"]
    if not rows or rows[-1]["t_end"] - rows[0]["t_start"] < 0.2:
        return invalid("sequence too short")
    joules = (rows[-1]["energy"]["after_mj"] - rows[0]["energy"]["before_mj"]) / 1000
    if not math.isfinite(joules) or joules <= 0:
        return invalid("nonpositive sequence energy")
    successes = sum(bool(row["success"]) for row in rows)
    return {
        **result,
        "valid": True,
        "invalid_reason": None,
        "joules": joules,
        "joules_per_scheduled_task": joules / len(expected_ids),
        "joules_per_success": joules / successes if successes else None,
        "elapsed_s": rows[-1]["t_end"] - rows[0]["t_start"],
    }


def summarize(rows, expected_ids, meta):
    ids = [row["task_id"] for row in rows]
    complete = (
        bool(expected_ids)
        and len(ids) == len(expected_ids)
        and len(set(ids)) == len(ids)
        and set(ids) == set(expected_ids)
    )
    successes = sum(bool(row["success"]) for row in rows)
    valid = [row for row in rows if row["energy"]["valid"]]
    sequence = sequence_energy(rows, expected_ids, meta)
    peak = meta.get("peak_own_nvml_bytes") or max(
        (row.get("peak_own_nvml_bytes") or 0 for row in rows), default=0
    )
    return {
        "complete": complete,
        "attempted_tasks": len(rows),
        "scheduled_tasks": len(expected_ids),
        "successes": successes,
        "accuracy_percent": 100 * successes / len(expected_ids) if complete else None,
        "valid_task_energy_count": len(valid),
        "task_energy_coverage_percent": 100 * len(valid) / len(rows) if rows else None,
        "sum_valid_task_gpu_j": sum(row["energy"]["joules"] for row in valid),
        "sequence_energy_valid": sequence["valid"],
        "sequence_energy_invalid_reason": sequence["invalid_reason"],
        "sequence_gpu_j": sequence["joules"],
        "sequence_gpu_j_per_task": sequence["joules_per_scheduled_task"],
        "sequence_gpu_j_per_success": sequence["joules_per_success"],
        "mean_task_latency_s": statistics.mean(row["task_latency_s"] for row in rows)
        if rows
        else None,
        "median_task_latency_s": statistics.median(row["task_latency_s"] for row in rows)
        if rows
        else None,
        "peak_gpu_process_gib": peak / 2**30 if peak > 0 else None,
        "failures": dict(Counter(row.get("failure") for row in rows if not row["success"])),
    }


def pareto_flags(points):
    """Four-objective descriptive frontier; one acquisition is not a repeatability study."""
    keys = [
        "accuracy_percent",
        "sequence_gpu_j_per_task",
        "mean_task_latency_s",
        "peak_gpu_process_gib",
    ]

    def vector(point):
        values = [point.get(key) for key in keys]
        if not point.get("complete") or not point.get("sequence_energy_valid"):
            return None
        if any(value is None or not math.isfinite(value) for value in values):
            return None
        return (-values[0], *values[1:])

    vectors = [vector(point) for point in points]
    flags = []
    for i, current in enumerate(vectors):
        if current is None:
            flags.append(None)
            continue
        dominated = any(
            other is not None
            and j != i
            and all(a <= b for a, b in zip(other, current, strict=True))
            and any(a < b for a, b in zip(other, current, strict=True))
            for j, other in enumerate(vectors)
        )
        flags.append(not dominated)
    return flags
