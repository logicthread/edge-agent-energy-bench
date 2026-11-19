"""Separate split statistics for the active 200+50 task study."""

from __future__ import annotations

import collections
import math
import statistics

from harness.phase1.metrics import pct, wilson


def distribution(values):
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "p90": pct(values, 90),
    }


def timeout_projection(
    split_latencies,
    overhead_s,
    task_timeout_s,
    margin_fraction=0.30,
    *,
    multi_turn_timeout_s=None,
):
    """Counterfactual planning only; never relabel observed outcomes or energy."""
    if not math.isfinite(task_timeout_s) or task_timeout_s <= 0:
        raise ValueError("Task timeout must be finite and positive")
    parts = {}
    multi_timeout = task_timeout_s if multi_turn_timeout_s is None else multi_turn_timeout_s
    if not math.isfinite(multi_timeout) or multi_timeout <= 0:
        raise ValueError("Multi-turn timeout must be finite and positive")
    for split, count in (("dev_single_turn_20", 200), ("dev_multi_turn_20", 50)):
        values = split_latencies[split]
        if not values or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("Need positive observed task latencies for each split")
        timeout = multi_timeout if split == "dev_multi_turn_20" else task_timeout_s
        capped_mean = statistics.mean(min(v, timeout) for v in values)
        parts[split] = {
            "source_observed_tasks": len(values),
            "source_observed_mean_s": statistics.mean(values),
            "counterfactual_capped_mean_s": capped_mean,
            "evaluation_tasks": count,
            "task_timeout_s": timeout,
            "projected_task_s": count * capped_mean,
        }
    single = overhead_s + parts["dev_single_turn_20"]["projected_task_s"]
    both = single + parts["dev_multi_turn_20"]["projected_task_s"]
    return {
        "kind": "counterfactual timeout planning; not a new measurement",
        "task_timeout_s": task_timeout_s,
        "multi_turn_timeout_s": multi_timeout,
        "evaluation_scope": "200 single-turn + 50 multi-turn, edge-bfcl-250-v1",
        "source_observed_loaded_run_overhead_s": overhead_s,
        "planning_margin_fraction": margin_fraction,
        "caveat": "Selected pilot tasks may be unrepresentative. Timeout cleanup can add overhead. New accuracy and energy require a new acquisition; original outcomes remain unchanged.",
        "separate_split_components": parts,
        "single_turn_only": {
            "projected_s": single,
            "budget_with_margin_s": single * (1 + margin_fraction),
        },
        "both_splits": {
            "projected_s": both,
            "budget_with_margin_s": both * (1 + margin_fraction),
        },
    }


def timing_projection(summaries, loaded_run_elapsed_s, margin_fraction=0.30):
    """Booking projection from separate dev means; never a measured eval result."""
    evaluation_counts = {"dev_single_turn_20": 200, "dev_multi_turn_20": 50}
    base = {
        "kind": "development timing extrapolation, not an evaluation measurement",
        "planning_margin_fraction": margin_fraction,
        "caveat": "Small or selected development samples can be unrepresentative; margin is not a confidence interval. Excludes input verification, probe prelude and export.",
    }
    if any(
        split not in summaries
        or not summaries[split].get("eligible_for_configuration_comparison", True)
        or not summaries[split].get("complete_independent_acquisition")
        or not summaries[split]["latency_s"]["n"]
        for split in evaluation_counts
    ):
        return dict(
            base, available=False, reason="Need admitted development timings for both splits"
        )
    parts, observed_task_s = {}, 0
    for split, count in evaluation_counts.items():
        timing = summaries[split]["latency_s"]
        mean = timing["mean"]
        parts[split] = {
            "observed_tasks": timing["n"],
            "observed_mean_task_s": mean,
            "evaluation_tasks": count,
            "projected_task_s": mean * count,
        }
        observed_task_s += mean * timing["n"]
    overhead = max(0, loaded_run_elapsed_s - observed_task_s)
    total = overhead + sum(part["projected_task_s"] for part in parts.values())
    return dict(
        base,
        available=True,
        separate_split_components=parts,
        observed_loaded_run_overhead_s=overhead,
        projected_configuration_s=total,
        budget_with_planning_margin_s=total * (1 + margin_fraction),
    )


def summarize_split(rows, expected_ids, acquisition_memory=None):
    expected = set(expected_ids)
    ids = [r["task_id"] for r in rows]
    if len(set(ids)) != len(ids) or set(ids) - expected:
        raise ValueError("Duplicate or unexpected attempts; acquisitions must remain separate")
    splits = {r["split"] for r in rows}
    if len(splits) > 1:
        raise ValueError("Single-turn and multi-turn must be summarized separately")
    complete = set(ids) == expected
    successful = sum(bool(r["success"]) for r in rows)
    valid = [r["energy"]["raw_j"] for r in rows if r["energy"].get("valid")]
    full_energy = complete and len(valid) == len(rows) and bool(rows)
    categories = {}
    for category in sorted({r["category"] for r in rows}):
        selected = [r for r in rows if r["category"] == category]
        categories[category] = {
            "completed": len(selected),
            "success": sum(r["success"] for r in selected),
        }
    unseen = [r for r in rows if r.get("historically_unused_scenario") is True]
    return {
        "split": next(iter(splits)) if splits else None,
        "scheduled": len(expected),
        "completed": len(rows),
        "missing": sorted(expected - set(ids)),
        "complete": complete,
        "success": successful,
        "success_rate_completed": successful / len(rows) if rows else None,
        "success_rate_scheduled": successful / len(expected) if complete and expected else None,
        "wilson95_completed": wilson(successful, len(rows)),
        "failures": dict(collections.Counter(r["failure"] for r in rows if r.get("failure"))),
        "latency_s": distribution([r["task_latency_s"] for r in rows]),
        "valid_energy_tasks": len(valid),
        "energy_coverage_complete": full_energy,
        "raw_task_energy_j": distribution(valid),
        "raw_j_per_success": sum(valid) / successful if full_energy and successful else None,
        "j_per_success_undefined_reason": None
        if full_energy and successful
        else "incomplete energy/acquisition coverage or zero successes",
        "configuration_memory": acquisition_memory,
        "memory_note": "acquisition-level process physical-footprint peak, not an independent per-task distribution",
        "categories": categories,
        "historically_unused_multi_scenarios": {
            "completed": len(unseen),
            "success": sum(r["success"] for r in unseen),
        },
    }
