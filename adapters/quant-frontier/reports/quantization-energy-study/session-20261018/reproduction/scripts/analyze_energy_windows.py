"""CPU-only audit of long whole-request counter windows; no decode-frontier estimates."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import statistics
from pathlib import Path

from quant_frontier.common import canonical_hash, file_hash, read_json, read_jsonl, write_json

CAP_BYTES = 12 * 1024**3
PURPOSE = "whole_request_counter_window_validation_only"
NOTES = [
    "Whole-request diagnostic only; never pool with or substitute for decode-frontier energy.",
    "Three consecutive blocks share one loaded model/configuration. Their range and mean are descriptive, conditional on that load; they are not independent model reloads.",
    "No independent-request confidence intervals or hypothesis tests are calculated.",
    "Outer windows include host I/O, H2D, request checkpoints and inter-request idle gaps; inner windows exclude some of those gaps.",
    "Long windows reduce counter-boundary sensitivity but are not external calibration and do not validate phase-separated decode energy.",
    "Comparisons to primary measurements span separate loads/times and may retain thermal, order, runtime or counter-cadence effects.",
]


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def close(left, right):
    if left is None or right is None:
        return left is right
    return finite(left) and finite(right) and math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-7)


def percentage(value, reference):
    return (
        100 * (value / reference - 1)
        if finite(value) and finite(reference) and reference > 0
        else None
    )


def energy_valid(energy):
    return energy.get("valid") is True and finite(energy.get("raw_j")) and energy["raw_j"] > 0


def read_summary(path):
    rows = {}
    if not path.is_file():
        return rows
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (*ast.literal_eval(row["case"]), int(row["block"]))
            if key in rows:
                raise ValueError(f"Duplicate summary block: {key}")
            rows[key] = row
    return rows


def primary_summary(row):
    measurements = row.get("measurements", [])
    counts = [m.get("output_tokens") for m in measurements]
    valid = (
        row.get("status") == "complete"
        and len(measurements) == 10
        and len({m.get("repeat") for m in measurements}) == 10
        and row.get("energy_isolated") is True
        and row.get("energy_probe", {}).get("available") is True
        and all(energy_valid(m.get("total_energy", {})) for m in measurements)
        and all(count == 64 for count in counts)
    )
    return {
        "valid": valid,
        "request_count": len(measurements),
        "output_tokens": sum(counts) if all(finite(c) for c in counts) else None,
        "whole_request_j": sum(m["total_energy"]["raw_j"] for m in measurements) if valid else None,
        "whole_request_j_per_output_token": sum(m["total_energy"]["raw_j"] for m in measurements)
        / sum(counts)
        if valid
        else None,
    }


def analyze_block(block, result, primary, summary, selection):
    """Recompute ratios from raw data; retain rejected/partial blocks with reasons."""
    case = tuple(block["case"])
    key = (*case, block["block"])
    requests = block.get("requests", [])
    issues = []

    def check(condition, reason):
        if not condition:
            issues.append(reason)
        return bool(condition)

    check(block.get("purpose") == PURPOSE, "unexpected_block_purpose")
    check(block.get("status") == "complete", "block_not_complete")
    check(result is not None, "missing_configuration_result")
    check(primary is not None, "missing_exact_primary_configuration")
    result = result or {}
    primary = primary or {}
    config = primary.get("configuration", {})
    check(
        bool(primary)
        and result.get("primary_configuration_id")
        == primary.get("configuration_id")
        == canonical_hash(config)
        and result.get("primary_configuration") == config
        and result.get("source_task_id") == primary.get("task_id"),
        "configuration_identity_mismatch",
    )
    check(
        config.get("source_digest") == selection.get("source_digest")
        and config.get("runtime") == selection.get("runtime")
        and config.get("workload") == {"batch_size": 1, "context_length": 512, "new_tokens": 64},
        "source_runtime_or_workload_mismatch",
    )
    check(
        any(
            point.get("configuration_id") == primary.get("configuration_id")
            and point.get("task_id") == primary.get("task_id")
            for point in selection.get("points", [])
        ),
        "primary_not_in_frozen_selection",
    )

    def same_uuid(value):
        return str(value).removeprefix("GPU-").lower()

    check(
        same_uuid(config.get("device", {}).get("uuid"))
        == same_uuid(selection.get("gpu_uuid"))
        == same_uuid(result.get("device", {}).get("uuid"))
        and result.get("energy_probe", {}).get("source")
        == primary.get("energy_probe", {}).get("source")
        and result.get("energy_probe", {}).get("domain")
        == primary.get("energy_probe", {}).get("domain"),
        "device_or_energy_source_mismatch",
    )
    check(result.get("case") == list(case), "result_case_mismatch")
    check(
        config.get("model", {}).get("id") == case[0]
        and config.get("recipe", {}).get("id") == case[1],
        "primary_case_mismatch",
    )
    peak_values = list(result.get("memory", {}).values())
    peak_known = bool(peak_values) and all(finite(v) for v in peak_values)
    peak = max(peak_values) if peak_known else None
    check(
        peak_known and peak <= CAP_BYTES and result.get("max_vram_gib") == 12,
        "peak_cap_unverified_or_exceeded",
    )
    isolated = (
        block.get("energy_isolated") is True
        and result.get("process_isolation_known") is True
        and result.get("observed_other_pids") == []
    )
    check(isolated, "isolation_unverified_or_foreign_context")
    check(block.get("configuration_valid", True), "configuration_marked_invalid")
    duration = block.get("outer_duration_s")
    check(finite(duration) and duration >= 5, "outer_window_short_or_unknown")
    complete_cycles = (
        bool(requests) and len(requests) % 10 == 0 and not block.get("interrupted_request", False)
    )
    check(complete_cycles, "incomplete_cycle_or_inflight_request")
    order = result.get("prompt_cycle_order", [])
    sequence_ok = (
        complete_cycles
        and len(order) == 10
        and set(order) == set(range(10))
        and [r.get("repeat") for r in requests] == order * (len(requests) // 10)
        and all(r.get("cycle") == i // 10 for i, r in enumerate(requests))
    )
    check(sequence_ok, "prompt_cycle_ids_or_order_mismatch")
    original = {m.get("repeat"): m for m in primary.get("measurements", [])}
    outputs_match = bool(requests) and all(
        r.get("generated_ids_match_primary") is True
        and bool(r.get("generated_ids_sha256"))
        and r.get("generated_ids_sha256")
        == original.get(r.get("repeat"), {}).get("generated_ids_sha256")
        for r in requests
    )
    check(outputs_match, "generated_output_hash_mismatch_or_unknown")
    prompt_hashes = result.get("prompt_token_ids_sha256", {})
    prompt_match = bool(requests) and all(
        r.get("prompt_token_ids_sha256")
        and r.get("prompt_token_ids_sha256") == prompt_hashes.get(str(r.get("repeat")))
        for r in requests
    )
    check(prompt_match, "prompt_hash_mismatch_or_unknown")
    check(
        all(
            r.get("purpose") == PURPOSE
            and r.get("case") == list(case)
            and r.get("block") == block["block"]
            for r in requests
        ),
        "request_event_identity_mismatch",
    )
    token_counts_ok = bool(requests) and all(
        r.get("output_tokens") == 64 and r.get("input_tokens") == 512 for r in requests
    )
    check(token_counts_ok, "request_token_counts_differ")
    tokens = sum(r.get("output_tokens", 0) for r in requests)
    inner_valid = bool(requests) and all(energy_valid(r.get("total_energy", {})) for r in requests)
    outer_valid = energy_valid(block.get("outer_energy", {}))
    check(inner_valid and outer_valid, "energy_counter_invalid_or_unresolved")
    inner = sum(r["total_energy"]["raw_j"] for r in requests) if inner_valid else None
    outer = block.get("outer_energy", {}).get("raw_j") if outer_valid else None
    endpoints_ok = (
        finite(block.get("outer_start_j"))
        and finite(block.get("outer_end_j"))
        and close(block["outer_end_j"] - block["outer_start_j"], outer)
    )
    check(endpoints_ok, "outer_counter_delta_mismatch_or_missing")
    rates_allowed = complete_cycles and token_counts_ok and tokens > 0
    inner_rate = inner / tokens if rates_allowed and inner_valid else None
    outer_rate = outer / tokens if rates_allowed and outer_valid else None
    delta = outer - inner if outer_valid and inner_valid else None
    derived = {
        "completed_requests": len(requests),
        "completed_cycles": len(requests) // 10,
        "output_tokens_completed_requests": tokens,
        "sum_inner_whole_request_j": inner,
        "outer_whole_request_j": outer,
        "sum_inner_whole_request_j_per_output_token": inner_rate,
        "outer_whole_request_j_per_output_token": outer_rate,
        "outer_minus_inner_j": delta,
        "outer_minus_inner_fraction": delta / outer if outer_valid and inner_valid else None,
    }
    check(
        all(close(block.get(k), v) for k, v in derived.items()), "stored_block_arithmetic_mismatch"
    )
    csv_row = summary.get(key)
    csv_ok = csv_row is not None
    if csv_ok:
        for name, expected in derived.items():
            try:
                observed = float(csv_row[name]) if csv_row.get(name) else None
            except (ValueError, TypeError):
                observed = "invalid"
            csv_ok = csv_ok and close(observed, expected)
        csv_ok = csv_ok and csv_row.get("status") == block.get("status")
    check(csv_ok, "csv_summary_missing_or_disagrees")
    check(block.get("valid_comparison_block") is True, "producer_marked_ineligible")
    p = primary_summary(primary)
    check(p["valid"], "primary_whole_request_metric_invalid")
    return {
        "model": case[0],
        "recipe": case[1],
        "block": block["block"],
        "status": block.get("status"),
        "eligible_descriptive_comparison": not issues,
        "issues": issues,
        "outer_duration_s": duration,
        "complete_cycles": complete_cycles,
        "prompt_cycle_order_matches": sequence_ok,
        "output_hashes_match_primary": outputs_match,
        "prompt_hashes_match_loaded_configuration": prompt_match,
        "energy_isolated": isolated,
        "peak_bytes": peak,
        "peak_cap_ok": peak_known and peak <= CAP_BYTES,
        "temperature_c": block.get("temperature_c"),
        **derived,
        "primary_whole_request": p,
        "outer_vs_primary_pct": percentage(outer_rate, p["whole_request_j_per_output_token"]),
        "sum_inner_vs_primary_pct": percentage(inner_rate, p["whole_request_j_per_output_token"]),
    }


def describe(values):
    return (
        {
            "count": len(values),
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
        }
        if values
        else {"count": 0}
    )


def analyze(directory, primary_path):
    directory, primary_path = Path(directory), Path(primary_path)
    selection = read_json(directory / "selection.json")
    if (
        selection.get("purpose") != PURPOSE
        or selection.get("never_pool_with_decode_frontier") is not True
    ):
        raise ValueError("Input is not the separate whole-request diagnostic")
    blocks = read_json(directory / "whole-request-blocks.json")
    summary = read_summary(directory / "whole-request-summary.csv")
    results = {}
    for result in read_jsonl(directory / "results.jsonl"):
        key = tuple(result["case"])
        if key in results:
            raise ValueError(f"Duplicate loaded configuration: {key}")
        results[key] = result
    primary = {}
    for row in read_jsonl(primary_path):
        key = row.get("configuration_id")
        if key in primary:
            raise ValueError(f"Duplicate primary configuration: {key}")
        primary[key] = row
    seen = set()
    audited = []
    for block in blocks:
        case = tuple(block["case"])
        key = (*case, block["block"])
        if key in seen:
            raise ValueError(f"Duplicate raw block: {key}")
        seen.add(key)
        result = results.get(case)
        original = primary.get(result.get("primary_configuration_id")) if result else None
        audited.append(analyze_block(block, result, original, summary, selection))
    groups = []
    for case in selection["cases"]:
        members = [b for b in audited if (b["model"], b["recipe"]) == tuple(case)]
        eligible = [b for b in members if b["eligible_descriptive_comparison"]]
        groups.append(
            {
                "model": case[0],
                "recipe": case[1],
                "configuration_status": results.get(tuple(case), {}).get("status", "missing"),
                "configuration_reason": results.get(tuple(case), {}).get("reason"),
                "expected_blocks": selection.get("blocks_per_loaded_config", 3),
                "observed_blocks": len(members),
                "eligible_blocks": len(eligible),
                "all_expected_blocks_eligible": len(eligible)
                == selection.get("blocks_per_loaded_config", 3),
                "outer_j_per_output_token_descriptive": describe(
                    [b["outer_whole_request_j_per_output_token"] for b in eligible]
                ),
                "inner_j_per_output_token_descriptive": describe(
                    [b["sum_inner_whole_request_j_per_output_token"] for b in eligible]
                ),
                "outer_vs_primary_pct_descriptive": describe(
                    [b["outer_vs_primary_pct"] for b in eligible]
                ),
                "sum_inner_vs_primary_pct_descriptive": describe(
                    [b["sum_inner_vs_primary_pct"] for b in eligible]
                ),
                "outer_minus_inner_fraction_descriptive": describe(
                    [b["outer_minus_inner_fraction"] for b in eligible]
                ),
                "issues": sorted({issue for b in members for issue in b["issues"]}),
            }
        )
    inputs = [
        directory / name
        for name in (
            "selection.json",
            "whole-request-blocks.json",
            "whole-request-summary.csv",
            "results.jsonl",
        )
    ]
    proof_path = directory / "collection-exit-proof.json"
    return {
        "purpose": PURPOSE,
        "never_pool_with_decode_frontier": True,
        "notes": NOTES,
        "primary_results_sha256": file_hash(primary_path),
        "diagnostic_input_sha256": {p.name: file_hash(p) for p in inputs if p.is_file()},
        "source_digest": selection.get("source_digest"),
        "measurement_script_sha256": selection.get("script_sha256"),
        "analysis_script_sha256": file_hash(__file__),
        "collection_exit_proof": read_json(proof_path) if proof_path.is_file() else None,
        "summary_orphan_keys": [list(key) for key in set(summary) - seen],
        "configuration_summaries": groups,
        "blocks": audited,
    }


def markdown(audit):
    lines = [
        "# Whole-request energy window audit",
        "",
        *[f"- {n}" for n in audit["notes"]],
        "",
        "## Descriptive block results",
        "",
        "| Model / recipe | Valid / observed / expected blocks | Outer J/output token, mean [min, max] | Outer vs primary | Inner vs primary |",
        "|---|---:|---:|---:|---:|",
    ]
    for group in audit["configuration_summaries"]:
        rate = group["outer_j_per_output_token_descriptive"]
        outer = group["outer_vs_primary_pct_descriptive"]
        inner = group["sum_inner_vs_primary_pct_descriptive"]
        rate_text = (
            f"{rate['mean']:.6f} [{rate['min']:.6f}, {rate['max']:.6f}]"
            if rate["count"]
            else "unavailable"
        )
        outer_text = f"{outer['mean']:+.2f}%" if outer["count"] else "unavailable"
        inner_text = f"{inner['mean']:+.2f}%" if inner["count"] else "unavailable"
        lines.append(
            f"| {group['model']} / {group['recipe']} | {group['eligible_blocks']} / {group['observed_blocks']} / {group['expected_blocks']} | {rate_text} | {outer_text} | {inner_text} |"
        )
    lines += ["", "## Audit exceptions", ""]
    exceptions = [b for b in audit["blocks"] if b["issues"]]
    lines += [
        f"- {b['model']} / {b['recipe']}, block {b['block']}: {', '.join(b['issues'])}."
        for b in exceptions
    ] or ["No block-level exceptions detected."]
    lines += [
        f"- {g['model']} / {g['recipe']}: {g['observed_blocks']} of {g['expected_blocks']} blocks present; configuration status={g['configuration_status']}; reason={g['configuration_reason']}."
        for g in audit["configuration_summaries"]
        if g["observed_blocks"] != g["expected_blocks"]
    ]
    proof = audit["collection_exit_proof"]
    if proof is None:
        lines += ["", "Collection exit proof is missing; this may be an in-progress snapshot."]
    else:
        lines += [
            "",
            f"Collection exit proof: guardian cleanup={proof.get('guardian_cleanup_verified')}; process exit={proof.get('collection_process_exit_verified')}; strict GPU idle={proof.get('gpu_idle')}.",
        ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--primary-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audit = analyze(args.diagnostic, args.primary_results)
    write_json(args.output / "whole-request-audit.json", audit)
    (args.output / "whole-request-audit.md").write_text(markdown(audit))
    fields = [
        "model",
        "recipe",
        "block",
        "status",
        "eligible_descriptive_comparison",
        "outer_duration_s",
        "completed_cycles",
        "completed_requests",
        "output_tokens_completed_requests",
        "outer_whole_request_j_per_output_token",
        "sum_inner_whole_request_j_per_output_token",
        "outer_minus_inner_fraction",
        "outer_vs_primary_pct",
        "sum_inner_vs_primary_pct",
        "output_hashes_match_primary",
        "energy_isolated",
        "peak_bytes",
        "issues",
    ]
    with (args.output / "whole-request-audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(audit["blocks"])
    print(
        json.dumps(
            {
                "blocks": len(audit["blocks"]),
                "eligible": sum(b["eligible_descriptive_comparison"] for b in audit["blocks"]),
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
