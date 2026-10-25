#!/usr/bin/env python3
"""Recompute task accuracy and plot collected acquisitions without pooling energy scopes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def inspect_run(directory):
    directory = Path(directory)
    metadata = read(directory / "run.json")
    raw = directory / "results.jsonl"
    records = (
        [json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
        if raw.exists()
        else []
    )
    ids = [row["task_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate task observations: {directory}")
    scheduled = metadata["task_order"]
    scheduled_categories = Counter(task_id.rsplit("_", 1)[0] for task_id in scheduled)
    if set(ids) - set(scheduled):
        raise ValueError("Unscheduled task in raw observations")
    if not all(isinstance(row["success"], bool) for row in records):
        raise ValueError("Success flags must be booleans")
    mode = metadata.get("energy_measurement_mode", "single_request_window")
    target_window = float(metadata.get("energy_window_seconds", 0))
    cohort = (
        metadata.get("execution_mode", "unspecified") + "/" + mode + f"/target_{target_window:g}s"
    )
    successes = sum(row["success"] for row in records)
    energies = []
    flattened = []
    for row in records:
        if row["category"] != row["task_id"].rsplit("_", 1)[0]:
            raise ValueError("Task category differs from its immutable ID")
        energy = row.get("energy", {})
        value = energy.get("joules")
        valid = energy.get("valid") is True
        if valid:
            if type(value) not in {int, float} or not math.isfinite(value) or value <= 0:
                raise ValueError("Valid energy must be positive and finite")
            if "block_counter_before_mj" in energy:
                before, after = energy["block_counter_before_mj"], energy["block_counter_after_mj"]
                count = energy["block_requests"]
                if type(count) is not int or count <= 0 or after < before:
                    raise ValueError("Invalid energy block counters/count")
                if not math.isclose((after - before) / 1000 / count, value, abs_tol=1e-8):
                    raise ValueError("Energy average disagrees with raw counters")
                if mode == "amplified_fresh_request_block":
                    if energy.get("repeated_output_identical") is not True:
                        raise ValueError("Unstable amplified outputs marked valid")
                    if energy.get("repeat_output_token_counts") != [row["output_tokens"]] * count:
                        raise ValueError("Amplified token count receipt differs")
                    if energy.get("repeat_matches_primary") != [True] * count:
                        raise ValueError("Amplified output matching receipt differs")
            else:
                before, after = energy.get("counter_before_mj"), energy.get("counter_after_mj")
                if type(before) is not int or type(after) is not int or after < before:
                    raise ValueError("Single-request energy lacks valid raw counters")
                if not math.isclose((after - before) / 1000, value, abs_tol=1e-8):
                    raise ValueError("Single-request energy disagrees with raw counters")
            energies.append(value)
        flattened.append(
            {
                "acquisition": directory.name,
                "model": metadata["model_repo"],
                "recipe": metadata["recipe"],
                "cohort": cohort,
                "task_id": row["task_id"],
                "category": row["category"],
                "scheduled_category_tasks": scheduled_categories[row["category"]],
                "success": row["success"],
                "scoring": row.get("scoring"),
                "scoring_reason": row.get("scoring_reason"),
                "deadline_reached": row.get("deadline_reached", False),
                "output_limit_reached": row.get("output_limit_reached", False),
                "latency_ms": row.get("latency_ms"),
                "ttft_ms": row.get("ttft_ms"),
                "input_tokens": row.get("input_tokens"),
                "output_tokens": row.get("output_tokens"),
                "energy_valid": valid,
                "gpu_j": value if valid else None,
                "raw_gpu_j": value,
                "energy_invalid_reason": energy.get("invalid_reason"),
                "energy_block_requests": energy.get("block_requests", 1),
                "energy_block_seconds": energy.get("block_seconds"),
            }
        )
    summary = {
        "acquisition": directory.name,
        "model": metadata["model_repo"],
        "recipe": metadata["recipe"],
        "cohort": cohort,
        "scheduled": len(scheduled),
        "attempted": len(records),
        "successful": successes,
        "complete": len(records) == len(scheduled),
        "status": "complete"
        if len(records) == len(scheduled)
        else "partial"
        if records
        else "unscored_initialization_failure",
        "accuracy_percent": 100 * successes / len(scheduled) if records and scheduled else None,
        "valid_energy_tasks": len(energies),
        "energy_coverage_percent": 100 * len(energies) / len(scheduled) if scheduled else 0,
        "mean_gpu_j_valid_subset": sum(energies) / len(energies) if energies else None,
        "amortized_gpu_j_per_success": sum(energies) / successes
        if successes and len(energies) == len(records) == len(scheduled)
        else None,
        "dataset_sha256": metadata["dataset_sha256"],
        "fixture_sha256": metadata.get("workspace_fixtures_sha256"),
        "source_sha256": metadata["script_sha256"],
        "model_revision": metadata["model_revision"],
        "target_energy_window_seconds": target_window,
        "peak_observed_process_gib": max(
            (row.get("peak_own_nvml_bytes_so_far", 0) for row in records), default=0
        )
        / 1024**3
        if records
        else None,
        "quantized_linear_modules": metadata.get("quantized_linear_modules"),
        "run_manifest_sha256": hashlib.sha256((directory / "run.json").read_bytes()).hexdigest(),
        "records_sha256": hashlib.sha256(raw.read_bytes()).hexdigest() if raw.exists() else None,
    }
    controls = [
        "dataset_sha256",
        "workspace_fixtures_sha256",
        "script_sha256",
        "model_repo",
        "model_revision",
        "device_uuid",
        "nvml_driver_version",
        "chat_kwargs",
        "chat_template_sha256",
        "max_new_tokens",
        "do_sample",
        "seed",
        "task_order",
        "energy_scope",
        "energy_window_seconds",
        "energy_measurement_mode",
        "timing_mode",
        "packages",
        "max_vram_gib",
        "task_timeout_seconds",
        "execution_mode",
        "power_limit_mw",
    ]
    summary["comparison_protocol_sha256"] = hashlib.sha256(
        json.dumps({key: metadata.get(key) for key in controls}, sort_keys=True).encode()
    ).hexdigest()
    published = directory / "summary.json"
    if published.exists():
        original = read(published)
        if original["attempted_tasks"] != len(records) or original["successful_tasks"] != successes:
            raise ValueError("Published summary disagrees with collected raw records")
    return summary, flattened


def paired_comparisons(summaries, rows):
    groups, tasks, output = defaultdict(list), defaultdict(dict), []
    for row in rows:
        tasks[row["acquisition"]][row["task_id"]] = row
    for point in summaries:
        if point["complete"] and point["attempted"]:
            groups[point["comparison_protocol_sha256"]].append(point)
    for group in groups.values():
        for baseline in [point for point in group if point["recipe"] == "bf16"]:
            for quant in [point for point in group if point["recipe"] == "nf4"]:
                first, second = tasks[baseline["acquisition"]], tasks[quant["acquisition"]]
                if set(first) != set(second):
                    raise ValueError("Matched protocol has different task coverage")
                valid = [
                    key
                    for key in first
                    if first[key]["energy_valid"] and second[key]["energy_valid"]
                ]
                e1 = statistics.mean(first[key]["gpu_j"] for key in valid) if valid else None
                e2 = statistics.mean(second[key]["gpu_j"] for key in valid) if valid else None
                l1 = statistics.median(first[key]["latency_ms"] for key in first)
                l2 = statistics.median(second[key]["latency_ms"] for key in second)
                output.append(
                    {
                        "model": baseline["model"],
                        "baseline_acquisition": baseline["acquisition"],
                        "quantized_acquisition": quant["acquisition"],
                        "cohort": baseline["cohort"],
                        "tasks": len(first),
                        "bf16_accuracy_percent": baseline["accuracy_percent"],
                        "nf4_accuracy_percent": quant["accuracy_percent"],
                        "accuracy_change_percentage_points": quant["accuracy_percent"]
                        - baseline["accuracy_percent"],
                        "bf16_only_correct": sum(
                            first[k]["success"] and not second[k]["success"] for k in first
                        ),
                        "nf4_only_correct": sum(
                            second[k]["success"] and not first[k]["success"] for k in first
                        ),
                        "both_correct": sum(
                            first[k]["success"] and second[k]["success"] for k in first
                        ),
                        "matched_valid_energy_tasks": len(valid),
                        "bf16_mean_gpu_j_matched_tasks": e1,
                        "nf4_mean_gpu_j_matched_tasks": e2,
                        "nf4_over_bf16_energy_ratio": e2 / e1 if e1 else None,
                        "bf16_latency_median_ms": l1,
                        "nf4_latency_median_ms": l2,
                        "nf4_over_bf16_latency_ratio": l2 / l1 if l1 else None,
                        "bf16_peak_process_gib": baseline["peak_observed_process_gib"],
                        "nf4_peak_process_gib": quant["peak_observed_process_gib"],
                        "comparison_protocol_sha256": baseline["comparison_protocol_sha256"],
                    }
                )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collected", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    summaries, rows = [], []
    for path in sorted(args.collected.glob("*/run.json")):
        summary, records = inspect_run(path.parent)
        summaries.append(summary)
        rows.extend(records)
    if not summaries:
        raise ValueError("No collected acquisitions found")
    output = args.output
    figures = output / "figures"
    tables = output / "dataframes"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(exist_ok=True)
    points, tasks = pd.DataFrame(summaries), pd.DataFrame(rows)
    points.to_csv(tables / "acquisitions.csv", index=False)
    tasks.to_csv(tables / "task-metrics.csv", index=False)
    pairs = paired_comparisons(summaries, rows)
    pd.DataFrame(pairs).to_csv(tables / "matched-precision-comparisons.csv", index=False)
    saved = []
    labels = {}
    for point in summaries:
        scope = "overlap" if point["cohort"].startswith("transfer_overlap/") else "quiet"
        window = point["target_energy_window_seconds"]
        window_label = f"{window:g} s blocks" if window else "single requests"
        labels[point["acquisition"]] = (
            point["model"].split("/")[-1]
            + "\n"
            + point["recipe"].upper()
            + " · "
            + scope
            + "\n"
            + window_label
        )
    category_labels = {
        "formatting": "Formatting",
        "workspace": "Workspace",
        "multi_turn": "Context tracking",
        "rejection": "Unsupported request",
    }

    def display(table):
        return table.reindex(
            columns=[key for key in category_labels if key in table.columns]
        ).rename(index=labels, columns=category_labels)

    def save(figure, name):
        for extension in ["png", "pdf"]:
            destination = figures / f"{name}.{extension}"
            figure.savefig(destination, bbox_inches="tight", dpi=180)
            saved.append(str(destination.relative_to(output)))
        plt.close(figure)

    if not tasks.empty:
        completed = tasks[tasks.acquisition.isin(points.loc[points.complete, "acquisition"])]
        grouped = completed.groupby(["acquisition", "category"], observed=True)
        rates = (100 * grouped.success.sum() / grouped.scheduled_category_tasks.first()).unstack()
        figure, axis = plt.subplots(figsize=(11, 5))
        if not rates.empty:
            display(rates).plot.bar(ax=axis, ylim=(0, 100), ylabel="Task accuracy (%)", rot=0)
        axis.set_title("Task accuracy by category (50 tasks each)")
        axis.set_xlabel("")
        save(figure, "accuracy-by-category")
        figure, axis = plt.subplots(figsize=(11, 5))
        groups = [
            (key, group.latency_ms.dropna().to_numpy())
            for key, group in tasks.groupby("acquisition")
        ]
        axis.boxplot(
            [values for _, values in groups],
            tick_labels=[labels[key] for key, _ in groups],
            showfliers=False,
        )
        axis.set(
            ylabel="Primary request latency (ms)",
            title="Unamplified latency across different tasks",
        )
        axis.tick_params(axis="x", rotation=0)
        save(figure, "primary-latency")
        figure, axis = plt.subplots(figsize=(11, 4))
        plotted = points[points.attempted > 0]
        axis.bar([labels[key] for key in plotted.acquisition], plotted.energy_coverage_percent)
        axis.set(
            ylim=(0, 100),
            ylabel="Valid task energy coverage (%)",
            title="Missing/short energy windows remain invalid",
        )
        axis.tick_params(axis="x", rotation=0)
        save(figure, "energy-coverage")
        for number, (cohort, group) in enumerate(tasks.groupby("cohort")):
            valid = group[group.energy_valid]
            if valid.empty:
                continue
            means = valid.groupby(["acquisition", "category"], observed=True).gpu_j.mean().unstack()
            figure, axis = plt.subplots(figsize=(11, 5))
            display(means).plot.bar(ax=axis, ylabel="GPU J/request, valid subset only", rot=0)
            scope, method, window = cohort.split("/")
            description = "fresh request blocks" if "amplified" in method else "single requests"
            axis.set_title(
                "GPU energy: "
                + scope.replace("_", " ")
                + ", "
                + description
                + " ("
                + window.removeprefix("target_")
                + " target)"
            )
            axis.set_xlabel("")
            save(figure, f"energy-cohort-{number:02}")
        quiet = points[points.complete & points.cohort.str.startswith("quiet/")]
        if not quiet.empty:
            figure, axis = plt.subplots(figsize=(8, 5))
            for _, point in quiet.iterrows():
                color = "#1f77b4" if point.recipe == "bf16" else "#ff7f0e"
                axis.scatter(
                    point.peak_observed_process_gib, point.accuracy_percent, s=80, color=color
                )
                place_left = (
                    point.peak_observed_process_gib > quiet.peak_observed_process_gib.median()
                )
                axis.annotate(
                    point.model.split("/")[-1] + " " + point.recipe.upper(),
                    (point.peak_observed_process_gib, point.accuracy_percent),
                    xytext=(-5 if place_left else 5, 6),
                    ha="right" if place_left else "left",
                    textcoords="offset points",
                    fontsize=9,
                )
            axis.set(
                xlabel="Observed peak GPU process memory (GiB)",
                ylabel="Task accuracy (%)",
                title="Observed memory–accuracy trade-off",
                ylim=(0, 100),
            )
            axis.margins(x=0.2)
            save(figure, "memory-accuracy")
    counts = Counter(point["status"] for point in summaries)
    (output / "INSIGHTS.md").write_text(
        "# Agentic task acquisition audit\n\n"
        + f"Acquisitions: {dict(counts)}.\n\n"
        + "Accuracy is recomputed from unique task outcomes; initialization failures have no accuracy score. "
        "Partial acquisition percentages retain the scheduled denominator. Energy figures separate execution "
        "and amplification cohorts; valid-subset means are not full-dataset means. Short invalid counters "
        "are never replaced by zero. Repetition for energy does not increase the accuracy sample size. "
        "The latency distributions include task and output-length differences, not repeated identical work. "
        "Raw records remain unchanged.\n"
    )
    (output / "build-manifest.json").write_text(
        json.dumps(
            {
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "acquisitions": summaries,
                "figures": saved,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "acquisitions": len(summaries),
                "task_observations": len(rows),
                "figure_files": len(saved),
            }
        )
    )


if __name__ == "__main__":
    main()
