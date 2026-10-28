#!/usr/bin/env python3
"""Build tables, PNG/SVG plots and findings from verified CUDA export archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.phase1.rtx_reporting import pareto_flags, summarize, task_group  # noqa: E402


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_archives(folder):
    receipts = json.loads((folder / "LOCAL_BACKUP_RECEIPTS.json").read_text())
    points = {}
    used = []
    for name, receipt in sorted(receipts.items()):
        path = folder / name
        if path.stat().st_size != receipt["bytes"] or sha256(path) != receipt["sha256"]:
            raise ValueError("Local archive differs from verified receipt: " + name)
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP integrity check failed: " + name)
            for member in archive.namelist():
                if not member.endswith("/run.json"):
                    continue
                parent = str(Path(member).parent)
                meta = json.loads(archive.read(member))
                if "source_config_id" not in meta:
                    continue
                if meta.get("subset") != "subset_150":
                    raise ValueError("Unexpected task subset in " + name)
                attempts = parent + "/attempts.jsonl"
                lines = (
                    archive.read(attempts).decode().splitlines()
                    if attempts in archive.namelist()
                    else []
                )
                rows = []
                truncated = False
                for i, line in enumerate(lines):
                    if not line.strip():
                        continue
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        if i != len(lines) - 1:
                            raise
                        truncated = True
                if truncated:
                    meta = {**meta, "infrastructure_error": "truncated final attempt record"}
                config = Path(parent).name
                key = (config, meta["started_epoch"])
                existing = points.get(key)
                if existing and len(existing["rows"]) == len(rows) and existing["rows"] != rows:
                    raise ValueError("Conflicting copies of one acquisition: " + config)
                if existing and len(existing["rows"]) > len(rows):
                    continue
                points[key] = {"config": config, "meta": meta, "rows": rows, "archive": name}
            used.append({"name": name, "sha256": receipt["sha256"]})
    return list(points.values()), used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    points, used = load_archives(folder)
    expected = json.loads((ROOT / "benchmarks/phase1/subset_150.json").read_text())["task_ids"]
    expected_single = {
        record["task_id"]
        for record in [
            json.loads(line)
            for line in (ROOT / "benchmarks/phase1/single_turn_200.jsonl").read_text().splitlines()
        ]
        if record["task_id"] in set(expected)
    }
    if len(expected_single) != 100:
        raise ValueError("The frozen single-turn family must contain exactly 100 tasks")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    summaries, single_summaries, tasks = [], [], []
    config_counts = Counter(point["config"] for point in points)
    acquisition_index = Counter()
    for point in points:
        meta = point["meta"]
        summary = summarize(point["rows"], expected, meta)
        label = point["config"].replace("rtx-gguf-", "").replace("__think-on", "")
        prefix, suffix = label.split("-", 1)
        display_names = {
            "minicpm5": "MiniCPM5",
            "lfm25": "LFM2.5",
            "granite42": "Granite 4.2",
            "nemotron3": "Nemotron 3 Nano",
            "qwen3": "Qwen3",
        }
        label = display_names.get(prefix, prefix) + " " + suffix.upper()
        if config_counts[point["config"]] > 1:
            acquisition_index[point["config"]] += 1
            label += " (acq. " + str(acquisition_index[point["config"]]) + ")"
        summaries.append(
            {
                "config": point["config"],
                "label": label,
                "started_epoch": meta["started_epoch"],
                "archive": point["archive"],
                **summary,
            }
        )
        single_rows = [row for row in point["rows"] if task_group(row) == "bfcl_single"]
        single_summary = summarize(single_rows, expected_single, meta)
        single_summaries.append(
            {
                "config": point["config"],
                "label": label,
                "started_epoch": meta["started_epoch"],
                "parent_150_complete": summary["complete"],
                **single_summary,
            }
        )
        for row in point["rows"]:
            tasks.append(
                {
                    "config": point["config"],
                    "label": label,
                    "started_epoch": meta["started_epoch"],
                    "configuration_complete": summary["complete"],
                    "task_id": row["task_id"],
                    "group": task_group(row),
                    "category": row["category"],
                    "success": row["success"],
                    "failure": row.get("failure"),
                    "task_latency_s": row["task_latency_s"],
                    "model_time_s": row.get("model_time_s"),
                    "completion_tokens": row.get("completion_tokens"),
                    "ttft_first_s": row.get("ttft_first_s"),
                    "energy_valid": row["energy"]["valid"],
                    "task_gpu_j": row["energy"]["joules"],
                    "transfer_overlap": row.get("transfer_overlap"),
                }
            )
    for summary, frontier in zip(summaries, pareto_flags(summaries), strict=True):
        summary["pareto_four_objective"] = frontier
    (folder / "analysis.json").write_text(
        json.dumps(
            {
                "inputs": used,
                "configurations": summaries,
                "analysis_source_sha256": {
                    "scripts/analyze_phase1_rtx.py": sha256(Path(__file__)),
                    "harness/phase1/rtx_reporting.py": sha256(
                        ROOT / "harness/phase1/rtx_reporting.py"
                    ),
                },
            },
            indent=2,
        )
        + "\n"
    )
    if not summaries:
        print("No model result archives available yet.")
        return
    configurations = pd.DataFrame(summaries)
    single_configurations = pd.DataFrame(single_summaries)
    single_configurations.drop(columns=["failures"]).to_csv(
        folder / "single-turn-100-summary.csv", index=False
    )
    frame = pd.DataFrame(tasks)
    configurations.drop(columns=["failures"]).to_csv(
        folder / "configuration-summary.csv", index=False
    )
    if frame.empty:
        (folder / "FINDINGS.md").write_text(
            "# RTX Phase 1 findings\n\nNo scored attempts are available. See analysis.json for configuration errors.\n"
        )
        print("No scored attempts are available yet.")
        return
    frame.to_csv(folder / "tasks.csv", index=False)
    categories = frame.groupby(
        ["config", "label", "started_epoch", "configuration_complete", "group"], dropna=False
    ).agg(
        tasks=("task_id", "size"),
        successes=("success", "sum"),
        mean_task_latency_s=("task_latency_s", "mean"),
        valid_energy_tasks=("energy_valid", "sum"),
    )
    categories["accuracy_percent"] = 100 * categories["successes"] / categories["tasks"]
    categories.to_csv(folder / "category-summary.csv")
    plots = folder / "plots"
    plots.mkdir(exist_ok=True)
    complete = configurations[configurations["complete"]]
    valid = complete[complete["sequence_energy_valid"]]
    finished_tasks = frame[frame["configuration_complete"]]
    plt.rcParams.update(
        {"font.size": 10, "figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False}
    )

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(plots / (name + ".png"), dpi=180)
        fig.savefig(plots / (name + ".svg"))
        plt.close(fig)

    if not valid.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        for _, point in valid.iterrows():
            ax.scatter(
                point["sequence_gpu_j_per_task"],
                point["accuracy_percent"],
                s=50 + 30 * point["peak_gpu_process_gib"],
                marker="*" if point["pareto_four_objective"] else "o",
                label=point["label"],
            )
        ax.set(
            xlabel="GPU sequence energy / scheduled task (J, log scale)",
            ylabel="Task accuracy (%)",
            title="Completed 150-task acquisitions; marker size reflects GPU memory",
        )
        ax.set_xscale("log")
        ax.set_ylim(0, 105)
        ax.legend(fontsize=8, title="Star: four-objective nondominated point")
        save(fig, "accuracy-energy")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].barh(valid["label"], valid["sequence_gpu_j_per_task"])
        axes[0].set(
            xlabel="GPU sequence energy / task (J)", title="Energy across the fixed workload"
        )
        axes[0].set_xscale("log")
        axes[1].barh(complete["label"], complete["peak_gpu_process_gib"])
        axes[1].set(xlabel="Peak GPU-process memory (GiB)", title="NVML memory footprint")
        save(fig, "energy-memory")
    single_valid = single_configurations[
        single_configurations["complete"] & single_configurations["sequence_energy_valid"]
    ]
    if not single_valid.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        for _, point in single_valid.iterrows():
            ax.scatter(
                point["sequence_gpu_j_per_task"],
                point["accuracy_percent"],
                label=point["label"],
                s=70,
            )
        ax.set(
            xscale="log",
            xlabel="Single-turn sequence GPU energy / task (J)",
            ylabel="Single-turn task accuracy (%)",
            ylim=(0, 105),
            title="Supplementary fixed 100-task single-turn family",
        )
        ax.legend(fontsize=8)
        save(fig, "single-turn-100-accuracy-energy")
    if not finished_tasks.empty:
        by_group = finished_tasks.groupby(["label", "group"])["success"].mean().unstack() * 100
        by_group = by_group.rename(
            columns={
                "bfcl_single": "BFCL single-turn",
                "bfcl_multi": "BFCL multi-turn",
                "telecom_solo": "Telecom solo",
            }
        )
        fig, ax = plt.subplots(figsize=(10, 5))
        by_group.plot.bar(ax=ax, rot=20)
        ax.set(
            xlabel="Configuration",
            ylabel="Task accuracy (%)",
            ylim=(0, 105),
            title="Accuracy by task family",
        )
        ax.legend(title="Frozen family")
        save(fig, "accuracy-by-family")
        labels = complete["label"].tolist()
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.boxplot(
            [
                finished_tasks.loc[finished_tasks["label"] == label, "task_latency_s"]
                for label in labels
            ],
            showfliers=True,
        )
        ax.set_xticks(range(1, len(labels) + 1), labels)
        ax.set(
            yscale="log",
            ylabel="Task latency (s, log scale)",
            title="Task latency including local tool execution",
        )
        ax.tick_params(axis="x", labelrotation=20)
        save(fig, "task-latency")
    report = [
        "# RTX Phase 1 findings",
        "",
        "These are descriptive pilot acquisitions on one RTX PRO 5000 Blackwell. "
        "Each complete point uses the same frozen 150 tasks; partial configurations are excluded from rankings. "
        "The percentages describe this subset, not an upstream leaderboard.",
        "",
        "| Configuration | Success / 150 | Accuracy | Sequence J/task | Mean task s | Peak GPU GiB | Valid task energies |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, point in complete.iterrows():
        energy = (
            f"{point['sequence_gpu_j_per_task']:.2f}"
            if point["sequence_energy_valid"]
            else "unavailable"
        )
        report.append(
            f"| {point['label']} | {point['successes']} | {point['accuracy_percent']:.1f}% | {energy} | "
            f"{point['mean_task_latency_s']:.3f} | {point['peak_gpu_process_gib']:.3f} | {point['valid_task_energy_count']}/150 |"
        )
    if len(complete) >= 2:
        fastest = complete.loc[complete["mean_task_latency_s"].idxmin()]
        report += [
            "",
            f"Among completed acquisitions, {fastest['label']} has the lowest mean task latency "
            f"({fastest['mean_task_latency_s']:.3f} s). Accuracy varies by task family; the overall score uses the fixed 100/30/20 composition.",
        ]
    if single_configurations["complete"].any():
        report += [
            "",
            "The supplementary `single-turn-100-summary.csv` compares the exact frozen 100 single-turn IDs. "
            "A completed family can be reported even when its parent 150-task acquisition was interrupted; "
            "the parent-completion flag remains visible. These results are not pooled with the primary 150-task frontier.",
        ]
    diagnostic_file = folder / "diagnostics/provenance.json"
    if diagnostic_file.exists():
        diagnostic = json.loads(diagnostic_file.read_text())
        diagnostic_rows = []
        for entry in diagnostic["summaries"]:
            match = complete[
                (complete["config"] == entry["config"])
                & (complete["started_epoch"] == entry["started_epoch"])
            ]
            if match.empty or entry["diagnostic_errors"]:
                continue
            diagnostic_rows.append(
                {
                    "Configuration": match.iloc[0]["label"],
                    "Strict task success": 100 * entry["strict_successes"] / entry["tasks"],
                    "ENV-only goal success": 100
                    * entry["environment_goal_successes"]
                    / entry["tasks"],
                }
            )
        if diagnostic_rows:
            diagnostic_frame = pd.DataFrame(diagnostic_rows).set_index("Configuration")
            fig, ax = plt.subplots(figsize=(10, 5))
            diagnostic_frame.plot.bar(ax=ax, rot=20)
            ax.set(
                ylabel="Telecom cases (%)",
                ylim=(0, 105),
                title="Completion protocol and environment goals are separate measures",
            )
            save(fig, "telecom-strict-versus-environment")
            report += [
                "",
                "Telecom diagnostic (20 tasks per completed acquisition): recorded tool calls are replayed locally "
                "using the pinned official environment. The original strict scores are reproduced and retained. "
                "ENV-only checks bypass the termination gate and exclude ACTION/COMMUNICATE requirements; they are "
                "diagnostics, not replacement task-success scores. CPU replay is excluded from measured GPU energy.",
                "",
                "| Configuration | Strict success | ENV-only goal success |",
                "|---|---:|---:|",
            ]
            for label, row in diagnostic_frame.iterrows():
                report.append(
                    f"| {label} | {row['Strict task success']:.0f}% | {row['ENV-only goal success']:.0f}% |"
                )
    ptq = next((p for p in points if p["config"] == "rtx-gguf-lfm25-q4_0__think-on"), None)
    qad = next((p for p in points if p["config"] == "rtx-gguf-lfm25-qad-q4_0__think-on"), None)
    if (
        ptq is not None
        and qad is not None
        and config_counts[ptq["config"]] == config_counts[qad["config"]] == 1
    ):
        ptq_summary = summarize(ptq["rows"], expected, ptq["meta"])
        qad_summary = summarize(qad["rows"], expected, qad["meta"])
        if ptq_summary["complete"] and qad_summary["complete"]:
            ptq_ok = {r["task_id"] for r in ptq["rows"] if r["success"]}
            qad_ok = {r["task_id"] for r in qad["rows"] if r["success"]}
            report += [
                "",
                f"LFM QAD versus PTQ: {len(qad_ok)} versus {len(ptq_ok)} successes on the same 150 tasks "
                f"({qad_summary['accuracy_percent'] - ptq_summary['accuracy_percent']:+.1f} percentage points). "
                f"{len(qad_ok - ptq_ok)} tasks succeed only with QAD; {len(ptq_ok - qad_ok)} succeed only with PTQ. "
                "This compares published quantized artifacts. Their training data, teacher and training compute "
                "were not controlled locally, so this is not a controlled same-data QAT training experiment.",
            ]
    report += [
        "",
        "Sequence energy uses the cumulative counter from the first task to the last, including between-task "
        "recording and cache-reset gaps. It excludes load, warmup and CPU energy. Invalid individual task readings "
        "remain missing; this aggregate does not fill them in. `configuration-summary.csv` retains both boundaries.",
        "",
        "Overflow and all other model failures remain in accuracy. Family scores and failure counts are in the CSV/JSON "
        "outputs. Thinking settings, pinned checkpoints and measured source snapshots are in each archive.",
        "",
        "Model transfers overlap some tasks. The GPU starts with a 30-second warmup; temperature, clocks and power "
        "are logged. These are single acquisitions without independent repeats, randomized order or a demonstrated "
        "thermal steady state. Treat the four-objective frontier as descriptive of this workload and booking.",
        "",
        "M4 PSTR energy and system-memory footprint have different boundaries from GPU-device energy and GPU-process "
        "memory. Keep these scopes explicit in a unified report. See `LOCAL_BACKUP_RECEIPTS.json` and `analysis.json` "
        "for archive verification and analysis provenance.",
        "",
    ]
    (folder / "FINDINGS.md").write_text("\n".join(report))
    print(f"Analyzed {len(points)} acquisitions; {len(complete)} complete. Plots: {plots}")


if __name__ == "__main__":
    main()
