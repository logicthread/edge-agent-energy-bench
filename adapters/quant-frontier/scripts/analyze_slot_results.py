"""Load canonical slot results into pandas and create reproducible research figures.

Usage: .venv/bin/python scripts/analyze_slot_results.py
Historical attempts and per-model copies are excluded from the 17 canonical rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

MODEL_ORDER = [
    "gemma3-1b",
    "gemma3-1b-qat",
    "smollm3-3b",
    "falcon3-3b",
    "granite4-micro",
    "phi4-mini",
    "qwen3-4b",
]
LABELS = {
    "gemma3-1b": "Gemma 3 1B original",
    "gemma3-1b-qat": "Gemma 3 1B vendor QAT",
    "smollm3-3b": "SmolLM3 3B",
    "falcon3-3b": "Falcon3 3B",
    "granite4-micro": "Granite 4 micro",
    "phi4-mini": "Phi 4 mini",
    "qwen3-4b": "Qwen3 4B",
}
COLORS = {"bf16": "#3565A8", "nf4": "#D8832E", "fp8_dynamic": "#25857A"}


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_frames(session):
    """Return raw and tidy DataFrames, with exact identity joins and numeric checks."""
    frames = {
        k: []
        for k in (
            "configurations",
            "raw_records",
            "repeats",
            "token_latencies",
            "arc_items",
            "arc_choices",
            "ppl_windows",
            "prefill_windows",
            "nsight",
            "kernels",
            "transfers",
            "phases",
            "historical_attempts",
        )
    }
    sources = []
    for experiment, directory in [("main", session), ("quiet_fp8", session / "extra-fp8")]:
        points = pd.json_normalize(json.loads((directory / "points.json").read_text()))
        rows = read_rows(directory / "results.jsonl")
        if any(r["status"] != "complete" for r in rows):
            raise ValueError("Canonical results contain incomplete rows")
        if len({r["configuration_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate canonical configuration IDs")
        raw = pd.json_normalize(rows)
        raw.insert(0, "experiment", experiment)
        frames["raw_records"].append(raw)
        metadata = []
        for row in rows:
            config = row["configuration"]
            identity = {
                "experiment": experiment,
                "task_id": row["task_id"],
                "configuration_id": row["configuration_id"],
                "model_id": config["model"]["id"],
                "recipe": config["recipe"]["id"],
            }
            metadata.append(
                {
                    "configuration_id": row["configuration_id"],
                    "task_id": row["task_id"],
                    "execution_mode": config["execution_mode"],
                    "source_digest": config["source_digest"],
                    "gpu_name": config["device"]["name"],
                    "gpu_uuid": config["device"]["uuid"],
                    "tokenizer_sha256": config["model"]["tokenizer_sha256"],
                    "data_sha256": config["data_sha256"],
                    "model_revision": config["model"]["revision"],
                    "scored_tokens": row["quality"]["ppl"]["scored_tokens"],
                    "arc_n": len(row["quality"]["arc"]["items"]),
                    "resident_weight_bytes": row["weights"][
                        "resident_weight_and_quant_metadata_bytes"
                    ],
                    "allocator_reserved_peak_bytes": row["memory"]["allocator_peak_reserved_bytes"],
                    "energy_isolated": row["energy_isolated"],
                }
            )
            point = points.loc[points.configuration_id == row["configuration_id"]]
            if len(point) != 1:
                raise ValueError("Raw result does not have exactly one aggregate")
            point = point.iloc[0]
            energy = sum(m["decode_energy"]["raw_j"] for m in row["measurements"])
            tokens = sum(m["decode_tokens"] for m in row["measurements"])
            if not all(m["decode_energy"]["valid"] for m in row["measurements"]):
                raise ValueError("Decode energy is unresolved")
            assert np.isclose(energy / tokens, point.decode_j_per_token, rtol=1e-10)
            assert np.isclose(
                np.median([m["request_s"] for m in row["measurements"]]), point.request_p50_s
            )
            ppl = row["quality"]["ppl"]
            assert sum(b["tokens"] for b in ppl["blocks"]) == ppl["scored_tokens"]
            assert np.isclose(np.exp(ppl["nll_sum"] / ppl["scored_tokens"]), point.ppl)
            arc = row["quality"]["arc"]["items"]
            assert np.isclose(np.mean([x["correct_norm"] for x in arc]), point.task_acc_norm)
            for measurement in row["measurements"]:
                scalar = {k: v for k, v in measurement.items() if k != "itl_s"}
                flat = pd.json_normalize([scalar]).iloc[0].to_dict()
                flat.update(identity)
                flat["decode_j_per_token"] = (
                    measurement["decode_energy"]["raw_j"] / measurement["decode_tokens"]
                )
                frames["repeats"].append(flat)
                frames["token_latencies"].extend(
                    [
                        identity
                        | {"repeat": measurement["repeat"], "decode_step": i + 1, "itl_s": value}
                        for i, value in enumerate(measurement["itl_s"])
                    ]
                )
            frames["prefill_windows"].append(
                identity | pd.json_normalize([row["amplified_prefill"]]).iloc[0].to_dict()
            )
            for item in arc:
                frames["arc_items"].append(
                    identity
                    | {
                        k: v
                        for k, v in item.items()
                        if k not in {"choice_log_likelihoods", "choice_token_counts"}
                    }
                )
                frames["arc_choices"].extend(
                    [
                        identity
                        | {
                            "item_id": item["id"],
                            "choice": i,
                            "log_likelihood": score,
                            "token_count": count,
                        }
                        for i, (score, count) in enumerate(
                            zip(
                                item["choice_log_likelihoods"],
                                item["choice_token_counts"],
                                strict=True,
                            )
                        )
                    ]
                )
            frames["ppl_windows"].extend(
                [identity | {"window": i, **b} for i, b in enumerate(ppl["blocks"])]
            )
        combined = points.merge(
            pd.DataFrame(metadata), on="configuration_id", validate="one_to_one"
        )
        if len(combined) != len(rows):
            raise ValueError("Aggregate/raw result count mismatch")
        combined.insert(0, "experiment", experiment)
        combined["energy_ci_low"] = combined.decode_j_per_token_ci95.map(lambda x: x[0])
        combined["energy_ci_high"] = combined.decode_j_per_token_ci95.map(lambda x: x[1])
        combined["accuracy_delta_pp"] = combined["task_accuracy_delta.mean"] * 100
        combined["accuracy_ci_low_pp"] = combined["task_accuracy_delta.ci95"].map(
            lambda x: x[0] * 100
        )
        combined["accuracy_ci_high_pp"] = combined["task_accuracy_delta.ci95"].map(
            lambda x: x[1] * 100
        )
        frames["configurations"].append(combined)
        for name, file in [
            ("nsight", "nsight-summary.csv"),
            ("kernels", "nsight-kernels.csv"),
            ("transfers", "nsight-transfers.csv"),
            ("phases", "nsight-phases.csv"),
        ]:
            table = pd.read_csv(directory / file)
            table.insert(0, "experiment", experiment)
            frames[name].append(table)
            sources.append(directory / file)
        sources.extend([directory / "results.jsonl", directory / "points.json"])
    for path in sorted((session / "attempts").glob("*/results.jsonl")):
        sources.append(path)
        for row in read_rows(path):
            frames["historical_attempts"].append(
                {
                    "path": str(path.relative_to(session)),
                    "task_id": row.get("task_id"),
                    "configuration_id": row.get("configuration_id"),
                    "status": row.get("status"),
                    "excluded_reason": "preserved initial attempt; final canonical configurations used instead",
                }
            )
    for name, values in frames.items():
        frames[name] = (
            pd.concat(values, ignore_index=True)
            if values and isinstance(values[0], pd.DataFrame)
            else pd.DataFrame(values)
        )
    configs = frames["configurations"]
    keys = ["experiment", "model_id", "group_id"]
    baselines = configs.loc[
        configs.recipe == "bf16",
        keys
        + [
            "decode_j_per_token",
            "request_p50_s",
            "peak_bytes",
            "ppl",
            "resident_weight_bytes",
            "task_acc_norm",
        ],
    ]
    baselines = baselines.rename(
        columns={c: "baseline_" + c for c in baselines.columns if c not in keys}
    )
    configs = configs.merge(baselines, on=keys, validate="many_to_one")
    if configs.filter(like="baseline_").isna().any().any():
        raise ValueError("A configuration lacks its own checkpoint baseline")
    for metric, name in [
        ("decode_j_per_token", "energy"),
        ("request_p50_s", "latency"),
        ("peak_bytes", "memory"),
        ("ppl", "ppl"),
        ("resident_weight_bytes", "weight_storage"),
    ]:
        configs[name + "_change_pct"] = (configs[metric] / configs["baseline_" + metric] - 1) * 100
    configs["own_checkpoint_delta_ppl"] = configs.ppl - configs.baseline_ppl
    configs["request_p50_ms"] = configs.request_p50_s * 1000
    configs["ttft_p50_ms"] = configs.ttft_p50_s * 1000
    configs["itl_p95_ms"] = configs.itl_p95_s * 1000
    configs["peak_gib"] = configs.peak_bytes / 2**30
    configs["resident_weight_gib"] = configs.resident_weight_bytes / 2**30
    configs["label"] = configs.model_id.map(LABELS)
    configs["within_0_5_ppl_budget"] = configs.delta_ppl <= 0.5
    frames["configurations"] = configs
    frames["nsight"] = configs.merge(
        frames["nsight"],
        on=["experiment", "configuration_id", "task_id"],
        validate="one_to_one",
        suffixes=("", "_profiler"),
    )
    if len(frames["nsight"]) != len(configs):
        raise ValueError("Nsight exact-identity join lost configurations")
    frames["paired_changes"] = configs.loc[configs.recipe != "bf16"].copy()
    return frames, sources


def save_figure(fig, name, output, title, caption):
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.98)
    fig.text(0.02, 0.015, textwrap.fill(caption, 145), fontsize=9, color="#475569", va="bottom")
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    for extension in ("png", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def ordered(table):
    return table.assign(
        _order=table.model_id.map({m: i for i, m in enumerate(MODEL_ORDER)})
    ).sort_values("_order")


def draw_plots(frames, output):
    configs = frames["configurations"]
    main = configs.loc[configs.experiment == "main"]
    nf4 = ordered(main.loc[main.recipe == "nf4"])
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "svg.fonttype": "none",
            "axes.axisbelow": True,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, column, title in zip(
        axes.flat,
        ["energy_change_pct", "latency_change_pct", "memory_change_pct", "ppl_change_pct"],
        [
            "Decode GPU energy change",
            "Median request latency change",
            "Peak allocator memory change",
            "Perplexity change",
        ],
        strict=True,
    ):
        vals = nf4[column].to_numpy()
        bars = ax.barh(nf4.label, vals, color=["#25857A" if x < 0 else "#D8832E" for x in vals])
        ax.bar_label(bars, labels=[f"{x:+.1f}%" for x in vals], padding=4, fontsize=9)
        ax.axvline(0, color="#64748B", lw=1)
        ax.invert_yaxis()
        ax.margins(x=0.25)
        ax.set_title(title)
        ax.set_xlabel("Change from the same checkpoint's bf16 (%)")
    save_figure(
        fig,
        "01_nf4_tradeoffs",
        output,
        "NF4 reduces memory, but does not improve every metric",
        "Main experiment only. Every row compares NF4 with its own checkpoint's bf16; QAT perplexity here uses the QAT bf16 checkpoint. Point estimates from three repeats; lower is better.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.7))
    bars = axes[0].barh(nf4.label, nf4.delta_ppl, color=COLORS["nf4"])
    axes[0].bar_label(bars, fmt="%.3f", padding=4)
    axes[0].axvline(0.5, color="#B91C1C", ls="--", label="Illustrative +0.5 budget")
    axes[0].set_xlabel("ΔPPL vs original family bf16")
    axes[0].set_title("Perplexity loss")
    axes[0].legend(fontsize=8)
    axes[0].margins(x=0.2)
    axes[1].errorbar(
        nf4.accuracy_delta_pp,
        np.arange(len(nf4)),
        xerr=np.vstack(
            [
                nf4.accuracy_delta_pp - nf4.accuracy_ci_low_pp,
                nf4.accuracy_ci_high_pp - nf4.accuracy_delta_pp,
            ]
        ),
        fmt="o",
        color=COLORS["nf4"],
        capsize=4,
    )
    axes[1].set_yticks(np.arange(len(nf4)), nf4.label)
    axes[1].axvline(0, color="#64748B", ls="--")
    axes[1].set_title("Paired ARC accuracy changes")
    axes[1].set_xlabel("acc_norm change (percentage points)\nPaired 95% bootstrap interval")
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)
    save_figure(
        fig,
        "02_quality_and_accuracy",
        output,
        "NF4 quality losses depend on the model",
        "Main experiment: both panels use the original family bf16 baseline, including vendor QAT. 32,768 WikiText tokens and 128 paired ARC items; intervals are descriptive and not adjusted for multiple comparisons.",
    )

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    families = [x for x in MODEL_ORDER if x != "gemma3-1b-qat"]
    for ax, family in zip(axes.flat, families, strict=True):
        members = main.loc[main.family == family]
        for _, r in members.iterrows():
            vendor = r.lineage == "vendor_qat"
            color = (
                "#8B5FA8"
                if vendor and r.recipe == "bf16"
                else "#BF527A"
                if vendor
                else COLORS[r.recipe]
            )
            ax.scatter(
                r.request_p50_ms,
                r.decode_j_per_token,
                c=color,
                marker="s" if vendor else "o",
                s=100,
                edgecolors="#111827" if r.frontier_member else "#CBD5E1",
                linewidth=2 if r.frontier_member else 1,
                alpha=1 if r.frontier_member else 0.6,
            )
            label = ("QAT " if vendor else "") + r.recipe + f"\nΔPPL {r.delta_ppl:+.2f}"
            ax.annotate(
                label,
                (r.request_p50_ms, r.decode_j_per_token),
                xytext=(6, 7),
                textcoords="offset points",
                fontsize=8,
            )
        ax.set_title("Gemma 3 1B family" if family == "gemma3-1b" else LABELS[family])
        ax.set_xlabel("Request p50 (ms) ↓")
        ax.set_ylabel("Decode J/token ↓")
        ax.margins(x=0.38, y=0.45)
        ax.grid(alpha=0.2)
    save_figure(
        fig,
        "03_pareto_projections",
        output,
        "Energy–latency projections of the per-family Pareto sets",
        "Dark outlines indicate stored 3-objective frontier membership (ΔNLL, energy, latency); faint points are dominated. Quality is annotated because a 2D projection can hide a quality tradeoff. Each panel has independent axes; no cross-family PPL ranking.",
    )

    gemma = main.loc[main.family == "gemma3-1b"].copy()
    gemma["order"] = gemma.model_id.map({"gemma3-1b": 0, "gemma3-1b-qat": 2}) + gemma.recipe.map(
        {"bf16": 0, "nf4": 1}
    )
    gemma = gemma.sort_values("order")
    glabels = [
        f"{'Vendor QAT' if r.lineage == 'vendor_qat' else 'Original'}\n{r.recipe}"
        for _, r in gemma.iterrows()
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col, title in zip(
        axes.flat,
        ["ppl", "task_acc_norm", "decode_j_per_token", "request_p50_ms"],
        [
            "WikiText perplexity ↓",
            "ARC acc_norm (%) ↑",
            "Decode GPU energy (J/token) ↓",
            "Median request latency (ms) ↓",
        ],
        strict=True,
    ):
        vals = gemma[col] * (100 if col == "task_acc_norm" else 1)
        bars = ax.bar(glabels, vals, color=[COLORS[r] for r in gemma.recipe], alpha=0.9)
        if col != "decode_j_per_token":
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_title(title)
        ax.margins(y=0.2)
        ax.grid(axis="y", alpha=0.2)
        if col == "decode_j_per_token":
            for i, (_, row) in enumerate(gemma.iterrows()):
                ax.text(
                    i,
                    row.energy_ci_high + 0.035,
                    f"{row.decode_j_per_token:.2f}",
                    ha="center",
                    va="bottom",
                )
            ax.errorbar(
                np.arange(len(gemma)),
                vals,
                yerr=np.vstack([vals - gemma.energy_ci_low, gemma.energy_ci_high - vals]),
                fmt="none",
                color="#111827",
                capsize=3,
            )
    save_figure(
        fig,
        "04_gemma_ptq_vendor_qat",
        output,
        "Gemma original and vendor QAT: measured deployment comparison",
        "Same tokenizer and evaluation items. Vendor checkpoint was trained for Q4_0, then tested here with NF4. This is a format-transfer pilot; identical continuation data/compute and native vendor Q4_0 kernels are not established. Energy bars show 95% repeat-bootstrap intervals (n=3).",
    )

    quiet = (
        configs.loc[configs.experiment == "quiet_fp8"]
        .set_index("recipe")
        .loc[["bf16", "nf4", "fp8_dynamic"]]
        .reset_index()
    )
    traffic = frames["nsight"].set_index(["experiment", "configuration_id"])
    quiet["dram_gb"] = [
        traffic.loc[("quiet_fp8", x), "decode_dram_bytes_per_token"] / 1e9
        for x in quiet.configuration_id
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, col, title in zip(
        axes.flat,
        [
            "delta_ppl",
            "task_acc_norm",
            "decode_j_per_token",
            "request_p50_ms",
            "peak_gib",
            "dram_gb",
        ],
        [
            "ΔPPL vs bf16 ↓",
            "ARC acc_norm (%) ↑",
            "Decode J/token ↓",
            "Request p50 (ms) ↓",
            "Peak allocator memory (GiB) ↓",
            "First decode-step DRAM (GB/token) ↓",
        ],
        strict=True,
    ):
        vals = quiet[col] * (100 if col == "task_acc_norm" else 1)
        bars = ax.bar(["bf16", "NF4", "FP8 dynamic"], vals, color=[COLORS[r] for r in quiet.recipe])
        ax.bar_label(
            bars, fmt="%.3f" if col in {"delta_ppl", "decode_j_per_token"} else "%.2f", padding=3
        )
        ax.margins(y=0.25)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.2)
    save_figure(
        fig,
        "05_smollm3_three_formats",
        output,
        "Quiet SmolLM3 comparison: quality, energy, latency and traffic",
        "Separate static-artifact experiment. FP8 is dominated by bf16 on ΔNLL, energy and latency; ARC is reported separately (128 items). Nsight counters cover one cached decode step; energy and latency come from unprofiled requests.",
    )

    originals = ordered(main.loc[main.lineage == "original"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.7))
    original_models = [m for m in MODEL_ORDER if m != "gemma3-1b-qat"]
    for ax, metric, title in zip(
        axes,
        ["ttft_p50_ms", "itl_p95_ms"],
        ["Time to first token, p50", "Inter-token latency, p95"],
        strict=True,
    ):
        for offset, recipe in [(-0.18, "bf16"), (0.18, "nf4")]:
            vals = (
                originals.loc[originals.recipe == recipe]
                .set_index("model_id")
                .loc[original_models, metric]
            )
            bars = ax.barh(
                np.arange(len(vals)) + offset, vals, height=0.32, color=COLORS[recipe], label=recipe
            )
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        ax.set_yticks(np.arange(len(original_models)), [LABELS[m] for m in original_models])
        ax.invert_yaxis()
        ax.set_xlabel("Milliseconds ↓")
        ax.set_title(title)
        ax.margins(x=0.2)
        ax.legend()
        ax.grid(axis="x", alpha=0.2)
    save_figure(
        fig,
        "06_prefill_decode_latency",
        output,
        "NF4 increases both first-token and inter-token latency here",
        "Main experiment, original checkpoints. Host token-ready synchronized timing; model loading and tokenization are outside the timed request. B1, context 512, 64 generated tokens; p95 ITL pools the measured decode steps across three requests.",
    )

    nsight = frames["nsight"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.5))
    selected = [("main", "gemma3-1b"), ("main", "gemma3-1b-qat"), ("quiet_fp8", "smollm3-3b")]
    for ax, (experiment, model) in zip(axes, selected, strict=True):
        table = nsight.loc[(nsight.experiment == experiment) & (nsight.model_id == model)].copy()
        table["order"] = table.recipe.map({"bf16": 0, "nf4": 1, "fp8_dynamic": 2})
        table = table.sort_values("order")
        assert (
            table.counters_complete.all() and table.counter_method.str.contains("app-range").all()
        )
        read = table.decode_dram_read_bytes / 1e9
        write = table.decode_dram_write_bytes / 1e9
        ax.bar(table.recipe, read, color="#3565A8", label="DRAM read")
        ax.bar(table.recipe, write, bottom=read, color="#D8832E", label="DRAM write")
        for i, total in enumerate(read + write):
            ax.text(i, total, f"{total:.3f}", ha="center", va="bottom")
        ax.set_title(LABELS[model], fontsize=11)
        ax.set_ylabel("GB per first cached decode token")
        ax.set_ylim(0, (read + write).max() * 1.22)
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=9)
    save_figure(
        fig,
        "07_nsight_dram_traffic",
        output,
        "Lower precision reduces DRAM traffic in matched app-range captures",
        "Read+write traffic for the first cached decode step, B1/C512. Gemma panels use main runs; Smol uses the quiet three-format run. Other captures are retained in tables. Traffic reduction does not establish speed or energy improvement; profiled byte/time rates are not production bandwidth.",
    )

    repeats = frames["repeats"].copy()
    ordered_configs = pd.concat(
        [ordered(main).sort_values(["_order", "recipe"]), quiet], ignore_index=True
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 10))
    for ax, metric, title in zip(
        axes,
        ["decode_j_per_token", "request_s"],
        ["Decode GPU energy (J/token)", "Request latency (ms)"],
        strict=True,
    ):
        for i, (_, r) in enumerate(ordered_configs.iterrows()):
            vals = repeats.loc[
                (repeats.experiment == r.experiment)
                & (repeats.configuration_id == r.configuration_id),
                metric,
            ].to_numpy()
            if metric == "request_s":
                vals = vals * 1000
            ax.scatter(
                vals,
                i + np.linspace(-0.12, 0.12, len(vals)),
                s=35,
                color=COLORS[r.recipe],
                zorder=3,
            )
            ax.plot([vals.min(), vals.max()], [i, i], color=COLORS[r.recipe], alpha=0.5)
        labels = [
            f"{LABELS[r.model_id]} / {r.recipe}"
            + (" [quiet]" if r.experiment == "quiet_fp8" else "")
            for _, r in ordered_configs.iterrows()
        ]
        ax.set_yticks(np.arange(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
        ax.set_xlabel("Individual request measurements; 3 repeats/configuration")
    save_figure(
        fig,
        "08_repeat_variability",
        output,
        "Every measured request: pilot repeat variability",
        "Each dot is one unprofiled request, not a new independent model/dataset evaluation. Lines show observed min–max, not confidence intervals. Three repeats are insufficient for definitive hardware rankings; quiet and streaming experiments remain separate.",
    )

    ordered_nsight = ordered_configs[["experiment", "configuration_id"]].merge(
        nsight, on=["experiment", "configuration_id"], validate="one_to_one"
    )
    matrix = np.column_stack(
        [ordered_nsight.nsys_complete.astype(int), ordered_nsight.counters_complete.astype(int)]
    )
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(matrix, cmap=ListedColormap(["#F9DECF", "#CBE5DB"]), vmin=0, vmax=1, aspect="auto")
    ax.set_xticks([0, 1], ["Nsight Systems\n17/17 traces", "Nsight Compute\n10/17 counters"])
    ax.set_yticks(
        np.arange(len(ordered_nsight)),
        [
            f"{r.label} / {r.recipe}" + (" [quiet]" if r.experiment == "quiet_fp8" else "")
            for _, r in ordered_nsight.iterrows()
        ],
    )
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(
                j, i, "Complete" if value else "Timed out", ha="center", va="center", fontsize=9
            )
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    save_figure(
        fig,
        "09_profiler_coverage",
        output,
        "Profiler coverage and explicitly missing counters",
        "All 17 configurations have complete unprofiled accuracy, energy and latency results. Missing Compute counters are not zeros. Native captures, retry provenance and exact task/configuration joins are preserved; Falcon bf16 used range replay, other successful counters used app-range.",
    )


def write_insights(frames, output):
    configs = frames["configurations"]
    nf4 = ordered(configs.loc[(configs.experiment == "main") & (configs.recipe == "nf4")])
    quiet = configs.loc[configs.experiment == "quiet_fp8"].set_index("recipe")
    fp8 = quiet.loc["fp8_dynamic"]
    small_nf4 = quiet.loc["nf4"]
    eligible = nf4.loc[
        (nf4.lineage == "original") & (nf4.model_id != "gemma3-1b") & (nf4.delta_ppl <= 0.5)
    ]
    unresolved = int((~frames["repeats"]["prefill_energy.valid"].astype(bool)).sum())
    table = [
        "| Checkpoint | Energy change | Request latency change | Peak memory change | ΔPPL vs original bf16 |",
        "|---|---:|---:|---:|---:|",
    ]
    table.extend(
        f"| {r.label} | {r.energy_change_pct:+.1f}% | {r.latency_change_pct:+.1f}% | {r.memory_change_pct:+.1f}% | {r.delta_ppl:+.3f} |"
        for _, r in nf4.iterrows()
    )
    text = f"""# DataFrame analysis and insights

## Data included

Loaded {len(configs)} canonical configurations, {len(frames["repeats"])} request repeats, {len(frames["token_latencies"])} token latencies, {len(frames["arc_items"])} ARC item results, {len(frames["arc_choices"])} answer-choice scores and {len(frames["ppl_windows"])} corpus windows into pandas DataFrames. All 17 Nsight reports join by experiment, configuration ID **and** task ID. Historical attempts are exported separately and excluded from final comparisons; nested per-model result copies are not counted twice.

The main experiment overlapped later model transfers; quiet_fp8 used static artifacts and a different source version. They stay separate in every normalization and Pareto comparison. Quality and latency/energy aggregates were checked against the original raw records. Every configuration is B1/C512/64 output tokens; quality uses 32,768 corpus tokens and 128 fixed ARC-Easy items.

## Main findings

1. **NF4 saves memory but increases latency for every checkpoint tested.** Peak allocator memory changes range from {nf4.memory_change_pct.min():.1f}% to {nf4.memory_change_pct.max():.1f}%; median request latency increases range from {nf4.latency_change_pct.min():.1f}% to {nf4.latency_change_pct.max():.1f}%.
2. **Energy improvements depend on the model.** {int((nf4.energy_change_pct < 0).sum())}/7 checkpoints use less decode energy with NF4. Gemma original, Gemma vendor QAT and Granite consume more. Lower precision and smaller memory traffic do not automatically improve energy or latency.
3. **A quality budget changes the choice.** With the illustrative +0.5 ΔPPL budget, {", ".join(eligible.label)} is the only original proposal checkpoint whose NF4 point qualifies. An unconstrained Pareto point need not satisfy this budget. Compare ΔPPL only against the same family's baseline; do not rank different-tokenizer families by absolute PPL.
4. **Quiet SmolLM3 FP8 preserves perplexity closely but is dominated by bf16 on the recorded three objectives (ΔNLL, decode energy and request latency).** FP8 ΔPPL is {fp8.delta_ppl:+.4f}, decode energy changes {fp8.energy_change_pct:+.1f}% and latency {fp8.latency_change_pct:+.1f}%. NF4 changes energy {small_nf4.energy_change_pct:+.1f}% and latency {small_nf4.latency_change_pct:+.1f}%, with ΔPPL {small_nf4.delta_ppl:+.4f}. ARC accuracy is reported separately rather than added as a fourth frontier objective.
5. **Vendor QAT is a deployment comparison, not a controlled same-data training result.** Original Gemma bf16 PPL is {configs.loc[(configs.experiment == "main") & (configs.model_id == "gemma3-1b") & (configs.recipe == "bf16"), "ppl"].iloc[0]:.3f}; vendor QAT bf16 PPL is {configs.loc[(configs.experiment == "main") & (configs.model_id == "gemma3-1b-qat") & (configs.recipe == "bf16"), "ppl"].iloc[0]:.3f}. The supplied vendor weights were Q4_0-trained; applying NF4 studies transfer to a different quantization format. Identical continuation data/compute are unverified.

{chr(10).join(table)}

Energy, latency and memory percentages above use each checkpoint's own bf16. The ΔPPL column uses the original family bf16, including QAT. The overview figure's relative PPL panel instead uses each checkpoint's own bf16, explicitly labeled there.

## Accuracy metrics and uncertainty

WikiText PPL/ΔPPL and paired ARC accuracy are computable and complementary: one measures language-model likelihood and the other a task outcome. Retain ΔNLL and relative PPL loss alongside absolute ΔPPL because the same +0.5 PPL threshold has different meaning at different baseline PPL values. The CSV exports all of these fields.

The accuracy plot preserves the existing paired bootstrap intervals rather than treating baseline/quantized scores as independent samples. FP8's +1.5625 percentage-point ARC change represents only two extra answers out of 128, so it is not evidence of general accuracy improvement. The reported intervals are descriptive, unadjusted for multiple comparisons, and apply to this fixed pilot subset. More tasks/items and held-out evaluation data are needed for broader conclusions; three energy repeats also limit uncertainty estimates.

## Measurement controls

- Nsight coverage: 17/17 Systems and 10/17 Compute captures. Seven main counter timeouts remain unavailable rather than becoming zeros.
- DRAM charts use matched app-range captures and only the first cached decode token. The Falcon range-replay capture is retained in the DataFrame but not mixed into matched app-range comparisons.
- Profiled times and derived byte/time rates are excluded from production latency/energy comparisons. Kernel activity sums and host NVTX spans are distinct quantities.
- {unresolved}/{len(frames["repeats"])} short per-request prefill energy windows are unresolved. Use the separately amplified, validity-checked prefill measurements; the analysis preserves invalid raw windows without interpreting zero counters as zero energy.
- NVML measures GPU-device energy without an external-meter calibration. Allocator peak memory is not a physical whole-process memory limit; sampled NVML peaks are retained separately.

## Files and reproduction

`figures/` contains nine PNG images at 200 DPI and nine SVG vector versions. `dataframes/` contains canonical configurations, normalized comparisons, raw flattened records, individual repeats/tokens, ARC items/choices, corpus windows, prefill windows, Nsight summaries/kernel/transfer/phase rows and historical-attempt records. JSON-valued CSV cells retain arrays as JSON. `analysis-manifest.json` records input hashes, versions, output counts and figure hashes.

### Figures

- [NF4 energy, latency, memory and quality tradeoffs](figures/01_nf4_tradeoffs.png)
- [Quality budgets and paired accuracy intervals](figures/02_quality_and_accuracy.png)
- [Per-family Pareto projections](figures/03_pareto_projections.png)
- [Gemma original and vendor QAT comparison](figures/04_gemma_ptq_vendor_qat.png)
- [SmolLM3 bf16, NF4 and FP8 comparison](figures/05_smollm3_three_formats.png)
- [Prefill and decode latency](figures/06_prefill_decode_latency.png)
- [Nsight DRAM traffic](figures/07_nsight_dram_traffic.png)
- [Individual-repeat variability](figures/08_repeat_variability.png)
- [Profiler coverage](figures/09_profiler_coverage.png)

Reproduce from the repository root:

```bash
.venv/bin/python scripts/analyze_slot_results.py
```

Only local saved results are read; original measurements and archives are unchanged. Analysis dependencies are listed in `requirements/analysis.txt`.
"""
    (output / "INSIGHTS.md").write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--session", type=Path, default=Path("results/remote/slot-20261016-1800/unpacked")
    )
    parser.add_argument("--output", type=Path, default=Path("results/analysis/slot-20261016-1800"))
    args = parser.parse_args()
    figures = args.output / "figures"
    tables = args.output / "dataframes"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    frames, sources = load_frames(args.session)
    for name, frame in frames.items():
        table = frame.copy()
        for col in table.select_dtypes(include=["object"], exclude=["str"]).columns:
            table[col] = table[col].map(
                lambda x: json.dumps(x) if isinstance(x, (dict, list)) else x
            )
        table.to_csv(tables / f"{name}.csv", index=False)
    draw_plots(frames, figures)
    write_insights(frames, args.output)
    manifest = {
        "session": str(args.session.resolve()),
        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "rows": {k: len(v) for k, v in frames.items()},
        "input_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "figure_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(figures.iterdir())
            if p.suffix in {".png", ".svg"}
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "Canonical main and quiet FP8 results; historical attempts separated; exact ID joins; original artifacts unchanged",
    }
    (args.output / "analysis-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "rows": manifest["rows"],
                "png_images": len(list(figures.glob("*.png"))),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
