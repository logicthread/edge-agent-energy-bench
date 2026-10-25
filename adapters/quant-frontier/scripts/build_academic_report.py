"""Refresh data-driven LaTeX tables/figures and compile the academic slot report."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results/analysis/slot-20261016-1800"
REPORT = ROOT / "reports/quantization-energy-study"
ORDER = [
    "gemma3-1b",
    "gemma3-1b-qat",
    "smollm3-3b",
    "falcon3-3b",
    "granite4-micro",
    "phi4-mini",
    "qwen3-4b",
]
NAMES = {
    "gemma3-1b": "Gemma 3 original",
    "gemma3-1b-qat": "Gemma 3 vendor QAT",
    "smollm3-3b": "SmolLM3",
    "falcon3-3b": "Falcon3",
    "granite4-micro": "Granite 4 micro",
    "phi4-mini": "Phi 4 mini",
    "qwen3-4b": "Qwen3",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def escape(value):
    return str(value).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def tex_rows(name, rows):
    macro = {
        "nf4_changes.tex": "nfchangesrows",
        "all_main_metrics.tex": "allmainrows",
        "quiet_metrics.tex": "quietrows",
        "budget_choices.tex": "budgetrows",
        "model_revisions.tex": "revisionrows",
    }[name]
    (REPORT / "tables" / name).write_text(
        "\\newcommand{\\"
        + macro
        + "}{%\n"
        + "\n".join(" & ".join(row) + r" \\" for row in rows)
        + "\n}\n"
    )


def nondominated(frame, axes):
    values = frame[axes].to_numpy(dtype=float)
    result = []
    for x in values:
        result.append(not np.any(np.all(values <= x, axis=1) & np.any(values < x, axis=1)))
    return np.asarray(result)


def prepare_assets():
    for directory in ["figures", "tables", "data"]:
        (REPORT / directory).mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ANALYSIS / "analysis-manifest.json").read_text())
    for name, expected in manifest["input_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Analysis input changed: {name}")
    for name, expected in manifest["figure_sha256"].items():
        if digest(ANALYSIS / "figures" / name) != expected:
            raise ValueError(f"Analysis figure changed: {name}")
    data = pd.read_csv(ANALYSIS / "dataframes/configurations.csv")
    nsight = pd.read_csv(ANALYSIS / "dataframes/nsight.csv")
    assert len(data) == 17 and len(nsight) == 17
    assert data.quality_paired.all() and data.energy_isolated.all()
    assert nsight.nsys_complete.sum() == 17 and nsight.counters_complete.sum() == 10
    canonical = []
    for experiment, subdir in [("main", ""), ("quiet_fp8", "extra-fp8")]:
        path = ROOT / "results/remote/slot-20261016-1800/unpacked" / subdir / "points.json"
        table = pd.DataFrame(json.loads(path.read_text()))
        table["experiment"] = experiment
        canonical.append(table)
    joined = data.merge(
        pd.concat(canonical, ignore_index=True),
        on=["experiment", "configuration_id"],
        validate="one_to_one",
        suffixes=("_csv", "_canonical"),
    )
    assert len(joined) == 17
    for metric in [
        "ppl",
        "delta_ppl",
        "delta_nll",
        "task_acc_norm",
        "decode_j_per_token",
        "request_p50_s",
        "ttft_p50_s",
        "itl_p95_s",
        "peak_bytes",
    ]:
        if not np.allclose(
            joined[metric + "_csv"], joined[metric + "_canonical"], rtol=1e-10, atol=1e-12
        ):
            raise ValueError(f"DataFrame differs from canonical records: {metric}")
    for file in ["configurations.csv", "nsight.csv", "repeats.csv"]:
        shutil.copy2(ANALYSIS / "dataframes" / file, REPORT / "data" / file)
    shutil.copy2(ANALYSIS / "analysis-manifest.json", REPORT / "data/analysis-manifest.json")
    shutil.copy2(ROOT / "artifacts/registry.lock.json", REPORT / "data/registry.lock.json")
    for svg in sorted((ANALYSIS / "figures").glob("*.svg")):
        destination = REPORT / "figures" / svg.name
        shutil.copy2(svg, destination)
        subprocess.run(
            [
                "rsvg-convert",
                "--format=pdf",
                "--output",
                str(destination.with_suffix(".pdf")),
                str(destination),
            ],
            check=True,
        )
    main = data.loc[data.experiment == "main"].copy()
    main["model_order"] = main.model_id.map({m: i for i, m in enumerate(ORDER)})
    main = main.sort_values(["model_order", "recipe"])
    nf4 = main.loc[main.recipe == "nf4"]
    tex_rows(
        "nf4_changes.tex",
        [
            [
                NAMES[r.model_id],
                f"{r.energy_change_pct:+.1f}",
                f"{r.latency_change_pct:+.1f}",
                f"{r.memory_change_pct:+.1f}",
                f"{r.delta_ppl:+.3f}",
            ]
            for _, r in nf4.iterrows()
        ],
    )
    tex_rows(
        "all_main_metrics.tex",
        [
            [
                NAMES[r.model_id],
                escape(r.recipe),
                f"{r.ppl:.3f}",
                f"{r.delta_ppl:+.3f}",
                f"{100 * r.task_acc_norm:.2f}",
                f"{r.decode_j_per_token:.3f}",
                f"{r.request_p50_ms:.1f}",
                f"{r.peak_gib:.2f}",
            ]
            for _, r in main.iterrows()
        ],
    )
    quiet = (
        data.loc[data.experiment == "quiet_fp8"]
        .set_index("recipe")
        .loc[["bf16", "nf4", "fp8_dynamic"]]
        .reset_index()
    )
    tex_rows(
        "quiet_metrics.tex",
        [
            [
                "Dynamic FP8" if r.recipe == "fp8_dynamic" else r.recipe.upper(),
                f"{r.ppl:.4f}",
                f"{r.delta_ppl:+.4f}",
                f"{100 * r.task_acc_norm:.2f}",
                f"{r.decode_j_per_token:.3f}",
                f"{r.request_p50_ms:.1f}",
                f"{r.peak_gib:.2f}",
            ]
            for _, r in quiet.iterrows()
        ],
    )
    choices = []
    for _group_id, group in main.groupby("group_id", sort=False):
        eligible = group.loc[group.delta_ppl <= 0.5].sort_values("decode_j_per_token")
        chosen = eligible.iloc[0]
        baseline = group.loc[(group.recipe == "bf16") & (group.lineage == "original")].iloc[0]
        choices.append(
            {
                "family": chosen.family,
                "recipe": chosen.recipe,
                "model_id": chosen.model_id,
                "decode_j_per_token": chosen.decode_j_per_token,
                "delta_ppl": chosen.delta_ppl,
                "energy_saving_pct": 100
                * (1 - chosen.decode_j_per_token / baseline.decode_j_per_token),
            }
        )
    choices = pd.DataFrame(choices)
    choices.to_csv(REPORT / "data/quality_budget_choices.csv", index=False)
    tex_rows(
        "budget_choices.tex",
        [
            [
                NAMES[r.family],
                r.recipe.upper(),
                f"{r.delta_ppl:+.3f}",
                f"{r.decode_j_per_token:.3f}",
                f"{r.energy_saving_pct:.1f}",
            ]
            for _, r in choices.iterrows()
        ],
    )
    registry = json.loads((ROOT / "artifacts/registry.lock.json").read_text())
    tex_rows(
        "model_revisions.tex",
        [
            [
                NAMES[model],
                r"\href{https://huggingface.co/"
                + registry["models"][model]["repo"]
                + "/tree/"
                + registry["models"][model]["revision"]
                + r"}{\nolinkurl{"
                + registry["models"][model]["repo"]
                + "}}",
                r"\texttt{" + registry["models"][model]["revision"][:12] + "}",
            ]
            for model in ORDER
        ],
    )
    decisions = []
    for _, group in data.groupby("group_id", sort=False):
        group = group.copy()
        group["proposal_2d_frontier"] = nondominated(group, ["delta_nll", "decode_j_per_token"])
        computed_3d = nondominated(group, ["delta_nll", "decode_j_per_token", "request_p50_s"])
        if not np.array_equal(computed_3d, group.frontier_member.to_numpy()):
            raise ValueError("Stored frontier differs from recomputed frontier")
        group["recomputed_3d_frontier"] = computed_3d
        decisions.append(group)
    frontiers = pd.concat(decisions, ignore_index=True)
    frontiers.to_csv(REPORT / "data/frontier_membership.csv", index=False)
    plot_publication_figures(frontiers, nsight)
    plot_quality_energy(frontiers)
    return {
        "configurations": len(data),
        "main": len(main),
        "quiet": len(quiet),
        "systems_complete": int(nsight.nsys_complete.sum()),
        "compute_complete": int(nsight.counters_complete.sum()),
        "verified_analysis_inputs": len(manifest["input_sha256"]),
        "verified_analysis_figures": len(manifest["figure_sha256"]),
        "recomputed_frontier_groups": len(decisions),
    }


def plot_publication_figures(data, nsight):
    """Use compact layouts and short labels so text remains readable in A4 print."""
    short = {
        "gemma3-1b": "Gemma",
        "gemma3-1b-qat": "Gemma QAT",
        "smollm3-3b": "SmolLM3",
        "falcon3-3b": "Falcon3",
        "granite4-micro": "Granite",
        "phi4-mini": "Phi",
        "qwen3-4b": "Qwen",
    }
    colors = {"bf16": "#3565A8", "nf4": "#D8832E", "fp8_dynamic": "#25857A"}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    main = data.loc[data.experiment == "main"].copy()
    main["order"] = main.model_id.map({m: i for i, m in enumerate(ORDER)})
    main = main.sort_values(["order", "recipe"])
    nf4 = main.loc[main.recipe == "nf4"]
    quiet = (
        data.loc[data.experiment == "quiet_fp8"]
        .set_index("recipe")
        .loc[["bf16", "nf4", "fp8_dynamic"]]
        .reset_index()
    )

    def save(fig, name):
        fig.savefig(REPORT / "figures" / (name + ".pdf"), bbox_inches="tight")
        fig.savefig(REPORT / "figures" / (name + ".png"), dpi=220, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), layout="constrained")
    for ax, metric, title in zip(
        axes.flat,
        ["energy_change_pct", "latency_change_pct", "memory_change_pct", "ppl_change_pct"],
        ["Decode energy", "Request p50", "Peak allocator memory", "Relative perplexity"],
        strict=True,
    ):
        values = nf4[metric]
        bars = ax.barh(
            nf4.model_id.map(short),
            values,
            color=["#25857A" if v < 0 else "#D8832E" for v in values],
        )
        ax.bar_label(bars, labels=[f"{v:+.1f}" for v in values], padding=3, fontsize=8.5)
        ax.axvline(0, color="#64748B", lw=0.7)
        ax.invert_yaxis()
        ax.margins(x=0.25)
        ax.set_title(title)
        ax.set_xlabel("Change vs own bf16 (%)")
    save(fig, "01_nf4_tradeoffs")

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.2), sharey=True, layout="constrained")
    y = np.arange(len(nf4))
    bars = axes[0].barh(y, nf4.delta_ppl, color=colors["nf4"])
    axes[0].bar_label(bars, fmt="%.3f", padding=3, fontsize=8.5)
    axes[0].axvline(0.5, color="#B91C1C", ls="--", lw=1)
    axes[0].set_yticks(y, nf4.model_id.map(short))
    axes[0].invert_yaxis()
    axes[0].margins(x=0.25)
    axes[0].set_xlabel(r"$\Delta$PPL vs original family bf16")
    axes[0].set_title("Perplexity loss")
    axes[1].errorbar(
        nf4.accuracy_delta_pp,
        y,
        xerr=np.vstack(
            [
                nf4.accuracy_delta_pp - nf4.accuracy_ci_low_pp,
                nf4.accuracy_ci_high_pp - nf4.accuracy_delta_pp,
            ]
        ),
        fmt="o",
        color=colors["nf4"],
        capsize=3,
    )
    axes[1].axvline(0, color="#64748B", ls="--", lw=1)
    axes[1].grid(axis="x", alpha=0.2)
    axes[1].set_xlabel("ARC change (percentage points)\nPaired 95% bootstrap interval")
    axes[1].set_title("Task accuracy difference")
    save(fig, "02_quality_and_accuracy")

    families = [m for m in ORDER if m != "gemma3-1b-qat"]
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 6.2), layout="constrained")
    for ax, family in zip(axes.flat, families, strict=True):
        table = main.loc[main.family == family]
        for _, r in table.iterrows():
            vendor = r.lineage == "vendor_qat"
            label = ("QAT " if vendor else "") + r.recipe
            ax.scatter(
                r.request_p50_ms,
                r.decode_j_per_token,
                s=55,
                c=colors[r.recipe],
                marker="s" if vendor else "o",
                edgecolors="#111827" if r.frontier_member else "#CBD5E1",
                linewidth=1.5,
                alpha=1 if r.frontier_member else 0.55,
            )
            ax.annotate(
                label + f"\nΔPPL {r.delta_ppl:+.2f}",
                (r.request_p50_ms, r.decode_j_per_token),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=8,
            )
        ax.set_title(short[family])
        ax.set_xlabel("Request p50 (ms)")
        ax.set_ylabel("Decode J/token")
        ax.margins(x=0.55, y=0.6)
        ax.grid(alpha=0.2)
    save(fig, "03_pareto_projections")

    gemma = main.loc[main.family == "gemma3-1b"]
    glabels = [
        ("QAT" if r.lineage == "vendor_qat" else "Original") + "\n" + r.recipe
        for _, r in gemma.iterrows()
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4), layout="constrained")
    for ax, metric, title in zip(
        axes.flat,
        ["ppl", "task_acc_norm", "decode_j_per_token", "request_p50_ms"],
        ["WikiText perplexity", "ARC acc_norm (%)", "Decode energy (J/token)", "Request p50 (ms)"],
        strict=True,
    ):
        values = gemma[metric] * (100 if metric == "task_acc_norm" else 1)
        bars = ax.bar(glabels, values, color=[colors[r] for r in gemma.recipe])
        ax.set_title(title)
        ax.margins(y=0.3)
        if metric == "decode_j_per_token":
            ax.errorbar(
                np.arange(len(gemma)),
                values,
                yerr=np.vstack([values - gemma.energy_ci_low, gemma.energy_ci_high - values]),
                fmt="none",
                color="#111827",
                capsize=3,
            )
            for i, (_, r) in enumerate(gemma.iterrows()):
                ax.text(
                    i,
                    r.energy_ci_high + 0.035,
                    f"{r.decode_j_per_token:.2f}",
                    ha="center",
                    fontsize=8.5,
                )
        else:
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8.5)
        ax.grid(axis="y", alpha=0.2)
    save(fig, "04_gemma_ptq_vendor_qat")

    quiet_nsight = nsight.loc[nsight.experiment == "quiet_fp8"].set_index("recipe")
    quiet["dram_gb"] = [
        quiet_nsight.loc[r, "decode_dram_bytes_per_token"] / 1e9 for r in quiet.recipe
    ]
    fig, axes = plt.subplots(2, 3, figsize=(8.1, 5.2), layout="constrained")
    for ax, metric, title in zip(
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
            "ΔPPL vs bf16",
            "ARC acc_norm (%)",
            "Decode J/token",
            "Request p50 (ms)",
            "Peak allocator (GiB)",
            "DRAM GB / decode step",
        ],
        strict=True,
    ):
        values = quiet[metric] * (100 if metric == "task_acc_norm" else 1)
        bars = ax.bar(["bf16", "NF4", "FP8"], values, color=[colors[r] for r in quiet.recipe])
        ax.set_title(title)
        ax.margins(y=0.25)
        ax.bar_label(
            bars,
            fmt="%.3f" if metric in {"delta_ppl", "decode_j_per_token"} else "%.2f",
            padding=3,
            fontsize=8.5,
        )
        ax.grid(axis="y", alpha=0.2)
    save(fig, "05_smollm3_three_formats")

    originals = main.loc[main.lineage == "original"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True, layout="constrained")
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
                .loc[families, metric]
            )
            bars = ax.barh(
                np.arange(len(vals)) + offset, vals, height=0.32, color=colors[recipe], label=recipe
            )
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        ax.set_yticks(np.arange(len(families)), [short[x] for x in families])
        ax.set_title(title)
        ax.set_xlabel("Milliseconds")
        ax.margins(x=0.25)
        ax.legend(fontsize=8)
    axes[0].invert_yaxis()
    save(fig, "06_prefill_decode_latency")

    fig, axes = plt.subplots(1, 3, figsize=(7.8, 3.5), layout="constrained")
    for ax, (experiment, model) in zip(
        axes,
        [("main", "gemma3-1b"), ("main", "gemma3-1b-qat"), ("quiet_fp8", "smollm3-3b")],
        strict=True,
    ):
        table = nsight.loc[(nsight.experiment == experiment) & (nsight.model_id == model)].copy()
        table["order"] = table.recipe.map({"bf16": 0, "nf4": 1, "fp8_dynamic": 2})
        table = table.sort_values("order")
        labels = ["FP8" if r == "fp8_dynamic" else r for r in table.recipe]
        read = table.decode_dram_read_bytes / 1e9
        write = table.decode_dram_write_bytes / 1e9
        ax.bar(labels, read, color="#3565A8")
        ax.bar(labels, write, bottom=read, color="#D8832E")
        for i, total in enumerate(read + write):
            ax.text(i, total, f"{total:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_title(short[model])
        ax.set_ylabel("GB / first decode token")
        ax.set_ylim(0, (read + write).max() * 1.25)
        ax.grid(axis="y", alpha=0.2)
    save(fig, "07_nsight_dram_traffic")

    repeats = pd.read_csv(ANALYSIS / "dataframes/repeats.csv")
    all_rows = pd.concat([main, quiet], ignore_index=True)
    rowlabels = [
        short[r.model_id]
        + " / "
        + ("FP8" if r.recipe == "fp8_dynamic" else r.recipe)
        + (" [quiet]" if r.experiment == "quiet_fp8" else "")
        for _, r in all_rows.iterrows()
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 6.5), sharey=True, layout="constrained")
    for ax, metric, title in zip(
        axes,
        ["decode_j_per_token", "request_s"],
        ["Decode J/token", "Request latency (ms)"],
        strict=True,
    ):
        for i, (_, r) in enumerate(all_rows.iterrows()):
            vals = repeats.loc[
                (repeats.experiment == r.experiment)
                & (repeats.configuration_id == r.configuration_id),
                metric,
            ].to_numpy()
            if metric == "request_s":
                vals = vals * 1000
            ax.scatter(vals, i + np.linspace(-0.10, 0.10, len(vals)), s=20, color=colors[r.recipe])
            ax.plot([vals.min(), vals.max()], [i, i], color=colors[r.recipe], alpha=0.5)
        ax.set_title(title)
        ax.set_yticks(np.arange(len(all_rows)), rowlabels)
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    save(fig, "08_repeat_variability")

    ordered = all_rows[["experiment", "configuration_id"]].merge(
        nsight, on=["experiment", "configuration_id"], validate="one_to_one"
    )
    matrix = np.column_stack(
        [ordered.nsys_complete.astype(int), ordered.counters_complete.astype(int)]
    )
    fig, ax = plt.subplots(figsize=(7, 6.2), layout="constrained")
    from matplotlib.colors import ListedColormap

    ax.imshow(matrix, cmap=ListedColormap(["#F9DECF", "#CBE5DB"]), vmin=0, vmax=1, aspect="auto")
    ax.set_xticks([0, 1], ["Systems: 17/17", "Compute: 10/17"])
    ax.set_yticks(np.arange(len(rowlabels)), rowlabels)
    ax.tick_params(length=0)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(
                j, i, "Complete" if value else "Timed out", ha="center", va="center", fontsize=9
            )
    ax.spines[["left", "bottom"]].set_visible(False)
    save(fig, "09_profiler_coverage")


def plot_quality_energy(data):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    main = data.loc[data.experiment == "main"]
    families = [x for x in ORDER if x != "gemma3-1b-qat"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5), layout="constrained")
    colors = {"bf16": "#3565A8", "nf4": "#D8832E"}
    for ax, family in zip(axes.flat, families, strict=True):
        group = main.loc[main.family == family]
        ax.axvline(0.5, color="#B91C1C", ls="--", lw=1)
        for _, row in group.iterrows():
            vendor = row.lineage == "vendor_qat"
            label = ("QAT " if vendor else "") + row.recipe
            ax.scatter(
                row.delta_ppl,
                row.decode_j_per_token,
                s=80,
                marker="s" if vendor else "o",
                color=colors[row.recipe],
                edgecolors="#111827" if row.proposal_2d_frontier else "#CBD5E1",
                linewidth=2,
                alpha=1 if row.proposal_2d_frontier else 0.55,
            )
            ax.annotate(
                label,
                (row.delta_ppl, row.decode_j_per_token),
                xytext=(5, 6),
                textcoords="offset points",
                fontsize=9,
            )
        ax.set_title("Gemma 3 family" if family == "gemma3-1b" else NAMES[family], fontsize=12)
        ax.set_xlabel(r"$\Delta$PPL vs original bf16")
        ax.set_ylabel("Decode GPU J/token")
        ax.margins(x=0.30, y=0.40)
        ax.grid(alpha=0.2)
    fig.savefig(REPORT / "figures/10_quality_energy_frontiers.pdf", bbox_inches="tight")
    fig.savefig(REPORT / "figures/10_quality_energy_frontiers.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    checks = prepare_assets()
    result = subprocess.run(
        [
            "latexmk",
            "-pdf",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-file-line-error",
            "report.tex",
        ],
        cwd=REPORT,
        capture_output=True,
        text=True,
    )
    (REPORT / "build.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        print((result.stdout + result.stderr)[-6000:])
        raise SystemExit(result.returncode)
    artifact = REPORT / "report.pdf"
    checks.update(
        {
            "pdf_sha256": digest(artifact),
            "pdf_bytes": artifact.stat().st_size,
            "report_tex_sha256": digest(REPORT / "report.tex"),
            "builder_sha256": digest(Path(__file__)),
            "source_data_sha256": {p.name: digest(p) for p in sorted((REPORT / "data").glob("*"))},
            "figure_sha256": {
                p.name: digest(p) for p in sorted((REPORT / "figures").glob("*.pdf"))
            },
        }
    )
    (REPORT / "build-manifest.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps({"pdf": str(artifact), "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
