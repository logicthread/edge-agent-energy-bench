"""Build a self-contained, measured-data session supplement without changing prior reports.

Example interim rehearsal:
  .venv/bin/python scripts/build_session_supplement.py --analysis PATH --output PATH --status interim
The final build requires --status final. Raw source hashes are checked when available;
--skip-raw-check supports rebuilding the packaged source from its included tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANALYSIS = ROOT / "results/analysis/slot-20261018-2200"
DEFAULT_OUTPUT = ROOT / "reports/quantization-energy-study/session-20261018"
MODELS = [
    "smollm3-3b",
    "falcon3-3b",
    "qwen3-4b",
    "phi4-mini",
    "granite4-micro",
    "gemma3-1b",
    "gemma3-1b-qat",
]
NAMES = {
    "smollm3-3b": "SmolLM3",
    "falcon3-3b": "Falcon3",
    "qwen3-4b": "Qwen3",
    "phi4-mini": "Phi 4 mini",
    "granite4-micro": "Granite 4 micro",
    "gemma3-1b": "Gemma 3 original",
    "gemma3-1b-qat": "Gemma 3 vendor QAT",
}
RECIPES = {"bf16": "BF16", "nf4": "NF4", "int8": "LLM.int8", "fp8_dynamic": "Dynamic FP8"}
COLORS = {"bf16": "#3565a8", "nf4": "#d8832e", "int8": "#8654a3", "fp8_dynamic": "#25857a"}


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tex(value):
    escapes = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(escapes.get(character, character) for character in str(value))


def number(value, digits=3, signed=False):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(value):
        return "--"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def load_analysis(directory, *, verify_raw=True):
    directory = Path(directory).resolve()
    summary = json.loads((directory / "analysis.json").read_text())
    manifest = json.loads((directory / "input-manifest.json").read_text())
    checked = []
    if verify_raw:
        for entry in manifest.get("inputs", []):
            path = Path(entry["path"])
            if not path.is_file() or sha256(path) != entry["sha256"]:
                raise ValueError(f"Raw analysis input missing or changed: {path}")
            checked.append(str(path))
    frames = {path.stem: pd.read_csv(path) for path in directory.glob("*.csv")}
    configs = frames.get("configurations", pd.DataFrame())
    if configs.empty:
        raise ValueError("No measured configurations; refusing an empty research report")
    if len(configs) != summary.get("configuration_acquisitions", summary["valid_configurations"]):
        raise ValueError("Configuration acquisition count differs from analysis manifest")
    repeats = frames.get("repeats", pd.DataFrame())
    if len(repeats) != int(configs.repeat_count.sum()):
        raise ValueError("Repeat table does not account for every configuration acquisition")
    if configs.acquisition_id.duplicated().any():
        raise ValueError("Acquisition IDs must identify distinct model loads")
    return frames, summary, manifest, checked


def idle_counter_observation(path):
    """Describe observed idle counter steps, without implying calibration."""
    data = json.loads(Path(path).read_text())
    samples = data.get("samples", [])
    changes = [
        float(current[0])
        for previous, current in zip(samples, samples[1:], strict=False)
        if current[1] != previous[1]
    ]
    if len(changes) < 2:
        return None
    return {
        "sha256": sha256(path),
        "updates": len(changes),
        "median_update_ms": float(np.median(np.diff(changes)) * 1000),
        "observation_s": float(samples[-1][0] - samples[0][0]),
        "interpretation": "idle observation only; not external calibration or an inference error bound",
    }


def request_reporting_frames(frames):
    """Use request energy in report views while preserving exact exported inputs."""
    preferred = {key: value.copy() for key, value in frames.items()}
    configs = preferred["configurations"]
    if "request_gpu_j_per_output_token" not in configs:
        raise ValueError(
            "Rerun analyze_next_session.py: generation-request energy exports are required"
        )
    for legacy, request in {
        "decode_j_per_token": "request_gpu_j_per_output_token",
        "energy_ci_low": "request_energy_ci_low",
        "energy_ci_high": "request_energy_ci_high",
        "frontier_eligible": "request_frontier_eligible",
        "frontier_member": "request_frontier_member",
    }.items():
        configs[legacy] = configs[request]
    for legacy, request in {
        "quality_budget_choices": "request_quality_budget_choices",
        "paired_recipe_changes": "request_paired_recipe_changes",
        "independent_load_summary": "request_independent_load_summary",
        "batch_scaling_performance_only": "request_batch_scaling",
    }.items():
        preferred[legacy] = preferred.get(request, pd.DataFrame()).copy()
    diagnostics = preferred.get("nsight", pd.DataFrame())
    if not diagnostics.empty:
        preferred["nsight"] = (
            diagnostics.assign(
                _recipe_order=diagnostics.recipe.map(
                    {"bf16": 0, "nf4": 1, "fp8_dynamic": 2, "int8": 3}
                ).fillna(99)
            )
            .sort_values(["model", "batch_size", "context_length", "_recipe_order"])
            .drop(columns="_recipe_order")
        )
    return preferred


def stage_reproduction(output):
    """Freeze final postprocessing and both measured source versions, without weights."""
    directory = output / "reproduction"
    paths = {
        f"scripts/{name}": ROOT / "scripts" / name
        for name in (
            "analyze_next_session.py",
            "build_session_supplement.py",
            "analyze_energy_windows.py",
            "report_nsight.py",
            "remote_next_session.py",
            "remote_followup.py",
            "profile_precision_followup.py",
            "profile_batch_followup.py",
            "validate_energy_windows.py",
            "finalize_session_export.py",
            "collect_next_session.py",
            "nsight_workload.py",
        )
    }
    paths["requirements/analysis.txt"] = ROOT / "requirements/analysis.txt"
    for name in ("slot-20261018-measured-code.tar.gz", "batch-quality-next.tar.gz"):
        paths[f"source-archives/{name}"] = ROOT / "dist" / name
    manifest = []
    for relative, source in paths.items():
        if not source.is_file():
            raise ValueError(f"Final reproduction source is missing: {source}")
        before = sha256(source)
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha256(target) != before or sha256(source) != before:
            raise ValueError(f"Reproduction source changed while being frozen: {source}")
        manifest.append(
            {
                "path": relative,
                "source": str(source),
                "bytes": target.stat().st_size,
                "sha256": before,
            }
        )
    (directory / "manifest.json").write_text(json.dumps({"files": manifest}, indent=2) + "\n")
    (directory / "README.md").write_text(
        "# Frozen measurement and analysis code\n\n"
        "`scripts/` contains the exact final postprocessing scripts. `source-archives/` preserves both code versions used by the measurement campaigns; `manifest.json` records source paths and SHA256 digests. These archives contain code, not model weights.\n\n"
        "The report itself rebuilds from its parent directory with `latexmk -pdf report.tex`, independently of this folder or raw data. To rerun analysis, create a separate workspace, extract `slot-20261018-measured-code.tar.gz` there, copy these final scripts into its `scripts/`, install the included analysis requirements and the archived project, and point `analyze_next_session.py --session` at the unchanged raw archive extraction. The original acquisition sources are frozen evidence; replacing them is unnecessary for postprocessing. The matched-batch archive is a distinct source version, not an interchangeable quality baseline. Raw measurements, model weights and credentials are not included here.\n"
    )
    return manifest


def nsight_kernel_observation(analysis, diagnostics):
    path = analysis / "nsight/nsight-kernels.csv"
    if diagnostics.empty or not path.is_file():
        return None
    kernels = pd.read_csv(path)
    observed = {}
    for batch in (1, 4):
        subset = diagnostics[
            (diagnostics.model == "smollm3-3b") & (diagnostics.batch_size == batch)
        ]
        if any(len(subset[subset.recipe == recipe]) != 1 for recipe in ("bf16", "nf4")):
            return None
        nf4 = subset[subset.recipe == "nf4"].iloc[0]
        bf16 = subset[subset.recipe == "bf16"].iloc[0]
        rows = kernels[kernels.task_id == nf4.task_id]
        gemv = rows[rows.kernel.str.contains("kgemm_4bit_inference_naive", regex=False)]
        dequant = rows[rows.kernel.str.contains("kDequantizeBlockwise<__nv_bfloat16", regex=False)]
        tensor_gemm = rows[
            rows.kernel.str.contains("tensorop_bf16", regex=False)
            & rows.kernel.str.contains("gemm", regex=False)
        ]
        observed[str(batch)] = {
            "source_digest": nf4.source_digest,
            "nf4_task_id": nf4.task_id,
            "bf16_task_id": bf16.task_id,
            "four_bit_inference_calls": int(gemv.instances.sum()),
            "bf16_dequant_calls": int(dequant.instances.sum()),
            "bf16_dequant_gpu_ms": float(dequant.gpu_total_ms.sum()),
            "bf16_tensorop_gemm_calls": int(tensor_gemm.instances.sum()),
            "nf4_kernel_gpu_ms": float(nf4.kernel_gpu_total_ms),
            "bf16_kernel_gpu_ms": float(bf16.kernel_gpu_total_ms),
        }
    return observed


def rows_table(headers, rows, alignment=None, *, size=r"\small"):
    if not rows:
        return r"\textit{No eligible measured rows in this snapshot.}"
    alignment = alignment or "l" + "r" * (len(headers) - 1)
    return "\n".join(
        [
            size,
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{longtable}{@{}" + alignment + r"@{}}",
            r"\toprule",
            " & ".join(headers) + r" \\",
            r"\midrule",
            *[" & ".join(str(cell) for cell in row) + r" \\" for row in rows],
            r"\bottomrule",
            r"\end{longtable}",
            r"\normalsize",
        ]
    )


def save_plot(fig, directory, name):
    fig.tight_layout()
    for extension in ("pdf", "png", "svg"):
        fig.savefig(
            directory / f"{name}.{extension}", dpi=220, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)
    return name


def make_figures(frames, output):
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 8,
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    configs = frames["configurations"]
    assets = {}
    matched = configs[configs.campaign.str.contains("batch-quality", regex=False)]
    performance = frames.get("batch_scaling_performance_only", pd.DataFrame())
    if not matched.empty or not performance.empty:
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.2))
        for column, model in enumerate(["smollm3-3b", "falcon3-3b"]):
            perf = (
                performance[performance.model_id == model]
                if not performance.empty
                else pd.DataFrame()
            )
            if not perf.empty and perf.campaign.str.contains("batch-quality", regex=False).any():
                perf = perf[perf.campaign.str.contains("batch-quality", regex=False)]
            for _, group in perf.groupby("performance_key") if not perf.empty else []:
                group = group.sort_values("batch_size")
                recipe = group.iloc[0].recipe
                axes[0, column].plot(
                    group.batch_size,
                    group.request_gpu_j_per_output_token,
                    "o-",
                    markersize=3,
                    label=RECIPES.get(recipe, recipe),
                    color=COLORS.get(recipe),
                )
            quality = (
                matched[
                    (matched.model_id == model)
                    & matched.quality_batch_matches_workload
                    & matched.quality_paired
                ]
                if not matched.empty
                else pd.DataFrame()
            )
            if not quality.empty:
                for (_source, _recipe), group in quality.groupby(["source_digest", "recipe"]):
                    group = group.sort_values("batch_size")
                    recipe = group.iloc[0].recipe
                    axes[1, column].plot(
                        group.batch_size,
                        group.delta_ppl,
                        "o-",
                        markersize=3,
                        color=COLORS.get(recipe),
                        label=RECIPES.get(recipe, recipe),
                    )
            else:
                axes[1, column].text(
                    0.5,
                    0.5,
                    "Matched-batch quality\nnot yet collected",
                    ha="center",
                    va="center",
                    transform=axes[1, column].transAxes,
                )
            axes[0, column].set_title(NAMES[model])
            axes[0, column].set_ylabel("Generation-request GPU J/output token")
            axes[1, column].set_ylabel("ΔPPL vs float at same batch")
            for axis in axes[:, column]:
                axis.set_xlabel("Batch size")
                axis.set_xticks([1, 4, 16])
                axis.grid(alpha=0.2)
        if axes[0, 0].get_legend_handles_labels()[0]:
            axes[0, 0].legend(fontsize=6, ncol=2)
        assets["batch"] = save_plot(fig, figures, "batch_performance_quality")
    changes = frames.get("paired_recipe_changes", pd.DataFrame())
    if not changes.empty:
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.8))
        for axis, counterbalanced in zip(axes, (False, True), strict=True):
            selected = changes[
                (changes.recipe == "nf4")
                & (changes.batch_size == 1)
                & changes.model_id.isin(["smollm3-3b", "falcon3-3b"])
            ]
            selected = selected[
                selected.campaign.str.contains("counterbalanced", regex=False) == counterbalanced
            ]
            if not counterbalanced:
                selected = selected[~selected.campaign.str.contains("batch-quality", regex=False)]
            selected = selected.sort_values(["model_id", "context_length", "phase"])
            if selected.empty:
                axis.text(
                    0.5,
                    0.5,
                    "No measured load pairs\nin this snapshot",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
            else:
                labels = []
                for row in selected.itertuples():
                    match = re.search(r"round[_-](\d+)", row.phase)
                    round_label = f" r{match.group(1)}" if match else ""
                    labels.append(
                        f"{NAMES.get(row.model_id, row.model_id)} C{row.context_length}{round_label}"
                        + (
                            f" [{row.source_digest[:6]}]"
                            if selected.source_digest.nunique() > 1
                            else ""
                        )
                    )
                positions = np.arange(len(selected))
                axis.errorbar(
                    selected.energy_change_pct,
                    positions,
                    xerr=[
                        np.maximum(
                            0, selected.energy_change_pct - selected.energy_change_ci_low_pct
                        ),
                        np.maximum(
                            0, selected.energy_change_ci_high_pct - selected.energy_change_pct
                        ),
                    ],
                    fmt="o",
                    markersize=3,
                    capsize=3,
                    color=COLORS["nf4"],
                )
                axis.set_yticks(positions, labels, fontsize=6.5)
                axis.invert_yaxis()
            axis.axvline(0, color="#64748b", ls="--", lw=0.8)
            axis.set_xlabel("NF4 energy change vs own float (%)")
            axis.set_title(
                "Context-specific pairs"
                if not counterbalanced
                else "Separate counterbalanced load pairs"
            )
            axis.grid(axis="x", alpha=0.2)
        assets["uncertainty"] = save_plot(fig, figures, "context_and_load_uncertainty")
    diagnostics = frames.get("nsight", pd.DataFrame())
    if not diagnostics.empty and "decode_dram_bytes_per_token" in diagnostics:
        fig, axes = plt.subplots(
            1, 3, figsize=(7.2, max(3.1, len(diagnostics) * 0.31)), sharey=True
        )
        labels = [
            NAMES.get(row.model, row.model)
            + " / "
            + RECIPES.get(row.recipe, row.recipe)
            + f" B{row.batch_size}/C{row.context_length}"
            for row in diagnostics.itertuples()
        ]
        positions = np.arange(len(diagnostics))
        for axis, field, factor, title in zip(
            axes,
            [
                "decode_dram_bytes_per_token",
                "kernel_gpu_total_ms",
                "unprofiled_request_gpu_j_per_output_token",
            ],
            [1e-9, 1, 1],
            [
                "First-step DRAM\nGB/token",
                "Cumulative kernels\nprofiled ms",
                "Unprofiled generation-request\nGPU J/output token",
            ],
            strict=True,
        ):
            values = pd.to_numeric(diagnostics[field], errors="coerce") * factor
            valid = values.notna()
            axis.barh(
                positions[valid],
                values[valid],
                color=[
                    COLORS.get(recipe, "#64748b") for recipe in diagnostics.loc[valid, "recipe"]
                ],
            )
            for position in positions[~valid]:
                axis.text(
                    0.02,
                    position,
                    "not collected",
                    transform=axis.get_yaxis_transform(),
                    va="center",
                    fontsize=6,
                )
            axis.set_yticks(positions, labels, fontsize=6.5)
            axis.set_ylim(len(diagnostics) - 0.5, -0.5)
            axis.set_xlim(left=0)
            axis.set_title(title)
            axis.grid(axis="x", alpha=0.2)
        assets["nsight"] = save_plot(fig, figures, "nsight_traffic_kernel_energy")
    return assets


def figure(name, caption, *, height="0.48"):
    if name is None:
        return r"\begin{quote}\textit{This evidence is not present in the current measured snapshot. No result is inferred.}\end{quote}"
    return (
        r"\begin{center}\includegraphics[width=\linewidth,height="
        + height
        + r"\textheight,keepaspectratio]{figures/"
        + name
        + r".pdf}\captionof{figure}{"
        + caption
        + r"}\end{center}"
    )


def report_text(frames, summary, assets, status):
    configs = frames["configurations"]
    primary = configs[
        (configs.campaign == "primary")
        & (configs.batch_size == 1)
        & (configs.context_length == 512)
    ].copy()
    primary["_model_order"] = primary.model_id.map(
        {model: index for index, model in enumerate(MODELS)}
    ).fillna(99)
    primary["_recipe_order"] = primary.recipe.map(
        {"bf16": 0, "nf4": 1, "int8": 2, "fp8_dynamic": 3}
    ).fillna(99)
    primary = primary.sort_values(["_model_order", "_recipe_order"])
    acquisition_count = len(configs)
    condition_count = len(
        configs[["model_id", "recipe", "batch_size", "context_length"]].drop_duplicates()
    )
    requests = int(configs.repeat_count.sum())
    source_count = configs.source_digest.nunique()
    frontier_count = int(configs.frontier_eligible.sum())
    coverage = frames.get("planned_coverage", pd.DataFrame())
    missing = (
        coverage[coverage.status == "not_observed_in_results"]
        if not coverage.empty
        else pd.DataFrame()
    )
    coverage_text = ""
    if not missing.empty:
        listed = "; ".join(
            f"{NAMES.get(model, model)}: {', '.join(RECIPES.get(recipe, recipe) for recipe in group.recipe)}"
            for model, group in missing.groupby("model_id")
        )
        coverage_text = (
            f"{len(missing)} planned candidates have no recorded result and are not counted as measured failures. "
            f"The long-context admission deadline left these unstarted: {listed}. "
            "Thus the observed acquisition count is not a claim that every planned candidate completed."
        )
    cohort_rows = []
    for campaign, group in configs.groupby("campaign", sort=True):
        cohort_rows.append(
            [
                tex(campaign.replace("campaigns/", "")),
                len(group),
                group.configuration_id.nunique(),
                int(group.repeat_count.sum()),
                int(group.frontier_eligible.sum()),
            ]
        )
    strata = (
        configs.groupby(
            ["campaign", "source_digest", "protocol_digest", "quality_evaluation_batch_size"],
            dropna=False,
        )
        .agg(
            acquisitions=("acquisition_id", "size"), configurations=("configuration_id", "nunique")
        )
        .reset_index()
    )
    source_rows = (
        [
            [
                tex(row.campaign.replace("campaigns/", "")),
                r"\texttt{" + tex(row.source_digest[:12]) + "}",
                r"\texttt{" + tex(row.protocol_digest[:8]) + "}",
                number(row.quality_evaluation_batch_size, 0),
                row.acquisitions,
                row.configurations,
            ]
            for row in strata.itertuples()
        ]
        if not strata.empty
        else []
    )
    table_rows = []
    previous_model = None
    for row in primary.itertuples():
        model = NAMES.get(row.model_id, row.model_id) if row.model_id != previous_model else ""
        previous_model = row.model_id
        ci = f"[{number(row.energy_ci_low)}, {number(row.energy_ci_high)}]"
        table_rows.append(
            [
                tex(model),
                tex(RECIPES.get(row.recipe, row.recipe)),
                number(row.delta_ppl, 3, True),
                number(100 * row.task_acc_norm, 2),
                number(row.decode_j_per_token),
                ci,
                number(row.request_p50_ms, 1),
                number(row.peak_gib, 2),
            ]
        )
    matched = configs[configs.campaign.str.contains("batch-quality", regex=False)]
    matched_count = int(matched.quality_batch_matches_workload.sum()) if not matched.empty else 0
    memory_text = ""
    memory_choices = frames.get("observed-memory-feasible-choices", pd.DataFrame())
    if not memory_choices.empty:
        illustrative = memory_choices[
            (memory_choices.family == "smollm3-3b")
            & (memory_choices.batch_size == 16)
            & (memory_choices.max_delta_ppl == 0.5)
            & (memory_choices.observed_peak_cap_gib == 8)
        ]
        if len(illustrative) == 1 and pd.notna(illustrative.iloc[0].min_energy_recipe):
            example = illustrative.iloc[0]
            memory_text = (
                f"A posthoc 8 GiB observed-peak limit with +0.5 PPL selects {RECIPES.get(example.min_energy_recipe, example.min_energy_recipe)} "
                f"for Smol B16 ({example.min_request_gpu_j_per_output_token:.3f} J/output token; observed peak {example.observed_peak_gib:.2f} GiB), "
                "although BF16 wins without that memory filter. The filter uses MAX(allocator peak, NVML process peak) from runs admitted under 12 GiB; "
                "it is not new execution or admission validation under an 8 GiB cap."
            )
    choices = frames.get("quality_budget_choices", pd.DataFrame())
    batch_choices = []
    if not choices.empty and not matched.empty:
        selected = choices[(choices.max_delta_ppl == 0.5) & choices.group_id.isin(matched.group_id)]
        for row in selected.sort_values(["family", "batch_size"]).itertuples():
            batch_choices.append(
                [
                    tex(NAMES.get(row.family, row.family)),
                    int(row.batch_size),
                    tex(RECIPES.get(row.min_energy_recipe, str(row.min_energy_recipe))),
                    number(row.min_energy_j_per_token),
                    tex(RECIPES.get(row.min_latency_recipe, str(row.min_latency_recipe))),
                    number(row.min_latency_ms, 1),
                ]
            )
    loads = frames.get("independent_load_summary", pd.DataFrame())
    context_rows = [
        [
            tex(NAMES.get(row.model_id, row.model_id)),
            number(row.own_checkpoint_delta_ppl, 3, True),
            number(row.request_gpu_j_per_output_token),
            number(row.request_gpu_j_per_output_token_change_pct, 2, True),
            number(row.request_p50_ms_change_pct, 2, True),
        ]
        for row in configs[
            (configs.batch_size == 1)
            & (configs.context_length == 2048)
            & (configs.recipe == "nf4")
            & configs.campaign.isin(["primary", "campaigns/long-context"])
        ]
        .sort_values("model_id")
        .itertuples()
    ]
    load_rows = []
    if not loads.empty:
        selected = loads[loads.campaign.str.contains("counterbalanced", regex=False)]
        for row in selected.itertuples():
            load_rows.append(
                [
                    tex(NAMES.get(row.model_id, row.model_id)),
                    int(row.context_length),
                    int(row.load_pairs),
                    number(row.mean_energy_change_pct, 2, True),
                    f"[{number(row.min_energy_change_pct, 2, True)}, {number(row.max_energy_change_pct, 2, True)}]",
                ]
            )
    diagnostic = frames.get("nsight", pd.DataFrame())
    diagnostic_rows = []
    compute_gaps = ""
    kernel_text = ""
    kernel_observation = summary.get("nsight_kernel_observation")
    if kernel_observation:
        one, four = kernel_observation["1"], kernel_observation["4"]
        kernel_text = (
            f"Smol NF4 B1 recorded {one['four_bit_inference_calls']:,} specialized 4-bit inference kernel calls and "
            f"{one['bf16_dequant_calls']:,} BF16 block-dequantization calls. B4 recorded {four['four_bit_inference_calls']:,} such 4-bit inference calls, "
            f"{four['bf16_dequant_calls']:,} BF16 block-dequantization calls ({four['bf16_dequant_gpu_ms']:.2f} ms, "
            f"{100 * four['bf16_dequant_gpu_ms'] / four['nf4_kernel_gpu_ms']:.2f}% of its kernel sum), alongside BF16 tensor-op GEMMs. "
            f"B4 NF4/BF16 kernel sums were {four['nf4_kernel_gpu_ms']:.2f}/{four['bf16_kernel_gpu_ms']:.2f} ms "
            f"({100 * (four['nf4_kernel_gpu_ms'] / four['bf16_kernel_gpu_ms'] - 1):+.2f}%); B1 sums were "
            f"{one['nf4_kernel_gpu_ms']:.2f}/{one['bf16_kernel_gpu_ms']:.2f} ms ({100 * (one['nf4_kernel_gpu_ms'] / one['bf16_kernel_gpu_ms'] - 1):+.2f}%). "
            "This directly demonstrates a batch-dependent kernel-path change. Its connection to the measured energy reversal is a mechanism inference, "
            "not a causal energy decomposition. B4 DRAM counters were not requested; no B4 traffic reduction is inferred."
        )
    if not diagnostic.empty:
        unavailable = diagnostic.loc[~diagnostic.counters_complete, "ncu_status"].value_counts()
        if len(unavailable):
            compute_gaps = (
                "Unavailable Compute statuses: "
                + "; ".join(f"{name}: {count}" for name, count in unavailable.items())
                + ". No DRAM value is imputed for those jobs."
            )
        falcon = diagnostic[(diagnostic.model == "falcon3-3b") & (diagnostic.batch_size == 1)]
        if all(len(falcon[falcon.recipe == recipe]) == 1 for recipe in ("int8", "fp8_dynamic")):
            integer = falcon[falcon.recipe == "int8"].iloc[0]
            fp8 = falcon[falcon.recipe == "fp8_dynamic"].iloc[0]
            kernel_text += (
                f" For Falcon B1, INT8/FP8 first-step DRAM was {integer.decode_dram_bytes_per_token / 1e9:.3f}/{fp8.decode_dram_bytes_per_token / 1e9:.3f} GB/token, "
                f"yet full-request Systems kernel counts were {int(integer.kernel_instances):,}/{int(fp8.kernel_instances):,}; "
                f"unprofiled request latencies were {integer.unprofiled_request_p50_ms:.1f}/{fp8.unprofiled_request_p50_ms:.1f} ms and "
                f"GPU request energies {integer.unprofiled_request_gpu_j_per_output_token:.3f}/{fp8.unprofiled_request_gpu_j_per_output_token:.3f} J/output token. "
                "Traffic alone therefore does not predict these measured costs. Systems sums span one prefill plus 63 decode steps; Compute traffic covers only the first cached-decode step."
            )
        for row in diagnostic.itertuples():
            diagnostic_rows.append(
                [
                    tex(NAMES.get(row.model, row.model)),
                    tex(
                        RECIPES.get(row.recipe, row.recipe)
                        + f" B{row.batch_size}/C{row.context_length}"
                    ),
                    number(
                        row.decode_dram_bytes_per_token / 1e9
                        if pd.notna(row.decode_dram_bytes_per_token)
                        else None
                    ),
                    number(row.kernel_gpu_total_ms, 1),
                    number(row.profiled_range_diagnostic_rate_gb_s, 2),
                ]
            )
    decision_rows = []
    if not choices.empty:
        for row in choices[
            (choices.max_delta_ppl == 0.5) & choices.group_id.isin(primary.group_id)
        ].itertuples():
            decision_rows.append(
                [
                    tex(NAMES.get(row.family, row.family)),
                    tex(NAMES.get(row.min_energy_model, str(row.min_energy_model))),
                    tex(RECIPES.get(row.min_energy_recipe, str(row.min_energy_recipe))),
                    number(row.min_energy_j_per_token),
                    tex(RECIPES.get(row.min_latency_recipe, str(row.min_latency_recipe))),
                ]
            )
    int8 = primary[primary.recipe == "int8"]
    int8_eligible = int8[int8.frontier_eligible]
    dominated_int8 = int((~int8_eligible.frontier_member).sum())
    qat_rows = [
        [
            tex(NAMES.get(row.model_id, row.model_id)),
            tex(RECIPES.get(row.recipe, row.recipe)),
            number(row.ppl, 3),
            number(row.own_checkpoint_delta_ppl, 3, True),
            number(row.delta_ppl, 3, True),
        ]
        for row in primary[primary.family == "gemma3-1b"].itertuples()
        if row.recipe in ("bf16", "nf4")
    ]
    caveat = (
        r"\textbf{INTERIM: partial measured snapshot. Pending campaigns are not implied to be complete.}"
        if status == "interim"
        else r"\textbf{Final measured snapshot. Unavailable or failed cases remain explicitly reported.}"
    )
    header_status = "INTERIM" if status == "interim" else "Final measured snapshot"
    phase_audit = frames.get("phase_energy_audit", pd.DataFrame())
    if not phase_audit.empty:
        audit_text = (
            f"Across {int(phase_audit.request_windows.sum())} recorded request windows, "
            f"{int(phase_audit.short_prefill_zero_raw_j.sum())} short-prefill windows had raw zero readings, "
            f"and {int(phase_audit.short_prefill_unavailable.sum())} were unavailable. "
            f"Valid decode/whole-request windows numbered {int(phase_audit.decode_valid.sum())}/"
            f"{int(phase_audit.total_valid.sum())}; {int(phase_audit.amplified_prefill_valid_loads.sum())} "
            "amplified-prefill acquisitions had valid longer-window readings. "
        )
    else:
        audit_text = "Phase-window audit counts are not exported in this interim analysis. "
    cadence = summary.get("idle_counter_observation")
    if cadence:
        audit_text += (
            f"An idle observation found {cadence['updates']} counter updates over "
            f"{cadence['observation_s']:.2f} s, with median spacing "
            f"{cadence['median_update_ms']:.1f} ms; this is not external calibration "
            "or an inference error bound. "
        )
    validation = summary.get("energy_window_validation")
    validation_rows = []
    validation_intro = ""
    if validation:
        eligible_blocks = [
            block for block in validation["blocks"] if block.get("eligible_descriptive_comparison")
        ]
        durations = [block["outer_duration_s"] for block in eligible_blocks]
        validation_intro = (
            f"{len(eligible_blocks)}/{len(validation['blocks'])} observed blocks were eligible; "
            f"their outer windows lasted {min(durations):.2f}--{max(durations):.2f} seconds. "
            if durations
            else "No eligible longer-window blocks were available. "
        )
        for group in validation["configuration_summaries"]:
            outer = group["outer_j_per_output_token_descriptive"]
            inner = group["sum_inner_vs_primary_pct_descriptive"]
            gap = group["outer_minus_inner_fraction_descriptive"]
            validation_rows.append(
                [
                    tex(NAMES.get(group["model"], group["model"])),
                    tex(RECIPES.get(group["recipe"], group["recipe"])),
                    f"{group['eligible_blocks']}/{group['observed_blocks']}/{group['expected_blocks']}",
                    f"{number(outer.get('mean'))} [{number(outer.get('min'))}, {number(outer.get('max'))}]"
                    if outer.get("count")
                    else "--",
                    number(100 * gap["mean"], 2, True) if gap.get("count") else "--",
                    number(inner.get("mean"), 2, True) if inner.get("count") else "--",
                ]
            )
    text = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern,microtype,amsmath,booktabs,longtable,array,graphicx,caption,xcolor,fancyhdr}
\usepackage[margin=0.68in]{geometry}
\usepackage[colorlinks=true,linkcolor=blue!45!black,urlcolor=blue!45!black]{hyperref}
\setlength{\parindent}{0pt}\setlength{\parskip}{0.4em}\setlength{\emergencystretch}{2em}
\captionsetup{font=small,labelfont=bf,hypcap=false}\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{Quantization adapter: 18 October 2026}\fancyhead[R]{@STATUS@}\fancyfoot[C]{\thepage}
\setlength{\headheight}{13pt}
\hypersetup{pdftitle={Quantization Adapter: 18 October 2026 Session Supplement},pdfauthor={Quant Frontier project}}
\begin{document}
\begin{center}{\LARGE\bfseries Quantization Adapter: Session Supplement}\\[0.35em]
{\large Energy, quality and latency on 18 October 2026}\\[0.3em]
Measured-data update to the preserved 16 October pilot report
\end{center}
@CAVEAT@
\section*{1. Cohort and protocol}
This snapshot contains \textbf{@ACQ@ measured configuration acquisitions and @REQUESTS@ measured requests}, covering @CONDITIONS@ distinct (model, recipe, batch, context) tuples. The @DISTINCT@ recorded configuration IDs also encode source, protocol and acquisition differences. Request repeats are nested inside model loads. There are @SOURCES@ recorded source versions and @ELIGIBLE@ quality-frontier-eligible acquisitions. The energy domain is the GPU device, using cumulative counters, with no external calibration or whole-server measurement.

\textbf{Recorded accelerator:} @GPUS@. Performance uses the recorded workload and repeat counts in the accompanying tables; the intended quiet ladder uses ten requests, 64 generated tokens, and two warmups per load. Quality uses fixed WikiText tokens and ARC items. In this snapshot, scored-token counts are @TOKENS@ and ARC item counts are @ARC@. Same-checkpoint perplexity changes use that checkpoint's BF16 baseline at the \emph{same context and batch protocol}. The precision ladder also records a shared original-family reference, explicitly distinguished for the vendor-QAT checkpoint in Section6. Unrelated models are not ranked by perplexity.
@COHORT@
@COVERAGE@
\textbf{Source strata.} Baselines, frontiers and uncertainty remain conditional on source, hardware/runtime, corpus, workload and quality protocol. Matched-batch follow-ups with different source code are retained separately, rather than spliced into the original ladder.
@STRATA@
Explicit attention masks, position IDs and likelihood gather layout changed between source versions. Fixed-input quality differences remain unresolved source/protocol sensitivity; they are not treated as quality gains or assumed harmless roundoff. Fresh-source baselines are used.
@BAD@ failed, unsupported, incomplete or invalid cases were exported separately in \texttt{data/bad\_cases.csv}. Missing evidence is not converted into a measured zero.
\clearpage
\section*{2. Quiet batch-one precision ladder}
Primary B1/C512 configurations only. Energy is \textbf{generation-request GPU joules per output token}: summed whole backend-window counter deltas divided by summed output tokens, including prefill and decode. It excludes outer host/H2D and service overhead; it is not end-to-end service energy or externally validated energy. Brackets give within-load 95\% ratio-bootstrap intervals from 2,000 paired request resamples and omit cadence/bias uncertainty. Request latency is the median; memory is peak allocator use. ARC is \textbf{token-length-normalized ARC-Easy subset accuracy}: choices are ranked by log likelihood divided by their token counts. This is the recorded pilot protocol, not a claim of an official leaderboard evaluation.
@LADDER@
Among @INT8N@ eligible INT8 points in this table, @INT8D@ are dominated in the stored point-estimate frontier with objectives $\Delta$PPL, generation-request GPU energy and request latency. ARC and memory are separate dimensions. This is not a confidence-qualified statement across independent GPU allocations.

\textbf{INT8 interpretation.} LLM.int8 is mixed precision: BF16 inputs can be cast internally to FP16. Reported resident weight storage and effective bits omit \texttt{module.state.SCB} scales and therefore have incomplete lower-bound accounting. Those storage estimates are not used to support precise bit-efficiency claims. Allocator peak, latency, energy and quality remain separately measured.
\clearpage
\section*{3. Batch performance and matched quality}
The matched-batch campaign contributes @MATCHED@ acquisitions whose actual quality evaluation batch agrees with the measured workload. Source-isolated B1 controls permit performance comparisons with B4/B16. Original exploratory B4/B16 rows evaluated at B1 remain performance-only and are excluded from quality frontiers. A missing or memory-rejected batch is an unavailable operating point, not evidence of poor accuracy.
PPL/ARC remain teacher-forced sequence forwards. Matching the loaded precision and batch dimension does not guarantee the same kernels or bitwise numerics as cached generation; NF4 can use GEMV for B1 decode and GEMM/dequantization for quality.
@BATCHFIG@
@BATCHCHOICES@
Choices shown use the illustrative $\Delta\mathrm{PPL}\leq0.5$ constraint within each family/batch/source group. Minimum-energy and minimum-latency choices can differ. They are descriptive point-estimate decisions, not significance tests or deployment guarantees.
@MEMORYCHOICE@
\clearpage
\section*{4. Context dependence and load-level uncertainty}
@UNCERTAINTYFIG@
The intervals above resample matched request IDs \emph{within} a load pair. Prompt starts follow the frozen corpus schedule; increasing context extends each prompt and changes its prediction endpoint. Thus these workloads do not isolate length while holding the prediction endpoint fixed. Sequential execution also changes thermal history and possibly GPU clocks.
@CONTEXTTABLE@
The C2048 NF4 summary uses each checkpoint's own BF16 at C2048. Changes are point estimates; full paired-request intervals and all available precision rows remain in the accompanying CSVs. The unstarted Gemma formats are absent evidence.
@LOADTABLE@
Each counterbalanced observation is a separate quantized/float load pair. Ten requests in each load do not make ten independent load pairs. The table reports load-pair counts and descriptive ranges; fewer than five pairs receive no load-level confidence interval. All pairs still belong to one hardware allocation. A sign change whose request-level interval includes zero is not a demonstrated energy reversal.
\clearpage
\section*{5. Separate Nsight diagnostics}
Systems and Compute are replayed diagnostics joined to primary or campaign unprofiled jobs by exact task/configuration identity and recorded source/workload evidence. This snapshot has @NSYS@ successful Systems and @NCU@ complete Compute profiles among @NPROF@ selected logical diagnostic jobs. Batch/context labels distinguish B1 from B4; source/protocol metadata remain in the CSV. Ambiguous acquisitions are excluded, rather than arbitrarily joined. Duplicate initial/follow-up copies are not additional benchmark samples.
@COMPUTEGAPS@
@NSIGHTFIG@
@NSIGHTTABLE@
@KERNELFINDINGS@
DRAM counts describe the first cached decode step, not the full output sequence. The app-range collection disables cache and clock control; GPU range duration can contain interkernel, launch and instrumentation gaps. The derived byte/time quantity is a \emph{profiled range diagnostic rate}, not production memory bandwidth. Kernel totals sum GPU activities and can overlap. Systems/profiled timings and energy never replace unprofiled frontier measurements; lower byte traffic alone does not establish an energy or latency improvement.
\clearpage
\section*{6. Conditional choices, scope and reproducibility}
The primary B1/C512 choices below minimize measured energy under the illustrative $+0.5$ PPL limit. Each family has its own baseline and candidate set.
@DECISIONS@
\textbf{Scope.} This remains a single-device implementation study. It does not complete the proposal's Apple M4/NVIDIA GB10 hardware comparison. ARC changes on a small fixed subset need paired item uncertainty; ten performance repeats are not ten accuracy evaluations. Quality-budget choices and frontier membership may change with further model loads, prompts or software.

\textbf{QAT scope.} The Gemma vendor checkpoint was trained for Q4\_0 and deployed here in the tested formats. Using NF4 on those weights is a format-transfer comparison. Identical continuation data and training compute have not been established; these results do not prove a controlled same-data QAT advantage.
@QATTABLE@
The same-checkpoint column isolates deployment-format degradation from each checkpoint's own BF16 reference; the original-reference column additionally includes the checkpoint difference. A smaller quantization delta does not imply lower absolute PPL or a controlled training advantage.

\textbf{Reproducibility.} The source package includes the exact DataFrame exports used here, analysis/input manifests, generated vector and raster figures, report source and builder, and per-file SHA256 hashes. It compiles directly with \texttt{latexmk -pdf report.tex}. Raw source hashes were @RAWSTATUS@ during this build. The underlying model weights and credentials are not part of the report package. Prior reports and verified raw measurements are unchanged.

\textbf{Uncertainty hierarchy.} Within-load request intervals summarize prompt/request variation. Counterbalanced load summaries address some order and reload sensitivity. Neither represents independent hardware allocations, an external-meter calibration, or causal attribution of energy to a particular kernel.
\clearpage
\section*{7. Energy-window interpretation and validation}

\textbf{Counter-window limitations.} @ENERGYAUDIT@ Zero or unresolved short-prefill windows are unavailable, not zero energy. Amplified prefill is reported separately. Counter cadence and phase-boundary aliasing can shift energy between prefill and decode windows; request bootstrap intervals do not include this metrology uncertainty.

\textbf{Correction to split-phase interpretation.} Identical Falcon NF4 B1 generated sequences and virtually unchanged latency accompanied a decode estimate change from 1.636 to 1.377 J/token across source-separated acquisitions. Mean prefill allocation changed from 0 to 17.379 J/request, while decode fell 16.324 J/request; whole backend-request energy changed only 103.076 to 104.131 J/request (+1.02\%). This strongly suggests counter-boundary allocation sensitivity, rather than a demonstrated physical energy improvement. A positive decode delta does not validate its phase accuracy. Prior decode-based plots are retained as exploratory; this supplement uses request energy. Longer-window checks are reported separately when available, without implying external calibration.

@VALIDATION@
\end{document}
"""
    replacements = {
        "STATUS": tex(header_status),
        "CAVEAT": caveat,
        "ACQ": str(acquisition_count),
        "DISTINCT": str(configs.configuration_id.nunique()),
        "CONDITIONS": str(condition_count),
        "REQUESTS": str(requests),
        "SOURCES": str(source_count),
        "ELIGIBLE": str(frontier_count),
        "GPUS": tex("; ".join(sorted(configs.gpu_name.dropna().unique()))),
        "TOKENS": tex(
            ", ".join(str(int(value)) for value in sorted(configs.scored_tokens.dropna().unique()))
        ),
        "ARC": tex(", ".join(str(int(value)) for value in sorted(configs.arc_n.dropna().unique()))),
        "COHORT": rows_table(
            ["Cohort", "Loads", "IDs", "Requests", "Eligible"], cohort_rows, "lrrrr"
        ),
        "COVERAGE": tex(coverage_text),
        "STRATA": rows_table(
            ["Cohort", "Source prefix", "Protocol", "Quality B", "Loads", "IDs"],
            source_rows,
            "lllrrr",
            size=r"\footnotesize",
        ),
        "BAD": str(summary.get("bad_cases", 0)),
        "LADDER": rows_table(
            [
                "Checkpoint",
                "Recipe",
                r"$\Delta$PPL$_{\rm orig}$",
                r"ARC\%",
                "J/token",
                r"95\% CI",
                "p50 ms",
                "GiB",
            ],
            table_rows,
            "llrrrrrr",
            size=r"\scriptsize",
        ),
        "INT8N": str(len(int8_eligible)),
        "INT8D": str(dominated_int8),
        "MATCHED": str(matched_count),
        "MEMORYCHOICE": tex(memory_text),
        "BATCHFIG": figure(
            assets.get("batch"),
            "Top: generation-request GPU joules per output token. Bottom: within-batch PPL changes, shown only for matched-batch quality. Source/protocol groups remain separate.",
            height="0.44",
        ),
        "BATCHCHOICES": rows_table(
            ["Family", "B", "Min. energy", "J/token", "Min. latency", "ms"],
            batch_choices,
            "lr l r l r",
            size=r"\footnotesize",
        ),
        "UNCERTAINTYFIG": figure(
            assets.get("uncertainty"),
            "NF4 generation-request energy changes relative to the float load in the same workload and acquisition block. Error bars are paired-request intervals, not load-level intervals or cadence-error bounds.",
            height="0.44",
        ),
        "LOADTABLE": rows_table(
            ["Family", "Context", "Load pairs", r"Mean \%", r"Observed range \%"],
            load_rows,
            "lrrrl",
            size=r"\footnotesize",
        ),
        "CONTEXTTABLE": rows_table(
            [
                "C2048 checkpoint",
                r"$\Delta$ own PPL",
                "Request J/token",
                r"Energy \%",
                r"Latency \%",
            ],
            context_rows,
            "lrrrr",
            size=r"\scriptsize",
        ),
        "NSYS": str(summary.get("nsight_systems_complete", 0)),
        "NCU": str(summary.get("nsight_compute_complete", 0)),
        "NPROF": str(summary.get("nsight_profiles", 0)),
        "COMPUTEGAPS": tex(compute_gaps),
        "KERNELFINDINGS": tex(kernel_text),
        "NSIGHTFIG": figure(
            assets.get("nsight"),
            "Separate first-step traffic and cumulative kernel diagnostics alongside unprofiled generation-request GPU energy. These panels have different measurement domains; traffic counts do not span the whole request.",
            height="0.37",
        ),
        "NSIGHTTABLE": rows_table(
            ["Checkpoint", "Recipe", "DRAM GB/token", "Kernel ms", "Diag. rate GB/s"],
            diagnostic_rows,
            "llrrr",
            size=r"\scriptsize",
        ),
        "DECISIONS": rows_table(
            ["Family", "Selected checkpoint", "Min. energy", "J/token", "Min. latency"],
            decision_rows,
            "lllrl",
            size=r"\footnotesize",
        ),
        "RAWSTATUS": "verified"
        if summary.get("raw_verified")
        else "not independently rechecked (packaged-table rebuild)",
        "ENERGYAUDIT": tex(audit_text),
        "QATTABLE": rows_table(
            ["Checkpoint", "Recipe", "PPL", r"$\Delta$ own BF16", r"$\Delta$ original BF16"],
            qat_rows,
            "llrrr",
            size=r"\footnotesize",
        ),
        "VALIDATION": (
            r"\textbf{Separate longer-window check.} "
            + tex(validation_intro)
            + r"Each outer window repeats the fixed ten-prompt cycle. Blocks share one loaded configuration: their mean and observed range are descriptive, not independent-load intervals. Outer counter windows span host/H2D activity, checkpoint writes and inter-request gaps that production backend windows exclude; the measured energy remains GPU-device energy. Outer/inner gaps therefore include extra measurement-domain activity as well as counter-window effects. They are not calibration errors, and this check does not validate split-decode phase attribution."
            + rows_table(
                [
                    "Checkpoint",
                    "Recipe",
                    "Valid/seen/plan",
                    "Outer J/token [range]",
                    r"Gap \%",
                    r"Inner vs prod. \%",
                ],
                validation_rows,
                "lllrrr",
                size=r"\scriptsize",
            )
            + "\n\n"
            + r"Gap is (outer$-$sum inner)/outer. Production comparisons span separate loads/times and can retain thermal, order or counter effects. No diagnostic rows are pooled into production frontiers."
            if validation
            else r"\textit{Longer-window validation is not included in this interim snapshot; no result is inferred.}"
        ),
    }
    for key, value in replacements.items():
        text = text.replace("@" + key + "@", value)
    if re.search(r"@[A-Z]+@", text):
        raise ValueError("Unresolved report template placeholder")
    return text


def verify_pdf(output, *, status):
    pdf = output / "report.pdf"
    info = subprocess.run(["pdfinfo", str(pdf)], check=True, capture_output=True, text=True).stdout
    pages = int(re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE).group(1))
    if not 4 <= pages <= 8:
        raise ValueError(f"Supplement must contain 4–8 pages; compiled {pages}")
    text = subprocess.run(
        ["pdftotext", str(pdf), "-"], check=True, capture_output=True, text=True
    ).stdout
    if "Quantization Adapter" not in text or "??" in text or re.search(r"@[A-Z]+@", text):
        raise ValueError("PDF text extraction found missing title/references/placeholders")
    if status == "interim" and "INTERIM" not in text:
        raise ValueError("Interim PDF must explicitly identify its partial status")
    fonts = subprocess.run(
        ["pdffonts", str(pdf)], check=True, capture_output=True, text=True
    ).stdout
    font_rows = [
        re.search(r"\s+(yes|no)\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+\s*$", line)
        for line in fonts.splitlines()[2:]
        if line.strip()
    ]
    if not font_rows or any(match is None or match.group(1) != "yes" for match in font_rows):
        raise ValueError("PDF contains an unembedded or unrecognized font")
    (output / "report.txt").write_text(text)
    (output / "pdfinfo.txt").write_text(info)
    (output / "pdffonts.txt").write_text(fonts)
    return {
        "pages": pages,
        "text_characters": len(text),
        "pdf_sha256": sha256(pdf),
        "pdf_bytes": pdf.stat().st_size,
        "text_extraction_verified": True,
        "font_inventory_recorded": True,
        "all_fonts_embedded": True,
    }


def package_source(output, *, verify_compile=False, status="interim"):
    paths = [
        output / "report.tex",
        output / "README.md",
        output / "MEASUREMENT_NOTE.md",
        output / "build-manifest.json",
    ]
    for name in ("data", "figures", "scripts", "reproduction"):
        paths.extend(path for path in sorted((output / name).rglob("*")) if path.is_file())
    files = [
        {
            "path": path.relative_to(output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in paths
    ]
    manifest = output / "source-manifest.json"
    manifest.write_text(json.dumps({"files": files}, indent=2) + "\n")
    archive = output / "session-supplement-source.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in [*paths, manifest]:
            handle.write(path, path.relative_to(output).as_posix())
    with zipfile.ZipFile(archive) as handle:
        if handle.testzip() is not None:
            raise ValueError("Source ZIP CRC failure")
        for entry in files:
            if hashlib.sha256(handle.read(entry["path"])).hexdigest() != entry["sha256"]:
                raise ValueError("Source ZIP member checksum mismatch")
    sidecar = {
        "sha256": sha256(archive),
        "bytes": archive.stat().st_size,
        "members": len(files) + 1,
        "crc_verified": True,
        "member_sha256_verified": True,
    }
    if verify_compile:
        with tempfile.TemporaryDirectory(prefix="session-source-verify-") as temporary:
            extracted = Path(temporary)
            with zipfile.ZipFile(archive) as handle:
                handle.extractall(extracted)
            result = subprocess.run(
                ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
                cwd=extracted,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode:
                raise RuntimeError(
                    "Self-contained source ZIP compile failed:\n" + result.stdout[-3000:]
                )
            isolated_pdf = verify_pdf(extracted, status=status)
            sidecar["isolated_source_compile_verified"] = True
            sidecar["isolated_source_pdf_pages"] = isolated_pdf["pages"]
    archive.with_suffix(".zip.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return sidecar


def build(
    analysis=DEFAULT_ANALYSIS,
    output=DEFAULT_OUTPUT,
    *,
    status="interim",
    compile_pdf=True,
    verify_raw=True,
    energy_audit=None,
):
    analysis, output = Path(analysis).resolve(), Path(output).resolve()
    if output == (ROOT / "reports/quantization-energy-study").resolve():
        raise ValueError("Use a session subdirectory; refusing to overwrite the prior report")
    frames, summary, _manifest, checked = load_analysis(analysis, verify_raw=verify_raw)
    output.mkdir(parents=True, exist_ok=True)
    (output / "data").mkdir(exist_ok=True)
    (output / "scripts").mkdir(exist_ok=True)
    for path in [
        *analysis.glob("*.csv"),
        analysis / "analysis.json",
        analysis / "input-manifest.json",
    ]:
        shutil.copy2(path, output / "data" / path.name)
    if (analysis / "INSIGHTS.md").is_file():
        shutil.copy2(analysis / "INSIGHTS.md", output / "data/INSIGHTS.md")
    shutil.copy2(Path(__file__), output / "scripts" / Path(__file__).name)
    reproduction = stage_reproduction(output) if status == "final" else []
    audit_root = analysis.parent / "cross-protocol-performance-audit"
    if not audit_root.is_dir():
        audit_root = ROOT / "results/analysis/slot-20261018-2200/cross-protocol-performance-audit"
    supplemental_inputs = {}
    if (analysis / "INSIGHTS.md").is_file():
        supplemental_inputs[str(analysis / "INSIGHTS.md")] = sha256(analysis / "INSIGHTS.md")
    for name in ("final-nsight-audit", "final-data-audit"):
        audit_directory = analysis / name
        if audit_directory.is_dir():
            target = output / "data" / name
            target.mkdir(exist_ok=True)
            for path in sorted(audit_directory.iterdir()):
                if path.is_file() and path.suffix in (".md", ".json", ".csv"):
                    shutil.copy2(path, target / path.name)
                    supplemental_inputs[str(path)] = sha256(path)
    diagnostic_directory = analysis / "nsight"
    if diagnostic_directory.is_dir():
        target = output / "data/nsight"
        target.mkdir(exist_ok=True)
        for path in [
            *sorted(diagnostic_directory.glob("nsight-*.csv")),
            *sorted(diagnostic_directory.glob("staging-manifest.json")),
        ]:
            shutil.copy2(path, target / path.name)
            supplemental_inputs[str(path)] = sha256(path)
    if audit_root.is_dir():
        target = output / "data" / "cross-protocol-performance-audit"
        target.mkdir(exist_ok=True)
        for path in sorted(audit_root.iterdir()):
            if path.is_file() and path.suffix in (".csv", ".json", ".md"):
                shutil.copy2(path, target / path.name)
                supplemental_inputs[str(path)] = sha256(path)
    report_frames = request_reporting_frames(frames)
    assets = make_figures(report_frames, output)
    summary = dict(summary, raw_verified=verify_raw)
    summary["nsight_kernel_observation"] = nsight_kernel_observation(
        analysis, report_frames.get("nsight", pd.DataFrame())
    )
    if energy_audit is not None:
        audit_path = Path(energy_audit).resolve()
        validation = json.loads(audit_path.read_text())
        if validation.get("purpose") != "whole_request_counter_window_validation_only":
            raise ValueError("Energy validation input is not the separate whole-request diagnostic")
        summary["energy_window_validation"] = validation
        destination = output / "data" / "energy-window-audit"
        destination.mkdir(exist_ok=True)
        for path in [
            *sorted(audit_path.parent.glob("whole-request-audit.*")),
            *sorted(audit_path.parent.glob("independent-verification.json")),
        ]:
            shutil.copy2(path, destination / path.name)
            supplemental_inputs[str(path)] = sha256(path)
    cadence_path = Path(summary["session"]).parent / "energy-audit/nvml-counter-cadence-idle.json"
    if cadence_path.is_file():
        cadence = idle_counter_observation(cadence_path)
        if cadence:
            summary["idle_counter_observation"] = cadence
            shutil.copy2(cadence_path, output / "data" / cadence_path.name)
    (output / "report.tex").write_text(report_text(report_frames, summary, assets, status))
    checks = {
        "status": status,
        "built_utc": datetime.now(UTC).isoformat(),
        "analysis": str(analysis),
        "configuration_acquisitions": len(frames["configurations"]),
        "preferred_energy_metric": "request_gpu_j_per_output_token",
        "raw_inputs_verified": len(checked),
        "builder_sha256": sha256(Path(__file__)),
        "analysis_manifest_sha256": sha256(analysis / "input-manifest.json"),
        "supplemental_input_sha256": supplemental_inputs,
        "reproduction_sources": reproduction,
        "source_csv_sha256": {
            path.name: sha256(path) for path in sorted((output / "data").glob("*.csv"))
        },
        "figure_sha256": {
            path.name: sha256(path) for path in sorted((output / "figures").glob("*"))
        },
        "idle_counter_observation": summary.get("idle_counter_observation"),
    }
    if compile_pdf:
        result = subprocess.run(
            [
                "latexmk",
                "-pdf",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-file-line-error",
                "report.tex",
            ],
            cwd=output,
            capture_output=True,
            text=True,
            timeout=120,
        )
        (output / "build.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(
                "LaTeX compilation failed:\n" + (result.stdout + result.stderr)[-5000:]
            )
        checks.update(verify_pdf(output, status=status))
    (output / "build-manifest.json").write_text(json.dumps(checks, indent=2) + "\n")
    (output / "README.md").write_text(
        f"# Session supplement — 18 October 2026\n\nStatus: **{status.upper()}**. Configuration acquisitions: {len(frames['configurations'])}.\n\n- report.pdf: verified compiled supplement (when compilation enabled).\n- [MEASUREMENT_NOTE.md](MEASUREMENT_NOTE.md): request-energy interpretation and correction to exploratory phase estimates.\n- report.tex, figures/, data/: self-contained source and exact numerical inputs.\n- build-manifest.json: source/figure/PDF hashes and verification results.\n- session-supplement-source.zip: source package with per-member hashes and ZIP verification sidecar.\n\nRebuild the packaged document with `latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex`. Python is unnecessary for this compile; all referenced vector figure PDFs and tables are included. The builder is retained under scripts/ for numerical/figure regeneration.\n\nThis report prefers generation-request GPU energy (backend prefill+decode window), excludes outer host/H2D/service overhead, and is not externally calibrated. Separate source/campaign groups, within-context baselines and independent load-pair counts are preserved. Request repeats are not pooled into independent hardware trials. The prior report and verified raw inputs are unchanged.\n"
    )
    (output / "MEASUREMENT_NOTE.md").write_text(
        "# Measurement interpretation update — 18 October 2026\n\n"
        f"Status: **{status.upper()}**. This note updates interpretation; earlier reports and raw measurements remain preserved.\n\n"
        "## Preferred energy window\n\n"
        "The supplement uses `request_gpu_j_per_output_token = sum(total_energy.raw_j) / sum(output_tokens)`. This is GPU-device counter energy over backend generation (prefill plus decode), excluding outer host/H2D and service overhead. It is neither end-to-end service energy nor an externally calibrated quantity. Request frontiers minimize ΔPPL, this energy ratio, and unprofiled request latency within the same source/protocol/hardware/data group. ARC and memory are separate dimensions.\n\n"
        "## Evidence for phase-allocation sensitivity\n\n"
        "Falcon NF4 B1 generated the same sequences for all ten matched requests, with median latency 594.202 versus 594.532 ms across source-separated acquisitions. Decode energy changed 1.6361206 to 1.3770159 J/token (−15.84%). Mean prefill counter allocation changed 0 to 17.3792 J/request, while decode fell 16.3236 J/request. Mean whole backend-request energy changed 103.0756 to 104.1312 J (+1.02%). The performance code path was unchanged. This strongly suggests boundary/counter-allocation sensitivity; it does not prove its physical mechanism. A positive decode counter delta does not establish accurate phase attribution.\n\n"
        "## Limits and retained evidence\n\n"
        "Existing split-decode frontiers and tables are retained as exploratory phase estimates. Zero or unresolved short-prefill windows are unavailable, not zero energy; amplified-prefill results use separate longer windows. An idle counter observation found roughly 101.6 ms update spacing, which is an observation rather than calibration or a universal inference error bound. Within-job bootstrap intervals omit cadence, boundary aliasing and other systematic bias. Longer-window validation is reported separately when acquired and cannot by itself establish external accuracy. Exact request/decode exports and source manifests are included under `data/`.\n"
    )
    checks["source_zip"] = package_source(output, verify_compile=compile_pdf, status=status)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--status", choices=["interim", "final"], default="interim")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--skip-raw-check", action="store_true")
    parser.add_argument("--energy-audit", type=Path)
    args = parser.parse_args()
    checks = build(
        args.analysis,
        args.output,
        status=args.status,
        compile_pdf=not args.no_compile,
        verify_raw=not args.skip_raw_check,
        energy_audit=args.energy_audit,
    )
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
