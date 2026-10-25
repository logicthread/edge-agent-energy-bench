"""Build a standalone, data-driven six-page LaTeX memory-budget supplement.

Default mode requires the final repeated-summary table. --allow-initial-only
creates an explicitly preliminary report without inventing replication results.
All inputs are read-only; output must be a new directory outside raw captures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER = [
    "falcon3-3b",
    "smollm3-3b",
    "gemma3-1b",
    "gemma3-1b-qat",
    "qwen3-4b",
    "phi4-mini",
    "granite4-micro",
]
NAMES = dict(
    zip(
        ORDER,
        [
            "Falcon3 3B",
            "SmolLM3 3B",
            "Gemma3 1B",
            "Gemma3 vendor QAT",
            "Qwen3 4B",
            "Phi4 mini",
            "Granite4 micro",
        ],
        strict=True,
    )
)
ENERGY = "request_GPU_J_per_output_token"
LATENCY = "request_p50_ms"
MEMORY = "observed_generation_peak_GiB"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tex(value):
    substitutions = {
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
    return "".join(substitutions.get(char, char) for char in str(value))


def policy(row):
    kind, kept = row["recipe"], json.loads(row["kept_blocks"])
    if not kept:
        return "BF16" if kind == "bf16" else "NF4"
    name = str(row["policy_id"])
    ranked = re.search(r"train-prefix-(\d+)-", name)
    return "ranked " + ranked.group(1) if ranked else name.replace("heuristic-", "")


def table_rows(rows):
    return "\n".join(" & ".join(tex(value) for value in row) + r" \\" for row in rows)


def control_data(data):
    controls = data.loc[data["kept_blocks"].eq("[]") & data["recipe"].isin(["bf16", "nf4"])].copy()
    require(len(controls) == 14, "Need exactly14 initial controls for seven checkpoints")
    output, changes = [], []
    for model in ORDER:
        rows = controls.loc[controls.model_id.eq(model)]
        require(
            len(rows) == 2 and rows.comparison_group.nunique() == 1,
            "Controls do not share an exact protocol",
        )
        bf16 = rows.loc[rows.recipe.eq("bf16")].iloc[0]
        nf4 = rows.loc[rows.recipe.eq("nf4")].iloc[0]
        for row in (bf16, nf4):
            output.append(
                [
                    NAMES[model],
                    policy(row),
                    f"{row.ppl:.3f}",
                    f"{100 * row.arc_acc_norm:.2f}",
                    f"{row[MEMORY]:.3f}",
                    f"{row[ENERGY]:.3f}",
                    f"{row[LATENCY]:.1f}",
                ]
            )
        changes.append(
            {
                "model": model,
                "energy_pct": 100 * (nf4[ENERGY] / bf16[ENERGY] - 1),
                "latency_pct": 100 * (nf4[LATENCY] / bf16[LATENCY] - 1),
                "memory_pct": 100 * (nf4[MEMORY] / bf16[MEMORY] - 1),
                "delta_ppl": nf4.ppl - bf16.ppl,
            }
        )
    return output, pd.DataFrame(changes)


def figures(data, directory):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    for metric, xlabel, stem in (
        (
            "delta_NLL_vs_same_checkpoint_BF16",
            "NLL change versus same-checkpoint BF16",
            "quality-energy-nll",
        ),
        ("arc_acc_norm", "ARC-Easy normalized accuracy", "quality-energy-arc"),
    ):
        fig, axes = plt.subplots(2, 4, figsize=(11, 5.1), layout="constrained")
        for axis, model in zip(axes.flat, ORDER, strict=False):
            rows = data.loc[data.model_id.eq(model)]
            require(rows.comparison_group.nunique() == 1, "Plot would pool protocol groups")
            for _, row in rows.iterrows():
                label = policy(row)
                color = "#4477aa" if label == "BF16" else "#228833" if label == "NF4" else "#aa3377"
                axis.scatter(row[metric], row[ENERGY], color=color, s=25)
                short = {"BF16": "B", "NF4": "N", "first-4": "F4", "last-4": "L4"}.get(
                    label, label.replace("ranked ", "R")
                )
                axis.annotate(
                    short,
                    (row[metric], row[ENERGY]),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=6,
                )
            axis.set(title=NAMES[model], xlabel=xlabel, ylabel="GPU J/output token")
            axis.grid(alpha=0.2)
            axis.margins(x=0.2, y=0.25)
        axes.flat[-1].axis("off")
        axes.flat[-1].text(
            0.05,
            0.8,
            "B: BF16; N: NF4\nRk: ranked k BF16 blocks\nF4/L4: first/last four\n\nEach panel uses its own\ncheckpoint and matched baseline.\nSingle initial acquisitions;\nno global optimum implied.",
            va="top",
            fontsize=9,
        )
        for extension in ("pdf", "png"):
            fig.savefig(directory / f"{stem}.{extension}", dpi=180)
        plt.close(fig)
    fig, axis = plt.subplots(figsize=(10, 3.6), layout="constrained")
    for offset, name, color in (
        (-0.25, "BF16", "#4477aa"),
        (0, "NF4", "#228833"),
        (0.25, "ranked 8", "#aa3377"),
    ):
        values = []
        for model in ORDER:
            row = data.loc[
                data.model_id.eq(model)
                & data.apply(lambda value, wanted=name: policy(value) == wanted, axis=1)
            ]
            require(len(row) == 1, "Missing unique memory-plot policy")
            values.append(row.iloc[0][MEMORY])
        axis.bar(np.arange(len(ORDER)) + offset, values, width=0.24, label=name, color=color)
    axis.set(
        xticks=np.arange(len(ORDER)),
        xticklabels=[NAMES[m] for m in ORDER],
        ylabel="Observed serving peak (GiB)",
    )
    axis.tick_params(axis="x", rotation=18, labelsize=8)
    axis.legend(ncol=3)
    axis.axhline(5, color="gray", linestyle="--", linewidth=0.8)
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"serving-memory.{extension}", dpi=180)
    plt.close(fig)


TEMPLATE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=18mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,booktabs,graphicx,array,microtype,xcolor}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\setlength{\tabcolsep}{4pt}
\title{Memory-Constrained Mixed-Precision LLM Inference\\\large GPU Energy, Quality, Latency and Memory: 24 October 2026 Supplement}
\author{Repository benchmark study}\date{@@MODE@@}
\begin{document}\maketitle\vspace{-12mm}
\begin{abstract}
We study whether blockwise NF4/BF16 policies offer useful measured tradeoffs under accelerator-memory budgets. Seven proposal checkpoints complete fresh sensitivity screens, separate training-development evaluation and frozen heldout assessment. The initial analysis contains @@INITIAL_COUNT@@ eligible heldout acquisitions. NF4 reduces observed serving memory in @@MEMORY_COUNT@@ of seven checkpoint comparisons, while generation-request energy decreases in @@ENERGY_COUNT@@ and latency decreases in @@LATENCY_COUNT@@. These counts describe this workload and individual initial acquisitions. Repeated acquisitions, where available, are summarized separately without multiplying the accuracy sample size. No global optimization or deployment feasibility under smaller allocator caps is inferred.
\end{abstract}
\section{Research question and experimental design}
The adapter identifies the accelerator and asks: which measured precision policies remain nondominated in quality loss, GPU energy and latency subject to an observed memory budget? The accelerator is an NVIDIA RTX PRO 5000 Blackwell with approximately 48 GiB physical memory. Each worker declares a 12 GiB self-limit; an administrative quota was not independently established. Official reporting budgets are 5, 6, 8, 10, 12 GiB. Finer bins locate feasibility transitions; all are posthoc filters rather than separately enforced allocation caps.

\textbf{Models.} Falcon3-3B, SmolLM3-3B, Gemma3-1B original and vendor-QAT, Qwen3-4B, Phi4-mini and Granite4-micro retain pinned checkpoint, tokenizer and corpus identities. Absolute perplexity is interpreted only within the same checkpoint and protocol.

\textbf{Search.} Starting from NF4, restore one decoder block at a time to BF16. Rank each block by reduction in TRAIN negative log-likelihood per added static weight byte. Assemble prefixes retaining 4/8/12/16 BF16 blocks. Validate all four on disjoint TRAIN-derived development text; this stage verifies completion and evidence rather than reranking or pruning them. Freeze the policy roster before TEST. Evaluate fresh BF16/NF4 controls, four ranked policies and predeclared first-four/last-four heuristics; identical policies are deduplicated. Block interactions are checked by evaluating combined policies, not by summing layer energy or latency.

\textbf{Protocol.} Batch 1, 512-token prompts and 64 generated tokens; two warmups and ten measured generation requests per acquisition. WikiText-2 heldout scoring uses 32,768 corpus tokens, 32,767 targets and stride 256. ARC-Easy uses the same 128 items per checkpoint. Metrics are matched to a fresh same-checkpoint BF16 reference, device/runtime, source, tokens and workload. GPU energy covers the backend generation request, excluding outer host/service overhead. It is not whole-server energy or externally calibrated power.
\clearpage
\section{Initial controls and measured tradeoffs}
\begin{center}\small
\begin{tabular}{llrrrrr}\toprule
Checkpoint & Format & PPL & ARC\% & Serve GiB & J/out-token & p50 ms\\\midrule
@@CONTROLS@@
\bottomrule\end{tabular}\end{center}
\textit{Table 1.} Initial uniform controls; ARC is normalized continuation-likelihood accuracy. Memory is the maximum of allocator peak, allocator-reserved peak and sampled process peak during the generation phase. Each row represents one initial acquisition, not ten independent model evaluations.

\begin{center}\small
\begin{tabular}{lrrrr}\toprule
NF4 relative to same BF16 & Memory\% & Energy\% & Latency\% & $\Delta$PPL\\\midrule
@@CHANGES@@
\bottomrule\end{tabular}\end{center}
Reduced weight traffic and storage do not guarantee faster inference: low-bit unpacking, extra kernels and scheduling overhead can offset bandwidth savings. The measured evidence supports selecting an empirical frontier rather than assuming that the smallest format is always the lowest-energy or fastest choice. Apparent small differences require independent repetitions before strong claims.

Mixed candidates retain additional BF16 blocks to exchange memory for quality. Their combined outcomes need not follow additive single-block predictions. The initial CSV retains every policy ID and its exact kept-block list; these assignments are architecture-specific.
\clearpage
\section{Quality--energy relationships}
\begin{center}\includegraphics[width=\linewidth,height=.37\textheight,keepaspectratio]{figures/quality-energy-nll.pdf}\end{center}
\textit{Figure 1.} Each panel pairs energy with NLL change against that checkpoint's fresh BF16 reference. Labels identify fixed policies, not a globally optimal bit assignment. A negative change is a descriptive observation, not evidence of statistically better generalization.
\begin{center}\includegraphics[width=\linewidth,height=.37\textheight,keepaspectratio]{figures/quality-energy-arc.pdf}\end{center}
\textit{Figure 2.} Energy versus normalized ARC accuracy on 128 items. Repeated use of the same examples does not increase unique accuracy sample size. Separate ARC and NLL frontiers can disagree; their objectives should be chosen for the intended application.
\clearpage
\section{Memory budgets and deployment interpretation}
\begin{center}\includegraphics[width=\linewidth,height=.31\textheight,keepaspectratio]{figures/serving-memory.pdf}\end{center}
\textit{Figure 3.} Serving-phase peaks for uniform controls and the training-ranked eight-block policy. Initialization, PPL evaluation, ARC evaluation and whole-worker high-water marks are separate CSV fields. Reserved buffers and 50 ms nominal NVML polling affect measured peaks; brief unsampled transients remain possible.

\begin{center}\scriptsize
\begin{tabular}{lrrrrrrrrr}\toprule
Observed serving fits /8 policies &1.5&2&3&4&5&6&8&10&12\\\midrule
@@MEMORY_BUDGETS@@
\bottomrule\end{tabular}\end{center}
The table applies the same posthoc filters to observed initial serving peaks. The complete analyzed budget grid is @@FINE_GRID@@GiB. Counts identify where these small models cross useful thresholds; larger budgets can become nonbinding for this workload.

A configuration fitting a serving-memory threshold may still need more memory while loading or evaluating quality. This study does not establish successful initialization under each smaller cap. Repeated-policy frontiers, when available, use the maximum observed serving peak across that policy's acquisitions. Batch/context changes require new measurements.

Empirical NLL frontiers minimize matched-baseline NLL change, GPU joules/output-token and request p50 among feasible measured candidates. ARC frontiers maximize normalized accuracy while minimizing energy and latency, with identical item/token/protocol identities. Point-estimate frontier membership is sensitive to measurement noise and is not a proof over all possible block assignments.
\clearpage
\section{Repeated acquisitions and uncertainty}
@@REPLICATION@@

An acquisition is a fresh process/model load with its own matched campaign BF16 reference. Ten requests within it characterize performance variation; repetitions of the same 128 ARC examples do not turn them into a larger test set. Energy and latency ranges below are observed across acquisitions, not confidence intervals. Unequal replication counts and only two or three acquisitions do not justify formal significance or confidence-bound dominance claims.

The final replication table is keyed by full configuration and source identity. Old-source and native-B1 source forks remain separate; campaign-local BF16 differences are calculated before aggregation. A policy with only its initial acquisition remains explicitly count1. The retained per-acquisition records permit later resampling and additional independent sessions without replacing the original measurements.
\clearpage
\section{Kernel diagnostics, limitations and reproducibility}
\begin{center}\includegraphics[width=.85\linewidth,height=.29\textheight,keepaspectratio]{figures/nsight-first-decode-dram.pdf}\end{center}
\textit{Figure 4.} Separate Falcon Nsight Compute diagnostics measure DRAM reads plus writes for one first decode step after a 512-token prefill. This is not average traffic over the whole generation.
\begin{center}\small
\begin{tabular}{lrrr}\toprule
Falcon policy & First-decode GB/token & Systems kernel calls & Summed GPU ms\\\midrule
@@NSIGHT@@
\bottomrule\end{tabular}\end{center}
Systems traces the full prefill plus 63 decode steps after warmup. Summed GPU kernel duration can overlap across streams and is not request latency. NVTX wall ranges include host gaps. App-range replay spans also contain launch and instrumentation gaps: their byte/time ratio is not a hardware-memory-bandwidth measurement. Clocks/caches were uncontrolled. Profiler timings and energy never enter benchmark frontiers; separately labeled reference metrics come from exact hash-matched unprofiled records.

\textbf{Quality and QAT.} PPL/NLL are computable loss proxies, complemented by application-relevant accuracy. 128 ARC items are sufficient for a pilot but too small to resolve many close policies; expand the heldout task set and report paired outcomes. Vendor Gemma QAT targeted Q4\_0; applying NF4 is a transfer experiment, not a same-data/same-compute controlled PTQ--QAT training comparison. It does not identify a causal benefit of QAT.

\textbf{Traceability.} @@SOURCES@@ The original main implementation and earlier historical data are unchanged. The Gemma-extension raw archive retains 38 unsupported/skipped old-source Qwen calibration attempts; they are excluded from successful frontiers. Raw JSONL, immutable plans/freezes, job specifications, transport/member hashes, eligibility audits and diagnostic native reports retain failure and identity evidence. This PDF is a local CPU rendering; its input/source/figure hashes accompany the document.

\textbf{Next steps.} Repeat close configurations across independent bookings; evaluate longer-context/batched serving and larger accuracy sets; test local block swaps and additional supported bit widths. Separately enforce smaller admission caps before claiming deployability. Compare target-specific kernels across hardware only after preserving equivalent workload and metric scope.
@@RELATED@@
\end{document}
"""


INTERNAL_REFERENCE = r"""\clearpage
\section{Internal M4 reference and the next search experiment}
The teammate's \emph{Edge Agent Energy Benchmark} progress report (19 October 2026, sections 4--5) is a related internal study, not an additional acquisition in this dataset. Its main M4 roster comprises LFM2.5, Qwen3.5, Gemma4E2B and Granite-H; these are different checkpoints from this supplement. Its separate reproduction overlaps five of our checkpoints. Reported findings below remain attributed to that document rather than independently revalidated here.

\textbf{A useful search comparison.} The teammate assigns Q3--Q8, and sometimes F16, per tensor group or block using sensitivity and a byte-budget knapsack. At matched bytes, the report describes approximately 29--51\% reductions in agent-text KL for some LFM2.5 and Qwen3.5 comparisons; Granite shows small or absent gains, including a worse mixed result at one size. The result motivates matched-memory controls and workload-representative calibration rather than assuming every mixed recipe improves quality. The teammate's teacher is BF16 for LFM2.5 but Q8 for some other models, so absolute KL is not comparable across those teachers.

\begin{center}\small
\begin{tabular}{p{.20\linewidth}p{.35\linewidth}p{.35\linewidth}}\toprule
Dimension & Teammate's reported M4 study & This supplement\\\midrule
Memory & Process physical footprint near 8K context, decimal GB; common 4 GB budget with headroom & Generation-phase GPU peak at 512-token input, GiB; 12 GiB self-limit and posthoc bins\\
Energy & IOReport GPU decode channels; separate SMC whole-system energy above an idle floor for agent tasks & NVML absolute GPU-device energy over a backend generation request\\
Runtime & Metal/llama.cpp, MLX, or PyTorch MPS; bitsandbytes 0.50.2 for reproduction & CUDA backend; bitsandbytes 0.48.1\\
Quality/search & Teacher KL and top-1 agreement, agent transcripts/tasks, multi-choice knapsack & TRAIN NLL sensitivity, NF4/BF16 ranked prefixes, TEST PPL and 128-item ARC\\\bottomrule
\end{tabular}\end{center}

These different measurement scopes prevent a shared cross-hardware Pareto frontier or a direct bar-chart comparison of raw energy values. GB and GiB also differ in scale. The M4 report's approximately 195--313\% NF4 decode-energy increases are qualitative evidence that implementation choices matter, not evidence isolating physical hardware as the cause. Device, runtime, kernels, versions, energy scope and power state vary together.

The document reports a DRAM-channel calibration near 31 pJ/byte and explicitly leaves external-meter validation open. That reported coefficient is not external validation and cannot be transferred to the NVIDIA counters. Multiplying this supplement's profiled DRAM bytes by that M4 coefficient would not yield a validated GPU-energy estimate.

\textbf{Proposed follow-up, not work completed today.} Extend the present search with representative agent TRAIN transcripts and same-checkpoint BF16 teacher KL, alongside NLL and top-1 agreement. Include matched-byte uniform and heuristic controls. Compare a multi-choice, hardware-supported precision allocator with ranked-prefix and local-swap baselines; verify the combined policy's actual serving and initialization peaks. Freeze candidate policies before heldout agent tasks and measure end-to-end success, latency and correctly scoped energy directly. Predicted additive KL or static file bytes should guide proposals, not substitute for measured combined-policy quality or deployment memory.

No teacher-KL screen, knapsack optimizer or agent-task benchmark was executed in this allocation. The exact internal source document and extracted-text hashes are recorded in the build manifest; its results remain separate from the collected GPU tables.
"""


def replication_text(repeated, exclusions=None):
    if repeated is None:
        return r"\textbf{Preliminary report.} Final repeated-summary inputs are not yet present. This section intentionally contains no inferred replication counts, ranges or final mean-metric frontier claims. Rebuild without \texttt{--allow-initial-only} after the final summary exists."
    rows = []
    for model in ORDER:
        selected = repeated.loc[repeated.model_id.eq(model)]
        for _, row in selected.iterrows():
            name = policy(row)
            if name not in ("BF16", "NF4", "ranked 8"):
                continue
            rows.append(
                [
                    NAMES[model] + " / " + name,
                    str(int(row.n_performance_acquisitions)),
                    f"{row[ENERGY + '_mean']:.3f} [{row[ENERGY + '_min']:.3f},{row[ENERGY + '_max']:.3f}]",
                    f"{row[LATENCY + '_mean']:.1f} [{row[LATENCY + '_min']:.1f},{row[LATENCY + '_max']:.1f}]",
                    f"{row[MEMORY + '_max']:.3f}",
                ]
            )
    count = int(repeated.n_performance_acquisitions.sum())
    policies = len(repeated)
    exclusion_text = ""
    if exclusions is not None:
        exclusion_text = (
            f"\nThe integrity filter excludes {len(exclusions)} heldout acquisition(s); "
            "the excluded-acquisitions CSV retains each campaign, job and reason. "
        )
        qat_cleanup = (
            exclusions.loc[
                exclusions["study_job_id"].str.contains("gemma3-1b-qat", na=False)
                & exclusions["reason"].str.contains("cleanup", na=False)
            ]
            if not exclusions.empty
            else exclusions
        )
        if not qat_cleanup.empty:
            qat = repeated.loc[repeated.model_id.eq("gemma3-1b-qat")]
            last = qat.loc[qat.apply(lambda row: policy(row) == "last-4", axis=1)]
            last_n = int(last.iloc[0].n_performance_acquisitions) if len(last) == 1 else None
            exclusion_text += (
                "The final vendor-QAT last-four heuristic acquisition is excluded because cleanup/isolation "
                "was unverified after an unrelated GPU process appeared after 19:38 IST. "
                "Further GPU expansion, including a proposed native-B1 Qwen repetition, stopped. "
                "No foreign process was terminated. "
            )
            if last_n is not None:
                exclusion_text += f"The retained vendor-QAT last-four policy therefore has {last_n} eligible acquisition(s). "
    return (
        f"Final summary contains {count} eligible performance acquisitions across {policies} configuration policies. Representative uniform and ranked-eight policies follow; all policies remain in the CSV.\n"
        + r"\begin{center}\scriptsize\begin{tabular}{lrrrr}\toprule Policy & $n$ & J/token mean [min,max] & p50 ms mean [min,max] & Max serveGiB\\\midrule"
        + "\n"
        + table_rows(rows)
        + "\n"
        + r"\bottomrule\end{tabular}\end{center}"
        + tex(exclusion_text)
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-initial-only", action="store_true")
    parser.add_argument("--tex-only", action="store_true")
    args = parser.parse_args(argv)
    study, output = args.study_root.resolve(), args.output.resolve()
    require(not output.exists(), "Choose a new output directory")
    require(not output.is_relative_to(study / "raw"), "Never write inside immutable raw data")
    initial = study / "processed/initial-all-models/heldout-acquisitions.csv"
    nsight_path = study / "processed/nsight/mixed-nsight-summary.csv"
    repeat_path = study / "processed/repeated-summary/policy-variability.csv"
    repeat_acquisitions = study / "processed/repeated-summary/acquisitions.csv"
    exclusions_path = study / "processed/repeated-summary/excluded-acquisitions.csv"
    frontier_path = study / "processed/initial-all-models/eligibility-checked-nll-frontiers.csv"
    repeated = pd.read_csv(repeat_path) if repeat_path.is_file() else None
    require(
        repeated is not None or args.allow_initial_only,
        "Final repeated-summary/policy-variability.csv missing; use --allow-initial-only for explicit preliminary output",
    )
    exclusions = None
    if repeated is not None:
        require(
            repeat_acquisitions.is_file() and exclusions_path.is_file(),
            "Final acquisition/exclusion integrity tables are missing",
        )
        acquisitions = pd.read_csv(repeat_acquisitions)
        exclusions = pd.read_csv(exclusions_path)
        require(
            len(acquisitions) == int(repeated.n_performance_acquisitions.sum()),
            "Final replication summary count differs from per-acquisition rows",
        )
    data, nsight = pd.read_csv(initial), pd.read_csv(nsight_path)
    require(
        len(data) == 56 and set(data.model_id) == set(ORDER),
        "Expected56 initial heldout policies across seven checkpoints",
    )
    require(data.joint_metric_eligible.all(), "Initial table contains ineligible acquisitions")
    controls, changes = control_data(data)
    output.mkdir(parents=True)
    directory = output / "figures"
    directory.mkdir()
    figures(data, directory)
    nsight_figure = study / "processed/nsight/figures/first-decode-dram-traffic.pdf"
    shutil.copyfile(nsight_figure, directory / "nsight-first-decode-dram.pdf")
    memory_rows = []
    for model in ORDER:
        peaks = data.loc[data.model_id.eq(model), MEMORY]
        memory_rows.append(
            [
                NAMES[model],
                *[str(int(peaks.le(budget).sum())) for budget in (1.5, 2, 3, 4, 5, 6, 8, 10, 12)],
            ]
        )
    sources = [
        f"Source {digest[:12]} serves {', '.join(NAMES[m] for m in ORDER if m in set(group.model_id))}."
        for digest, group in data.groupby("source_digest")
    ]
    sources.append(
        "The native-B1 fork supports unpadded single-example quality for Qwen/Phi/Granite and rejects larger evaluation batches; its baselines are never pooled with the earlier source."
    )
    budget_grid = sorted(pd.read_csv(frontier_path).posthoc_generation_budget_GiB.unique())
    reference_text = study / "reference/2026-10-19_progress_report.txt"
    reference_doc = Path(__file__).resolve().parents[1] / "2026-10-19_progress_report.docx"
    reference = None
    if reference_text.is_file():
        reference = {"extracted_text_sha256": sha256(reference_text)}
        if reference_doc.is_file():
            reference["document_sha256"] = sha256(reference_doc)
            require(
                reference["document_sha256"]
                == "90a33547d0aae639db2d84be22a1eca3ac64a99f2b10cd8961d4900ee408935c",
                "Internal reference document changed",
            )
    values = {
        "MODE": "Preliminary initial-only rendering"
        if repeated is None
        else "Final collected replication summary",
        "INITIAL_COUNT": str(len(data)),
        "MEMORY_COUNT": str(int(changes.memory_pct.lt(0).sum())),
        "ENERGY_COUNT": str(int(changes.energy_pct.lt(0).sum())),
        "LATENCY_COUNT": str(int(changes.latency_pct.lt(0).sum())),
        "CONTROLS": table_rows(controls),
        "CHANGES": table_rows(
            [
                [
                    NAMES[row.model],
                    f"{row.memory_pct:+.1f}",
                    f"{row.energy_pct:+.1f}",
                    f"{row.latency_pct:+.1f}",
                    f"{row.delta_ppl:+.3f}",
                ]
                for row in changes.itertuples()
            ]
        ),
        "MEMORY_BUDGETS": table_rows(memory_rows),
        "FINE_GRID": ", ".join(f"{n:g}" for n in budget_grid),
        "REPLICATION": replication_text(repeated, exclusions),
        "SOURCES": tex(" ".join(sources)),
        "NSIGHT": table_rows(
            [
                [
                    row.label,
                    f"{row.ncu_first_decode_dram_total_bytes_per_output_token / 1e9:.3f}",
                    f"{row.nsys_kernel_calls_full_generation:,}",
                    f"{row.nsys_summed_kernel_gpu_ms_full_generation:.2f}",
                ]
                for row in nsight.itertuples()
            ]
        ),
        "RELATED": INTERNAL_REFERENCE if reference is not None else "",
    }
    source = TEMPLATE
    for key, value in values.items():
        source = source.replace("@@" + key + "@@", value)
    require("@@" not in source, "Unfilled report template marker")
    (output / "report.tex").write_text(source)
    inputs = [initial, nsight_path, nsight_figure, frontier_path]
    if repeated is not None:
        inputs.extend([repeat_path, repeat_acquisitions, exclusions_path])
        repeat_manifest = study / "processed/repeated-summary/input-manifest.json"
        if repeat_manifest.is_file():
            inputs.append(repeat_manifest)
    if reference is not None:
        inputs.append(reference_text)
    for name in ("run-context.json", "combined-initial/source-index.json"):
        path = study / name
        if path.is_file():
            inputs.append(path)
    for path in (initial, nsight_path, repeat_path):
        if path.is_file():
            destination = output / "data" / path.name
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, destination)
    manifest = {
        "mode": values["MODE"],
        "initial_heldout_rows": len(data),
        "inputs": {str(path.relative_to(study)): sha256(path) for path in inputs},
        "builder_sha256": sha256(Path(__file__)),
        "report_tex_sha256": sha256(output / "report.tex"),
        "figures": {p.name: sha256(p) for p in directory.glob("*.pdf")},
        "pdf_compiled": False,
        "internal_reference": reference,
        "final_eligible_acquisitions": int(repeated.n_performance_acquisitions.sum())
        if repeated is not None
        else None,
        "final_excluded_acquisitions": len(exclusions) if exclusions is not None else None,
    }
    if not args.tex_only:
        require(
            shutil.which("latexmk"), "latexmk is unavailable; source is prepared, use --tex-only"
        )
        completed = subprocess.run(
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
        (output / "build.log").write_text(completed.stdout + completed.stderr)
        require(completed.returncode == 0, "PDF compilation failed; inspect output/build.log")
        manifest.update(
            pdf_compiled=True,
            pdf_sha256=sha256(output / "report.pdf"),
            pdf_bytes=(output / "report.pdf").stat().st_size,
        )
    (output / "build-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(output),
                "mode": values["MODE"],
                "pdf_compiled": manifest["pdf_compiled"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
