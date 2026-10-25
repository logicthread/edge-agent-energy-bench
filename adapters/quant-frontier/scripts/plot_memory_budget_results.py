"""CPU-only plots and descriptive tables for a collected memory-budget study.

Example: .venv/bin/python scripts/plot_memory_budget_results.py \
    --session results/.../unpacked --output results/.../processed

Requires pandas and matplotlib. Reads completed heldout analyzer tables plus their
canonical campaign JSONL; never loads models, accesses SSH or selects policies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ENERGY = "request_GPU_J_per_output_token"
LATENCY = "request_p50_ms"
MEMORY = "observed_generation_peak_GiB"
NLL = "delta_NLL_vs_same_checkpoint_BF16"
KEYS = ["campaign", "study_job_id"]
ARC_KEYS = ["arc_item_ids_sha256", "arc_choice_token_ids_sha256", "arc_protocol"]


def is_true(value):
    return value is True or str(value).lower() == "true"


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson(correct, total):
    """Wilson 95% binomial interval; descriptive, not a between-policy test."""
    if not total:
        return math.nan, math.nan
    z = 1.959963984540054
    p = correct / total
    denominator = 1 + z * z / total
    middle = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return middle - radius, middle + radius


def raw_metrics(row):
    arc = row.get("quality", {}).get("arc", {})
    items = arc.get("items", [])
    tested = len(items)
    correct = sum(item["correct_norm"] is True for item in items)
    raw_correct = sum(item["correct"] is True for item in items)
    consistent = bool(tested) and all(
        isinstance(item.get("correct_norm"), bool) and isinstance(item.get("correct"), bool)
        for item in items
    )
    consistent = (
        consistent
        and finite(arc.get("acc_norm"))
        and math.isclose(arc["acc_norm"], correct / tested, abs_tol=1e-12)
        and finite(arc.get("acc"))
        and math.isclose(arc["acc"], raw_correct / tested, abs_tol=1e-12)
    )
    low, high = wilson(correct, tested) if consistent else (math.nan, math.nan)
    measurements = row.get("measurements", [])
    isolated = row.get("energy_isolated") is True
    energy_valid = (
        bool(measurements) and isolated and row.get("energy_probe", {}).get("available") is True
    )
    energy_valid = energy_valid and all(
        item.get("total_energy", {}).get("valid") is True
        and finite(item.get("total_energy", {}).get("raw_j"))
        and item["total_energy"]["raw_j"] > 0
        and finite(item.get("output_tokens"))
        and item["output_tokens"] > 0
        for item in measurements
    )
    return {
        "raw_energy_isolated": isolated,
        "raw_request_energy_valid": bool(energy_valid),
        "arc_acc": arc.get("acc") if consistent else None,
        "arc_acc_norm": arc.get("acc_norm") if consistent else None,
        "arc_correct": raw_correct if consistent else None,
        "arc_correct_norm": correct if consistent else None,
        "arc_tested": tested if consistent else None,
        "arc_wilson95_low": low,
        "arc_wilson95_high": high,
        "arc_item_ids_sha256": arc.get("item_ids_sha256"),
        "arc_choice_token_ids_sha256": arc.get("choice_token_ids_sha256"),
        "arc_protocol": arc.get("protocol"),
        "arc_counts_verified": consistent,
    }


def load_study(session):
    acquisitions, published_frontiers, inputs = [], [], []
    paths = sorted((session / "analysis").glob("*/heldout/acquisitions.csv"))
    if not paths:
        raise ValueError("No per-model heldout acquisition tables found under session/analysis")
    for path in paths:
        frame = pd.read_csv(path)
        frame = frame.loc[frame["evaluation_stage"].eq("heldout")].copy()
        if frame.empty:
            continue
        if frame.duplicated(KEYS).any():
            raise ValueError(f"Duplicate acquisition identities: {path}")
        raw = []
        for campaign in frame["campaign"].unique():
            raw_path = session / "campaigns" / campaign / "results.jsonl"
            rows = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
            identities = set()
            for row in rows:
                key = (row.get("campaign"), row.get("study_job_id"))
                if key in identities:
                    raise ValueError(f"Duplicate raw acquisition identity: {key}")
                identities.add(key)
                if row.get("evaluation_stage") == "heldout":
                    raw.append(dict(zip(KEYS, key, strict=True)) | raw_metrics(row))
            inputs.append({"path": str(raw_path.relative_to(session)), "sha256": sha256(raw_path)})
        frame = frame.merge(
            pd.DataFrame(raw), on=KEYS, how="left", validate="one_to_one", indicator=True
        )
        if not frame["_merge"].eq("both").all():
            raise ValueError(f"Acquisition table has no matching raw heldout record: {path}")
        frame = frame.drop(columns="_merge")
        baseline_counts = (
            frame.loc[
                frame["status"].eq("complete")
                & frame["recipe"].eq("bf16")
                & frame["kept_blocks"].eq("[]")
            ]
            .groupby("comparison_group")
            .size()
        )
        frame["unique_bf16_reference"] = frame["comparison_group"].map(baseline_counts).eq(1)
        frame["joint_metric_eligible"] = (
            frame["status"].eq("complete")
            & frame["same_checkpoint_baseline_status"].eq("matched")
            & frame["unique_bf16_reference"]
            & frame["quality_batch_matches_workload"].map(is_true)
            & frame["policy_verified"].map(is_true)
            & frame["cleanup_verified"].map(is_true)
            & frame["raw_request_energy_valid"].map(is_true)
        )
        for column in [ENERGY, LATENCY, MEMORY, NLL, "ppl", "nll"]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame["joint_metric_eligible"] &= frame[column].map(finite)
        acquisitions.append(frame)
        frontier_path = path.parent / "heldout-generation-budget-frontiers.csv"
        published = pd.read_csv(frontier_path)
        if "posthoc_generation_budget_GiB" not in published:
            raise ValueError(f"No eligible frontier rows: {frontier_path}")
        published_frontiers.append(published)
        inputs.extend(
            {"path": str(p.relative_to(session)), "sha256": sha256(p)}
            for p in (path, frontier_path)
        )
    combined = pd.concat(acquisitions, ignore_index=True)
    if combined.duplicated(KEYS).any():
        raise ValueError("Acquisitions are duplicated across model analysis tables")
    return combined, pd.concat(published_frontiers, ignore_index=True), inputs


def arc_eligible(frame):
    return frame.loc[frame["arc_counts_verified"] & frame[ARC_KEYS].notna().all(axis=1)].copy()


def arc_group_tag(keys):
    return hashlib.sha256(json.dumps(list(keys), sort_keys=True).encode()).hexdigest()[:8]


def frontier_table(frame, budgets, *, arc=False):
    """Recompute exact empirical dominance per protocol, retaining infeasible rows."""
    data = frame.loc[frame["joint_metric_eligible"]].copy()
    grouping = ["model_id", "comparison_group"]
    axes = [NLL, ENERGY, LATENCY]
    if arc:
        data = arc_eligible(data)
        data["negative_arc_acc_norm"] = -data["arc_acc_norm"]
        axes = ["negative_arc_acc_norm", ENERGY, LATENCY]
        grouping += ARC_KEYS
    tables = []
    for _, group in data.groupby(grouping, dropna=False):
        for budget in budgets:
            current = group.copy()
            current["posthoc_generation_budget_GiB"] = budget
            current["observed_generation_fits"] = current[MEMORY].le(budget)
            feasible = current.loc[current["observed_generation_fits"]]
            values = feasible[axes].to_numpy(dtype=float)
            frontier = {}
            for index, row in feasible.iterrows():
                value = row[axes].to_numpy(dtype=float)
                frontier[index] = not bool(
                    ((values <= value).all(axis=1) & (values < value).any(axis=1)).any()
                )
            current["conditional_frontier_member"] = [
                frontier.get(index, False) for index in current.index
            ]
            current["frontier_quality_objective"] = (
                "ARC normalized accuracy" if arc else "NLL delta versus same-checkpoint BF16"
            )
            tables.append(current)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def compact_label(row):
    value = row.get("policy_id")
    value = str(value) if pd.notna(value) else str(row["recipe"])
    ranked = re.search(r"-train-prefix-(\d+)-", value)
    if ranked:
        return f"ranked {ranked.group(1)}"
    return {
        "uniform-bf16": "BF16",
        "uniform-nf4": "NF4",
        "heuristic-first-4": "first 4",
        "heuristic-last-4": "last 4",
    }.get(value, value)


def save_figure(fig, stem):
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(stem.with_suffix("." + extension), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plots(frame, nll_frontiers, arc_frontiers, directory):
    directory.mkdir(parents=True, exist_ok=True)
    eligible = frame.loc[frame["joint_metric_eligible"]]
    for (model, group), rows in eligible.groupby(["model_id", "comparison_group"]):
        stem = f"{model}-{group[:8]}"
        relationships = [
            (
                "nll",
                ENERGY,
                "Heldout negative log-likelihood",
                "GPU J / output token",
                "energy-nll",
            ),
            ("ppl", ENERGY, "Heldout perplexity", "GPU J / output token", "energy-perplexity"),
            (
                "ppl",
                LATENCY,
                "Heldout perplexity",
                "Generation request p50 (ms)",
                "latency-perplexity",
            ),
            (
                MEMORY,
                "ppl",
                "Observed serving peak (GiB)",
                "Heldout perplexity",
                "serving-memory-perplexity",
            ),
        ]
        for x, y, xlabel, ylabel, name in relationships:
            fig, axis = plt.subplots(figsize=(8, 5))
            for _, row in rows.loc[rows[x].notna() & rows[y].notna()].iterrows():
                axis.scatter(row[x], row[y], s=45)
                axis.annotate(
                    compact_label(row),
                    (row[x], row[y]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7,
                )
            axis.set(xlabel=xlabel, ylabel=ylabel, title=f"{model}: frozen heldout policies")
            axis.grid(alpha=0.2)
            save_figure(fig, directory / f"{stem}-{name}")
        memory_columns = [
            "observed_generation_peak_GiB",
            "observed_load_peak_GiB",
            "observed_ppl_peak_GiB",
            "observed_arc_peak_GiB",
        ]
        memory = rows.set_index(rows.apply(compact_label, axis=1))[memory_columns].copy()
        memory.columns = ["Serving", "Initialization", "PPL evaluation", "ARC evaluation"]
        fig, axis = plt.subplots(figsize=(10, 5))
        memory.plot.bar(ax=axis, width=0.8)
        axis.set(
            xlabel="Policy",
            ylabel="Observed phase peak (GiB)",
            title=f"{model}: separate memory scopes",
        )
        axis.tick_params(axis="x", labelsize=7, rotation=30)
        save_figure(fig, directory / f"{stem}-memory-phases")
    for keys, rows in arc_eligible(eligible).groupby(
        ["model_id", "comparison_group", *ARC_KEYS], dropna=False
    ):
        model, group, *arc_identity = keys
        tag = arc_group_tag(arc_identity)
        stem = f"{model}-{group[:8]}-arc-{tag}"
        for y, ylabel, name in (
            (ENERGY, "GPU J / output token", "energy-arc"),
            (LATENCY, "Generation request p50 (ms)", "latency-arc"),
        ):
            fig, axis = plt.subplots(figsize=(8, 5))
            for _, row in rows.iterrows():
                axis.scatter(row["arc_acc_norm"], row[y], s=45)
                axis.annotate(
                    compact_label(row),
                    (row["arc_acc_norm"], row[y]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7,
                )
            axis.set(
                xlabel="ARC-Easy normalized accuracy (fraction)",
                ylabel=ylabel,
                title=f"{model}: identical ARC item/token/protocol group {tag}",
            )
            axis.grid(alpha=0.2)
            save_figure(fig, directory / f"{stem}-{name}")
    for title, tables, slug in (
        ("NLL", nll_frontiers, "nll"),
        ("ARC normalized accuracy", arc_frontiers, "arc"),
    ):
        if tables.empty:
            continue
        # Keep protocol groups separate even if multiple protocols share a model name.
        grouping = ["model_id", "comparison_group"] + (ARC_KEYS if slug == "arc" else [])
        for keys, rows in tables.groupby(grouping, dropna=False):
            model, group, *arc_identity = keys
            suffix = "-" + arc_group_tag(arc_identity) if arc_identity else ""
            summary = rows.groupby("posthoc_generation_budget_GiB")[
                ["observed_generation_fits", "conditional_frontier_member"]
            ].sum()
            summary.columns = ["Observed serving fit", "Empirical Pareto member"]
            fig, axis = plt.subplots(figsize=(8, 4))
            summary.plot.bar(ax=axis)
            axis.set(
                xlabel="Posthoc serving-memory budget (GiB)",
                ylabel="Configuration count",
                title=f"{model}: {title}–energy–latency{suffix}",
            )
            axis.tick_params(axis="x", rotation=0)
            save_figure(fig, directory / f"{model}-{group[:8]}-{slug}{suffix}-budget-counts")


def insights(frame, frontiers, arc_frontiers, inputs):
    lines = [
        "# Memory-budget study findings",
        "",
        "These are descriptive measurements of frozen policies, grouped by checkpoint and protocol.",
        "",
    ]
    for (model, group), rows in frame.groupby(["model_id", "comparison_group"], dropna=False):
        valid = rows.loc[rows["joint_metric_eligible"]]
        lines += [
            f"## {model} ({str(group)[:8]})",
            "",
            f"{len(valid)} of {len(rows)} heldout acquisitions pass the joint quality, policy, cleanup, baseline and isolated-energy checks.",
            "",
        ]
        if valid.empty:
            continue
        baseline = valid.loc[valid["recipe"].eq("bf16") & valid["kept_blocks"].eq("[]")]
        lines.append(
            f"Observed serving memory spans {valid[MEMORY].min():.3f}–{valid[MEMORY].max():.3f} GiB; initialization and evaluator peaks are separate columns."
        )
        lines.append("")
        for column, label, unit in [
            (ENERGY, "Lowest measured generation energy", "J/output token"),
            (LATENCY, "Lowest measured request p50", "ms"),
        ]:
            best = valid.loc[valid[column].idxmin()]
            lines.append(
                f"- {label}: **{compact_label(best)}**, {best[column]:.4g} {unit}; heldout PPL {best['ppl']:.4f}."
            )
        if len(baseline) == 1:
            base = baseline.iloc[0]
            lines.append(
                f"- Same-checkpoint BF16 reference: PPL {base['ppl']:.4f}, {base[ENERGY]:.4g} J/output token, serving peak {base[MEMORY]:.3f} GiB."
            )
        for _, row in valid.loc[valid["arc_counts_verified"]].iterrows():
            lines.append(
                f"- ARC-Easy {compact_label(row)}: {int(row['arc_correct_norm'])}/{int(row['arc_tested'])} normalized correct ({100 * row['arc_acc_norm']:.2f}%; Wilson95% {100 * row['arc_wilson95_low']:.1f}–{100 * row['arc_wilson95_high']:.1f}%)."
            )
        subset = (
            frontiers.loc[frontiers["model_id"].eq(model) & frontiers["comparison_group"].eq(group)]
            if not frontiers.empty
            else frontiers
        )
        lines.append("")
        for budget, table in subset.groupby("posthoc_generation_budget_GiB"):
            names = (
                ", ".join(
                    table.loc[table["conditional_frontier_member"]].apply(compact_label, axis=1)
                )
                or "none"
            )
            lines.append(
                f"- {budget:g} GiB: {int(table['observed_generation_fits'].sum())} serving fits; NLL–energy–latency frontier: {names}."
            )
        lines.append("")
    lines += [
        "## Interpretation limits",
        "",
        "- Policies were proposed from fresh TRAIN single-block sensitivity per added weight byte. Separate TRAIN development verifies completion/evidence; it does not rerank or prune the four predeclared mixed candidates. Heldout data is reporting only.",
        "- NF4 applies to eligible decoder linear modules. Selected decoder blocks remain BF16; embeddings, output head and normalization modules retain their protected native precision. This is a block-level NF4/BF16 search, not an exhaustive search over quantization formats or individual parameters.",
        "- NLL frontiers minimize NLL delta, GPU J/output token and request p50 within the same checkpoint/protocol. The separate ARC frontiers maximize normalized accuracy while minimizing energy and latency, and require identical ARC items, token identities and protocol. They are empirical frontiers among measured candidates, not global optima.",
        "- Acquisition scalar values are read from the published analyzer CSVs; raw JSONL rechecks energy eligibility and ARC item counts. The eligibility-checked frontier table recomputes dominance but does not independently recompute every published acquisition metric.",
        "- A unique fresh BF16 baseline must match checkpoint, data/tokens, device/runtime, workload, source and quality protocol. No cross-model PPL comparison or missing-baseline subtraction is performed.",
        "- Energy is the isolated GPU-device backend generation-request window, excluding outer host/service overhead. It is not whole-system energy or an externally calibrated power result. Ten requests, if present, are repeated performance measurements of one acquisition, not ten independent quality evaluations.",
        "- Budgets filter observed generation-phase peaks measured under the recorded worker cap. They do not establish initialization or hard admission under each smaller cap. Memory is the maximum of allocator, reserved-allocator and sampled process peaks; NVML sampling may miss short transients.",
        "- ARC-Easy is a subset result. Wilson intervals describe each subset proportion; they are not paired significance tests. Small accuracy or performance differences need replication before strong claims.",
        *(
            [
                "- The vendor Gemma QAT checkpoint targeted Q4_0 during training; these measurements apply NF4/BF16 to its exported weights. This is quantization transfer, not a controlled same-data/same-compute PTQ-versus-QAT training experiment."
            ]
            if frame["model_id"].eq("gemma3-1b-qat").any()
            else []
        ),
        "- Exact measured Pareto membership is sensitive to noise. No confidence-bound dominance or search over every layer assignment was attempted.",
        "",
        f"Inputs are hashed in `input-manifest.json` ({len(inputs)} files); raw measurements remain in the collected session.",
        f"ARC frontier rows available: {len(arc_frontiers)}.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--budgets-gib", type=float, nargs="+", help="Optional additional posthoc memory grid"
    )
    args = parser.parse_args(argv)
    frame, published, inputs = load_study(args.session)
    budgets = sorted(
        {
            float(value)
            for value in (args.budgets_gib or published["posthoc_generation_budget_GiB"].unique())
        }
    )
    if not budgets or not all(finite(value) and value > 0 for value in budgets):
        raise ValueError("Posthoc budgets must be finite positive GiB values")
    nll_frontiers = frontier_table(frame, budgets)
    arc_frontiers = frontier_table(frame, budgets, arc=True)
    args.output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(args.output / "heldout-acquisitions.csv", index=False)
    published.to_csv(args.output / "published-nll-frontiers.csv", index=False)
    nll_frontiers.to_csv(args.output / "eligibility-checked-nll-frontiers.csv", index=False)
    arc_frontiers.to_csv(args.output / "arc-frontiers.csv", index=False)
    (args.output / "input-manifest.json").write_text(
        json.dumps(
            {
                "session": str(args.session),
                "files": inputs,
                "script_sha256": sha256(__file__),
                "posthoc_budgets_gib": budgets,
            },
            indent=2,
        )
        + "\n"
    )
    plots(frame, nll_frontiers, arc_frontiers, args.output / "figures")
    (args.output / "FINDINGS.md").write_text(insights(frame, nll_frontiers, arc_frontiers, inputs))
    print(
        json.dumps(
            {
                "heldout_acquisitions": len(frame),
                "joint_eligible": int(frame["joint_metric_eligible"].sum()),
                "figures": len(list((args.output / "figures").glob("*.png"))),
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
