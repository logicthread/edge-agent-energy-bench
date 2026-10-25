"""Report frozen TEST quality and memory without fabricating serving measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GIB = 2**30


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def peak(memory):
    return (
        max(
            memory[key]
            for key in (
                "allocator_peak_bytes",
                "allocator_peak_reserved_bytes",
                "nvml_sampled_process_peak_bytes",
            )
        )
        / GIB
    )


def label(row):
    recipe = row["configuration"]["recipe"]
    name = recipe["policy_id"]
    if name == "uniform-bf16":
        return "BF16"
    if name == "uniform-nf4":
        return "NF4"
    if "heuristic-first" in name:
        return "First4"
    if "heuristic-last" in name:
        return "Last4"
    return f"Rank{len(recipe.get('keep_modules', []))}"


def paired_arc(left, right):
    a = {item["id"]: float(item["correct_norm"]) for item in left["quality"]["arc"]["items"]}
    b = {item["id"]: float(item["correct_norm"]) for item in right["quality"]["arc"]["items"]}
    if a.keys() != b.keys():
        raise ValueError("ARC item identities differ")
    differences = np.asarray([a[key] - b[key] for key in sorted(a)])
    draws = (
        np.random.default_rng(0)
        .choice(differences, size=(10000, len(differences)), replace=True)
        .mean(axis=1)
        * 100
    )
    return float(differences.mean() * 100), *[float(x) for x in np.quantile(draws, [0.025, 0.975])]


def save(fig, directory, name, caption):
    fig.text(0.01, 0.005, caption, fontsize=7, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.065, 1, 0.96))
    for extension in ("png", "svg"):
        fig.savefig(
            directory / f"{name}.{extension}", dpi=240, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def analyze(quality_path, train_path, output, figures):
    quality_path, train_path, output, figures = map(
        Path, (quality_path, train_path, output, figures)
    )
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    rows = read_rows(quality_path)
    anchors = read_rows(train_path)
    if not rows or any(
        row.get("status") != "complete"
        or row.get("evaluation_stage") != "frozen_heldout_quality_only"
        for row in rows
    ):
        raise ValueError("Only completed frozen quality-only TEST rows are accepted")
    if any(
        row.get("measurements") or row.get("no_performance_or_energy") is not True for row in rows
    ):
        raise ValueError("Unexpected performance data in quality-only collection")
    reference = next(row for row in rows if label(row) == "BF16")
    model = reference["configuration"]["model"]["id"]
    source = reference["configuration"]["source_digest"]
    matches = [
        row
        for row in anchors
        if row.get("status") == "complete"
        and row.get("configuration", {}).get("model") == reference["configuration"]["model"]
        and row["configuration"].get("source_digest") == source
        and row["configuration"]["recipe"]["id"] == "bf16"
        and not row["configuration"]["recipe"].get("keep_modules")
    ]
    if len(matches) != 1:
        raise ValueError("Need exactly one same-checkpoint/source TRAIN BF16 storage anchor")
    anchor = matches[0]
    anchor_storage = anchor["weights"]["resident_weight_and_quant_metadata_bytes"]
    anchor_modules = {m["name"]: m for m in anchor["applied_policy"]["linear_module_inventory"]}
    points = []
    raw_by_label = {}
    for row in rows:
        config = row["configuration"]
        ppl = row["quality"]["ppl"]
        arc = row["quality"]["arc"]
        if (
            config["model"] != reference["configuration"]["model"]
            or config["source_digest"] != source
        ):
            raise ValueError("Model/source identities differ")
        if (
            not row["applied_policy"]["verified"]
            or ppl["token_ids_sha256"] != reference["quality"]["ppl"]["token_ids_sha256"]
            or arc["item_ids_sha256"] != reference["quality"]["arc"]["item_ids_sha256"]
        ):
            raise ValueError("Policy or quality pairing evidence differs")
        if ppl["scored_tokens"] != 32767 or len(arc["items"]) != 128:
            raise ValueError("Unexpected fixed TEST protocol")
        modules = {m["name"]: m for m in row["applied_policy"]["linear_module_inventory"]}
        if modules.keys() != anchor_modules.keys():
            raise ValueError("Linear inventory identities differ")
        derived = anchor_storage + sum(
            m["weight_and_quant_metadata_bytes"]
            - anchor_modules[name]["weight_and_quant_metadata_bytes"]
            for name, m in modules.items()
        )
        name = label(row)
        if name in raw_by_label:
            raise ValueError("Duplicate policy labels")
        raw_by_label[name] = row
        delta, lo, hi = paired_arc(row, reference)
        points.append(
            {
                "model_id": model,
                "policy": name,
                "policy_id": config["recipe"]["policy_id"],
                "task_id": row["task_id"],
                "kept_BF16_blocks": len(config["recipe"].get("keep_modules", [])),
                "keep_modules": json.dumps(config["recipe"].get("keep_modules", [])),
                "PPL": ppl["ppl"],
                "NLL": ppl["nll"],
                "delta_PPL_vs_same_checkpoint_BF16": ppl["ppl"]
                - reference["quality"]["ppl"]["ppl"],
                "delta_NLL_vs_same_checkpoint_BF16": ppl["nll"]
                - reference["quality"]["ppl"]["nll"],
                "ARC_normalized_accuracy": arc["acc_norm"],
                "ARC_correct_of128": sum(item["correct_norm"] for item in arc["items"]),
                "ARC_delta_pp_vs_BF16": delta,
                "ARC_paired_item_ci_low_pp": lo,
                "ARC_paired_item_ci_high_pp": hi,
                "derived_resident_weight_metadata_bytes": derived,
                "derived_resident_weight_metadata_GiB": derived / GIB,
                "storage_scope": "DERIVED: same-source TRAIN BF16 full-storage anchor + actual linear inventory differences; not direct quality-worker weight measurement or serving VRAM",
                "whole_quality_worker_peak_GiB": peak(row["memory"]),
                "load_peak_GiB": peak(row["phase_memory"]["load"]),
                "PPL_phase_peak_GiB": peak(row["phase_memory"]["ppl"]),
                "ARC_phase_peak_GiB": peak(row["phase_memory"]["arc"]),
                "actual_self_cap_GiB": row["max_vram_gib"],
                "test_targets": ppl["scored_tokens"],
                "ARC_items": len(arc["items"]),
                "plan_sha256": row["frozen_selection_proof"]["plan_sha256"],
                "source_digest": source,
                "energy_or_latency_available": False,
                "generation_memory_available": False,
            }
        )
    order = {
        name: index
        for index, name in enumerate(
            ("BF16", "NF4", "Rank4", "Rank8", "Rank12", "Rank16", "First4", "Last4")
        )
    }
    frame = pd.DataFrame(points).sort_values("policy", key=lambda column: column.map(order))
    frame.to_csv(output / "quality-storage-memory.csv", index=False)
    comparisons = []
    for other in ("First4", "Last4"):
        left, right = raw_by_label["Rank4"], raw_by_label[other]
        delta, lo, hi = paired_arc(left, right)
        comparisons.append(
            {
                "model_id": model,
                "left": "Rank4",
                "right": other,
                "BF16_kept_blocks_each": 4,
                "PPL_difference_left_minus_right": left["quality"]["ppl"]["ppl"]
                - right["quality"]["ppl"]["ppl"],
                "PPL_change_pct": 100
                * (left["quality"]["ppl"]["ppl"] / right["quality"]["ppl"]["ppl"] - 1),
                "ARC_delta_pp_left_minus_right": delta,
                "ARC_paired_item_ci_low_pp": lo,
                "ARC_paired_item_ci_high_pp": hi,
                "same_derived_storage": frame.set_index("policy").loc[
                    "Rank4", "derived_resident_weight_metadata_bytes"
                ]
                == frame.set_index("policy").loc[other, "derived_resident_weight_metadata_bytes"],
                "interpretation": "Frozen TEST reporting only; no policy selection or energy/deployment inference",
            }
        )
    pd.DataFrame(comparisons).to_csv(output / "equal-four-block-comparisons.csv", index=False)
    plt.rcParams.update(
        {
            "font.size": 9,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    colors = {"BF16": "#374151", "NF4": "#d97706", "First4": "#a16207", "Last4": "#7c3aed"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for row in frame.itertuples():
        color = colors.get(row.policy, "#2563eb")
        for axis, y in ((axes[0], row.PPL), (axes[1], row.ARC_normalized_accuracy * 100)):
            axis.scatter(
                row.derived_resident_weight_metadata_GiB,
                y,
                color=color,
                s=45,
                marker="s" if row.policy in colors else "o",
            )
            axis.annotate(
                row.policy,
                (row.derived_resident_weight_metadata_GiB, y),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=7,
            )
    axes[0].set(ylabel="TEST perplexity (lower is better)")
    axes[1].set(ylabel="Token-length-normalized ARC-Easy\nsubset accuracy (%)")
    for axis in axes:
        axis.set_xlabel("Derived resident weights + quant metadata (GiB)")
        axis.grid(alpha=0.2)
    fig.suptitle(model + ": frozen quality-only policies")
    save(
        fig,
        figures,
        f"{model}-quality-vs-derived-storage",
        "32,767 teacher-forced TEST targets / 128 ARC items. Storage is derived from TRAIN BF16 storage + linear differences; not serving VRAM. No energy/latency measured.",
    )
    fig, axis = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(frame))
    width = 0.19
    for i, (field, name) in enumerate(
        (
            ("load_peak_GiB", "Load"),
            ("PPL_phase_peak_GiB", "WikiText evaluator"),
            ("ARC_phase_peak_GiB", "ARC evaluator"),
            ("whole_quality_worker_peak_GiB", "Whole quality worker"),
        )
    ):
        axis.bar(x + (i - 1.5) * width, frame[field], width, label=name)
    axis.set_xticks(x, frame.policy, rotation=25)
    axis.set(
        ylabel="Actual observed GPU memory peak (GiB)",
        title=model + ": load and teacher-forced evaluation scopes",
    )
    axis.axhline(8, color="#64748b", linestyle="--", linewidth=0.8, label="Actual 8 GiB self-limit")
    axis.legend(ncol=3, fontsize=7)
    axis.grid(axis="y", alpha=0.2)
    save(
        fig,
        figures,
        f"{model}-load-quality-memory",
        "Max of framework allocated/reserved and 50 ms sampled NVML process peaks. These are load/evaluator peaks; generation was not run and deployment fit is not established.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    equal = frame.set_index("policy").loc[["Rank4", "First4", "Last4"]]
    axes[0].bar(equal.index, equal.PPL, color=[colors.get(name, "#2563eb") for name in equal.index])
    axes[0].axhline(
        reference["quality"]["ppl"]["ppl"], color="#374151", linestyle="--", label="BF16 reference"
    )
    axes[0].legend(fontsize=7)
    axes[0].set_ylabel("TEST perplexity")
    axes[1].bar(
        equal.index,
        equal.ARC_correct_of128,
        color=[colors.get(name, "#2563eb") for name in equal.index],
    )
    axes[1].set_ylabel("Correct normalized ARC choices (of 128)")
    fig.suptitle(model + ": same four-block BF16 allowance")
    save(
        fig,
        figures,
        f"{model}-equal-four-block-quality",
        "All three policies keep 4 blocks BF16 and share the same derived storage. PPL and ARC tradeoffs differ; paired item-bootstrap intervals are in CSV. No policy was retuned on TEST.",
    )
    manifest = {
        "quality_results": str(quality_path.resolve()),
        "quality_results_sha256": file_sha(quality_path),
        "storage_anchor_results": str(train_path.resolve()),
        "storage_anchor_results_sha256": file_sha(train_path),
        "storage_anchor_task_id": anchor["task_id"],
        "storage_anchor_BF16_bytes": anchor_storage,
        "source_digest": source,
        "policies": len(rows),
        "teacher_forced_targets_each": 32767,
        "ARC_items_each": 128,
        "energy_latency_generation_memory_measured": False,
        "heldout_used_for_selection": False,
        "derived_storage_caveat": "Per-linear quant metadata can share storage; derived values are a static accounting estimate, not measured deployment memory",
        "ARC_uncertainty": "10,000 deterministic paired-item bootstrap resamples; fixed128-item subset, conditional evidence rather than a full benchmark or independent-load interval",
        "script_sha256": file_sha(__file__),
    }
    (output / "quality-analysis.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        frame[
            [
                "policy",
                "PPL",
                "delta_NLL_vs_same_checkpoint_BF16",
                "ARC_correct_of128",
                "derived_resident_weight_metadata_GiB",
                "whole_quality_worker_peak_GiB",
            ]
        ].to_string(index=False)
    )
    return frame, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--train-anchor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.quality, args.train_anchor, args.output, args.figures)


if __name__ == "__main__":
    main()
