"""CPU-only mixed-policy inventory and training-only block-upgrade selection.

No model loading, SSH, GPU execution or heldout-driven policy selection occurs here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

GIB = 2**30
BLOCK = re.compile(r"^(.*?(?:layers|blocks|h)\.\d+)(?:\.|$)")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def read_rows(path):
    rows, seen = [], set()
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        identity = digest(row)
        if identity in seen:
            continue
        seen.add(identity)
        row["_input_line"] = number
        rows.append(row)
    return rows


def specification(results_path, row):
    parent = Path(results_path).resolve().parent
    job = row.get("study_job_id", "")
    campaign = row.get("campaign", "")
    paths = [
        parent / "jobs" / job / "spec.json",
        parent / "campaigns" / campaign / "jobs" / job / "spec.json",
    ]
    for path in paths:
        if path.is_file():
            return json.loads(path.read_text()), path
    return {}, None


def peak_bytes(memory):
    fields = (
        "allocator_peak_bytes",
        "allocator_peak_reserved_bytes",
        "nvml_sampled_process_peak_bytes",
    )
    values = [memory.get(key) for key in fields]
    return max(values) if all(finite(value) and value >= 0 for value in values) else None


def kept_blocks(row):
    recipe = row.get("configuration", {}).get("recipe", {})
    return sorted(
        recipe.get("keep_modules", row.get("applied_policy", {}).get("requested_keep_modules", []))
    )


def identity_key(row):
    config = row["configuration"]
    ppl = row["quality"]["ppl"]
    return digest(
        {
            key: config.get(key)
            for key in (
                "model",
                "device",
                "runtime",
                "workload",
                "quality_protocol",
                "source_digest",
                "data_sha256",
            )
        }
        | {
            "campaign": row.get("campaign"),
            "token_ids_sha256": ppl.get("token_ids_sha256"),
            "scored_tokens": ppl.get("scored_tokens"),
        }
    )


def save_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["status"]
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def inventory(results_path, rows):
    acquisitions, phases = [], []
    for row in rows:
        config = row.get("configuration", {})
        model = config.get("model", {}).get("id")
        workload = config.get("workload", {})
        recipe = config.get("recipe", {})
        quality = row.get("quality", {}).get("ppl", {})
        spec, _path = specification(results_path, row)
        measurements = row.get("measurements", [])
        valid = bool(
            measurements
            and row.get("energy_isolated")
            and row.get("energy_probe", {}).get("available")
        ) and all(
            item.get("total_energy", {}).get("valid")
            and finite(item.get("total_energy", {}).get("raw_j"))
            and item["total_energy"]["raw_j"] > 0
            and finite(item.get("output_tokens"))
            and item["output_tokens"] > 0
            for item in measurements
        )
        total_tokens = sum(item.get("output_tokens", 0) for item in measurements)
        peak = peak_bytes(row.get("memory", {}))
        phase_peaks = {
            phase: (
                peak_bytes(memory)
                if isinstance(memory, dict) and not memory.get("skipped")
                else None
            )
            for phase, memory in row.get("phase_memory", {}).items()
        }
        latencies = sorted(
            item["request_s"] for item in measurements if finite(item.get("request_s"))
        )
        median = (
            (
                latencies[len(latencies) // 2]
                if len(latencies) % 2
                else sum(latencies[len(latencies) // 2 - 1 : len(latencies) // 2 + 1]) / 2
            )
            if latencies
            else None
        )
        acquisitions.append(
            {
                "study_job_id": row.get("study_job_id"),
                "task_id": row.get("task_id"),
                "campaign": row.get("campaign"),
                "evaluation_stage": row.get("evaluation_stage"),
                "comparison_group": identity_key(row)
                if config.get("model") and finite(quality.get("nll"))
                else None,
                "status": row.get("status"),
                "reason": row.get("reason"),
                "model_id": model,
                "recipe": recipe.get("id"),
                "policy_id": recipe.get("policy_id"),
                "kept_blocks": json.dumps(kept_blocks(row)),
                "source_digest": config.get("source_digest"),
                "corpus_sha256": spec.get("corpus_sha256"),
                "corpus_split": spec.get("corpus_split"),
                "batch_size": workload.get("batch_size"),
                "context_length": workload.get("context_length"),
                "quality_batch_matches_workload": config.get("quality_protocol", {}).get(
                    "batch_size", 1
                )
                == workload.get("batch_size"),
                "nll": quality.get("nll"),
                "ppl": quality.get("ppl"),
                "scored_tokens": quality.get("scored_tokens"),
                "observed_whole_worker_peak_GiB": peak / GIB if peak is not None else None,
                "observed_generation_peak_GiB": phase_peaks.get("performance") / GIB
                if phase_peaks.get("performance") is not None
                else None,
                "observed_load_peak_GiB": phase_peaks.get("load") / GIB
                if phase_peaks.get("load") is not None
                else None,
                "observed_ppl_peak_GiB": phase_peaks.get("ppl") / GIB
                if phase_peaks.get("ppl") is not None
                else None,
                "observed_arc_peak_GiB": phase_peaks.get("arc") / GIB
                if phase_peaks.get("arc") is not None
                else None,
                "actual_admission_cap_GiB": row.get("max_vram_gib", spec.get("max_vram_gib")),
                "request_GPU_J_per_output_token": sum(
                    item["total_energy"]["raw_j"] for item in measurements
                )
                / total_tokens
                if valid
                else None,
                "request_p50_ms": median * 1000 if median is not None else None,
                "performance_requests": len(measurements),
                "policy_verified": row.get("applied_policy", {}).get("verified"),
                "cleanup_verified": row.get("cleanup_verified"),
            }
        )
        for phase, memory in row.get("phase_memory", {}).items():
            if not isinstance(memory, dict):
                continue
            phase_peak = None if memory.get("skipped") else peak_bytes(memory)
            phases.append(
                {
                    "study_job_id": row.get("study_job_id"),
                    "model_id": model,
                    "policy_id": recipe.get("policy_id", recipe.get("id")),
                    "evaluation_stage": row.get("evaluation_stage"),
                    "phase": phase,
                    "peak_GiB": phase_peak / GIB if phase_peak is not None else None,
                    **{
                        key: value
                        for key, value in memory.items()
                        if not isinstance(value, (dict, list))
                    },
                }
            )
    references = {}
    for acquisition in acquisitions:
        if (
            acquisition["status"] == "complete"
            and acquisition["recipe"] == "bf16"
            and acquisition["kept_blocks"] == "[]"
        ):
            references.setdefault(acquisition["comparison_group"], []).append(acquisition)
    for acquisition in acquisitions:
        baseline = references.get(acquisition["comparison_group"], [])
        acquisition["same_checkpoint_baseline_status"] = (
            "matched" if len(baseline) == 1 else "missing_or_ambiguous"
        )
        acquisition["delta_NLL_vs_same_checkpoint_BF16"] = (
            acquisition["nll"] - baseline[0]["nll"]
            if len(baseline) == 1 and finite(acquisition["nll"])
            else None
        )
        acquisition["delta_PPL_vs_same_checkpoint_BF16"] = (
            acquisition["ppl"] - baseline[0]["ppl"]
            if len(baseline) == 1 and finite(acquisition["ppl"])
            else None
        )
    return acquisitions, phases


def select(
    results_path,
    rows,
    *,
    model,
    corpus_sha256,
    budgets=(5, 6, 8, 10, 12),
    keep_counts=(4, 8, 12, 16),
    admission_cap_gib=12,
):
    """Use complete verified calibration rows and per-module resident storage estimates."""
    selected, excluded, evidence_paths = [], [], []
    for row in rows:
        config = row.get("configuration", {})
        if (
            config.get("model", {}).get("id") != model
            or row.get("evaluation_stage") != "calibration"
        ):
            continue
        if row.get("status") != "complete":
            excluded.append(
                {
                    "study_job_id": row.get("study_job_id"),
                    "reason": row.get("reason", row.get("status")),
                }
            )
            continue
        spec, path = specification(results_path, row)
        if (
            not spec
            or spec.get("evaluation_stage") != "calibration"
            or spec.get("corpus_split") != "train"
            or spec.get("corpus_sha256") != corpus_sha256
        ):
            raise ValueError(f"Training provenance missing/mismatched: {row.get('study_job_id')}")
        if not row.get("applied_policy", {}).get("verified"):
            raise ValueError("Policy application is not verified")
        if row.get("energy_isolated") is False and not (
            row.get("shared_calibration_verified") is True
            and row.get("no_performance_or_energy") is True
            and not row.get("measurements")
        ):
            raise ValueError("Nonisolated calibration lacks the gated shared-TRAIN-only proof")
        if config.get("quality_protocol", {}).get("arc_limit", 0) != 0:
            raise ValueError("ARC is not part of training block selection")
        if not finite(row.get("quality", {}).get("ppl", {}).get("nll")):
            raise ValueError("Calibration NLL is missing")
        evidence_paths.append(path)
        selected.append(row)
    baselines = {
        kind: [
            row
            for row in selected
            if row["configuration"]["recipe"]["id"] == kind and not kept_blocks(row)
        ]
        for kind in ("bf16", "nf4")
    }

    if any(len(value) != 1 for value in baselines.values()):
        raise ValueError("Exactly one fresh BF16 and NF4 baseline is required; select one campaign")
    bf16, nf4 = baselines["bf16"][0], baselines["nf4"][0]
    key = identity_key(nf4)
    if any(identity_key(row) != key for row in selected):
        raise ValueError(
            "Source/data/model/quality/workload/campaign identities differ; do not pool"
        )
    costs = {}
    for module in nf4["applied_policy"].get("linear_module_inventory", []):
        match = BLOCK.match(module["name"])
        if not match or module.get("assigned_format") != "nf4":
            continue
        original, quantized = (
            module.get("bf16_weight_bytes"),
            module.get("weight_and_quant_metadata_bytes"),
        )
        if not finite(original) or not finite(quantized) or original < quantized:
            raise ValueError("Verified per-module BF16/NF4 storage costs are unavailable")
        costs[match.group(1)] = costs.get(match.group(1), 0) + int(original - quantized)
    if not costs:
        raise ValueError("No decoder block storage costs were found")
    baseline_peak = peak_bytes(nf4["memory"])
    ranking, seen_blocks = [], set()
    for row in selected:
        blocks = kept_blocks(row)
        if not blocks:
            continue
        if len(blocks) != 1 or blocks[0] not in costs:
            excluded.append(
                {
                    "study_job_id": row.get("study_job_id"),
                    "reason": "not_a_single_inventory_block_upgrade",
                }
            )
            continue
        block = blocks[0]
        if block in seen_blocks:
            raise ValueError(
                "Duplicate single-block acquisitions would select an arbitrary observation"
            )
        seen_blocks.add(block)
        gain = nf4["quality"]["ppl"]["nll"] - row["quality"]["ppl"]["nll"]
        cost = costs[block]
        ranking.append(
            {
                "block": block,
                "study_job_id": row.get("study_job_id"),
                "training_NLL": row["quality"]["ppl"]["nll"],
                "training_NLL_improvement_vs_NF4": gain,
                "training_delta_NLL_vs_same_checkpoint_BF16": row["quality"]["ppl"]["nll"]
                - bf16["quality"]["ppl"]["nll"],
                "predicted_additional_resident_weight_bytes": cost,
                "NLL_improvement_per_MiB": gain / (cost / 2**20) if cost else None,
                "observed_whole_worker_peak_GiB": peak_bytes(row["memory"]) / GIB
                if peak_bytes(row["memory"]) is not None
                else None,
            }
        )
    ranking.sort(
        key=lambda row: (
            -(
                row["NLL_improvement_per_MiB"]
                if row["NLL_improvement_per_MiB"] is not None
                else -math.inf
            ),
            row["block"],
        )
    )
    for rank, row in enumerate(ranking, 1):
        row["rank"] = rank
    candidates = []
    for count in sorted(set(keep_counts)):
        if count <= 0 or count > len(ranking):
            continue
        prefix = ranking[:count]
        kept = [row["block"] for row in prefix]
        extra = sum(row["predicted_additional_resident_weight_bytes"] for row in prefix)
        candidate = {
            "policy_id": f"{model}-train-prefix-{len(kept)}-{digest(kept)[:10]}",
            "posthoc_deployment_budget_grid_GiB": list(budgets),
            "kept_block_count": count,
            "recipe": {"id": "nf4", "keep_modules": kept},
            "actual_admission_cap_GiB": admission_cap_gib,
            "predicted_weight_increment_bytes": extra,
            "baseline_NF4_calibration_worker_peak_GiB": baseline_peak / GIB
            if baseline_peak is not None
            else None,
            "baseline_memory_scope": "Calibration load+training NLL only; serving, ARC and full heldout quality are not measured by this peak",
            "predicted_deployment_peak_GiB": None,
            "deployment_memory_validated": False,
            "measured_combined_policy": False,
            "requires_training_development_validation": True,
            "hard_admission_under_requested_budget_validated": False,
        }
        candidate["recipe"]["policy_id"] = candidate["policy_id"]
        candidates.append(candidate)
    return ranking, {
        "model": model,
        "selection_status": "training_proposals_require_development_and_combined_memory_validation",
        "calibration_corpus_sha256": corpus_sha256,
        "selection_uses_heldout_test": False,
        "shared_TRAIN_calibration_rows": sum(
            row.get("energy_isolated") is False for row in selected
        ),
        "calibration_energy_or_serving_performance_claimed": False,
        "final_selection_frozen": False,
        "baseline_BF16_task": bf16["task_id"],
        "baseline_NF4_task": nf4["task_id"],
        "calibration_identity": key,
        "inventory_decoder_blocks": len(costs),
        "single_blocks_observed": len(ranking),
        "all_blocks_screened": len(ranking) == len(costs),
        "block_cost_definition": "BF16 weight bytes minus observed NF4 packed weight+quantization metadata bytes in baseline module inventory; not runtime peak",
        "cross_module_metadata_storage_may_be_shared": True,
        "deployment_peak_prediction": "Not inferred from calibration high-water marks; serving and full heldout memory require actual later measurements",
        "candidate_method": "Ranked prefixes with4/8/12/16 BF16 blocks, independently development-validated; partial screening is exploratory, not an exhaustive optimum",
        "excluded_rows": excluded,
        "candidate_policies": candidates,
        "input_specification_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(set(evidence_paths))
        },
    }


def heldout_frontiers(acquisitions, budgets):
    """Posthoc serving-memory frontiers; no lower-cap admission claim or selection."""
    groups = {}
    for row in acquisitions:
        if (
            row["status"] == "complete"
            and row["evaluation_stage"] == "heldout"
            and row["quality_batch_matches_workload"]
            and row["policy_verified"]
            and row["cleanup_verified"]
            and all(
                finite(row[key])
                for key in (
                    "delta_NLL_vs_same_checkpoint_BF16",
                    "request_GPU_J_per_output_token",
                    "request_p50_ms",
                    "observed_generation_peak_GiB",
                )
            )
        ):
            groups.setdefault(row["comparison_group"], []).append(row)
    output = []
    axes = ("delta_NLL_vs_same_checkpoint_BF16", "request_GPU_J_per_output_token", "request_p50_ms")
    for _group, members in groups.items():
        for cap in budgets:
            feasible = [row for row in members if row["observed_generation_peak_GiB"] <= cap]
            for row in members:
                fits = row in feasible
                dominated = fits and any(
                    all(other[key] <= row[key] for key in axes)
                    and any(other[key] < row[key] for key in axes)
                    for other in feasible
                )
                output.append(
                    row
                    | {
                        "posthoc_generation_budget_GiB": cap,
                        "observed_generation_fits": fits,
                        "observed_initialization_fits": row["observed_load_peak_GiB"] <= cap
                        if finite(row["observed_load_peak_GiB"])
                        else None,
                        "observed_whole_worker_fits": row["observed_whole_worker_peak_GiB"] <= cap
                        if finite(row["observed_whole_worker_peak_GiB"])
                        else None,
                        "conditional_frontier_member": fits and not dominated,
                        "budget_interpretation": "Observed generation-phase filter on measurements admitted under the recorded actual cap; lower-cap admission is not validated; quality-evaluator buffers are reported separately",
                    }
                )
    return output


def plots(output, acquisitions, phases, ranking):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    if ranking:
        fig, axis = plt.subplots(figsize=(10, 4))
        axis.bar(
            [row["block"].split(".")[-1] for row in ranking],
            [row["NLL_improvement_per_MiB"] for row in ranking],
        )
        axis.set(
            xlabel="Block index (rank order)",
            ylabel="Training NLL improvement / additional MiB",
            title="Single-block BF16 upgrades from NF4: training-only screen",
        )
        axis.axhline(0, color="gray", linewidth=0.7)
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(figures / f"training-block-ranking.{ext}", dpi=180)
        plt.close(fig)
    heldout = [
        row
        for row in acquisitions
        if row["status"] == "complete"
        and row["evaluation_stage"] == "heldout"
        and finite(row["request_GPU_J_per_output_token"])
    ]
    for model, group in sorted({(row["model_id"], row["comparison_group"]) for row in heldout}):
        members = [
            row for row in heldout if row["model_id"] == model and row["comparison_group"] == group
        ]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for row in members:
            name = row["policy_id"] or row["recipe"]
            axes[0].scatter(row["nll"], row["request_GPU_J_per_output_token"])
            axes[0].annotate(name, (row["nll"], row["request_GPU_J_per_output_token"]), fontsize=6)
            axes[1].scatter(row["observed_generation_peak_GiB"], row["request_p50_ms"])
            axes[1].annotate(
                name, (row["observed_generation_peak_GiB"], row["request_p50_ms"]), fontsize=6
            )
        axes[0].set(
            xlabel="Heldout NLL (same checkpoint only)",
            ylabel="Generation-request GPU J/output token",
        )
        axes[1].set(xlabel="Observed generation-phase peak (GiB)", ylabel="Request p50 (ms)")
        fig.suptitle(model + " — heldout reporting only; not policy selection")
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(
                figures / f"heldout-energy-quality-memory-{model}-{group[:8]}.{ext}", dpi=180
            )
        plt.close(fig)
    if phases:
        valid = [row for row in phases if finite(row["peak_GiB"])]
        if valid:
            fig, axis = plt.subplots(figsize=(max(8, len(valid) * 0.18), 4))
            axis.bar(range(len(valid)), [row["peak_GiB"] for row in valid])
            axis.set_xticks(
                range(len(valid)),
                [f"{row['study_job_id']}:{row['phase']}" for row in valid],
                rotation=90,
                fontsize=5,
            )
            axis.set(
                ylabel="Measured phase peak (GiB)",
                title="Memory scopes: load, performance and teacher-forced quality",
            )
            fig.tight_layout()
            for ext in ("png", "svg"):
                fig.savefig(figures / f"memory-phases.{ext}", dpi=180)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="falcon3-3b")
    parser.add_argument("--calibration-sha256")
    parser.add_argument("--calibration-campaign")
    parser.add_argument("--budgets-gib", type=float, nargs="+", default=[5, 6, 8, 10, 12])
    parser.add_argument("--keep-counts", type=int, nargs="+", default=[4, 8, 12, 16])
    parser.add_argument("--admission-cap-gib", type=float, default=12)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.results)
    acquisitions, phases = inventory(args.results, rows)
    save_csv(args.output / "acquisitions.csv", acquisitions)
    save_csv(args.output / "memory-phases.csv", phases)
    save_csv(
        args.output / "heldout-generation-budget-frontiers.csv",
        heldout_frontiers(acquisitions, args.budgets_gib),
    )
    ranking = []
    proposal = None
    if args.calibration_sha256:
        calibration = [
            row
            for row in rows
            if not args.calibration_campaign or row.get("campaign") == args.calibration_campaign
        ]
        ranking, proposal = select(
            args.results,
            calibration,
            model=args.model,
            corpus_sha256=args.calibration_sha256,
            budgets=args.budgets_gib,
            keep_counts=args.keep_counts,
            admission_cap_gib=args.admission_cap_gib,
        )
        save_csv(args.output / "training-block-ranking.csv", ranking)
        (args.output / "candidate-policies.json").write_text(json.dumps(proposal, indent=2) + "\n")
    if not args.no_plots:
        plots(args.output, acquisitions, phases, ranking)
    summary = {
        "raw_rows": len(rows),
        "acquisitions": len(acquisitions),
        "calibration_blocks_ranked": len(ranking),
        "policy_proposals": len(proposal["candidate_policies"]) if proposal else 0,
        "heldout_used_for_selection": False,
        "results_sha256": hashlib.sha256(args.results.read_bytes()).hexdigest(),
        "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "CPU postprocessing only; proposed memory is not measured combined-policy feasibility; energy is GPU-device backend generation-request window",
    }
    (args.output / "analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
