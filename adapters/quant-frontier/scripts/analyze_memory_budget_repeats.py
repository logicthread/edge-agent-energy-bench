"""CPU-only variability summaries of repeated frozen-policy acquisitions.

Each campaign gets its own fresh BF16 reference. Repeated observations of the
same quality items never increase the number of independent accuracy examples.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ENERGY = "request_GPU_J_per_output_token"
LATENCY = "request_p50_ms"
MEMORY = "observed_generation_peak_GiB"
NLL = "delta_NLL_vs_same_checkpoint_BF16"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def hash_string(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def inventory_function():
    path = Path(__file__).with_name("analyze_mixed_precision_study.py")
    spec = importlib.util.spec_from_file_location("repeated_policy_inventory", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.inventory


def logical_namespace(session):
    config = json.loads((session / "workflow-config.json").read_text())
    if config.get("session"):
        return str(Path(config["session"]))
    require(
        config.get("output_root") and config.get("slot_start"), "Session namespace metadata absent"
    )
    start = datetime.fromisoformat(config["slot_start"].replace("Z", "+00:00"))
    return str(Path(config["output_root"]) / start.strftime("slot-%Y%m%d-%H%M"))


def quality_identity(row):
    ppl, arc = row["quality"]["ppl"], row["quality"]["arc"]
    return {
        "ppl_token_ids_sha256": ppl["token_ids_sha256"],
        "scored_tokens": ppl["scored_tokens"],
        "arc_item_ids_sha256": arc["item_ids_sha256"],
        "arc_choice_token_ids_sha256": arc["choice_token_ids_sha256"],
        "arc_protocol": arc["protocol"],
    }


def common_identity(row):
    # applied_policy_hash is derived from the recipe and must leave the common
    # policy-comparison key with it; the full configuration_id still groups repeats.
    config = {
        k: v for k, v in row["configuration"].items() if k not in {"recipe", "applied_policy_hash"}
    }
    return digest({"configuration_except_policy": config, "quality": quality_identity(row)})


def exclusion_reason(row):
    if row.get("status") != "complete":
        return "status_" + str(row.get("status"))
    config = row.get("configuration", {})
    require(
        isinstance(config, dict) and row.get("configuration_id") == digest(config),
        "Raw configuration_id does not hash its full configuration",
    )
    require(
        all(
            config.get(key)
            for key in (
                "model",
                "device",
                "runtime",
                "workload",
                "quality_protocol",
                "source_digest",
                "data_sha256",
            )
        ),
        "Complete raw configuration provenance required",
    )
    if (
        row.get("cleanup_verified") is not True
        or row.get("applied_policy", {}).get("verified") is not True
    ):
        return "policy_or_cleanup_unverified"
    if (
        row.get("energy_isolated") is not True
        or row.get("energy_probe", {}).get("available") is not True
    ):
        return "energy_not_isolated_or_available"
    if (
        row.get("no_performance_or_energy") is True
        or config.get("allow_shared_calibration") is True
    ):
        return "shared_or_quality_only_acquisition"
    batch = config["workload"]["batch_size"]
    require(
        isinstance(batch, int) and not isinstance(batch, bool) and batch > 0,
        "Integer workload batch required",
    )
    if (
        row.get("quality_batch_verified") is not True
        or config["quality_protocol"].get("batch_size") != batch
    ):
        return "quality_batch_does_not_match_workload"
    applied = dict(row["applied_policy"])
    policy_hash = applied.pop("policy_hash", None)
    require(
        policy_hash
        == config.get("applied_policy_hash")
        == digest({"recipe": config["recipe"], "applied": applied}),
        "Applied policy hash differs from the full configuration",
    )
    ppl, arc = row.get("quality", {}).get("ppl", {}), row.get("quality", {}).get("arc", {})
    require(
        hash_string(ppl.get("token_ids_sha256"))
        and isinstance(ppl.get("scored_tokens"), int)
        and not isinstance(ppl["scored_tokens"], bool)
        and ppl["scored_tokens"] > 0,
        "PPL token provenance absent",
    )
    require(
        all(finite(ppl.get(k)) for k in ("nll", "ppl", "nll_sum"))
        and ppl["nll"] >= 0
        and ppl["ppl"] >= 1
        and math.isclose(
            ppl["nll"], ppl["nll_sum"] / ppl["scored_tokens"], rel_tol=1e-10, abs_tol=1e-12
        )
        and math.isclose(ppl["ppl"], math.exp(ppl["nll"]), rel_tol=1e-10),
        "PPL/NLL aggregate differs from raw targets",
    )
    items = arc.get("items", [])
    require(
        items
        and all(
            isinstance(i.get("correct"), bool) and isinstance(i.get("correct_norm"), bool)
            for i in items
        ),
        "ARC item outcomes absent",
    )
    require(
        arc.get("item_ids_sha256") == digest([i["id"] for i in items])
        and hash_string(arc.get("choice_token_ids_sha256"))
        and arc.get("protocol"),
        "ARC item/token/protocol provenance differs or is absent",
    )
    require(
        len({i["id"] for i in items}) == len(items)
        and all(
            i["correct"] == (i["prediction"] == i["target"])
            and i["correct_norm"] == (i["prediction_norm"] == i["target"])
            for i in items
        ),
        "ARC outcomes or identities are inconsistent",
    )
    for flag, acc in (("correct", "acc"), ("correct_norm", "acc_norm")):
        require(
            finite(arc.get(acc))
            and math.isclose(arc[acc], sum(i[flag] for i in items) / len(items), abs_tol=1e-12),
            "ARC accuracy differs from item counts",
        )
    for quality in (ppl, arc):
        actual = quality.get("actual_forward_batch_sizes", [])
        require(
            actual
            and all(
                isinstance(value, int) and not isinstance(value, bool) and value == batch
                for value in actual
            ),
            "Actual quality-forward batch provenance differs",
        )
    measurements = row.get("measurements", [])
    if not measurements or not all(
        m.get("total_energy", {}).get("valid") is True
        and finite(m["total_energy"].get("raw_j"))
        and m["total_energy"]["raw_j"] > 0
        and finite(m.get("output_tokens"))
        and m["output_tokens"] > 0
        and finite(m.get("request_s"))
        and m["request_s"] > 0
        for m in measurements
    ):
        return "invalid_request_measurements"
    return None


def load_acquisitions(sessions):
    inventory = inventory_function()
    acquisitions, excluded, inputs, seen = [], [], [], set()
    for session in sessions:
        namespace = logical_namespace(session)
        inputs.append(
            {
                "session": str(session),
                "path": "workflow-config.json",
                "sha256": sha256(session / "workflow-config.json"),
            }
        )
        root_path = session / "results.jsonl"
        require(root_path.is_file(), "Canonical root results.jsonl required")
        root_counts = Counter(digest(row) for row in read_rows(root_path))
        inputs.append(
            {"session": str(session), "path": "results.jsonl", "sha256": sha256(root_path)}
        )
        for path in sorted((session / "campaigns").glob("*/results.jsonl")):
            campaign = path.parent.name
            candidates, by_job = [], {}
            for row in read_rows(path):
                if row.get("evaluation_stage") != "heldout":
                    continue
                require(
                    row.get("campaign") == campaign and row.get("study_job_id"),
                    "Raw campaign/job provenance differs",
                )
                key = (namespace, campaign, row["study_job_id"])
                require(key not in seen, f"Duplicate copied acquisition: {key}")
                seen.add(key)
                require(
                    root_counts[digest(row)] == 1,
                    "Canonical root/campaign rows differ or are duplicated",
                )
                reason = exclusion_reason(row)
                folder = path.parent / "jobs" / row["study_job_id"]
                spec_path, guard_path = folder / "spec.json", folder / "guard.json"
                for provenance_path in (spec_path, guard_path):
                    if provenance_path.is_file():
                        inputs.append(
                            {
                                "session": str(session),
                                "path": str(provenance_path.relative_to(session)),
                                "sha256": sha256(provenance_path),
                            }
                        )
                if reason is None and spec_path.is_file():
                    spec = json.loads(spec_path.read_text())
                    config = row["configuration"]
                    require(
                        spec["task_id"] == row["task_id"]
                        and spec["source_digest"] == config["source_digest"]
                        and spec["workload"] == config["workload"]
                        and spec["artifact"]["spec"]["id"] == config["model"]["id"]
                        and all(
                            spec["artifact"][key] == config["model"][key]
                            for key in ("revision", "weights_sha256", "tokenizer_sha256")
                        )
                        and all(
                            config["quality_protocol"].get(key) == value
                            for key, value in spec["config"]["quality"].items()
                        ),
                        "Worker specification differs from raw checkpoint/workload/protocol",
                    )
                if reason is None and guard_path.is_file():
                    guard = json.loads(guard_path.read_text())
                    if not (
                        guard.get("cleanup_verified") is True
                        and not guard.get("surviving_processes")
                        and not guard.get("surviving_gpu_pids")
                        and not guard.get("timed_out")
                        and guard.get("returncode") in (0, None)
                    ):
                        reason = "guard_cleanup_contradicts_raw_flag"
                if reason:
                    excluded.append(
                        {
                            "logical_session": namespace,
                            "campaign": campaign,
                            "study_job_id": row["study_job_id"],
                            "reason": reason,
                        }
                    )
                    continue
                candidates.append(row)
                by_job[row["study_job_id"]] = row
            if not candidates:
                continue
            inputs.append(
                {
                    "session": str(session),
                    "path": str(path.relative_to(session)),
                    "sha256": sha256(path),
                }
            )
            # Existing inventory is deliberately called per campaign. It never
            # sees BF16 references from another independent acquisition.
            table, _phases = inventory(path, candidates)
            references = defaultdict(list)
            for row in candidates:
                recipe = row["configuration"]["recipe"]
                if recipe["id"] == "bf16" and not recipe.get("keep_modules"):
                    references[common_identity(row)].append(row)
            for item in table:
                row = by_job[item["study_job_id"]]
                common = common_identity(row)
                baseline = references[common]
                reason = None
                if len(baseline) != 1 or item["same_checkpoint_baseline_status"] != "matched":
                    reason = "missing_or_ambiguous_fresh_full_protocol_BF16"
                elif not all(finite(item.get(k)) for k in (ENERGY, LATENCY, MEMORY, NLL)):
                    reason = "missing_joint_metrics_or_serving_memory"
                if reason:
                    excluded.append(
                        {
                            "logical_session": namespace,
                            "campaign": campaign,
                            "study_job_id": row["study_job_id"],
                            "reason": reason,
                        }
                    )
                    continue
                require(
                    math.isclose(
                        item[NLL],
                        row["quality"]["ppl"]["nll"] - baseline[0]["quality"]["ppl"]["nll"],
                        rel_tol=1e-10,
                        abs_tol=1e-12,
                    ),
                    "Inventory baseline does not match the full raw protocol",
                )
                arc = row["quality"]["arc"]
                outcomes = [
                    {
                        k: i[k]
                        for k in (
                            "id",
                            "target",
                            "prediction",
                            "prediction_norm",
                            "correct",
                            "correct_norm",
                        )
                    }
                    for i in arc["items"]
                ]
                acquisitions.append(
                    item
                    | {
                        "logical_session": namespace,
                        "local_session": str(session),
                        "configuration_id": row["configuration_id"],
                        "policy_group": digest(
                            {
                                "configuration_id": row["configuration_id"],
                                "quality": quality_identity(row),
                            }
                        ),
                        "common_group": common,
                        **quality_identity(row),
                        "arc_tested": len(arc["items"]),
                        "arc_correct_norm": sum(i["correct_norm"] for i in arc["items"]),
                        "arc_acc_norm": arc["acc_norm"],
                        "arc_outcomes_sha256": digest(outcomes),
                        "fresh_BF16_configuration_id": baseline[0]["configuration_id"],
                    }
                )
    require(acquisitions, "No eligible heldout acquisitions with fresh matched baselines")
    return acquisitions, excluded, inputs


def summarize(acquisitions):
    groups = defaultdict(list)
    for row in acquisitions:
        groups[row["policy_group"]].append(row)
    output = []
    for policy_group, members in groups.items():
        first = members[0]
        row = {
            k: first[k]
            for k in (
                "model_id",
                "configuration_id",
                "common_group",
                "recipe",
                "policy_id",
                "kept_blocks",
                "source_digest",
                "batch_size",
                "context_length",
                "scored_tokens",
                "ppl_token_ids_sha256",
                "arc_item_ids_sha256",
                "arc_choice_token_ids_sha256",
                "arc_protocol",
            )
        }
        row.update(policy_group=policy_group, n_performance_acquisitions=len(members))
        for metric in (ENERGY, LATENCY, "nll", "ppl", NLL, "delta_PPL_vs_same_checkpoint_BF16"):
            values = [item[metric] for item in members]
            row.update(
                {
                    metric + "_mean": statistics.mean(values),
                    metric + "_std": statistics.stdev(values) if len(values) > 1 else None,
                    metric + "_min": min(values),
                    metric + "_max": max(values),
                }
            )
        for metric in (
            MEMORY,
            "observed_load_peak_GiB",
            "observed_whole_worker_peak_GiB",
            "observed_ppl_peak_GiB",
            "observed_arc_peak_GiB",
        ):
            values = [item[metric] for item in members if finite(item.get(metric))]
            row[metric + "_max"] = max(values) if values else None
        row.update(
            arc_tested_per_acquisition=first["arc_tested"],
            unique_accuracy_items=first["arc_tested"],
            arc_correct_norm_min=min(item["arc_correct_norm"] for item in members),
            arc_correct_norm_max=max(item["arc_correct_norm"] for item in members),
            arc_acc_norm_min=min(item["arc_acc_norm"] for item in members),
            arc_acc_norm_max=max(item["arc_acc_norm"] for item in members),
            arc_outcomes_identical=len({item["arc_outcomes_sha256"] for item in members}) == 1,
            arc_counts_identical=len(
                {(item["arc_tested"], item["arc_correct_norm"]) for item in members}
            )
            == 1,
            acquisition_ids=json.dumps(
                [
                    [item["logical_session"], item["campaign"], item["study_job_id"]]
                    for item in members
                ]
            ),
        )
        output.append(row)
    return output


def frontiers(summaries, budgets):
    groups = defaultdict(list)
    for row in summaries:
        groups[row["common_group"]].append(row)
    axes = (NLL + "_mean", ENERGY + "_mean", LATENCY + "_mean")
    output = []
    for members in groups.values():
        for budget in budgets:
            feasible = [r for r in members if r[MEMORY + "_max"] <= budget]
            for row in members:
                fits = row in feasible
                dominated = fits and any(
                    all(other[k] <= row[k] for k in axes) and any(other[k] < row[k] for k in axes)
                    for other in feasible
                )
                output.append(
                    row
                    | {
                        "posthoc_generation_budget_GiB": budget,
                        "all_observed_acquisitions_fit": fits,
                        "empirical_mean_frontier_member": fits and not dominated,
                    }
                )
    return output


def compact_label(row):
    value = row["policy_id"] or row["recipe"]
    ranked = re.search(r"-train-prefix-(\d+)-", value)
    return (
        "ranked " + ranked.group(1)
        if ranked
        else {
            "uniform-bf16": "BF16",
            "uniform-nf4": "NF4",
            "heuristic-first-4": "first4",
            "heuristic-last-4": "last4",
        }.get(value, value)
    )


def plots(summaries, directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = defaultdict(list)
    for row in summaries:
        if row["n_performance_acquisitions"] > 1:
            groups[(row["model_id"], row["common_group"])].append(row)
    if not groups:
        return 0
    directory.mkdir(parents=True)
    for (model, group), members in groups.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        labels = [compact_label(r) + f" (n={r['n_performance_acquisitions']})" for r in members]
        for axis, metric, ylabel in zip(
            axes,
            (ENERGY, LATENCY),
            ("GPU J/output token", "Acquisition request p50 (ms)"),
            strict=True,
        ):
            mean = [r[metric + "_mean"] for r in members]
            low = [r[metric + "_mean"] - r[metric + "_min"] for r in members]
            high = [r[metric + "_max"] - r[metric + "_mean"] for r in members]
            axis.errorbar(range(len(members)), mean, yerr=[low, high], fmt="o", capsize=4)
            axis.set_xticks(range(len(members)), labels, rotation=45, ha="right", fontsize=8)
            axis.set_ylabel(ylabel)
            axis.grid(axis="y", alpha=0.25)
        fig.suptitle(f"{model}: mean and observed acquisition range (not confidence intervals)")
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(
                directory / f"{model}-{group[:8]}-acquisition-variability.{extension}",
                dpi=200,
                bbox_inches="tight",
            )
        plt.close(fig)
    return len(groups)


def save_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["status"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def findings(summaries, acquisitions, excluded, figure_count):
    lines = [
        "# Repeated-policy measurement findings",
        "",
        f"{len(acquisitions)} eligible performance acquisitions; {len(summaries)} exact policy/protocol groups; {len(excluded)} excluded records. {figure_count} variability charts.",
        "",
    ]
    groups = defaultdict(list)
    for row in summaries:
        groups[(row["model_id"], row["common_group"])].append(row)
    for (model, group), members in groups.items():
        counts = [r["n_performance_acquisitions"] for r in members]
        lines += [
            f"## {model} ({group[:8]})",
            "",
            f"{len(members)} policies; {min(counts)}–{max(counts)} independent performance acquisitions per policy.",
            "",
        ]
        for row in members:
            lines.append(
                f"- {compact_label(row)}: energy {row[ENERGY + '_mean']:.4f} J/output token (observed {row[ENERGY + '_min']:.4f}–{row[ENERGY + '_max']:.4f}); request p50 mean {row[LATENCY + '_mean']:.1f} ms; maximum observed serving peak {row[MEMORY + '_max']:.3f} GiB; PPL {row['ppl_min']:.4f}–{row['ppl_max']:.4f}; ARC normalized correct {row['arc_correct_norm_min']}–{row['arc_correct_norm_max']}/{row['arc_tested_per_acquisition']} same items; identical outcomes={row['arc_outcomes_identical']}."
            )
        lines.append("")
    lines += [
        "## Interpretation limits",
        "",
        "- Each campaign is analyzed separately with its own fresh BF16 reference before identical policy configurations are aggregated. Source, checkpoint, runtime, workload, policy, PPL token identities and ARC identities remain separate.",
        "- Policy aggregation requires identical full configuration_id. Common policy-comparison groups omit recipe and its derived applied_policy_hash, retaining all other configuration fields and quality identities.",
        "- Repeated loads are independent performance acquisitions of the same prompts and quality examples. Accuracy sample size is the number of unique items, never acquisitions multiplied by items. PPL/NLL ranges likewise concern the same token sequence.",
        "- Error bars show observed acquisition minima/maxima, not confidence intervals. Standard deviations are sample standard deviations; one-acquisition groups have no variability estimate and no variability chart.",
        "- Mean-metric frontiers minimize campaign-paired mean NLL delta, mean GPU J/output token and mean acquisition request p50. They are empirical point-estimate frontiers among measured policies, with potentially unequal replication counts; no confidence-bound dominance or global optimum is claimed.",
        "- Memory feasibility uses the maximum observed generation-phase peak across eligible acquisitions. It is a posthoc serving-memory filter, not proof of loading, evaluator fit, or execution under a smaller hard cap.",
        "- Energy is isolated GPU-device backend generation-request energy, excluding outer host/service overhead; it is not whole-system energy. Raw records and hashed inputs remain available.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets-gib", type=float, nargs="+", default=[5, 6, 8, 10, 12])
    args = parser.parse_args(argv)
    require(
        all(finite(b) and b > 0 for b in args.budgets_gib),
        "Finite positive memory budgets required",
    )
    require(not args.output.exists(), "Use a new output directory")
    sessions = [path.resolve() for path in args.session]
    acquisitions, excluded, inputs = load_acquisitions(sessions)
    summaries = summarize(acquisitions)
    budget_rows = frontiers(summaries, sorted(set(args.budgets_gib)))
    args.output.mkdir(parents=True)
    save_csv(args.output / "acquisitions.csv", acquisitions)
    save_csv(args.output / "policy-variability.csv", summaries)
    save_csv(args.output / "mean-metric-budget-frontiers.csv", budget_rows)
    save_csv(args.output / "excluded-acquisitions.csv", excluded)
    figure_count = plots(summaries, args.output / "figures")
    (args.output / "input-manifest.json").write_text(
        json.dumps(
            {
                "files": inputs,
                "script_sha256": sha256(__file__),
                "inventory_sha256": sha256(
                    Path(__file__).with_name("analyze_mixed_precision_study.py")
                ),
            },
            indent=2,
        )
        + "\n"
    )
    (args.output / "FINDINGS.md").write_text(
        findings(summaries, acquisitions, excluded, figure_count)
    )
    print(
        json.dumps(
            {
                "eligible_acquisitions": len(acquisitions),
                "policy_groups": len(summaries),
                "excluded": len(excluded),
                "variability_charts": figure_count,
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
