"""Pair quality with its own energy measurements and emit constrained frontiers."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from .common import canonical_hash, read_jsonl, write_json
from .metrics import bootstrap_mean, paired_delta_ci, pareto, percentile


def comparison_key(row):
    config = row["configuration"]
    return canonical_hash(
        {
            "device": config["device"],
            "runtime": config["runtime"],
            "family": config["model"]["family"],
            "workload": config["workload"],
            "quality_protocol": config["quality_protocol"],
            "data_sha256": config["data_sha256"],
            "tokenizer_sha256": config["model"]["tokenizer_sha256"],
            "source_digest": config["source_digest"],
            "execution_mode": config.get("execution_mode", "static_artifacts"),
            "energy_domain": row["energy_probe"].get("domain"),
            "energy_source": row["energy_probe"].get("source"),
        }
    )


def quality_batch_matches_workload(row):
    batch = row["configuration"]["workload"]["batch_size"]
    if row["configuration"]["quality_protocol"].get("batch_size", 1) != batch:
        return False
    if batch == 1:
        return True  # Preserve original truly single-example rows.
    if row.get("quality_batch_verified") is not True:
        return False
    for result in (row["quality"]["ppl"], row["quality"]["arc"]):
        observed = result.get("actual_forward_batch_sizes", [])
        records = result.get("forward_batches", [])
        if not observed or not records or len(observed) != len(records):
            return False
        if any(size != batch for size in observed):
            return False
        if any(
            record.get("actual_batch_size") != batch or record.get("filler_scored_tokens") != 0
            for record in records
        ):
            return False
    return True


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("status") == "complete":
            groups[comparison_key(row)].append(row)
    points = []
    for group_id, members in groups.items():
        references = [r for r in members if r["configuration"]["recipe"]["id"] in ("bf16", "fp16")]
        originals = [r for r in references if r["configuration"]["model"]["lineage"] == "original"]
        originals.sort(key=lambda r: r["configuration"]["recipe"]["id"] != "bf16")
        common_baseline = originals[0] if originals else None
        for row in members:
            config = row["configuration"]
            lineage = config["model"]["lineage"]
            local_refs = [
                r for r in references if r["configuration"]["model"]["lineage"] == lineage
            ]
            local_refs.sort(key=lambda r: r["configuration"]["recipe"]["id"] != "bf16")
            baseline = common_baseline
            measurements = row["measurements"]
            valid_energy = row["energy_isolated"] and row["energy_probe"].get("available")
            valid_decode = [r for r in measurements if r["decode_energy"]["valid"]]
            if len(valid_decode) != len(measurements):
                valid_energy = False
            decode_tokens = sum(r["decode_tokens"] for r in measurements)
            joules = sum(r["decode_energy"]["raw_j"] for r in valid_decode)
            jt = joules / decode_tokens if valid_energy and decode_tokens else None
            ci = (
                bootstrap_mean(
                    [r["decode_energy"]["raw_j"] / r["decode_tokens"] for r in valid_decode]
                )
                if valid_energy
                else None
            )
            prefill = row["amplified_prefill"]
            prefill_jt = (
                prefill["energy"]["raw_j"] / prefill["input_tokens"]
                if valid_energy and prefill["energy"]["valid"]
                else None
            )
            ppl = row["quality"]["ppl"]["ppl"]
            quality_matches = (
                baseline is not None
                and row["quality"]["ppl"]["token_ids_sha256"]
                == baseline["quality"]["ppl"]["token_ids_sha256"]
            )
            arc = row["quality"]["arc"]
            point = {
                "group_id": group_id,
                "configuration_id": row["configuration_id"],
                "model_id": config["model"]["id"],
                "family": config["model"]["family"],
                "lineage": lineage,
                "recipe": config["recipe"]["id"],
                **config["workload"],
                "baseline_dtype": None
                if baseline is None
                else baseline["configuration"]["recipe"]["id"],
                "ppl": ppl,
                "delta_ppl": ppl - baseline["quality"]["ppl"]["ppl"] if quality_matches else None,
                "delta_nll": row["quality"]["ppl"]["nll"] - baseline["quality"]["ppl"]["nll"]
                if quality_matches
                else None,
                "within_lineage_delta_ppl": ppl - local_refs[0]["quality"]["ppl"]["ppl"]
                if local_refs
                else None,
                "task_acc": arc["acc"],
                "task_acc_norm": arc["acc_norm"],
                "decode_j_per_token": jt,
                "decode_tok_per_j": 1 / jt if jt and jt > 0 else None,
                "decode_j_per_token_ci95": ci["ci95"] if ci else None,
                "prefill_j_per_input_token": prefill_jt,
                "ttft_p50_s": percentile([r["ttft_s"] for r in measurements], 0.5),
                "request_p50_s": percentile([r["request_s"] for r in measurements], 0.5),
                "itl_p95_s": percentile([x for r in measurements for x in r["itl_s"]], 0.95),
                "peak_bytes": row["memory"]["allocator_peak_bytes"],
                "sampled_process_peak_bytes": row["memory"]["nvml_sampled_process_peak_bytes"],
                "effective_bits_per_weight": row["weights"]["effective_bits_per_weight"],
                "quality_evaluation_batch_size": config["quality_protocol"].get("batch_size", 1),
                "quality_batch_matches_workload": quality_batch_matches_workload(row),
                "quality_batch_verified": row.get("quality_batch_verified", False),
                "actual_ppl_forward_batch_sizes": sorted(
                    set(row["quality"]["ppl"].get("actual_forward_batch_sizes", []))
                ),
                "actual_arc_forward_batch_sizes": sorted(
                    set(arc.get("actual_forward_batch_sizes", []))
                ),
                "quality_paired": quality_matches,
                "frontier_member": False,
            }
            if (
                quality_matches
                and arc["item_ids_sha256"] == baseline["quality"]["arc"]["item_ids_sha256"]
            ):
                point["task_accuracy_delta"] = paired_delta_ci(
                    {r["id"]: float(r["correct_norm"]) for r in arc["items"]},
                    {
                        r["id"]: float(r["correct_norm"])
                        for r in baseline["quality"]["arc"]["items"]
                    },
                )
            points.append(point)
    for group_id in groups:
        frontier = pareto(
            [
                p
                for p in points
                if p["group_id"] == group_id
                and p["quality_paired"]
                and p["quality_batch_matches_workload"]
            ],
            ["delta_nll", "decode_j_per_token", "request_p50_s"],
        )
        for point in frontier:
            point["frontier_member"] = True
    return points


def write_report(run_dir, max_delta_ppl=0.5):
    run_dir = Path(run_dir)
    rows = read_jsonl(run_dir / "results.jsonl")
    points = aggregate(rows)
    write_json(run_dir / "points.json", points)
    eligible = [
        p
        for p in points
        if p["quality_paired"]
        and p["quality_batch_matches_workload"]
        and p["delta_ppl"] <= max_delta_ppl
        and p["decode_j_per_token"] is not None
    ]
    recommendations = {}
    for point in eligible:
        key = point["group_id"]
        if (
            key not in recommendations
            or point["decode_j_per_token"] < recommendations[key]["decode_j_per_token"]
        ):
            recommendations[key] = point
    write_json(
        run_dir / "recommendations.json",
        {"max_delta_ppl": max_delta_ppl, "by_group": recommendations},
    )
    fields = [
        "model_id",
        "lineage",
        "recipe",
        "batch_size",
        "context_length",
        "baseline_dtype",
        "ppl",
        "delta_ppl",
        "task_acc_norm",
        "decode_j_per_token",
        "prefill_j_per_input_token",
        "ttft_p50_s",
        "request_p50_s",
        "itl_p95_s",
        "peak_bytes",
        "effective_bits_per_weight",
        "quality_evaluation_batch_size",
        "quality_batch_matches_workload",
        "quality_batch_verified",
        "actual_ppl_forward_batch_sizes",
        "actual_arc_forward_batch_sizes",
        "frontier_member",
    ]
    with (run_dir / "points.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(points)
    lines = [
        "# Quantization benchmark",
        "",
        "Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.",
        "",
        "| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def display(value):
        return "—" if value is None else f"{value:.5g}" if isinstance(value, float) else str(value)

    for point in points:
        keys = [
            "model_id",
            "recipe",
            "baseline_dtype",
            "ppl",
            "delta_ppl",
            "task_acc_norm",
            "decode_j_per_token",
            "request_p50_s",
            "frontier_member",
        ]
        lines.append("| " + " | ".join(display(point[k]) for k in keys) + " |")
    lines += ["", "## Incomplete and unsupported configurations", ""]
    lines += [
        f"- {r.get('task_id', '?')[:12]}: {r['status']}: {r.get('reason', '')}"
        for r in rows
        if r.get("status") != "complete"
    ]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return points


def plot_report(run_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    points = json.loads((run_dir / "points.json").read_text())
    groups = defaultdict(list)
    for point in points:
        if (
            point["decode_j_per_token"] is not None
            and point["quality_paired"]
            and point["quality_batch_matches_workload"]
        ):
            groups[point["group_id"]].append(point)
    for group_id, members in groups.items():
        fig, ax = plt.subplots(figsize=(7, 5))
        scatter = ax.scatter(
            [p["decode_j_per_token"] for p in members],
            [p["delta_ppl"] for p in members],
            c=[p["request_p50_s"] for p in members],
            cmap="viridis",
        )
        for point in members:
            ax.annotate(
                f"{point['lineage']}/{point['recipe']}",
                (point["decode_j_per_token"], point["delta_ppl"]),
                fontsize=8,
                xytext=(4, 4),
                textcoords="offset points",
            )
        ax.set(
            xlabel="Decode J/token (GPU device)",
            ylabel=f"ΔPPL vs original {members[0]['baseline_dtype']}",
            title=f"{members[0]['family']} · B={members[0]['batch_size']} · C={members[0]['context_length']}",
        )
        fig.colorbar(scatter, ax=ax, label="Request p50 latency (s)")
        fig.tight_layout()
        destination = run_dir / "plots" / f"{members[0]['family']}_{group_id[:12]}.png"
        destination.parent.mkdir(exist_ok=True)
        fig.savefig(destination, dpi=160)
        plt.close(fig)
