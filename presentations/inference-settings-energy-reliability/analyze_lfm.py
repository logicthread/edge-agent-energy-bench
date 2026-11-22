"""Audit the stopped M4 LFM campaign and derive presentation evidence offline."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/config-study-20261120/m4b"
OUT = ROOT / "results/analysis-lfm-m4-20261121"
LABELS = ["S0", "S4", "KVq8+FA", "KVq4+FA", "S1 lookup", "8K screen", "H1", "H2", "C1", "H4"]
CONTRASTS = [
    ("S4", "S0"),
    ("KVq8+FA", "S4"),
    ("KVq4+FA", "S4"),
    ("S1 lookup", "S0"),
    ("8K screen", "S0"),
    ("H1", "S4"),
    ("H2", "KVq8+FA"),
    ("H4", "C1"),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_outcomes(left, right):
    joined = left.merge(right, on="task_id", suffixes=("_new", "_control"), validate="one_to_one")
    assert len(joined) == len(left) == len(right)
    assert joined.task_sha256_new.eq(joined.task_sha256_control).all()
    gained = int((joined.success_new & ~joined.success_control).sum())
    lost = int((~joined.success_new & joined.success_control).sum())
    discordant = gained + lost
    p = (
        min(
            1.0,
            2 * sum(math.comb(discordant, i) for i in range(min(gained, lost) + 1)) / 2**discordant,
        )
        if discordant
        else 1.0
    )
    return {
        "n": len(joined),
        "gained": gained,
        "lost": lost,
        "changed_outcomes": discordant,
        "accuracy_change_pp": 100 * (gained - lost) / len(joined),
        "mcnemar_exact_unadjusted_p": p,
    }


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    index = json.loads((BASE / "campaign-index.json").read_text())
    entries = index["canonical_single_turn"] + index["charging_allowed_single_turn"]
    assert len(entries) == len(LABELS) == 10
    excluded = {row["directory"] for row in index["excluded_archives"]}
    sources = {
        "BENCHMARK_HANDOFF.md": digest(ROOT / "BENCHMARK_HANDOFF.md"),
        str((BASE / "campaign-index.json").relative_to(ROOT)): digest(BASE / "campaign-index.json"),
    }
    rows, task_frames, summaries, mt = [], {}, {}, []
    dataset_hashes = set()
    model_runtime_identities = set()
    for label, entry in zip(LABELS, entries, strict=True):
        directory = BASE / entry["directory"]
        assert directory.name not in excluded and directory.name.startswith("lfm25-")
        summary_path = directory / "single_turn_200/summary.json"
        assert digest(summary_path) == entry["summary_sha256"]
        summary = json.loads(summary_path.read_text())
        assert summary["complete"] and summary["complete_independent_acquisition"]
        assert summary["eligible_for_configuration_comparison"] and summary["exclusion"] is None
        assert summary["valid_energy_tasks"] == summary["completed"] == summary["scheduled"] == 200
        lock = json.loads((directory / "lock.json").read_text())
        run = json.loads((directory / "run.json").read_text())
        effective = json.loads((directory / "effective_settings.json").read_text())
        assert effective["all_verified"]
        runtime = lock["config"]["runtime"]
        model_runtime_identities.add(
            tuple(
                (name, lock["files"][name]["sha256"])
                for name in ["artifact_manifest", "runtime", "template"]
            )
        )
        tasks = json.loads((directory / "single_turn_200/derived_tasks.json").read_text())
        frame = pd.DataFrame(tasks)
        assert len(frame) == frame.task_id.nunique() == 200
        assert int(frame.success.sum()) == summary["success"]
        for field, values in [
            ("latency_s", frame.task_latency_s.to_numpy()),
            ("raw_task_energy_j", np.array([t["energy"]["raw_j"] for t in tasks])),
        ]:
            assert all(t["energy"]["valid"] for t in tasks)
            for stat, value in [
                ("mean", np.mean(values)),
                ("median", np.median(values)),
                ("p90", np.quantile(values, 0.9)),
            ]:
                assert math.isclose(float(value), summary[field][stat], rel_tol=1e-9), (
                    label,
                    field,
                    stat,
                )
        assert math.isclose(
            sum(t["energy"]["raw_j"] for t in tasks) / summary["success"],
            summary["raw_j_per_success"],
            rel_tol=1e-9,
        )
        dataset_hashes.add(summary["dataset_manifest_sha256"])
        totals = run.get("speculation_totals", {})
        proposed, accepted = totals.get("proposed_tokens", 0), totals.get("accepted_tokens", 0)
        row = {
            "label": label,
            "directory": directory.name,
            "success": summary["success"],
            "n": 200,
            "accuracy_percent": summary["success"] / 2,
            "accuracy_wilson95_low_percent": 100 * summary["wilson95_completed"][0],
            "accuracy_wilson95_high_percent": 100 * summary["wilson95_completed"][1],
            "energy_mean_j": summary["raw_task_energy_j"]["mean"],
            "energy_median_j": summary["raw_task_energy_j"]["median"],
            "energy_p90_j": summary["raw_task_energy_j"]["p90"],
            "latency_mean_s": summary["latency_s"]["mean"],
            "latency_median_s": summary["latency_s"]["median"],
            "latency_p90_s": summary["latency_s"]["p90"],
            "j_per_success": summary["raw_j_per_success"],
            "peak_process_gib": summary["configuration_memory"]["lifetime_peak_bytes"] / 2**30,
            "post_load_process_gib": run["memory_after_load"]["current_bytes"] / 2**30,
            "peak_scope": "ST+MT load" if label in {"S0", "S4"} else "ST-only load",
            "power_protocol": lock["config"].get("power_protocol", "AC; full battery required"),
            "context": runtime["context"],
            "flash_attention": runtime["flash_attention"],
            "kv_k": runtime["kv_k"],
            "kv_v": runtime["kv_v"],
            "speculation": runtime["speculation"],
            "proposed_tokens": proposed,
            "accepted_tokens": accepted,
            "verification_steps": totals.get("verification_steps", 0),
            "acceptance_percent": 100 * accepted / proposed if proposed else None,
            "completion_tokens_mean": float(frame.completion_tokens.mean()),
            "reasoning_tokens_mean": float(frame.reasoning_tokens.mean()),
            "temperature_before_mean_c": float(
                np.mean([t["thermal_before"]["tmax"] for t in tasks])
            ),
            "failures": summary["failures"],
        }
        rows.append(row)
        task_frames[label], summaries[label] = frame, summary
        for relative in [
            "single_turn_200/summary.json",
            "single_turn_200/derived_tasks.json",
            "lock.json",
            "run.json",
            "effective_settings.json",
            "receipt.json",
            "analysis_manifest.json",
        ]:
            path = directory / relative
            if path.exists():
                sources[str(path.relative_to(ROOT))] = digest(path)
        receipt = json.loads((directory / "receipt.json").read_text())
        for relative, expected in receipt.get("compact_sha256", {}).items():
            path = directory / relative
            if path.exists():
                assert digest(path) == expected, path
        if label in {"S0", "S4"}:
            path = directory / "multi_turn_50/summary.json"
            m = json.loads(path.read_text())
            assert m["completed"] == m["scheduled"] == m["valid_energy_tasks"] == 50
            actual = json.loads((directory / "multi_turn_50/derived_tasks.json").read_text())
            mf = pd.DataFrame(actual)
            assert len(mf) == mf.task_id.nunique() == 50 and int(mf.success.sum()) == m["success"]
            assert m["complete_independent_acquisition"] and m["exclusion"] is None
            assert all(t["energy"]["valid"] for t in actual)
            for field, values in [
                ("latency_s", mf.task_latency_s.to_numpy()),
                ("raw_task_energy_j", np.array([t["energy"]["raw_j"] for t in actual])),
            ]:
                for stat, value in [
                    ("mean", np.mean(values)),
                    ("median", np.median(values)),
                    ("p90", np.quantile(values, 0.9)),
                ]:
                    assert math.isclose(float(value), m[field][stat], rel_tol=1e-9)
            task_frames[label + " MT"] = mf
            mt.append({"label": label, "directory": directory.name, **m})
            for relative in ["multi_turn_50/summary.json", "multi_turn_50/derived_tasks.json"]:
                path = directory / relative
                sources[str(path.relative_to(ROOT))] = digest(path)
    assert len(dataset_hashes) == 1
    assert len(model_runtime_identities) == 1
    comparisons = []
    by_label = {row["label"]: row for row in rows}
    for scenario in mt:
        mt_energy = scenario["raw_task_energy_j"]["mean"] * 50
        st_energy = by_label[scenario["label"]]["energy_mean_j"] * 200
        scenario["share_of_250_task_window_energy_percent"] = (
            100 * mt_energy / (mt_energy + st_energy)
        )
    for changed, control in CONTRASTS:
        a, b = by_label[changed], by_label[control]
        comparisons.append(
            {
                "changed": changed,
                "control": control,
                **paired_outcomes(task_frames[changed], task_frames[control]),
                "mean_energy_change_percent": 100 * (a["energy_mean_j"] / b["energy_mean_j"] - 1),
                "mean_latency_change_percent": 100
                * (a["latency_mean_s"] / b["latency_mean_s"] - 1),
                "charge_policy_matches": a["power_protocol"] == b["power_protocol"],
                "interpretation": "Descriptive paired workload contrast; single acquisitions, no verified common steady state. Not a causal hardware-effect estimate.",
            }
        )
    results = {
        "dataset_manifest_sha256": next(iter(dataset_hashes)),
        "single_turn": rows,
        "paired_contrasts": comparisons,
        "multi_turn": mt,
        "multi_turn_paired": paired_outcomes(task_frames["S4 MT"], task_frames["S0 MT"]),
        "energy_boundary": "Raw SMC PSTR system energy; no idle subtraction; failures included.",
        "limitations": [
            "One acquisition per configuration; no independent repeats.",
            "Full thermal stability gate waived.",
            "Later hybrid/control runs permit AC charging; earlier runs required a full battery.",
            "PSTR can include charging/system effects; sensor lag assumption not revalidated here.",
            "S0/S4 memory peaks cover ST+MT; later peaks cover ST only.",
            "No native thinking-off or defined hesitation transformation evaluated.",
            "No neural draft model: speculation is target-verified ngram-simple prompt/history lookup.",
        ],
        "source_sha256": sources,
    }
    pd.DataFrame([{k: v for k, v in row.items() if k != "failures"} for row in rows]).to_csv(
        OUT / "single-turn-configurations.csv", index=False
    )
    pd.DataFrame(comparisons).to_csv(OUT / "paired-contrasts.csv", index=False)
    (OUT / "findings.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    make_figures(results, figures)
    write_report(results)
    print(
        json.dumps(
            {
                "standalone_and_control_count": len(rows),
                "multi_turn_configurations": len(mt),
                "contrasts": comparisons,
                "mt_pair": results["multi_turn_paired"],
            },
            indent=2,
        )
    )
    return results


def write_report(data):
    lines = [
        "# LFM M4 configuration findings — 21 November 2026",
        "Reanalysis of the stopped MacBook Air M4 / 16 GB campaign using LFM2.5-2.6B QAD Q4_0. No inference, grading changes or raw-data edits were performed. Ten completed single-turn settings each cover the same 200 task IDs; only S0/S4 cover 50 multi-turn scenarios. The physical dataset is Edge BFCL 250, not the earlier proposed 300-task workload.",
        "## Complete single-turn measurements",
        "Triplets are mean / median / linearly interpolated p90, including failures; every row has 200 valid-energy tasks. Energy is raw PSTR system task-window energy, without idle subtraction. J/success includes failed-task energy.",
        "| Configuration | Pass / 200 | Energy J: mean / median / p90 | Latency s: mean / median / p90 | J/success | Acquisition peak GiB |",
        "|---|---:|---|---|---:|---:|",
    ]
    for row in data["single_turn"]:
        energy = " / ".join(f"{row[f'energy_{s}_j']:.2f}" for s in ["mean", "median", "p90"])
        latency = " / ".join(f"{row[f'latency_{s}_s']:.2f}" for s in ["mean", "median", "p90"])
        lines.append(
            f"| {row['label']} | {row['success']} ({row['accuracy_percent']:.1f}%) | {energy} | {latency} | {row['j_per_success']:.2f} | {row['peak_process_gib']:.3f} |"
        )
    lines.extend(
        [
            "S0 = 16K / f16 KV / FA off. S4 = FA on. KV rows change both K and V, with FA enabled. S1 is target-verified ngram-simple prompt/history lookup (N3/M4/min_hits1), with no neural draft model. 8K is an extra context screen. H1 = lookup+FA; H2 = lookup+KVq8+FA; C1 = 8K+FA without lookup; H4 = lookup+8K+FA.",
            "Memory is process phys_footprint, not GPU-only or per-task peak samples. S0/S4 acquisition peaks include ST+MT; remaining peaks cover ST only. The KV figure instead uses current footprint captured immediately after load, matching the measurement phase.",
            "## Paired findings",
            "| Changed vs control | Gained / lost successes | Mean energy change | Mean latency change | Exact McNemar p (unadjusted) | Same AC policy? |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for contrast in data["paired_contrasts"]:
        lines.append(
            f"| {contrast['changed']} vs {contrast['control']} | {contrast['gained']} / {contrast['lost']} | {contrast['mean_energy_change_percent']:+.2f}% | {contrast['mean_latency_change_percent']:+.2f}% | {contrast['mcnemar_exact_unadjusted_p']:.4f} | {contrast['charge_policy_matches']} |"
        )
    lines.extend(
        [
            "S4 preserves every S0 pass/fail outcome while showing 5.34% lower observed mean energy and 2.88% lower latency. It is a candidate reference, not a causally established winner. q8 has the highest observed score (157/200) but higher J/success than S4; its five gained and zero lost outcomes yield p=0.0625, not confirmatory evidence of improvement. q4 gains twelve and loses nine: its three-pass net gain conceals 21 changed outcomes. Neither numerical precision change establishes task-equivalent output.",
            "All four lookup contrasts have higher observed mean latency and energy. Actual accepted/proposed counts produce acceptance around 38%; that does not mean 38% speed or energy savings. S1/S0 has identical outcomes yet +26.43% latency and +31.94% raw energy. H1/S4 and H2/KVq8 cross charging-policy groups, making energy attribution especially confounded. H4/C1 shares an AC policy but not a proven identical thermal/charging state. Lookup/verification overhead failing to amortize is a plausible explanation, not a measured component decomposition or a claim about every speculative method.",
            "## Multi-turn results remain separate",
        ]
    )
    for item in data["multi_turn"]:
        lines.append(
            f"- **{item['label']}**: {item['success']}/50 (18.0%); energy mean/median/p90 = "
            + " / ".join(f"{item['raw_task_energy_j'][s]:.2f}" for s in ["mean", "median", "p90"])
            + " J; latency = "
            + " / ".join(f"{item['latency_s'][s]:.2f}" for s in ["mean", "median", "p90"])
            + f" s; J/success = {item['raw_j_per_success']:.2f}; timeouts = {item['failures'].get('timeout', 0)}/50; MT share of valid ST+MT task-window energy = {item['share_of_250_task_window_energy_percent']:.2f}%."
        )
    lines.extend(
        [
            "Both pass exactly the same nine scenarios: base 6/17, missing-function 0/17, missing-parameter 3/16. The 95% Wilson success interval is 9.77–30.80%. MT50 constitutes 20% of scheduled ST200+MT50 scenarios but approximately 80% of valid task-window energy in each load. This mix-specific energy share excludes warmup, loading and inter-task gaps. Median latency near 150.33 s reflects the 150 s limit plus collection/termination overhead; it is not uncapped completion latency. Failure labels identify investigation targets, not a unique established root cause. No MT result is available for other LFM settings.",
            "## Integrity and limits",
            "Source summary hashes were checked against the campaign index; available compact files were checked against receipt hashes. Task IDs, payload hashes, model-artifact-manifest/runtime/template hashes and effective settings were checked across the comparisons. ST/MT metrics were recomputed from committed derived task rows. Original raw PSTR traces were not re-integrated. `findings.json` records every source hash; CSVs and the analysis script reproduce the tables.",
        ]
    )
    lines.extend("- " + limitation for limitation in data["limitations"])
    lines.extend(
        [
            "- Per-task confidence intervals describe a sample of tasks, not repeated hardware/sensor acquisitions. Paired tests are exploratory and unadjusted for multiple comparisons; nonsignificance does not establish equivalence.",
            "- Thinking off is unsupported for the pinned LFM template; hesitation suppression is undefined. The q4 speculative mixture failed development admission and has no evaluation row. Failed/duplicate acquisitions, dev trials, Qwen and historical NVIDIA campaigns are excluded.",
            "- No global optimum, universal speculation claim or sensor-scope-equivalent hardware comparison is established. Current stop/PAUSE instructions remain in force.",
            "## Presentation artifacts",
            "The HTML deck under `presentations/inference-settings-energy-reliability/` contains six measured-result slides immediately before the original closing slide. Each has embedded presenter notes; the same notes are exported to `lfm-presenter-notes.md`. Figures are in this analysis directory's `figures/` subfolder.",
        ]
    )
    blocks = []
    previous = ""
    for line in lines:
        same_group = (line.startswith("|") and previous.startswith("|")) or (
            line.startswith("- ") and previous.startswith("- ")
        )
        if blocks and not same_group:
            blocks.append("")
        blocks.append(line)
        previous = line
    (OUT / "REPORT.md").write_text("\n".join(blocks) + "\n")


def make_figures(data, destination):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "path",
            "svg.hashsalt": "lfm-m4-20261121",
        }
    )
    rows = {row["label"]: row for row in data["single_turn"]}
    labels = ["S4", "KVq8+FA", "KVq4+FA"]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.8), layout="constrained")
    for ax, field, title in zip(
        axes,
        ["accuracy_percent", "j_per_success", "post_load_process_gib"],
        ["Strict success (%)", "Raw J / successful task", "Post-load process footprint (GiB)"],
        strict=True,
    ):
        bars = ax.bar(
            labels,
            [rows[label][field] for label in labels],
            color=["#0969da", "#1a7f37", "#9a6700"],
        )
        ax.set_title(title, fontsize=13, weight="bold")
        ax.bar_label(bars, labels=[f"{rows[label][field]:.2f}" for label in labels], padding=5)
        if field == "accuracy_percent":
            centers = np.array([rows[label][field] for label in labels])
            lower = np.array([rows[label]["accuracy_wilson95_low_percent"] for label in labels])
            upper = np.array([rows[label]["accuracy_wilson95_high_percent"] for label in labels])
            ax.errorbar(
                np.arange(len(labels)),
                centers,
                yerr=np.array([centers - lower, upper - centers]),
                fmt="none",
                ecolor="#1f2328",
                capsize=5,
                linewidth=1.2,
            )
        ax.set_ylim(0, max(rows[label][field] for label in labels) * 1.22)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    for suffix in ["svg", "png"]:
        fig.savefig(
            destination / f"kv-tradeoff.{suffix}",
            dpi=180,
            bbox_inches="tight",
            metadata={"Date": None} if suffix == "svg" else None,
        )
    plt.close(fig)
    pairs = [
        row for row in data["paired_contrasts"] if row["changed"] in {"S1 lookup", "H1", "H2", "H4"}
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4), layout="constrained")
    x = np.arange(4)
    for ax, metric, title in zip(
        axes,
        ["mean_latency_change_percent", "mean_energy_change_percent"],
        ["Mean task latency change (%)", "Mean raw task energy change (%)"],
        strict=True,
    ):
        values = [row[metric] for row in pairs]
        bars = ax.bar(x, values, color=["#0969da", "#9a6700", "#9a6700", "#0969da"])
        ax.bar_label(bars, labels=[f"+{v:.1f}%" for v in values], padding=5)
        ax.set_xticks(x, [f"{row['changed']}\nvs {row['control']}" for row in pairs], fontsize=10)
        ax.set_ylim(0, max(values) * 1.28)
        ax.set_title(title, fontsize=13, weight="bold")
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    for suffix in ["svg", "png"]:
        fig.savefig(
            destination / f"lookup-overhead.{suffix}",
            dpi=180,
            bbox_inches="tight",
            metadata={"Date": None} if suffix == "svg" else None,
        )
    plt.close(fig)


if __name__ == "__main__":
    build()
