"""Recompute presentation numbers and plots from frozen acquisition records."""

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

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
ASSETS = OUT / "figures"
ASSETS.mkdir(exist_ok=True)
DATA = OUT / "data"
DATA.mkdir(exist_ok=True)
RTX = ROOT / "results/phase1-rtx-20261027"
M4 = ROOT / "results/2026-10-27_phase1_m4"
REPORT = OUT / "sources/report-branch/docs/report/data/metrics.json"
INK, MUTED, TEAL, GOLD, BLUE, PURPLE, LINE = (
    "#193249",
    "#5C6C7A",
    "#00877A",
    "#C96935",
    "#4778B3",
    "#8B619F",
    "#DFE6EB",
)
COLORS = {
    "LFM QAD": TEAL,
    "LFM PTQ": "#6AACA3",
    "Granite": GOLD,
    "MiniCPM": BLUE,
    "MiniCPM off": "#A4BBDD",
    "Nemotron": PURPLE,
    "Qwen": "#677582",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": LINE,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def save(fig, name):
    fig.savefig(ASSETS / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - d), 100 * (c + d)


def paired(a, b):
    x = a.merge(b, on="task_id", validate="one_to_one", suffixes=("_a", "_b"))
    assert len(x) == 150
    ab = int((x.success_a & ~x.success_b).sum())
    ba = int((~x.success_a & x.success_b).sum())
    n = ab + ba
    p = 1 if n == 0 else min(1, 2 * sum(math.comb(n, i) for i in range(min(ab, ba) + 1)) / 2**n)
    return {"n": 150, "a_only": ab, "b_only": ba, "agreement": 1 - n / 150, "mcnemar_p": p}


def distribution(values):
    """Equal-task statistics; missing windows stay missing, with explicit coverage."""
    v = values.dropna()
    assert len(v) and np.isfinite(v).all()
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "median": float(v.median()),
        "p90": float(v.quantile(0.9, interpolation="linear")),
    }


def build():
    report = json.loads(REPORT.read_text())
    r = pd.read_csv(RTX / "configuration-summary.csv")
    rt = pd.read_csv(RTX / "tasks.csv")
    m = pd.read_csv(M4 / "tasks.csv")
    m = m[m.in_subset.eq(True)].copy()
    assert len(m) == 600 and len(rt) == 858
    names = {
        "granite42-q4_k_m": "Granite",
        "lfm25-qad-q4_0": "LFM QAD",
        "lfm25-q4_0": "LFM PTQ",
        "minicpm5-q4_k_m": "MiniCPM",
        "nemotron3-q4_k_m": "Nemotron",
        "qwen3-8b-q4_k_m": "Qwen",
    }

    def short(config):
        return next(v for k, v in names.items() if config.split("__")[0].endswith(k))

    r["name"] = r.config.map(short)
    m["name"] = m.config.map(short)
    m.loc[m.thinking.eq("off"), "name"] = "MiniCPM off"
    ms = []
    for name, g in m.groupby("name"):
        assert len(g) == g.task_id.nunique() == 150
        energy = float(g.e_task_above_floor_j.sum())
        k = int(g.success.sum())
        old = report["m4"][g.key.iloc[0]]
        assert k == old["success"] and math.isclose(energy / 150, old["j_per_task"], rel_tol=1e-8)
        ms.append(
            {
                "name": name,
                "n": 150,
                "successes": k,
                "accuracy": 100 * k / 150,
                "j_task": energy / 150,
                "j_success": energy / k,
                "gib": old["peak_footprint_gib"],
                "lat_mean": g.task_latency_s.mean(),
                "lat_p50": g.task_latency_s.median(),
                "lat_p90": g.task_latency_s.quantile(0.9),
                "output_tokens": g.completion_tokens.mean(),
                "reasoning_tokens": g.reasoning_tokens.mean(),
                "reasoning_share": g.reasoning_tokens.sum() / g.completion_tokens.sum(),
                "decode_tps": old["decode_tok_s_median"],
                "power": g.mean_power_w.mean(),
                "top10_energy_share": g.e_task_above_floor_j.nlargest(15).sum() / energy,
            }
        )
    ms = pd.DataFrame(ms).set_index("name")
    rs = r[r.complete.eq(True)].copy().set_index("name")
    assert (
        len(rs) == 5
        and rs.attempted_tasks.eq(150).all()
        and rs.sequence_energy_valid.eq(True).all()
    )
    # Distributions are over tasks, including failures. A sequence total has no
    # per-task quantiles; keep it separate from RTX's valid task-energy windows.
    distributions = []
    specs = [
        ("energy", "e_task_above_floor_j", "task_gpu_j", "J"),
        ("latency", "task_latency_s", "task_latency_s", "s"),
        ("output", "completion_tokens", "completion_tokens", "tokens"),
        ("model_time", "model_time_s", "model_time_s", "s"),
        ("ttft_first", "ttft_first_s", "ttft_first_s", "s"),
        ("reasoning", "reasoning_tokens", None, "tokens"),
        ("decode_task_median", "decode_tok_s_median", None, "tokens/s"),
        ("power_task_mean", "mean_power_w", None, "W"),
        ("environment_time", "env_time_s", None, "s"),
        ("itl_task_mean", "itl_mean_ms", None, "ms"),
        ("prefill_task_median", "prefill_tok_s_median", None, "tokens/s"),
        ("max_context", "max_context_used", None, "tokens"),
    ]
    for device, frame in [("M4", ms), ("RTX", rs)]:
        for name in frame.index:
            g = (
                m[m.name.eq(name)]
                if device == "M4"
                else rt[rt.config.eq(frame.loc[name, "config"])]
            )
            assert len(g) == g.task_id.nunique() == 150
            for metric, m4col, rtxcol, unit in specs:
                column = m4col if device == "M4" else rtxcol
                if column is None:
                    continue
                values = g[column]
                if device == "RTX" and metric == "energy":
                    values = values[g.energy_valid.eq(True)]
                stats = distribution(values)
                if metric == "energy":
                    expected_n = (
                        150 if device == "M4" else int(frame.loc[name, "valid_task_energy_count"])
                    )
                    assert stats["n"] == expected_n
                for stat, value in stats.items():
                    frame.loc[name, f"{metric}_{stat}"] = value
                distributions.append(
                    {
                        "device": device,
                        "name": name,
                        "metric": metric,
                        "unit": unit,
                        "source_column": column,
                        "scheduled_n": 150,
                        **stats,
                    }
                )
    pd.DataFrame(distributions).to_csv(DATA / "task-distributions.csv", index=False)
    ms.to_csv(DATA / "m4-summary.csv")
    rs.to_csv(DATA / "rtx-summary.csv")
    paired_thinking = paired(
        m[m.name.eq("MiniCPM")][["task_id", "success"]],
        m[m.name.eq("MiniCPM off")][["task_id", "success"]],
    )
    ptq = rt[rt.config.str.contains("lfm25-q4_0__", regex=False)][["task_id", "success"]]
    qad = rt[rt.config.str.contains("lfm25-qad-q4_0__", regex=False)][["task_id", "success"]]
    paired_qad = paired(qad, ptq)
    assert paired_qad["a_only"] == 13 and paired_qad["b_only"] == 7
    agreement = {}
    for name in ["Granite", "LFM QAD", "MiniCPM"]:
        a = m[m.name.eq(name)][["task_id", "success"]]
        b = rt[rt.config.eq(rs.loc[name, "config"])][["task_id", "success"]]
        agreement[name] = paired(a, b)
    # The source documents retain a source-relative set of measurements; RTX sequence
    # summaries avoid an available-case mean that silently drops short invalid windows.
    audit = {
        "m4_rows": len(m),
        "rtx_attempts": len(rt),
        "complete_rtx_configs": len(rs),
        "thinking_paired": paired_thinking,
        "qad_paired": paired_qad,
        "cross_device": agreement,
        "m4_top10_energy_share": ms.top10_energy_share.to_dict(),
        "distribution_method": "Equal-task mean, median and linear-interpolated p90; includes failures. RTX energy uses valid windows only; sequence totals remain separate.",
        "distribution_rows": len(distributions),
        "rtx_task_energy_n": rs.energy_n.astype(int).to_dict(),
    }
    (DATA / "verified-statistics.json").write_text(json.dumps(audit, indent=2) + "\n")

    # Paired device panels: deliberately different energy boundaries and axes.
    for device in ["M4", "RTX"]:
        fig, ax = plt.subplots(figsize=(7.1, 4.55))
        keys = (
            ["MiniCPM off", "LFM QAD", "MiniCPM", "Granite"]
            if device == "M4"
            else ["LFM PTQ", "LFM QAD", "MiniCPM", "Granite", "Nemotron"]
        )
        for name in keys:
            if device == "M4":
                v = ms.loc[name]
                x, y, k = v.j_task, v.accuracy, v.successes
            else:
                v = rs.loc[name]
                x, y, k = v.sequence_gpu_j_per_task, v.accuracy_percent, v.successes
            lo, hi = wilson(k, 150)
            ax.errorbar(
                x, y, yerr=[[y - lo], [hi - y]], color=COLORS[name], alpha=0.24, lw=1.2, capsize=3
            )
            ax.scatter(
                x,
                y,
                s=140,
                color=COLORS[name],
                marker="s" if name == "MiniCPM off" else "o",
                zorder=3,
                edgecolor="white",
                lw=0.8,
            )
            offset = {
                "MiniCPM off": (10, 10),
                "LFM QAD": (10, 8),
                "MiniCPM": (-24, -27),
                "Granite": (-32, 10),
                "LFM PTQ": (8, -27),
                "Nemotron": (8, -25),
            }[name]
            ax.annotate(
                name,
                (x, y),
                xytext=offset,
                textcoords="offset points",
                fontsize=13,
                weight="bold",
                color=COLORS[name],
            )
        frontier = (
            ["MiniCPM off", "LFM QAD", "Granite"]
            if device == "M4"
            else ["LFM PTQ", "LFM QAD", "Granite"]
        )
        xs = [
            ms.loc[k, "j_task"] if device == "M4" else rs.loc[k, "sequence_gpu_j_per_task"]
            for k in frontier
        ]
        ys = [
            ms.loc[k, "accuracy"] if device == "M4" else rs.loc[k, "accuracy_percent"]
            for k in frontier
        ]
        ax.plot(xs, ys, "--", color=TEAL, alpha=0.5, lw=1.4)
        ax.set_ylim(40, 84)
        ax.set_xlim(0, 2400 if device == "M4" else 5100)
        ax.set_xlabel(
            "Mean system J/task above idle (PSTR)"
            if device == "M4"
            else "Mean gross GPU-board sequence J/task",
            fontsize=12,
        )
        ax.set_ylabel("Strict task success (%)", fontsize=12)
        ax.grid(axis="y", color=LINE)
        ax.set_axisbelow(True)
        save(fig, f"frontier-{device.lower()}")

    # Memory: an accounting decomposition, not an independently fitted predictor.
    decomp = pd.DataFrame(report["notes"]["footprint_decomposition"])
    decomp.to_csv(DATA / "memory-decomposition.csv", index=False)
    d = decomp[decomp.device.eq("M4")].set_index("family").loc[["lfm25", "minicpm5", "granite"]]
    fig, ax = plt.subplots(figsize=(9.6, 4.3))
    labels = ["LFM2.5 QAD", "MiniCPM5", "Granite 4.2"]
    y = np.arange(3)
    ax.barh(y, d.weights_gib, color=BLUE, height=0.54, label="Weights (approx. file size)")
    ax.barh(
        y,
        d.kv16k_gib,
        left=d.weights_gib,
        color=TEAL,
        height=0.54,
        label="f16 KV at 16K (computed)",
    )
    ax.barh(
        y,
        d.rest_gib,
        left=d.weights_gib + d.kv16k_gib,
        color="#C6CFD8",
        height=0.54,
        label="Measured residual",
    )
    for i, (_, v) in enumerate(d.iterrows()):
        ax.text(
            v.measured_gib + 0.07,
            i,
            f"{v.measured_gib:.2f} GiB",
            va="center",
            weight="bold",
            fontsize=16,
        )
        ax.text(
            v.weights_gib + v.kv16k_gib / 2,
            i,
            f"{v.kv16k_gib:.2f}",
            va="center",
            ha="center",
            color="white",
            fontsize=13,
            weight="bold",
        )
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 4.2)
    ax.set_xlabel("Peak process footprint (GiB)")
    ax.grid(axis="x", color=LINE)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False, fontsize=12)
    save(fig, "memory-decomposition")

    # Show the skew directly: means alone hide short typical tasks and long tails.
    keys = ["LFM QAD", "Granite", "MiniCPM"]
    v = ms.loc[keys]
    fig, ax = plt.subplots(figsize=(10.1, 4.7))
    ys = np.arange(len(keys))
    for offset, stat, label, color in [
        (-0.23, "mean", "Average", TEAL),
        (0, "median", "Median", BLUE),
        (0.23, "p90", "p90", GOLD),
    ]:
        values = v[f"output_{stat}"]
        ax.barh(ys + offset, values, height=0.2, color=color, label=label)
        for y, value in zip(ys + offset, values, strict=True):
            ax.text(value + 180, y, f"{value:,.0f}", va="center", fontsize=11, color=color)
    ax.set_yticks(ys, [f"{key}\n{ms.loc[key, 'reasoning_share']:.0%} reasoning" for key in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, 18000)
    ax.set_xlabel("Output tokens per task · M4 · n=150 per model", fontsize=12)
    ax.grid(axis="x", color=LINE)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=12)
    save(fig, "reasoning-tokens")

    fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.85))
    for ax, col, title, suffix in [
        (axs[0], "accuracy", "Task success", "%"),
        (axs[1], "j_task", "Energy per task", " J"),
        (axs[2], "j_success", "Energy per success", " J"),
    ]:
        if col == "j_task":
            for dx, stat, label, color in [
                (-0.25, "mean", "Avg", TEAL),
                (0, "median", "Med", BLUE),
                (0.25, "p90", "p90", GOLD),
            ]:
                values = [ms.loc[n, f"energy_{stat}"] for n in ["MiniCPM off", "MiniCPM"]]
                bars = ax.bar(np.arange(2) + dx, values, width=0.23, color=color, label=label)
                ax.bar_label(bars, labels=[f"{v:,.0f}" for v in values], fontsize=9, padding=3)
            ax.set_xticks([0, 1], ["Off", "On"])
            ax.set_title("Task energy (J)", fontsize=14, weight="bold", pad=16)
            ax.set_ylim(0, ms.energy_p90.max() * 1.05)
            ax.legend(
                loc="upper left",
                frameon=False,
                fontsize=9,
                ncol=3,
                handlelength=1,
                columnspacing=0.6,
            )
            ax.grid(axis="y", color=LINE)
            ax.set_axisbelow(True)
            continue
        values = [ms.loc[n, col] for n in ["MiniCPM off", "MiniCPM"]]
        ax.bar(["Off", "On"], values, width=0.56, color=["#A4BBDD", BLUE])
        ax.set_title(title, fontsize=14, weight="bold", pad=16)
        ax.set_ylim(0, max(values) * 1.28)
        for i, num in enumerate(values):
            ax.text(
                i,
                num + max(values) * 0.04,
                f"{num:.1f}{suffix}" if col == "accuracy" else f"{num:,.0f}{suffix}",
                ha="center",
                fontsize=14,
                weight="bold",
            )
        ax.grid(axis="y", color=LINE)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.0)
    save(fig, "thinking-on-off")

    # Strict reward and relaxed ENV-only diagnostic are explicitly different metrics.
    diag = pd.read_csv(RTX / "diagnostics/telecom-environment-summary.csv")
    fig, ax = plt.subplots(figsize=(7.3, 4.1))
    ys = np.arange(2)
    dd = [
        diag[diag.config.str.contains(k, regex=False)].iloc[0]
        for k in ["lfm25-q4_0__", "lfm25-qad-q4_0__"]
    ]
    ax.barh(
        ys + 0.16,
        [v.strict_successes for v in dd],
        height=0.29,
        color=PURPLE,
        label="Official strict success",
    )
    ax.barh(
        ys - 0.16,
        [v.environment_goal_successes for v in dd],
        height=0.29,
        color=TEAL,
        label="ENV-only diagnostic",
    )
    for i, v in enumerate(dd):
        ax.text(0.25, i + 0.16, "0 / 20", va="center", fontsize=15, color=PURPLE, weight="bold")
        ax.text(
            v.environment_goal_successes + 0.3,
            i - 0.16,
            f"{v.environment_goal_successes} / 20",
            va="center",
            fontsize=15,
            color=TEAL,
            weight="bold",
        )
    ax.set_yticks(ys, ["LFM PTQ", "LFM QAD"])
    ax.invert_yaxis()
    ax.set_xlim(0, 20)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Tasks passing each check · RTX")
    ax.grid(axis="x", color=LINE)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=12)
    save(fig, "telecom-diagnostic")

    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.8))
    for ax, device in zip(axs, ["M4", "RTX"], strict=True):
        keys = (
            ["MiniCPM off", "LFM QAD", "MiniCPM", "Granite"]
            if device == "M4"
            else ["LFM PTQ", "LFM QAD", "Nemotron", "MiniCPM", "Granite"]
        )
        vals = [
            ms.loc[k, "j_success"] if device == "M4" else rs.loc[k, "sequence_gpu_j_per_success"]
            for k in keys
        ]
        ax.barh(keys, vals, color=[COLORS[k] for k in keys], height=0.57)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) * 1.24)
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * 0.025, i, f"{v:,.0f}", va="center", fontsize=12, weight="bold")
        ax.set_title(device + " · J/success", loc="left", weight="bold", pad=18)
        ax.grid(axis="x", color=LINE)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=4)
    save(fig, "energy-per-success")

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for k in ["LFM QAD", "Granite", "MiniCPM", "MiniCPM off"]:
        a = m[m.name.eq(k)].e_task_above_floor_j.sort_values(ascending=False).to_numpy()
        ax.plot(
            np.r_[0, np.arange(1, 151) / 1.5],
            np.r_[0, np.cumsum(a) / a.sum() * 100],
            label=k,
            color=COLORS[k],
            lw=2.2,
        )
    ax.axvline(10, color=MUTED, ls=":", lw=1.5)
    ax.set(
        xlim=(0, 100),
        ylim=(0, 101),
        xlabel="Tasks, ordered from highest energy (%)",
        ylabel="Cumulative energy (%)",
    )
    ax.grid(color=LINE, alpha=0.65)
    ax.legend(loc="lower right", frameon=False)
    save(fig, "energy-tail")

    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    for i, name in enumerate(["Granite", "LFM QAD", "MiniCPM"]):
        ax.scatter(i - 0.12, ms.loc[name, "accuracy"], s=150, color=COLORS[name], marker="o")
        ax.scatter(
            i + 0.12, rs.loc[name, "accuracy_percent"], s=150, color=COLORS[name], marker="s"
        )
        ax.plot(
            [i - 0.12, i + 0.12],
            [ms.loc[name, "accuracy"], rs.loc[name, "accuracy_percent"]],
            color=COLORS[name],
        )
        ax.text(i, 56, f"{agreement[name]['agreement']:.0%} agreement", ha="center", fontsize=13)
    ax.set_xticks(range(3), ["Granite", "LFM QAD", "MiniCPM"])
    ax.set_ylim(52, 79)
    ax.set_ylabel("Strict task success (%)")
    ax.plot([], [], "o", color=INK, label="M4")
    ax.plot([], [], "s", color=INK, label="RTX")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color=LINE)
    save(fig, "cross-device-accuracy")

    # Retain original report figure as a historical source; compute a fresh comparison.
    repro = json.loads((ROOT / "results/2026-10-17_repro_quant_tradeoffs/summary.json").read_text())
    rp = pd.DataFrame(repro)
    ratios = []
    for _, q in rp.iterrows():
        base = {"nf4": "bf16", "gguf-Q4_K_M": "gguf-BF16", "mlx-q4": "mlx-bf16"}.get(q["format"])
        if not base:
            continue
        b = rp[(rp.model == q.model) & (rp["format"] == base)]
        if len(b) == 1 and pd.notna(q.e_dec_pstr) and b.iloc[0].e_dec_pstr > 0:
            ratios.append(
                {
                    "model": q.model,
                    "format": q["format"],
                    "energy_ratio": q.e_dec_pstr / b.iloc[0].e_dec_pstr,
                }
            )
    ratio = pd.DataFrame(ratios)
    ratio.to_csv(DATA / "historical-runtime-ratios.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    fmts = ["nf4", "gguf-Q4_K_M", "mlx-q4"]
    for i, f in enumerate(fmts):
        vals = ratio[ratio["format"].eq(f)].energy_ratio.to_numpy()
        jitter = np.linspace(-0.13, 0.13, len(vals))
        ax.scatter(i + jitter, vals, s=80, color=[GOLD, TEAL, BLUE][i], zorder=3)
    ax.axhline(1, color=MUTED, ls="--")
    ax.set_xticks(range(3), ["PyTorch MPS\nNF4", "llama.cpp\nQ4_K_M", "MLX\n4-bit"])
    ax.set_ylabel("Decode energy / own runtime’s 16-bit baseline")
    ax.set_ylim(0, 4.6)
    ax.grid(axis="y", color=LINE)
    ax.set_axisbelow(True)
    save(fig, "historical-runtime")

    # Every primary plot carries precise denominators and measurement scope.
    sources = [
        RTX / "configuration-summary.csv",
        RTX / "tasks.csv",
        RTX / "diagnostics/telecom-environment-summary.csv",
        M4 / "tasks.csv",
        REPORT,
        ROOT / "results/2026-10-17_repro_quant_tradeoffs/summary.json",
    ]
    (DATA / "source-hashes.json").write_text(
        json.dumps(
            {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            indent=2,
        )
        + "\n"
    )
    return ms, rs, audit


if __name__ == "__main__":
    ms, rs, audit = build()
    print(json.dumps(audit, indent=2))
