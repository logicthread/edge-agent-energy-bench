"""Build an editable PPTX and matching PDF from measured repository results."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ASSETS = OUT / "assets"
ASSETS.mkdir(exist_ok=True)
RTX = ROOT / "results/phase1-rtx-20261027"
M4 = ROOT / "results/2026-10-27_phase1_m4"
BG, INK, MUTED = "#F6F7F5", "#18343D", "#52636A"
TEAL, ORANGE, PURPLE, BLUE, GRAY = "#087F83", "#C56336", "#73549D", "#4377A0", "#7A8587"
WHITE, LINE, PALE = "#FFFFFF", "#DCE3E0", "#E4F1ED"
FONT = "DejaVu Sans"
FONTFILE = "/usr/share/fonts/TTF/DejaVuSans.ttf"
BOLDFILE = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"
plt.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": LINE,
        "savefig.facecolor": WHITE,
        "figure.facecolor": WHITE,
    }
)

cfg = pd.read_csv(RTX / "configuration-summary.csv")
complete = cfg[cfg.complete.eq(True)].copy()
assert len(complete) == 5 and complete.scheduled_tasks.eq(150).all()
ids = {
    "LFM PTQ": "lfm25-q4_0",
    "LFM QAD": "lfm25-qad-q4_0",
    "MiniCPM": "minicpm5-q4_k_m",
    "Granite": "granite42-q4_k_m",
    "Nemotron": "nemotron3-q4_k_m",
}
rows = {
    k: complete[complete.config.str.contains(v + "__", regex=False)].iloc[0] for k, v in ids.items()
}
colors = {
    "LFM PTQ": TEAL,
    "LFM QAD": "#32A89A",
    "MiniCPM": BLUE,
    "Granite": ORANGE,
    "Nemotron": PURPLE,
}
m = pd.read_csv(M4 / "tasks.csv")
m = m[m.in_subset.eq(True)].copy()
assert m.groupby("key").task_id.nunique().eq(150).all()
m4 = (
    m.groupby("key")
    .agg(
        n=("task_id", "size"),
        successes=("success", "sum"),
        energy=("e_task_above_floor_j", "mean"),
        latency=("task_latency_s", "median"),
    )
    .reset_index()
)
m4["accuracy"] = 100 * m4.successes / m4.n
m4.to_csv(OUT / "m4-subset-summary.csv", index=False)
complete.to_csv(OUT / "rtx-complete-summary.csv", index=False)


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (center - half), 100 * (center + half)


def save(fig, name):
    fig.savefig(ASSETS / f"{name}.png", dpi=210, bbox_inches="tight", pad_inches=0.17)
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight", pad_inches=0.17)
    plt.close(fig)
    return ASSETS / f"{name}.png"


# Purpose-built figures: labels and units are legible on a projected slide.
fig, ax = plt.subplots(figsize=(9.4, 5.5))
for key, row in rows.items():
    x, y = row.sequence_gpu_j_per_task / 1000, row.accuracy_percent
    lo, hi = wilson(row.successes, 150)
    ax.errorbar(
        x, y, yerr=[[y - lo], [hi - y]], color=colors[key], alpha=0.30, capsize=4, lw=1.5, zorder=1
    )
    ax.scatter(x, y, s=170, color=colors[key], edgecolor=WHITE, linewidth=1.5, zorder=3)
    dx, dy = {
        "LFM PTQ": (0.1, -3.8),
        "LFM QAD": (0.12, 1.6),
        "Granite": (-0.47, 2.1),
        "MiniCPM": (0.13, 1.6),
        "Nemotron": (0.12, -3.8),
    }[key]
    ax.annotate(key, (x, y), xytext=(x + dx, y + dy), fontsize=14, weight="bold", color=colors[key])
ax.plot(
    [rows[k].sequence_gpu_j_per_task / 1000 for k in ["LFM PTQ", "LFM QAD", "Granite"]],
    [rows[k].accuracy_percent for k in ["LFM PTQ", "LFM QAD", "Granite"]],
    color=TEAL,
    ls="--",
    alpha=0.5,
    lw=1.6,
    zorder=0,
)
ax.set(
    xlim=(0.7, 5.05),
    ylim=(52, 83),
    xlabel="GPU sequence energy per task (kJ)  → lower is better",
    ylabel="Strict task accuracy (%)  → higher is better",
)
ax.grid(axis="y", color=LINE, alpha=0.75)
ax.set_axisbelow(True)
save(fig, "rtx-frontier")

fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.7))
order = ["LFM PTQ", "LFM QAD", "Nemotron", "MiniCPM", "Granite"]
for ax, field, title, unit in [
    (axs[0], "mean_task_latency_s", "Mean end-to-end task latency", "seconds"),
    (axs[1], "peak_gpu_process_gib", "Sampled peak GPU-process memory", "GiB"),
]:
    vals = [rows[k][field] for k in order]
    ax.barh(order, vals, color=[colors[k] for k in order], height=0.57)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=13, pad=18, weight="bold")
    ax.set_xlabel(unit)
    ax.set_xlim(0, max(vals) * 1.28)
    for j, val in enumerate(vals):
        ax.text(val + max(vals) * 0.03, j, f"{val:.2f}", va="center", fontsize=13, weight="bold")
    ax.grid(axis="x", color=LINE, alpha=0.6)
    ax.set_axisbelow(True)
fig.tight_layout(w_pad=3)
save(fig, "latency-memory")

fig, ax = plt.subplots(figsize=(8.9, 4.9))
mlabels = [
    ("granite42-q4_k_m__think-on", "Granite Q4", ORANGE),
    ("lfm25-qad-q4_0__think-on", "LFM QAD Q4", TEAL),
    ("minicpm5-q4_k_m__think-off", "MiniCPM · off", BLUE),
    ("minicpm5-q4_k_m__think-on", "MiniCPM · on", BLUE),
]
for suffix, label, color in mlabels:
    r = m4[m4.key.str.endswith(suffix)].iloc[0]
    ax.scatter(
        r.energy / 1000,
        r.accuracy,
        s=160,
        color=color,
        marker="s" if label.endswith("off") else "o",
        zorder=3,
    )
    ax.annotate(
        label,
        (r.energy / 1000, r.accuracy),
        xytext=(8, -21 if label.endswith("on") else 10),
        textcoords="offset points",
        fontsize=13,
        weight="bold",
        color=color,
    )
a = m4[m4.key.str.endswith("minicpm5-q4_k_m__think-off")].iloc[0]
b = m4[m4.key.str.endswith("minicpm5-q4_k_m__think-on")].iloc[0]
ax.annotate(
    "",
    xy=(b.energy / 1000, b.accuracy),
    xytext=(a.energy / 1000, a.accuracy),
    arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 2, "linestyle": "--"},
)
ax.set(
    xlim=(0, 2.5),
    ylim=(45, 80),
    xlabel="Above-idle SoC + DRAM energy per task (kJ)",
    ylabel="Strict task accuracy (%)",
)
ax.grid(axis="y", color=LINE)
ax.set_axisbelow(True)
save(fig, "m4-reasoning")

cat = pd.read_csv(RTX / "category-summary.csv")
fig, ax = plt.subplots(figsize=(8, 4.7))
data = []
for key in order:
    c = cat[cat.config.eq(rows[key].config)].set_index("group")
    data.append(
        [c.loc[g, "accuracy_percent"] for g in ["bfcl_single", "bfcl_multi", "telecom_solo"]]
    )
arr = np.array(data)

ax.imshow(
    arr,
    vmin=0,
    vmax=100,
    cmap=LinearSegmentedColormap.from_list("task", ["#EEF2F0", "#97C9BD", "#087F83"]),
    aspect="auto",
)
ax.set_xticks(
    range(3), ["Single-turn\nn = 100", "Multi-turn\nn = 30", "Telecom\nn = 20"], fontsize=13
)
ax.set_yticks(range(5), order, fontsize=13)
for y in range(5):
    for x in range(3):
        ax.text(
            x,
            y,
            f"{arr[y, x]:.0f}%",
            ha="center",
            va="center",
            fontsize=17,
            weight="bold",
            color=WHITE if arr[y, x] > 65 else INK,
        )
ax.tick_params(length=0)
[sp.set_visible(False) for sp in ax.spines.values()]
save(fig, "task-family")

# Slide scene primitives are rendered as editable PowerPoint objects and as a PDF.
slides = []


def slide(section, title, sub="", source="", notes="", seconds=0, dark=False):
    s = {
        "section": section,
        "title": title,
        "sub": sub,
        "source": source,
        "notes": notes,
        "seconds": seconds,
        "dark": dark,
        "items": [],
    }
    slides.append(s)
    rect(s, 0, 0, 16, 9, INK if dark else BG)
    rect(s, 0.65, 0.48, 0.30, 0.07, TEAL if not dark else "#67D7BC")
    txt(s, 1.08, 0.37, 13.8, 0.3, section.upper(), 11, TEAL if not dark else "#67D7BC", True)
    txt(s, 0.65, 0.95, 14.65, 1.0, title, 31, WHITE if dark else INK, True)
    if sub:
        txt(s, 0.68, 2.0, 14.4, 0.55, sub, 16, "#BED0D1" if dark else MUTED)
    line(s, 0.65, 8.40, 15.35, 8.40, "#425B62" if dark else LINE)
    txt(
        s,
        0.67,
        8.55,
        12,
        0.25,
        source or "EDGE AGENT ENERGY BENCH  /  EVALUATION 1",
        9.3,
        "#BED0D1" if dark else MUTED,
    )
    txt(
        s,
        14.35,
        8.52,
        1,
        0.3,
        f"{len(slides):02}",
        11,
        "#BED0D1" if dark else MUTED,
        True,
        align="right",
    )
    return s


def rect(s, x, y, w, h, color, border=None):
    s["items"].append(
        {"kind": "rect", "x": x, "y": y, "w": w, "h": h, "color": color, "border": border}
    )


def line(s, x, y, x2, y2, color=LINE, width=1):
    s["items"].append(
        {"kind": "line", "x": x, "y": y, "x2": x2, "y2": y2, "color": color, "width": width}
    )


def txt(s, x, y, w, h, text, size=20, color=INK, bold=False, align="left"):
    s["items"].append(
        {
            "kind": "text",
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "text": str(text),
            "size": size,
            "color": color,
            "bold": bold,
            "align": align,
        }
    )


def image(s, path, x, y, w, h):
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    aw, ah = iw * scale, ih * scale
    s["items"].append(
        {
            "kind": "image",
            "path": str(path),
            "x": x + (w - aw) / 2,
            "y": y + (h - ah) / 2,
            "w": aw,
            "h": ah,
        }
    )


def card(s, x, y, w, h, label, value, detail="", color=TEAL):
    rect(s, x, y, w, h, WHITE)
    rect(s, x, y, 0.055, h, color)
    txt(s, x + 0.23, y + 0.20, w - 0.45, 0.4, label, 13, MUTED, True)
    txt(s, x + 0.23, y + 0.75, w - 0.45, 0.85, value, 37, color, True)
    if detail:
        txt(s, x + 0.23, y + 1.7, w - 0.45, h - 1.8, detail, 16, INK)


def callout(s, x, y, w, h, title, body, color=TEAL):
    rect(s, x, y, w, h, PALE if color == TEAL else "#FAEBE3")
    txt(s, x + 0.24, y + 0.18, w - 0.48, 0.65, title, 21, color, True)
    if body:
        txt(s, x + 0.24, y + 0.93, w - 0.48, h - 1.02, body, 17, INK)


def table(s, x, y, width, widths, headers, body, row_h=0.52, size=15):
    ys = y
    for idx, row in enumerate([headers] + body):
        rect(s, x, ys, width, row_h, INK if idx == 0 else (WHITE if idx % 2 else "#EAF0ED"))
        xx = x
        for j, value in enumerate(row):
            w = width * widths[j]
            txt(
                s,
                xx + 0.12,
                ys + 0.13,
                w - 0.22,
                row_h - 0.14,
                value,
                size,
                WHITE if idx == 0 else INK,
                idx == 0,
            )
            xx += w
        ys += row_h


s = slide(
    "Evaluation 1 · problem / baseline / experimental plan",
    "Which quantization should an agent use?",
    "A hardware-aware adapter for task accuracy, energy, latency and memory",
    dark=True,
    seconds=25,
    notes="Open with the decision: for this device and workload, which model configuration completes useful tasks within our resource budget? We built a shared measurement workflow and completed deployment baselines on M4 and RTX. Today we show evidence, limitations and the next controlled experiment. The roster and agent workload evolved from the original perplexity proposal.",
)
txt(s, 0.75, 3.03, 8.5, 1.8, "Choose by measured\nwork, not bit width.", 43, WHITE, True)
txt(s, 0.77, 5.35, 7.8, 0.8, "Apple M4  ×  NVIDIA RTX PRO 5000 Blackwell", 19, "#BED0D1")
for x, number, label in [(9.55, "150", "shared tasks"), (12.45, "5", "complete RTX configs")]:
    txt(s, x, 3.4, 2.7, 1.1, number, 58, "#67D7BC", True)
    txt(s, x, 4.65, 2.7, 0.8, label, 17, WHITE)
txt(s, 9.55, 6.2, 5.1, 0.8, "Measured pilot results\n27–28 October 2026", 17, "#BED0D1")

s = slide(
    "01 / Problem, goal & contribution",
    "Equal accuracy can hide a 2.9× energy gap.",
    "A checkpoint label does not tell us the cost of completing an agent task.",
    source="RTX • same frozen 150 tasks • configuration-summary.csv • descriptive deployment comparison",
    seconds=50,
    notes="These are two measured configurations on the same GPU and task list. MiniCPM Q4 and LFM PTQ Q4 each succeed on 100 of 150 tasks, yet their average sequence energies differ by 2.87 times. This is a cross-model deployment comparison, not evidence that one quantizer is causally superior. Our goal is to choose using accuracy, energy, latency and actual memory. The contribution is the device-aware integration and auditable selection process; no new quantization algorithm is claimed.",
)
card(
    s, 0.7, 2.9, 4.55, 2.85, "LFM2.5 · PTQ Q4_0", "1,236 J/task", "100 / 150 tasks successful", TEAL
)
card(
    s, 5.5, 2.9, 4.55, 2.85, "MiniCPM5 · Q4_K_M", "3,552 J/task", "100 / 150 tasks successful", BLUE
)
txt(s, 10.6, 3.0, 4.55, 0.5, "OUR OPTIMIZATION GOAL", 13, TEAL, True)
txt(s, 10.6, 3.8, 4.5, 1.6, "Minimize energy\nper successful task", 28, INK, True)
txt(s, 10.6, 5.5, 4.5, 1.6, "Subject to task accuracy,\nlatency and memory limits.", 20, MUTED)
txt(
    s,
    0.85,
    6.5,
    9.1,
    0.9,
    "Contribution: a measured, hardware-specific choice of model + quantization.",
    25,
    INK,
    True,
)

s = slide(
    "02 / Proposed approach",
    "One adapter. Two device stacks. Auditable choices.",
    "The collection components exist; validated automatic recommendation is the next step.",
    seconds=55,
    source="Implementation: harness/hardware_adapter.py • shared Phase 1 workers • scripts/run_phase1_rtx.py",
    notes="Read the pipeline left to right. Detect the device and available memory; select a compatible runtime and checkpoint; execute the frozen workload; pair checker outcomes with counter-based energy, latency and memory; then filter feasible points and compute a frontier. Detector/configuration, worker-based execution and reporting exist. The current hardware adapter has legacy roster mappings, so fully wiring this roster into automatic recommendations remains work. Device compatibility and sensor scope are explicit. No mixed layer quantization is included in this campaign.",
)
steps = [
    ("01", "DETECT", "Device, VRAM,\nenergy source"),
    ("02", "CONFIGURE", "Checkpoint, runtime,\nquantization"),
    ("03", "MEASURE", "Same tasks, paired\nquality + cost"),
    ("04", "SELECT", "Feasible points →\nPareto choices"),
]
for i, (n, label, body) in enumerate(steps):
    x = 0.7 + i * 3.72
    rect(s, x, 3.0, 3.45, 2.5, WHITE)
    txt(s, x + 0.22, 3.2, 2.9, 0.4, n, 14, TEAL, True)
    txt(s, x + 0.22, 3.85, 3, 0.5, label, 20, INK, True)
    txt(s, x + 0.22, 4.55, 3, 1, body, 17, MUTED)
    if i < 3:
        txt(s, x + 3.46, 3.95, 0.3, 0.5, "→", 23, TEAL, True)
callout(
    s,
    0.7,
    5.95,
    7.05,
    1.65,
    "Apple M4 · Metal",
    "PSTR SoC + DRAM energy; process physical footprint.",
)
callout(s, 8.0, 5.95, 7.3, 1.65, "RTX · CUDA", "NVML GPU-board energy; sampled GPU-process memory.")

s = slide(
    "03 / Baseline protocol",
    "150 tasks, one scoring contract.",
    "Strict task success is the primary quality metric; failures remain in the denominator.",
    seconds=55,
    source="benchmarks/phase1/subset_150.json • official BFCL / tau2 checkers • subset results, not leaderboard scores",
    notes="The original proposal used perplexity as the quality anchor. The current agent study uses official task checkers because useful tool execution is our outcome. The frozen workload contains 100 BFCL single-turn, 30 BFCL multi-turn, and 20 tau2 telecom solo tasks. Upstream live category names denote static datasets here, not live internet use. Tools and simulators run locally. Identical IDs, greedy decoding and 16K context apply. Energy is paired with the same task configuration. Successes per total energy includes energy spent on failed tasks. Scope boundaries differ by device and must remain separate.",
)
for x, value, label, col in [
    (0.7, "100", "BFCL single-turn", TEAL),
    (4.02, "30", "BFCL multi-turn", BLUE),
    (7.34, "20", "tau2 telecom solo", PURPLE),
]:
    card(s, x, 2.9, 3.08, 2.5, label, value, "Local tools / simulation", col)
rect(s, 10.78, 2.9, 4.5, 2.5, INK)
txt(s, 11.02, 3.15, 3.98, 0.5, "TASK ACCURACY", 13, "#67D7BC", True)
txt(s, 11.02, 3.95, 3.98, 1, "Successful tasks\n÷ 150 × 100%", 25, WHITE, True)
for x, label, body in [
    (0.8, "CONTROL", "16K context · greedy · one slot\nf16 KV · cache reset per task"),
    (5.65, "COST", "J/task + successes/kJ\nMean latency + measured peak memory"),
    (10.55, "INTEGRITY", "Frozen revisions, tool traces,\ncounters, hashes and exclusions"),
]:
    txt(s, x, 6.0, 4.5, 0.4, label, 13, TEAL, True)
    txt(s, x, 6.65, 4.5, 1.2, body, 18, INK)

s = slide(
    "04 / Completed baselines",
    "The deployment baseline is complete. The precision ladder is not.",
    "Eight model–quantization–device combinations, plus a same-weight thinking comparison on M4.",
    seconds=45,
    source="RTX: configuration-summary.csv • M4: frozen subset rows of tasks.csv • each complete cell uses 150 task IDs",
    notes="The table shows completed baseline measurements in the shared study. Five RTX configurations and three M4 quantized deployments have all 150 tasks; M4 MiniCPM has an extra thinking-off setting. Qwen is partial and excluded from the primary ranking, although all 100 single-turn tasks completed. No RTX BF16 or Q8 accuracy acquisition completed. So the deployment baseline is real, but the causal precision effect remains unmeasured. Local checkpoint downloads do not count as experiments.",
)
table(
    s,
    0.7,
    2.9,
    14.6,
    [0.22, 0.25, 0.27, 0.26],
    ["MODEL", "RTX · COMPLETE", "M4 · COMPLETE", "16-BIT / Q8 LADDER"],
    [
        ["MiniCPM5-2B", "Q4_K_M", "Q4_K_M · thinking on/off", "Pending"],
        ["LFM2.5-2.6B", "PTQ Q4_0 + QAD Q4_0", "QAD Q4_0", "Pending"],
        ["Granite 4.2 3B", "Q4_K_M", "Q4_K_M", "Pending"],
        ["Nemotron 3 Nano 4B", "Q4_K_M", "Not completed", "Pending"],
        ["Qwen3-8B", "Partial: 108 / 150 attempts", "Not completed", "Pending"],
    ],
    row_h=0.59,
    size=16,
)
callout(
    s,
    0.7,
    6.95,
    14.6,
    0.95,
    "Next priority: complete one model’s BF16 → Q8 → Q4 ladder before expanding breadth.",
    "",
)

s = slide(
    "05 / RTX results",
    "LFM defines the low-cost end of the observed frontier.",
    "Five complete Q4 configurations on one RTX PRO 5000 Blackwell.",
    seconds=65,
    source="RTX configuration-summary.csv • vertical bars: 95% Wilson task intervals • one acquisition per point",
    notes="The dashed line is the observed accuracy–energy frontier across these deployments. LFM PTQ is cheapest at 1236 J/task; LFM QAD has 70.7 percent success at 1372 J; Granite reaches 71.3 percent at 4369 J. Granite succeeds on just one more task than LFM QAD while using 3.19 times its energy. We do not claim the tiny accuracy difference is significant. These task intervals do not measure energy uncertainty or acquisition-to-acquisition variation. Cross-family points help choose deployments; isolate quantization effects only within a matched model.",
)
image(s, ASSETS / "rtx-frontier.png", 0.65, 2.65, 10.3, 5.45)
card(
    s,
    11.25,
    2.9,
    4.0,
    2.3,
    "LFM QAD vs Granite",
    "−69%",
    "Energy vs Granite; 106 vs 107 successes",
    TEAL,
)
callout(
    s,
    11.25,
    5.5,
    4.0,
    2.3,
    "Interpretation",
    "A useful deployment tradeoff; one pass does not establish repeatability.",
)

s = slide(
    "06 / Latency & memory",
    "The efficient deployments also use less time and memory.",
    "Mean end-to-end task latency and sampled configuration-level GPU-process peak.",
    seconds=40,
    source="RTX configuration-summary.csv • GPU memory sampled ~250 ms after server load; loading peaks excluded",
    notes="Here we keep latency and memory separate rather than mixing units into one score. LFM uses 4.13 to 4.58 seconds per task and 2.21 GiB process memory; Granite uses 14.59 seconds and 3.67 GiB. Memory is the running configuration peak, sampled after loading. It is not a per-task allocator maximum or the checkpoint file size. The chosen deployment must satisfy the actual memory and latency limits before energy ranking.",
)
image(s, ASSETS / "latency-memory.png", 0.8, 2.8, 14.4, 4.5)
txt(
    s,
    0.95,
    7.57,
    14,
    0.4,
    "Memory feasibility is a measured constraint—not a model download size.",
    20,
    TEAL,
    True,
)

s = slide(
    "07 / Within-model comparison",
    "LFM QAD buys 6 more successes for about 11% more energy.",
    "Same model family, Q4_0 format, task IDs and RTX runtime; published checkpoint comparison.",
    seconds=55,
    source="RTX summary + paired task outcomes • PTQ: 100/150 • QAD: 106/150 • no controlled same-data QAT claim",
    notes="The useful matched pair we already have is published LFM PTQ versus QAD in the same Q4_0 format. QAD gains 4 percentage points, with energy up 11.0 percent and latency up 11.0 percent, memory unchanged. Pairing reveals 13 QAD-only successes and 7 PTQ-only successes. The exact two-sided McNemar probability is approximately 0.263, so treat the accuracy gain as a pilot signal rather than established superiority. QAD artifacts do not establish controlled same-data PTQ versus QAT training.",
)
for x, label, value, detail, col in [
    (0.7, "ACCURACY", "+4.0 pp", "66.7% → 70.7%", TEAL),
    (4.42, "GPU ENERGY", "+11.0%", "1,236 → 1,372 J/task", ORANGE),
    (8.14, "MEAN LATENCY", "+11.0%", "4.13 → 4.58 s", ORANGE),
    (11.86, "GPU MEMORY", "Unchanged", "2.21 GiB for both", TEAL),
]:
    card(s, x, 2.95, 3.44, 2.65, label, value, detail, col)
rect(s, 0.7, 6.1, 8.75, 1.65, WHITE)
txt(s, 0.95, 6.35, 8.2, 0.7, "Paired outcomes: 13 QAD-only vs 7 PTQ-only successes.", 19, INK, True)
txt(
    s,
    0.95,
    7.05,
    8.2,
    0.4,
    "Single-run evidence; task outcome variability remains material.",
    16,
    MUTED,
)
txt(
    s,
    10.0,
    6.35,
    4.8,
    1.15,
    "Training data and compute were not controlled locally.",
    20,
    ORANGE,
    True,
)

s = slide(
    "08 / M4 results & an initial ablation",
    "Thinking changes the frontier—even with the same weights.",
    "MiniCPM5 Q4 on M4: +14 accuracy points at 7.2× measured task energy.",
    seconds=55,
    source="M4 tasks.csv • same subset_150 • PSTR above-idle SoC+DRAM energy • do not compare joules with RTX",
    notes="This is the teammate’s M4 evidence. MiniCPM thinking-off yields 51.3 percent at 191 J/task; thinking-on yields 65.3 percent at 1370 J. LFM QAD gives 68.7 percent at 552 J, Granite 72 percent at 1991 J. The on/off effect is preliminary because MiniCPM thinking-on spans sessions and the later session charged from 43 percent battery. Thinking-off was extracted from the earlier 400-task run on exactly these IDs. These scope and thermal conditions prevent a clean causal energy claim. M4 is idle-subtracted SoC plus DRAM; RTX is gross GPU board, so show separate panels and avoid cross-device joule ratios.",
)
image(s, ASSETS / "m4-reasoning.png", 0.65, 2.8, 10.1, 4.95)
card(s, 11.1, 2.95, 4.15, 2.4, "LFM QAD ON M4", "68.7%", "552 J/task · 1.92 GiB", TEAL)
callout(
    s,
    11.1,
    5.65,
    4.15,
    2.1,
    "Repeat under controls",
    "MiniCPM on spans sessions and battery conditions.",
    ORANGE,
)

s = slide(
    "09 / Failure analysis",
    "A valid tool call is part of task accuracy.",
    "Single-turn success can mask weaker multi-step execution and completion protocol failures.",
    seconds=50,
    source="RTX category-summary.csv • official strict score retained • ENV-only diagnostic is not replacement accuracy",
    notes="The heatmap shows strong single-turn scores but lower multi-turn and telecom performance. A diagnostic replay found LFM PTQ reached the correct environment goal in 15 of 20 telecom tasks while strict success remained zero. Tau2 solo requires the done tool call; natural-language endings fail. ENV-only bypasses termination gating and ignores ACTION and COMMUNICATE requirements, so we do not change primary accuracy. This motivates an ablation of constrained tool-call output on development tasks, followed by frozen held-out evaluation.",
)
image(s, ASSETS / "task-family.png", 0.65, 2.85, 9.2, 4.65)
card(
    s,
    10.25,
    2.95,
    5.0,
    2.3,
    "LFM PTQ · TELECOM",
    "0 / 20 strict",
    "15 / 20 ENV-only goal checks",
    PURPLE,
)
callout(
    s,
    10.25,
    5.6,
    5.0,
    2.05,
    "Next ablation",
    "Constrain tool-call output; retain strict official scoring.",
)

s = slide(
    "10 / Experimental plan",
    "Finish the ladder, then test the adapter’s decision.",
    "Primary experiment: within-model precision comparisons. Secondary: execution-policy ablations.",
    seconds=65,
    source="Planned experiments • full-precision baseline is model-specific • published QAD is a separate artifact",
    notes="First prioritize LFM BF16, Q8, PTQ Q4 and QAD Q4; then MiniCPM F16/Q8/Q4 and Granite BF16/Q8/Q4. Finish each model matrix before widening. Keep checkpoint lineage, tokenizer, workload, context, cache and runtime controlled. Some published GGUF precisions may not derive from an identical source revision, so verify manifests and make conversions from the same pinned source if needed. Then test thinking/output budget and tool-call constraints as separate factors. Use only development tasks to pick rules; freeze the rule and evaluate on untouched tasks. Current subset data are exploratory and must not masquerade as held-out selector validation. Batch size remains one for sequential interactive agents; concurrency is a later extension of the original proposal.",
)
table(
    s,
    0.7,
    2.9,
    14.6,
    [0.16, 0.31, 0.28, 0.25],
    ["ORDER", "COMPARISON", "QUESTION", "CONTROL"],
    [
        [
            "1 · LFM",
            "BF16 / Q8 / PTQ Q4 / QAD Q4",
            "Best precision for a quality budget?",
            "Same lineage + runtime",
        ],
        ["2 · MiniCPM", "F16 / Q8 / Q4", "Does the result generalize?", "Same frozen task IDs"],
        [
            "3 · Granite",
            "BF16 / Q8 / Q4",
            "Is higher accuracy worth the cost?",
            "Same context + KV",
        ],
        [
            "4 · Ablations",
            "Thinking budget; tool-call grammar",
            "Can policy remove wasted work?",
            "Change one factor",
        ],
    ],
    row_h=0.70,
    size=15,
)
callout(
    s,
    0.7,
    6.35,
    7.1,
    1.5,
    "Select on development tasks",
    "Freeze rules before an untouched evaluation set.",
)
callout(
    s,
    8.05,
    6.35,
    7.2,
    1.65,
    "Repeat independently",
    "Target ≥3 acquisitions; rotate order and log thermal state.",
)

s = slide(
    "11 / How we establish success",
    "A defensible result is a feasible choice with uncertainty.",
    "Improve energy efficiency against the same model’s 16-bit baseline, under a quality constraint.",
    seconds=40,
    notes="Close with the key rubric question. The proposed approach should complete more useful work per joule than a full-precision default while staying inside declared accuracy, latency and memory limits. The baseline must use the same model and held-out tasks. Predeclare the allowed accuracy loss and latency budget for the deployment; do not pick them after looking at test results. Use paired task uncertainty and independent acquisition variation. The 150-task pilot may be unable to resolve a small quality tolerance; then expand the disjoint test set or report inconclusive. Current contribution is a functioning pipeline and measured deployment baseline. Same-model precision evidence and validated automatic selection are next.",
    dark=True,
)
for x, n, title, body in [
    (0.8, "01", "Feasible", "Fits measured memory\nand latency limits."),
    (5.85, "02", "Quality-preserving", "Paired accuracy loss stays\nwithin a declared tolerance."),
    (10.9, "03", "Repeatably efficient", "Lower J/task and J/success\nacross independent runs."),
]:
    txt(s, x, 3.0, 4.3, 0.5, n, 18, "#67D7BC", True)
    txt(s, x, 3.85, 4.3, 0.6, title, 26, WHITE, True)
    txt(s, x, 4.8, 4.3, 1.3, body, 20, "#BED0D1")
line(s, 0.8, 6.5, 15.1, 6.5, "#425B62")
txt(
    s,
    0.8,
    6.95,
    14,
    1,
    "Completed: paired measurements and deployment baselines.\nNext: matched precision ladders and held-out recommendation validation.",
    23,
    WHITE,
    True,
)

# Backup slides contain full numbers and questions likely to arise in evaluation.
s = slide(
    "Backup A / Full RTX baseline",
    "Every completed RTX point, with all four metrics.",
    "Same 150 tasks • thinking on where supported • LFM has no thinking toggle.",
    source="RTX configuration-summary.csv • energy = validated sequence total / 150",
    notes="Qwen Q4 is partial: 108 attempted, including the cutoff-marked final attempt; all 100 single-turn tasks completed, 84 successful. It is excluded from the 150-task ranking. MiniCPM Q8 was queued but not started.",
)
body = []
for key in ["LFM PTQ", "LFM QAD", "MiniCPM", "Granite", "Nemotron"]:
    r = rows[key]
    body.append(
        [
            key,
            f"{int(r.successes)} / 150",
            f"{r.accuracy_percent:.1f}%",
            f"{r.sequence_gpu_j_per_task:,.0f}",
            f"{r.mean_task_latency_s:.2f}",
            f"{r.peak_gpu_process_gib:.2f}",
        ]
    )
table(
    s,
    0.7,
    2.9,
    14.6,
    [0.24, 0.16, 0.15, 0.17, 0.14, 0.14],
    ["CONFIGURATION", "SUCCESSES", "ACCURACY", "J / TASK", "MEAN s", "PEAK GiB"],
    body,
    row_h=0.62,
    size=16,
)
txt(
    s,
    0.85,
    7.0,
    14,
    0.65,
    "Qwen3-8B Q4: partial 108/150 attempts; excluded from this primary table and frontier.",
    19,
    ORANGE,
    True,
)

s = slide(
    "Backup B / Measurement scope",
    "The same task list does not make energy boundaries equal.",
    "Use separate device frontiers until equivalent energy boundaries are established.",
    notes="The RTX sequence total includes GPU idle during local CPU tools and the gaps between task records. It excludes model load, warmup and host CPU energy. Per-task energies have coverage 146/150 for MiniCPM, 147/150 for each LFM and 150/150 for Granite/Nemotron. Longer sequence totals are validated independently and do not impute missing short-window readings. M4 uses lag-corrected above-idle PSTR and lifetime-max process physical footprint.",
)
table(
    s,
    0.7,
    2.9,
    14.6,
    [0.25, 0.37, 0.38],
    ["DIMENSION", "RTX", "M4"],
    [
        ["Energy source", "NVML cumulative GPU counter", "Lag-corrected SMC PSTR"],
        [
            "Energy boundary",
            "Gross GPU-board sequence window",
            "Above-idle SoC + DRAM task windows",
        ],
        ["Memory", "Sampled GPU-process peak", "Lifetime-max process physical footprint"],
        [
            "Acquisition conditions",
            "30 s warmup; transfer overlap logged",
            "Heat-soaked; MiniCPM session caveat",
        ],
        ["Evidence strength", "One acquisition per config", "One pass per setting; no repeats"],
    ],
    row_h=0.68,
    size=15,
)
txt(
    s,
    0.85,
    7.4,
    14,
    0.55,
    "No cross-device joule ratio. No energy confidence interval from a single acquisition.",
    20,
    ORANGE,
    True,
)

s = slide(
    "Backup C / Statistics & selection",
    "Separate task uncertainty from acquisition variability.",
    "A single pilot cannot establish a small accuracy loss or a stable energy saving.",
    notes="Strict accuracy is successes divided by scheduled tasks for complete configurations. Wilson intervals quantify marginal binomial-style task uncertainty only for the sampled workload; they do not correct for sampling design or represent hardware repeats. Paired bootstrap or exact McNemar checks use matched task outcomes. LFM PTQ/QAD has discordance 13 versus 7, exact two-sided p about .263. Use independent loads/acquisitions for energy and thermal uncertainty. Do not inflate n by rerunning greedy inference on the same tasks.",
)
callout(
    s,
    0.7,
    2.95,
    7.1,
    2.05,
    "Accuracy",
    "Matched-task deltas; paired intervals and exact discordance tests.",
)
callout(
    s,
    8.05,
    2.95,
    7.2,
    2.05,
    "Energy, latency and memory",
    "Independent acquisitions; distributions, tails and validity coverage.",
)
callout(
    s,
    0.7,
    5.45,
    7.1,
    2.05,
    "Selection vs evaluation",
    "Tune policies on development tasks; evaluate frozen rules on untouched tasks.",
)
callout(
    s,
    8.05,
    5.45,
    7.2,
    2.05,
    "If evidence is insufficient",
    "Expand the held-out workload or report the comparison as inconclusive.",
    ORANGE,
)

s = slide(
    "Backup D / Scope, provenance & reproducibility",
    "The claims stop where the measurements stop.",
    "All plotted values are derived from committed task records or verified acquisition summaries.",
    notes="Repository snapshot 3680648. Raw RTX archives and SHA receipts are tracked. Figures are reproducible with build.py. Full-precision checkpoints downloaded locally are not completed experiments. No inference Nsight performance claim is made in this campaign. The older proposal had batch/perplexity questions; this task-level agent study keeps batch one and task success primary, with mechanism profiling and concurrency deferred.",
)
for y, label, body in [
    (2.9, "MEASURED", "Q4 deployments, published LFM PTQ/QAD, M4 thinking on/off."),
    (
        4.15,
        "NOT YET ESTABLISHED",
        "BF16→Q8→Q4 benefit; same-data QAT advantage; selector generalization.",
    ),
    (5.55, "SOURCE OF TRUTH", "results/phase1-rtx-20261027/ and results/2026-10-27_phase1_m4/"),
    (6.85, "REBUILD", "python presentations/evaluation1-v2/build.py"),
]:
    txt(s, 0.85, y, 4.1, 0.4, label, 13, TEAL, True)
    txt(s, 5.05, y, 9.8, 1, body, 19, INK)


# Text wrapping is shared by both renderers; overflow checks run before export.
layout_warnings = []


def wrap(item):
    f = ImageFont.truetype(BOLDFILE if item["bold"] else FONTFILE, round(item["size"] * 4))
    maxwidth = item["w"] * 72 * 4
    lines = []
    for para in item["text"].split("\n"):
        if not para:
            lines.append("")
            continue
        current = ""
        for word in para.split():
            trial = (current + " " + word).strip()
            if f.getlength(trial) > maxwidth and current:
                lines.append(current)
                current = word
            else:
                current = trial
        lines.append(current)
    height = len(lines) * item["size"] * 1.2 / 72
    if height > item["h"] + 0.08:
        layout_warnings.append(
            {"text": item["text"], "required_height": height, "allowed_height": item["h"]}
        )
    return lines


prs = Presentation()
prs.slide_width = Inches(16)
prs.slide_height = Inches(9)
prs.core_properties.title = "Which quantization should an agent use?"
prs.core_properties.subject = "Evaluation 1: Problem, Baseline and Experimental Plan"
prs.core_properties.author = "Edge Agent Energy Bench project team"
prs.core_properties.keywords = "quantization, agent evaluation, energy, M4, RTX, Pareto"


def rgb(c):
    return RGBColor.from_string(c.lstrip("#"))


with PdfPages(OUT / "evaluation1.pdf") as pdf:
    for i, s in enumerate(slides):
        ps = prs.slides.add_slide(prs.slide_layouts[6])
        ps.notes_slide.notes_text_frame.text = (
            f"{'BACKUP' if not s['seconds'] else str(s['seconds']) + ' seconds'}\n\n{s['notes']}"
        )
        fig = plt.figure(figsize=(16, 9))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 16)
        ax.set_ylim(9, 0)
        ax.axis("off")
        for it in s["items"]:
            k = it["kind"]
            x, y = it["x"], it["y"]
            if k == "rect":
                ax.add_patch(
                    Rectangle(
                        (x, y),
                        it["w"],
                        it["h"],
                        facecolor=it["color"],
                        edgecolor=it["border"] or "none",
                        lw=0.8,
                    )
                )
                sh = ps.shapes.add_shape(
                    MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(it["w"]), Inches(it["h"])
                )
                sh.fill.solid()
                sh.fill.fore_color.rgb = rgb(it["color"])
                if it["border"]:
                    sh.line.color.rgb = rgb(it["border"])
                else:
                    sh.line.fill.background()
            elif k == "line":
                ax.plot([x, it["x2"]], [y, it["y2"]], color=it["color"], lw=it["width"])
                sh = ps.shapes.add_connector(
                    MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y), Inches(it["x2"]), Inches(it["y2"])
                )
                sh.line.color.rgb = rgb(it["color"])
                sh.line.width = Pt(it["width"])
            elif k == "image":
                ax.imshow(
                    Image.open(it["path"]),
                    extent=[x, x + it["w"], y + it["h"], y],
                    aspect="auto",
                    zorder=2,
                )
                ps.shapes.add_picture(
                    it["path"], Inches(x), Inches(y), width=Inches(it["w"]), height=Inches(it["h"])
                )
            else:
                lines = wrap(it)
                xx = x + it["w"] if it["align"] == "right" else x
                for j, text_line in enumerate(lines):
                    ax.text(
                        xx,
                        y + j * it["size"] * 1.2 / 72,
                        text_line,
                        fontsize=it["size"],
                        fontfamily=FONT,
                        fontweight="bold" if it["bold"] else "normal",
                        color=it["color"],
                        va="top",
                        ha=it["align"],
                    )
                box = ps.shapes.add_textbox(Inches(x), Inches(y), Inches(it["w"]), Inches(it["h"]))
                tf = box.text_frame
                tf.clear()
                tf.word_wrap = False
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
                for j, text_line in enumerate(lines):
                    p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
                    p.text = text_line
                    p.font.name = FONT
                    p.font.size = Pt(it["size"])
                    p.font.bold = it["bold"]
                    p.font.color.rgb = rgb(it["color"])
                    p.space_before = p.space_after = Pt(0)
                    p.line_spacing = Pt(it["size"] * 1.2)
                    p.alignment = PP_ALIGN.RIGHT if it["align"] == "right" else PP_ALIGN.LEFT
        pdf.savefig(fig)
        fig.savefig(OUT / f"slide-{i + 1:02}.png", dpi=110)
        plt.close(fig)
prs.save(OUT / "evaluation1.pptx")

sources = [
    RTX / "configuration-summary.csv",
    RTX / "category-summary.csv",
    RTX / "tasks.csv",
    RTX / "diagnostics/telecom-environment-summary.csv",
    M4 / "tasks.csv",
    M4 / "FINDINGS.md",
    ROOT / "benchmarks/phase1/subset_150.json",
]
manifest = {
    "repository_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip(),
    "main_slides": 12,
    "backup_slides": 4,
    "talk_seconds": sum(s["seconds"] for s in slides),
    "sources": {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
    },
    "layout_warnings": layout_warnings,
    "lfm_exact_mcnemar_p": 2 * sum(math.comb(20, k) for k in range(8)) / 2**20,
    "build_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(OUT / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
(OUT / "speaker-notes.md").write_text(
    "# Evaluation 1 — speaker notes\n\n12 main slides; 10 minutes. Four backup slides are for questions.\n\n"
    + "\n\n".join(
        f"## {i + 1:02}. {s['title']}\n\nTime: {s['seconds']} seconds{' (backup)' if not s['seconds'] else ''}.\n\n{s['notes']}"
        for i, s in enumerate(slides)
    )
    + "\n"
)
(OUT / "README.md").write_text("""# Evaluation 1 presentation, revised

Open **evaluation1.pptx** for presenting or editing; use **evaluation1.pdf** for a portable copy.
The deck has 12 main slides (10 minutes) and 4 backup slides. Speaker notes are embedded in
PowerPoint and also available in `speaker-notes.md`.

Text, tables, cards, and diagrams are native, editable PowerPoint objects. Scientific plots
are embedded PNGs with standalone SVG versions under `assets/`. Fonts use DejaVu Sans;
install that font on the presentation machine or use the PDF to preserve appearance.

All numbers come from repository records, not web/vendor tables. The deck distinguishes
completed deployment baselines from pending within-model precision baselines and keeps
M4/RTX energy boundaries separate. It makes no controlled same-data QAT claim.

Rebuild from the repository root:

```bash
python presentations/evaluation1-v2/build.py
```

Python dependencies: matplotlib, numpy, pandas, Pillow, python-pptx.
`provenance.json` records source hashes, repository revision, timing, and layout checks.
`m4-subset-summary.csv` is computed from the same 150 task IDs per M4 setting.
Historical measured sources and raw results are not modified by this build.
""")
print(
    json.dumps(
        {
            "main": 12,
            "backup": 4,
            "seconds": manifest["talk_seconds"],
            "layout_warnings": layout_warnings,
        },
        indent=2,
    )
)
