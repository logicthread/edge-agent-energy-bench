"""Evaluation 1 deck based on all four documents in /home/doink/pai/links.txt."""

from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from charts import ASSETS, ROOT, build
from layout import (
    BLUE,
    INK,
    MUTED,
    ORANGE,
    PURPLE,
    TEAL,
    WHITE,
    callout,
    card,
    image,
    line,
    rect,
    render,
    slide,
    slides,
    table,
    txt,
)
from PIL import Image, ImageDraw
from pptx import Presentation

OUT = Path(__file__).resolve().parent
ms, rs, audit = build()
documents = json.loads((OUT / "sources/manifest.json").read_text())
urls = {f"D{d['n']}": d["url"] for d in documents}
refs = {
    "R1": "https://arxiv.org/abs/2505.06371",
    "R2": "https://gorilla.cs.berkeley.edu/leaderboard.html",
    "R3": "https://arxiv.org/abs/2506.07982",
    "R4": "https://arxiv.org/abs/2501.19393",
}


def fig(s, name, x, y, w, h):
    image(s, ASSETS / f"{name}.png", x, y, w, h)


def link(s, x, y, w, h, label, url, size=17, color=TEAL):
    txt(s, x, y, w, h, label, size, color)
    s["items"][-1]["url"] = url


def note(s, text):
    s["notes"] += "\n\nSources: " + text


# Fifteen slides in one sequence, ending with the conclusion; 600 seconds total.
s = slide(
    "Programming AI Accelerators · Evaluation 1",
    "Energy per successful agentic task",
    "Small open-weight models on edge hardware · Apple M4 + RTX Blackwell",
    seconds=25,
    dark=True,
    notes="We study the energy and memory needed to complete useful tool-using tasks. The primary device is a fanless M4 laptop; RTX is a desktop reference. Our contribution combines real task checks, resource measurements and hardware-aware deployment choices. Today: completed vendor-Q4 baselines, what drives cost, and a controlled plan to improve energy per success. The emphasis follows the four linked team documents, not just the earlier RTX-only presentation.",
)
txt(
    s,
    0.8,
    3.05,
    9.2,
    2.1,
    "How much useful work\ndo we get per joule\nand per gigabyte?",
    39,
    WHITE,
    True,
)
txt(
    s,
    0.83,
    6.45,
    8.9,
    0.8,
    "Problem  →  measured baseline  →  proposed approach  →  evidence plan",
    18,
    "#BED0D1",
)
for y, value, label in [
    (3.0, "150", "frozen tasks per setting"),
    (4.65, "9", "complete device/config settings"),
    (6.3, "2", "hardware-specific energy scopes"),
]:
    txt(s, 11.15, y, 3.7, 0.85, value, 43, "#67D7BC", True)
    txt(s, 11.18, y + 0.93, 3.9, 0.55, label, 15, WHITE)
note(
    s,
    "D1 catalog; D2 report §§1–4. Nine settings = four M4 + five RTX; Qwen partial excluded. "
    + urls["D2"],
)

s = slide(
    "Problem, goal & novelty",
    "Optimize the completed task—not just the next token.",
    "An agent repeatedly calls tools. More reasoning, retries and context all consume resources.",
    seconds=45,
    source="D2 §1 • D3 primer • related work: ML.ENERGY [R1], BFCL [R2], τ²-bench [R3]",
    notes="A simulated user asks to restore cellular internet connectivity, not to generate a thousand tokens. No real device or network is operated. A model that emits cheap tokens may need many more of them or fail. Our primary metric is total energy across all tasks divided by the number passed; failed-task energy stays in the total. Accuracy, latency and actual memory constrain the optimization. Prior energy work such as ML.ENERGY studies inference cost, while BFCL and tau2 provide tool-use evaluation. We combine these dimensions on a sustained laptop workload and a desktop reference. We do not claim to invent joules per success or a new quantization algorithm.",
)
for i, (title, body) in enumerate(
    [
        ("GOAL", "Restore cellular internet"),
        ("AGENT LOOP", "Think → tool → observe"),
        ("CHECK", "Did the task succeed?"),
    ]
):
    x = 0.8 + i * 3.05
    rect(s, x, 3.05, 2.8, 1.55, WHITE)
    txt(s, x + 0.18, 3.22, 2.5, 0.35, title, 12, TEAL, True)
    txt(s, x + 0.18, 3.85, 2.45, 0.7, body, 19, INK, True)
    if i < 2:
        txt(s, x + 2.81, 3.63, 0.3, 0.5, "→", 22, TEAL, True)
rect(s, 10.35, 3.05, 4.85, 3.45, INK)
txt(s, 10.62, 3.3, 4.25, 0.4, "PRIMARY OBJECTIVE", 12, "#67D7BC", True)
txt(s, 10.62, 4.08, 4.3, 0.55, "J / success", 31, WHITE, True)
line(s, 10.62, 4.89, 14.8, 4.89, "#BED0D1")
txt(s, 10.62, 5.12, 4.23, 1.0, "Total task energy\n÷ tasks passed", 23, WHITE)
txt(s, 0.85, 5.3, 8.8, 0.5, "What this project adds", 23, INK, True)
txt(
    s,
    0.85,
    6.05,
    8.8,
    1.45,
    "Official task checks + measured peak memory\n+ thermal controls + device-specific frontiers.",
    23,
    INK,
)
txt(s, 10.6, 7.0, 4.45, 0.85, "Subject to accuracy, latency\nand memory limits.", 18, MUTED)
note(s, "D2 §§1.1–1.3; " + refs["R1"] + " ; " + refs["R2"] + " ; " + refs["R3"])

s = slide(
    "Baseline & experimental setup",
    "A realistic published-Q4 baseline, already measured.",
    "llama.cpp b11146 · thinking on where supported · unconstrained tool calls · no extra output cap",
    seconds=50,
    source="D1 common protocol • D2 §§2, 4 • frozen subset_150 • official checkers",
    notes="Baseline means a published Q4 GGUF checkpoint with the shared chat template and an unconstrained, thinking-on inference policy, under our controlled runtime settings. We do not claim it is each vendor’s proven best format. All configurations use the same 100 BFCL single-turn, 30 BFCL multi-turn and 20 tau2 telecom solo tasks. In solo mode, tools and simulators execute locally without an LLM user simulator. Four M4 settings and five RTX settings completed all 150 tasks; MiniCPM thinking-off and LFM PTQ are ablations. Qwen has only 108 attempts and is excluded from complete-config frontiers. Batch one, greedy decoding, 16K context and f16 KV are fixed. No BF16/Q8 acquisition on this current task protocol is claimed complete.",
)
for x, n, label, col in [
    (0.75, "100", "BFCL single-turn", TEAL),
    (4.05, "30", "BFCL multi-turn", BLUE),
    (7.35, "20", "τ² telecom solo", PURPLE),
]:
    card(s, x, 2.9, 3.05, 2.35, label, n, "Same IDs for every setting", col)
rect(s, 10.75, 2.9, 4.5, 2.35, WHITE)
txt(s, 11.0, 3.15, 4, 0.4, "QUALITY MEASURE", 12, TEAL, True)
txt(s, 11.0, 3.92, 4, 0.9, "Official strict passes\n÷ 150 tasks", 24, INK, True)
callout(
    s,
    0.75,
    5.8,
    7.1,
    1.9,
    "M4 Air · 16 GB unified",
    "Four complete settings: MiniCPM on/off, LFM QAD and Granite.",
)
callout(
    s,
    8.1,
    5.8,
    7.15,
    1.9,
    "RTX PRO 5000 · 48 GB VRAM",
    "Five complete settings: MiniCPM, LFM PTQ/QAD, Granite and Nemotron.",
)
txt(
    s,
    0.8,
    7.96,
    14.5,
    0.3,
    "Roster: MiniCPM5-2B · LFM2.5-2.6B · Granite 4.2 3B · Nemotron 3 Nano 4B · Qwen3-8B (partial)",
    13,
    MUTED,
)
note(
    s,
    "D2 §2; local raw sources results/2026-10-27_phase1_m4/tasks.csv and results/phase1-rtx-20261027/configuration-summary.csv. RTX 48 GB confirmed by campaign preflight, replacing the draft’s unknown 48/72 GB SKU.",
)

s = slide(
    "Measurement method",
    "Define the boundary before comparing the joules.",
    "Groundwork on sensors, memory accounting and thermal behavior shaped the baseline protocol.",
    seconds=40,
    source="D1 F16, F18, F22–F23 • D2 §§3–4 • current task energy scopes are separate",
    notes="PSTR is a system-power signal that can include display and SSD; it is not a pure SoC+DRAM rail. The M4 probe is lag-corrected SMC PSTR, with its own measured idle floor removed, and the laptop is heat-soaked for sustained use. Earlier calibration found sensor lag and thermal drift, so controls matter. RTX uses a cumulative GPU-board counter; the headline is the validated first-task-to-last-task sequence total divided by 150. It includes gaps and GPU idle during CPU tool work, excludes CPU and warmup energy, and has no idle subtraction. M4 memory is lifetime-max process physical footprint; RTX memory is sampled GPU-process usage after load. External power-meter validation remains open. The MiniCPM M4 session caveat and RTX transfer overlaps stay visible in the relevant notes. Memory is a configuration peak; repeated running-maximum samples are not an independent task-memory distribution.",
)
table(
    s,
    0.75,
    2.95,
    14.5,
    [0.21, 0.395, 0.395],
    ["MEASURE", "M4 AIR", "RTX BLACKWELL"],
    [
        ["Energy", "Lag-corrected PSTR; above idle", "NVML cumulative counter; gross GPU"],
        ["Scope", "System task windows (incl. display/SSD)", "GPU-board sequence window"],
        ["Memory", "Lifetime-max process footprint", "Sampled GPU-process peak"],
        ["Conditions", "Heat-soaked; mmap disabled", "30 s warmup; clocks/power logged"],
    ],
    row_h=0.66,
    size=17,
)
note(
    s,
    "D2 §8; raw measurement sources in the project. Software probes only; no external-meter validation yet. The process scopes are not wall-plug energy.",
)

s = slide(
    "Model architectures · current measured roster",
    "Five models, three architecture families.",
    "Architecture is shared across each model’s precision variants; Qwen has partial current-phase results.",
    seconds=65,
    source="Official checkpoint configurations [M1–M5] • counts derived from pinned metadata • attention KV is computed",
    notes="All five models here have current-phase task records. MiniCPM5-2B is a dense Llama-style decoder: 42 attention/feed-forward blocks, 16 query heads and 2 KV heads, head dimension 128. Granite 4.2 3B is a dense decoder with 40 attention/feed-forward blocks, 40 query and 8 KV heads, head dimension 64; it is not the earlier Granite 4.0-H Mamba architecture. Qwen3-8B is a dense decoder with 36 attention/feed-forward blocks, 32 query and 8 KV heads, head dimension 128. LFM2.5-2.6B interleaves 22 double-gated short-convolution blocks and 8 attention blocks, with 32 query and 8 KV heads, dimension 64. Its published PTQ and QAD variants share this topology. Nemotron 3 Nano 4B is the Mamba-2 hybrid checkpoint, with 42 mixer stages: 21 Mamba-2, 4 attention and 17 standalone MLP stages. These counts are derived from its pinned hybrid_override_pattern and the official implementation's M / * / - mapping. The attention stages have 40 query heads, 8 KV heads and head dimension 128. Its stage count is not directly comparable to a full Transformer block count, which includes attention and a feed-forward sublayer. GQA means grouped-query attention: multiple query heads share a smaller set of key/value heads. Attention KV at 16K uses 2 × attention layers × KV heads × head dimension × 16384 × 2 bytes. It excludes recurrent/convolution state, weights and runtime buffers, so the two hybrids' 0.25 GiB values are not total-state memory. This is metadata-derived architecture, not a new runtime performance result. Qwen has 108 attempts (including the cutoff record), completes the 100-task single-turn portion, and stays outside the complete 150-task comparison.",
)
architectures = json.loads((OUT / "data/model-architectures.json").read_text())
assert len(architectures) == 5
architecture_rows = []
for entry in architectures:
    config = OUT / entry["config_path"]
    assert hashlib.sha256(config.read_bytes()).hexdigest() == entry["config_sha256"]
    architecture_rows.append(
        [
            entry["model"],
            entry["family"] + "\n" + entry["composition"],
            f"{entry['query_heads']} / {entry['kv_heads']}\nd={entry['head_dim']}",
            f"{entry['attention_kv_f16_16k_gib']:.2f} GiB",
            entry["result_coverage"],
        ]
    )
table(
    s,
    0.75,
    2.83,
    14.5,
    [0.16, 0.39, 0.105, 0.095, 0.25],
    ["MODEL", "ARCHITECTURE / COMPOSITION", "Q / KV; d", "KV at 16K", "RESULT COVERAGE"],
    architecture_rows,
    row_h=0.8,
    size=14,
)
txt(
    s,
    0.88,
    7.85,
    14.2,
    0.48,
    "GQA = grouped-query attention; Q/KV = query/key-value heads; d = head dimension.\n"
    "Computed f16 attention KV at 16K excludes weights, recurrent/convolution state and runtime buffers.",
    13,
    MUTED,
)
for i, entry in enumerate(architectures, 1):
    note(
        s,
        f"M{i}: {entry['model']} — {entry['source_url']}; pinned snapshot {entry['config_path']} (SHA-256 {entry['config_sha256']}).",
    )
    if "implementation_url" in entry:
        note(s, "Nemotron block-symbol mapping: " + entry["implementation_url"])

s = slide(
    "Baseline results · energy / accuracy",
    "The same useful tradeoff appears on both devices.",
    "LFM QAD is cheaper than Granite in each cohort; the smallest accuracy gaps remain uncertain.",
    seconds=60,
    source="D1 F1, F2, F11 • all complete settings: n=150 • vertical bars: 95% Wilson task intervals",
    notes="Read these panels separately. On M4, LFM QAD achieves 68.7 percent at 552 J/task versus Granite 72 percent at 1991 J/task, a 3.6-fold cost difference. On RTX, LFM QAD achieves 70.7 percent at 1372 J/task versus Granite 71.3 percent at 4369 J/task, a 3.2-fold difference. The cheapest settings are M4 MiniCPM thinking-off and RTX LFM PTQ; hence we do not call QAD universally cheapest. These are observed frontiers from one acquisition per setting. Wilson intervals overlap, but that does not prove equivalence. No cross-device energy ratio is calculated, and energy error bars require future independent repeats.",
)
txt(s, 0.85, 2.76, 7, 0.45, "M4 · laptop-class edge", 20, TEAL, True)
txt(s, 8.5, 2.76, 7, 0.45, "RTX · desktop reference", 20, TEAL, True)
fig(s, "frontier-m4", 0.65, 3.15, 7.25, 3.45)
fig(s, "frontier-rtx", 8.1, 3.15, 7.25, 3.45)
for device, frame, x in [("M4", ms, 0.85), ("RTX", rs, 8.3)]:
    coverage = "n=150" if device == "M4" else "energy n: LFM 147, Granite 150"
    txt(s, x, 6.77, 7.0, 0.32, f"Task costs: average / median / p90 · {coverage}", 13, MUTED, True)
    for y, name in [(7.13, "LFM QAD"), (7.48, "Granite")]:
        v = frame.loc[name]
        label = (
            f"{name}: {v.energy_mean:,.0f} / {v.energy_median:,.0f} / {v.energy_p90:,.0f} J; "
            f"{v.latency_mean:.1f} / {v.latency_median:.1f} / {v.latency_p90:.1f} s"
        )
        txt(s, x, y, 7.0, 0.34, label, 12.5, INK)
txt(
    s,
    0.9,
    8.0,
    14.3,
    0.32,
    "91–94% cross-device task agreement supports rechecking quality on each target stack; it does not prove equivalence.",
    14,
    INK,
    True,
)
note(
    s,
    "Distributions are equal-task average/median/p90. RTX LFM QAD energy: 147 valid task windows; Granite: 150. These exclude inter-task gaps and differ from the complete-sequence mean on the x-axis. M4 n=150. Linear-interpolated p90 is workload spread, not an uncertainty interval. Cross-device agreement: Granite 137/150, LFM QAD 141/150, MiniCPM 138/150; exact paired tests do not establish equivalence.",
)
note(
    s,
    "D1 F1–F2/F11; primary RTX values use validated sequence_energy, not the report branch’s available-case means. M4 primary values recomputed from 600 in_subset rows. "
    + urls["D1"],
)

s = slide(
    "Baseline results · memory footprint",
    "KV cache makes architecture a deployment decision.",
    "Measured memory includes weights, context state and runtime storage—not just the model file.",
    seconds=50,
    source="D1 F14–F16 • computed f16 KV at 16,384 tokens • measured M4 lifetime-max footprint",
    notes="The weight file alone is not the operating footprint. On M4, LFM QAD uses 1.92 GiB, MiniCPM 2.29 and Granite 3.52. For these architectures, the f16 attention KV component is computed as two times attention layers times KV heads times head dimension times context times two bytes. LFM has eight attention layers and 0.25 GiB KV at 16K; Granite has forty and 1.25 GiB. The gray remainder is observed total minus approximate weights and computed KV, not a separately measured universal 0.18 GiB constant. This supports testing KV precision and context budgets; it does not establish phone fit or validate long-context projections.",
)
fig(s, "memory-decomposition", 0.65, 2.85, 10.25, 4.75)
card(s, 11.25, 3.0, 4.0, 2.4, "LFM vs GRANITE KV", "5× smaller", "0.25 vs 1.25 GiB at 16K", TEAL)
callout(
    s,
    11.25,
    5.8,
    4.0,
    2.0,
    "8 vs 40 attention layers",
    "LFM hybrid vs Granite dense: less attention KV state per token.",
)
txt(
    s,
    0.9,
    7.9,
    10.1,
    0.4,
    "Residual = measured footprint − estimated weights − computed KV; not an independent predictor.",
    14,
    MUTED,
)
note(
    s,
    "D1 F14, D2 §3, branch metrics.json footprint_decomposition. The remainder is approximately 0.18–0.19 GiB in these M4 observations.",
)

s = slide(
    "Mechanism · reasoning cost",
    "Reasoning accounts for 87–96% of generated tokens.",
    "Models differ in both trajectory length and decode speed; energy follows the resulting work.",
    seconds=45,
    source="D1 F3–F5/F13 • M4 subset task records • completion and reasoning counts from server timings",
    notes="This chart uses actual server-reported reasoning and completion totals. LFM produces about 1766 tokens per task; Granite 3635; MiniCPM 3979. Reasoning accounts for 87 to 96 percent of those tokens. Raw task-power mean/median/p90, in W: LFM QAD 14.10/13.94/14.50; Granite 13.30/13.75/13.95; MiniCPM on 12.29/11.47/14.16. These are distributions of per-task mean power, not instantaneous power percentiles. Decode speed also differs. This motivates reducing unnecessary reasoning and repeated work. Energy equals power integrated over time, but the full task also includes prefill and tool execution. Do not multiply the mean token count by a median J/token value and call it an exact decomposition; that was a misleading shortcut in the draft.",
)
fig(s, "reasoning-tokens", 0.65, 2.9, 10.1, 4.65)
rect(s, 11.1, 3.0, 4.15, 4.6, WHITE)
txt(s, 11.35, 3.25, 3.7, 0.45, "M4 DECODE · TOKENS/s", 12, TEAL, True)
txt(s, 11.35, 3.72, 3.7, 0.4, "Average / median / p90", 13, MUTED)
for y, label, col in [(4.3, "LFM QAD", TEAL), (5.35, "MiniCPM", BLUE), (6.4, "Granite", ORANGE)]:
    v = ms.loc[label]
    txt(s, 11.35, y, 3.65, 0.35, label, 15, MUTED)
    txt(
        s,
        11.35,
        y + 0.4,
        3.65,
        0.55,
        f"{v.decode_task_median_mean:.1f} / {v.decode_task_median_median:.1f} / {v.decode_task_median_p90:.1f}",
        20,
        col,
        True,
    )
txt(
    s,
    0.9,
    7.88,
    14.4,
    0.4,
    "The costliest 10% of M4 tasks use 47–53% of energy: inspect long trajectories before setting budgets.",
    17,
    INK,
    True,
)
note(
    s,
    "Output-token chart includes mean, median and p90 over 150 tasks per configuration. Decode summaries are across per-task median rates, not a pooled per-token speed distribution. Reasoning share is sum(reasoning tokens)/sum(output tokens). The tail point uses the top 15 of 150 task energies and includes failures; it does not imply expensive tasks are necessarily unsuccessful.",
)
note(
    s,
    "D1 F3–F5. Correlation is descriptive; model architecture was not isolated experimentally. Raw power and above-idle energy are distinct quantities.",
)

s = slide(
    "Initial ablation · same MiniCPM weights",
    "Thinking improves success, but costs 7.2× the energy.",
    "MiniCPM5 Q4_K_M on M4 · same 150 task IDs · thinking off versus on",
    seconds=45,
    source="D1 F6 • paired discordance 26 on-only vs 5 off-only; exact McNemar p=0.00019",
    notes="Thinking-on improves task success from 77 to 98 out of 150, or 14 percentage points. But energy per task rises from 191 to 1370 J, and energy per success rises from 372 to 2096 J. The paired outcome difference is substantial in this sample. It is not a clean controlled energy acquisition: the thinking-on rows span sessions, including charging from 43 percent for the final 46 tasks, while thinking-off was extracted from the earlier full-400 protocol. We therefore treat the energy ratio as an observed pilot and repeat under matched conditions. This is the evidence for studying intermediate thinking budgets, not a recommendation to turn reasoning off everywhere.",
)
fig(s, "thinking-on-off", 0.75, 2.95, 10.6, 4.0)
for y, name, label in [(7.05, "MiniCPM off", "Off"), (7.4, "MiniCPM", "On")]:
    v = ms.loc[name]
    txt(
        s,
        0.9,
        y,
        10.5,
        0.32,
        f"{label} latency (s), average / median / p90: {v.latency_mean:.1f} / {v.latency_median:.1f} / {v.latency_p90:.1f}",
        15,
        INK,
    )
card(s, 11.65, 3.1, 3.6, 2.4, "QUALITY GAIN", "+14 pp", "77 → 98 successful tasks", BLUE)
callout(s, 11.65, 5.85, 3.6, 1.9, "Next experiment", "Find the budget between off and unlimited.")
txt(
    s,
    0.9,
    7.95,
    10.5,
    0.35,
    "Pilot caveat: MiniCPM thinking-on spans sessions and battery conditions.",
    14,
    ORANGE,
    True,
)
note(
    s,
    "D1 F6; D2 §8; D3 Q14–15. Thinking-budget study changes one inference lever while keeping weights fixed.",
)


s = slide(
    "Proposed approach · training-free deployment",
    "Use the measured frontier, then reduce wasted work.",
    "Hardware-aware selection plus controlled inference policies; no model training by the team.",
    seconds=50,
    source="D2 §5 • D1 F5/F8/F14 motivate the interventions • automated policy selection remains proposed",
    notes="The adapter detects hardware and measurement capabilities, configures a runnable checkpoint/runtime pair, evaluates each candidate and returns feasible Pareto options. Detection, shared tasks, collectors and reports already exist. Validated automatic selection for the current roster is proposed work, not a completed deliverable. We then target three causes identified in the baseline: excess reasoning, protocol failures and context-memory growth. Tune policies only on development tasks; freeze them before evaluation. Quantization remains a configuration choice and the same-model bit-width study is still needed. We are not reintroducing layer-wise mixed quantization into this campaign.",
)
steps = [
    ("DETECT", "Hardware + usable memory"),
    ("CONFIGURE", "Model + precision + runtime"),
    ("PROFILE", "Task checks + energy + cost"),
    ("SELECT", "Feasible Pareto choices"),
]
for i, (label, body) in enumerate(steps):
    x = 0.75 + i * 3.7
    rect(s, x, 2.95, 3.4, 1.7, WHITE)
    txt(s, x + 0.18, 3.15, 3.0, 0.4, label, 16, TEAL, True)
    txt(s, x + 0.18, 3.85, 3.0, 0.7, body, 18, INK)
    if i < 3:
        txt(s, x + 3.4, 3.58, 0.3, 0.5, "→", 21, TEAL, True)
for x, label, body in [
    (0.75, "Less reasoning", "Thinking budgets / early stopping"),
    (
        5.7,
        "Better tool protocol",
        "RTX LFM: strict 0/20 both; ENV-only PTQ 15, QAD 14. Test grammar; keep strict scoring.",
    ),
    (10.65, "Less context storage", "KV precision / context budget"),
]:
    callout(s, x, 5.05, 4.6, 2.35, label, body)
txt(
    s,
    0.9,
    7.83,
    14.2,
    0.45,
    "Test one lever at a time: thinking, tool grammar, KV precision, then each model’s BF16/F16–Q8–Q4 ladder.",
    17,
    INK,
    True,
)
note(
    s,
    "Telecom diagnostic: LFM PTQ and QAD each achieved zero official successes on 20 RTX tasks. ENV-only replay reached goals in 15/20 and 14/20, respectively, after bypassing the termination gate and omitting ACTION/COMMUNICATE checks. It is not official success. A grammar constrains structure, not semantic correctness or tool choice. All experimental comparisons are planned; see the combined roadmap for settings and extensions. Published QAD is a separate artifact comparison, not same-data training. LFM has no thinking-off switch.",
)
note(
    s,
    "D2 §§5.1–5.3; hardware_adapter.py + Phase 1 collection/reporting. Source s1 supports test-time budget control, not a guaranteed energy saving here: "
    + refs["R4"],
)


s = slide(
    "Complete costs, distributions & deployment",
    "Choose feasible quality first, then minimize J/success.",
    "Nine complete settings · 150 tasks each · task-energy and latency triplets: average / median / p90",
    source="M4: system PSTR above idle • RTX: gross GPU • † valid task windows only; all 150 tasks in latency",
    notes="This combines the full baseline table with the energy-per-success decision. First apply a quality floor, latency cap and memory budget; then rank feasible settings by J/success. MiniCPM off is cheapest on M4 but only 51.3% accurate. RTX PTQ has the lowest J/success but lower observed accuracy than QAD/Granite. Budget J/task and J/success use the complete M4 task-energy sum or validated RTX sequence counter. The task-J triplet is a different per-task-window distribution on RTX: missing/invalid windows are excluded and never imputed. The RTX sequence includes inter-task gaps, explaining differences from task means. Quantiles are over tasks including failures, not acquisitions. All results are single or assembled acquisitions. Peak memory is a configuration statistic, so no fabricated task-memory mean/median/p90 is shown.",
)
body = []
for device, frame, names in [
    ("M4", ms, ["LFM QAD", "Granite", "MiniCPM", "MiniCPM off"]),
    ("RTX", rs, ["LFM PTQ", "LFM QAD", "Granite", "MiniCPM", "Nemotron"]),
]:
    for name in names:
        v = frame.loc[name]
        cost = v.j_task if device == "M4" else v.sequence_gpu_j_per_task
        success_cost = v.j_success if device == "M4" else v.sequence_gpu_j_per_success
        memory = v.gib if device == "M4" else v.peak_gpu_process_gib
        body.append(
            [
                f"{device} {name}",
                f"{int(v.successes)}/150",
                f"{cost:,.0f}",
                f"{v.energy_mean:,.0f} / {v.energy_median:,.0f} / {v.energy_p90:,.0f}",
                f"{v.latency_mean:.1f} / {v.latency_median:.1f} / {v.latency_p90:.1f}",
                f"{success_cost:,.0f}",
                f"{memory:.2f}",
            ]
        )
table(
    s,
    0.65,
    2.82,
    14.7,
    [0.16, 0.075, 0.092, 0.225, 0.218, 0.145, 0.085],
    [
        "CONFIG",
        "PASSES",
        "RUN J/TASK",
        "TASK J: AVG / MED / P90†",
        "LATENCY s: AVG / MED / P90",
        "J/SUCCESS",
        "PEAK GiB",
    ],
    body,
    row_h=0.43,
    size=12.3,
)
# Compact J/success bars preserve the old efficiency plot inside the merged table.
# Normalize within each energy boundary; cross-device bar ratios are not meaningful.
for i, row in enumerate(body):
    is_m4 = row[0].startswith("M4 ")
    maximum = ms.j_success.max() if is_m4 else rs.sequence_gpu_j_per_success.max()
    value = float(row[5].replace(",", ""))
    rect(
        s,
        13.01,
        2.82 + (i + 1) * 0.43 + 0.19,
        0.92 * value / maximum,
        0.10,
        TEAL if is_m4 else BLUE,
    )
txt(
    s,
    0.82,
    7.28,
    14.4,
    0.38,
    "† Energy coverage: M4 150/150 each; RTX MiniCPM 146/150, both LFM 147/150, Granite/Nemotron 150/150.",
    13,
    MUTED,
)
txt(
    s,
    0.82,
    7.69,
    14.4,
    0.3,
    "Bars compare J/success within each device. Memory is a configuration peak, not a task distribution.",
    13,
    MUTED,
)
txt(
    s,
    0.82,
    8.05,
    14.4,
    0.3,
    "Run J/task uses the full run; RTX task-window averages exclude invalid windows and inter-task gaps.",
    13,
    INK,
    True,
)
note(
    s,
    "Recomputed distributions: data/task-distributions.csv; complete budgets: data/m4-summary.csv and data/rtx-summary.csv. P90 uses linear interpolation. Aggregate success rate and J/success are not per-task continuous distributions.",
)

s = slide(
    "Published QAD vs PTQ",
    "QAD improved observed accuracy, but did not save energy.",
    "LFM2.5 · same Q4_0 format · RTX · published checkpoints; training data/compute were not controlled",
    source="D1 F10 • 13 QAD-only vs 7 PTQ-only successes • exact McNemar p=0.263",
    notes="QAD scored 106 versus PTQ’s 100 successes. Energy rose from 1236 to 1372 J/task; J/success rose from 1854 to 1941. The observed quality difference is not statistically established by the exact paired test. Memory was identical at 2.21 GiB. This is not same-data PTQ-versus-QAT training and does not isolate the training recipe. The next comparison is the same-format twin on M4, together with the model-specific precision ladder.",
)
for x, label, value, detail, col in [
    (0.75, "TASK ACCURACY", "+4 points", "100 → 106 passes", TEAL),
    (4.45, "MEAN SEQUENCE J/TASK", "+11.0%", "1,236 → 1,372 J", ORANGE),
    (8.15, "J / SUCCESS", "+4.7%", "1,854 → 1,941 J", ORANGE),
    (11.85, "GPU MEMORY", "2.21 GiB", "Identical measured peak", BLUE),
]:
    card(s, x, 2.9, 3.4, 2.4, label, value, detail, col)
body = []
for name in ["LFM PTQ", "LFM QAD"]:
    v = rs.loc[name]
    body.append(
        [
            name,
            f"{v.energy_mean:,.0f} / {v.energy_median:,.0f} / {v.energy_p90:,.0f}",
            f"{v.latency_mean:.2f} / {v.latency_median:.2f} / {v.latency_p90:.2f}",
        ]
    )
table(
    s,
    0.75,
    5.68,
    14.5,
    [0.2, 0.4, 0.4],
    ["SETTING", "TASK J: AVERAGE / MEDIAN / P90", "LATENCY s: AVERAGE / MEDIAN / P90"],
    body,
    row_h=0.48,
    size=15,
)
txt(
    s,
    0.9,
    7.34,
    14,
    0.4,
    "Task energy: 147/150 valid windows each; latency: all 150. These are workload distributions, not confidence intervals.",
    14,
    MUTED,
)
txt(
    s,
    0.9,
    7.92,
    14,
    0.38,
    "Pilot accuracy signal at higher mean energy; lower median latency does not imply a better p90.",
    18,
    INK,
    True,
)
note(s, "D1 F10 and verified task-level discordance. " + urls["D1"])


s = slide(
    "Accelerator groundwork",
    "A smaller format can lose if the runtime executes it poorly.",
    "Earlier five-model reproduction on M4: decode-energy ratios, each against its own 16-bit runtime baseline.",
    source="D1 F18–F21 • historical reproduction; different model roster and workload from current agent tasks",
    notes="The earlier reproduction found PyTorch MPS NF4 more expensive in decode energy than its BF16 reference, while llama.cpp and MLX four-bit implementations reduced energy in those measured configurations. This motivates keeping runtime compatibility and implementation in the adapter. These are historical decoder microbenchmarks and are not evidence of a BF16/Q4 gain on the current agent workload. Calibration measured about 31 pJ per DRAM byte and 2.7 pJ per GPU FP32 FLOP under its specific microkernels; bytes and FLOPs are different units and not a universal ratio. A GGUF Q4 storage label does not identify the arithmetic kernel; do not claim CUDA GGUF can never use Tensor Cores.",
)
fig(s, "historical-runtime", 0.7, 2.85, 10.4, 5.05)
callout(
    s,
    11.35,
    3.2,
    3.9,
    3.2,
    "Adapter requirement",
    "Verify the actual device/runtime path. Treat native FP8/NVFP4 as a new controlled study.",
)

s = slide(
    "Controlled ablations, then extensions",
    "Complete the core comparison before expanding scale.",
    "One change at a time against the same published-Q4 baseline · all comparisons below are planned",
    source="D2 S1–S11 • current agent BF16/Q8 comparisons pending • layer-wise mixed quantization excluded",
    notes="This combines the original controlled-study matrix and extension roadmap. First vary the thinking budget where supported, structured tool calls, and KV precision; then complete matched precision ladders. LFM has no thinking-off mode. Start LFM BF16/Q8/Q4, then MiniCPM F16 and Granite BF16 ladders. Verify model lineage, tokenizer, runtime and calibration before treating quantization as isolated. QAD is a published artifact comparison, not same-data QAT. After the core, examine speculative decoding, concurrency, cache/schema pruning, native device formats and mobile/new architectures. Speculation adds drafter memory and work; concurrency can multiply KV and worsen tails; a 1/N energy law is not established. Native-format comparisons can confound runtime and kernels. Phone fit/performance remain projections until measured. Report average/median/p90 task energy, latency and output tokens plus coverage, peak memory, strict accuracy and aggregate J/success.",
)
table(
    s,
    0.75,
    2.86,
    14.5,
    [0.2, 0.35, 0.45],
    ["CORE STUDY", "VARY", "CONTROL / READOUT"],
    [
        [
            "Thinking budget",
            "0 / 256 / 1K / 4K / unlimited*",
            "Same weights; accuracy vs J/success",
        ],
        ["Tool protocol", "Grammar off / on", "Unchanged strict checks; error categories"],
        ["KV precision", "f16 / q8_0 / q4_0", "Same weights, 16K context; GiB + quality"],
        ["Model quantization", "BF16/F16 / Q8 / Q4", "Matched lineage/runtime; per-model frontier"],
    ],
    row_h=0.57,
    size=15,
)
txt(
    s,
    0.9,
    5.93,
    14.1,
    0.4,
    "Priority: LFM ladder → MiniCPM / Granite. *Only supported thinking controls; LFM has no off switch.",
    14,
    MUTED,
)
callout(
    s,
    0.75,
    6.6,
    7.1,
    1.6,
    "Then: more work per load",
    "Speculation · concurrent agents · cache/schema pruning",
)
callout(
    s,
    8.1,
    6.6,
    7.15,
    1.6,
    "Then: broaden deployment",
    "Native FP8/NVFP4 · phones · new architectures",
)
note(
    s,
    "Next runs require matched anchors, thermal controls, held-out tasks and independent acquisitions. Published speedups are not measured energy gains in this project. This slide merges original slides 11 and 20; the main approach retains only their single high-level experimental point.",
)

s = slide(
    "Conclusion · what improves, compared with what?",
    "More checked work per joule, within a real memory budget.",
    "A completed deployment baseline now supports a focused, training-free optimization study.",
    seconds=25,
    dark=True,
    notes="The completed baseline shows that model, architecture and reasoning behavior create large observed cost differences. We measured energy and memory with strict task checks, not just token throughput. The next claim to establish is that a hardware-aware configuration and inference policy reduce energy per success relative to the fixed published-Q4 baseline, under a declared accuracy and resource budget. We will establish that with paired tasks, controlled ablations, held-out evaluation and independent acquisitions. Close the presentation here and invite questions. The preceding slides include the full distribution table, QAD/PTQ, historical runtime results and the combined experiment plan. Source links remain in notes and references.md.",
)
for x, n, title, body in [
    (0.85, "01", "Measured baseline", "9 complete settings\non 150 shared tasks"),
    (5.85, "02", "Targeted approach", "Thinking, tool protocol,\nKV and quantization"),
    (10.85, "03", "Defensible evidence", "Paired quality bounds\nand repeated energy runs"),
]:
    txt(s, x, 3.15, 4.3, 0.5, n, 17, "#67D7BC", True)
    txt(s, x, 4.0, 4.3, 0.6, title, 26, WHITE, True)
    txt(s, x, 5.0, 4.3, 1.2, body, 22, "#BED0D1")
line(s, 0.85, 6.6, 15.1, 6.6, "#486071")
txt(
    s,
    0.9,
    7.0,
    14.2,
    0.7,
    "Checked tasks. Explicit energy scopes. Reproducible choices.",
    24,
    WHITE,
    True,
)
note(
    s,
    "D1 findings catalog; D2 report §§5–6. Claims are workload/device-specific; the final recommendation has not yet been validated.",
)

talk_times = [25, 45, 45, 40, 65, 60, 40, 45, 40, 55, 35, 30, 25, 30, 20]
assert len(slides) == len(talk_times) == 15
for item, seconds in zip(slides, talk_times, strict=True):
    item["seconds"] = seconds
# Attach numeric notes by section, so subsequent reordering cannot attach them incorrectly.
metric_sections = [
    ("Baseline results · energy / accuracy", ["energy", "latency"], False, False),
    (
        "Mechanism · reasoning cost",
        ["output", "reasoning", "decode_task_median", "power_task_mean"],
        True,
        False,
    ),
    ("Initial ablation · same MiniCPM weights", ["energy", "latency"], True, True),
    ("Complete costs, distributions & deployment", ["energy", "latency", "output"], False, False),
]
for section, metrics, m4_only, minicpm_only in metric_sections:
    target = next(item for item in slides if item["section"] == section)
    lines = ["Task distributions (average / median / p90; includes failures):"]
    for device, frame in [("M4", ms), ("RTX", rs)]:
        if m4_only and device != "M4":
            continue
        for name, v in frame.iterrows():
            if minicpm_only and name not in ["MiniCPM", "MiniCPM off"]:
                continue
            for metric in metrics:
                if f"{metric}_mean" in v.index:
                    lines.append(
                        f"{device} {name}, {metric}: {v[f'{metric}_mean']:.2f} / {v[f'{metric}_median']:.2f} / {v[f'{metric}_p90']:.2f} (n={int(v[f'{metric}_n'])})."
                    )
    note(target, "\n".join(lines))
assert len(slides) == 15
# Remove obsolete generated slide previews from the previous 22-slide revision.
for preview in OUT.glob("slide-*.png"):
    if int(preview.stem.split("-")[-1]) > len(slides):
        preview.unlink()
assert sum(s["seconds"] for s in slides) == 600
warnings = render(OUT)
if warnings:
    raise ValueError(f"Slide text overflow: {warnings}")
# Notes, source mapping, previews and checks accompany the presentation.
(OUT / "speaker-notes.md").write_text(
    "# Evaluation 1 — speaker notes\n\n15 slides / 10 minutes; conclusion on the last page.\n\n"
    + "\n\n".join(
        f"## {i + 1:02}. {s['title']}\n\n{s['seconds']} seconds.\n\n{s['notes']}"
        for i, s in enumerate(slides)
    )
    + "\n"
)
(OUT / "slide-outline.md").write_text(
    "# Slide outline\n\n"
    + "\n".join(f"{i + 1}. **{s['title']}** — {s['seconds']} s" for i, s in enumerate(slides))
    + "\n"
)
(OUT / "references.md").write_text(
    "# Sources\n\n"
    + "\n".join(f"- [{k}]({v})" for k, v in {**urls, **refs}.items())
    + "\n"
    + "\n".join(
        f"- [M{i}: {entry['model']}]({entry['source_url']})"
        for i, entry in enumerate(architectures, 1)
    )
    + "\n\nPrimary acquisition files and hashes: data/source-hashes.json.\nReport branch: 30c4cf8a72dfb629e940d8c3b210df80207cfd46.\n"
)
ppt = Presentation(OUT / "presentation.pptx")
assert len(ppt.slides) == len(slides)
assert all(s.has_notes_slide for s in ppt.slides)
assert all(
    p.font.name == "DejaVu Sans" and p.font.size is not None
    for slide_obj in ppt.slides
    for shape in slide_obj.shapes
    if shape.has_text_frame
    for p in shape.text_frame.paragraphs
    if p.text
)
validation = {
    "slides": len(slides),
    "main_slides": len(slides),
    "backups": 0,
    "conclusion_slide": len(slides),
    "architecture_models": [entry["model"] for entry in architectures],
    "talk_seconds": 600,
    "task_distribution_rows": audit["distribution_rows"],
    "percentile_method": "linear interpolation, across task records including failures",
    "rtx_task_energy_valid_n": audit["rtx_task_energy_n"],
    "native_powerpoint_fonts_verified": True,
    "layout_warnings": warnings,
    "editable_textboxes": sum(
        1 for s in ppt.slides for sh in s.shapes if sh.has_text_frame and sh.text
    ),
    "embedded_plots": sum(1 for s in ppt.slides for sh in s.shapes if sh.shape_type == 13),
    "source_branch": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip(),
    "report_branch": "30c4cf8a72dfb629e940d8c3b210df80207cfd46",
    "build_sources_sha256": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob("*.py")
    },
    "sources_sha256": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (OUT / "sources").glob("document-*.txt")
    },
}
(OUT / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
for stale_preview in [OUT / "overview-main.png", OUT / "overview-backup.png"]:
    stale_preview.unlink(missing_ok=True)
for start, stop, name in [(0, len(slides), "overview")]:
    n = stop - start
    rows = (n + 2) // 3
    canvas = Image.new("RGB", (1800, rows * 360), "#DFE6EB")
    draw = ImageDraw.Draw(canvas)
    for j, i in enumerate(range(start, stop)):
        im = Image.open(OUT / f"slide-{i + 1:02}.png")
        im.thumbnail((594, 334))
        x = j % 3 * 600
        y = j // 3 * 360
        canvas.paste(im, (x, y))
        draw.text((x + 12, y + 338), f"{i + 1:02}  " + slides[i]["section"], fill=INK)
    canvas.save(OUT / f"{name}.png")
package_files = [
    "presentation.pptx",
    "presentation.pdf",
    "speaker-notes.md",
    "PRESENTER_GUIDE.md",
    "SOURCE_AUDIT.md",
    "references.md",
    "overview.png",
    "README.md",
    "REVISIONS.md",
    "validation.json",
    "data/task-distributions.csv",
    "data/m4-summary.csv",
    "data/rtx-summary.csv",
    "data/verified-statistics.json",
    "data/model-architectures.json",
]
package_files.extend(
    str(path.relative_to(OUT))
    for path in (OUT / "sources/model-architecture").rglob("*")
    if path.is_file()
)
with zipfile.ZipFile(OUT / "presentation-package.zip", "w", zipfile.ZIP_DEFLATED) as package:
    for filename in package_files:
        package.write(OUT / filename, filename)
with zipfile.ZipFile(OUT / "presentation-package.zip") as package:
    assert package.testzip() is None
(OUT / "DELIVERY_SHA256.json").write_text(
    json.dumps(
        {
            name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
            for name in ["presentation.pptx", "presentation.pdf", "presentation-package.zip"]
        },
        indent=2,
    )
    + "\n"
)
print(json.dumps(validation, indent=2))
