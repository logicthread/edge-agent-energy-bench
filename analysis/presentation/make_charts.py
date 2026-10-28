"""Charts + derived metrics for the Phase 1 report/presentation.

Reads only committed result files; every number in docs/report/ must be traceable to
docs/report/data/metrics.json, which this script writes.

    .venv/bin/python analysis/presentation/make_charts.py

M4 energy  = SMC PSTR (SoC+DRAM), lag-corrected, above the run's idle floor (e_task_above_floor_j).
RTX energy = NVML GPU-board counter difference per task, raw (task_gpu_j), or the teammate's
             sequence energy (first task start -> last task end) / 150 for the headline.
Never compare joules across devices (different boundaries).
"""
import csv, json, math, os, statistics as st, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
M4 = os.path.join(ROOT, "results/2026-10-27_phase1_m4")
RTX = os.path.join(ROOT, "results/phase1-rtx-20261027")
OUT = os.path.join(ROOT, "docs/report/figs")
DATA = os.path.join(ROOT, "docs/report/data")
os.makedirs(OUT, exist_ok=True); os.makedirs(DATA, exist_ok=True)

# ---- style (dataviz reference palette, light mode; colour follows the model) ----
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
MODEL_COLOR = {"lfm25": "#2a78d6", "granite": "#eb6834", "minicpm5": "#1baf7a",
               "nemotron": "#4a3aa7", "qwen3": "#e34948", "lfm3": "#eda100"}
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2,
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
})
CAPTIONS = {}

def save(fig, name, caption):
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
    CAPTIONS[name] = caption

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def mcnemar_exact(b, c):
    n = b + c; k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)

def f(x):
    try: return float(x)
    except (TypeError, ValueError): return None

def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None

def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs: return None
    i = (len(xs) - 1) * q; lo = math.floor(i); hi = math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)

SRC_ORDER = ["single", "bfcl_multi", "telecom"]
SRC_LABEL = {"single": "BFCL single-turn (100)", "bfcl_multi": "BFCL multi-turn (30)",
             "telecom": "τ² telecom (20)"}

# ---------------- load M4 ----------------
M4_CFG = [  # key, short label, model family colour key, thinking, quant label
    ("p1__m4-gguf-granite42-q4_k_m__think-on", "Granite 4.2 3B Q4_K_M", "granite", "on", "vendor PTQ"),
    ("p1__m4-gguf-lfm25-qad-q4_0__think-on", "LFM2.5 2.6B QAD Q4_0", "lfm25", "on", "vendor QAD"),
    ("p1__m4-gguf-minicpm5-q4_k_m__think-on", "MiniCPM5 2B Q4_K_M", "minicpm5", "on", "vendor PTQ"),
    ("p1__m4-gguf-minicpm5-q4_k_m__think-off", "MiniCPM5 2B Q4_K_M (think off)", "minicpm5", "off", "vendor PTQ"),
]
m4_rows = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(M4, "tasks.csv"))):
    if r["in_subset"] != "True": continue
    m4_rows[r["key"]].append(r)
runs = {r["key"]: r for r in json.load(open(os.path.join(M4, "runs.json")))}

def m4_src(r):
    if r["set"].startswith("single"): return "single"
    return "telecom" if r["source"].startswith("tau2") or r["category"] == "telecom_solo" else "bfcl_multi"

def summarize(rows, e_key, src_fn, lat_key="task_latency_s"):
    n = len(rows); k = sum(r["success"] == "True" for r in rows)
    es = [f(r[e_key]) for r in rows]
    ev = [e for e in es if e is not None]
    lo, hi = wilson(k, n)
    lat = [f(r[lat_key]) for r in rows]
    out = {"n": n, "success": k, "success_rate": k / n, "wilson95": [lo, hi],
           "j_per_task": sum(ev) / len(ev), "energy_n": len(ev),
           "j_per_success": (sum(ev) / len(ev) * n) / k if k else None,
           "success_per_kj": k / (sum(ev) / len(ev) * n / 1000),
           "lat_mean": mean(lat), "lat_p50": pct(lat, .5), "lat_p90": pct(lat, .9),
           "out_tok_mean": mean(f(r["completion_tokens"]) for r in rows)}
    out["edp_js"] = out["j_per_task"] * out["lat_mean"]
    by = {}
    for s in SRC_ORDER:
        sr = [r for r in rows if src_fn(r) == s]
        if not sr: continue
        ks = sum(r["success"] == "True" for r in sr)
        e = [f(r[e_key]) for r in sr if f(r[e_key]) is not None]
        jt = sum(e) / len(e) if e else None
        by[s] = {"n": len(sr), "success": ks, "success_rate": ks / len(sr),
                 "wilson95": list(wilson(ks, len(sr))), "j_per_task": jt,
                 "j_per_success": jt * len(sr) / ks if ks and jt else None,
                 "lat_mean": mean(f(r[lat_key]) for r in sr),
                 "out_tok_mean": mean(f(r["completion_tokens"]) for r in sr)}
    out["by_source"] = by
    return out

M = {"m4": {}, "rtx": {}, "notes": {}}
for key, lab, fam, th, ql in M4_CFG:
    rows = m4_rows[key]
    s = summarize(rows, "e_task_above_floor_j", m4_src)
    run = runs.get(key, {})
    toks = [f(r["completion_tokens"]) for r in rows]
    reas = [f(r["reasoning_tokens"]) or 0 for r in rows]
    s.update({"label": lab, "family": fam, "thinking": th, "quant": ql,
              "peak_footprint_gib": run.get("peak_footprint_gib"),
              "floor_w": run.get("floor_w"),
              "decode_tok_s_median": pct([f(r["decode_tok_s_median"]) for r in rows], .5),
              "prefill_tok_s_median": pct([f(r["prefill_tok_s_median"]) for r in rows], .5),
              "mean_power_w": mean(f(r["mean_power_w"]) for r in rows),
              "reasoning_share": sum(reas) / sum(t for t in toks if t),
              "prompt_tok_mean": mean(f(r["prompt_tokens"]) for r in rows),
              "j_per_out_tok_median": pct([f(r["j_per_output_token"]) for r in rows], .5),
              "tool_calls_mean": mean(f(r["n_tool_calls"]) for r in rows),
              "llm_calls_mean": mean(f(r["n_calls"]) for r in rows),
              "max_ctx_p90": pct([f(r["max_context_used"]) for r in rows], .9),
              "tmax_mean": mean(f(r["tmax_mean"]) for r in rows),
              "e_gpu_share": sum(f(r["e_task_gpu_j"]) or 0 for r in rows) / sum(f(r["e_task_raw_j"]) or 0 for r in rows),
              "e_dram_share": sum(f(r["e_task_dram_j"]) or 0 for r in rows) / sum(f(r["e_task_raw_j"]) or 0 for r in rows),
              "failures": dict(collections.Counter(r["failure"] or "success" for r in rows))})
    cats = collections.defaultdict(list)
    for r in rows: cats[r["category"]].append(r)
    s["by_category"] = {c: {"n": len(v), "success": sum(x["success"] == "True" for x in v),
                            "j_per_task": mean(f(x["e_task_above_floor_j"]) for x in v)}
                        for c, v in cats.items()}
    M["m4"][key] = s

# ---------------- load RTX ----------------
RTX_CFG = [
    ("rtx-gguf-granite42-q4_k_m__think-on", "Granite 4.2 3B Q4_K_M", "granite", "vendor PTQ"),
    ("rtx-gguf-lfm25-qad-q4_0__think-on", "LFM2.5 2.6B QAD Q4_0", "lfm25", "vendor QAD"),
    ("rtx-gguf-lfm25-q4_0__think-on", "LFM2.5 2.6B Q4_0 (PTQ)", "lfm25", "vendor PTQ"),
    ("rtx-gguf-minicpm5-q4_k_m__think-on", "MiniCPM5 2B Q4_K_M", "minicpm5", "vendor PTQ"),
    ("rtx-gguf-nemotron3-q4_k_m__think-on", "Nemotron 3 Nano 4B Q4_K_M", "nemotron", "vendor PTQ"),
    ("rtx-gguf-qwen3-8b-q4_k_m__think-on", "Qwen3-8B Q4_K_M (partial 108/150)", "qwen3", "vendor PTQ"),
]
rtx_rows = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(RTX, "tasks.csv"))):
    r = dict(r); r["task_gpu_j_valid"] = r["task_gpu_j"] if r["energy_valid"] == "True" else ""
    rtx_rows[r["config"]].append(r)
rtx_conf = {r["config"]: r for r in csv.DictReader(open(os.path.join(RTX, "configuration-summary.csv")))}
def rtx_src(r): return {"bfcl_single": "single", "bfcl_multi": "bfcl_multi", "telecom_solo": "telecom"}[r["group"]]
for key, lab, fam, ql in RTX_CFG:
    rows = rtx_rows[key]
    s = summarize(rows, "task_gpu_j_valid", rtx_src)
    c = rtx_conf[key]
    s.update({"label": lab, "family": fam, "thinking": "on", "quant": ql,
              "complete": c["complete"] == "True",
              "peak_footprint_gib": f(c["peak_gpu_process_gib"]),
              "seq_j_per_task": f(c["sequence_gpu_j_per_task"]),
              "seq_j_per_success": f(c["sequence_gpu_j_per_success"]),
              "mean_power_w": sum(f(r["task_gpu_j_valid"]) or 0 for r in rows) /
                              sum(f(r["task_latency_s"]) for r in rows if f(r["task_gpu_j_valid"]) is not None),
              "agg_tok_s": sum(f(r["completion_tokens"]) or 0 for r in rows) / sum(f(r["model_time_s"]) or 0 for r in rows),
              "failures": dict(collections.Counter(r["failure"] or "success" for r in rows))})
    M["rtx"][key] = s

# QAD vs PTQ paired (RTX) + cross-device paired agreement
def succ_map(rows): return {r["task_id"]: r["success"] == "True" for r in rows}
qad = succ_map(rtx_rows["rtx-gguf-lfm25-qad-q4_0__think-on"]); ptq = succ_map(rtx_rows["rtx-gguf-lfm25-q4_0__think-on"])
b = sum(qad[t] and not ptq[t] for t in qad); c_ = sum(ptq[t] and not qad[t] for t in qad)
M["notes"]["qad_vs_ptq_rtx"] = {"qad_only": b, "ptq_only": c_, "both": sum(qad[t] and ptq[t] for t in qad),
                               "neither": sum((not qad[t]) and (not ptq[t]) for t in qad),
                               "mcnemar_exact_p": mcnemar_exact(b, c_)}
xdev = {}
for mk, rk in [("p1__m4-gguf-granite42-q4_k_m__think-on", "rtx-gguf-granite42-q4_k_m__think-on"),
               ("p1__m4-gguf-lfm25-qad-q4_0__think-on", "rtx-gguf-lfm25-qad-q4_0__think-on"),
               ("p1__m4-gguf-minicpm5-q4_k_m__think-on", "rtx-gguf-minicpm5-q4_k_m__think-on")]:
    a = succ_map(m4_rows[mk]); bb = succ_map(rtx_rows[rk])
    common = [t for t in a if t in bb]
    agree = sum(a[t] == bb[t] for t in common)
    m4only = sum(a[t] and not bb[t] for t in common); rtxonly = sum(bb[t] and not a[t] for t in common)
    xdev[M["m4"][mk]["label"]] = {"n": len(common), "agree": agree, "agree_rate": agree / len(common),
                                  "m4_only": m4only, "rtx_only": rtxonly, "mcnemar_exact_p": mcnemar_exact(m4only, rtxonly)}
M["notes"]["cross_device_task_agreement"] = xdev

# thinking on vs off (MiniCPM5, paired)
on = succ_map(m4_rows["p1__m4-gguf-minicpm5-q4_k_m__think-on"]); off = succ_map(m4_rows["p1__m4-gguf-minicpm5-q4_k_m__think-off"])
b2 = sum(on[t] and not off[t] for t in on); c2 = sum(off[t] and not on[t] for t in on)
M["notes"]["minicpm5_think_on_vs_off"] = {"on_only": b2, "off_only": c2, "mcnemar_exact_p": mcnemar_exact(b2, c2)}

# per-task energy ~ tokens correlation (M4, log-log)
def corr(xs, ys):
    mx, my = mean(xs), mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs)); sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)
pts = [(math.log10(f(r["completion_tokens"])), math.log10(f(r["e_task_above_floor_j"])))
       for k in m4_rows for r in m4_rows[k]
       if f(r["completion_tokens"]) and f(r["e_task_above_floor_j"]) and f(r["e_task_above_floor_j"]) > 0]
M["notes"]["m4_loglog_r_energy_vs_output_tokens"] = corr([p[0] for p in pts], [p[1] for p in pts])
pts2 = [(math.log10(f(r["task_latency_s"])), math.log10(f(r["e_task_above_floor_j"])))
        for k in m4_rows for r in m4_rows[k]
        if f(r["task_latency_s"]) and f(r["e_task_above_floor_j"]) and f(r["e_task_above_floor_j"]) > 0]
M["notes"]["m4_loglog_r_energy_vs_latency"] = corr([p[0] for p in pts2], [p[1] for p in pts2])

# energy concentration: share of energy in top 10% of tasks
conc = {}
for key in M["m4"]:
    es = sorted((f(r["e_task_above_floor_j"]) or 0 for r in m4_rows[key]), reverse=True)
    conc[M["m4"][key]["label"]] = sum(es[:15]) / sum(es)
M["notes"]["m4_energy_share_top10pct_tasks"] = conc

json.dump(M, open(os.path.join(DATA, "metrics.json"), "w"), indent=1, default=float)

# ====================== CHARTS ======================
m4k = [k for k, *_ in M4_CFG]; rtxk = [k for k, *_ in RTX_CFG]
def col(s): return MODEL_COLOR[s["family"]]
def hollow(s): return s["thinking"] == "off" or "PTQ" in s["label"] and s["family"] == "lfm25"

def scatter_acc_energy(ax, D, keys, ekey, title, xl):
    for k in keys:
        s = D[k]; x = s[ekey] if s.get(ekey) else s["j_per_task"]
        if x is None: continue
        lo, hi = s["wilson95"]; y = s["success_rate"] * 100
        ax.errorbar(x, y, yerr=[[y - lo * 100], [hi * 100 - y]], fmt="none", ecolor=col(s), alpha=.55, lw=1.5)
        ax.scatter(x, y, s=110, color="none" if hollow(s) else col(s), edgecolor=col(s), lw=2,
                   marker="s" if "partial" in s["label"] else "o", zorder=3)
        ax.annotate(s["label"], (x, y), xytext=(7, 5), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlabel(xl); ax.set_ylabel("Tasks passed (%), 95% Wilson CI"); ax.set_title(title)

# 01/02 accuracy vs J/task
fig, ax = plt.subplots(figsize=(8, 5.2))
scatter_acc_energy(ax, M["m4"], m4k, "j_per_task", "M4 Air: accuracy vs energy per task (subset_150)",
                   "Energy per task above idle floor (J), SoC+DRAM")
ax.set_xscale("log"); save(fig, "01_m4_accuracy_vs_j_task",
     "M4. x = mean over 150 tasks of E_task above idle floor (lag-corrected SMC PSTR). y = k/n with Wilson 95% CI. Hollow = thinking off. Log x.")
fig, ax = plt.subplots(figsize=(8, 5.2))
scatter_acc_energy(ax, M["rtx"], rtxk[:-1], "seq_j_per_task", "RTX PRO 5000: accuracy vs energy per task (subset_150)",
                   "GPU-board energy per task (J), sequence energy / 150")
ax.set_xscale("log"); save(fig, "02_rtx_accuracy_vs_j_task",
     "RTX. x = NVML GPU-board energy counter from first task start to last task end ÷ 150 (teammate's headline; Qwen3 partial uses mean per-task counter). Hollow = PTQ twin. Square = incomplete run.")

# 03 energy vs memory (two panels, never pooled)
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, D, keys, ek, t in [(axs[0], M["m4"], m4k, "j_per_task", "M4 Air (phys_footprint, GiB)"),
                           (axs[1], M["rtx"], rtxk[:-1], "seq_j_per_task", "RTX PRO 5000 (GPU process memory, GiB)")]:
    for k in keys:
        s = D[k]; x = s["peak_footprint_gib"]; y = s.get(ek) or s["j_per_task"]
        ax.scatter(x, y, s=60 + 3 * s["success_rate"] * 100, color="none" if hollow(s) else col(s),
                   edgecolor=col(s), lw=2, marker="s" if "partial" in s["label"] else "o", zorder=3)
        ax.annotate(f'{s["label"]}\n{s["success_rate"]*100:.0f}% pass', (x, y), xytext=(7, -2),
                    textcoords="offset points", fontsize=8.5)
    ax.set_title(t); ax.set_xlabel("Peak memory footprint (GiB)"); ax.set_ylabel("Energy per task (J)")
    ax.set_yscale("log"); ax.margins(x=.25, y=.15)
save(fig, "03_energy_vs_memory",
     "Energy per task vs measured peak memory, one panel per device (boundaries differ, never pool). Marker area ∝ success rate.")

# 04 J/success bars per device
for dev, D, keys, ek, nm, unit in [("m4", M["m4"], m4k, "j_per_success", "04a_m4_j_per_success", "SoC+DRAM above floor"),
                                   ("rtx", M["rtx"], rtxk[:-1], "seq_j_per_success", "04b_rtx_j_per_success", "GPU board, raw")]:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ks = [k for k in keys if (D[k].get(ek) or D[k]["j_per_success"])]
    ks.sort(key=lambda k: D[k].get(ek) or D[k]["j_per_success"])
    vals = [D[k].get(ek) or D[k]["j_per_success"] for k in ks]
    bars = ax.barh([D[k]["label"] for k in ks], vals, color=[col(D[k]) for k in ks], height=.6)
    for bb, k in zip(bars, ks):
        if hollow(D[k]): bb.set_hatch("///"); bb.set_facecolor("white"); bb.set_edgecolor(col(D[k]))
    for i, v in enumerate(vals): ax.text(v, i, f"  {v:,.0f} J", va="center", fontsize=9)
    ax.invert_yaxis(); ax.set_xlabel(f"Joules per successful task ({unit})")
    ax.set_title(f"{'M4 Air' if dev=='m4' else 'RTX PRO 5000'}: energy per successful task (lower is better)")
    ax.grid(axis="y", visible=False)
    save(fig, nm, "J/success = (Σ task energy) ÷ (tasks passed). Penalises both waste and failure.")

# 05 J/task by source (M4 + RTX), log
for dev, D, keys, nm, unit in [("m4", M["m4"], m4k, "05a_m4_j_task_by_source", "SoC+DRAM above floor"),
                               ("rtx", M["rtx"], rtxk[:-1], "05b_rtx_j_task_by_source", "GPU board, raw per-task counter")]:
    fig, ax = plt.subplots(figsize=(10, 4.6)); w = .8 / len(keys)
    for i, k in enumerate(keys):
        s = D[k]; ys = [s["by_source"].get(src, {}).get("j_per_task") or 0 for src in SRC_ORDER]
        bb = ax.bar([j + i * w for j in range(3)], ys, w * .92, color=col(s), label=s["label"])
        if hollow(s):
            for x in bb: x.set_hatch("///"); x.set_facecolor("white"); x.set_edgecolor(col(s))
    ax.set_xticks([j + w * (len(keys) - 1) / 2 for j in range(3)], [SRC_LABEL[s] for s in SRC_ORDER])
    ax.set_yscale("log"); ax.set_ylabel(f"Mean J per task ({unit}), log"); ax.legend(fontsize=8.5, ncol=2)
    ax.set_title(f"{'M4' if dev=='m4' else 'RTX'}: energy per task by task type"); ax.grid(axis="x", visible=False)
    save(fig, nm, "Mean task energy per source. Multi-turn and telecom cost 10–80× a single-turn call.")

# 06 success by source
for dev, D, keys, nm in [("m4", M["m4"], m4k, "06a_m4_success_by_source"), ("rtx", M["rtx"], rtxk[:-1], "06b_rtx_success_by_source")]:
    fig, ax = plt.subplots(figsize=(10, 4.4)); w = .8 / len(keys)
    for i, k in enumerate(keys):
        s = D[k]; ys = [s["by_source"][src]["success_rate"] * 100 for src in SRC_ORDER]
        err = [[y - s["by_source"][src]["wilson95"][0] * 100 for y, src in zip(ys, SRC_ORDER)],
               [s["by_source"][src]["wilson95"][1] * 100 - y for y, src in zip(ys, SRC_ORDER)]]
        bb = ax.bar([j + i * w for j in range(3)], ys, w * .92, color=col(s), label=s["label"], yerr=err,
                    error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
        if hollow(s):
            for x in bb: x.set_hatch("///"); x.set_facecolor("white"); x.set_edgecolor(col(s))
    ax.set_xticks([j + w * (len(keys) - 1) / 2 for j in range(3)], [SRC_LABEL[s] for s in SRC_ORDER])
    ax.set_ylabel("Tasks passed (%)"); ax.set_ylim(0, 105); ax.legend(fontsize=8.5, ncol=2)
    ax.set_title(f"{'M4' if dev=='m4' else 'RTX'}: success by task type (95% Wilson CI)"); ax.grid(axis="x", visible=False)
    save(fig, nm, "Success rate per source with Wilson 95% CI. Telecom n=20, multi-turn n=30: wide intervals.")

# 07 J/success by source (M4) heat-table
for dev, D, keys, nm in [("m4", M["m4"], m4k, "07a_m4_j_success_by_source"), ("rtx", M["rtx"], rtxk[:-1], "07b_rtx_j_success_by_source")]:
    fig, ax = plt.subplots(figsize=(9, .6 + .55 * len(keys)))
    import numpy as np
    mat = [[(D[k]["by_source"][s]["j_per_success"] or float("nan")) for s in SRC_ORDER] for k in keys]
    arr = np.log10(np.array(mat, dtype=float))
    ax.imshow(arr, cmap="Blues", aspect="auto", vmin=np.nanmin(arr) - .3, vmax=np.nanmax(arr) + .3)
    for i in range(len(keys)):
        for j in range(3):
            v = mat[i][j]
            txt = "no success\n(∞)" if math.isnan(v) else f"{v:,.0f} J"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    color="white" if not math.isnan(v) and arr[i][j] > (np.nanmax(arr) + np.nanmin(arr)) / 2 else INK)
    ax.set_xticks(range(3), [SRC_LABEL[s] for s in SRC_ORDER]); ax.set_yticks(range(len(keys)), [D[k]["label"] for k in keys])
    ax.grid(False); ax.set_title(f"{'M4' if dev=='m4' else 'RTX'}: J per successful task, by task type")
    save(fig, nm, "J/success per source = Σ energy over that source's tasks ÷ successes. Empty = no task solved (infinite).")

# 08 success per kJ
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, D, keys, t in [(axs[0], M["m4"], m4k, "M4"), (axs[1], M["rtx"], rtxk[:-1], "RTX")]:
    ks = sorted(keys, key=lambda k: -D[k]["success_per_kj"])
    v = [D[k]["success_per_kj"] for k in ks]
    ax.barh([D[k]["label"] for k in ks], v, color=[col(D[k]) for k in ks], height=.6)
    for i, x in enumerate(v): ax.text(x, i, f"  {x:.2f}", va="center", fontsize=9)
    ax.invert_yaxis(); ax.set_title(f"{t}: successful tasks per kJ (higher is better)"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Successes per kJ")
save(fig, "08_success_per_kj", "Success per kJ = k ÷ (Σ task energy / 1000), the reciprocal of J/success ×1000.")

# 09 energy decomposition: tokens/task × J/token, M4
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
ks = m4k
for ax, fn, t, xl in [(axs[0], lambda s: s["out_tok_mean"], "Output tokens per task", "tokens"),
                      (axs[1], lambda s: s["j_per_out_tok_median"], "Energy per output token (median)", "J/token"),
                      (axs[2], lambda s: s["mean_power_w"], "Mean power while working", "W (raw PSTR)")]:
    v = [fn(M["m4"][k]) for k in ks]
    bb = ax.barh([M["m4"][k]["label"] for k in ks], v, color=[col(M["m4"][k]) for k in ks], height=.6)
    for b_, k in zip(bb, ks):
        if hollow(M["m4"][k]): b_.set_hatch("///"); b_.set_facecolor("white"); b_.set_edgecolor(col(M["m4"][k]))
    for i, x in enumerate(v): ax.text(x, i, f" {x:,.2f}" if x < 100 else f" {x:,.0f}", va="center", fontsize=9)
    ax.invert_yaxis(); ax.set_title(t, fontsize=11); ax.set_xlabel(xl); ax.grid(axis="y", visible=False)
for ax in axs[1:]: ax.set_yticklabels([])
save(fig, "09_m4_energy_decomposition",
     "J/task ≈ (output tokens/task) × (J/token) + prefill. Power is nearly flat (12–14 W) so differences come from tokens and speed.")

# 10 per-task energy vs output tokens (log-log), M4
fig, ax = plt.subplots(figsize=(8, 5.5))
for key in m4k:
    s = M["m4"][key]
    xs = [f(r["completion_tokens"]) for r in m4_rows[key]]; ys = [f(r["e_task_above_floor_j"]) for r in m4_rows[key]]
    p = [(x, y) for x, y in zip(xs, ys) if x and y and y > 0]
    ax.scatter([a for a, _ in p], [b for _, b in p], s=14, alpha=.55,
               color="none" if hollow(s) else col(s), edgecolor=col(s), lw=.8, label=s["label"])
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Output tokens in task (incl. reasoning)")
ax.set_ylabel("Task energy above floor (J)"); ax.legend(fontsize=8.5, markerscale=2)
ax.set_title(f"M4: task energy tracks generated tokens (log-log r = {M['notes']['m4_loglog_r_energy_vs_output_tokens']:.2f})")
save(fig, "10_m4_energy_vs_tokens_per_task", "One dot per task (600). Pearson r on log10 values across all four runs.")

# 11 thinking on vs off (MiniCPM5): accuracy + J by source
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
on_s, off_s = M["m4"]["p1__m4-gguf-minicpm5-q4_k_m__think-on"], M["m4"]["p1__m4-gguf-minicpm5-q4_k_m__think-off"]
for ax, fn, yl, lg in [(axs[0], lambda s, src: s["by_source"][src]["success_rate"] * 100, "Tasks passed (%)", False),
                       (axs[1], lambda s, src: s["by_source"][src]["j_per_task"], "J per task (log)", True)]:
    for i, (s, lab) in enumerate([(off_s, "thinking off"), (on_s, "thinking on")]):
        bb = ax.bar([j + i * .38 for j in range(3)], [fn(s, src) for src in SRC_ORDER], .36, color=MODEL_COLOR["minicpm5"], label=lab)
        if i == 0:
            for x in bb: x.set_hatch("///"); x.set_facecolor("white"); x.set_edgecolor(MODEL_COLOR["minicpm5"])
    ax.set_xticks([j + .19 for j in range(3)], [SRC_LABEL[s] for s in SRC_ORDER], fontsize=9); ax.set_ylabel(yl)
    if lg: ax.set_yscale("log")
    ax.legend(); ax.grid(axis="x", visible=False)
axs[0].set_title("MiniCPM5 Q4_K_M: thinking on vs off — success"); axs[1].set_title("… and energy per task")
save(fig, "11_m4_thinking_on_vs_off", "Same weights, same 150 tasks. Overall 51.3%→65.3% pass for 191→1370 J/task (7.2×).")

# 12 token composition
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, k in enumerate(m4k):
    s = M["m4"][k]; tot = s["out_tok_mean"]; r_ = tot * s["reasoning_share"]
    ax.barh(i, r_, color=col(s), height=.6); ax.barh(i, tot - r_, left=r_, color=GRID, height=.6, edgecolor=SURF, lw=2)
    ax.text(tot, i, f"  {tot:,.0f} tok ({s['reasoning_share']*100:.0f}% reasoning)", va="center", fontsize=9)
ax.set_yticks(range(len(m4k)), [M["m4"][k]["label"] for k in m4k]); ax.invert_yaxis()
ax.set_xlabel("Mean output tokens per task"); ax.set_title("M4: most generated tokens are reasoning"); ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], color=INK2, lw=8, label="reasoning (coloured)"), Line2D([], [], color=GRID, lw=8, label="answer / tool call")], fontsize=8.5, loc="lower right")
save(fig, "12_m4_reasoning_token_share", "reasoning_tokens ÷ completion_tokens summed over tasks (server-reported).")

# 13 latency distributions (ECDF) per device
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
for ax, rowsD, D, keys, t in [(axs[0], m4_rows, M["m4"], m4k, "M4"), (axs[1], rtx_rows, M["rtx"], rtxk[:-1], "RTX")]:
    for k in keys:
        xs = sorted(f(r["task_latency_s"]) for r in rowsD[k]); n = len(xs)
        ax.step(xs, [(i + 1) / n * 100 for i in range(n)], where="post", color=col(D[k]),
                ls="--" if hollow(D[k]) else "-", label=D[k]["label"])
    ax.set_xscale("log"); ax.set_xlabel("Task wall time (s), log"); ax.set_ylabel("% of tasks finished within")
    ax.set_title(f"{t}: time per task (ECDF)"); ax.legend(fontsize=8)
save(fig, "13_latency_ecdf", "Empirical CDF of task wall time. Long right tails = multi-turn/telecom trajectories.")

# 14 throughput (M4 decode/prefill)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, key, t in [(axs[0], "decode_tok_s_median", "Decode tok/s (median over tasks)"), (axs[1], "prefill_tok_s_median", "Prefill tok/s (median)")]:
    v = [M["m4"][k][key] for k in m4k]
    ax.barh([M["m4"][k]["label"] for k in m4k], v, color=[col(M["m4"][k]) for k in m4k], height=.6)
    for i, x in enumerate(v): ax.text(x, i, f" {x:.1f}", va="center", fontsize=9)
    ax.invert_yaxis(); ax.set_title(t, fontsize=11); ax.grid(axis="y", visible=False)
axs[1].set_yticklabels([])
save(fig, "14_m4_throughput", "decode tok/s = 1000·completion_tokens/predicted_ms (server timings); heat-soaked, throttled steady state.")

# 15 RTX throughput & power
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, key, t in [(axs[0], "agg_tok_s", "Output tok/s (aggregate, incl. prefill time)"), (axs[1], "mean_power_w", "Mean GPU-board power (W)")]:
    v = [M["rtx"][k][key] for k in rtxk]
    ax.barh([M["rtx"][k]["label"] for k in rtxk], v, color=[col(M["rtx"][k]) for k in rtxk], height=.6)
    for i, x in enumerate(v): ax.text(x, i, f" {x:.0f}", va="center", fontsize=9)
    ax.invert_yaxis(); ax.set_title(t, fontsize=11); ax.grid(axis="y", visible=False)
axs[1].set_yticklabels([])
save(fig, "15_rtx_throughput_power", "RTX: completion tokens ÷ model time; power = Σ valid task energy ÷ Σ their wall time. Near 300 W cap for every model.")

# 16 failure breakdown stacked
FAIL_ORDER = ["success", "wrong_call", "wrong_state", "wrong_state_or_response", "no_call", "spurious_call",
              "agent_error", "context_overflow", "step_cap", "allocation_end"]
FAIL_COL = {"success": "#1c5cab", "wrong_call": "#eb6834", "wrong_state": "#eda100", "wrong_state_or_response": "#f2c46b",
            "no_call": "#e87ba4", "spurious_call": "#9085e9", "agent_error": "#e34948", "context_overflow": "#52514e",
            "step_cap": "#a3a29c", "allocation_end": "#d0cfca"}
fig, axs = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={"hspace": .45})
for ax, D, keys, t in [(axs[0], M["m4"], m4k, "M4"), (axs[1], M["rtx"], rtxk, "RTX")]:
    for i, k in enumerate(keys):
        left = 0; fl = D[k]["failures"]; n = D[k]["n"]
        for fo in FAIL_ORDER:
            v = fl.get(fo, 0) / n * 100
            if v: ax.barh(i, v, left=left, color=FAIL_COL[fo], height=.6, edgecolor=SURF, lw=1.5); left += v
    ax.set_yticks(range(len(keys)), [D[k]["label"] for k in keys], fontsize=9); ax.invert_yaxis()
    ax.set_xlabel("% of tasks"); ax.set_title(f"{t}: outcome breakdown"); ax.grid(axis="y", visible=False)
axs[1].legend(handles=[Line2D([], [], color=FAIL_COL[x], lw=8, label=x) for x in FAIL_ORDER], fontsize=8, loc="center left", bbox_to_anchor=(1, .5))
save(fig, "16_failure_breakdown", "Failure labels from the official BFCL / τ² checkers plus harness (context_overflow at 16K, step_cap).")

# 17 BFCL category heatmap (M4, success + J)
cats = ["simple_python", "multiple", "parallel", "parallel_multiple", "live_simple", "live_multiple", "live_parallel",
        "live_parallel_multiple", "irrelevance", "live_irrelevance", "base", "miss_func", "miss_param", "telecom_solo"]
import numpy as np
for metric, nm, t, cm in [("success", "17a_m4_category_success", "M4: success rate by category", "Blues"),
                          ("j_per_task", "17b_m4_category_energy", "M4: mean J per task by category (log colour)", "Oranges")]:
    fig, ax = plt.subplots(figsize=(13, 3.6))
    mat = []
    for k in m4k:
        row = []
        for c in cats:
            d = M["m4"][k]["by_category"].get(c)
            row.append(float("nan") if not d else (d["success"] / d["n"] * 100 if metric == "success" else d["j_per_task"]))
        mat.append(row)
    arr = np.array(mat); show = arr if metric == "success" else np.log10(arr)
    ax.imshow(show, cmap=cm, aspect="auto")
    for i in range(len(m4k)):
        for j in range(len(cats)):
            v = arr[i][j]; n = M["m4"][m4k[i]]["by_category"].get(cats[j], {}).get("n", 0)
            txt = f"{v:.0f}%" if metric == "success" else f"{v:,.0f}"
            hi = show[i][j] > np.nanmin(show) + .6 * (np.nanmax(show) - np.nanmin(show))
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color="white" if hi else INK)
    ax.set_xticks(range(len(cats)), [f"{c}\n(n={M['m4'][m4k[0]]['by_category'][c]['n']})" for c in cats], fontsize=7.5, rotation=0)
    ax.set_yticks(range(len(m4k)), [M["m4"][k]["label"] for k in m4k], fontsize=9); ax.grid(False); ax.set_title(t)
    save(fig, nm, "Per BFCL/τ² category. Small n per cell (2–20): directional only.")

# 18 cross-device accuracy consistency
fig, ax = plt.subplots(figsize=(6, 5.5))
pairs = [("p1__m4-gguf-granite42-q4_k_m__think-on", "rtx-gguf-granite42-q4_k_m__think-on"),
         ("p1__m4-gguf-lfm25-qad-q4_0__think-on", "rtx-gguf-lfm25-qad-q4_0__think-on"),
         ("p1__m4-gguf-minicpm5-q4_k_m__think-on", "rtx-gguf-minicpm5-q4_k_m__think-on")]
for mk, rk in pairs:
    a, bq = M["m4"][mk], M["rtx"][rk]
    ax.errorbar(a["success_rate"] * 100, bq["success_rate"] * 100,
                xerr=[[a["success_rate"] * 100 - a["wilson95"][0] * 100], [a["wilson95"][1] * 100 - a["success_rate"] * 100]],
                yerr=[[bq["success_rate"] * 100 - bq["wilson95"][0] * 100], [bq["wilson95"][1] * 100 - bq["success_rate"] * 100]],
                fmt="o", color=col(a), ms=9, capsize=3)
    ag = M["notes"]["cross_device_task_agreement"][a["label"]]
    ax.annotate(f'{a["label"]}\nsame outcome on {ag["agree_rate"]*100:.0f}% of tasks', (a["success_rate"] * 100, bq["success_rate"] * 100),
                xytext=(8, -18), textcoords="offset points", fontsize=8.5)
ax.plot([55, 85], [55, 85], color=INK2, lw=1, ls=":"); ax.set_xlim(55, 85); ax.set_ylim(55, 85)
ax.set_xlabel("M4 Metal: tasks passed (%)"); ax.set_ylabel("RTX CUDA: tasks passed (%)")
ax.set_title("Same GGUF, two accelerators: accuracy reproduces")
save(fig, "18_cross_device_accuracy", "Same GGUF files, same 150 tasks, greedy decoding. Per-task agreement shown; differences come from kernel numerics.")

# 19 QAD vs PTQ paired
q = M["notes"]["qad_vs_ptq_rtx"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].bar(["both pass", "QAD only", "PTQ only", "both fail"], [q["both"], q["qad_only"], q["ptq_only"], q["neither"]],
           color=[MODEL_COLOR["lfm25"], "#1c5cab", "#86b6ef", GRID], width=.6)
for i, v in enumerate([q["both"], q["qad_only"], q["ptq_only"], q["neither"]]): axs[0].text(i, v, f"{v}", ha="center", va="bottom")
axs[0].set_title(f"LFM2.5 QAD vs PTQ (Q4_0, RTX), paired tasks\nexact McNemar p = {q['mcnemar_exact_p']:.2f}", fontsize=11)
axs[0].grid(axis="x", visible=False)
qs, ps = M["rtx"]["rtx-gguf-lfm25-qad-q4_0__think-on"], M["rtx"]["rtx-gguf-lfm25-q4_0__think-on"]
lab = ["Pass %", "J/task (seq.)", "J/success (seq.)", "Output tok/task"]
qa = [qs["success_rate"] * 100, qs["seq_j_per_task"], qs["seq_j_per_success"], qs["out_tok_mean"]]
pa = [ps["success_rate"] * 100, ps["seq_j_per_task"], ps["seq_j_per_success"], ps["out_tok_mean"]]
rel = [(a / b_ - 1) * 100 for a, b_ in zip(qa, pa)]
axs[1].barh(lab, rel, color=[MODEL_COLOR["lfm25"] if r >= 0 else "#86b6ef" for r in rel], height=.55)
for i, (r, a, b_) in enumerate(zip(rel, qa, pa)): axs[1].text(r, i, f"  {r:+.1f}%  ({a:,.0f} vs {b_:,.0f})", va="center", fontsize=9)
axs[1].axvline(0, color=INK2, lw=1); axs[1].set_title("QAD relative to PTQ", fontsize=11); axs[1].invert_yaxis(); axs[1].grid(axis="y", visible=False)
save(fig, "19_rtx_qad_vs_ptq", "Same architecture, same Q4_0 format; only the training-aware (QAD) vs post-training quantisation differs.")

# 20 energy-delay product + J/success vs footprint (M4)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
for k in m4k:
    s = M["m4"][k]
    axs[0].scatter(s["peak_footprint_gib"], s["j_per_success"], s=120, color="none" if hollow(s) else col(s), edgecolor=col(s), lw=2)
    axs[0].annotate(s["label"], (s["peak_footprint_gib"], s["j_per_success"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
    axs[1].barh(s["label"], s["edp_js"] / 1e3, color=col(s), height=.6)
axs[0].set_xlabel("Peak footprint (GiB)"); axs[0].set_ylabel("J per success"); axs[0].set_title("M4: J/success vs memory")
axs[1].set_xlabel("Energy × mean delay per task (kJ·s)"); axs[1].set_title("M4: energy-delay product (lower better)"); axs[1].invert_yaxis(); axs[1].set_xscale("log")
axs[1].grid(axis="y", visible=False)
save(fig, "20_m4_jsuccess_memory_edp", "EDP = mean J/task × mean task seconds; punishes slow-and-hungry configurations.")

# 21 energy concentration (Lorenz-like)
fig, ax = plt.subplots(figsize=(7, 4.8))
for k in m4k:
    es = sorted((f(r["e_task_above_floor_j"]) or 0 for r in m4_rows[k]), reverse=True); tot = sum(es)
    cum = [0]; acc = 0
    for e in es: acc += e; cum.append(acc / tot * 100)
    ax.plot([i / len(es) * 100 for i in range(len(es) + 1)], cum, color=col(M["m4"][k]), ls="--" if hollow(M["m4"][k]) else "-", label=M["m4"][k]["label"])
ax.set_xlabel("% of tasks (most expensive first)"); ax.set_ylabel("% of total energy"); ax.legend(fontsize=8.5)
ax.set_title("M4: a few long tasks consume most of the energy")
save(fig, "21_m4_energy_concentration", "Cumulative energy share vs task share, tasks sorted by energy descending.")

# 22 context usage
fig, ax = plt.subplots(figsize=(9, 4))
for k in m4k:
    xs = sorted(f(r["max_context_used"]) or 0 for r in m4_rows[k]); n = len(xs)
    ax.step(xs, [(i + 1) / n * 100 for i in range(n)], where="post", color=col(M["m4"][k]), ls="--" if hollow(M["m4"][k]) else "-", label=M["m4"][k]["label"])
ax.axvline(16384, color="#e34948", lw=1.5, ls=":"); ax.text(16384, 5, " 16K context limit", color="#e34948", fontsize=9)
ax.set_xscale("log"); ax.set_xlabel("Peak context used in task (tokens)"); ax.set_ylabel("% of tasks"); ax.legend(fontsize=8.5)
ax.set_title("M4: how much of the 16K KV cache each task needs")
save(fig, "22_m4_context_usage", "max_context_used per task (prompt + generated). Tasks at the line overflowed (scored as failure).")

# 23 memory: file size vs measured footprint (Phase 1 M4 + RTX)
SIZE = {"granite": 2.24, "lfm25": 1.59, "minicpm5": 1.56, "nemotron": 2.84, "qwen3": 5.03}
fig, ax = plt.subplots(figsize=(9, 4))
items = [("Granite 4.2 3B Q4_K_M", "granite", M["m4"][m4k[0]]["peak_footprint_gib"], M["rtx"][rtxk[0]]["peak_footprint_gib"]),
         ("LFM2.5 2.6B QAD Q4_0", "lfm25", M["m4"][m4k[1]]["peak_footprint_gib"], M["rtx"][rtxk[1]]["peak_footprint_gib"]),
         ("MiniCPM5 2B Q4_K_M", "minicpm5", M["m4"][m4k[2]]["peak_footprint_gib"], M["rtx"][rtxk[3]]["peak_footprint_gib"]),
         ("Nemotron 3 Nano 4B Q4_K_M", "nemotron", None, M["rtx"][rtxk[4]]["peak_footprint_gib"]),
         ("Qwen3-8B Q4_K_M", "qwen3", None, M["rtx"][rtxk[5]]["peak_footprint_gib"])]
for i, (lab, fam, m4f, rf) in enumerate(items):
    fsz = SIZE[fam] * 1e9 / 2 ** 30
    ax.barh(i - .25, fsz, .24, color=GRID, edgecolor=INK2)
    if m4f: ax.barh(i, m4f, .24, color=MODEL_COLOR[fam])
    ax.barh(i + .25, rf, .24, color="white", edgecolor=MODEL_COLOR[fam], hatch="///")
    ax.text(max(fsz, m4f or 0, rf), i, f"  file {fsz:.2f} | M4 {m4f if m4f else 'pending'} | RTX {rf:.2f} GiB", va="center", fontsize=8.5)
ax.set_yticks(range(len(items)), [x[0] for x in items]); ax.invert_yaxis(); ax.set_xlim(0, 11)
ax.set_xlabel("GiB"); ax.set_title("File size vs measured peak memory (16K context, f16 KV)"); ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], color=GRID, lw=8, label="GGUF file"), Line2D([], [], color=INK2, lw=8, label="M4 phys_footprint (solid)"),
                   Line2D([], [], color=INK2, lw=1, label="RTX GPU process mem (hatched)")], fontsize=8, loc="lower right")
save(fig, "23_file_vs_footprint", "File size from configs/phase1-variants.json (GB→GiB); footprint = lifetime-max phys_footprint (M4) / nvidia-smi process memory (RTX).")

# 24 mobile fit projection
fig, ax = plt.subplots(figsize=(9, 4))
phones = [("8 GB phone", 8), ("12 GB phone", 12), ("16 GB phone", 16)]
fp = [(x[0], x[2] or x[3]) for x in items]
for i, (lab, v) in enumerate(fp):
    ax.barh(i, v, color=MODEL_COLOR[items[i][1]], height=.55)
    ax.text(v, i, f"  {v:.2f} GiB", va="center", fontsize=9)
for nm, g in phones:
    usable = g * 1e9 / 2 ** 30 * 0.5
    ax.axvline(usable, color=INK2, ls=":", lw=1.2); ax.text(usable, -.7, f"{nm}\n~50% usable", fontsize=8, color=INK2, ha="center", va="center")
ax.set_yticks(range(len(fp)), [x[0] for x in fp]); ax.set_ylim(len(fp) - .5, -1.2); ax.set_xlabel("Measured peak footprint (GiB, M4 where measured else RTX)")
ax.set_title("PROJECTION: would these fit on a phone? (not measured on phones)"); ax.grid(axis="y", visible=False)
save(fig, "24_mobile_fit_projection", "PROJECTION, not a measurement. Assumes an app can use ~50% of phone RAM (OS + other apps take the rest); verify per device.")

# 25 phase-1 heat-soak timeline
import glob
fig, ax = plt.subplots(figsize=(9, 3.6))
for path, lab, c in [(os.path.join(M4, "soak_20261027_045058/soak.jsonl"), "soak 2026-10-27", "#2a78d6"),
                     (os.path.join(M4, "soak_20261028_042630/soak.jsonl"), "soak 2026-10-28", "#eb6834")]:
    if not os.path.exists(path): continue
    L = [json.loads(l) for l in open(path) if l.strip()]
    L = [x for x in L if x.get("kind") == "tg" and x.get("avg_ts")]
    if not L: continue
    t0 = L[0]["t_start_epoch"]
    ax.plot([(x["t_end_epoch"] - t0) / 60 for x in L], [x["avg_ts"] for x in L], color=c, label=lab)
ax.set_xlabel("Minutes into heat soak"); ax.set_ylabel("Decode tok/s (LFM2.5 Q4_K_M)")
ax.set_title("Fanless M4 throttles to a steady state before measurement"); ax.legend()
save(fig, "25_m4_heat_soak", "llama-bench decode chunks during the D-085 soak; runs start once 5-min blocks are within ±2% and Tmax moves <1 °C.")

# 26 paper repro: decode energy by runtime/format
R = json.load(open(os.path.join(ROOT, "results/2026-10-17_repro_quant_tradeoffs/summary.json")))
models = sorted({r["model"] for r in R})
fmts = [f_ for f_ in ["bf16", "nf4", "gguf-BF16", "gguf-Q8_0", "gguf-Q4_K_M", "mlx-bf16", "mlx-q8", "mlx-q4"] if any(r["format"] == f_ for r in R)]
if len(fmts) < 3: fmts = sorted({r["format"] for r in R})
fig, ax = plt.subplots(figsize=(12, 4.5)); w = .8 / len(models)
pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
for i, m in enumerate(models):
    ys = [next((r.get("e_dec_pstr") for r in R if r["model"] == m and r["format"] == f_), None) for f_ in fmts]
    ax.bar([j + i * w for j in range(len(fmts))], [y or 0 for y in ys], w * .92, color=pal[i % 5], label=m)
FMT_LABEL = {"bf16": "PyTorch MPS\nbf16", "nf4": "PyTorch MPS\nNF4 (bnb)", "gguf-BF16": "llama.cpp\nBF16", "gguf-Q8_0": "llama.cpp\nQ8_0",
             "gguf-Q4_K_M": "llama.cpp\nQ4_K_M", "mlx-bf16": "MLX\nbf16", "mlx-q8": "MLX\n8-bit", "mlx-q4": "MLX\n4-bit"}
ax.set_xticks([j + w * (len(models) - 1) / 2 for j in range(len(fmts))], [FMT_LABEL.get(x, x) for x in fmts], fontsize=9)
ax.set_ylabel("Decode energy (J/token, PSTR)"); ax.legend(fontsize=8.5, ncol=5); ax.grid(axis="x", visible=False)
ax.set_title("Same model, different runtime & format: decode J/token on M4 (paper reproduction)")
save(fig, "26_repro_runtime_format_energy", "From results/2026-10-17_repro_quant_tradeoffs/summary.json (e_dec_pstr). PyTorch-MPS NF4 dequantises in Python-level kernels: 2–4× worse.")
M["notes"]["repro_formats"] = fmts

# 27 earlier calibration constants (pJ per byte vs per FLOP)
fig, ax = plt.subplots(figsize=(8, 3.4))
lab = ["DRAM read\n(DRAM rail)", "Memory subsystem\n(DRAM+fabric)", "All-in at wall\n(PSTR)", "FP16 FMA\n(GPU rail, per FLOP)", "FMA all-in\n(PSTR, per FLOP)"]
val = [30.78, 68.57, 94, 2.72, 4.7]
ax.bar(lab, val, color=["#2a78d6", "#2a78d6", "#2a78d6", "#eb6834", "#eb6834"], width=.6)
for i, v in enumerate(val): ax.text(i, v, f"{v:g} pJ", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("picojoules"); ax.set_title("M4: moving a byte costs ~10–25× a FLOP"); ax.grid(axis="x", visible=False)
save(fig, "27_m4_pj_per_byte_vs_flop", "Calibration micro-kernels, results/2026-10-15_energy_calib_battery/notes.md (repeat within 0.4%). Why decode is memory-bound.")

# 28 roofline-style: decode tok/s vs weight bytes per token (M4 Phase 1)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for k in m4k[:3]:
    s = M["m4"][k]; gb = SIZE[s["family"]]
    ax.scatter(gb, s["decode_tok_s_median"], s=110, color=col(s)); ax.annotate(s["label"], (gb, s["decode_tok_s_median"]), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
xs = [0.8 + i * .05 for i in range(60)]
ax.plot(xs, [104.9 / x for x in xs], color=INK2, ls=":", lw=1.3, label="ceiling: 104.9 GB/s ÷ weight bytes (measured DRAM read)")
ax.set_xlabel("GGUF weight size (GB) ≈ bytes read per decoded token"); ax.set_ylabel("Decode tok/s (heat-soaked)")
ax.set_ylim(0, 140); ax.legend(fontsize=8.5); ax.set_title("Decode is bandwidth-bound: tok/s ≈ BW ÷ bytes/token")
save(fig, "28_m4_bandwidth_roofline", "Upper bound tok/s = measured DRAM bandwidth ÷ weight bytes. Gap below = throttling, KV reads, kernel efficiency; hybrid/recurrent layers read less KV.")

# 29 single-turn-only comparison (includes Qwen3-8B, whose single-turn block is complete)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, D, keys, t, u in [(axs[0], M["m4"], m4k, "M4: BFCL single-turn 100", "SoC+DRAM above floor"),
                          (axs[1], M["rtx"], rtxk, "RTX: BFCL single-turn 100 (Qwen3-8B included)", "GPU board")]:
    for k in keys:
        s = D[k]; b_ = s["by_source"]["single"]; x = b_["j_per_task"]; y = b_["success_rate"] * 100
        lo, hi = b_["wilson95"]
        ax.errorbar(x, y, yerr=[[y - lo * 100], [hi * 100 - y]], fmt="none", ecolor=col(s), alpha=.5)
        ax.scatter(x, y, s=100, color="none" if hollow(s) else col(s), edgecolor=col(s), lw=2, zorder=3)
        ax.annotate(f'{s["label"].replace(" (partial 108/150)", "")}\n{s["peak_footprint_gib"]:.1f} GiB', (x, y),
                    xytext=(6, 3), textcoords="offset points", fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel(f"Mean J per single-turn task ({u}), log"); ax.set_ylabel("Passed (%)"); ax.set_title(t)
save(fig, "29_single_turn_accuracy_energy", "Single-turn subset only (n=100) so the partial Qwen3-8B run compares fairly. Labels show peak memory.")

# 30/31 footprint decomposition: weights + f16 KV cache (from GGUF metadata) + runtime remainder
# KV bytes = 2 (K,V) × Σ_attention_layers n_kv_heads × head_dim × n_ctx × 2 bytes (f16)
ARCH = {  # attention layers with KV, kv heads, head_dim  (GGUF metadata read 2026-10-29; Qwen3 from model card)
    "granite": (40, 8, 64, "dense GQA, 40/40 layers attention"),
    "lfm25": (8, 8, 64, "conv+attention hybrid, 8/30 layers attention"),
    "minicpm5": (42, 2, 128, "dense GQA, 42/42 layers attention"),
    "qwen3": (36, 8, 128, "dense GQA, 36/36 layers attention"),
}
def kv_gib(fam, ctx): L, h, d, _ = ARCH[fam]; return 2 * L * h * d * ctx * 2 / 2 ** 30
GIB = 1e9 / 2 ** 30
decomp = []
for lab, fam, meas, dev in [("Granite 4.2 3B Q4_K_M", "granite", M["m4"][m4k[0]]["peak_footprint_gib"], "M4"),
                            ("LFM2.5 2.6B QAD Q4_0", "lfm25", M["m4"][m4k[1]]["peak_footprint_gib"], "M4"),
                            ("MiniCPM5 2B Q4_K_M", "minicpm5", M["m4"][m4k[2]]["peak_footprint_gib"], "M4"),
                            ("Qwen3-8B Q4_K_M", "qwen3", M["rtx"][rtxk[5]]["peak_footprint_gib"], "RTX")]:
    w = SIZE[fam] * GIB; kv = kv_gib(fam, 16384)
    decomp.append({"label": lab, "family": fam, "device": dev, "weights_gib": w, "kv16k_gib": kv,
                   "rest_gib": meas - w - kv, "measured_gib": meas, "arch": ARCH[fam][3]})
M["notes"]["footprint_decomposition"] = decomp
fig, ax = plt.subplots(figsize=(10, 3.8))
for i, d in enumerate(decomp):
    ax.barh(i, d["weights_gib"], color=MODEL_COLOR[d["family"]], height=.6, edgecolor=SURF, lw=2)
    ax.barh(i, d["kv16k_gib"], left=d["weights_gib"], color=MODEL_COLOR[d["family"]], alpha=.45, height=.6, edgecolor=SURF, lw=2)
    ax.barh(i, max(d["rest_gib"], 0), left=d["weights_gib"] + d["kv16k_gib"], color=GRID, height=.6, edgecolor=SURF, lw=2)
    ax.text(d["measured_gib"], i, f'  measured {d["measured_gib"]:.2f} ({d["device"]}) = W {d["weights_gib"]:.2f} + KV {d["kv16k_gib"]:.2f} + {d["rest_gib"]:.2f}', va="center", fontsize=8.5)
ax.set_yticks(range(len(decomp)), [f'{d["label"]}\n{d["arch"]}' for d in decomp], fontsize=8.5); ax.invert_yaxis(); ax.set_xlim(0, 11.5)
ax.set_xlabel("GiB"); ax.set_title("Where the memory goes at 16K context: weights + KV cache + runtime"); ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], color=INK2, lw=8, label="weights (GGUF file)"), Line2D([], [], color=INK2, alpha=.45, lw=8, label="f16 KV cache @16K (computed)"),
                   Line2D([], [], color=GRID, lw=8, label="runtime / compute buffers (remainder)")], fontsize=8, loc="lower right")
save(fig, "30_footprint_decomposition", "KV = 2 × attention layers × KV heads × head_dim × 16384 × 2 B (from GGUF metadata). Remainder = measured − weights − KV ≈ 0.18 GiB on M4.")
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ctxs = [2048, 4096, 8192, 16384, 32768, 65536, 131072]
for fam, lab in [("granite", "Granite 4.2 3B"), ("lfm25", "LFM2.5 2.6B (hybrid)"), ("minicpm5", "MiniCPM5 2B"), ("qwen3", "Qwen3-8B")]:
    ax.plot(ctxs, [SIZE[fam] * GIB + kv_gib(fam, c) for c in ctxs], color=MODEL_COLOR[fam], marker="o", ms=5, label=lab)
ax.axvline(16384, color=INK2, ls=":", lw=1); ax.text(16384, .5, " our setting (16K)", fontsize=8.5, color=INK2)
ax.set_xscale("log", base=2); ax.set_xticks(ctxs, [f"{c//1024}K" for c in ctxs]); ax.set_ylabel("Weights + f16 KV (GiB), computed")
ax.set_xlabel("Context length"); ax.legend(fontsize=8.5); ax.set_title("Attention-light hybrids keep memory flat as context grows")
save(fig, "31_memory_vs_context", "Computed, not measured: Q4 weight bytes + f16 KV for each context. Excludes runtime buffers (~0.2 GiB) and recurrent/conv state (KB-scale).")

json.dump(M, open(os.path.join(DATA, "metrics.json"), "w"), indent=1, default=float)
json.dump(CAPTIONS, open(os.path.join(DATA, "captions.json"), "w"), indent=1, ensure_ascii=False)
print(f"{len(CAPTIONS)} charts -> {OUT}")
