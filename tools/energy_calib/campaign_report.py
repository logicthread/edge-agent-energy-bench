#!/usr/bin/env python3
"""Aggregate an energy campaign into tables (report.md) and charts (figs/*.png).

usage: .venv/bin/python tools/energy_calib/campaign_report.py results/2026-10-15_ac_campaign

Inputs (whatever exists so far; missing phases are skipped, not invented):
  <dir>/A1_cool_bench_*, C1_hot_bench_*     run_calib.sh outputs (parsed with analyze.py)
  <dir>/A2_cool_tasks, C2_hot_tasks          harness attempts.jsonl + per-model energy traces
  <dir>/B_soak                               sustained-load chunks + trace
  results/2026-10-15_energy_calib_battery*   earlier on-battery runs, for the calibration comparison

Task energy: each trace sample's power is integrated over the part of its interval [epoch-dt, epoch]
that overlaps the attempt's [t_start_epoch, t_end_epoch]. PSTR samples are shifted by the trace's estimated lag. Δ = minus the 8 s idle
baseline recorded at the start of the same trace. Energy covers the whole machine-side task:
prefill + decode + tool execution + harness overhead (not the model load).
"""
import glob, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAN = float("nan")
# fixed entity -> color/marker mapping (validated: blue, orange, aqua, violet; all-pairs PASS, light surface)
MODEL = {
    "LFM2.5-2.6B-QAD-Q4_0": ("LFM2.5-2.6B", "#2a78d6", "o", "lfm2.5-2.6b-qad-q4_0"),
    "granite-4.0-h-micro-Q4_0": ("Granite-4.0-H-Micro", "#eb6834", "s", "granite-4.0-h-micro-q4_0"),
    "Qwen3.5-4B-Q4_K_M": ("Qwen3.5-4B", "#1baf7a", "^", "qwen3.5-4b-q4_k_m"),
    "gemma-4-E2B_q4_0-it": ("Gemma 4 E2B", "#4a3aa7", "D", "gemma-4-e2b-it-qat-q4_0"),
}
BY_ID = {v[3]: k for k, v in MODEL.items()}
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SEG = {"DRAM": "#2a78d6", "DCS+AMCC": "#86b6ef", "GPU": "#eb6834", "CPU+other": "#c3c2b7"}


def style(ax, title, xl, yl):
    ax.set_facecolor(SURF)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xl, color=INK2, fontsize=9)
    ax.set_ylabel(yl, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def fig(w=7.5, h=4.6, n=1, sharex=False):
    f, ax = plt.subplots(n, 1, figsize=(w, h), sharex=sharex, facecolor=SURF)
    return f, ax


def save(f, d, name, figs):
    os.makedirs(os.path.join(d, "figs"), exist_ok=True)
    p = os.path.join(d, "figs", name)
    f.tight_layout()
    f.savefig(p, dpi=160, facecolor=SURF)
    plt.close(f)
    figs.append(name)


def cond_legend(ax, extra=()):
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker=MODEL[m][2], color=MODEL[m][1], linestyle="", markersize=7, label=MODEL[m][0]) for m in MODEL]
    hs += [Line2D([], [], marker="o", color=INK2, linestyle="", markersize=7, label="cool (filled)"),
           Line2D([], [], marker="o", color=INK2, markerfacecolor="none", linestyle="", markersize=7, label="hot (hollow)")]
    hs += list(extra)
    ax.legend(handles=hs, fontsize=7.5, frameon=False, loc="best")


def mstyle(m, hot):
    _, c, mk, _ = MODEL[m]
    return dict(marker=mk, color=c, markerfacecolor="none" if hot else c, markeredgecolor=c, markeredgewidth=1.5,
                markersize=8, linestyle="")


def direct_labels(ax, pts, log=False):
    """pts: list of (model, x, y). Label each model once at the centre of its points
    (geometric centre on log axes), nudged off the markers."""
    by = {}
    for m, x, y in pts:
        if not (math.isnan(x) or math.isnan(y)) and (not log or (x > 0 and y > 0)):
            by.setdefault(m, []).append((x, y))
    for m, v in by.items():
        if log:
            x = math.exp(sum(math.log(a) for a, _ in v) / len(v)); y = math.exp(sum(math.log(b) for _, b in v) / len(v))
        else:
            x = sum(a for a, _ in v) / len(v); y = sum(b for _, b in v) / len(v)
        xmax = max(a for a, _ in v)  # label to the right of the model's right-most point, at its centre height
        ax.annotate(MODEL[m][0], (xmax, y), textcoords="offset points", xytext=(10, 0), ha="left", va="center", fontsize=7.5, color=INK,
                    bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec="none", alpha=0.85))


def headroom(ax, frac=0.12):
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + (hi - lo) * frac)
    lo, hi = ax.get_xlim(); ax.set_xlim(lo, hi + (hi - lo) * 0.08)


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return NAN, NAN
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def sem(xs):
    if len(xs) < 2:
        return NAN
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


DISP_ON_W = 0.05  # IOReport DISP channel: ~0.11-0.13 W with the display on, ~0.01-0.02 W with it off


def display_floors(d):
    """Idle PSTR floors by display state, from the 8 s idle phase of every COOL trace in the campaign.
    The display toggled on/off during the unattended campaign (caffeinate didn't hold it), costing ~1 W of
    backlight; subtracting the floor that matches each sample's display state removes the display from all numbers."""
    on, off = [], []
    for f in glob.glob(os.path.join(d, "A[0-9]*", "*_energy.txt")):
        js = A.load_json_lines(f, "JSON")
        if not js or js[0]["phase"] != "idle" or js[0]["pstr_avg_w"] is None:
            continue
        i = js[0]
        (on if i["joules"].get("DISP", 0) / i["secs"] > DISP_ON_W else off).append(i["pstr_avg_w"])
    med = lambda v: sorted(v)[len(v) // 2] if v else NAN  # noqa: E731
    return med(on), med(off), len(on), len(off)


def floor_of(sample, P0):
    return P0[0] if sample.get("DISP", 0) > DISP_ON_W else P0[1]


def soak_chunks(d, P0, lag=2.7):
    """Per sustained-load decode chunk: (ms/token, mJ/token above P0), PSTR averaged over the chunk (lag-shifted)."""
    pts = []
    for base in ("soak1_lfm_tg", "soak3_lfm_tg"):
        tp, jp = os.path.join(d, "B_soak", base + "_energy.txt"), os.path.join(d, "B_soak", base + ".jsonl")
        if not (os.path.exists(tp) and os.path.exists(jp)):
            continue
        ts = [s for s in A.load_json_lines(tp, "TS") if "_epoch" in s and s["_pstr"] is not None]
        for c in (json.loads(l) for l in open(jp)):
            if "avg_ts" not in c:
                continue
            p = [s["_pstr"] - floor_of(s, P0) for s in ts if c["t_start_epoch"] + lag + 1 <= s["_epoch"] <= c["t_end_epoch"] + lag]
            if p:
                pts.append((1e3 / c["avg_ts"], 1e3 * (sum(p) / len(p)) / c["avg_ts"]))
    return pts


# ---------------------------------------------------------------- bench
def bench_rows(d):
    out = []
    last_cal = None
    folders = sorted(glob.glob(os.path.join(d, "A1_cool_bench_*")) + glob.glob(os.path.join(d, "A3_cool_permodel_*"))
                     + glob.glob(os.path.join(d, "C1_hot_bench_*")))
    for folder in folders:
        has_cal = os.path.exists(os.path.join(folder, "calib.txt"))
        if not has_cal and last_cal is None:
            continue
        try:
            # per-model runs have no calibration phase: reuse the latest cool calibration's constants
            cal = A.calib(folder, [])[0] if has_cal else last_cal
            if has_cal and "cool" in folder:
                last_cal = cal
            rows = A.models(folder, cal, [])
        except Exception as e:  # noqa: BLE001
            print(f"skip {folder}: {e!r}")
            continue
        hot = "hot" in os.path.basename(folder)
        if not has_cal:
            for r in rows:
                r.update(run=os.path.basename(folder), hot=hot)
            out += [r for r in rows if "err" not in r]
            continue
        for r in rows:
            if "err" in r:
                continue
            r.update(run=os.path.basename(folder), hot=hot)
            out.append(r)
        out.append({"kind": "_cal", "run": os.path.basename(folder), "hot": hot, **{k: v for k, v in cal.items() if k != "chans"}})
    for folder in sorted(glob.glob(os.path.join(os.path.dirname(d), "2026-10-15_energy_calib_battery*"))):
        if "FAILED" in folder:
            continue
        cal, _ = A.calib(folder, [])
        out.append({"kind": "_cal", "run": "battery " + ("run2" if "run2" in folder else "run1"), "hot": False,
                    **{k: v for k, v in cal.items() if k != "chans"}})
    return out


# ---------------------------------------------------------------- tasks
def load_trace(path, chans):
    ts = A.load_json_lines(path, "TS")
    js = A.load_json_lines(path, "JSON")
    idle = next((j for j in js if j["phase"] == "idle"), None)
    if not ts or idle is None or "_epoch" not in ts[0]:
        return None
    idleW = {k: v / idle["secs"] for k, v in idle["joules"].items()}
    idle_sum = sum(idleW.get(c, 0) for c in chans)
    idle_pstr = idle["pstr_avg_w"] if idle["pstr_avg_w"] is not None else NAN
    try:
        lag = A.trace(path, chans)["lag_s"]
    except Exception:  # noqa: BLE001
        lag = 2.7
    for s in ts:
        s["_sum"] = sum(s.get(c, 0) for c in chans)
    # fill gaps left by trace lines that couldn't be rebuilt: synthetic sample = mean of the two neighbours
    filled = []
    for a, b in zip(ts, ts[1:]):
        filled.append(a)
        gap = (b["_epoch"] - b["_dt"]) - a["_epoch"]
        if gap > 0.05:
            f = {k: (a[k] + b[k]) / 2 for k in a if isinstance(a.get(k), (int, float)) and isinstance(b.get(k), (int, float))}
            f.update(_epoch=b["_epoch"] - b["_dt"], _dt=gap, _filled=True)
            f["_pstr"] = a["_pstr"] if a["_pstr"] is not None else b["_pstr"]
            filled.append(f)
    filled.append(ts[-1])
    ts = filled
    disp_on = idleW.get("DISP", 0) > 0.05  # display pipeline power at idle: ~0.11 W on, ~0.01 W off
    return {"disp_on": disp_on, "ts": ts, "n_filled": sum(1 for s in ts if s.get("_filled")), "idle_sum": idle_sum, "idle_pstr": idle_pstr, "idleW": idleW, "lag": lag}


def integrate(tr, t0, t1, chans, P0):
    E = {c: 0.0 for c in chans}
    Esum = Ep = dur = 0.0
    tmax, therm, dsp = [], [], []
    Ef = 0.0
    def overlap(s, a, b):  # seconds of sample interval [epoch-dt, epoch] inside [a, b]
        return max(0.0, min(s["_epoch"], b) - max(s["_epoch"] - s["_dt"], a))
    for s in tr["ts"]:
        o = overlap(s, t0, t1)
        if o > 0:
            Esum += s["_sum"] * o; dur += o
            for c in chans:
                E[c] += s.get(c, 0) * o
            if s.get("_tmax") is not None:
                tmax.append(s["_tmax"])
            therm.append(s.get("_therm", 0))
        # PSTR is an instantaneous ~1 Hz reading that lags by tr["lag"]: hold it over its sample interval
        op = overlap(s, t0 + tr["lag"], t1 + tr["lag"])
        if op > 0 and s["_pstr"] is not None:
            Ep += s["_pstr"] * op
            Ef += floor_of(s, P0) * op
            dsp.append(s.get("DISP", 0) > DISP_ON_W)
    if dur == 0:
        return None
    span = t1 - t0
    return {"cE_pstr": Ep - Ef, "disp_frac": sum(dsp) / len(dsp) if dsp else NAN, "span": span, "E_io": Esum, "dE_io": Esum - tr["idle_sum"] * dur, "E_pstr": Ep, "dE_pstr": Ep - tr["idle_pstr"] * span,
            "dE_dram": E.get("DRAM", 0) - tr["idleW"].get("DRAM", 0) * dur,
            "dE_gpu": E.get("GPU", 0) - tr["idleW"].get("GPU", 0) * dur,
            "tmax": sum(tmax) / len(tmax) if tmax else NAN, "cover_s": dur,
            "therm_frac": sum(t >= 1 for t in therm) / len(therm) if therm else NAN}


def task_rows(d, chans, P0):
    out = []
    for cond, sub in (("cool", "A2_cool_tasks"), ("hot", "C2_hot_tasks")):
        ap = os.path.join(d, sub, "attempts.jsonl")
        if not os.path.exists(ap):
            continue
        traces = {}
        for line in open(ap):
            r = json.loads(line)
            if "t_start_epoch" not in r:
                continue
            base = BY_ID.get(r["model_id"])
            key = (base, r["repeat"])
            if key not in traces:
                p = os.path.join(d, sub, f"{base}_tasks_r{r['repeat']}_energy.txt")
                traces[key] = load_trace(p, chans) if os.path.exists(p) else None
            tr = traces[key]
            if tr is None:
                continue
            e = integrate(tr, r["t_start_epoch"], r["t_end_epoch"], chans, P0)
            if e is None:
                continue
            out.append({"idle_pstr": tr["idle_pstr"], "cond": cond, "hot": cond == "hot", "model": base, "task": r["task_id"], "difficulty": r["difficulty"],
                        "repeat": r["repeat"], "success": bool(r["success"]), "failure": r["failure"], "wall_s": r["wall_s"],
                        "ctoks": r["completion_tokens"], "ptoks": r["prompt_tokens"], "steps": r["steps"], **e})
    return out


# ---------------------------------------------------------------- main
def main():
    d = os.path.abspath(sys.argv[1])
    md, figs = [f"# Energy campaign report: {os.path.basename(d)}\n",
                "Generated by `tools/energy_calib/campaign_report.py`. Every number below comes from a logged run in this folder. "
                "Phases that haven't run yet are absent. Δ = idle-subtracted. PSTR = SMC system-total power (headline, D-054 pending). "
                "IOReport Σ = sum of non-overlapping SoC energy-model channels.\n"], []
    br = bench_rows(d)
    cals = [r for r in br if r.get("kind") == "_cal"]
    rows = [r for r in br if r.get("kind") != "_cal"]
    # Common energy floor: median idle PSTR over cool bench traces (8 s idle before each command). Subtracting ONE floor
    # (instead of each trace's own idle) keeps the extra leakage of a hot chip in the hot numbers, while still removing
    # the display/system floor. Columns "c..." use it; "Δ" = own-idle; "raw" = no subtraction.
    p_on, p_off, n_on, n_off = display_floors(d)
    P0 = (p_on, p_off)
    for r in rows:
        tp = os.path.join(d, r["run"], f"{r['m']}_{r['kind']}_energy.txt")
        dv = sorted(x.get("DISP", 0) for x in A.load_json_lines(tp, "TS")) if os.path.exists(tp) else [0]
        r["disp_on"] = dv[len(dv) // 2] > DISP_ON_W
        r["cJ_pstr"] = r["J_pstr"] - (p_on if r["disp_on"] else p_off) / r["tps"]
    md.append(f"**Energy floors (cPSTR):** display on P0_on = {p_on:.2f} W (n={n_on} cool idle phases), display off P0_off = {p_off:.2f} W "
              f"(n={n_off}); backlight ≈ {p_on - p_off:.2f} W. "
              + ("The display toggled on/off during the unattended run despite caffeinate, so " if p_on - p_off > 0.1 else
                 "The display state makes no measurable difference here (backlight off / brightness 0); the rule is kept for consistency: ")
              + "every trace sample subtracts the floor matching its own display state (IOReport DISP > 0.05 W = on). cPSTR = system energy "
              "above the cool-idle floor, display removed, hot-chip leakage kept. Tables also give raw PSTR and own-idle Δ.\n")

    # --- calibration repeatability
    if cals:
        md.append("## Calibration constants per run\n")
        md.append("| run | DRAM pJ/B | DRAM+DCS+AMCC pJ/B | PSTR pJ/B | GPU pJ/FLOP | read GB/s | C1 | C2 | C3 | C4 | C5a | C5b |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in cals:
            ck = c["checks"]
            md.append(f"| {c['run']} | {c['dram_pj_b']:.2f} | {c['mem_pj_b']:.2f} | {c['pstr_pj_b']:.1f} | {c['gpu_pj_flop']:.3f} | {c['bw_gbs']:.1f} | "
                      + " | ".join(A.pf(ck[k]) for k in ("C1", "C2", "C3", "C4", "C5a", "C5b")) + " |")
        md.append("")
        f, ax = fig(7.5, 3.6)
        xs = list(range(len(cals)))
        ax.plot(xs, [c["dram_pj_b"] for c in cals], marker="o", color="#2a78d6", linestyle="", markersize=8, label="DRAM channel")
        ax.plot(xs, [c["mem_pj_b"] for c in cals], marker="s", color="#86b6ef", linestyle="", markersize=8, label="DRAM+DCS+AMCC")
        ax.plot(xs, [c["pstr_pj_b"] for c in cals], marker="^", color="#eb6834", linestyle="", markersize=8, label="system (PSTR)")
        ax.set_xticks(xs, [c["run"].replace("_", " ") for c in cals], rotation=25, ha="right")
        ax.set_ylim(0, None)
        style(ax, "Energy to move one byte from DRAM, per calibration run", "", "pJ per byte (idle-subtracted)")
        ax.legend(fontsize=8, frameon=False)
        save(f, d, "calib_pj_per_byte_runs.png", figs)

    # --- decode / prefill tables
    if rows:
        for kind, title in (("tg", "Decode tg256"), ("pp", "Prefill pp512"), ("pp2048", "Prefill pp2048")):
            rs = [r for r in rows if r["kind"] == kind]
            if not rs:
                continue
            md.append(f"## {title}: per run\n")
            md.append("| run | model | tok/s | ms/tok | mJ/tok PSTR raw | mJ/tok cPSTR | ΔmJ/tok PSTR (own idle) | ΔmJ/tok IOReport Σ | ΔmJ/tok DRAM | DRAM share | GPU share | W PSTR | W GPU | mean Tmax °C | max thermal state |")
            md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for r in rs:
                md.append(f"| {r['run']} | {MODEL[r['m']][0]} | {r['tps']:.1f} | {1e3/r['tps']:.2f} | {1e3*r['J_pstr']:.1f} | {1e3*r['cJ_pstr']:.1f} | {1e3*r['dJ_pstr']:.1f} | {1e3*r['dJ_sum']:.1f} | "
                          f"{1e3*r['dJ_dram']:.1f} | {100*r['dram_share']:.0f}% | {100*r['gpu_share']:.0f}% | {r['W_pstr']:.1f} | {r['W_gpu']:.1f} | {r['tmax']:.1f} | {r['therm']} |")
            md.append("")

        # decode: energy vs latency per token
        f, ax = fig()
        tg = [r for r in rows if r["kind"] == "tg"]
        for r in tg:
            ax.plot(1e3 / r["tps"], 1e3 * r["cJ_pstr"], **mstyle(r["m"], r["hot"]))
        soak_pts = soak_chunks(d, P0)
        for x_, y_ in soak_pts:
            ax.plot(x_, y_, marker="o", color=MODEL["LFM2.5-2.6B-QAD-Q4_0"][1], markerfacecolor="none", markersize=4, alpha=0.45, linestyle="")
        if soak_pts:
            ax.annotate("LFM2.5 sustained soak\n(throttled, per 5-rep chunk)", (sum(a for a, _ in soak_pts) / len(soak_pts), min(b for _, b in soak_pts)),
                        textcoords="offset points", xytext=(0, -26), ha="center", fontsize=7, color=INK2)
        style(ax, "Decode: energy per token vs. latency per token", "latency (ms per token)", "energy (mJ per token above cool-idle floor, cPSTR)")
        ax.set_ylim(0, None); ax.set_xlim(0, None); headroom(ax)
        direct_labels(ax, [(r["m"], 1e3 / r["tps"], 1e3 * r["cJ_pstr"]) for r in tg])
        cond_legend(ax)
        save(f, d, "decode_energy_vs_latency.png", figs)

        # decode: stacked IOReport breakdown, mean over runs, cool vs hot, PSTR marker
        f, ax = fig(8.5, 4.6)
        labels, x = [], 0
        for m in MODEL:
            for hot in (False, True):
                rs = [r for r in rows if r["kind"] == "tg" and r["m"] == m and r["hot"] == hot]
                if not rs:
                    continue
                mean = lambda k: sum(r[k] for r in rs) / len(rs)  # noqa: E731
                dram, mem, gpu, tot = mean("dJ_dram"), mean("dJ_mem"), mean("dJ_gpu"), mean("dJ_sum")
                segs = [("DRAM", dram), ("DCS+AMCC", mem - dram), ("GPU", gpu), ("CPU+other", tot - mem - gpu)]
                b = 0
                for name, v in segs:
                    ax.bar(x, 1e3 * v, bottom=1e3 * b, width=0.7, color=SEG[name], edgecolor=SURF, linewidth=2,
                           label=name if x == 0 else None)
                    b += v
                ax.plot(x, 1e3 * mean("dJ_pstr"), marker="_", color=INK, markersize=22, markeredgewidth=2,
                        label="system ΔPSTR (own idle)" if x == 0 else None, linestyle="")
                labels.append((x, f"{'hot' if hot else 'cool'}\nn={len(rs)}"))
                x += 1
            gx = [a for a, _ in labels[-2:]]
            ax.annotate(MODEL[m][0], (sum(gx) / len(gx), 0), xycoords=("data", "axes fraction"), textcoords="offset points",
                        xytext=(0, -36), ha="center", fontsize=8.5, color=INK, annotation_clip=False)
            x += 0.5
        ax.set_xticks([a for a, _ in labels], [b for _, b in labels], fontsize=7)
        style(ax, "Decode energy per token, split by SoC channel", "", "mJ per token (idle-subtracted)")
        ax.legend(fontsize=8, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.24))
        f.subplots_adjust(bottom=0.28)
        save(f, d, "decode_j_per_token_breakdown.png", figs)

        # prefill: J/token pp512 vs pp2048
        f, ax = fig()
        for r in [r for r in rows if r["kind"] in ("pp", "pp2048")]:
            st = mstyle(r["m"], r["hot"])
            ax.plot(r["ntok"], 1e3 * r["cJ_pstr"], **st)
        ax.set_xscale("log", base=2)
        ax.set_xticks([512, 2048], ["512", "2048"])
        style(ax, "Prefill energy per prompt token vs. prompt length", "prompt tokens (log2)", "mJ per token (cPSTR)")
        ax.set_ylim(0, None); headroom(ax)
        direct_labels(ax, [(r["m"], 2048, 1e3 * r["cJ_pstr"]) for r in rows if r["kind"] == "pp2048"])
        cond_legend(ax)
        save(f, d, "prefill_j_per_token.png", figs)

    # --- sustained soak
    sd = os.path.join(d, "B_soak")
    soak_files = [("soak1_lfm_tg", "LFM2.5 decode"), ("soak2_qwen_pp", "Qwen3.5 prefill heater"), ("soak3_lfm_tg", "LFM2.5 decode")]
    segs = []
    t_base = None
    for base, label in soak_files:
        tp = os.path.join(sd, base + "_energy.txt")
        jp = os.path.join(sd, base + ".jsonl")
        if not os.path.exists(tp):
            continue
        ts = [s for s in A.load_json_lines(tp, "TS") if "_epoch" in s]
        ch = [json.loads(l) for l in open(jp)] if os.path.exists(jp) else []
        if ts:
            t_base = t_base or ts[0]["_epoch"]
            segs.append((label, base, ts, ch))
    if segs:
        f, axs = fig(8.5, 7.5, n=3, sharex=True)
        md.append("## Sustained load (thermal soak)\n")
        md.append("| segment | chunks | first-3 tok/s | last-3 tok/s | change | mean PSTR W | max Tmax °C | max thermal state |")
        md.append("|---|---|---|---|---|---|---|---|")
        for label, base, ts, ch in segs:
            col = "#2a78d6" if "lfm" in base else "#1baf7a"
            ok = [c for c in ch if "avg_ts" in c]
            if ok:
                xs = [((c["t_start_epoch"] + c["t_end_epoch"]) / 2 - t_base) / 60 for c in ok]
                axs[0].plot(xs, [c["avg_ts"] for c in ok], color=col, linewidth=2, marker="o", markersize=3, label=label)
            xs = [(s["_epoch"] - t_base) / 60 for s in ts]
            axs[1].plot(xs, [s["_pstr"] if s["_pstr"] is not None else NAN for s in ts], color=col, linewidth=1)
            axs[2].plot(xs, [s.get("_tmax") if s.get("_tmax") is not None else NAN for s in ts], color=col, linewidth=1)
            th = max(s.get("_therm", 0) for s in ts)
            p = [s["_pstr"] for s in ts if s["_pstr"] is not None]
            tm = [s["_tmax"] for s in ts if s.get("_tmax") is not None]
            if ok:
                a, b = sum(c["avg_ts"] for c in ok[:3]) / min(3, len(ok)), sum(c["avg_ts"] for c in ok[-3:]) / min(3, len(ok))
                md.append(f"| {label} ({base}) | {len(ok)} | {a:.2f} | {b:.2f} | {100*(b/a-1):+.1f}% | {sum(p)/len(p):.2f} | {max(tm):.1f} | {th} |")
        style(axs[0], "Sustained load on the fanless Air: throughput, power, temperature", "", "tok/s (per chunk)")
        style(axs[1], "", "", "system power PSTR (W)")
        style(axs[2], "", "minutes since soak start", "max GPU/SoC temp (°C)")
        axs[0].legend(fontsize=8, frameon=False)
        save(f, d, "sustained_soak_timeline.png", figs)
        md.append("")

    # --- tasks
    chans = None
    for folder in glob.glob(os.path.join(d, "A1_cool_bench_*")):
        if os.path.exists(os.path.join(folder, "calib.txt")):
            ph = A.load_json_lines(os.path.join(folder, "calib.txt"), "JSON")
            chans = A.nonoverlap(ph[0]["joules"].keys())
            break
    tr = task_rows(d, chans, P0) if chans else []

    if tr:
        md.append("## Agent tasks: energy per task, energy per success\n")
        rep = {os.path.basename(k): v for k, v in A.REPAIRS.items() if "_tasks_" in k}
        md.append(f"Trace integrity: TS lines rebuilt/dropped per trace (harness output spliced into the trace; see analyze.load_json_lines): {rep}. "
                  "Gaps left by dropped lines are filled with the mean of the neighbouring samples.\n")
        md.append("Per (model, condition), over all attempts that have energy. J/success = total ΔE / number of successes "
                  "(the headline metric). Latency = wall time per task attempt.\n")
        md.append("| model | cond | attempts | success | mean J/task cPSTR | mean J/task raw PSTR | mean ΔJ/task PSTR (own idle) | mean ΔJ/task IOReport Σ | J/success cPSTR | mean latency s | J per output token (cPSTR) | mean Tmax °C | time in thermal state ≥1 | success 95% CI |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        agg = []
        for m in MODEL:
            for cond in ("cool", "hot"):
                rs = [r for r in tr if r["model"] == m and r["cond"] == cond]
                if not rs:
                    continue
                n, s = len(rs), sum(r["success"] for r in rs)
                Ep = sum(r["cE_pstr"] for r in rs)
                a = {"m": m, "cond": cond, "n": n, "succ": s, "rate": s / n, "mJ": Ep / n, "mJio": sum(r["dE_io"] for r in rs) / n,
                     "Jsucc": Ep / s if s else NAN, "lat": sum(r["wall_s"] for r in rs) / n,
                     "Jtok": Ep / max(1, sum(r["ctoks"] for r in rs)),
                     "ci": wilson(s, n), "therm": sum(r["therm_frac"] for r in rs) / n, "mJ_sem": sem([r["cE_pstr"] for r in rs]),
                     "mJraw": sum(r["E_pstr"] for r in rs) / n, "mJd": sum(r["dE_pstr"] for r in rs) / n,
                     "tmax": sum(r["tmax"] for r in rs if not math.isnan(r["tmax"])) / max(1, sum(not math.isnan(r["tmax"]) for r in rs))}
                agg.append(a)
                js = f"{a['Jsucc']:.1f}" if s else "—"
                md.append(f"| {MODEL[m][0]} | {cond} | {n} | {s}/{n} ({100*a['rate']:.0f}%) | {a['mJ']:.1f} | {a['mJraw']:.1f} | {a['mJd']:.1f} | {a['mJio']:.1f} | "
                          f"{js} | {a['lat']:.1f} | {1e3*a['Jtok']:.1f} mJ | {a['tmax']:.1f} | {100*a['therm']:.0f}% | {100*a['ci'][0]:.0f}–{100*a['ci'][1]:.0f}% |")
        md.append("")
        md.append("### Per attempt\n")
        md.append("| cond | model | task | rep | display on (time %) | success | wall s | E cPSTR J | E raw PSTR J | ΔE PSTR J (own idle) | ΔE IOReport J | out tokens | steps | Tmax °C |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in tr:
            md.append(f"| {r['cond']} | {MODEL[r['model']][0]} | {r['task']} | {r['repeat']} | {100*r['disp_frac']:.0f}% | {'PASS' if r['success'] else 'FAIL'} | "
                      f"{r['wall_s']:.1f} | {r['cE_pstr']:.1f} | {r['E_pstr']:.1f} | {r['dE_pstr']:.1f} | {r['dE_io']:.1f} | {r['ctoks']} | {r['steps']} | {r['tmax']:.1f} |")
        md.append("")

        # energy vs latency per attempt
        f, ax = fig()
        for r in tr:
            st = mstyle(r["model"], r["hot"])
            if not r["success"]:
                st.update(markersize=5, alpha=0.55)
            ax.plot(r["wall_s"], r["cE_pstr"], **st)
        ax.set_xscale("log"); ax.set_yscale("log")
        from matplotlib.lines import Line2D
        cond_legend(ax, [Line2D([], [], marker="o", color=INK2, linestyle="", markersize=4.5, alpha=0.55, label="failed attempt (small)")])
        style(ax, "Agent tasks: energy vs. latency, per attempt", "task wall time (s, log)", "task energy (J above cool-idle floor, cPSTR, log)")
        direct_labels(ax, [(r["model"], r["wall_s"], r["cE_pstr"]) for r in tr if r["cE_pstr"] > 0], log=True)
        save(f, d, "tasks_energy_vs_latency.png", figs)

        # energy vs accuracy (success rate vs mean J/task)
        f, ax = fig()
        for a in agg:
            lo, hi = a["ci"]
            ax.errorbar(a["mJ"], 100 * a["rate"], yerr=[[100 * (a["rate"] - lo)], [100 * (hi - a["rate"])]],
                        xerr=None if math.isnan(a["mJ_sem"]) else 1.96 * a["mJ_sem"], fmt="none", ecolor=MODEL[a["m"]][1],
                        elinewidth=1, alpha=0.5, capsize=0)
            ax.plot(a["mJ"], 100 * a["rate"], **mstyle(a["m"], a["cond"] == "hot"))

        # one label per model, above its cool/hot pair (filled/hollow in the legend carries the condition)
        for i, m in enumerate(MODEL):
            ps = [a for a in agg if a["m"] == m]
            if ps:
                left = i == 0  # LFM sits left of Qwen at the same success rate: label it on its left side
                x = min(a["mJ"] for a in ps) if left else max(a["mJ"] for a in ps); y = ps[0]["rate"] * 100
                ax.annotate(MODEL[m][0], (x, y), textcoords="offset points", xytext=(-12 if left else 12, 9),
                            ha="right" if left else "left", fontsize=7.5, color=INK,
                            bbox=dict(boxstyle="round,pad=0.15", fc=SURF, ec="none", alpha=0.9))
        style(ax, "Agent tasks: success rate vs. mean energy per task", "mean energy per task attempt (J, cPSTR); bars ±1.96 SEM across the 10 tasks (task mix, not noise)",
              "success rate (%); bars Wilson 95% CI")
        ax.set_ylim(0, 105); ax.set_xlim(0, None)
        cond_legend(ax)
        save(f, d, "tasks_accuracy_vs_energy.png", figs)

        # J per success (headline) bars
        f, ax = fig()
        x, ticks = 0, []
        for m in MODEL:
            for cond in ("cool", "hot"):
                a = next((a for a in agg if a["m"] == m and a["cond"] == cond), None)
                if not a:
                    continue
                col = MODEL[m][1]
                ax.bar(x, a["Jsucc"] if a["succ"] else 0, width=0.7, color=col if cond == "cool" else SURF, edgecolor=col,
                       linewidth=2, hatch=None if cond == "cool" else "//")
                ax.annotate(f"{a['Jsucc']:.0f} J" if a["succ"] else "no success", (x, a["Jsucc"] if a["succ"] else 0),
                            textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7, color=INK2)
                ticks.append((x, f"{cond}\n{a['succ']}/{a['n']}"))
                x += 1
            gx = [t for t, _ in ticks[-2:]]
            ax.annotate(MODEL[m][0], (sum(gx) / len(gx), 0), xycoords=("data", "axes fraction"), textcoords="offset points",
                        xytext=(0, -36), ha="center", fontsize=8.5, color=INK, annotation_clip=False)
            x += 0.5
        ax.set_xticks([a for a, _ in ticks], [b for _, b in ticks], fontsize=7.5)
        style(ax, "Energy per successful task (headline metric): cool vs. heat-soaked", "", "J per success (cPSTR)")
        f.subplots_adjust(bottom=0.2)
        save(f, d, "tasks_j_per_success.png", figs)

        # energy per task heatmap (model x task), cool, mean over repeats
        tasks = sorted({r["task"] for r in tr})
        for cond in ("cool", "hot"):
            grid, succ = [], []
            ms = [m for m in MODEL if any(r["model"] == m and r["cond"] == cond for r in tr)]
            if not ms:
                continue
            for m in ms:
                row, srow = [], []
                for t in tasks:
                    rs = [r for r in tr if r["model"] == m and r["task"] == t and r["cond"] == cond]
                    row.append(sum(r["cE_pstr"] for r in rs) / len(rs) if rs else NAN)
                    srow.append(f"{sum(r['success'] for r in rs)}/{len(rs)}" if rs else "")
                grid.append(row); succ.append(srow)
            f, ax = fig(9.5, 0.6 * len(ms) + 2.2)
            from matplotlib.colors import LinearSegmentedColormap
            cm = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
            im = ax.imshow(grid, aspect="auto", cmap=cm)
            for i in range(len(ms)):
                for j in range(len(tasks)):
                    v = grid[i][j]
                    if not math.isnan(v):
                        frac = im.norm(v)  # position on the colormap: dark half gets white text
                        ax.text(j, i, f"{v:.0f} J\n{succ[i][j]}", ha="center", va="center", fontsize=6.5,
                                color="#ffffff" if frac > 0.5 else INK)
            ax.set_yticks(range(len(ms)), [MODEL[m][0] for m in ms], fontsize=8)
            ax.set_xticks(range(len(tasks)), [t.split("_")[0] for t in tasks], fontsize=8)
            ax.set_title(f"Energy per task ({cond}), mean J cPSTR; cell = J and successes/attempts", loc="left", fontsize=10, color=INK, fontweight="bold")
            f.colorbar(im, ax=ax, label="J per task attempt").outline.set_visible(False)
            save(f, d, f"tasks_energy_heatmap_{cond}.png", figs)

        # paired hot/cool ratios: same model, task, repeat -> identical tokens (temp 0), only the thermal state differs
        pairs = []
        for r in tr:
            if r["cond"] != "cool":
                continue
            h = next((x for x in tr if x["cond"] == "hot" and x["model"] == r["model"] and x["task"] == r["task"] and x["repeat"] == r["repeat"]), None)
            if h and r["cE_pstr"] > 0:
                pairs.append((r, h))
        if pairs:
            f, ax = fig()
            for c, h in pairs:
                st = mstyle(c["model"], False)
                st.update(markersize=7, alpha=0.85)
                ax.plot(h["wall_s"] / c["wall_s"], h["cE_pstr"] / c["cE_pstr"], **st)
            ax.axhline(1, color=INK2, linewidth=0.8); ax.axvline(1, color=INK2, linewidth=0.8)
            style(ax, "Heat-soaked vs. cool, same task and same tokens: energy and latency ratios",
                  "latency ratio hot / cool", "energy ratio hot / cool (cPSTR)")
            ax.annotate("right of 1 and below 1:\nslower but cheaper", (0.98, 0.96), xycoords="axes fraction", ha="right", va="top", fontsize=8, color=INK2)
            from matplotlib.lines import Line2D
            ax.legend(handles=[Line2D([], [], marker=MODEL[m][2], color=MODEL[m][1], linestyle="", markersize=7, label=MODEL[m][0]) for m in MODEL],
                      fontsize=7.5, frameon=False, loc="lower left")
            save(f, d, "thermal_paired_ratios.png", figs)
            same = sum(c["ctoks"] == h["ctoks"] and c["success"] == h["success"] for c, h in pairs)
            md.append("## Thermal: paired cool vs. heat-soaked (same model, task, repeat)\n")
            md.append(f"{same}/{len(pairs)} pairs have identical output tokens and outcome, so differences come from the hardware state only.\n")
            md.append("| model | pairs | median energy ratio hot/cool | median latency ratio hot/cool | total energy cool → hot (J, cPSTR) |")
            md.append("|---|---|---|---|---|")
            for m in MODEL:
                ps = [(c, h) for c, h in pairs if c["model"] == m]
                if not ps:
                    continue
                er = sorted(h["cE_pstr"] / c["cE_pstr"] for c, h in ps); lr = sorted(h["wall_s"] / c["wall_s"] for c, h in ps)
                md.append(f"| {MODEL[m][0]} | {len(ps)} | {er[len(er)//2]:.2f} | {lr[len(lr)//2]:.2f} | "
                          f"{sum(c['cE_pstr'] for c, _ in ps):.0f} → {sum(h['cE_pstr'] for _, h in ps):.0f} |")
            off = [(c, h) for c, h in pairs if c["disp_frac"] < 0.05 and h["disp_frac"] < 0.05]
            md.append(f"Robustness: only pairs with the display off on both sides ({len(off)} pairs), so no display correction is involved:\n")
            md.append("| model | pairs | median energy ratio hot/cool | median latency ratio hot/cool | total energy cool → hot (J) | total ratio | total ratio, tasks with cool energy > median |")
            md.append("|---|---|---|---|---|---|---|")
            for m in MODEL:
                ps = [(c, h) for c, h in off if c["model"] == m]
                if ps:
                    er = sorted(h["cE_pstr"] / c["cE_pstr"] for c, h in ps); lr = sorted(h["wall_s"] / c["wall_s"] for c, h in ps)
                    tc, th = sum(c["cE_pstr"] for c, _ in ps), sum(h["cE_pstr"] for _, h in ps)
                    medc = sorted(c["cE_pstr"] for c, _ in ps)[len(ps) // 2]
                    big = [(c, h) for c, h in ps if c["cE_pstr"] > medc]
                    br = sum(h["cE_pstr"] for _, h in big) / sum(c["cE_pstr"] for c, _ in big) if big else NAN
                    md.append(f"| {MODEL[m][0]} | {len(ps)} | {er[len(er)//2]:.2f} | {lr[len(lr)//2]:.2f} | {tc:.0f} → {th:.0f} | {th/tc:.2f} | {br:.2f} |")
            md.append("")

        # agentic J/token vs bench decode J/token
        if rows:
            f, ax = fig()
            for a in agg:
                bt = [r for r in rows if r["kind"] == "tg" and r["m"] == a["m"] and r["hot"] == (a["cond"] == "hot")]
                if not bt:
                    continue
                b = sum(r["cJ_pstr"] for r in bt) / len(bt)
                ax.plot(1e3 * b, 1e3 * a["Jtok"], **mstyle(a["m"], a["cond"] == "hot"))
            lim = ax.get_xlim()[1]
            ax.plot([0, lim * 4], [0, lim * 4], color=INK2, linewidth=0.8)
            ax.annotate("y = x", (lim * 0.85, lim * 0.85), fontsize=7, color=INK2)
            style(ax, "Energy per generated token: agent tasks vs. pure decode", "pure decode benchmark (mJ/token, cPSTR)",
                  "agent task energy / output tokens (mJ/token)")
            ax.set_xlim(0, None); ax.set_ylim(0, None)
            cond_legend(ax)
            save(f, d, "tasks_j_per_token_vs_decode.png", figs)

    np_ = os.path.join(d, "notes.md")  # hand-written interpretation, kept across regenerations
    if os.path.exists(np_):
        md.insert(2, open(np_).read().strip() + "\n\n---\n\n# Generated tables\n")
    md.append("## Figures\n")
    md += [f"![{n}](figs/{n})" for n in figs]
    open(os.path.join(d, "report.md"), "w").write("\n".join(md) + "\n")
    print(f"report.md + {len(figs)} figs -> {d}")


if __name__ == "__main__":
    main()
