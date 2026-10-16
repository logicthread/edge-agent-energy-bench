#!/usr/bin/env python3
"""Analyze M4 energy calibration + llama.cpp energy traces (stdlib only).

usage: python3 tools/energy_calib/analyze.py results/<date>_energy_calib

Reads  calib.txt, <model>_{tg,pp}[_rerun]_energy.txt, <model>_{tg,pp}[_rerun].json
Writes summary.md in the same folder (and prints it).

Pre-registered choices (fixed before looking at the full-run data, 2026-10-15):
  - Non-overlapping IOReport set = top-level PMGR channels (no digits in name) minus the
    aggregates "CPU Energy" (~ECPU+PCPU) and "GPU Energy" (AGX-driver duplicate of GPU).
    The analysis re-checks both identities numerically.
  - C5 is evaluated twice: on SMC PSTR and on the IOReport non-overlap sum.
  - SMC PSTR lags IOReport by ~2.5 s; in traces the lag is estimated per file by
    cross-correlating PSTR against the IOReport sum (0..6 s, 0.25 s steps).
  - Decode bytes/token = GGUF file size. Prefill bytes/token = GGUF size / n_prompt
    (weights streamed once per 512-token ubatch).
"""
import json, math, os, re, sys

AGG = {"CPU Energy", "GPU Energy"}
MEM = ("DRAM", "DCS", "AMCC")  # channels that respond to DRAM traffic in the calibration
MODELS = ["LFM2.5-2.6B-QAD-Q4_0", "granite-4.0-h-micro-Q4_0", "Qwen3.5-4B-Q4_K_M", "gemma-4-E2B_q4_0-it"]
NAN = float("nan")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models")


def top(n):
    return not re.search(r"\d", n)


def nonoverlap(keys):
    return sorted(k for k in keys if top(k) and k not in AGG)


def f(x, p=2):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{p}f}"


def pf(ok):
    return "PASS" if ok else "FAIL"


REPAIRS = {}  # path -> number of TS lines rebuilt (see load_json_lines)


def load_json_lines(path, prefix):
    """Parse '<prefix> {json}' lines. A child process writing to the same stdout (the harness under
    `calib run`) can splice a text line into the middle of a TS line, splitting it in two. Such lines are
    rebuilt: join with the next non-TS line (the JSON tail) and cut out the inserted span, trying cut
    points from the end until the JSON parses. Lines that can't be rebuilt are dropped and counted."""
    out = []
    lines = open(path).read().split("\n")
    need = None  # key set of an intact line; a rebuilt line must have all of them (else it was cut wrongly)
    for line in lines:
        if line.startswith(prefix + " "):
            try:
                need = set(json.loads(line[len(prefix) + 1:])); break
            except ValueError:
                pass
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(prefix + " "):
            body = line[len(prefix) + 1:]
            try:
                out.append(json.loads(body))
            except ValueError:
                fixed = None
                j = i + 1
                while j < len(lines) and j <= i + 6 and fixed is None:  # the tail is within a few lines
                    tail = lines[j]
                    if not tail.startswith(("TS ", "JSON ")) and tail.rstrip().endswith("}"):
                        for cut in range(len(body), 0, -1):
                            try:
                                cand = json.loads(body[:cut] + tail)
                            except ValueError:
                                continue
                            if isinstance(cand, dict) and need is not None and need <= set(cand):
                                fixed = cand
                                break
                    j += 1
                k = REPAIRS.setdefault(path, [0, 0])
                if fixed is not None:
                    out.append(fixed); k[0] += 1
                else:
                    k[1] += 1
        i += 1
    return out


# ---------------------------------------------------------------- calibration
def calib(folder, md):
    ph = {p["phase"]: p for p in load_json_lines(os.path.join(folder, "calib.txt"), "JSON")}
    for p in ph.values():
        p["W"] = {k: v / p["secs"] for k, v in p["joules"].items()}
        p["pstr"] = p["pstr_avg_w"] if p["pstr_avg_w"] is not None else NAN
    idle, idle_end = ph["idle"], ph["idle_end"]
    chans = nonoverlap(idle["joules"].keys() | ph["dram_read_1GiB"]["joules"].keys())
    shown = [c for c in chans if any(p["W"].get(c, 0) >= 0.005 for p in ph.values())]

    def dW(p, c):
        return p["W"].get(c, 0) - idle["W"].get(c, 0)

    def iosum(p):
        return sum(p["W"].get(c, 0) for c in chans)

    def per_unit(p, dw):
        if p["bytes"] > 0:
            return dw * p["secs"] / p["bytes"] * 1e12
        if p["flops"] > 0:
            return dw * p["secs"] / p["flops"] * 1e12
        return NAN

    md.append("## 1. Calibration (GPU micro-kernels)\n")
    md.append("Every row is one phase. **W** = mean power during the phase. **ΔW** = W minus the first idle phase. "
              "**ΔpJ/unit** = ΔW × seconds / bytes moved (pJ/byte) or / FLOPs (pJ/FLOP).\n")
    md.append("| phase | throughput | " + " | ".join(shown) + " | IOReport Σ | SMC PSTR |")
    md.append("|---|---|" + "---|" * (len(shown) + 2))
    order = ["idle", "dram_read_1GiB", "dram_copy_1GiB", "onchip_read_2MiB", "fma_compute", "idle_end"]
    for name in order:
        p = ph[name]
        thr = (f"{p['bytes']/p['secs']/1e9:.1f} GB/s" if p["bytes"] else
               f"{p['flops']/p['secs']/1e9:.0f} GFLOP/s" if p["flops"] else "—")
        cells = []
        for c in shown + ["Σ", "PSTR"]:
            w = iosum(p) if c == "Σ" else p["pstr"] if c == "PSTR" else p["W"].get(c, 0)
            w0 = iosum(idle) if c == "Σ" else idle["pstr"] if c == "PSTR" else idle["W"].get(c, 0)
            if name == "idle":
                cells.append(f(w, 3))
            else:
                u = per_unit(p, w - w0)
                cells.append(f"{f(w,3)} / Δ{f(w-w0,3)}" + (f" / {f(u,2)}" if not math.isnan(u) else ""))
        md.append(f"| {name} | {thr} | " + " | ".join(cells) + " |")
    md.append("\nCell format: `W / ΔW / ΔpJ per byte-or-FLOP`.\n")

    # hierarchy checks
    md.append("### Channel hierarchy check\n")
    md.append("| phase | CPU Energy | ECPU+PCPU | GPU Energy | GPU |")
    md.append("|---|---|---|---|---|")
    for name in order:
        p = ph[name]["W"]
        md.append(f"| {name} | {f(p.get('CPU Energy',0),3)} | {f(p.get('ECPU',0)+p.get('PCPU',0),3)} | "
                  f"{f(p.get('GPU Energy',0),3)} | {f(p.get('GPU',0),3)} |")
    md.append("\n`CPU Energy` and `GPU Energy` are aggregates/duplicates and are excluded from IOReport Σ. "
              "All other top-level channels (no digits in name) are summed. Per-core channels (ECPU0, PCPUDTL…) are sub-channels and skipped.\n")

    # validation checks
    rd, cp, oc, fm = ph["dram_read_1GiB"], ph["dram_copy_1GiB"], ph["onchip_read_2MiB"], ph["fma_compute"]
    d_rd = dW(rd, "DRAM")
    spread = abs(idle_end["W"].get("DRAM", 0) - idle["W"].get("DRAM", 0))
    pj_rd, pj_cp, pj_oc = per_unit(rd, d_rd), per_unit(cp, dW(cp, "DRAM")), per_unit(oc, dW(oc, "DRAM"))
    d_fm = dW(fm, "DRAM")
    c1 = d_rd > 5 * spread
    c2 = pj_oc < 0.2 * pj_rd
    c3 = d_fm < 0.1 * d_rd
    c4 = abs(pj_cp / pj_rd - 1) <= 0.35
    drift_p = abs(idle_end["pstr"] - idle["pstr"]) / idle["pstr"]
    drift_i = abs(iosum(idle_end) - iosum(idle)) / iosum(idle)
    c5p, c5i = drift_p < 0.10, drift_i < 0.10
    md.append("### Validation checks (thresholds fixed in the directive before the run)\n")
    md.append("| check | rule | numbers | result |")
    md.append("|---|---|---|---|")
    md.append(f"| C1 | dram_read ΔDRAM W > 5 × idle→idle_end DRAM spread | {f(d_rd,3)} W vs 5×{f(spread,3)} = {f(5*spread,3)} W | {pf(c1)} |")
    md.append(f"| C2 | onchip ΔDRAM pJ/B < 0.2 × dram_read ΔDRAM pJ/B | {f(pj_oc,3)} vs 0.2×{f(pj_rd,2)} = {f(0.2*pj_rd,2)} pJ/B | {pf(c2)} |")
    md.append(f"| C3 | fma ΔDRAM W < 10% of dram_read ΔDRAM W | {f(d_fm,3)} vs {f(0.1*d_rd,3)} W | {pf(c3)} |")
    md.append(f"| C4 | copy vs read ΔDRAM pJ/B within ±35% | copy {f(pj_cp,2)} / read {f(pj_rd,2)} = {f(pj_cp/pj_rd,3)} | {pf(c4)} |")
    md.append(f"| C5a | idle vs idle_end drift < 10% (SMC PSTR) | {f(idle['pstr'],3)} → {f(idle_end['pstr'],3)} W ({f(100*drift_p,1)}%) | {pf(c5p)} |")
    md.append(f"| C5b | idle vs idle_end drift < 10% (IOReport Σ) | {f(iosum(idle),3)} → {f(iosum(idle_end),3)} W ({f(100*drift_i,1)}%) | {pf(c5i)} |")
    md.append("")

    md.append("### Coverage: IOReport Σ ΔW / SMC PSTR ΔW\n")
    md.append("Below 1 = power the SoC counters don't see (VRM/PMIC losses, SSD, backlight changes, leakage the model misses). "
              "Above 1 = IOReport's model over-estimates relative to the measured system rail.\n")
    md.append("| phase | IOReport Σ ΔW | PSTR ΔW | coverage |")
    md.append("|---|---|---|---|")
    for name in order[1:-1]:
        p = ph[name]
        a, b = iosum(p) - iosum(idle), p["pstr"] - idle["pstr"]
        md.append(f"| {name} | {f(a,3)} | {f(b,3)} | {f(a/b if b else NAN,3)} |")
    md.append("")

    mem_pj = per_unit(rd, sum(dW(rd, c) for c in MEM))
    cal = {
        "dram_pj_b": pj_rd, "dram_copy_pj_b": pj_cp, "mem_pj_b": mem_pj,
        "pstr_pj_b": per_unit(rd, rd["pstr"] - idle["pstr"]),
        "gpu_pj_flop": per_unit(fm, dW(fm, "GPU")), "pstr_pj_flop": per_unit(fm, fm["pstr"] - idle["pstr"]),
        "bw_gbs": rd["bytes"] / rd["secs"] / 1e9, "checks": {"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5a": c5p, "C5b": c5i},
        "chans": chans,
    }
    md.append("### Calibrated constants\n")
    md.append(f"- DRAM channel: **{f(pj_rd)} pJ/byte** (read), {f(pj_cp)} pJ/byte (copy)")
    md.append(f"- Memory subsystem (DRAM+DCS+AMCC): **{f(mem_pj)} pJ/byte** (read)")
    md.append(f"- System (PSTR): {f(cal['pstr_pj_b'])} pJ/byte (read, all-in, includes GPU doing the loads)")
    md.append(f"- GPU channel: **{f(cal['gpu_pj_flop'],3)} pJ/FLOP** (fp32 FMA); PSTR {f(cal['pstr_pj_flop'],3)} pJ/FLOP")
    md.append(f"- Achieved DRAM read bandwidth: {f(cal['bw_gbs'],1)} GB/s\n")
    return cal, idle


# ---------------------------------------------------------------- traces
def trace(path, chans):
    ts = load_json_lines(path, "TS")
    js = load_json_lines(path, "JSON")
    idle = next(j for j in js if j["phase"] == "idle")
    idleW = {k: v / idle["secs"] for k, v in idle["joules"].items()}
    idleW["_pstr"] = idle["pstr_avg_w"] if idle["pstr_avg_w"] is not None else NAN
    idleW["_sum"] = sum(idleW.get(c, 0) for c in chans)
    for s in ts:
        s["_sum"] = sum(s.get(c, 0) for c in chans)
    # PSTR lag via cross-correlation against IOReport sum
    dt = sorted(s["_dt"] for s in ts)[len(ts) // 2]
    xs = [s["_sum"] for s in ts]
    ys = [s["_pstr"] if s["_pstr"] is not None else NAN for s in ts]
    best, lag = -2, 0
    for k in range(0, int(6 / dt) + 1):
        pairs = [(xs[i], ys[i + k]) for i in range(len(xs) - k) if not math.isnan(ys[i + k])]
        if len(pairs) < 10:
            break
        mx = sum(a for a, _ in pairs) / len(pairs); my = sum(b for _, b in pairs) / len(pairs)
        sxy = sum((a - mx) * (b - my) for a, b in pairs)
        sxx = sum((a - mx) ** 2 for a, _ in pairs); syy = sum((b - my) ** 2 for _, b in pairs)
        r = sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else -2
        if r > best:
            best, lag = r, k
    # steady window: GPU > 50% of max, drop first 1 s of each burst
    def steady(ref):
        win, burst_t0 = [], None
        for i, s in enumerate(ts):
            on = s.get("GPU", 0) > 0.5 * ref
            if on and burst_t0 is None:
                burst_t0 = s["_t"]
            if not on:
                burst_t0 = None
            if on and s["_t"] - burst_t0 >= 1.0:
                win.append(i)
        return win
    gmax = max(s.get("GPU", 0) for s in ts)
    win = steady(gmax)
    tot = sum(ts[i]["_dt"] for i in win)
    if tot < 2.0:  # a short start-up spike above a throttled plateau (2026-10-16 C1 Gemma): use p90 instead of max
        g = sorted(s.get("GPU", 0) for s in ts)
        win = steady(g[int(0.9 * (len(g) - 1))])
        tot = sum(ts[i]["_dt"] for i in win)
    mean = {c: sum(ts[i].get(c, 0) * ts[i]["_dt"] for i in win) / tot for c in chans + ["_sum"]}
    pv = [(ys[i + lag], ts[i]["_dt"]) for i in win if i + lag < len(ys) and not math.isnan(ys[i + lag])]
    mean["_pstr"] = sum(a * b for a, b in pv) / sum(b for _, b in pv) if pv else NAN
    # thermal fields exist only in traces from 2026-10-15 campaign onwards
    tv = [ts[i]["_tmax"] for i in win if ts[i].get("_tmax") is not None]
    mean["_tmax"] = sum(tv) / len(tv) if tv else NAN
    mean["_therm"] = max((ts[i].get("_therm", 0) for i in win), default=0)
    return {"mean": mean, "idle": idleW, "win_s": tot, "n": len(win), "lag_s": lag * dt, "lag_r": best, "gmax": gmax}


def bench(path):
    d = json.load(open(path))
    return d[0]


def models(folder, cal, md):
    chans = cal["chans"]
    manifest = {}
    mp = os.path.join(MODELS_DIR, "manifest.json")
    if os.path.exists(mp):
        manifest = {v["file"]: v["bytes"] for v in json.load(open(mp)).values()}
    rows = []
    for m in MODELS:
        for kind in ("tg", "pp", "pp2048", "tg_rerun"):
            ep, jp = os.path.join(folder, f"{m}_{kind}_energy.txt"), os.path.join(folder, f"{m}_{kind}.json")
            if not (os.path.exists(ep) and os.path.exists(jp)):
                continue
            try:
                b = bench(jp)
                t = trace(ep, chans)
            except Exception as e:  # record, don't hide
                rows.append({"m": m, "kind": kind, "err": repr(e)})
                continue
            size = manifest.get(m + ".gguf") or os.path.getsize(os.path.join(MODELS_DIR, m + ".gguf"))
            ntok = b["n_gen"] if b["n_gen"] else b["n_prompt"]
            bpt = size if b["n_gen"] else size / b["n_prompt"]
            tps = b["avg_ts"]
            mean, idle = t["mean"], t["idle"]
            jt = {c: mean[c] / tps for c in chans}
            djt = {c: (mean[c] - idle.get(c, 0)) / tps for c in chans}
            dsum = sum(djt.values())
            dmem = sum(djt[c] for c in MEM if c in djt)
            pred_dram = bpt * cal["dram_pj_b"] * 1e-12
            pred_mem = bpt * cal["mem_pj_b"] * 1e-12
            rows.append({
                "m": m, "kind": kind, "tps": tps, "tps_sd": b.get("stddev_ts", NAN), "size": size, "bpt": bpt,
                "J_sum": mean["_sum"] / tps, "dJ_sum": dsum, "J_pstr": mean["_pstr"] / tps,
                "dJ_pstr": (mean["_pstr"] - idle["_pstr"]) / tps,
                "J_dram": jt.get("DRAM", NAN), "dJ_dram": djt.get("DRAM", NAN), "dJ_gpu": djt.get("GPU", NAN),
                "dJ_mem": dmem, "pred_dram": pred_dram, "pred_mem": pred_mem,
                "dram_share": djt.get("DRAM", NAN) / dsum, "mem_share": dmem / dsum, "gpu_share": djt.get("GPU", NAN) / dsum,
                "eff_bw": (size * tps if b["n_gen"] else size * tps / b["n_prompt"]) / 1e9,
                "W_sum": mean["_sum"], "W_pstr": mean["_pstr"], "W_gpu": mean.get("GPU", NAN), "W_dram": mean.get("DRAM", NAN),
                "tmax": mean["_tmax"], "therm": mean["_therm"],
                "dJ_dcs_amcc": djt.get("DCS", 0) + djt.get("AMCC", 0), "dJ_cpu": djt.get("ECPU", 0) + djt.get("PCPU", 0),
                "win": t["win_s"], "lag": t["lag_s"], "lag_r": t["lag_r"], "ntok": ntok,
            })
    md.append("## 2. llama.cpp decode / prefill energy\n")
    md.append("Steady window = trace samples with GPU power > 50% of its max, skipping the first 1 s of each burst "
              "(excludes model load and gaps between reps). J/token = mean window power / llama-bench avg tok/s. "
              "Δ = minus the 8 s idle baseline taken just before each command. "
              "PSTR samples are shifted by the per-trace lag estimated by cross-correlation.\n")
    md.append("Assumption: decode bytes/token ≈ GGUF file size (every weight read once per token; this over-counts the "
              "token-embedding table, which is read sparsely, and ignores KV-cache traffic, negligible at this short context). "
              "Prefill bytes/token ≈ GGUF size / 512 (weights streamed once per 512-token batch).\n")
    for kind, title in (("tg", "Decode (tg256)"), ("pp", "Prefill (pp512)"), ("pp2048", "Prefill (pp2048)"), ("tg_rerun", "Decode re-run (thermal check)")):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        md.append(f"### {title}\n")
        md.append("| model | tok/s | window s | PSTR lag s | W Σ / PSTR | mJ/tok Σ | ΔmJ/tok Σ | ΔmJ/tok PSTR | ΔmJ/tok DRAM | pred DRAM | meas/pred DRAM | ΔmJ/tok mem(D+D+A) | pred mem | meas/pred mem | DRAM share | mem share | GPU share | eff. BW GB/s |")
        md.append("|---" * 18 + "|")
        for r in rs:
            if "err" in r:
                md.append(f"| {r['m']} | ERROR {r['err']} |" + " |" * 17)
                continue
            md.append(f"| {r['m']} | {f(r['tps'],1)}±{f(r['tps_sd'],1)} | {f(r['win'],1)} | {f(r['lag'],2)} (r={f(r['lag_r'],2)}) | "
                      f"{f(r['W_sum'],2)} / {f(r['W_pstr'],2)} | {f(1e3*r['J_sum'],3)} | {f(1e3*r['dJ_sum'],3)} | {f(1e3*r['dJ_pstr'],3)} | "
                      f"{f(1e3*r['dJ_dram'],3)} | {f(1e3*r['pred_dram'],3)} | {f(r['dJ_dram']/r['pred_dram'],2)} | "
                      f"{f(1e3*r['dJ_mem'],3)} | {f(1e3*r['pred_mem'],3)} | {f(r['dJ_mem']/r['pred_mem'],2)} | "
                      f"{f(100*r['dram_share'],0)}% | {f(100*r['mem_share'],0)}% | {f(100*r['gpu_share'],0)}% | {f(r['eff_bw'],1)} |")
        md.append("")
    md.append(f"Calibrated dram_read bandwidth for reference: {f(cal['bw_gbs'],1)} GB/s. Shares are of IOReport Σ ΔJ/token.\n")
    first, rerun = next((r for r in rows if r["kind"] == "tg" and "err" not in r), None), next((r for r in rows if r["kind"] == "tg_rerun" and "err" not in r), None)
    if first and rerun and first["m"] == rerun["m"]:
        md.append("### Thermal check (first model, decode, start vs end of session)\n")
        md.append(f"- tok/s {f(first['tps'],1)} → {f(rerun['tps'],1)} ({f(100*(rerun['tps']/first['tps']-1),1)}%)")
        md.append(f"- GPU W {f(first['W_gpu'],2)} → {f(rerun['W_gpu'],2)}; IOReport Σ W {f(first['W_sum'],2)} → {f(rerun['W_sum'],2)}; PSTR W {f(first['W_pstr'],2)} → {f(rerun['W_pstr'],2)}")
        md.append(f"- ΔmJ/tok Σ {f(1e3*first['dJ_sum'],3)} → {f(1e3*rerun['dJ_sum'],3)}\n")
    return rows


def main():
    folder = sys.argv[1]
    md = [f"# M4 energy calibration — {os.path.basename(os.path.abspath(folder))}\n"]
    cp = os.path.join(folder, "conditions.txt")
    if os.path.exists(cp):
        md.append("## 0. Conditions\n\n```\n" + open(cp).read().strip() + "\n```\n")
    cal, _ = calib(folder, md)
    models(folder, cal, md)
    np_ = os.path.join(folder, "notes.md")  # hand-written interpretation, kept across re-runs of this script
    if os.path.exists(np_):
        md.append(open(np_).read().strip())
    out = "\n".join(md) + "\n"
    open(os.path.join(folder, "summary.md"), "w").write(out)
    print(out)


if __name__ == "__main__":
    main()
