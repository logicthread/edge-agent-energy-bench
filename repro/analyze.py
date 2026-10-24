#!/usr/bin/env python3
"""Analysis for the paper reproduction (paper §3): per-configuration energy, latency, memory, quality; tables.

usage: .venv-repro/bin/python repro/analyze.py      # reads results/2026-10-17_repro_quant_tradeoffs/{quality,perf}/

Energy (R-006): from the calib trace of each perf run (perf/<model>__<fmt>_energy.txt). Each TS sample holds
average power per channel over its interval [epoch - dt, epoch]; energy in a window = sum of power x overlap.
  GPU   IOReport "GPU" channel (the GPU's energy model; closest to NVML device energy)
  DRAM  IOReport "DRAM"
  PSTR  SMC system total, lag-corrected as in the AC campaigns (campaign_report.load_trace)
Decode window per request = [token-1-ready, last token] (63 decode tokens); prefill = the amplified block of 10
back-to-back 512-token prefills, per input token. e_dec = sum_r E_dec,r / sum_r n_dec,r  (paper eq. 1), raw;
idle-subtracted values use the trace's 8 s idle phase and are reported separately.
Bootstrap (paper §3.2): energy over the 3 repeat-level J/token values; ARC over paired per-item differences;
1,000 resamples, seed 0, 95% percentile intervals.
"""
import glob, json, math, os, random, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "energy_calib"))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

CH = {"gpu": "GPU", "dram": "DRAM"}  # IOReport "GPU" (= the channel the repo's calibration uses; "GPU Energy" agrees within ~1%)


def trace(path):
    import campaign_report as CR
    tr = CR.load_trace(path, list(CH.values()))
    return tr


def energy(tr, t0, t1):
    out = {k: 0.0 for k in CH}
    out["pstr"], cover = 0.0, 0.0
    for s in tr["ts"]:
        a, b = s["_epoch"] - s["_dt"], s["_epoch"]
        o = max(0.0, min(b, t1) - max(a, t0))
        if o > 0:
            cover += o
            for k, c in CH.items():
                out[k] += (s.get(c) or 0) * o
        op = max(0.0, min(b, t1 + tr["lag"]) - max(a, t0 + tr["lag"]))
        if op > 0 and s["_pstr"] is not None:
            out["pstr"] += s["_pstr"] * op
    out["cover_s"] = cover
    out["idle"] = {k: tr["idleW"].get(c, 0) * (t1 - t0) for k, c in CH.items()}
    out["idle"]["pstr"] = tr["idle_pstr"] * (t1 - t0)
    return out


def boot(xs, f=st.mean, n=1000, seed=0):
    rnd = random.Random(seed)
    v = sorted(f([rnd.choice(xs) for _ in xs]) for _ in range(n))
    return v[int(0.025 * n)], v[int(0.975 * n) - 1]


def perf_row(p):
    d = json.load(open(p))
    tp = p.replace(".json", "_energy.txt")
    r = dict(model=d["model"], format=d["format"], weight_gb=d["weight_bytes"] / 1e9,
             mps_peak_gib=d["mps_driver_peak"] / 2 ** 30, footprint_gib=d["footprint_lifetime_max"] / 2 ** 30)
    lat = [q["t"][-1] - q["t"][0] for q in d["requests"]]
    ttft = [q["t"][1] - q["t"][0] for q in d["requests"]]
    itl = sorted(b - a for q in d["requests"] for a, b in zip(q["t"][1:], q["t"][2:]))
    r.update(req_p50_ms=1e3 * st.median(lat), ttft_p50_ms=1e3 * st.median(ttft), itl_p95_ms=1e3 * itl[int(0.95 * len(itl)) - 1],
             decode_tok_s=(d["n_out"] - 1) / st.median(q["t"][-1] - q["t"][1] for q in d["requests"]))
    if os.path.exists(tp):
        tr = trace(tp)
        per = []
        for q in d["requests"]:
            e = energy(tr, q["t"][1], q["t"][-1])
            per.append({k: e[k] / (d["n_out"] - 1) for k in ("gpu", "dram", "pstr")} |
                       {"d" + k: (e[k] - e["idle"][k]) / (d["n_out"] - 1) for k in ("gpu", "dram", "pstr")})
        for k in ("gpu", "dram", "pstr", "dgpu", "ddram", "dpstr"):
            r[f"e_dec_{k}"] = st.mean(x[k] for x in per)  # equal n_dec per repeat, so mean = sum E / sum n
        r["e_dec_gpu_ci"] = boot([x["gpu"] for x in per])
        pb = d["prefill_block"]
        e = energy(tr, pb["t0"], pb["t1"])
        r.update({f"e_pre_{k}": e[k] / pb["tokens"] for k in ("gpu", "dram", "pstr")})
    return r


def main():
    q = {}
    for p in glob.glob(os.path.join(C.RUN, "quality", "*.json")):
        d = json.load(open(p))
        q[(d["model"], d["format"])] = d
    perf = {}
    for p in glob.glob(os.path.join(C.RUN, "perf", "*__*.json")):
        if p.endswith("_pre.json"):
            continue
        r = perf_row(p)
        perf[(r["model"], r["format"])] = r
    rows = []
    for (m, f), d in sorted(q.items()):
        if "error" in d:
            rows.append(dict(model=m, format=f, error=d["error"][:160]))
            continue
        gguf = f.startswith("gguf-")
        # llama.cpp PPL uses its own windows/tokenization (DEVIATIONS R-011): compare within group, vs gguf-BF16
        base = q.get((m, "gguf-BF16" if gguf else "bf16"))
        arc = d.get("arc")
        r = dict(model=m, format=f, ppl=d["wikitext"]["ppl"], nll=d["wikitext"]["nll"],
                 scored=d["wikitext"].get("scored_tokens", d["wikitext"].get("llama_tokens")),
                 arc_acc_norm=arc["acc_norm"] if arc else None, arc_acc=arc["acc"] if arc else None,
                 kld=(d.get("kl_vs_bf16") or {}).get("kld"), top1_pct=(d.get("kl_vs_bf16") or {}).get("top1_pct"),
                 bits_per_param=8 * d["weight_bytes"] / d["n_params"] if d.get("n_params") else None)
        if base and "error" not in base:
            r["dppl"] = r["ppl"] - base["wikitext"]["ppl"]
            r["dnll"] = r["nll"] - base["wikitext"]["nll"]
            if arc and base.get("arc"):
                diffs = [a["acc_norm"] - b["acc_norm"] for a, b in zip(arc["items"], base["arc"]["items"])]
                r["arc_diff_pp"] = 100 * st.mean(diffs)
                r["arc_diff_ci_pp"] = tuple(100 * x for x in boot(diffs))
        r.update(perf.get((m, f), {}))
        rows.append(r)
    json.dump(rows, open(os.path.join(C.RUN, "summary.json"), "w"), indent=1, default=float)
    out = ["# Reproduction summary (M4, Transformers/MPS group)\n",
           "| model | fmt | PPL | ΔPPL | ARC acc_norm | ΔARC pp [95% CI] | GPU J/tok | PSTR J/tok | req p50 ms | TTFT ms | ITL p95 ms | MPS peak GiB | bits/param |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fmtn = lambda v, s="{:.3f}": "—" if v is None or (isinstance(v, float) and math.isnan(v)) else s.format(v)  # noqa: E731
    for r in rows:
        if "error" in r:
            out.append(f"| {r['model']} | {r['format']} | not runnable: {r['error']} |||||||||||")
            continue
        ci = r.get("arc_diff_ci_pp")
        out.append(f"| {r['model']} | {r['format']} | {fmtn(r['ppl'], '{:.4f}')} | {fmtn(r.get('dppl'), '{:+.4f}')} | "
                   f"{fmtn(r['arc_acc_norm'] and 100 * r['arc_acc_norm'], '{:.2f}')} | {fmtn(r.get('arc_diff_pp'), '{:+.2f}')}"
                   f"{f' [{ci[0]:+.1f}, {ci[1]:+.1f}]' if ci else ''} | {fmtn(r.get('e_dec_gpu'))} | {fmtn(r.get('e_dec_pstr'))} | "
                   f"{fmtn(r.get('req_p50_ms'), '{:.1f}')} | {fmtn(r.get('ttft_p50_ms'), '{:.1f}')} | {fmtn(r.get('itl_p95_ms'), '{:.1f}')} | "
                   f"{fmtn(r.get('mps_peak_gib'), '{:.2f}')} | {fmtn(r.get('bits_per_param'), '{:.2f}')} |")
    open(os.path.join(C.RUN, "summary.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
