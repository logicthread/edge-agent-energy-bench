#!/usr/bin/env python3
"""Energy + task runs for quantization recipes (same probes and harness as the AC campaigns).

usage: .venv/bin/python tools/quant/energy.py <run_dir> <models_file.json> <id,id,...> [--repeats N] [--tag T ...]
       .venv/bin/python tools/quant/energy.py <run_dir> --report

Per model, in order: cooldown (thermal state nominal and SoC <= 50 C, as campaign.py), then under the IOReport/SMC
trace (calib run):
  bench   llama-bench tg256 and pp2048, -r 3, with the study's server flags that llama-bench accepts (-fa on, -ot)
  tasks   the harness task suite (--models-file), every row tagged (e.g. battery_not_full)
Every step writes conditions (pmset -g batt, thermal) next to its trace. Resumable: finished steps are skipped.
--report integrates per-attempt energy (cPSTR = PSTR above the median idle floor of this run's own traces, plus
raw PSTR) and writes <run_dir>/energy.json + report.md.
"""
import glob, json, os, statistics as st, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EC = os.path.join(ROOT, "tools", "energy_calib")
sys.path.insert(0, EC)
CALIB = os.path.join(EC, "calib")
ENV = {**os.environ, "CALIB_TKEYS": open(os.path.join(EC, "tkeys.txt")).read().strip()}
BENCH = os.path.join(ROOT, "third_party/llama-b11146/llama-b11146/llama-bench")
COOL_C = 50.0
MIN_BATT = 15  # stop (not fail) when on battery power below this charge


def log(d, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    open(os.path.join(d, "energy.log"), "a").write(line + "\n")


def therm():
    out = subprocess.run([CALIB, "therm"], capture_output=True, text=True, env=ENV).stdout
    return {k: float(v) for k, v in (kv.split("=") for kv in out.split())}


def batt():
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    pct = int(out.split("%")[0].split()[-1]) if "%" in out else None
    return out, pct, "AC Power" in out


def cooldown(d, tag):
    t0 = time.time()
    while True:
        th, el = therm(), time.time() - t0
        if el >= 120 and th["therm"] == 0 and th["tmax"] <= COOL_C:
            log(d, f"cooldown {tag}: reached {th} after {el:.0f}s")
            return {"reached": True, "secs": el, **th}
        if el >= 900:
            log(d, f"cooldown {tag}: TIMEOUT after {el:.0f}s, {th}")
            return {"reached": False, "secs": el, **th}
        time.sleep(15)


def conditions(path, note, tags):
    b, pct, ac = batt()
    with open(path, "w") as f:
        f.write(f"date: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\nnote: {note}\ntags: {','.join(tags)}\n{b}therm: {therm()}\n")


def calib_run(cmd, trace):
    with open(trace, "w") as f:
        return subprocess.run([CALIB, "run", cmd], stdout=f, stderr=subprocess.STDOUT, env=ENV, cwd=ROOT).returncode


def done_trace(p):
    return os.path.exists(p) and os.path.getsize(p) > 1000 and "\n== run" in open(p).read()


def bench_flags(m):
    a, out = m.get("server_args", []), []
    for i, x in enumerate(a):
        if x == "-ot":
            out += ["-ot", f"'{a[i + 1]}'"]
    return " ".join(["-fa", "on"] + out)


def run(d, models_file, ids, repeats, tags):
    os.makedirs(d, exist_ok=True)
    entries = {e["id"]: e for e in json.load(open(models_file))}
    for mid in ids:
        m = entries[mid]
        _, pct, ac = batt()
        if not ac and pct is not None and pct < MIN_BATT:
            log(d, f"STOP: on battery at {pct}% (< {MIN_BATT}%) before {mid}")
            return False
        md = os.path.join(d, mid)
        os.makedirs(md, exist_ok=True)
        steps = [(k, os.path.join(md, f"{k}_energy.txt")) for k in ("tg", "pp2048")] + [("tasks", os.path.join(md, "tasks_energy.txt"))]
        if all(done_trace(t) for _, t in steps):
            continue
        json.dump(cooldown(d, mid), open(os.path.join(md, "cooldown.json"), "w"))
        conditions(os.path.join(md, "conditions.txt"), f"recipe {mid}", tags)
        for kind, tr in steps:
            if done_trace(tr):
                continue
            if kind == "tasks":
                tag_args = " ".join(f"--tag {t}" for t in tags)
                cmd = (f"caffeinate -i {ROOT}/.venv/bin/python -m harness.core.run --run-id {os.path.relpath(md, os.path.join(ROOT, 'results'))} "
                       f"--models-file {os.path.abspath(models_file)} --models {mid} --repeats {repeats} {tag_args} >> {md}/harness_console.log 2>&1")
            else:
                args = "-p 0 -n 256" if kind == "tg" else "-p 2048 -n 0"
                cmd = (f"{BENCH} -m {m['path']} -ngl 99 {bench_flags(m)} {args} -r 3 -o json > {md}/{kind}.json "
                       f"2>>{md}/llama-bench.stderr.log")
            rc = calib_run(cmd, tr)
            log(d, f"{mid}/{kind}: rc={rc}")
        conditions(os.path.join(md, "conditions_after.txt"), f"recipe {mid} (after)", tags)
    return True


def report(d):
    import analyze as A
    import campaign_report as CR
    # channels + idle floors from this run's own traces (8 s idle phase before each command)
    floors, rows = [], []
    for tr in glob.glob(os.path.join(d, "*", "*_energy.txt")):
        js = A.load_json_lines(tr, "JSON")
        if js and js[0]["phase"] == "idle" and js[0]["pstr_avg_w"] is not None:
            floors.append(js[0]["pstr_avg_w"])
    P = st.median(floors)
    cal_dir = os.path.join(ROOT, "results", "2026-10-16_ac_campaign_bright0", "A1_cool_bench_1")
    chans = A.calib(cal_dir, [])[0]["chans"]
    bench = []
    for md in sorted(glob.glob(os.path.join(d, "*", ""))):
        mid = os.path.basename(md.rstrip("/"))
        for kind in ("tg", "pp2048"):
            jp, ep = os.path.join(md, f"{kind}.json"), os.path.join(md, f"{kind}_energy.txt")
            if not (os.path.exists(jp) and done_trace(ep)):
                continue
            b, t = A.bench(jp), A.trace(ep, chans)
            tps = b["avg_ts"]
            bench.append(dict(id=mid, kind=kind, tok_s=round(tps, 2), mj_tok_raw=round(1e3 * t["mean"]["_pstr"] / tps, 1),
                              mj_tok_c=round(1e3 * (t["mean"]["_pstr"] - P) / tps, 1),
                              mj_tok_dram=round(1e3 * (t["mean"].get("DRAM", 0) - t["idle"].get("DRAM", 0)) / tps, 1),
                              w_gpu=round(t["mean"].get("GPU", 0), 2), tmax=round(t["mean"]["_tmax"], 1), therm=t["mean"]["_therm"]))
        ap, tp = os.path.join(md, "attempts.jsonl"), os.path.join(md, "tasks_energy.txt")
        if not (os.path.exists(ap) and done_trace(tp)):
            continue
        tr = CR.load_trace(tp, chans)
        for line in open(ap):
            r = json.loads(line)
            e = CR.integrate(tr, r["t_start_epoch"], r["t_end_epoch"], chans, (P, P))
            ds = [s["decode_tps"] for s in r["trace"] if s.get("decode_tps") and s.get("completion_tokens", 0) > 50]
            rows.append(dict(id=mid, task=r["task_id"], rep=r["repeat"], success=r["success"], failure=r["failure"],
                             wall_s=r["wall_s"], out_tokens=r["completion_tokens"], prompt_tokens=r["prompt_tokens"],
                             steps=r["steps"], tags=r.get("tags", []), e_cpstr_j=round(e["cE_pstr"], 1) if e else None,
                             e_raw_j=round(e["E_pstr"], 1) if e else None, tmax=round(e["tmax"], 1) if e else None,
                             decode_tok_s=round(st.median(ds), 2) if ds else None))
    json.dump(dict(floor_w=P, n_floor=len(floors), bench=bench, attempts=rows), open(os.path.join(d, "energy.json"), "w"), indent=1)
    out = [f"# Recipe energy runs: {os.path.basename(d)}\n",
           f"Tags: {sorted({t for r in rows for t in r['tags']})}. Floor P0 = {P:.2f} W (median of {len(floors)} idle phases in this run). "
           "cPSTR = PSTR above P0. Generated by tools/quant/energy.py --report.\n",
           "## Bench (llama-bench, -r 3)\n", "| recipe | kind | tok/s | mJ/tok cPSTR | mJ/tok raw | mJ/tok DRAM Δ | GPU W | Tmax |", "|---|---|---|---|---|---|---|---|"]
    out += [f"| {b['id']} | {b['kind']} | {b['tok_s']} | {b['mj_tok_c']} | {b['mj_tok_raw']} | {b['mj_tok_dram']} | {b['w_gpu']} | {b['tmax']} |" for b in bench]
    out += ["", "## Tasks\n", "| recipe | success | J/task cPSTR | J/success cPSTR | J/task raw | median decode tok/s | out tokens |", "|---|---|---|---|---|---|---|"]
    for mid in dict.fromkeys(r["id"] for r in rows):
        rr = [r for r in rows if r["id"] == mid and r["e_cpstr_j"] is not None]
        k = sum(r["success"] for r in rr)
        ec = sum(r["e_cpstr_j"] for r in rr)
        dec = [r["decode_tok_s"] for r in rr if r["decode_tok_s"]]
        out.append(f"| {mid} | {k}/{len(rr)} | {ec / len(rr):.0f} | {ec / k:.0f} | {sum(r['e_raw_j'] for r in rr) / len(rr):.0f} | "
                   f"{st.median(dec) if dec else float('nan'):.1f} | {sum(r['out_tokens'] for r in rr)} |" if k else
                   f"| {mid} | 0/{len(rr)} | {ec / len(rr):.0f} | — | — | — | — |")
    open(os.path.join(d, "report.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    d = os.path.abspath(sys.argv[1])
    if sys.argv[2] == "--report":
        report(d)
        sys.exit()
    a = sys.argv[4:]
    reps = int(a[a.index("--repeats") + 1]) if "--repeats" in a else 1
    tags = [a[i + 1] for i, x in enumerate(a) if x == "--tag"]
    sys.exit(0 if run(d, sys.argv[2], sys.argv[3].split(","), reps, tags) else 3)
