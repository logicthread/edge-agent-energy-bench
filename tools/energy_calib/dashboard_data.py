#!/usr/bin/env python3
"""Datasets behind the team dashboard (docs/dashboard/index.html), built from both AC campaign reports.

usage: .venv/bin/python tools/energy_calib/dashboard_data.py <out_dir>   # writes one JSON file per dataset
build_dashboard.py imports build() and embeds the result in the page.

Every row comes from a logged run: the report.md tables of each campaign folder (bench, calibration,
task summaries, per-attempt energy), attempts.jsonl (per-step decode speed, start time) and the soak trace.
"""
import json, os, re, statistics as st, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import analyze as A  # noqa: E402
import campaign_report as CR  # noqa: E402

CAMPAIGNS = [("2026-10-15", "2026-10-15_ac_campaign"), ("2026-10-16", "2026-10-16_ac_campaign_bright0")]
FOOTPRINT_RUN = "2026-10-16_memory_footprint"
MODEL_NAME = {"lfm2.5-2.6b-qad-q4_0": "LFM2.5-2.6B", "granite-4.0-h-micro-q4_0": "Granite-4.0-H-Micro",
              "qwen3.5-4b-q4_k_m": "Qwen3.5-4B", "gemma-4-e2b-it-qat-q4_0": "Gemma 4 E2B"}


def num(x):
    return None if x in ("nan", "", "—") else float(x.rstrip("%"))


def tables(path):
    """Markdown tables of a report, keyed by the nearest ## / ### heading; header row included."""
    sec, out = None, {}
    for line in open(path):
        if line.startswith("## "):
            sec = line[3:].strip()
        elif line.startswith("### "):
            sec = line[4:].strip()
        elif line.startswith("|") and not line.startswith("|---"):
            out.setdefault(sec, []).append([c.strip() for c in line.strip().strip("|").split("|")])
    return out


def bench_protocol(run):
    if run.startswith("A3"):
        return "cooldown per model"
    if run.startswith("A1"):
        return "fixed order"
    return "after 20-min soak" if run == "C1_hot_bench_1" else "after 10-min soak"


def build():
    calib, bench, tsum, att, soak, seen = [], [], [], [], [], set()
    for cid, folder in CAMPAIGNS:
        d = os.path.join(ROOT, "results", folder)
        T = tables(os.path.join(d, "report.md"))
        for c in T["Calibration constants per run"][1:]:
            camp = cid
            if c[0].startswith("battery"):  # both reports repeat the two battery runs; keep them once
                if c[0] in seen:
                    continue
                seen.add(c[0])
                camp = "2026-10-15 battery"
            calib.append(dict(campaign=camp, run=c[0], dram_pj_b=num(c[1]), mem_pj_b=num(c[2]), pstr_pj_b=num(c[3]),
                              gpu_pj_flop=num(c[4]), read_gbps=num(c[5]), checks_passed=sum(x == "PASS" for x in c[6:10]),
                              c5a=c[10], c5b=c[11]))
        for sec, kind in [("Decode tg256: per run", "decode tg256"), ("Prefill pp512: per run", "prefill pp512"),
                          ("Prefill pp2048: per run", "prefill pp2048")]:
            for c in T[sec][1:]:
                bench.append(dict(campaign=cid, kind=kind, run=c[0], cond="hot" if c[0].startswith("C1") else "cool",
                                  protocol=bench_protocol(c[0]), model=c[1], tok_s=num(c[2]), ms_per_tok=num(c[3]),
                                  mj_raw=num(c[4]), mj_cpstr=num(c[5]), mj_own_idle=num(c[6]), mj_ioreport=num(c[7]),
                                  mj_dram=num(c[8]), dram_share=num(c[9]), gpu_share=num(c[10]), w_pstr=num(c[11]),
                                  w_gpu=num(c[12]), tmax_c=num(c[13]), therm=int(c[14])))
        for c in T["Agent tasks: energy per task, energy per success"][1:]:
            k, n = re.match(r"(\d+)/(\d+)", c[3]).groups()
            tsum.append(dict(campaign=cid, model=c[0], cond=c[1], attempts=int(c[2]), successes=int(k),
                             success_rate=int(k) / int(n), mean_j_task=num(c[4]), mean_j_raw=num(c[5]),
                             j_per_success=num(c[8]), mean_latency_s=num(c[9]),
                             mj_per_out_tok=num(c[10].replace(" mJ", "")), tmax_c=num(c[11])))
        # per attempt: energy from the report, decode speed and start time from the harness rows
        extra = {}
        for cond, sub in [("cool", "A2_cool_tasks"), ("hot", "C2_hot_tasks")]:
            for line in open(os.path.join(d, sub, "attempts.jsonl")):
                a = json.loads(line)
                ds = [s["decode_tps"] for s in a["trace"] if s.get("decode_tps") and s.get("completion_tokens", 0) > 50]
                extra[(cond, MODEL_NAME[a["model_id"]], a["task_id"], str(a["repeat"]))] = (
                    st.median(ds) if ds else None, a["t_start_epoch"])
        for c in T["Per attempt"][1:]:
            dtps, ep = extra[(c[0], c[1], c[2], c[3])]
            att.append(dict(campaign=cid, cond=c[0], model=c[1], task=c[2], rep=int(c[3]), success=c[5] == "PASS",
                            wall_s=num(c[6]), e_cpstr_j=num(c[7]), e_raw_j=num(c[8]), out_tokens=int(c[11]),
                            steps=int(c[12]), tmax_c=num(c[13]), decode_tok_s=round(dtps, 2) if dtps else None,
                            start=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ep))))
        # soak: per chunk, PSTR above the cool-idle floor (same rule as campaign_report.soak_chunks)
        p_on, p_off, _, _ = CR.display_floors(d)
        P0, lag = (p_on, p_off), 2.7
        ts = [s for s in A.load_json_lines(os.path.join(d, "B_soak", "soak1_lfm_tg_energy.txt"), "TS")
              if "_epoch" in s and s["_pstr"] is not None]
        t0 = None
        for c in (json.loads(line) for line in open(os.path.join(d, "B_soak", "soak1_lfm_tg.jsonl"))):
            if "avg_ts" not in c:
                continue
            t0 = t0 or c["t_start_epoch"]
            w = [s for s in ts if c["t_start_epoch"] + lag + 1 <= s["_epoch"] <= c["t_end_epoch"] + lag]
            if not w:
                continue
            p = st.mean(s["_pstr"] - CR.floor_of(s, P0) for s in w)
            soak.append(dict(campaign=cid, chunk=c["chunk"], minutes=round(((c["t_start_epoch"] + c["t_end_epoch"]) / 2 - t0) / 60, 2),
                             tok_s=round(c["avg_ts"], 2), w_above_floor=round(p, 2), mj_per_tok=round(1e3 * p / c["avg_ts"], 1),
                             tmax_c=round(max(s.get("_tmax") or 0 for s in w), 1), therm=max(s.get("_therm", 0) for s in w)))
    # memory: peak phys_footprint per model (footprint.py, D-033/D-034 flags) + peak RSS the task runs logged
    fp = json.load(open(os.path.join(ROOT, "results", FOOTPRINT_RUN, "footprint.json")))
    rss = {}
    for cid, folder in CAMPAIGNS:
        for sub in ("A2_cool_tasks", "C2_hot_tasks"):
            for line in open(os.path.join(ROOT, "results", folder, sub, "attempts.jsonl")):
                a = json.loads(line)
                rss[a["model_id"]] = max(rss.get(a["model_id"], 0), a["server_peak_rss_gib"] or 0)
    mem = []
    for r in fp:
        if r["config"] != "d034" or "error" in r:
            continue
        as_run = next(x for x in fp if x["model"] == r["model"] and x["config"] == "as_run")
        mem.append(dict(model=MODEL_NAME[r["model"]], file_gb=round(r["file_gib"] * 2 ** 30 / 1e9, 3),
                        footprint_gb=round(r["footprint_gib"] * 2 ** 30 / 1e9, 3), after_load_gb=round(r["after_load_gib"] * 2 ** 30 / 1e9, 3),
                        as_run_footprint_gb=round(as_run["footprint_gib"] * 2 ** 30 / 1e9, 3),
                        task_rss_peak_gb=round(rss[r["model"]] * 2 ** 30 / 1e9, 3), ctx=r["ctx"], flags=r["flags"]))
    return dict(calibration=calib, bench=bench, task_summary=tsum, attempts=att, soak=soak, footprint=mem)


if __name__ == "__main__":
    out = sys.argv[1]
    for name, rows in build().items():
        path = os.path.join(out, name + ".json")
        json.dump(rows, open(path, "w"), separators=(",", ":"))
        print(name, len(rows), os.path.getsize(path))
