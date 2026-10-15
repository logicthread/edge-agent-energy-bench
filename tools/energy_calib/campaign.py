#!/usr/bin/env python3
"""Unattended energy-profiling campaign on the M4 Air (on AC). Resumable.

usage: python3 tools/energy_calib/campaign.py <campaign_dir> [--hours H]

Phases (each recorded in <campaign_dir>/state.json; a re-run skips finished steps):
  A1  cool: calibration + llama-bench (tg256, pp512, pp2048) x3, cooldown before each
  A2  cool: agent task suite (4 models x 10 tasks) under the energy trace, cooldown before each model
  B   soak: sustained LFM2.5 decode until throttling shows (or the soak cap), full trace
  C1  hot:  calibration + llama-bench right after the soak
  C2  hot:  task suite, 3 min heater before each model
  X   extras until the deadline: more cool/hot task repeats and bench runs, alternating

Cooldown = wait until macOS thermal state is nominal and SMC GPU/SoC max temp <= COOL_C
(min 120 s, max 900 s; the outcome is logged either way). After every step: git commit + push.
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CALIB = os.path.join(HERE, "calib")
TKEYS = open(os.path.join(HERE, "tkeys.txt")).read().strip()
ENV = {**os.environ, "CALIB_TKEYS": TKEYS}
MODELS = {  # harness id -> gguf basename
    "lfm2.5-2.6b-qad-q4_0": "LFM2.5-2.6B-QAD-Q4_0",
    "granite-4.0-h-micro-q4_0": "granite-4.0-h-micro-Q4_0",
    "qwen3.5-4b-q4_k_m": "Qwen3.5-4B-Q4_K_M",
    "gemma-4-e2b-it-qat-q4_0": "gemma-4-E2B_q4_0-it",
}
LFM = os.path.join(ROOT, "models", "LFM2.5-2.6B-QAD-Q4_0.gguf")
QWEN = os.path.join(ROOT, "models", "Qwen3.5-4B-Q4_K_M.gguf")
COOL_C = 50.0
BRIGHT = os.environ.get("CAMPAIGN_BRIGHTNESS", "maximum (assumed unchanged)")  # user-reported, recorded per step


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(CD, "campaign.log"), "a") as f:
        f.write(line + "\n")


def therm():
    out = subprocess.run([CALIB, "therm"], capture_output=True, text=True, env=ENV).stdout
    d = dict(kv.split("=") for kv in out.split())
    return {k: float(v) for k, v in d.items()}


def cooldown(tag):
    t0 = time.time()
    while True:
        th = therm()
        el = time.time() - t0
        if el >= 120 and th["therm"] == 0 and th["tmax"] <= COOL_C:
            log(f"cooldown {tag}: reached {th} after {el:.0f}s")
            return {"reached": True, "secs": el, **th}
        if el >= 900:
            log(f"cooldown {tag}: TIMEOUT after {el:.0f}s, {th}")
            return {"reached": False, "secs": el, **th}
        time.sleep(15)


def conditions(path, note):
    with open(path, "w") as f:
        f.write(f"date: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\nnote: {note}\n")
        f.write(subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout)
        f.write(f"therm: {therm()}\nbrightness (user-reported): {BRIGHT}\n")


def calib_run(cmd, trace_path):
    with open(trace_path, "w") as f:
        p = subprocess.run([CALIB, "run", cmd], stdout=f, stderr=subprocess.STDOUT, env=ENV, cwd=ROOT)
    return p.returncode


def git_push(msg):
    subprocess.run(["git", "-C", ROOT, "add", "-A", "results", "tools", "harness"], check=False)
    r = subprocess.run(["git", "-C", ROOT, "commit", "-q", "-m",
                        f"{msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], capture_output=True, text=True)
    if r.returncode == 0:
        p = subprocess.run(["git", "-C", ROOT, "push", "-q"], capture_output=True, text=True)
        log(f"git: committed+pushed '{msg}'" + ("" if p.returncode == 0 else f" PUSH FAILED: {p.stderr.strip()[:200]}"))


# ---------------------------------------------------------------- steps
def bench_run(name, note, cool):
    out = os.path.join(CD, name)
    os.makedirs(out, exist_ok=True)
    cd = cooldown(name) if cool else {"skipped": True, **therm()}
    json.dump(cd, open(os.path.join(out, "cooldown.json"), "w"))
    env = {**ENV, "OUT": out, "BRIGHTNESS": f"{BRIGHT}; on AC; {note}"}
    with open(os.path.join(out, "run.log"), "w") as f:
        rc = subprocess.run(["zsh", os.path.join(HERE, "run_calib.sh")], stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    log(f"{name}: run_calib.sh rc={rc}")
    return rc == 0


def bench_permodel(name, note):
    """Like run_calib.sh's llama-bench part, but with a cooldown before EACH model (no fixed-order heat carry-over).
    Added after A1 showed the 4th model (Gemma) running at thermal state 1 in 'cool' runs."""
    out = os.path.join(CD, name)
    os.makedirs(out, exist_ok=True)
    conditions(os.path.join(out, "conditions.txt"), note)
    bench = os.path.join(ROOT, "third_party/llama-b11146/llama-b11146/llama-bench")
    ok = True
    for base in MODELS.values():
        cd = cooldown(f"{name}/{base}")
        json.dump(cd, open(os.path.join(out, f"pre_{base}.json"), "w"))
        for kind, args in (("tg", "-p 0 -n 256"), ("pp", "-p 512 -n 0"), ("pp2048", "-p 2048 -n 0")):
            rc = calib_run(f"{bench} -m {ROOT}/models/{base}.gguf -ngl 99 {args} -r 3 -o json > {out}/{base}_{kind}.json "
                           f"2>>{out}/llama-bench.stderr.log", os.path.join(out, f"{base}_{kind}_energy.txt"))
            ok &= rc == 0
    log(f"{name}: ok={ok}")
    return ok


def hot_bench_soaked(name, note):
    """10 min LFM2.5 decode soak, then the full run_calib.sh with no cooldown (a genuinely heat-soaked bench)."""
    out = os.path.join(CD, name)
    os.makedirs(out, exist_ok=True)
    log(f"{name}: 600 s pre-soak")
    calib_run(f"python3 {HERE}/sustain.py {LFM} 600 {out}/presoak.jsonl tg", os.path.join(out, "presoak_energy.txt"))
    return bench_run(name, note, False)


def tasks_run(name, note, cool, repeats):
    """One results dir for the harness (attempts.jsonl) + one energy trace per model."""
    out = os.path.join(CD, name)
    os.makedirs(out, exist_ok=True)
    conditions(os.path.join(out, "conditions.txt"), note)
    run_id = os.path.relpath(out, os.path.join(ROOT, "results"))
    ok = True
    for mid, base in MODELS.items():
        tr = os.path.join(out, f"{base}_tasks_r{repeats-1}_energy.txt")
        if os.path.exists(tr) and os.path.getsize(tr) > 1000 and "\n== run" in open(tr).read():
            continue
        if cool:
            cd = cooldown(f"{name}/{mid}")
        else:
            log(f"{name}/{mid}: heater 180 s")
            calib_run(f"python3 {HERE}/sustain.py {LFM} 180 {out}/heater_{base}_r{repeats-1}.jsonl tg",
                      os.path.join(out, f"heater_{base}_r{repeats-1}_energy.txt"))
            cd = {"heater": True, **therm()}
        json.dump(cd, open(os.path.join(out, f"pre_{base}_r{repeats-1}.json"), "w"))
        # harness console to its own file: sharing calib's stdout splices text into TS lines
        rc = calib_run(f"caffeinate -i python3 -m harness.core.run --run-id {run_id} --models {mid} --repeats {repeats} "
                       f">> {out}/harness_console.log 2>&1", tr)
        log(f"{name}/{mid}: tasks rc={rc}")
        ok &= rc == 0
    return ok


def soak(name):
    out = os.path.join(CD, name)
    os.makedirs(out, exist_ok=True)
    conditions(os.path.join(out, "conditions.txt"), "sustained decode soak")
    # 1) 20 min LFM2.5 decode (the realistic sustained workload)
    calib_run(f"python3 {HERE}/sustain.py {LFM} 1200 {out}/soak1_lfm_tg.jsonl tg", os.path.join(out, "soak1_lfm_tg_energy.txt"))
    rows = [json.loads(l) for l in open(f"{out}/soak1_lfm_tg.jsonl") if "avg_ts" in l]
    first = sum(r["avg_ts"] for r in rows[:3]) / 3
    last = sum(r["avg_ts"] for r in rows[-3:]) / 3
    th = therm()
    log(f"{name}: soak1 tok/s first3 {first:.2f} last3 {last:.2f} ({100*(last/first-1):+.1f}%), {th}")
    if last / first > 0.97 and th["therm"] == 0:
        # 2) no clear throttling yet: heavier heater (Qwen prefill, highest power), then decode again
        log(f"{name}: no clear throttle; 15 min Qwen pp512 heater, then 5 min LFM decode")
        calib_run(f"python3 {HERE}/sustain.py {QWEN} 900 {out}/soak2_qwen_pp.jsonl pp", os.path.join(out, "soak2_qwen_pp_energy.txt"))
        calib_run(f"python3 {HERE}/sustain.py {LFM} 300 {out}/soak3_lfm_tg.jsonl tg", os.path.join(out, "soak3_lfm_tg_energy.txt"))
        rows3 = [json.loads(l) for l in open(f"{out}/soak3_lfm_tg.jsonl") if "avg_ts" in l]
        if rows3:
            log(f"{name}: soak3 LFM tok/s mean {sum(r['avg_ts'] for r in rows3)/len(rows3):.2f} vs soak1 first3 {first:.2f}; {therm()}")
    return True


def main():
    global CD
    CD = os.path.abspath(sys.argv[1])
    hours = float(sys.argv[sys.argv.index("--hours") + 1]) if "--hours" in sys.argv else 4.5
    os.makedirs(CD, exist_ok=True)
    sp = os.path.join(CD, "state.json")
    st = json.load(open(sp)) if os.path.exists(sp) else {"t0": time.time(), "done": []}
    json.dump(st, open(sp, "w"))
    deadline = st["t0"] + hours * 3600
    caf = subprocess.Popen(["caffeinate", "-dis", "-w", str(os.getpid())])  # keep display on (fixed backlight) + awake
    # -d alone did NOT hold the display state (it toggled on/off, D-061); pulse "user active" to keep it on
    import threading
    def keep_display():
        while True:
            subprocess.run(["caffeinate", "-u", "-t", "2"], capture_output=True)
            time.sleep(20)
    threading.Thread(target=keep_display, daemon=True).start()
    log(f"campaign start/resume, done={st['done']}, deadline {time.strftime('%H:%M', time.localtime(deadline))}")

    steps = [
        ("A1_cool_bench_1", lambda: bench_run("A1_cool_bench_1", "cool run 1", True)),
        ("A1_cool_bench_2", lambda: bench_run("A1_cool_bench_2", "cool run 2", True)),
        ("A1_cool_bench_3", lambda: bench_run("A1_cool_bench_3", "cool run 3", True)),
        ("A3_cool_permodel_1", lambda: bench_permodel("A3_cool_permodel_1", "cooldown before each model")),
        ("A2_cool_tasks_r0", lambda: tasks_run("A2_cool_tasks", "cool task suite", True, 1)),
        ("B_soak", lambda: soak("B_soak")),
        ("C1_hot_bench_1", lambda: bench_run("C1_hot_bench_1", "hot run 1 (right after soak)", False)),
        ("C2_hot_tasks_r0", lambda: tasks_run("C2_hot_tasks", "hot task suite (3 min heater per model)", False, 1)),
    ]
    k = 1
    while len(steps) < 40:  # extras, alternating; each gated by the deadline below
        steps += [
            (f"X_cool_tasks_r{k}", (lambda k=k: lambda: tasks_run("A2_cool_tasks", f"cool task suite repeat {k}", True, k + 1))()),
            (f"X_hot_tasks_r{k}", (lambda k=k: lambda: tasks_run("C2_hot_tasks", f"hot task suite repeat {k}", False, k + 1))()),
            (f"X_cool_permodel_{k+1}", (lambda k=k: lambda: bench_permodel(f"A3_cool_permodel_{k+1}", "cooldown before each model"))()),
            (f"X_hot_bench_{k+1}", (lambda k=k: lambda: hot_bench_soaked(f"C1_hot_bench_{k+1}", f"hot run {k+1} (after 10 min soak)"))()),
        ]
        k += 1
    est = {"bench": 20 * 60, "tasks": 45 * 60, "soak": 45 * 60}
    for name, fn in steps:
        if name in st["done"]:
            continue
        kind = "tasks" if "tasks" in name else "soak" if "soak" in name else "tasks" if "permodel" in name else "bench"
        if time.time() + est[kind] > deadline:
            log(f"deadline: skipping {name} and the rest")
            break
        log(f"== {name}")
        ok = fn()
        st["done"].append(name)
        json.dump(st, open(sp, "w"))
        log(f"PHASE DONE {name} ok={ok}")
        git_push(f"Energy campaign: {name}{'' if ok else ' (with failures)'}")
    log("CAMPAIGN END")
    git_push("Energy campaign: end")
    caf.terminate()


if __name__ == "__main__":
    main()
