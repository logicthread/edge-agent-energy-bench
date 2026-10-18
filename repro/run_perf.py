#!/usr/bin/env python3
"""Run the timed workload (repro/perf.py) under the energy tracer, one configuration at a time.

usage: .venv-repro/bin/python repro/run_perf.py <model:fmt> [<model:fmt> ...] [--seed 0]

Before each configuration: refuse to start while another GPU or network job is running (llama-*, the quantization
study, model downloads), then cool down (thermal state nominal and SoC max <= 50 C, 120-900 s, outcome logged; same
rule as tools/quant/energy.py). Configurations run in a seeded random order (R-008; the paper's order was fixed).
Writes perf/<model>__<fmt>.json (from perf.py), perf/<model>__<fmt>_energy.txt (trace), perf/<model>__<fmt>_pre.json
(cooldown + pmset + thermal state). Skips configurations whose trace is complete.
"""
import json, os, random, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common as C  # noqa: E402

EC = os.path.join(ROOT, "tools", "energy_calib")
CALIB = os.path.join(EC, "calib")
ENV = {**os.environ, "CALIB_TKEYS": open(os.path.join(EC, "tkeys.txt")).read().strip()}
BUSY = ["llama-server", "llama-perplexity", "llama-bench", "llama-quantize", "tools/quant/", "fetch_models.py",
        "repro/quality.py", "curl -sSL"]


def therm():
    out = subprocess.run([CALIB, "therm"], capture_output=True, text=True, env=ENV).stdout
    return {k: float(v) for k, v in (kv.split("=") for kv in out.split())}


def busy():
    return [p for p in BUSY if subprocess.run(["pgrep", "-f", p], capture_output=True).returncode == 0]


def cooldown():
    t0 = time.time()
    while True:
        th, el = therm(), time.time() - t0
        if el >= 120 and th["therm"] == 0 and th["tmax"] <= 50.0:
            return {"reached": True, "secs": el, **th}
        if el >= 900:
            return {"reached": False, "secs": el, **th}
        time.sleep(15)


def main():
    a = sys.argv[1:]
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 0
    confs = [x.split(":") for x in a if ":" in x]
    random.Random(seed).shuffle(confs)
    d = os.path.join(C.RUN, "perf")
    os.makedirs(d, exist_ok=True)
    log = open(os.path.join(d, "run_perf.log"), "a")
    print(f"[{time.strftime('%T')}] order (seed {seed}): {confs}", file=log, flush=True)
    for m, f in confs:
        tr = os.path.join(d, f"{m}__{f}_energy.txt")
        if os.path.exists(tr) and "\n== run" in open(tr).read() and os.path.exists(os.path.join(d, f"{m}__{f}.json")):
            continue
        while b := busy():
            print(f"[{time.strftime('%T')}] waiting, busy: {b}", file=log, flush=True)
            time.sleep(60)
        cd = cooldown()
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        json.dump(dict(cooldown=cd, pmset=batt, start=time.strftime("%Y-%m-%dT%H:%M:%S%z")),
                  open(os.path.join(d, f"{m}__{f}_pre.json"), "w"), indent=1)
        if f.startswith("mlx-"):  # M4-native groups: same workload and output format, own runtime
            cmd = f"{ROOT}/.venv-mlx/bin/python {HERE}/mlx_group.py perf {m} {f} 2>>{d}/{m}__{f}.stderr.log"
        elif f.startswith("gguf-"):
            cmd = f"{ROOT}/.venv-repro/bin/python {HERE}/llamacpp_group.py perf {m} {f} 2>>{d}/{m}__{f}.stderr.log"
        else:
            cmd = f"{ROOT}/.venv-repro/bin/python {HERE}/perf.py {m} {f} 2>>{d}/{m}__{f}.stderr.log"
        with open(tr, "w") as fh:
            rc = subprocess.run([CALIB, "run", cmd], stdout=fh, stderr=subprocess.STDOUT, env=ENV, cwd=ROOT).returncode
        print(f"[{time.strftime('%T')}] {m}:{f} rc={rc} cooldown={cd['reached']} tmax={cd['tmax']}", file=log, flush=True)


if __name__ == "__main__":
    main()
