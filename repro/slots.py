#!/usr/bin/env python3
"""Hourly run slots for the paper reproduction: run one slot whenever the machine is free.

usage:
  .venv-repro/bin/python repro/slots.py plan            # print every slot, its jobs, estimates, status
  .venv-repro/bin/python repro/slots.py status          # one line per slot
  .venv-repro/bin/python repro/slots.py run [N]         # run the next N pending slots (default 1), then stop

Each job is idempotent: it is "done" when its output file exists, so a stopped slot (Ctrl-C, lid closed) resumes at
the first unfinished job next time. Estimates are from the SmolLM3 runs of 2026-10-17 (bf16 quality 4.9 min, NF4
quality 10.0 min), scaled by parameter count; timed runs include a 2-15 min cooldown.
Slot kinds:
  quality  no energy measured; may overlap downloads and other use of the machine's network
  energy   timed runs under the tracer; run_perf.py waits until no download / GPU job is running, then cools down.
           Plug in the charger and leave the machine alone for these.
Gemma-3-1B (gated, R-003) is not in the plan until a Hugging Face token is configured.
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common as C  # noqa: E402

PY, PYX = f"{ROOT}/.venv-repro/bin/python", f"{ROOT}/.venv-mlx/bin/python"
MODELS = ["smollm3", "falcon3", "granite4micro", "phi4mini", "qwen3"]
SCALE = {"smollm3": 1.0, "falcon3": 1.0, "granite4micro": 1.05, "phi4mini": 1.25, "qwen3": 1.35}  # ~params / 3.1B
Q = os.path.join(C.RUN, "quality")
P = os.path.join(C.RUN, "perf")
W = os.path.join(ROOT, "work", "repro")


def jobs():
    J = []
    # --- group T: their stack (Transformers + bitsandbytes on MPS)
    for m in MODELS:
        for f, est in (("bf16", 5), ("nf4", 10)):
            J.append(dict(id=f"T-quality-{m}-{f}", kind="quality", est=est * SCALE[m], needs=[m],
                          cmd=f"{PY} {HERE}/quality.py {m} {f}", out=f"{Q}/{m}__{f}.json"))
    J.append(dict(id="T-quality-smollm3-fp8", kind="quality", est=1, needs=["smollm3"],
                  cmd=f"{PY} {HERE}/quality.py smollm3 fp8", out=f"{Q}/smollm3__fp8.json"))
    for m in MODELS:
        for f, est in (("bf16", 9), ("nf4", 12)):
            J.append(dict(id=f"T-energy-{m}-{f}", kind="energy", est=est * SCALE[m], needs=[m],
                          cmd=f"{PY} {HERE}/run_perf.py {m}:{f}", out=f"{P}/{m}__{f}.json"))
    # --- group X: M4-native MLX (bf16, 8-bit, 4-bit; mlx_lm defaults group 64)
    for m in MODELS:
        J.append(dict(id=f"X-convert-{m}", kind="quality", est=4 * SCALE[m], needs=[m, "mlx"],
                      cmd=f"{PYX} {HERE}/mlx_group.py convert {m}", out=f"{W}/mlx/{m}__mlx-q4/config.json",
                      # conversions are intermediates: also done once every MLX result for the model exists
                      also=[f"{P}/{m}__{f}.json" for f in ("mlx-bf16", "mlx-q8", "mlx-q4")]))
        for f in ("mlx-bf16", "mlx-q8", "mlx-q4"):
            J.append(dict(id=f"X-quality-{m}-{f}", kind="quality", est=4 * SCALE[m], needs=[m, "mlx"],
                          cmd=f"{PYX} {HERE}/mlx_group.py quality {m} {f}", out=f"{Q}/{m}__{f}.json"))
    for m in MODELS:
        for f in ("mlx-bf16", "mlx-q8", "mlx-q4"):
            J.append(dict(id=f"X-energy-{m}-{f}", kind="energy", est=8 * SCALE[m], needs=[m, "mlx"],
                          cmd=f"{PY} {HERE}/run_perf.py {m}:{f}", out=f"{P}/{m}__{f}.json"))
    # --- group L: M4-native llama.cpp (BF16, Q8_0, Q4_K_M; strided PPL + KL vs BF16; no ARC, see DEVIATIONS)
    for m in MODELS:
        J.append(dict(id=f"L-convert-{m}", kind="quality", est=6 * SCALE[m], needs=[m],
                      cmd=f"{PY} {HERE}/llamacpp_group.py convert {m}", out=f"{W}/gguf/{m}__Q4_K_M.gguf"))
        J.append(dict(id=f"L-quality-{m}", kind="quality", est=9 * SCALE[m], needs=[m],
                      cmd=f"{PY} {HERE}/llamacpp_group.py quality {m}", out=f"{Q}/{m}__gguf-Q4_K_M.json"))
    for m in MODELS:
        for f in ("gguf-BF16", "gguf-Q8_0", "gguf-Q4_K_M"):
            J.append(dict(id=f"L-energy-{m}-{f}", kind="energy", est=7 * SCALE[m], needs=[m],
                          cmd=f"{PY} {HERE}/run_perf.py {m}:{f}", out=f"{P}/{m}__{f}.json"))
    return J


def slots(J, budget=60):
    """Pack jobs in order into slots of <= budget minutes, never mixing quality and energy jobs."""
    out, cur, t, kind = [], [], 0.0, None
    for j in J:
        if cur and (t + j["est"] > budget or j["kind"] != kind):
            out.append(cur)
            cur, t = [], 0.0
        cur.append(j)
        t += j["est"]
        kind = j["kind"]
    if cur:
        out.append(cur)
    # fold a short tail (< 20 min) into the previous slot of the same kind: one ~70 min slot beats a 10 min one
    merged = []
    for s in out:
        if merged and s[0]["kind"] == merged[-1][0]["kind"] and sum(j["est"] for j in s) < 20:
            merged[-1] += s
        else:
            merged.append(s)
    return merged


def ready(j):
    man = json.load(open(os.path.join(C.MODELS_DIR, "manifest.json"))) if os.path.exists(os.path.join(C.MODELS_DIR, "manifest.json")) else {}
    for n in j["needs"]:
        if n == "mlx":
            if not os.path.exists(PYX) or subprocess.run([PYX, "-c", "import mlx_lm"], capture_output=True).returncode:
                return False
        elif C.BY_SHORT[n] not in man:
            return False
    script = j["cmd"].split()[1]
    return os.path.exists(script)


def is_done(j):
    return os.path.exists(j["out"]) or ("also" in j and all(os.path.exists(x) for x in j["also"]))


def status_of(s):
    done = sum(is_done(j) for j in s)
    return "done" if done == len(s) else f"{done}/{len(s)} jobs done"


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    S = slots(jobs())
    if cmd in ("plan", "status"):
        tot = 0
        for i, s in enumerate(S, 1):
            est = sum(j["est"] for j in s)
            tot += est
            print(f"slot {i:2d}  {s[0]['kind']:7s}  ~{est:4.0f} min  {status_of(s):16s}  "
                  + (", ".join(j["id"] for j in s) if cmd == "plan" else f"{s[0]['id']} .. {s[-1]['id']}"))
        print(f"total ~{tot / 60:.1f} h in {len(S)} slots")
        return
    if cmd == "run":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        os.makedirs(W, exist_ok=True)
        log = open(os.path.join(W, "slots.log"), "a")
        for i, s in enumerate(S, 1):
            if n == 0:
                break
            if status_of(s) == "done":
                continue
            print(f"[{time.strftime('%F %T')}] slot {i} start ({s[0]['kind']})", file=log, flush=True)
            for j in s:
                if is_done(j):
                    continue
                if not ready(j):
                    print(f"[{time.strftime('%T')}]   skip {j['id']}: inputs not ready (download / env / script)", file=log, flush=True)
                    continue
                t0 = time.time()
                rc = subprocess.run(j["cmd"], shell=True, cwd=ROOT,
                                    stdout=open(os.path.join(W, f"{j['id']}.log"), "a"), stderr=subprocess.STDOUT).returncode
                print(f"[{time.strftime('%T')}]   {j['id']} rc={rc} {(time.time() - t0) / 60:.1f} min (est {j['est']:.0f})",
                      file=log, flush=True)
            print(f"[{time.strftime('%F %T')}] slot {i} end: {status_of(s)}", file=log, flush=True)
            n -= 1


if __name__ == "__main__":
    main()
