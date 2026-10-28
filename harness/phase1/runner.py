#!/usr/bin/env python3
"""Phase 1 runner (M4): heat soak, then (config × thinking mode) runs over the 400 frozen tasks until paused.

usage (system python3, from the repo root):
  python3 -m harness.phase1.runner soak   [--out DIR]          heat the Air to its throttled steady state (D-079)
  python3 -m harness.phase1.runner run    [--out DIR] [--sets final|dev] [--configs id,id] [--passes N]
  python3 -m harness.phase1.runner status [--out DIR]
  python3 -m harness.phase1.runner report [--out DIR]
  pause: touch work/phase1/PAUSE   (finishes the current task, stops the server, exits; `run` again resumes)

Queue (D-085): staged configs ordered by bit-width (4-bit, 8-bit, 16-bit, then MLX), thinking off before on,
pass 1 for all, then pass 2. Each (pass, config, mode) runs as `calib run "<runner run-one …>"`, so one energy
trace (IOReport + SMC PSTR, tools/energy_calib/calib) covers server load and every task; `report` integrates
energy per task and per model call over the recorded epoch windows.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import json
import os
import shlex
import signal
import statistics as st
import subprocess
import sys
import threading
import time
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from harness.phase1 import drivers as D  # noqa: E402
from harness.phase1.backends import CTX, LlamaServer, MlxServer  # noqa: E402
from harness.phase1.metrics import pct, wilson  # noqa: E402
from harness.phase1 import nvprobe as NV  # noqa: E402  (imports nothing NVIDIA until called)

EC = os.path.join(ROOT, "tools", "energy_calib")
CALIB = os.path.join(EC, "calib")
CALIB_ENV = {**os.environ, "CALIB_TKEYS": open(os.path.join(EC, "tkeys.txt")).read().strip()}
VARIANTS = os.path.join(ROOT, "configs", "phase1-variants.json")
STAGED = os.path.join(ROOT, "models", "phase1")
BENCH = os.path.join(ROOT, "benchmarks", "phase1")
PAUSE = os.path.join(ROOT, "work", "phase1", "PAUSE")
# second M4 unit (D-087) writes its own folder: PHASE1_OUT=results/2026-10-27_phase1_m4b
MAC = sys.platform == "darwin"
# m4 = Apple M4 Air (calib/IOReport energy); rtx = Linux + NVIDIA (NVML energy, D-088). Same configs/weights/protocol.
DEVICE = os.environ.get("PHASE1_DEVICE", "m4" if MAC else "rtx")
DEFAULT_OUT = os.path.join(ROOT, os.environ.get("PHASE1_OUT", os.path.join("results", f"2026-10-27_phase1_{DEVICE}")))
SETS = {"final": ["single_turn_200", "multi_turn_200"], "dev": ["dev_single_turn_20", "dev_multi_turn_20"]}
TEMPLATE = {"minicpm5-2b": "minicpm5-2b", "lfm25-2.6b": "lfm25-2.6b", "granite42-3b": "granite42-3b",
            "nemotron3-nano-4b": "nemotron3-nano-4b", "qwen3-8b": "qwen3-8b", "lfm3-1.7b": "lfm3-1.7b"}
SINGLE_CATS = {"simple_python", "multiple", "parallel", "parallel_multiple", "live_simple", "live_multiple",
               "live_parallel", "live_parallel_multiple", "irrelevance", "live_irrelevance"}
TIED = {"lfm25-2.6b", "lfm3-1.7b"}  # tie_word_embeddings=true -> D-065 token_embd placement (llama.cpp only)
MIN_BATT = 15

# ------------------------------------------------------------------------------------------------ helpers
libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib") if MAC else None


class _RU(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16), ("u", ctypes.c_uint64 * 64)]


def footprint(pid):
    """(current, lifetime max) memory of the server in bytes.
    M4: kernel phys_footprint (unified memory; as tools/energy_calib/footprint.py).
    RTX: GPU memory held by the process (nvidia-smi) + host RSS (now) / host VmHWM (max); GPU memory of llama-server
    is allocated at load (weights, KV, compute buffers) and does not grow, so its current value is also its max."""
    if not MAC:
        if pid is None:
            return None, None
        try:
            stat = dict(l.split(":", 1) for l in open(f"/proc/{pid}/status") if ":" in l)
        except OSError:
            return None, None
        kb = lambda k: int(stat[k].split()[0]) * 1024 if k in stat else 0
        gpu = NV.proc_gpu_mem(pid) or 0
        return gpu + kb("VmRSS"), gpu + kb("VmHWM")
    buf = _RU()
    if pid is None or libc.proc_pid_rusage(pid, 6, ctypes.byref(buf)) != 0:
        return None, None
    return buf.u[7], buf.u[28]


def therm():
    if not MAC:
        return NV.therm()
    out = subprocess.run([CALIB, "therm"], capture_output=True, text=True, env=CALIB_ENV).stdout
    try:
        return {k: float(v) for k, v in (kv.split("=") for kv in out.split())}
    except ValueError:
        return {"raw": out.strip()}


def batt():
    if not MAC:
        return "n/a (desktop)", None, True
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    pct_ = int(out.split("%")[0].split()[-1]) if "%" in out else None
    return out.strip(), pct_, "AC Power" in out


def host():
    """Which physical machine (D-087: two M4 Airs; D-088: RTX box). Serials are hashed, not stored."""
    sh = lambda *a: subprocess.run(list(a), capture_output=True, text=True).stdout.strip()
    if not MAC:
        cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
        g = NV.gpu_info()
        return {"hostname": sh("hostname"), "cpu": cpu, "memsize": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
                "kernel": sh("uname", "-r"), "os": sh("sh", "-c", ". /etc/os-release 2>/dev/null; echo $PRETTY_NAME"),
                "gpu": {k: v for k, v in g.items() if k != "uuid"},
                "gpu_uuid_sha256_12": hashlib.sha256((g.get("uuid") or "").encode()).hexdigest()[:12]}
    sh = lambda *a: subprocess.run(list(a), capture_output=True, text=True).stdout.strip()
    serial = next((l.split(":", 1)[1].strip() for l in sh("system_profiler", "SPHardwareDataType").splitlines()
                   if "Serial Number" in l), "")
    return {"hostname": sh("scutil", "--get", "LocalHostName") or sh("hostname"), "hw_model": sh("sysctl", "-n", "hw.model"),
            "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"), "memsize": int(sh("sysctl", "-n", "hw.memsize") or 0),
            "macos": sh("sw_vers", "-productVersion"), "serial_sha256_12": hashlib.sha256(serial.encode()).hexdigest()[:12]}


def conditions(path, note):
    if not MAC:
        with open(path, "w") as f:
            json.dump({"date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "epoch": time.time(), "note": note, "therm": therm(),
                       "host": host(), "load_avg": os.getloadavg()}, f, indent=1)
        return
    b, _, _ = batt()
    lpm = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
    lpm = next((l.split()[-1] for l in lpm.splitlines() if "lowpowermode" in l), "?")
    with open(path, "w") as f:
        json.dump({"date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "epoch": time.time(), "note": note, "pmset_batt": b,
                   "lowpowermode": lpm, "therm": therm(), "host": host(),
                   "brightness": os.environ.get("PHASE1_BRIGHTNESS", "user-set (recorded by the operator)")}, f, indent=1)


def log(out, msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(out, "runner.log"), "a") as f:
        f.write(line + "\n")


def jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def downloads_running():
    me = os.getpid()
    out = subprocess.run(["pgrep", "-fl", "stage_variant.py|huggingface|hf download|curl .*huggingface"],
                         capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if l and not l.startswith(f"{me} ")]


# ------------------------------------------------------------------------------------------------ queue
def queue(passes=2, only=None, modes=None):
    v = json.load(open(VARIANTS))
    models = v["models"]
    bits = lambda c: (3 if c["runtime"].startswith("mlx") else
                      0 if "4" in c["family"].split()[0] or "Q4" in c["family"] else
                      1 if "8" in c["family"].split()[0] else 2)
    cfgs = [c for c in v["configs"] if c["device"] == "m4" and "*" not in c["id"]
            and os.path.exists(os.path.join(STAGED, c["id"], "STAGED.json"))]
    if DEVICE == "rtx":  # same GGUF files as the m4-gguf configs ("rtx-gguf-*" in the matrix); CUDA build of b11146
        cfgs = [dict(c, id=c["id"].replace("m4-", "rtx-", 1), device="rtx", staged_id=c["id"],
                     runtime=c["runtime"].replace("Metal", "CUDA")) for c in cfgs if c["id"].startswith("m4-gguf-")]
    if only:
        cfgs = [c for c in cfgs if c["id"] in only or c.get("staged_id") in only]
    model_order = list(models)
    cfgs.sort(key=lambda c: (bits(c), model_order.index(c["model"]), c["id"]))
    q = []
    for p in range(1, passes + 1):
        for c in cfgs:
            for mode in sorted(models[c["model"]]["thinking_modes"], key=lambda m: m != "off"):
                if modes and mode not in modes:
                    continue
                q.append({"pass": p, "config": c, "mode": mode, "key": f"p{p}__{c['id']}__think-{mode}"})
    return q


def subset_ids(subset):
    """Frozen task-id subset (benchmarks/phase1/<subset>.json, D-086), or None for the full sets."""
    if not subset:
        return None
    return set(json.load(open(os.path.join(BENCH, f"{subset}.json")))["task_ids"])


def tasks_for(sets, subset=None):
    out = []
    for name in SETS[sets]:
        recs = jsonl(os.path.join(BENCH, f"{name}.jsonl"))
        gold = {g["task_id"]: g for g in jsonl(os.path.join(BENCH, "answers", f"{name}.jsonl"))}
        out += [(name, r, gold[r["task_id"]]) for r in recs]
    order = {"bfcl_ast": 0, "bfcl_irrelevance": 0, "bfcl_multi_turn_state_and_response": 1, "tau2_reward_basis": 2}
    keep = subset_ids(subset)
    if keep is not None:
        out = [x for x in out if x[1]["task_id"] in keep]
    only = os.environ.get("PHASE1_TASK_IDS")  # dev smoke only: comma-separated task ids
    if only:
        if sets != "dev":
            sys.exit("PHASE1_TASK_IDS is for dev smoke runs only")
        out = [x for x in out if x[1]["task_id"] in only.split(",")]
    return sorted(out, key=lambda x: (order[x[1]["scoring"]], x[0], x[1]["task_id"]))


# ------------------------------------------------------------------------------------------------ run-one
def run_one(out, key, sets, subset=None):
    item = next(x for x in queue(passes=int(key.split("__")[0][1:])) if x["key"] == key)
    cfg, mode = item["config"], item["mode"]
    rd = os.path.join(out, key)
    os.makedirs(rd, exist_ok=True)
    attempts_path, tr_path = os.path.join(rd, "attempts.jsonl"), os.path.join(rd, "transcripts.jsonl")
    done = {a["task_id"] for a in jsonl(attempts_path)}
    model = cfg["model"]
    sdir = os.path.join(STAGED, cfg.get("staged_id", cfg["id"]))
    template = os.path.join(ROOT, "configs", "chat_templates", TEMPLATE[model] + ".jinja")
    tkw = {} if mode == "on" and model == "lfm25-2.6b" else {"enable_thinking": mode == "on"}
    if cfg["runtime"].startswith("mlx"):
        server = MlxServer(os.path.join(rd, "server.log"))
        t_load0 = time.time()
        load_s = server.start(sdir, template)
    else:
        server = LlamaServer(os.path.join(rd, "server.log"), cfg.get("llama_build"))
        t_load0 = time.time()
        load_s = server.start(os.path.join(sdir, cfg["file"]), template, model in TIED)
    t_ready = time.time()
    fp_after_load = footprint(server.pid())[0]
    meta = {"key": key, "pass": item["pass"], "config": cfg, "thinking_mode": mode, "template_kwargs": tkw,
            "template": os.path.relpath(template, ROOT), "ctx": CTX, "server_cmd": server.cmd, "runtime_version": server.version(),
            "staged": json.load(open(os.path.join(sdir, "STAGED.json"))), "sets": sets,
            "load": {"t_start": t_load0, "t_ready": t_ready, "load_s": load_s},
            "footprint_after_load_bytes": fp_after_load, "host": host(), "git_commit": subprocess.run(
                ["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    bfcl = D.Worker(".venv-bfcl", "bfcl_worker.py", os.path.join(rd, "bfcl_worker.log"))
    tau2 = D.Worker(".venv-tau2", "tau2_worker.py", os.path.join(rd, "tau2_worker.log"))
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *a: stop.update(flag=True))
    paused = False
    try:
        for set_name, rec, gold in tasks_for(sets, subset):
            if rec["task_id"] in done:
                continue
            if stop["flag"] or os.path.exists(PAUSE):
                paused = True
                break
            ctx = D.Ctx(server, tkw, bfcl, tau2)
            server.reset_cache()  # prefix cache never crosses tasks (D-085)
            uid = f"{key}__{rec['task_id']}__{uuid.uuid4().hex[:6]}"
            t0 = time.time()
            ctx.deadline = t0 + D.TASK_WALL_CAP_S
            try:
                if rec["scoring"] in ("bfcl_ast", "bfcl_irrelevance"):
                    res = D.run_bfcl_single(ctx, rec, gold)
                elif rec["source"] == "bfcl_v4":
                    res = D.run_bfcl_multi(ctx, rec, gold, uid)
                else:
                    res = D.run_telecom(ctx, rec, gold, uid)
            except D.TaskEnd as e:
                res = {"success": False, "failure": e.failure, "score": {"detail": e.detail}}
            except Exception as e:  # noqa: BLE001  runtime problem: record it, keep going
                res = {"success": False, "failure": "runtime_error", "score": {"detail": f"{type(e).__name__}: {e}"[:1000]}}
                if server.proc is None or server.proc.poll() is not None:
                    log(out, f"{key}: server died during {rec['task_id']}; restarting")
                    server.start(os.path.join(sdir, cfg["file"]), template, model in TIED) if isinstance(server, LlamaServer) \
                        else server.start(sdir, template)
            t1 = time.time()
            steps = ctx.steps
            model_time = sum(s.get("latency_s") or 0 for s in steps)
            toks = lambda k: sum(s.get(k) or 0 for s in steps)
            itl_w = [(s["itl_mean_ms"], s["streamed_tokens"]) for s in steps if s.get("itl_mean_ms")]
            fp_now = footprint(server.pid())
            row = {"key": key, "pass": item["pass"], "config": cfg["id"], "model": model, "runtime": cfg["runtime"],
                   "family": cfg["family"], "label": cfg["label"], "thinking": mode, "set": set_name,
                   "task_id": rec["task_id"], "source": rec["source"], "category": rec["source_category"],
                   "kind": rec["kind"], "source_id": rec["source_id"], **res,
                   "t_start": t0, "t_end": t1, "task_latency_s": round(t1 - t0, 4), "model_time_s": round(model_time, 4),
                   "env_time_s": round(t1 - t0 - model_time, 4), "n_calls": len(steps),
                   "n_tool_calls": sum(s.get("n_calls") or 0 for s in steps),
                   "n_schema_invalid_calls": sum(s.get("n_schema_invalid") or 0 for s in steps),
                   "prompt_tokens": toks("prompt_tokens"), "completion_tokens": toks("completion_tokens"),
                   "reasoning_tokens": toks("reasoning_tokens"), "max_context_used": max([s.get("context_used") or 0 for s in steps] or [0]),
                   "ttft_first_s": steps[0].get("ttft_s") if steps else None,
                   "ttft_mean_s": round(st.mean([s["ttft_s"] for s in steps if s.get("ttft_s")]), 4) if any(s.get("ttft_s") for s in steps) else None,
                   "itl_mean_ms": round(sum(a * b for a, b in itl_w) / sum(b for _, b in itl_w), 3) if itl_w else None,
                   "decode_tok_s_median": st.median([s["decode_tok_s"] for s in steps if s.get("decode_tok_s")]) if any(s.get("decode_tok_s") for s in steps) else None,
                   "prefill_tok_s_median": st.median([s["prefill_tok_s"] for s in steps if s.get("prefill_tok_s")]) if any(s.get("prefill_tok_s") for s in steps) else None,
                   "footprint_now_bytes": fp_now[0], "footprint_lifetime_max_bytes": fp_now[1], "steps": steps}
            with open(attempts_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            with open(tr_path, "a") as f:
                f.write(json.dumps({"key": key, "task_id": rec["task_id"], "transcript": ctx.transcript}) + "\n")
    finally:
        meta["footprint_lifetime_max_bytes"] = footprint(server.pid())[1]
        meta["t_stop"] = time.time()
        meta["paused"] = paused
        server.stop()
        bfcl.close()
        tau2.close()
        with open(os.path.join(rd, f"run_{int(meta['t_stop'])}.json"), "w") as f:
            json.dump(meta, f, indent=1, default=str)
    return 3 if paused else 0


# ------------------------------------------------------------------------------------------------ orchestration
class _NoAwake:
    def terminate(self):
        pass


def keep_awake():
    if not MAC:  # desktop: disable suspend in the OS settings instead (runbook)
        return _NoAwake()
    caf = subprocess.Popen(["caffeinate", "-dis", "-w", str(os.getpid())])

    def pulse():  # -d alone did not hold the display state (D-061)
        while True:
            subprocess.run(["caffeinate", "-u", "-t", "2"], capture_output=True)
            time.sleep(20)
    threading.Thread(target=pulse, daemon=True).start()
    return caf


def energy_wrap(cmd, trace):
    """argv that runs `cmd` under the platform energy probe. M4: calib prints the trace to stdout (-> trace file).
    RTX: nvprobe writes the JSONL trace itself (stdout then only carries the probe's own messages)."""
    if MAC:
        return [CALIB, "run", cmd]
    return [sys.executable, "-m", "harness.phase1.nvprobe", "run", "--out", trace + ("" if trace.endswith(".jsonl") else ".jsonl"),
            "--", cmd]


def commit(out, msg):
    subprocess.run(["git", "-C", ROOT, "add", out], check=False, capture_output=True)
    subprocess.run(["git", "-C", ROOT, "commit", "-q", "-m", f"{msg}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"],
                   capture_output=True, text=True)  # local only: no push while measuring (network = energy noise)


def run(out, sets, only, passes, modes=None, subset=None, list_only=False):
    os.makedirs(out, exist_ok=True)
    q = queue(passes, only, modes)
    want = {r["task_id"] for _, r, _ in tasks_for(sets, subset)}
    n_tasks = len(want)
    if list_only:
        for item in q:
            done = {a["task_id"] for a in jsonl(os.path.join(out, item["key"], "attempts.jsonl"))}
            print(f"{item['key']:52} remaining {len(want - done):3}/{n_tasks}")
        return
    if downloads_running():
        sys.exit(f"refusing to start: downloads running ({downloads_running()}) (D-082)")
    caf = keep_awake()
    log(out, f"queue: {len(q)} runs, sets={sets}, subset={subset}: " + ", ".join(x["key"] for x in q))
    for item in q:
        rd = os.path.join(out, item["key"])
        if not (want - {a["task_id"] for a in jsonl(os.path.join(rd, "attempts.jsonl"))}):
            continue
        if os.path.exists(PAUSE):
            log(out, "PAUSE file present: stopping before " + item["key"])
            break
        _, pct_, ac = batt()
        if not ac and pct_ is not None and pct_ < MIN_BATT:
            log(out, f"on battery at {pct_}%: stopping before {item['key']}")
            break
        os.makedirs(rd, exist_ok=True)
        conditions(os.path.join(rd, f"conditions_before_{int(time.time())}.json"), item["key"])
        cmd = (f"{shlex.quote(sys.executable)} -m harness.phase1.runner run-one --out {shlex.quote(out)} --key {item['key']} "
               f"--sets {sets}" + (f" --subset {subset}" if subset else ""))
        trace = os.path.join(rd, f"energy_trace_{int(time.time())}.{'txt' if MAC else 'jsonl'}")
        log(out, f"start {item['key']}")
        with open(trace if MAC else trace[:-len(".jsonl")] + ".probe.log", "w") as f:
            rc = subprocess.run(energy_wrap(cmd + f" >> {shlex.quote(os.path.join(rd, 'console.log'))} 2>&1", trace),
                                stdout=f, stderr=subprocess.STDOUT, env=CALIB_ENV, cwd=ROOT).returncode
        conditions(os.path.join(rd, f"conditions_after_{int(time.time())}.json"), item["key"])
        a = [x for x in jsonl(os.path.join(rd, "attempts.jsonl")) if x["task_id"] in want]
        log(out, f"end {item['key']}: calib rc={rc}, {len(a)}/{n_tasks} tasks, {sum(x['success'] for x in a)} successes")
        commit(out, f"Phase 1 {DEVICE.upper()}: {item['key']} ({len(a)}/{n_tasks} {subset or 'final'} tasks)")
        if os.path.exists(PAUSE):
            log(out, "paused")
            break
    caf.terminate()


# ------------------------------------------------------------------------------------------------ soak
def soak(out, min_s=900, block_s=300, max_s=3600):
    """Sustained decode until throttled steady state: >= min_s, then stop when the last block's tok/s is within
    ±2% of the previous block's and the max SoC temperature moved < 1 °C (cap max_s)."""
    os.makedirs(out, exist_ok=True)
    if downloads_running():
        sys.exit("refusing to soak while downloads run (D-082)")
    caf = keep_awake()
    sd = os.path.join(out, f"soak_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(sd)
    model = os.path.join(STAGED, "m4-gguf-lfm25-q4_k_m", "LFM2.5-2.6B-Q4_K_M.gguf")
    conditions(os.path.join(sd, "conditions_before.json"), "heat soak")
    t0, blocks = time.time(), []
    while True:
        secs = min_s if not blocks else block_s
        jl = os.path.join(sd, "soak.jsonl")
        n0 = len(jsonl(jl))
        tpath = os.path.join(sd, f"trace_{len(blocks)}.txt")
        with open(tpath, "w") as f:
            subprocess.run(energy_wrap(f"python3 {EC}/sustain.py {model} {secs} {jl} tg", tpath + ".jsonl"), stdout=f,
                           stderr=subprocess.STDOUT, env=CALIB_ENV, cwd=ROOT)
        rows = jsonl(jl)[n0:]
        tail = [r for r in rows if "avg_ts" in r and r["t_end_epoch"] > time.time() - block_s - 30]
        th = therm()
        blocks.append({"tok_s": st.mean(r["avg_ts"] for r in tail) if tail else None, "therm": th, "t": time.time() - t0})
        log(out, f"soak block {len(blocks)}: tok/s {blocks[-1]['tok_s']}, {th}")
        if len(blocks) >= 2 and blocks[-1]["tok_s"] and blocks[-2]["tok_s"]:
            dv = abs(blocks[-1]["tok_s"] / blocks[-2]["tok_s"] - 1)
            dt = abs(blocks[-1]["therm"].get("tmax", 0) - blocks[-2]["therm"].get("tmax", 0))
            if dv <= 0.02 and dt < 1.0:
                log(out, f"soak: steady state after {time.time() - t0:.0f}s (Δtok/s {100 * dv:.1f}%, ΔTmax {dt:.1f} °C)")
                break
        if time.time() - t0 >= max_s:
            log(out, f"soak: cap {max_s}s reached without meeting the criterion; continuing (logged)")
            break
    json.dump(blocks, open(os.path.join(sd, "soak_blocks.json"), "w"), indent=1, default=str)
    conditions(os.path.join(sd, "conditions_after.json"), "heat soak end")
    caf.terminate()


# ------------------------------------------------------------------------------------------------ status / report
def status(out, sets="final", subset=None):
    want = {r["task_id"] for _, r, _ in tasks_for(sets, subset)}
    n = len(want)
    for item in queue(2):
        a = [x for x in jsonl(os.path.join(out, item["key"], "attempts.jsonl")) if x["task_id"] in want]
        if a:
            k = sum(x["success"] for x in a)
            print(f"{item['key']:58} {len(a):4}/{n}  success {k:4}  last {time.strftime('%H:%M', time.localtime(a[-1]['t_end']))}")
    print("PAUSE file present" if os.path.exists(PAUSE) else "running/idle (no PAUSE file)")


def report(out, subset=None):
    sys.path.insert(0, EC)
    import analyze as A  # noqa: E402
    import campaign_report as CR  # noqa: E402
    chans = A.calib(os.path.join(ROOT, "results", "2026-10-16_ac_campaign_bright0", "A1_cool_bench_1"), [])[0]["chans"]
    nv_mode = bool(glob.glob(os.path.join(out, "p*__*", "energy_trace_*.jsonl")))
    sub = subset_ids(subset)
    rows, runs = [], []
    for rd in sorted(glob.glob(os.path.join(out, "p*__*"))):
        if nv_mode:  # RTX: NVML energy counter traces (D-088)
            traces = [NV.load_trace(t) for t in sorted(glob.glob(os.path.join(rd, "energy_trace_*.jsonl")))]
            for t in traces:
                if t:
                    t["idle_pstr"], t["ts"] = t["idle_w"], [dict(x, _epoch=x["t"]) for x in t["ts"]]
        else:
            traces = [CR.load_trace(t, chans) for t in sorted(glob.glob(os.path.join(rd, "energy_trace_*.txt")))]
        traces = [t for t in traces if t]
        att = jsonl(os.path.join(rd, "attempts.jsonl"))
        if not att:
            continue
        floor = st.median([t["idle_pstr"] for t in traces]) if traces else None

        def energy(t0, t1):
            for tr in traces:
                if tr["ts"] and tr["ts"][0]["_epoch"] - 1 <= t0 and t1 <= tr["ts"][-1]["_epoch"] + 1:
                    return NV.integrate(tr, t0, t1, floor) if nv_mode else CR.integrate(tr, t0, t1, chans, (floor, floor))
            return None
        for a in att:
            e = energy(a["t_start"], a["t_end"])
            inf = [energy(s["t_send"], s["t_end"]) for s in a["steps"] if s.get("t_send")]
            inf = [x for x in inf if x]
            out_tok = a["completion_tokens"] or 0
            row = {k: a[k] for k in ("key", "pass", "config", "model", "runtime", "family", "label", "thinking", "set",
                                     "task_id", "source", "category", "success", "failure", "n_calls", "n_tool_calls",
                                     "prompt_tokens", "completion_tokens", "reasoning_tokens", "task_latency_s",
                                     "model_time_s", "env_time_s", "ttft_first_s", "ttft_mean_s", "itl_mean_ms",
                                     "decode_tok_s_median", "prefill_tok_s_median", "max_context_used")}
            row.update(e_task_raw_j=round(e["E_pstr"], 2) if e else None, e_task_above_floor_j=round(e["cE_pstr"], 2) if e else None,
                       e_task_gpu_j=round(e["dE_gpu"], 2) if e else None, e_task_dram_j=round(e["dE_dram"], 2) if e and e["dE_dram"] is not None else None,
                       e_task_cpu_rapl_j=round(e["E_cpu_rapl"], 2) if e and e.get("E_cpu_rapl") is not None else None,
                       e_infer_raw_j=round(sum(x["E_pstr"] for x in inf), 2) if inf else None,
                       e_infer_above_floor_j=round(sum(x["cE_pstr"] for x in inf), 2) if inf else None,
                       mean_power_w=round(e["E_pstr"] / max(a["task_latency_s"], 1e-9), 3) if e else None,
                       j_per_output_token=round(e["cE_pstr"] / out_tok, 4) if e and out_tok else None,
                       tmax_mean=round(e["tmax"], 1) if e else None, therm_frac=round(e["therm_frac"], 3) if e else None,
                       footprint_now_gib=round((a.get("footprint_now_bytes") or 0) / 2 ** 30, 3),
                       in_subset=(a["task_id"] in sub) if sub is not None else None)
            rows.append(row)
        metas = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(rd, "run_*.json")))]
        fpmax = max([m.get("footprint_lifetime_max_bytes") or 0 for m in metas] or [0])
        load_e = energy(metas[0]["load"]["t_start"], metas[0]["load"]["t_ready"]) if metas else None
        rr = [r for r in rows if r["key"] == os.path.basename(rd)]
        k, n = sum(r["success"] for r in rr), len(rr)
        ec = [r["e_task_above_floor_j"] for r in rr if r["e_task_above_floor_j"] is not None]
        lat = [r["task_latency_s"] for r in rr]
        runs.append({"key": os.path.basename(rd), "n": n, "success": k, "success_rate": round(k / n, 4) if n else None,
                     "wilson95": [round(x, 4) if x is not None else None for x in wilson(k, n)],
                     "peak_footprint_gib": round(fpmax / 2 ** 30, 3), "load_s": metas[0]["load"]["load_s"] if metas else None,
                     "load_energy_raw_j": round(load_e["E_pstr"], 1) if load_e else None,
                     "floor_w": round(floor, 3) if floor else None,
                     "j_per_task_above_floor": round(sum(ec) / len(ec), 2) if ec else None,
                     "j_per_success_above_floor": round(sum(ec) / k, 2) if ec and k else None,
                     "task_latency_p50_s": round(pct(lat, 50), 3) if lat else None, "task_latency_p90_s": round(pct(lat, 90), 3) if lat else None,
                     "context_overflow": sum(r["failure"] == "context_overflow" for r in rr),
                     "failures": {f: sum(r["failure"] == f for r in rr) for f in sorted({r["failure"] for r in rr if r["failure"]})}})
    with open(os.path.join(out, "tasks.csv"), "w") as f:
        if rows:
            cols = list(rows[0])
            f.write(",".join(cols) + "\n")
            for r in rows:
                f.write(",".join("" if r[c] is None else str(r[c]).replace(",", ";") for c in cols) + "\n")
    json.dump(runs, open(os.path.join(out, "runs.json"), "w"), indent=1)
    md = [f"# Phase 1 {DEVICE.upper()} runs (auto-generated by harness/phase1/runner.py report)\n",
          ("Energy = NVML GPU board energy counter over each task's epoch window, raw and above the trace's own idle floor "
           "(GPU board only; CPU package in tasks.csv when RAPL is readable; D-088). Peak memory = GPU memory of the server "
           "process + host VmHWM.\n") if nv_mode else
          "Energy = SMC PSTR integrated over each task's epoch window (lag-corrected), raw and above the trace's own idle floor "
          "(measured hot, D-079). Per-task rows: tasks.csv. Peak footprint = kernel lifetime-max phys_footprint of the server.\n",
          "| run | tasks | success | 95% CI | J/task | J/success | peak GiB | latency p50 / p90 s | overflow |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        md.append(f"| {r['key']} | {r['n']} | {r['success']} ({100 * (r['success_rate'] or 0):.1f}%) | {r['wilson95']} | "
                  f"{r['j_per_task_above_floor']} | {r['j_per_success_above_floor']} | {r['peak_footprint_gib']} | "
                  f"{r['task_latency_p50_s']} / {r['task_latency_p90_s']} | {r['context_overflow']} |")
    if sub is not None:  # identical tasks for every config: the comparable view (D-086)
        md += ["", f"## Subset `{subset}` ({len(sub)} tasks, identical for every run)", "",
               "| run | source | tasks | success | J/task | J/success | latency p50 s | overflow |", "|---|---|---|---|---|---|---|---|"]
        src_of = lambda r: "single_turn" if r["category"] in SINGLE_CATS else "telecom" if r["category"] == "telecom_solo" else "bfcl_multi"
        for key in dict.fromkeys(r["key"] for r in rows):
            rr = [r for r in rows if r["key"] == key and r["in_subset"]]
            for src in ("all", "single_turn", "bfcl_multi", "telecom"):
                sel = rr if src == "all" else [r for r in rr if src_of(r) == src]
                if not sel:
                    continue
                k = sum(r["success"] for r in sel)
                ec = [r["e_task_above_floor_j"] for r in sel if r["e_task_above_floor_j"] is not None]
                md.append(f"| {key} | {src} | {len(sel)} | {k} ({100 * k / len(sel):.1f}%) | "
                          f"{(sum(ec) / len(ec)) if ec else float('nan'):.1f} | {(sum(ec) / k) if ec and k else float('nan'):.1f} | "
                          f"{pct([r['task_latency_s'] for r in sel], 50):.1f} | {sum(r['failure'] == 'context_overflow' for r in sel)} |")
    open(os.path.join(out, "report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["soak", "run", "run-one", "status", "report"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--sets", default="final", choices=list(SETS))
    ap.add_argument("--configs", default=None)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--key", default=None)
    ap.add_argument("--subset", default=None, help="frozen task subset, e.g. subset_150 (D-086)")
    ap.add_argument("--modes", default=None, help="thinking modes to queue, e.g. on")
    ap.add_argument("--list", action="store_true", help="run: print the queue with remaining tasks, run nothing")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if a.cmd == "run-one":
        sys.exit(run_one(out, a.key, a.sets, a.subset))
    if a.cmd == "run":
        run(out, a.sets, a.configs.split(",") if a.configs else None, a.passes,
            a.modes.split(",") if a.modes else None, a.subset, a.list)
    elif a.cmd == "soak":
        soak(out)
    elif a.cmd == "status":
        status(out, a.sets, a.subset)
    else:
        report(out, a.subset)


if __name__ == "__main__":
    main()
