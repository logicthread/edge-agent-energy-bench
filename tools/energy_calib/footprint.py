#!/usr/bin/env python3
"""Peak memory footprint of llama-server per model (D-033), at 8K context with the context nearly full.

usage: python3 tools/energy_calib/footprint.py <out_dir> [configs] [model ...]
  configs   comma list (default as_run,d034); model = manifest id or a path to any .gguf (default: manifest)

For each model, two server configs:
  as_run    the flags the 2026-10-15/16 campaigns used (harness defaults: mmap'd weights, default prompt cache)
  d034      the proposed fixed flags (D-034): --load-mode none --cache-ram 0 --fit off -fa on -ctk f16 -ctv f16
  d065      d034 + token_embd placed on the GPU (-ot): with tied embeddings llama.cpp otherwise keeps a CPU copy for
            the lookup and a GPU copy for the output head (D-065)
Workload: one ~7.5K-token prompt + 256 generated tokens, then a second, different ~7.5K-token prompt (fills the
prompt cache in as_run). Recorded per run:
  footprint_gib   ri_lifetime_max_phys_footprint from proc_pid_rusage(RUSAGE_INFO_V6), read just before exit
                  (the kernel's lifetime maximum, so no sampling gap)
  rss_peak_gib    peak RSS sampled with ps every 0.2 s (what the campaigns logged)
  after_load_gib  phys_footprint right after the server became healthy
"""
import ctypes, hashlib, json, os, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SERVER = os.path.join(ROOT, "third_party/llama-b11146/llama-b11146/llama-server")
MODELS = json.load(open(os.path.join(ROOT, "models", "manifest.json")))
PORT = 8977
CTX = 8192
CONFIGS = {
    "as_run": [],
    "d034": ["--load-mode", "none", "--cache-ram", "0", "--fit", "off", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "--cache-reuse", "0"],
}
CONFIGS["d065"] = CONFIGS["d034"] + ["-ot", r"^token_embd\.weight=MTL0"]

libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
RUSAGE_INFO_V6 = 6


class RUsageV6(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16), ("u", ctypes.c_uint64 * 64)]


# offsets into the uint64 fields after ri_uuid (sys/resource.h, rusage_info_v6)
I_PHYS_FOOTPRINT, I_LIFETIME_MAX_PHYS = 7, 28


def rusage(pid):
    buf = RUsageV6()
    if libc.proc_pid_rusage(pid, RUSAGE_INFO_V6, ctypes.byref(buf)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    return buf.u[I_PHYS_FOOTPRINT], buf.u[I_LIFETIME_MAX_PHYS]


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def healthy():
    try:
        return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok"
    except Exception:
        return False


def make_prompt(seed, target):
    """Plain text of about `target` tokens, sized with the server's own tokenizer."""
    words = ("invoice receipt folder rename archive March vendor total amount tax quarter budget meeting draft "
             "calendar photo duplicate resume report summary table column value date telecom cafe").split()
    text, k = "", 0
    while True:
        chunk = " ".join(words[(seed * 7 + k * 3 + j) % len(words)] for j in range(400))
        cand = text + f"\nSection {seed}.{k}: " + chunk
        n = len(post("/tokenize", {"content": cand})["tokens"])
        if n > target:
            return text, len(post("/tokenize", {"content": text})["tokens"])
        text, k = cand, k + 1


def run(mid, cfg):
    m = MODELS.get(mid) or {"path": os.path.abspath(mid), "bytes": os.path.getsize(mid)}
    mid = mid if mid in MODELS else os.path.basename(mid)
    cmd = [SERVER, "-m", m["path"], "-c", str(CTX), "--host", "127.0.0.1", "--port", str(PORT), "-ngl", "99", "-np", "1",
           "--seed", "0"] + CONFIGS[cfg]
    log = open(os.path.join(OUT, f"server-{mid}-{cfg}.log"), "w")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    rss = [0]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            o = subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)], capture_output=True, text=True).stdout.strip()
            rss[0] = max(rss[0], int(o or 0))
            time.sleep(0.2)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    t0 = time.time()
    while not healthy():
        if p.poll() is not None or time.time() - t0 > 600:
            stop.set()
            return dict(model=mid, config=cfg, error=f"server did not start (rc={p.poll()})")
        time.sleep(0.5)
    after_load = rusage(p.pid)[0]
    out = []
    for seed in (1, 2):
        prompt, n = make_prompt(seed, CTX - 256 - 400)
        r = post("/completion", {"prompt": prompt, "n_predict": 256, "temperature": 0, "seed": 0, "cache_prompt": True})
        out.append(dict(prompt_tokens=r.get("tokens_evaluated", n), gen_tokens=r.get("tokens_predicted"),
                        content_sha=hashlib.sha256(r.get("content", "").encode()).hexdigest()[:16]))
    cur, life = rusage(p.pid)
    stop.set(); th.join(2)
    p.terminate(); p.wait(30); log.close()
    g = 2 ** 30
    return dict(model=mid, config=cfg, flags=" ".join(CONFIGS[cfg]) or "(harness defaults)", file_gib=round(m["bytes"] / g, 3),
                after_load_gib=round(after_load / g, 3), footprint_end_gib=round(cur / g, 3), footprint_gib=round(life / g, 3),
                rss_peak_gib=round(rss[0] / 2 ** 20, 3), requests=out, ctx=CTX)


if __name__ == "__main__":
    OUT = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    cfgs = sys.argv[2].split(",") if len(sys.argv) > 2 else ["as_run", "d034"]
    mids = sys.argv[3:] or list(MODELS)
    rows = []
    for mid in mids:
        for cfg in cfgs:
            r = run(mid, cfg)
            print(json.dumps(r), flush=True)
            rows.append(r)
            time.sleep(5)
    json.dump(rows, open(os.path.join(OUT, "footprint.json"), "w"), indent=1)
