#!/usr/bin/env python3
"""Group L (M4-native): llama.cpp b11146 (Metal) on the same checkpoints. Runs in .venv-repro.

usage: .venv-repro/bin/python repro/llamacpp_group.py convert <model>
       .venv-repro/bin/python repro/llamacpp_group.py quality <model>
       .venv-repro/bin/python repro/llamacpp_group.py perf <model> <gguf-BF16|gguf-Q8_0|gguf-Q4_K_M>

convert: convert_hf_to_gguf.py (llama.cpp source at tag b11146, same build as the binaries) -> BF16 GGUF;
  llama-quantize -> Q8_0 and Q4_K_M (no imatrix: plain PTQ, the llama.cpp default mixture for Q4_K_M).
quality: no ARC for this group (llama.cpp's multiple-choice mode needs its own binary task format; see DEVIATIONS).
  WikiText: the paper's strided protocol via llama-perplexity -c 512 --ppl-stride 256 on the text that decodes from
  the first 32,768 HF-tokenizer ids (llama.cpp re-tokenizes it; token count recorded). KL divergence and top-1
  agreement vs this model's BF16 GGUF (llama-perplexity --kl-divergence, ctx 512, non-strided chunks).
perf: llama-server, one slot, no prompt cache (cache_prompt false, --cache-ram 0), the same 512 prompt token ids
  as perf.py, 64 tokens with ignore_eos, streamed; host timestamps at request start and at each streamed token.
  Same warmups/repeats/prefill block and the same output schema as perf.py; memory = server lifetime-max
  phys_footprint (D-033 method) in both "footprint_lifetime_max" and "mps_driver_peak".
"""
import ctypes, json, os, re, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common as C  # noqa: E402

MAIN = "/Users/clickershit/iiith/pai_proj/edge-agent-energy-bench"
BIN = os.path.join(MAIN, "third_party/llama-b11146/llama-b11146")
SRC = os.path.join(ROOT, "work", "repro", "llama.cpp-b11146")
GG = os.path.join(ROOT, "work", "repro", "gguf")
FMTS = ("BF16", "Q8_0", "Q4_K_M")
PORT = 8981


def gguf(m, f):
    return os.path.join(GG, f"{m}__{f}.gguf")


def sh(cmd, env=None):
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env)
    if r.returncode:
        raise RuntimeError(f"rc={r.returncode} {' '.join(cmd)}\n{(r.stdout + r.stderr)[-3000:]}")
    return r.stdout + r.stderr


def convert(m):
    os.makedirs(GG, exist_ok=True)
    src, _ = C.model_dir(m)
    if not os.path.exists(gguf(m, "BF16")):
        env = {**os.environ, "PYTHONPATH": os.path.join(SRC, "gguf-py")}
        sh([sys.executable, os.path.join(SRC, "convert_hf_to_gguf.py"), src, "--outtype", "bf16",
            "--outfile", gguf(m, "BF16") + ".tmp"], env=env)
        os.replace(gguf(m, "BF16") + ".tmp", gguf(m, "BF16"))
    for f in ("Q8_0", "Q4_K_M"):
        if not os.path.exists(gguf(m, f)):
            sh([os.path.join(BIN, "llama-quantize"), gguf(m, "BF16"), gguf(m, f) + ".tmp", f])
            os.replace(gguf(m, f) + ".tmp", gguf(m, f))


def quality(m):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.model_dir(m)[0])
    ids = tok(open(os.path.join(C.DATA, "wikitext2_test.txt")).read()).input_ids[:32768]
    txt = os.path.join(GG, f"{m}__wikitext32k.txt")
    open(txt, "w").write(tok.decode(ids, skip_special_tokens=True))
    base = os.path.join(GG, f"{m}__BF16.kld")
    rows = {}
    for f in FMTS:
        out = sh([os.path.join(BIN, "llama-perplexity"), "-m", gguf(m, f), "-f", txt, "-c", "384", "-b", "384",
                  "--ppl-stride", "256", "-ngl", "99"])
        # strided mode sets n_ctx = c * max(1, b // c) + stride / 2, so -c 384 -b 384 gives 512-token windows,
        # stride 256, last 256 tokens of each window scored (plain -c 512 became a 3072 window and failed to decode)
        ppl = float(re.findall(r"Final estimate: PPL = ([\d.]+)", out)[-1]) if "Final estimate" in out else \
            float(re.findall(r"\[\d+\]([\d.]+)", out)[-1])
        ntok = re.search(r"tokenizing the input .*?\n.*?(\d+) tokens", out, re.S)
        kl = {}
        if f == "BF16":
            sh([os.path.join(BIN, "llama-perplexity"), "-m", gguf(m, f), "-f", txt, "-c", "512", "-ngl", "99",
                "--kl-divergence-base", base])
        else:
            o = sh([os.path.join(BIN, "llama-perplexity"), "-m", gguf(m, f), "-c", "512", "-ngl", "99",
                    "--kl-divergence-base", base, "--kl-divergence"])
            g = lambda lab: float(re.search(re.escape(lab) + r"\s*:\s*(-?[\d.]+)", o).group(1))  # noqa: E731
            kl = dict(kld=g("Mean    KLD"), top1_pct=g("Same top p"))
        rows[f] = dict(ppl=ppl, nll=__import__("math").log(ppl), llama_tokens=int(ntok.group(1)) if ntok else None, **kl)
        res = dict(model=m, repo=C.BY_SHORT[m], revision=C.model_dir(m)[1], format=f"gguf-{f}", group="llamacpp",
                   weight_bytes=os.path.getsize(gguf(m, f)), n_params=None,
                   wikitext=dict(ppl=ppl, nll=rows[f]["nll"], protocol="llama-perplexity -c 384 -b 384 --ppl-stride 256 (512 window, stride 256)",
                                 llama_tokens=rows[f]["llama_tokens"]), kl_vs_bf16=kl, arc=None)
        json.dump(res, open(os.path.join(C.RUN, "quality", f"{m}__gguf-{f}.json"), "w"), indent=1)
        print(m, f, rows[f], flush=True)
    os.remove(base)


def rusage_max(pid):
    class RU(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16), ("u", ctypes.c_uint64 * 64)]
    r = RU()
    ctypes.CDLL("/usr/lib/libSystem.B.dylib").proc_pid_rusage(pid, 6, ctypes.byref(r))
    return r.u[28]


def stream(ids, n):
    body = json.dumps(dict(prompt=ids, n_predict=n, ignore_eos=True, temperature=0, top_k=1, cache_prompt=False,
                           stream=True)).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", body, {"Content-Type": "application/json"})
    t, toks = [time.time()], []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for line in resp:
            if line.startswith(b"data: "):
                d = json.loads(line[6:])
                if d.get("tokens") or d.get("content") is not None and not d.get("stop"):
                    t.append(time.time())
                    toks += d.get("tokens", [])
                if d.get("stop"):
                    break
    return t, toks


def perf(m, fmt):
    from transformers import AutoTokenizer
    f = fmt.split("-", 1)[1]
    N_IN, N_OUT, WARMUP, REPS, PREFILL_REPS = 512, 64, 2, 3, 10
    tok = AutoTokenizer.from_pretrained(C.model_dir(m)[0])
    ids = tok(open(os.path.join(C.DATA, "wikitext2_test.txt")).read()).input_ids[:N_IN]
    t_load = time.time()
    p = subprocess.Popen([os.path.join(BIN, "llama-server"), "-m", gguf(m, f), "-c", "1024", "--port", str(PORT),
                          "-ngl", "99", "-np", "1", "--seed", "0", "--load-mode", "none", "--cache-ram", "0",
                          "--cache-reuse", "0", "-fa", "on"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while True:
            if p.poll() is not None or time.time() - t_load > 300:
                raise RuntimeError(f"llama-server not healthy (rc={p.poll()}, {time.time() - t_load:.0f} s)")
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)).get("status") == "ok":
                    break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        t_loaded = time.time()
        for _ in range(WARMUP):
            stream(ids, N_OUT)
        time.sleep(3)
        reqs = []
        for r in range(REPS):
            t, toks = stream(ids, N_OUT)
            reqs.append(dict(rep=r, t=t, tokens=toks, n_events=len(t) - 1))
            time.sleep(2)
        tp0 = time.time()
        for _ in range(PREFILL_REPS):
            stream(ids, 1)
        tp1 = time.time()
        fp = rusage_max(p.pid)
    finally:
        p.terminate()
        p.wait(30)
    res = dict(model=m, repo=C.BY_SHORT[m], revision=C.model_dir(m)[1], format=fmt, group="llamacpp", n_in=N_IN,
               n_out=N_OUT, load_s=round(t_loaded - t_load, 2), requests=reqs,
               prefill_block=dict(t0=tp0, t1=tp1, reps=PREFILL_REPS, tokens=PREFILL_REPS * N_IN,
                                  note="each rep includes HTTP and 1 sampled token"),
               mps_driver_peak=fp, mps_current=None, weight_bytes=os.path.getsize(gguf(m, f)),
               footprint_lifetime_max=fp, server_flags="-c 1024 -ngl 99 -np 1 --load-mode none --cache-ram 0 --cache-reuse 0 -fa on")
    os.makedirs(os.path.join(C.RUN, "perf"), exist_ok=True)
    json.dump(res, open(os.path.join(C.RUN, "perf", f"{m}__{fmt}.json"), "w"), indent=1)


if __name__ == "__main__":
    cmd, m, *rest = sys.argv[1:]
    {"convert": lambda: convert(m), "quality": lambda: quality(m), "perf": lambda: perf(m, rest[0])}[cmd]()
