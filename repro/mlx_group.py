#!/usr/bin/env python3
"""Group X (M4-native): the paper's protocol on MLX (mlx 0.32.4, mlx-lm 0.32.2). Runs in .venv-mlx.

usage: .venv-mlx/bin/python repro/mlx_group.py convert <model>
       .venv-mlx/bin/python repro/mlx_group.py quality <model> <mlx-bf16|mlx-q8|mlx-q4>
       .venv-mlx/bin/python repro/mlx_group.py perf    <model> <mlx-bf16|mlx-q8|mlx-q4>

convert: mlx_lm.convert from the same downloaded bf16 checkpoint -> work/repro/mlx/<model>__<fmt>/:
  mlx-bf16 (dtype bfloat16, no quantization), mlx-q8 / mlx-q4 (affine, group 64 = mlx-lm default; weight-only).
quality / perf: identical protocol and output schema to repro/quality.py and repro/perf.py (same texts, same
tokenizer from the original checkpoint dir, same windows, same 128 ARC items, same 512-in / 64-out workload with
host sync after every token via mx.eval). Memory: mx.get_peak_memory() is stored in the perf field
"mps_driver_peak" (MLX's own allocator peak; the closest analogue).
"""
import ctypes, hashlib, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common as C  # noqa: E402  (pure-Python parts only; torch is not imported in this venv)

MLX_DIR = os.path.join(ROOT, "work", "repro", "mlx")
QUANT = {"mlx-bf16": None, "mlx-q8": 8, "mlx-q4": 4}


def path_of(m, f):
    return os.path.join(MLX_DIR, f"{m}__{f}")


def convert(m):
    from mlx_lm import convert as cv
    src, _ = C.model_dir(m)
    os.makedirs(MLX_DIR, exist_ok=True)
    for f, bits in QUANT.items():
        if os.path.exists(os.path.join(path_of(m, f), "config.json")):
            continue
        if bits is None:
            cv(hf_path=src, mlx_path=path_of(m, f), dtype="bfloat16")
        else:
            cv(hf_path=src, mlx_path=path_of(m, f), quantize=True, q_bits=bits, q_group_size=64, dtype="bfloat16")
        print("converted", m, f, flush=True)


def load(m, f):
    import mlx.core as mx
    from mlx_lm import load as ld
    from transformers import AutoTokenizer
    # Pin model memory (as mlx_lm.generate does): without it macOS paged out part of the mmapped bf16 weights under
    # memory pressure and a 3-minute WikiText pass ran > 55 minutes (2026-10-19, slot 5 first attempt).
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    model, _ = ld(path_of(m, f))
    src, rev = C.model_dir(m)
    return AutoTokenizer.from_pretrained(src), model, rev


def nbytes(model):
    from mlx.utils import tree_flatten
    return sum(v.nbytes for _, v in tree_flatten(model.parameters()))


def nparams_bf16(m):
    """Original parameter count, from the bf16 safetensors headers (quantized MLX arrays are packed)."""
    import struct
    src, _ = C.model_dir(m)
    n = 0
    for fn in os.listdir(src):
        if fn.endswith(".safetensors"):
            with open(os.path.join(src, fn), "rb") as fh:
                h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
            n += sum(math.prod(v["shape"]) for k, v in h.items() if k != "__metadata__")
    return n


def logprobs(model, ids):
    import mlx.core as mx
    x = mx.array([ids])
    lg = model(x)[0].astype(mx.float32)
    lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    return lp


def quality(m, f):
    import mlx.core as mx
    tok, model, rev = load(m, f)
    t0 = time.time()
    text = open(os.path.join(C.DATA, "wikitext2_test.txt")).read()
    ids = tok(text).input_ids[:32768]
    nll, n, prev_end = 0.0, 0, 0
    for begin in range(0, len(ids), 256):
        end = min(begin + 512, len(ids))
        w = ids[begin:end]
        lp = logprobs(model, w)[:-1]
        tgt = mx.array(w[1:])
        sel = mx.take_along_axis(lp, tgt[:, None], axis=1)[:, 0]
        first_new = max(prev_end - begin, 1)
        s = sel[first_new - 1:]
        nll -= s.sum().item()
        n += s.size
        prev_end = end
        if end == len(ids):
            break
    wt = dict(nll=nll / n, ppl=math.exp(nll / n), scored_tokens=n, corpus_tokens=len(ids))
    print(m, f, "wikitext", wt, flush=True)
    rows = [json.loads(line) for line in open(os.path.join(C.DATA, "arc_easy_test.jsonl"))]
    rows.sort(key=lambda r: hashlib.sha256(f"0:{r['id']}".encode()).hexdigest())
    items = []
    for r in rows[:128]:
        prompt = f"Question: {r['question']}\nAnswer:"
        p_ids = tok(prompt).input_ids
        scores = []
        for text_c in r["choices"]["text"]:
            cont = " " + text_c
            full = tok(prompt + cont).input_ids
            k = len(full) - len(p_ids)
            lp = logprobs(model, full)[:-1]
            tg = mx.array(full[-k:])
            s = mx.take_along_axis(lp[-k:], tg[:, None], axis=1).sum().item()
            scores.append((s, s / len(cont.encode()), full[:len(p_ids)] == p_ids))
        gold = r["choices"]["label"].index(r["answerKey"])
        items.append(dict(id=r["id"], gold=gold, acc=int(max(range(len(scores)), key=lambda i: scores[i][0]) == gold),
                          acc_norm=int(max(range(len(scores)), key=lambda i: scores[i][1]) == gold),
                          prefix_ok=all(x[2] for x in scores)))
    arc = dict(acc=sum(i["acc"] for i in items) / len(items), acc_norm=sum(i["acc_norm"] for i in items) / len(items),
               n=len(items), prefix_mismatch=sum(not i["prefix_ok"] for i in items), items=items)
    print(m, f, "arc acc", arc["acc"], "acc_norm", arc["acc_norm"], flush=True)
    out = dict(model=m, repo=C.BY_SHORT[m], revision=rev, format=f, group="mlx", weight_bytes=nbytes(model),
               n_params=nparams_bf16(m), mlx=mx.__version__, wikitext=wt, arc=arc, secs=round(time.time() - t0, 1))
    os.makedirs(os.path.join(C.RUN, "quality"), exist_ok=True)
    json.dump(out, open(os.path.join(C.RUN, "quality", f"{m}__{f}.json"), "w"), indent=1)


def footprint_max():
    class RU(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16), ("u", ctypes.c_uint64 * 64)]
    r = RU()
    ctypes.CDLL("/usr/lib/libSystem.B.dylib").proc_pid_rusage(os.getpid(), 6, ctypes.byref(r))
    return r.u[28]


def perf(m, f):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    N_IN, N_OUT, WARMUP, REPS, PREFILL_REPS = 512, 64, 2, 3, 10
    t_load = time.time()
    tok, model, rev = load(m, f)
    t_loaded = time.time()
    text = open(os.path.join(C.DATA, "wikitext2_test.txt")).read()
    ids = mx.array([tok(text).input_ids[:N_IN]])
    mx.reset_peak_memory()

    def request():
        cache = make_prompt_cache(model)  # fresh cache per request
        t = [time.time()]
        nxt = mx.argmax(model(ids, cache=cache)[0, -1]).reshape(1, 1)
        mx.eval(nxt)
        t.append(time.time())
        toks = [nxt.item()]
        for _ in range(N_OUT - 1):
            nxt = mx.argmax(model(nxt, cache=cache)[0, -1]).reshape(1, 1)
            mx.eval(nxt)
            t.append(time.time())
            toks.append(nxt.item())
        return t, toks
    for _ in range(WARMUP):
        request()
    time.sleep(3)
    reqs = []
    for r in range(REPS):
        t, toks = request()
        reqs.append(dict(rep=r, t=t, tokens=toks))
        time.sleep(2)
    tp0 = time.time()
    for _ in range(PREFILL_REPS):
        mx.eval(mx.argmax(model(ids, cache=make_prompt_cache(model))[0, -1]))
    tp1 = time.time()
    res = dict(model=m, repo=C.BY_SHORT[m], revision=rev, format=f, group="mlx", n_in=N_IN, n_out=N_OUT,
               load_s=round(t_loaded - t_load, 2), requests=reqs,
               prefill_block=dict(t0=tp0, t1=tp1, reps=PREFILL_REPS, tokens=PREFILL_REPS * N_IN),
               mps_driver_peak=mx.get_peak_memory(), mps_current=mx.get_active_memory(), weight_bytes=nbytes(model),
               footprint_lifetime_max=footprint_max(), mlx=mx.__version__)
    os.makedirs(os.path.join(C.RUN, "perf"), exist_ok=True)
    json.dump(res, open(os.path.join(C.RUN, "perf", f"{m}__{f}.json"), "w"), indent=1)


if __name__ == "__main__":
    cmd, m, *rest = sys.argv[1:]
    {"convert": lambda: convert(m), "quality": lambda: quality(m, rest[0]), "perf": lambda: perf(m, rest[0])}[cmd]()
