#!/usr/bin/env python3
"""Timed generation workload (paper §2.3, §3.1), meant to run under the energy tracer:

  tools/energy_calib/calib run ".venv-repro/bin/python repro/perf.py <model> <fmt>" > <trace>

Workload: batch 1, a fixed 512-token prompt (first 512 tokens of WikiText-2 test, model tokenizer), greedy, fresh
KV cache per request, exactly 64 generated tokens (EOS ignored), host-synchronized after every token
(torch.mps.synchronize). Two 64-token warmups, then three measured requests. The first generated token comes from
prefill; the next 63 are decode. Host epoch timestamps are logged for: request start, prefill end (token 1 ready),
each later token, request end. Then an amplified prefill window: PREFILL_REPS back-to-back independent 512-token
prefills, timestamped as one block (the paper's fix for counters too coarse for one prefill).
Memory: MPS driver-allocated peak (sampled per token), MPS current allocation, process lifetime-max phys_footprint.
Output: results/2026-10-17_repro_quant_tradeoffs/perf/<model>__<fmt>.json (energy is integrated afterwards from
the trace by repro/analyze.py using these timestamps).
"""
import ctypes, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

N_IN, N_OUT, WARMUP, REPS, PREFILL_REPS = 512, 64, 2, 3, 10


def footprint_max():
    class RU(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16), ("u", ctypes.c_uint64 * 64)]
    r = RU()
    ctypes.CDLL("/usr/lib/libSystem.B.dylib").proc_pid_rusage(os.getpid(), 6, ctypes.byref(r))
    return r.u[28]  # ri_lifetime_max_phys_footprint (see tools/energy_calib/footprint.py)


@torch.no_grad()
def request(m, x, n_out, peak):
    torch.mps.synchronize()
    t = [time.time()]
    out = m(x, use_cache=True)
    nxt = out.logits[0, -1].argmax().view(1, 1)
    torch.mps.synchronize()
    t.append(time.time())  # token 1 ready (prefill end)
    past = out.past_key_values
    toks = [nxt.item()]
    for _ in range(n_out - 1):
        out = m(nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[0, -1].argmax().view(1, 1)
        torch.mps.synchronize()
        t.append(time.time())
        toks.append(nxt.item())
        peak[0] = max(peak[0], torch.mps.driver_allocated_memory())
    return t, toks


def main():
    short, fmt = sys.argv[1], sys.argv[2]
    out_dir = os.path.join(C.RUN, "perf")
    os.makedirs(out_dir, exist_ok=True)
    t_load = time.time()
    tok, m, rev = C.load(short, fmt)
    t_loaded = time.time()
    text = open(os.path.join(C.DATA, "wikitext2_test.txt")).read()
    ids = tok(text, return_tensors="pt").input_ids[0][:N_IN].unsqueeze(0).to("mps")
    peak = [torch.mps.driver_allocated_memory()]
    for _ in range(WARMUP):
        request(m, ids, N_OUT, peak)
    time.sleep(3)  # quiet gap: separates warmup from measured power in the trace
    reqs = []
    for r in range(REPS):
        t, toks = request(m, ids, N_OUT, peak)
        reqs.append(dict(rep=r, t=t, tokens=toks))
        time.sleep(2)
    # amplified prefill window
    torch.mps.synchronize()
    tp0 = time.time()
    with torch.no_grad():
        for _ in range(PREFILL_REPS):
            m(ids, use_cache=True).logits[0, -1].argmax().item()
    torch.mps.synchronize()
    tp1 = time.time()
    res = dict(model=short, repo=C.BY_SHORT[short], revision=rev, format=fmt, n_in=N_IN, n_out=N_OUT,
               load_s=round(t_loaded - t_load, 2), requests=reqs,
               prefill_block=dict(t0=tp0, t1=tp1, reps=PREFILL_REPS, tokens=PREFILL_REPS * N_IN),
               mps_driver_peak=peak[0], mps_current=torch.mps.current_allocated_memory(),
               weight_bytes=C.weight_bytes(m), footprint_lifetime_max=footprint_max(), torch=torch.__version__)
    json.dump(res, open(os.path.join(out_dir, f"{short}__{fmt}.json"), "w"), indent=1)
    lat = sorted(r["t"][-1] - r["t"][0] for r in reqs)
    print(f"{short} {fmt}: request p50 {1e3 * lat[1]:.1f} ms, decode {(N_OUT - 1) / (reqs[1]['t'][-1] - reqs[1]['t'][1]):.1f} tok/s")


if __name__ == "__main__":
    main()
