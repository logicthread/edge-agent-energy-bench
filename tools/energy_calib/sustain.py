#!/usr/bin/env python3
"""Sustained llama-bench load for a fixed wall time (thermal soak / heater).

usage: sustain.py <model.gguf> <seconds> <out.jsonl> [tg|pp]

Runs llama-bench in back-to-back chunks (tg128 x5 reps, or pp512 x5 reps) until <seconds> have
elapsed, and appends one JSON line per chunk: epoch start/end, avg tok/s and per-rep samples.
Run it under `calib run` to get the power/temperature trace for the same period.
"""
import json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_P = os.path.join(ROOT, "third_party", "llama-server.path")
BENCH = os.path.join(os.path.dirname(open(_P).read().strip()), "llama-bench") if os.path.exists(_P) \
    else os.path.join(ROOT, "third_party/llama-b11146/llama-b11146/llama-bench")


def main():
    model, secs, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    kind = sys.argv[4] if len(sys.argv) > 4 else "tg"
    args = ["-p", "0", "-n", "128"] if kind == "tg" else ["-p", "512", "-n", "0"]
    t_end = time.time() + secs
    i = 0
    while time.time() < t_end:
        t0 = time.time()
        p = subprocess.run([BENCH, "-m", model, "-ngl", "99", *args, "-r", "5", "-o", "json"],
                           capture_output=True, text=True)
        t1 = time.time()
        rec = {"chunk": i, "kind": kind, "model": os.path.basename(model), "t_start_epoch": t0, "t_end_epoch": t1,
               "returncode": p.returncode}
        try:
            d = json.loads(p.stdout)[0]
            rec.update(avg_ts=d["avg_ts"], stddev_ts=d["stddev_ts"], samples_ts=d["samples_ts"])
        except Exception as e:  # keep the failure in the log
            rec.update(error=repr(e), stderr_tail=p.stderr[-500:])
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if p.returncode != 0:
            sys.exit(f"llama-bench failed (rc={p.returncode}); see {out}")
        i += 1


if __name__ == "__main__":
    main()
