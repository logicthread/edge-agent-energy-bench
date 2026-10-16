"""Run models x tasks and write one JSON line per attempt.

    python3 -m harness.core.run                      # all models, all tasks
    python3 -m harness.core.run --models qwen3.5-4b-q4_k_m --tasks T01_march_invoices
    python3 -m harness.core.run --run-id 2026-10-04_scores   # resume an interrupted run
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time

from harness.agents.loop import run_attempt
from harness.core.config import REPO, load_extra_models, load_models
from harness.core import report
from harness.tasks.llm.personal_files import TASKS


def git_commit():
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or "no-git"
    except Exception:  # noqa: BLE001
        return "no-git"


def device_info():
    info = {"os": platform.platform(), "machine": platform.machine(), "python": platform.python_version()}
    if sys.platform == "darwin":
        for key, cmd in (("chip", ["sysctl", "-n", "machdep.cpu.brand_string"]),
                         ("mem_bytes", ["sysctl", "-n", "hw.memsize"]), ("model", ["sysctl", "-n", "hw.model"])):
            try:
                info[key] = subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
            except Exception:  # noqa: BLE001
                pass
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--backend", default="llamacpp", choices=["llamacpp"])
    ap.add_argument("--models-file", default=None, help="JSON list of extra model entries (see config.load_extra_models)")
    ap.add_argument("--tag", action="append", default=[], help="free-form tag stored on every row (repeatable)")
    a = ap.parse_args(argv)

    models = load_models()
    if a.models_file:
        models += load_extra_models(a.models_file, models)
    if a.models != "all":
        want = set(a.models.split(","))
        models = [m for m in models if m["id"] in want]
    tasks = TASKS if a.tasks == "all" else [t for t in TASKS if t.id in set(a.tasks.split(","))]
    missing = [m["id"] for m in models if "path" not in m or not os.path.exists(m["path"])]
    if missing:
        sys.exit(f"models not downloaded: {missing}. Run: python3 scripts/fetch_models.py")

    run_id = a.run_id or dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = os.path.join(REPO, "results", run_id)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "attempts.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["model_id"], r["task_id"], r["repeat"]))
    dev = device_info()
    commit = git_commit()
    print(f"run {run_id}: {len(models)} models x {len(tasks)} tasks x {a.repeats} -> {path}", flush=True)

    from harness.backends.llamacpp import LlamaCppBackend
    from harness.probes.memory import RssSampler

    for m in models:
        todo = [(t, r) for t in tasks for r in range(a.repeats) if (m["id"], t.id, r) not in done]
        if not todo:
            continue
        be = LlamaCppBackend(log_dir=out_dir, ctx=m["ctx"])
        print(f"\n== {m['id']}  ({m['quant']})  loading...", flush=True)
        be.start(m)
        print(f"   loaded in {be.load_seconds:.1f}s  runtime {be.version}", flush=True)
        try:
            for t, r in todo:
                sampler = RssSampler(be.pid()).start()
                t_start = time.time()  # epoch, to cut this attempt out of an external energy trace
                res = run_attempt(be, t, m["gen"], a.max_steps, sandbox_dir=os.path.join(REPO, "results", "sandboxes"))
                t_end = time.time()
                peak = sampler.stop()
                rec = {"run_id": run_id, "git_commit": commit, "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                       "device": dev, **be.info(), "model_id": m["id"], "family": m["family"], "repo": m["repo"],
                       "revision": m.get("revision"), "file": m.get("file"), "file_bytes": m.get("bytes"),
                       "sha256": m.get("sha256"), "quant": m["quant"], "track": m["track"], "ctx": m["ctx"],
                       "gen": m["gen"], "server_args": m.get("server_args", []), "recipe": m.get("recipe"),
                       "tags": a.tag, "max_steps": a.max_steps, "repeat": r, "server_peak_rss_gib": peak,
                       "energy": None, "t_start_epoch": t_start, "t_end_epoch": t_end, **res}
                with open(path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                mark = "PASS" if res["success"] else f"FAIL ({res['failure']}: {res['check_detail'][:90]})"
                print(f"   {t.id:<22} r{r}  {mark}  steps={res['steps']}  {res['wall_s']}s", flush=True)
        finally:
            be.stop()
    md = report.write(out_dir)
    print("\n" + md)


if __name__ == "__main__":
    main()
