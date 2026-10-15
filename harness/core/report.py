"""Aggregate attempts.jsonl into summary.md (scores per model, per-task matrix, failure types)."""
from __future__ import annotations

import json
import os
import statistics
import sys
from collections import Counter, OrderedDict


def load(out_dir):
    with open(os.path.join(out_dir, "attempts.jsonl")) as f:
        return [json.loads(l) for l in f if l.strip()]


def write(out_dir) -> str:
    rows = load(out_dir)
    models = OrderedDict()
    for r in rows:
        models.setdefault(r["model_id"], []).append(r)
    task_ids = sorted({r["task_id"] for r in rows})
    lines = [f"# Scores: run {rows[0]['run_id']}" if rows else "# Scores", ""]
    if rows:
        d = rows[0]["device"]
        lines += [f"Device: {d.get('model', '?')} / {d.get('chip', '?')} / {d.get('os', '?')}. "
                  f"Runtime: {rows[0].get('backend')} {rows[0].get('runtime_version')}. "
                  f"Temperature {rows[0]['gen'].get('temperature')}, max {rows[0]['max_steps']} steps per task. "
                  "No energy measured.", ""]
    lines += ["| Model | Track | Score | Easy | Medium | Hard | Failures | Avg steps | Decode tok/s (median) | Tokens in / out | Time (s) | Peak RSS (GiB) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mid, rs in models.items():
        def frac(diff=None):
            sub = [r for r in rs if diff is None or r["difficulty"] == diff]
            return f"{sum(r['success'] for r in sub)}/{len(sub)}" if sub else "-"
        fails = Counter(r["failure"] for r in rs if r["failure"])
        tps = [s["decode_tps"] for r in rs for s in r["trace"] if s.get("decode_tps")]
        lines.append("| {} | {} | **{}** | {} | {} | {} | {} | {:.1f} | {} | {} / {} | {:.0f} | {} |".format(
            mid, rs[0]["track"], frac(), frac("easy"), frac("medium"), frac("hard"),
            ", ".join(f"{k} {v}" for k, v in fails.most_common()) or "none",
            statistics.mean(r["steps"] for r in rs),
            f"{statistics.median(tps):.1f}" if tps else "-",
            sum(r["prompt_tokens"] for r in rs), sum(r["completion_tokens"] for r in rs),
            sum(r["wall_s"] for r in rs), max(r.get("server_peak_rss_gib") or 0 for r in rs)))
    lines += ["", "## Per task", "", "| Task | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for t in task_ids:
        cells = []
        for mid, rs in models.items():
            sub = [r for r in rs if r["task_id"] == t]
            if not sub:
                cells.append("-")
                continue
            ok = sum(r["success"] for r in sub)
            cells.append(("pass" if ok == len(sub) else f"fail: {sub[0]['failure']}") if len(sub) == 1 else f"{ok}/{len(sub)}")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines += ["", "## Failure details", ""]
    for mid, rs in models.items():
        for r in rs:
            if not r["success"]:
                lines.append(f"- **{mid} / {r['task_id']}** ({r['failure']}, end={r['end_reason']}, steps={r['steps']}, "
                             f"malformed={r['malformed_calls']}, tool errors={r['tool_errors']}): {r['check_detail'][:300]}"
                             + (f" — error: {r['error'][:200]}" if r.get("error") else ""))
    md = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(md)
    return md


if __name__ == "__main__":
    print(write(sys.argv[1]))
