"""Freeze the 150-task Phase 1 subset (D-086): 100 single-turn + 30 BFCL multi-turn + 20 telecom.

Selected from the frozen final sets by upstream metadata only (category, issue type, fault count) with a fixed
seed, never from any model result. Allocation per stratum by largest remainder:
  single-turn  half of each D-070 category quota (abstention share stays ~15%)
  multi-turn   10 each of base / miss_func / miss_param
  telecom      20, proportional over the issue x fault-count bins of the 50 (as build.select_telecom)

usage: python3 benchmarks/phase1/make_subset.py   -> benchmarks/phase1/subset_150.json
"""
import collections
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build  # noqa: E402

SEED = 20261027
TARGET = {"single_turn": 100, "bfcl_multi": 30, "telecom": 20}
OUT = os.path.join(HERE, "subset_150.json")


def largest_remainder(sizes: dict, total: int) -> dict:
    n = sum(sizes.values())
    raw = {k: total * v / n for k, v in sizes.items()}
    alloc = {k: int(r) for k, r in raw.items()}
    for k in sorted(raw, key=lambda k: (raw[k] - alloc[k], k), reverse=True)[:total - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def stratum(rec):
    if rec["kind"] == "single_turn":
        return "single_turn", rec["source_category"]
    if rec["source"] == "bfcl_v4":
        return "bfcl_multi", rec["source_category"]
    issue, n = build.telecom_info(rec["source_id"])
    return "telecom", f"{issue}:{'2-3' if n <= 3 else '4-5' if n <= 5 else '6-9'}"


def make():
    recs = [json.loads(l) for name in ("single_turn_200", "multi_turn_200")
            for l in open(os.path.join(HERE, f"{name}.jsonl"))]
    rng = random.Random(SEED)
    picked, alloc_all = [], {}
    for group, total in TARGET.items():
        strata = collections.defaultdict(list)
        for r in recs:
            g, s = stratum(r)
            if g == group:
                strata[s].append(r["task_id"])
        sizes = {s: len(v) for s, v in strata.items()}
        alloc = {s: total // len(sizes) for s in sizes} if group == "bfcl_multi" else largest_remainder(sizes, total)
        alloc_all[group] = dict(sorted(alloc.items()))
        for s in sorted(strata):
            ids = sorted(strata[s])
            rng.shuffle(ids)
            picked += ids[:alloc[s]]
    picked.sort()
    blob = json.dumps(picked).encode()
    return {"name": "subset_150", "seed": SEED, "n": len(picked), "composition": TARGET, "allocation": alloc_all,
            "rule": "stratified by upstream metadata only (D-086); largest remainder per stratum",
            "source_files_sha256": {f: build.sha256_file(os.path.join(HERE, f)) for f in ("single_turn_200.jsonl", "multi_turn_200.jsonl")},
            "task_ids_sha256": hashlib.sha256(blob).hexdigest(), "task_ids": picked}


if __name__ == "__main__":
    s = make()
    with open(OUT, "w") as f:
        json.dump(s, f, indent=1)
        f.write("\n")
    print(s["n"], s["task_ids_sha256"][:16], json.dumps(s["allocation"]))
