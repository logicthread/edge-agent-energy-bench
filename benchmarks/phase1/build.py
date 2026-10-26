"""Build the frozen Phase 1 task sets from BFCL v4 and tau2-bench telecom (solo mode).

Deterministic: same upstream files + same seed -> byte-identical outputs. Selection uses only
upstream metadata (category, group, involved API classes, issue type, fault count) and the
token screen in token_counts.json; it never looks at any model output.

Outputs (benchmarks/phase1/):
  single_turn_200.jsonl, multi_turn_200.jsonl          final sets (prompt-side data only)
  dev_single_turn_20.jsonl, dev_multi_turn_20.jsonl     disjoint dev sets for adapter/handler work
  answers/<same names>.jsonl                            gold data, kept apart from prompts
  manifest.json                                         sources, hashes, quotas, eligibility, counts

usage: python3 benchmarks/phase1/build.py <upstream_dir>
"""
import collections
import hashlib
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render  # noqa: E402
import validate  # noqa: E402

SEED = 20261026
BFCL_VERSION = "bfcl-eval==2026.3.23"
BFCL_SDIST_SHA256 = "4a3869673721fa59be93d8f55ca92d69ab5797058aed792149c6adafda064bc1"
TAU2_TAG, TAU2_COMMIT = "v1.0.1", "fc0055dc4e0a316c3f83133267fbd6faaa770992"
SINGLE_TURN_MAX_TOKENS = 6144  # screen set for 8K minus 2K; excludes nothing at the D-073 16K context
CONTEXT_TOKENS = 16384  # D-073 (accepted): one fixed context for single- and multi-turn

# (category, final quota, dev quota). Abstention (irrelevance) = 30/200 = 15%.
SINGLE_QUOTAS = [
    ("simple_python", 30, 2), ("multiple", 25, 2), ("parallel", 20, 2), ("parallel_multiple", 20, 2),
    ("live_simple", 30, 2), ("live_multiple", 35, 3), ("live_parallel", 5, 1), ("live_parallel_multiple", 5, 1),
    ("irrelevance", 12, 2), ("live_irrelevance", 18, 3),
]
# BFCL multi-turn: each of the 200 scenarios is used at most once across base/miss_func/miss_param.
MULTI_BFCL_QUOTAS = [("base", 60, 4), ("miss_func", 45, 3), ("miss_param", 45, 3)]
TELECOM_FINAL, TELECOM_DEV = 50, 10


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def live_group(item_id):
    """live_<cat>_<index>-<group>-<sub>: items of one group share a contributor function set."""
    return item_id.rsplit("_", 1)[1].split("-")[1]


def round_robin(strata, n, rng):
    """Draw n items spreading evenly across strata (each stratum pre-shuffled)."""
    keys = sorted(strata)
    rng.shuffle(keys)
    pools = {k: list(strata[k]) for k in keys}
    out = []
    while len(out) < n and any(pools.values()):
        for k in keys:
            if pools[k] and len(out) < n:
                out.append(pools[k].pop())
    if len(out) < n:
        raise ValueError(f"not enough items: wanted {n}, got {len(out)}")
    return out


def max_tokens(counts, key):
    c = counts.get(key)
    return max(c.values()) if c else None


def gold_problems(kind, cat, entry, answer, upstream):
    """Static gold defects (validate.py rules); defective items are ineligible before sampling."""
    rec, gold = bfcl_record(kind, cat, entry, answer, upstream, {})
    rec["task_id"] = entry["id"]
    errs = []
    if rec["scoring"] == "bfcl_ast":
        validate.check_ast(rec, gold, errs)
    elif rec["scoring"] == "bfcl_irrelevance":
        if gold["ground_truth"]:
            errs.append(f"{entry['id']}: irrelevance item has gold calls")
    else:
        validate.check_multi_turn(rec, gold, errs)
    return errs


def select_single(upstream, counts, renderings, answers, rng):
    data = os.path.join(render.bfcl_dir(upstream), "data")
    final, dev, excluded = [], [], collections.defaultdict(list)
    for cat, nf, nd in SINGLE_QUOTAS:
        entries = render.jsonl(os.path.join(data, f"BFCL_v4_{cat}.json"))
        eligible = []
        for e in entries:
            t = max_tokens(counts, e["id"])
            if t is None:  # tokens <= UTF-8 bytes for byte-fallback tokenizers (see measure_tokens.py)
                if len(renderings[e["id"]].encode()) > SINGLE_TURN_MAX_TOKENS:
                    raise KeyError(f"no token count for {e['id']}: run measure_tokens.py first")
                t = 0
            problems = gold_problems("single_turn", cat, e, answers.get(e["id"]), upstream)
            if t > SINGLE_TURN_MAX_TOKENS:
                excluded[f"over_{SINGLE_TURN_MAX_TOKENS}_tokens"].append(e["id"])
            elif problems:
                excluded["static_gold_defect"].append(problems[0])
            else:
                eligible.append(e)
        if cat.startswith("live_"):
            groups = collections.defaultdict(list)
            for e in eligible:
                groups[live_group(e["id"])].append(e)
            picked_groups = sorted(groups)
            rng.shuffle(picked_groups)
            one_per_group = [rng.choice(sorted(groups[g], key=lambda x: x["id"])) for g in picked_groups]
            if len(one_per_group) < nf + nd:  # small categories: allow a second item per group
                rest = [e for e in sorted(eligible, key=lambda x: x["id"]) if e not in one_per_group]
                rng.shuffle(rest)
                one_per_group += rest
            pool = one_per_group
        else:
            pool = sorted(eligible, key=lambda x: x["id"])
            rng.shuffle(pool)
        final += [(cat, e) for e in pool[:nf]]
        dev += [(cat, e) for e in pool[nf:nf + nd]]
    return final, dev, excluded


def select_bfcl_multi(upstream, answers, rng):
    data = os.path.join(render.bfcl_dir(upstream), "data")
    base = render.jsonl(os.path.join(data, "BFCL_v4_multi_turn_base.json"))
    strata = collections.defaultdict(list)
    for e in base:
        strata["+".join(sorted(e["involved_classes"]))].append(int(e["id"].rsplit("_", 1)[1]))
    for k in strata:
        strata[k].sort()
        rng.shuffle(strata[k])
    # every scenario index once, spread over API class combinations; each category consumes the order in
    # turn, skipping (and leaving unused) a scenario whose variant in that category has a static gold defect
    order = round_robin(strata, sum(len(v) for v in strata.values()), rng)
    final, dev, pos, excluded = [], [], 0, []
    by_cat = {c: {int(e["id"].rsplit("_", 1)[1]): e for e in render.jsonl(os.path.join(data, f"BFCL_v4_multi_turn_{c}.json"))}
              for c, _, _ in MULTI_BFCL_QUOTAS}
    for cat, nf, nd in MULTI_BFCL_QUOTAS:
        picked = []
        while len(picked) < nf + nd:
            i = order[pos]
            pos += 1
            e = by_cat[cat][i]
            problems = gold_problems("multi_turn", cat, e, answers.get(e["id"]), upstream)
            if problems:
                excluded.append(problems[0])
            else:
                picked.append(e)
        final += [(cat, e) for e in picked[:nf]]
        dev += [(cat, e) for e in picked[nf:]]
    return final, dev, excluded


def telecom_info(task_id):
    m = re.match(r"\[(\w+)\](.*)\[PERSONA:(\w+)\]$", task_id)
    return m.group(1), len(m.group(2).split("|"))


def select_telecom(upstream, rng):
    td = os.path.join(upstream, "tau2-v1.0.1", "data", "tau2", "domains", "telecom")
    tasks = {t["id"]: t for t in json.load(open(os.path.join(td, "tasks.json")))}
    splits = json.load(open(os.path.join(td, "split_tasks.json")))

    def bin_of(tid):
        issue, n = telecom_info(tid)
        return f"{issue}:{'2-3' if n <= 3 else '4-5' if n <= 5 else '6-9'}"

    strata = collections.defaultdict(list)
    for tid in sorted(splits["base"]):
        strata[bin_of(tid)].append(tid)
    # proportional allocation (largest remainder) over issue x fault-count bins of the official base split
    total = len(splits["base"])
    raw = {k: TELECOM_FINAL * len(v) / total for k, v in strata.items()}
    alloc = {k: int(r) for k, r in raw.items()}
    for k in sorted(raw, key=lambda k: (raw[k] - alloc[k], k), reverse=True)[:TELECOM_FINAL - sum(alloc.values())]:
        alloc[k] += 1
    final = []
    for k in sorted(strata):
        pool = list(strata[k])
        rng.shuffle(pool)
        final += pool[:alloc[k]]
    small = sorted(splits["small"])  # single-fault tasks, disjoint from base
    rng.shuffle(small)
    dev = small[:TELECOM_DEV]
    return [tasks[t] for t in sorted(final)], [tasks[t] for t in sorted(dev)], alloc


def bfcl_record(kind, cat, entry, answer, upstream, counts):
    rec = {"source": "bfcl_v4", "source_version": BFCL_VERSION, "source_category": cat, "source_id": entry["id"],
           "kind": kind, "item": entry}
    if kind == "multi_turn":
        # Same population rule as upstream populate_test_cases_with_predefined_functions: class docs,
        # minus held-out functions, which are re-offered at the turn listed in missed_function.
        funcs = render.bfcl_multi_turn_functions(upstream, entry)
        missed = {}
        for turn, names in (entry.get("missed_function") or {}).items():
            missed[turn] = [f for f in funcs if f["name"] in names]
            funcs = [f for f in funcs if f["name"] not in names]
        rec["functions"] = funcs
        rec["missed_function_docs"] = missed
        rec["scoring"] = "bfcl_multi_turn_state_and_response"
    else:
        rec["scoring"] = "bfcl_irrelevance" if "irrelevance" in cat else "bfcl_ast"
    rec["screen_tokens_max"] = max_tokens(counts, entry["id"])
    gold = {"source_id": entry["id"], "scoring": rec["scoring"],
            "ground_truth": None if answer is None else answer.get("ground_truth")}
    return rec, gold


def telecom_record(task, counts, telecom_screen):
    rec = {"source": "tau2_bench", "source_version": f"tau2-bench {TAU2_TAG} ({TAU2_COMMIT})",
           "source_category": "telecom_solo", "source_id": task["id"], "kind": "multi_step_solo",
           "solo_mode": True, "policy_type": "manual",
           "item": {k: v for k, v in task.items() if k != "evaluation_criteria"}, "scoring": "tau2_reward_basis",
           "reward_basis": task["evaluation_criteria"]["reward_basis"],
           "screen_tokens_max": max_tokens(counts, "telecom::" + task["id"]) or telecom_screen}
    gold = {"source_id": task["id"], "scoring": rec["scoring"], "evaluation_criteria": task["evaluation_criteria"]}
    return rec, gold


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")


def main(upstream):
    counts = json.load(open(os.path.join(HERE, "token_counts.json")))["counts"]
    data = os.path.join(render.bfcl_dir(upstream), "data")
    answers = {}
    for f in os.listdir(os.path.join(data, "possible_answer")):
        for a in render.jsonl(os.path.join(data, "possible_answer", f)):
            answers[a["id"]] = a
    renderings = render.render_all(upstream)
    rng = random.Random(SEED)

    s_final, s_dev, s_excluded = select_single(upstream, counts, renderings, answers, rng)
    m_final, m_dev, m_excluded = select_bfcl_multi(upstream, answers, rng)
    t_final, t_dev, t_alloc = select_telecom(upstream, rng)
    telecom_measured = [max(v.values()) for k, v in counts.items() if k.startswith("telecom::")]
    telecom_screen = max(telecom_measured)

    def build(pairs, kind):
        recs, golds = [], []
        for cat, e in pairs:
            r, g = bfcl_record(kind, cat, e, answers.get(e["id"]), upstream, counts)
            recs.append(r)
            golds.append(g)
        return recs, golds

    sets = {}
    sets["single_turn_200"] = build(s_final, "single_turn")
    sets["dev_single_turn_20"] = build(s_dev, "single_turn")
    for name, bfcl_pairs, tel in [("multi_turn_200", m_final, t_final), ("dev_multi_turn_20", m_dev, t_dev)]:
        recs, golds = build(bfcl_pairs, "multi_turn")
        for t in tel:
            r, g = telecom_record(t, counts, telecom_screen)
            recs.append(r)
            golds.append(g)
        sets[name] = (recs, golds)

    os.makedirs(os.path.join(HERE, "answers"), exist_ok=True)
    files = {}
    for name, (recs, golds) in sets.items():
        prefix = {"single_turn_200": "st", "dev_single_turn_20": "dst", "multi_turn_200": "mt", "dev_multi_turn_20": "dmt"}[name]
        for i, (r, g) in enumerate(zip(recs, golds), 1):
            r["task_id"] = g["task_id"] = f"p1-{prefix}-{i:03d}"
        write_jsonl(os.path.join(HERE, f"{name}.jsonl"), recs)
        write_jsonl(os.path.join(HERE, "answers", f"{name}.jsonl"), golds)
        files[f"{name}.jsonl"] = sha256_file(os.path.join(HERE, f"{name}.jsonl"))
        files[f"answers/{name}.jsonl"] = sha256_file(os.path.join(HERE, "answers", f"{name}.jsonl"))

    ids = {n: {r["source_id"] for r in recs} for n, (recs, _) in sets.items()}
    scen = lambda n: {r["source_id"].rsplit("_", 1)[1] for r in sets[n][0] if r["source"] == "bfcl_v4" and r["kind"] == "multi_turn"}
    checks = {
        "final_dev_disjoint_single": not (ids["single_turn_200"] & ids["dev_single_turn_20"]),
        "final_dev_disjoint_multi": not (ids["multi_turn_200"] & ids["dev_multi_turn_20"]),
        "bfcl_multi_turn_scenarios_distinct_across_all_sets": len(scen("multi_turn_200") | scen("dev_multi_turn_20"))
        == len(scen("multi_turn_200")) + len(scen("dev_multi_turn_20")),
        "sizes": {n: len(recs) for n, (recs, _) in sets.items()},
    }
    td = os.path.join(upstream, "tau2-v1.0.1", "data", "tau2", "domains", "telecom")
    ts = os.path.join(upstream, "tau2-v1.0.1", "src", "tau2", "domains", "telecom")
    manifest = {
        "status": "frozen-before-model-inference",
        "seed": SEED,
        "builder": "benchmarks/phase1/build.py",
        "sources": {
            "bfcl": {"package": BFCL_VERSION, "sdist_sha256": BFCL_SDIST_SHA256, "license": "Apache-2.0",
                     "repo": "https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard",
                     "data_file_sha256": {f: sha256_file(os.path.join(data, f)) for f in sorted(os.listdir(data))
                                          if f.startswith("BFCL_v4_") and f.endswith(".json")}},
            "tau2": {"repo": "https://github.com/sierra-research/tau2-bench", "tag": TAU2_TAG, "commit": TAU2_COMMIT,
                     "license": "MIT", "note": "English telecom data files are byte-identical at v2.0.0 (989d3285)",
                     "domain_file_sha256": {f: sha256_file(os.path.join(td, f)) for f in
                                            ["tasks.json", "split_tasks.json", "main_policy_solo.md",
                                             "tech_support_manual.md", "db.toml", "user_db.toml"]},
                     "source_file_sha256": {f: sha256_file(os.path.join(ts, f)) for f in ["tools.py", "user_tools.py"]}},
        },
        "single_turn": {"quotas": {c: [nf, nd] for c, nf, nd in SINGLE_QUOTAS},
                        "eligibility": f"rendered prompt <= {SINGLE_TURN_MAX_TOKENS} tokens under every roster tokenizer; "
                                       "live categories: at most one item per contributor group while groups last",
                        "excluded_by_screen": {k: sorted(v) for k, v in sorted(s_excluded.items())},
                        "excluded_categories": {
                            "web_search_*": "needs live SerpAPI network access (D-050)",
                            "memory_*": "agentic memory backends; memory_vector runs an embedding model (D-050)",
                            "format_sensitivity": "non-scoring upstream",
                            "live_relevance": "checker only verifies that some call is made; no argument check",
                            "simple_java, simple_javascript": "language-specific call syntax, outside the on-device assistant scope"}},
        "multi_turn": {"bfcl_quotas": {c: [nf, nd] for c, nf, nd in MULTI_BFCL_QUOTAS},
                       "bfcl_rule": "one variant per base scenario index across final+dev; round-robin over involved API class sets",
                       "bfcl_skipped_static_gold_defect": m_excluded,
                       "telecom": {"final": TELECOM_FINAL, "dev": TELECOM_DEV, "final_pool": "split_tasks.json:base (114)",
                                   "dev_pool": "split_tasks.json:small (20, single-fault, disjoint from base)",
                                   "allocation_issue_x_faults": dict(sorted(t_alloc.items())),
                                   "mode": "solo (no user simulator), policy_type=manual",
                                   "screen_tokens_range": [min(telecom_measured), telecom_screen]},
                       "excluded_categories": {
                           "multi_turn_long_context": "stresses context capacity with inflated tool outputs; conflicts with the fixed-context memory budget",
                           "tau2 airline": "needs an LLM user simulator (gate answer 11, D-051)",
                           "tau2 retail": "grading uses a GPT-4.1 judge (D-051)",
                           "tau2 telecom with user": "needs an LLM user simulator"},
                       "context_note": "BFCL multi-turn prompts are 4-7.3K tokens before tool outputs and telecom solo prompts "
                                       "~9.3K before any step: the multi-turn suite needs >= 16K context"},
        "context_tokens": CONTEXT_TOKENS,
        "context_policy": "D-073: 16K for all items; overflow is a context_overflow failure, never truncated",
        "token_screen": json.load(open(os.path.join(HERE, "token_counts.json")))["meta"],
        "checks": checks,
        "files_sha256": files,
    }
    with open(os.path.join(HERE, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(checks))


if __name__ == "__main__":
    main(sys.argv[1])
