"""Static checks of the built Phase 1 sets and their gold data (no upstream code is imported or run).

  - sizes, unique task ids, final/dev disjointness, prompt/answer alignment, manifest hashes
  - BFCL AST gold: every gold function exists in the item's function list, gold params exist in its
    schema, and every required param has at least one non-empty allowed value
  - BFCL irrelevance: no gold calls
  - BFCL multi-turn gold: every call parses, names an offered function (held-out functions only at or
    after the turn they are re-offered), and uses only parameters from that function's schema
  - tau2 telecom: gold action names and env-assertion functions exist in the pinned telecom source

Executing the gold through the official checkers (state/response replay) needs the upstream
packages: see README "Gold replay".

usage: python3 benchmarks/phase1/validate.py [<upstream_dir>]   (upstream only for the telecom source check)
"""
import ast
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {"single_turn_200": 200, "multi_turn_200": 200, "dev_single_turn_20": 20, "dev_multi_turn_20": 20}


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def props(func):
    return func.get("parameters", {}).get("properties", {}) or {}


def check_ast(rec, gold, errs):
    funcs = {f["name"]: f for f in rec["item"]["function"]}
    gt = gold["ground_truth"]
    if not gt:
        errs.append(f"{rec['task_id']}: empty AST gold")
        return
    for call in gt:
        for name, args in call.items():
            if name not in funcs:
                errs.append(f"{rec['task_id']}: gold function {name} not offered")
                continue
            p = props(funcs[name])
            for a in args:
                if a not in p:
                    errs.append(f"{rec['task_id']}: {name}.{a} not in schema")
            for r in funcs[name].get("parameters", {}).get("required", []) or []:
                if r not in args or all(v == "" for v in args[r]):
                    errs.append(f"{rec['task_id']}: required {name}.{r} has no allowed value")


def check_multi_turn(rec, gold, errs):
    offered = {f["name"]: f for f in rec["functions"]}
    held = {int(t): {f["name"]: f for f in fs} for t, fs in rec["missed_function_docs"].items()}
    for turn, calls in enumerate(gold["ground_truth"]):
        avail = dict(offered)
        for t, fs in held.items():
            if turn >= t:
                avail.update(fs)
        for c in calls:
            try:
                node = ast.parse(c, mode="eval").body
            except SyntaxError:
                errs.append(f"{rec['task_id']}: gold call does not parse: {c}")
                continue
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                errs.append(f"{rec['task_id']}: gold is not a plain call: {c}")
                continue
            name = node.func.id
            if name not in avail:
                errs.append(f"{rec['task_id']}: turn {turn} gold uses unavailable {name}")
                continue
            p = props(avail[name])
            for kw in node.keywords:
                if kw.arg not in p:
                    errs.append(f"{rec['task_id']}: {name}.{kw.arg} not in schema")
            if len(node.args) > len(p):
                errs.append(f"{rec['task_id']}: {name} has too many positional args")


def telecom_names(upstream):
    src = os.path.join(upstream, "tau2-v1.0.1", "src", "tau2", "domains", "telecom")
    names = set()
    for f in ["tools.py", "user_tools.py"]:
        for n in ast.walk(ast.parse(open(os.path.join(src, f)).read())):
            if isinstance(n, ast.FunctionDef):
                names.add(n.name)
    return names


def check_telecom(rec, gold, names, errs):
    ec = gold["evaluation_criteria"]
    for a in ec.get("actions") or []:
        if names is not None and a["name"] not in names:
            errs.append(f"{rec['task_id']}: gold action {a['name']} not in telecom source")
    for a in ec.get("env_assertions") or []:
        if names is not None and a["func_name"] not in names:
            errs.append(f"{rec['task_id']}: assertion {a['func_name']} not in telecom source")
    if not ec.get("env_assertions"):
        errs.append(f"{rec['task_id']}: no env assertions")
    if "ACTION" in ec["reward_basis"] and not ec.get("actions"):
        errs.append(f"{rec['task_id']}: ACTION basis without actions")


def main(upstream=None):
    errs = []
    manifest = json.load(open(os.path.join(HERE, "manifest.json")))
    for rel, h in manifest["files_sha256"].items():
        if sha(os.path.join(HERE, rel)) != h:
            errs.append(f"hash mismatch: {rel}")
    names = telecom_names(upstream) if upstream else None
    seen_ids, source_ids = set(), {}
    for name, size in SETS.items():
        recs = load(os.path.join(HERE, f"{name}.jsonl"))
        golds = load(os.path.join(HERE, "answers", f"{name}.jsonl"))
        if len(recs) != size or len(golds) != size:
            errs.append(f"{name}: size {len(recs)}/{len(golds)} != {size}")
        source_ids[name] = {r["source_id"] for r in recs}
        for r, g in zip(recs, golds):
            if r["task_id"] != g["task_id"] or r["source_id"] != g["source_id"]:
                errs.append(f"{name}: prompt/answer misaligned at {r['task_id']}")
            if r["task_id"] in seen_ids:
                errs.append(f"duplicate task_id {r['task_id']}")
            seen_ids.add(r["task_id"])
            if "ground_truth" in r.get("item", {}) or "evaluation_criteria" in r.get("item", {}):
                errs.append(f"{r['task_id']}: gold leaked into prompt-side record")
            if r["scoring"] == "bfcl_ast":
                check_ast(r, g, errs)
            elif r["scoring"] == "bfcl_irrelevance":
                if g["ground_truth"]:
                    errs.append(f"{r['task_id']}: irrelevance item has gold calls")
            elif r["scoring"] == "bfcl_multi_turn_state_and_response":
                check_multi_turn(r, g, errs)
            elif r["scoring"] == "tau2_reward_basis":
                check_telecom(r, g, names, errs)
            else:
                errs.append(f"{r['task_id']}: unknown scoring {r['scoring']}")
    for a, b in [("single_turn_200", "dev_single_turn_20"), ("multi_turn_200", "dev_multi_turn_20")]:
        if source_ids[a] & source_ids[b]:
            errs.append(f"{a} and {b} overlap: {sorted(source_ids[a] & source_ids[b])[:5]}")
    for e in errs:
        print("FAIL", e)
    print(f"{'OK' if not errs else 'FAILED'}: {sum(SETS.values())} records checked, {len(errs)} problems"
          + ("" if names else " (telecom source check skipped: no upstream dir)"))
    return not errs


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1] if len(sys.argv) > 1 else None) else 1)
