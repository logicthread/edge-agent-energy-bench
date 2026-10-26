"""User-run check: replay BFCL gold through the official bfcl-eval checkers.

Needs `bfcl-eval==2026.3.23` installed in its own Python 3.12 env (D-050), e.g.
    uv venv .venv-bfcl --python 3.12 && uv pip install --python .venv-bfcl bfcl-eval==2026.3.23
    .venv-bfcl/bin/python benchmarks/phase1/replay_gold_bfcl.py

Multi-turn: every gold turn is fed back as the model's single step for that turn; the official
multi_turn_checker (state + response checks) must return valid for every record.
Single-turn AST: the first allowed value of every gold parameter is turned into a call and passed
to the official ast_checker; it must be valid.
"""
import json
import os
import sys

from bfcl_eval.constants.enums import Language
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ["single_turn_200", "dev_single_turn_20", "multi_turn_200", "dev_multi_turn_20"]


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def first_choice_call(gt):
    calls = []
    for call in gt:
        for name, args in call.items():
            calls.append({name: {k: v[0] for k, v in args.items() if v and v[0] != ""}})
    return calls


def main():
    bad = total = 0
    for name in SETS:
        for rec, gold in zip(load(os.path.join(HERE, f"{name}.jsonl")), load(os.path.join(HERE, "answers", f"{name}.jsonl"))):
            if rec["source"] != "bfcl_v4" or rec["scoring"] == "bfcl_irrelevance":
                continue
            total += 1
            cat = rec["source_category"]
            if rec["scoring"] == "bfcl_ast":
                r = ast_checker(rec["item"]["function"], first_choice_call(gold["ground_truth"]), gold["ground_truth"],
                                Language.PYTHON, cat, "goldreplay")
            else:
                entry = dict(rec["item"], function=rec["functions"], missed_function=rec["missed_function_docs"])
                gt = gold["ground_truth"]
                r = multi_turn_checker([[t] if t else [] for t in gt], gt, entry, "multi_turn_" + cat, "goldreplay")
            if not r["valid"]:
                bad += 1
                print("FAIL", rec["task_id"], rec["source_id"], r.get("error_type"), str(r.get("error_message"))[:200])
    print(f"{total - bad}/{total} BFCL gold records pass the official checkers")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
