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
from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker

HERE = os.path.dirname(os.path.abspath(__file__))
# The checkers look up per-model name handling; gold uses the original (dotted) function names,
# so replay under any registered model that does not rewrite '_' to '.'.
REPLAY_MODEL = sorted(k for k, v in MODEL_CONFIG_MAPPING.items() if not v.underscore_to_dot)[0]
SETS = ["single_turn_200", "dev_single_turn_20", "multi_turn_200", "dev_multi_turn_20"]


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def first_choice(value):
    """Gold lists allowed values per parameter; dicts (also inside lists) nest the same structure per key."""
    if isinstance(value, dict):
        out = {}
        for k, alts in value.items():
            picked = next((a for a in alts if a != ""), "")
            if picked != "":
                out[k] = first_choice(picked)
        return out
    if isinstance(value, list):
        return [first_choice(v) for v in value]
    return value


def first_choice_call(gt):
    calls = []
    for call in gt:
        for name, args in call.items():
            picked = {}
            for k, alts in args.items():
                v = next((a for a in alts if a != ""), "")
                if v != "":
                    picked[k] = first_choice(v)
            calls.append({name: picked})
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
                                Language.PYTHON, cat, REPLAY_MODEL)
            else:
                entry = dict(rec["item"], function=rec["functions"], missed_function=rec["missed_function_docs"])
                gt = gold["ground_truth"]
                r = multi_turn_checker([[t] if t else [] for t in gt], gt, entry, "multi_turn_" + cat, REPLAY_MODEL)
            if not r["valid"]:
                bad += 1
                print("FAIL", rec["task_id"], rec["source_id"], r.get("error_type"), str(r.get("error_message"))[:200])
    print(f"{total - bad}/{total} BFCL gold records pass the official checkers (replay model key: {REPLAY_MODEL})")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
