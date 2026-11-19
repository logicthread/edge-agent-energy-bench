"""Private BFCL simulator/grader process; never builds model prompts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
import traceback
from functools import partial
from pathlib import Path

# Import before BFCL so upstream import-time chatter cannot reach the protocol.
# isort: off
from harness.phase1.workers import bfcl_worker as historical

from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (  # noqa: E402
    multi_turn_checker,
    multi_turn_irrelevance_checker,
)
# isort: on


def simulator_id(uid):
    # BFCL interpolates model_name into Python expressions. UUIDs may start with
    # digits; punctuation replacement alone does not make a valid identifier.
    return "edge_" + hashlib.sha256(str(uid).encode()).hexdigest()


def simulator_request(op, req):
    return historical.OPS[op](dict(req, uid=simulator_id(req["uid"])))


def score_multi(req):
    entry = dict(req["item"], function=req["functions"], missed_function=req["missed_function"])
    state = multi_turn_checker(
        req["decoded"],
        req["ground_truth"],
        entry,
        "multi_turn_" + req["category"],
        simulator_id(req["uid"]) + "_score",
    )
    irrelevance = multi_turn_irrelevance_checker(req["decoded"], req["ground_truth"])
    return {
        "valid": bool(state["valid"] and irrelevance["valid"]),
        "state_response": state,
        "irrelevance": irrelevance,
    }


def info(_req):
    import inspect

    paths = {
        Path(inspect.getsourcefile(fn))
        for fn in (historical.ast_checker, multi_turn_checker, multi_turn_irrelevance_checker)
    }
    version = importlib.metadata.version("bfcl-eval")
    if version != "2026.3.23":
        raise ValueError(f"Unsupported grader version: {version}")
    return {
        "version": version,
        "checker_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    }


def main():
    ops = dict(
        historical.OPS,
        mt_score=score_multi,
        info=info,
        **{op: partial(simulator_request, op) for op in ("mt_start", "mt_exec", "cleanup")},
    )
    for line in sys.stdin:
        try:
            req = json.loads(line)
            response = {"ok": True, **ops[req["op"]](req)}
        except Exception as error:  # upstream exception is recorded, never treated as a pass
            response = {
                "ok": False,
                "error": f"{type(error).__name__}: {error}",
                "trace": traceback.format_exc(),
            }
        historical.PROTO.write(json.dumps(response, default=str) + "\n")
        historical.PROTO.flush()


if __name__ == "__main__":
    main()
