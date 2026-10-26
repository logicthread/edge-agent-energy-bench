"""BFCL v4 worker: tool schemas, multi-turn execution and official scoring (runs in .venv-bfcl).

JSON-lines protocol on stdin/stdout, one request -> one response ({"ok": true, ...} or {"ok": false, "error"}).
Anything the BFCL code prints goes to stderr, so stdout carries only the protocol.

ops:
  tools        {functions}                      -> {tools, name_map}   OpenAI tools via BFCL's own type mapping;
                                                  '.' in names -> '_' (name_map maps back exactly)
  score_single {category, functions, calls, ground_truth} -> {valid, error_type, error}
  mt_start     {uid, item}                      -> {}                  instantiate the scenario's API classes
  mt_exec      {uid, item, calls}               -> {results, call_strings}  execute calls with BFCL's executor
  mt_score     {uid, item, functions, missed_function, decoded, ground_truth} -> {valid, error_type, error}
  cleanup      {uid}                            -> {}                  drop cached API instances of this attempt
Calls are [{"name": <original BFCL name>, "arguments": {...}}].
"""
import copy
import json
import re
import sys
import traceback

PROTO = sys.stdout
sys.stdout = sys.stderr  # BFCL executors and checkers print; keep the protocol channel clean

from bfcl_eval.constants.enums import Language, ModelStyle  # noqa: E402
from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING  # noqa: E402
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI  # noqa: E402
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker  # noqa: E402
from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils  # noqa: E402
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker  # noqa: E402
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call  # noqa: E402
from bfcl_eval.model_handler.utils import convert_to_function_call, convert_to_tool  # noqa: E402

# AST checker looks up per-model name handling; our calls carry original (dotted) names.
AST_MODEL = sorted(k for k, v in MODEL_CONFIG_MAPPING.items() if not v.underscore_to_dot)[0]


def safe(uid):
    return re.sub(r"[-./:]", "_", uid)


def tools(req):
    funcs = copy.deepcopy(req["functions"])
    name_map = {}
    for f in funcs:
        new = f["name"].replace(".", "_")
        if new in name_map and name_map[new] != f["name"]:
            raise ValueError(f"tool name collision after sanitizing: {new}")
        name_map[new] = f["name"]
    # GORILLA style keeps names; we rename ourselves so the map is exact
    out = convert_to_tool(funcs, GORILLA_TO_OPENAPI, ModelStyle.OSSMODEL)
    out = [t if t.get("type") == "function" else {"type": "function", "function": t} for t in out]
    return {"tools": out, "name_map": name_map}


def call_strings(calls):
    return convert_to_function_call([{c["name"]: c["arguments"]} for c in calls]) if calls else []


def score_single(req):
    model_output = [{c["name"]: c["arguments"]} for c in req["calls"]]
    if not model_output:
        return {"valid": False, "error_type": "no_function_call", "error": "model made no call"}
    r = ast_checker(req["functions"], model_output, req["ground_truth"], Language.PYTHON, req["category"], AST_MODEL)
    return {"valid": bool(r["valid"]), "error_type": r.get("error_type"), "error": str(r.get("error"))[:500]}


def mt_start(req):
    it = req["item"]
    execute_multi_turn_func_call([], it["initial_config"], it["involved_classes"], safe(req["uid"]), it["id"],
                                 long_context=False, is_evaL_run=False)
    return {}


def mt_exec(req):
    it = req["item"]
    strings = call_strings(req["calls"])
    results, _ = execute_multi_turn_func_call(strings, it["initial_config"], it["involved_classes"],
                                              safe(req["uid"]), it["id"], long_context=False, is_evaL_run=False)
    return {"results": [str(r) for r in results], "call_strings": strings}


def mt_score(req):
    entry = dict(req["item"], function=req["functions"], missed_function=req["missed_function"])
    cat = "multi_turn_" + req["category"]
    # instance cache is keyed by model_name + entry id: the attempt uid keeps passes/attempts apart
    r = multi_turn_checker(req["decoded"], req["ground_truth"], entry, cat, safe(req["uid"]) + "_score")
    return {"valid": bool(r["valid"]), "error_type": r.get("error_type"), "error": str(r.get("error_message"))[:500]}


def cleanup(req):
    tag = safe(req["uid"])
    for k in [k for k in vars(multi_turn_utils) if tag in k]:
        del vars(multi_turn_utils)[k]
    return {}


OPS = {"tools": tools, "score_single": score_single, "mt_start": mt_start, "mt_exec": mt_exec,
       "mt_score": mt_score, "cleanup": cleanup, "ping": lambda r: {"pong": True}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            resp = {"ok": True, **OPS[req["op"]](req)}
        except Exception as e:  # noqa: BLE001
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        PROTO.write(json.dumps(resp, default=str) + "\n")
        PROTO.flush()


if __name__ == "__main__":
    main()
