"""Canonical text rendering of every candidate item, used only for token-length screening.

Reads upstream data files as data; never imports or executes BFCL or tau2 code.
The rendering is a model-neutral stand-in for a chat template: system preamble + JSON tool
schemas + every user turn (+ BFCL multi-turn gold call strings, as a floor on assistant output).
Tool *outputs* are not included (they need the upstream executors), so multi-step lengths are
lower bounds on the real context.

usage: python3 benchmarks/phase1/render.py <upstream_dir> <out.json>
"""
import ast
import glob
import json
import os
import sys

SYS = "You have access to the following tools. Respond with tool calls when needed.\n"

SINGLE_CATS = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance", "live_simple",
               "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance", "live_relevance"]
MULTI_CATS = ["base", "miss_func", "miss_param", "long_context"]


def jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def bfcl_dir(upstream):
    return os.path.join(upstream, "bfcl_eval-2026.3.23", "bfcl_eval")


def multi_turn_doc_map(upstream):
    """MULTI_TURN_FUNC_DOC_FILE_MAPPING, read by parsing (not importing) the constants module."""
    src = open(os.path.join(bfcl_dir(upstream), "constants", "executable_backend_config.py")).read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "MULTI_TURN_FUNC_DOC_FILE_MAPPING":
            return ast.literal_eval(node.value)
    raise KeyError("MULTI_TURN_FUNC_DOC_FILE_MAPPING not found")


def bfcl_multi_turn_functions(upstream, entry):
    data = os.path.join(bfcl_dir(upstream), "data")
    mapping = multi_turn_doc_map(upstream)
    return [d for c in entry["involved_classes"] for d in jsonl(os.path.join(data, "multi_turn_func_doc", mapping[c]))]


def telecom_tools(tau2):
    """Agent + user-device tool signatures/docstrings, extracted statically from the tau2 source."""
    tools = []
    for name in ["tools.py", "user_tools.py"]:
        tree = ast.parse(open(os.path.join(tau2, "src", "tau2", "domains", "telecom", name)).read())
        for n in ast.walk(tree):
            if not isinstance(n, ast.FunctionDef):
                continue
            decorated = any((isinstance(d, ast.Call) and getattr(d.func, "id", "") == "is_tool")
                            or getattr(d, "id", "") == "is_tool" for d in n.decorator_list)
            if decorated:
                props = {a.arg: {"type": ast.unparse(a.annotation) if a.annotation else "string"}
                         for a in n.args.args if a.arg != "self"}
                tools.append({"type": "function", "function": {
                    "name": n.name, "description": ast.get_docstring(n) or "",
                    "parameters": {"type": "object", "properties": props}}})
    return tools


def telecom_system_prompt(tau2):
    td = os.path.join(tau2, "data", "tau2", "domains", "telecom")
    policy = ("<main_policy>\n" + open(os.path.join(td, "main_policy_solo.md")).read()
              + "\n</main_policy>\n<tech_support_policy>\n" + open(os.path.join(td, "tech_support_manual.md")).read()
              + "\n</tech_support_policy>")
    agent_src = open(os.path.join(tau2, "src", "tau2", "agent", "llm_agent.py")).read()
    instruction = agent_src.split('AGENT_SOLO_INSTRUCTION = """')[1].split('"""')[0].strip()
    instruction = instruction.format(stop_function_name="done", stop_token="###STOP###")
    return "<instructions>\n" + instruction + "\n</instructions>\n<policy>\n" + policy + "\n</policy>\n<ticket>\n"


def render_all(upstream):
    data = os.path.join(bfcl_dir(upstream), "data")
    items = {}
    for cat in SINGLE_CATS:
        for e in jsonl(os.path.join(data, f"BFCL_v4_{cat}.json")):
            msgs = [m for turn in e["question"] for m in turn]
            items[e["id"]] = SYS + json.dumps(e["function"]) + "\n" + "\n".join(
                f"{m['role']}: {m['content']}" for m in msgs)
    for cat in MULTI_CATS:
        gold = {a["id"]: a["ground_truth"] for a in jsonl(os.path.join(data, "possible_answer", f"BFCL_v4_multi_turn_{cat}.json"))}
        for e in jsonl(os.path.join(data, f"BFCL_v4_multi_turn_{cat}.json")):
            turns = "\n".join(f"{m['role']}: {m['content']}" for t in e["question"] for m in t)
            calls = "\n".join(c for t in gold[e["id"]] for c in t)
            items[e["id"]] = SYS + json.dumps(bfcl_multi_turn_functions(upstream, e)) + "\n" + turns + "\n" + calls
    tau2 = os.path.join(upstream, "tau2-v1.0.1")
    prefix = SYS + json.dumps(telecom_tools(tau2)) + "\n" + telecom_system_prompt(tau2)
    td = os.path.join(tau2, "data", "tau2", "domains", "telecom")
    for t in json.load(open(os.path.join(td, "tasks.json"))):
        items["telecom::" + t["id"]] = prefix + t["ticket"] + "\n</ticket>"
    return items


if __name__ == "__main__":
    out = render_all(sys.argv[1])
    json.dump(out, open(sys.argv[2], "w"))
    print(len(out), "renderings")
