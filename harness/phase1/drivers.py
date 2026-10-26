"""Phase 1 task drivers: BFCL single-turn, BFCL multi-turn (FC loop as bfcl-eval's base handler), tau2 telecom solo.

Each driver returns (attempt_row, transcript_rows). Scoring is always the official checker in its worker
(benchmarks never graded by us). Prompt caching is off and there is no output cap beyond the 16K context
(D-073, D-085): a context overflow or a generation that fills the context is a `context_overflow` failure.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from typing import List

from harness.phase1 import toolcalls as T
from harness.phase1.backends import CTX, ContextOverflow
from harness.phase1.metrics import call_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BFCL_MAX_STEPS_PER_TURN = 20  # bfcl_eval.constants.default_prompts.MAXIMUM_STEP_LIMIT (force-quit when exceeded)
BFCL_ADDED_FUNCTIONS_PROMPT = "I have updated some more functions you can choose from. What about now?"  # ..._FC
TASK_WALL_CAP_S = 3600
CALL_MARKUP = re.compile(r"<\|tool_call_start\|>.*?<\|tool_call_end\|>|<tool_call>.*?</tool_call>|"
                         r'<function name="[^"]+">.*?</function>|<function=[\w.-]+>.*?</function>', re.S)


class TaskEnd(Exception):
    def __init__(self, failure, detail=""):
        super().__init__(failure)
        self.failure, self.detail = failure, detail


class Worker:
    """JSON-lines client for a worker process in its own venv."""

    def __init__(self, venv: str, script: str, log_path: str):
        self.argv = [os.path.join(ROOT, venv, "bin", "python"), os.path.join(ROOT, "harness", "phase1", "workers", script)]
        self.log_path = log_path
        self.p = None
        self._start()

    def _start(self):
        self.log = open(self.log_path, "a")
        self.p = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
                                  cwd=ROOT)

    def call(self, **req):
        if self.p.poll() is not None:
            self._start()
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"worker {self.argv[-1]} died; see {self.log_path}")
        r = json.loads(line)
        if not r.get("ok"):
            raise RuntimeError(f"worker error in {req.get('op')}: {r.get('error')}\n{r.get('trace', '')}")
        return r

    def close(self):
        if self.p and self.p.poll() is None:
            self.p.stdin.close()
            try:
                self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.p.kill()
        self.log.close()


class Ctx:
    """What a driver needs: server, thinking kwargs, workers, wall-clock deadline, transcript sink."""

    def __init__(self, server, template_kwargs, bfcl: Worker, tau2: Worker):
        self.server, self.tkw, self.bfcl, self.tau2 = server, template_kwargs, bfcl, tau2
        self.deadline = None
        self.transcript: List[dict] = []
        self.steps: List[dict] = []


def model_step(ctx: Ctx, messages: List[dict], tools: List[dict], turn: int, name_map: dict = None):
    """One model call -> (assistant_message, calls[original names], step_row). Raises TaskEnd on overflow/timeout."""
    if ctx.deadline and time.time() > ctx.deadline:
        raise TaskEnd("timeout", f"task exceeded {TASK_WALL_CAP_S} s")
    try:
        res = ctx.server.chat(messages, tools, ctx.tkw)
    except ContextOverflow as e:
        ctx.steps.append({"turn": turn, "step": len(ctx.steps), "context_overflow": True, "error": str(e)[:300]})
        raise TaskEnd("context_overflow", str(e)[:300]) from None
    m = call_metrics(res, CTX)
    ex = T.extract(res["server_calls"], res["content"], tools)
    schema_errors = {c["id"]: T.validate(c, tools) for c in ex["calls"]}
    content = res["content"]
    if ex["source"] and ex["source"].startswith("text:"):
        content = CALL_MARKUP.sub("", content).strip()  # the call itself goes back as tool_calls, not twice
    msg = {"role": "assistant", "content": content}
    if ex["calls"]:
        msg["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in ex["calls"]]
    nm = name_map or {}
    calls = [{"id": c["id"], "name": nm.get(c["name"], c["name"]), "arguments": c["arguments"]} for c in ex["calls"]]
    step = dict(m, turn=turn, step=len(ctx.steps), n_calls=len(calls), call_names=[c["name"] for c in calls],
                parse_source=ex["source"], malformed=ex["malformed"],
                n_schema_invalid=sum(1 for v in schema_errors.values() if v),
                schema_errors=[e for v in schema_errors.values() for e in v][:10])
    ctx.steps.append(step)
    ctx.transcript.append({"turn": turn, "step": step["step"], "messages_in": len(messages), "reasoning": res["reasoning"],
                           "content": res["content"], "calls": calls, "finish_reason": res.get("finish_reason")})
    if step["truncated"]:
        raise TaskEnd("context_overflow", "generation filled the 16K context")
    return msg, calls, step


# ---------------------------------------------------------------------------------------------- BFCL single
def run_bfcl_single(ctx: Ctx, rec: dict, gold: dict) -> dict:
    t = ctx.bfcl.call(op="tools", functions=rec["item"]["function"])
    messages = [m for turn in rec["item"]["question"] for m in turn]
    _, calls, step = model_step(ctx, messages, t["tools"], 0, t["name_map"])
    if rec["scoring"] == "bfcl_irrelevance":
        ok = not calls
        return {"success": ok, "failure": None if ok else "spurious_call",
                "score": {"checker": "bfcl_irrelevance", "n_calls": len(calls)}}
    if not calls:
        return {"success": False, "failure": "malformed_call" if step["malformed"] else "no_call",
                "score": {"checker": "bfcl_ast", "error_type": "no_function_call"}}
    s = ctx.bfcl.call(op="score_single", category=rec["source_category"], functions=rec["item"]["function"],
                      calls=calls, ground_truth=gold["ground_truth"])
    return {"success": s["valid"], "failure": None if s["valid"] else "wrong_call",
            "score": {"checker": "bfcl_ast", "error_type": s["error_type"], "error": s["error"]}}


# ---------------------------------------------------------------------------------------------- BFCL multi
def run_bfcl_multi(ctx: Ctx, rec: dict, gold: dict, uid: str) -> dict:
    it = rec["item"]
    functions = list(rec["functions"])
    held = {int(k): v for k, v in (rec.get("missed_function_docs") or {}).items()}
    ctx.bfcl.call(op="mt_start", uid=uid, item=it)
    t = ctx.bfcl.call(op="tools", functions=functions)
    messages: List[dict] = []
    decoded: List[List[List[str]]] = []
    try:
        for turn, turn_msgs in enumerate(it["question"]):
            if turn in held:  # held-out functions return at this turn, with BFCL's fixed user message
                functions += held[turn]
                t = ctx.bfcl.call(op="tools", functions=functions)
                turn_msgs = [{"role": "user", "content": BFCL_ADDED_FUNCTIONS_PROMPT}]
            messages += turn_msgs
            turn_decoded, count = [], 0
            while True:
                msg, calls, _ = model_step(ctx, messages, t["tools"], turn, t["name_map"])
                messages.append(msg)
                if not calls:  # empty / undecodable response ends the turn (base_handler)
                    break
                ex = ctx.bfcl.call(op="mt_exec", uid=uid, item=it, calls=calls)
                turn_decoded.append(ex["call_strings"])
                for c, res in zip(msg["tool_calls"], ex["results"]):
                    messages.append({"role": "tool", "tool_call_id": c["id"], "content": res})
                count += 1
                if count > BFCL_MAX_STEPS_PER_TURN:
                    decoded.append(turn_decoded)
                    raise TaskEnd("step_cap", f"turn {turn} exceeded {BFCL_MAX_STEPS_PER_TURN} steps (force-quit)")
            decoded.append(turn_decoded)
        s = ctx.bfcl.call(op="mt_score", uid=uid, item=it, category=rec["source_category"], functions=rec["functions"],
                          missed_function=rec.get("missed_function_docs") or {}, decoded=decoded,
                          ground_truth=gold["ground_truth"])
        return {"success": s["valid"], "failure": None if s["valid"] else "wrong_state_or_response",
                "turns": len(it["question"]),
                "score": {"checker": "bfcl_multi_turn", "error_type": s["error_type"], "error": s["error"]}}
    finally:
        ctx.bfcl.call(op="cleanup", uid=uid)


# ---------------------------------------------------------------------------------------------- tau2 telecom
TAU2_FAILURES = {"agent_stop": None, "agent_error": "agent_error", "too_many_errors": "too_many_errors",
                 "max_steps": "step_cap"}


def run_telecom(ctx: Ctx, rec: dict, gold: dict, uid: str) -> dict:
    task = dict(rec["item"], evaluation_criteria=gold["evaluation_criteria"])
    st = ctx.tau2.call(op="start", uid=uid, task=task)
    messages = [{"role": "system", "content": st["system_prompt"]}]
    termination = None
    try:
        try:
            while termination is None:
                msg, calls, _ = model_step(ctx, messages, st["tools"], 0)
                messages.append(msg)
                r = ctx.tau2.call(op="step", uid=uid, content=msg["content"], calls=calls)
                for c, res in zip(msg.get("tool_calls") or [], r["results"]):
                    messages.append({"role": "tool", "tool_call_id": c["id"], "content": res["content"]})
                if r["done"]:
                    termination = r["termination"]
        except TaskEnd as e:
            termination = {"context_overflow": "context_window_exceeded", "timeout": "timeout"}.get(e.failure, "unexpected_error")
            f = ctx.tau2.call(op="finish", uid=uid, termination=termination)
            raise TaskEnd(e.failure, e.detail) from None
        f = ctx.tau2.call(op="finish", uid=uid, termination=termination)
        ok = f["reward"] == 1.0
        failure = None if ok else (TAU2_FAILURES.get(termination) or "wrong_state")
        return {"success": ok, "failure": failure,
                "score": {"checker": "tau2_evaluate_simulation_ALL", "reward": f["reward"], "termination": termination,
                          "reward_breakdown": (f["reward_info"] or {}).get("reward_breakdown")}}
    finally:
        ctx.tau2.call(op="cleanup", uid=uid)
