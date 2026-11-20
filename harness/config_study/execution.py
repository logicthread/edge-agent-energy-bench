"""Safe current-turn exposure and strict task/scenario scoring."""

from __future__ import annotations

import contextlib
import json
import queue
import re
import signal
import subprocess
import threading
import time

from benchmarks.edge_bfcl_250.dataset import prompt_for_turn
from harness.config_study.records import template_kwargs
from harness.phase1 import toolcalls
from harness.phase1.backends import ContextOverflow
from harness.phase1.metrics import call_metrics

MARKUP = re.compile(
    r"<\|tool_call_start\|>.*?<\|tool_call_end\|>|<tool_call>.*?</tool_call>|"
    r'<function name="[^"]+">.*?</function>|<function=[\w.-]+>.*?</function>',
    re.S,
)


class TaskEnd(Exception):
    def __init__(self, failure, detail=""):
        super().__init__(detail or failure)
        self.failure, self.detail = failure, detail


@contextlib.contextmanager
def absolute_deadline(seconds):
    """Main-process deadline includes socket reads, tool calls and grading."""

    def expired(_signum, _frame):
        raise TaskEnd("timeout", "Absolute whole-task deadline exceeded")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class Worker:
    def __init__(self, python, log, cwd):
        self.log = open(log, "a")
        self.process = subprocess.Popen(
            [python, "-m", "harness.config_study.bfcl_worker"],
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
        )
        self.replies = queue.Queue()

        def reader():
            for line in self.process.stdout:
                self.replies.put(line)
            self.replies.put(None)

        self.thread = threading.Thread(target=reader, daemon=True)
        self.thread.start()

    def call(self, timeout=30, **request):
        if self.process.poll() is not None:
            raise RuntimeError("BFCL worker exited")
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        try:
            line = self.replies.get(timeout=max(0.01, timeout))
        except queue.Empty as error:
            raise TaskEnd("environment_timeout", "BFCL worker did not reply") from error
        if line is None:
            raise RuntimeError("BFCL worker closed its protocol stream")
        result = json.loads(line)
        if not result.get("ok"):
            raise RuntimeError(f"BFCL {request.get('op')}: {result.get('error')}")
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # Owned stuck worker cleanup after failure, never the pause path.
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        self.process.stdout.close()
        self.log.close()


class Trajectory:
    def __init__(self, server, worker, runtime, event, resource_guard=None):
        self.server, self.worker, self.runtime, self.event = server, worker, runtime, event
        self.steps = []
        self.resource_guard = resource_guard
        self.completed_scripted_steps = 0
        self.deadline = time.monotonic() + runtime["task_timeout_s"]

    def rpc(self, **request):
        return self.worker.call(
            timeout=min(60, max(0.01, self.deadline - time.monotonic())), **request
        )

    def step(self, messages, functions, turn):
        if self.resource_guard:
            self.resource_guard()
        offered = self.rpc(op="tools", functions=functions)
        request = {
            "messages": messages,
            "tools": offered["tools"],
            "chat_template_kwargs": template_kwargs(self.runtime),
        }
        # Model request contains only visible history, offered tools and native control.
        self.event({"type": "model_request", "turn": turn, "request": request})
        try:
            response = self.server.chat(
                messages,
                offered["tools"],
                request["chat_template_kwargs"],
                timeout=max(0.01, self.deadline - time.monotonic()),
            )
        except ContextOverflow as error:
            raise TaskEnd("context_overflow", str(error)) from error
        except TimeoutError as error:
            # A stream/socket deadline can fire just before SIGALRM. It is the
            # same failed task budget, not a collector failure stopping the queue.
            raise TaskEnd("timeout", f"Model call deadline: {error}") from error
        metrics = call_metrics(response, self.runtime["context"])
        if response.get("speculation") is not None:
            metrics["speculation"] = response["speculation"]
        parsed = toolcalls.extract(response["server_calls"], response["content"], offered["tools"])
        # An empty interrupted output or reasoning-only reply is not valid abstention.
        has_answer = bool(response["content"].strip() or parsed["calls"])
        errors = {
            call["id"]: toolcalls.validate(call, offered["tools"]) for call in parsed["calls"]
        }
        self.steps.append(
            dict(
                metrics,
                turn=turn,
                parse_source=parsed["source"],
                malformed=parsed["malformed"],
                schema_errors=errors,
                tool_calls=len(parsed["calls"]),
            )
        )
        self.event(
            {
                "type": "model_response",
                "turn": turn,
                "response": response,
                "parse": parsed,
                "metrics": metrics,
            }
        )
        if self.resource_guard:
            self.resource_guard()
        if metrics["context_used"] >= self.runtime["context"]:
            raise TaskEnd("context_overflow", "Full context capacity reached")
        if response["finish_reason"] == "length":
            raise TaskEnd("generation_limit", "Predeclared output limit reached")
        if parsed["malformed"] or not has_answer:
            raise TaskEnd("parse_error", "Malformed call or no valid answer output")
        content = (
            MARKUP.sub("", response["content"]).strip()
            if str(parsed["source"]).startswith("text:")
            else response["content"]
        )
        msg = {"role": "assistant", "content": content}
        if parsed["calls"]:
            msg["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
                }
                for c in parsed["calls"]
            ]
        calls = [
            {
                "id": c["id"],
                "name": offered["name_map"].get(c["name"], c["name"]),
                "arguments": c["arguments"],
            }
            for c in parsed["calls"]
        ]
        return msg, calls

    def run(self, record, answer, uid):
        if record["kind"] == "single_turn":
            prompt = prompt_for_turn(record, 0)
            _, calls = self.step(prompt["messages"], prompt["functions"], 0)
            if record["scoring"] == "bfcl_irrelevance":
                return {
                    "success": not calls,
                    "failure": "spurious_call" if calls else None,
                    "score": {"checker": "strict_valid_no_call", "n_calls": len(calls)},
                }
            score = self.rpc(
                op="score_single",
                category=record["source_category"],
                functions=prompt["functions"],
                calls=calls,
                ground_truth=answer["ground_truth"],
            )
            return {
                "success": bool(score["valid"]),
                "failure": None if score["valid"] else "wrong_call",
                "score": score,
            }
        self.rpc(op="mt_start", uid=uid, item=record["item"])
        messages, decoded = [], []
        for turn in range(len(record["item"]["question"])):
            prompt = prompt_for_turn(record, turn)
            # Empty steps restore tools without inventing an extra user message.
            messages.extend(prompt["messages"])
            emitted, count = [], 0
            while True:
                msg, calls = self.step(messages, prompt["functions"], turn)
                messages.append(msg)
                if not calls:
                    break
                count += 1
                if count > self.runtime["max_tool_steps_per_turn"]:
                    raise TaskEnd("step_limit", "Predeclared tool-step cap exceeded")
                executed = self.rpc(op="mt_exec", uid=uid, item=record["item"], calls=calls)
                emitted.append(executed["call_strings"])
                self.event({"type": "tool_results", "turn": turn, "results": executed["results"]})
                for call, result in zip(msg["tool_calls"], executed["results"], strict=True):
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            decoded.append(emitted)
            self.completed_scripted_steps = len(decoded)
        score = self.rpc(
            op="mt_score",
            uid=uid,
            item=record["item"],
            category=record["source_category"],
            functions=record["functions"],
            missed_function=record.get("missed_function_docs") or {},
            decoded=decoded,
            ground_truth=answer["ground_truth"],
        )
        return {
            "success": bool(score["valid"]),
            "failure": None if score["valid"] else "wrong_state_or_response",
            "scripted_steps_completed": len(decoded),
            "score": score,
        }
