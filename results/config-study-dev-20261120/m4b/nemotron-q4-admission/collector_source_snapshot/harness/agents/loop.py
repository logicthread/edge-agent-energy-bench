"""Agent loop: model <-> sandbox tools, with a hard step cap. One call to the model = one step."""
from __future__ import annotations

import json
import time
from typing import Optional

from harness.agents.toolparse import parse_args, parse_text_calls, strip_think
from harness.envs.sandbox_fs import REQUIRED_ARGS, TOOL_NAMES, TOOLS, SandboxFS

SYSTEM_PROMPT = (
    "You are a personal file assistant working inside a sandboxed filesystem. "
    "Use the provided tools to complete the user's task. All paths are absolute from the sandbox root '/'. "
    "Look before you act: list directories and read files when you need their contents. "
    "When the task is complete, call the finish tool exactly once; if the task asks a question, "
    "put the answer in finish."
)


def run_attempt(backend, task, gen: dict, max_steps: int, sandbox_dir: Optional[str] = None) -> dict:
    env = SandboxFS(task.files, task.dirs, base_dir=sandbox_dir)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task.prompt}]
    steps, trace = 0, []
    answer, end_reason, error = None, None, None
    n_valid = n_malformed = n_tool_errors = n_text_parsed = 0
    empty_streak = 0
    t0 = time.time()
    try:
        while steps < max_steps:
            steps += 1
            r = backend.chat(messages, TOOLS, gen)
            content = strip_think(r["content"])
            source = "server"
            calls = []
            for tc in r["tool_calls"]:
                args, err = parse_args(tc["arguments"])
                calls.append({"id": tc["id"], "name": tc["name"], "args": args, "err": err})
            if not calls:
                parsed = parse_text_calls(content)
                if parsed:
                    source = "text"
                    n_text_parsed += 1
                    calls = [{"id": f"call_{steps}_{i}", "name": p["name"], "args": p["args"], "err": None}
                             for i, p in enumerate(parsed)]
            step = {"step": steps, "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                    "wall_s": r["wall_s"], "finish_reason": r["finish_reason"], "calls_source": source if calls else None,
                    "reasoning_chars": len(r["reasoning"]),
                    "prompt_tps": (r["timings"] or {}).get("prompt_per_second"),
                    "decode_tps": (r["timings"] or {}).get("predicted_per_second"),
                    "content": content[:1500], "calls": [], }
            if not calls:
                if content:
                    answer, end_reason = content, "stopped_without_finish"
                    trace.append(step)
                    break
                empty_streak += 1
                step["note"] = "empty response"
                trace.append(step)
                if empty_streak >= 2:
                    end_reason = "empty_responses"
                    break
                messages.append({"role": "user", "content": "Continue with the task using the tools. Call finish when done."})
                continue
            empty_streak = 0
            assistant = {"role": "assistant", "content": "", "tool_calls": []}
            results = []
            finished = False
            for c in calls:
                cid = c["id"]
                arg_json = json.dumps(c["args"] if isinstance(c["args"], dict) else {})
                assistant["tool_calls"].append({"id": cid, "type": "function",
                                                "function": {"name": c["name"] or "", "arguments": arg_json}})
                rec = {"name": c["name"], "args": c["args"]}
                if c["err"] or c["name"] not in TOOL_NAMES or not isinstance(c["args"], dict) \
                        or any(a not in c["args"] for a in REQUIRED_ARGS.get(c["name"], [])):
                    n_malformed += 1
                    msg = c["err"] or (f"unknown tool '{c['name']}'" if c["name"] not in TOOL_NAMES
                                       else f"missing required arguments {REQUIRED_ARGS[c['name']]}")
                    out = f"error: malformed tool call: {msg}"
                    rec["malformed"] = True
                elif c["name"] == "finish":
                    n_valid += 1
                    answer = str(c["args"].get("answer", ""))
                    finished = True
                    out = "ok"
                else:
                    n_valid += 1
                    ok, out = env.call(c["name"], c["args"])
                    if not ok:
                        n_tool_errors += 1
                rec["result"] = out[:500]
                step["calls"].append(rec)
                results.append({"role": "tool", "tool_call_id": cid, "name": c["name"] or "", "content": out})
            messages.append(assistant)
            messages.extend(results)
            trace.append(step)
            if finished:
                end_reason = "finish"
                break
        else:
            end_reason = "step_limit"
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
        end_reason = "error"
    ok, why = task.check(env, answer)
    if ok:
        failure = None
    elif end_reason == "error":
        failure = "error"
    elif end_reason == "step_limit":
        failure = "step_limit"
    elif n_valid == 0 and n_malformed > 0:
        failure = "malformed_calls"
    elif n_valid == 0:
        failure = "no_tool_use"
    else:
        failure = "wrong_outcome"
    env.cleanup()
    return {"task_id": task.id, "difficulty": task.difficulty, "success": ok, "check_detail": why,
            "failure": failure, "end_reason": end_reason, "error": error, "answer": answer,
            "steps": steps, "valid_calls": n_valid, "malformed_calls": n_malformed, "tool_errors": n_tool_errors,
            "text_parsed_steps": n_text_parsed,
            "prompt_tokens": sum((s["prompt_tokens"] or 0) for s in trace),
            "completion_tokens": sum((s["completion_tokens"] or 0) for s in trace),
            "wall_s": round(time.time() - t0, 2), "trace": trace}
