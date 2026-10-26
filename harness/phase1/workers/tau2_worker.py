"""tau2-bench v1.0.1 telecom solo worker: env, tool schemas, execution and official scoring (runs in .venv-tau2).

JSON-lines protocol on stdin/stdout (see bfcl_worker.py). Mirrors tau2's solo orchestration:
the agent sees agent tools + user-device tools + `done`, every call is made as the assistant and executed
through Environment.get_response (which syncs tools); a text reply that is not a stop ends the run as
AGENT_ERROR; `done` ends it as AGENT_STOP; 200 orchestrator steps / 10 tool errors are the limits.
Scoring = tau2's evaluate_simulation(EvaluationType.ALL, solo_mode=True) on the recorded trajectory
(env assertions + action/communicate checks; no LLM judge unless a task's basis asks for one).

ops:
  start  {uid, task}                     -> {system_prompt, tools}
  step   {uid, content, calls}           -> {results: [{id, name, content, error}], done, termination}
  finish {uid, termination}              -> {reward, reward_info}
  cleanup{uid}
Calls are [{"id", "name", "arguments"}].
"""
import json
import sys
import time
import traceback
import uuid

PROTO = sys.stdout
sys.stdout = sys.stderr

from loguru import logger  # noqa: E402

logger.remove()
logger.add(sys.stderr, level="WARNING")

from tau2.agent.llm_agent import AGENT_SOLO_INSTRUCTION, SYSTEM_PROMPT_SOLO, LLMSoloAgent  # noqa: E402
from tau2.config import DEFAULT_MAX_ERRORS, DEFAULT_MAX_STEPS  # noqa: E402
from tau2.data_model.message import AssistantMessage, ToolCall  # noqa: E402
from tau2.data_model.simulation import SimulationRun, TerminationReason  # noqa: E402
from tau2.data_model.tasks import Task  # noqa: E402
from tau2.environment.tool import as_tool  # noqa: E402
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation  # noqa: E402
from tau2.registry import registry  # noqa: E402

DOMAIN = "telecom"
STATE = {}


def done() -> str:
    """Call this function when you are done with the task."""
    return LLMSoloAgent.STOP_TOKEN


def start(req):
    task = Task.model_validate(req["task"])
    env = registry.get_env_constructor(DOMAIN)(solo_mode=True)
    init = task.initial_state
    env.set_state(initialization_data=init.initialization_data if init else None,
                  initialization_actions=init.initialization_actions if init else None,
                  message_history=[])
    tools = env.get_tools() + (env.get_user_tools() or [])
    schemas = [t.openai_schema for t in tools] + [as_tool(done).openai_schema]  # same stop tool as LLMSoloAgent
    instruction = AGENT_SOLO_INSTRUCTION.format(stop_function_name=LLMSoloAgent.STOP_FUNCTION_NAME,
                                                stop_token=LLMSoloAgent.STOP_TOKEN)
    prompt = SYSTEM_PROMPT_SOLO.format(agent_instruction=instruction, domain_policy=env.get_policy(), ticket=task.ticket)
    STATE[req["uid"]] = {"task": task, "env": env, "messages": [], "steps": 0, "errors": 0, "t0": time.time()}
    return {"system_prompt": prompt, "tools": schemas, "max_steps": DEFAULT_MAX_STEPS, "max_errors": DEFAULT_MAX_ERRORS}


def step(req):
    s = STATE[req["uid"]]
    calls = [ToolCall(id=c.get("id") or uuid.uuid4().hex[:12], name=c["name"], arguments=c.get("arguments") or {},
                      requestor="assistant") for c in req["calls"]]
    stop = any(c.name == LLMSoloAgent.STOP_FUNCTION_NAME for c in calls)
    if stop:  # tau2 turns a `done` call into a stop message
        msg = AssistantMessage(role="assistant", content=LLMSoloAgent.STOP_TOKEN)
    else:
        msg = AssistantMessage(role="assistant", content=req.get("content") or None, tool_calls=calls or None)
    s["messages"].append(msg)
    s["steps"] += 1
    if stop:
        return {"results": [], "done": True, "termination": TerminationReason.AGENT_STOP.value}
    if not calls:  # solo mode: text that is not a stop ends the run
        return {"results": [], "done": True, "termination": TerminationReason.AGENT_ERROR.value}
    results = []
    for c in calls:
        tm = s["env"].get_response(c)
        s["messages"].append(tm)
        s["errors"] += int(tm.error)
        results.append({"id": c.id, "name": c.name, "content": tm.content, "error": tm.error})
    s["steps"] += 1
    term = None
    if s["errors"] >= DEFAULT_MAX_ERRORS:
        term = TerminationReason.TOO_MANY_ERRORS.value
    elif s["steps"] >= DEFAULT_MAX_STEPS:
        term = TerminationReason.MAX_STEPS.value
    return {"results": results, "done": term is not None, "termination": term}


def finish(req):
    s = STATE[req["uid"]]
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    sim = SimulationRun(id=req["uid"], task_id=s["task"].id, start_time=now, end_time=now,
                        duration=time.time() - s["t0"], termination_reason=TerminationReason(req["termination"]),
                        messages=s["messages"])
    ri = evaluate_simulation(sim, s["task"], EvaluationType.ALL, solo_mode=True, domain=DOMAIN)
    return {"reward": float(ri.reward), "reward_info": json.loads(ri.model_dump_json())}


def cleanup(req):
    STATE.pop(req["uid"], None)
    return {}


OPS = {"start": start, "step": step, "finish": finish, "cleanup": cleanup, "ping": lambda r: {"pong": True}}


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
