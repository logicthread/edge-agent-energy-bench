"""Replay tau2 telecom gold through tau2's own environment (v1.0.1) and check every env assertion.

For each telecom record, twice: tau2's native verify_task semantics (non-solo env, original requestor) and
solo routing (every call from the assistant; tau2 routes device tools to the user toolset). Each pass:
build the env, apply the task's initial state,
apply the gold actions (syncing tools after each call, as tau2 does), then run every
evaluation_criteria env assertion with tau2's run_env_assertion. All must pass.

Needs the tau2 env (D-051):
    UV_PROJECT_ENVIRONMENT=$PWD/.venv-tau2 uv sync --frozen --no-dev --python 3.12 --project work/upstream/tau2-v1.0.1
    .venv-tau2/bin/python benchmarks/phase1/replay_gold_tau2.py
"""
import json
import os
import sys

from tau2.data_model.tasks import Task
from tau2.registry import registry

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ["multi_turn_200", "dev_multi_turn_20"]


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def main():
    make_env = registry.get_env_constructor("telecom")
    bad = total = 0
    for name in SETS:
        for rec, gold in zip(load(os.path.join(HERE, f"{name}.jsonl")), load(os.path.join(HERE, "answers", f"{name}.jsonl"))):
            if rec["source"] != "tau2_bench":
                continue
            total += 1
            task = Task.model_validate({**rec["item"], "evaluation_criteria": gold["evaluation_criteria"]})
            init = task.initial_state
            failed, errors = {}, []
            # native = tau2's own verify_task semantics (non-solo env, original requestor);
            # solo = what our solo agent does (every call from the assistant; tau2 routes device tools)
            for mode in ("native", "solo"):
                env = make_env(solo_mode=(mode == "solo"))
                env.set_state(initialization_data=init.initialization_data if init else None,
                              initialization_actions=init.initialization_actions if init else None,
                              message_history=[])
                for action in task.evaluation_criteria.actions or []:
                    try:
                        env.make_tool_call(tool_name=action.name,
                                           requestor="assistant" if mode == "solo" else action.requestor,
                                           **action.arguments)
                        env.sync_tools()  # as tau2's verify_task and orchestrator do after each call
                    except Exception as e:  # noqa: BLE001
                        errors.append(f"{mode} action {action.name}: {e}")
                unmet = [a.func_name for a in task.evaluation_criteria.env_assertions or []
                         if not env.run_env_assertion(a, raise_assertion_error=False)]
                if unmet:
                    failed[mode] = unmet
            if errors or failed:
                bad += 1
                print("FAIL", rec["task_id"], rec["source_id"], errors[:2], "unmet:", failed)
    print(f"{total - bad}/{total} tau2 telecom gold records satisfy every env assertion after replay")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
