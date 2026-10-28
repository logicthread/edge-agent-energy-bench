#!/usr/bin/env python3
"""Replay telecom tool calls locally for an ENV-only diagnostic; preserve strict scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_phase1_rtx import load_archives  # noqa: E402
from scripts.run_phase1_rtx import load_cases  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tau2-source", required=True, type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    upstream = args.tau2_source.resolve()
    os.environ["TAU2_DATA_DIR"] = str(upstream / "data")
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(upstream / "src"))
    stdout = sys.stdout
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator

    from harness.phase1.workers import tau2_worker as worker

    sys.stdout = stdout  # the JSON-lines worker redirects its own library chatter
    cases = {record["task_id"]: (record, gold) for _, record, gold in load_cases("subset_150")}
    points, inputs = load_archives(folder)
    output = []
    summaries = []
    for point in points:
        rows = point["rows"]
        if len(rows) != 150 or len({r["task_id"] for r in rows}) != 150:
            continue
        telecom = {r["task_id"]: r for r in rows if r["source"] == "tau2_bench"}
        if len(telecom) != 20:
            continue
        with zipfile.ZipFile(folder / point["archive"]) as archive:
            member = next(
                name
                for name in archive.namelist()
                if name.endswith("/transcripts.jsonl") and Path(name).parent.name == point["config"]
            )
            transcripts = {
                r["task_id"]: r["transcript"]
                for r in [json.loads(line) for line in archive.read(member).decode().splitlines()]
            }
        results = []
        for task_id, attempt in telecom.items():
            record, gold = cases[task_id]
            task = {**record["item"], "evaluation_criteria": gold["evaluation_criteria"]}
            bases = set(task["evaluation_criteria"]["reward_basis"])
            if not bases.issubset({"ENV_ASSERTION", "ACTION"}):
                raise ValueError("Unsupported reward basis: " + str(bases))
            uid = point["config"] + "__diagnostic__" + task_id
            result = {
                "config": point["config"],
                "started_epoch": point["meta"]["started_epoch"],
                "task_id": task_id,
                "strict_success": bool(attempt["success"]),
                "primary_failure": attempt.get("failure"),
                "environment_goal_success": None,
                "strict_replay_matches": None,
                "diagnostic_error": None,
            }
            try:
                worker.start({"uid": uid, "task": task})
                termination = None
                for step in transcripts[task_id]:
                    # A context-overflow record contains no returned assistant message.
                    if "calls" not in step:
                        continue
                    response = worker.step(
                        {"uid": uid, "content": step.get("content") or "", "calls": step["calls"]}
                    )
                    if response["done"]:
                        termination = response["termination"]
                        break
                if termination is None:
                    termination = {
                        "context_overflow": "context_window_exceeded",
                        "step_cap": "max_steps",
                        "timeout": "timeout",
                    }.get(attempt.get("failure"))
                if termination is None:
                    raise ValueError("Cannot reconstruct original termination")
                replay = worker.finish({"uid": uid, "termination": termination})
                result["strict_replay_matches"] = (replay["reward"] == 1.0) == bool(
                    attempt["success"]
                )
                if not result["strict_replay_matches"]:
                    raise ValueError("Replayed strict score differs from measured strict score")
                state = worker.STATE[uid]
                diagnostic = EnvironmentEvaluator.calculate_reward(
                    environment_constructor=worker.registry.get_env_constructor("telecom"),
                    task=state["task"],
                    full_trajectory=state["messages"],
                    solo_mode=True,
                    strict_replay=True,
                )
                result["environment_goal_success"] = diagnostic.reward == 1.0
                result["environment_reward_info"] = diagnostic.model_dump(mode="json")
                result["original_termination"] = termination
            except Exception as exc:
                result["diagnostic_error"] = type(exc).__name__ + ": " + str(exc)[:1500]
            finally:
                worker.cleanup({"uid": uid})
            results.append(result)
            print(
                "DIAGNOSTIC",
                point["config"],
                task_id,
                result["environment_goal_success"],
                result["diagnostic_error"],
                flush=True,
            )
        output += results
        summaries.append(
            {
                "config": point["config"],
                "started_epoch": point["meta"]["started_epoch"],
                "tasks": len(results),
                "strict_successes": sum(r["strict_success"] for r in results),
                "environment_goal_successes": sum(
                    r["environment_goal_success"] is True for r in results
                ),
                "goal_success_without_strict_success": sum(
                    r["environment_goal_success"] is True and not r["strict_success"]
                    for r in results
                ),
                "diagnostic_errors": sum(r["diagnostic_error"] is not None for r in results),
            }
        )
    provenance = {
        "scope": "Post-hoc local CPU tool replay with the official EnvironmentEvaluator, bypassing only its termination gate; ENV only, excludes ACTION/COMMUNICATE and does not replace strict scores.",
        "inputs": inputs,
        "summaries": summaries,
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                Path(__file__),
                Path(worker.__file__),
                upstream / "src/tau2/evaluator/evaluator_env.py",
            ]
        },
    }
    target = folder / "diagnostics"
    target.mkdir(exist_ok=True)
    (target / "telecom-environment.jsonl").write_text("".join(json.dumps(r) + "\n" for r in output))
    (target / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    if summaries:
        with (target / "telecom-environment-summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
    print("Diagnostic acquisitions:", len(summaries))


if __name__ == "__main__":
    main()
