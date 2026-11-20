"""Per-model development check; never reads evaluation tasks or gold outputs."""

import argparse
import copy
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path.cwd()))

from benchmarks.edge_bfcl_250.dataset import prompt_for_turn
from harness.config_study.backend import ConfigServer
from harness.config_study.execution import Worker, absolute_deadline
from harness.config_study.records import ROOT, lock_inputs, selected_tasks, template_kwargs, write_json
from harness.config_study.runner import reset_measurement_brightness

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=pathlib.Path, required=True)
parser.add_argument("--out", type=pathlib.Path, required=True)
args = parser.parse_args()
config = json.loads(args.config.read_text())
if config["stage"] != "development" or config["runtime"]["speculation"] != "ngram-simple":
    raise ValueError("Requires a development prompt-lookup speculative config")
args.out.mkdir(parents=True, exist_ok=False)
task_ids = ["edge1-dst-003", "edge1-dst-008"]
result = {
    "purpose": "Per-model development speculative mechanism/equivalence check; no evaluation scores",
    "model": config["model"]["name"],
    "state": "checking",
    "runs": {},
}
worker = server = None
try:
    reset_measurement_brightness()
    worker = Worker(str(ROOT / config["grading_python"]), args.out / "worker.log", ROOT)
    for mode in ("none", "ngram-simple"):
        candidate = copy.deepcopy(config)
        candidate.pop("speculation_admission", None)
        candidate["runtime"]["speculation"] = mode
        if mode == "none":
            candidate["runtime"].pop("speculation_parameters", None)
        directory = args.out / mode
        directory.mkdir()
        lock = lock_inputs(candidate, "dev", task_ids)
        write_json(directory / "lock.json", lock)
        server = ConfigServer(candidate, lock, directory)
        server.start()
        evidence = server.evidence()
        write_json(directory / "effective_settings.json", evidence)
        if not evidence["all_verified"]:
            raise RuntimeError("Speculative/runtime activation not verified")
        cases = {}
        for record, _ in selected_tasks("dev", task_ids, "single_turn")["dev_single_turn_20"]:
            prompt = prompt_for_turn(record, 0)
            offered = worker.call(op="tools", functions=prompt["functions"])
            server.reset_cache()
            with absolute_deadline(100):
                response = server.chat(
                    prompt["messages"], offered["tools"], template_kwargs(candidate["runtime"]), timeout=100
                )
            normalized = {
                "content": response["content"],
                "reasoning": response["reasoning"],
                "calls": [{"name": call["name"], "arguments": call["arguments"]} for call in response["server_calls"]],
            }
            cases[record["task_id"]] = {
                "normalized_output": normalized,
                "usage": response["usage"],
                "timings": response["timings"],
                "speculation": response.get("speculation"),
            }
            write_json(directory / (record["task_id"] + ".json"), cases[record["task_id"]])
        result["runs"][mode] = cases
        write_json(args.out / "check.json", result)
        server.stop()
        server = None
    checks = {
        task_id: result["runs"]["none"][task_id]["normalized_output"]
        == result["runs"]["ngram-simple"][task_id]["normalized_output"]
        for task_id in task_ids
    }
    result.update(state="complete", decoded_output_equal=checks, all_equal=all(checks.values()))
    write_json(args.out / "check.json", result)
except BaseException as error:
    result.update(state="failed", error_type=type(error).__name__, error=str(error))
    write_json(args.out / "check.json", result)
    raise
finally:
    if server:
        server.stop()
    if worker:
        worker.close()
