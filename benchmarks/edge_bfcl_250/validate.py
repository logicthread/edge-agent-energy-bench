"""Validate physical files, unchanged payloads, grading alignment and isolation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from benchmarks.edge_bfcl_250.dataset import HERE, SETS, load_split, verify_hashes
from benchmarks.edge_bfcl_300.build import static_errors
from benchmarks.edge_bfcl_300.dataset import HERE as PARENT


def validate(directory=HERE):
    directory = Path(directory)
    manifest = verify_hashes(directory)
    errors, ids, scenarios, count = [], set(), set(), 0
    audit = {r["task_id"]: r for r in json.loads((directory / "overlap-audit.json").read_text())}
    for split in SETS:
        pairs = load_split(split, directory, include_answers=True)
        source_split = "multi_turn_100" if split == "multi_turn_50" else split
        for relative in (f"{source_split}.jsonl", f"answers/{source_split}.jsonl"):
            source_lines = {
                json.loads(line)["task_id"]: line
                for line in (PARENT / relative).read_bytes().splitlines(keepends=True)
            }
            target = relative.replace("multi_turn_100", "multi_turn_50")
            for line in (directory / target).read_bytes().splitlines(keepends=True):
                if source_lines.get(json.loads(line)["task_id"]) != line:
                    errors.append(f"Changed parent payload: {target}")
        for record, answer in pairs:
            count += 1
            errors.extend(f"{record['task_id']}: {e}" for e in static_errors(record, answer))
            if record["task_id"] in ids:
                errors.append("Repeated task across splits")
            ids.add(record["task_id"])
            if record["kind"] == "multi_turn":
                scenario = record["source_id"].rsplit("_", 1)[1]
                if scenario in scenarios:
                    errors.append("Underlying multi-turn scenario repeated across splits")
                scenarios.add(scenario)
        categories = dict(sorted(Counter(r["source_category"] for r, _ in pairs).items()))
        if categories != manifest["sets"][split]["categories"]:
            errors.append("Category composition mismatch")
    unused = sum(
        not audit[r["task_id"]]["historical_scenario_overlap"]
        for r in load_split("multi_turn_50", directory)
    )
    if unused != 20:
        errors.append("Expected 20 historically unused evaluation scenarios")
    return {
        "valid": not errors,
        "errors": errors,
        "checked_task_count": count,
        "evaluation_tasks": manifest["evaluation_tasks"],
        "historically_unused_evaluation_multi_scenarios": unused,
        "evaluation_multi_user_turn_counts": dict(
            sorted(
                Counter(
                    sum(any(m["role"] == "user" for m in step) for step in r["item"]["question"])
                    for r in load_split("multi_turn_50", directory)
                ).items()
            )
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = validate(args.directory)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
