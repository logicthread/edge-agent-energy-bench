"""Validate counts, gold consistency, split isolation, source identity and old-ID exclusion."""

from __future__ import annotations

import argparse
import collections
import json
import tempfile
from pathlib import Path

from .build import HERE, SETS, build, load_jsonl, payload_hash, scenario_id, static_errors
from .dataset import prompt_for_turn, verify_hashes


def validate(directory=HERE, source_archive=None):
    directory = Path(directory)
    manifest = verify_hashes(directory)
    policy = json.loads((directory / "selection-policy.json").read_text())
    historical = json.loads((directory / "historical-exclusions.json").read_text())
    old_ids = {r["source_id"] for r in historical["excluded_tasks"]}
    old_payloads = set(historical["excluded_payload_sha256"])
    old_scenarios = {
        scenario_id(r["source_id"])
        for r in historical["excluded_tasks"]
        if r["kind"] == "multi_turn"
    }
    task_ids, source_ids, payloads, scenarios = set(), set(), set(), set()
    errors, overlap_rows = [], []
    for name, (kind, quotas_key, _) in SETS.items():
        records = load_jsonl(directory / f"{name}.jsonl")
        answers = load_jsonl(directory / "answers" / f"{name}.jsonl")
        if len(records) != sum(policy[quotas_key].values()) or len(records) != len(answers):
            errors.append(f"{name}: incorrect task/answer counts")
            continue
        if dict(collections.Counter(r["source_category"] for r in records)) != policy[quotas_key]:
            errors.append(f"{name}: stratification mismatch")
        for rec, gold in zip(records, answers, strict=True):
            tid, sid = rec["task_id"], rec["source_id"]
            if (
                tid != gold["task_id"]
                or sid != gold["source_id"]
                or rec["scoring"] != gold["scoring"]
            ):
                errors.append(f"{tid}: answer misaligned")
            fingerprint = payload_hash(rec["item"])
            if tid in task_ids or sid in source_ids or fingerprint in payloads:
                errors.append(f"{tid}: duplicate across splits")
            if sid in old_ids or fingerprint in old_payloads:
                errors.append(f"{tid}: historical task/payload reused")
            task_ids.add(tid)
            source_ids.add(sid)
            payloads.add(fingerprint)
            if (
                rec["source"] != "bfcl_v4"
                or rec["kind"] != kind
                or rec["source_version"] != policy["source_package"]
            ):
                errors.append(f"{tid}: unexpected source/kind")
            if rec["item"]["id"] != sid:
                errors.append(f"{tid}: upstream identity mismatch")
            if not rec["item"]["question"]:
                errors.append(f"{tid}: empty conversation")
            for key in ["ground_truth", "evaluation_criteria", "expected", "answers"]:
                if key in rec or key in rec["item"]:
                    errors.append(f"{tid}: gold leaked into record")
            errors.extend(f"{tid}: {error}" for error in static_errors(rec, gold))
            if kind == "multi_turn":
                scenario = scenario_id(sid)
                if scenario in scenarios:
                    errors.append(f"{tid}: underlying scenario repeated across new sets")
                scenarios.add(scenario)
            for index, turn in enumerate(rec["item"]["question"]):
                empty_tool_update = not turn and str(index) in rec.get("missed_function_docs", {})
                if (not turn and not empty_tool_update) or any(
                    message["role"] not in {"system", "user"}
                    or not isinstance(message["content"], str)
                    for message in turn
                ):
                    errors.append(f"{tid}: unexpected scripted turn structure")
                exposed = prompt_for_turn(rec, index)
                if exposed["messages"] != turn or set(exposed) != {"messages", "functions"}:
                    errors.append(f"{tid}: unsafe current-turn prompt")
            overlap_rows.append(
                {
                    "task_id": tid,
                    "source_id": sid,
                    "set": name,
                    "historical_source_id_overlap": sid in old_ids,
                    "historical_scenario_overlap": kind == "multi_turn"
                    and scenario_id(sid) in old_scenarios,
                }
            )
    if overlap_rows != json.loads((directory / "overlap-audit.json").read_text()):
        errors.append("Historical-overlap audit does not match actual data")
    if source_archive is not None:
        with tempfile.TemporaryDirectory() as temporary:
            rebuilt = Path(temporary)
            build(Path(source_archive), rebuilt)
            for relative in [*manifest["files_sha256"], "manifest.json"]:
                if (directory / relative).read_bytes() != (rebuilt / relative).read_bytes():
                    errors.append(f"Rebuild differs: {relative}")
    result = {
        "valid": not errors,
        "evaluation_tasks": 300,
        "development_tasks": 40,
        "checked_task_count": len(task_ids),
        "old_source_id_overlap": len(old_ids & source_ids),
        "new_distinct_multi_scenarios": len(scenarios),
        "byte_identical_rebuild_checked": source_archive is not None,
        "historical_scenario_overlap_by_set": {
            name: sum(r["historical_scenario_overlap"] for r in overlap_rows if r["set"] == name)
            for name in SETS
            if "multi" in name
        },
        "errors": errors,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = validate(args.directory, args.source_archive)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
