"""Derive physical task files using metadata-only stratified hash selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from benchmarks.edge_bfcl_250.dataset import SETS, STUDY_ID
from benchmarks.edge_bfcl_300.dataset import HERE as PARENT
from benchmarks.edge_bfcl_300.dataset import load_split, verify_hashes

POLICY = {
    "seed": "edge-bfcl-250-v1:20261120",
    "method": "sha256(seed + ':' + task_id), within category/overlap strata; retain parent order",
    "selection_inputs": ["task_id", "source_category", "historical_scenario_overlap"],
    "model_results_used": False,
    "gold_used_for_selection": False,
    "quotas": {
        "base": {"historically_unused": 7, "historically_sampled": 10},
        "miss_func": {"historically_unused": 7, "historically_sampled": 10},
        "miss_param": {"historically_unused": 6, "historically_sampled": 10},
    },
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def build(output):
    output = Path(output)
    parent_manifest = verify_hashes()
    audit = json.loads((PARENT / "overlap-audit.json").read_text())
    by_id = {r["task_id"]: r for r in audit}
    # No answers or model result files are opened before selection is complete.
    candidates = load_split("multi_turn_100")
    selected = set()
    for category, quotas in POLICY["quotas"].items():
        for stratum, count in quotas.items():
            historical = stratum == "historically_sampled"
            pool = [
                r
                for r in candidates
                if r["source_category"] == category
                and by_id[r["task_id"]]["historical_scenario_overlap"] == historical
            ]
            if len(pool) < count:
                raise ValueError("Insufficient source stratum")
            ranked = sorted(
                pool,
                key=lambda r: hashlib.sha256(
                    (POLICY["seed"] + ":" + r["task_id"]).encode()
                ).hexdigest(),
            )
            selected.update(r["task_id"] for r in ranked[:count])
    if len(selected) != 50:
        raise ValueError("Selection must contain exactly 50 scenarios")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("Refuse to overwrite a frozen dataset; rebuild in a new directory")
    (output / "answers").mkdir(exist_ok=True)
    included, sets = set(), {}
    for split in SETS:
        source_split = "multi_turn_100" if split == "multi_turn_50" else split
        chosen = []
        for relative in (f"{source_split}.jsonl", f"answers/{source_split}.jsonl"):
            lines = (PARENT / relative).read_bytes().splitlines(keepends=True)
            retained = [
                line
                for line in lines
                if split != "multi_turn_50" or json.loads(line)["task_id"] in selected
            ]
            destination = relative.replace("multi_turn_100", "multi_turn_50")
            (output / destination).write_bytes(b"".join(retained))
            if not relative.startswith("answers/"):
                chosen = [json.loads(line) for line in retained]
        if len(chosen) != SETS[split]:
            raise ValueError("Wrong materialized split size")
        included.update(r["task_id"] for r in chosen)
        sets[split] = {
            "count": len(chosen),
            "categories": dict(sorted(Counter(r["source_category"] for r in chosen).items())),
            "historically_unused_scenarios": sum(
                r["kind"] == "multi_turn" and not by_id[r["task_id"]]["historical_scenario_overlap"]
                for r in chosen
            ),
            "task_ids_in_order": [r["task_id"] for r in chosen],
        }
    revised_audit = [
        dict(r, set="multi_turn_50" if r["set"] == "multi_turn_100" else r["set"])
        for r in audit
        if r["task_id"] in included
    ]
    write_json(output / "overlap-audit.json", revised_audit)
    write_json(output / "selection-policy.json", POLICY)
    for name in ("NOTICE.md", "LICENSE-BFCL.txt"):
        (output / name).write_bytes((PARENT / name).read_bytes())
    files = sorted(
        p
        for p in output.rglob("*")
        if p.is_file()
        and p.suffix != ".py"
        and "__pycache__" not in p.parts
        and p.name != "README.md"
    )
    manifest = {
        "study_id": STUDY_ID,
        "evaluation_tasks": 250,
        "development_tasks": 40,
        "source": parent_manifest["source"],
        "parent": {"dataset": "edge_bfcl_300", "manifest_sha256": sha(PARENT / "manifest.json")},
        "builder_sha256": sha(__file__),
        "selection_policy": POLICY,
        "payload_policy": "Selected task and answer JSONL lines are byte-identical to the parent; no task rewrites or gold edits",
        "sets": sets,
        "files_sha256": {str(p.relative_to(output)): sha(p) for p in files},
        "overlap_warning": "20 historically unused evaluation scenarios; 30 alternative variants of previously sampled scenarios; not a wholly unseen holdout",
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = build(args.output)
    print(json.dumps({k: result[k] for k in ("study_id", "evaluation_tasks", "development_tasks")}))


if __name__ == "__main__":
    main()
