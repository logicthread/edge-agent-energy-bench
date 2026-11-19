"""CPU-only gold replay through the pinned BFCL official checkers; never calls a model."""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import sys
from pathlib import Path

from .build import HERE, SETS, load_jsonl
from .dataset import verify_hashes


def first_value(value):
    if isinstance(value, dict):
        return {
            key: first_value(next(v for v in alternatives if v != ""))
            for key, alternatives in value.items()
            if any(v != "" for v in alternatives)
        }
    if isinstance(value, list):
        return [first_value(v) for v in value]
    return value


def representative_calls(gold):
    return [
        {
            name: {
                key: first_value(next(v for v in alternatives if v != ""))
                for key, alternatives in args.items()
                if any(v != "" for v in alternatives)
            }
            for name, args in call.items()
        }
        for call in gold
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    manifest = verify_hashes(args.directory)
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        multi_turn_checker,
        multi_turn_irrelevance_checker,
    )

    model = next(
        key
        for key in sorted(MODEL_CONFIG_MAPPING)
        if not MODEL_CONFIG_MAPPING[key].underscore_to_dot
    )
    reports = []
    negative_controls = {}
    for split in SETS:
        records = load_jsonl(args.directory / f"{split}.jsonl")
        answers = load_jsonl(args.directory / "answers" / f"{split}.jsonl")
        for record, answer in zip(records, answers, strict=True):
            prefix = "edge_replay_" + record["task_id"].replace("-", "_")
            captured = io.StringIO()
            try:
                with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                    if record["scoring"] == "bfcl_irrelevance":
                        result = {"valid": answer["ground_truth"] == []}
                        checker = "explicit_no_call_rule"
                    elif record["kind"] == "single_turn":
                        result = ast_checker(
                            record["item"]["function"],
                            representative_calls(answer["ground_truth"]),
                            answer["ground_truth"],
                            Language.PYTHON,
                            record["source_category"],
                            model,
                        )
                        if "unknown_single_turn_function" not in negative_controls:
                            mutant = ast_checker(
                                record["item"]["function"],
                                [{"nonexistent_edge_benchmark_function": {}}],
                                answer["ground_truth"],
                                Language.PYTHON,
                                record["source_category"],
                                model,
                            )
                            negative_controls["unknown_single_turn_function"] = not mutant["valid"]
                        checker = "official_bfcl_ast"
                    else:
                        item = copy.deepcopy(record["item"])
                        item.update(
                            function=copy.deepcopy(record["functions"]),
                            missed_function=copy.deepcopy(record["missed_function_docs"]),
                        )
                        gt = answer["ground_truth"]
                        decoded = [[turn] if turn else [] for turn in gt]
                        result = multi_turn_checker(
                            decoded,
                            gt,
                            item,
                            "multi_turn_" + record["source_category"],
                            prefix,
                        )
                        if result["valid"]:
                            result = multi_turn_irrelevance_checker(decoded, gt)
                        if "missing_required_multi_turn_calls" not in negative_controls:
                            mutant = copy.deepcopy(decoded)
                            first_required = next(i for i, calls in enumerate(gt) if calls)
                            mutant[first_required] = []
                            rejected = multi_turn_checker(
                                mutant,
                                gt,
                                copy.deepcopy(item),
                                "multi_turn_" + record["source_category"],
                                prefix + "_negative",
                            )
                            negative_controls["missing_required_multi_turn_calls"] = not rejected[
                                "valid"
                            ]
                        if "call_on_abstention_turn" not in negative_controls and any(
                            not turn for turn in gt
                        ):
                            mutant = copy.deepcopy(decoded)
                            empty_turn = next(i for i, calls in enumerate(gt) if not calls)
                            example_call = next(call for calls in gt for call in calls)
                            mutant[empty_turn] = [[example_call]]
                            rejected = multi_turn_irrelevance_checker(mutant, gt)
                            negative_controls["call_on_abstention_turn"] = not rejected["valid"]
                        checker = "official_bfcl_multi_turn"
                reports.append(
                    {
                        "task_id": record["task_id"],
                        "source_id": record["source_id"],
                        "split": split,
                        "checker": checker,
                        "valid": bool(result["valid"]),
                        **({"error": str(result)[:1000]} if not result["valid"] else {}),
                    }
                )
            except Exception as error:
                reports.append(
                    {
                        "task_id": record["task_id"],
                        "source_id": record["source_id"],
                        "split": split,
                        "valid": False,
                        "error": f"{type(error).__name__}: {error}"[:1000],
                    }
                )
            finally:
                for key in list(vars(multi_turn_utils)):
                    if prefix in key:
                        delattr(multi_turn_utils, key)
    checker_files = [
        Path(sys.modules[fn.__module__].__file__) for fn in [ast_checker, multi_turn_checker]
    ]
    output = {
        "study_id": manifest["study_id"],
        "dataset_manifest_sha256": hashlib.sha256(
            (args.directory / "manifest.json").read_bytes()
        ).hexdigest(),
        "model_inference": False,
        "tasks_checked": len(reports),
        "passed": sum(r["valid"] for r in reports),
        "failed": sum(not r["valid"] for r in reports),
        "negative_controls_rejected": negative_controls,
        "checker_sha256": {
            str(path.name): hashlib.sha256(path.read_bytes()).hexdigest() for path in checker_files
        },
        "note": "Gold self-replay verifies scoring/environment compatibility, not model accuracy or unique correctness of each prompt.",
        "results": reports,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "results"}, indent=2))
    controls_ok = len(negative_controls) == 3 and all(negative_controls.values())
    raise SystemExit(0 if output["failed"] == 0 and controls_ok else 1)


if __name__ == "__main__":
    main()
