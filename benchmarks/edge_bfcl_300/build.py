"""Build fresh official BFCL task subsets from a checksum-pinned source archive.

Only upstream data and static function documentation are read. No old benchmark
implementation, prompt, answer or model result is used; historical IDs/fingerprints
are read from a frozen exclusion-only metadata snapshot.
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SETS = {
    "single_turn_200": ("single_turn", "single_turn_quotas", "st"),
    "multi_turn_100": ("multi_turn", "multi_turn_quotas", "mt"),
    "dev_single_turn_20": ("single_turn", "dev_single_quotas", "dst"),
    "dev_multi_turn_20": ("multi_turn", "dev_multi_quotas", "dmt"),
}
ALLOWED_CLASSES = {
    "GorillaFileSystem",
    "MathAPI",
    "MessageAPI",
    "TwitterAPI",
    "TicketAPI",
    "TradingBot",
    "TravelAPI",
    "VehicleControlAPI",
}


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def payload_hash(item):
    return sha(encoded({key: value for key, value in item.items() if key != "id"}))


def scenario_id(source_id):
    return int(source_id.rsplit("_", 1)[1])


def rank(seed, namespace, value):
    return sha(encoded([seed, namespace, value]))


def props(function):
    return function.get("parameters", {}).get("properties", {}) or {}


def user_turn_count(record):
    return sum(any(m["role"] == "user" for m in turn) for turn in record["item"]["question"])


def static_errors(record, gold):
    """Reject malformed gold/schema or unavailable gold functions before sampling."""
    errors = []
    gt = gold.get("ground_truth")
    turns = record["item"]["question"]
    if record["kind"] == "single_turn" and (
        len(turns) != 1
        or sum(m["role"] == "user" for m in turns[0]) != 1
        or any(m["role"] not in {"system", "user"} for m in turns[0])
    ):
        errors.append("single-turn requires exactly one user message and no assistant history")
    if record["scoring"] == "bfcl_irrelevance":
        return errors if gt == [] else [*errors, "irrelevance gold must be an empty list"]
    if not isinstance(gt, list) or not gt:
        return ["missing or empty gold"]
    if record["kind"] == "single_turn":
        functions = {f["name"]: f for f in record["item"]["function"]}
        for call in gt:
            if not isinstance(call, dict):
                errors.append("AST gold must contain function dictionaries")
                continue
            for name, args in call.items():
                if name not in functions:
                    errors.append(f"gold function {name} unavailable")
                    continue
                function = functions[name]
                if not isinstance(args, dict):
                    errors.append(f"{name} arguments are not a dictionary")
                    continue
                for key, values in args.items():
                    if key not in props(function) or not isinstance(values, list) or not values:
                        errors.append(f"{name}.{key} invalid argument or alternatives")
                for key in function.get("parameters", {}).get("required", []) or []:
                    if key not in args or not any(value != "" for value in args[key]):
                        errors.append(f"{name}.{key} missing required value")
    else:
        if user_turn_count(record) < 2:
            errors.append("multi-turn requires at least two scripted user turns")
        if len(gt) != len(record["item"]["question"]):
            errors.append("gold/user turn counts differ")
        offered = {f["name"]: f for f in record["functions"]}
        for turn, calls in enumerate(gt):
            available = dict(offered)
            for index, functions in record["missed_function_docs"].items():
                if int(index) <= turn:
                    available.update({f["name"]: f for f in functions})
            for call in calls:
                try:
                    node = ast.parse(call, mode="eval").body
                except (SyntaxError, TypeError):
                    errors.append("gold call does not parse")
                    continue
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                    errors.append("gold is not a plain function call")
                    continue
                function = available.get(node.func.id)
                if function is None:
                    errors.append(f"turn {turn}: unavailable function {node.func.id}")
                elif any(key.arg not in props(function) for key in node.keywords):
                    errors.append(f"turn {turn}: unknown parameter for {node.func.id}")
    return errors


def read_source(archive, policy):
    if sha(archive.read_bytes()) != policy["source_archive_sha256"]:
        raise ValueError("BFCL source archive checksum mismatch")
    with tarfile.open(archive) as handle:
        prefix = "bfcl_eval-2026.3.23/bfcl_eval/"
        files = {
            member.name[len(prefix) :]: handle.extractfile(member).read()
            for member in handle.getmembers()
            if member.isfile() and member.name.startswith(prefix)
        }
    mapping = None
    for node in ast.parse(files["constants/executable_backend_config.py"].decode()).body:
        if (
            isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", "") == "MULTI_TURN_FUNC_DOC_FILE_MAPPING"
        ):
            mapping = ast.literal_eval(node.value)
    if mapping is None:
        raise ValueError("Missing static BFCL function-document map")
    return files, mapping


def jsonl_bytes(value):
    return [json.loads(line) for line in value.decode().splitlines() if line.strip()]


def make_record(kind, category, item, answer, files, mapping, policy):
    record = {
        "source": "bfcl_v4",
        "source_version": policy["source_package"],
        "source_category": category,
        "source_id": item["id"],
        "kind": kind,
        "item": item,
    }
    if kind == "multi_turn":
        functions = [
            f
            for cls in item["involved_classes"]
            for f in jsonl_bytes(files[f"data/multi_turn_func_doc/{mapping[cls]}"])
        ]
        held = {}
        for turn, names in item.get("missed_function", {}).items():
            held[str(turn)] = [f for f in functions if f["name"] in names]
            functions = [f for f in functions if f["name"] not in names]
        record.update(
            functions=functions,
            missed_function_docs=held,
            scoring="bfcl_multi_turn_state_and_response",
        )
    else:
        record["scoring"] = "bfcl_irrelevance" if "irrelevance" in category else "bfcl_ast"
    gold = {
        "source_id": item["id"],
        "scoring": record["scoring"],
        "ground_truth": answer.get("ground_truth") if answer else None,
    }
    return record, gold


def screening_input(record):
    """Static text-length profile only; never use all future turns as a runtime prompt."""
    functions = record.get("functions", record["item"].get("function", []))
    return {"tools": functions, "messages": record["item"]["question"]}


def canonical_text(record):
    return json.dumps(screening_input(record), ensure_ascii=False, sort_keys=True)


def select_single(candidates, final_quotas, dev_quotas, seed):
    selected = {"final": [], "dev": []}
    seen_payloads = set()
    for category in sorted(final_quotas):
        pool = sorted(
            candidates[category], key=lambda pair: rank(seed, category, pair[0]["source_id"])
        )
        final_n, dev_n = final_quotas[category], dev_quotas[category]
        picked, used_groups = [], set()
        # One contributor group per category across final+development, whenever feasible.
        for strict_groups in (True, False):
            for pair in pool:
                record = pair[0]
                fingerprint = payload_hash(record["item"])
                if fingerprint in seen_payloads:
                    continue
                group = (
                    record["source_id"].rsplit("_", 1)[1].split("-")[1]
                    if category.startswith("live_")
                    else None
                )
                if strict_groups and group is not None and group in used_groups:
                    continue
                picked.append(pair)
                seen_payloads.add(fingerprint)
                if group is not None:
                    used_groups.add(group)
                if len(picked) == final_n + dev_n:
                    break
            if len(picked) == final_n + dev_n:
                break
        if len(picked) != final_n + dev_n:
            raise ValueError(f"Insufficient fresh single-turn tasks for {category}")
        selected["final"].extend(picked[:final_n])
        selected["dev"].extend(picked[final_n:])
    return selected


def select_multi(candidates, final_quotas, dev_quotas, old_scenarios, seed):
    by_scenario = collections.defaultdict(list)
    for pairs in candidates.values():
        for pair in pairs:
            if pair[0]["kind"] == "multi_turn":
                by_scenario[scenario_id(pair[0]["source_id"])].append(pair)
    used = set()
    selected = {"final": [], "dev": []}
    for split, quotas in [("final", final_quotas), ("dev", dev_quotas)]:
        remaining = dict(quotas)
        class_counts = collections.Counter()
        while any(remaining.values()):
            options = []
            for scenario, pairs in by_scenario.items():
                if scenario in used:
                    continue
                for pair in pairs:
                    rec = pair[0]
                    category = rec["source_category"]
                    if remaining[category] <= 0:
                        continue
                    group = "+".join(sorted(rec["item"]["involved_classes"]))
                    priority = (
                        scenario in old_scenarios,
                        class_counts[group],
                        -remaining[category],
                        rank(seed, split, rec["source_id"]),
                    )
                    options.append((priority, scenario, category, group, pair))
            if not options:
                raise ValueError("Insufficient distinct multi-turn scenarios for requested quotas")
            _, scenario, category, group, pair = min(options, key=lambda value: value[0])
            used.add(scenario)
            remaining[category] -= 1
            class_counts[group] += 1
            selected[split].append(pair)
    return selected


def build(archive, output=HERE):
    policy_bytes = (HERE / "selection-policy.json").read_bytes()
    historical_bytes = (HERE / "historical-exclusions.json").read_bytes()
    policy, historical = json.loads(policy_bytes), json.loads(historical_bytes)
    files, mapping = read_source(Path(archive), policy)
    excluded_ids = {entry["source_id"] for entry in historical["excluded_tasks"]}
    excluded_hashes = set(historical["excluded_payload_sha256"])
    old_scenarios = {
        scenario_id(row["source_id"])
        for row in historical["excluded_tasks"]
        if row["kind"] == "multi_turn"
    }
    rejected, eligible, source_files = [], {}, set()
    for kind, quota_key in [
        ("single_turn", "single_turn_quotas"),
        ("multi_turn", "multi_turn_quotas"),
    ]:
        for category in sorted(policy[quota_key]):
            source_cat = f"multi_turn_{category}" if kind == "multi_turn" else category
            data_name = f"data/BFCL_v4_{source_cat}.json"
            answer_name = f"data/possible_answer/BFCL_v4_{source_cat}.json"
            source_files.add(data_name)
            if answer_name in files:
                source_files.add(answer_name)
                answers = {a["id"]: a for a in jsonl_bytes(files[answer_name])}
            elif "irrelevance" in category:
                # Upstream encodes abstention in the category, without an answer file.
                answers = {a["id"]: {"ground_truth": []} for a in jsonl_bytes(files[data_name])}
            else:
                raise ValueError(f"Missing official answer file: {answer_name}")
            pairs = []
            for item in jsonl_bytes(files[data_name]):
                reasons = []
                if item["id"] in excluded_ids:
                    reasons.append("historical_source_id")
                if payload_hash(item) in excluded_hashes:
                    reasons.append("historical_exact_payload")
                if kind == "multi_turn" and not set(item["involved_classes"]) <= ALLOWED_CLASSES:
                    reasons.append("nonlocal_or_unsupported_API_class")
                record, gold = make_record(
                    kind, category, item, answers.get(item["id"]), files, mapping, policy
                )
                reasons.extend(static_errors(record, gold))
                if (
                    kind == "single_turn"
                    and len(canonical_text(record).encode())
                    > policy["single_turn_max_canonical_utf8_bytes"]
                ):
                    reasons.append("canonical_prompt_over_byte_limit")
                if (
                    kind == "single_turn"
                    and sum(
                        len(message["content"].encode())
                        for turn in item["question"]
                        for message in turn
                        if message["role"] == "user"
                    )
                    > policy["single_turn_max_user_utf8_bytes"]
                ):
                    reasons.append("user_instruction_over_byte_limit")
                if reasons:
                    rejected.append({"source_id": item["id"], "reasons": reasons})
                else:
                    pairs.append((record, gold))
            eligible[category] = pairs
    single = select_single(
        eligible, policy["single_turn_quotas"], policy["dev_single_quotas"], policy["seed"]
    )
    multi = select_multi(
        eligible,
        policy["multi_turn_quotas"],
        policy["dev_multi_quotas"],
        old_scenarios,
        policy["seed"],
    )
    sets = {
        "single_turn_200": single["final"],
        "multi_turn_100": multi["final"],
        "dev_single_turn_20": single["dev"],
        "dev_multi_turn_20": multi["dev"],
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "answers").mkdir(exist_ok=True)
    for name, contents in [
        ("selection-policy.json", policy_bytes),
        ("historical-exclusions.json", historical_bytes),
    ]:
        target = output / name
        if not target.exists() or target.read_bytes() != contents:
            target.write_bytes(contents)
    hashes, stats, audit_rows = {}, {}, []
    for name, pairs in sets.items():
        pairs.sort(key=lambda pair: rank(policy["seed"], name + ":order", pair[0]["source_id"]))
        records, golds = [], []
        prefix = SETS[name][2]
        for index, (record, gold) in enumerate(pairs, 1):
            record["task_id"] = gold["task_id"] = f"edge1-{prefix}-{index:03d}"
            records.append(record)
            golds.append(gold)
            audit_rows.append(
                {
                    "task_id": record["task_id"],
                    "source_id": record["source_id"],
                    "set": name,
                    "historical_source_id_overlap": record["source_id"] in excluded_ids,
                    "historical_scenario_overlap": record["kind"] == "multi_turn"
                    and scenario_id(record["source_id"]) in old_scenarios,
                }
            )
        for relative, rows in [(f"{name}.jsonl", records), (f"answers/{name}.jsonl", golds)]:
            content = b"".join(encoded(row) + b"\n" for row in rows)
            (output / relative).write_bytes(content)
            hashes[relative] = sha(content)
        stats[name] = {
            "count": len(records),
            "categories": dict(
                sorted(collections.Counter(r["source_category"] for r in records).items())
            ),
            "historically_unseen_scenarios": sum(
                r["kind"] == "multi_turn" and scenario_id(r["source_id"]) not in old_scenarios
                for r in records
            ),
            "user_turns": dict(
                sorted(collections.Counter(user_turn_count(r) for r in records).items())
            ),
            "scripted_steps": dict(
                sorted(collections.Counter(len(r["item"]["question"]) for r in records).items())
            ),
            "canonical_bytes_min": min(len(canonical_text(r).encode()) for r in records),
            "canonical_bytes_max": max(len(canonical_text(r).encode()) for r in records),
        }
    for relative, value in [("exclusions.json", rejected), ("overlap-audit.json", audit_rows)]:
        content = json.dumps(value, indent=2, sort_keys=True).encode() + b"\n"
        (output / relative).write_bytes(content)
        hashes[relative] = sha(content)
    source_files.update(["constants/executable_backend_config.py"])
    source_files.update(name for name in files if name.startswith("data/multi_turn_func_doc/"))
    manifest = {
        "study_id": policy["study_id"],
        "status": "frozen-before-model-inference",
        "seed": policy["seed"],
        "source": {
            "package": policy["source_package"],
            "license": "Apache-2.0",
            "archive_sha256": policy["source_archive_sha256"],
            "url": "https://pypi.org/project/bfcl-eval/2026.3.23/",
            "file_sha256": {name: sha(files[name]) for name in sorted(source_files)},
        },
        "build_input_sha256": {
            "selection-policy.json": sha(policy_bytes),
            "historical-exclusions.json": sha(historical_bytes),
        },
        "files_sha256": hashes,
        "sets": stats,
        "evaluation_tasks": 300,
        "development_tasks": 40,
        "legacy_source_id_overlap": sum(row["historical_source_id_overlap"] for row in audit_rows),
        "historical_multi_scenario_pool": len(old_scenarios),
        "overlap_warning": "No previous source IDs or exact payloads. Multi-turn variants can share historical underlying scenarios; consult overlap-audit.json. Not a wholly unseen holdout.",
        "offline": True,
        "no_llm_judge": True,
        "generated_gold": False,
        "token_profile_scope": policy["token_profile"],
        "context_policy": policy["context_policy"],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    result = build(args.source_archive, args.output)
    print(
        json.dumps(
            {
                "study_id": result["study_id"],
                "sets": result["sets"],
                "old_task_overlap": result["legacy_source_id_overlap"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
