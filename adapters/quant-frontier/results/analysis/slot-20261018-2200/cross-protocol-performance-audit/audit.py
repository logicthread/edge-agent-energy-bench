"""CPU-only independent comparison of primary and matched-batch archived executions."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import statistics
import zipfile
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SESSION = REPO / "results/remote/slot-20261018-2200"
OUT = Path(__file__).resolve().parent
SOURCES = {
    "primary": REPO / "src/quant_frontier",
    "matched_batch": REPO / "dist/batch-quality-next/src/quant_frontier",
}
ROOTS = {
    "primary": SESSION / "unpacked",
    "matched_batch": SESSION / "batch-quality-archive/unpacked",
}
EXPECTED = {
    "primary": "0c88507817a78c30b0fa768a086ff926431bd78a000e3946cb903850cd8249fe",
    "matched_batch": "690b225115704baf78e7f360ebb84335a1157a3ec675c580290d19f06d0e0fc6",
}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key(row):
    cfg = row["configuration"]
    return (
        cfg["model"]["id"],
        cfg["recipe"]["id"],
        cfg["workload"]["batch_size"],
        cfg["workload"]["context_length"],
        cfg["workload"]["new_tokens"],
    )


def emit_csv(name, data):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def metrics(row):
    samples = row["measurements"]
    total_tokens = sum(x["output_tokens"] for x in samples)
    decode_tokens = sum(x["decode_tokens"] for x in samples)
    decode_j = sum(x["decode_energy"]["raw_j"] for x in samples)
    return {
        "decode_j_per_token": decode_j / decode_tokens,
        "whole_request_j_per_output_token": sum(x["total_energy"]["raw_j"] for x in samples)
        / total_tokens,
        "mean_prefill_j_per_request": statistics.mean(
            x["prefill_energy"]["raw_j"] for x in samples
        ),
        "mean_decode_j_per_request": decode_j / len(samples),
        "mean_whole_request_j": statistics.mean(x["total_energy"]["raw_j"] for x in samples),
        "median_request_ms": statistics.median(x["request_s"] for x in samples) * 1e3,
        "mean_prefill_ms": statistics.mean(x["ttft_s"] for x in samples) * 1e3,
        "mean_decode_ms": statistics.mean(x["decode_s"] for x in samples) * 1e3,
        "aggregate_decode_average_watts": decode_j / sum(x["decode_s"] for x in samples),
        "prefill_valid_repeats": sum(x["prefill_energy"]["valid"] for x in samples),
        "decode_valid_repeats": sum(x["decode_energy"]["valid"] for x in samples),
        "whole_request_valid_repeats": sum(x["total_energy"]["valid"] for x in samples),
        "temperature_min_c": min(x["temperature_c"] for x in samples),
        "temperature_max_c": max(x["temperature_c"] for x in samples),
        "idle_watts": row["idle_watts"],
        "first_started_epoch": min(x["started_server_epoch"] for x in samples),
        "load_seconds": row["load_seconds"],
        "amplified_prefill_raw_j_per_request": row["amplified_prefill"]["energy"]["raw_j"]
        / row["amplified_prefill"]["requests"],
    }


def functions(path):
    result = {}

    def walk(body, prefix=""):
        for node in body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + node.name
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    body_dump = ast.dump(
                        ast.Module(body=node.body, type_ignores=[]), include_attributes=False
                    )
                    result[name] = {
                        "body_sha256": hashlib.sha256(body_dump.encode()).hexdigest(),
                        "full_function_ast_sha256": hashlib.sha256(
                            ast.dump(node, include_attributes=False).encode()
                        ).hexdigest(),
                        "line": node.lineno,
                    }
                walk(node.body, name + ".")

    walk(ast.parse(path.read_text()).body)
    return result


def main():
    checks, integrity, comparisons, repeats, ast_records, ratio_rows = [], {}, [], [], [], []

    def check(name, condition):
        checks.append({"check": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)

    tables, phase_runs = {}, {}
    for label, root in ROOTS.items():
        archive = (
            SESSION / "primary-only.zip" if label == "primary" else root.parent / "metrics.zip"
        )
        sidecar = read(str(archive) + ".json")
        check(
            label + ":archive_sha256",
            sha(archive) == sidecar["sha256"] and archive.stat().st_size == sidecar["bytes"],
        )
        with zipfile.ZipFile(archive) as handle:
            check(label + ":archive_crc", handle.testzip() is None)
        manifest = read(root / "bundle-manifest.json")
        for entry in manifest["files"]:
            path = root / entry["path"]
            check(
                label + ":bundle:" + entry["path"],
                sha(path) == entry["sha256"] and path.stat().st_size == entry["bytes"],
            )
        source = SOURCES[label]
        source_digest = canonical(
            {str(p.relative_to(source)): sha(p) for p in sorted(source.rglob("*.py"))}
        )
        check(label + ":source_package", source_digest == EXPECTED[label])
        cohort_rows = rows(root / "results.jsonl")
        check(label + ":all_complete", all(row["status"] == "complete" for row in cohort_rows))
        check(
            label + ":unique_configurations",
            len({key(row) for row in cohort_rows}) == len(cohort_rows),
        )
        check(
            label + ":row_source",
            {row["configuration"]["source_digest"] for row in cohort_rows} == {source_digest},
        )
        canonical_rows = []
        phase_runs[label] = {}
        for phase in (root / "runs").glob("*/results.jsonl"):
            run = read(phase.parent / "run.json")
            for row in rows(phase):
                canonical_rows.append(row)
                phase_runs[label][row["task_id"]] = run
        check(
            label + ":consolidation_identity",
            {canonical(row) for row in canonical_rows} == {canonical(row) for row in cohort_rows}
            and len(canonical_rows) == len(cohort_rows),
        )
        tables[label] = {key(row): row for row in cohort_rows}
        integrity[label] = {
            "root": str(root.relative_to(REPO)),
            "archive_sha256": sha(archive),
            "bundle_files_verified": len(manifest["files"]),
            "source_digest": source_digest,
            "source_root": str(source.relative_to(REPO)),
            "results_sha256": sha(root / "results.jsonl"),
            "configurations": len(cohort_rows),
        }
    check(
        "primary42_matched24", len(tables["primary"]) == 42 and len(tables["matched_batch"]) == 24
    )

    for filename in ("backend.py", "evaluation.py"):
        old, new = [functions(SOURCES[label] / filename) for label in ("primary", "matched_batch")]
        required = (
            {"HFBackend.generate", "HFBackend._forward", "HFBackend.prefill"}
            if filename == "backend.py"
            else {"prompt_rows"}
        )
        for function in sorted(old.keys() & new.keys()):
            item = {
                "file": filename,
                "function": function,
                "required_performance_body": function in required,
                "body_identical": old[function]["body_sha256"] == new[function]["body_sha256"],
                "whole_function_ast_identical": old[function]["full_function_ast_sha256"]
                == new[function]["full_function_ast_sha256"],
                "primary": old[function],
                "matched_batch": new[function],
            }
            ast_records.append(item)
            if function in required:
                check(
                    "AST:" + filename + ":" + function,
                    item["body_identical"] and item["whole_function_ast_identical"],
                )

    matched = sorted(tables["primary"].keys() & tables["matched_batch"].keys())
    check("16_matching_configurations", len(matched) == 16)
    for identity in matched:
        old, new = [tables[label][identity] for label in ("primary", "matched_batch")]
        model, recipe, batch, context, generation = identity
        prefix = f"{model}/{recipe}/b{batch}/c{context}"
        cfg_a, cfg_b = old["configuration"], new["configuration"]
        for field in (
            "model",
            "recipe",
            "device",
            "runtime",
            "workload",
            "data_sha256",
            "cache_policy",
        ):
            check(prefix + ":" + field, cfg_a[field] == cfg_b[field])
        run_a, run_b = [
            phase_runs[label][row["task_id"]]
            for label, row in (("primary", old), ("matched_batch", new))
        ]
        for field in ("device", "packages", "max_vram_gib", "artifacts", "data"):
            check(prefix + ":run_" + field, run_a["execution"][field] == run_b["execution"][field])
        for field in (
            "warmup_requests",
            "repeats",
            "idle_seconds",
            "energy_prefill_min_seconds",
            "energy_prefill_max_requests",
        ):
            check(
                prefix + ":performance_protocol_" + field,
                run_a["execution"]["config"][field] == run_b["execution"]["config"][field],
            )
        check(prefix + ":energy_probe", old["energy_probe"] == new["energy_probe"])
        check(
            prefix + ":prompt_token_corpus",
            old["quality"]["ppl"]["token_ids_sha256"] == new["quality"]["ppl"]["token_ids_sha256"],
        )
        check(
            prefix + ":isolation", old["energy_isolated"] is True and new["energy_isolated"] is True
        )
        old_repeats, new_repeats = [
            {s["repeat"]: s for s in row["measurements"]} for row in (old, new)
        ]
        check(
            prefix + ":10_repeats",
            set(old_repeats) == set(new_repeats) == set(range(10))
            and len(old["measurements"]) == len(new["measurements"]) == 10,
        )
        check(
            prefix + ":repeat_execution_order",
            [s["repeat"] for s in old["measurements"]]
            == [s["repeat"] for s in new["measurements"]],
        )
        for repeat in sorted(old_repeats):
            a, b = old_repeats[repeat], new_repeats[repeat]
            check(
                prefix + f":r{repeat}:generated",
                a["generated_ids_sha256"] == b["generated_ids_sha256"],
            )
            for field, expected in (
                ("input_tokens", batch * context),
                ("output_tokens", batch * generation),
                ("decode_tokens", batch * (generation - 1)),
                ("timing_mode", "host_token_ready_sync"),
                ("forced_length_ignoring_eos", True),
            ):
                check(prefix + f":r{repeat}:" + field, a[field] == b[field] == expected)
            check(
                prefix + f":r{repeat}:phase_energy_sum",
                abs(
                    a["prefill_energy"]["raw_j"]
                    + a["decode_energy"]["raw_j"]
                    - a["total_energy"]["raw_j"]
                )
                < 1e-5
                and abs(
                    b["prefill_energy"]["raw_j"]
                    + b["decode_energy"]["raw_j"]
                    - b["total_energy"]["raw_j"]
                )
                < 1e-5,
            )
            repeats.append(
                {
                    "model": model,
                    "recipe": recipe,
                    "batch": batch,
                    "context": context,
                    "repeat": repeat,
                    "generated_ids_sha256": a["generated_ids_sha256"],
                    "identical_generation": True,
                    "input_tokens": a["input_tokens"],
                    "output_tokens": a["output_tokens"],
                    "decode_tokens": a["decode_tokens"],
                    **{
                        label + "_" + field: sample[field]
                        for label, sample in (("primary", a), ("matched_batch", b))
                        for field in (
                            "temperature_c",
                            "request_s",
                            "decode_s",
                            "started_server_epoch",
                        )
                    },
                    **{
                        label + "_" + phase + "_raw_j": sample[phase + "_energy"]["raw_j"]
                        for label, sample in (("primary", a), ("matched_batch", b))
                        for phase in ("prefill", "decode", "total")
                    },
                }
            )
        a, b = metrics(old), metrics(new)
        comparisons.append(
            {
                "model": model,
                "recipe": recipe,
                "batch": batch,
                "context": context,
                "new_tokens": generation,
                "primary_task_id": old["task_id"],
                "matched_batch_task_id": new["task_id"],
                "generated_hashes_matched": 10,
                "model_identity_sha256": canonical(cfg_a["model"]),
                "runtime_identity_sha256": canonical(cfg_a["runtime"]),
                "device_identity_sha256": canonical(cfg_a["device"]),
                **{"primary_" + k: v for k, v in a.items()},
                **{"matched_batch_" + k: v for k, v in b.items()},
                **{
                    k + "_change_percent": (b[k] / a[k] - 1) * 100
                    for k in (
                        "decode_j_per_token",
                        "whole_request_j_per_output_token",
                        "median_request_ms",
                        "mean_decode_ms",
                    )
                },
            }
        )

    for label, table in tables.items():
        for model in ("smollm3-3b", "falcon3-3b"):
            for batch in (1, 4, 16):
                bf16, nf4 = [
                    metrics(table[(model, recipe, batch, 512, 64)]) for recipe in ("bf16", "nf4")
                ]
                ratio_rows.append(
                    {
                        "cohort": label,
                        "model": model,
                        "batch": batch,
                        "nf4_decode_energy_change_vs_same_cohort_bf16_percent": (
                            nf4["decode_j_per_token"] / bf16["decode_j_per_token"] - 1
                        )
                        * 100,
                        "nf4_whole_request_energy_change_vs_same_cohort_bf16_percent": (
                            nf4["whole_request_j_per_output_token"]
                            / bf16["whole_request_j_per_output_token"]
                            - 1
                        )
                        * 100,
                        "nf4_request_latency_change_vs_same_cohort_bf16_percent": (
                            nf4["median_request_ms"] / bf16["median_request_ms"] - 1
                        )
                        * 100,
                    }
                )
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "all_checks_passed": all(c["passed"] for c in checks),
        "checks": checks,
        "integrity": integrity,
        "matched_configuration_pairs": len(comparisons),
        "matched_generated_sequences": len(repeats),
        "mismatched_generated_sequences": 0,
        "performance_ast": ast_records,
        "comparisons": comparisons,
        "within_cohort_ratios": ratio_rows,
        "pooling_allowed": False,
        "scope": "Between-load comparisons only; canonical source/protocol cohorts remain separate. No GPU, SSH, model execution, or raw/source changes.",
    }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    emit_csv("configuration-comparisons.csv", comparisons)
    emit_csv("repeat-comparisons.csv", repeats)
    emit_csv("within-cohort-nf4-bf16.csv", ratio_rows)
    print(
        json.dumps(
            {
                "checks_passed": len(checks),
                "all_checks_passed": report["all_checks_passed"],
                "matched_configurations": len(comparisons),
                "generated_sequences_identical": len(repeats),
                "output": str(OUT),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
