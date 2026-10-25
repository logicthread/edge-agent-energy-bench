"""Whole-request NVML long-window diagnostic; never a decode-frontier replacement."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import signal
import sys
import time
from pathlib import Path

from profile_precision_followup import (
    QUALITY,
    check_deadline,
    normalized_uuid,
    ownership,
    require,
    require_idle,
    require_production_done,
)

from quant_frontier.common import (
    BudgetExpired,
    Deadline,
    append_jsonl,
    canonical_hash,
    file_hash,
    read_json,
    read_jsonl,
    write_json,
)

CASES = tuple(
    (model, recipe)
    for model in ("smollm3-3b", "falcon3-3b")
    for recipe in ("bf16", "nf4", "fp8_dynamic", "int8")
)
WORKLOAD = {"batch_size": 1, "context_length": 512, "new_tokens": 64}
MAX_SECONDS = 600
BLOCKS = 3
MIN_BLOCK_SECONDS = 5.0
PURPOSE = "whole_request_counter_window_validation_only"


def require_exclusive_worker(uuid):
    """A loaded worker retains its CUDA context until exit, even after model close."""
    import pynvml as nv

    nv.nvmlInit()
    try:
        pids = sorted(
            {
                p.pid
                for p in nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByUUID(uuid))
            }
        )
        foreign = [pid for pid in pids if pid != os.getpid()]
        require(not foreign, f"Foreign GPU contexts detected: {foreign}")
        return {
            "worker_pid": os.getpid(),
            "gpu_compute_pids": pids,
            "own_context_present": os.getpid() in pids,
            "no_foreign_contexts": True,
        }
    finally:
        nv.nvmlShutdown()


def can_admit_cycle(remaining, predicted_cycle_seconds, reserve=3):
    return remaining >= max(0.1, predicted_cycle_seconds) * 1.5 + reserve


def summarize_block(block):
    """Only completed requests have known token counts; partial requests invalidate rates."""
    requests = block["requests"]
    total_tokens = sum(item["output_tokens"] for item in requests)
    valid_inner = bool(requests) and all(item["total_energy"]["valid"] for item in requests)
    inner_j = sum(item["total_energy"]["raw_j"] for item in requests) if valid_inner else None
    outer_j = block.get("outer_energy", {}).get("raw_j")
    valid_outer = block.get("outer_energy", {}).get("valid") is True
    cycle_complete = len(requests) % 10 == 0 and not block.get("interrupted_request", False)
    rate_allowed = cycle_complete and total_tokens > 0
    return {
        "completed_requests": len(requests),
        "completed_cycles": len(requests) // 10,
        "output_tokens_completed_requests": total_tokens,
        "sum_inner_whole_request_j": inner_j,
        "outer_whole_request_j": outer_j,
        "sum_inner_whole_request_j_per_output_token": inner_j / total_tokens
        if rate_allowed and inner_j is not None
        else None,
        "outer_whole_request_j_per_output_token": outer_j / total_tokens
        if rate_allowed and valid_outer
        else None,
        "outer_minus_inner_j": outer_j - inner_j if valid_outer and inner_j is not None else None,
        "outer_minus_inner_fraction": (outer_j - inner_j) / outer_j
        if valid_outer and outer_j and inner_j is not None
        else None,
        "cycle_complete": cycle_complete,
        "meets_minimum_duration": block.get("outer_duration_s", 0) >= MIN_BLOCK_SECONDS,
        "valid_comparison_block": cycle_complete
        and valid_inner
        and valid_outer
        and block.get("outer_duration_s", 0) >= MIN_BLOCK_SECONDS
        and block.get("energy_isolated") is True
        and block.get("configuration_valid", True),
        "configuration_valid": block.get("configuration_valid", True),
    }


def select(session):
    directory = session / "runs/b1-c512-priority"
    run = read_json(directory / "run.json")
    execution = run["execution"]
    require(canonical_hash(execution) == run["signature"], "Frozen run signature mismatch")
    selected = {}
    for row in read_jsonl(directory / "results.jsonl"):
        config = row.get("configuration", {})
        case = (config.get("model", {}).get("id"), config.get("recipe", {}).get("id"))
        if case not in CASES:
            continue
        require(
            case not in selected and row.get("status") == "complete",
            "Selected source point missing, duplicated, or incomplete",
        )
        task = row["task_id"]
        require(re.fullmatch(r"[0-9a-f]{64}", task) is not None, "Invalid source task identifier")
        path = directory / "jobs" / f"{task}.json"
        require(not path.is_symlink(), "Frozen spec must not be a symlink")
        spec = read_json(path)
        model, recipe = case
        require(
            spec["task_id"] == task and canonical_hash(config) == row["configuration_id"],
            "Source identity hash mismatch",
        )
        require(
            task
            == canonical_hash(
                {
                    "signature": run["signature"],
                    "model_id": model,
                    "recipe": spec["recipe"],
                    "workload": spec["workload"],
                }
            ),
            "Task is not from frozen source run",
        )
        require(
            spec["artifact"] == execution["artifacts"][model]
            and spec["config"] == execution["config"]
            and spec["data"] == execution["data"],
            "Artifact/protocol/data differs from source run",
        )
        require(
            config["workload"] == spec["workload"] == WORKLOAD and spec["recipe"] == recipe,
            "Exact C512/B1/64 source job required",
        )
        require(
            config["quality_protocol"] == spec["config"]["quality"] == QUALITY
            and config["data_sha256"] == spec["data"]["sha256"],
            "Frozen quality/data identity mismatch",
        )
        require(config["runtime"] == execution["packages"], "Runtime differs from frozen run")
        require(
            config["source_digest"] == spec["source_digest"] == execution["source_digest"],
            "Frozen source digest mismatch",
        )
        require(
            normalized_uuid(config["device"]["uuid"])
            == normalized_uuid(spec["gpu_uuid"])
            == normalized_uuid(execution["device"]["uuid"]),
            "Source GPU differs",
        )
        require(
            spec["max_vram_gib"] == execution["max_vram_gib"] == 12, "Original 12 GiB cap required"
        )
        require(
            config["execution_mode"] == spec["execution_mode"] == "quiet_cached_artifacts",
            "Quiet source points required",
        )
        require(
            spec["config"]["warmup_requests"] == 2
            and spec["config"]["repeats"] == 10
            and len(row["measurements"]) == 10
            and row["energy_isolated"] is True,
            "Original isolated two-warmup ten-repeat source required",
        )
        for key in ("weights_sha256", "tokenizer_sha256", "revision"):
            require(config["model"][key] == spec["artifact"][key], f"Model {key} differs")
        selected[case] = (row, spec, path)
    require(set(selected) == set(CASES), f"Missing source cases: {set(CASES) - set(selected)}")
    return directory, run, [selected[case] for case in CASES]


def prepare(session):
    source, run, points = select(session)
    destination = session / "diagnostics/energy-window-validation"
    selection = {
        "purpose": PURPOSE,
        "never_pool_with_decode_frontier": True,
        "source_digest": run["execution"]["source_digest"],
        "source_run_sha256": file_hash(source / "run.json"),
        "source_signature": run["signature"],
        "runtime": run["execution"]["packages"],
        "gpu_uuid": points[0][1]["gpu_uuid"],
        "cases": [list(case) for case in CASES],
        "script_sha256": file_hash(__file__),
        "ownership_helper_sha256": file_hash(
            Path(__file__).with_name("profile_precision_followup.py")
        ),
        "points": [
            {
                "task_id": row["task_id"],
                "configuration_id": row["configuration_id"],
                "job_spec_sha256": file_hash(path),
            }
            for row, spec, path in points
        ],
        "blocks_per_loaded_config": BLOCKS,
        "minimum_block_seconds": MIN_BLOCK_SECONDS,
        "requests_per_full_cycle": 10,
        "max_total_seconds": MAX_SECONDS,
        "outer_includes_host_io_h2d_and_idle_gaps": True,
        "is_external_calibration": False,
        "validates_phase_separated_decode": False,
    }
    if destination.exists():
        require(
            read_json(destination / "selection.json") == selection,
            "Prepared diagnostic selection changed",
        )
    else:
        destination.mkdir(parents=True)
        (destination / "jobs").mkdir()
        for _row, _spec, path in points:
            shutil.copy2(path, destination / "jobs" / path.name)
        shutil.copy2(source / "run.json", destination / "source-run.json")
        write_json(destination / "selection.json", selection)
    return destination, selection, points


def measure_block(
    backend,
    probe,
    prompts,
    order,
    deadline,
    predicted_cycle,
    path,
    case,
    block_index,
    original_generated,
):
    from quant_frontier.metrics import energy_delta

    record = {
        "purpose": PURPOSE,
        "case": list(case),
        "block": block_index,
        "requests": [],
        "status": "partial",
        "interrupted_request": False,
    }
    if not can_admit_cycle(deadline.remaining, predicted_cycle):
        record["reason"] = "Insufficient time for a conservative full ten-prompt cycle"
        write_json(path, record)
        return record, predicted_cycle
    backend.synchronize()
    start_before = time.time()
    start_j = probe.read_joules()
    start_after = time.time()
    began = time.perf_counter()
    record.update(
        started_epoch=start_before,
        outer_start_j=start_j,
        start_counter_query_epoch_bounds=[start_before, start_after],
    )
    write_json(path, record)
    try:
        while True:
            if not can_admit_cycle(deadline.remaining, predicted_cycle):
                record["reason"] = "Stopped before a full cycle could be safely admitted"
                break
            cycle_began = time.perf_counter()
            cycle = len(record["requests"]) // 10
            for repeat in order:
                deadline.check()
                record["interrupted_request"] = True
                record["active_repeat"] = repeat
                write_json(path, record)
                measurement = backend.generate(prompts[repeat], 64, probe, None, deadline)
                event = {
                    "purpose": PURPOSE,
                    "case": list(case),
                    "block": block_index,
                    "cycle": cycle,
                    "repeat": repeat,
                    "finished_epoch": time.time(),
                    "prompt_token_ids_sha256": canonical_hash(prompts[repeat]),
                    "generated_ids_match_primary": measurement["generated_ids_sha256"]
                    == original_generated[repeat],
                    **measurement,
                }
                record["requests"].append(event)
                record["interrupted_request"] = False
                append_jsonl(path.with_suffix(".requests.jsonl"), event)
                # Durable per-request checkpoint; its small idle/I/O gap belongs to the outer window.
                write_json(path, record)
            predicted_cycle = max(predicted_cycle, time.perf_counter() - cycle_began)
            if time.perf_counter() - began >= MIN_BLOCK_SECONDS:
                record["status"] = "complete"
                break
    except Exception as exc:
        record["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            backend.synchronize()
            end_before = time.time()
            end_j = probe.read_joules()
            end_after = time.time()
            elapsed = time.perf_counter() - began
            record.update(
                finished_epoch=end_after,
                outer_end_j=end_j,
                outer_duration_s=elapsed,
                end_counter_query_epoch_bounds=[end_before, end_after],
                outer_energy=energy_delta(start_j, end_j, elapsed),
                energy_isolated=probe.other_pids() == [],
                temperature_c=probe.temperature(),
            )
        except Exception as exc:
            record.update(
                status="partial",
                outer_duration_s=time.perf_counter() - began,
                outer_counter_error=f"{type(exc).__name__}: {exc}",
            )
        record.update(summarize_block(record))
        write_json(path, record)
    return record, predicted_cycle


def write_summary(destination):
    rows = []
    for path in sorted((destination / "blocks").glob("*/*.json")):
        record = read_json(path)
        if "requests" not in record:
            continue
        durable = read_jsonl(path.with_suffix(".requests.jsonl"))
        if len(durable) > len(record["requests"]):
            record["requests"] = durable
            record["recovered_request_event_count"] = len(durable)
        record.update(summarize_block(record))
        rows.append(record)
    fields = [
        "case",
        "block",
        "status",
        "valid_comparison_block",
        "completed_cycles",
        "completed_requests",
        "output_tokens_completed_requests",
        "outer_duration_s",
        "sum_inner_whole_request_j",
        "outer_whole_request_j",
        "sum_inner_whole_request_j_per_output_token",
        "outer_whole_request_j_per_output_token",
        "outer_minus_inner_j",
        "outer_minus_inner_fraction",
        "cycle_complete",
        "meets_minimum_duration",
        "reason",
        "configuration_invalid_reason",
    ]
    with (destination / "whole-request-summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_json(destination / "whole-request-blocks.json", rows)


def bounded(args):
    from quant_frontier.backend import HFBackend
    from quant_frontier.device import package_versions
    from quant_frontier.energy import MemoryMonitor, make_probe
    from quant_frontier.evaluation import corpus_tokens, prompt_rows
    from quant_frontier.runner import source_digest, validate_artifacts

    with ownership(args.session):
        check_deadline(args.session, args.absolute_end_epoch)
        destination, selection, points = prepare(args.session)
        require(
            not (destination / "results.jsonl").exists(),
            "A fresh diagnostic collection is required",
        )
        require(
            source_digest() == selection["source_digest"]
            and package_versions() == selection["runtime"],
            "Source/runtime changed since original production",
        )
        require_idle(selection["gpu_uuid"])
        deadline = Deadline(min(args.budget_seconds, args.absolute_end_epoch - time.time()))
        verified = set()
        for row, spec, _path in points:
            case = (spec["artifact"]["spec"]["id"], spec["recipe"])
            backend = probe = monitor = None
            result = {
                "purpose": PURPOSE,
                "never_pool_with_decode_frontier": True,
                "case": list(case),
                "status": "diagnostic_partial",
                "source_task_id": spec["task_id"],
                "primary_configuration_id": row["configuration_id"],
                "primary_configuration": row["configuration"],
                "blocks": [],
            }
            predicted_cycle = sum(m["request_s"] for m in row["measurements"])
            if not can_admit_cycle(deadline.remaining, predicted_cycle, reserve=15):
                result.update(
                    status="skipped_budget",
                    reason="Insufficient time for load/warmup and one full ten-prompt cycle",
                )
                append_jsonl(destination / "results.jsonl", result)
                continue
            try:
                root = Path(spec["artifacts_root"])
                if case[0] not in verified:
                    validate_artifacts(
                        root,
                        {case[0]},
                        deep=True,
                        manifest={"models": {case[0]: spec["artifact"]}, "data": spec["data"]},
                    )
                    verified.add(case[0])
                deadline.check()
                require_exclusive_worker(selection["gpu_uuid"])
                backend = HFBackend(spec["device_index"], spec["max_vram_gib"])
                require(
                    normalized_uuid(backend.identity["uuid"]) == normalized_uuid(spec["gpu_uuid"]),
                    "Resolved device differs from the original assigned GPU",
                )
                recipe = backend.resolve_recipe(spec["recipe"])
                require(
                    recipe == row["configuration"]["recipe"], "Resolved quantization recipe changed"
                )
                backend.estimate_memory(
                    spec["artifact"],
                    read_json(root / spec["artifact"]["model_path"] / "config.json"),
                    spec["workload"],
                    recipe,
                )
                probe = make_probe(spec["gpu_uuid"])
                require(
                    probe.info.get("available") is True and probe.other_pids() == [],
                    "Cumulative NVML energy and GPU isolation are required",
                )
                monitor = MemoryMonitor(probe).start()
                backend.reset_peak()
                backend.load(
                    str(root / spec["artifact"]["model_path"]),
                    str(root / spec["artifact"]["tokenizer_path"]),
                    recipe,
                )
                tokens = corpus_tokens(
                    backend,
                    (root / "data/wikitext2-test.txt").read_text(),
                    spec["config"]["quality"]["max_tokens"],
                )
                require(
                    canonical_hash(tokens) == row["quality"]["ppl"]["token_ids_sha256"],
                    "Original corpus token IDs changed",
                )
                prompts = {repeat: prompt_rows(tokens, 1, 512, repeat) for repeat in range(10)}
                for _ in range(spec["config"]["warmup_requests"]):
                    backend.generate(prompts[0], 64, probe, None, deadline)
                backend.synchronize()
                original = {m["repeat"]: m["generated_ids_sha256"] for m in row["measurements"]}
                order = list(range(10))
                random.Random(0).shuffle(order)
                result.update(
                    recipe=recipe,
                    device=backend.identity,
                    energy_probe=probe.info,
                    prompt_token_ids_sha256={str(k): canonical_hash(v) for k, v in prompts.items()},
                    prompt_cycle_order=order,
                    max_vram_gib=12,
                )
                for block_index in range(BLOCKS):
                    path = destination / "blocks" / ("__".join(case)) / f"block-{block_index}.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    block, predicted_cycle = measure_block(
                        backend,
                        probe,
                        prompts,
                        order,
                        deadline,
                        predicted_cycle,
                        path,
                        case,
                        block_index,
                        original,
                    )
                    result["blocks"].append(block)
                    if block.get("status") != "complete":
                        break
                result["status"] = (
                    "diagnostic_complete"
                    if len(result["blocks"]) == BLOCKS
                    and all(b.get("valid_comparison_block") for b in result["blocks"])
                    else "diagnostic_partial"
                )
            except Exception as exc:
                result.update(status="diagnostic_error", reason=f"{type(exc).__name__}: {exc}")
            finally:
                if monitor is not None:
                    peak = monitor.stop()
                    result["memory"] = backend.memory() | {"nvml_sampled_process_peak_bytes": peak}
                    result["observed_other_pids"] = sorted(monitor.observed_other_pids)
                    result["process_isolation_known"] = monitor.isolation_known
                    if (
                        max(value or 0 for value in result["memory"].values()) > 12 * 1024**3
                        or monitor.observed_other_pids
                        or not monitor.isolation_known
                    ):
                        result.update(
                            status="diagnostic_invalid",
                            reason="VRAM cap or process isolation failed",
                        )
                        for block in result["blocks"]:
                            block["configuration_valid"] = False
                            block["valid_comparison_block"] = False
                            block["configuration_invalid_reason"] = result["reason"]
                            block_path = (
                                destination
                                / "blocks"
                                / ("__".join(case))
                                / f"block-{block['block']}.json"
                            )
                            write_json(block_path, block)
                if backend is not None:
                    backend.close()
                if probe is not None:
                    probe.close()
                append_jsonl(destination / "results.jsonl", result)
                write_summary(destination)
                require_exclusive_worker(selection["gpu_uuid"])
        exclusivity = require_exclusive_worker(selection["gpu_uuid"])
        write_json(
            destination / "collection-complete.json",
            {
                "purpose": PURPOSE,
                "finished_epoch": time.time(),
                "exclusive_worker": True,
                "no_foreign_contexts": True,
                "worker_cuda_context_may_persist_until_exit": True,
                "gpu_exclusivity": exclusivity,
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--absolute-end-epoch", type=float, required=True)
    parser.add_argument("--budget-seconds", type=float, default=MAX_SECONDS)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--_bounded", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.session = args.session.resolve()
    require(
        math.isfinite(args.budget_seconds) and 100 <= args.budget_seconds <= MAX_SECONDS,
        "Budget must be finite and between 100 and 600 seconds",
    )
    check_deadline(args.session, args.absolute_end_epoch)
    if args.prepare_only:
        destination, selection, _points = prepare(args.session)
        print(json.dumps({"prepared": str(destination), "selection": selection}, indent=2))
        return
    if args._bounded:

        def interrupted(signum, frame):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            raise BudgetExpired("Independent allocation watchdog requested termination")

        signal.signal(signal.SIGTERM, interrupted)
        bounded(args)
        return
    require_production_done(args.session)
    destination, selection, _points = prepare(args.session)
    require(
        not (destination / "results.jsonl").exists(),
        "Existing measurements must be preserved; use a fresh diagnostic collection",
    )
    require_idle(selection["gpu_uuid"])
    from quant_frontier.exporting import bundle_metrics
    from quant_frontier.profiling import _run

    duration = min(args.budget_seconds, args.absolute_end_epoch - time.time())
    require(duration >= 100, "At least 100 seconds must remain for an owned bounded collection")
    soft_end = min(time.time() + duration - 10, args.absolute_end_epoch - 10)
    result = {}
    exit_proof = {}
    try:
        result = _run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--session",
                str(args.session),
                "--absolute-end-epoch",
                str(soft_end),
                "--budget-seconds",
                str(args.budget_seconds),
                "--_bounded",
            ],
            destination,
            "collection",
            duration,
            dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=selection["gpu_uuid"],
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
            ),
            gpu_uuid=selection["gpu_uuid"],
            absolute_end_epoch=args.absolute_end_epoch,
        )
        print(json.dumps(result, indent=2))
    finally:
        if not result and (destination / "collection-execution.json").is_file():
            result = read_json(destination / "collection-execution.json")
        idle_error = None
        try:
            require_idle(selection["gpu_uuid"])
        except Exception as exc:
            idle_error = f"{type(exc).__name__}: {exc}"
        exit_proof = {
            "purpose": PURPOSE,
            "finished_epoch": time.time(),
            "gpu_uuid": selection["gpu_uuid"],
            "guardian_cleanup_verified": result.get("cleanup_verified") is True,
            "gpu_idle": idle_error is None,
            "gpu_idle_error": idle_error,
            "returncode": result.get("returncode"),
            "collection_process_exit_verified": result.get("cleanup_verified") is True
            and not result.get("guard", {}).get("surviving_processes")
            and not result.get("guard", {}).get("surviving_gpu_pids"),
        }
        write_json(destination / "collection-exit-proof.json", exit_proof)
        write_summary(destination)
        bundle_metrics(destination, destination / "metrics.zip")
    require(
        exit_proof["guardian_cleanup_verified"]
        and exit_proof["collection_process_exit_verified"]
        and exit_proof["gpu_idle"],
        "Post-guardian process exit and strict GPU idle could not be verified; raw metrics exported",
    )
    if result["returncode"] != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    main()
