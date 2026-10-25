"""Bounded subprocess jobs isolate model allocations and recover from CUDA errors."""

from __future__ import annotations

import datetime as dt
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .common import (
    BudgetExpired,
    Deadline,
    Unsupported,
    append_jsonl,
    canonical_hash,
    file_hash,
    read_json,
    read_jsonl,
    repair_jsonl_tail,
    write_json,
)
from .device import detect, package_versions


def source_digest():
    root = Path(__file__).parent
    return canonical_hash(
        {str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob("*.py"))}
    )


def validate_artifacts(root, model_ids, deep=False, manifest=None):
    root = Path(root)
    manifest = read_json(root / "manifest.json") if manifest is None else manifest
    if not manifest.get("data", {}).get("ready"):
        raise ValueError("Evaluation data is not staged; run the stage command")
    for model_id in model_ids:
        entry = manifest["models"].get(model_id)
        if not entry or not entry.get("ready"):
            raise ValueError(f"Model {model_id} is not fully staged")
        for item in entry["files"] + entry.get("tokenizer_files", []):
            path = root / item["path"]
            if not path.is_file() or path.stat().st_size != item["bytes"]:
                raise ValueError(f"Artifact missing or wrong size: {path}")
            if deep and file_hash(path) != item["sha256"]:
                raise ValueError(f"Artifact hash mismatch: {path}")
    for item in manifest["data"]["files"]:
        path = root / item["path"]
        if not path.is_file() or file_hash(path) != item["sha256"]:
            raise ValueError(f"Evaluation data missing or changed: {path}")
    return manifest


def run(
    config_path,
    artifacts,
    run_dir,
    max_vram_gib,
    device_index,
    budget_seconds,
    model_ids=None,
    max_pairs=None,
    max_job_seconds=900,
    verify_hashes=False,
    manifest_path=None,
    execution_mode="static_artifacts",
):
    config = read_json(config_path)
    if max_vram_gib <= 0 or budget_seconds < 60:
        raise ValueError("Provide a positive VRAM cap and a budget of at least 60 seconds")
    deadline = Deadline(budget_seconds)
    pairs = config["pairs"]
    if model_ids:
        pairs = [{**p, "models": [m for m in p["models"] if m in model_ids]} for p in pairs]
        pairs = [p for p in pairs if p["models"]]
    if max_pairs is not None:
        pairs = pairs[:max_pairs]
    selected = {m for pair in pairs for m in pair["models"]}
    if not selected:
        raise ValueError("No models selected")
    manifest = read_json(manifest_path or Path(artifacts) / "manifest.json")
    ready = {m for m in selected if manifest["models"].get(m, {}).get("ready")}
    if not ready:
        raise ValueError("None of the selected models is staged")
    validate_artifacts(artifacts, ready, verify_hashes, manifest=manifest)
    deadline.check()
    device = detect()
    gpus = [g for g in device["gpus"] if int(g["index"]) == device_index]
    if len(gpus) != 1:
        raise Unsupported(
            f"GPU physical index {device_index} not found; inspect with `quant-frontier detect`"
        )
    gpu = gpus[0]
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visibility is not None:
        allowed = [value.strip() for value in visibility.split(",")]
        if not any(
            value == str(device_index) or gpu["uuid"].startswith(value)
            for value in allowed
            if value
        ):
            raise Unsupported(
                "Assigned device is outside CUDA_VISIBLE_DEVICES; respect the scheduler allocation"
            )
    artifacts = Path(artifacts).resolve()
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "jobs").mkdir(exist_ok=True)
    execution = {
        "config": config,
        "selected_pairs": pairs,
        "device": {key: value for key, value in gpu.items() if key != "free_bytes"},
        "packages": package_versions(),
        "artifacts": {m: manifest["models"].get(m, {"ready": False}) for m in sorted(selected)},
        "data": manifest["data"],
        "max_vram_gib": max_vram_gib,
        "source_digest": source_digest(),
        "execution_mode": execution_mode,
    }
    signature = canonical_hash(execution)
    manifest_path = run_dir / "run.json"
    if manifest_path.exists() and read_json(manifest_path)["signature"] != signature:
        raise ValueError(
            "Resume refused: configuration, artifacts, device, software or code changed. Use a new run directory."
        )
    if not manifest_path.exists():
        write_json(
            manifest_path,
            {
                "signature": signature,
                "created_utc": dt.datetime.now(dt.UTC).isoformat(),
                "execution": execution,
            },
        )
    results_path = run_dir / "results.jsonl"
    repair_jsonl_tail(results_path)
    done = {r["task_id"] for r in read_jsonl(results_path)}
    try:
        for pair in pairs:
            jobs = [
                (m, recipe, workload)
                for workload in config["workloads"]
                for m in pair["models"]
                for recipe in pair["recipes"]
            ]
            # Repeat order is randomized inside each loaded job; complete one pair before expanding.
            for model_id, recipe, workload in jobs:
                task = {
                    "signature": signature,
                    "model_id": model_id,
                    "recipe": recipe,
                    "workload": workload,
                }
                task_id = canonical_hash(task)
                if task_id in done:
                    continue
                if model_id not in ready:
                    append_jsonl(
                        results_path,
                        {
                            "task_id": task_id,
                            "status": "unstaged",
                            "reason": f"Model {model_id} is not staged; complete downloads and use a new run directory",
                        },
                    )
                    done.add(task_id)
                    continue
                if deadline.remaining <= 35:
                    raise BudgetExpired("Reserved final seconds for result export")
                spec = {
                    "task_id": task_id,
                    "config": config,
                    "artifact": manifest["models"][model_id],
                    "data": manifest["data"],
                    "artifacts_root": str(artifacts),
                    "recipe": recipe,
                    "workload": workload,
                    "max_vram_gib": max_vram_gib,
                    "gpu_uuid": gpu["uuid"],
                    "device_index": 0,
                    "budget_seconds": min(max_job_seconds, deadline.remaining - 30),
                    "source_digest": execution["source_digest"],
                    "execution_mode": execution_mode,
                }
                spec_path = run_dir / "jobs" / f"{task_id}.json"
                output_path = spec_path.with_suffix(".result.json")
                write_json(spec_path, spec)
                print(
                    f"START {model_id}/{recipe} {workload} ({deadline.remaining:.0f}s remaining)",
                    flush=True,
                )
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=gpu["uuid"],
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    TOKENIZERS_PARALLELISM="false",
                )
                with spec_path.with_suffix(".log").open("w") as log:
                    try:
                        proc = subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "quant_frontier",
                                "_worker",
                                "--spec",
                                str(spec_path),
                                "--output",
                                str(output_path),
                            ],
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            timeout=spec["budget_seconds"] + 5,
                        )
                        if output_path.exists():
                            row = read_json(output_path)
                        else:
                            row = {
                                "task_id": task_id,
                                "status": "error",
                                "reason": f"Worker exited {proc.returncode}; see {spec_path.name}.log",
                            }
                    except subprocess.TimeoutExpired:
                        checkpoint = output_path.with_suffix(".checkpoint.json")
                        row = (read_json(checkpoint) if checkpoint.exists() else {}) | {
                            "task_id": task_id,
                            "status": "timeout",
                            "reason": "Worker terminated at its hard wall-time limit",
                        }
                append_jsonl(results_path, row)
                done.add(task_id)
                print(
                    f"END {model_id}/{recipe}: {row['status']} {row.get('reason', '')}", flush=True
                )
    except BudgetExpired as exc:
        print(str(exc), flush=True)
    finally:
        from .analysis import write_report

        write_report(run_dir)
    return run_dir


def execute_worker(spec, output_path):
    from .backend import HFBackend
    from .energy import MemoryMonitor, idle_power, make_probe
    from .evaluation import corpus_tokens, evaluate_arc, evaluate_ppl, prompt_rows

    backend = probe = monitor = None
    row = {"task_id": spec["task_id"], "status": "error"}
    root = Path(spec["artifacts_root"])
    artifact = spec["artifact"]
    config = spec["config"]
    workload = spec["workload"]
    deadline = Deadline(spec["budget_seconds"])
    try:
        backend = HFBackend(spec["device_index"], spec["max_vram_gib"])
        recipe = backend.resolve_recipe(spec["recipe"])
        model_path = root / artifact["model_path"]
        tokenizer_path = root / artifact["tokenizer_path"]
        admission = backend.estimate_memory(
            artifact, read_json(model_path / "config.json"), workload, recipe
        )
        probe = make_probe(spec["gpu_uuid"])
        before_pids = probe.other_pids()
        if before_pids:
            raise Unsupported(
                f"Other GPU compute processes detected: {before_pids}; energy attribution requires an idle assigned GPU"
            )
        monitor = MemoryMonitor(probe).start()
        backend.reset_peak()
        t0 = time.perf_counter()
        backend.load(str(model_path), str(tokenizer_path), recipe)
        load_seconds = time.perf_counter() - t0
        configuration = {
            "model": artifact["spec"]
            | {
                "revision": artifact["revision"],
                "weights_sha256": artifact["weights_sha256"],
                "tokenizer_sha256": artifact["tokenizer_sha256"],
            },
            "device": backend.identity,
            "runtime": package_versions(),
            "recipe": recipe,
            "workload": workload,
            "quality_protocol": config["quality"],
            "data_sha256": spec["data"]["sha256"],
            "cache_policy": "fresh_cache_per_request; weights_only_quantization",
            "source_digest": spec["source_digest"],
            "execution_mode": spec.get("execution_mode", "static_artifacts"),
        }
        row.update(
            configuration=configuration,
            configuration_id=canonical_hash(configuration),
            energy_probe=probe.info,
            admission=admission,
            load_seconds=load_seconds,
        )
        checkpoint_path = Path(output_path).with_suffix(".checkpoint.json")
        write_json(checkpoint_path, row | {"phase": "loaded", "status": "running"})
        text = (root / "data/wikitext2-test.txt").read_text()
        tokens = corpus_tokens(backend, text, config["quality"]["max_tokens"])
        inputs = prompt_rows(tokens, workload["batch_size"], workload["context_length"], 0)
        for _ in range(config["warmup_requests"]):
            backend.generate(inputs, workload["new_tokens"], probe, None, deadline)
        backend.synchronize()
        idle_w = idle_power(probe, config["idle_seconds"], deadline)
        measurements = []
        order = list(range(config["repeats"]))
        random.Random(0).shuffle(order)
        for repeat in order:
            deadline.check()
            inputs = prompt_rows(tokens, workload["batch_size"], workload["context_length"], repeat)
            measurement_started = time.time()
            measurement = backend.generate(inputs, workload["new_tokens"], probe, idle_w, deadline)
            measurements.append(
                {
                    "repeat": repeat,
                    "started_server_epoch": measurement_started,
                    "finished_server_epoch": time.time(),
                    "temperature_c": probe.temperature(),
                    **measurement,
                }
            )
            row.update(measurements=measurements, idle_watts=idle_w)
            write_json(checkpoint_path, row | {"phase": "performance", "status": "running"})
        amplified = backend.amplified_prefill(
            inputs,
            probe,
            idle_w,
            config["energy_prefill_min_seconds"],
            config["energy_prefill_max_requests"],
            deadline,
        )
        row["amplified_prefill"] = amplified
        write_json(checkpoint_path, row | {"phase": "performance_complete", "status": "running"})
        ppl = evaluate_ppl(
            backend, tokens, workload["context_length"], config["quality"]["stride"], deadline
        )
        write_json(Path(output_path).with_suffix(".ppl.json"), ppl)
        row["quality"] = {"ppl": ppl}
        write_json(checkpoint_path, row | {"phase": "ppl_complete", "status": "running"})
        arc = evaluate_arc(
            backend,
            read_json(root / "data/arc-easy-test.json"),
            workload["context_length"],
            config["quality"]["arc_limit"],
            deadline,
        )
        after_pids = probe.other_pids()
        peak = monitor.stop()
        observed_other_pids = sorted(monitor.observed_other_pids)
        isolation_known = monitor.isolation_known
        monitor = None
        memory = backend.memory() | {"nvml_sampled_process_peak_bytes": peak}
        if max(memory["allocator_peak_bytes"] or 0, peak or 0) > spec["max_vram_gib"] * 1024**3:
            raise Unsupported(
                "Measured peak exceeded the configured VRAM cap; exclude this configuration"
            )
        row.update(
            status="complete",
            quality={"ppl": ppl, "arc": arc},
            measurements=measurements,
            amplified_prefill=amplified,
            idle_watts=idle_w,
            memory=memory,
            weights=backend.weights(),
            energy_isolated=before_pids == []
            and after_pids == []
            and not observed_other_pids
            and isolation_known,
            process_isolation={
                "before": before_pids,
                "after": after_pids,
                "sampled_during": observed_other_pids,
                "isolation_known": isolation_known,
            },
        )
    except Unsupported as exc:
        row.update(status="unsupported", reason=str(exc))
    except BudgetExpired as exc:
        row.update(status="timeout", reason=str(exc))
    except Exception as exc:
        row.update(
            status="oom" if "out of memory" in str(exc).lower() else "error",
            reason=f"{type(exc).__name__}: {exc}",
        )
        traceback.print_exc()
    finally:
        if monitor:
            monitor.stop()
        if backend:
            backend.close()
        if probe:
            probe.close()
        write_json(output_path, row)
    return row
