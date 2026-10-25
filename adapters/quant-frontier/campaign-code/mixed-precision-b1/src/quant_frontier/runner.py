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


def evaluation_corpus(spec, root):
    stage = spec.get("evaluation_stage", "heldout")
    if stage not in {"calibration", "heldout"}:
        raise ValueError("evaluation_stage must be calibration or heldout")
    override = spec.get("corpus_path")
    if stage == "calibration" and (not override or spec.get("corpus_split") != "train"):
        raise ValueError("Calibration requires an explicit TRAIN corpus path/hash/split")
    path = Path(override) if override else root / "data/wikitext2-test.txt"
    if override and not path.is_absolute():
        raise ValueError("corpus_path override must be absolute")
    digest = file_hash(path)
    if override and (not spec.get("corpus_sha256") or digest != spec["corpus_sha256"]):
        raise ValueError("Explicit corpus SHA256 mismatch or missing")
    split = spec.get("corpus_split", "test")
    if split != ("train" if stage == "calibration" else "test"):
        raise ValueError("Corpus split differs from the declared evaluation stage")
    return stage, path, {"path": str(path.resolve()), "sha256": digest, "split": split}


def shared_calibration_settings(spec):
    flag = spec.get("allow_shared_calibration", False)
    if not isinstance(flag, bool):
        raise ValueError("allow_shared_calibration must be boolean")
    if not flag:
        return False, {}
    config = spec["config"]
    if not (
        spec.get("evaluation_stage") == "calibration"
        and spec.get("corpus_split") == "train"
        and config["repeats"] == 0
        and config["warmup_requests"] == 0
        and config["quality"].get("arc_limit") == 0
    ):
        raise ValueError(
            "Shared GPU use is allowed only for TRAIN calibration with zero performance/warmup/ARC"
        )
    mapping = spec.get("allowed_foreign_pid_births")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(
            "Shared calibration requires an explicit nonempty foreign PID/birth allowlist"
        )
    normalized = {}
    for pid, birth in mapping.items():
        if (
            not str(pid).isdigit()
            or int(pid) <= 1
            or not isinstance(birth, int)
            or isinstance(birth, bool)
            or birth <= 0
        ):
            raise ValueError("Invalid foreign PID/birth identity")
        normalized[str(int(pid))] = birth
    if len(normalized) != len(mapping):
        raise ValueError("Duplicate foreign PID aliases")
    return True, normalized


def process_birth(pid):
    fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[19])


class SharedCalibrationProbe:
    """Record the existing monitor's PID samples with birth identities, never energy."""

    def __init__(self, probe, allowed):
        self.probe, self.allowed = probe, allowed
        self.observations, self.violations = [], []

    def __getattr__(self, name):
        return getattr(self.probe, name)

    def read_joules(self):
        raise RuntimeError("Energy reads are forbidden during shared calibration")

    def other_pids(self):
        pids = self.probe.other_pids()
        births, errors = {}, []
        if pids is None:
            errors.append("GPU process isolation could not be inspected")
        for pid in pids or []:
            try:
                birth = process_birth(pid)
                births[str(pid)] = birth
                if self.allowed.get(str(pid)) != birth:
                    errors.append(f"Unknown/reused foreign GPU PID: {pid}/{birth}")
            except (OSError, ValueError, IndexError) as exc:
                errors.append(f"Cannot verify foreign PID {pid}: {exc}")
        self.violations.extend(errors)
        self.observations.append(
            {"epoch": time.time(), "pids": pids, "pid_births": births, "verified": not errors}
        )
        return pids

    def require_valid(self):
        if self.violations:
            raise Unsupported(
                "Shared calibration foreign-process identity changed: " + "; ".join(self.violations)
            )


def execute_worker(spec, output_path):
    from .backend import HFBackend
    from .energy import MemoryMonitor, idle_power, make_probe
    from .evaluation import (
        QUALITY_BATCH_PROTOCOL,
        corpus_tokens,
        evaluate_arc,
        evaluate_ppl,
        prompt_rows,
    )

    backend = probe = monitor = None
    row = {"task_id": spec["task_id"], "status": "error"}
    root = Path(spec["artifacts_root"])
    artifact = spec["artifact"]
    config = spec["config"]
    workload = spec["workload"]
    deadline = Deadline(spec["budget_seconds"])
    shared, allowed_foreign = False, {}
    try:
        stage, corpus_path, corpus_identity = evaluation_corpus(spec, root)
        shared, allowed_foreign = shared_calibration_settings(spec)
        sharing_identity = {
            "allow_shared_calibration": shared,
            "allowed_foreign_pid_births": allowed_foreign,
        }
        row.update(no_performance_or_energy=shared, shared_calibration_verified=False)
        skip_arc = stage == "calibration" or config["quality"].get("arc_limit") == 0
        if config["repeats"] == 0 and stage != "calibration":
            raise Unsupported("Zero performance repeats are allowed only for calibration")
        quality_batch = config["quality"].get("batch_size", 1)
        if (
            not isinstance(quality_batch, int)
            or isinstance(quality_batch, bool)
            or quality_batch != workload["batch_size"]
        ):
            raise Unsupported(
                "Matching-batch quality requires quality.batch_size == workload.batch_size"
            )
        backend = HFBackend(spec["device_index"], spec["max_vram_gib"])
        recipe = backend.resolve_recipe(spec["recipe"])
        model_path = root / artifact["model_path"]
        tokenizer_path = root / artifact["tokenizer_path"]
        admission = backend.estimate_memory(
            artifact,
            read_json(model_path / "config.json"),
            workload,
            recipe,
            quality_batch_size=quality_batch,
        )
        probe = make_probe(spec["gpu_uuid"])
        if shared:
            probe = SharedCalibrationProbe(probe, allowed_foreign)
        before_pids = probe.other_pids()
        if shared:
            probe.require_valid()
            original_forward = backend._forward

            def checked_forward(*args, **kwargs):
                probe.require_valid()
                return original_forward(*args, **kwargs)

            backend._forward = checked_forward
        elif before_pids:
            raise Unsupported(
                f"Other GPU compute processes detected: {before_pids}; energy attribution requires an idle assigned GPU"
            )
        monitor = MemoryMonitor(probe).start()
        backend.reset_peak()

        def memory_phase(name):
            backend.begin_memory_phase(name)
            monitor.set_phase(name)
            row["phase_memory"] = backend.phase_memory

        memory_phase("load")
        t0 = time.perf_counter()
        backend.load(str(model_path), str(tokenizer_path), recipe)
        load_seconds = time.perf_counter() - t0
        backend.end_memory_phase()
        if shared and backend.applied_policy is not None:
            base_hash = backend.applied_policy["policy_hash"]
            backend.applied_policy.update(
                base_policy_hash=base_hash,
                execution_sharing=sharing_identity,
                policy_hash=canonical_hash(
                    {"base_policy_hash": base_hash, "execution_sharing": sharing_identity}
                ),
            )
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
            "quality_protocol": config["quality"] | {"batching_protocol": QUALITY_BATCH_PROTOCOL},
            "data_sha256": canonical_hash(
                {
                    "corpus": corpus_identity,
                    "arc_data_sha256": None if skip_arc else spec["data"]["sha256"],
                    **sharing_identity,
                }
            ),
            "evaluation_stage": stage,
            **sharing_identity,
            "corpus": corpus_identity,
            "applied_policy_hash": None
            if backend.applied_policy is None
            else backend.applied_policy["policy_hash"],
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
            applied_policy=backend.applied_policy,
        )
        checkpoint_path = Path(output_path).with_suffix(".checkpoint.json")
        write_json(checkpoint_path, row | {"phase": "loaded", "status": "running"})
        text = corpus_path.read_text()
        tokens = corpus_tokens(backend, text, config["quality"]["max_tokens"])
        inputs = prompt_rows(tokens, workload["batch_size"], workload["context_length"], 0)
        memory_phase("warmup")
        for _ in range(config["warmup_requests"]):
            backend.generate(inputs, workload["new_tokens"], probe, None, deadline)
        backend.synchronize()
        idle_w = idle_power(probe, config["idle_seconds"], deadline) if config["repeats"] else None
        measurements = []
        memory_phase("performance")
        backend.phase_memory["performance"]["skipped"] = not bool(config["repeats"])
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
        memory_phase("amplified_prefill")
        backend.phase_memory["amplified_prefill"]["skipped"] = not bool(config["repeats"])
        amplified = (
            backend.amplified_prefill(
                inputs,
                probe,
                idle_w,
                config["energy_prefill_min_seconds"],
                config["energy_prefill_max_requests"],
                deadline,
            )
            if config["repeats"]
            else {
                "skipped": True,
                "reason": "calibration_no_performance",
                "input_tokens": 0,
                "energy": {"raw_j": None, "dynamic_j": None, "valid": False},
            }
        )
        row["amplified_prefill"] = amplified
        write_json(checkpoint_path, row | {"phase": "performance_complete", "status": "running"})
        memory_phase("ppl")
        ppl = evaluate_ppl(
            backend,
            tokens,
            workload["context_length"],
            config["quality"]["stride"],
            deadline,
            batch_size=quality_batch,
        )
        write_json(Path(output_path).with_suffix(".ppl.json"), ppl)
        row["quality"] = {"ppl": ppl}
        write_json(checkpoint_path, row | {"phase": "ppl_complete", "status": "running"})
        memory_phase("arc")
        backend.phase_memory["arc"]["skipped"] = skip_arc
        arc = (
            evaluate_arc(
                backend,
                read_json(root / "data/arc-easy-test.json"),
                workload["context_length"],
                config["quality"]["arc_limit"],
                deadline,
                batch_size=quality_batch,
            )
            if not skip_arc
            else {
                "skipped": True,
                "reason": "calibration_train_only" if stage == "calibration" else "arc_limit_zero",
                "acc": None,
                "acc_norm": None,
                "items": [],
                "item_ids_sha256": canonical_hash([]),
                "actual_forward_batch_sizes": [],
                "forward_batches": [],
            }
        )
        quality_batch_verified = all(
            result.get("actual_forward_batch_sizes")
            and all(batch == quality_batch for batch in result["actual_forward_batch_sizes"])
            and all(item["filler_scored_tokens"] == 0 for item in result["forward_batches"])
            for result in ((ppl,) if skip_arc else (ppl, arc))
        )
        if not quality_batch_verified:
            raise Unsupported(
                "Observed PPL/ARC forward batches do not prove matching-batch quality"
            )
        after_pids = probe.other_pids()
        if shared:
            probe.require_valid()
        backend.end_memory_phase()
        peak = monitor.stop()
        if shared:
            probe.require_valid()
            if not monitor.isolation_known:
                raise Unsupported("Shared calibration could not verify foreign GPU identities")
        row.update(
            phase_memory={
                name: values | {"nvml_sampled_process_peak_bytes": monitor.phase_peaks.get(name)}
                for name, values in backend.phase_memory.items()
            },
            nvml_memory_samples=monitor.samples,
            memory_poll_interval_seconds=monitor.interval,
        )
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
            quality_batch_verified=True,
            measurements=measurements,
            amplified_prefill=amplified,
            idle_watts=idle_w,
            memory=memory,
            weights=backend.weights(),
            shared_calibration_verified=shared and isolation_known,
            energy_isolated=not shared
            and before_pids == []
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
            row.update(
                nvml_memory_samples=monitor.samples, memory_poll_interval_seconds=monitor.interval
            )
        if backend:
            try:
                backend.end_memory_phase()
                row["phase_memory"] = (
                    {
                        name: values
                        | {
                            "nvml_sampled_process_peak_bytes": None
                            if monitor is None
                            else monitor.phase_peaks.get(name)
                        }
                        for name, values in backend.phase_memory.items()
                    }
                    if monitor
                    else row.get("phase_memory", backend.phase_memory)
                )
                row.setdefault("memory", backend.memory())
            except Exception as exc:
                row["phase_memory_error"] = f"{type(exc).__name__}: {exc}"
            backend.close()
        if shared and isinstance(probe, SharedCalibrationProbe):
            row.update(
                energy_isolated=False,
                no_performance_or_energy=True,
                shared_calibration={
                    "allowed_foreign_pid_births": allowed_foreign,
                    "observations": probe.observations,
                    "violations": probe.violations,
                },
            )
        if probe:
            probe.close()
        write_json(output_path, row)
    return row
