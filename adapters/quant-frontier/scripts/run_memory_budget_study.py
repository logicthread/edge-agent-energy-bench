"""Preview a portable memory-budget study; run server jobs only with --execute.

Configuration uses explicit timezone-aware slot_start/allocation_end/gpu_stop,
max_vram_gib, device_index, artifacts_root, ordered models (id, num_blocks,
block_prefix, inventory_verified), base_specs, and distinct calibration/development
TRAIN corpora (path, sha256, split). Default mode only prints a static plan.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
from datetime import UTC, datetime, timedelta
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = "61b9e6c9d66886c8a9a28e80413fe9062d5839dc209855a5837a23e7d60fa540"
STAGES = ("calibration", "development", "heldout")
KEEP_COUNTS = [4, 8, 12, 16]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def timestamp(value, field):
    require(isinstance(value, str), f"Explicit timezone-aware {field} is required")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid ISO timestamp: {field}") from exc
    require(
        result.tzinfo is not None and result.utcoffset() is not None,
        f"{field} needs a timezone offset",
    )
    return result


def positive(value, field):
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0,
        f"{field} must be finite and positive",
    )
    return value


def absolute(path, root):
    # abspath preserves a virtualenv interpreter symlink; never resolve the Python path.
    path = os.path.expanduser(str(path))
    return os.path.abspath(path if os.path.isabs(path) else os.path.join(root, path))


def normalize(config):
    value = dict(config)
    start, stop, end = [
        timestamp(value.get(k), k) for k in ("slot_start", "gpu_stop", "allocation_end")
    ]
    require(
        start < stop < end and (end - stop).total_seconds() >= 60,
        "Require slot_start < gpu_stop < allocation_end, with at least60seconds for cleanup/export",
    )
    cap = positive(value.get("max_vram_gib"), "max_vram_gib")
    require(cap <= 12, "Current follow-up builder supports admission caps up to12GiB")
    index = value.get("device_index")
    require(
        isinstance(index, int) and not isinstance(index, bool) and index >= 0,
        "Explicit nonnegative device_index required",
    )
    project = absolute(value.get("project_root", PROJECT), PROJECT)
    value.update(
        project_root=project,
        slot_start=start.isoformat(),
        gpu_stop=stop.isoformat(),
        allocation_end=end.isoformat(),
    )
    for key, default in (
        ("library_root", "campaign-code/mixed-precision/src"),
        ("python_executable", ".venv/bin/python"),
        ("output_root", "results/memory-budget-studies"),
    ):
        value[key] = absolute(value.get(key, default), project)
    require(value.get("artifacts_root"), "Explicit staged artifacts_root required")
    value["artifacts_root"] = absolute(value["artifacts_root"], project)
    value["source_digest"] = value.get("source_digest", value.get("expected_source", SOURCE))
    if "expected_source" in value:
        require(
            value["expected_source"] == value["source_digest"],
            "expected_source and source_digest disagree",
        )
    require(
        re.fullmatch(r"[0-9a-f]{64}", value["source_digest"]) is not None,
        "source_digest must be an explicit SHA256",
    )
    budgets = value.get("budgets_gib", [5, 6, 8, 10, 12])
    require(
        isinstance(budgets, list) and budgets and len(set(budgets)) == len(budgets),
        "Nonempty unique budgets_gib required",
    )
    for budget in budgets:
        require(positive(budget, "budget") <= cap, "Each requested budget must be <=max_vram_gib")
    value["budgets_gib"] = sorted(budgets)
    require(
        value.get("keep_counts", KEEP_COUNTS) == KEEP_COUNTS,
        "Current candidate builder requires keep_counts=[4,8,12,16]",
    )
    value["keep_counts"] = KEEP_COUNTS.copy()
    models = value.get("models")
    require(isinstance(models, list) and models, "An ordered nonempty models list is required")
    names = set()
    for model in models:
        name = model.get("id") if isinstance(model, dict) else None
        require(
            isinstance(name, str)
            and re.fullmatch(r"[a-z0-9][a-z0-9.-]*", name) is not None
            and name not in names,
            "Invalid or duplicate model id",
        )
        names.add(name)
        require(
            isinstance(model.get("num_blocks"), int)
            and not isinstance(model["num_blocks"], bool)
            and model["num_blocks"] > max(KEEP_COUNTS),
            "Verified block count must exceed16",
        )
        require(
            isinstance(model.get("block_prefix"), str)
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", model["block_prefix"]) is not None
            and model.get("inventory_verified") is True,
            "Exact block_prefix and inventory_verified=true required",
        )
    base_specs = value.get("base_specs", {})
    require(
        isinstance(base_specs, dict) and names.issubset(base_specs),
        "Every model needs a cached base_specs entry",
    )
    value["base_specs"] = {name: absolute(base_specs[name], project) for name in names}
    for key in ("calibration", "development"):
        corpus = value.get(key, {})
        require(
            isinstance(corpus, dict)
            and corpus.get("path")
            and corpus.get("split") == "train"
            and re.fullmatch(r"[0-9a-f]{64}", str(corpus.get("sha256", ""))) is not None,
            f"Explicit {key} TRAIN path/SHA256 required",
        )
        value[key] = corpus | {"path": absolute(corpus["path"], project)}
    require(
        value["calibration"]["path"] != value["development"]["path"]
        and value["calibration"]["sha256"] != value["development"]["sha256"],
        "Calibration and development must be distinct TRAIN partitions",
    )
    for key, defaults in (
        ("estimated_job_seconds", {"calibration": 12, "development": 20, "heldout": 60}),
        ("job_timeout_seconds", {"calibration": 90, "development": 120, "heldout": 300}),
    ):
        settings = defaults | value.get(key, {})
        require(set(settings) == set(STAGES), f"Unknown {key} stage")
        for stage in STAGES:
            positive(settings[stage], key + "." + stage)
        value[key] = settings
    for stage in STAGES:
        require(
            value["estimated_job_seconds"][stage] <= value["job_timeout_seconds"][stage],
            "Estimates cannot exceed job deadlines",
        )
    value["stage_cleanup_reserve_seconds"] = positive(
        value.get("stage_cleanup_reserve_seconds", 30), "stage_cleanup_reserve_seconds"
    )
    require(
        not value.get("allow_shared_calibration", False),
        "First portable workflow requires an idle GPU; shared mode is not enabled",
    )
    return value


def session_path(config):
    return Path(config["output_root"]) / timestamp(config["slot_start"], "slot_start").strftime(
        "slot-%Y%m%d-%H%M"
    )


def expected_counts(model):
    return {"calibration": model["num_blocks"] + 2, "development": 6, "heldout": 8}


def phase_estimate(config, model, stage):
    return (
        expected_counts(model)[stage] * config["estimated_job_seconds"][stage]
        + config["stage_cleanup_reserve_seconds"]
    )


def calibration_plan(config, model):
    name = model["id"]
    common = {
        "model": name,
        "stage": "calibration",
        "workload": {"batch_size": 1, "context_length": 512, "new_tokens": 64},
        "quality": {"max_tokens": 2048, "stride": 256, "arc_limit": 0, "batch_size": 1},
        "max_vram_gib": config["max_vram_gib"],
        "budget_seconds": config["job_timeout_seconds"]["calibration"],
    }
    jobs = [
        common
        | {
            "id": name + "-calibration-" + kind,
            "recipe": {"id": kind, "keep_modules": [], "policy_id": "uniform-" + kind},
        }
        for kind in ("bf16", "nf4")
    ]
    for index in range(model["num_blocks"]):
        jobs.append(
            common
            | {
                "id": f"{name}-calibration-keep-{index:02d}",
                "recipe": {
                    "id": "nf4",
                    "keep_modules": [f"{model['block_prefix']}.{index}"],
                    "policy_id": f"keep-block-{index:02d}",
                },
            }
        )
    return {
        "schema_version": 1,
        "name": name + "-complete-block-calibration",
        "base_specs": {name: config["base_specs"][name]},
        "training_corpus": config["calibration"],
        "decoder_inventory": model,
        "selection_uses_heldout_test": False,
        "jobs": jobs,
    }


def driver_command(config, campaign, plan, gpu_stop):
    return [
        config["python_executable"],
        str(Path(config["project_root"]) / "scripts/run_mixed_precision_campaign.py"),
        "--session",
        str(session_path(config)),
        "--campaign",
        campaign,
        "--plan",
        str(plan),
        "--expected-source",
        config["source_digest"],
        "--artifacts",
        config["artifacts_root"],
        "--slot-start",
        config["slot_start"],
        "--allocation-end",
        config["allocation_end"],
        "--gpu-stop",
        gpu_stop,
        "--max-vram-gib",
        str(config["max_vram_gib"]),
        "--device-index",
        str(config["device_index"]),
    ]


def preview(config):
    session = session_path(config)
    sequence = []
    for model in config["models"]:
        for stage in STAGES:
            campaign = model["id"] + "-" + stage
            sequence.append(
                {
                    "model": model["id"],
                    "stage": stage,
                    "campaign": campaign,
                    "expected_job_count_upper_bound": expected_counts(model)[stage],
                    "estimated_seconds_not_a_guarantee": phase_estimate(config, model, stage),
                    "selection_data": "TRAIN2048"
                    if stage == "calibration"
                    else "disjoint TRAIN4096"
                    if stage == "development"
                    else "frozen TEST32768+ARC128; isolated energy/latency",
                    "driver_command": driver_command(
                        config,
                        campaign,
                        session / "plans" / (campaign + ".json"),
                        config["gpu_stop"],
                    ),
                }
            )
    return {
        "mode": "static_preview_only",
        "filesystem_mutations": False,
        "gpu_detection_or_model_initialization": False,
        "ssh_or_network": False,
        "session": str(session),
        "source_digest_to_verify_on_execute": config["source_digest"],
        "python_executable": config["python_executable"],
        "library_root": config["library_root"],
        "budgets_gib_posthoc": config["budgets_gib"],
        "actual_admission_cap_gib": config["max_vram_gib"],
        "model_order": [m["id"] for m in config["models"]],
        "stages": sequence,
        "calibration_plans": [calibration_plan(config, m) for m in config["models"]],
        "notes": [
            "Default requires an idle GPU. There is no polling or automatic shared execution.",
            "Each model finishes calibration, TRAIN development and frozen heldout evaluation before the next model is admitted.",
            "Duration estimates reserve later stages; independent job deadlines and absolute GPU cutoff remain authoritative.",
            "Budget frontiers are posthoc serving-memory filters; executing at the declared cap does not validate smaller admission caps.",
            "Generated ranked policies do not exist until fresh calibration completes; preview does not invent their layer assignments.",
        ],
    }


def environment(config):
    return dict(
        os.environ,
        PYTHONPATH=config["library_root"],
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )


def verify_execute_inputs(config):
    now = datetime.now(UTC).timestamp()
    require(
        timestamp(config["slot_start"], "slot_start").timestamp()
        <= now
        < timestamp(config["gpu_stop"], "gpu_stop").timestamp() - 60,
        "Execute only inside the explicit future booking; no automatic wait is performed",
    )
    python = Path(config["python_executable"])
    require(python.is_file(), "Configured Python interpreter is missing")
    library = Path(config["library_root"]) / "quant_frontier"
    paths = sorted(library.rglob("*.py"))
    require(paths, "Isolated library source is missing")
    mapping = {str(path.relative_to(library)): file_hash(path) for path in paths}
    require(
        hashlib.sha256(
            json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        == config["source_digest"],
        "Frozen isolated source SHA256 differs",
    )
    require(
        not session_path(config).exists(),
        "Use a fresh dated output directory; prior work is immutable",
    )
    for key in ("calibration", "development"):
        require(
            file_hash(config[key]["path"]) == config[key]["sha256"],
            f"Staged {key} corpus hash differs",
        )
    for model in config["models"]:
        spec = read(config["base_specs"][model["id"]])
        require(spec["artifact"]["spec"]["id"] == model["id"], "Cached base spec/model differs")
        model_config = read(
            Path(config["artifacts_root"]) / spec["artifact"]["model_path"] / "config.json"
        )
        require(
            model_config.get("text_config", model_config).get("num_hidden_layers")
            == model["num_blocks"],
            "Static block count differs from pinned model config",
        )
        for item in spec["data"]["files"]:
            require(
                file_hash(Path(config["artifacts_root"]) / item["path"]) == item["sha256"],
                "Pinned heldout data differs",
            )


def run_command(config, command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x") as handle:
        result = subprocess.run(
            command,
            cwd=config["project_root"],
            env=environment(config),
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    require(result.returncode == 0, f"Command failed ({result.returncode}); inspect {log_path}")


def require_complete(session, campaign, expected):
    path = session / "campaigns" / campaign / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    require(
        len(rows) == expected
        and all(r.get("status") == "complete" and r.get("cleanup_verified") is True for r in rows),
        f"Stage incomplete: {campaign}; remaining models stay unstarted",
    )
    return path


def load_builder(config):
    path = Path(config["project_root"]) / "scripts/prepare_mixed_precision_followup.py"
    spec = spec_from_file_location("memory_budget_followup_builder", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def remaining(config):
    return timestamp(config["gpu_stop"], "gpu_stop").timestamp() - datetime.now(UTC).timestamp()


def execute(config):
    verify_execute_inputs(config)
    session = session_path(config)
    session.mkdir(parents=True)
    state = {
        "mode": "execute",
        "config": config,
        "started_utc": datetime.now(UTC).isoformat(),
        "models": [],
        "failure": None,
    }
    write(session / "workflow-config.json", config)
    try:
        builder = load_builder(config)
        with (session / "orchestrator.lock").open("x") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for model in config["models"]:
                record = {"model": model["id"], "status": "unstarted", "stages": []}
                state["models"].append(record)
                need = sum(phase_estimate(config, model, stage) for stage in STAGES)
                if remaining(config) < need:
                    record.update(
                        status="unstarted_insufficient_budget",
                        required_estimated_seconds=need,
                        remaining_seconds=remaining(config),
                    )
                    continue
                base_path = session / "plans" / (model["id"] + "-calibration.json")
                write(base_path, calibration_plan(config, model))
                candidates = session / "analysis" / model["id"] / "candidate-policies.json"
                dev_results = None
                for index, stage in enumerate(STAGES):
                    later_reserve = sum(
                        phase_estimate(config, model, later) for later in STAGES[index + 1 :]
                    )
                    need = phase_estimate(config, model, stage) + later_reserve
                    if remaining(config) < need:
                        record.update(
                            status="incomplete_insufficient_budget",
                            next_stage=stage,
                            remaining_seconds=remaining(config),
                        )
                        break
                    stop = timestamp(config["gpu_stop"], "gpu_stop") - timedelta(
                        seconds=later_reserve
                    )
                    campaign = model["id"] + "-" + stage
                    plan_path = session / "plans" / (campaign + ".json")
                    if stage != "calibration":
                        plan = builder.prepare(
                            candidates,
                            base_path,
                            stage,
                            evidence_paths=() if stage == "development" else (dev_results,),
                            admission_cap_gib=config["max_vram_gib"],
                            development_path=config["development"]["path"],
                            development_sha256=config["development"]["sha256"],
                        )
                        plan["requested_deployment_budget_grid_GiB"] = config["budgets_gib"]
                        plan["portable_orchestrator_source_sha256"] = file_hash(__file__)
                        for job in plan["jobs"]:
                            job["budget_seconds"] = config["job_timeout_seconds"][stage]
                        builder.write_frozen(plan, plan_path)
                    else:
                        plan = calibration_plan(config, model)
                    run_command(
                        config,
                        driver_command(config, campaign, plan_path, stop.isoformat()),
                        session / "logs" / (campaign + ".log"),
                    )
                    results = require_complete(session, campaign, len(plan["jobs"]))
                    record["stages"].append(
                        {
                            "stage": stage,
                            "campaign": campaign,
                            "complete_jobs": len(plan["jobs"]),
                            "results": str(results),
                            "results_sha256": file_hash(results),
                        }
                    )
                    if stage == "calibration":
                        command = [
                            config["python_executable"],
                            str(
                                Path(config["project_root"])
                                / "scripts/analyze_mixed_precision_study.py"
                            ),
                            "--results",
                            str(results),
                            "--output",
                            str(candidates.parent),
                            "--model",
                            model["id"],
                            "--calibration-sha256",
                            config["calibration"]["sha256"],
                            "--calibration-campaign",
                            campaign,
                            "--budgets-gib",
                            *map(str, config["budgets_gib"]),
                            "--keep-counts",
                            *map(str, KEEP_COUNTS),
                            "--admission-cap-gib",
                            str(config["max_vram_gib"]),
                            "--no-plots",
                        ]
                        run_command(
                            config, command, session / "logs" / (model["id"] + "-selector.log")
                        )
                        proposal = read(candidates)
                        require(
                            proposal["all_blocks_screened"]
                            and proposal["single_blocks_observed"] == model["num_blocks"]
                            and proposal["inventory_decoder_blocks"] == model["num_blocks"],
                            "Calibration did not screen the complete verified decoder inventory",
                        )
                    elif stage == "development":
                        dev_results = results
                    else:
                        run_command(
                            config,
                            [
                                config["python_executable"],
                                str(
                                    Path(config["project_root"])
                                    / "scripts/analyze_mixed_precision_study.py"
                                ),
                                "--results",
                                str(results),
                                "--output",
                                str(session / "analysis" / model["id"] / "heldout"),
                                "--model",
                                model["id"],
                                "--budgets-gib",
                                *map(str, config["budgets_gib"]),
                                "--no-plots",
                            ],
                            session / "logs" / (model["id"] + "-heldout-analysis.log"),
                        )
                else:
                    record["status"] = "complete"
                if record["status"] != "complete":
                    # Completion of the admitted model takes precedence over expanding to another.
                    break
            completed = {r["model"] for r in state["models"]}
            state["unstarted_models"] = [
                m["id"] for m in config["models"] if m["id"] not in completed
            ]
    except BaseException as exc:
        state["failure"] = f"{type(exc).__name__}: {exc}"
        if state["models"]:
            state["models"][-1].update(status="failed", reason=state["failure"])
        raise
    finally:
        state["unstarted_models"] = [
            m["id"]
            for m in config["models"]
            if not any(
                r["model"] == m["id"] and not r["status"].startswith("unstarted")
                for r in state["models"]
            )
        ]
        state["finished_utc"] = datetime.now(UTC).isoformat()
        write(session / "workflow-state.json", state)
        finalizer = [
            config["python_executable"],
            str(Path(config["project_root"]) / "scripts/finalize_mixed_precision_export.py"),
            "--session",
            str(session),
            "--expected-source",
            config["source_digest"],
            "--device-index",
            str(config["device_index"]),
        ]
        try:
            run_command(config, finalizer, session / "logs/final-export.log")
        except Exception as exc:
            write(
                session / "export-deferred.json",
                {"reason": str(exc), "raw_data_preserved": True, "command": finalizer},
            )
            if state["failure"] is None:
                raise
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Print static plan only (default); no filesystem writes or GPU/network access",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly run the future server booking using staged artifacts",
    )
    args = parser.parse_args(argv)
    config = normalize(read(args.config))
    result = execute(config) if args.execute else preview(config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
