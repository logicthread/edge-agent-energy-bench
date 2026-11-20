"""Immutable acquisition identity and separate single-/multi-turn records."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

from benchmarks.edge_bfcl_250.dataset import STUDY_ID, load_split, verify_hashes

ROOT = Path(__file__).resolve().parents[2]
SPLITS = {
    "dev": ("dev_single_turn_20", "dev_multi_turn_20"),
    "evaluation": ("single_turn_200", "multi_turn_50"),
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value, *, exclusive=False):
    serialized = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w") as stream:
        stream.write(serialized)
        stream.flush()
        os.fsync(stream.fileno())


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    # A torn last line is evidence of interruption, never silently dropped.
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def selected_tasks(mode, only=(), workload="both"):
    if mode not in SPLITS:
        raise ValueError("Explicit dev or evaluation dataset selection required")
    if only and mode != "dev":
        raise ValueError("Task selection is allowed only for development")
    if workload not in ("both", "single_turn"):
        raise ValueError("Explicit both or single_turn workload required")
    wanted = set(only)
    result = {}
    for split in SPLITS[mode]:
        if workload == "single_turn" and "single_turn" not in split:
            continue
        pairs = load_split(split, include_answers=True)
        result[split] = [(r, a) for r, a in pairs if not wanted or r["task_id"] in wanted]
    found = {r["task_id"] for pairs in result.values() for r, _ in pairs}
    if wanted - found:
        raise ValueError(f"Unknown development task IDs: {sorted(wanted - found)}")
    return result


def task_runtime(runtime, kind):
    if kind not in ("single_turn", "multi_turn"):
        raise ValueError("Unknown task kind")
    return dict(
        runtime,
        task_timeout_s=runtime.get("task_timeout_s_by_kind", {}).get(
            kind, runtime["task_timeout_s"]
        ),
    )


def template_kwargs(runtime):
    return (
        {}
        if runtime.get("thinking_control") == "always_on"
        else {"enable_thinking": runtime["thinking"]}
    )


def freeze_evaluation(
    config_path, admission, config_out, selection_out, evidence_out, authorization
):
    """Freeze an admitted recipe; no evaluation outcomes can select its settings."""
    config = json.loads(Path(config_path).read_text())
    validate_config(config)
    if config["stage"] != "development" or not authorization.strip():
        raise ValueError("Need development configuration and explicit launch authorization")
    admission, evidence_out = Path(admission), Path(evidence_out)
    lock = json.loads((admission / "lock.json").read_text())
    run = json.loads((admission / "run.json").read_text())
    effective = json.loads((admission / "effective_settings.json").read_text())
    warmup = json.loads((admission / "warmup.json").read_text())
    waived = config["warmup"].get("mode") == "operator_waived" and bool(
        config["warmup"].get("operator_waiver")
    )
    runtime_only = waived and run["state"] == "paused"
    if (admission / "exclusion.json").exists() or run["state"] not in (
        ("complete", "paused") if waived else ("complete",)
    ):
        raise ValueError("Cannot freeze an excluded or incomplete admission")
    compared, admitted = dict(config), dict(lock["config"])
    if runtime_only:
        for key in ("warmup", "config_id"):
            compared.pop(key, None)
            admitted.pop(key, None)
    if digest(admitted) != digest(compared) or lock["mode"] != "dev":
        raise ValueError("Admission used a different configuration or evaluation data")
    for name, evidence in lock["files"].items():
        if file_hash(evidence["path"]) != evidence["sha256"]:
            raise ValueError(f"Admitted artifact changed before freeze: {name}")
    if lock["files"]["dataset_manifest"]["sha256"] != file_hash(
        ROOT / "benchmarks/edge_bfcl_250/manifest.json"
    ):
        raise ValueError("Admission used another dataset version")
    if not effective["all_verified"] or (not warmup["stable"] and not waived):
        raise ValueError("Admission lacks verified settings or stable warmup")
    evidence_files = [
        "lock.json",
        "run.json",
        "effective_settings.json",
        "warmup.json",
        "grading.json",
    ]
    for split, expected in lock["scheduled"].items():
        if runtime_only:
            continue
        summary = json.loads((admission / split / "summary.json").read_text())
        if (
            not expected
            or summary["completed"] != len(expected)
            or not summary["complete_independent_acquisition"]
            or not summary["energy_coverage_complete"]
        ):
            raise ValueError("Need complete, energy-covered development admission for both splits")
        rows = read_jsonl(admission / split / "attempts.jsonl")
        if any(
            r.get("failure")
            in ("runtime_error", "environment_timeout", "memory_limit", "memory_unavailable")
            for r in rows
        ):
            raise ValueError("Infrastructure admission failure cannot be frozen")
        evidence_files.append(f"{split}/summary.json")
    if Path(config_out).exists() or Path(selection_out).exists():
        raise FileExistsError("Frozen config/selection cannot be overwritten")
    evidence_out.mkdir(parents=True, exist_ok=False)
    for relative in evidence_files:
        destination = evidence_out / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(admission / relative, destination)
    config["stage"] = "evaluation"
    config["config_id"] = config["config_id"].replace("-dev-", "-eval-")
    config["selection_manifest"] = str(Path(selection_out).resolve().relative_to(ROOT))
    selection = {
        "status": "frozen_for_evaluation",
        "study_id": STUDY_ID,
        "selected_config_sha256": digest(config),
        "dataset_manifest_sha256": file_hash(ROOT / "benchmarks/edge_bfcl_250/manifest.json"),
        "operator_launch_authorization": authorization,
        "all_runtime_checks_verified": True,
        "warmup_stable": bool(warmup["stable"]),
        "stability_gate_waived": bool(waived),
        "operator_waiver": config["warmup"].get("operator_waiver"),
        "admission_scope": "runtime-only; operator stopped stability warmup and requested immediate evaluation"
        if runtime_only
        else "development tasks",
        "development_evidence_sha256": {
            str((evidence_out / name).resolve().relative_to(ROOT)): file_hash(evidence_out / name)
            for name in evidence_files
        },
        "selection_scope": "This exact reference recipe only; no evaluation outcomes used. Other interventions require separate development selection.",
        "development_sample_counts": {
            s: len(read_jsonl(admission / s / "attempts.jsonl")) for s in lock["scheduled"]
        },
        "limitation": "Small runtime-admission sample does not establish general accuracy, context feasibility or timing across all tasks; limits/failures remain recorded.",
    }
    write_json(selection_out, selection, exclusive=True)
    validate_config(config)
    write_json(config_out, config, exclusive=True)
    return {
        "config": str(config_out),
        "selection": str(selection_out),
        "evidence": str(evidence_out),
    }


def validate_config(config):
    if config.get("power_protocol", "ac_full_battery") not in (
        "ac_full_battery",
        "ac_charging_allowed",
    ):
        raise ValueError("Unknown power protocol")
    if config.get("power_protocol") == "ac_charging_allowed" and not config.get(
        "power_protocol_authorization"
    ):
        raise ValueError("Charging protocol requires explicit operator authorization")
    if config.get("study_id") != STUDY_ID:
        raise ValueError("Wrong study identity")
    if config.get("workload", "both") not in ("both", "single_turn"):
        raise ValueError("Unknown workload scope")
    if config.get("stage") not in ("development", "evaluation"):
        raise ValueError("Explicit development or frozen evaluation stage required")
    if config["stage"] == "evaluation":
        selection_path = config.get("selection_manifest")
        if not selection_path:
            raise ValueError("Evaluation requires a frozen development selection")
        selection = json.loads((ROOT / selection_path).read_text())
        if selection.get("status") != "frozen_for_evaluation" or selection.get(
            "selected_config_sha256"
        ) != digest(config):
            raise ValueError("Evaluation configuration differs from its frozen selection")
        if selection.get("dataset_manifest_sha256") != file_hash(
            ROOT / "benchmarks/edge_bfcl_250/manifest.json"
        ):
            raise ValueError("Frozen selection refers to another dataset")
        if not selection.get("operator_launch_authorization"):
            raise ValueError("Operator launch authorization must be recorded")
        for path, expected in selection["development_evidence_sha256"].items():
            if file_hash(ROOT / path) != expected:
                raise ValueError("Development admission evidence changed")
        waived = (
            selection.get("stability_gate_waived")
            and config["warmup"].get("mode") == "operator_waived"
            and selection.get("operator_waiver") == config["warmup"].get("operator_waiver")
        )
        if not selection.get("all_runtime_checks_verified") or not (
            selection.get("warmup_stable") or waived
        ):
            raise ValueError("Evaluation requires verified runtime and stable warmup admission")
    runtime = config["runtime"]
    if runtime["load_mode"] != "none":
        raise ValueError("The operator requires mmap disabled")
    if runtime["flash_attention"] not in ("on", "off"):
        raise ValueError("Flash Attention must be explicit, never auto")
    if runtime["speculation"] not in ("none", "ngram-simple"):
        raise ValueError("Speculation requires a separately verified implementation and lock")
    if runtime["speculation"] == "ngram-simple":
        params = runtime.get("speculation_parameters", {})
        if (
            set(params) != {"size_n", "size_m", "min_hits"}
            or any(type(v) is not int or v <= 0 for v in params.values())
            or params["size_m"] > 8
        ):
            raise ValueError("Explicit bounded prompt-lookup speculation parameters required")
        admission = config.get("speculation_admission")
        if config["stage"] == "evaluation" and not admission:
            raise ValueError(
                "Speculative evaluation requires recorded development equivalence evidence"
            )
        if admission:
            path = ROOT / admission["path"]
            if file_hash(path) != admission["sha256"] or not json.loads(path.read_text()).get(
                "all_equal"
            ):
                raise ValueError("Speculative equivalence admission is invalid or changed")
            admitted_lock = ROOT / admission["lock_path"]
            if file_hash(admitted_lock) != admission["lock_sha256"]:
                raise ValueError("Speculative admission lock changed")
            admitted_config = json.loads(admitted_lock.read_text())["config"]
            if digest(admitted_config["model"]) != digest(config["model"]) or digest(
                admitted_config["runtime"]
            ) != digest(runtime):
                raise ValueError("Speculative evidence used a different model/runtime recipe")
    if config.get("hesitation_transform") is not None:
        raise ValueError("Hesitation transformation is not specified/admitted")
    for field in ("context", "max_output_tokens", "max_tool_steps_per_turn"):
        if type(runtime[field]) is not int or runtime[field] <= 0:
            raise ValueError(f"Invalid {field}")
    if runtime["max_output_tokens"] >= runtime["context"]:
        raise ValueError("Reserve prompt space within the context")
    if not isinstance(runtime["thinking"], bool):
        raise ValueError("Native thinking control must be explicit")
    if runtime.get("thinking_control", "switch") not in ("switch", "always_on"):
        raise ValueError("Unknown native thinking capability")
    if runtime.get("thinking_control") == "always_on" and not runtime["thinking"]:
        raise ValueError("This model has no native thinking-off control")
    if runtime["kv_k"] not in ("f16", "q8_0", "q4_0") or runtime["kv_v"] not in (
        "f16",
        "q8_0",
        "q4_0",
    ):
        raise ValueError("Unknown KV candidate")
    for field in ("task_timeout_s", "memory_budget_gib"):
        if not math.isfinite(runtime[field]) or runtime[field] <= 0:
            raise ValueError(f"Invalid {field}")
    deadlines = runtime.get("task_timeout_s_by_kind", {})
    if set(deadlines) - {"single_turn", "multi_turn"}:
        raise ValueError("Unknown timeout task kind")
    for value in deadlines.values():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid whole-task deadline")
    warm = config["warmup"]
    if not 0 < warm["block_s"] <= warm["min_s"] <= warm["max_s"]:
        raise ValueError("Invalid warmup bounds")
    return config


def lock_inputs(config, mode, only=()):
    validate_config(config)
    verify_hashes()
    if (mode == "evaluation") != (config["stage"] == "evaluation"):
        raise ValueError("Final evaluation requires its frozen evaluation configuration")
    artifact = ROOT / config["model"]["artifact_manifest"]
    staged = json.loads(artifact.read_text())
    model = ROOT / config["model"]["file"]
    expected = staged["files"][model.name]
    if (
        staged["repo"] != config["model"]["repo"]
        or staged["revision"] != config["model"]["revision"]
    ):
        raise ValueError("Artifact repository/revision mismatch")
    if model.stat().st_size != expected["size"] or file_hash(model) != expected["sha256"]:
        raise ValueError("Weight artifact checksum mismatch")
    files = {
        "weights": model,
        "artifact_manifest": artifact,
        "template": ROOT / config["model"]["template"],
        "runtime": ROOT / config["runtime"]["executable"],
        "grading_python": ROOT / config["grading_python"],
        "dataset_manifest": ROOT / "benchmarks/edge_bfcl_250/manifest.json",
        "parent_dataset_manifest": ROOT / "benchmarks/edge_bfcl_300/manifest.json",
        "probe_binary": ROOT / "tools/energy_calib/calib",
        "probe_source": ROOT / "tools/energy_calib/calib.mm",
        "probe_temperature_keys": ROOT / "tools/energy_calib/tkeys.txt",
    }
    if config["stage"] == "evaluation":
        files["selection_manifest"] = ROOT / config["selection_manifest"]
    if config.get("speculation_admission"):
        files["speculation_admission"] = ROOT / config["speculation_admission"]["path"]
    grading_script = """
import hashlib, importlib.metadata as m, inspect, json, sys
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker, multi_turn_irrelevance_checker
from pathlib import Path
paths={Path(inspect.getsourcefile(f)) for f in (ast_checker,multi_turn_checker,multi_turn_irrelevance_checker)}
print(json.dumps({"python":sys.version,"bfcl_version":m.version("bfcl-eval"),"packages":sorted((d.metadata["Name"],d.version) for d in m.distributions()),"checker_sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}))
"""
    checked = subprocess.run(
        [str(files["grading_python"]), "-c", grading_script],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    grading_env = json.loads(checked.stdout)
    if grading_env["bfcl_version"] != "2026.3.23":
        raise ValueError("Wrong BFCL grading version")
    version = subprocess.run(
        [str(files["runtime"]), "--version"], capture_output=True, text=True, check=True, timeout=30
    )
    runtime_version = version.stdout + version.stderr
    if config["runtime"]["commit"][:9] not in runtime_version:
        raise ValueError("Runtime does not match the pinned commit")
    source_paths = list((ROOT / "harness/config_study").glob("*.py"))
    source_paths += [
        ROOT / "harness/phase1" / f for f in ("backends.py", "metrics.py", "toolcalls.py")
    ]
    source_paths += list((ROOT / "harness/agents").glob("*.py"))
    source_paths += [
        ROOT / "harness/phase1/workers/bfcl_worker.py",
        ROOT / "benchmarks/edge_bfcl_300/dataset.py",
    ]
    source_paths += list((ROOT / "benchmarks/edge_bfcl_250").glob("*.py"))
    source_hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(source_paths)}
    tasks = selected_tasks(mode, only, config.get("workload", "both"))
    return {
        "study_id": config["study_id"],
        "mode": mode,
        "config": config,
        "files": {
            key: {"path": str(p.absolute()), "sha256": file_hash(p)} for key, p in files.items()
        },
        "tokenizer": {
            "source": "embedded GGUF tokenizer; frozen by full container hash",
            "container_sha256": expected["sha256"],
        },
        "source_hashes": source_hashes,
        "runtime_version": runtime_version.strip(),
        "grading_environment": grading_env,
        "scheduled": {split: [r["task_id"] for r, _ in pairs] for split, pairs in tasks.items()},
        "grading": {
            "package": "bfcl-eval==2026.3.23",
            "checks": ["ast", "multi_turn_state_response", "multi_turn_irrelevance"],
        },
        "energy": {
            "boundary": "SMC PSTR system energy",
            "lag_s": 2.7,
            "lag_provenance": "historical calibrated local probe; current deployment revalidation pending",
            "minimum_coverage": 0.995,
            "max_gap_s": 0.05,
            "timestamp_overlap_tolerance_s": 0.005,
            "maximum_clipped_fraction": 0.001,
            "overlap_policy": "clip tiny overlaps once; never fill gaps",
        },
        "decoding": {
            "temperature": 0,
            "top_k": 1,
            "seed": 0,
            "repeat_penalty": 1.0,
            "constrained_decoding": False,
            "task_cache_reset": True,
        },
    }


def verify_lock(lock):
    for evidence in lock["files"].values():
        if file_hash(evidence["path"]) != evidence["sha256"]:
            raise ValueError(f"Frozen artifact changed: {evidence['path']}")
    for path, expected in lock["source_hashes"].items():
        if file_hash(ROOT / path) != expected:
            raise ValueError(f"Frozen implementation changed: {path}")
    verify_hashes()
