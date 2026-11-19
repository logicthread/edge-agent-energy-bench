"""Immutable acquisition identity and separate single-/multi-turn records."""

from __future__ import annotations

import hashlib
import json
import math
import os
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


def selected_tasks(mode, only=()):
    if mode not in SPLITS:
        raise ValueError("Explicit dev or evaluation dataset selection required")
    if only and mode != "dev":
        raise ValueError("Task selection is allowed only for development")
    wanted = set(only)
    result = {}
    for split in SPLITS[mode]:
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


def validate_config(config):
    if config.get("study_id") != STUDY_ID:
        raise ValueError("Wrong study identity")
    if config.get("stage") != "development":
        raise ValueError("Only development configurations are admitted until selection is frozen")
    runtime = config["runtime"]
    if runtime["load_mode"] != "none":
        raise ValueError("The operator requires mmap disabled")
    if runtime["flash_attention"] not in ("on", "off"):
        raise ValueError("Flash Attention must be explicit, never auto")
    if runtime["speculation"] != "none":
        raise ValueError("Speculation requires a separately verified implementation and lock")
    if config.get("hesitation_transform") is not None:
        raise ValueError("Hesitation transformation is not specified/admitted")
    for field in ("context", "max_output_tokens", "max_tool_steps_per_turn"):
        if type(runtime[field]) is not int or runtime[field] <= 0:
            raise ValueError(f"Invalid {field}")
    if runtime["max_output_tokens"] >= runtime["context"]:
        raise ValueError("Reserve prompt space within the context")
    if not isinstance(runtime["thinking"], bool):
        raise ValueError("Native thinking control must be explicit")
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
    if mode != "dev":
        raise ValueError("Final evaluation is gated until development selection is frozen")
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
    tasks = selected_tasks(mode, only)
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
