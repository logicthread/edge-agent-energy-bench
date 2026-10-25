"""Profile six frozen C512 precision points after the production controller exits."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from quant_frontier.common import canonical_hash, file_hash, read_json, write_json

CASES = (
    ("smollm3-3b", "int8"),
    ("smollm3-3b", "fp8_dynamic"),
    ("falcon3-3b", "bf16"),
    ("falcon3-3b", "nf4"),
    ("falcon3-3b", "int8"),
    ("falcon3-3b", "fp8_dynamic"),
)
WORKLOAD = {"batch_size": 1, "context_length": 512, "new_tokens": 64}
QUALITY = {
    "max_tokens": 32768,
    "stride": 256,
    "arc_limit": 128,
    "arc_primary": "acc_norm",
    "batch_size": 1,
}
MAX_SECONDS = 900


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def normalized_uuid(value):
    return str(value).removeprefix("GPU-").lower()


def select(session):
    """Validate source identities before creating or changing diagnostic files."""
    source = session / "runs" / "b1-c512-priority"
    run = read_json(source / "run.json")
    execution = run["execution"]
    require(canonical_hash(execution) == run["signature"], "Source run signature mismatch")
    selected = {}
    for line in (source / "results.jsonl").read_bytes().splitlines(keepends=True):
        row = json.loads(line)
        config = row.get("configuration", {})
        case = (config.get("model", {}).get("id"), config.get("recipe", {}).get("id"))
        if case not in CASES:
            continue
        require(case not in selected, f"Duplicate source point: {case}")
        require(row.get("status") == "complete", f"Source point is not complete: {case}")
        task = row["task_id"]
        require(re.fullmatch(r"[0-9a-f]{64}", task) is not None, "Invalid source task identifier")
        spec_path = source / "jobs" / f"{task}.json"
        require(not spec_path.is_symlink(), "Frozen job spec must not be a symlink")
        spec = read_json(spec_path)
        require(spec["task_id"] == task, "Job/task identity mismatch")
        require(canonical_hash(config) == row["configuration_id"], "Configuration hash mismatch")
        model, recipe = case
        expected_task = canonical_hash(
            {
                "signature": run["signature"],
                "model_id": model,
                "recipe": spec["recipe"],
                "workload": spec["workload"],
            }
        )
        require(expected_task == task, "Task does not belong to the frozen source run")
        require(
            spec["artifact"] == execution["artifacts"][model], "Artifact differs from source run"
        )
        require(spec["config"] == execution["config"], "Protocol differs from source run")
        require(spec["data"] == execution["data"], "Dataset differs from source run")
        require(spec["recipe"] == recipe, "Requested recipe differs from completed recipe")
        require(spec["artifact"]["spec"]["id"] == model, "Model differs from source job")
        for key in ("weights_sha256", "tokenizer_sha256", "revision"):
            require(config["model"][key] == spec["artifact"][key], f"Model {key} mismatch")
        require(config["workload"] == spec["workload"] == WORKLOAD, "C512/B1/64 workload required")
        require(
            config["quality_protocol"] == spec["config"]["quality"] == QUALITY,
            "Frozen evaluation protocol mismatch",
        )
        require(config["data_sha256"] == spec["data"]["sha256"], "Evaluation dataset hash mismatch")
        require(
            normalized_uuid(config["device"]["uuid"])
            == normalized_uuid(spec["gpu_uuid"])
            == normalized_uuid(execution["device"]["uuid"]),
            "GPU identity differs from production",
        )
        require(config["runtime"] == execution["packages"], "Runtime differs from source run")
        require(
            spec["max_vram_gib"] == execution["max_vram_gib"], "VRAM cap differs from source run"
        )
        require(
            config["source_digest"] == spec["source_digest"] == execution["source_digest"],
            "Benchmark source digest mismatch",
        )
        require(
            config["execution_mode"] == spec["execution_mode"] == "quiet_cached_artifacts",
            "Follow-up requires the quiet production points",
        )
        require(
            spec["config"]["warmup_requests"] == 2 and spec["config"]["repeats"] == 10,
            "Exact two warmups and ten production repeats required",
        )
        require(
            len(row["measurements"]) == 10 and row.get("energy_isolated") is True,
            "Completed isolated ten-repeat point required",
        )
        require(
            row["quality"]["ppl"]["token_ids_sha256"] and row["quality"]["arc"]["item_ids_sha256"],
            "Evaluation identity missing",
        )
        selected[case] = (row, spec, spec_path, line if line.endswith(b"\n") else line + b"\n")
    require(
        set(selected) == set(CASES),
        f"Missing completed selected points: {set(CASES) - set(selected)}",
    )
    points = [selected[case] for case in CASES]
    require(
        len({point[1]["gpu_uuid"] for point in points}) == 1, "Selected points use different GPUs"
    )
    for model in {case[0] for case in CASES}:
        members = [
            point[0] for point in points if point[0]["configuration"]["model"]["id"] == model
        ]
        require(
            len({r["quality"]["ppl"]["token_ids_sha256"] for r in members}) == 1,
            f"PPL token identities differ within {model}",
        )
        require(
            len({r["quality"]["arc"]["item_ids_sha256"] for r in members}) == 1,
            f"ARC item identities differ within {model}",
        )
    return source, run, points


def prepare(session):
    source, run, points = select(session)
    destination = session / "diagnostics" / "precision-followup"
    manifest = {
        "purpose": "diagnostic_profile_only",
        "energy_and_latency_excluded_from_frontier": True,
        "source_phase": "runs/b1-c512-priority",
        "source_run_sha256": file_hash(source / "run.json"),
        "source_signature": run["signature"],
        "source_digest": run["execution"]["source_digest"],
        "gpu_uuid": points[0][1]["gpu_uuid"],
        "selected_cases": [list(case) for case in CASES],
        "points": [
            {
                "task_id": row["task_id"],
                "configuration_id": row["configuration_id"],
                "job_spec_sha256": file_hash(path),
                "source_row_sha256": hashlib.sha256(line).hexdigest(),
            }
            for row, spec, path, line in points
        ],
    }
    raw_rows = b"".join(point[3] for point in points)
    if destination.exists():
        require(
            not (destination / "nsight").exists(),
            "Captures already started; preserve this directory",
        )
        require(read_json(destination / "selection.json") == manifest, "Prepared selection changed")
        require(
            (destination / "results.jsonl").read_bytes() == raw_rows, "Prepared source rows changed"
        )
        require(
            file_hash(destination / "run.json") == manifest["source_run_sha256"],
            "Prepared run changed",
        )
        for _row, _spec, path, _line in points:
            require(
                file_hash(destination / "jobs" / path.name) == file_hash(path),
                "Prepared job changed",
            )
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".precision-followup-preparing-{os.getpid()}")
        temporary.mkdir()
        try:
            (temporary / "jobs").mkdir()
            for _row, _spec, path, _line in points:
                shutil.copy2(path, temporary / "jobs" / path.name)
            shutil.copy2(source / "run.json", temporary / "run.json")
            (temporary / "results.jsonl").write_bytes(raw_rows)
            write_json(temporary / "selection.json", manifest)
            temporary.rename(destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    return destination, manifest


def check_deadline(session, absolute_end_epoch, now=None):
    now = time.time() if now is None else now
    require(
        math.isfinite(absolute_end_epoch) and absolute_end_epoch > now + 80,
        "At least 80 seconds must remain before the explicit absolute deadline",
    )
    authorized_stop = read_json(session / "controller-identity.json")["stop_epoch"]
    require(
        absolute_end_epoch <= authorized_stop,
        "Follow-up cannot exceed the controller's allocation cutoff",
    )


def require_production_done(session):
    require(
        read_json(session / "status.json").get("state") == "done", "Production controller is active"
    )
    guard = read_json(session / "controller-guard.json")
    require(
        guard.get("cleanup_verified") is True
        and not guard.get("surviving_processes")
        and not guard.get("surviving_gpu_pids"),
        "Production guardian cleanup is not verified",
    )


@contextmanager
def ownership(session):
    with ExitStack() as stack:
        for name in ("controller.lock", "diagnostic.lock"):
            handle = stack.enter_context((session / name).open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_production_done(session)
        yield


def require_idle(uuid):
    import pynvml as nv

    nv.nvmlInit()
    try:
        pids = [
            p.pid
            for p in nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByUUID(uuid))
        ]
        require(not pids, f"Assigned GPU is not idle: {pids}")
    finally:
        nv.nvmlShutdown()


def bounded_collect(session, deadline):
    from quant_frontier.device import package_versions
    from quant_frontier.profiling import profile_completed
    from quant_frontier.runner import source_digest

    with ownership(session):
        check_deadline(session, deadline)
        destination, manifest = prepare(session)
        source_run = read_json(destination / "run.json")
        require(
            source_digest() == manifest["source_digest"],
            "Benchmark source changed since production",
        )
        require(
            package_versions() == source_run["execution"]["packages"],
            "Runtime changed since production",
        )
        require_idle(manifest["gpu_uuid"])
        profile_completed(
            destination,
            budget_seconds=min(MAX_SECONDS, deadline - time.time()),
            absolute_end_epoch=deadline,
        )
        require_idle(manifest["gpu_uuid"])
        write_json(
            destination / "collection-complete.json",
            {
                "finished_epoch": time.time(),
                "cleanup_verified": True,
                "energy_and_latency_excluded_from_frontier": True,
            },
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--absolute-end-epoch", type=float, required=True)
    parser.add_argument(
        "--prepare-only", action="store_true", help="Copy/validate identities using CPU only"
    )
    parser.add_argument("--_bounded", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    session = args.session.resolve()
    check_deadline(session, args.absolute_end_epoch)
    if args.prepare_only:
        destination, manifest = prepare(session)
        print(json.dumps({"prepared": str(destination), "selection": manifest}, indent=2))
        return
    if args._bounded:
        bounded_collect(session, args.absolute_end_epoch)
        return
    require_production_done(session)
    destination, manifest = prepare(session)
    from quant_frontier.profiling import _run

    duration = min(MAX_SECONDS, args.absolute_end_epoch - time.time())
    soft_end = min(time.time() + duration, args.absolute_end_epoch) - 10
    result = _run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--session",
            str(session),
            "--absolute-end-epoch",
            str(soft_end),
            "--_bounded",
        ],
        destination,
        "collection",
        duration,
        dict(os.environ),
        gpu_uuid=manifest["gpu_uuid"],
        absolute_end_epoch=args.absolute_end_epoch,
    )
    print(json.dumps(result, indent=2))
    if result["returncode"] != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    main()
