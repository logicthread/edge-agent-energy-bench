"""Repeat unchanged frozen heldout rosters in a fresh, time-bounded session.

Default mode validates available source records and prints a CPU-only preview.
Actual GPU work requires --execute inside an explicit booking. Repeated loads use
the same prompts and quality items; they are independent performance acquisitions,
not additional independent accuracy examples.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = "61b9e6c9d66886c8a9a28e80413fe9062d5839dc209855a5837a23e7d60fa540"
PRIORITY = (
    ("falcon3-3b", 2),
    ("smollm3-3b", 2),
    ("falcon3-3b", 3),
    ("smollm3-3b", 3),
    ("gemma3-1b", 2),
    ("gemma3-1b-qat", 2),
    ("qwen3-4b", 2),
    ("phi4-mini", 2),
    ("granite4-micro", 2),
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def instant(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(
        parsed.tzinfo is not None and parsed.utcoffset() is not None, "Timezone offset required"
    )
    return parsed.timestamp()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def clean_guard(value):
    return (
        value.get("cleanup_verified") is True
        and not value.get("surviving_processes")
        and not value.get("surviving_gpu_pids")
        and value.get("returncode") in (0, None)
        and not value.get("timed_out")
        and not value.get("failure")
    )


def relocated(path, source, config, project, execute):
    """Only a CPU preview may rebase paths from an exported server snapshot."""
    path = Path(path)
    if path.is_file() or execute:
        return path
    original = Path(config["output_root"]) / datetime.fromisoformat(config["slot_start"]).strftime(
        "slot-%Y%m%d-%H%M"
    )
    if path.is_relative_to(original):
        return source / path.relative_to(original)
    original_project = Path(config["project_root"])
    if path.is_relative_to(original_project):
        return project / path.relative_to(original_project)
    return path


def estimate_seconds(plan, campaign):
    observed = []
    for job in plan["jobs"]:
        guard = read(campaign / "jobs" / job["id"] / "guard.json")
        duration = guard["finished_epoch"] - (
            guard["deadline_epoch"] - job.get("budget_seconds", 300)
        )
        # This estimate is valid for the original untruncated per-job timeout.
        observed.append(duration if math.isfinite(duration) and 0 < duration <= 300 else 60)
    return 1.5 * sum(observed) + 60


def fits_campaign(point, stop_epoch, now=None):
    now = time.time() if now is None else now
    return point["required_estimated_seconds"] <= stop_epoch - now


def assert_recorded_orchestrators_stopped(sources):
    for source in sources:
        records = [
            source.parent / ("orchestrator-" + source.name.removeprefix("slot-") + ".json"),
            source.parent / (source.name + "-repeats-coordinator.json"),
        ]
        for path in records:
            if not path.is_file():
                continue
            value = read(path)
            pid = int(value["pid"])
            birth = int(value["birth_ticks"])
            try:
                fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            except FileNotFoundError:
                continue
            require(
                fields[0] == "Z" or int(fields[19]) != birth,
                f"Recorded original orchestrator is still alive: PID{pid}; wait for its exit",
            )


def validate_model(source, config, model, args):
    campaign = source / "campaigns" / (model + "-heldout")
    path = source / "plans" / (model + "-heldout.json")
    plan, proof = read(path), read(path.with_suffix(".json.freeze.json"))
    sha = file_hash(path)
    require(
        sha == proof["plan_sha256"] == file_hash(campaign / "plan.json")
        and proof["bytes"] == path.stat().st_size
        and proof["policy_set_sha256"] == digest([j["recipe"] for j in plan["jobs"]])
        and proof["fresh_control_order"] == ["bf16", "nf4"]
        and proof["heldout_quality_used_for_selection"] is False,
        "Frozen plan/ordered-policy proof differs",
    )
    checksum = path.with_suffix(".json.sha256")
    if args.execute or checksum.exists():
        require(checksum.read_text().split()[0] == sha, "Original plan checksum differs")
    require(
        plan["plan_role"] == "heldout"
        and plan["selection_uses_heldout_test"] is False
        and plan["heldout_quality_used_to_modify_policies"] is False
        and plan["development_evidence_attached"] is True
        and plan["actual_admission_cap_GiB"] == args.max_vram_gib
        and [j["recipe"]["id"] for j in plan["jobs"][:2]] == ["bf16", "nf4"]
        and not any(j["recipe"]["keep_modules"] for j in plan["jobs"][:2]),
        "Only frozen heldout rosters with fresh controls and unchanged cap may repeat",
    )
    for item in plan["selection_evidence"]:
        actual = relocated(item["path"], source, config, args.project_root, args.execute)
        require(file_hash(actual) == item["sha256"], "Original TRAIN/development evidence differs")
    require(plan["selection_evidence"], "Frozen selection evidence is absent")
    launcher = read(campaign / "launcher.json")
    runtime = launcher["runtime"]
    require(launcher["plan_sha256"] == sha, "Executed original plan differs")
    require(
        launcher["script_sha256"]
        == file_hash(args.project_root / "scripts/run_mixed_precision_campaign.py"),
        "Campaign driver differs from the original acquisition",
    )
    source_rows = rows(campaign / "results.jsonl")
    require(
        len(source_rows) == len(plan["jobs"])
        and len({r["study_job_id"] for r in source_rows}) == len(source_rows),
        "Original heldout acquisition is missing or duplicated",
    )
    root_counter = Counter(digest(row) for row in rows(source / "results.jsonl"))
    by_job = {r["study_job_id"]: r for r in source_rows}
    artifacts = set()
    for job in plan["jobs"]:
        row = by_job[job["id"]]
        folder = campaign / "jobs" / job["id"]
        spec, audit, guard = (
            read(folder / name) for name in ("spec.json", "audit.json", "guard.json")
        )
        require(
            row["status"] == "complete"
            and row.get("cleanup_verified") is True
            and clean_guard(guard)
            and root_counter[digest(row)] == 1,
            "Original worker or canonical cleanup is incomplete",
        )
        config_row = row["configuration"]
        require(
            job["model"] == model
            and job["stage"] == row["evaluation_stage"] == spec["evaluation_stage"] == "heldout"
            and job["max_vram_gib"] == spec["max_vram_gib"] == args.max_vram_gib
            and audit["job"] == job
            and audit["runtime"] == config_row["runtime"] == runtime
            and audit["source_digest"]
            == config_row["source_digest"]
            == spec["source_digest"]
            == args.expected_source
            and row["configuration_id"] == digest(config_row)
            and row["task_id"] == spec["task_id"],
            "Original job/runtime/source identity differs",
        )
        require(
            spec["recipe"] == job["recipe"]
            and config_row["recipe"]["id"] == job["recipe"]["id"]
            and config_row["recipe"]["policy_id"] == job["recipe"]["policy_id"]
            and config_row["recipe"]["keep_modules"] == sorted(job["recipe"]["keep_modules"])
            and row.get("applied_policy", {}).get("verified") is True
            and spec["workload"] == config_row["workload"] == job["workload"]
            and spec["config"]["repeats"] == len(row.get("measurements", [])) == 10
            and spec["config"]["warmup_requests"] == 2
            and all(
                config_row["quality_protocol"].get(k) == v
                for k, v in spec["config"]["quality"].items()
            )
            and row.get("energy_isolated") is True
            and row.get("energy_probe", {}).get("available") is True
            and all(m["total_energy"].get("valid") is True for m in row["measurements"]),
            "Original policy/workload/quality/isolation differs",
        )
        base_path = relocated(
            audit["base_spec_path"], source, config, args.project_root, args.execute
        )
        require(
            file_hash(base_path) == audit["base_spec_sha256"], "Pinned base specification differs"
        )
        base = read(base_path)
        require(
            base["artifact"] == spec["artifact"] and base["data"] == spec["data"],
            "Pinned checkpoint/data differs",
        )
        for key in ("revision", "weights_sha256", "tokenizer_sha256"):
            require(
                config_row["model"].get(key) == spec["artifact"][key], "Checkpoint identity differs"
            )
        artifacts.add(spec["artifacts_root"])
    require(len(artifacts) == 1, "Cached artifact roots differ")
    return {
        "model": model,
        "source_session": str(source),
        "plan": str(path),
        "plan_sha256": sha,
        "freeze_sha256": file_hash(path.with_suffix(".json.freeze.json")),
        "jobs": len(plan["jobs"]),
        "runtime": runtime,
        "artifacts_root": artifacts.pop(),
        "required_estimated_seconds": estimate_seconds(plan, campaign),
        "checksum_sidecar_present": checksum.exists(),
    }


def prepare(args):
    start, stop, end = map(instant, (args.slot_start, args.gpu_stop, args.allocation_end))
    require(start < stop < end and end - stop >= 60, "Require start < GPU stop < allocation end")
    require(0 < args.max_vram_gib <= 12 and args.device_index >= 0, "Explicit cap/device required")
    if args.execute:
        require(start <= time.time() < stop - 60, "Outside the explicit allocation")
        require(not args.session.exists(), "Use a fresh replication session")
    models = {}
    for source in args.source_session:
        require(
            not args.session.is_relative_to(source) and not source.is_relative_to(args.session),
            "Replication output must be separate from original sessions",
        )
        state, config = read(source / "workflow-state.json"), read(source / "workflow-config.json")
        require(
            state.get("finished_utc")
            and read(source / "status.json").get("state") == "done"
            and clean_guard(read(source / "controller-guard.json")),
            "Original workflows must finish and clean up before replication; no polling is performed",
        )
        require(
            config["source_digest"] == args.expected_source
            and config["max_vram_gib"] == args.max_vram_gib
            and config["device_index"] == args.device_index
            and instant(config["slot_start"]) == start
            and instant(config["allocation_end"]) == end
            and stop <= instant(config["gpu_stop"]),
            "Replication booking/cap/device/source differs",
        )
        for record in state["models"]:
            if record.get("status") == "complete":
                model = record["model"]
                require(model not in models, "Ambiguous original model acquisition")
                models[model] = validate_model(source, config, model, args)
    schedule = [
        models[model] | {"campaign": f"{model}-rep{number:02d}", "acquisition_number": number}
        for model, number in PRIORITY
        if model in models
    ]
    return {
        "mode": "execute" if args.execute else "cpu_preview_only",
        "source_sessions": list(map(str, args.source_session)),
        "session": str(args.session),
        "slot_start": args.slot_start,
        "gpu_stop": args.gpu_stop,
        "allocation_end": args.allocation_end,
        "max_vram_gib": args.max_vram_gib,
        "device_index": args.device_index,
        "source_digest": args.expected_source,
        "budgets_gib": [5, 6, 8, 10, 12],
        "project_root": str(args.project_root),
        "python_executable": args.python_executable,
        "library_root": str(args.library_root),
        "schedule": schedule,
        "unavailable_models": sorted({model for model, _ in PRIORITY} - models.keys()),
        "notes": [
            "Same frozen plans, policy order, prompts and quality examples; no heldout-driven candidate changes.",
            "Acquisition identity is session+campaign+study_job_id; task_id can repeat across acquisitions.",
            "Admission uses observed original duration times1.5 plus60seconds; hard GPU cutoff remains authoritative.",
            "CPU preview does not query GPU, launch subprocesses or write files; model artifact deep hashes are checked by each execution driver.",
            "Exported source snapshots may omit .sha256 sidecars; preview verifies freeze/launcher/campaign hashes, execution additionally requires original sidecars.",
        ],
    }


@contextmanager
def source_locks(sources):
    with ExitStack() as stack:
        for source in sorted(sources):
            handle = stack.enter_context((source / "orchestrator.lock").open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Probe stopped controllers, then release these locks so the child can
        # take its shared --lock-root controller/diagnostic locks itself.
        with ExitStack() as probe:
            for source in sorted(sources):
                for name in ("controller.lock", "diagnostic.lock"):
                    handle = probe.enter_context((source / name).open("a"))
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def command(args, point, plan):
    return [
        args.python_executable,
        str(args.project_root / "scripts/run_mixed_precision_campaign.py"),
        "--session",
        str(args.session),
        "--campaign",
        point["campaign"],
        "--plan",
        str(plan),
        "--lock-root",
        str(args.source_session[0]),
        "--artifacts",
        point["artifacts_root"],
        "--expected-source",
        args.expected_source,
        "--slot-start",
        args.slot_start,
        "--gpu-stop",
        args.gpu_stop,
        "--allocation-end",
        args.allocation_end,
        "--max-vram-gib",
        str(args.max_vram_gib),
        "--device-index",
        str(args.device_index),
    ]


def run(args, cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        PYTHONPATH=str(args.library_root),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    with log.open("x") as handle:
        remaining = instant(args.allocation_end) - time.time()
        require(remaining > 0, "Allocation end reached before CPU command admission")
        result = subprocess.run(
            cmd,
            cwd=args.project_root,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=remaining,
        )
    require(result.returncode == 0, f"Command failed ({result.returncode}); inspect {log}")


def execute(args):
    from quant_frontier.device import package_versions
    from quant_frontier.runner import source_digest

    require(source_digest() == args.expected_source, "Active library source differs")
    with source_locks(args.source_session):
        assert_recorded_orchestrators_stopped(args.source_session)
        prepared = prepare(args)
        require(prepared["schedule"], "No completed original model is available")
        require(
            any(fits_campaign(p, instant(args.gpu_stop)) for p in prepared["schedule"]),
            "No complete campaign estimate fits before the production cutoff",
        )
        runtime = package_versions()
        require(
            all(p["runtime"] == runtime for p in prepared["schedule"]), "Active runtime differs"
        )
        args.session.mkdir(parents=True)
        state = {
            "mode": "execute",
            "started_utc": datetime.now(UTC).isoformat(),
            "models": [],
            "failure": None,
        }
        write(args.session / "workflow-config.json", prepared)
        pid = os.getpid()
        birth = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
        write(
            args.session.parent / (args.session.name + "-repeats-coordinator.json"),
            {
                "pid": pid,
                "birth_ticks": int(birth),
                "command": sys.argv,
                "source_sha256": file_hash(__file__),
            },
        )
        error = None
        try:
            with (args.session / "orchestrator.lock").open("x") as own_lock:
                fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for point in prepared["schedule"]:
                    record = {
                        "model": point["model"],
                        "campaign": point["campaign"],
                        "acquisition_number": point["acquisition_number"],
                        "status": "unstarted",
                    }
                    state["models"].append(record)
                    available = instant(args.gpu_stop) - time.time()
                    if not fits_campaign(point, instant(args.gpu_stop)):
                        record.update(
                            status="unstarted_insufficient_budget",
                            remaining_seconds=available,
                            required_estimated_seconds=point["required_estimated_seconds"],
                        )
                        continue
                    require(
                        source_digest() == args.expected_source and package_versions() == runtime,
                        "Source/runtime changed before repetition",
                    )
                    current = validate_model(
                        Path(point["source_session"]),
                        read(Path(point["source_session"]) / "workflow-config.json"),
                        point["model"],
                        args,
                    )
                    require(
                        current["plan_sha256"] == point["plan_sha256"],
                        "Frozen plan changed after admission",
                    )
                    plan_path = args.session / "plans" / (point["campaign"] + ".json")
                    plan_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(point["plan"], plan_path)
                    for suffix in (".freeze.json", ".sha256"):
                        shutil.copyfile(point["plan"] + suffix, str(plan_path) + suffix)
                    record.update(
                        status="running",
                        source_plan_sha256=point["plan_sha256"],
                        started_utc=datetime.now(UTC).isoformat(),
                    )
                    run(
                        args,
                        command(args, point, plan_path),
                        args.session / "logs" / (point["campaign"] + ".log"),
                    )
                    result_path = args.session / "campaigns" / point["campaign"] / "results.jsonl"
                    output = rows(result_path)
                    require(
                        len(output) == point["jobs"]
                        and all(
                            r.get("status") == "complete" and r.get("cleanup_verified") is True
                            for r in output
                        ),
                        "Repeated campaign incomplete; expansion stops",
                    )
                    run(
                        args,
                        [
                            args.python_executable,
                            str(args.project_root / "scripts/analyze_mixed_precision_study.py"),
                            "--results",
                            str(result_path),
                            "--output",
                            str(args.session / "analysis" / point["campaign"] / "heldout"),
                            "--model",
                            point["model"],
                            "--budgets-gib",
                            "5",
                            "6",
                            "8",
                            "10",
                            "12",
                            "--no-plots",
                        ],
                        args.session / "logs" / (point["campaign"] + "-analysis.log"),
                    )
                    record.update(
                        status="complete",
                        complete_jobs=len(output),
                        results_sha256=file_hash(result_path),
                        finished_utc=datetime.now(UTC).isoformat(),
                    )
        except BaseException as exc:
            state["failure"] = f"{type(exc).__name__}: {exc}"
            if state["models"] and state["models"][-1]["status"] == "running":
                state["models"][-1].update(status="failed", reason=state["failure"])
            error = exc
        finally:
            state["finished_utc"] = datetime.now(UTC).isoformat()
            write(args.session / "workflow-state.json", state)
    # No measurements are written after this point. Controller and source locks
    # have been released; the finalizer independently verifies stopped workers.
    finalize(args, state)
    if error is not None:
        raise error
    return state


def finalize(args, state):
    try:
        run(
            args,
            [
                args.python_executable,
                str(args.project_root / "scripts/finalize_mixed_precision_export.py"),
                "--session",
                str(args.session),
                "--expected-source",
                args.expected_source,
                "--device-index",
                str(args.device_index),
            ],
            args.session / "logs/final-export.log",
        )
    except Exception as exc:
        write(
            args.session / "export-deferred.json", {"reason": str(exc), "raw_data_preserved": True}
        )
        if state["failure"] is None:
            raise
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-session", type=Path, action="append", required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--slot-start", required=True)
    parser.add_argument("--gpu-stop", required=True)
    parser.add_argument("--allocation-end", required=True)
    parser.add_argument("--max-vram-gib", type=float, required=True)
    parser.add_argument("--device-index", type=int, required=True)
    parser.add_argument("--expected-source", default=SOURCE)
    parser.add_argument("--project-root", type=Path, default=PROJECT)
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument("--library-root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    args.project_root = args.project_root.resolve()
    args.session = args.session.resolve()
    args.source_session = list(dict.fromkeys(path.resolve() for path in args.source_session))
    args.library_root = (
        args.library_root or args.project_root / "campaign-code/mixed-precision/src"
    ).resolve()
    args.python_executable = os.path.abspath(os.path.expanduser(args.python_executable))
    print(json.dumps(execute(args) if args.execute else prepare(args), indent=2))


if __name__ == "__main__":
    main()
