"""Serial mixed-precision jobs with train-only calibration and owned GPU deadlines."""

from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from quant_frontier.common import (
    append_jsonl,
    canonical_hash,
    file_hash,
    read_json,
    read_jsonl,
    write_json,
)

DEFAULT_SOURCE = "61b9e6c9d66886c8a9a28e80413fe9062d5839dc209855a5837a23e7d60fa540"
QUALITY_KEYS = {"max_tokens", "stride", "arc_limit", "arc_primary", "batch_size"}
SHARED_POLICY = None


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def plain_name(value):
    return (
        isinstance(value, str) and value and Path(value).name == value and not value.startswith(".")
    )


def validate_plan(plan):
    jobs = plan.get("jobs", [])
    require(isinstance(jobs, list) and jobs, "An explicit nonempty jobs list is required")
    seen = set()
    for job in jobs:
        require(plain_name(job.get("id")) and job["id"] not in seen, "Invalid/duplicate job id")
        require(job.get("stage") in {"calibration", "heldout"}, "Explicit dataset stage required")
        require(isinstance(job.get("model"), str), "Explicit model required")
        recipe = job.get("recipe")
        require(isinstance(recipe, (str, dict)), "Explicit recipe required")
        if isinstance(recipe, dict):
            require(set(recipe) <= {"id", "keep_modules", "policy_id"}, "Unknown recipe keys")
            require(recipe.get("id") in {"bf16", "nf4"}, "Only BF16/NF4 policy recipes supported")
            modules = recipe.get("keep_modules", [])
            require(
                isinstance(modules, list)
                and len(set(modules)) == len(modules)
                and all(isinstance(v, str) and v for v in modules),
                "Invalid exact module prefixes",
            )
            require(
                not modules or plain_name(recipe.get("policy_id")), "Mixed policies need policy_id"
            )
        else:
            require(recipe in {"bf16", "nf4"}, "Only BF16/NF4 baselines supported")
        quality = job.get("quality", {})
        require(
            isinstance(quality, dict) and set(quality) <= QUALITY_KEYS, "Unknown quality overrides"
        )
        require(
            job.get("selected_from") is None or job["selected_from"] in seen,
            "Selection must refer to an earlier job in this plan",
        )
        seen.add(job["id"])
        for key in ("budget_seconds", "max_vram_gib"):
            value = job.get(key, 180 if key == "budget_seconds" else 12)
            require(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value > 0,
                f"Invalid {key}",
            )
    return jobs


def parse_instant(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as exc:
        raise ValueError(
            "Use a timezone-aware ISO timestamp, for example 2027-01-20T18:00:00+05:30"
        ) from exc
    require(
        parsed.tzinfo is not None and parsed.utcoffset() is not None,
        "Timestamp must include a timezone offset or Z",
    )
    return parsed


def configure_window(args):
    start, end = parse_instant(args.slot_start), parse_instant(args.allocation_end)
    stop = parse_instant(args.gpu_stop) if args.gpu_stop else end - timedelta(seconds=300)
    args.start_epoch, args.stop_epoch, args.allocation_end_epoch = (
        start.timestamp(),
        stop.timestamp(),
        end.timestamp(),
    )
    args.gpu_stop = stop.isoformat()
    validate_window(
        args.start_epoch,
        args.stop_epoch,
        args.allocation_end_epoch,
        args.max_vram_gib,
        check_now=not args.dry_run,
    )


def validate_window(start, stop, allocation_end, cap, now=None, check_now=True):
    now = time.time() if now is None else now
    require(
        all(math.isfinite(v) for v in (start, stop, allocation_end, cap)), "Finite limits required"
    )
    require(start < stop < allocation_end, "Require slot start < GPU stop < allocation end")
    if check_now:
        require(
            start <= now < stop - 30, "Outside the declared slot or insufficient GPU admission time"
        )
    require(cap > 0, "Explicit positive VRAM cap required")


def parse_foreign_births(values):
    result = {}
    for value in values:
        pieces = value.split(":")
        require(len(pieces) == 2 and all(v.isdigit() for v in pieces), "Use PID:BIRTH_TICKS")
        pid, birth = map(int, pieces)
        require(pid > 0 and birth > 0 and str(pid) not in result, "Invalid/duplicate foreign PID")
        result[str(pid)] = birth
    return result


def process_birth(pid):
    text = Path(f"/proc/{pid}/stat").read_text()
    return int(text[text.rfind(")") + 2 :].split()[19])


def validate_foreign_processes(pids, allowed):
    observed = {str(pid): process_birth(pid) for pid in pids}
    require(
        all(allowed.get(pid) == birth for pid, birth in observed.items()),
        f"Unknown or reused foreign GPU PID: {observed}",
    )
    return observed


def configure_shared(args, jobs):
    if not args.allow_shared_calibration:
        require(not args.allowed_foreign_pid, "Foreign allowlist requires shared calibration flag")
        return None
    require(args.max_vram_gib <= 8, "Shared calibration cap cannot exceed 8 GiB")
    require(
        all(
            job["stage"] == "calibration" and job.get("max_vram_gib", args.max_vram_gib) <= 8
            for job in jobs
        ),
        "Shared mode permits only TRAIN calibration jobs at <=8 GiB",
    )
    allowed = parse_foreign_births(args.allowed_foreign_pid)
    require(bool(allowed), "Explicit foreign PID birth allowlist required")
    return {
        "allowed_foreign_pid_births": allowed,
        "stop_epoch": args.stop_epoch,
        "history": args.session / "gpu-admission.jsonl",
    }


def gpu_snapshot(index, expected_uuid=None):
    import pynvml as nv

    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByIndex(index)
        uuid = nv.nvmlDeviceGetUUID(handle)
        require(expected_uuid is None or uuid == expected_uuid, "Assigned GPU identity changed")
        pids = sorted(p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle))
        record = {"uuid": uuid, "pids": pids, "method": "nvml", "epoch": time.time()}
        if SHARED_POLICY is None:
            require(not pids, f"Assigned GPU has other compute processes: {pids}")
        else:
            try:
                record["foreign_pid_births"] = validate_foreign_processes(
                    pids, SHARED_POLICY["allowed_foreign_pid_births"]
                )
            except Exception as exc:
                record["admission_error"] = f"{type(exc).__name__}: {exc}"
                append_jsonl(SHARED_POLICY["history"], record)
                raise
            memory = nv.nvmlDeviceGetMemoryInfo(handle)
            record.update(
                free_bytes=memory.free,
                used_bytes=memory.used,
                total_bytes=memory.total,
                shared_calibration=True,
            )
            append_jsonl(SHARED_POLICY["history"], record)
        return record
    finally:
        nv.nvmlShutdown()


def wait_for_shared_capacity(index, uuid, cap, stop_epoch):
    if SHARED_POLICY is None:
        return True
    required = (cap + 1) * 1024**3
    while time.time() < stop_epoch - 45:
        snapshot = gpu_snapshot(index, uuid)
        append_jsonl(
            SHARED_POLICY["history"],
            {
                "event": "capacity_admission",
                "epoch": time.time(),
                "required_free_bytes": required,
                "free_bytes": snapshot["free_bytes"],
                "admitted": snapshot["free_bytes"] >= required,
            },
        )
        if snapshot["free_bytes"] >= required:
            return True
        time.sleep(min(2, max(0, stop_epoch - 45 - time.time())))
    return False


@contextmanager
def ownership(session, lock_root=None):
    with ExitStack() as stack:
        handles = []
        roots = [session] + ([lock_root] if lock_root and lock_root != session else [])
        for root in sorted(roots):
            root.mkdir(parents=True, exist_ok=True)
            for name in ("controller.lock", "diagnostic.lock"):
                handle = stack.enter_context((root / name).open("a"))
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                handles.append(handle)
        yield handles


def build_spec(job, plan, args, source, runtime, uuid):
    path = Path(job.get("base_spec") or plan.get("base_specs", {}).get(job["model"], ""))
    require(path.is_file(), f"Missing cached base spec for {job['model']}: {path}")
    spec = copy.deepcopy(read_json(path))
    require(spec["artifact"]["spec"]["id"] == job["model"], "Base spec/model mismatch")
    root = Path(args.artifacts or spec["artifacts_root"]).resolve()
    spec["artifacts_root"] = str(root)
    spec["workload"] = {**spec["workload"], **job.get("workload", {})}
    workload = spec["workload"]
    require(
        set(workload) == {"batch_size", "context_length", "new_tokens"}
        and all(
            isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in workload.values()
        ),
        "Invalid workload",
    )
    calibration = job["stage"] == "calibration"
    config = spec["config"]
    config["quality"] = {**config["quality"], **job.get("quality", {})}
    config["quality"]["batch_size"] = workload["batch_size"]
    config["repeats"] = 0 if calibration else 10
    config["warmup_requests"] = 0 if calibration else 2
    if calibration:
        config["quality"].update(
            max_tokens=job.get("quality", {}).get("max_tokens", 2048), arc_limit=0
        )
        require(
            config["quality"]["max_tokens"] in {2048, 4096},
            "Calibration uses 2048 or 4096 train tokens",
        )
        corpus = job.get("corpus_path") or plan.get("training_corpus", {}).get("path")
        expected_hash = job.get("corpus_sha256") or plan.get("training_corpus", {}).get("sha256")
        require(
            corpus and expected_hash, "Calibration needs explicit training corpus path and SHA256"
        )
        corpus = Path(corpus).resolve()
        split = job.get("corpus_split", plan.get("training_corpus", {}).get("split", "train"))
        require(split == "train", "Calibration may only use the TRAIN split")
    else:
        require(
            not job.get("corpus_path"), "Heldout corpus is fixed by the original pinned artifact"
        )
        config["quality"].update(max_tokens=32768, arc_limit=128)
        require(workload["new_tokens"] == 64, "Heldout generation uses 64 outputs")
        corpus = root / "data/wikitext2-test.txt"
        expected = [
            f["sha256"] for f in spec["data"]["files"] if f["path"] == "data/wikitext2-test.txt"
        ]
        require(len(expected) == 1, "Pinned TEST corpus identity missing")
        expected_hash, split = expected[0], "test"
    require(
        corpus.is_file() and file_hash(corpus) == expected_hash, "Corpus absent or SHA256 mismatch"
    )
    if calibration:
        heldout = root / "data/wikitext2-test.txt"
        require(
            corpus != heldout.resolve() and file_hash(corpus) != file_hash(heldout),
            "Training corpus must differ from heldout TEST",
        )
    cap = job.get("max_vram_gib", args.max_vram_gib)
    require(0 < cap <= args.max_vram_gib, "Job exceeds declared VRAM cap")
    spec.update(
        recipe=job["recipe"],
        max_vram_gib=cap,
        device_index=0,
        gpu_uuid=uuid,
        source_digest=source,
        execution_mode=f"mixed_precision_{job['stage']}_explicit_slot",
        evaluation_stage=job["stage"],
        corpus_path=str(corpus),
        corpus_sha256=expected_hash,
        corpus_split=split,
    )
    if SHARED_POLICY is not None:
        require(
            calibration
            and config["repeats"]
            == config["warmup_requests"]
            == config["quality"]["arc_limit"]
            == 0
            and split == "train"
            and cap <= 8,
            "Shared spec must be train-only with no performance or energy",
        )
        spec.update(
            allow_shared_calibration=True,
            allowed_foreign_pid_births=SHARED_POLICY["allowed_foreign_pid_births"],
        )
    audit = {
        "base_spec_path": str(path.resolve()),
        "base_spec_sha256": file_hash(path),
        "runtime": runtime,
        "source_digest": source,
        "corpus_sha256": expected_hash,
        "corpus_split": split,
        "job": job,
    }
    spec["task_id"] = canonical_hash({"spec": spec, "audit": audit})
    return spec, audit


def baseline_key(spec):
    return canonical_hash(
        {
            k: spec[k]
            for k in (
                "artifact",
                "workload",
                "evaluation_stage",
                "corpus_sha256",
                "config",
                "source_digest",
            )
        }
    )


def recipe_kind(recipe):
    return recipe if isinstance(recipe, str) else recipe["id"]


def validate_complete_result(row, spec, runtime):
    config = row.get("configuration", {})
    require(
        row.get("task_id") == spec["task_id"]
        and row.get("configuration_id") == canonical_hash(config),
        "Returned result identity mismatch",
    )
    require(
        config.get("source_digest") == spec["source_digest"] and config.get("runtime") == runtime,
        "Returned source/runtime mismatch",
    )
    require(
        config.get("evaluation_stage") == spec["evaluation_stage"]
        and config.get("workload") == spec["workload"],
        "Returned dataset stage/workload mismatch",
    )
    require(
        config.get("corpus", {}).get("sha256") == spec["corpus_sha256"]
        and config.get("corpus", {}).get("split") == spec["corpus_split"],
        "Returned corpus identity mismatch",
    )
    require(
        config.get("recipe", {}).get("id") == recipe_kind(spec["recipe"]), "Returned recipe differs"
    )
    for key in ("weights_sha256", "tokenizer_sha256", "revision"):
        require(
            config.get("model", {}).get(key) == spec["artifact"][key],
            f"Returned model {key} differs",
        )
    if spec.get("allow_shared_calibration"):
        require(
            spec["evaluation_stage"] == "calibration"
            and spec["corpus_split"] == "train"
            and spec["config"]["repeats"]
            == spec["config"]["warmup_requests"]
            == spec["config"]["quality"]["arc_limit"]
            == 0,
            "Shared calibration protocol violated",
        )
        require(
            row.get("energy_isolated") is False
            and row.get("no_performance_or_energy") is True
            and not row.get("measurements"),
            "Shared results cannot contain performance/energy measurements",
        )
        require(
            config.get("allow_shared_calibration") is True
            and config.get("allowed_foreign_pid_births") == spec["allowed_foreign_pid_births"],
            "Shared-mode allowlist identity mismatch",
        )
        proof = row.get("shared_calibration", {})
        allowed = spec["allowed_foreign_pid_births"]
        require(
            row.get("shared_calibration_verified") is True
            and proof.get("allowed_foreign_pid_births") == allowed
            and proof.get("violations") == []
            and bool(proof.get("observations")),
            "Shared process observation proof missing or invalid",
        )
        require(
            all(
                observation.get("verified") is True
                and all(
                    allowed.get(str(pid)) == birth
                    for pid, birth in observation.get("pid_births", {}).items()
                )
                for observation in proof["observations"]
            ),
            "Shared process observations violate allowlist",
        )
    else:
        require(row.get("energy_isolated") is True, "Recorded process isolation failed")
    require(row.get("quality_batch_verified") is True, "Actual matching-batch quality not verified")
    require(
        row["quality"]["ppl"]["scored_tokens"] == spec["config"]["quality"]["max_tokens"] - 1,
        "Unexpected PPL target count",
    )
    calibration = spec["evaluation_stage"] == "calibration"
    require(
        len(row.get("measurements", [])) == (0 if calibration else 10),
        "Unexpected performance repeat count",
    )
    if calibration:
        require(row["quality"]["arc"].get("skipped") is True, "Calibration must not score ARC")
    else:
        require(len(row["quality"]["arc"].get("items", [])) == 128, "Heldout ARC count differs")


def guarded_worker(spec_path, output, directory, seconds, stop_epoch, uuid, locks):
    import quant_frontier

    timeout = shutil.which("timeout")
    require(timeout is not None, "GNU timeout is required")
    hard_end = min(time.time() + seconds, stop_epoch - 10)
    duration = hard_end - time.time() - 4
    require(duration > 10, "Insufficient independent deadline reserve")
    guard_path = directory / "guard.json"
    require(not guard_path.exists(), "Fresh guardian status required")
    command = [
        timeout,
        "--signal=TERM",
        "--kill-after=3",
        str(duration),
        sys.executable,
        str(Path(quant_frontier.__file__).parent / "profiler_guard.py"),
        "--status",
        str(guard_path),
        "--deadline-epoch",
        str(time.time() + duration),
        "--gpu-uuid",
        uuid,
        "--",
        sys.executable,
        "-m",
        "quant_frontier",
        "_worker",
        "--spec",
        str(spec_path),
        "--output",
        str(output),
    ]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=uuid,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    write_json(
        directory / "execution.json",
        {"command": command, "hard_end_epoch": hard_end, "started_epoch": time.time()},
    )
    with (directory / "worker.log").open("w") as log:
        process = subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=tuple(h.fileno() for h in locks),
        )
        try:
            code = process.wait(timeout=max(1, hard_end - time.time()))
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=1)
    guard = read_json(guard_path) if guard_path.is_file() else {}
    write_json(
        directory / "execution.json",
        {
            "command": command,
            "hard_end_epoch": hard_end,
            "finished_epoch": time.time(),
            "returncode": code,
            "guard": guard,
        },
    )
    return guard


def export(session, campaign):
    from quant_frontier.exporting import bundle_metrics

    rows = read_jsonl(session / "results.jsonl")
    fields = [
        "study_job_id",
        "campaign",
        "evaluation_stage",
        "status",
        "reason",
        "task_id",
        "max_vram_gib",
        "ppl",
        "nll",
        "arc_acc_norm",
        "request_j_per_output_token",
        "allocator_peak_bytes",
        "nvml_sampled_process_peak_bytes",
    ]
    with (session / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            quality, memory = row.get("quality", {}), row.get("memory", {})
            measurements = row.get("measurements", [])
            energy_valid = (
                row.get("energy_isolated") is True
                and measurements
                and all(m["total_energy"]["valid"] for m in measurements)
            )
            denominator = sum(m["output_tokens"] for m in measurements)
            writer.writerow(
                row
                | memory
                | {
                    "ppl": quality.get("ppl", {}).get("ppl"),
                    "nll": quality.get("ppl", {}).get("nll"),
                    "arc_acc_norm": quality.get("arc", {}).get("acc_norm"),
                    "request_j_per_output_token": sum(
                        m["total_energy"]["raw_j"] for m in measurements
                    )
                    / denominator
                    if energy_valid and denominator
                    else None,
                }
            )
    bundle_metrics(session, session / "metrics.zip")


def run_campaign(args):
    global SHARED_POLICY
    from quant_frontier.device import package_versions
    from quant_frontier.runner import source_digest, validate_artifacts

    validate_window(args.start_epoch, args.stop_epoch, args.allocation_end_epoch, args.max_vram_gib)
    plan = read_json(args.plan)
    jobs = validate_plan(plan)
    SHARED_POLICY = configure_shared(args, jobs)
    source, runtime = source_digest(), package_versions()
    require(source == args.expected_source, "Isolated source digest mismatch")
    campaign = args.session / "campaigns" / args.campaign
    require(not campaign.exists(), "Use a fresh campaign name; prior measurements are immutable")
    status = {"state": "running", "campaign": args.campaign, "epoch": time.time()}
    identity = {
        "pid": os.getpid(),
        "start_epoch": args.start_epoch,
        "stop_epoch": args.stop_epoch,
        "allocation_end_epoch": args.allocation_end_epoch,
        "source_digest": source,
    }
    launcher = identity | {
        "launcher_pid": os.getpid(),
        "python_executable": sys.executable,
        "plan_sha256": file_hash(args.plan),
        "runtime": runtime,
        "script_sha256": file_hash(__file__),
    }
    baselines, verified, cleanup_ok, failure, uuid = {}, set(), True, None, None
    with ownership(args.session, args.lock_root) as locks:
        require(not campaign.exists(), "Concurrent invocation already created this campaign")
        previous = args.session / "status.json"
        require(
            not previous.is_file() or read_json(previous).get("state") == "done",
            "Existing controller did not finish cleanly; preserve this session",
        )
        campaign.mkdir(parents=True)
        shutil.copy2(args.plan, campaign / "plan.json")
        write_json(args.session / "status.json", status)
        write_json(args.session / "controller-identity.json", identity)
        write_json(args.session / "launcher.json", launcher)
        write_json(campaign / "launcher.json", launcher)
        config_record = declared_run_config(args, source, runtime)
        write_json(campaign / "run_config.json", config_record)
        write_json(args.session / "run_config.json", config_record)
        try:
            uuid = gpu_snapshot(args.device_index)["uuid"]
            for job in jobs:
                launched = False
                row = {
                    "study_job_id": job["id"],
                    "campaign": args.campaign,
                    "evaluation_stage": job["stage"],
                    "status": "skipped_budget",
                    "reason": "Insufficient time before absolute GPU cutoff",
                }
                try:
                    if not cleanup_ok:
                        row.update(
                            status="skipped_cleanup", reason="Previous owned GPU cleanup unverified"
                        )
                        continue
                    if args.stop_epoch - time.time() < 45:
                        continue
                    require(
                        source_digest() == source and package_versions() == runtime,
                        "Source/runtime changed during campaign",
                    )
                    gpu_snapshot(args.device_index, uuid)
                    spec, audit = build_spec(job, plan, args, source, runtime, uuid)
                    if not wait_for_shared_capacity(
                        args.device_index, uuid, spec["max_vram_gib"], args.stop_epoch
                    ):
                        row.update(
                            reason="Waited for free GPU memory until allocation admission cutoff"
                        )
                        continue
                    row.update(task_id=spec["task_id"], max_vram_gib=spec["max_vram_gib"])
                    key = baseline_key(spec)
                    recipe = spec["recipe"]
                    mixed = isinstance(recipe, dict) and bool(recipe.get("keep_modules"))
                    pair = baselines.setdefault(key, {})
                    if mixed and not {"bf16", "nf4"}.issubset(pair):
                        row.update(
                            status="skipped_baseline",
                            reason="Fresh matching BF16 and NF4 baselines must complete first",
                        )
                        continue
                    model = spec["artifact"]["spec"]["id"]
                    root = Path(spec["artifacts_root"])
                    if model not in verified:
                        validate_artifacts(
                            root,
                            {model},
                            deep=True,
                            manifest={"models": {model: spec["artifact"]}, "data": spec["data"]},
                        )
                        verified.add(model)
                    seconds = min(
                        job.get("budget_seconds", 180 if job["stage"] == "calibration" else 300),
                        args.stop_epoch - time.time() - 30,
                    )
                    require(seconds >= 20, "Insufficient job budget after artifact verification")
                    spec["budget_seconds"] = max(1, seconds - 10)
                    directory = campaign / "jobs" / job["id"]
                    directory.mkdir(parents=True)
                    path, output = directory / "spec.json", directory / "result.json"
                    write_json(path, spec)
                    write_json(directory / "audit.json", audit)
                    write_json(
                        args.session / "status.json",
                        status | {"job": job["id"], "epoch": time.time()},
                    )
                    print(f"START {args.campaign}/{job['id']} {seconds:.0f}s", flush=True)
                    launched = True
                    guard = guarded_worker(
                        path, output, directory, seconds, args.stop_epoch, uuid, locks
                    )
                    cleanup_ok = (
                        guard.get("cleanup_verified") is True
                        and not guard.get("surviving_processes")
                        and not guard.get("surviving_gpu_pids")
                    )
                    try:
                        gpu_snapshot(args.device_index, uuid)
                    except Exception:
                        cleanup_ok = False
                    if output.is_file():
                        row = read_json(output) | {
                            k: row[k]
                            for k in (
                                "study_job_id",
                                "campaign",
                                "evaluation_stage",
                                "max_vram_gib",
                            )
                        }
                    else:
                        checkpoint = output.with_suffix(".checkpoint.json")
                        row = (read_json(checkpoint) if checkpoint.is_file() else row) | {
                            "study_job_id": job["id"],
                            "campaign": args.campaign,
                            "evaluation_stage": job["stage"],
                            "status": "timeout" if guard.get("timed_out") else "error",
                            "reason": "Worker stopped without a final result",
                        }
                    row["cleanup_verified"] = cleanup_ok
                    row["paired_baselines"] = copy.deepcopy(pair)
                    if row.get("status") == "complete":
                        try:
                            validate_complete_result(row, spec, runtime)
                        except Exception as exc:
                            row.update(
                                status="invalid_result", reason=f"{type(exc).__name__}: {exc}"
                            )
                    if guard.get("returncode") not in (0, None) and row.get("status") == "complete":
                        row.update(
                            status="error",
                            reason="Worker result exists but guardian reports nonzero process exit",
                        )
                    if guard.get("timed_out"):
                        row.update(
                            status="timeout", reason="Independent owned worker deadline expired"
                        )
                    if not cleanup_ok:
                        row.update(
                            status="cleanup_unverified",
                            reason="Owned process or GPU cleanup unverified; further work halted",
                        )
                    elif row.get("status") == "complete" and not mixed:
                        pair[recipe_kind(recipe)] = {
                            "task_id": row["task_id"],
                            "configuration_id": row["configuration_id"],
                        }
                except Exception as exc:
                    row.update(status="error", reason=f"{type(exc).__name__}: {exc}")
                    if launched:
                        cleanup_ok = False
                    try:
                        gpu_snapshot(args.device_index, uuid)
                    except Exception:
                        cleanup_ok = False
                finally:
                    append_jsonl(campaign / "results.jsonl", row)
                    append_jsonl(args.session / "results.jsonl", row)
                    print(f"END {job['id']}: {row['status']}", flush=True)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                gpu_snapshot(args.device_index, uuid)
            except Exception as exc:
                cleanup_ok = False
                failure = failure or str(exc)
            proof = {
                "cleanup_verified": cleanup_ok,
                "surviving_processes": [],
                "surviving_gpu_pids": [] if cleanup_ok else None,
                "finished_epoch": time.time(),
                "gpu_uuid": uuid,
                "failure": failure,
            }
            write_json(args.session / "controller-guard.json", proof)
            write_json(campaign / "controller-guard.json", proof)
            write_json(
                args.session / "status.json",
                {
                    "state": "done" if cleanup_ok else "cleanup_unverified",
                    "campaign": args.campaign,
                    "epoch": time.time(),
                    "failure": failure,
                },
            )
            export(args.session, campaign)
    require(cleanup_ok, "GPU cleanup unverified; raw data exported, no further jobs permitted")


def declared_run_config(args, source, runtime):
    return {
        "slot_start": args.slot_start,
        "gpu_stop": args.gpu_stop,
        "allocation_end": args.allocation_end,
        "start_epoch": args.start_epoch,
        "gpu_stop_epoch": args.stop_epoch,
        "allocation_end_epoch": args.allocation_end_epoch,
        "max_vram_gib": args.max_vram_gib,
        "device_index": args.device_index,
        "source_digest": source,
        "expected_source": args.expected_source,
        "runtime": runtime,
        "driver_sha256": file_hash(__file__),
        "plan_sha256": file_hash(args.plan),
        "allow_shared_calibration": args.allow_shared_calibration,
        "allowed_foreign_pid_births": parse_foreign_births(args.allowed_foreign_pid),
        "dry_run": args.dry_run,
    }


def preview(args):
    """Validate CPU-readable inputs and display commands without creating output files."""
    global SHARED_POLICY
    from quant_frontier.device import package_versions
    from quant_frontier.runner import source_digest

    plan = read_json(args.plan)
    jobs = validate_plan(plan)
    SHARED_POLICY = configure_shared(args, jobs)
    source, runtime = source_digest(), package_versions()
    require(source == args.expected_source, "Source digest mismatch in dry run")
    entries = []
    for job in jobs:
        directory = args.session / "campaigns" / args.campaign / "jobs" / job["id"]
        spec_path = directory / "spec.json"
        entry = {
            "job_id": job["id"],
            "stage": job["stage"],
            "worker_command": [
                sys.executable,
                "-m",
                "quant_frontier",
                "_worker",
                "--spec",
                str(spec_path),
                "--output",
                str(directory / "result.json"),
            ],
            "guardian_command_prefix": [
                shutil.which("timeout") or "timeout",
                "--signal=TERM",
                "--kill-after=3",
                "<bounded-seconds>",
                sys.executable,
                str(Path(sys.modules["quant_frontier"].__file__).parent / "profiler_guard.py"),
                "--deadline-epoch",
                "<at-or-before-GPU-stop>",
                "--gpu-uuid",
                "<resolved-only-during-execution>",
                "--",
            ],
        }
        try:
            spec, audit = build_spec(job, plan, args, source, runtime, "DRY-RUN-GPU-UNRESOLVED")
            entry.update(spec=spec, audit=audit, preview_status="staged_inputs_verified")
        except (OSError, ValueError, KeyError) as exc:
            entry.update(
                preview_status="requires_staged_inputs", reason=f"{type(exc).__name__}: {exc}"
            )
        entries.append(entry)
    return {
        "execution_started": False,
        "gpu_queried": False,
        "files_written": False,
        "run_config": declared_run_config(args, source, runtime),
        "jobs": entries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-source", default=DEFAULT_SOURCE)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--lock-root", type=Path)
    parser.add_argument("--slot-start", required=True, help="Timezone-aware ISO timestamp")
    parser.add_argument("--allocation-end", required=True, help="Timezone-aware ISO timestamp")
    parser.add_argument(
        "--gpu-stop", help="Timezone-aware ISO timestamp; default allocation end minus 300 seconds"
    )
    parser.add_argument("--max-vram-gib", type=float, required=True)
    parser.add_argument("--device-index", type=int, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="CPU-only plan/spec/command preview; permits a future slot",
    )
    parser.add_argument("--allow-shared-calibration", action="store_true")
    parser.add_argument(
        "--allowed-foreign-pid", action="append", default=[], metavar="PID:BIRTH_TICKS"
    )
    args = parser.parse_args()
    require(plain_name(args.campaign), "Campaign must be a plain name")
    require(args.device_index >= 0, "Explicit nonnegative device index required")
    args.session = args.session.resolve()
    configure_window(args)
    if args.dry_run:
        print(json.dumps(preview(args), indent=2))
    else:
        run_campaign(args)


if __name__ == "__main__":
    main()
