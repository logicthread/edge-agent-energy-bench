"""Frozen heldout quality only on a shared GPU; defer immediately when GPU becomes idle."""

from __future__ import annotations

import argparse
import copy
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import run_mixed_precision_study_v2 as common

from quant_frontier.common import append_jsonl, canonical_hash, file_hash, read_json, write_json

STOP_EPOCH = datetime(2026, 10, 23, 23, 40, tzinfo=common.IST).timestamp()
STAGE = "frozen_heldout_quality_only"
SOURCE = "61b9e6c9d66886c8a9a28e80413fe9062d5839dc209855a5837a23e7d60fa540"


def verify_plan(path, receipt_path, expected_hash):
    common.require(file_hash(path) == expected_hash, "Frozen plan SHA256 differs")
    plan, receipt = read_json(path), read_json(receipt_path)
    common.validate_plan(plan)
    common.require(
        receipt["plan_sha256"] == expected_hash
        and receipt.get("heldout_quality_used_for_selection") is False,
        "Freeze receipt is invalid",
    )
    policy_hash = canonical_hash([job["recipe"] for job in plan["jobs"]])
    common.require(policy_hash == receipt["policy_set_sha256"], "Frozen policy set differs")
    common.require(
        all(j["stage"] == "heldout" for j in plan["jobs"]), "Only frozen heldout jobs allowed"
    )
    return plan, policy_hash


def snapshot(index, allowed, history, expected_uuid=None):
    import pynvml as nv

    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByIndex(index)
        uuid = nv.nvmlDeviceGetUUID(handle)
        common.require(expected_uuid is None or uuid == expected_uuid, "GPU UUID changed")
        pids = sorted(p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle))
        memory = nv.nvmlDeviceGetMemoryInfo(handle)
        row = {
            "epoch": time.time(),
            "uuid": uuid,
            "pids": pids,
            "free_bytes": memory.free,
            "used_bytes": memory.used,
            "total_bytes": memory.total,
        }
        try:
            row["pid_births"] = common.validate_foreign_processes(pids, allowed)
        except Exception as exc:
            row["error"] = str(exc)
            append_jsonl(history, row)
            raise
        append_jsonl(history, row)
        return row
    finally:
        nv.nvmlShutdown()


def admission(index, allowed, history, uuid, cap, stop_epoch):
    while time.time() < stop_epoch - 30:
        state = snapshot(index, allowed, history, uuid)
        if not state["pids"]:
            return "defer_to_isolated_benchmark"
        if state["free_bytes"] >= (cap + 1) * 1024**3:
            return "admitted"
        time.sleep(min(2, max(0, stop_epoch - 30 - time.time())))
    return "skipped_budget"


def launch_worker(args, spec_path, output, directory, uuid, seconds, locks):
    import quant_frontier

    timeout = shutil.which("timeout")
    common.require(timeout is not None, "GNU timeout required")
    hard_end = min(time.time() + seconds, args.stop_epoch - 5)
    duration = hard_end - time.time() - 4
    common.require(duration > 10, "Insufficient owned worker deadline reserve")
    guard_path = directory / "guard.json"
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
        str(args.worker_script),
        "--spec",
        str(spec_path),
        "--output",
        str(output),
    ]
    write_json(
        directory / "execution.json",
        {"command": command, "hard_end_epoch": hard_end, "started_epoch": time.time()},
    )
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=uuid,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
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


def verify_result(row, spec, runtime):
    common.require(
        row.get("task_id") == spec["task_id"]
        and row.get("configuration_id") == canonical_hash(row.get("configuration", {})),
        "Result identity mismatch",
    )
    common.require(
        row.get("no_performance_or_energy") is True
        and not row.get("measurements")
        and row.get("energy_isolated") is False,
        "Quality-only output contains performance or energy",
    )
    config = row["configuration"]
    common.require(
        config.get("source_digest") == SOURCE and config.get("runtime") == runtime,
        "Source/runtime mismatch",
    )
    common.require(config.get("evaluation_stage") == STAGE, "Quality-only stage missing")
    common.require(
        row["quality"]["ppl"]["scored_tokens"] == 32767
        and len(row["quality"]["arc"]["items"]) == 128,
        "Heldout quality counts differ",
    )


def run(args):
    from quant_frontier.device import package_versions
    from quant_frontier.runner import source_digest, validate_artifacts

    common.require(
        common.START_EPOCH <= time.time() < args.stop_epoch - 30 and args.stop_epoch <= STOP_EPOCH,
        "Outside the dated quality-only allocation",
    )
    common.require(
        0 < args.max_vram_gib <= 8 and 20 <= args.job_seconds <= 90,
        "Quality-only cap<=8 GiB and job<=90 seconds required",
    )
    common.require(source_digest() == args.expected_source == SOURCE, "Frozen v2 source required")
    allowed = common.parse_foreign_births(args.allowed_foreign_pid)
    common.require(
        allowed == {"4123937": 416923110},
        "Only the explicitly authorized foreign PID birth is allowed",
    )
    plan, policy_hash = verify_plan(args.plan, args.freeze_receipt, args.frozen_plan_sha256)
    runtime, worker_hash = package_versions(), file_hash(args.worker_script)
    campaign = args.session / "campaigns" / args.campaign
    cleanup, failure, uuid, defer, verified = True, None, None, False, set()
    with common.ownership(args.session, args.lock_root) as locks:
        common.require(not campaign.exists(), "Fresh quality campaign name required")
        previous = args.session / "status.json"
        common.require(
            not previous.is_file() or read_json(previous).get("state") == "done",
            "Previous controller cleanup/state not complete",
        )
        campaign.mkdir(parents=True)
        shutil.copy2(args.plan, campaign / "frozen-plan.json")
        shutil.copy2(args.freeze_receipt, campaign / "freeze-receipt.json")
        identity = {
            "pid": os.getpid(),
            "start_epoch": common.START_EPOCH,
            "stop_epoch": args.stop_epoch,
            "source_digest": SOURCE,
            "evaluation_stage": STAGE,
        }
        write_json(args.session / "controller-identity.json", identity)
        write_json(
            args.session / "launcher.json",
            identity
            | {
                "launcher_pid": os.getpid(),
                "frozen_plan_sha256": args.frozen_plan_sha256,
                "quality_script_sha256": worker_hash,
                "parent_script_sha256": file_hash(__file__),
            },
        )
        write_json(args.session / "status.json", {"state": "running", "campaign": args.campaign})
        history = campaign / "gpu-admission.jsonl"
        try:
            uuid = snapshot(args.device_index, allowed, history)["uuid"]
            for index, job in enumerate(plan["jobs"]):
                row = {
                    "study_job_id": job["id"],
                    "campaign": args.campaign,
                    "evaluation_stage": STAGE,
                    "status": "skipped_budget",
                    "no_performance_or_energy": True,
                    "measurements": [],
                    "energy_isolated": False,
                }
                launched = False
                try:
                    if not cleanup:
                        row.update(
                            status="skipped_cleanup",
                            reason="Previous owned worker cleanup unverified",
                        )
                        continue
                    if defer:
                        row.update(
                            status="defer_to_isolated_benchmark",
                            reason="Foreign process absent; reserve GPU for isolated benchmarking",
                        )
                        continue
                    if time.time() >= args.stop_epoch - 30:
                        continue
                    common.require(
                        source_digest() == SOURCE
                        and package_versions() == runtime
                        and file_hash(args.worker_script) == worker_hash,
                        "Source/runtime/quality worker changed",
                    )
                    verify_plan(args.plan, args.freeze_receipt, args.frozen_plan_sha256)
                    state = admission(
                        args.device_index,
                        allowed,
                        history,
                        uuid,
                        args.max_vram_gib,
                        args.stop_epoch,
                    )
                    if state != "admitted":
                        row["status"] = state
                        defer = state == "defer_to_isolated_benchmark"
                        continue
                    spec, audit = common.build_spec(
                        copy.deepcopy(job),
                        plan,
                        SimpleNamespace(artifacts=args.artifacts, max_vram_gib=12),
                        SOURCE,
                        runtime,
                        uuid,
                    )
                    spec.update(
                        evaluation_stage=STAGE,
                        max_vram_gib=args.max_vram_gib,
                        frozen_plan_path=str(args.plan.resolve()),
                        freeze_receipt_path=str(args.freeze_receipt.resolve()),
                        frozen_plan_sha256=args.frozen_plan_sha256,
                        policy_set_sha256=policy_hash,
                        frozen_job_id=job["id"],
                        frozen_policy_index=index,
                        quality_script_sha256=worker_hash,
                        allowed_foreign_pid_births=allowed,
                    )
                    spec["config"].update(repeats=0, warmup_requests=0)
                    spec["task_id"] = canonical_hash(
                        {"spec": spec, "quality_script_sha256": worker_hash}
                    )
                    model = job["model"]
                    if model not in verified:
                        validate_artifacts(
                            Path(spec["artifacts_root"]),
                            {model},
                            deep=True,
                            manifest={"models": {model: spec["artifact"]}, "data": spec["data"]},
                        )
                        verified.add(model)
                    seconds = min(args.job_seconds, args.stop_epoch - time.time() - 10)
                    common.require(seconds >= 20, "Insufficient quality-only worker budget")
                    spec["budget_seconds"] = max(1, seconds - 10)
                    directory = campaign / "jobs" / job["id"]
                    directory.mkdir(parents=True)
                    spec_path, output = directory / "spec.json", directory / "result.json"
                    write_json(spec_path, spec)
                    write_json(directory / "audit.json", audit)
                    row.update(task_id=spec["task_id"], max_vram_gib=args.max_vram_gib)
                    print(f"START frozen quality {job['id']}", flush=True)
                    launched = True
                    guard = launch_worker(args, spec_path, output, directory, uuid, seconds, locks)
                    cleanup = (
                        guard.get("cleanup_verified") is True
                        and not guard.get("surviving_processes")
                        and not guard.get("surviving_gpu_pids")
                    )
                    snapshot(args.device_index, allowed, history, uuid)
                    if output.is_file():
                        row = read_json(output) | {
                            "study_job_id": job["id"],
                            "campaign": args.campaign,
                            "evaluation_stage": STAGE,
                            "max_vram_gib": args.max_vram_gib,
                        }
                    else:
                        row.update(
                            status="timeout" if guard.get("timed_out") else "error",
                            reason="No final worker result; preserve checkpoint/log",
                        )
                    if row.get("status") == "complete":
                        verify_result(row, spec, runtime)
                    if guard.get("timed_out"):
                        row.update(status="timeout", reason="Independent owned worker deadline")
                    if row.get("status") == "defer_to_isolated_benchmark":
                        defer = True
                    if not cleanup:
                        row.update(status="cleanup_unverified", reason="Owned cleanup not verified")
                    row["cleanup_verified"] = cleanup
                except Exception as exc:
                    row.update(status="error", reason=f"{type(exc).__name__}: {exc}")
                    if launched:
                        cleanup = False
                finally:
                    append_jsonl(campaign / "results.jsonl", row)
                    append_jsonl(args.session / "results.jsonl", row)
                    print(f"END {job['id']}: {row['status']}", flush=True)
        except Exception as exc:
            failure = str(exc)
            raise
        finally:
            try:
                snapshot(args.device_index, allowed, history, uuid)
            except Exception as exc:
                cleanup, failure = False, str(exc)
            proof = {
                "cleanup_verified": cleanup,
                "surviving_processes": [],
                "surviving_gpu_pids": [] if cleanup else None,
                "finished_epoch": time.time(),
                "allowed_foreign_pid_births": allowed,
                "foreign_gpu_may_remain": True,
                "failure": failure,
            }
            write_json(args.session / "controller-guard.json", proof)
            write_json(campaign / "controller-guard.json", proof)
            write_json(
                args.session / "status.json",
                {
                    "state": "done" if cleanup else "cleanup_unverified",
                    "campaign": args.campaign,
                    "deferred_to_isolated": defer,
                    "epoch": time.time(),
                    "failure": failure,
                },
            )
            common.export(args.session, campaign)
    common.require(cleanup, "Quality-only owned cleanup unverified; raw data exported")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--campaign", default="frozen-heldout-quality-only")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--freeze-receipt", type=Path)
    parser.add_argument("--frozen-plan-sha256", required=True)
    parser.add_argument("--expected-source", default=SOURCE)
    parser.add_argument(
        "--worker-script", type=Path, default=Path(__file__).with_name("run_frozen_quality_only.py")
    )
    parser.add_argument("--allowed-foreign-pid", action="append", default=[])
    parser.add_argument("--max-vram-gib", type=float, default=8)
    parser.add_argument("--job-seconds", type=float, default=90)
    parser.add_argument("--stop-epoch", type=float, default=STOP_EPOCH)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--lock-root", type=Path)
    args = parser.parse_args()
    common.require(common.plain_name(args.campaign), "Plain campaign name required")
    args.session = args.session.resolve()
    args.freeze_receipt = args.freeze_receipt or Path(str(args.plan) + ".freeze.json")
    run(args)


if __name__ == "__main__":
    main()
