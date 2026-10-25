"""Profile completed Smol B4 BF16/NF4 points after production campaigns finish.

Run with the exact matched-batch package, for example:
PYTHONPATH=campaign-code/batch-quality/src .venv/bin/python scripts/profile_batch_followup.py
    --session results/slot-20261018-2200 --campaign <finished-campaign>
    --absolute-end-epoch 1792347300
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from quant_frontier.common import append_jsonl, canonical_hash, file_hash, read_json, write_json

EXPECTED_SOURCE = "690b225115704baf78e7f360ebb84335a1157a3ec675c580290d19f06d0e0fc6"
SOURCE_PHASE = "b4-c512-matched-quality"
CASES = ("bf16", "nf4")
WORKLOAD = {"batch_size": 4, "context_length": 512, "new_tokens": 64}
BATCH_PROTOCOL = "fixed_batch_right_padding_explicit_positions_unscored_duplicate_fillers_v2"
MAX_SECONDS = 360
SYSTEMS_ONLY_MAX_SECONDS = 150


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def require_closed(session, *, campaign=False):
    require(
        read_json(session / "status.json").get("state") == "done", f"Controller active: {session}"
    )
    guard = read_json(session / "controller-guard.json")
    require(
        guard.get("cleanup_verified") is True
        and not guard.get("surviving_processes")
        and not guard.get("surviving_gpu_pids"),
        f"Unverified controller cleanup: {session}",
    )
    if campaign:
        exit_record = read_json(session / "campaign-exit.json")
        require(
            exit_record.get("returncode") == 0 and exit_record.get("cleanup_verified") is True,
            "Campaign did not exit cleanly",
        )


def admission(primary, campaign, deadline, now=None):
    now = time.time() if now is None else now
    require(primary != campaign, "Primary session and campaign must differ")
    require(math.isfinite(deadline) and now + 90 < deadline, "At least 90 seconds must remain")
    primary_stop = read_json(primary / "controller-identity.json")["stop_epoch"]
    require(
        math.isfinite(primary_stop) and deadline <= primary_stop,
        "Deadline exceeds allocation cutoff",
    )
    identity = read_json(campaign / "controller-identity.json")
    require(
        Path(identity["primary_session"]).resolve() == primary,
        "Campaign belongs to another primary session",
    )
    require(
        math.isfinite(identity["stop_epoch"]) and identity["stop_epoch"] <= primary_stop,
        "Campaign production cutoff exceeds primary allocation cutoff",
    )
    require_closed(primary)
    require_closed(campaign, campaign=True)


@contextmanager
def ownership(primary, campaign):
    # Keep the same open-file locks in the independent guardian if this parent dies.
    with ExitStack() as stack:
        handles = []
        for path in (
            primary / "controller.lock",
            primary / "diagnostic.lock",
            campaign / "controller.lock",
        ):
            handle = stack.enter_context(path.open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handles.append(handle)
        yield handles


def select(campaign):
    source = campaign / "runs" / SOURCE_PHASE
    run = read_json(source / "run.json")
    execution = run["execution"]
    require(canonical_hash(execution) == run["signature"], "Source run signature mismatch")
    require(execution["source_digest"] == EXPECTED_SOURCE, "Unexpected batched source package")
    selected = {}
    for line in (source / "results.jsonl").read_bytes().splitlines(keepends=True):
        row = json.loads(line)
        cfg = row.get("configuration", {})
        model, recipe = cfg.get("model", {}).get("id"), cfg.get("recipe", {}).get("id")
        if model != "smollm3-3b" or recipe not in CASES:
            continue
        require(recipe not in selected, "Duplicate selected point")
        require(
            row.get("status") == "complete"
            and row.get("energy_isolated") is True
            and len(row["measurements"]) == 10,
            "Completed isolated ten-repeat point required",
        )
        task = row["task_id"]
        require(
            len(task) == 64 and all(c in "0123456789abcdef" for c in task),
            "Invalid task identifier",
        )
        spec_path = source / "jobs" / (task + ".json")
        require(not spec_path.is_symlink(), "Frozen job cannot be a symlink")
        spec = read_json(spec_path)
        require(canonical_hash(cfg) == row["configuration_id"], "Configuration identity mismatch")
        require(
            canonical_hash(
                {
                    "signature": run["signature"],
                    "model_id": model,
                    "recipe": recipe,
                    "workload": WORKLOAD,
                }
            )
            == task
            == spec["task_id"],
            "Task identity mismatch",
        )
        require(
            spec["artifact"] == execution["artifacts"][model]
            and spec["data"] == execution["data"]
            and spec["config"] == execution["config"],
            "Frozen artifact/data/protocol mismatch",
        )
        require(
            spec["artifact"]["spec"]["id"] == model and spec["recipe"] == recipe,
            "Model/recipe mismatch",
        )
        require(
            cfg["workload"] == spec["workload"] == WORKLOAD, "Exact B4/C512/64 workload required"
        )
        require(
            spec["config"]["warmup_requests"] == 2 and spec["config"]["repeats"] == 10,
            "Two warmups and ten repeats required",
        )
        require(
            cfg["quality_protocol"]
            == spec["config"]["quality"] | {"batching_protocol": BATCH_PROTOCOL}
            and spec["config"]["quality"]["batch_size"] == 4,
            "Matched B4 quality protocol required",
        )
        require(cfg["data_sha256"] == spec["data"]["sha256"], "Dataset identity mismatch")
        for key in ("weights_sha256", "tokenizer_sha256", "revision"):
            require(cfg["model"][key] == spec["artifact"][key], "Model artifact identity mismatch")
        require(
            cfg["source_digest"] == spec["source_digest"] == execution["source_digest"],
            "Source digest mismatch",
        )
        require(cfg["runtime"] == execution["packages"], "Source runtime mismatch")
        require(spec["max_vram_gib"] == execution["max_vram_gib"], "VRAM cap mismatch")
        require(
            len(
                {
                    str(v).removeprefix("GPU-").lower()
                    for v in (cfg["device"]["uuid"], spec["gpu_uuid"], execution["device"]["uuid"])
                }
            )
            == 1,
            "GPU identity mismatch",
        )
        require(
            cfg["execution_mode"] == spec["execution_mode"] == "quiet_cached_matched_batch_quality",
            "Quiet matched-batch source required",
        )
        for result in (row["quality"]["ppl"], row["quality"]["arc"]):
            require(
                result.get("actual_forward_batch_sizes")
                and set(result["actual_forward_batch_sizes"]) == {4}
                and all(item["filler_scored_tokens"] == 0 for item in result["forward_batches"]),
                "Actual unpadded-score B4 forward evidence required",
            )
        selected[recipe] = (row, spec_path, line if line.endswith(b"\n") else line + b"\n")
    require(set(selected) == set(CASES), "Both completed Smol B4 BF16/NF4 points are required")
    points = [selected[recipe] for recipe in CASES]
    for metric, field in (("ppl", "token_ids_sha256"), ("arc", "item_ids_sha256")):
        require(
            len({point[0]["quality"][metric][field] for point in points}) == 1,
            "Quality identities differ between recipes",
        )
    return source, run, points


def prepare(primary, campaign):
    source, run, points = select(campaign)
    destination = primary / "diagnostics/batch-followup"
    manifest = {
        "purpose": "diagnostic_profile_only",
        "energy_and_latency_excluded_from_frontier": True,
        "source_campaign": str(campaign),
        "source_phase": SOURCE_PHASE,
        "source_run_sha256": file_hash(source / "run.json"),
        "source_signature": run["signature"],
        "source_digest": EXPECTED_SOURCE,
        "workload": WORKLOAD,
        "gpu_uuid": read_json(points[0][1])["gpu_uuid"],
        "selected_cases": [["smollm3-3b", recipe] for recipe in CASES],
        "points": [
            {
                "task_id": row["task_id"],
                "configuration_id": row["configuration_id"],
                "job_spec_sha256": file_hash(path),
                "source_row_sha256": hashlib.sha256(line).hexdigest(),
            }
            for row, path, line in points
        ],
    }
    raw_rows = b"".join(point[2] for point in points)
    if destination.exists():
        require(not (destination / "nsight").exists(), "Existing captures must remain immutable")
        require(
            read_json(destination / "selection.json") == manifest
            and (destination / "results.jsonl").read_bytes() == raw_rows
            and file_hash(destination / "run.json") == manifest["source_run_sha256"],
            "Prepared selection changed",
        )
        for _row, path, _line in points:
            require(
                file_hash(destination / "jobs" / path.name) == file_hash(path),
                "Prepared job changed",
            )
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".batch-followup-preparing-{os.getpid()}")
        temporary.mkdir()
        try:
            (temporary / "jobs").mkdir()
            for _row, path, _line in points:
                shutil.copy2(path, temporary / "jobs" / path.name)
            shutil.copy2(source / "run.json", temporary / "run.json")
            (temporary / "results.jsonl").write_bytes(raw_rows)
            write_json(temporary / "selection.json", manifest)
            temporary.rename(destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    return destination, manifest


def require_runtime(destination):
    from quant_frontier.device import package_versions
    from quant_frontier.runner import source_digest

    require(
        source_digest() == EXPECTED_SOURCE,
        "Load the exact frozen matched-batch package using PYTHONPATH",
    )
    require(
        package_versions() == read_json(destination / "run.json")["execution"]["packages"],
        "Runtime changed since production",
    )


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


def profile_systems_only(destination, deadline):
    """Collect explicitly scoped Systems evidence without running Compute counters."""
    import quant_frontier.profiling as profiling

    nsys = shutil.which("nsys")
    rows = [json.loads(line) for line in (destination / "results.jsonl").read_text().splitlines()]
    profiles = destination / "nsight"
    require(not profiles.exists(), "Existing captures must remain immutable")
    profiles.mkdir()
    for index, row in enumerate(rows):
        now = time.time()
        row_stop = min(deadline, now + max(0, deadline - now) / (len(rows) - index))
        spec_path = destination / "jobs" / (row["task_id"] + ".json")
        spec = read_json(spec_path)
        out = profiles / row["task_id"]
        out.mkdir()
        private_tmp = out / "tmp"
        private_tmp.mkdir(mode=0o700)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=spec["gpu_uuid"],
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TORCHINDUCTOR_COMPILE_THREADS="1",
            PYTHONUNBUFFERED="1",
            TMPDIR=str(private_tmp),
        )
        record = {
            "task_id": row["task_id"],
            "configuration_id": row["configuration_id"],
            "model": spec["artifact"]["spec"]["id"],
            "recipe": spec["recipe"],
            "purpose": "diagnostic_profile_only",
            "energy_and_latency_excluded_from_frontier": True,
            "method": "systems-only; CUDA/NVTX full request; exact frozen workload",
            "systems_only": True,
            "complete": False,
            "systems_complete": False,
            "ncu": {"returncode": None, "reason": "not_requested_time_budget"},
            "nsys": {
                "returncode": None,
                "reason": "tool_unavailable" if not nsys else "insufficient_systems_budget",
            },
            "nsys_stats": {"returncode": None, "reason": "capture_not_complete"},
            "tools": {
                "nsys": profiling._tool_version(nsys),
                "ncu": {"requested": False, "reason": "not_requested_time_budget"},
            },
            "job_spec_sha256": file_hash(spec_path),
            "workload_source_sha256": file_hash("scripts/nsight_workload.py"),
            "profiling_source_sha256": file_hash(Path(profiling.__file__)),
            "guardian_source_sha256": file_hash(
                Path(profiling.__file__).with_name("profiler_guard.py")
            ),
            "systems_helper_source_sha256": file_hash(__file__),
            "source_digest": spec["source_digest"],
            "gpu_uuid": spec["gpu_uuid"],
            "warmup_requests": spec["config"]["warmup_requests"],
            "warmup_new_tokens": spec["workload"]["new_tokens"],
            "decode_steps_profiled": 63,
            "decode_tokens_profiled": 252,
            "absolute_end_epoch": row_stop,
        }
        try:
            if nsys and row_stop - time.time() >= 50:
                record["nsys"] = profiling._run(
                    [
                        nsys,
                        "profile",
                        "--trace=cuda,nvtx",
                        "--sample=none",
                        "--cpuctxsw=none",
                        "--capture-range=cudaProfilerApi",
                        "--capture-range-end=stop",
                        "--force-overwrite=true",
                        "--output",
                        str(out / "timeline"),
                        sys.executable,
                        "scripts/nsight_workload.py",
                        "--spec",
                        str(spec_path),
                        "--phase=all",
                        "--output",
                        str(out / "timeline-workload.json"),
                    ],
                    out,
                    "nsys",
                    min(40, row_stop - time.time() - 12),
                    env,
                    gpu_uuid=spec["gpu_uuid"],
                    absolute_end_epoch=row_stop,
                )
                native, workload_path = out / "timeline.nsys-rep", out / "timeline-workload.json"
                if (
                    record["nsys"]["returncode"] == 0
                    and native.is_file()
                    and native.stat().st_size
                    and workload_path.is_file()
                ):
                    workload = read_json(workload_path)
                    matched = (
                        workload.get("task_id") == spec["task_id"]
                        and workload.get("recipe") == row["configuration"]["recipe"]
                        and workload.get("workload") == spec["workload"] == WORKLOAD
                        and workload.get("weights_sha256") == spec["artifact"]["weights_sha256"]
                        and workload.get("device") == row["configuration"]["device"]
                        and workload.get("phase") == "all"
                        and workload.get("decode_steps_profiled") == 63
                        and workload.get("decode_tokens_profiled") == 252
                        and workload.get("decode_start_context") == 512
                        and workload.get("energy_and_latency_excluded_from_frontier") is True
                    )
                    record.update(
                        systems_complete=matched,
                        workload_matches_frozen_spec=matched,
                        native_systems_report=native.name,
                        native_systems_report_sha256=file_hash(native),
                        systems_workload_sha256=file_hash(workload_path),
                    )
                    require(
                        matched, "Systems workload differs from the exact frozen B4 specification"
                    )
                    if row_stop - time.time() >= 8:
                        record["nsys_stats"] = profiling._run(
                            [
                                nsys,
                                "stats",
                                "--report=cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum",
                                "--format=csv",
                                "--output",
                                str(out / "timeline-summary"),
                                str(native),
                            ],
                            out,
                            "nsys-stats",
                            min(12, row_stop - time.time()),
                            env,
                            absolute_end_epoch=row_stop,
                        )
                        csv_paths = [
                            out / ("timeline-summary_" + name + ".csv")
                            for name in ("cuda_gpu_kern_sum", "cuda_gpu_mem_time_sum", "nvtx_sum")
                        ]
                        record["systems_stats_complete"] = record["nsys_stats"][
                            "returncode"
                        ] == 0 and all(p.is_file() and p.stat().st_size for p in csv_paths)
                        if record["systems_stats_complete"]:
                            record["systems_csv_sha256"] = {p.name: file_hash(p) for p in csv_paths}
        finally:
            write_json(out / "profile.json", record)
            append_jsonl(profiles / "profiles.jsonl", record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True, help="Finished primary session")
    parser.add_argument(
        "--campaign", type=Path, required=True, help="Finished matched-batch campaign"
    )
    parser.add_argument("--absolute-end-epoch", type=float, required=True)
    parser.add_argument(
        "--prepare-only", action="store_true", help="CPU-only identity validation and copying"
    )
    parser.add_argument(
        "--systems-only",
        action="store_true",
        help="Collect Systems trace/stats only, at most 150 seconds; Compute is explicitly not requested",
    )
    parser.add_argument("--_bounded", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    primary, campaign, deadline = (
        args.session.resolve(),
        args.campaign.resolve(),
        args.absolute_end_epoch,
    )
    if args.prepare_only:
        destination, manifest = prepare(primary, campaign)
        print(json.dumps({"prepared": str(destination), "selection": manifest}, indent=2))
        return
    admission(primary, campaign, deadline)
    if args._bounded:
        destination, manifest = prepare(primary, campaign)
        require_runtime(destination)
        require_idle(manifest["gpu_uuid"])
        if args.systems_only:
            profile_systems_only(destination, deadline)
        else:
            from quant_frontier.profiling import profile_completed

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
                "systems_only": args.systems_only,
            },
        )
        return
    with ownership(primary, campaign) as locks:
        admission(primary, campaign, deadline)
        destination, manifest = prepare(primary, campaign)
        require_runtime(destination)
        require_idle(manifest["gpu_uuid"])
        hard_end = min(
            deadline, time.time() + (SYSTEMS_ONLY_MAX_SECONDS if args.systems_only else MAX_SECONDS)
        )
        import quant_frontier

        guardian = Path(quant_frontier.__file__).parent / "profiler_guard.py"
        command = [
            "timeout",
            "--signal=TERM",
            "--kill-after=3",
            str(hard_end - time.time() - 4),
            sys.executable,
            str(guardian),
            "--status",
            str(destination / "collection-guard.json"),
            "--deadline-epoch",
            str(hard_end - 7),
            "--gpu-uuid",
            manifest["gpu_uuid"],
            "--",
            sys.executable,
            str(Path(__file__).resolve()),
            "--session",
            str(primary),
            "--campaign",
            str(campaign),
            "--absolute-end-epoch",
            str(hard_end - 14),
            "--_bounded",
        ]
        if args.systems_only:
            command.append("--systems-only")
        write_json(
            destination / "launcher.json",
            {
                "command": command,
                "hard_end_epoch": hard_end,
                "source_digest": EXPECTED_SOURCE,
                "python_executable": sys.executable,
                "package_root": str(guardian.parent.resolve()),
                "locks_inherited_by_guardian": [str(h.name) for h in locks],
            },
        )
        with (destination / "collection.log").open("w") as log:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=tuple(h.fileno() for h in locks),
            )
            code = None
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
                guard_path = destination / "collection-guard.json"
                guard = read_json(guard_path) if guard_path.exists() else {}
                clean = (
                    guard.get("cleanup_verified") is True
                    and not guard.get("surviving_processes")
                    and not guard.get("surviving_gpu_pids")
                )
                write_json(
                    destination / "collection-exit.json",
                    {"returncode": code, "cleanup_verified": clean, "finished_epoch": time.time()},
                )
        require_idle(manifest["gpu_uuid"])
        require(
            code == 0 and clean,
            "Profiling child failed or cleanup is unverified; inspect collection.log",
        )


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    main()
