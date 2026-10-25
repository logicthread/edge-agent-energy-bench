"""Export a stopped, dated session under producer locks; never launch GPU work or kill PIDs."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from quant_frontier.common import file_hash, read_json, write_json
from quant_frontier.exporting import bundle_metrics

EXPECTED_PRIMARY_SOURCE = "0c88507817a78c30b0fa768a086ff926431bd78a000e3946cb903850cd8249fe"
WRITERS = (
    "remote_next_session.py",
    "remote_followup.py",
    "profile_precision_followup.py",
    "profile_batch_followup.py",
    "validate_energy_windows.py",
    "nsight_workload.py",
    "profiler_guard.py",
    "quant_frontier",
    "bundle_metrics",
    "nsys",
    "ncu",
)
PID_FIELDS = ("pid", "launcher_pid", "guardian_pid", "target_pid")
DIAGNOSTICS = ("precision-followup", "batch-followup", "energy-window-validation")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def flag(flags, code, path=None, detail=None):
    flags.append({"code": code, "path": str(path) if path else None, "detail": detail})


def load_optional(path, flags):
    if not path.is_file():
        return {}
    try:
        value = read_json(path)
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object")
        return value
    except (OSError, ValueError) as exc:
        flag(flags, "unreadable_metadata", path, str(exc))
        return {}


def campaigns_for(session):
    root = session / "campaigns"
    campaigns = []
    if root.exists():
        require(not root.is_symlink(), "Campaign directory cannot be a symlink")
        for path in sorted(root.iterdir()):
            if path.is_dir():
                require(not path.is_symlink(), "Campaign cannot be a symlink")
                campaigns.append(path)
    return campaigns


@contextmanager
def ownership(session, campaigns):
    # The producer launchers use these same advisory locks through their ZIP stages.
    paths = [session / "controller.lock", session / "diagnostic.lock"]
    paths += [campaign / "controller.lock" for campaign in campaigns]
    with ExitStack() as stack:
        for path in paths:
            handle = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Producer lock is held; export refused: {path}") from exc
        require(campaigns_for(session) == campaigns, "Campaign set changed during lock admission")
        yield [str(path.relative_to(session)) for path in paths]


def validate_session(session):
    match = re.fullmatch(r"slot-(\d{8})-(\d{4})", session.name)
    require(match is not None, "Use a dated slot-YYYYMMDD-HHMM session directory")
    start = datetime.strptime("".join(match.groups()), "%Y%m%d%H%M").replace(
        tzinfo=ZoneInfo("Asia/Kolkata")
    )
    stop = start.replace(hour=23, minute=45).timestamp()
    identity = read_json(session / "controller-identity.json")
    launcher = read_json(session / "launcher.json")
    require(
        identity.get("source_digest") == EXPECTED_PRIMARY_SOURCE, "Unexpected primary source digest"
    )
    require(
        math.isfinite(identity["stop_epoch"]) and abs(identity["stop_epoch"] - stop) < 1,
        "Primary stop must match the dated 23:45 IST cutoff",
    )
    require(
        abs(launcher.get("start_epoch", 0) - start.timestamp()) < 1
        and abs(launcher.get("stop_epoch", 0) - stop) < 1,
        "Launcher interval differs from dated session",
    )
    return {
        "expected_primary_source": EXPECTED_PRIMARY_SOURCE,
        "start_epoch": start.timestamp(),
        "gpu_stop_epoch": stop,
        "gpu_stop_ist": datetime.fromtimestamp(stop, ZoneInfo("Asia/Kolkata")).isoformat(),
    }


def proc_snapshot(proc_root=Path("/proc")):
    """Read Linux PID birth ticks and command lines, without inspecting environments."""
    require(proc_root.is_dir(), "Linux /proc is required to verify stopped writers")
    result = {}
    for root in proc_root.glob("[0-9]*"):
        if not root.is_dir():
            continue
        pid = int(root.name)
        try:
            fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
            result[pid] = {
                "pid": pid,
                "birth": int(fields[19]),
                "state": fields[0],
                "parent": int(fields[1]),
                "command": (root / "cmdline")
                .read_bytes()
                .replace(b"\0", b" ")
                .decode(errors="replace"),
            }
        except FileNotFoundError:
            continue
        except (OSError, ValueError, IndexError) as exc:
            result[pid] = {"pid": pid, "inspection_error": str(exc), "state": "unknown"}
    if proc_root == Path("/proc"):
        require(
            os.getpid() in result and not result[os.getpid()].get("inspection_error"),
            "Cannot read Linux process identities; export refused",
        )
    return result


def metadata_paths(session):
    for path in sorted(session.rglob("*.json")):
        if path.is_symlink() or any(
            part in {"models", "artifacts", ".cache", ".venv"}
            for part in path.relative_to(session).parts
        ):
            continue
        if (
            path.name.endswith("-guard.json")
            or path.name in {"launcher.json", "watchdog.json", "controller-identity.json"}
            or path.name.startswith("detached-launch")
        ):
            yield path


def producer_identity(command, session):
    return session.name in command and any(writer in command for writer in WRITERS)


def writer_evidence(session, table, flags):
    """Known births are authoritative; unrecorded parent ZIP writers use command identity."""
    references, guards, observed = [], [], []
    for path in metadata_paths(session):
        metadata = load_optional(path, flags)
        relative = str(path.relative_to(session))
        owned = metadata.get("owned_processes", {})
        if not isinstance(owned, dict):
            flag(flags, "invalid_owned_processes", relative)
            owned = {}
        for pid, birth in owned.items():
            try:
                references.append((int(pid), int(birth), relative + ":owned_processes"))
            except (TypeError, ValueError):
                flag(flags, "invalid_pid_identity", relative, {"pid": pid, "birth": birth})
        for field in PID_FIELDS:
            if metadata.get(field):
                try:
                    pid = int(metadata[field])
                    birth = owned.get(str(pid))
                    keys = (field + "_start_ticks", field + "_birth")
                    if field == "pid":
                        keys += ("start_ticks", "birth", "starttime")
                    if birth is None:
                        birth = next(
                            (metadata[key] for key in keys if metadata.get(key) is not None),
                            None,
                        )
                    references.append(
                        (pid, int(birth) if birth is not None else None, relative + ":" + field)
                    )
                except (TypeError, ValueError):
                    flag(flags, "invalid_pid_identity", relative, {field: metadata[field]})
        if path.name.endswith("-guard.json"):
            evidence = {
                "path": relative,
                "sha256": file_hash(path),
                **{
                    key: metadata.get(key)
                    for key in (
                        "returncode",
                        "timed_out",
                        "cleanup_verified",
                        "gpu_context_check",
                        "surviving_processes",
                        "surviving_gpu_pids",
                        "finished_epoch",
                    )
                },
            }
            guards.append(evidence)
            if (
                metadata.get("cleanup_verified") is not True
                or metadata.get("surviving_processes")
                or metadata.get("surviving_gpu_pids")
            ):
                flag(flags, "guard_cleanup_unverified", relative, evidence)
            if metadata.get("returncode") not in (0, None) or metadata.get("timed_out"):
                flag(flags, "abnormal_guard_exit", relative, evidence)
    for path in sorted(session.rglob("controller.pid")):
        try:
            references.append((int(path.read_text().strip()), None, str(path.relative_to(session))))
        except (OSError, ValueError) as exc:
            flag(flags, "invalid_pid_file", path.relative_to(session), str(exc))
    live = {}
    for pid, birth, origin in references:
        process = table.get(pid)
        reason = "absent"
        alive = False
        if process and pid != os.getpid():
            if process.get("inspection_error"):
                alive, reason = True, "known_pid_cannot_be_inspected"
            elif process.get("state") == "Z":
                reason = "zombie"
            elif birth is not None:
                alive = process["birth"] == birth
                reason = "owned_birth_alive" if alive else "pid_reused"
            else:
                alive = producer_identity(process.get("command", ""), session)
                reason = "producer_command_alive" if alive else "unrelated_pid_identity"
        observed.append(
            {
                "pid": pid,
                "expected_birth": birth,
                "origin": origin,
                "alive_writer": alive,
                "reason": reason,
            }
        )
        if alive:
            live[pid] = {"pid": pid, "origin": origin, **process}
    # Outer diagnostic launchers can outlive their child guard while deriving summaries/ZIPs.
    for pid, process in table.items():
        if (
            pid != os.getpid()
            and process.get("state") != "Z"
            and producer_identity(process.get("command", ""), session)
        ):
            live[pid] = {"pid": pid, "origin": "live_session_producer_command_scan", **process}
    return {
        "live_writers": list(live.values()),
        "recorded_process_checks": observed,
        "guards": guards,
    }


def gpu_snapshot(index):
    try:
        import pynvml as nv

        nv.nvmlInit()
        try:
            handle = nv.nvmlDeviceGetHandleByIndex(index)
            return {
                "method": "nvml",
                "uuid": nv.nvmlDeviceGetUUID(handle),
                "pids": sorted(
                    item.pid for item in nv.nvmlDeviceGetComputeRunningProcesses(handle)
                ),
            }
        finally:
            nv.nvmlShutdown()
    except Exception as exc:
        return {"method": "unavailable", "pids": None, "error": f"{type(exc).__name__}: {exc}"}


def lifecycle_summary(session, campaigns, flags):
    summaries = []
    for root in [session, *campaigns]:
        label = "primary" if root == session else str(root.relative_to(session))
        status = load_optional(root / "status.json", flags)
        identity = load_optional(root / "controller-identity.json", flags)
        guard = load_optional(root / "controller-guard.json", flags)
        exit_record = load_optional(root / "campaign-exit.json", flags) if root != session else {}
        if status.get("state") != "done":
            flag(flags, "stopped_with_abnormal_controller_state", label, status)
        if not guard or guard.get("cleanup_verified") is not True:
            flag(flags, "missing_or_unverified_controller_guard", label)
        if root != session:
            if (
                not exit_record
                or exit_record.get("returncode") != 0
                or exit_record.get("cleanup_verified") is not True
            ):
                flag(flags, "abnormal_campaign_exit", label, exit_record)
            expected_primary = identity.get("primary_session")
            if expected_primary is None or Path(expected_primary).resolve() != session:
                flag(flags, "campaign_primary_identity_mismatch", label, expected_primary)
        summaries.append(
            {"campaign": label, "status": status, "identity": identity, "exit": exit_record}
        )
    for name in DIAGNOSTICS:
        root = session / "diagnostics" / name
        if not root.is_dir():
            continue
        selection = load_optional(root / "selection.json", flags)
        complete = load_optional(root / "collection-complete.json", flags)
        exit_record = load_optional(root / "collection-exit.json", flags)
        guard = load_optional(root / "collection-guard.json", flags)
        if not guard:
            flag(flags, "diagnostic_prepared_without_collection_guard", root.relative_to(session))
        summaries.append(
            {
                "diagnostic": name,
                "source_digest": selection.get("source_digest"),
                "completion": complete,
                "exit": exit_record,
                "guard_cleanup_verified": guard.get("cleanup_verified"),
            }
        )
    return summaries


def phase_summary(session, campaigns, flags, write_derived):
    phases, combined, source_hashes = [], [], set()
    for root in [session, *campaigns]:
        campaign = "primary" if root == session else str(root.relative_to(session))
        for directory in sorted((root / "runs").glob("*")):
            if not directory.is_dir() or directory.is_symlink():
                continue
            path = directory / "results.jsonl"
            if not path.is_file():
                continue
            run = load_optional(directory / "run.json", flags)
            statuses, hashes, tasks = Counter(), set(), []
            errors = []
            for index, line in enumerate(path.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    require(isinstance(row, dict), "Result row must be an object")
                except ValueError as exc:
                    errors.append({"line": index, "error": str(exc)})
                    continue
                statuses[row.get("status", "missing_status")] += 1
                digest = row.get("configuration", {}).get("source_digest")
                if digest:
                    hashes.add(digest)
                tasks.append(row.get("task_id"))
                combined.append({"campaign": campaign, "result": row})
            execution_hash = run.get("execution", {}).get("source_digest")
            if execution_hash:
                hashes.add(execution_hash)
            source_hashes.update(hashes)
            if root == session and hashes.difference({EXPECTED_PRIMARY_SOURCE}):
                flag(
                    flags,
                    "unexpected_primary_phase_source",
                    path.relative_to(session),
                    sorted(hashes),
                )
            if errors:
                flag(flags, "invalid_raw_result_lines_preserved", path.relative_to(session), errors)
            if len(tasks) != len(set(tasks)):
                flag(flags, "duplicate_task_rows_preserved", path.relative_to(session))
            phases.append(
                {
                    "campaign": campaign,
                    "phase": directory.name,
                    "result_path": str(path.relative_to(session)),
                    "result_sha256": file_hash(path),
                    "run_sha256": file_hash(directory / "run.json")
                    if (directory / "run.json").is_file()
                    else None,
                    "statuses": dict(statuses),
                    "valid_rows": sum(statuses.values()),
                    "invalid_rows": len(errors),
                    "source_digests": sorted(hashes),
                    "job_specs": sum(
                        re.fullmatch(r"[0-9a-f]{64}\.json", p.name) is not None
                        for p in (directory / "jobs").glob("*.json")
                    ),
                    "checkpoints": len(list(directory.rglob("*checkpoint*.json"))),
                }
            )
    derived = None
    if write_derived:
        path = session / "all-measurements.jsonl"
        temporary = path.with_suffix(".jsonl.tmp")
        with temporary.open("w") as handle:
            for row in combined:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        temporary.replace(path)
        derived = {
            "path": path.name,
            "rows": len(combined),
            "sha256": file_hash(path),
            "rule": "Canonical runs/*/results.jsonl only; diagnostic and consolidated copies excluded; original rows wrapped as {campaign,result}.",
        }
    return {
        "phases": phases,
        "canonical_rows": len(combined),
        "statuses": dict(sum((Counter(p["statuses"]) for p in phases), Counter())),
        "source_digests": sorted(source_hashes),
        "checkpoint_files_total": len(list(session.rglob("*checkpoint*.json"))),
        "derived": derived,
    }


def finalize(session, device_index=0, write_derived=False):
    session = session.resolve()
    require(
        session.is_dir() and not session.is_symlink(), "Existing plain session directory required"
    )
    campaigns = campaigns_for(session)
    with ownership(session, campaigns) as locks:
        interval = validate_session(session)
        flags = []
        writers = writer_evidence(session, proc_snapshot(), flags)
        require(
            not writers["live_writers"],
            "Owned/session writer is still alive; export refused: "
            + json.dumps(writers["live_writers"]),
        )
        gpu = gpu_snapshot(device_index)
        if gpu["pids"] is None:
            flag(flags, "gpu_process_check_unavailable", detail=gpu)
        elif gpu["pids"]:
            flag(flags, "foreign_or_residual_gpu_processes_present", detail=gpu)
        lifecycle = lifecycle_summary(session, campaigns, flags)
        phases = phase_summary(session, campaigns, flags, write_derived)
        # Recheck after scanning results to catch an unregistered outer producer still finishing.
        final_writers = writer_evidence(session, proc_snapshot(), [])
        require(
            not final_writers["live_writers"],
            "A writer appeared during export admission; export refused",
        )
        require(campaigns_for(session) == campaigns, "Campaign set changed before export")
        report = {
            "schema_version": 1,
            "purpose": "final_weights_free_raw_export",
            "export_started_epoch": time.time(),
            "exporter_pid": os.getpid(),
            "script_sha256": file_hash(__file__),
            "exporting_source_sha256": file_hash(Path(bundle_metrics.__code__.co_filename)),
            "session": str(session),
            **interval,
            "locks_held_during_bundle": locks,
            "writers_stopped": True,
            "writer_evidence": writers,
            "final_writer_recheck_passed": True,
            "gpu": gpu,
            "lifecycle": lifecycle,
            **phases,
            "flags": flags,
            "abnormal_flags_present": bool(flags),
            "raw_data_modified": False,
            "benchmark_or_profiler_launched": False,
            "notes": "Abnormal exit/cleanup/GPU flags do not suppress raw export after writer liveness and locks pass. This manifest is written before ZIP creation; archive size/hash are in metrics.zip.json.",
        }
        write_json(session / "final-export.json", report)
        output = bundle_metrics(session, session / "metrics.zip")
    return {
        "archive": str(output),
        "sidecar": read_json(str(output) + ".json"),
        "canonical_rows": phases["canonical_rows"],
        "flags": flags,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument(
        "--all-measurements",
        action="store_true",
        help="Write a derived campaign-wrapped JSONL excluding diagnostic copies",
    )
    args = parser.parse_args(argv)
    print(json.dumps(finalize(args.session, args.device_index, args.all_measurements), indent=2))


if __name__ == "__main__":
    main()
