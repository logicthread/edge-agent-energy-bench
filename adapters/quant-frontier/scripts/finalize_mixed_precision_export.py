"""CPU-only raw export after producer locks and Linux process identities are checked."""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from pathlib import Path

from finalize_session_export import campaigns_for, ownership, proc_snapshot

from quant_frontier.common import canonical_hash, file_hash, read_json, write_json
from quant_frontier.exporting import bundle_metrics

SOURCE = "61b9e6c9d66886c8a9a28e80413fe9062d5839dc209855a5837a23e7d60fa540"
WRITER_TAGS = (
    "run_mixed_precision",
    "run_frozen_quality",
    "wait_for_mixed_precision",
    "profiler_guard.py",
    "quant_frontier _worker",
    "quant_frontier\0_worker",
    "mixed_precision_queue",
    "queue_mixed",
    "queue_frozen",
)


def producer_command(command, session):
    return session.name in command and any(tag in command for tag in WRITER_TAGS)


def process_evidence(session, table):
    references, guards, metadata_files = [], [], []
    for path in sorted(session.rglob("*.json")):
        if path.is_symlink() or any(
            p in {"models", "artifacts", ".venv", ".cache"} for p in path.relative_to(session).parts
        ):
            continue
        guard_file = path.name == "guard.json" or path.name.endswith("-guard.json")
        if not (
            guard_file
            or path.name.startswith("detached-")
            or path.name in {"launcher.json", "controller-identity.json", "watchdog.json"}
        ):
            continue
        value = read_json(path)
        origin = path.relative_to(session).as_posix()
        metadata_files.append({"path": origin, "sha256": file_hash(path)})
        owned = value.get("owned_processes", {})
        if isinstance(owned, dict):
            references.extend(
                (int(pid), int(birth), origin + ":owned_processes") for pid, birth in owned.items()
            )
        for key, pid in value.items():
            if (
                not (key == "pid" or key.endswith("_pid"))
                or not isinstance(pid, int)
                or isinstance(pid, bool)
                or pid <= 0
            ):
                continue
            prefix = key.removesuffix("_pid") if key != "pid" else ""
            fields = (
                ["birth_ticks", "start_ticks", "birth", "starttime"]
                if key == "pid"
                else [
                    prefix + "_birth_ticks",
                    prefix + "_start_ticks",
                    key + "_birth",
                    key + "_start_ticks",
                ]
            )
            birth = next(
                (value[k] for k in fields if value.get(k) is not None),
                owned.get(str(pid)) if isinstance(owned, dict) else None,
            )
            references.append((pid, int(birth) if birth is not None else None, origin + ":" + key))
        if guard_file:
            guards.append(
                {
                    "path": origin,
                    "sha256": file_hash(path),
                    **{
                        k: value.get(k)
                        for k in (
                            "returncode",
                            "timed_out",
                            "cleanup_verified",
                            "surviving_processes",
                            "surviving_gpu_pids",
                            "finished_epoch",
                        )
                    },
                }
            )
    checks, live = [], {}
    for pid, birth, origin in references:
        process = table.get(pid)
        active, reason = False, "absent"
        if process and pid != os.getpid():
            if process.get("inspection_error"):
                active, reason = True, "recorded_pid_unreadable"
            elif process.get("state") == "Z":
                reason = "zombie_not_writer"
            elif birth is not None:
                active = birth == process["birth"]
                reason = "owned_birth_alive" if active else "pid_reused_not_owned"
            else:
                active = producer_command(process.get("command", ""), session)
                reason = "producer_command_alive" if active else "unrelated_pid"
        checks.append(
            {
                "pid": pid,
                "expected_birth": birth,
                "origin": origin,
                "alive_writer": active,
                "reason": reason,
            }
        )
        if active:
            live[pid] = process | {"origin": origin}
    for pid, process in table.items():
        if (
            pid != os.getpid()
            and process.get("state") != "Z"
            and producer_command(process.get("command", ""), session)
        ):
            live[pid] = process | {"origin": "session_producer_command_scan"}
    return {
        "live_writers": list(live.values()),
        "recorded_process_checks": checks,
        "guards": guards,
        "metadata_files": metadata_files,
    }


def raw_rows(path):
    if not path.is_file():
        return [], []
    rows, errors = [], []
    for number, line in enumerate(path.read_bytes().splitlines(), 1):
        if not line.strip():
            continue
        try:
            import json

            rows.append(json.loads(line))
        except (ValueError, UnicodeDecodeError) as exc:
            errors.append({"path": str(path), "line": number, "error": str(exc)})
    return rows, errors


def canonical_evidence(session, campaigns):
    root, errors = raw_rows(session / "results.jsonl")
    copies, ledger = [], []
    for campaign in campaigns:
        rows, problem = raw_rows(campaign / "results.jsonl")
        copies.extend(rows)
        errors.extend(problem)
        ledger.append(
            {
                "campaign": campaign.name,
                "rows": len(rows),
                "statuses": dict(Counter(r.get("status", "missing") for r in rows)),
                "results_sha256": file_hash(campaign / "results.jsonl")
                if (campaign / "results.jsonl").is_file()
                else None,
            }
        )
    root_counter = Counter(canonical_hash(row) for row in root)
    campaign_counter = Counter(canonical_hash(row) for row in copies)
    return {
        "root_rows": len(root),
        "campaign_rows": len(copies),
        "canonical_multiset_matches": root_counter == campaign_counter and not errors,
        "rows_missing_from_root": sum((campaign_counter - root_counter).values()),
        "rows_missing_from_campaigns": sum((root_counter - campaign_counter).values()),
        "statuses": dict(Counter(r.get("status", "missing") for r in root)),
        "campaigns": ledger,
        "malformed_raw_lines": errors,
        "raw_data_modified": False,
        "results_sha256": file_hash(session / "results.jsonl")
        if (session / "results.jsonl").is_file()
        else None,
    }


def gpu_observation(index):
    try:
        import pynvml as nv

        nv.nvmlInit()
        try:
            handle = nv.nvmlDeviceGetHandleByIndex(index)
            return {
                "method": "nvml",
                "uuid": nv.nvmlDeviceGetUUID(handle),
                "pids": sorted(p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)),
                "epoch": time.time(),
                "foreign_gpu_does_not_block_raw_export": True,
            }
        finally:
            nv.nvmlShutdown()
    except Exception as exc:
        return {
            "method": "nvml",
            "error": f"{type(exc).__name__}: {exc}",
            "foreign_gpu_does_not_block_raw_export": True,
        }


def finalize(session, expected_source=SOURCE, device_index=0, proc_root=Path("/proc")):
    from quant_frontier.device import package_versions
    from quant_frontier.runner import source_digest

    session = Path(session).resolve()
    if not session.is_dir() or session.is_symlink():
        raise ValueError("Existing real session directory required")
    if source_digest() != expected_source:
        raise ValueError("Expected immutable v2 library source required")
    campaigns = campaigns_for(session)
    with ownership(session, campaigns) as held_locks:
        table = proc_snapshot(proc_root)
        writers = process_evidence(session, table)
        if writers["live_writers"]:
            raise RuntimeError(
                f"Live recorded producer/CPU queue; export refused: {[p['pid'] for p in writers['live_writers']]}"
            )
        canonical = canonical_evidence(session, campaigns)
        flags = []
        if not canonical["canonical_multiset_matches"]:
            flags.append({"code": "canonical_rows_mismatch_or_malformed", "detail": canonical})
        for guard in writers["guards"]:
            if (
                guard.get("cleanup_verified") is not True
                or guard.get("surviving_processes")
                or guard.get("surviving_gpu_pids")
            ):
                flags.append({"code": "guard_cleanup_unverified", "path": guard["path"]})
            if guard.get("timed_out") or guard.get("returncode") not in (0, None):
                flags.append({"code": "abnormal_guard_exit", "path": guard["path"]})
        scripts = Path(__file__).parent
        code = {
            path.name: file_hash(path)
            for path in sorted(scripts.glob("*.py"))
            if path.name.startswith(
                (
                    "run_mixed_precision",
                    "run_frozen_quality",
                    "wait_for_mixed_precision",
                    "finalize_mixed_precision",
                )
            )
        }
        proof = {
            "purpose": "final_weights_free_raw_export",
            "export_started_epoch": time.time(),
            "exporter_pid": os.getpid(),
            "source_digest": expected_source,
            "runtime": package_versions(),
            "code_sha256": code,
            "process_inspection_helper_sha256": file_hash(scripts / "finalize_session_export.py"),
            "locks_held_during_bundle": held_locks,
            "writers_stopped": True,
            "writer_evidence": writers,
            "canonical": canonical,
            "gpu": gpu_observation(device_index),
            "flags": flags,
            "raw_data_modified": False,
            "gpu_work_launched": False,
            "notes": "Failed jobs, foreign GPU activity and stale cleanup flags do not suppress read-only raw export once all owned producers/queues have stopped. Canonical rows are never repaired or rewritten.",
        }
        recheck = process_evidence(session, proc_snapshot(proc_root))
        if recheck["live_writers"]:
            raise RuntimeError("Producer appeared during export admission; refused")
        proof["final_writer_recheck_passed"] = True
        write_json(session / "final-export.json", proof)
        bundle_metrics(session, session / "metrics.zip")
        return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--expected-source", default=SOURCE)
    parser.add_argument("--device-index", type=int, default=0)
    args = parser.parse_args()
    proof = finalize(args.session, args.expected_source, args.device_index)
    print(
        {
            "archive": str(args.session / "metrics.zip"),
            "rows": proof["canonical"]["root_rows"],
            "canonical_matches": proof["canonical"]["canonical_multiset_matches"],
            "flags": len(proof["flags"]),
        }
    )


if __name__ == "__main__":
    main()
