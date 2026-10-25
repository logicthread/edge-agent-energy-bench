"""A Linux profiler guardian; its independent GNU timeout survives its caller."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def process_table():
    table = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            table[int(path.parent.name)] = {
                "parent": int(fields[1]),
                "group": int(fields[2]),
                "birth": int(fields[19]),
                "state": fields[0],
            }
        except (OSError, IndexError, ValueError):
            continue
    return table


def discover_owned(table, owned, guardian_pid, group):
    """Retain PID birth identities; include adopted orphans through the subreaper."""
    ancestors = {guardian_pid}
    parent = table.get(guardian_pid, {}).get("parent", 0)
    while parent and parent not in ancestors:
        ancestors.add(parent)
        parent = table.get(parent, {}).get("parent", 0)
    changed = True
    while changed:
        changed = False
        for pid, item in table.items():
            if pid in ancestors or pid in owned:
                continue
            parent = item["parent"]
            parent_is_owned = (
                parent in owned and parent in table and table[parent]["birth"] == owned[parent]
            )
            if parent == guardian_pid or parent_is_owned or item["group"] == group:
                owned[pid] = item["birth"]
                changed = True


def live_owned(table, owned):
    return [
        pid
        for pid, birth in owned.items()
        if pid in table and table[pid]["birth"] == birth and table[pid]["state"] != "Z"
    ]


def signal_owned(table, owned, sig):
    sent = []
    for pid in live_owned(table, owned):
        try:
            # Check the owned birth identity immediately before signaling.
            current = process_table().get(pid)
            if current and current["birth"] == owned[pid]:
                os.kill(pid, sig)
                sent.append(pid)
        except ProcessLookupError:
            pass
    return sent


def write_status(path, record):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def supervise(command, status_path, deadline_epoch, gpu_uuid=None):
    """Launch in GNU timeout's group, and check owned CUDA contexts before exit."""
    guardian = os.getpid()
    group = os.getpgrp()
    record = {
        "guardian_pid": guardian,
        "process_group_id": group,
        "command": command,
        "deadline_epoch": deadline_epoch,
        "cleanup_verified": False,
        "gpu_context_check": "not_requested" if gpu_uuid is None else "pending",
        "owned_processes": {},
    }
    # Detached descendants are adopted here when their original parent exits.
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0):  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")
        record["linux_child_subreaper"] = True
    except (AttributeError, OSError) as exc:
        record["reason"] = f"Cannot guarantee descendant ownership: {exc}"
        write_status(status_path, record)
        return 125

    nv = handle = None
    if gpu_uuid is not None:
        try:
            import pynvml as nv

            nv.nvmlInit()
            handle = nv.nvmlDeviceGetHandleByUUID(gpu_uuid)
            nv.nvmlDeviceGetComputeRunningProcesses(handle)
        except Exception as exc:
            record["reason"] = f"Cannot verify CUDA process cleanup: {type(exc).__name__}: {exc}"
            write_status(status_path, record)
            return 125  # Do not launch a GPU command when its cleanup cannot be checked.

    cancelled = False

    def request_stop(signum, frame):
        nonlocal cancelled
        cancelled = True
        record["termination_signal"] = signum

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    owned = {}
    target = subprocess.Popen(command)
    record["target_pid"] = target.pid
    cleanup_started = None
    returncode = None
    gpu_owned = []
    try:
        while True:
            table = process_table()
            discover_owned(table, owned, guardian, group)
            returncode = target.poll()
            now = time.time()
            if cancelled or returncode is not None or now >= deadline_epoch:
                if cleanup_started is None:
                    cleanup_started = now
                sig = signal.SIGKILL if now - cleanup_started >= 1 else signal.SIGTERM
                signal_owned(table, owned, sig)
                live = live_owned(process_table(), owned)
                try:
                    gpu = (
                        {item.pid for item in nv.nvmlDeviceGetComputeRunningProcesses(handle)}
                        if handle is not None
                        else set()
                    )
                    gpu_owned = sorted(gpu.intersection(owned))
                    record["unrelated_gpu_pids_not_signaled"] = sorted(gpu.difference(owned))
                    record["gpu_context_check"] = (
                        "verified" if handle is not None else "not_requested"
                    )
                except Exception as exc:
                    record["gpu_context_check"] = f"failed: {type(exc).__name__}: {exc}"
                    break
                if not live and not gpu_owned:
                    record["cleanup_verified"] = True
                    break
                if now >= min(deadline_epoch + 2.5, cleanup_started + 4):
                    record["reason"] = "Owned process or CUDA context survived cleanup grace"
                    break
            time.sleep(0.05)
    finally:
        table = process_table()
        discover_owned(table, owned, guardian, group)
        signal_owned(table, owned, signal.SIGKILL)
        record.update(
            returncode=returncode,
            owned_processes={str(pid): birth for pid, birth in owned.items()},
            surviving_processes=live_owned(process_table(), owned),
            surviving_gpu_pids=gpu_owned,
            finished_epoch=time.time(),
            timed_out=cancelled or time.time() >= deadline_epoch,
        )
        if nv is not None and handle is not None:
            nv.nvmlShutdown()
        write_status(status_path, record)
    if not record["cleanup_verified"]:
        return 125
    return returncode if returncode is not None and returncode >= 0 else 124


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--deadline-epoch", type=float, required=True)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a profiler command is required")
    raise SystemExit(supervise(command, args.status, args.deadline_epoch, args.gpu_uuid))


if __name__ == "__main__":
    main()
