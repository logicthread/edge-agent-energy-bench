#!/usr/bin/env python3
"""Wait for one owned acquisition to exit, then launch a bounded serial follow-up."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", required=True, type=int)
    parser.add_argument("--absolute-end", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        parser.error("Missing follow-up command")
    end = datetime.fromisoformat(args.absolute_end).timestamp()
    while time.time() < end:
        try:
            os.kill(args.wait_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(1)
    if end - time.time() < 120:
        print(
            json.dumps({"status": "skipped", "reason": "insufficient_allocation_time"}), flush=True
        )
        return 2
    process = subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL)
    print(json.dumps({"status": "launched", "pid": process.pid, "epoch": time.time()}), flush=True)
    try:
        return process.wait(timeout=max(1, end - time.time()))
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        return 124


if __name__ == "__main__":
    raise SystemExit(main())
