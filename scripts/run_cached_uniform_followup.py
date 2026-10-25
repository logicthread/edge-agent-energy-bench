#!/usr/bin/env python3
"""Bounded supplementary cached Smol controls after the primary MiniCPM pair exits."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
END = datetime.fromisoformat("2026-10-25T21:49:30+05:30").timestamp()
PYTHON = "/data/cs3406/team05/quant-frontier/.venv/bin/python"
PRIMARY_PID = 2068828


def main():
    while time.time() < END:
        try:
            os.kill(PRIMARY_PID, 0)
        except ProcessLookupError:
            break
        time.sleep(1)
    remaining = END - time.time()
    jobs = (
        [("bf16", 180), ("nf4", 280)]
        if remaining >= 460
        else [("nf4", 280)]
        if remaining >= 280
        else []
    )
    print(
        json.dumps(
            {"remaining_seconds": remaining, "admitted_recipes": [recipe for recipe, _ in jobs]}
        ),
        flush=True,
    )
    for recipe, allowance in jobs:
        if END - time.time() < allowance:
            print(json.dumps({"skipped": recipe, "reason": "insufficient_time"}), flush=True)
            break
        deadline = min(END, time.time() + allowance)
        output = ROOT / "results" / ("smollm3-" + recipe + "-quiet-02")
        command = [
            PYTHON,
            "-u",
            str(ROOT / "scripts/run_agentic_uniform.py"),
            "--dataset",
            str(ROOT / "benchmarks/edge_tasks/tasks-200.json"),
            "--model-dir",
            "/data/cs3406/team05/quant-frontier/artifacts/slot-20261016-1800/models/smollm3-3b",
            "--checkpoint-manifest",
            str(ROOT / "models/smollm3-3b-checkpoint-manifest.json"),
            "--model-repo",
            "HuggingFaceTB/SmolLM3-3B",
            "--model-revision",
            "a07cc9a04f16550a088caea529712d1d335b0ac1",
            "--recipe",
            recipe,
            "--output",
            str(output),
            "--max-vram-gib",
            "12",
            "--absolute-end",
            datetime.fromtimestamp(deadline).astimezone().isoformat(),
            "--max-new-tokens",
            "256",
            "--task-timeout-seconds",
            "60",
            "--execution-mode",
            "quiet",
            "--energy-window-seconds",
            "0.5",
        ]
        with output.with_suffix(".log").open("wb") as log:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            print(
                json.dumps({"launched": recipe, "pid": process.pid, "deadline": deadline}),
                flush=True,
            )
            try:
                rc = process.wait(timeout=max(1, deadline - time.time()))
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
                rc = 124
        print(json.dumps({"finished": recipe, "returncode": rc, "epoch": time.time()}), flush=True)
        if rc:
            break


if __name__ == "__main__":
    main()
