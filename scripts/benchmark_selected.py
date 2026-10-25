#!/usr/bin/env python3
"""Preview or execute a selected pilot, within a user-supplied time allowance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "adapters/quant-frontier"
sys.path.insert(0, str(ROOT))
from harness.hardware_adapter import APPLE_MODELS, choose, probe


def cuda_source(model):
    fork = (
        "mixed-precision-b1"
        if model in {"qwen3-4b", "phi4-mini", "granite4-micro"}
        else "mixed-precision"
    )
    return PROJECT / "campaign-code" / fork / "src"


def commands(selection, run_dir, artifacts, seconds):
    """Keep backend-specific environments and measurement implementations explicit."""
    profile = selection["profile"]
    if profile["backend"] == "cuda":
        if profile["memory_budget_gib"] is None:
            raise ValueError(
                "CUDA execution requires an explicitly granted --memory-budget-gib at configure time"
            )
        for model in selection["models"]:
            yield {
                "id": model,
                "cwd": str(PROJECT),
                "env": {
                    "PYTHONPATH": str(cuda_source(model)),
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                },
                "argv": [
                    str(PROJECT / ".venv/bin/python"),
                    "-m",
                    "quant_frontier",
                    "run",
                    "--config",
                    str(run_dir / "benchmark.json"),
                    "--artifacts",
                    str(artifacts),
                    "--models",
                    model,
                    "--run-dir",
                    str(run_dir / model),
                    "--max-vram-gib",
                    str(profile["memory_budget_gib"]),
                    "--device-index",
                    str(profile["device"]["index"]),
                    "--budget-seconds",
                    str(seconds),
                    "--verify-hashes",
                ],
            }
        return
    python = str(
        ROOT / (".venv-mlx/bin/python" if profile["backend"] == "mlx" else ".venv-repro/bin/python")
    )
    for model in selection["models"]:
        short = APPLE_MODELS[model]
        if profile["backend"] == "mlx":
            yield {
                "id": f"{short}-convert",
                "cwd": str(ROOT),
                "env": {},
                "argv": [python, str(ROOT / "repro/mlx_group.py"), "convert", short],
            }
        for recipe in profile["recipes"]:
            quality = (
                [python, str(ROOT / "repro/mlx_group.py"), "quality", short, recipe]
                if profile["backend"] == "mlx"
                else [python, str(ROOT / "repro/quality.py"), short, recipe]
            )
            for phase, argv in [
                ("quality", quality),
                (
                    "energy",
                    [
                        str(ROOT / ".venv-repro/bin/python"),
                        str(ROOT / "repro/run_perf.py"),
                        f"{short}:{recipe}",
                    ],
                ),
            ]:
                yield {
                    "id": f"{short}-{recipe}-{phase}",
                    "cwd": str(ROOT),
                    "env": {
                        "EDGE_BENCH_RUN_DIR": str(run_dir),
                        "HF_HUB_OFFLINE": "1",
                        "TRANSFORMERS_OFFLINE": "1",
                    },
                    "argv": argv,
                }


def run_bounded(job, deadline, log):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Allocation execution budget exhausted")
    with log.open("wb") as output:
        process = subprocess.Popen(
            job["argv"],
            cwd=job["cwd"],
            env={**os.environ, **job["env"]},
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return process.wait(timeout=remaining)
        except BaseException:
            # Signal only this launcher's newly created process group.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            # A child may outlive a shell that already exited on TERM.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--artifacts", type=Path, default=PROJECT / "artifacts")
    parser.add_argument("--budget-seconds", required=True, type=int)
    parser.add_argument("--execute", action="store_true", help="Default only previews commands")
    args = parser.parse_args(argv)
    try:
        if args.budget_seconds < 60:
            raise ValueError(
                "Budget must be at least 60 seconds, excluding a separate export margin"
            )
        selection = json.loads(args.selection.read_text())
        if Path(selection["repository_root"]).resolve() != ROOT:
            raise ValueError("Selection belongs to another checkout; configure again on this host")
        directory = args.run_dir.resolve()
        if directory.exists():
            raise ValueError("Use a new run directory; historical results cannot be overwritten")
        jobs = list(commands(selection, directory, args.artifacts.resolve(), args.budget_seconds))
        if not args.execute:
            print(json.dumps(jobs, indent=2))
            return 0
        profile = selection["profile"]
        current = choose(
            probe(),
            profile["backend"],
            profile.get("device", {}).get("index"),
            profile["memory_budget_gib"],
        )
        if current["id"] != profile["id"] or current.get("device", {}).get("uuid") != profile.get(
            "device", {}
        ).get("uuid"):
            raise ValueError("Hardware changed after configuration; configure a new selection")
        for job in jobs:
            if not Path(job["argv"][0]).is_file():
                raise ValueError(
                    f"Runtime missing: {job['argv'][0]}; run the generated setup instructions"
                )
        if profile["backend"] != "cuda" and not (ROOT / "tools/energy_calib/calib").is_file():
            raise ValueError(
                "Apple energy tracer is not built; run the generated setup instructions"
            )
        directory.mkdir(parents=True)
        (directory / "selection.json").write_bytes(args.selection.read_bytes())
        (directory / "benchmark.json").write_text(
            json.dumps(selection["configuration"], indent=2) + "\n"
        )
        identity = {
            "selection_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
            "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "jobs": jobs,
        }
        (directory / "launch.json").write_text(json.dumps(identity, indent=2) + "\n")
        deadline = time.monotonic() + args.budget_seconds
        for job in jobs:
            try:
                rc = run_bounded(job, deadline, directory / (job["id"] + ".log"))
            except (TimeoutError, subprocess.TimeoutExpired):
                rc = 124
            with (directory / "execution.jsonl").open("a") as output:
                output.write(json.dumps({"job": job["id"], "returncode": rc}) + "\n")
            if rc:
                return rc
    except (ValueError, OSError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
