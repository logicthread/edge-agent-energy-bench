"""Wait on CPU for isolated final mixed-policy benchmarking in the Oct23 slot."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--campaign", required=True)
    args = parser.parse_args()
    root, session = args.root.resolve(), args.session.resolve()
    plan = json.loads(args.plan.read_text())
    freeze = json.loads(args.plan.with_suffix(args.plan.suffix + ".freeze.json").read_text())
    expected_plan = freeze["plan_sha256"]
    if hashlib.sha256(args.plan.read_bytes()).hexdigest() != expected_plan:
        raise RuntimeError("Heldout plan differs from its frozen hash")
    if plan.get("plan_role") != "heldout" or any(j["stage"] != "heldout" for j in plan["jobs"]):
        raise RuntimeError("This queue accepts frozen heldout plans only")
    end = datetime.fromisoformat("2026-10-23T23:53:00+05:30").timestamp()
    state = session / f"{args.campaign}-wait.json"
    command = [
        str(root / ".venv/bin/python"),
        "-u",
        str(root / "scripts/run_mixed_precision_study_late.py"),
        "--session",
        str(session),
        "--campaign",
        args.campaign,
        "--plan",
        str(args.plan),
        "--expected-source",
        args.source,
        "--stop-epoch",
        str(end),
        "--max-vram-gib",
        "12",
        "--device-index",
        "0",
    ]
    import pynvml as nv

    def save(status, **details):
        payload = dict(state=status, pid=os.getpid(), epoch=time.time(), command=command, **details)
        temporary = state.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(state)
        print(json.dumps(payload), flush=True)

    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByIndex(0)
        if nv.nvmlDeviceGetUUID(handle) != "GPU-67b11b63-538f-9e6a-ce9b-6ebf327428f0":
            raise RuntimeError("GPU identity changed")
        while time.time() < end - 90:
            processes = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)]
            if processes:
                save("waiting_isolation", blocking_pids=processes)
                time.sleep(min(15, max(0, end - 90 - time.time())))
                continue
            handles = []
            try:
                for name in ["controller.lock", "diagnostic.lock"]:
                    h = (session / name).open("a")
                    handles.append(h)
                    fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                save("waiting_producer")
                time.sleep(2)
                continue
            finally:
                for h in handles:
                    h.close()
            # The driver independently reacquires locks and rechecks isolation.
            if hashlib.sha256(args.plan.read_bytes()).hexdigest() != expected_plan:
                raise RuntimeError("Frozen heldout plan changed while waiting")
            env = dict(
                os.environ,
                PYTHONPATH=str(root / "campaign-code/mixed-precision-20261023-v2/src"),
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
            )
            save("launching_isolated_heldout")
            result = subprocess.run(command, cwd=root, env=env, check=False)
            save("heldout_exited", returncode=result.returncode)
            return
        save("not_started_gpu_not_isolated_before_cutoff")
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    main()
