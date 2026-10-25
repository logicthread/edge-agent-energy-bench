"""Wait on CPU for the dated allocation, then run the guarded calibration campaign."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    root, session = args.root.resolve(), args.session.resolve()
    latest = datetime.fromisoformat("2026-10-23T23:28:00+05:30").timestamp()
    calibration_stop = datetime.fromisoformat("2026-10-23T23:30:00+05:30").timestamp()
    source_path = root / "campaign-code/mixed-precision-20261023/src"
    python = str(root / ".venv/bin/python")  # Preserve the virtualenv symlink path.
    command = [python, "-u", str(root / "scripts/run_mixed_precision_study.py"),
               "--session", str(session), "--campaign", "falcon-calibration",
               "--plan", str(session / "policies/falcon-calibration-plan.json"),
               "--expected-source", args.source, "--stop-epoch", str(calibration_stop),
               "--max-vram-gib", "12", "--device-index", "0"]
    import pynvml as nv

    def save(value):
        value = dict(epoch=time.time(), **value)
        temporary = session / "waiting-launch.json.tmp"
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(session / "waiting-launch.json")
        print(json.dumps(value), flush=True)

    identity = {"pid": os.getpid(), "command": command, "latest_start_epoch": latest,
                "calibration_stop_epoch": calibration_stop, "gpu_uuid": "GPU-67b11b63-538f-9e6a-ce9b-6ebf327428f0"}
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByIndex(0)
        if nv.nvmlDeviceGetUUID(handle) != identity["gpu_uuid"]:
            raise RuntimeError("Assigned GPU UUID changed")
        while time.time() < latest:
            processes = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)]
            if processes:
                save(identity | {"state": "waiting_gpu", "blocking_pids": processes})
                time.sleep(min(30, max(0, latest - time.time())))
                continue
            time.sleep(2)
            if nv.nvmlDeviceGetComputeRunningProcesses(handle):
                continue
            env = dict(os.environ, PYTHONPATH=str(source_path), HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
            save(identity | {"state": "launching_guarded_calibration", "blocking_pids": []})
            result = subprocess.run(command, cwd=root, env=env, check=False)
            save(identity | {"state": "calibration_exited", "returncode": result.returncode})
            return
        save(identity | {"state": "not_started_gpu_unavailable_before_admission_deadline"})
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    main()
