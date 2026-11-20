"""Resume a frozen Mac run despite its volatile runtime startup-log timestamp.

Default is admission check only. --execute is for an explicit operator resume.
The collector and its original lock remain unchanged; a separate receipt records
both observed version outputs and the exact difference accepted by this adapter.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STARTUP_CLOCK = re.compile(r"(?m)^\d+\.\d+\.\d+\.\d+(?= I srv  llama_server: initializing \.\.\.$)")


def comparable_lock(lock):
    candidate = copy.deepcopy(lock)
    candidate["runtime_version"] = STARTUP_CLOCK.sub(
        "<startup-clock>", candidate["runtime_version"]
    )
    return candidate


def require_same_lock(old, observed):
    if comparable_lock(old) != comparable_lock(observed):
        raise ValueError("Resume rejected: change beyond the runtime startup clock")


def main():
    from harness.config_study import runner
    from harness.config_study.records import file_hash, lock_inputs, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    output = args.out.resolve()
    old = json.loads((output / "lock.json").read_text())
    if json.loads((output / "run.json").read_text())["state"] != "paused":
        raise ValueError("Only an operator-paused run can use this adapter")
    config = json.loads(args.config.read_text())
    observed = lock_inputs(config, old["mode"], ())
    require_same_lock(old, observed)
    receipt = output / f"resume_admission_{time.time_ns()}.json"
    write_json(
        receipt,
        {
            "state": "verified",
            "execute_requested": args.execute,
            "original_lock_sha256": file_hash(output / "lock.json"),
            "adapter_sha256": file_hash(Path(__file__)),
            "original_runtime_version": old["runtime_version"],
            "observed_runtime_version": observed["runtime_version"],
            "accepted_difference": "Only timestamp prefix of pinned runtime initialization log",
            "all_other_lock_fields_identical": True,
            "original_lock_unchanged": True,
        },
        exclusive=True,
    )
    print(json.dumps({"admission_receipt": str(receipt), "execute": args.execute}), flush=True)
    if not args.execute:
        return 0
    if runner.PAUSE.exists():
        raise ValueError("PAUSE remains present; explicit operator resume is required")

    def frozen_admission(candidate, mode, only=()):
        # Recheck actual artifacts/environment immediately before the unchanged
        # runner admission. Retain the original identity only after verification.
        actual = lock_inputs(candidate, mode, only)
        require_same_lock(old, actual)
        return copy.deepcopy(old)

    original = runner.lock_inputs
    runner.lock_inputs = frozen_admission
    try:
        return runner.run(
            argparse.Namespace(
                config=str(args.config),
                out=str(output),
                mode=old["mode"],
                task_ids=None,
                resume=True,
            )
        )
    finally:
        runner.lock_inputs = original


if __name__ == "__main__":
    raise SystemExit(main())
