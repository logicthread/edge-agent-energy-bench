"""Queue a second isolated benchmark after the first campaign's owned cleanup."""

import argparse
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
    parser.add_argument("--after", required=True)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    end = datetime.fromisoformat("2026-10-23T23:53:00+05:30").timestamp()
    state = args.session / f"{args.campaign}-dependency-wait.json"

    def save(status, **values):
        payload = dict(state=status, epoch=time.time(), pid=os.getpid(), after=args.after, **values)
        temporary = state.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(state)

    while time.time() < end - 90:
        guard = args.session / "campaigns" / args.after / "controller-guard.json"
        if guard.exists() and json.loads(guard.read_text()).get("cleanup_verified") is True:
            command = [
                str(args.root / ".venv/bin/python"),
                "-u",
                str(args.root / "scripts/wait_for_mixed_heldout_late.py"),
                "--root",
                str(args.root),
                "--session",
                str(args.session),
                "--plan",
                str(args.plan),
                "--source",
                args.source,
                "--campaign",
                args.campaign,
            ]
            save("waiting_isolation_after_dependency", command=command)
            result = subprocess.run(command, cwd=args.root, check=False)
            save("dependent_waiter_exited", returncode=result.returncode)
            return
        save("waiting_previous_isolated_campaign")
        time.sleep(min(10, max(0, end - 90 - time.time())))
    save("not_started_previous_isolated_campaign_unavailable_before_cutoff")


if __name__ == "__main__":
    main()
