#!/usr/bin/env python3
"""Pipeline completed local checkpoint range parts to the booked server via SCP."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", required=True, type=Path)
    parser.add_argument("--host", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--file-bytes", required=True, type=int)
    parser.add_argument("--part-bytes", type=int, default=64 * 1024**2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--absolute-end", required=True)
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.absolute_end).timestamp()
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ControlPath=" + args.socket, args.host]
    scp = ["scp", "-o", "BatchMode=yes", "-o", "ControlPath=" + args.socket]
    subprocess.run(ssh + ["mkdir -p " + shlex.quote(args.destination)], check=True)
    count = (args.file_bytes + args.part_bytes - 1) // args.part_bytes
    done, pending = set(), {}
    inventory_code = (
        "from pathlib import Path; import json; root=Path(" + repr(args.destination) + "); "
        "print(json.dumps({p.name:p.stat().st_size for p in root.iterdir() if p.is_file() and p.name.isdigit()}))"
    )
    inventory = json.loads(
        subprocess.check_output(
            ssh + ["python3 -c " + shlex.quote(inventory_code)], text=True, timeout=30
        )
    )
    for name, size in inventory.items():
        index = int(name)
        if 0 <= index < count and size == min(
            args.part_bytes, args.file_bytes - index * args.part_bytes
        ):
            done.add(index)
    print(
        json.dumps(
            {
                "status": "resume_inventory",
                "verified_size_complete_parts": len(done),
                "required": count,
            }
        ),
        flush=True,
    )

    def transfer(index):
        source = args.parts / f"{index:05d}"
        destination = args.destination + "/" + source.name
        start = time.monotonic()
        for attempt in range(3):
            if time.time() >= deadline:
                raise TimeoutError("Transfer allocation budget exhausted")
            try:
                remaining = max(1, deadline - time.time())
                subprocess.run(
                    scp + [str(source), args.host + ":" + destination + ".tmp"],
                    check=True,
                    timeout=remaining,
                )
                subprocess.run(
                    ssh
                    + [
                        "mv -- "
                        + shlex.quote(destination + ".tmp")
                        + " "
                        + shlex.quote(destination)
                    ],
                    check=True,
                    timeout=30,
                )
                return {
                    "part": index,
                    "bytes": source.stat().st_size,
                    "seconds": round(time.monotonic() - start, 2),
                }
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                if attempt == 2:
                    raise
        raise RuntimeError("Unexpected transfer state")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while len(done) < count and time.time() < deadline:
            for index in range(count):
                source = args.parts / f"{index:05d}"
                expected = min(args.part_bytes, args.file_bytes - index * args.part_bytes)
                if (
                    index not in done
                    and index not in pending
                    and source.is_file()
                    and source.stat().st_size == expected
                ):
                    pending[index] = pool.submit(transfer, index)
            for index, future in list(pending.items()):
                if future.done():
                    result = future.result()
                    done.add(index)
                    del pending[index]
                    print(
                        json.dumps({**result, "completed_parts": len(done), "total_parts": count}),
                        flush=True,
                    )
            time.sleep(1)
    if len(done) != count:
        raise TimeoutError(f"Only {len(done)} of {count} parts transferred")
    print(json.dumps({"status": "all_parts_transferred", "parts": count}), flush=True)


if __name__ == "__main__":
    main()
