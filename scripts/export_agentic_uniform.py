#!/usr/bin/env python3
"""Export completed uniform-agent results and source, excluding model/runtime payloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    active = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            argv = (entry / "cmdline").read_bytes().decode().split("\0")
            if "--dataset" in argv and any(
                word.endswith("run_agentic_uniform.py") for word in argv
            ):
                active.append(int(entry.name))
        except (OSError, UnicodeError):
            pass
    if active:
        raise RuntimeError(f"Owned benchmark producers still running: {active}")
    paths = []
    for directory in ["results", "scripts", "tests", "benchmarks"]:
        paths.extend(
            p
            for p in (root / directory).rglob("*")
            if p.is_file()
            and p.suffix in {".json", ".jsonl", ".csv", ".py", ".log", ".md"}
            and "__pycache__" not in p.parts
        )
    paths.extend((root / "models").glob("*-checkpoint-manifest.json"))
    paths.extend((root / "models").glob("*/checkpoint-manifest.json"))
    paths.extend((root / "models").glob("*/READY.json"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError("Archive already exists; use a new final snapshot filename")
    manifest = {
        "created_epoch": time.time(),
        "owned_benchmark_producers_stopped": True,
        "contains_model_weights": False,
        "contains_installed_dependencies": False,
        "files": [],
    }
    with zipfile.ZipFile(
        args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for path in sorted(set(paths)):
            payload = path.read_bytes()
            name = str(path.relative_to(root))
            manifest["files"].append(
                {"path": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            )
            archive.writestr(name, payload)
        archive.writestr("EXPORT_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(args.output) as archive:
        for item in manifest["files"]:
            if hashlib.sha256(archive.read(item["path"])).hexdigest() != item["sha256"]:
                raise RuntimeError("Archive verification failed")
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(
        json.dumps(
            {
                "archive": str(args.output),
                "bytes": args.output.stat().st_size,
                "payload_files": len(manifest["files"]),
                "sha256": digest,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
