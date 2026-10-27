#!/usr/bin/env python3
"""Verify pinned local snapshots and create clean, hard-linked directories for SCP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_snapshot(source, destination, model):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Source and transfer directories must be disjoint")
    manifest_path = source / "checkpoint-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["repo"] != model["repo"] or manifest["revision"] != model["revision"]:
        raise ValueError("Checkpoint manifest differs from the pinned roster")
    seen = set()
    for entry in manifest["files"]:
        relative = Path(entry["name"])
        if relative.is_absolute() or ".." in relative.parts or entry["name"] in seen:
            raise ValueError("Unsafe or duplicate checkpoint path")
        if any(part.startswith(".") for part in relative.parts):
            raise ValueError("Hidden download state is not a model payload")
        seen.add(entry["name"])
        path = source / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Checkpoint file missing or wrong size: {entry['name']}")
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Checkpoint file hash differs: {entry['name']}")
    if not seen or not any(name.endswith(".safetensors") for name in seen):
        raise ValueError("Checkpoint has no verified weights")
    if destination.exists():
        previous_path = destination / "checkpoint-manifest.json"
        if not previous_path.is_file():
            raise ValueError("Refusing to replace a directory without a checkpoint manifest")
        previous = json.loads(previous_path.read_text())
        if any(previous.get(key) != model[key] for key in ["repo", "revision"]):
            raise ValueError("Existing transfer directory belongs to another checkpoint")
        existing_names = {
            str(path.relative_to(destination)) for path in destination.rglob("*") if path.is_file()
        }
        if existing_names - (seen | {manifest_path.name}):
            raise ValueError("Transfer directory contains additional files; use a new destination")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".preparing")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    try:
        linked, copied = 0, 0
        for entry in manifest["files"]:
            origin, target = source / entry["name"], temporary / entry["name"]
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(origin, target)
                linked += 1
            except OSError:
                shutil.copy2(origin, target)
                if digest(target) != entry["sha256"]:
                    raise ValueError("Copied payload hash differs") from None
                copied += 1
        shutil.copy2(manifest_path, temporary / manifest_path.name)
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {
        "id": model["id"],
        "repo": model["repo"],
        "revision": model["revision"],
        "source": str(source),
        "scp_directory": str(destination),
        "manifest_sha256": digest(manifest_path),
        "payload_files": len(manifest["files"]),
        "payload_bytes": sum(entry["bytes"] for entry in manifest["files"]),
        "weight_bytes": sum(
            entry["bytes"] for entry in manifest["files"] if entry["name"].endswith(".safetensors")
        ),
        "hardlinked_files": linked,
        "copied_files": copied,
        "verification": "all payload sizes and SHA-256 hashes checked",
        "runtime_compatibility": "not established by staging",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args(argv)
    registry = json.loads((ROOT / "configs/agentic-models.json").read_text())
    matches = [model for model in registry["models"] if model["id"] == args.model]
    if len(matches) != 1:
        parser.error("Unknown roster model")
    source = args.source or ROOT / "artifacts/agentic-models" / args.model
    destination = args.destination or ROOT / "artifacts/agentic-transfer/models" / args.model
    result = prepare_snapshot(source, destination, matches[0])
    receipt = ROOT / "artifacts/agentic-transfer/receipts" / (args.model + ".json")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
