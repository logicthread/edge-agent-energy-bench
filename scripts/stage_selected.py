#!/usr/bin/env python3
"""User-run model/data staging at the imported checkpoint and dataset revisions."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "adapters/quant-frontier"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT / "src"))
from harness.hardware_adapter import APPLE_MODELS


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seed_lock(artifacts, expected):
    artifacts.mkdir(parents=True, exist_ok=True)
    lock = artifacts / "registry.lock.json"
    if lock.exists() and json.loads(lock.read_text()) != json.loads(expected.read_text()):
        raise ValueError("Existing artifact lock differs; use a separate artifact directory")
    if not lock.exists():
        shutil.copy2(expected, lock)


def bridge_apple(artifacts, models, destination):
    """Reference the downloaded files; do not duplicate checkpoints for another runtime."""
    source = json.loads((artifacts / "manifest.json").read_text())
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    for model in models:
        if model not in APPLE_MODELS:
            raise ValueError("Unsupported Apple reproduction model")
        entry = source["models"][model]
        if entry.get("ready") is not True:
            raise ValueError(f"Incomplete staged model: {model}")
        manifest[entry["spec"]["repo"]] = {
            "revision": entry["revision"],
            "dir": str((artifacts / entry["model_path"]).resolve()),
            "files": entry["files"],
        }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    data = destination / "data"
    data.mkdir(exist_ok=True)
    shutil.copy2(artifacts / "data/wikitext2-test.txt", data / "wikitext2_test.txt")
    rows = json.loads((artifacts / "data/arc-easy-test.json").read_text())
    converted = []
    for row in rows:
        labels = [str(i) for i in range(len(row["choices"]))]
        converted.append(
            {
                "id": row["id"],
                "question": row["question"],
                "choices": {"text": row["choices"], "label": labels},
                "answerKey": labels[row["target"]],
            }
        )
    (data / "arc_easy_test.jsonl").write_text("".join(json.dumps(row) + "\n" for row in converted))
    proof = {
        "datasets": source["data"]["datasets"],
        "source_manifest": str((artifacts / "manifest.json").resolve()),
        "files": {
            p.name: file_hash(p)
            for p in data.iterdir()
            if p.name in {"wikitext2_test.txt", "arc_easy_test.jsonl"}
        },
        "note": "Representation bridge only; M4 evaluator retains byte-normalized ARC and its own item ordering.",
    }
    (data / "data_manifest.json").write_text(json.dumps(proof, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--artifacts", type=Path, default=PROJECT / "artifacts")
    args = parser.parse_args(argv)
    try:
        selection = json.loads(Path(args.selection).read_text())
        artifacts = args.artifacts.resolve()
        seed_lock(artifacts, PROJECT / "provenance/registry.lock.json")
        from quant_frontier.staging import stage

        stage(PROJECT / "configs/models.json", artifacts, ",".join(selection["models"]))
        if selection["profile"]["backend"] != "cuda":
            bridge_apple(artifacts, selection["models"], ROOT / "models/repro")
        print(f"Staged and hashed models/data in {artifacts}")
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
