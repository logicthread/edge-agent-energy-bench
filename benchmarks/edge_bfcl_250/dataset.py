"""Explicit loader for the active 250-task version; no legacy fallback."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from benchmarks.edge_bfcl_300.dataset import prompt_for_turn  # noqa: F401

HERE = Path(__file__).resolve().parent
STUDY_ID = "edge-bfcl-250-v1"
SETS = {
    "single_turn_200": 200,
    "multi_turn_50": 50,
    "dev_single_turn_20": 20,
    "dev_multi_turn_20": 20,
}


def verify_hashes(directory=HERE):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["study_id"] != STUDY_ID:
        raise ValueError("Wrong benchmark identity")
    for name, expected in manifest["files_sha256"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen benchmark checksum mismatch: {name}")
    return manifest


def load_split(split, directory=HERE, *, include_answers=False):
    if split not in SETS:
        raise ValueError(f"Unknown split {split}; choose explicitly from {sorted(SETS)}")
    directory = Path(directory)
    verify_hashes(directory)
    records = [json.loads(line) for line in (directory / f"{split}.jsonl").read_text().splitlines()]
    if len(records) != SETS[split]:
        raise ValueError("Wrong physical split size")
    if not include_answers:
        return records
    answers = [
        json.loads(line)
        for line in (directory / "answers" / f"{split}.jsonl").read_text().splitlines()
    ]
    if len(records) != len(answers) or any(
        r["task_id"] != a["task_id"] or r["source_id"] != a["source_id"]
        for r, a in zip(records, answers, strict=True)
    ):
        raise ValueError("Prompt/answer alignment mismatch")
    return list(zip(records, answers, strict=True))
