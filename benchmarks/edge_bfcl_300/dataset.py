"""Explicit loader for the new benchmark; never falls back to a legacy dataset."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .build import HERE, SETS, load_jsonl


def verify_hashes(directory=HERE):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["study_id"] != "edge-bfcl-300-v1":
        raise ValueError("Wrong benchmark identity")
    for name, expected in {**manifest["files_sha256"], **manifest["build_input_sha256"]}.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen benchmark checksum mismatch: {name}")
    return manifest


def load_split(split, directory=HERE, *, include_answers=False):
    """Load a named split; answer access is explicit and reserved for evaluation."""
    if split not in SETS:
        raise ValueError(f"Unknown split {split}; choose explicitly from {sorted(SETS)}")
    directory = Path(directory)
    verify_hashes(directory)
    records = load_jsonl(directory / f"{split}.jsonl")
    if not include_answers:
        return records
    answers = load_jsonl(directory / "answers" / f"{split}.jsonl")
    if len(records) != len(answers) or any(
        r["task_id"] != a["task_id"] or r["source_id"] != a["source_id"]
        for r, a in zip(records, answers, strict=True)
    ):
        raise ValueError("Prompt/answer alignment mismatch")
    return list(zip(records, answers, strict=True))


def prompt_for_turn(record, turn=0):
    """Expose only the current scripted step and tools available by that step.

    The harness keeps previous messages/tool outputs itself and executes local API
    state separately. IDs, categories, gold, initial state and future user turns
    are never returned to the model. Upstream system instructions are preserved;
    empty-message missing-function steps update the available tools.
    """
    turns = record["item"]["question"]
    if not isinstance(turn, int) or turn < 0 or turn >= len(turns):
        raise ValueError("User turn index outside scenario")
    functions = copy.deepcopy(record.get("functions", record["item"].get("function", [])))
    for index, held in record.get("missed_function_docs", {}).items():
        if int(index) <= turn:
            functions.extend(copy.deepcopy(held))
    return {"messages": copy.deepcopy(turns[turn]), "functions": functions}
