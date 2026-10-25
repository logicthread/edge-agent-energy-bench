"""Portable records, hashing and durable append-only results."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path


class Unsupported(RuntimeError):
    """The requested hardware/model/recipe combination cannot execute."""


class BudgetExpired(RuntimeError):
    """The allocation's execution deadline was reached."""


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def append_jsonl(path, value):
    with Path(path).open("a") as f:
        f.write(json.dumps(value, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    rows = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if index == len(lines) - 1 and not line.endswith(b"\n"):
                break
            raise
    return rows


def repair_jsonl_tail(path):
    """After stopping writers, preserve and remove an interrupted final append."""
    path = Path(path)
    if not path.exists():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    boundary = data.rfind(b"\n") + 1
    try:
        json.loads(data[boundary:])
    except (json.JSONDecodeError, UnicodeDecodeError):
        path.with_suffix(".truncated-tail.txt").write_bytes(data[boundary:])
        with path.open("r+b") as handle:
            handle.truncate(boundary)
    else:
        with path.open("ab") as handle:
            handle.write(b"\n")


def finite_or_none(value):
    return value if value is not None and math.isfinite(value) else None


class Deadline:
    def __init__(self, seconds):
        self.end = time.monotonic() + seconds

    def check(self):
        if time.monotonic() >= self.end:
            raise BudgetExpired("Execution deadline reached")

    @property
    def remaining(self):
        return max(0.0, self.end - time.monotonic())
