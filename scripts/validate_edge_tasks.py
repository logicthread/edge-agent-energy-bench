#!/usr/bin/env python3
"""Validate a 20-task preview or the complete balanced 200-task release; no dependencies."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

CATEGORIES = ("formatting", "workspace", "multi_turn", "rejection")
FIELDS = {"task_id", "category", "prompt", "expected"}
ERROR = {"error": "UNSUPPORTED_REQUEST", "tool": None}


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    def reject_constant(value):
        raise ValueError(f"Non-JSON constant: {value}")

    return json.loads(
        Path(path).read_text(), object_pairs_hook=no_duplicate_keys, parse_constant=reject_constant
    )


def validate(rows, size):
    if size not in {20, 200}:
        raise ValueError("Declared release size must be 20 (preview) or 200 (complete)")
    if not isinstance(rows, list) or len(rows) != size:
        raise ValueError(f"Expected a JSON array of exactly {size} tasks")
    ids, prompts, counts = set(), set(), Counter()
    for row in rows:
        if not isinstance(row, dict) or set(row) != FIELDS:
            raise ValueError("Each task must contain exactly task_id, category, prompt, expected")
        category = row["category"]
        if not isinstance(category, str) or category not in CATEGORIES:
            raise ValueError("Unknown category")
        task_id = row["task_id"]
        if not isinstance(task_id, str) or not re.fullmatch(
            category + r"_(0[1-9]|[1-4][0-9]|50)", task_id
        ):
            raise ValueError("Task ID/category mismatch or invalid index")
        if task_id in ids:
            raise ValueError("Duplicate task ID")
        ids.add(task_id)
        prompt = row["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be nonempty text")
        normalized = " ".join(prompt.split()).casefold()
        if normalized in prompts:
            raise ValueError("Duplicate prompt")
        prompts.add(normalized)
        if re.search(r"https?://|\b\S+\.(?:png|jpe?g|webp|gif)\b", prompt, re.IGNORECASE):
            raise ValueError("Prompts must not include live URLs or image paths")
        if not isinstance(row["expected"], (str, dict)):
            raise ValueError("Expected answer must be a string or JSON object")
        if category == "rejection" and row["expected"] != ERROR:
            raise ValueError("Rejection answer must use the standard error object")
        counts[category] += 1
    per_category = size // len(CATEGORIES)
    if any(counts[category] != per_category for category in CATEGORIES):
        raise ValueError("Category counts must be balanced")
    required = {
        f"{category}_{index:02}" for category in CATEGORIES for index in range(1, per_category + 1)
    }
    if ids != required:
        raise ValueError("Task numbering must be consecutive within each category")
    return dict(counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--size", type=int, choices=[20, 200], required=True)
    args = parser.parse_args(argv)
    try:
        counts = validate(read_json(args.dataset), args.size)
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"tasks": args.size, "categories": counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
