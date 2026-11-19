"""Profile local tokenizers without model weights, network access or chat templates."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from .build import HERE, SETS
from .dataset import load_split, prompt_for_turn


def describe(values):
    ordered = sorted(values)
    position = 0.9 * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return {
        "min": ordered[0],
        "mean": round(statistics.mean(values), 2),
        "median": statistics.median(values),
        "p90": round(ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower]), 2),
        "max": ordered[-1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument(
        "--tokenizer", action="append", required=True, metavar="NAME=TOKENIZER_JSON"
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    import tokenizers

    profiles = {}
    for entry in args.tokenizer:
        name, filename = entry.split("=", 1)
        if name in profiles:
            raise ValueError(f"Repeated tokenizer name: {name}")
        path = Path(filename)
        tokenizer = tokenizers.Tokenizer.from_file(str(path))

        def count(value, encoder=tokenizer):
            return len(encoder.encode(value, add_special_tokens=False).ids)

        rows = []
        for split in SETS:
            for record in load_split(split, args.directory):
                user_text = "\n".join(
                    message["content"]
                    for turn in record["item"]["question"]
                    for message in turn
                    if message["role"] == "user"
                )
                first = json.dumps(prompt_for_turn(record), ensure_ascii=False, sort_keys=True)
                rows.append(
                    {
                        "task_id": record["task_id"],
                        "source_id": record["source_id"],
                        "split": split,
                        "scripted_user_tokens_total": count(user_text),
                        "first_turn_input_tokens": count(first),
                    }
                )
        profiles[name] = {
            "tokenizer_json_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "summary": {
                split: {
                    metric: describe([r[metric] for r in rows if r["split"] == split])
                    for metric in ["scripted_user_tokens_total", "first_turn_input_tokens"]
                }
                for split in SETS
            },
            "tasks": rows,
        }
    output = {
        "dataset_manifest_sha256": hashlib.sha256(
            (args.directory / "manifest.json").read_bytes()
        ).hexdigest(),
        "tokenizers_version": tokenizers.__version__,
        "model_inference": False,
        "scope": "First-step canonical JSON contains current messages (including any upstream system instruction) and available function schemas. User totals concatenate only scripted user text. No runtime system prefix, chat-template, special-token or generated-trajectory overhead. These counts cannot guarantee full-trajectory context fit.",
        "models": profiles,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({name: profile["summary"] for name, profile in profiles.items()}, indent=2))


if __name__ == "__main__":
    main()
