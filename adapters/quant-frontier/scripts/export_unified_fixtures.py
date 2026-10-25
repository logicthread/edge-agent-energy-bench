"""Export exact CPU token fixtures for cross-backend protocol agreement.

Only local tokenizer assets are read. No model weights, GPU, network or server
access is needed. PPL/ARC128 hashes must reproduce the successful CUDA records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def choice_windows(tokenizer, items, context=512):
    result = []
    for item in items:
        prefix = tokenizer.encode(f"Question: {item['question']}\nAnswer:", add_special_tokens=True)
        for choice in item["choices"]:
            continuation = tokenizer.encode(" " + choice, add_special_tokens=False)
            if not continuation or len(continuation) >= context:
                raise ValueError("ARC choice has no valid bounded continuation")
            preceding = prefix[-(context - len(continuation)) :]
            if not preceding:
                raise ValueError("ARC choice has no preceding context")
            result.append((preceding + continuation, len(preceding)))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-root", type=Path, required=True)
    parser.add_argument(
        "--study-root", type=Path, default=Path("results/studies/2026-10-24-memory-budgets")
    )
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)
    from transformers import AutoTokenizer

    output = args.plan_root / "shared-inputs/token-fixtures"
    if output.exists():
        raise ValueError("Preserve existing fixtures; use a fresh prepared plan")
    items = read(args.plan_root / "shared-inputs/arc-easy-test.json")
    text = (args.plan_root / "shared-inputs/wikitext2-test.txt").read_text()
    catalog = read(args.plan_root / "model-catalog.json")
    computed, policies = [], []
    for model in catalog:
        name = model["model_id"]
        snapshot = (
            "pilot"
            if name in ("falcon3-3b", "smollm3-3b")
            else "gemma-extension"
            if name.startswith("gemma")
            else "native-b1"
        )
        campaign = args.study_root / "raw" / snapshot / "unpacked/campaigns" / (name + "-heldout")
        rows = [json.loads(x) for x in (campaign / "results.jsonl").read_text().splitlines()]
        reference = next(r for r in rows if r["configuration"]["recipe"]["id"] == "bf16")
        spec = read(campaign / "jobs" / reference["study_job_id"] / "spec.json")
        tokenizer = AutoTokenizer.from_pretrained(
            str(args.artifacts / spec["artifact"]["tokenizer_path"]), local_files_only=True
        )
        tokens = tokenizer.encode(text, add_special_tokens=True)[:32768]
        windows = choice_windows(tokenizer, items[:1000])
        first128 = sum(len(item["choices"]) for item in items[:128])
        if (
            len(tokens) != 32768
            or canonical(tokens) != reference["quality"]["ppl"]["token_ids_sha256"]
            or canonical([t for t, _ in windows[:first128]])
            != reference["quality"]["arc"]["choice_token_ids_sha256"]
        ):
            raise ValueError(f"Tokenizer fixtures do not reproduce measured identities: {name}")
        order = list(range(10))
        random.Random(0).shuffle(order)
        fixture = {
            "model_id": name,
            "tokenizer_sha256": model["tokenizer_sha256"],
            "ppl_token_ids": tokens,
            "ppl_token_ids_sha256": canonical(tokens),
            "context_length": 512,
            "scored_targets": 32767,
            "stride": 256,
            "generation_requests": [
                {
                    "repeat": i,
                    "input_token_ids": tokens[
                        (i * 997) % (len(tokens) - 511) : (i * 997) % (len(tokens) - 511) + 512
                    ],
                }
                for i in range(10)
            ],
            "generation_request_order": order,
            "warmup_request_repeat": 0,
            "arc1000_item_ids": [i["id"] for i in items[:1000]],
            "arc1000_item_ids_sha256": canonical([i["id"] for i in items[:1000]]),
            "arc1000_choices": [{"tokens": t, "first_target": n} for t, n in windows],
            "arc1000_choice_token_ids_sha256": canonical([t for t, _ in windows]),
            "arc128_choice_token_ids_sha256": reference["quality"]["arc"][
                "choice_token_ids_sha256"
            ],
            "arc_scoring": "Question: {question}\\nAnswer:; separately encode space-prefixed choice; sum continuation LL; acc_norm=LL/continuation-token-count",
            "allowed_for_policy_selection": False,
        }
        computed.append((name, fixture))
        for row in rows:
            policies.append(
                {
                    "model_id": name,
                    "policy_id": row["configuration"]["recipe"]["policy_id"],
                    "resolved_recipe": row["configuration"]["recipe"],
                    "resolved_kept_linear_modules": row["applied_policy"][
                        "resolved_kept_linear_modules"
                    ],
                    "default_protected_linear_modules": row["applied_policy"][
                        "default_protected_linear_modules"
                    ],
                    "protected_embedding_norm_modules": row["applied_policy"][
                        "protected_embedding_norm_modules"
                    ],
                    "source_applied_policy_hash": row["applied_policy"]["policy_hash"],
                    "selection_frozen_before_heldout": True,
                }
            )
    output.mkdir()
    manifest = []
    for name, fixture in computed:
        path = output / (name + ".json")
        path.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
        manifest.append(
            {
                "path": str(path.relative_to(args.plan_root)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    (args.plan_root / "shared-inputs/policy-catalog.json").write_text(
        json.dumps(policies, indent=2) + "\n"
    )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "models": manifest,
                "ppl_and_arc128_identities_reproduced": True,
                "exporter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "tokenizer_models_verified": len(computed),
                "frozen_policies": len(policies),
                "network_or_GPU_used": False,
                "output": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
