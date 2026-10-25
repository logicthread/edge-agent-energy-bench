"""Build immutable CPU-only development or heldout plans for a mixed-policy pilot."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

DEVELOPMENT_SHA256 = "9b8a5ef4a032075e76fa2b7ff12c4960a2a2dd29137066864daf3f8978d25c18"
EXPECTED_COUNTS = {4, 8, 12, 16}
MODULE = re.compile(r"^(.+\.(?:layers|blocks|h))\.(\d+)$")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def prepare(
    candidates_path,
    base_plan_path,
    stage,
    *,
    evidence_paths=(),
    admission_cap_gib=12,
    development_path=None,
    development_sha256=DEVELOPMENT_SHA256,
    include_eight_block_heuristics=False,
    now=None,
):
    if stage not in ("development", "heldout"):
        raise ValueError("Stage must be development or heldout")
    if not 0 < admission_cap_gib <= 12:
        raise ValueError("Admission must remain within the12GiB self-limit")
    candidates, base = read_json(candidates_path), read_json(base_plan_path)
    if candidates.get("selection_uses_heldout_test") is not False:
        raise ValueError("Candidates must explicitly exclude heldout-test selection")
    if stage == "heldout" and not evidence_paths and not candidates.get("final_selection_frozen"):
        raise ValueError(
            "Heldout plan needs external development/selection evidence or a previously frozen selection receipt"
        )
    model = candidates["model"]
    if model not in base.get("base_specs", {}):
        raise ValueError("Cached base-spec identity is missing for candidate model")
    count = candidates.get("inventory_decoder_blocks")
    if not isinstance(count, int) or isinstance(count, bool) or count < 16:
        raise ValueError("A verified decoder inventory with at least16blocks is required")
    ranked = candidates.get("candidate_policies", [])
    observed_counts, prefixes = set(), set()
    normalized = []
    for candidate in ranked:
        recipe = candidate.get("recipe", {})
        kept = recipe.get("keep_modules")
        if recipe.get("id") != "nf4" or not isinstance(kept, list):
            raise ValueError("Ranked candidates must be NF4 plus BF16-kept block lists")
        if len(set(kept)) != len(kept):
            raise ValueError("A ranked policy repeats block names")
        for block in kept:
            match = MODULE.fullmatch(block)
            if not match or int(match.group(2)) >= count:
                raise ValueError(f"Block is outside the verified inventory: {block}")
            prefixes.add(match.group(1))
        if len(kept) not in EXPECTED_COUNTS:
            raise ValueError("Ranked policies must retain4/8/12/16blocks")
        observed_counts.add(len(kept))
        normalized.append((len(kept), copy.deepcopy(recipe), candidate))
    if observed_counts != EXPECTED_COUNTS or len(prefixes) != 1:
        raise ValueError("Need all four ranked sizes from one canonical decoder prefix")
    prefix = next(iter(prefixes))
    template = next((job for job in base.get("jobs", []) if job.get("model") == model), {})
    workload = copy.deepcopy(
        template.get("workload", {"batch_size": 1, "context_length": 512, "new_tokens": 64})
    )
    if workload.get("batch_size") != 1 or workload.get("context_length") != 512:
        raise ValueError("This bounded follow-up requires the matched B1/C512 workload")
    workload["new_tokens"] = 64
    slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    worker_stage = "calibration" if stage == "development" else "heldout"
    jobs, policy_index, deduplicated = [], {}, []

    def add(recipe, origin):
        kept = sorted(set(recipe.get("keep_modules", [])))
        kind = recipe["id"]
        key = (kind, tuple(kept))
        if key in policy_index:
            policy_index[key]["policy_origins"].append(origin)
            deduplicated.append({"origin": origin, "existing_job_id": policy_index[key]["id"]})
            return
        label = (recipe.get("policy_id") or origin).replace("_", "-")
        label = re.sub(r"[^A-Za-z0-9.-]+", "-", label).strip("-")
        normalized_recipe = {"id": kind, "keep_modules": kept, "policy_id": label}
        job = {
            "id": f"{slug}-{stage}-{label}",
            "model": model,
            "stage": worker_stage,
            "recipe": normalized_recipe,
            "workload": copy.deepcopy(workload),
            "quality": {
                "max_tokens": 4096 if stage == "development" else 32768,
                "stride": 256,
                "arc_limit": 0 if stage == "development" else 128,
                "batch_size": 1,
            },
            "repeats": 0 if stage == "development" else 10,
            "warmup_requests": 0 if stage == "development" else 2,
            "max_vram_gib": admission_cap_gib,
            "budget_seconds": 120 if stage == "development" else 300,
            "policy_origins": [origin],
        }
        if stage == "development":
            job["corpus_split"] = "train"
        policy_index[key] = job
        jobs.append(job)

    add({"id": "bf16", "keep_modules": [], "policy_id": "uniform-bf16"}, "fresh-control-bf16")
    add({"id": "nf4", "keep_modules": [], "policy_id": "uniform-nf4"}, "fresh-control-nf4")
    for size, recipe, _candidate in sorted(
        normalized, key=lambda item: (item[0], item[1].get("policy_id", ""))
    ):
        recipe["policy_id"] = recipe.get("policy_id") or f"ranked-keep-{size}"
        add(recipe, f"training-ranked-{size}")
    if stage == "heldout":
        for size in [4, 8] if include_eight_block_heuristics else [4]:
            for side, indices in (("first", range(size)), ("last", range(count - size, count))):
                add(
                    {
                        "id": "nf4",
                        "keep_modules": [f"{prefix}.{index}" for index in indices],
                        "policy_id": f"heuristic-{side}-{size}",
                    },
                    f"predeclared-{side}-{size}-heuristic",
                )
    evidence = []
    for path in dict.fromkeys([Path(candidates_path), *map(Path, evidence_paths)]):
        if not path.is_file():
            raise ValueError(f"Selection evidence is missing: {path}")
        evidence.append(
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "role": "training-candidate-proposal"
                if path == Path(candidates_path)
                else "external-selection-or-development-evidence",
            }
        )
    plan = {
        "schema_version": 1,
        "name": f"{model}-{stage}-frozen-followup",
        "prepared_utc": now or datetime.now(UTC).isoformat(),
        "plan_role": stage,
        "base_specs": copy.deepcopy(base["base_specs"]),
        "base_plan_provenance": {
            "path": str(Path(base_plan_path).resolve()),
            "sha256": sha256(base_plan_path),
        },
        "selection_evidence": evidence,
        "selection_uses_heldout_test": False,
        "heldout_quality_used_to_modify_policies": False,
        "requires_fresh_controls_within_this_plan": True,
        "development_evidence_attached": bool(evidence_paths),
        "heldout_execution_requires_development_receipt": stage == "heldout",
        "heldout_requires_isolated_gpu": True,
        "shared_train_calibration_requires_explicit_runtime_gate": True,
        "requested_deployment_budget_grid_GiB": [5, 6, 8, 10, 12],
        "actual_admission_cap_GiB": admission_cap_gib,
        "memory_scope_note": "Serving-phase posthoc coverage is separate from loading, evaluator and full-worker peaks; no lower-cap admission is asserted",
        "decoder_inventory": {
            "blocks": count,
            "canonical_prefix": prefix,
            "single_block_probes_observed": candidates.get("single_blocks_observed"),
            "all_blocks_screened": candidates.get("all_blocks_screened"),
        },
        "deduplicated_policies": deduplicated,
        "jobs": jobs,
        "builder_source_sha256": sha256(__file__),
    }
    if stage == "development":
        original = base.get("training_corpus", {}).get("path")
        if development_path is None:
            if not original:
                raise ValueError("Need a development corpus path or base training corpus path")
            development_path = str(PurePosixPath(original).with_name("development-train.txt"))
        if development_sha256 == base.get("training_corpus", {}).get("sha256"):
            raise ValueError("Development corpus must differ from calibration corpus")
        plan["training_corpus"] = {
            "path": str(development_path),
            "sha256": development_sha256,
            "split": "train",
            "partition": "article-heldout-training-development",
        }
    if len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("Policy labels create duplicate job IDs")
    return plan


def write_frozen(plan, output):
    output = Path(output)
    checksum = output.with_suffix(output.suffix + ".sha256")
    freeze = output.with_suffix(output.suffix + ".freeze.json")
    if any(path.exists() for path in (output, checksum, freeze)):
        raise FileExistsError(
            "Refusing to replace an existing plan or freeze record; choose a fresh output path"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()
    with output.open("xb") as handle:
        handle.write(data)
    digest = hashlib.sha256(data).hexdigest()
    checksum.write_text(f"{digest}  {output.name}\n")
    proof = {
        "plan_path": str(output.resolve()),
        "plan_sha256": digest,
        "bytes": len(data),
        "plan_role": plan["plan_role"],
        "prepared_utc": plan["prepared_utc"],
        "heldout_quality_used_for_selection": False,
        "policy_set_sha256": hashlib.sha256(
            json.dumps(
                [job["recipe"] for job in plan["jobs"]], sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest(),
        "fresh_control_order": [job["recipe"]["id"] for job in plan["jobs"][:2]],
        "note": "Freeze precedes any future execution of this plan; execution receipts must verify this exact hash. No job is launched by this builder.",
    }
    freeze.write_text(json.dumps(proof, indent=2) + "\n")
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--base-plan", type=Path, required=True)
    parser.add_argument("--stage", choices=["development", "heldout"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-evidence", type=Path, action="append", default=[])
    parser.add_argument("--admission-cap-gib", type=float, default=12)
    parser.add_argument("--development-path")
    parser.add_argument("--development-sha256", default=DEVELOPMENT_SHA256)
    parser.add_argument("--include-eight-block-heuristics", action="store_true")
    args = parser.parse_args()
    plan = prepare(
        args.candidates,
        args.base_plan,
        args.stage,
        evidence_paths=args.selection_evidence,
        admission_cap_gib=args.admission_cap_gib,
        development_path=args.development_path,
        development_sha256=args.development_sha256,
        include_eight_block_heuristics=args.include_eight_block_heuristics,
    )
    proof = write_frozen(plan, args.output)
    print(json.dumps({"output": str(args.output), "jobs": len(plan["jobs"]), **proof}, indent=2))


if __name__ == "__main__":
    main()
