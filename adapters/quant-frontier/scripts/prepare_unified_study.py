"""Prepare a CPU-only shared study package, coverage matrix and bounded GPU queue.

This does not contact a server, load model weights, or schedule execution. Every
recipe is copied from a previously frozen TRAIN-selected policy roster.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import shutil
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PROTOCOL = "unified-20261025-v1"
CORE = ("falcon3-3b", "smollm3-3b")
NATIVE = ("qwen3-4b", "phi4-mini", "granite4-micro")
GEMMA = ("gemma3-1b", "gemma3-1b-qat")
SOURCES = {
    **dict.fromkeys(CORE, "pilot"),
    **dict.fromkeys(GEMMA, "gemma-extension"),
    **dict.fromkeys(NATIVE, "native-b1"),
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def table(path, rows):
    with Path(path).open("w", newline="") as handle:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def inspect_model(study, model):
    session = study / "raw" / SOURCES[model] / "unpacked"
    path = session / "plans" / f"{model}-heldout.json"
    plan = read(path)
    proof = read(str(path) + ".freeze.json")
    if (
        sha(path) != proof["plan_sha256"]
        or plan.get("selection_uses_heldout_test") is not False
        or plan.get("heldout_quality_used_to_modify_policies") is not False
    ):
        raise ValueError(f"Frozen policy provenance differs: {model}")
    config = read(session / "workflow-config.json")
    campaign = session / "campaigns" / f"{model}-heldout"
    rows = [json.loads(x) for x in (campaign / "results.jsonl").read_text().splitlines()]
    by_id = {row["study_job_id"]: row for row in rows}
    durations, artifacts = {}, None
    for job in plan["jobs"]:
        row = by_id[job["id"]]
        if row["status"] != "complete" or row.get("cleanup_verified") is not True:
            raise ValueError(f"Initial policy has no verified measurement: {job['id']}")
        folder = campaign / "jobs" / job["id"]
        guard, spec = read(folder / "guard.json"), read(folder / "spec.json")
        artifacts = spec["artifact"]
        wall = guard["finished_epoch"] - (guard["deadline_epoch"] - 300)
        arc = row["phase_memory"]["arc"]
        arc_s = arc["finished_epoch"] - arc["started_epoch"]
        if not all(math.isfinite(v) and v > 0 for v in (wall, arc_s)):
            raise ValueError("Positive observed timing evidence required")
        phases = row["phase_memory"]
        durations[job["id"]] = {
            "wall_s": wall,
            "arc128_s": arc_s,
            **{
                p + "_s": phases[p]["finished_epoch"] - phases[p]["started_epoch"]
                for p in ("performance", "warmup", "ppl")
            },
        }
    return {
        "plan": plan,
        "source_plan_sha256": sha(path),
        "source_digest": config["source_digest"],
        "library_root": "campaign-code/mixed-precision-b1/src"
        if SOURCES[model] == "native-b1"
        else "campaign-code/mixed-precision/src",
        "durations": durations,
        "artifact": artifacts,
        "data": read(campaign / "jobs" / plan["jobs"][0]["id"] / "spec.json")["data"],
    }


def subset(info, representative):
    jobs = info["plan"]["jobs"]
    if not representative:
        return jobs
    selected = [
        job
        for job in jobs
        if not job["recipe"]["keep_modules"] or "training-ranked-8" in job.get("policy_origins", [])
    ]
    if len(selected) != 3:
        raise ValueError("Need BF16, NF4 and the predeclared ranked-eight policy")
    return selected


def campaign_plan(
    info, model, cohort, round_index, arc_limit, seed, representative, batch=1, context=512
):
    jobs = copy.deepcopy(subset(info, representative))
    controls = [job for job in jobs if not job["recipe"]["keep_modules"]]
    mixed = [job for job in jobs if job["recipe"]["keep_modules"]]
    # Both controls precede every mixed point. Alternate their order across
    # rounds, and randomize mixed order without using heldout quality values.
    if round_index % 2 == 0:
        controls.reverse()
    random.Random(seed).shuffle(mixed)
    jobs = controls + mixed
    for job in jobs:
        job["quality"].update(max_tokens=32768, stride=256, arc_limit=arc_limit, batch_size=batch)
        job["workload"] = {"batch_size": batch, "context_length": context, "new_tokens": 64}
    return {
        "schema_version": 1,
        "name": f"{model}-{cohort}-r{round_index:02d}",
        "unified_protocol_id": PROTOCOL,
        "cohort": cohort,
        "round_index": round_index,
        "order_seed": seed,
        "source_plan_sha256": info["source_plan_sha256"],
        "policy_set_sha256": canonical([job["recipe"] for job in jobs]),
        "selection_uses_heldout_test": False,
        "heldout_quality_used_to_modify_policies": False,
        "base_specs": {model: f"configs/memory-budget-base-specs/{model}.json"},
        "jobs": jobs,
    }


def campaign_seconds(info, jobs, arc_limit, batch=1, context=512):
    # ARC extrapolation is a planning estimate, not a benchmark measurement.
    total = 0
    for job in jobs:
        d = info["durations"][job["id"]]
        cost = d["wall_s"] + d["arc128_s"] * (arc_limit / 128 - 1)
        if batch != 1 or context != 512:
            # Unmeasured scaling assumptions must be replaced by a complete
            # baseline pilot; they never establish batch support or fit.
            perf_factor = {1: 1, 4: 2, 16: 4}[batch] * (1 if context == 512 else 2)
            quality_factor = {1: 1, 4: 1.2, 16: 2}[batch] * (1 if context == 512 else 2)
            cost += (d["performance_s"] + d["warmup_s"]) * (perf_factor - 1)
            cost += (d["ppl_s"] + d["arc128_s"] * arc_limit / 128) * (quality_factor - 1)
        total += cost
    return total


def choose_queue(campaigns, available_seconds):
    used, output = 0.0, []
    for campaign in campaigns:
        row = dict(campaign)
        fits = used + row["admission_estimate_seconds"] <= available_seconds
        row["planned_admission"] = fits
        row["estimated_start_offset_seconds"] = used if fits else None
        if fits:
            used += row["admission_estimate_seconds"]
        output.append(row)
    return output, used


def prepare(args):
    if args.output.exists():
        raise ValueError("Choose a fresh output directory; no existing data is overwritten")
    available = (args.slot_minutes - args.setup_minutes - args.export_minutes) * 60
    if (
        not all(
            math.isfinite(v)
            for v in (available, args.setup_minutes, args.export_minutes, args.safety_multiplier)
        )
        or available <= 0
        or min(args.setup_minutes, args.export_minutes) < 0
        or args.safety_multiplier < 1
    ):
        raise ValueError("Positive GPU budget and safety multiplier>=1 required")
    models = {m: inspect_model(args.study_root, m) for m in (*CORE, *NATIVE, *GEMMA)}
    previous_path = args.study_root / "processed/repeated-summary/policy-variability.csv"
    with previous_path.open() as handle:
        previous = {
            (r["model_id"], r["policy_id"]): int(r["n_performance_acquisitions"])
            for r in csv.DictReader(handle)
        }
    args.output.mkdir(parents=True)
    catalog, coverage, campaigns = [], [], []
    for model, info in models.items():
        artifact = info["artifact"]
        catalog.append(
            {
                "model_id": model,
                "repository": artifact["spec"]["repo"],
                "revision": artifact["revision"],
                "weights_sha256": artifact["weights_sha256"],
                "tokenizer_sha256": artifact["tokenizer_sha256"],
                "source_digest": info["source_digest"],
                "original_policy_plan_sha256": info["source_plan_sha256"],
            }
        )
    tiers = (
        ("A", "bridge128", CORE, (1, 2, 3), 128, False, 1, 512),
        ("A", "focus128", CORE, (4, 5), 128, True, 1, 512),
        ("B", "batch4", CORE, (1, 2, 3), 128, True, 4, 512),
        ("B", "batch16", CORE, (1, 2, 3), 128, True, 16, 512),
        ("C", "accuracy1000", CORE, (1,), 1000, True, 1, 512),
        ("D", "accuracy1000-extra", CORE, (2, 3), 1000, True, 1, 512),
        ("E", "native128", NATIVE, (1, 2, 3), 128, True, 1, 512),
        ("F", "context2048", CORE, (1, 2, 3), 128, True, 1, 2048),
        ("G", "gemma128", GEMMA, (1, 2, 3), 128, True, 1, 512),
    )
    for tier, cohort, roster, rounds, arc_limit, representative, batch, context in tiers:
        for round_index in rounds:
            order = list(roster)
            random.Random(args.seed + round_index).shuffle(order)
            for model in order:
                info = models[model]
                seed = int(canonical([args.seed, cohort, round_index, model])[:8], 16)
                plan = campaign_plan(
                    info,
                    model,
                    cohort,
                    round_index,
                    arc_limit,
                    seed,
                    representative,
                    batch,
                    context,
                )
                name = plan["name"]
                path = args.output / "plans" / (name + ".json")
                save(path, plan)
                raw_seconds = campaign_seconds(info, plan["jobs"], arc_limit, batch, context)
                campaigns.append(
                    {
                        "tier": tier,
                        "campaign": name,
                        "cohort": cohort,
                        "round_index": round_index,
                        "model_id": model,
                        "jobs": len(plan["jobs"]),
                        "arc_limit": arc_limit,
                        "batch_size": batch,
                        "context_length": context,
                        "timing_estimate_basis": "observed_B1_C512_with_ARC_extrapolation"
                        if batch == 1 and context == 512
                        else "unmeasured_scaling_assumptions_requires_GPU_pilot",
                        "plan": str(path.relative_to(args.output)),
                        "plan_sha256": sha(path),
                        "source_digest": info["source_digest"],
                        "library_root": info["library_root"],
                        "observed_extrapolated_seconds": raw_seconds,
                        "admission_estimate_seconds": raw_seconds * args.safety_multiplier + 15,
                    }
                )
        for model in roster:
            for job in subset(models[model], representative):
                policy = job["recipe"]["policy_id"]
                coverage.append(
                    {
                        "tier": tier,
                        "cohort": cohort,
                        "model_id": model,
                        "policy_id": policy,
                        "arc_items": arc_limit,
                        "existing_oct24_acquisitions_arc128": previous[(model, policy)],
                        "planned_new_acquisitions": len(rounds),
                        "batch_size": batch,
                        "context_length": context,
                        "m4_matching_target": len(rounds) if tier in ("A", "B", "C") else None,
                        "m4_raw_received": False,
                        "historical_data_pooled_with_new_cohort": False,
                        "keep_modules": json.dumps(job["recipe"]["keep_modules"]),
                    }
                )
    queue, used = choose_queue(campaigns, available)
    for row in coverage:
        admitted = [
            q
            for q in queue
            if q["cohort"] == row["cohort"]
            and q["model_id"] == row["model_id"]
            and q["planned_admission"]
        ]
        row["admitted_by_initial_time_estimate"] = len(admitted)
    fixture = args.output / "shared-inputs"
    fixture.mkdir()
    data_files = []
    for name in ("wikitext2-test.txt", "arc-easy-test.json"):
        p = args.artifacts / "data" / name
        expected = {
            f["sha256"]
            for info in models.values()
            for f in info["data"]["files"]
            if f["path"] == "data/" + name
        }
        if expected != {sha(p)}:
            raise ValueError("Local data differs from the frozen successful campaigns")
        shutil.copyfile(p, fixture / name)
        data_files.append({"path": "shared-inputs/" + name, "sha256": sha(p)})
    save(args.output / "model-catalog.json", catalog)
    save(
        args.output / "queue.json",
        {
            "protocol_id": PROTOCOL,
            "slot_start": None,
            "gpu_stop": None,
            "allocation_end": None,
            "automatic_execution": False,
            "assumed_slot_minutes": args.slot_minutes,
            "setup_minutes": args.setup_minutes,
            "export_minutes": args.export_minutes,
            "safety_multiplier": args.safety_multiplier,
            "available_gpu_seconds": available,
            "planned_admitted_seconds": used,
            "max_vram_gib_self_limit": 12,
            "administrative_quota_confirmed": False,
            "campaigns": queue,
            "notes": [
                "Estimates extrapolate original per-job wall/ARC timings and include a safety multiplier; they are not guarantees.",
                "Recompute admissions after setup and the first expanded-accuracy baseline; stop at complete campaign boundaries.",
                "ARC1000 is the fixed first1000of2376pinned items; repeats do not create3000independent examples.",
                "No new policy selection or historical TEST-driven reranking is performed.",
                "The shared M4/CUDA bridge still requires teammate raw exports and protocol acceptance.",
            ],
        },
    )
    table(args.output / "coverage.csv", coverage)
    table(args.output / "campaigns.csv", queue)
    save(
        args.output / "input-manifest.json",
        {
            "planner_sha256": sha(__file__),
            "previous_variability_sha256": sha(previous_path),
            "data_files": data_files,
            "policy_plan_hashes": {m: x["source_plan_sha256"] for m, x in models.items()},
            "source_snapshot_note": "Local M4 git snapshot is October15; October19 raw reproduction/mixed-study exports remain requested.",
        },
    )
    return {
        "output": str(args.output),
        "planned_acquisitions": sum(q["jobs"] for q in queue),
        "initially_admitted_acquisitions": sum(q["jobs"] for q in queue if q["planned_admission"]),
        "admitted_estimated_minutes": used / 60,
        "automatic_execution": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study-root", type=Path, default=PROJECT / "results/studies/2026-10-24-memory-budgets"
    )
    parser.add_argument("--artifacts", type=Path, default=PROJECT / "artifacts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slot-minutes", type=float, default=120)
    parser.add_argument("--setup-minutes", type=float, default=5)
    parser.add_argument("--export-minutes", type=float, default=10)
    parser.add_argument("--safety-multiplier", type=float, default=1.3)
    parser.add_argument("--seed", type=int, default=20261025)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args), indent=2))


if __name__ == "__main__":
    main()
