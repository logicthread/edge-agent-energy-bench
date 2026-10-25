"""Profile a predeclared Falcon BF16/NF4/ranked-eight trio after production exits.

Only diagnostic copies are written. Production rows, specifications and measurement
files remain untouched; all profiled timing/energy is excluded from frontiers.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path

from quant_frontier.common import canonical_hash, file_hash, read_json, write_json

SOURCE = "61b9e6c9d66886c8a9a28e80413fe9062d5839dc209855a5837a23e7d60fa540"
MODEL = "falcon3-3b"
WORKLOAD = {"batch_size": 1, "context_length": 512, "new_tokens": 64}
QUALITY = {
    "max_tokens": 32768,
    "stride": 256,
    "arc_limit": 128,
    "arc_primary": "acc_norm",
    "batch_size": 1,
}
CASES = ("uniform-bf16", "uniform-nf4", "training-ranked-8")
WRITERS = (
    "run_memory_budget_study.py",
    "run_mixed_precision",
    "run_frozen_quality",
    "wait_for_mixed_precision",
    "quant_frontier",
    "profiler_guard.py",
    "nsight_workload.py",
    "profile_mixed_diagnostics.py",
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def instant(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError) as exc:
        raise ValueError("Explicit timezone-aware ISO timestamps required") from exc
    require(
        parsed.tzinfo is not None and parsed.utcoffset() is not None,
        "Explicit timezone-aware ISO timestamps required",
    )
    return parsed.timestamp()


def validate_window(start, stop, end, budget, now=None):
    now = time.time() if now is None else now
    require(all(math.isfinite(x) for x in (start, stop, end, budget)), "Finite limits required")
    require(start < stop < end and end - stop >= 60, "Require start < GPU stop < allocation end")
    require(start <= now < stop - 100, "Outside slot or insufficient diagnostic admission time")
    require(100 <= budget <= 900, "Diagnostic budget must be between100and900seconds")
    return min(now + budget, stop)


def clean_guard(value):
    return (
        value.get("cleanup_verified") is True
        and not value.get("surviving_processes")
        and not value.get("surviving_gpu_pids")
        and not value.get("timed_out")
        and value.get("returncode") in (0, None)
    )


def workflow_finished(root):
    require(root.is_dir() and not root.is_symlink(), f"Real session directory required: {root}")
    state = read_json(root / "workflow-state.json")
    require(state.get("finished_utc"), f"Workflow has not finished: {root}")
    require(read_json(root / "status.json").get("state") == "done", "Controller is not done")
    require(clean_guard(read_json(root / "controller-guard.json")), "Controller cleanup failed")
    return state


def process_table(proc_root=Path("/proc")):
    table = {}
    for path in proc_root.glob("[0-9]*"):
        try:
            fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
            table[int(path.name)] = {
                "birth": int(fields[19]),
                "state": fields[0],
                "parent": int(fields[1]),
                "command": (path / "cmdline")
                .read_bytes()
                .replace(b"\0", b" ")
                .decode(errors="replace"),
            }
        except FileNotFoundError:
            continue
        except (OSError, ValueError, IndexError):
            table[int(path.name)] = {"state": "unknown", "inspection_error": True}
    return table


def assert_no_writers(roots, table=None):
    table = process_table() if table is None else table
    live = set()
    # SSH/shell launchers may include this invocation verbatim in their command.
    # Producer locks still forbid invoking from an active benchmark controller.
    ancestry = {os.getpid()}
    ancestor = table.get(os.getpid(), {}).get("parent")
    while ancestor and ancestor not in ancestry:
        ancestry.add(ancestor)
        ancestor = table.get(ancestor, {}).get("parent")
    for root in roots:
        for path in root.rglob("*.json"):
            if path.is_symlink() or not (
                path.name in {"launcher.json", "controller-identity.json"}
                or path.name.endswith("guard.json")
                or path.name.startswith("detached-")
            ):
                continue
            value = read_json(path)
            owned = value.get("owned_processes", {})
            for pid, birth in owned.items() if isinstance(owned, dict) else ():
                process = table.get(int(pid))
                if process and process.get("state") != "Z" and int(pid) != os.getpid():
                    require(not process.get("inspection_error"), "Cannot inspect recorded process")
                    if process.get("birth") == int(birth):
                        live.add(int(pid))
        for pid, process in table.items():
            command = process.get("command", "")
            if (
                pid not in ancestry
                and process.get("state") != "Z"
                and (str(root) in command or root.name in command)
                and any(tag in command for tag in WRITERS)
            ):
                live.add(pid)
    require(not live, f"Live session producer processes: {sorted(live)}")


@contextmanager
def quiescent(roots):
    roots = sorted(set(Path(root).resolve() for root in roots))
    with ExitStack() as stack:
        for root in roots:
            require(root.is_dir(), f"Missing quiescent session: {root}")
            for name in ("orchestrator.lock", "controller.lock", "diagnostic.lock"):
                handle = stack.enter_context((root / name).open("a"))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ValueError(f"Session producer lock held: {root / name}") from exc
        for root in roots:
            workflow_finished(root)
        assert_no_writers(roots)
        yield roots


def policy_case(job):
    recipe = job.get("recipe", {})
    if not isinstance(recipe, dict):
        return None
    kept = recipe.get("keep_modules", [])
    if not kept and recipe.get("id") in {"bf16", "nf4"}:
        return "uniform-" + recipe["id"]
    if (
        recipe.get("id") == "nf4"
        and len(kept) == len(set(kept)) == 8
        and "training-ranked-8" in job.get("policy_origins", [])
    ):
        return "training-ranked-8"
    return None


def select(source, expected_source, runtime):
    state = workflow_finished(source)
    require(state.get("failure") is None, "Source workflow failed")
    require(
        any(
            m.get("model") == MODEL and m.get("status") == "complete"
            for m in state.get("models", [])
        ),
        "Falcon cycle is not complete",
    )
    campaign = source / "campaigns" / (MODEL + "-heldout")
    plan_path = source / "plans" / (MODEL + "-heldout.json")
    plan, freeze = read_json(plan_path), read_json(plan_path.with_suffix(".json.freeze.json"))
    require(
        file_hash(plan_path) == freeze.get("plan_sha256") == file_hash(campaign / "plan.json"),
        "Frozen heldout plan differs",
    )
    require(
        plan.get("plan_role") == "heldout"
        and plan.get("selection_uses_heldout_test") is False
        and plan.get("heldout_quality_used_to_modify_policies") is False
        and plan.get("development_evidence_attached") is True,
        "Heldout roster lacks frozen TRAIN-development evidence",
    )
    for item in plan.get("selection_evidence", []):
        require(file_hash(item["path"]) == item["sha256"], "Selection evidence differs")
    require(plan.get("selection_evidence"), "Selection evidence is absent")
    raw = [
        (json.loads(line), line)
        for line in (campaign / "results.jsonl").read_bytes().splitlines(keepends=True)
        if line.strip()
    ]
    root_rows = [
        json.loads(line)
        for line in (source / "results.jsonl").read_text().splitlines()
        if line.strip()
    ]
    selected = {}
    for job in plan["jobs"]:
        case = policy_case(job)
        if case is None:
            continue
        require(case not in selected, "Ambiguous predeclared policy")
        matches = [(row, line) for row, line in raw if row.get("study_job_id") == job["id"]]
        require(len(matches) == 1, "Missing or duplicate selected heldout row")
        row, line = matches[0]
        require(sum(r == row for r in root_rows) == 1, "Root/campaign result copies differ")
        folder = campaign / "jobs" / job["id"]
        spec_path = folder / "spec.json"
        spec, audit = read_json(spec_path), read_json(folder / "audit.json")
        config = row.get("configuration", {})
        require(
            row.get("status") == "complete"
            and row.get("cleanup_verified") is True
            and clean_guard(read_json(folder / "guard.json")),
            "Selected benchmark/cleanup incomplete",
        )
        require(
            row.get("task_id") == spec.get("task_id")
            and row.get("configuration_id") == canonical_hash(config),
            "Benchmark identity differs",
        )
        require(
            audit.get("job") == job
            and audit.get("runtime") == runtime
            and config.get("runtime") == runtime,
            "Frozen job/runtime identity differs",
        )
        require(
            config.get("source_digest")
            == spec.get("source_digest")
            == audit.get("source_digest")
            == expected_source,
            "Source digest differs",
        )
        require(
            spec.get("evaluation_stage") == row.get("evaluation_stage") == "heldout"
            and spec.get("corpus_split") == "test",
            "Only frozen heldout rows may be profiled",
        )
        require(
            config.get("workload") == spec.get("workload") == WORKLOAD
            and all(config.get("quality_protocol", {}).get(k) == v for k, v in QUALITY.items())
            and spec["config"]["quality"] == QUALITY,
            "Workload/quality protocol differs",
        )
        require(
            spec["config"]["repeats"] == 10
            and spec["config"]["warmup_requests"] == 2
            and len(row.get("measurements", [])) == 10,
            "Ten repeats/two warmups required",
        )
        require(
            row.get("energy_isolated") is True
            and row.get("energy_probe", {}).get("available") is True
            and all(m.get("total_energy", {}).get("valid") is True for m in row["measurements"]),
            "Isolated valid production energy required",
        )
        require(
            row.get("quality_batch_verified") is True
            and row["quality"]["ppl"]["scored_tokens"] == 32767
            and len(row["quality"]["arc"]["items"]) == 128,
            "Quality evidence differs",
        )
        require(
            spec["artifact"]["spec"]["id"] == config.get("model", {}).get("id") == MODEL,
            "Wrong model",
        )
        require(
            str(config.get("device", {}).get("uuid")).removeprefix("GPU-").lower()
            == str(spec.get("gpu_uuid")).removeprefix("GPU-").lower(),
            "Recorded GPU identity differs",
        )
        for key in ("revision", "weights_sha256", "tokenizer_sha256"):
            require(config["model"].get(key) == spec["artifact"][key], f"Model {key} differs")
        recipe, applied = config.get("recipe", {}), row.get("applied_policy", {})
        require(
            spec["recipe"] == job["recipe"]
            and recipe.get("id") == job["recipe"]["id"]
            and recipe.get("policy_id") == job["recipe"]["policy_id"]
            and recipe.get("keep_modules") == sorted(job["recipe"]["keep_modules"]),
            "Exact mixed policy differs",
        )
        require(
            applied.get("verified") is True
            and applied.get("policy_id") == recipe["policy_id"]
            and applied.get("requested_keep_modules") == recipe["keep_modules"],
            "Applied policy is unverified",
        )
        proof = dict(applied)
        policy_hash = proof.pop("policy_hash", None)
        require(
            policy_hash == canonical_hash({"recipe": recipe, "applied": proof}),
            "Policy audit hash differs",
        )
        require(
            config.get("corpus", {}).get("sha256") == spec["corpus_sha256"]
            and config["corpus"].get("split") == "test",
            "TEST corpus differs",
        )
        require(
            instant(freeze["prepared_utc"]) <= spec_path.stat().st_mtime,
            "Roster freeze does not precede writing the executed specification",
        )
        selected[case] = {
            "row": row,
            "line": line if line.endswith(b"\n") else line + b"\n",
            "spec": spec,
            "spec_path": spec_path,
            "case": case,
        }
    require(set(selected) == set(CASES), "Need exactly the three predeclared Falcon cases")
    points = [selected[case] for case in CASES]
    require(len({p["spec"]["gpu_uuid"] for p in points}) == 1, "GPU identities differ")
    require(
        len({canonical_hash(p["spec"]["artifact"]) for p in points}) == 1,
        "Selected checkpoint artifacts differ",
    )
    require(
        len({p["row"]["quality"]["ppl"]["token_ids_sha256"] for p in points}) == 1
        and len({p["row"]["quality"]["arc"]["item_ids_sha256"] for p in points}) == 1,
        "Matched quality identities differ",
    )
    pair = points[2]["row"].get("paired_baselines", {})
    for point, kind in zip(points[:2], ("bf16", "nf4"), strict=True):
        require(
            pair.get(kind)
            == {
                "task_id": point["row"]["task_id"],
                "configuration_id": point["row"]["configuration_id"],
            },
            "Mixed point is not paired to the selected fresh controls",
        )
    return points


def stage(output, points, source, roots, expected_source, runtime, window):
    require(not output.exists(), "Use a new diagnostic output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}-preparing-{os.getpid()}")
    require(not temporary.exists(), "Temporary diagnostic directory already exists")
    temporary.mkdir()
    try:
        (temporary / "jobs").mkdir()
        for point in points:
            task = point["row"]["task_id"]
            require(re.fullmatch(r"[0-9a-f]{64}", task), "Invalid task identifier")
            shutil.copyfile(point["spec_path"], temporary / "jobs" / (task + ".json"))
        (temporary / "results.jsonl").write_bytes(b"".join(p["line"] for p in points))
        manifest = {
            "purpose": "diagnostic_profile_only",
            "energy_and_latency_excluded_from_frontier": True,
            "selection_rule": "Predeclared Falcon uniformBF16/uniformNF4/training-ranked-eight; no TEST metric selection",
            "source_session": str(source),
            "quiescent_sessions": list(map(str, roots)),
            "source_digest": expected_source,
            "runtime": runtime,
            "window": window,
            "collector_sha256": file_hash(__file__),
            "points": [
                {
                    "case": p["case"],
                    "task_id": p["row"]["task_id"],
                    "configuration_id": p["row"]["configuration_id"],
                    "source_spec": str(p["spec_path"]),
                    "job_spec_sha256": file_hash(p["spec_path"]),
                    "source_row_sha256": hashlib.sha256(p["line"]).hexdigest(),
                    "policy_id": p["spec"]["recipe"]["policy_id"],
                    "keep_modules": p["spec"]["recipe"]["keep_modules"],
                    "applied_policy_hash": p["row"]["applied_policy"]["policy_hash"],
                }
                for p in points
            ],
        }
        write_json(temporary / "selection.json", manifest)
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return manifest


def require_idle(index, expected_uuid):
    import pynvml as nv

    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByIndex(index)
        require(nv.nvmlDeviceGetUUID(handle) == expected_uuid, "Assigned device UUID differs")
        require(not nv.nvmlDeviceGetComputeRunningProcesses(handle), "Assigned GPU is not idle")
    finally:
        nv.nvmlShutdown()


def validate_profile_cleanup(output):
    guards = list(output.glob("nsight/*/*-guard.json"))
    require(
        guards and all(clean_guard(read_json(path)) for path in guards),
        "Profiler cleanup incomplete",
    )
    return [{"path": str(p.relative_to(output)), "sha256": file_hash(p)} for p in guards]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-session", type=Path, required=True)
    parser.add_argument("--quiescent-session", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slot-start", required=True)
    parser.add_argument("--gpu-stop", required=True)
    parser.add_argument("--allocation-end", required=True)
    parser.add_argument("--budget-seconds", type=float, default=540)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--expected-source", default=SOURCE)
    args = parser.parse_args(argv)
    require(args.device_index >= 0, "Nonnegative physical device index required")
    start, stop, end = map(instant, (args.slot_start, args.gpu_stop, args.allocation_end))
    deadline = validate_window(start, stop, end, args.budget_seconds)
    from quant_frontier.device import package_versions
    from quant_frontier.profiling import profile_completed
    from quant_frontier.runner import source_digest, validate_artifacts

    require(source_digest() == args.expected_source, "Active isolated source differs")
    source, output = args.source_session.resolve(), args.output.resolve()
    require(
        not output.is_relative_to(source) or output.is_relative_to(source / "diagnostics"),
        "Outputs inside the source session must be under diagnostics/",
    )
    runtime = package_versions()
    with quiescent([source, *args.quiescent_session]) as roots:
        points = select(source, args.expected_source, runtime)
        source_window = read_json(source / "workflow-config.json")
        require(
            start == instant(source_window["slot_start"])
            and stop <= instant(source_window["gpu_stop"])
            and end == instant(source_window["allocation_end"]),
            "Declared booking differs from production",
        )
        spec = points[0]["spec"]
        require(
            all(p["spec"].get("max_vram_gib") == source_window["max_vram_gib"] for p in points),
            "Declared VRAM self-limit differs from production",
        )
        require_idle(args.device_index, spec["gpu_uuid"])
        validate_artifacts(
            Path(spec["artifacts_root"]),
            {MODEL},
            deep=True,
            manifest={"models": {MODEL: spec["artifact"]}, "data": spec["data"]},
        )
        deadline = min(deadline, stop)
        require(
            deadline - time.time() >= 300, "At least300seconds remain for three diagnostic points"
        )
        require(
            (Path.cwd() / "scripts/nsight_workload.py").is_file(), "Run from staged project root"
        )
        manifest = stage(
            output,
            points,
            source,
            roots,
            args.expected_source,
            runtime,
            {
                "start_epoch": start,
                "gpu_stop_epoch": stop,
                "allocation_end_epoch": end,
                "diagnostic_deadline_epoch": deadline,
            },
        )
        try:
            profile_completed(
                output, budget_seconds=deadline - time.time(), absolute_end_epoch=deadline
            )
            guards = validate_profile_cleanup(output)
            require_idle(args.device_index, spec["gpu_uuid"])
            assert_no_writers(roots)
            require(
                source_digest() == args.expected_source and package_versions() == runtime,
                "Source/runtime changed during diagnostics",
            )
            for point in manifest["points"]:
                require(
                    file_hash(point["source_spec"]) == point["job_spec_sha256"],
                    "Source spec changed",
                )
            profiles = []
            for point in manifest["points"]:
                profile = read_json(output / "nsight" / point["task_id"] / "profile.json")
                require(
                    profile.get("task_id") == point["task_id"]
                    and profile.get("configuration_id") == point["configuration_id"]
                    and profile.get("job_spec_sha256") == point["job_spec_sha256"]
                    and profile.get("energy_and_latency_excluded_from_frontier") is True,
                    "Diagnostic result provenance differs",
                )
                profiles.append(
                    {
                        "case": point["case"],
                        "nsys_returncode": profile.get("nsys", {}).get("returncode"),
                        "ncu_returncode": profile.get("ncu", {}).get("returncode"),
                        "counters_complete": profile.get("complete") is True,
                    }
                )
            write_json(
                output / "collection-complete.json",
                {
                    "finished_epoch": time.time(),
                    "cleanup_verified": True,
                    "energy_and_latency_excluded_from_frontier": True,
                    "guards": guards,
                    "profiles": profiles,
                    "production_measurements_modified": False,
                },
            )
        except BaseException as exc:
            write_json(
                output / "collection-failed.json",
                {
                    "finished_epoch": time.time(),
                    "error": f"{type(exc).__name__}: {exc}",
                    "raw_diagnostics_preserved": True,
                    "production_measurements_modified": False,
                },
            )
            raise
    print(json.dumps({"output": str(output), "points": len(points), "diagnostic_only": True}))


if __name__ == "__main__":
    main()
