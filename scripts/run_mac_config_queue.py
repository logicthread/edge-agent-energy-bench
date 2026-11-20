"""Run the predeclared Mac recipe queue serially until PAUSE or exhaustion.

No clock deadline, downloads, installation, git transfer or source mutation.
Each candidate gets development admission and a frozen evaluation lock. Raw
archives stay local; compact split reports are copied only after probe exit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAUSE = ROOT / "work/config-study/PAUSE"
AUTHORIZATION = "2026-11-20 operator: start benchmarking; skip full stability check; run as many configs as possible until manually interrupted, no 10 AM cutoff"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def alert(message):
    subprocess.run(
        [sys.executable, "-m", "harness.config_study.notifications", "--message", message],
        cwd=ROOT,
        timeout=30,
        check=False,
        stdout=subprocess.DEVNULL,
    )


def progress(directory):
    splits = {}
    for split in ("single_turn_200", "multi_turn_50", "dev_single_turn_20", "dev_multi_turn_20"):
        path = directory / split / "attempts.jsonl"
        if not path.exists():
            continue
        lines = path.read_text().splitlines()
        # The final record may be in the middle of its append; never change it.
        rows = []
        for index, line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
        splits[split] = {
            "completed": len(rows),
            "strict_success": sum(r["success"] for r in rows),
            "last_task": rows[-1]["task_id"] if rows else None,
            "energy": "available after original probe closes; no live trace integration",
        }
    return splits


def wait_run(directory, pid, state_path, context, process=None):
    while process.poll() is None if process is not None else alive(pid):
        write(
            state_path,
            dict(
                context,
                directory=str(directory),
                pid=pid,
                updated_epoch=time.time(),
                pause_requested=PAUSE.exists(),
                separate_split_progress=progress(directory),
            ),
        )
        time.sleep(15)
    metadata = directory / "run.json"
    return read(metadata)["state"] if metadata.exists() else "setup_failed"


def execute(argv, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("xb") as stream:
        process = subprocess.Popen(
            argv, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT
        )
    return process


def publish(directory, target_name=None):
    directory = directory.resolve()
    if not (directory / "run.json").exists():
        return None
    target = ROOT / "results/config-study-20261120/m4b" / (target_name or directory.name)
    if target.exists():
        receipt = target / "receipt.json"
        if receipt.exists() and read(receipt)["local_raw_archive"] == str(
            directory.relative_to(ROOT)
        ):
            for relative, expected in read(receipt)["compact_sha256"].items():
                if sha(target / relative) != expected:
                    raise ValueError("Existing compact export checksum mismatch")
            return str(target.relative_to(ROOT))
        raise FileExistsError("Incomplete or unrelated export must be preserved separately")
    target.mkdir(parents=True, exist_ok=False)
    names = [
        "lock.json",
        "run.json",
        "effective_settings.json",
        "warmup.json",
        "grading.json",
        "analysis_manifest.json",
        "timing_projection.json",
    ]
    names += [str(p.relative_to(directory)) for p in directory.glob("*/summary.json")]
    names += [str(p.relative_to(directory)) for p in directory.glob("*/derived_tasks.json")]
    for relative in names:
        source = directory / relative
        if source.exists():
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    raw_files = (
        list(directory.glob("raw_trace_*.txt"))
        + list(directory.glob("*/attempts.jsonl"))
        + list(directory.glob("*/transcripts.jsonl"))
    )
    write(
        target / "receipt.json",
        {
            "local_raw_archive": str(directory.relative_to(ROOT)),
            "raw_sha256": {str(p.relative_to(directory)): sha(p) for p in raw_files},
            "compact_sha256": {
                str(p.relative_to(target)): sha(p) for p in target.rglob("*") if p.is_file()
            },
            "note": "Separate split reports only; no pooling. Stability gate waived by operator. Raw records unchanged.",
        },
    )
    return str(target.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--initial-run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    plan, initial = read(args.plan), read(args.initial_run)
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.out / "queue_source.py")
    shutil.copyfile(args.plan, args.out / "frozen_plan.json")
    state_path = args.out / "status.json"
    completed = []
    directory = ROOT / initial["directory"]
    label = initial.get("config_label", "LFM S0")
    if initial.get("already_complete"):
        state = read(directory / "run.json")["state"]
    else:
        state = wait_run(
            directory,
            initial["pid"],
            state_path,
            {"phase": "evaluation", "config": label, "completed": completed},
        )
    published = publish(directory, initial.get("export_name"))
    completed.append({"config": label, "state": state, "results": published})
    if state != "complete" or PAUSE.exists():
        write(state_path, {"phase": "stopped", "reason": state, "completed": completed})
        return 3
    for index, recipe in enumerate(plan["recipes"], start=1):
        if PAUSE.exists():
            break
        case = args.out / f"{index:02d}-{recipe['id']}"
        case.mkdir(parents=True)
        config = ROOT / recipe["config"]
        if sha(config) != recipe["config_sha256"]:
            raise ValueError("Planned recipe configuration changed")
        single_only = read(config).get("workload") == "single_turn"
        dev = case / "development"
        context = {"config": recipe["id"], "completed": completed}
        command = [
            sys.executable,
            "-m",
            "harness.config_study.runner",
            "run",
            "--config",
            str(config),
            "--mode",
            "dev",
            "--task-ids",
            "edge1-dst-003" if single_only else "edge1-dst-003,edge1-dmt-002",
            "--out",
            str(dev),
        ]
        process = execute(command, case / "development-driver.log")
        state = wait_run(dev, process.pid, state_path, dict(context, phase="development"), process)
        process.wait()
        if state != "complete" or PAUSE.exists():
            publish(dev)
            write(state_path, {"phase": "stopped", "reason": state, **context})
            return 3
        evaluation_config, selection = case / "evaluation-config.json", case / "selection.json"
        freeze = [
            sys.executable,
            "-m",
            "harness.config_study.runner",
            "freeze",
            "--config",
            str(config),
            "--source-acquisition",
            str(dev),
            "--out",
            str(evaluation_config),
            "--selection-out",
            str(selection),
            "--evidence-out",
            str(case / "admission-evidence"),
            "--operator-authorization",
            AUTHORIZATION,
        ]
        frozen = subprocess.run(freeze, cwd=ROOT, capture_output=True, text=True)
        write(
            case / "freeze-result.json",
            {"returncode": frozen.returncode, "stdout": frozen.stdout, "stderr": frozen.stderr},
        )
        if frozen.returncode:
            write(state_path, {"phase": "stopped", "reason": "freeze_failed", **context})
            alert(
                f"Mac benchmark needs input: {recipe['id']} admission could not be frozen. Check queue status."
            )
            return 3
        if PAUSE.exists():
            break
        evaluation = case / "evaluation"
        command = [
            sys.executable,
            "-m",
            "harness.config_study.runner",
            "run",
            "--config",
            str(evaluation_config),
            "--mode",
            "evaluation",
            "--out",
            str(evaluation),
        ]
        process = execute(command, case / "evaluation-driver.log")
        state = wait_run(
            evaluation, process.pid, state_path, dict(context, phase="evaluation"), process
        )
        process.wait()
        # Include the recipe in the archive name, rather than the generic 'evaluation'.
        # The raw acquisition directory/name and all its records stay unchanged.
        exported = publish(evaluation, recipe["id"] + "-" + args.out.name)
        completed.append({"config": recipe["id"], "state": state, "results": exported})
        write(state_path, {"phase": "between_configurations", "completed": completed})
        if state != "complete" or PAUSE.exists():
            return 3
    write(
        state_path,
        {"phase": "paused" if PAUSE.exists() else "queue_complete", "completed": completed},
    )
    if not PAUSE.exists():
        alert(
            "Mac benchmark queue finished its predeclared feasible recipes. Separate split metrics are saved."
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        alert(f"Mac benchmark queue stopped: {type(error).__name__}: {str(error)[:160]}")
        raise
