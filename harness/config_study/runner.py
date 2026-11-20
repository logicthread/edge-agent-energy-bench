"""Development-only admission for Edge BFCL 250, with independently reported splits.

python -m harness.config_study.runner plan --config configs/config-study/m4b-nemotron-q4-dev-250.json --mode dev
python -m harness.config_study.runner run --config ... --mode dev --out work/config-study-dev/<new-acquisition>
python -m harness.config_study.runner report --out work/config-study-dev/<acquisition>
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import math
import os
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

from benchmarks.edge_bfcl_250.dataset import prompt_for_turn
from harness.config_study.backend import ConfigServer
from harness.config_study.energy import load_samples, task_energy
from harness.config_study.execution import TaskEnd, Trajectory, Worker, absolute_deadline
from harness.config_study.notifications import notify_operator
from harness.config_study.records import (
    ROOT,
    append_jsonl,
    digest,
    file_hash,
    freeze_evaluation,
    lock_inputs,
    read_jsonl,
    selected_tasks,
    task_runtime,
    template_kwargs,
    validate_config,
    verify_lock,
    write_json,
)
from harness.config_study.reporting import summarize_split, timeout_projection, timing_projection

PAUSE = ROOT / "work/config-study/PAUSE"
STOP = False


def command(args):
    p = subprocess.run(args, capture_output=True, text=True, timeout=30)
    return {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}


def brightness():
    cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    ds = ctypes.CDLL("/System/Library/PrivateFrameworks/DisplayServices.framework/DisplayServices")
    cg.CGMainDisplayID.restype = ctypes.c_uint32
    fn = ds.DisplayServicesGetBrightness
    fn.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
    fn.restype = ctypes.c_int
    value = ctypes.c_float()
    rc = fn(cg.CGMainDisplayID(), ctypes.byref(value))
    return value.value if rc == 0 else None


def reset_measurement_brightness():
    before = brightness()
    cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    cg.CGMainDisplayID.restype = ctypes.c_uint32
    ds = ctypes.CDLL("/System/Library/PrivateFrameworks/DisplayServices.framework/DisplayServices")
    fn = ds.DisplayServicesSetBrightness
    fn.argtypes = [ctypes.c_uint32, ctypes.c_float]
    fn.restype = ctypes.c_int
    rc = fn(cg.CGMainDisplayID(), 0)
    after = brightness()
    if rc or after != 0:
        raise RuntimeError("Cannot restore required brightness zero")
    return {
        "before": before,
        "after": after,
        "returncode": rc,
        "epoch": time.time(),
        "reason": "Operator-required brightness zero; reset immediately before acquisition",
    }


def thermal():
    env = {**os.environ, "CALIB_TKEYS": (ROOT / "tools/energy_calib/tkeys.txt").read_text().strip()}
    p = subprocess.run(
        [str(ROOT / "tools/energy_calib/calib"), "therm"],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    if p.returncode:
        raise RuntimeError("Energy probe thermal query failed")
    raw = p.stdout.strip()
    row = {k: float(v) for k, v in (part.split("=", 1) for part in raw.split())}
    if (
        not all(math.isfinite(row.get(k, math.nan)) for k in ("therm", "tmax", "tmean", "pstr"))
        or not 0 < row["tmean"] <= row["tmax"] < 120
        or row["pstr"] <= 0
    ):
        raise TaskEnd("sensor_anomaly", raw)
    return row


def conditions():
    return {
        "epoch": time.time(),
        "time": datetime.datetime.now().astimezone().isoformat(),
        "battery": command(["pmset", "-g", "batt"]),
        "brightness": brightness(),
        "hardware": command(["sysctl", "-n", "hw.model", "machdep.cpu.brand_string", "hw.memsize"]),
        "os": command(["sw_vers"]),
        "thermal": thermal(),
    }


class Usage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("values", ctypes.c_uint64 * 64)]


def footprint(pid):
    usage = Usage()
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    if not pid or lib.proc_pid_rusage(pid, 6, ctypes.byref(usage)):
        return {
            "current_bytes": None,
            "lifetime_peak_bytes": None,
            "scope": "process phys_footprint",
        }
    return {
        "current_bytes": usage.values[7],
        "lifetime_peak_bytes": usage.values[28],
        "scope": "process phys_footprint",
    }


def enforce_memory(server, config):
    memory = footprint(server.pid())
    if memory["current_bytes"] is None:
        raise TaskEnd("memory_unavailable", "Cannot verify physical footprint")
    if memory["lifetime_peak_bytes"] > config["runtime"]["memory_budget_gib"] * 2**30:
        raise TaskEnd("memory_limit", "Observed process footprint exceeds development budget")
    return memory


def warmup(server, worker, config, output, event):
    """Shared gate, each config's own sustained development workload; no cooldown."""
    warm = config["warmup"]
    if warm.get("mode") == "operator_waived":
        result = {
            "stable": False,
            "gate_waived": True,
            "waiver": warm["operator_waiver"],
            "blocks": [],
            "criteria": warm,
        }
        write_json(output / "warmup.json", result)
        event({"type": "stability_gate_waived", "waiver": warm["operator_waiver"]})
        return result
    dev = selected_tasks("dev")
    cases = [r for pairs in dev.values() for r, _ in pairs]
    cases = [r for r in cases if r["task_id"] == warm["task_id"]]
    if len(cases) != 1:
        raise ValueError("Warmup must name one fixed development task")
    start, blocks, index = time.monotonic(), [], 0
    while time.monotonic() - start < warm["max_s"]:
        if STOP or PAUSE.exists():
            raise TaskEnd("paused", "Pause requested during warmup")
        t0, generated, decode_s = time.monotonic(), 0, 0.0
        event({"type": "warmup_block_start", "epoch": time.time()})
        while time.monotonic() - t0 < warm["block_s"]:
            prompt = prompt_for_turn(cases[index % len(cases)], 0)
            offered = worker.call(op="tools", functions=prompt["functions"])
            server.reset_cache()
            remaining = min(120, warm["max_s"] - (time.monotonic() - start) + warm["block_s"])
            with absolute_deadline(max(1, remaining)):
                r = server.chat(
                    prompt["messages"],
                    offered["tools"],
                    template_kwargs(config["runtime"]),
                    timeout=max(1, remaining),
                    max_tokens=128,
                )
            generated += r["usage"].get("completion_tokens", r["timings"].get("predicted_n", 0))
            decode_s += r["timings"].get("predicted_ms", 0) / 1000
            index += 1
            enforce_memory(server, config)
            if STOP or PAUSE.exists():
                raise TaskEnd("paused", "Pause requested during warmup")
        th = thermal()
        if (
            not all(math.isfinite(th[k]) for k in ("tmax", "tmean", "pstr"))
            or not 0 < th["tmean"] <= th["tmax"] < 120
        ):
            raise TaskEnd("sensor_anomaly", json.dumps(th))
        if th["therm"] >= 3:
            raise TaskEnd("thermal_critical", json.dumps(th))
        block = {
            "elapsed_s": time.monotonic() - start,
            "epoch": time.time(),
            "decode_tok_s": generated / decode_s if decode_s else None,
            "thermal": th,
        }
        blocks.append(block)
        event(dict(type="warmup_block", **block))
        write_json(output / "warmup.json", {"stable": False, "blocks": blocks, "criteria": warm})
        if block["elapsed_s"] >= warm["min_s"] and len(blocks) >= 3:
            recent = blocks[-3:]
            rates = [r["decode_tok_s"] for r in recent]
            temps = [r["thermal"]["tmax"] for r in recent]
            powers = [r["thermal"]["pstr"] for r in recent]
            stable = (
                all(rates)
                and (max(rates) - min(rates)) / statistics.mean(rates)
                <= warm["throughput_drift_fraction"]
            )
            stable = stable and max(temps) - min(temps) <= warm["temperature_range_c"]
            stable = (
                stable
                and min(powers) > 0
                and (max(powers) - min(powers)) / statistics.mean(powers)
                <= warm["power_drift_fraction"]
            )
            if stable:
                result = {"stable": True, "blocks": blocks, "criteria": warm}
                write_json(output / "warmup.json", result)
                return result
    raise TaskEnd("warmup_unstable", "Warmup cap reached without meeting the predeclared gate")


def collect(output):
    global STOP
    output = Path(output).resolve()
    lock = json.loads((output / "lock.json").read_text())
    config = lock["config"]
    verify_lock(lock)
    lock_hash = digest(lock)
    segment = uuid.uuid4().hex

    def event(row):
        append_jsonl(
            output / "events.jsonl",
            dict(row, segment_id=segment, epoch=row.get("epoch", time.time())),
        )

    metadata = {
        "state": "starting",
        "lock_sha256": lock_hash,
        "segment_id": segment,
        "pid": os.getpid(),
        "started_epoch": time.time(),
        "memory_budget_enforcement": "observed-only process physical footprint; no hard GPU isolation",
    }
    write_json(output / "run.json", metadata)
    signal.signal(signal.SIGTERM, lambda *_: globals().update(STOP=True))
    server, warm_worker = ConfigServer(config, lock, output), None
    try:
        write_json(output / "display_setup_before_load.json", reset_measurement_brightness())
        write_json(output / "conditions_before.json", conditions())
        event({"type": "load_start"})
        load_s = server.start()
        metadata.update(
            load_s=load_s,
            server_cmd=server.cmd,
            state="admitting",
            memory_after_load=enforce_memory(server, config),
        )
        write_json(output / "run.json", metadata)
        evidence = server.evidence()
        write_json(output / "effective_settings.json", evidence)
        if not evidence["all_verified"]:
            raise TaskEnd("effective_settings_unverified", json.dumps(evidence["checks"]))
        warm_worker = Worker(
            lock["files"]["grading_python"]["path"], output / "warmup_worker.log", ROOT
        )
        grading = warm_worker.call(op="info")
        if grading["checker_sha256"] != lock["grading_environment"]["checker_sha256"]:
            raise ValueError("Loaded graders differ from the frozen checker hashes")
        write_json(output / "grading.json", grading)
        metadata["warmup"] = warmup(server, warm_worker, config, output, event)
        warm_worker.close()
        warm_worker = None
        event({"type": "warmup_complete"})
        tasks = selected_tasks(
            lock["mode"],
            [tid for ids in lock["scheduled"].values() for tid in ids]
            if lock["mode"] == "dev"
            else (),
            config.get("workload", "both"),
        )
        if {s: [r["task_id"] for r, _ in pairs] for s, pairs in tasks.items()} != lock["scheduled"]:
            raise ValueError("Loaded task order differs from frozen schedule")
        overlap = {
            r["task_id"]: r["historical_scenario_overlap"]
            for r in json.loads((ROOT / "benchmarks/edge_bfcl_250/overlap-audit.json").read_text())
        }
        metadata["state"] = "collecting"
        write_json(output / "run.json", metadata)
        for split, pairs in tasks.items():
            folder = output / split
            folder.mkdir(parents=True, exist_ok=True)
            expected = lock["scheduled"][split]
            existing = read_jsonl(folder / "attempts.jsonl")
            if len({r["task_id"] for r in existing}) != len(existing):
                raise ValueError("Duplicate recorded attempts")
            if any(r["lock_sha256"] != lock_hash or r["run_id"] != output.name for r in existing):
                raise ValueError("Resume identity mismatch")
            done = {r["task_id"] for r in existing}
            if done - set(expected):
                raise ValueError("Unexpected tasks in acquisition")
            for record, answer in pairs:
                if record["task_id"] in done:
                    continue
                if STOP or PAUSE.exists():
                    raise TaskEnd("paused", "Stopped between complete tasks")
                th = thermal()
                if th["therm"] >= 3:
                    raise TaskEnd("thermal_critical", json.dumps(th))
                uid = segment + "_" + record["task_id"]
                runtime = task_runtime(config["runtime"], record["kind"])
                start, worker, trajectory = time.time(), None, None
                event({"type": "task_start", "split": split, "task_id": record["task_id"]})

                def transcript(row, folder=folder, uid=uid):
                    append_jsonl(folder / "transcripts.jsonl", dict(row, attempt_id=uid))

                try:
                    with absolute_deadline(runtime["task_timeout_s"]):
                        enforce_memory(server, config)
                        server.reset_cache()
                        worker = Worker(
                            lock["files"]["grading_python"]["path"], folder / "worker.log", ROOT
                        )
                        trajectory = Trajectory(
                            server,
                            worker,
                            runtime,
                            transcript,
                            resource_guard=lambda: enforce_memory(server, config),
                        )
                        result = trajectory.run(record, answer, uid)
                except TaskEnd as exc:
                    result = {"success": False, "failure": exc.failure, "detail": exc.detail}
                except Exception as exc:
                    result = {
                        "success": False,
                        "failure": "runtime_error",
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                finally:
                    if worker:
                        worker.close()
                end = time.time()
                steps = trajectory.steps if trajectory else []
                row = {
                    "study_id": lock["study_id"],
                    "dataset_manifest_sha256": lock["files"]["dataset_manifest"]["sha256"],
                    "config_id": config["config_id"],
                    "lock_sha256": lock_hash,
                    "run_id": output.name,
                    "segment_id": segment,
                    "attempt_id": uid,
                    "split": split,
                    "task_id": record["task_id"],
                    "task_sha256": digest(record),
                    "category": record["source_category"],
                    "kind": record["kind"],
                    "task_timeout_s": runtime["task_timeout_s"],
                    "scripted_steps_scheduled": len(record["item"]["question"]),
                    "user_turns_scheduled": sum(
                        any(m["role"] == "user" for m in turn)
                        for turn in record["item"]["question"]
                    ),
                    "scripted_steps_completed": trajectory.completed_scripted_steps
                    if trajectory and record["kind"] == "multi_turn"
                    else int(result["success"]),
                    "historically_unused_scenario": not overlap[record["task_id"]]
                    if record["kind"] == "multi_turn"
                    else None,
                    "t_start": start,
                    "t_end": end,
                    "task_latency_s": end - start,
                    **result,
                    "steps": steps,
                    "model_time_s": sum(s["latency_s"] for s in steps),
                    "prompt_tokens": sum(s.get("prompt_tokens") or 0 for s in steps),
                    "completion_tokens": sum(s.get("completion_tokens") or 0 for s in steps),
                    "reasoning_tokens": sum(s.get("reasoning_tokens") or 0 for s in steps),
                    "context_peak_tokens": max((s["context_used"] for s in steps), default=0),
                    "configuration_memory_so_far": footprint(server.pid()),
                    "thermal_before": th,
                    "energy": {
                        "valid": False,
                        "raw_j": None,
                        "reason": "pending completed original trace",
                    },
                }
                append_jsonl(folder / "attempts.jsonl", row)
                event(
                    {
                        "type": "task_end",
                        "split": split,
                        "task_id": record["task_id"],
                        "success": row["success"],
                        "failure": row["failure"],
                    }
                )
                if result["failure"] in (
                    "runtime_error",
                    "memory_limit",
                    "memory_unavailable",
                    "environment_timeout",
                ):
                    raise TaskEnd(
                        "run_error",
                        "Stop for investigation after recorded worker/runtime/resource failure",
                    )
        metadata["state"] = "complete"
    except TaskEnd as exc:
        metadata.update(state=exc.failure, detail=exc.detail)
    except Exception as exc:
        metadata.update(state="failed", detail=f"{type(exc).__name__}: {exc}")
    finally:
        if (
            config["runtime"]["speculation"] == "ngram-simple"
            and server.proc
            and server.proc.poll() is None
        ):
            try:
                metadata["speculation_totals"] = server.speculation_counters()
            except Exception as exc:
                metadata["speculation_totals_error"] = str(exc)
        metadata.update(
            stopped_epoch=time.time(),
            configuration_memory=footprint(server.pid()),
            server_cmd=server.cmd,
        )
        if warm_worker:
            warm_worker.close()
        server.stop()
        event({"type": "collection_end", "state": metadata["state"]})
        write_json(output / f"segment_{segment}.json", metadata, exclusive=True)
        write_json(output / "run.json", metadata)
        write_json(output / f"conditions_after_{segment}.json", conditions())
        # Preserve the PSTR sensor tail so lag-corrected last-task windows are covered.
        time.sleep(lock["energy"]["lag_s"] + 1)
    return 0 if metadata["state"] == "complete" else 3


def report(output, analysis_tag=None):
    output = Path(output)
    report_root = output
    if analysis_tag:
        if Path(analysis_tag).name != analysis_tag or analysis_tag in (".", ".."):
            raise ValueError("Analysis tag must be one path component")
        report_root = output / "analysis" / analysis_tag
        report_root.mkdir(parents=True, exist_ok=False)
    lock = json.loads((output / "lock.json").read_text())
    metadata = json.loads((output / "run.json").read_text())
    exclusion_path = output / "exclusion.json"
    exclusion = json.loads(exclusion_path.read_text()) if exclusion_path.exists() else None
    segments = {
        data["segment_id"]: data
        for path in sorted(output.glob("segment_*.json"))
        for data in [json.loads(path.read_text())]
    }
    samples = []
    for path in sorted(output.glob("raw_trace_*.txt")):
        samples.extend(load_samples(path))
    samples.sort(key=lambda r: r["_epoch"])
    summaries = {}
    for split, ids in lock["scheduled"].items():
        rows = read_jsonl(output / split / "attempts.jsonl")
        enriched = []
        for row in rows:
            energy = task_energy(
                samples,
                row["t_start"],
                row["t_end"],
                lock["energy"]["lag_s"],
                lock["energy"]["minimum_coverage"],
                lock["energy"]["max_gap_s"],
                overlap_tolerance_s=lock["energy"].get("timestamp_overlap_tolerance_s", 0.005),
                max_clipped_fraction=lock["energy"].get("maximum_clipped_fraction", 0.001),
            )
            segment = segments.get(row["segment_id"], {})
            admitted = segment.get("warmup", {}).get("stable") or (
                segment.get("warmup", {}).get("gate_waived")
                and lock["config"]["warmup"].get("mode") == "operator_waived"
                and lock["config"]["warmup"].get("operator_waiver")
            )
            if (
                segment.get("state") not in ("complete", "paused")
                or not admitted
                or (exclusion and exclusion.get("excluded"))
            ):
                energy.update(
                    valid=False,
                    raw_j=None,
                    reason="excluded, incomplete or thermally unadmitted acquisition",
                )
            enriched.append(dict(row, energy=energy))
        # This is a derived view, never an edit to raw append-only attempts.
        write_json(report_root / split / "derived_tasks.json", enriched)
        summary = summarize_split(enriched, ids, metadata.get("configuration_memory"))
        summary["load_segment_count"] = len(segments)
        summary["complete_independent_acquisition"] = (
            summary["complete"] and len(segments) == 1 and metadata["state"] == "complete"
        )
        if not summary["complete_independent_acquisition"]:
            summary["raw_j_per_success"] = None
            summary["j_per_success_undefined_reason"] = (
                "Incomplete or multiple load segments; never pooled into an independent acquisition"
            )
        summary.update(
            split=split,
            config_id=lock["config"]["config_id"],
            acquisition_state=metadata["state"],
            speculation={
                "method": lock["config"]["runtime"]["speculation"],
                "runtime_reported_totals": metadata.get("speculation_totals"),
                "counter_error": metadata.get("speculation_totals_error"),
                "scope": "acquisition counters include failed attempts; complete-call deltas retained in task steps",
            }
            if lock["config"]["runtime"]["speculation"] != "none"
            else None,
            thermal_protocol="no stability gate; early tasks may include thermal settling"
            if lock["config"]["warmup"].get("mode") == "operator_waived"
            else "logged stability gate",
            dataset_manifest_sha256=lock["files"]["dataset_manifest"]["sha256"],
            power_protocol=lock["config"].get("power_protocol", "ac_full_battery"),
            eligible_for_configuration_comparison=not bool(exclusion and exclusion.get("excluded")),
            exclusion=exclusion,
            analysis_source_sha256={
                name: file_hash(ROOT / "harness/config_study" / name)
                for name in ("runner.py", "reporting.py", "energy.py")
            },
        )
        write_json(report_root / split / "summary.json", summary)
        summaries[split] = summary
    write_json(
        report_root / "timing_projection.json",
        timing_projection(
            summaries, metadata.get("stopped_epoch", 0) - metadata.get("started_epoch", 0)
        ),
    )
    write_json(
        report_root / "analysis_manifest.json",
        {
            "raw_acquisition": str(output.resolve()),
            "analysis_tag": analysis_tag,
            "energy_method": "interval union, at most 5 ms overlap per boundary and 0.1% total clipped time; no gap filling",
            "analysis_source_sha256": {
                name: file_hash(ROOT / "harness/config_study" / name)
                for name in ("runner.py", "reporting.py", "energy.py")
            },
            "raw_input_sha256": {
                str(p.relative_to(output)): file_hash(p)
                for p in [output / "lock.json", output / "run.json"]
                + sorted(output.glob("raw_trace_*.txt"))
                + sorted(output.glob("dev_*/attempts.jsonl"))
            },
        },
    )
    return summaries


def run(args):
    if sys.platform != "darwin":
        raise ValueError(
            "This first collector admits local Apple measurements only; RTX requires its allocation/measurement adapter"
        )
    config = json.loads(Path(args.config).read_text())
    only = args.task_ids.split(",") if args.task_ids else ()
    lock = lock_inputs(config, args.mode, only)
    output = Path(args.out).resolve()
    if args.resume:
        old = json.loads((output / "lock.json").read_text())
        if digest(old) != digest(lock):
            raise ValueError("Cannot resume different dataset/configuration/implementation")
        if json.loads((output / "run.json").read_text())["state"] == "complete":
            raise ValueError(
                "Completed acquisition cannot be restarted; use a new output directory"
            )
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "lock.json", lock, exclusive=True)
        for source, expected in lock["source_hashes"].items():
            destination = output / "source_snapshot" / source
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / source, destination)
            if file_hash(destination) != expected:
                raise ValueError("Source changed while preserving acquisition provenance")
    if PAUSE.exists():
        raise ValueError("Study PAUSE file is present")
    try:
        write_json(
            output / f"display_setup_{int(time.time())}.json",
            reset_measurement_brightness(),
            exclusive=True,
        )
        before = conditions()
    except Exception as exc:
        write_json(
            output / f"admission_failure_{int(time.time())}.json",
            {"state": "failed_before_probe_or_inference", "detail": str(exc)},
            exclusive=True,
        )
        raise
    write_json(output / f"admission_{int(time.time())}.json", before, exclusive=True)
    if "AC Power" not in before["battery"]["stdout"] or before["brightness"] != 0:
        raise ValueError("Development measurement requires AC power and verified brightness zero")
    if (
        "100%" not in before["battery"]["stdout"]
        and config.get("power_protocol", "ac_full_battery") != "ac_charging_allowed"
    ):
        raise ValueError("Wait for 100% battery before model energy measurements")
    # Serial measurement guard; no competing server or recorder may already exist.
    procs = command(["ps", "-axo", "comm="])["stdout"].splitlines()
    if any(line.rstrip().endswith(("/llama-server", "/calib")) for line in procs):
        raise ValueError("Another model server or recorder is active")
    segment = str(int(time.time()))
    trace = output / f"raw_trace_{segment}.txt"
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    env["CALIB_TKEYS"] = (ROOT / "tools/energy_calib/tkeys.txt").read_text().strip()
    cmd = [sys.executable, "-m", "harness.config_study.runner", "collect", "--out", str(output)]
    with trace.open("xb") as stream:
        wrapped = shlex.join(cmd) + " >> " + shlex.quote(str(output / "console.log")) + " 2>&1"
        rc = subprocess.run(
            ["/usr/bin/caffeinate", "-dis", str(ROOT / "tools/energy_calib/calib"), "run", wrapped],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
        ).returncode
    write_json(
        output / f"probe_exit_{segment}.json",
        {"returncode": rc, "raw_trace_sha256": file_hash(trace)},
    )
    summaries = report(output)
    state = json.loads((output / "run.json").read_text())["state"]
    if state != "complete":
        write_json(
            output / f"operator_alert_{int(time.time())}.json",
            notify_operator(f"{output.name}: {state}. Please check the benchmark conversation."),
            exclusive=True,
        )
    print(
        json.dumps(
            {
                k: {f: v[f] for f in ("scheduled", "completed", "success", "acquisition_state")}
                for k, v in summaries.items()
            },
            indent=2,
        )
    )
    return rc or (0 if json.loads((output / "run.json").read_text())["state"] == "complete" else 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("plan", "run", "collect", "report", "project-timeout", "freeze")
    )
    parser.add_argument("--config")
    parser.add_argument("--mode", choices=("dev", "evaluation"))
    parser.add_argument("--task-ids", help="Development-only selection")
    parser.add_argument("--out")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--source-acquisition", help="Completed development admission to freeze")
    parser.add_argument("--selection-out", help="New immutable selection manifest")
    parser.add_argument("--evidence-out", help="New compact development-evidence directory")
    parser.add_argument("--operator-authorization", help="Exact recorded launch instruction")
    parser.add_argument(
        "--source-analysis", help="Existing admitted development analysis directory"
    )
    parser.add_argument("--task-timeout-s", type=float, help="Counterfactual planning timeout")
    parser.add_argument(
        "--multi-turn-timeout-s", type=float, help="Counterfactual multi-turn scenario timeout"
    )
    parser.add_argument(
        "--analysis-tag", help="Write a new derived report without replacing older reports"
    )
    args = parser.parse_args()
    if args.command in ("plan", "run") and (not args.config or not args.mode):
        parser.error("Explicit --config and --mode are required")
    if args.command != "plan" and not args.out:
        parser.error("--out is required")
    if args.command == "freeze":
        if not all(
            (
                args.config,
                args.source_acquisition,
                args.selection_out,
                args.evidence_out,
                args.operator_authorization,
            )
        ):
            parser.error(
                "freeze needs config, source acquisition, selection/evidence paths and authorization"
            )
        print(
            json.dumps(
                freeze_evaluation(
                    args.config,
                    args.source_acquisition,
                    args.out,
                    args.selection_out,
                    args.evidence_out,
                    args.operator_authorization,
                ),
                indent=2,
            )
        )
        return 0
    if args.command == "project-timeout":
        if not args.source_analysis or args.task_timeout_s is None:
            parser.error("--source-analysis and --task-timeout-s are required")
        source = Path(args.source_analysis)
        previous = source / "timing_projection.json"
        prior = json.loads(previous.read_text())
        if not prior.get("available"):
            raise ValueError("Source timing projection is not admitted")
        latencies, inputs = {}, [previous]
        for split in ("dev_single_turn_20", "dev_multi_turn_20"):
            summary_path = source / split / "summary.json"
            rows_path = source / split / "derived_tasks.json"
            summary = json.loads(summary_path.read_text())
            if not summary.get("eligible_for_configuration_comparison") or not summary.get(
                "complete_independent_acquisition"
            ):
                raise ValueError("Source acquisition is incomplete or excluded")
            rows = json.loads(rows_path.read_text())
            if any(r["split"] != split for r in rows):
                raise ValueError("Source splits must stay separate")
            latencies[split] = [r["task_latency_s"] for r in rows]
            inputs.extend((summary_path, rows_path))
        result = timeout_projection(
            latencies,
            prior["observed_loaded_run_overhead_s"],
            args.task_timeout_s,
            multi_turn_timeout_s=args.multi_turn_timeout_s,
        )
        result["source_input_sha256"] = {str(p.resolve()): file_hash(p) for p in inputs}
        result["projection_source_sha256"] = {
            name: file_hash(ROOT / "harness/config_study" / name)
            for name in ("runner.py", "reporting.py")
        }
        write_json(args.out, result, exclusive=True)
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "plan":
        config = json.loads(Path(args.config).read_text())
        validate_config(config)
        tasks = selected_tasks(
            args.mode,
            args.task_ids.split(",") if args.task_ids else (),
            config.get("workload", "both"),
        )
        print(
            json.dumps(
                {
                    "config_id": config["config_id"],
                    "mode": args.mode,
                    "study_id": config["study_id"],
                    "task_timeout_s_by_kind": {
                        kind: task_runtime(config["runtime"], kind)["task_timeout_s"]
                        for kind in ("single_turn", "multi_turn")
                    },
                    "separate_splits": {k: len(v) for k, v in tasks.items()},
                    "inference_started": False,
                },
                indent=2,
            )
        )
        return 0
    if args.command == "run":
        try:
            return run(args)
        except Exception as exc:
            alert = notify_operator(
                f"Benchmark stopped: {str(exc)[:180]}. Please check the conversation."
            )
            print(json.dumps({"operator_alert": alert}), file=sys.stderr)
            raise
    if args.command == "collect":
        return collect(args.out)
    print(json.dumps(report(args.out, args.analysis_tag), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
