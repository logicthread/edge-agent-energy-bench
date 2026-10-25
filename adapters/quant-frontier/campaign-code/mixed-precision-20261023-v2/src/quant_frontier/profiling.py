"""Bounded Nsight diagnostics; profiler timing and energy never enter the frontier."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .common import append_jsonl, read_json, read_jsonl, write_json

METHOD = "app-range; NVTX decode/; application-only; compile_threads=1"
READ_METRICS = ("dram__bytes_op_read.sum", "dram__bytes_read.sum")
WRITE_METRICS = ("dram__bytes_op_write.sum", "dram__bytes_write.sum")
DURATION_METRIC = "gpu__time_duration.sum"
BYTE_UNITS = {"byte", "bytes", "B"}
NS_UNITS = {"ns", "nsecond", "nseconds", "nanosecond", "nanoseconds"}


class ProfilingCleanupError(RuntimeError):
    """Further GPU work is unsafe until owned profiler processes are gone."""


def parse_ncu_metrics(text):
    """Read LONG metric rows or the RAW WIDE header + units row, without guessing units."""
    rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    start = next(
        (
            i
            for i, row in enumerate(rows)
            if "Metric Name" in row or ("ID" in row and any("__" in cell for cell in row))
        ),
        None,
    )
    result = {"metrics": {}, "units": {}, "layout": None, "errors": []}
    if start is None:
        result["errors"].append("No metric table found")
        return result
    header = rows[start]
    long = "Metric Name" in header
    result["layout"] = "long_metric_rows" if long else "raw_wide_columns"
    units = {}
    rejected = set()

    def consume(name, unit, raw):
        if name not in (*READ_METRICS, *WRITE_METRICS, DURATION_METRIC):
            return
        accepted = NS_UNITS if name == DURATION_METRIC else BYTE_UNITS
        if unit not in accepted:
            rejected.add(name)
            result["errors"].append(f"Unsupported or missing base unit for {name}: {unit!r}")
            return
        try:
            value = float(raw.replace(",", ""))
        except (AttributeError, ValueError):
            rejected.add(name)
            result["errors"].append(f"Invalid value for {name}: {raw!r}")
            return
        if not math.isfinite(value) or value < 0:
            rejected.add(name)
            result["errors"].append(f"Invalid nonfinite or negative value for {name}")
            return
        canonical = "ns" if name == DURATION_METRIC else "byte"
        result["units"][name] = canonical
        result["metrics"][name] = result["metrics"].get(name, 0) + value

    for cells in rows[start + 1 :]:
        if len(cells) != len(header):
            continue  # Nsight prints status and diagnostic lines around its table.
        row = dict(zip(header, cells, strict=True))
        if long:
            consume(row.get("Metric Name"), row.get("Metric Unit"), row.get("Metric Value"))
        elif not row.get("ID", "").strip():
            units = {name: value for name, value in row.items() if "__" in name}
        elif row["ID"].strip().isdigit():
            for name in header:
                if "__" in name:
                    consume(name, units.get(name), row.get(name))
    for name in rejected:
        result["metrics"].pop(name, None)
        result["units"].pop(name, None)
    return result


def parse_ncu_csv(text):
    """Compatibility interface: return only values whose base units were verified."""
    return parse_ncu_metrics(text)["metrics"]


def _sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _tool_version(path):
    if not path:
        return {"available": False}
    try:
        result = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=2)
        return {
            "available": True,
            "path": str(Path(path).resolve()),
            "returncode": result.returncode,
            "version": (result.stdout + result.stderr).strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": True, "path": path, "version_error": str(exc)}


def _run(command, directory, name, seconds, env, gpu_uuid=None, absolute_end_epoch=None):
    """Use a deadline independent of this parent, then demand verified owned cleanup."""
    directory = Path(directory)
    log = directory / f"{name}.log"
    guard_status = directory / f"{name}-guard.json"
    guard_status.unlink(missing_ok=True)  # An earlier invocation is never cleanup evidence.
    began = time.time()
    hard_end = min(began + seconds, absolute_end_epoch or math.inf)
    duration = hard_end - began - 4  # TERM + KILL + CUDA teardown remain inside the cap.
    if duration <= 0:
        return {"returncode": None, "reason": "deadline_reserve", "command": command}
    timeout = shutil.which("timeout")
    if not timeout:
        raise ProfilingCleanupError("GNU timeout is required for independent profiler deadlines")
    wrapped = [
        timeout,
        "--signal=TERM",
        "--kill-after=3",
        str(duration),
        sys.executable,
        str(Path(__file__).with_name("profiler_guard.py").resolve()),
        "--status",
        str(guard_status.resolve()),
        "--deadline-epoch",
        str(began + duration),
    ]
    if gpu_uuid is not None:
        wrapped += ["--gpu-uuid", gpu_uuid]
    wrapped += ["--", *command]
    # The new group is safe because GNU timeout owns its independent deadline.
    with log.open("w") as handle:
        process = subprocess.Popen(
            wrapped, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            returncode = process.wait(timeout=max(0.1, hard_end - time.time()))
        except BaseException as exc:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=max(0.1, min(3, hard_end - time.time())))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=1)
            if not isinstance(exc, subprocess.TimeoutExpired):
                raise
            returncode = 124
    guard = read_json(guard_status) if guard_status.is_file() else {}
    record = {
        "returncode": -1 if guard.get("timed_out") else guard.get("returncode", returncode),
        "wrapper_returncode": returncode,
        "timed_out": guard.get("timed_out", returncode in (124, 137)),
        "started_epoch": began,
        "finished_epoch": time.time(),
        "seconds": time.time() - began,
        "log": log.name,
        "command": command,
        "independent_deadline_command": wrapped,
        "hard_end_epoch": hard_end,
        "cleanup_verified": guard.get("cleanup_verified", False),
        "guard": guard,
    }
    write_json(directory / f"{name}-execution.json", record)
    if not record["cleanup_verified"]:
        raise ProfilingCleanupError(f"{name}: owned process/CUDA cleanup could not be verified")
    return record


def ncu_command(ncu, base, out, read, write):
    return [
        ncu,
        "--target-processes=application-only",
        "--replay-mode=app-range",
        "--nvtx",
        "--nvtx-include=decode/",
        "--cache-control=none",
        "--clock-control=none",
        "--disable-extra-suffixes",
        "--import-sass=no",
        "--apply-rules=no",
        "--launch-count=1",
        "--metrics",
        f"{read},{write},{DURATION_METRIC}",
        "--page=raw",
        "--print-units=base",
        "--csv",
        "--log-file",
        str(out / "decode-counters.csv"),
        "--force-overwrite",
        "--export",
        str(out / "decode"),
        *base,
        "--phase=decode",
        "--output",
        str(out / "decode-workload.json"),
    ]


def _counter_values(parsed, read, write):
    values = parsed["metrics"]
    return all(name in values for name in (read, write, DURATION_METRIC))


def _workload_matches(path, spec):
    if not path.is_file():
        return False
    workload = read_json(path)
    return (
        workload.get("task_id") == spec["task_id"]
        and workload.get("phase") == "decode"
        and workload.get("workload") == spec["workload"]
        and workload.get("weights_sha256") == spec["artifact"]["weights_sha256"]
        and workload.get("decode_steps_profiled") == 1
        and workload.get("decode_tokens_profiled") == spec["workload"]["batch_size"]
        and workload.get("energy_and_latency_excluded_from_frontier") is True
    )


def recover_counters(ncu, out, record, spec, read, write, stop_epoch, env):
    """Recover raw CSV from the native report if needed; importing never executes a GPU."""
    native = out / "decode.ncu-rep"
    csv_path = out / "decode-counters.csv"
    parsed = (
        parse_ncu_metrics(csv_path.read_text(errors="replace"))
        if csv_path.is_file()
        else {"metrics": {}, "units": {}, "layout": None, "errors": ["Counter CSV missing"]}
    )
    # An incomplete or failed capture cannot be made successful by partial CSV values.
    if record.get("ncu", {}).get("returncode") != 0 or not native.is_file():
        record["counter_parse"] = parsed
        return
    record["native_report_sha256"] = _sha256(native)
    record["native_report"] = native.name
    if not _counter_values(parsed, read, write) and stop_epoch - time.time() >= 8:
        csv_path = out / "decode-counters-recovered.csv"
        command = [
            ncu,
            "--import",
            str(native),
            "--page=raw",
            "--csv",
            "--print-units=base",
            "--log-file",
            str(csv_path),
        ]
        record["ncu_import"] = _run(
            command,
            out,
            "ncu-import",
            min(15, stop_epoch - time.time()),
            env,
            absolute_end_epoch=stop_epoch,
        )
        parsed = (
            parse_ncu_metrics(csv_path.read_text(errors="replace"))
            if csv_path.is_file()
            else {
                "metrics": {},
                "units": {},
                "layout": None,
                "errors": ["Native import CSV missing"],
            }
        )
        record.update(
            recovered_from_native_report=native.name,
            recovered_csv=csv_path.name,
            recovery_does_not_execute_gpu=True,
        )
    record["counter_parse"] = parsed
    record["counter_csv_layout"] = parsed["layout"]
    if not _counter_values(parsed, read, write):
        return
    if record.get("ncu_import", {}).get("returncode", 0) != 0:
        return
    if not _workload_matches(out / "decode-workload.json", spec):
        record["counter_validation_error"] = (
            "Completed single-step workload does not match job spec"
        )
        return
    values = parsed["metrics"]
    total = values[read] + values[write]
    ns = values[DURATION_METRIC]
    if ns <= 0:
        record["counter_validation_error"] = "Profiled range duration must be positive"
        return
    record.update(
        complete=True,
        counter_csv=csv_path.name,
        counter_csv_sha256=_sha256(csv_path),
        decode_dram_read_bytes=values[read],
        decode_dram_write_bytes=values[write],
        decode_dram_bytes_per_token=total / spec["workload"]["batch_size"],
        profiled_range_gpu_ns=ns,
        profiled_range_diagnostic_rate_gb_s=total / ns,
        # Compatibility alias for the existing reporter; not hardware/production bandwidth.
        profiled_range_bandwidth_gb_s=total / ns,
    )


def profile_completed(directory, budget_seconds=360, absolute_end_epoch=None):
    directory = Path(directory).resolve()
    stop = min(time.time() + budget_seconds, absolute_end_epoch or math.inf)
    nsys = shutil.which("nsys")
    ncu = shutil.which("ncu") or next(
        (str(p) for p in sorted(Path("/opt/nvidia/nsight-compute").glob("*/ncu"), reverse=True)),
        None,
    )
    tools = {name: _tool_version(path) for name, path in (("nsys", nsys), ("ncu", ncu))}
    destination = directory / "nsight"
    destination.mkdir(exist_ok=True)
    rows = [r for r in read_jsonl(directory / "results.jsonl") if r.get("status") == "complete"]
    existing = [destination / row["task_id"] / "profile.json" for row in rows]
    if any(path.exists() for path in existing):
        raise ValueError(
            "Nsight captures already exist; use a fresh results directory to preserve raw reports"
        )
    summaries = []
    for index, row in enumerate(rows):
        spec_path = directory / "jobs" / (row["task_id"] + ".json")
        spec = read_json(spec_path)
        out = destination / row["task_id"]
        out.mkdir(exist_ok=True)
        # Allocate fairly to completed recipes; no phase may exceed this row or global deadline.
        row_stop = min(stop, time.time() + max(0, stop - time.time()) / (len(rows) - index))
        private_tmp = out / "tmp"
        private_tmp.mkdir(mode=0o700, exist_ok=True)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=spec["gpu_uuid"],
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TORCHINDUCTOR_COMPILE_THREADS="1",
            PYTHONUNBUFFERED="1",
            TMPDIR=str(private_tmp),
        )
        base = [sys.executable, "scripts/nsight_workload.py", "--spec", str(spec_path)]
        record = {
            "task_id": row["task_id"],
            "configuration_id": row.get("configuration_id"),
            "model": spec["artifact"]["spec"]["id"],
            "recipe": row["configuration"]["recipe"]["id"],
            "purpose": "diagnostic_profile_only",
            "energy_and_latency_excluded_from_frontier": True,
            "bandwidth_diagnostic_only": True,
            "hardware_memory_bandwidth_measurement": False,
            "profiled_range_rate_definition": "DRAM bytes / app-range GPU span, including launch and instrumentation gaps",
            "range_gpu_duration_contains_interkernel_gaps": True,
            "method": METHOD,
            "replay_mode": "app-range",
            "job_spec_sha256": _sha256(spec_path),
            "profiling_source_sha256": _sha256(__file__),
            "guardian_source_sha256": _sha256(Path(__file__).with_name("profiler_guard.py")),
            "workload_source_sha256": _sha256("scripts/nsight_workload.py"),
            "gpu_uuid": spec["gpu_uuid"],
            "tools": tools,
            "warmup_requests": spec["config"]["warmup_requests"],
            "warmup_new_tokens": spec["workload"]["new_tokens"],
            "decode_steps_profiled": 1,
            "absolute_end_epoch": row_stop,
            "complete": False,
        }
        try:
            # Short Systems capture first; reserve the longer Compute replay/warmups.
            if nsys and row_stop - time.time() >= 100:
                record["nsys"] = _run(
                    [
                        nsys,
                        "profile",
                        "--trace=cuda,nvtx",
                        "--sample=none",
                        "--cpuctxsw=none",
                        "--capture-range=cudaProfilerApi",
                        "--capture-range-end=stop",
                        "--force-overwrite=true",
                        "--output",
                        str(out / "timeline"),
                        *base,
                        "--phase=all",
                        "--output",
                        str(out / "timeline-workload.json"),
                    ],
                    out,
                    "nsys",
                    min(40, row_stop - time.time()),
                    env,
                    spec["gpu_uuid"],
                    row_stop,
                )
                if record["nsys"]["returncode"] == 0 and row_stop - time.time() >= 85:
                    record["nsys_stats"] = _run(
                        [
                            nsys,
                            "stats",
                            "--report=cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum",
                            "--format=csv",
                            "--output",
                            str(out / "timeline-summary"),
                            str(out / "timeline.nsys-rep"),
                        ],
                        out,
                        "nsys-stats",
                        min(15, row_stop - time.time()),
                        env,
                        absolute_end_epoch=row_stop,
                    )
            if ncu and row_stop - time.time() >= 80:
                blackwell = row["configuration"]["device"].get("compute_capability", [0])[0] >= 10
                read = READ_METRICS[0] if blackwell else READ_METRICS[1]
                write = WRITE_METRICS[0] if blackwell else WRITE_METRICS[1]
                record["ncu"] = _run(
                    ncu_command(ncu, base, out, read, write),
                    out,
                    "ncu",
                    min(175, row_stop - time.time() - 10),
                    env,
                    spec["gpu_uuid"],
                    row_stop,
                )
                record["ncu"]["method"] = METHOD
                recover_counters(ncu, out, record, spec, read, write, row_stop, env)
            elif ncu:
                record["ncu"] = {"returncode": None, "reason": "insufficient_fixed_workload_budget"}
            else:
                record["ncu"] = {"returncode": None, "reason": "tool_unavailable"}
            if not nsys:
                record["nsys"] = {"returncode": None, "reason": "tool_unavailable"}
        finally:
            write_json(out / "profile.json", record)
            append_jsonl(destination / "profiles.jsonl", record)
            summaries.append(record)
    fields = [
        "task_id",
        "configuration_id",
        "model",
        "recipe",
        "complete",
        "method",
        "decode_dram_read_bytes",
        "decode_dram_write_bytes",
        "decode_dram_bytes_per_token",
        "profiled_range_gpu_ns",
        "profiled_range_diagnostic_rate_gb_s",
        "native_report_sha256",
        "counter_csv_layout",
        "counter_csv_sha256",
    ]
    with (destination / "summary.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
