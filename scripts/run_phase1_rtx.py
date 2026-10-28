#!/usr/bin/env python3
"""Bounded CUDA collector using the shared Phase 1 drivers and official workers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import signal
import statistics
import sys
import threading
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.phase1 import backends as B  # noqa: E402
from harness.phase1 import drivers as D  # noqa: E402


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def energy_record(before, after, seconds, foreign):
    valid = (
        before is not None
        and after is not None
        and after > before
        and seconds >= 0.2
        and not foreign
    )
    return {
        "source": "NVML cumulative GPU-device energy",
        "scope": "whole task window including GPU idle during local tool execution; excludes load/warmup and CPU energy",
        "before_mj": before,
        "after_mj": after,
        "valid": valid,
        "joules": (after - before) / 1000 if valid else None,
        "seconds": seconds,
        "invalid_reason": None
        if valid
        else "missing/nonpositive/coarse counter window or foreign GPU work",
    }


def transfer_overlap(path, start, end):
    if not Path(path).exists():
        return None
    intervals = {}
    for row in jsonl(path):
        key = row.get("transfer_id")
        if row.get("event") == "start":
            intervals[key] = [row["epoch"], float("inf")]
        elif row.get("event") == "end" and key in intervals:
            intervals[key][1] = row["epoch"]
    return any(a <= end and b >= start for a, b in intervals.values())


def load_cases(subset, sets="final"):
    base = ROOT / "benchmarks/phase1"
    manifest = json.loads((base / "manifest.json").read_text())
    for name, wanted in manifest["files_sha256"].items():
        if sha256(base / name) != wanted:
            raise ValueError("Frozen task hash differs: " + name)
    keep = set(json.loads((base / (subset + ".json")).read_text())["task_ids"]) if subset else None
    names = (
        ["single_turn_200", "multi_turn_200"]
        if sets == "final"
        else ["dev_single_turn_20", "dev_multi_turn_20"]
    )
    records = []
    for name in names:
        gold = {r["task_id"]: r for r in jsonl(base / "answers" / (name + ".jsonl"))}
        for record in jsonl(base / (name + ".jsonl")):
            if keep is None or record["task_id"] in keep:
                records.append((name, record, gold[record["task_id"]]))
    order = {
        "bfcl_ast": 0,
        "bfcl_irrelevance": 0,
        "bfcl_multi_turn_state_and_response": 1,
        "tau2_reward_basis": 2,
    }
    return sorted(records, key=lambda x: (order[x[1]["scoring"]], x[0], x[1]["task_id"]))


class GpuMonitor:
    def __init__(self, index, cap, log, server):
        import pynvml as nv

        self.nv, self.server, self.cap = nv, server, cap
        nv.nvmlInit()
        self.handle = nv.nvmlDeviceGetHandleByIndex(index)
        self.pid = server.pid()
        self.peak = self.current = 0
        self.foreign = set()
        self.errors = []
        self.reason = None
        self.done = threading.Event()
        self.log = Path(log).open("a")
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def counter(self):
        try:
            return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.handle)
        except self.nv.NVMLError:
            return None

    def loop(self):
        while not self.done.is_set():
            try:
                processes = self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
                foreign = {p.pid for p in processes if p.pid != self.pid}
                self.foreign.update(foreign)
                values = [
                    p.usedGpuMemory
                    for p in processes
                    if p.pid == self.pid and 0 <= p.usedGpuMemory < 2**62
                ]
                self.current = sum(values)
                self.peak = max(self.peak, self.current)
                device_used = self.nv.nvmlDeviceGetMemoryInfo(self.handle).used
                row = {
                    "epoch": time.time(),
                    "pid": self.pid,
                    "own_bytes": self.current,
                    "device_used_bytes": device_used,
                    "foreign_pids": sorted(foreign),
                    "temperature_c": self.nv.nvmlDeviceGetTemperature(
                        self.handle, self.nv.NVML_TEMPERATURE_GPU
                    ),
                    "sm_clock_mhz": self.nv.nvmlDeviceGetClockInfo(
                        self.handle, self.nv.NVML_CLOCK_SM
                    ),
                    "power_mw": self.nv.nvmlDeviceGetPowerUsage(self.handle),
                }
                self.log.write(json.dumps(row) + "\n")
                self.log.flush()
                if foreign or device_used > self.cap:
                    self.reason = "foreign_gpu_process" if foreign else "vram_cap"
                    if self.server.proc and self.server.proc.poll() is None:
                        self.server.proc.terminate()
            except Exception as exc:
                self.errors.append(type(exc).__name__)
            self.done.wait(0.25)

    def close(self):
        self.done.set()
        self.thread.join(3)
        self.log.close()
        self.nv.nvmlShutdown()


def write_summary(folder, scheduled):
    rows = jsonl(folder / "attempts.jsonl")
    valid = [r for r in rows if r["energy"]["valid"]]
    success = sum(bool(r["success"]) for r in rows)
    total = sum(r["energy"]["joules"] for r in valid)
    summary = {
        "scheduled_tasks": scheduled,
        "attempted_tasks": len(rows),
        "successful_tasks": success,
        "accuracy_percent_over_scheduled": 100 * success / scheduled,
        "complete": len(rows) == scheduled,
        "valid_energy_attempts": len(valid),
        "total_valid_task_gpu_j": total,
        "mean_gpu_j_per_valid_attempt": total / len(valid) if valid else None,
        "amortized_gpu_j_per_success": total / success
        if success and len(valid) == scheduled
        else None,
        "task_latency_p50_s": statistics.median(r["task_latency_s"] for r in rows)
        if rows
        else None,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fields = [
        "task_id",
        "source",
        "category",
        "success",
        "failure",
        "task_latency_s",
        "model_time_s",
        "completion_tokens",
        "prompt_tokens",
        "ttft_first_s",
        "peak_own_nvml_bytes",
        "transfer_overlap",
    ]
    with (folder / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields + ["energy_valid", "gpu_j"], lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{k: row.get(k) for k in fields},
                    "energy_valid": row["energy"]["valid"],
                    "gpu_j": row["energy"]["joules"],
                }
            )
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--models-dir", required=True, type=Path)
    ap.add_argument("--llama-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--absolute-end", required=True, help="ISO timestamp with timezone")
    ap.add_argument("--max-vram-gib", type=float, default=12)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--subset", default="subset_150")
    ap.add_argument("--mode", choices=["on", "off"], default="on")
    ap.add_argument("--warmup-seconds", type=int, default=30)
    ap.add_argument("--sets", choices=["final", "dev"], default="final")
    args = ap.parse_args(argv)
    from datetime import datetime

    end = datetime.fromisoformat(args.absolute_end).timestamp()
    args.out.mkdir(parents=True, exist_ok=False)
    matrix = json.loads((ROOT / "configs/phase1-variants.json").read_text())
    configs = {c["id"]: c for c in matrix["configs"]}
    cases = load_cases(args.subset if args.sets == "final" else None, args.sets)
    B.LLAMA_DIR = str(args.llama_dir)
    B.D065_TIED = ["-ot", r"^token_embd\.weight=CUDA0"]
    stop = {"requested": False, "reason": None, "task_deadline": end, "server": None}

    def terminate(signum=None, frame=None):
        stop.update(
            requested=True, reason="allocation_end" if time.time() >= end else "interrupted"
        )
        server = stop["server"]
        if server and server.proc and server.proc.poll() is None:
            server.proc.terminate()

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)

    def watchdog():
        while not stop["requested"]:
            now = time.time()
            if now >= end:
                terminate()
                return
            if now >= stop["task_deadline"]:
                stop["reason"] = "timeout"
                server = stop["server"]
                if server and server.proc and server.proc.poll() is None:
                    server.proc.terminate()
            time.sleep(0.25)

    threading.Thread(target=watchdog, daemon=True).start()
    source_hashes = {
        name: sha256(ROOT / name)
        for name in [
            "harness/phase1/drivers.py",
            "harness/phase1/backends.py",
            "harness/phase1/toolcalls.py",
            "scripts/run_phase1_rtx.py",
        ]
    }
    (args.out / "session.json").write_text(
        json.dumps(
            {
                "arguments": vars(args),
                "source_sha256": source_hashes,
                "scheduled_ids": [r["task_id"] for _, r, _ in cases],
                "task_manifest_sha256": sha256(ROOT / "benchmarks/phase1/manifest.json"),
                "memory_scope": "NVML GPU-process peak; device-used cap guard",
                "energy_scope": "GPU-device cumulative task window",
                "deployment_label": "CUDA pilot; thermal and transfer conditions recorded separately from M4",
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    for config_id in args.configs.split(","):
        if stop["requested"] or time.time() + 30 >= end:
            break
        cfg = configs[config_id]
        staged = args.models_dir / config_id / "STAGED.json"
        while not staged.exists() and time.time() + 60 < end and not stop["requested"]:
            print("WAITING_FOR_MODEL", config_id, flush=True)
            time.sleep(10)
        if not staged.exists():
            break
        record = json.loads(staged.read_text())
        if (record["repo"], record["revision"]) != (cfg["repo"], cfg["revision"]):
            raise ValueError("Staged checkpoint pin differs")
        for name, item in record["files"].items():
            path = staged.parent / name
            if path.stat().st_size != item["size"] or sha256(path) != item["sha256"]:
                raise ValueError("Staged checkpoint hash differs: " + name)
        key = config_id.replace("m4-", "rtx-", 1) + "__think-" + args.mode
        folder = args.out / key
        folder.mkdir()
        shutil.copy2(__file__, folder / "collector-source.py")
        server = B.LlamaServer(str(folder / "server.log"))
        stop["server"] = server
        monitor = bfcl = tau = None
        meta = {
            "source_config_id": config_id,
            "config": cfg,
            "backend_override": "llama.cpp b11146 CUDA",
            "thinking": args.mode,
            "subset": args.subset,
            "ctx": B.CTX,
            "started_epoch": time.time(),
            "staged_manifest_sha256": sha256(staged),
            "scheduled_tasks": len(cases),
        }
        try:
            template = ROOT / "configs/chat_templates" / (cfg["model"] + ".jinja")
            meta["load_seconds"] = server.start(
                str(staged.parent / cfg["file"]), str(template), cfg["model"] == "lfm25-2.6b"
            )
            meta.update(
                server_cmd=server.cmd,
                runtime_version=server.version(),
                template_sha256=sha256(template),
            )
            monitor = GpuMonitor(
                args.device, int(args.max_vram_gib * 1024**3), folder / "nvml-samples.jsonl", server
            )
            meta["device"] = {
                "name": str(monitor.nv.nvmlDeviceGetName(monitor.handle)),
                "uuid": str(monitor.nv.nvmlDeviceGetUUID(monitor.handle)),
                "driver": str(monitor.nv.nvmlSystemGetDriverVersion()),
                "total_bytes": monitor.nv.nvmlDeviceGetMemoryInfo(monitor.handle).total,
                "max_vram_bytes": monitor.cap,
            }
            bfcl = D.Worker(".venv-bfcl", "bfcl_worker.py", str(folder / "bfcl_worker.log"))
            bfcl.call(op="ping")
            tkw = {} if cfg["model"] == "lfm25-2.6b" else {"enable_thinking": args.mode == "on"}
            until = min(time.time() + args.warmup_seconds, end)
            import urllib.request

            while time.time() < until and not stop["requested"]:
                body = json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Count from one to one hundred."}],
                        "max_tokens": 128,
                        "temperature": 0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                ).encode()
                with urllib.request.urlopen(
                    urllib.request.Request(
                        f"http://127.0.0.1:{server.port}/v1/chat/completions",
                        body,
                        {"Content-Type": "application/json"},
                    ),
                    timeout=60,
                ) as response:
                    response.read()
            meta["warmup_finished_epoch"] = time.time()
            (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
            print("MEASUREMENT_STARTED", key, flush=True)
            for set_name, rec, gold in cases:
                if stop["requested"] or monitor.reason or time.time() >= end:
                    break
                if rec["source"] == "tau2_bench" and tau is None:
                    marker = ROOT / "runtime/tau2-ready"
                    while not marker.exists() and not stop["requested"] and time.time() < end:
                        print("WAITING_FOR_TAU2_ADMISSION", key, flush=True)
                        time.sleep(5)
                    if not marker.exists():
                        break
                    tau = D.Worker(".venv-tau2", "tau2_worker.py", str(folder / "tau2_worker.log"))
                    tau.call(op="ping")
                stop.update(reason=None, task_deadline=min(end, time.time() + D.TASK_WALL_CAP_S))
                server.reset_cache()
                ctx = D.Ctx(server, tkw, bfcl, tau)
                ctx.deadline = stop["task_deadline"]
                t0 = time.time()
                before = monitor.counter()
                try:
                    if rec["scoring"] in ("bfcl_ast", "bfcl_irrelevance"):
                        result = D.run_bfcl_single(ctx, rec, gold)
                    elif rec["source"] == "bfcl_v4":
                        result = D.run_bfcl_multi(ctx, rec, gold, key + "__" + rec["task_id"])
                    else:
                        result = D.run_telecom(ctx, rec, gold, key + "__" + rec["task_id"])
                except D.TaskEnd as exc:
                    result = {
                        "success": False,
                        "failure": exc.failure,
                        "score": {"detail": exc.detail},
                    }
                except Exception as exc:
                    result = {
                        "success": False,
                        "failure": stop["reason"] or monitor.reason or "runtime_error",
                        "score": {"detail": f"{type(exc).__name__}: {exc}"[:1500]},
                    }
                after = monitor.counter()
                t1 = time.time()
                steps = ctx.steps
                row = {
                    "config": key,
                    "model": cfg["model"],
                    "runtime": "llama.cpp b11146 CUDA",
                    "thinking": args.mode,
                    "task_id": rec["task_id"],
                    "source": rec["source"],
                    "category": rec["source_category"],
                    "set": set_name,
                    **result,
                    "t_start": t0,
                    "t_end": t1,
                    "task_latency_s": t1 - t0,
                    "model_time_s": sum(s.get("latency_s") or 0 for s in steps),
                    "prompt_tokens": sum(s.get("prompt_tokens") or 0 for s in steps),
                    "completion_tokens": sum(s.get("completion_tokens") or 0 for s in steps),
                    "ttft_first_s": steps[0].get("ttft_s") if steps else None,
                    "n_calls": len(steps),
                    "peak_own_nvml_bytes": monitor.peak,
                    "foreign_pids": sorted(monitor.foreign),
                    "energy": energy_record(before, after, t1 - t0, monitor.foreign),
                    "transfer_overlap": transfer_overlap(ROOT / "transfers.jsonl", t0, t1),
                    "steps": steps,
                }
                with (folder / "attempts.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                with (folder / "transcripts.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps({"task_id": rec["task_id"], "transcript": ctx.transcript}) + "\n"
                    )
                summary = write_summary(folder, len(cases))
                print(
                    "TASK",
                    key,
                    rec["task_id"],
                    result["success"],
                    result.get("failure"),
                    round(t1 - t0, 2),
                    "progress",
                    summary["attempted_tasks"],
                    "/",
                    len(cases),
                    flush=True,
                )
                if result.get("failure") in ("runtime_error", "allocation_end", "timeout"):
                    break
        except Exception as exc:
            meta["infrastructure_error"] = f"{type(exc).__name__}: {exc}"[:3000]
            print("CONFIG_ERROR", key, meta["infrastructure_error"], flush=True)
        finally:
            if monitor:
                meta.update(
                    peak_own_nvml_bytes=monitor.peak,
                    foreign_pids=sorted(monitor.foreign),
                    guard_reason=monitor.reason,
                    sampler_errors=monitor.errors,
                )
                monitor.close()
            server.stop()
            for worker in (bfcl, tau):
                if worker:
                    worker.close()
            stop["server"] = None
            meta["finished_epoch"] = time.time()
            (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
            write_summary(folder, len(cases))
            exports = ROOT / "exports"
            exports.mkdir(exist_ok=True)
            with zipfile.ZipFile(
                exports / (args.out.name + "__" + key + ".zip"), "w", zipfile.ZIP_DEFLATED
            ) as archive:
                for path in folder.rglob("*"):
                    if path.is_file():
                        archive.write(path, str(path.relative_to(args.out)))
            print("CONFIG_EXPORTED", key, flush=True)


if __name__ == "__main__":
    main()
