"""Stream models to one GPU consumer, then ZIP and retrieve the measurements.

The dry run is offline. Real execution requires the explicit booking date and
permitted VRAM; authentication uses SSH keys or an existing SSH control socket.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import re
import shlex
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_frontier.common import append_jsonl, file_hash, read_json, write_json  # noqa: E402
from quant_frontier.exporting import verify_metrics_zip  # noqa: E402
from quant_frontier.runner import source_digest, validate_artifacts  # noqa: E402
from quant_frontier.slot import slot_window  # noqa: E402
from quant_frontier.staging import bundle  # noqa: E402


class Remote:
    def __init__(self, host, port, socket):
        options = [
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=2",
            "-o",
            "ControlMaster=auto",
            "-o",
            "ControlPersist=600",
            "-o",
            f"ControlPath={socket}",
        ]
        self.ssh = ["ssh", "-p", str(port), *options, host]
        self.scp = ["scp", "-P", str(port), *options]
        self.host = host
        self.anchor = None

    def command(self, command, timeout=30, capture=False):
        return subprocess.run(
            self.ssh + [command],
            check=True,
            text=True,
            capture_output=capture,
            timeout=max(1, timeout),
        )

    def sync_clock(self):
        before = time.monotonic()
        response = self.command("date +%s", capture=True)
        now = float(response.stdout.strip())
        # Use the request start to conservatively include SSH round-trip time.
        self.anchor = now, before
        return self.now()

    def now(self):
        if self.anchor is None:
            raise RuntimeError("Server clock has not been synchronized")
        epoch, monotonic = self.anchor
        return epoch + time.monotonic() - monotonic

    def copy(self, sources, destination, timeout, recursive=False):
        command = (
            self.scp
            + (["-r"] if recursive else [])
            + [str(p) for p in sources]
            + [f"{self.host}:{destination}"]
        )
        subprocess.run(command, check=True, timeout=max(1, timeout))

    def fetch(self, sources, destination, timeout):
        subprocess.run(
            self.scp + [f"{self.host}:{s}" for s in sources] + [str(destination)],
            check=True,
            timeout=max(1, timeout),
        )


def check_location(host, directory, session):
    if not re.fullmatch(r"[A-Za-z0-9_.@-]+", host) or host.startswith("-"):
        raise ValueError("Invalid SSH host")
    if (
        not re.fullmatch(r"[A-Za-z0-9_./-]+", directory)
        or ".." in Path(directory).parts
        or directory.startswith("-")
    ):
        raise ValueError("Invalid remote directory")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session):
        raise ValueError("Invalid session identifier")


def select_flavor(nvidia_smi):
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", nvidia_smi)
    if not match:
        raise ValueError(
            "Cannot identify driver CUDA support; specify --wheel-flavor after probing"
        )
    version = tuple(map(int, match.groups()))
    if "blackwell" in nvidia_smi.lower():
        if version < (12, 8):
            raise ValueError("Blackwell needs a compatible CUDA 12.8 driver/runtime")
        return "cu128"
    if version >= (12, 6):
        return "cu126"
    if version >= (11, 8):
        return "cu118"
    raise ValueError("Driver support is below the prepared runtime options")


def copy_budget(now, benchmark_end, model_budget, estimated_seconds=0):
    # Leave 60 seconds for publishing/receipts plus the consumer's 30-second guard.
    return max(0, benchmark_end - now - model_budget - 90 - estimated_seconds)


def compatible_runtime(info, flavor):
    expected_torch = {"cu126": "2.8.0+cu126", "cu118": "2.7.1+cu118", "cu128": "2.8.0+cu128"}[
        flavor
    ]
    requirements = {
        line.split("==")[0]: line.split("==")[1]
        for line in (ROOT / "requirements/runtime.txt").read_text().splitlines()
        if "==" in line
    }
    requirements.pop("matplotlib", None)
    return (
        tuple(info.get("python", [0, 0])) >= (3, 11)
        and info.get("packages", {}).get("torch") == expected_torch
        and all(info["packages"].get(name) == version for name, version in requirements.items())
    )


def verified_staged(remote, directory, entries):
    """Reuse an earlier upload only after checking every expected byte and hash."""
    code = (
        "import hashlib,json,pathlib,sys\n"
        f"root=pathlib.Path({directory!r})\n"
        f"entries=json.loads({json.dumps(entries)!r})\n"
        "for item in entries:\n"
        " p=root/item['path']\n"
        " if not p.is_file() or p.stat().st_size != item['bytes']: sys.exit(1)\n"
        " with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()\n"
        " if digest != item['sha256']: sys.exit(1)\n"
    )
    try:
        remote.command(f"python3 -c {shlex.quote(code)}", timeout=120, capture=True)
        return True
    except subprocess.SubprocessError:
        return False


def execute(args, plan, manifest):
    start, end = plan["start_epoch"], plan["end_epoch"]
    local_epoch = dt.datetime.now(dt.UTC).timestamp()
    if local_epoch < start:
        raise ValueError("Allocation has not started; invoke this at 18:00 IST")
    if local_epoch >= end:
        raise ValueError("Allocation has ended")
    session_id = plan["session_id"]
    local = ROOT / "results" / "remote" / session_id
    local.mkdir(parents=True, exist_ok=True)
    remote = Remote(args.host, args.port, str(ROOT / ".cache" / f"ssh-{session_id}.sock"))
    server_now = remote.sync_clock()
    if not start <= server_now < end:
        raise ValueError("Server clock is outside the assigned 18:00–20:00 IST slot")
    benchmark_end = plan["benchmark_end_epoch"]
    probe = remote.command(
        "uname -m; getconf GNU_LIBC_VERSION; nvidia-smi; nvidia-smi --query-gpu=name --format=csv,noheader",
        capture=True,
    )
    (local / "initial-probe.log").write_text(probe.stdout + probe.stderr)
    if not probe.stdout.startswith("x86_64\n"):
        raise ValueError("Prepared runtime requires Linux x86_64")
    flavor = args.wheel_flavor if args.wheel_flavor != "auto" else select_flavor(probe.stdout)
    existing_python = None
    probe_code = (
        "import importlib.metadata as m,json,sys\n"
        "names=['torch','transformers','accelerate','bitsandbytes','nvidia-ml-py','numpy','huggingface-hub']\n"
        "packages={}\n"
        "for name in names:\n"
        " try: packages[name]=m.version(name)\n"
        " except m.PackageNotFoundError: packages[name]=None\n"
        "print(json.dumps({'python':list(sys.version_info[:2]),'executable':sys.executable,'packages':packages}))\n"
    )
    try:
        response = remote.command(
            f"{shlex.quote(args.remote_python or 'python3')} -c {shlex.quote(probe_code)}",
            capture=True,
        )
        info = json.loads(response.stdout)
        if compatible_runtime(info, flavor):
            existing_python = info["executable"]
            print("Using the server's matching runtime; skipping wheelhouse transfer", flush=True)
    except (subprocess.SubprocessError, ValueError, KeyError):
        pass
    wheels = ROOT / "dist/wheels" / flavor
    if not (wheels / "manifest.json").is_file():
        raise ValueError(f"Wheelhouse {flavor} is not ready")
    root = args.remote_dir
    session = f"results/{session_id}"
    artifacts = f"artifacts/{session_id}"
    remote.command(
        f"mkdir -p {root}/{session}/inbox {root}/{session}/transfers {root}/{artifacts}/incoming {root}/{artifacts}/models {root}/dist/wheels"
    )
    previous = remote.command(
        f"test -f {root}/{session}/controller.pid && kill -0 $(cat {root}/{session}/controller.pid) 2>/dev/null && echo running || true",
        capture=True,
    )
    if previous.stdout.strip():
        raise ValueError(
            "A controller already runs for this session; monitor it instead of replacing its code"
        )
    archive = bundle(ROOT, ROOT / "dist/quant-frontier-code.tar.gz")
    remote.copy([archive], f"{root}/dist/", 60)
    remote.command(
        f"printf '%s  %s\\n' {file_hash(archive)} {root}/dist/{archive.name} | sha256sum -c - && "
        f"tar -xzf {root}/dist/{archive.name} -C {root} --exclude=AGENTS.md --exclude=SERVER_SESSION.md && "
        f"(test -e {root}/AGENTS.md || tar -xzf {root}/dist/{archive.name} -C {root} AGENTS.md) && "
        f"(test -e {root}/SERVER_SESSION.md || tar -xzf {root}/dist/{archive.name} -C {root} SERVER_SESSION.md)"
    )
    remote.copy([ROOT / "artifacts/data"], f"{root}/{artifacts}/", 60, recursive=True)
    runtime = ROOT / "dist/python-runtime.tar.gz"
    remote.copy(
        [runtime, Path(str(runtime) + ".sha256"), Path(str(runtime) + ".json")],
        f"{root}/dist/",
        120,
    )
    # Runtime first; its installation overlaps the first model transfer.
    if existing_python is None:
        wheel_entries = [
            {**entry, "path": entry["file"]} for entry in read_json(wheels / "manifest.json")
        ]
        if verified_staged(remote, f"{root}/dist/wheels/{flavor}", wheel_entries):
            print("Reusing the verified staged wheelhouse", flush=True)
            remote.copy([wheels / "manifest.json"], f"{root}/dist/wheels/{flavor}/", 30)
        else:
            remote.copy(
                [wheels],
                f"{root}/dist/wheels/",
                max(1, copy_budget(remote.now(), benchmark_end, args.model_budget_seconds)),
                recursive=True,
            )
    spec = {
        **plan,
        "session_dir": session,
        "artifacts": artifacts,
        "config": "configs/pilot.json",
        "max_vram_gib": args.max_vram_gib,
        "device_index": args.device_index,
        "wheel_flavor": flavor,
        "existing_python": existing_python,
        "source_digest": source_digest(),
        "nsight": True,
        "vram_cap_provenance": "self-imposed conservative cap; administrative quota unknown",
        "concurrent_transfer_policy": "one CPU/network uploader overlaps one GPU benchmark consumer",
    }
    spec_file = local / "slot.json"
    write_json(spec_file, spec)
    remote.copy([spec_file], f"{root}/{session}/", 30)
    worker_started = False
    log_stream = None
    try:
        seconds = int(benchmark_end - remote.now())
        if seconds < args.model_budget_seconds + 30:
            raise RuntimeError("Setup left insufficient time for one complete model budget")
        # stream.sh owns a process group and records its PID for deadline cleanup.
        worker_started = True
        remote.command(
            f"cd {root} || exit 1\n"
            f"nohup env WHEEL_FLAVOR={flavor} QF_EXISTING_PYTHON={shlex.quote(existing_python or '')} "
            f"bash scripts/remote/stream.sh {session}/slot.json {int(benchmark_end)} "
            f"> {session}/controller.log 2>&1 < /dev/null &\n"
        )
        for _ in range(50):
            started = remote.command(
                f"test -f {root}/{session}/controller.pid && kill -0 $(cat {root}/{session}/controller.pid) 2>/dev/null && echo running || true",
                capture=True,
            )
            if started.stdout.strip():
                break
            time.sleep(0.2)
        else:
            raise RuntimeError("Remote controller failed to start; inspect controller.log")
        log_stream = subprocess.Popen(
            remote.ssh
            + [
                f"cd {root} && tail --pid=$(cat {session}/controller.pid) --sleep-interval=1 -n +1 -F {session}/controller.log"
            ]
        )
        throughput = None
        uploaded = []
        for model_id in plan["model_order"]:
            remote.sync_clock()
            alive = remote.command(
                f"test -f {root}/{session}/controller.pid && kill -0 $(cat {root}/{session}/controller.pid) 2>/dev/null && echo running || true",
                capture=True,
            )
            if not alive.stdout.strip():
                print("Controller has stopped; finalizing the available measurements", flush=True)
                break
            size = sum(item["bytes"] for item in manifest["models"][model_id]["files"])
            estimate = 0 if throughput is None else size / throughput * 1.25
            available = copy_budget(remote.now(), benchmark_end, args.model_budget_seconds)
            if available <= estimate:
                append_jsonl(
                    local / "transport-events.jsonl",
                    {
                        "model": model_id,
                        "event": "skipped_transfer_budget",
                        "server_epoch": remote.now(),
                        "estimated_seconds": estimate,
                    },
                )
                continue
            # Completed markers are immutable. An interrupted SCP stays in incoming/.
            began = remote.now()
            print(
                f"UPLOAD {model_id}: {size / 1e9:.2f} GB; GPU consumes earlier arrivals concurrently",
                flush=True,
            )
            try:
                model_entries = [
                    {**entry, "path": str(Path(entry["path"]).relative_to(f"models/{model_id}"))}
                    for entry in manifest["models"][model_id]["files"]
                ]
                if verified_staged(
                    remote, f"{root}/{artifacts}/incoming/{model_id}", model_entries
                ):
                    print(f"Reusing verified pre-upload: {model_id}", flush=True)
                else:
                    remote.copy(
                        [ROOT / "artifacts/models" / model_id],
                        f"{root}/{artifacts}/incoming/",
                        available,
                        recursive=True,
                    )
                remote.command(
                    f"test ! -e {root}/{artifacts}/models/{model_id} && mv {root}/{artifacts}/incoming/{model_id} {root}/{artifacts}/models/{model_id}"
                )
                receipt = {
                    "model": model_id,
                    "bytes": size,
                    "started_server_epoch": began,
                    "finished_server_epoch": remote.now(),
                    "state": "uploaded",
                }
                frozen = {**manifest, "models": {model_id: manifest["models"][model_id]}}
                local_manifest = local / f"{model_id}.json"
                write_json(local_manifest, frozen)
                remote.copy([local_manifest], f"{root}/{session}/inbox/{model_id}.json.tmp", 30)
                remote.command(
                    f"mv {root}/{session}/inbox/{model_id}.json.tmp {root}/{session}/inbox/{model_id}.json"
                )
                receipt_file = local / f"{model_id}.receipt.json"
                write_json(receipt_file, receipt)
                remote.copy([receipt_file], f"{root}/{session}/transfers/", 30)
                append_jsonl(local / "transport-events.jsonl", receipt)
                elapsed = max(remote.now() - began, 0.001)
                throughput = (
                    size / elapsed if throughput is None else min(throughput, size / elapsed)
                )
                uploaded.append(model_id)
            except (subprocess.SubprocessError, OSError) as exc:
                append_jsonl(
                    local / "transport-events.jsonl",
                    {
                        "model": model_id,
                        "event": "upload_failed",
                        "reason": type(exc).__name__,
                        "server_epoch": remote.now(),
                    },
                )
                print(f"UPLOAD FAILED {model_id}; incomplete files remain unpublished", flush=True)
        closed = local / "uploads-closed.json"
        write_json(closed, {"uploaded": uploaded, "server_epoch": remote.now()})
        remote.copy([closed], f"{root}/{session}/", 30)
        while remote.now() < benchmark_end + 6:
            response = remote.command(
                f"cat {root}/{session}/status.json 2>/dev/null || true", capture=True
            )
            if response.stdout.strip() and json.loads(response.stdout)["state"] == "done":
                break
            # No running controller also ends the wait after a bootstrap failure.
            response = remote.command(
                f"test -f {root}/{session}/controller.pid && kill -0 $(cat {root}/{session}/controller.pid) 2>/dev/null && echo running || true",
                capture=True,
            )
            if not response.stdout.strip():
                break
            time.sleep(min(15, max(0.1, benchmark_end + 6 - remote.now())))
            remote.sync_clock()
    finally:
        if log_stream is not None:
            log_stream.terminate()
            try:
                log_stream.wait(timeout=5)
            except subprocess.TimeoutExpired:
                log_stream.kill()
                log_stream.wait()
        if worker_started:
            stop_code = (
                "import os,pathlib,signal,time,contextlib\n"
                "p=pathlib.Path(" + repr(session + "/controller.pid") + ")\n"
                "pid=int(p.read_text()) if p.exists() else 0\n"
                "if pid:\n"
                " leader=pathlib.Path(f'/proc/{pid}/cmdline')\n"
                " ours=not leader.exists() or b'scripts/remote/stream.sh' in leader.read_bytes()\n"
                " if ours:\n"
                "  with contextlib.suppress(ProcessLookupError): os.killpg(pid,signal.SIGTERM)\n"
                "  time.sleep(5)\n"
                "  with contextlib.suppress(ProcessLookupError): os.killpg(pid,signal.SIGKILL)\n"
            )
            with contextlib.suppress(subprocess.SubprocessError):
                remote.command(
                    f"cd {root} && python-runtime/bin/python3.12 -c {shlex.quote(stop_code)}",
                    timeout=15,
                )
            time.sleep(6)
        # Export remains stdlib-only, so even a failed dependency installation is recoverable.
        if remote.now() < end - 60:
            remote.copy(
                [local / "transport-events.jsonl"]
                if (local / "transport-events.jsonl").exists()
                else [spec_file],
                f"{root}/{session}/",
                30,
            )
            output = f"{session}/metrics.zip"
            remote.command(
                f"cd {root} && PYTHONPATH=src python-runtime/bin/python3.12 -m quant_frontier export {session} --recover --output {output}",
                timeout=min(90, end - remote.now() - 30),
            )
            for attempt in range(2):
                try:
                    remote.fetch(
                        [f"{root}/{output}", f"{root}/{output}.json"],
                        local,
                        timeout=min(120, end - remote.now() - 20),
                    )
                    verify_metrics_zip(local / "metrics.zip")
                    with zipfile.ZipFile(local / "metrics.zip") as archive:
                        archive.extractall(local / "unpacked")
                    print(f"VERIFIED METRICS: {local / 'metrics.zip'}", flush=True)
                    local_python = ROOT / ".venv/bin/python"
                    if local_python.is_file():
                        subprocess.run(
                            [
                                str(local_python),
                                "-m",
                                "quant_frontier",
                                "analyze",
                                str(local / "unpacked"),
                                "--plots",
                            ],
                            check=False,
                        )
                    break
                except (subprocess.SubprocessError, ValueError, OSError):
                    if attempt == 1 or remote.now() >= end - 40:
                        raise
        else:
            raise RuntimeError("Allocation nearly ended; metrics remain on the server for recovery")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot-date", required=True)
    parser.add_argument("--max-vram-gib", type=float, required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--host", default="team05@10.4.25.63")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--remote-dir", default="quant-frontier")
    parser.add_argument("--session", default=None)
    parser.add_argument(
        "--remote-python",
        default=None,
        help="Probe this server interpreter before copying offline wheels",
    )
    parser.add_argument(
        "--wheel-flavor", choices=["auto", "cu126", "cu118", "cu128"], default="auto"
    )
    parser.add_argument("--model-budget-seconds", type=int, default=900)
    parser.add_argument("--max-job-seconds", type=int, default=420)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    session_id = args.session or f"slot-{args.slot_date.replace('-', '')}-1800"
    check_location(args.host, args.remote_dir, session_id)
    if args.max_vram_gib <= 0 or args.model_budget_seconds < 120 or args.max_job_seconds < 30:
        parser.error("Provide positive VRAM and sensible model/job budgets")
    start, end = slot_window(args.slot_date)
    manifest = read_json(ROOT / "artifacts/manifest.json")
    order = read_json(ROOT / "configs/slot.json")["model_order"]
    validate_artifacts(ROOT / "artifacts", order, deep=False)
    plan = {
        "session_id": session_id,
        "slot_date": args.slot_date,
        "timezone": "Asia/Kolkata",
        "start_epoch": start,
        "end_epoch": end,
        "benchmark_end_epoch": end - 600,
        "model_budget_seconds": args.model_budget_seconds,
        "max_job_seconds": args.max_job_seconds,
        "model_order": order,
        "transfer_mode": "runtime first, then one completed model at a time while GPU runs",
        "final_export": "verified metrics ZIP copied to local before 20:00 IST",
    }
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    (ROOT / ".cache").mkdir(exist_ok=True)
    with (ROOT / ".cache" / f"{session_id}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, plan, manifest)


if __name__ == "__main__":
    main()
