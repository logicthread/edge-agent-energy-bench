"""Hardware detection does not require Torch or a GPU installation."""

from __future__ import annotations

import csv
import importlib.metadata
import platform
import subprocess
import sys


def package_versions():
    out = {"python": platform.python_version()}
    for name in [
        "torch",
        "transformers",
        "bitsandbytes",
        "accelerate",
        "nvidia-ml-py",
        "numpy",
        "huggingface-hub",
    ]:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def detect():
    out = {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "packages": package_versions(),
        "gpus": [],
    }
    fields = ["index", "uuid", "name", "memory.total", "memory.free", "driver_version"]
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        for row in csv.reader(proc.stdout.splitlines()):
            gpu = dict(zip(fields, [x.strip() for x in row], strict=True))
            gpu["total_bytes"] = int(float(gpu.pop("memory.total")) * 1024**2)
            gpu["free_bytes"] = int(float(gpu.pop("memory.free")) * 1024**2)
            out["gpus"].append(gpu)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        out["nvidia_detection"] = str(exc)
    if sys.platform == "darwin":
        for key, query in [("chip", "machdep.cpu.brand_string"), ("memory_bytes", "hw.memsize")]:
            result = subprocess.run(["sysctl", "-n", query], capture_output=True, text=True)
            out[key] = result.stdout.strip()
        out["apple_metal_candidate"] = platform.machine() == "arm64"
        out["apple_probe_status"] = "not_implemented"
    return out
