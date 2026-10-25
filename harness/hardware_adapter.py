"""Dependency-free hardware selection; installation and benchmarking are explicit steps."""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUDA_PROJECT = ROOT / "adapters/quant-frontier"
APPLE_MODELS = {
    "smollm3-3b": "smollm3",
    "falcon3-3b": "falcon3",
    "granite4-micro": "granite4micro",
    "phi4-mini": "phi4mini",
    "qwen3-4b": "qwen3",
}


def command_output(argv):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=True)
    return result.stdout.strip()


def probe(run=command_output, environ=None, system=None, machine=None):
    """Probe hardware without importing Torch, loading models, or downloading anything."""
    environ = os.environ if environ is None else environ
    result = {
        "system": system or platform.system(),
        "machine": machine or platform.machine(),
        "gpus": [],
        "cuda_visible_devices": environ.get("CUDA_VISIBLE_DEVICES"),
        "warnings": [],
    }
    if result["system"] == "Darwin":
        for key, field in [("chip", "machdep.cpu.brand_string"), ("memory_bytes", "hw.memsize")]:
            try:
                value = run(["sysctl", "-n", field])
                result[key] = int(value) if key == "memory_bytes" else value
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                result["warnings"].append(f"Cannot query {field}: {exc}")
        return result
    fields = ["index", "uuid", "name", "memory.total", "memory.free", "driver_version"]
    try:
        text = run(
            [
                "nvidia-smi",
                "--query-gpu=" + ",".join(fields + ["compute_cap"]),
                "--format=csv,noheader,nounits",
            ]
        )
        with_cap = True
    except (OSError, subprocess.SubprocessError):
        try:
            text = run(
                ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
            )
            with_cap = False
        except (OSError, subprocess.SubprocessError) as exc:
            result["warnings"].append(f"NVIDIA query unavailable: {exc}")
            return result
    try:
        for row in csv.reader(text.splitlines()):
            gpu = dict(
                zip(
                    fields + (["compute_cap"] if with_cap else []),
                    (cell.strip() for cell in row),
                    strict=True,
                )
            )
            gpu["index"] = int(gpu["index"])
            gpu["total_bytes"] = int(float(gpu.pop("memory.total")) * 1024**2)
            gpu["free_bytes"] = int(float(gpu.pop("memory.free")) * 1024**2)
            result["gpus"].append(gpu)
    except (ValueError, KeyError) as exc:
        result["gpus"] = []
        result["warnings"].append(f"Malformed NVIDIA query: {exc}")
    return result


def visible_gpus(hardware):
    """Respect physical indices/UUIDs granted by a scheduler; never widen visibility."""
    gpus, visibility = hardware["gpus"], hardware.get("cuda_visible_devices")
    if visibility is None:
        return gpus
    tokens = [item.strip() for item in visibility.split(",") if item.strip()]
    if not tokens or tokens == ["-1"]:
        return []
    selected = []
    for token in tokens:
        matches = [
            gpu
            for gpu in gpus
            if token == str(gpu["index"])
            or (token.startswith("GPU-") and gpu["uuid"].startswith(token))
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Cannot resolve CUDA_VISIBLE_DEVICES entry {token!r}; MIG requires manual setup"
            )
        if matches[0] in selected:
            raise ValueError("Duplicate CUDA_VISIBLE_DEVICES entries")
        selected.append(matches[0])
    return selected


def choose(hardware, backend="auto", device_index=None, memory_budget_gib=None):
    if memory_budget_gib is not None and (
        not math.isfinite(memory_budget_gib) or memory_budget_gib <= 0
    ):
        raise ValueError("Memory budget must be a finite positive GiB value")
    apple = hardware["system"] == "Darwin" and hardware["machine"] in {"arm64", "aarch64"}
    if backend in {"mlx", "mps"} or (backend == "auto" and apple):
        if not apple:
            raise ValueError("MLX/MPS profiles require Apple-silicon macOS")
        if device_index is not None:
            raise ValueError(
                "--device-index is a physical NVIDIA index, not an Apple device selector"
            )
        total = hardware.get("memory_bytes")
        if memory_budget_gib and total and memory_budget_gib * 1024**3 > total:
            raise ValueError("Requested budget exceeds physical unified memory")
        return {
            "id": "apple-mps" if backend == "mps" else "apple-mlx",
            "backend": "mps" if backend == "mps" else "mlx",
            "recipes": ["bf16", "nf4"] if backend == "mps" else ["mlx-bf16", "mlx-q8", "mlx-q4"],
            "energy_source": "IOReport GPU energy-model channel; PSTR system energy separate",
            "energy_status": "requires compiled calib and verified sensor access",
            "memory_budget_gib": memory_budget_gib,
            "memory_enforcement": "observed_only; allocator/physical-footprint scopes differ from CUDA",
            "runtime_smoke_test_required": True,
        }
    if hardware["system"] != "Linux" or hardware["machine"] not in {"x86_64", "AMD64"}:
        raise ValueError(
            "Packaged CUDA setup supports Linux x86_64; other platforms need a separate runtime profile"
        )
    gpus = visible_gpus(hardware)
    matches = gpus if device_index is None else [g for g in gpus if g["index"] == device_index]
    if not matches:
        raise ValueError("No permitted NVIDIA device found; CPU energy results are not substituted")
    gpu = matches[0]
    if memory_budget_gib and memory_budget_gib * 1024**3 > gpu["total_bytes"]:
        raise ValueError("Requested budget exceeds physical device memory")
    try:
        driver_major = int(gpu["driver_version"].split(".")[0])
    except ValueError as exc:
        raise ValueError("Cannot choose a CUDA wheel without a known driver version") from exc
    try:
        capability = float(gpu.get("compute_cap", "nan"))
    except ValueError:
        capability = math.nan
    blackwell = capability >= 10 or "blackwell" in gpu["name"].lower()
    if blackwell:
        if driver_major < 570:
            raise ValueError(
                "Blackwell profile requires a driver compatible with the packaged CUDA 12.8 runtime"
            )
        flavor = "cu128"
    elif driver_major >= 560:
        flavor = "cu126"
    elif driver_major >= 520:
        flavor = "cu118"
    else:
        raise ValueError("Driver is too old for the packaged CUDA profiles")
    return {
        "id": "nvidia-" + flavor,
        "backend": "cuda",
        "wheel_flavor": flavor,
        "device": gpu,
        "torch_visible_index": gpus.index(gpu),
        "recipes": ["auto16", "nf4"],
        "energy_source": "NVML GPU-device cumulative energy",
        "energy_status": "counter support and isolation checked by the benchmark worker",
        "memory_budget_gib": memory_budget_gib,
        "memory_enforcement": "Torch allocator cap plus sampled process memory; no platform isolation guarantee",
        "runtime_smoke_test_required": True,
    }


def select_models(selection, backend):
    registry = json.loads((CUDA_PROJECT / "configs/models.json").read_text())
    models = registry["models"]
    if selection in {"proposal", "qat"}:
        wanted = [m["id"] for m in models if m["group"] == selection]
    elif selection == "all":
        wanted = [m["id"] for m in models]
    else:
        wanted = list(dict.fromkeys(selection.split(",")))
    if set(wanted) - {m["id"] for m in models}:
        raise ValueError("Unknown model selection")
    if backend != "cuda" and set(wanted) - set(APPLE_MODELS):
        raise ValueError(
            "Apple reproduction supports the five proposal models; Gemma pair requires a new Apple loader"
        )
    return wanted


def setup_commands(profile):
    """Return argv lists. They are written as instructions, never run by configure."""
    if profile["backend"] == "cuda":
        env = CUDA_PROJECT / ".venv"
        py = str(env / "bin/python")
        flavor = profile["wheel_flavor"]
        return [
            ["python3.12", "-m", "venv", str(env)],
            [
                py,
                "-m",
                "pip",
                "install",
                "-r",
                str(CUDA_PROJECT / f"requirements/torch-{flavor}.txt"),
                "--index-url",
                f"https://download.pytorch.org/whl/{flavor}",
            ],
            [
                py,
                "-m",
                "pip",
                "install",
                "-e",
                str(CUDA_PROJECT) + "[stage,gpu,plots,dev]",
                "-r",
                str(CUDA_PROJECT / "requirements/analysis.txt"),
            ],
        ]
    commands = [
        ["python3.12", "-m", "venv", str(ROOT / ".venv-repro")],
        [
            str(ROOT / ".venv-repro/bin/python"),
            "-m",
            "pip",
            "install",
            "-r",
            str(ROOT / "repro/requirements.txt"),
            "-e",
            str(CUDA_PROJECT) + "[stage]",
        ],
        [
            "clang++",
            "-std=c++17",
            "-O2",
            "-fobjc-arc",
            str(ROOT / "tools/energy_calib/calib.mm"),
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "IOKit",
            "-o",
            str(ROOT / "tools/energy_calib/calib"),
        ],
    ]
    if profile["backend"] == "mlx":
        commands += [
            ["python3.12", "-m", "venv", str(ROOT / ".venv-mlx")],
            [
                str(ROOT / ".venv-mlx/bin/python"),
                "-m",
                "pip",
                "install",
                "-r",
                str(ROOT / "configs/adapter/apple-mlx-requirements.txt"),
            ],
        ]
    return commands


def write_selection(output, hardware, profile, models):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(
            "Selection already exists; use a new output directory to preserve its identity"
        )
    config = json.loads((CUDA_PROJECT / "configs/pilot.json").read_text())
    config.update(
        name="hardware-adapter-pilot", pairs=[{"models": models, "recipes": profile["recipes"]}]
    )
    setup = setup_commands(profile)
    selection = {
        "schema_version": 1,
        "repository_root": str(ROOT),
        "hardware": hardware,
        "profile": profile,
        "models": models,
        "configuration": config
        if profile["backend"] == "cuda"
        else {
            "backend": profile["backend"],
            "models": [APPLE_MODELS[m] for m in models],
            "formats": profile["recipes"],
            "batch_size": 1,
            "context_length": 512,
            "new_tokens": 64,
            "performance_requests": 3,
            "arc_protocol": "m4-sha256-colon-seed0-byte-normalized-concat-v1",
            "quality_tokens": 32768,
            "arc_items": 128,
        },
        "setup_commands": setup,
        "status": "configuration_selected; user installation, staging and hardware validation pending",
        "comparability_note": "Hardware selection does not align historical ARC scoring or energy windows.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(selection, indent=2) + "\n")
    script = output.with_suffix(".setup.sh")
    script.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n# User-run installation; no models are downloaded here.\n"
        + "\n".join(shlex.join(cmd) for cmd in setup)
        + "\n"
    )
    return selection
