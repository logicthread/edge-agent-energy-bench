"""A common catalog with explicit measurement scopes, not a pooled cross-device frontier."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from harness.hardware_adapter import APPLE_MODELS


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def catalog(root):
    root = Path(root)
    rows = []
    cuda_path = (
        root
        / "adapters/quant-frontier/results/studies/2026-10-24-memory-budgets/processed/repeated-summary/acquisitions.csv"
    )
    with cuda_path.open() as stream:
        for source in csv.DictReader(stream):
            rows.append(
                {
                    "device": "RTX PRO 5000 Blackwell",
                    "backend": "CUDA/bitsandbytes",
                    "model": source["model_id"],
                    "recipe": source["recipe"],
                    "configuration_id": source["configuration_id"],
                    "acquisition_id": source["logical_session"]
                    + ":"
                    + source["campaign"]
                    + ":"
                    + source["study_job_id"],
                    "batch_size": source["batch_size"],
                    "context_length": source["context_length"],
                    "ppl": source["ppl"],
                    "delta_ppl": source["delta_PPL_vs_same_checkpoint_BF16"],
                    "arc_accuracy": source["arc_acc_norm"],
                    "arc_protocol": source["arc_protocol"],
                    "arc_denominator": "continuation_tokens",
                    "arc_item_ids_sha256": source["arc_item_ids_sha256"],
                    "gpu_j_per_output_token": source["request_GPU_J_per_output_token"],
                    "energy_window": "whole_generation_request",
                    "energy_source": "NVML GPU-device counter",
                    "request_p50_ms": source["request_p50_ms"],
                    "peak_memory_gib": source["observed_whole_worker_peak_GiB"],
                    "memory_scope": "observed whole-worker CUDA process/allocator peak; phase maxima",
                    "performance_requests": source["performance_requests"],
                    "repetitions": "independent acquisition; requests nested within acquisition",
                    "eligibility": "retained by original acquisition audit; cohort-specific frontier rules still apply",
                    "source": str(cuda_path.relative_to(root)),
                    "source_sha256": sha(cuda_path),
                }
            )
    m4 = root / "results/2026-10-17_repro_quant_tradeoffs"
    reverse = {value: key for key, value in APPLE_MODELS.items()}
    summary_path = m4 / "summary.json"
    for source in json.loads(summary_path.read_text()):
        if source.get("error"):
            continue
        model, recipe = source["model"], source["format"]
        quality_path = m4 / "quality" / f"{model}__{recipe}.json"
        quality = json.loads(quality_path.read_text())
        gguf = recipe.startswith("gguf-")
        items = (quality.get("arc") or {}).get("items", [])
        rows.append(
            {
                "device": "Apple M4",
                "backend": "llama.cpp/Metal"
                if gguf
                else "MLX"
                if recipe.startswith("mlx-")
                else "PyTorch/MPS",
                "model": reverse[model],
                "recipe": recipe,
                "configuration_id": f"m4:{model}:{recipe}",
                "acquisition_id": f"m4-visible-load:{model}:{recipe}",
                "batch_size": 1,
                "context_length": 512,
                "ppl": source.get("ppl"),
                "delta_ppl": source.get("dppl"),
                "arc_accuracy": source.get("arc_acc_norm"),
                "arc_protocol": "not_measured"
                if gguf
                else "m4-sha256-colon-seed0-byte-normalized-concat-v1",
                "arc_denominator": "not_measured" if gguf else "continuation_utf8_bytes",
                "arc_item_ids_sha256": hashlib.sha256(
                    json.dumps([item["id"] for item in items]).encode()
                ).hexdigest()
                if items
                else None,
                "gpu_j_per_output_token": source.get("e_dec_gpu"),
                "energy_window": "decode_only",
                "energy_source": "IOReport GPU energy-model channel",
                "request_p50_ms": source.get("req_p50_ms"),
                "peak_memory_gib": source.get("footprint_gib"),
                "memory_scope": "process physical-footprint lifetime peak; shared unified memory",
                "performance_requests": 3,
                "repetitions": "requests within one visible model load",
                "eligibility": "historical summary; thermal, clock-state and sensor flags require separate review",
                "source": str(summary_path.relative_to(root)),
                "source_sha256": sha(summary_path),
            }
        )
    return rows


def write_catalog(root, output):
    rows = catalog(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    (output / "README.md").write_text(
        "# Unified measurement catalog\n\n"
        "Historical observations with explicit backend, accuracy, energy and memory scopes. "
        "This file is not a pooled Pareto frontier. Filter matching protocols, model/checkpoint, "
        "workload and measurement scopes before comparing. CUDA retained acquisitions and M4 "
        "within-load requests have different replication units. ARC is unavailable for GGUF. "
        "See docs/integration/COMPARABILITY.md for qualifications.\n"
    )
    return rows
