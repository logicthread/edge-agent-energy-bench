"""One frozen-policy heldout QUALITY-ONLY worker; external parent owns locks/deadlines."""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime
from pathlib import Path

from quant_frontier.common import (
    BudgetExpired,
    Deadline,
    Unsupported,
    canonical_hash,
    file_hash,
    read_json,
    write_json,
)

STAGE = "frozen_heldout_quality_only"
SOURCE = "61b9e6c9d66886c8a9a28e80413fe9062d5839dc209855a5837a23e7d60fa540"
ALLOWED = {"4123937": 416923110}
QUALITY = {"max_tokens": 32768, "stride": 256, "arc_limit": 128, "batch_size": 1}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_spec(spec):
    """Validate immutable policy selection and protocol before CUDA initialization."""
    if spec.get("quality_script_sha256"):
        require(
            spec["quality_script_sha256"] == file_hash(__file__),
            "Frozen quality-only worker script hash mismatch",
        )
    require(
        spec.get("evaluation_stage") == STAGE, "Explicit frozen heldout quality-only stage required"
    )
    require(not spec.get("allow_shared_calibration"), "Heldout quality-only is never calibration")
    require(
        spec["config"]["repeats"] == spec["config"]["warmup_requests"] == 0,
        "No generation, warmup, latency or energy requests permitted",
    )
    require(
        all(spec["config"]["quality"].get(k) == v for k, v in QUALITY.items()),
        "Exact B1 heldout32768/stride256/ARC128 protocol required",
    )
    require(
        spec["workload"] == {"batch_size": 1, "context_length": 512, "new_tokens": 64},
        "Exact frozen B1/C512 workload identity required",
    )
    require(
        spec["max_vram_gib"] == 8 and spec["allowed_foreign_pid_births"] == ALLOWED,
        "Fixed8GiB cap and approved foreign PID/birth identity required",
    )
    require(spec.get("source_digest") == SOURCE, "Frozen v2 runtime digest required")
    plan_path = Path(spec["frozen_plan_path"])
    receipt_path = Path(spec.get("freeze_receipt_path", str(plan_path) + ".freeze.json"))
    plan, receipt = read_json(plan_path), read_json(receipt_path)
    require(
        file_hash(plan_path) == spec["frozen_plan_sha256"] == receipt["plan_sha256"],
        "Frozen plan hash mismatch",
    )
    require(
        plan_path.stat().st_size == receipt["bytes"]
        and plan.get("plan_role") == receipt.get("plan_role") == "heldout",
        "Heldout freeze receipt differs",
    )
    require(
        receipt.get("heldout_quality_used_for_selection") is False
        and plan.get("selection_uses_heldout_test") is False
        and plan.get("heldout_quality_used_to_modify_policies") is False,
        "Heldout-driven policy selection is forbidden",
    )
    require(
        datetime.fromisoformat(receipt["prepared_utc"]).timestamp() <= time.time(),
        "Freeze receipt must precede this execution",
    )
    if plan.get("heldout_execution_requires_development_receipt"):
        require(
            plan.get("development_evidence_attached") is True,
            "Required development evidence is not attached to the frozen plan",
        )
    policyset = canonical_hash([job["recipe"] for job in plan["jobs"]])
    require(
        policyset == spec["policy_set_sha256"] == receipt["policy_set_sha256"],
        "Frozen policy-set hash mismatch",
    )
    if "frozen_job_id" in spec:
        selected = [job for job in plan["jobs"] if job["id"] == spec["frozen_job_id"]]
        require(len(selected) == 1, "Frozen job ID is absent or ambiguous")
        job = selected[0]
    else:
        index = spec.get("frozen_policy_index")
        require(
            isinstance(index, int)
            and not isinstance(index, bool)
            and 0 <= index < len(plan["jobs"]),
            "Explicit frozen job ID or policy index required",
        )
        job = plan["jobs"][index]
    require(
        job["recipe"] == spec["recipe"]
        and job["model"] == spec["artifact"]["spec"]["id"]
        and job["workload"] == spec["workload"]
        and job["stage"] == "heldout",
        "Requested model/policy/workload is not the frozen heldout job",
    )
    root = Path(spec["artifacts_root"])
    corpus = root / "data/wikitext2-test.txt"
    test_sha = spec.get("test_corpus_sha256", spec.get("corpus_sha256"))
    pinned = {item["path"]: item["sha256"] for item in spec["data"]["files"]}
    require(
        file_hash(corpus) == test_sha == pinned["data/wikitext2-test.txt"],
        "Pinned TEST corpus SHA256 mismatch",
    )
    arc = root / "data/arc-easy-test.json"
    require(file_hash(arc) == pinned["data/arc-easy-test.json"], "Pinned ARC TEST SHA256 mismatch")
    return (
        {
            "job_id": job["id"],
            "plan_sha256": file_hash(plan_path),
            "policy_set_sha256": policyset,
            "freeze_receipt_sha256": file_hash(receipt_path),
            "verified_epoch": time.time(),
            "test_corpus_sha256": test_sha,
            "arc_sha256": file_hash(arc),
        },
        corpus,
        arc,
    )


class MemoryOnlyProbe:
    """NVML process memory/PID queries only; no energy API is called."""

    def __init__(self, uuid):
        import pynvml as nv

        self.nv = nv
        nv.nvmlInit()
        self.handle = nv.nvmlDeviceGetHandleByUUID(uuid)
        self.observations, self.violations = [], []

    def other_pids(self):
        from quant_frontier.runner import process_birth

        pids = sorted(
            p.pid
            for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
            if p.pid != os.getpid()
        )
        births, errors = {}, []
        for pid in pids:
            try:
                births[str(pid)] = process_birth(pid)
                if ALLOWED.get(str(pid)) != births[str(pid)]:
                    errors.append(f"Unknown/reused foreign PID: {pid}")
            except (OSError, ValueError, IndexError) as exc:
                errors.append(f"Cannot inspect foreign PID {pid}: {exc}")
        self.violations.extend(errors)
        self.observations.append(
            {"epoch": time.time(), "pids": pids, "pid_births": births, "verified": not errors}
        )
        return pids

    def check(self):
        pids = self.other_pids()
        if self.violations:
            raise Unsupported("Foreign process identity changed: " + "; ".join(self.violations))
        return pids

    def memory_bytes(self):
        values = [
            p.usedGpuMemory
            for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
            if p.pid == os.getpid() and p.usedGpuMemory is not None and p.usedGpuMemory < 2**63
        ]
        return max(values, default=0)

    def free_bytes(self):
        return self.nv.nvmlDeviceGetMemoryInfo(self.handle).free

    def read_joules(self):
        raise RuntimeError("Energy queries are forbidden in frozen quality-only mode")

    def close(self):
        self.nv.nvmlShutdown()


def execute(spec_path, output):
    from quant_frontier.backend import HFBackend
    from quant_frontier.device import package_versions
    from quant_frontier.energy import MemoryMonitor
    from quant_frontier.evaluation import (
        QUALITY_BATCH_PROTOCOL,
        corpus_tokens,
        evaluate_arc,
        evaluate_ppl,
    )
    from quant_frontier.runner import source_digest

    spec = read_json(spec_path)
    row = {
        "task_id": spec.get("task_id"),
        "status": "error",
        "evaluation_stage": STAGE,
        "no_performance_or_energy": True,
        "energy_isolated": False,
        "measurements": [],
        "energy_probe": {
            "available": False,
            "source": None,
            "reason": "quality_only_no_energy_counter_queries",
        },
        "worker_script_sha256": file_hash(__file__),
        "spec_sha256": file_hash(spec_path),
    }
    backend = probe = monitor = None
    try:
        freeze, corpus, arc_path = validate_spec(spec)
        require(source_digest() == SOURCE, "Imported runtime differs from frozen v2 source")
        row["frozen_selection_proof"] = freeze
        probe = MemoryOnlyProbe(spec["gpu_uuid"])
        before = probe.check()
        row["admission_free_bytes"] = probe.free_bytes()
        if not before:
            row.update(
                status="defer_to_isolated_benchmark",
                reason="GPU is idle before loading; prioritize queued isolated benchmark",
            )
            return row
        require(
            row["admission_free_bytes"] >= 9 * 2**30,
            "At least9GiB free required before8GiB worker admission",
        )
        deadline = Deadline(spec["budget_seconds"])
        backend = HFBackend(spec.get("device_index", 0), 8)
        recipe = backend.resolve_recipe(spec["recipe"])
        monitor = MemoryMonitor(probe).start()
        backend.reset_peak()

        def phase(name):
            backend.begin_memory_phase(name)
            monitor.set_phase(name)

        phase("load")
        backend.load(
            str(Path(spec["artifacts_root"]) / spec["artifact"]["model_path"]),
            str(Path(spec["artifacts_root"]) / spec["artifact"]["tokenizer_path"]),
            recipe,
        )
        require(
            backend.applied_policy and backend.applied_policy["verified"],
            "Actual module policy proof is required",
        )
        original = backend._forward

        def checked(*args, **kwargs):
            deadline.check()
            probe.check()
            return original(*args, **kwargs)

        backend._forward = checked
        configuration = {
            "model": spec["artifact"]["spec"]
            | {
                key: spec["artifact"][key]
                for key in ("revision", "weights_sha256", "tokenizer_sha256")
            },
            "device": backend.identity,
            "runtime": package_versions(),
            "recipe": recipe,
            "workload": spec["workload"],
            "quality_protocol": spec["config"]["quality"]
            | {"batching_protocol": QUALITY_BATCH_PROTOCOL},
            "evaluation_stage": STAGE,
            "data_sha256": canonical_hash(
                {
                    "test": freeze["test_corpus_sha256"],
                    "arc": freeze["arc_sha256"],
                    "stage": STAGE,
                    "allowed_foreign_pid_births": ALLOWED,
                }
            ),
            "source_digest": SOURCE,
            "applied_policy_hash": backend.applied_policy["policy_hash"],
            "frozen_plan_sha256": freeze["plan_sha256"],
            "policy_set_sha256": freeze["policy_set_sha256"],
            "allowed_foreign_pid_births": ALLOWED,
            "execution_mode": "shared_frozen_heldout_quality_only; no generation or energy",
        }
        row.update(
            configuration=configuration,
            configuration_id=canonical_hash(configuration),
            applied_policy=backend.applied_policy,
            quality={},
        )
        phase("ppl")
        tokens = corpus_tokens(backend, corpus.read_text(), 32768)
        ppl = evaluate_ppl(backend, tokens, 512, 256, deadline, batch_size=1)
        require(ppl["scored_tokens"] == 32767, "Heldout PPL target count differs")
        row["quality"]["ppl"] = ppl
        write_json(
            output.with_suffix(".checkpoint.json"),
            row | {"status": "running", "phase": "ppl_complete"},
        )
        phase("arc")
        arc = evaluate_arc(backend, read_json(arc_path), 512, 128, deadline, batch_size=1)
        require(
            len(arc["items"]) == 128
            and all(
                result["actual_forward_batch_sizes"]
                and set(result["actual_forward_batch_sizes"]) == {1}
                and all(batch["filler_scored_tokens"] == 0 for batch in result["forward_batches"])
                for result in (ppl, arc)
            ),
            "Actual B1 heldout quality proof failed",
        )
        row["quality"]["arc"] = arc
        backend.end_memory_phase()
        monitor.stop()
        probe.check()
        memory = backend.memory() | {"nvml_sampled_process_peak_bytes": monitor.peak}
        require(
            max(value or 0 for value in memory.values()) <= 8 * 2**30,
            "Quality worker exceeded8GiB cap",
        )
        row.update(
            status="complete",
            quality_batch_verified=True,
            memory=memory,
            phase_memory={
                name: values | {"nvml_sampled_process_peak_bytes": monitor.phase_peaks.get(name)}
                for name, values in backend.phase_memory.items()
            },
            nvml_memory_samples=monitor.samples,
            memory_poll_interval_seconds=0.05,
        )
    except (Unsupported, ValueError, BudgetExpired) as exc:
        row.update(
            status="partial" if row.get("quality") else "rejected",
            reason=f"{type(exc).__name__}: {exc}",
        )
    except Exception as exc:
        row.update(
            status="oom" if "out of memory" in str(exc).lower() else "error",
            reason=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if monitor:
            monitor.stop()
            row.setdefault("nvml_memory_samples", monitor.samples)
        if backend:
            try:
                backend.end_memory_phase()
                row.setdefault("phase_memory", backend.phase_memory)
                row.setdefault("memory", backend.memory())
            except Exception as exc:
                row["memory_cleanup_error"] = str(exc)
            backend.close()
        if probe:
            row["shared_process_proof"] = {
                "allowed_foreign_pid_births": ALLOWED,
                "observations": probe.observations,
                "violations": probe.violations,
            }
            probe.close()
        write_json(output, row)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require(not args.output.exists(), "Preserve prior output; a fresh path is required")
    row = execute(args.spec.resolve(), args.output.resolve())
    return 0 if row["status"] in {"complete", "defer_to_isolated_benchmark"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
