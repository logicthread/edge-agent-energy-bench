"""Explicit ARC128/ARC1000 campaigns using the frozen guarded GPU driver.

All original resource, ownership, artifact and deadline checks are retained.
This entry point changes only the declared heldout evaluation size/provenance;
it does not select policies, download artifacts or connect to a server.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path


def load_driver():
    path = Path(__file__).with_name("run_mixed_precision_campaign.py")
    spec = importlib.util.spec_from_file_location("unified_guarded_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def configure_driver(module, driver_path, arc_limit, protocol_id):
    if arc_limit not in (128, 1000):
        raise ValueError("Declared ARC cohort must be128or1000items")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", protocol_id):
        raise ValueError("Invalid protocol identifier")
    wrapper_path = Path(__file__).resolve()
    implementation = {
        "protocol_id": protocol_id,
        "arc_limit": arc_limit,
        "wrapper_sha256": module.file_hash(wrapper_path),
        "guarded_driver_sha256": module.file_hash(driver_path),
        "quality_corpus_tokens": 32768,
        "quality_stride": 256,
        "selection_uses_heldout_test": False,
    }
    original = module.build_spec
    original_validate = module.validate_complete_result

    def build_spec(job, plan, args, source, runtime, uuid):
        if job.get("stage") != "heldout":
            raise ValueError("Unified campaigns replay frozen heldout policies only")
        if plan.get("unified_protocol_id") != protocol_id:
            raise ValueError("Plan/protocol identity differs")
        if plan.get("selection_uses_heldout_test") is not False:
            raise ValueError("Frozen TRAIN-only policy-selection provenance required")
        declared = job.get("quality", {})
        workload = job.get("workload", {})
        if (
            declared.get("arc_limit") != arc_limit
            or declared.get("max_tokens") != 32768
            or declared.get("stride") != 256
            or set(workload) != {"batch_size", "context_length", "new_tokens"}
            or workload.get("batch_size") not in (1, 4, 16)
            or workload.get("context_length") not in (512, 2048)
            or workload.get("new_tokens") != 64
        ):
            raise ValueError("Explicit supported workload and matching quality cohort required")
        if workload["batch_size"] > 1 and job["model"] not in ("falcon3-3b", "smollm3-3b"):
            raise ValueError("Batched quality is admitted only for the validated core models")
        spec, audit = original(job, plan, args, source, runtime, uuid)
        arc_path = Path(spec["artifacts_root"]) / "data/arc-easy-test.json"
        items = module.read_json(arc_path)
        if len(items) < arc_limit or len({item["id"] for item in items[:arc_limit]}) != arc_limit:
            raise ValueError("Pinned ARC corpus lacks the declared number of unique items")
        # The parent deliberately fixes ARC128. Override explicitly, then rebuild
        # the task identity so ARC1000 cannot alias a previous measurement.
        spec.pop("task_id")
        spec["config"]["quality"]["arc_limit"] = arc_limit
        spec["unified_protocol"] = dict(implementation)
        audit["unified_protocol"] = dict(implementation)
        spec["execution_mode"] = (
            f"{protocol_id}_arc{arc_limit}_"
            f"{implementation['wrapper_sha256'][:12]}_"
            f"{implementation['guarded_driver_sha256'][:12]}"
        )
        spec["task_id"] = module.canonical_hash({"spec": spec, "audit": audit})
        return spec, audit

    def validate_result(row, spec, runtime):
        original_validate(row, spec, runtime)
        quality = row.get("quality", {})
        items = quality.get("arc", {}).get("items", [])
        if (
            len(items) != arc_limit
            or len({item["id"] for item in items}) != arc_limit
            or quality.get("ppl", {}).get("scored_tokens") != 32767
        ):
            raise ValueError("Returned quality coverage differs from the declared protocol")

    module.build_spec = build_spec
    module.validate_complete_result = validate_result
    # The parent's launcher hashes its module __file__. Attribute this launch to
    # the actual entry point; the delegated driver hash remains in every spec.
    module.__file__ = str(wrapper_path)
    return implementation


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Remaining arguments are those of run_mixed_precision_campaign.py; --dry-run previews.",
    )
    parser.add_argument("--arc-limit", type=int, choices=(128, 1000), required=True)
    parser.add_argument("--protocol-id", default="unified-20261025-v1")
    args, remaining = parser.parse_known_args(argv)
    driver, path = load_driver()
    configure_driver(driver, path, args.arc_limit, args.protocol_id)
    previous = sys.argv
    try:
        sys.argv = [str(Path(__file__).resolve()), *remaining]
        driver.main()
    finally:
        sys.argv = previous


if __name__ == "__main__":
    main()
