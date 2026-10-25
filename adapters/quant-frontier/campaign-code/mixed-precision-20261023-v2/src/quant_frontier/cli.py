"""Command line entry points; help/status/detection work without GPU dependencies."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="quant-frontier")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("detect", help="Identify hardware and installed runtime versions")
    prepare = commands.add_parser("stage", help="Download and freeze model and data artifacts")
    prepare.add_argument("--registry", default="configs/models.json")
    prepare.add_argument("--artifacts", default="artifacts")
    prepare.add_argument(
        "--models", default="proposal", help="proposal, qat, pilot, all, or comma-separated IDs"
    )
    prepare.add_argument("--data-only", action="store_true")
    state = commands.add_parser("status", help="Show artifact readiness")
    state.add_argument("--artifacts", default="artifacts")
    verify = commands.add_parser("verify", help="Verify all prepared artifact hashes")
    verify.add_argument("--artifacts", default="artifacts")
    packed = commands.add_parser("bundle", help="Make an allowlisted source deployment archive")
    packed.add_argument("--project", default=".")
    packed.add_argument("--output", default="dist/quant-frontier-code.tar.gz")
    benchmark = commands.add_parser("run", help="Run bounded GPU jobs using offline artifacts")
    benchmark.add_argument("--config", default="configs/pilot.json")
    benchmark.add_argument("--artifacts", default="artifacts")
    benchmark.add_argument("--run-dir", default=None)
    benchmark.add_argument("--max-vram-gib", required=True, type=float)
    benchmark.add_argument(
        "--device-index", default=0, type=int, help="Physical nvidia-smi device index"
    )
    benchmark.add_argument("--budget-seconds", default=6300, type=int)
    benchmark.add_argument("--max-job-seconds", default=900, type=int)
    benchmark.add_argument("--models", default=None)
    benchmark.add_argument("--max-pairs", default=None, type=int)
    benchmark.add_argument("--verify-hashes", action="store_true")
    benchmark.add_argument("--manifest", default=None, help="Immutable per-model artifact manifest")
    stream = commands.add_parser("stream", help="Consume completed model uploads within a slot")
    stream.add_argument("spec")
    profile = commands.add_parser(
        "profile", help="Collect separate bounded Nsight diagnostics for completed jobs"
    )
    profile.add_argument("run_dir")
    profile.add_argument("--budget-seconds", type=float, default=360)
    profile.add_argument("--absolute-end-epoch", type=float, default=None)
    exported = commands.add_parser(
        "export", help="ZIP a session's metrics and logs, excluding model weights"
    )
    exported.add_argument("session_dir")
    exported.add_argument("--output", required=True)
    exported.add_argument(
        "--recover",
        action="store_true",
        help="Recover worker checkpoints after stopping the controller",
    )
    report = commands.add_parser(
        "analyze", help="Recompute tables/frontiers from raw completed jobs"
    )
    report.add_argument("run_dir")
    report.add_argument("--max-delta-ppl", type=float, default=0.5)
    report.add_argument("--plots", action="store_true")
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("--spec", required=True)
    worker.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "detect":
            from .device import detect

            print(json.dumps(detect(), indent=2))
        elif args.command == "stage":
            from .staging import stage

            stage(args.registry, args.artifacts, args.models, args.data_only)
        elif args.command == "status":
            from .staging import status

            print(json.dumps(status(args.artifacts), indent=2))
        elif args.command == "verify":
            from .common import read_json
            from .runner import validate_artifacts

            manifest = read_json(Path(args.artifacts) / "manifest.json")
            selected = [key for key, value in manifest["models"].items() if value["ready"]]
            if not selected:
                raise ValueError("No completed model artifacts to verify")
            validate_artifacts(args.artifacts, selected, deep=True)
            print(f"Verified {len(selected)} model snapshots and evaluation data")
        elif args.command == "bundle":
            from .staging import bundle

            print(bundle(args.project, args.output))
        elif args.command == "run":
            from .runner import run

            directory = (
                args.run_dir or f"results/{dt.datetime.now(dt.UTC).strftime('%Y%m%dT%H%M%SZ')}"
            )
            run(
                args.config,
                args.artifacts,
                directory,
                args.max_vram_gib,
                args.device_index,
                args.budget_seconds,
                None if args.models is None else set(args.models.split(",")),
                args.max_pairs,
                args.max_job_seconds,
                args.verify_hashes,
                args.manifest,
            )
        elif args.command == "stream":
            from .slot import consume_uploads

            consume_uploads(args.spec)
        elif args.command == "profile":
            from .profiling import profile_completed

            if args.budget_seconds <= 0:
                raise ValueError("Provide a positive profiling budget")
            profile_completed(args.run_dir, args.budget_seconds, args.absolute_end_epoch)
            print(f"Wrote separate Nsight diagnostics to {args.run_dir}/nsight")
        elif args.command == "export":
            from .exporting import bundle_metrics

            if args.recover:
                from .slot import finalize_session

                finalize_session(args.session_dir)
            print(bundle_metrics(args.session_dir, args.output))
        elif args.command == "analyze":
            from .analysis import plot_report, write_report

            points = write_report(args.run_dir, args.max_delta_ppl)
            if args.plots:
                plot_report(args.run_dir)
            print(f"Wrote {len(points)} measured points to {args.run_dir}")
        elif args.command == "_worker":
            from .common import read_json
            from .runner import execute_worker

            result = execute_worker(read_json(args.spec), args.output)
            return 0 if result["status"] == "complete" else 2
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
