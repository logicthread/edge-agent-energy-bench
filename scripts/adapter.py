#!/usr/bin/env python3
"""Identify the current host and select a backend before installing its dependencies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.hardware_adapter import choose, probe, select_models, write_selection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("detect", help="Print hardware facts; no Torch dependency")
    configure = commands.add_parser(
        "configure", help="Write a configuration and user-run setup instructions"
    )
    configure.add_argument("--backend", choices=["auto", "cuda", "mlx", "mps"], default="auto")
    configure.add_argument("--device-index", type=int, help="Permitted physical NVIDIA index")
    configure.add_argument(
        "--memory-budget-gib", type=float, help="Granted allowance, never inferred from free VRAM"
    )
    configure.add_argument(
        "--models", default="smollm3-3b", help="proposal, qat, all, or comma-separated IDs"
    )
    configure.add_argument("--output", default="work/adapter/selection.json")
    args = parser.parse_args(argv)
    hardware = probe()
    if args.command == "detect":
        print(json.dumps(hardware, indent=2))
        return 0
    try:
        profile = choose(hardware, args.backend, args.device_index, args.memory_budget_gib)
        selected = write_selection(
            args.output, hardware, profile, select_models(args.models, profile["backend"])
        )
        print(json.dumps(selected, indent=2))
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
