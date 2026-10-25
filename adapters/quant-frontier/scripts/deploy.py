"""Copy a verified selection of artifacts and code using key-authenticated SCP.

Does not launch benchmarks or connect until explicitly invoked.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_frontier.common import file_hash, read_json, write_json  # noqa: E402
from quant_frontier.runner import validate_artifacts  # noqa: E402
from quant_frontier.staging import bundle, select_models  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="team05@10.4.25.63")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--remote-dir", default="quant-frontier")
    parser.add_argument("--models", default="pilot")
    parser.add_argument("--wheel-flavor", choices=["cu126", "cu128", "cu118"], default=None)
    parser.add_argument("--code-only", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate and describe transfers without SSH"
    )
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.@-]+", args.host) or args.host.startswith("-"):
        parser.error("Invalid SSH host")
    if (
        not re.fullmatch(r"[A-Za-z0-9_./-]+", args.remote_dir)
        or ".." in Path(args.remote_dir).parts
        or args.remote_dir.startswith("-")
    ):
        parser.error("Use a simple remote directory path")
    wheels = runtime = None
    if args.wheel_flavor:
        wheels = ROOT / "dist/wheels" / args.wheel_flavor
        runtime = ROOT / "dist/python-runtime.tar.gz"
        if (
            not (wheels / "manifest.json").exists()
            or not runtime.exists()
            or not runtime.with_suffix(runtime.suffix + ".sha256").exists()
            or not runtime.with_suffix(runtime.suffix + ".json").exists()
        ):
            parser.error("Offline wheels/runtime missing; run scripts/prepare_wheels.sh first")
    archive = bundle(ROOT, ROOT / "dist/quant-frontier-code.tar.gz")
    artifact_root = ROOT / "artifacts"
    manifest = None
    if not args.code_only:
        selected = select_models(read_json(ROOT / "configs/models.json"), args.models)
        selected_ids = [m["id"] for m in selected]
        manifest = validate_artifacts(artifact_root, selected_ids, deep=True)
        manifest = manifest | {"models": {m: manifest["models"][m] for m in selected_ids}}
        write_json(ROOT / "dist/deployment-manifest.json", manifest)
    plan = {
        "host": args.host,
        "remote_directory": args.remote_dir,
        "models": [] if manifest is None else list(manifest["models"]),
        "model_bytes": 0
        if manifest is None
        else sum(item["bytes"] for entry in manifest["models"].values() for item in entry["files"]),
        "wheel_flavor": args.wheel_flavor,
        "wheel_bytes": 0
        if wheels is None
        else sum(e["bytes"] for e in read_json(wheels / "manifest.json")),
        "python_runtime_bytes": 0 if runtime is None else runtime.stat().st_size,
        "code_bytes": archive.stat().st_size,
        "benchmarks_launched": False,
    }
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    ssh = ["ssh", "-p", str(args.port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", args.host]
    scp = ["scp", "-P", str(args.port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    remote = shlex.quote(args.remote_dir)
    subprocess.run(ssh + [f"mkdir -p {remote}/artifacts/models {remote}/dist"], check=True)
    subprocess.run(
        scp
        + [
            str(archive),
            str(archive.with_suffix(archive.suffix + ".json")),
            f"{args.host}:{args.remote_dir}/dist/",
        ],
        check=True,
    )
    digest = file_hash(archive)
    subprocess.run(
        ssh
        + [
            f"printf '%s  %s\\n' {shlex.quote(digest)} {remote}/dist/{archive.name} | sha256sum -c - && "
            f"tar -xzf {remote}/dist/{archive.name} -C {remote} --exclude=AGENTS.md --exclude=SERVER_SESSION.md && "
            f"(test -e {remote}/AGENTS.md || tar -xzf {remote}/dist/{archive.name} -C {remote} AGENTS.md) && "
            f"(test -e {remote}/SERVER_SESSION.md || tar -xzf {remote}/dist/{archive.name} -C {remote} SERVER_SESSION.md)"
        ],
        check=True,
    )
    if manifest:
        for model_id in manifest["models"]:
            subprocess.run(
                scp
                + [
                    "-r",
                    str(artifact_root / "models" / model_id),
                    f"{args.host}:{args.remote_dir}/artifacts/models/",
                ],
                check=True,
            )
        subprocess.run(
            scp + ["-r", str(artifact_root / "data"), f"{args.host}:{args.remote_dir}/artifacts/"],
            check=True,
        )
        subprocess.run(
            scp
            + [
                str(ROOT / "dist/deployment-manifest.json"),
                f"{args.host}:{args.remote_dir}/artifacts/manifest.json",
            ],
            check=True,
        )
    if args.wheel_flavor:
        subprocess.run(ssh + [f"mkdir -p {remote}/dist/wheels"], check=True)
        subprocess.run(
            scp + ["-r", str(wheels), f"{args.host}:{args.remote_dir}/dist/wheels/"], check=True
        )
        subprocess.run(
            scp
            + [
                str(runtime),
                str(runtime.with_suffix(runtime.suffix + ".sha256")),
                str(runtime.with_suffix(runtime.suffix + ".json")),
                f"{args.host}:{args.remote_dir}/dist/",
            ],
            check=True,
        )
    print(
        "Deployment copied. Follow SLOT_RUNBOOK.md; set the actual allocation deadline and permitted VRAM cap before launch."
    )


if __name__ == "__main__":
    main()
