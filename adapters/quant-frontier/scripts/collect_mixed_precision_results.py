"""Collect a stopped mixed-precision campaign into an immutable verified snapshot."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from quant_frontier.common import read_json, write_json
from quant_frontier.exporting import verify_metrics_zip

PROBE = r"""
import fcntl,hashlib,json,pathlib,time,zipfile
s=pathlib.Path(__import__('sys').argv[1])
def load(name):return json.loads((s/name).read_text())
handles=[]
for name in ['controller.lock','diagnostic.lock']:
 h=(s/name).open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(h)
status=load('status.json')
assert status.get('state') in ['done','cleanup_unverified'], 'Campaign is still running'
sidecar=load('metrics.zip.json');archive=s/'metrics.zip'
assert archive.stat().st_size==sidecar['bytes'], 'Archive size differs from sidecar'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==sidecar['sha256'], 'Archive hash differs'
with zipfile.ZipFile(archive) as z:
 manifest=json.loads(z.read('bundle-manifest.json'))
 hashes={f['path']:f['sha256'] for f in manifest['files']}
 for name in ['launcher.json','controller-guard.json','status.json']:
  assert hashes.get(name)==hashlib.sha256((s/name).read_bytes()).hexdigest(), 'Archive is stale: '+name
print(json.dumps({'epoch':time.time(),'status':status,'sidecar':sidecar,'guard':load('controller-guard.json'),'remote_session':str(s)}))
"""


def remote_session_directory(remote_root, session=None, remote_session_dir=None):
    if remote_session_dir is not None:
        path = Path(remote_session_dir)
        if not path.is_absolute():
            raise ValueError("Remote session directory must be an absolute path")
        return str(path)
    if not session or Path(session).name != session:
        raise ValueError("Session must be an explicit plain directory name")
    return f"{remote_root}/results/{session}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="team05@10.4.25.63")
    parser.add_argument("--remote-root", default="/data/cs3406/team05/quant-frontier")
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument("--session", help="Session directly beneath remote-root/results")
    location.add_argument("--remote-session-dir", help="Absolute path for nested study outputs")
    parser.add_argument("--deadline-epoch", type=float, required=True)
    args = parser.parse_args()
    try:
        session = remote_session_directory(args.remote_root, args.session, args.remote_session_dir)
    except ValueError as error:
        parser.error(str(error))
    python = f"{args.remote_root}/.venv/bin/python"
    command = " ".join(shlex.quote(v) for v in [python, "-c", PROBE, session])
    while True:
        try:
            result = subprocess.run(
                [
                    "ssh",
                    "-S",
                    str(args.socket),
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    args.host,
                    command,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            snapshot = json.loads(result.stdout.strip().splitlines()[-1])
            break
        except (subprocess.SubprocessError, ValueError) as error:
            if time.time() + 5 >= args.deadline_epoch:
                raise RuntimeError("Stopped, fresh campaign archive unavailable") from error
            print("Waiting for the campaign's stopped archive", flush=True)
            time.sleep(min(10, max(0, args.deadline_epoch - time.time())))
    output = args.output.resolve()
    receipt = output / "collection-status.json"
    if receipt.exists():
        previous = read_json(receipt)
        if previous.get("archive_sha256") != snapshot["sidecar"]["sha256"]:
            raise ValueError("Snapshot is immutable; choose a new output directory")
        verify_metrics_zip(output / "metrics.zip")
        print(f"Already verified the current archive: {output}")
        return
    output.mkdir(parents=True, exist_ok=True)
    for name in ["metrics.zip", "metrics.zip.json"]:
        remaining = args.deadline_epoch - time.time()
        if remaining <= 2:
            raise TimeoutError("Transfer deadline reached")
        subprocess.run(
            [
                "scp",
                "-o",
                f"ControlPath={args.socket}",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                f"{args.host}:{session}/{name}",
                str(output / (name + ".partial")),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=min(120, remaining),
        )
    archive, sidecar = output / "metrics.zip.partial", output / "metrics.zip.json.partial"
    manifest = verify_metrics_zip(archive, sidecar)
    if read_json(sidecar)["sha256"] != snapshot["sidecar"]["sha256"]:
        raise ValueError("Remote archive changed during collection")
    unpacked = output / "unpacked"
    if unpacked.exists():
        raise ValueError("Existing extraction must be preserved; choose a new output directory")
    with zipfile.ZipFile(archive) as handle:
        names = handle.namelist()
        expected = {item["path"] for item in manifest["files"]} | {"bundle-manifest.json"}
        if len(names) != len(set(names)) or set(names) != expected:
            raise ValueError("Archive has duplicate or unverified extra members")
        # verify_metrics_zip has checked paths, symlinks, CRC and every payload SHA.
        handle.extractall(unpacked)
    archive.replace(output / "metrics.zip")
    sidecar.replace(output / "metrics.zip.json")
    write_json(
        receipt,
        {
            "state": "verified",
            "collected_utc": datetime.now(UTC).isoformat(),
            "archive_sha256": snapshot["sidecar"]["sha256"],
            "archive_bytes": snapshot["sidecar"]["bytes"],
            "verified_payload_files": len(manifest["files"]),
            "unpacked": str(unpacked),
            "remote_snapshot": snapshot,
            "cleanup_verified": snapshot["guard"].get("cleanup_verified") is True,
        },
    )
    print(f"Verified {len(manifest['files'])} payload files into {output}")


if __name__ == "__main__":
    main()
