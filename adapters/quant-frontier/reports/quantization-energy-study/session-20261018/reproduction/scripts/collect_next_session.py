"""Read-only remote collection after an explicitly dated benchmark has stopped."""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

from quant_frontier.common import read_json, write_json
from quant_frontier.exporting import verify_metrics_zip

ROOT = Path(__file__).resolve().parents[1]

# This code only reads process identities, JSON, file metadata and NVML/nvidia-smi.
REMOTE_PROBE = r"""
import json, pathlib, subprocess, sys, time
session=pathlib.Path(sys.argv[1]); expected=float(sys.argv[2]); index=int(sys.argv[3])
override=int(sys.argv[4]); ident=sys.argv[5]
def load(name):
    path=session/name
    try: return json.loads(path.read_text())
    except (OSError,ValueError): return {}
def process(pid,birth=None):
    try:
        pid=int(pid)
        if pid<=1: return {'alive':False,'reason':'missing_pid'}
        root=pathlib.Path('/proc')/str(pid)
        fields=(root/'stat').read_text().rsplit(')',1)[1].split()
        command=(root/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        if fields[0]=='Z': return {'alive':False,'reason':'zombie'}
        if birth is not None and int(fields[19])!=int(birth):
            return {'alive':False,'reason':'pid_reused'}
        if birth is None and (ident not in command or not any(
            word in command for word in ('remote_next_session.py','profiler_guard.py'))):
            return {'alive':False,'reason':'unrelated_pid_identity'}
        return {'alive':True,'pid':pid,'start_ticks':int(fields[19])}
    except FileNotFoundError: return {'alive':False,'reason':'absent'}
    except (OSError,ValueError,IndexError) as exc: return {'alive':True,'reason':'inspection_failed','error':str(exc)}
launcher=load('launcher.json'); watchdog=load('watchdog.json'); guard=load('controller-guard.json')
controller=load('controller-identity.json'); status=load('status.json')
pids={}
for label,pid in [('launcher',override or launcher.get('launcher_pid',0)),
                  ('controller',controller.get('pid',0)),('watchdog',watchdog.get('pid',0)),
                  ('guardian',guard.get('guardian_pid',0)),('guard_target',guard.get('target_pid',0))]:
    pids[label]=process(pid)
for pid,birth in guard.get('owned_processes',{}).items():
    pids['owned:'+str(pid)]=process(pid,birth)
try:
    import pynvml as nv
    nv.nvmlInit()
    try: gpu_pids=[p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByIndex(index))]
    finally: nv.nvmlShutdown()
    gpu_check='nvml'
except Exception as exc:
    try:
        result=subprocess.run(['nvidia-smi','--id='+str(index),'--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
        lines=[line.strip() for line in result.stdout.splitlines() if line.strip()]
        if result.returncode==0 and all(line.isdigit() for line in lines):
            gpu_pids=[int(line) for line in lines];gpu_check='nvidia-smi'
        else: gpu_pids=None;gpu_check='unavailable: '+str(exc)
    except (OSError,subprocess.SubprocessError) as fallback:
        gpu_pids=None;gpu_check='unavailable: '+str(exc)+'; '+str(fallback)
files={}
for name in ('metrics.zip','metrics.zip.json','launcher.json','controller-guard.json'):
    path=session/name
    if path.is_file():
        st=path.stat();files[name]={'bytes':st.st_size,'mtime':st.st_mtime}
archive=files.get('metrics.zip',{});sidecar=load('metrics.zip.json')
fresh_after=max(expected,files.get('launcher.json',{}).get('mtime',expected))
fresh=all(files.get(name,{}).get('mtime',0)>=fresh_after for name in ('metrics.zip','metrics.zip.json'))
date_matches=abs(float(launcher.get('start_epoch',0))-expected)<1
sidecar_matches=sidecar.get('file')=='metrics.zip' and sidecar.get('bytes')==archive.get('bytes') and isinstance(sidecar.get('sha256'),str) and len(sidecar['sha256'])==64
known_launcher=bool(override or launcher.get('launcher_pid')) and bool(controller.get('pid'))
all_stopped=known_launcher and not any(value['alive'] for value in pids.values())
ready=all_stopped and fresh and date_matches and sidecar_matches
cleanup_verified=guard.get('cleanup_verified') is True and gpu_pids==[]
print(json.dumps({'server_epoch':time.time(),'ready':ready,'all_stopped':all_stopped,'processes':pids,'files':files,'date_matches':date_matches,'fresh':fresh,'sidecar':sidecar,'guard_cleanup_verified':guard.get('cleanup_verified'),'gpu_pids':gpu_pids,'gpu_check':gpu_check,'cleanup_verified':cleanup_verified,'critical_cleanup_unverified':ready and not cleanup_verified,'controller_state':status.get('state')}))
"""


def session_start(session_id):
    match = re.fullmatch(r"slot-(\d{8})-(\d{4})", session_id)
    if not match:
        raise ValueError("Use a dated session ID slot-YYYYMMDD-HHMM or --expected-start-epoch")
    date = dt.datetime.strptime("".join(match.groups()), "%Y%m%d%H%M")
    return date.replace(tzinfo=ZoneInfo("Asia/Kolkata")).timestamp()


def remote_snapshot(args):
    remote_session = f"{args.remote_dir}/results/{args.session_id}"
    command = (
        f"cd {shlex.quote(args.remote_dir)} && {shlex.quote(args.remote_python)} -c "
        f"{shlex.quote(REMOTE_PROBE)} {shlex.quote('results/' + args.session_id)} "
        f"{args.expected_start_epoch} {args.device_index} {args.launcher_pid or 0} "
        f"{shlex.quote(args.session_id)}"
    )
    result = subprocess.run(
        [
            "ssh",
            "-S",
            str(args.socket),
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            "-p",
            str(args.port),
            args.host,
            command,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=min(15, max(1, args.deadline_epoch - time.time())),
    )
    for line in reversed(result.stdout.splitlines()):
        with contextlib.suppress(json.JSONDecodeError):
            snapshot = json.loads(line)
            if isinstance(snapshot, dict) and "ready" in snapshot:
                snapshot["remote_session"] = remote_session
                return snapshot
    raise ValueError("Remote probe did not return a status object")


def fetch(args, snapshot, destination):
    archive = destination / "metrics.zip"
    sidecar = destination / "metrics.zip.json"
    reuse = False
    if archive.is_file() and sidecar.is_file():
        with contextlib.suppress(ValueError, OSError, zipfile.BadZipFile):
            verify_metrics_zip(archive, sidecar)
            reuse = read_json(sidecar)["sha256"] == snapshot["sidecar"]["sha256"]
    if not reuse:
        for name in ("metrics.zip", "metrics.zip.json"):
            remaining = args.deadline_epoch - time.time()
            if remaining <= 2:
                raise TimeoutError("Collection deadline reached during transfer")
            subprocess.run(
                [
                    "scp",
                    "-o",
                    f"ControlPath={args.socket}",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    "-P",
                    str(args.port),
                    f"{args.host}:{snapshot['remote_session']}/{name}",
                    str(destination / (name + ".partial")),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=min(120, remaining),
            )
        staged_archive = destination / "metrics.zip.partial"
        staged_sidecar = destination / "metrics.zip.json.partial"
        manifest = verify_metrics_zip(staged_archive, staged_sidecar)
        if read_json(staged_sidecar)["sha256"] != snapshot["sidecar"]["sha256"]:
            raise ValueError("Remote archive changed after the stopped-session snapshot")
        staged_archive.replace(archive)
        staged_sidecar.replace(sidecar)
    else:
        manifest = verify_metrics_zip(archive, sidecar)
    unpacked = destination / "unpacked"
    temporary = destination / f"unpacked.partial-{os.getpid()}"
    if temporary.exists():
        shutil.rmtree(temporary)  # Only this collector's generated partial extraction.
    temporary.mkdir()
    with zipfile.ZipFile(archive) as handle:
        expected_members = {entry["path"] for entry in manifest["files"]} | {"bundle-manifest.json"}
        if (
            len(handle.namelist()) != len(set(handle.namelist()))
            or set(handle.namelist()) != expected_members
        ):
            raise ValueError("ZIP contains duplicate or unverified extra members")
        handle.extractall(temporary)  # Paths, symlinks, CRC and every member SHA verified above.
    previous = None
    if unpacked.exists():
        previous = destination / f"unpacked.previous-{time.time_ns()}"
        unpacked.rename(previous)
    temporary.rename(unpacked)
    return {
        "state": "verified",
        "session_id": args.session_id,
        "archive": str(archive),
        "archive_sha256": read_json(sidecar)["sha256"],
        "verified_member_count": len(manifest["files"]),
        "unpacked": str(unpacked),
        "previous_unpacked": None if previous is None else str(previous),
        "collected_epoch": time.time(),
        "critical_cleanup_unverified": snapshot["critical_cleanup_unverified"],
        "remote_final_snapshot": snapshot,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--deadline-epoch", type=float, required=True)
    parser.add_argument("--expected-start-epoch", type=float)
    parser.add_argument("--host", default="team05@10.4.25.63")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--remote-dir", default="quant-frontier")
    parser.add_argument("--remote-python", default=".venv/bin/python")
    parser.add_argument("--launcher-pid", type=int)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.session_id):
        parser.error("Invalid session ID")
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", args.remote_dir) or args.remote_dir.startswith("-"):
        parser.error("Use a shell-safe remote directory path")
    if not 1 <= args.interval <= 60:
        parser.error("Polling interval must be between 1 and 60 seconds")
    args.expected_start_epoch = args.expected_start_epoch or session_start(args.session_id)
    destination = (args.output or ROOT / "results/remote" / args.session_id).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    status = destination / "collection-status.json"
    with (destination / "collector.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if status.is_file() and read_json(status).get("state") == "verified":
            if read_json(status).get("session_id") != args.session_id:
                raise ValueError("Collection output belongs to another session")
            verify_metrics_zip(destination / "metrics.zip")
            print(f"COLLECTOR ALREADY VERIFIED {destination / 'metrics.zip'}", flush=True)
            return
        (destination / "collector.pid").write_text(str(os.getpid()) + "\n")
        last_error = None
        while time.time() < args.deadline_epoch:
            try:
                snapshot = remote_snapshot(args)
                write_json(destination / "collector-remote-snapshot.json", snapshot)
                if snapshot["ready"]:
                    result = fetch(args, snapshot, destination)
                    write_json(status, result)
                    label = (
                        " CRITICAL cleanup_unverified"
                        if result["critical_cleanup_unverified"]
                        else ""
                    )
                    print(
                        f"COLLECTOR VERIFIED{label} {result['archive']} ({result['verified_member_count']} files)",
                        flush=True,
                    )
                    return
                last_error = None
                write_json(
                    status,
                    {
                        "state": "waiting",
                        "updated_epoch": time.time(),
                        "all_stopped": snapshot["all_stopped"],
                        "fresh_archive": snapshot["fresh"],
                    },
                )
                print(
                    f"COLLECTOR WAIT controller={snapshot['controller_state']} all_stopped={snapshot['all_stopped']} fresh={snapshot['fresh']}",
                    flush=True,
                )
            except (OSError, ValueError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                write_json(
                    status,
                    {"state": "retrying", "updated_epoch": time.time(), "reason": last_error},
                )
                print(f"COLLECTOR RETRY {last_error}", flush=True)
            time.sleep(min(args.interval, max(0, args.deadline_epoch - time.time())))
        write_json(
            status,
            {
                "state": "deadline_expired",
                "blocked": True,
                "updated_epoch": time.time(),
                "reason": last_error
                or "Stopped session archive was not available before the collection deadline",
            },
        )
        raise SystemExit("COLLECTOR FAILED: deadline expired; see collection-status.json")


if __name__ == "__main__":
    main()
