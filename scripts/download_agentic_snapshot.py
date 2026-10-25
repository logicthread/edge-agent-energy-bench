#!/usr/bin/env python3
"""User-authorized local snapshot download with verified parallel HTTP range parts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ranged_file(url, destination, size, expected_sha256, workers=16, part_bytes=64 * 1024**2):
    import requests

    parts = destination.parent / ".parts" / destination.name
    parts.mkdir(parents=True, exist_ok=True)
    ranges = [(offset, min(offset + part_bytes, size) - 1) for offset in range(0, size, part_bytes)]
    # Reuse complete prefix chunks from an interrupted standard Hub download.
    incomplete = list(
        (destination.parent / ".cache/huggingface/download").glob(
            "*" + expected_sha256 + ".incomplete"
        )
    )
    if incomplete:
        prefix = max(incomplete, key=lambda p: p.stat().st_size)
        if prefix.stat().st_size < size:
            with prefix.open("rb") as stream:
                for index, (lo, hi) in enumerate(ranges):
                    if hi >= prefix.stat().st_size:
                        break
                    part = parts / f"{index:05d}"
                    if not part.exists():
                        part.write_bytes(stream.read(hi - lo + 1))
                    else:
                        stream.seek(hi + 1)

    def one(index, lo, hi):
        part = parts / f"{index:05d}"
        if part.exists() and part.stat().st_size == hi - lo + 1:
            return hi - lo + 1
        for attempt in range(5):
            temporary = part.with_suffix(".tmp")
            try:
                with requests.get(
                    url + f"?part={lo}",
                    headers={"Range": f"bytes={lo}-{hi}"},
                    stream=True,
                    timeout=(20, 60),
                ) as response:
                    if (
                        response.status_code != 206
                        or response.headers.get("Content-Range") != f"bytes {lo}-{hi}/{size}"
                    ):
                        raise RuntimeError(f"Range not honored: status {response.status_code}")
                    with temporary.open("wb") as stream:
                        for chunk in response.iter_content(1024 * 1024):
                            stream.write(chunk)
                if temporary.stat().st_size != hi - lo + 1:
                    raise RuntimeError("Range byte count mismatch")
                os.replace(temporary, part)
                return hi - lo + 1
            except Exception:
                temporary.unlink(missing_ok=True)
                if attempt == 4:
                    raise
                time.sleep(min(5, attempt + 1))

    completed = 0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, index, lo, hi) for index, (lo, hi) in enumerate(ranges)]
        for future in as_completed(futures):
            completed += future.result()
            print(
                json.dumps(
                    {
                        "completed_bytes": completed,
                        "total_bytes": size,
                        "elapsed_seconds": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )
    temporary = destination.with_suffix(destination.suffix + ".assembling")
    with temporary.open("wb") as output:
        for index in range(len(ranges)):
            with (parts / f"{index:05d}").open("rb") as source:
                shutil.copyfileobj(source, output, 8 * 1024**2)
    if temporary.stat().st_size != size or digest(temporary) != expected_sha256:
        temporary.unlink()
        raise RuntimeError("Complete weight file failed expected SHA-256")
    os.replace(temporary, destination)


def main():
    from huggingface_hub import HfApi, hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    info = HfApi().model_info(args.repo, revision=args.revision, files_metadata=True)
    if info.sha != args.revision:
        raise ValueError("Requested revision must be an immutable exact commit")
    args.output.mkdir(parents=True, exist_ok=True)
    files = []
    for entry in info.siblings:
        name = entry.rfilename
        if "/" in name or not (
            name.endswith((".json", ".jinja", ".safetensors")) or name == "README.md"
        ):
            continue
        path = args.output / name
        if name.endswith(".safetensors"):
            if not entry.lfs or not entry.lfs.sha256:
                raise ValueError("Weight file lacks provider SHA-256")
            if (
                not path.exists()
                or path.stat().st_size != entry.size
                or digest(path) != entry.lfs.sha256
            ):
                url = f"https://huggingface.co/{args.repo}/resolve/{info.sha}/{quote(name)}"
                ranged_file(url, path, entry.size, entry.lfs.sha256, workers=args.workers)
        else:
            hf_hub_download(args.repo, name, revision=info.sha, local_dir=args.output)
        files.append({"name": name, "bytes": path.stat().st_size, "sha256": digest(path)})
    manifest = {
        "repo": args.repo,
        "revision": info.sha,
        "files": files,
        "created_epoch": time.time(),
    }
    (args.output / "checkpoint-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps({"status": "verified_complete", "bytes": sum(item["bytes"] for item in files)}),
        flush=True,
    )


if __name__ == "__main__":
    main()
