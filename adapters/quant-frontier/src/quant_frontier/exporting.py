"""Portable, verified ZIP exports of measurements; no model weights or credentials."""

from __future__ import annotations

import hashlib
import json
import stat
import zipfile
from pathlib import Path

from .common import file_hash, read_json, write_json

ALLOWED_SUFFIXES = {
    ".json",
    ".jsonl",
    ".csv",
    ".md",
    ".log",
    ".txt",
    ".png",
    ".tsv",
    ".nsys-rep",
    ".ncu-rep",
}


def bundle_metrics(session_dir, output):
    session, output = Path(session_dir).resolve(), Path(output).resolve()
    if not session.is_dir():
        raise ValueError(f"Missing session directory: {session}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    entries = []
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(session.rglob("*")):
            relative = path.relative_to(session)
            if (
                not path.is_file()
                or path.is_symlink()
                or any(
                    (session / Path(*relative.parts[:i])).is_symlink()
                    for i in range(1, len(relative.parts))
                )
                or path.suffix not in ALLOWED_SUFFIXES
                or any(
                    p in {"artifacts", "models", "incoming", ".venv", ".cache"}
                    for p in relative.parts
                )
                or path.name.startswith(".")
                or path.name == "bundle-manifest.json"
                or path == output
                or path == Path(str(output) + ".json")
            ):
                continue
            data = path.read_bytes()
            name = relative.as_posix()
            archive.writestr(name, data)
            entries.append(
                {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            )
        archive.writestr(
            "bundle-manifest.json", json.dumps({"schema_version": 1, "files": entries}, indent=2)
        )
    temporary.replace(output)
    write_json(
        str(output) + ".json",
        {"file": output.name, "bytes": output.stat().st_size, "sha256": file_hash(output)},
    )
    return output


def verify_metrics_zip(path, sidecar=None):
    path = Path(path)
    sidecar = read_json(sidecar or str(path) + ".json")
    if path.stat().st_size != sidecar["bytes"] or file_hash(path) != sidecar["sha256"]:
        raise ValueError("Metrics ZIP transport checksum mismatch")
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name = Path(info.filename)
            if name.is_absolute() or ".." in name.parts or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Unsafe ZIP entry")
        if archive.testzip() is not None:
            raise ValueError("Metrics ZIP CRC check failed")
        manifest = json.loads(archive.read("bundle-manifest.json"))
        for entry in manifest["files"]:
            data = archive.read(entry["path"])
            if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Metrics ZIP member checksum mismatch: {entry['path']}")
    return manifest
