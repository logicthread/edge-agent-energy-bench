#!/usr/bin/env python3
"""Download the roster GGUFs from Hugging Face, pinned to the current revision, and verify sha256
against the Hub's LFS metadata. Writes models/manifest.json. Re-running resumes / skips finished files.
Standard library + curl only."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import subprocess
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harness.core.config import MANIFEST, REPO  # noqa: E402

HF = "https://huggingface.co"


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "edge-agent-energy-bench"})
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    with open(os.path.join(REPO, "configs", "models.json")) as f:
        cfg = json.load(f)
    only = set(sys.argv[1:])
    os.makedirs(os.path.join(REPO, "models"), exist_ok=True)
    manifest = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {}
    for m in cfg["models"]:
        if only and m["id"] not in only:
            continue
        info = get_json(f"{HF}/api/models/{m['repo']}")
        rev = info["sha"]
        tree = get_json(f"{HF}/api/models/{m['repo']}/tree/{rev}")
        files = {e["path"]: e for e in tree if e.get("type") == "file"}
        if "file" in m:
            cands = [m["file"]] if m["file"] in files else []
        else:
            cands = [p for p in files if fnmatch.fnmatch(p, m["file_glob"])
                     and not (m.get("file_exclude") and m["file_exclude"] in p)]
        if len(cands) != 1:
            sys.exit(f"{m['id']}: expected exactly one file, found {cands} in {m['repo']}@{rev[:12]}\n"
                     f"all .gguf files: {[p for p in files if p.endswith('.gguf')]}")
        fname = cands[0]
        entry = files[fname]
        size = entry.get("size")
        want_sha = (entry.get("lfs") or {}).get("oid")
        dest = os.path.join(REPO, "models", os.path.basename(fname))
        done = manifest.get(m["id"], {})
        if done.get("revision") == rev and done.get("file") == fname and os.path.exists(dest) \
                and os.path.getsize(dest) == size:
            print(f"[skip] {m['id']}: {fname} already verified")
            continue
        print(f"[get ] {m['id']}: {m['repo']}@{rev[:12]}/{fname} ({size / 1e9:.2f} GB)", flush=True)
        url = f"{HF}/{m['repo']}/resolve/{rev}/{fname}"
        cmd = ["curl", "-L", "--fail", "-C", "-", "-o", dest, url]
        if os.environ.get("HF_TOKEN"):
            cmd[1:1] = ["-H", f"Authorization: Bearer {os.environ['HF_TOKEN']}"]
        r = subprocess.run(cmd)
        if r.returncode not in (0, 33):  # 33 = range not supported / already complete
            sys.exit(f"download failed for {m['id']} (curl exit {r.returncode})")
        got = sha256(dest)
        if want_sha and got != want_sha:
            sys.exit(f"{m['id']}: sha256 mismatch {got} != {want_sha}; delete {dest} and retry")
        manifest[m["id"]] = {"repo": m["repo"], "revision": rev, "file": fname, "bytes": os.path.getsize(dest),
                             "sha256": got, "path": dest, "sha256_verified_against_hub": bool(want_sha)}
        with open(MANIFEST, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[ok  ] {m['id']}: sha256 {got[:16]}... verified={bool(want_sha)}")
    print(f"manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
