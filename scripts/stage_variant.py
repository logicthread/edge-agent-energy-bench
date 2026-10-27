#!/usr/bin/env python3
"""Just-in-time weight staging for configs/phase1-variants.json (D-082).

For each config id: download its file(s) at the pinned revision into models/phase1/<id>/ with N parallel
HTTP range connections (resumable chunk files), verify every LFS file's sha256 against the Hub's LFS
metadata for that revision, and write models/phase1/<id>/STAGED.json. Already-verified files are skipped.
`--local <path>` stages from an existing local file instead (verified the same way, hard-linked).

usage: python3 scripts/stage_variant.py <config_id> [<config_id> ...] [--conns 8]
       python3 scripts/stage_variant.py --remove <config_id>      (after its results are written)
Standard library + curl only.
"""
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATRIX = os.path.join(ROOT, "configs", "phase1-variants.json")
DEST = os.path.join(ROOT, "models", "phase1")
CHUNK = 64 << 20
# small text files MLX/transformers repos need next to the weights
REPO_FILE_SUFFIXES = (".safetensors", ".json", ".jinja", ".txt", ".model", ".py", ".tiktoken")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def repo_files(repo, revision):
    url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        info = json.load(r)
    if info["sha"] != revision:
        raise RuntimeError(f"{repo}: revision resolves to {info['sha']}, expected {revision}")
    return {s["rfilename"]: s for s in info["siblings"]}


def curl_range(url, start, end, out):
    for attempt in range(8):
        have = os.path.getsize(out) if os.path.exists(out) else 0
        want = end - start + 1
        if have == want:
            return
        if have > want:
            os.remove(out)
            have = 0
        rc = subprocess.run(["curl", "-sfL", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "30",
                             "-r", f"{start + have}-{end}", "-o", "-", url],
                            stdout=open(out, "ab"), stderr=subprocess.DEVNULL).returncode
        if rc == 0 and os.path.getsize(out) == want:
            return
        time.sleep(2 + attempt * 3)
    raise RuntimeError(f"range {start}-{end} failed: {url}")


def download(repo, revision, name, size, out, conns):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    parts_dir = out + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    ranges = [(i, s, min(s + CHUNK, size) - 1) for i, s in enumerate(range(0, size, CHUNK))]
    t0 = time.time()
    with cf.ThreadPoolExecutor(conns) as ex:
        list(ex.map(lambda r: curl_range(url, r[1], r[2], os.path.join(parts_dir, f"{r[0]:05d}")), ranges))
    with open(out + ".tmp", "wb") as f:
        for i, _, _ in ranges:
            with open(os.path.join(parts_dir, f"{i:05d}"), "rb") as p:
                shutil.copyfileobj(p, f, 8 << 20)
    os.replace(out + ".tmp", out)
    shutil.rmtree(parts_dir)
    dt = time.time() - t0
    log(f"  {name}: {size / 1e9:.2f} GB in {dt / 60:.1f} min ({size / max(dt, 1) / 1e6:.2f} MB/s)")


def small_file(repo, revision, name, out):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    subprocess.run(["curl", "-sfL", "--retry", "5", "-o", out, url], check=True)


def stage(cfg, conns, local=None, dest=None):
    """dest: download the checkpoint there instead of models/phase1/<id>/ (conversion sources, D-087)."""
    cid, repo, rev = cfg["id"], cfg["repo"], cfg["revision"]
    if cfg.get("build") and dest is None:
        raise SystemExit(f"{cid} is built locally, not downloaded: python3 {cfg['build']['script']} {cid}")
    d = dest or os.path.join(DEST, cid)
    os.makedirs(d, exist_ok=True)
    files = repo_files(repo, rev)
    if cfg.get("file") and cfg["file"].endswith(".gguf"):
        wanted = [cfg["file"]]
    else:  # whole-repo checkpoint (MLX / safetensors)
        wanted = sorted(n for n in files if n.endswith(REPO_FILE_SUFFIXES) and not n.startswith("."))
    record = {"id": cid, "repo": repo, "revision": rev, "files": {}}
    for name in wanted:
        meta = files[name]
        out = os.path.join(d, name)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        lfs = meta.get("lfs")
        if lfs:
            if os.path.exists(out) and os.path.getsize(out) == lfs["size"] and sha256(out) == lfs["sha256"]:
                log(f"  {name}: already staged")
            elif local:
                if os.path.getsize(local) != lfs["size"] or sha256(local) != lfs["sha256"]:
                    raise RuntimeError(f"{local} does not match {repo}@{rev}:{name}")
                if os.path.exists(out):
                    os.remove(out)
                os.link(local, out)
                log(f"  {name}: linked from verified local copy {local}")
            else:
                download(repo, rev, name, lfs["size"], out, conns)
            got = sha256(out)
            if got != lfs["sha256"]:
                os.rename(out, out + ".BAD")
                raise RuntimeError(f"sha256 mismatch for {name}: {got} != {lfs['sha256']}")
            record["files"][name] = {"sha256": got, "size": lfs["size"]}
        else:
            small_file(repo, rev, name, out)
            record["files"][name] = {"sha256": sha256(out), "size": os.path.getsize(out)}
    record["staged_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(os.path.join(d, "STAGED.json"), "w") as f:
        json.dump(record, f, indent=1, sort_keys=True)
    log(f"STAGED {cid}" + (f" -> {d}" if dest else ""))


def main(argv):
    configs = {c["id"]: c for c in json.load(open(MATRIX))["configs"]}
    if argv and argv[0] == "--remove":
        for cid in argv[1:]:
            shutil.rmtree(os.path.join(DEST, cid))
            log(f"removed {cid}")
        return
    conns = int(argv[argv.index("--conns") + 1]) if "--conns" in argv else 8
    local = argv[argv.index("--local") + 1] if "--local" in argv else None
    ids = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] not in ("--conns", "--local"))]
    for cid in ids:
        log(f"staging {cid}")
        stage(configs[cid], conns, local)


if __name__ == "__main__":
    main(sys.argv[1:])
