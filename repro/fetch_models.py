#!/usr/bin/env python3
"""Download the paper's proposal checkpoints (bf16 safetensors + config/tokenizer) at pinned revisions.

usage: python3 repro/fetch_models.py [repo ...]      # default: all five, smallest first
Writes models/repro/<org>__<name>/ and models/repro/manifest.json (repo, revision, files, sha256 of LFS files).
Large files are fetched as 64 MB HTTP range parts over N connections (the Hub link here runs at ~1 MB/s per
connection); finished parts survive a restart. Gemma-3-1B (original + QAT) is gated and skipped for now (R-003).
"""
import hashlib, json, os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "models", "repro")
REPOS = ["HuggingFaceTB/SmolLM3-3B", "tiiuae/Falcon3-3B-Instruct", "ibm-granite/granite-4.0-micro",
         "microsoft/Phi-4-mini-instruct", "Qwen/Qwen3-4B"]
PART, N = 64 << 20, 32
SMALL = (".json", ".txt", ".model", ".jinja", ".py", ".tiktoken")


def api(path):
    return json.load(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/{path}",
                                                                   headers={"User-Agent": "eb"}), timeout=60))


def curl(url, dst, rng=None):
    for i in range(200):  # the link drops for minutes at a time: back off instead of giving up
        cmd = ["curl", "-sSL", "--max-time", "900", "-o", dst + ".tmp", url] + (["-r", rng] if rng else [])
        if subprocess.run(cmd).returncode == 0:
            os.replace(dst + ".tmp", dst)
            return
        time.sleep(min(60, 2 * (i + 1)))
    raise RuntimeError(f"failed: {url} {rng}")


def big(url, dst, size, sha):
    if os.path.exists(dst + ".ok"):
        return
    pd = dst + ".parts"
    os.makedirs(pd, exist_ok=True)
    jobs = [(os.path.join(pd, f"{i:05d}"), lo, min(lo + PART, size) - 1) for i, lo in enumerate(range(0, size, PART))]

    def one(j):
        p, lo, hi = j
        if not (os.path.exists(p) and os.path.getsize(p) == hi - lo + 1):
            curl(url, p, f"{lo}-{hi}")
    with ThreadPoolExecutor(N) as ex:
        list(ex.map(one, jobs))
    h = hashlib.sha256()
    with open(dst, "wb") as out:
        for p, _, _ in jobs:
            with open(p, "rb") as f:
                while b := f.read(8 << 20):
                    h.update(b)
                    out.write(b)
    if h.hexdigest() != sha:
        os.remove(dst)
        raise SystemExit(f"sha256 mismatch: {dst}")
    for p, _, _ in jobs:
        os.remove(p)
    os.rmdir(pd)
    open(dst + ".ok", "w").write(sha + "\n")


def fetch(repo, manifest):
    rev = api(f"models/{repo}")["sha"]
    d = os.path.join(OUT, repo.replace("/", "__"))
    os.makedirs(d, exist_ok=True)
    files = []
    for t in api(f"models/{repo}/tree/{rev}?recursive=1"):
        p = t["path"]
        if t["type"] != "file" or "/" in p or not (p.endswith(".safetensors") or p.endswith(SMALL)):
            continue
        url, dst = f"https://huggingface.co/{repo}/resolve/{rev}/{p}", os.path.join(d, p)
        if "lfs" in t:
            big(url, dst, t["size"], t["lfs"]["oid"])
            files.append(dict(path=p, bytes=t["size"], sha256=t["lfs"]["oid"]))
        else:
            if not os.path.exists(dst):
                curl(url, dst)
            files.append(dict(path=p, bytes=os.path.getsize(dst)))
        print(f"{repo}: {p} ok", flush=True)
    manifest[repo] = dict(revision=rev, dir=d, files=files)
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    print(f"{repo}: DONE @ {rev}", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    mp = os.path.join(OUT, "manifest.json")
    manifest = json.load(open(mp)) if os.path.exists(mp) else {}
    for r in sys.argv[1:] or REPOS:
        fetch(r, manifest)
    print("FETCH_DONE", flush=True)
