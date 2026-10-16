#!/usr/bin/env python3
"""Download the source weights in sources.json with parallel HTTP range requests, then sha256-verify.

usage: python3 models/src/fetch.py [file ...]      # default: every entry, in order
The Hub CDN caps each connection at well under 1 MB/s here, so one file is fetched as 64 MB parts over
N connections. Finished parts are kept (<file>.parts/), so a re-run resumes.
"""
import hashlib, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PART = 64 << 20
N = 48


def part(url, path, lo, hi):
    if os.path.exists(path) and os.path.getsize(path) == hi - lo + 1:
        return
    for _ in range(20):
        r = subprocess.run(["curl", "-sSL", "--max-time", "900", "-r", f"{lo}-{hi}", "-o", path + ".tmp", url])
        if r.returncode == 0 and os.path.getsize(path + ".tmp") == hi - lo + 1:
            os.replace(path + ".tmp", path)
            return
    raise RuntimeError(f"part {lo}-{hi} failed")


def fetch(e):
    dst = os.path.join(HERE, e["file"])
    if os.path.exists(dst + ".ok"):
        return
    pd = dst + ".parts"
    os.makedirs(pd, exist_ok=True)
    jobs = [(e["url"], os.path.join(pd, f"{i:05d}"), lo, min(lo + PART, e["bytes"]) - 1)
            for i, lo in enumerate(range(0, e["bytes"], PART))]
    with ThreadPoolExecutor(N) as ex:
        for k, _ in enumerate(ex.map(lambda j: part(*j), jobs)):
            if k % 10 == 0:
                print(f"{e['file']}: {k + 1}/{len(jobs)} parts", flush=True)
    h = hashlib.sha256()
    with open(dst, "wb") as out:
        for j in jobs:
            with open(j[1], "rb") as f:
                while b := f.read(8 << 20):
                    h.update(b)
                    out.write(b)
    if h.hexdigest() != e["sha256"]:
        os.remove(dst)
        raise SystemExit(f"{e['file']}: sha256 mismatch")
    for j in jobs:
        os.remove(j[1])
    os.rmdir(pd)
    open(dst + ".ok", "w").write(e["sha256"] + "\n")
    print(f"{e['file']}: OK sha256 {e['sha256']}", flush=True)


if __name__ == "__main__":
    src = json.load(open(os.path.join(HERE, "sources.json")))
    for f in sys.argv[1:] or list(src):
        fetch(src[f])
    print("FETCH_DONE", flush=True)
