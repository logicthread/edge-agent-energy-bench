#!/usr/bin/env python3
"""Eval data at pinned revisions: WikiText-2 raw test (Salesforce/wikitext) and ARC-Easy test (allenai/ai2_arc).

usage: .venv-repro/bin/python repro/fetch_data.py
Writes models/repro/data/{wikitext2_test.txt, arc_easy_test.jsonl, data_manifest.json}.
WikiText text = "\\n\\n".join(rows), the usual Hugging Face perplexity recipe.
"""
import hashlib, io, json, os, urllib.request
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "models", "repro", "data")
SETS = [("Salesforce/wikitext", "wikitext-2-raw-v1/test-"), ("allenai/ai2_arc", "ARC-Easy/test-")]


def get(url, js=True):
    r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "eb"}), timeout=120).read()
    return json.loads(r) if js else r


def main():
    os.makedirs(OUT, exist_ok=True)
    man = {}
    for repo, prefix in SETS:
        rev = get(f"https://huggingface.co/api/datasets/{repo}")["sha"]
        files = [t["path"] for t in get(f"https://huggingface.co/api/datasets/{repo}/tree/{rev}?recursive=1")
                 if t["path"].startswith(prefix) and t["path"].endswith(".parquet")]
        tables = []
        for f in sorted(files):
            raw = get(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{f}", js=False)
            man[f"{repo}/{f}"] = dict(revision=rev, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
            tables.append(pq.read_table(io.BytesIO(raw)).to_pylist())
        rows = [r for t in tables for r in t]
        if "wikitext" in repo:
            open(os.path.join(OUT, "wikitext2_test.txt"), "w").write("\n\n".join(r["text"] for r in rows))
        else:
            with open(os.path.join(OUT, "arc_easy_test.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        print(repo, rev, len(rows), "rows")
    json.dump(man, open(os.path.join(OUT, "data_manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
