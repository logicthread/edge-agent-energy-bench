"""Token counts of candidate renderings (render.py) under each local roster tokenizer.

Uses the pinned llama.cpp b11146 `llama-tokenize` on the roster GGUFs (no BOS, no chat template).
What is measured:
  screen    single-turn renderings longer than SINGLE_TURN_MAX_TOKENS UTF-8 bytes. Shorter ones need
            no measurement: every token of these byte-fallback tokenizers covers >= 1 byte, so
            tokens <= bytes and they pass the screen by construction.
  telecom   every 57th telecom ticket (all tickets share one ~39K-char prefix).
  selected  every source_id in the built sets (*.jsonl next to this file), for exact per-item counts.
Results are cached per (rendering sha256, model) in work/phase1_token_cache.jsonl, so reruns and
crashes lose nothing.

usage: python3 benchmarks/phase1/measure_tokens.py <upstream_dir> [--jobs 8]
"""
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
TOKENIZE = os.path.join(ROOT, "third_party", "llama-b11146", "llama-b11146", "llama-tokenize")
MODELS = ["LFM2.5-2.6B-QAD-Q4_0", "gemma-4-E2B_q4_0-it", "Qwen3.5-4B-Q4_K_M", "granite-4.0-h-micro-Q4_0"]
SINGLE_TURN_MAX_TOKENS = 6144
TELECOM_STRIDE = 57
CACHE = os.path.join(ROOT, "work", "phase1_token_cache.jsonl")
OUT = os.path.join(HERE, "token_counts.json")


def count(model, path, tries=4):
    # --ids prints only a Python list of token ids; token *pieces* can be invalid UTF-8 fragments.
    for _ in range(tries):
        out = subprocess.run([TOKENIZE, "-m", os.path.join(ROOT, "models", model + ".gguf"), "-f", path,
                              "--ids", "--log-disable", "--no-bos"], capture_output=True).stdout
        lines = out.decode("utf-8", errors="replace").strip().splitlines()
        if lines and lines[-1].startswith("[") and lines[-1].endswith("]"):
            return len(json.loads(lines[-1]))
    raise RuntimeError(f"llama-tokenize failed: {model} {path}")


def keys_to_measure(items):
    single = set()
    for cat in render.SINGLE_CATS:
        single |= {k for k in items if k.startswith(cat + "_")}
    screen = sorted(k for k in single if len(items[k].encode()) > SINGLE_TURN_MAX_TOKENS)
    telecom = sorted(k for k in items if k.startswith("telecom::"))[::TELECOM_STRIDE]
    selected = set()
    for path in glob.glob(os.path.join(HERE, "*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            selected.add(("telecom::" if r["source"] == "tau2_bench" else "") + r["source_id"])
    return sorted(set(screen) | set(telecom) | selected), len(screen)


def main(upstream, jobs=8):
    items = render.render_all(upstream)
    keys, n_screen = keys_to_measure(items)
    cache = {}
    if os.path.exists(CACHE):
        for line in open(CACHE):
            r = json.loads(line)
            cache[(r["sha256"], r["model"])] = r["n"]
    digest = {k: hashlib.sha256(items[k].encode()).hexdigest() for k in keys}
    result = {k: {} for k in keys}
    todo = []
    for k in keys:
        for m in MODELS:
            if (digest[k], m) in cache:
                result[k][m] = cache[(digest[k], m)]
            else:
                todo.append((k, m))
    print(f"{len(keys)} renderings ({n_screen} over the byte bound); {len(todo)} tokenizer calls to run", flush=True)
    tmp = tempfile.mkdtemp(prefix="phase1_tok_")
    paths = {}
    for i, k in enumerate(sorted({k for k, _ in todo})):
        paths[k] = os.path.join(tmp, f"{i}.txt")
        with open(paths[k], "w") as f:
            f.write(items[k])
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "a") as out, cf.ThreadPoolExecutor(jobs) as ex:
        futs = {ex.submit(count, m, paths[k]): (k, m) for k, m in todo}
        for fut in cf.as_completed(futs):
            k, m = futs[fut]
            result[k][m] = fut.result()
            out.write(json.dumps({"sha256": digest[k], "model": m, "n": result[k][m]}) + "\n")
            out.flush()
    meta = {"tokenizer_binary": "llama.cpp b11146 llama-tokenize --ids --no-bos", "models": MODELS,
            "chat_template": None, "rendering": "benchmarks/phase1/render.py",
            "single_turn_screen": f"exact count only when UTF-8 bytes > {SINGLE_TURN_MAX_TOKENS} (tokens <= bytes otherwise)",
            "telecom_stride": TELECOM_STRIDE}
    with open(OUT, "w") as f:
        json.dump({"meta": meta, "counts": result}, f, indent=0, sort_keys=True)
        f.write("\n")
    print(len(result), "renderings measured ->", OUT)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 8)
