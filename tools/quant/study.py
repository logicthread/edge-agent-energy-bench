#!/usr/bin/env python3
"""Mixed-precision / iso-memory quantization study (Part C §3B), llama.cpp b11146.

usage: .venv/bin/python tools/quant/study.py <model> <recipe|all|dry> [...]

  dry          print the --dry-run size of every recipe of <model> (no files written)
  <recipe>     build the GGUF (work/quant/<model>/<recipe>.gguf, skipped if present) and measure KL divergence and
               top-1 agreement vs the model's reference on two held-out sets (tools/quant/evalsets.py):
                 wiki   wikitext-2 test, ctx 512, 24 chunks  (6.1K scored tokens)
                 agent  the 40 rebuilt agent transcripts, ctx 1024, 12 chunks (6.1K scored tokens)
               One JSON line per (recipe, set) is appended to <RUN>/kl.jsonl; the per-tensor type map of every
               built GGUF goes to <RUN>/recipes/<model>__<recipe>.json.

Recipes live in tools/quant/recipes.py. Reference = BF16 where we have it; for Gemma the vendor QAT Q4_0 GGUF
(the squeeze only re-quantizes tensors outside the QAT layers, so KL vs the deployed model is the damage measure).
"""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import recipes as R  # noqa: E402

BIN = os.path.join(ROOT, "third_party/llama-b11146/llama-b11146")
RUN = os.path.join(ROOT, "results", "2026-10-17_mixed_precision_4gb")
WORK = os.path.join(ROOT, "work", "quant")
SETS = {"wiki": ("wiki_eval.txt", 512, 24), "agent": ("agent_eval.txt", 1024, 12)}


def sh(cmd, log=None):
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if log:
        open(log, "w").write(" ".join(cmd) + "\n\n" + r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"rc={r.returncode}: {' '.join(cmd)}\n{(r.stdout + r.stderr)[-2000:]}")
    return r.stdout + r.stderr


def wdir(model):
    d = os.path.join(WORK, model)
    os.makedirs(d, exist_ok=True)
    return d


def sets(model):
    d = os.path.join(wdir(model), "sets")
    if not os.path.exists(os.path.join(d, "agent_eval.txt")):
        sh([os.path.join(ROOT, ".venv/bin/python"), os.path.join(HERE, "evalsets.py"), R.MODELS[model]["ref"], d])
    return d


def imatrix(model):
    """Importance matrix from the reference model on wikitext-2 train (general text only; see evalsets.py)."""
    m = R.MODELS[model]
    out = os.path.join(wdir(model), "imatrix.gguf")
    if not os.path.exists(out):
        sh([os.path.join(BIN, "llama-imatrix"), "-m", m["ref"], "-f", os.path.join(sets(model), "wiki_calib.txt"),
            "-c", "512", "--chunks", str(R.IMATRIX_CHUNKS), "-ngl", "99", "-o", out],
           log=os.path.join(wdir(model), "imatrix.log"))
    return out


def qcmd(model, rec, out, dry=False):
    m = R.MODELS[model]
    cmd = [os.path.join(BIN, "llama-quantize")]
    if dry:
        cmd.append("--dry-run")
    if m.get("requant"):
        cmd.append("--allow-requantize")
    if rec.get("pure", True):
        cmd.append("--pure")
    if rec.get("imatrix"):
        cmd += ["--imatrix", imatrix(model)]
    for pat, t in rec.get("tt", []):
        cmd += ["--tensor-type", f"{pat}={t}"]
    return cmd + [m["src"], out, rec["base"]]


def dry_size(model, rec):
    out = sh(qcmd(model, rec, "/dev/null", dry=True))
    mib = float(re.search(r"quant size\s*=\s*([\d.]+) MiB", out).group(1))
    return mib * 2 ** 20


def tensor_map(path):
    from gguf import GGUFReader
    r = GGUFReader(path)
    return [(t.name, t.tensor_type.name, int(t.n_bytes)) for t in r.tensors]


def tensor_bytes(path):
    return sum(b for _, _, b in tensor_map(path))


def build(model, name):
    rec = R.RECIPES[model][name]
    if rec.get("existing"):
        return rec["existing"]
    out = os.path.join(wdir(model), f"{name}.gguf")
    if not os.path.exists(out):
        sh(qcmd(model, rec, out + ".tmp"), log=os.path.join(wdir(model), f"{name}.quantize.log"))
        os.replace(out + ".tmp", out)
    return out


def base_logits(model, s):
    f, c, n = SETS[s]
    out = os.path.join(wdir(model), f"base_{s}.kld")
    if not os.path.exists(out):
        sh([os.path.join(BIN, "llama-perplexity"), "-m", R.MODELS[model]["ref"], "-f", os.path.join(sets(model), f),
            "-c", str(c), "--chunks", str(n), "-ngl", "99", "--kl-divergence-base", out + ".tmp"])
        os.replace(out + ".tmp", out)
    return out


def kl(model, gguf, s):
    _, c, n = SETS[s]
    out = sh([os.path.join(BIN, "llama-perplexity"), "-m", gguf, "-c", str(c), "--chunks", str(n), "-ngl", "99",
              "--kl-divergence-base", base_logits(model, s), "--kl-divergence"])

    def g(label, pct=False):
        mm = re.search(re.escape(label) + r"\s*:\s*(-?[\d.]+)(?:\s*±\s*([\d.]+))?", out)
        return (float(mm.group(1)), float(mm.group(2)) if mm.group(2) else None) if mm else (None, None)
    kld, kld_se = g("Mean    KLD")
    top1, top1_se = g("Same top p")
    return dict(kld=kld, kld_se=kld_se, kld_p99=g("99.0%   KLD")[0], kld_max=g("Maximum KLD")[0],
                top1_pct=top1, top1_se=top1_se, ppl_ratio=g("Mean PPL(Q)/PPL(base)")[0], rms_dp_pct=g("RMS Δp")[0])


def summarize(tm):
    """Bytes per tensor group and type, for the recipe table."""
    groups = {}
    for name, t, b in tm:
        k = R.group_of(name)
        e = groups.setdefault(k, {})
        e[t] = e.get(t, 0) + b
    return groups


def run(model, name):
    os.makedirs(os.path.join(RUN, "recipes"), exist_ok=True)
    rec = R.RECIPES[model][name]
    t0 = time.time()
    g = build(model, name)
    tm = tensor_map(g)
    fb = os.path.getsize(g)
    tb = sum(b for _, _, b in tm)
    json.dump(dict(model=model, recipe=name, spec=rec, file_bytes=fb, tensor_bytes=tb, groups=summarize(tm),
                   tensors=tm), open(os.path.join(RUN, "recipes", f"{model}__{name}.json"), "w"), indent=0)
    for s in SETS:
        row = dict(model=model, recipe=name, set=s, ref=R.MODELS[model]["ref_label"], file_bytes=fb,
                   label=rec.get("label", name), **kl(model, g, s),
                   ts=time.strftime("%Y-%m-%dT%H:%M:%S"), secs=round(time.time() - t0, 1))
        print(json.dumps(row), flush=True)
        with open(os.path.join(RUN, "kl.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
    if name.startswith("p") and not rec.get("existing"):
        os.remove(g)  # sensitivity probes are only needed for their KL rows (rebuildable)


if __name__ == "__main__":
    model, *names = sys.argv[1:]
    if names == ["dry"]:
        for n, rec in R.RECIPES[model].items():
            if rec.get("existing"):
                print(f"{n:28s} {os.path.getsize(rec['existing']) / 2**20:9.1f} MiB  (existing file)")
            else:
                print(f"{n:28s} {dry_size(model, rec) / 2**20:9.1f} MiB  {rec.get('label', '')}")
        sys.exit()
    if names == ["all"]:
        names = list(R.RECIPES[model])
    done = set()
    if os.path.exists(os.path.join(RUN, "kl.jsonl")):
        done = {(r["model"], r["recipe"]) for r in map(json.loads, open(os.path.join(RUN, "kl.jsonl")))}
    for n in names:
        if (model, n) in done:
            print(f"skip {n} (in kl.jsonl)")
            continue
        run(model, n)
