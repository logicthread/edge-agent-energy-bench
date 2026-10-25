#!/usr/bin/env python3
"""Quality pass (paper §2.3): WikiText-2 strided NLL and ARC-Easy answer likelihood. No energy measured here.

usage: .venv-repro/bin/python repro/quality.py <model_short> <bf16|nf4|fp8> [--arc-n 128] [--tokens 32768]

WikiText: "\\n\\n".join(test rows), tokenized once by the model's tokenizer (default special tokens), first 32,768
tokens; windows of 512 with stride 256; each target scored once; the first token has no context and is excluded
(32,767 scored). NLL is token-weighted over all scored targets; PPL = exp(NLL).
ARC-Easy: 128 test items ordered by sha256("0:" + id) (R-005). Prompt "Question: {q}\\nAnswer:"; each choice is the
continuation " {text}"; score = sum log p(continuation | prompt). acc = argmax score; acc_norm = argmax score /
len(continuation in UTF-8 bytes) (lm-eval-harness convention). Per-item correctness is saved for paired bootstrap.
Output: results/2026-10-17_repro_quant_tradeoffs/quality/<model>__<fmt>.json
"""
import hashlib, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


@torch.no_grad()
def wikitext(tok, m, n_tokens, ctx=512, stride=256):
    text = open(os.path.join(C.DATA, "wikitext2_test.txt")).read()
    ids = tok(text, return_tensors="pt").input_ids[0][:n_tokens]
    nll, n, prev_end = 0.0, 0, 0
    for begin in range(0, len(ids), stride):
        end = min(begin + ctx, len(ids))
        x = ids[begin:end].unsqueeze(0).to("mps")
        logp = torch.log_softmax(m(x).logits[0, :-1].float(), -1)
        tgt = x[0, 1:]
        lp = logp.gather(1, tgt.unsqueeze(1)).squeeze(1)  # lp[j] = log p(x[j+1] | x[:j+1])
        first_new = max(prev_end - begin, 1)  # absolute positions >= prev_end not yet scored; position 0 never
        sel = lp[first_new - 1:]
        nll -= sel.sum().item()
        n += sel.numel()
        prev_end = end
        if end == len(ids):
            break
    return dict(nll=nll / n, ppl=math.exp(nll / n), scored_tokens=n, corpus_tokens=len(ids))


@torch.no_grad()
def arc(tok, m, n_items):
    rows = [json.loads(line) for line in open(os.path.join(C.DATA, "arc_easy_test.jsonl"))]
    rows.sort(key=lambda r: hashlib.sha256(f"0:{r['id']}".encode()).hexdigest())
    items = []
    for r in rows[:n_items]:
        prompt = f"Question: {r['question']}\nAnswer:"
        p_ids = tok(prompt).input_ids
        scores = []
        for text in r["choices"]["text"]:
            cont = " " + text
            full = tok(prompt + cont).input_ids
            x = torch.tensor([full], device="mps")
            logp = torch.log_softmax(m(x).logits[0, :-1].float(), -1)
            k = len(full) - len(p_ids)  # continuation tokens (prompt tokenization is a prefix for these tokenizers; checked below)
            tg = x[0, -k:]
            s = logp[-k:].gather(1, tg.unsqueeze(1)).sum().item()
            scores.append((s, s / len(cont.encode()), full[:len(p_ids)] == p_ids))
        gold = r["choices"]["label"].index(r["answerKey"])
        items.append(dict(id=r["id"], gold=gold, acc=int(max(range(len(scores)), key=lambda i: scores[i][0]) == gold),
                          acc_norm=int(max(range(len(scores)), key=lambda i: scores[i][1]) == gold),
                          prefix_ok=all(s[2] for s in scores)))
    return dict(acc=sum(i["acc"] for i in items) / len(items), acc_norm=sum(i["acc_norm"] for i in items) / len(items),
                n=len(items), prefix_mismatch=sum(not i["prefix_ok"] for i in items), items=items)


def main():
    a = sys.argv[1:]
    short, fmt = a[0], a[1]
    n_arc = int(a[a.index("--arc-n") + 1]) if "--arc-n" in a else 128
    n_tok = int(a[a.index("--tokens") + 1]) if "--tokens" in a else 32768
    out_dir = os.path.join(C.RUN, "quality")
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    try:
        tok, m, rev = C.load(short, fmt)
    except Exception as e:  # noqa: BLE001  -- a format that cannot load on MPS is a result, recorded as such
        json.dump(dict(model=short, format=fmt, error=f"{type(e).__name__}: {e}"[:2000]),
                  open(os.path.join(out_dir, f"{short}__{fmt}.json"), "w"), indent=1)
        print("LOAD FAILED:", type(e).__name__, str(e)[:300])
        sys.exit(2)
    res = dict(model=short, repo=C.BY_SHORT[short], revision=rev, format=fmt, weight_bytes=C.weight_bytes(m),
               n_params=sum(p.numel() for p in m.parameters()), torch=torch.__version__)
    res["wikitext"] = wikitext(tok, m, n_tok)
    print(short, fmt, "wikitext", {k: v for k, v in res["wikitext"].items()}, flush=True)
    res["arc"] = arc(tok, m, n_arc)
    print(short, fmt, "arc acc", res["arc"]["acc"], "acc_norm", res["arc"]["acc_norm"], flush=True)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out_dir, f"{short}__{fmt}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
