#!/usr/bin/env python3
"""Sensitivity-guided bit allocation (Part C §3B step 2, recipe 5) under an exact byte budget.

usage: .venv/bin/python tools/quant/allocate.py <model> <name> <target> [--types q3_k,q4_k,q5_k,q6_k,q8_0]
  target  bytes, or iso:<recipe> (same tensor bytes as that recipe), or fill:<GB> (the measured-footprint budget:
          GB*1e9 minus the model's non-weight footprint from the vendor d065 measurement, minus a 30 MB margin)

Sensitivity per unit (tools/quant/recipes.units): from kl.jsonl,
  dKL(probe) = KL(probe) - KL(u_q8), summed over the two eval sets (wiki + agent).
  Group probes give the total per class (ffn_gate_up, ffn_down, mixer, attention, embed_head); per-block probes give
  how that total splits over blocks: s(b, c) = dKL(class c) * dKL(block b) / sum of dKL(block) over blocks having c.
  KL of a unit at type t is modelled as s * 4^-(bpw(t) - bpw(q4_k)) (quantization noise power halves per half bit).
Greedy: start every unit at the lowest type, apply the upgrade with the best modelled dKL saved per byte until the
budget is used. The final recipe is sized with llama-quantize --dry-run and trimmed until it fits; its real KL is then
measured by study.py like any other recipe (the model is an allocation heuristic, not a result).
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import recipes as R  # noqa: E402
import study as S  # noqa: E402

BPW = {"q3_k": 3.4375, "q4_k": 4.5, "q5_k": 5.5, "q6_k": 6.5625, "q8_0": 8.5, "f16": 16.0}


def kl_rows(model):
    rows = {}
    for r in map(json.loads, open(os.path.join(S.RUN, "kl.jsonl"))):
        if r["model"] == model:
            rows.setdefault(r["recipe"], {})[r["set"]] = r["kld"]
    return rows


def sensitivities(model):
    L, kl = R.LAYOUT[model], kl_rows(model)
    ref = sum(kl["u_q8"].values())
    d = lambda name: max(sum(kl[name].values()) - ref, 1e-9)  # noqa: E731
    blk = {b: d(f"pb{b:02d}") for b in range(L["blocks"])}
    s = {"embed_head": d("p_embed")}
    mixer_blocks = [b for b in range(L["blocks"]) if b not in L["attn"]]
    for c, total, blocks in (("ffn_gate_up", d("p_ffn_gate_up"), range(L["blocks"])),
                             ("ffn_down", d("p_ffn_down"), range(L["blocks"])),
                             ("mixer", d("p_attn"), L["attn"]),
                             ("mixer", d(f"p_{L['mixer_name']}"), mixer_blocks)):
        z = sum(blk[b] for b in blocks)
        for b in blocks:
            s[f"b{b:02d}.{c}"] = total * blk[b] / z
    return s


def unit_params(model):
    from gguf import GGUFReader
    tensors = [(t.name, int(__import__("numpy").prod(t.shape))) for t in GGUFReader(R.MODELS[model]["src"]).tensors]
    out = {}
    for u, pats in R.units(model).items():
        out[u] = sum(n for name, n in tensors if any(re.search(p, name) for p in pats))
    return out


def target_bytes(model, spec):
    if spec.startswith("iso:"):
        rec = R.RECIPES[model][spec[4:]]
        return S.tensor_bytes(rec["existing"]) if rec.get("existing") else S.dry_size(model, rec)
    if spec.startswith("fill:"):
        fp = json.load(open(os.path.join(S.RUN, "footprint_vendor", "footprint.json")))
        L = R.LAYOUT[model]
        row = next(r for r in fp if r["config"] == "d065" and r["model"] == L["vendor_id"])
        nonweight = row["footprint_gib"] * 2 ** 30 - S.tensor_bytes(L["vendor"])
        return float(spec[5:]) * 1e9 - nonweight - 30e6
    return float(spec)


def allocate(model, target, types):
    s, n = sensitivities(model), unit_params(model)
    state = {u: 0 for u in s}
    cost = lambda u, i: n[u] * BPW[types[i]] / 8  # noqa: E731
    klm = lambda u, i: s[u] * 4 ** -(BPW[types[i]] - BPW["q4_k"])  # noqa: E731
    order = []
    while True:
        best = None
        for u, i in state.items():
            if i + 1 < len(types) and n[u]:
                eff = (klm(u, i) - klm(u, i + 1)) / (cost(u, i + 1) - cost(u, i))
                if best is None or eff > best[0]:
                    best = (eff, u)
        if best is None:
            break
        state[best[1]] += 1
        order.append(dict(state))
    return order, s, n


def tt_of(model, state, types):
    us = R.units(model)
    return [[p, types[i]] for u, i in state.items() for p in us[u]]


def main():
    model, name, spec, *rest = sys.argv[1:]
    types = rest[rest.index("--types") + 1].split(",") if "--types" in rest else ["q3_k", "q4_k", "q5_k", "q6_k", "q8_0"]
    target = target_bytes(model, spec)
    order, s, n = allocate(model, target, types)
    # largest greedy prefix whose real (--dry-run) size fits: binary search
    lo, hi = 0, len(order) - 1
    sized = {}

    def size(k):
        if k not in sized:
            sized[k] = S.dry_size(model, dict(base="q8_0", imatrix=True, tt=tt_of(model, order[k], types)))
        return sized[k]
    if size(lo) > target:
        sys.exit(f"even the all-{types[0]} allocation ({size(lo) / 2**20:.0f} MiB) exceeds the target {target / 2**20:.0f} MiB")
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if size(mid) <= target else (lo, mid - 1)
    st = order[lo]
    hist = {}
    for u, i in st.items():
        hist[types[i]] = hist.get(types[i], 0) + n[u]
    tot = sum(hist.values())
    label = f"knapsack {spec} (" + ", ".join(f"{t} {100 * hist.get(t, 0) / tot:.0f}%" for t in types if hist.get(t)) + ")"
    out = dict(model=model, name=name, base="q8_0", target=spec, target_bytes=target, dry_bytes=size(lo), label=label,
               types=types, state={u: types[i] for u, i in st.items()}, sensitivity=s, params=n, tt=tt_of(model, st, types))
    path = os.path.join(S.WORK, model, f"alloc_{name}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"{name}: {size(lo) / 2**20:.1f} MiB (target {target / 2**20:.1f}) {label} -> {path}")


if __name__ == "__main__":
    main()
