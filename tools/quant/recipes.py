"""Quantization recipes for the 4 GB tier (budget 3.6 GB measured peak footprint = 4 GB minus 10% headroom, D-064).

A recipe is: base ggml type for every 2-D weight (--pure, so no hidden k-quant mixture unless pure=False),
plus ordered (regex, type) overrides (first match wins, so put specific patterns first). Patterns are anchored:
an unanchored "token_embd" also matches Gemma's "per_layer_token_embd".
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
M = lambda f: os.path.join(ROOT, "models", f)  # noqa: E731
S = lambda f: os.path.join(ROOT, "models", "src", f)  # noqa: E731

IMATRIX_CHUNKS = 128  # x 512 tokens of wikitext-2 train

MODELS = {
    "gemma": dict(src=M("gemma-4-E2B_q4_0-it.gguf"), ref=M("gemma-4-E2B_q4_0-it.gguf"), requant=True,
                  ref_label="vendor QAT Q4_0 GGUF (deployed model)"),
    "lfm": dict(src=S("LFM2.5-2.6B-BF16.gguf"), ref=S("LFM2.5-2.6B-BF16.gguf"), ref_label="BF16"),
    "granite": dict(src=S("granite-4.0-h-micro-Q8_0.gguf"), ref=S("granite-4.0-h-micro-Q8_0.gguf"), ref_label="vendor Q8_0 (bf16 download too slow)", requant=True),
    "qwen": dict(src=S("Qwen3.5-4B-Q8_0.gguf"), ref=S("Qwen3.5-4B-Q8_0.gguf"), ref_label="Q8_0 (unsloth; BF16 download too slow)", requant=True),
}


def group_of(name):
    n = re.sub(r"^blk\.\d+\.", "", name)
    if name.startswith("per_layer_token_embd"):
        return "ple_table"
    if name.startswith("token_embd") or name.startswith("output."):
        return "embed_head"
    if not name.startswith("blk."):
        return "other"
    if n.startswith(("ffn_gate", "ffn_up")):
        return "ffn_gate_up"
    if n.startswith("ffn_down"):
        return "ffn_down"
    if n.startswith("shortconv"):
        return "conv"
    if n.startswith("ssm_") and "attn_qkv" not in n:
        return "ssm"  # Granite Mamba-2 in/out; Qwen DeltaNet ssm_out (grouped with deltanet below by caller if needed)
    if n.startswith(("attn_qkv", "attn_gate")):
        return "deltanet"
    if n.startswith("attn_"):
        return "attn"
    return "blk_other"


# Gemma: keep every vendor-QAT tensor bit-identical (same type -> copied verbatim by llama-quantize);
# only the per-layer-embedding table (PLE, a lookup: memory but ~no per-token bandwidth) and the tied
# embedding/head change. Base type Q4_0 = the QAT type, so --pure + same-type copy leaves blk.* untouched.
G_KEEP = [(r"^per_layer_model_proj\.weight", "f16")]
RECIPES = {
    "gemma": {
        "vendor": dict(existing=M("gemma-4-E2B_q4_0-it.gguf"), label="vendor QAT Q4_0, PLE+embed Q6_K"),
        "ple_q5k": dict(base="q4_0", tt=G_KEEP + [(r"^per_layer_token_embd", "q5_k"), (r"^token_embd", "q6_k")],
                        label="PLE Q5_K"),
        "ple_q4k": dict(base="q4_0", tt=G_KEEP + [(r"^per_layer_token_embd", "q4_k"), (r"^token_embd", "q6_k")],
                        label="PLE Q4_K"),
        "ple_q4_0": dict(base="q4_0", tt=G_KEEP + [(r"^per_layer_token_embd", "q4_0"), (r"^token_embd", "q6_k")],
                         label="PLE Q4_0"),
        "ple_q3k": dict(base="q4_0", tt=G_KEEP + [(r"^per_layer_token_embd", "q3_k"), (r"^token_embd", "q6_k")],
                        label="PLE Q3_K (one step lower, rule 6)"),
    },
}

# ---------------------------------------------------------------- BF16/Q8_0-sourced models
# Layout (from the GGUFs): blocks, attention block indices, and the per-block "mixer" weights.
LAYOUT = {
    "lfm": dict(blocks=30, attn=[2, 5, 9, 13, 17, 21, 24, 27], mixer=r"shortconv\.(in|out)_proj", mixer_name="conv",
                vendor=M("LFM2.5-2.6B-QAD-Q4_0.gguf"), vendor_id="lfm2.5-2.6b-qad-q4_0", vendor_label="vendor QAD Q4_0"),
    "granite": dict(blocks=40, attn=[5, 15, 25, 35], mixer=r"ssm_(in|out)\.weight", mixer_name="mamba",
                    vendor=M("granite-4.0-h-micro-Q4_0.gguf"), vendor_id="granite-4.0-h-micro-q4_0", vendor_label="vendor PTQ Q4_0"),
    "qwen": dict(blocks=32, attn=[3, 7, 11, 15, 19, 23, 27, 31], mixer=r"(attn_qkv|attn_gate|ssm_out)\.weight",
                 mixer_name="deltanet", vendor=M("Qwen3.5-4B-Q4_K_M.gguf"), vendor_id="qwen3.5-4b-q4_k_m", vendor_label="unsloth Q4_K_M (imatrix)"),
}
# llama-quantize itself leaves 1-D tensors and the conv kernels (ssm_conv1d, shortconv.conv) unquantized; nothing forced
KEEP = []
LOW, HIGH = "q4_k", "q8_0"  # sensitivity probe: one unit at LOW, everything else HIGH


def units(model):
    """Disjoint tensor groups: embedding/head, and per block: ffn_gate_up, ffn_down, mixer (conv/SSM/DeltaNet or attention)."""
    L = LAYOUT[model]
    out = {"embed_head": [r"^token_embd\.weight$"]}
    for b in range(L["blocks"]):
        out[f"b{b:02d}.ffn_gate_up"] = [rf"^blk\.{b}\.ffn_(gate|up)\.weight$"]
        out[f"b{b:02d}.ffn_down"] = [rf"^blk\.{b}\.ffn_down\.weight$"]
        out[f"b{b:02d}.mixer"] = ([rf"^blk\.{b}\.attn_(q|k|v|output)\.weight$"] if b in L["attn"]
                                  else [rf"^blk\.{b}\.{L['mixer']}"])
    return out


def probe(model, pats, low=LOW):
    return dict(base=HIGH, imatrix=True, tt=KEEP + [(p, low) for p in pats], label=f"probe {low}")


def generated(model):
    L = LAYOUT[model]
    u = units(model)
    r = {
        "vendor": dict(existing=L["vendor"], label=L["vendor_label"]),
        # uniform ladder (pure: one type for every 2-D weight; imatrix for k-quants)
        "u_q4k": dict(base="q4_k", imatrix=True, tt=KEEP, label="uniform Q4_K (imatrix)"),
        "u_q5k": dict(base="q5_k", imatrix=True, tt=KEEP, label="uniform Q5_K (imatrix)"),
        "u_q6k": dict(base="q6_k", imatrix=True, tt=KEEP, label="uniform Q6_K (imatrix)"),
        "u_q8": dict(base="q8_0", tt=KEEP, label="uniform Q8_0"),
        # llama.cpp default k-quant mixture (not pure) at the vendor's size class, our imatrix: the PTQ control
        "km_q4km": dict(base="q4_k_m", pure=False, imatrix=True, label="llama.cpp Q4_K_M mixture (imatrix)"),
        # group-level sensitivity probes (all blocks)
        "p_embed": probe(model, u["embed_head"]),
        "p_ffn_gate_up": probe(model, [rf"^blk\.\d+\.ffn_(gate|up)\.weight$"]),
        "p_ffn_down": probe(model, [rf"^blk\.\d+\.ffn_down\.weight$"]),
        "p_attn": probe(model, [rf"^blk\.\d+\.attn_(q|k|v|output)\.weight$"] if model != "qwen"
                        else [rf"^blk\.({'|'.join(map(str, L['attn']))})\.attn_(q|k|v|output)\.weight$"]),
        f"p_{L['mixer_name']}": probe(model, [rf"^blk\.\d+\.{L['mixer']}"]),
    }
    # per-block probes (whole block at LOW)
    for b in range(L["blocks"]):
        r[f"pb{b:02d}"] = probe(model, [rf"^blk\.{b}\.(ffn|attn|shortconv|ssm)"])
    return r


for _m in LAYOUT:
    RECIPES[_m] = generated(_m)

# knapsack allocations written by tools/quant/allocate.py
for _f in sorted(__import__("glob").glob(os.path.join(ROOT, "work", "quant", "*", "alloc_*.json"))):
    _a = __import__("json").load(open(_f))
    RECIPES[_a["model"]][_a["name"]] = dict(base=_a["base"], imatrix=True, tt=KEEP + [tuple(x) for x in _a["tt"]],
                                            label=_a["label"])
