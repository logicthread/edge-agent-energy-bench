"""Shared loaders for the paper reproduction (Transformers on MPS)."""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models", "repro")
DATA = os.path.join(MODELS_DIR, "data")
RUN = os.path.abspath(os.environ.get("EDGE_BENCH_RUN_DIR", os.path.join(ROOT, "results", "2026-10-17_repro_quant_tradeoffs")))
SHORT = {"HuggingFaceTB/SmolLM3-3B": "smollm3", "tiiuae/Falcon3-3B-Instruct": "falcon3",
         "ibm-granite/granite-4.0-micro": "granite4micro", "microsoft/Phi-4-mini-instruct": "phi4mini",
         "Qwen/Qwen3-4B": "qwen3"}
BY_SHORT = {v: k for k, v in SHORT.items()}
FORMATS = ("bf16", "nf4", "fp8")


def model_dir(short):
    man = json.load(open(os.path.join(MODELS_DIR, "manifest.json")))
    e = man[BY_SHORT[short]]
    return e["dir"], e["revision"]


def load(short, fmt):
    """Paper §2.2: bf16; bitsandbytes NF4 (double quant, bf16 compute); Transformers fine-grained FP8 (128x128)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path, rev = model_dir(short)
    tok = AutoTokenizer.from_pretrained(path)
    if fmt == "bf16":
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("mps")
    elif fmt == "nf4":
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
        m = AutoModelForCausalLM.from_pretrained(path, quantization_config=q, device_map={"": "mps"})
    elif fmt == "fp8":
        from transformers import FineGrainedFP8Config
        m = AutoModelForCausalLM.from_pretrained(path, quantization_config=FineGrainedFP8Config(weight_block_size=(128, 128)),
                                                 device_map={"": "mps"}, dtype=torch.bfloat16)
    else:
        raise ValueError(fmt)
    m.eval()
    return tok, m, rev


def weight_bytes(m):
    """Resident weight + quantization-state storage (paper §3.1 'effective stored precision' numerator)."""
    import torch
    n = sum(p.numel() * p.element_size() for p in m.parameters()) + sum(b.numel() * b.element_size() for b in m.buffers())
    for mod in m.modules():
        qs = getattr(getattr(mod, "weight", None), "quant_state", None)
        if qs is not None:
            for t in (qs.absmax, getattr(qs, "state2", None) and qs.state2.absmax, qs.code):
                if isinstance(t, torch.Tensor):
                    n += t.numel() * t.element_size()
    return n
