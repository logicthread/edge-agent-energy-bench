"""Smoke test: does bitsandbytes NF4 (the paper's config) load and run on Apple MPS, and where does compute happen?

usage: .venv-repro/bin/python repro/smoke_nf4.py [model_id]
"""
import sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

mid = sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM2-135M"
tok = AutoTokenizer.from_pretrained(mid)
ids = tok("The capital of France is", return_tensors="pt").input_ids.to("mps")


def run(model, label):
    model.eval()
    with torch.no_grad():
        model.generate(ids, max_new_tokens=4, do_sample=False)  # warmup
        torch.mps.synchronize()
        t = time.time()
        out = model.generate(ids, max_new_tokens=32, do_sample=False, min_new_tokens=32)
        torch.mps.synchronize()
        dt = time.time() - t
    devs = {str(p.device) for p in model.parameters()}
    print(f"{label}: {32 / dt:.1f} tok/s, param devices {devs}, alloc {torch.mps.current_allocated_memory() / 2**20:.0f} MiB")
    print("   ", repr(tok.decode(out[0][ids.shape[1]:])[:80]))


run(AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16).to("mps"), "bf16")
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                       bnb_4bit_compute_dtype=torch.bfloat16)
try:
    m = AutoModelForCausalLM.from_pretrained(mid, quantization_config=q, device_map={"": "mps"})
    lin = next(x for x in m.modules() if type(x).__name__ == "Linear4bit")
    print("Linear4bit weight:", type(lin.weight).__name__, lin.weight.dtype, lin.weight.device, getattr(lin.weight, "quant_state", None) is not None)
    run(m, "nf4")
except Exception as e:  # noqa: BLE001
    print("NF4 FAILED:", type(e).__name__, str(e)[:500])
