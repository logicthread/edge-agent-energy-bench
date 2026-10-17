# Reproducing "Energy, Accuracy, and Latency Tradeoffs of LLM Quantization" on the M4 Air

Source: *Energy, Accuracy, and Latency Tradeoffs of LLM Quantization — A Reproducible Pilot on NVIDIA RTX PRO
5000 Blackwell* (Quant Frontier project, report 17 Oct 2026, measurements 16 Oct 2026). Here: MacBook Air M4, 16 GB,
macOS, fanless. Branch `energy-accuracy-and-latency-tradeoffs-of-llm-quantization`.

Mode chosen by the user: **same stack + M4 equivalents.** Run their exact software path where it runs on Apple
silicon (PyTorch MPS + Transformers + bitsandbytes), and also map each format to M4-native kernels, labelled
separately so the two are never pooled. Deviations are logged in `DEVIATIONS.md` (R-xxx).

## What the paper measured, and the M4 counterpart

| Paper (§) | Paper setting | M4 reproduction |
|---|---|---|
| Models (2.2) | Qwen3-4B, Phi-4-mini-instruct, SmolLM3-3B, Falcon3-3B-Instruct, Granite-4.0-micro; Gemma-3-1B-it original + vendor QAT (unquantized) | same five, pinned revisions (`models/repro/manifest.json`); Gemma pair deferred (gated, R-003) |
| Main formats (2.2) | bf16; bitsandbytes NF4, double quant, bf16 compute | same, on MPS (bnb 0.50.2, R-002) |
| Quiet formats (2.2) | SmolLM3 bf16, NF4, Transformers fine-grained FP8 (dynamic activations, 128x128 blocks) | same if FP8 runs on MPS; otherwise recorded as not runnable (R-004) |
| M4 equivalents (new) | — | MLX bf16 / 4-bit / 8-bit and llama.cpp BF16 / Q4_K_M / Q8_0, same models, same protocol, separate experiment group |
| LM quality (2.3) | WikiText-2 raw test, first 32,768 model tokens, ctx 512, stride 256, token-weighted NLL, first token excluded (32,767 scored) | identical |
| Task quality (2.3) | 128 ARC-Easy test items, deterministic hash order, seed 0; `Question: ... Answer:` prompt; space-prefixed choices; acc and acc_norm | identical protocol; exact item list depends on their hash (R-005) |
| Timed workload (2.3) | batch 1, 512 input tokens, 64 generated (EOS ignored), greedy, fresh caches, 2x64-token warmups, 3 measured requests | identical |
| Energy (3.1) | NVML cumulative GPU-device energy; decode J/token = (end - prefill end) / decoded tokens; prefill from an amplified window of repeated prefills | IOReport **GPU** channel energy (closest to device energy) + DRAM channel, and SMC PSTR whole-system as a second view (R-006); same windowing |
| Latency (3.1) | request p50, TTFT p50, ITL p95, host-synchronized | same, `torch.mps.synchronize()` per token |
| Memory (3.1) | resident weight storage, peak allocator, sampled NVML process peak | MPS allocator peak (`driver_allocated_memory`), weight bytes, process `phys_footprint` lifetime max (D-033 method) |
| DRAM traffic (4.5) | Nsight Compute first decode step read/write bytes | no counters on M4: DRAM bytes estimated from IOReport DRAM energy / calibrated pJ/B (R-007) |
| Analysis (3.2) | ΔPPL, ΔNLL vs family bf16; Pareto (ΔNLL, e_dec) and (ΔNLL, e_dec, L50); q* = argmin e_dec s.t. ΔPPL ≤ 0.5; bootstrap 1,000, seed 0 | identical |

## Order of work
1. Env (pinned), smoke test of NF4 on MPS — done (NF4 weights live on `mps:0`).
2. Downloads (bf16 safetensors, sha256-checked), smallest first.
3. Quality runs (no energy): WikiText + ARC per (model, format). GPU, but not energy-sensitive.
4. Timed energy runs, one configuration at a time, cooldown before each, nothing else on the GPU, on AC.
5. Same for the M4-native group (MLX, llama.cpp).
6. Tables/figures mirroring the paper's Tables 3–5 and Figures 1–7, plus a cross-hardware comparison against
   their published numbers (relative changes only; absolute J are different domains).
