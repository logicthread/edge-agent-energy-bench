# Deviations from the paper's protocol (R-xxx)

**R-001 · Hardware.** Apple M4 (MacBook Air, 16 GB unified memory, fanless) vs RTX PRO 5000 Blackwell (~48 GB).
Unified memory means "peak allocator" and process footprint share one pool with the OS.

**R-002 · bitsandbytes version.** Paper: 0.48.1. 0.48.1 ships no macOS wheel; 0.50.2 is the first available
release with `macosx_14_0_arm64`. Other pins identical: torch 2.8.0 (macOS arm64 build, MPS instead of CUDA 12.8),
transformers 4.57.1, accelerate 1.10.1. Python 3.12 (paper 3.12.12).
Smoke test (SmolLM2-135M): NF4 `Params4bit` weights load on `mps:0` and generate; MPS kernels for NF4 are
bitsandbytes' Apple backend, not the CUDA kernels the paper ran, so NF4 speed/energy are a different implementation.

**R-003 · Gemma pair deferred.** `google/gemma-3-1b-it` and `google/gemma-3-1b-it-qat-q4_0-unquantized` are gated
and no Hugging Face token is configured. Run the five proposal checkpoints first.

**R-004 · FP8.** Transformers' fine-grained FP8 path targets CUDA. Tried on MPS first; if it cannot load or run,
the quiet FP8 configuration is reported as not runnable on M4, with the error, and MLX/llama.cpp 8-bit stand in as
labelled M4-native 8-bit formats (weight-only; the paper's FP8 also quantizes activations).
**Result (2026-10-17):** not runnable. `FineGrainedFP8Config(weight_block_size=(128, 128))` on SmolLM3-3B fails in
`FineGrainedFP8HfQuantizer.validate_environment` before loading: `RuntimeError: No GPU or XPU found. A GPU or XPU is
needed for FP8 quantization.` (transformers 4.57.1, torch 2.8.0 MPS). The check is a hard guard, not a missing
kernel that could fall back.

**R-005 · ARC item selection.** The paper uses "deterministic hash ordering with selection seed zero" without
giving the hash. Here: sort ARC-Easy test ids by sha256(f"0:{id}") and take the first 128. Same size and
protocol; the items will differ, so ARC accuracy is compared as within-model changes, not absolute scores.

**R-006 · Energy domain.** NVML device energy has no M4 equivalent. Primary: IOReport GPU energy-model channel
(the GPU's own estimate, closest to "device energy"); also IOReport DRAM and SMC PSTR (whole system, the
repo's headline metric, D-054/D-058). Raw values reported, idle-subtracted kept separately (as the paper).

**R-007 · DRAM traffic.** No Nsight-style read/write counters on M4. First-decode-step DRAM bytes are estimated
from IOReport DRAM energy and the repo's calibrated pJ/byte (2026-10-15/16 calibrations), over full decode rather
than the first step only. Labelled as an estimate.

**R-008 · Run order and isolation (an improvement the paper lists as future work).** Timed runs go one
configuration at a time in a seeded random order, after a cooldown, with no other GPU or network job running
(the paper's main runs overlapped model transfers). Quality passes have no energy measurement and may overlap
downloads.

**R-009 · Energy windows.** IOReport samples every ~0.27 s; one decode request is 2-4 s (8-15 samples), and PSTR
(~1 Hz, ~2.7 s lag) is lag-corrected. The GPU channel is the paper-comparable number; PSTR is reported alongside.
