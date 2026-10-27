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

**R-008 · Run order and isolation.** Timed runs go one configuration at a time, after a cooldown, with no other
GPU or network job running (the paper's main runs overlapped model transfers). Quality passes have no energy
measurement and may overlap downloads. **Correction (2026-10-18):** the slot runner calls run_perf.py with one
configuration per job, so its seeded shuffle has nothing to shuffle; order is the fixed slot-plan order
(bf16 before NF4 per model), like the paper's. Randomized order is not implemented yet.
Cooldown note: in slot 3 the hottest SMC sensor read exactly 58.3 C at every check for three runs while the mean
was 35 C (same as runs that passed), so those runs started cool but are flagged "cooldown not reached".

**R-009 · Energy windows.** IOReport samples every ~0.27 s; one decode request is 2-4 s (8-15 samples), and PSTR
(~1 Hz, ~2.7 s lag) is lag-corrected. The GPU channel is the paper-comparable number; PSTR is reported alongside.

**R-010 · M4-native group X (MLX).** mlx 0.32.4 / mlx-lm 0.32.2 in `.venv-mlx` (it needs transformers 5.20.1;
the paper's 4.57.1 stays in `.venv-repro`). Tokenization of every eval input was checked identical across the two
environments for all five models (`repro/tok_check.py`: same sha256 of WikiText ids and ARC ids). Formats:
bf16, 8-bit and 4-bit affine, group 64 (mlx-lm default), weight-only. Same protocol and code path as group T.

**R-011 · M4-native group L (llama.cpp b11146).** BF16 GGUF from `convert_hf_to_gguf.py` at the same tag as the
binaries; Q8_0 and Q4_K_M by llama-quantize without imatrix. Quality is WikiText only (strided, llama-perplexity
`-c 384 -b 384 --ppl-stride 256`, which strided mode turns into 512-token windows with the last 256 tokens of each scored; plain `-c 512` became a 3072 window and failed to decode. Unlike the HF loop, the first 256 tokens of the first window are not scored and llama.cpp adds BOS, so absolute PPL is not comparable across groups (SmolLM3 BF16: 10.04 vs 9.78); compare within group only. Re-tokenized by llama.cpp from the decoded first 32,768 HF tokens) plus KL / top-1
agreement vs the BF16 GGUF. No ARC: llama.cpp's multiple-choice mode needs its own binary task format. Timed runs go
through llama-server (streamed tokens, cache_prompt off), so latency includes local HTTP.

**R-012 · Cooldown gate and frozen sensors.** The pre-run cooldown (run_perf.py) waits until the hottest SMC
sensor is below threshold, up to 15 min. Some sensors freeze at a constant value (58.3, 64.72, 68.03 C) while the
mean is normal (~35-42 C); the gate then times out ("reached": false) although the machine is cool. Others report a
near-zero mean (tmean < 5) while the max is normal. 14 of 40 timed runs are flagged this way (list in
`results/2026-10-17_repro_quant_tradeoffs/notes.md`); their energies sit in line with neighbouring runs but should be
re-run with a gate that ignores a frozen max.

**R-013 · MLX conversions deleted after group X finished.** Group L's GGUFs need ~60 GB and only 37 GB was free, so
`work/repro/mlx` (59 GB) was deleted on 2026-10-25 once all 15 MLX quality and energy results existed. Conversion is
deterministic (`mlx_group.py convert <model>`, about 1 min per model); `slots.py` counts a convert job as done once all
three MLX results for that model exist.
