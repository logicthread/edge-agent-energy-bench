# DECISIONS.md

A log of design choices and the reasons for them. **Status:** `ACCEPTED` (approved by the user) · `PROPOSED` (awaiting the Phase 0 gate) · `OPEN` (needs the user's input) · `REJECTED`.

Evidence for every factual claim is in `docs/phase0-recon.md` and `recon/2026-09-28/reverify.json`. Sections A–F were verified on 2026-09-28 against primary sources; sections G–H on 2026-10-03.

---

## A. Project and host

**D-000 · ACCEPTED (user, 2026-09-28).** The harness lives in its own repo, `~/Desktop/Deccan/edge-agent-energy-bench`, not inside `manthan`. The user said it is unrelated to manthan.

**D-001 · FACT (for the 09-28 host; superseded as "primary" until the benchmark Mac is confirmed, see CLAUDE.md Part A).** Original Mac: MacBook Pro Mac17,2, Apple M5 (4P + 6E CPU, 10-core GPU), 16 GiB, macOS 26.3 (25D125). Metal `recommendedMaxWorkingSetSize` is 11.84 GiB.

**D-002 · PROPOSED.** Memory budgets are **GiB (2³⁰ bytes)**: 4 / 8 / 12 GiB. The ≥ 10% headroom rule means a measured peak of ≤ 3.6 / 7.2 / 10.8 GiB.
*Why:* device RAM is sized in binary units, and at 10.8 GiB the 12 GiB budget still fits under the M5's Metal working set.
*Caveat:* on a 16 GiB Mac the 12 GiB tier leaves about 5 GiB for macOS. Every run records memory pressure, pageouts and swap, and a 12 GiB result with pageouts is flagged.

## B. Roster

**D-010 · PROPOSED.** The MoE slot uses **LFM2.5-8B-A1B**, not LFM2-8B-A1B.
*Why:* it is newer and stronger by Liquid's own numbers (BFCLv4 25.5 → 48.5).
*Caveat:* Liquid says it "builds on" LFM2-8B-A1B rather than replacing it. It is **reasoning-only** and uses a 128,000-token vocab. LFM2-8B-A1B stays as an optional non-reasoning MoE control (see the questions).

**D-011 · PROPOSED.** LFM2.5 text roster: 230M (new), 350M, 1.2B-Instruct, 1.2B-Thinking, 2.6B (**reasoning-only**), 8B-A1B (**reasoning-only**). The two reasoning-only models run with a thinking-token cap and are reported as success/J. The JP, Base, encoder and Longevity variants are out of scope.

**D-012 · PROPOSED.** **LFM2-24B-A2B is excluded from the deployment track.**
*Why:* the smallest official file is Q4_0 at 13.47 GB (12.54 GiB), and MLX 4-bit is 13.42 GB. Both exceed the 12 GiB budget and the M5's 11.84 GiB Metal working set before KV cache is counted.
Community IQ3_XS / Q3_K_S files (9.78–10.35 GB) are possible only as an unofficial curiosity, if the user wants that.

**D-013 · PROPOSED.** **Vendor QAD is the LFM deployment track on llama.cpp.** For LFM2.5-230M, 350M, 1.2B-Instruct and 2.6B, the checkpoint is `…-QAD-Q4_0.gguf` from the official GGUF repos. The PTQ `Q4_0.gguf` from the same repo is the control track, which gives the "QAD dividend" at identical bytes.
MLX has no QAD, so the MLX deployment track uses the official LiquidAI MLX PTQ repos. An MLX "QAD-derived" conversion from `qad/model.safetensors` (FP32) is optional, labelled as such, and waits until disk space allows (1.2B = 4.68 GB).
*Why:* rule 3 says to use vendor QAT/QAD where it exists. Vendor QAD is an off-the-shelf release; we do not train it, so rule 5 is not violated.

**D-014 · PROPOSED.** **Qwen3.5 small** (4B, 9B; 0.8B/2B as optional) is the Qwen comparator.
- `enable_thinking` is **always set explicitly**, because the defaults differ by size (0.8B/2B off, 4B/9B on). Thinking and non-thinking are separate configs.
- There is no official low-bit release, so we use community quants (unsloth imatrix / bartowski) with provenance recorded. GGUFs must include MTP tensors if MTP is used.
- llama.cpp must be ≥ v0.4.1 for the GDN q/k-norm fix.
- The VL slot (Qwen3.5-4B community vs. official Qwen3-VL-4B GGUF) is **OPEN**.

**D-015 · PROPOSED.** **Gemma 4** E2B / E4B / 12B:
- llama.cpp uses Google's official **QAT Q4_0 GGUF**. Its token and per-layer embeddings are Q6_K; report bits per weight.
- MLX results are labelled **"QAT-derived"**. Which build to use is decided in Phase 2: mlx-community `qat-4bit` is mixed 4/8-bit gs64 with BF16 towers and an old template; gs32 builds are third-party; a local conversion needs disk.
- Not gated, Apache-2.0.
- Every runtime gets Google's current per-size chat template (`google/gemma-4-E4B-it@ee0ef602` for the E-series).

**D-016 · PROPOSED.** **Drop Llama 3.2.** It is a 2024 generation, gated under the llama3.2 license, and has no newer small successor. Phi-4-mini and SmolLM3-3B are still current but get no comparator slot by default (OPEN).

**D-017 · PROPOSED.** VLM comparators: Gemma 4 E2B/E4B, Qwen3.5-4B (or Qwen3-VL-4B, see D-014), and **SmolVLM2-2.2B**, which is still the current SmolVLM (ggml-org GGUF available).

## C. Runtimes and pins

**D-020 · PROPOSED.** **llama.cpp is pinned to build b11146**, which is semver v0.5.0 at commit `7fe450e19305`. We use the official prebuilt `llama-b11146-bin-macos-arm64.tar.gz`, not Homebrew.
*Why not Homebrew:* its 0.5.0 links a separate ggml 0.25.3 formula instead of the bundled ggml 0.25.1, so it is not bit-identical to upstream.
- Record semver, build number and commit in every result.
- The M5 Metal tensor API (Neural Accelerators) is on by default. A CommandLineTools-only source build is possible, since `GGML_METAL_EMBED_LIBRARY` compiles shaders at runtime.
- v0.5.0 CLI changes to account for: `--load-mode` replaces `--no-mmap`/`--mlock`; `--spec-draft-n-max`/`-min` replace `--draft-max`/`-min`; `--jinja` is on by default; `-c 0` means the model's own context; `--fit` is on; `--cache-ram` defaults to 8 GiB.

**D-021 · PROPOSED.** **MLX stack:** mlx 0.32.2 (the macosx_26_0 wheel, whose NAX kernels were verified), **mlx-lm pinned to git `3051e26bc72b`**, and mlx-vlm 0.7.3. Python 3.12 via uv. Separate uv environments are used for BFCL (≤ 3.12) and tau2 (3.12–3.13).
*Why not PyPI mlx-lm:* 0.31.3 (2026-04-22) lacks the LFM2.5 tool-parser fix, the LFM2-MoE routing fix and server KV quantization.

**D-022 · PROPOSED.** **The LEAP SDK is dropped** (was optional). It was deprecated on 2026-09-22, and Liquid's migration guide points to llama.cpp. The Android LFM backend is the prebuilt llama.cpp `android-arm64` (or `-snapdragon`) `llama-server`, pushed over adb. `backends/leap.py` will not be built.

**D-023 · PROPOSED.** **LiteRT-LM v0.17.1** is the Gemma-on-Android path.
- Use `--speculative-decoding true|false`; the old flag is deprecated.
- There is no prebuilt Android CLI, so we build it with Bazel and NDK r28b+.
- The third-party litert-community LFM2.5 and Qwen3.5 `.litertlm` files use a different quant recipe, and Qwen's has no tool-calling. They are optional and labelled.

**D-024 · PROPOSED.** **AMD:** `backends/lemonade.py` replaces `ortgenai.py`. It covers the `flm` engine (XDNA2, Windows and Linux), `ryzenai-llm` (XDNA2, Windows only) and llama.cpp (Vulkan/ROCm).
- Pin FLM v1.0.6 and Lemonade v2026.39.1. Lemonade versions are now dated, so a "≥ 10.0" version check would be wrong.
- XDNA1 has no NPU LLM path.

**D-025 · PROPOSED (carried from B6-6, strengthened).** **The harness parses and validates every tool call and GUI action against the schema itself.** `finish_reason` is never trusted.
*Why:* FLM #649 is still open, and #741, #722 and #750 show new failures. mlx_lm.server reports `tool_calls` only after a normal `stop`, and parsers differ per runtime.

## D. Fairness and measurement design

**D-030 · PROPOSED.** **One pinned chat template per model**, passed explicitly to every runtime, with its sha256 recorded in results.
- LFM2.5-1.2B-Instruct uses the base-repo template (5,487 B, sha256 `ba551d58…`), which is also embedded in the QAD GGUF.
- The MLX-repo template must never be passed to llama-server: its hint comment breaks LFM2.5 detection.
- The PTQ GGUFs embed an older template that drops assistant `tool_calls`.

**D-031 · PROPOSED.** **The baseline is unconstrained decoding with harness-side prompt rendering.**
- When `tools` is passed, llama-server silently adds a lazy tool-call grammar for LFM2.5.
- So the harness renders the prompt from the pinned template and calls raw completion without `tools`: llama.cpp `/completion`, and the mlx-lm Python API or `/v1/completions`. It then parses tool calls itself.
- Grammar/JSON-schema constrained decoding is a separate labelled config (llama.cpp GBNF/json_schema; mlx-vlm llguidance; mlx-lm has no built-in grammar and needs an external logits processor).

**D-032 · PROPOSED.** **Sampling:** explicit parameters are sent on every call.
- GGUFs embed `general.sampling.*` defaults that llama.cpp applies silently (Gemma: temperature 1.0, top_p 0.95, top_k 64).
- The baseline is **greedy (temperature 0), repetition penalty 1.0**, with a max-tokens cap per step.
- A degeneration detector (repeated n-grams, or hitting the token cap) flags loops. A model that degrades at greedy, most likely a reasoning model or Qwen, is also run at the vendor-recommended settings as a labelled deviation with ≥ 3 seeds, as rule 7 allows.
- Vendor settings are recorded per model, e.g. LFM2.5-1.2B-Instruct: temperature 0.1, top_k 50, repetition_penalty 1.05.

**D-033 · PROPOSED (refines B6-8).** **Mac peak memory is read from `proc_pid_rusage` V6 `ri_lifetime_max_phys_footprint`** of the inference process and its children, sampled continuously. `ri_neural_footprint` is also logged.
- **llama.cpp runs with `--load-mode none`.** mmap'd GGUF pages wrapped with `newBufferWithBytesNoCopy` are not charged to `phys_footprint` (verified locally: +0.1 MiB vs. +161 MiB RSS), so mmap mode would make llama.cpp look smaller than MLX.
- MLX `mx.get_peak_memory()` (allocator only) is logged as a secondary value. mlx_lm's wired limit is recorded.

**D-034 · PROPOSED.** **Fixed llama-server memory flags:** `-c 8192 -np 1 --cache-ram 0 --fit off --load-mode none -fa on -ctk f16 -ctv f16 --cache-reuse 0`, with `--metrics` on. All are recorded per run.
KV quantization is an ablation. MLX KV quantization needs `--quantized-kv-start 0`; otherwise only tokens past 5,000 are quantized.

**D-035 · PROPOSED (changes Part C §5 / Phase 1 probe).** **Mac energy probes:**
- **Primary:** IOReport "Energy Model" counters. They need no sudo and give cumulative mJ for CPU, GPU, ANE, **DRAM**, DISP, AMCC, DCS and more; each step's energy is the difference between two reads.
- **Also primary:** SMC `PSTR` system total at ~1 Hz, no sudo. It includes the display and SSD, which is what a user pays.
- **Secondary cross-check:** powermetrics, run by the user with sudo.
*Why:* powermetrics needs a sudo password every run and has no DRAM rail, while IOReport is the same underlying source with more rails.
*Caveat:* all of these are model-estimated, and no published M-series validation against an external meter was found. The external-meter check therefore stays the Phase 1 gate. Channel parsing is pattern-based (base M5 exposes ECPU/PCPU).

**D-036 · OPEN.** The external-meter validation protocol depends on the meter model, the charge port and the macOS version. Charge Limit, which holds the battery steady while on AC, needs macOS ≥ 26.4. The fallback is battery-discharge integration.

**D-037 · PROPOSED.** **Speculative decoding** is a separate labelled config, and drafter memory counts toward the budget.
- LFM DSpark on llama.cpp: `-md <sidecar GGUF> --spec-type draft-dspark --spec-draft-n-max N`.
- On MLX, DSpark runs via mlx-vlm (text ≥ 0.6.16, VL ≥ 0.7.2), not mlx-lm, whose LFM2 cache is not trimmable.
- Each run records output equality against the non-speculative greedy run, because of llama.cpp #25618 (quantized targets diverge).
- Block-size meanings differ between runtimes, so log draft_n and accepted tokens per step.
- Gemma MTP drafters must be QAT at the same precision. Qwen MTP runs via llama.cpp `draft-mtp` with MTP GGUFs, or mlx-vlm `--draft-kind mtp`.

**D-038 · PROPOSED.** MLX per-tensor quantization for LFM2 uses a **custom `quant_predicate(path, module) → bool | {bits, group_size, mode}`** keyed on `w1/w2/w3`, `q/k/v_proj`, `out_proj` and `in_proj`.
*Why:* the built-in `mixed_*` recipes raise an error on LFM2 (no `down_proj`). Conv1d kernels stay unquantized. The predicates only support affine quantization.

**D-039 · PROPOSED / OPEN.** mlx-lm **DWQ is disallowed**: it updates scales and biases by distillation (rule 5). **`mlx_lm.dynamic_quant`** uses gradients only to rank layer sensitivity and never updates weights. The proposal is to allow it as a labelled reference recipe; the user must confirm.

## E. Benchmarks

**D-050 · PROPOSED (refines B6-7).** **BFCL** uses `bfcl-eval==2026.3.23` in its own Python 3.12 env, with the web_search categories dropped.
- There is no public LFM handler, so we write our own and label scores "our handler".
- Report per category. "Overall" is not comparable to the leaderboard without web_search's 20% weight.
- Liquid's published BFCL numbers are self-reported and absent from the official leaderboard.
- memory_vector runs a CPU embedding model inside the eval process. It is reported for accuracy only and excluded from inference energy.

**D-051 · PROPOSED (revises B6-7).** **τ-bench** uses sierra-research/tau2-bench **v1.0.1** (τ³), installed from git with `uv sync`. litellm is capped < 1.82.7 because newer PyPI versions were compromised. The PyPI package `tau2` is unrelated.
- Retail is excluded: grading uses a hardcoded GPT-4.1 judge.
- The **telecom solo mode** (no user simulator, programmatic ENV_ASSERTION checks) is the τ slice.
- Airline with a host-side user simulator is OPEN.
- τ stays a reference slice and never the headline.

**D-052 · PROPOSED.** **AndroidWorld** has no physical-device support, and its checkers need `adb root` + sqlite3. We port a subset of task logic, and write non-root checkers (content queries, uiautomator dumps, exported files) unless the test phone is rooted.

**D-053 · PROPOSED.** **ScreenSpot-v2** uses `OS-Copilot/ScreenSpot-v2@5efbb1f1` (Apache-2.0, 1,272 samples, bbox `[x,y,w,h]`) in Phase 2, once disk allows the 1.33 GB image zip.

## F. Extra training-free tricks (Part C §3B Step 3). Each is a labelled ablation, pending approval

| ID | Trick | Status | Note |
|---|---|---|---|
| T-1 | Tool-schema pruning (only relevant schemas per step) | PROPOSED | Cuts prefill energy |
| T-2 | Accessibility-tree + screenshot hybrid for GUI agents | PROPOSED (separate track) | Changes what is tested |
| T-3 | Power mode / core affinity (macOS Low Power Mode; Android big vs. little cores) | PROPOSED | |
| T-4 | Qwen3.5 MTP speculative decoding | PROPOSED | Now verified feasible (llama.cpp ≥ b9180, mlx-vlm) |
| T-5 (new) | Gemma 4 PLE lazy loading (`-lzm on`) | PROPOSED | Measured −1.2 GB peak on E4B at −8–11% decode. Could move E4B down a budget tier |
| T-6 (new) | Qwen3.5 DFlash drafter (`z-lab/Qwen3.5-4B-DFlash`, 634M params) | PROPOSED (optional) | Drafter memory counts |
| T-7 (new) | VLM tiling on/off (LFM2.5-VL official MLX ships tiling off; processor default is on) | PROPOSED | Part of the image-token-budget sweep |

---

## G. Scope change: 2026-10-03 (user directives)

Sources for this section were checked on 2026-10-03 against Hugging Face model pages and API listings, GitHub source trees at the pinned tags, and NVIDIA's NVML docs. Hugging Face is blocked from this environment's shell, so HF facts were read through the web, not through range reads like the 09-28 recon.

**D-003 · ACCEPTED (user, 2026-10-03).** **The main deliverable is a hardware-portable testbench that can run and profile models on many classes of hardware.** The order is:
1. consumer laptops (Apple silicon, AMD APU) and phones (Android);
2. **gaming laptops** (discrete NVIDIA GeForce or AMD Radeon GPUs);
3. **later, server and datacenter GPUs**.

"Best model per budget" is now a *result* the testbench produces, not the whole goal. Consequences:
- **D-003a · PROPOSED.** The backend, probe and environment interfaces from Part C §5 become a plug-in contract: `DeviceProfile` (detect → capabilities), `Backend` (load / generate / unload + timings), `EnergyProbe` (start / read_cumulative_J / rails / stop), `MemoryProbe` (peak bytes for host and device separately). Adding a hardware class means adding adapters, never touching `core/`.
- **D-003b · PROPOSED.** New adapters, planned but not built until their phase:
  - `backends/llamacpp.py`: CUDA, Vulkan and ROCm builds (same adapter, build recorded).
  - `backends/vllm.py`: gaming-laptop Linux and server.
  - `backends/sglang.py`: server.
  - TensorRT-LLM: optional, server only.
  - `probes/energy_nvml.py`: the cumulative counter `nvmlDeviceGetTotalEnergyConsumption` first, power sampling only as a fallback.
  - `probes/energy_amdsmi.py`: amd-smi energy counter.
  - `probes/energy_rapl.py`: host CPU package energy on x86.
  - `probes/memory_nvml.py`: per-process `usedGpuMemory` plus host RSS.
- **D-003c · PROPOSED (needs care).** **NVML power readings are averaged or partially sampled.** On Ampere and newer (except GA100), `nvmlDeviceGetPowerUsage` returns a 1-second average. A SC'24 study (arXiv 2312.02741) found that on A100/H100 only about 25% of runtime is actually sampled. So:
  - per-step energy on NVIDIA uses the cumulative energy counter where supported;
  - steps shorter than about 1 s are aggregated per task;
  - every NVIDIA probe is validated against a wall meter (laptop) or a PDU/BMC reading (server), using the same >15% rule as Part C §7.
  - GeForce laptop GPUs may report power poorly or not at all. This gets verified on the actual laptop in its phase.

**D-004 · PROPOSED.** **Memory budgets become device-class ladders.** Part C rule 1, the measured peak, is unchanged.

| Class | Budgets (GiB) | What is measured |
|---|---|---|
| Phone / unified-memory laptop | 4 / 8 / 12 | peak process footprint (unified) |
| Gaming laptop (dGPU) | 8 / 12 / 16 / 24 (common laptop VRAM sizes) | **peak device VRAM** for the process, **plus** peak host RSS, reported separately. The budget applies to VRAM. Any CPU offload or spill is flagged and recorded, never silently allowed |
| Server GPU | 24 / 48 / 80+ (decided when the hardware is known) | peak device memory per process |

**D-005 · PROPOSED.** **Server-class runs add a concurrency axis.** On a server, energy per task depends heavily on batch size, so server results report J/success at concurrency 1 (comparable with edge results) **and** at a throughput-optimal concurrency. Edge devices stay at concurrency 1.

## H. Roster: architecture diversity (2026-10-03)

**D-018 · ACCEPTED (user, 2026-10-03).** **The roster deliberately spans model architectures.** Comparators are picked to cover architecture families, not only vendors or leaderboard rank.

**D-019 · PROPOSED.** **Architecture families and candidates.** All have support in **both** llama.cpp b11146 (`src/models/`) and mlx-lm `3051e26bc72b` / mlx-vlm 0.7.3 (`models/`), verified by listing the source trees.

| # | Family | Mechanism | Candidates (HF repo) | Notes |
|---|---|---|---|---|
| F1 | Conv + attention hybrid | short gated conv + GQA | **LiquidAI LFM2.5** 230M / 350M / 1.2B / 2.6B, 8B-A1B (MoE) | primary subject (unchanged) |
| F2 | Dense transformer, vanilla | GQA + SwiGLU | **ibm-granite/granite-4.1-3b**, `-8b` (Apache-2.0, dense, tool calling); **granite-4.0-micro** (3B dense) | the clean baseline that replaces the Llama 3.2 slot |
| F3 | Dense transformer + per-layer embeddings | MatFormer / PLE | **Gemma 4 E2B / E4B / 12B** (vendor QAT) | unchanged |
| F4 | Linear-attention hybrid | Gated DeltaNet + attention | **Qwen3.5** 0.8B / 2B / 4B / 9B | unchanged. No newer small Qwen found: the Qwen3.6 and 3.8 releases are 27B and up |
| F5 | Mamba-2 hybrid | 36 Mamba2 + 4 attention layers, NoPE | **ibm-granite/granite-4.0-h-micro** (3B), `-h-1b`, `-h-350m`, **`-h-tiny`** (7B MoE, 64 experts); official GGUF repos | see D-019a |
| F5b | Mamba-2 hybrid, parallel heads | attention ‖ SSM in each block | tiiuae Falcon-H1 (0.5–7B), Falcon-H1R-7B (reasoning) | optional second Mamba-hybrid point |
| F6 | Attention-free RNN | RWKV-7 | RWKV7-G1 1.5B / 2.9B / 7.2B (community GGUF) | tool-calling quality unknown, so screen on 10 tasks first |
| F7 | Native ternary (1.58-bit) | BitLinear, W1.58A8 | **microsoft/bitnet-b1.58-2B-4T** (MIT, official GGUF); Falcon-E 1B / 3B | **max context 4,096 < our 8K default.** Run at 4K and label it, or exclude. Efficiency needs bitnet.cpp kernels, not plain transformers |
| F8 | Sparse MoE transformer | top-k experts | **openai/gpt-oss-20b** (21B total, 3.6B active, MXFP4, "runs within 16GB") | does not fit the 12 GiB consumer tier. Belongs to the gaming-laptop 16 / 24 GiB tiers and server |
| F9 | Diffusion / AR-diffusion LM | parallel denoising decode | nvidia/Nemotron-Labs-Diffusion-3B (≈4B) / 8B (NVIDIA Open Model License; llama.cpp + mlx-vlm support claimed) | exploratory. Tool calling not documented. Very different energy profile (many tokens per forward pass) |
| F10 | Mamba-2 hybrid MoE (server / gaming) | Mamba2 + attention + MoE | nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B | tiers ≥ 24 GiB only |

**D-019a · PROPOSED (key design point).** **A controlled architecture pair: Granite-4.0-Micro (3B, dense, 40 attention layers) vs. Granite-4.0-H-Micro (3B, 4 attention + 36 Mamba2).** Same vendor, same size and generation, same tool-calling format. This is the cleanest available test of "does the architecture change J/success at a fixed budget?", with far fewer confounds than comparing across vendors.

**D-019b · PROPOSED.** **An iso-size architecture panel at about 2–4B parameters** is the core cross-architecture comparison:
- LFM2.5-2.6B (F1)
- Granite-4.1-3B / 4.0-Micro (F2)
- Gemma 4 E2B (F3)
- Qwen3.5-4B (F4)
- Granite-4.0-H-Micro (F5)
- RWKV7-G1-2.9B (F6)
- BitNet-2B (F7)
- Nemotron-Diffusion-3B (F9, optional)

It runs on every device class. Size ladders (small → large within one family) stay for F1, F3 and F4 only, so the run count stays manageable.

**D-019c · PROPOSED.** The Part C "≤ 5 LLM comparators" cap is **replaced** by "≤ 1 core representative per family + ladders for F1 / F3 / F4". Non-core family members (Falcon-H1, the Granite-H size ladder, Nemotron-3-Nano) are extended-tier: they run only if time allows, or only on the hardware class they target.

**D-016 · amended 2026-10-03.** The Llama 3.2 drop still stands. Its role as the plain dense baseline moves to Granite 4.1 / 4.0-Micro (F2), which is newer, Apache-2.0, ungated, and pairs with the F5 hybrid.

**D-019d · PROPOSED.** Fairness notes for the new families:
- **(a)** F5, F6 and F4 keep **constant-size recurrent state** instead of a growing KV cache, so the context-length setting affects them differently. Peak memory is reported at 8K **and** at the task's actual length.
- **(b)** F7 (BitNet) is "vendor native low-bit", labelled like QAT/QAD and never mixed into PTQ comparisons.
- **(c)** F9 tokens/s isn't comparable with autoregressive models. Report J/success and J/output-token only.
- **(d)** Mamba / RWKV / DeltaNet kernels differ in maturity across Metal, CUDA and Vulkan. Kernel immaturity is a confound recorded in `LIMITATIONS.md`, and per-backend support is verified on each device before its runs.

## I. Phase plan amendment (2026-10-03)

**D-006 · PROPOSED.** The phases get a portability check early, and two new hardware phases:
- **Phase 1B (new, right after the Phase 1 gate):** run the *same* vertical slice (LFM2.5-1.2B-Instruct, one task) on a **gaming laptop**, using llama.cpp CUDA (or Vulkan/ROCm) with the NVML/amd-smi + RAPL probes and a wall-meter check. *Why:* this proves the plug-in contract (D-003a) on a second, very different memory model (discrete VRAM) before Phase 2 builds out the Mac-only features.
- Phases 2 / 2B / 3 / 4 are unchanged. The Phase 2 roster becomes the D-019b panel plus the F1/F3/F4 ladders.
- **Phase 5 (new):** gaming laptop full run on the D-004 dGPU budget ladder, adding gpt-oss-20b (F8) to the 16/24 GiB tiers.
- **Phase 6 (new, later):** server GPUs, with the vLLM/SGLang adapters, the D-005 concurrency axis, and F10 models.

*Scope note:* this is a two-month course project. The realistic in-course target is Phases 0 → 1 → 1B → part of 2 (the D-019b panel on Mac plus one gaming laptop). Phases 3–6 are designed for in the interfaces now and run when hardware and time allow.

## J. Phase 0 gate answers (2026-10-04, user)

**D-001b · ACCEPTED (user, 2026-10-04).** **Benchmark host: this MacBook Air, Apple M4, 16 GB unified memory.** It is fanless, so sustained runs will thermally throttle. Phase 1 must still probe what the user didn't give: macOS version, Metal `recommendedMaxWorkingSetSize`, free disk, and which IOReport energy channels the M4 exposes. The 09-28 recon read these on an M5, so they must be re-checked here. *Note:* on the 16 GiB M5 the Metal working set was 11.84 GiB. If the M4 reads about the same, the 12 GiB budget is above the default GPU limit and is either flagged or dropped. The four approved models fit comfortably at 4 and 8 GiB.

**D-026 · ACCEPTED (user, 2026-10-04).** **Course roster: four models, one per architecture family.**
- LFM2.5-2.6B (F1, conv hybrid), vendor QAD Q4_0
- Gemma 4 E2B (F3, dense + PLE), vendor QAT Q4_0
- Qwen3.5-4B (F4, Gated DeltaNet), community quant (no official low-bit), labelled
- Granite-4.0-H-Micro (F5, Mamba-2 hybrid), official IBM PTQ GGUF

This replaces the D-019b panel for the course. The rest of D-019 (F2, F5b, F6–F10, the size ladders, the D-019a controlled pair) is deferred, not rejected. LFM2.5-1.2B-Instruct stays the Phase 1 slice model. Each roster model must pass the smoke test (5 attempts, temp 0, 15-step cap, filesystem checker, keep at ≥3/5).

**D-027 · ACCEPTED (user, 2026-10-04).** **Device scope for the course: M4 Air only.**
- Dropped from course scope: Android phone, AMD APU laptop, Snapdragon X. This matches the advisor's feedback that hardware without native energy tooling is very hard.
- Deferred: gaming laptop (Phase 1B, Phase 5) and server GPUs (Phase 6).
- D-003 (portable testbench) still stands as the long-term goal. In practice: keep the `Backend` / `EnergyProbe` / `MemoryProbe` interfaces as a thin boundary, but build only the Apple adapters (MLX, llama.cpp Metal, IOReport, Mac memory probe). D-003b, D-003c, D-004 dGPU/server rows and D-005 stay PROPOSED and dormant.
- Course phase plan: **0 → 1 (Mac slice) → 2 (four-model roster on the Mac at 4 / 8 GiB, 12 GiB if D-001b allows)**, then 2B if time allows. D-006's Phase 1B is deferred.

**D-036 (status 2026-10-04) · OPEN.** External meter: not chosen yet. Phase 1's gate still needs one probe check against an external meter (15% rule). For the Air that means an inline USB-C meter that logs to a PC, with the Air charging over USB-C, not MagSafe, during validation.

**Deferred with the hardware they belong to:** Q5 (phone root / AndroidWorld), Q6 (AMD APU), the server question. **Still open, not blocking Phase 1:** Q10–13 (minor roster items, τ-bench, tricks T-1…T-7, `dynamic_quant`); decide them before Phase 2.

## K. First testbench build: task scores, no energy (2026-10-04)

**D-028 · ACCEPTED (user, 2026-10-04).** First run = set up the testbench, download the four D-026 models and score them on tasks. **No power measurement yet.**

**D-029 · PROPOSED.** How the first build is put together (all in `harness/`, standard library only, Python ≥ 3.9):
- **Backend:** `backends/llamacpp.py` runs the pinned prebuilt `llama-server` b11146 (Metal) per model and uses `/v1/chat/completions` with `tools`. Server flags `-c 8192 -ngl 99 -np 1 --seed 0`. MLX comes later.
- **Tool calls (D-025):** the harness validates every call itself (known tool, JSON-object args, required keys). If the server returns no structured `tool_calls`, it parses the native text formats itself: LFM `<|tool_call_start|>` pythonic lists, `<tool_call>` JSON (Granite), Qwen XML `<function=…>`, Gemma `call:name{…}`, fenced JSON. Every step records whether its calls came from the server or from text parsing.
- **Suite:** `tasks/llm/personal_files.py`, dev set v1, 10 tasks: 3 easy, 5 medium, 2 hard. T01 is the canonical March-invoices task. Checkers compare the final sandbox state exactly, or check a numeric answer with the filesystem left unchanged. There is no LLM judge. Every checker is proven passable by an oracle solution and failed by a no-op (`tests/test_tasks.py`).
- **Settings, same for all models:** temperature 0, seed 0, max 2,048 tokens per step (4,096 for the reasoning-only LFM2.5-2.6B), Qwen `enable_thinking=false`, one attempt per task.
- **Step cap is 20, not 15.** T01 needs about 14 single-call steps when done perfectly (list, read 7 files, make_dir, 4 moves, finish), so 15 would leave no room for a single recovery. This is recorded in every result row.
- **Results:** `results/<run>/attempts.jsonl`, one row per attempt with the full trace, plus `summary.md`. `energy` is null. Server peak RSS is logged for information only: with mmap'd GGUFs it is not the D-033 footprint metric.
- **One command:** `bash scripts/go.sh` runs setup, downloads with verified sha256, the self-tests and the scoring run.

**Result 2026-10-04 (run `results/2026-10-04_scores`).** Scores out of 10: LFM2.5-2.6B 7, Qwen3.5-4B 7, Gemma 4 E2B 6, Granite-4.0-H-Micro 4. Every model passes all 3 easy tasks. There were 0 malformed calls, and every call came back structured from the server (no text-parse fallback was needed). Every failure is a model error, checked in the traces.

**D-029a · OPEN.** Thinking mode isn't controlled across models yet. Gemma 4 E2B reasoned on every step under its embedded template, Qwen ran with `enable_thinking=false`, and LFM2.5-2.6B is reasoning-only. Decide a policy (all on, all off, or per-model and labelled) and set Gemma's mode explicitly before scores are compared as results.

## L. M4 energy calibration (2026-10-15)

Run `results/2026-10-15_energy_calib_battery/` (summary in `summary.md`). Tool: `tools/energy_calib/` (`calib.mm`, `run_calib.sh`, `analyze.py`). This run was **on battery at max brightness** by the user's choice, deviating from the directive's charger-at-100% condition. A charger re-run is planned.

**D-054 · PROPOSED (pending Log's approval).** **Headline energy boundary = idle-subtracted SMC `PSTR`, lag-corrected.**
- PSTR updates at ~1 Hz and lags IOReport by ~2.3–3.3 s. The lag is estimated per trace by cross-correlation.
- The IOReport `DRAM`/`GPU`/… split is a secondary decomposition, labelled "SoC energy-model estimate".
- Why: the DRAM channel passes C1–C4, so it does track DRAM traffic. But IOReport Σ disagrees with PSTR by −36% to +35% depending on workload (FMA vs. DRAM streaming), and in decode PSTR ΔJ/token is 1.19–1.31× IOReport Σ.
- PSTR is the only measured system-level number, and its idle drift is 2.1% (C5a). C5b failed: IOReport idle Σ moved −14% on a 0.18 W base.
- Both boundaries stay provisional until the external-meter check (D-036, 15% rule).

**D-055 · PROPOSED.** Decode bytes/token must not be taken as the GGUF file size across architectures. Gemma 4 E2B implies 194 GB/s under that assumption, which is above the 105 GB/s measured peak. Use measured J/token, and the DRAM channel as a bytes/token check, instead.

**D-056 · PROPOSED.** Calibration tool changes and follow-ups:
- Done: renamed `pName` → `pChName`, because it clashed with an `AERegistry.h` enum (build fix). Raised the phase warm-up from 1.5/1.0 s to 3.5 s, because of the PSTR lag.
- Next: a read-bandwidth sweep, to test the "≈1 W fixed + ≈21 pJ/B" DRAM model; summing GGUF tensor bytes by type for Gemma; a longer prefill (pp2048 / more reps); and randomized model order, because the thermal drift measured +5% J/token over ~12 min.

**D-056a · NOTE (2026-10-15).** Repeat run `results/2026-10-15_energy_calib_battery_run2/` reproduces run 1:
- Same C1–C5 verdicts.
- pJ/B and pJ/FLOP within 0.4%.
- Decode ΔJ/token within ±1.8% (IOReport Σ) and ±3.4% (PSTR).

Prefill PSTR for LFM and Gemma is not repeatable (±11–13%): the windows are too short. That makes the longer-prefill follow-up in D-056 required, not optional. The run-1 thermal drift (+5% J/token) didn't reproduce (+0.5%), so randomized order stays good practice, but it's no longer motivated by a measured drift.

`run_calib.sh` fixes:
- resolve `ROOT` before `cd`;
- `pipefail`;
- llama-bench stderr goes to a log instead of `/dev/null`;
- a guard checks that the llama-bench binary exists.

## M. AC energy campaign and thermal profiling (2026-10-15)

Campaign `results/2026-10-15_ac_campaign/`: findings are in `notes.md`, tables and charts in `report.md`. Tools: `tools/energy_calib/campaign.py`, `sustain.py` and `campaign_report.py`. Traces now record epoch, macOS thermal state and SMC GPU/SoC temperatures (`tkeys.txt`). Harness rows record `t_start_epoch`/`t_end_epoch`.

**D-057 · PROPOSED.** **Thermal state is an experimental variable, reported with every energy number.** On the fanless Air, throttled (thermal state 1) runs did identical work (120/120 identical cool/hot pairs) at 16–20% less total task energy (Granite 35%; display-corrected and display-off-only checks agree) and +2–8% median latency (Granite +25%). Sustained decode: ~−40% J/token at ~−30% tok/s. (The first write-up said −13% to −39% per task; that was inflated by a display on/off confound, see D-061.)
- Results report the time fraction at thermal state ≥1 and the mean max die temperature.
- Comparisons between models are made within one thermal condition.

**D-058 · PROPOSED (refines D-054).** Charts use **cPSTR**: PSTR minus a cool-idle floor that matches each sample's display state, P0_on ≈ 3.73 W or P0_off ≈ 2.75 W (D-061).
- Subtracting each run's own idle (D-054 as written) hides the higher hot-idle leakage.
- Raw PSTR and own-idle Δ are kept in the tables.

**D-059 · PROPOSED.** Run benchmarks with a cooldown before each model (thermal state nominal, max sensor ≤ 50 °C), or in randomized order. In a fixed order, the 4th model (Gemma) ran at thermal state 1 after Qwen's ~100 °C decode, which biased its numbers.

**D-060 · NOTE.** Under `calib run`, child-process console output spliced into TS lines (~11 per trace). The loader now rebuilds such lines, accepting a rebuilt line only if it has the full key set; gaps are filled with neighbour means. The campaign now sends harness output to `harness_console.log`.

**D-061 · NOTE + PROPOSED.** The display toggled on and off during the unattended campaign even with `caffeinate -dis` held (IOReport `DISP` ≈ 0.12 W when on, ≈ 0.02 W when off; backlight ≈ 1.0 W at PSTR).
- Energy is now corrected per sample by display state. The paired cool/hot result is also reported on display-off-only pairs.
- Proposed for future runs: keep the display in one state on purpose (`caffeinate -u` pulses, or external-display/lid policy decided up front), and record DISP in every result.
- Follow-up (2026-10-15 21:34): `caffeinate -u` pulses every 20 s did not turn the display back on (it stayed off from ~21:34 to the end). The lid was probably closed or the screen locked. Decide the display/lid policy before the next unattended run.

## N. Campaign re-run at brightness 0 (2026-10-16)

Campaign `results/2026-10-16_ac_campaign_bright0/`: findings are in `notes.md`, tables and charts in `report.md`.

**D-061 · follow-up.** With the backlight at brightness 0, IOReport `DISP` stays ≈ 0.01 W all night and the display confound disappears (120/120 pairs "off"). The cool-idle floor was 1.94 W, below the 2.75 W "display off" floor of 2026-10-15; the reason for that 0.8 W difference isn't known. **Proposed policy:** run unattended campaigns at brightness 0, and record the cool-idle floor per session (absolute cPSTR shifts by floor × time between sessions).

**D-062 · NOTE + PROPOSED.** Run-validity check on clock state. From 01:18 to ~02:45, the same tasks with identical tokens decoded 20–25% slower at lower GPU power, with thermal state 0 and no logged power events. The cause is unknown. Across nights, task decode speed differed by ~10–12% while llama-bench decode was identical.
- Proposed: every task row records per-step decode tok/s (already in `trace`). Analysis flags runs whose median decode tok/s departs > 10% from the per-model session reference. Flagged runs are reported separately, not silently pooled.
- Corollary for the study: J/token and J/task depend on the GPU clock state the OS chooses, not only on heat. Report the measured tok/s next to every energy number.

**D-063 · NOTE (bug fix).** `analyze.trace()` steady window: when the GPU > 50%-of-max window is under 2 s (a start-up power spike above a throttled plateau), it falls back to 50% of the p90 GPU power. Before the fix, throttled bench rows were measured on the spike only: 10–25% too-high J/token, or a ZeroDivisionError (2026-10-16 C1 Gemma). Unthrottled rows are unchanged. Both campaign reports are regenerated, and 2026-10-15 `notes.md` §3 is corrected.

**D-064 · NOTE + OPEN.** First D-033 footprint measurement (`results/2026-10-16_memory_footprint/`). At 8K context, nearly full, with D-034 flags: LFM2.5 2.12 GB, Granite 2.48, Qwen3.5 3.92, Gemma 4 E2B 4.00 (10⁹ bytes).
- **Open: define the budget unit.** Is "4 GB" 4×10⁹ bytes or 4 GiB? It decides whether Qwen3.5 and Gemma 4 E2B count as 4 GB models. With 10% headroom (rule 6), only LFM2.5 and Granite qualify under either unit.
- **Note:** the campaigns ran with llama-server's default host prompt cache (`--cache-ram` 8 GiB), so task-run RSS reached 6.0 GB. Future energy runs should use the D-034 flags so energy and memory refer to the same configuration.

## O. Mixed-precision study for the 4 GB tier (2026-10-17)

Run folder `results/2026-10-17_mixed_precision_4gb/` (tools in `tools/quant/`). User request: different layers at different precision, quantization chosen to match a common memory size, 4 GB tier first; energy recorded on AC (battery reached 100% before the energy batch, so no battery tag).

**D-065 · NOTE + PROPOSED.** All four models tie the output head to `token_embd`. llama.cpp then holds two copies: one in a CPU buffer for the embedding lookup and one on the GPU for the output matmul. Adding `-ot "^token_embd\.weight=MTL0"` to the D-034 flags puts the lookup on the GPU and the duplicate disappears for LFM2.5, Granite and Qwen3.5 (Gemma's head stays a separate copy). Measured peak footprint (8K ctx, near full): LFM2.5 2.100 → 1.905 GB, Granite 2.491 → 2.300, **Qwen3.5 3.919 → 3.386**, Gemma 4.013 → 4.001. Generated text is byte-identical with and without the flag. Pure runtime placement, no weight change. **Proposed:** make it part of the fixed server flags (call the set D-034+D-065). The pattern must be anchored: unanchored, it also matches Gemma's `per_layer_token_embd`.

**D-066 · NOTE.** The Hub link ran at ~0.75–2 MB/s (all connections together), so Granite and Qwen use their **Q8_0** GGUFs (vendor / unsloth) as quantization source and KL reference, not BF16. Re-quantizing from Q8_0 adds Q8_0's own small error, and KL vs a Q8_0 reference reads Q8_0 tensors as lossless. LFM2.5 uses its BF16 GGUF. Gemma's squeeze re-quantizes only the per-layer-embedding table (PLE) of the vendor QAT GGUF. Every QAT tensor stays bit-identical (llama-quantize copies tensors whose type doesn't change), and the reference is the vendor GGUF itself. Source files are pinned with sha256 in `models/src/sources.json`.

**D-067 · NOTE.** Proxy metrics for recipe ranking: KL divergence and top-1 agreement vs the reference (llama-perplexity) on two held-out sets per model:
- wikitext-2 test: ctx 512, 24 chunks.
- The 40 agent transcripts of 2026-10-16 cool repeat 1, rebuilt from the traces and rendered with each model's own chat template: ctx 1024, 12 chunks.

Each set gives ~6.1K scored tokens. Calibration (imatrix) uses wikitext-2 train only. The agent transcripts are never used for calibration, because calibrating on the task suite would leak into the success metric.

**D-068 · NOTE.** Recipe energy runs (`tools/quant/energy.py`) use the D-034+D-065 flags, with a cooldown before each model, on AC. The battery was already at 100% when the batch started (the user asked for no `battery_not_full` tag), and pmset state is logged per model in `conditions.txt`. These numbers aren't comparable to the 2026-10-15/16 campaigns (different server flags); compare recipes within this run only.

## P. Phase 1 final task sets from BFCL v4 and τ²-bench (2026-10-26)

User request: a 200-task single-turn set and a 200-task multi-turn set from BFCL and τ²-bench, as the final tasks for the Phase 1 testbench adapter. Built by `benchmarks/phase1/build.py` (seed 20261026), frozen before any model inference; details and hashes are in `benchmarks/phase1/manifest.json`. They replace the custom `benchmarks/edge_tasks/tasks-200.json` as the Phase 1 task source; that set is kept as a historical dev artifact (its single-shot, answer-dictating and cue-leaking design was reviewed on 2026-10-26).

**D-069 · PROPOSED.** **Sources and pins.**
- BFCL: `bfcl-eval==2026.3.23` (still the latest on PyPI on 2026-10-26; sdist sha256 `4a386967…4bc1` matches PyPI), as D-050.
- τ²: `sierra-research/tau2-bench` tag **v1.0.1** (`fc0055dc`), as D-051. v2.0.0 (2026-10-19) changed communication checks, NL-assertion judging and prompts and declares scores non-comparable with 1.x; its English telecom data files are byte-identical to v1.0.1, so nothing in our selection depends on the choice.
- Items are stored verbatim with upstream IDs so the official checkers can grade them. Gold is kept in `answers/`, apart from the prompt-side records.

**D-070 · PROPOSED.** **Single-turn 200 = BFCL v4 AST + irrelevance.**
- Quotas: simple_python 30, multiple 25, parallel 20, parallel_multiple 20, live_simple 30, live_multiple 35, live_parallel 5, live_parallel_multiple 5, irrelevance 12, live_irrelevance 18. Abstention items are 15%; an always-abstain policy scores 15%.
- Live items: at most one per contributor group (`live_<cat>_<i>-<group>-<j>`), because groups share a function set and one live_irrelevance group alone has 91 items.
- Eligibility: the rendered prompt is ≤ 6,144 tokens under every roster tokenizer (8K context minus 2K for template and output).
- Excluded: web_search (live SerpAPI), memory_* (memory backends; memory_vector runs an embedding model), format_sensitivity (non-scoring), live_relevance (the checker only verifies that some call is made), simple_java/simple_javascript (outside the on-device assistant scope).

**D-071 · PROPOSED.** **Multi-turn 200 = 150 BFCL multi-turn + 50 τ² telecom solo.**
- BFCL: base 60, miss_func 45, miss_param 45. miss_func/miss_param/long_context are perturbations of base scenario *i* (same initial state in 191–194 of 200; sampled median question similarity 0.94–1.00), so each scenario index is used at most once across final and dev sets, spread round-robin over the involved API class sets. User turns are scripted, so no user simulator is needed.
- multi_turn_long_context is excluded: it deliberately inflates tool outputs to stress context capacity, which conflicts with a fixed memory budget. It can return as a labelled ablation.
- τ² telecom in **solo mode** (no user simulator; the agent gets the ticket and both agent and device tools; graded by ENV_ASSERTION, plus ACTION for 20/114 base tasks). 50 tasks from the official `base` split (114), allocated proportionally over issue type × fault-count bins (2–3, 4–5, 6–9 faults). Telecom has one task per fault set (persona variants don't duplicate). Airline needs an LLM user simulator (gate answer 11); retail grading uses a GPT-4.1 judge (D-051).
- Note: "multi-turn" here means multi-step tool use with environment state; the BFCL slice has scripted multi-turn user dialogue, the telecom slice is a single ticket solved over many tool calls.

**D-072 · PROPOSED.** **Dev sets.** 20 single-turn and 20 multi-turn dev items (BFCL items from the same pools; telecom dev from the official `small` split, single-fault tasks disjoint from `base`), for adapter, chat-template and parser work. Prompt or parser tuning may look at dev outputs only; the 400 final items are run only for measurement.

**D-073 · ACCEPTED (user, 2026-10-26).** **Context: 16K (16,384 tokens) for all Phase 1 tasks, single-turn and multi-turn, for now.** This replaces Part C rule 2's 8K default for the Phase 1 task sets.
- Why: for the selected items, rendered BFCL multi-turn prompts (tool docs + all user turns + gold calls) are median ~5.6K and max 7.5K tokens *before* tool outputs. The telecom solo system prompt (policy + 43 tool schemas + ticket) is 9.5K tokens before the first step (max over the four roster tokenizers). Most multi-turn trajectories would overflow 8K. One context for both suites keeps memory and energy comparable across them.
- A run that overflows 16K is recorded as a failure (`context_overflow`) and never truncated silently.
- KV-cache size scales with context and counts toward the memory budget (rule 1). The D-064 footprints were measured at 8K, so the budget tiers (4 GB especially) must be re-measured at 16K before Phase 1 runs.
- The single-turn token screen (≤ 6,144) was set for 8K. It excluded no items (the largest selected prompt is 2,357 tokens), so the frozen selection is unchanged.
- Earlier task and energy runs used 8K (`configs/models.json` default `ctx: 8192`), so they are not comparable with Phase 1 runs at 16K.

**D-074 · NOTE.** **Gold validation.** Static gold validity is an eligibility rule applied to every candidate before sampling: 8 upstream items fail it and are never sampled (parallel_multiple_12, parallel_multiple_26, live_simple_106-63-0, live_simple_112-68-0, live_multiple_507-149-4, live_multiple_862-181-3, live_multiple_964-207-0, multi_turn_miss_func_49; reasons in the manifest). `benchmarks/phase1/validate.py` checks statically that every gold call names an offered function with schema-valid parameters (held-out functions only at or after the turn where they return), irrelevance items have no gold, and every telecom gold action and assertion exists in the pinned telecom source. **Official replay done (2026-10-26):** `replay_gold_bfcl.py` passes 345/345 BFCL gold records (185 AST + 160 multi-turn state/response) through bfcl-eval 2026.3.23's own checkers. `replay_gold_tau2.py` passes 60/60 telecom tasks (50 final + 10 dev) in tau2 v1.0.1's own environment, under both tau2's native verify semantics and solo routing (device tools called by the agent, `sync_tools()` after each call): every selected task is solvable by a solo agent. Public-benchmark contamination is possible for all items; scores are reported per source and category, never as "BFCL overall" or a τ² leaderboard number.

## Q. New experimental setup: energy per task vs. memory footprint across quantizations (2026-10-26)

User directive (2026-10-26). The variant matrix with pinned revisions is `configs/phase1-variants.json`.

**D-075 · ACCEPTED (user).** **No memory tiers.** The 4/8/12 GB budgets and rule 6 ("largest precision that fits with ≥10% headroom") are dropped. The study compares **energy per task** of each (model, quantization) config against its **measured peak memory footprint**, and later scales energy by task accuracy (J per successful task). The D-064 question about the budget unit becomes moot. Footprint stays the measured peak (rule 1: weights + KV at 16K + runtime overhead), never file size.

**D-076 · ACCEPTED (user).** **Roster:** MiniCPM5-2B, LFM2.5-2.6B, Granite 4.2 3B, Nemotron 3 Nano 4B and Qwen3-8B (the `configs/agentic-models.json` roster). It replaces the D-026 four-model M4 roster (Gemma 4 E2B, Qwen3.5-4B and Granite 4.0 H Micro leave; LFM2.5-2.6B stays). The pinned llama.cpp b11146 supports all five architectures (`minicpm5`, `lfm2`, `granite`, `nemotron_h`, `qwen3`).

**D-077 · ACCEPTED (user) + PROPOSED details.** **Quantization ladder: 16-bit, 8-bit and 4-bit per model (no 6-bit), plus number-format variants (INT8, FP8, INT4, FP4) where a published checkpoint exists.** Labels are vendor-QAD/QAT, vendor-PTQ, our-PTQ and full-precision.
- Of the five models, only LFM2.5-2.6B publishes a trained low-bit checkpoint (QAD Q4_0). Its PTQ twin, vendor Q4_0, is in the same format, so QAD vs PTQ is isolated. The other four have no QAT/QAD release, so no QAT dividend can be measured for them.
- **Proposed reading of "if available":** FP8/FP4 configs use vendor-published checkpoints only; we don't make our own FP8/FP4. Exception: our-PTQ is used to fill a missing 16/8/4-bit GGUF rung (Nemotron BF16 conversion and Q8_0).
- **Proposed rule:** every non-GGUF format is compared with a 16-bit reference in the **same runtime** (MLX BF16 on the M4; vLLM BF16 on the RTX), because a runtime change moves energy as much as a format change.
- `openbmb/MiniCPM5-2B-GPTQ` is AWQ by its `config.json` (`quant_method: awq`) and is labelled AWQ.
- Nemotron's FP8 (ModelOpt) keeps some layers in BF16 and quantizes the KV cache to FP8. The KV precision differs from every other config and is recorded as a confound.

**D-078 · ACCEPTED (user) + PROPOSED details.** **Both devices, never pooled.**
- **M4 Air:** llama.cpp b11146 Metal for the GGUF ladder (16 configs, including LFM Q4_0 + QAD Q4_0). Plus MLX for the only published FP8/FP4 Apple checkpoints (LFM2.5 MXFP8, MXFP4, NVFP4 + MLX BF16 reference); llama.cpp has no FP8 type, and MXFP4 there is MoE-only. **FP8 on the Mac means MXFP8; BF8 is excluded on the Mac** because MLX rejects it (user, 2026-10-26; not reproduced here). Qwen3-8B BF16 (16.4 GB) is infeasible on the Air. Qwen3-8B Q8_0 (~8.1 GiB weights + ~2.25 GiB f16 KV at 16K) must be checked against the Air's Metal working set (11.84 GiB was measured on the M5; re-probe on the M4).
- **RTX PRO 5000:** the same GGUF files on a CUDA build of llama.cpp b11146. This is the only cross-device comparison allowed, because the weights are identical. Plus vLLM for the vendor FP8/FP4/AWQ checkpoints, each with a vLLM BF16 reference. Optionally, bitsandbytes INT8/FP4/NF4 on the existing transformers stack, labelled our-PTQ (load-time).
- Energy boundaries differ: the M4 uses PSTR whole-SoC (D-054/D-058); the RTX uses NVML GPU-device energy. Footprint scopes differ too: `phys_footprint` vs NVML process memory. Results are reported per device.

**D-079 · ACCEPTED (user).** **Run protocol.**
- All 400 Phase 1 tasks for every config, at 16K context (D-073).
- **One config at a time;** no concurrent GPU work.
- **No cooldowns.** Every config is measured in the warmed-up, throttled steady state. Before the first measured task the device is heat-soaked until clocks and power settle (on the Air, the B_soak criterion of the 2026-10-15 campaign), and it is kept loaded between configs. This replaces D-059's cooldown-per-model rule for this study.
- Proposed record per config: soak duration, thermal state, GPU clocks / tok/s drift across the run (D-062).

**D-080 · ACCEPTED (user, 2026-10-26).** **Thinking on and off as separate configs, for every model whose chat template has a switch.** A run is (config, thinking mode). Toggles read from each base repo's pinned template:
- MiniCPM5-2B: `enable_thinking`. With no flag passed, the model decides, so true/false is always passed explicitly.
- Granite 4.2 3B: `enable_thinking` (template default on). `reasoning_effort` stays unset.
- Nemotron 3 Nano 4B: `enable_thinking` (template default on).
- Qwen3-8B: `enable_thinking` (template default on).
- LFM2.5-2.6B: **no switch.** It is a reasoning-only model (D-011) whose template only handles past thinking, so it runs thinking-on only. Forcing it off (e.g. prefilling an empty think block) is not vendor-supported and is not done.

Every quantization and runtime of a model uses that pinned base-repo template (llama-server `--jinja --chat-template-file`), never the template embedded in a GGUF, so the toggle means the same thing across variants. Thinking tokens count toward energy and the 16K context (D-073). The actual template kwargs are recorded per run. M4 total: 31 (config, mode) runs × 400 tasks.

**D-081 · NOTE.** **User-run prerequisites** before runs (AGENTS.md: installs and downloads are user actions):
- Weight downloads: the M4 configs total ~72 GB of weights (~65 GB new; LFM BF16 and QAD Q4_0 are already local), plus ~8 GB of Nemotron safetensors for the conversion. The RTX needs more (Qwen3-8B BF16 alone is 16.4 GB). Free disk on the Air must be checked first.
- A llama.cpp b11146 Python conversion environment (Nemotron BF16 → GGUF; Qwen3-8B BF16 GGUF for the RTX).
- An MLX environment on the M4 (versions to pin).
- A vLLM environment on the RTX (≥ 0.15.1 for Nemotron; support for MiniCPM5 and Granite 4.2 to verify).
- Re-probing the M4 Metal working set.
- Peak footprint per config at 16K (D-033 method), measured once per config before the energy runs.

**D-082 · ACCEPTED (user, 2026-10-26).** **Just-in-time weight staging.** The Air has 53 GiB free against ~65 GB of new M4 weights, so each config's files are downloaded right before its run, sha256-verified against the pinned revision, and deleted after its results are written. Downloads never overlap a measured run (D-079: one config at a time; network traffic contaminated an earlier energy run). Existing local files are kept.

**D-083 · FACT (2026-10-26).** **M4 Air Metal limits** (`mlx.core.device_info()`): `max_recommended_working_set_size` **10.67 GiB** (not the 11.84 GiB of the M5 in D-001), `max_buffer_length` 8.0 GiB, unified memory 16 GiB, macOS 15.5. Qwen3-8B Q8_0 at 16K (~8.1 GiB weights + ~2.25 GiB f16 KV + compute buffers) is at or over the limit; its fit is decided by a measured load, and an overflow is recorded as infeasible, never fixed by changing KV precision.

**D-084 · NOTE (2026-10-26).** **M4 environments**, exact package sets frozen in `configs/env/*-freeze.txt`:
- `.venv-mlx` (Python 3.12): mlx 0.32.4, mlx-lm 0.32.2, transformers 5.20.2. MXFP8, MXFP4, NVFP4 and affine quantization all run on this M4.
- `.venv-bfcl` (Python 3.12): bfcl-eval 2026.3.23 installed `--no-deps` plus its declared dependencies **except** sentence-transformers and faiss-cpu (memory categories only, excluded by D-070; no torch). Its AST checker and every multi-turn API executor import and run.
- `.venv-tau2` (Python 3.12): tau2-bench v1.0.1 from its own `uv.lock` (`uv sync --frozen`), litellm 1.81.11 (< 1.82.7, D-051).
- Pinned chat templates for all five models are in `configs/chat_templates/` (from each base repo's pinned revision; D-080). llama-server b11146 takes them with `--jinja --chat-template-file`; per-run `--chat-template-kwargs` carries the thinking flag.
- Weights are staged by `scripts/stage_variant.py` (pinned revision, sha256 vs the Hub's LFS hash, resumable; D-082) into `models/phase1/<config>/` (gitignored).

## R. Phase 1 runner protocol (2026-10-27)

**D-085 · ACCEPTED (user answers 2026-10-27) + NOTE.** **Runner:** `harness/phase1/runner.py`, with `soak`, `run`, `status` and `report` commands.
- **Queue:** staged configs ordered by bit-width (4-bit, then 8-bit, then 16-bit, then MLX), thinking off before on. One full pass, then a second pass in the same order until paused (user). Pause: `touch work/phase1/PAUSE`. The current task finishes, the server stops, and `run` resumes later.
- **Context and output:** 16K context (D-073). **No output cap beyond the context** (user): each call may use the rest of the 16K. A request that doesn't fit, or a generation that fills the context, is a `context_overflow` failure, never truncated.
- **Prefix cache on (user):** both runtimes' default. It is reset at the start of every task (llama-server slot erase; `mlx_serve` /reset), so no task reuses another's KV. Measured behaviour:
  - llama-server reuses the common prefix within a task; for hybrid LFM2.5 only up to its recurrent-state checkpoints;
  - MLX reuses only exact prefixes, because LFM2.5's conv-state cache can't be trimmed.

  Caching off is a later, labelled ablation (Part C §3B).
- **Decoding:** greedy (temperature 0, top-k 1, seed 0). Thinking is set by the template's `enable_thinking` (D-080), and reasoning is returned separately. Past reasoning is not echoed back into the history. When a call was parsed from text, its markup is stripped from the echoed content (it goes back as `tool_calls`).
- **No constrained decoding anywhere.** tau2's solo agent asks for `tool_choice="required"`, which llama-server would enforce with a grammar and MLX cannot. Part C treats constrained decoding as a separate ablation. So a text reply in solo mode ends the task as AGENT_ERROR (tau2's own rule).
- **Upstream loops mirrored:**
  - BFCL single-turn: one call, official AST checker; irrelevance passes iff no call is made.
  - BFCL multi-turn: FC loop of bfcl-eval's base handler. A reply with no call ends the turn. More than 20 steps in a turn force-quits and fails the entry. Held-out functions return at their turn with BFCL's fixed user message. Official `multi_turn_checker`.
  - Telecom: tau2 solo orchestration (agent + device tools + `done`, `get_response` with `sync_tools`, 200 steps / 10 errors), scored by `evaluate_simulation(ALL)`, with no LLM judge for these tasks.
  - Every task has a 60-min wall cap (`timeout`).
- **Tool calls:** server-parsed when the runtime returns them (llama-server parses LFM2.5, MiniCPM5 and Granite 4.2 natively), else our parser for each model's native format. Every call is validated against its schema and recorded, but not filtered: the official executors and checkers see what the model emitted. BFCL names with '.' are offered as '_' and mapped back exactly.
- **Energy:** one `calib run` trace per (pass, config, mode) covering server load and every task. `report` integrates SMC PSTR (lag-corrected, `campaign_report.integrate`) over each task's epoch window (whole task) and over its model-call windows (inference only). It reports raw J and J above the trace's own idle floor, measured hot (D-079), plus GPU and DRAM rail deltas, mean W and J per output token. Load energy is kept separate.
- **Recorded per call:** TTFT, time to first answer token, latency, prompt / cached / processed / completion / reasoning tokens, prefill and decode tok/s (server timings), inter-token latency mean / p50 / p90 / p99 / max (client SSE timestamps; batched chunks split evenly), finish reason, context use, tool-call parse source and schema errors.
- **Recorded per task:** official success and detail, a failure category, steps, token totals, task latency split into model vs. environment time, footprint now.
- **Recorded per run:** load time, footprint after load, peak `phys_footprint` (lifetime max), conditions (pmset, thermal state) before and after.
- **Git:** raw traces (~10 MB/h) and transcripts stay local (gitignored); attempts, run metadata, conditions and reports are committed locally after each run. **Nothing is pushed while measuring**, because network traffic is energy noise.

**D-086 · ACCEPTED (user, 2026-10-27).** **Scope cut for time.** After run 2 (MiniCPM5 Q4_K_M think-on, 225/400) the measured thinking-on cost was ~21 h per full 400-task run. User decisions:
- **Thinking-off dropped** from further testing. The finished MiniCPM5 Q4_K_M think-off run (400/400) stays as recorded data.
- **Q4 and Q8 GGUF only.** No 16-bit and no MLX configs for now. LFM2.5 keeps **only QAD Q4_0** at 4-bit, so the QAD-vs-PTQ Q4_0 twin comparison is deferred.
- **Staged models only** (MiniCPM5, LFM2.5, Granite 4.2). Nemotron and Qwen3-8B are deferred. One pass; pass 2 is dropped.
- **Remaining runs** (thinking on, in this order): MiniCPM5 Q4_K_M (resumed), LFM2.5 QAD Q4_0, Granite 4.2 Q4_K_M, MiniCPM5 Q8_0, LFM2.5 Q8_0, Granite 4.2 Q8_0.
- **Fixed subset `subset_150`** (`benchmarks/phase1/make_subset.py`, seed 20261027, task-id sha256 `59c30d55aafc2f49…`):
  - 100 single-turn: half of each D-070 quota by largest remainder; 15 abstention items;
  - 30 BFCL multi-turn: 10 each of base / miss_func / miss_param;
  - 20 telecom: proportional over the issue × fault-count bins.

  Chosen from upstream metadata only, blind to recorded results. Every remaining config runs exactly these 150 tasks. The resumed MiniCPM5 run reuses its already finished subset tasks (same protocol, same run).
- Subset numbers are compared only with subset numbers (`report --subset subset_150`), never with full-400 aggregates.

**D-087 · ACCEPTED (user, 2026-10-27) + PROPOSED details.** **Second M4 Air runs Nemotron 3 Nano 4B and Qwen3-8B** (user: "i have another m4 … get started with nemotron and qwen runs"). This lifts the D-086 deferral for these two models, on the second unit only. Same protocol as D-085/D-086: thinking on, one pass, `subset_150`, 16K, greedy, prefix cache on, heat-soaked.
- **Runs (m4b), in queue order:**
  1. Nemotron 3 Nano 4B Q4_K_M (vendor PTQ GGUF);
  2. Qwen3-8B Q4_K_M (vendor PTQ GGUF);
  3. Nemotron 3 Nano 4B Q8_0 (**our PTQ**);
  4. Qwen3-8B Q8_0 (vendor PTQ GGUF).
- **Nemotron Q8_0 is built by us.** NVIDIA ships no Q8_0 GGUF. `scripts/build_converted_variant.py` builds it:
  - pinned BF16 safetensors (`dfaf35de…`);
  - llama.cpp b11146 `convert_hf_to_gguf.py --outtype bf16`;
  - `llama-quantize` Q8_0 (no imatrix);
  - every hash (source files, intermediate BF16 GGUF, output) plus the converter env go in `STAGED.json`.

  Labelled "our-PTQ", not vendor. Checked on unit 1: a vocab-only conversion works at b11146.
- **Qwen3-8B Q8_0 may not fit.** Estimate: 8.1 GiB weights + 2.25 GiB f16 KV at 16K, plus compute buffers, against the 10.67 GiB Metal working set. If it fails to load or OOMs, keep it as a `*_FAILED_*` record. KV precision is **not** changed to make it fit (that is a separate ablation, needs user approval).
- **Two physical units are a confound for energy.** Silicon, battery and thermal differences between units are unmeasured.
  - Every run now records `host` (model, chip, macOS, hashed serial) in `meta.json` and `conditions*.json`.
  - Unit 2 writes `results/2026-10-27_phase1_m4b/` (`PHASE1_OUT`) on branch `phase1/m4b`.
  - Cross-unit anchor (PROPOSED): both units heat-soak on the identical workload (LFM2.5 Q4_K_M `sustain.py` decode). Steady-state tok/s and W from the soak are compared before any cross-unit energy claim.
  - A shared-config anchor run (the same config's subset on both units) is optional, the user's call.
  - Accuracy is unit-independent (greedy, same binary and weights). Energy and latency comparisons across units are labelled as such.
- **Setup is reproducible:**
  - `scripts/setup_phase1_m4.sh` sets up llama.cpp b11146 (prebuilt + source tree at `7fe450e1…`), builds `calib`, creates `.venv-bfcl` / `.venv-tau2` / `.venv-convert`, stages the weights and verifies (unit tests + both gold replays).
  - Env freezes are cleaned of terminal colour codes (they were unusable as requirement files); `.venv-bfcl` and `.venv-tau2` on unit 1 match them exactly.
  - Runbook: `docs/phase1-second-m4.md`.

**D-088 · ACCEPTED (user, 2026-10-27) + PROPOSED details.** **RTX box runs the Phase 1 subset** (user: teammate "gonna run on rtx card … test the new subset of tasks").
- **Same runner, tasks, weights, templates, checkers and protocol** as the M4s (D-085/D-086): `subset_150`, thinking on, one pass, 16K, greedy, prefix cache on, heat soak first.
  - Configs are the `m4-gguf-*` GGUF files run on llama.cpp b11146 **CUDA**, built from the same tag. The matrix's `rtx-gguf-*` entry; keys are `p1__rtx-gguf-…`.
  - Default queue: all five models at Q4 and Q8: MiniCPM5 Q4_K_M/Q8_0, LFM2.5 QAD Q4_0/Q8_0, Granite 4.2 Q4_K_M/Q8_0, Nemotron 3 Nano 4B Q4_K_M / Q8_0 (our build, D-087), Qwen3-8B Q4_K_M/Q8_0.
- **Platform layer** (the runner picks it from the OS; `PHASE1_DEVICE` overrides):
  - **Energy:** `harness/phase1/nvprobe.py` (stdlib ctypes NVML) runs an idle phase (20 s), then the run.
    - Each sample records the board's cumulative energy counter (mJ), power, temperature, SM/memory clocks, used memory, clock-event reasons, and CPU package energy from RAPL when readable.
    - Task energy = counter difference between the task's start and end epochs, interpolated, so it is not an integral of power readings.
    - "Above floor" subtracts the idle phase's mean power, as on the M4.
  - **Boundary: GPU board only (+ CPU package when RAPL is readable).** It is not the M4's SoC+DRAM PSTR, so energy is never compared across devices as if it were the same quantity.
  - **Memory:** llama-server's GPU memory (nvidia-smi per-process) plus host RSS / VmHWM.
  - **Thermal:** NVML temperature, clocks and throttle reasons (`therm_frac` = share of samples power- or thermally limited).
- **Tied embeddings (LFM2.5):** the D-065 override names the backend device, `CUDA0` instead of `MTL0`, so `token_embd` (and therefore the tied output head) stays on the GPU.
- `scripts/setup_phase1_rtx.sh` does the setup: CUDA build at b11146, shared env setup with the M4 (`scripts/phase1_common.sh`), weights, the Nemotron Q8_0 build, NVML selftest, gold replays.
  - Linux wheels may differ from the macOS freeze. `STRICT_FREEZE=0` records the diff instead of failing.
  - Runbook: `docs/phase1-rtx.md`.
- **Checked on the M4 only (no NVIDIA hardware here):**
  - the M4 code path is unchanged (tests pass, the report reproduces);
  - the counter/RAPL-wrap integration math is unit-tested on synthetic traces;
  - `rtx` config derivation was checked against the staged files.

  The CUDA build, NVML calls and the full run are first exercised by the RTX dev smoke.

**D-089 · ACCEPTED (user, 2026-10-28) + PROPOSED details.** **Q8 runs dropped for now; LFM3-1.7B added at Q4.** User: "dont do Q8 of these now. add LFM3-1.7B and run for Q4".
- **Queue on unit 1 after Granite 4.2 Q4_K_M:**
  - The MiniCPM5 / LFM2.5 / Granite Q8_0 runs are not started. The queue is paused right after the Granite run ends.
  - Then **LFM3-1.7B QAD Q4_0**, same protocol: `subset_150`, thinking on, one pass, 16K, greedy, prefix cache on, heat-soaked.
- **Model.** `LiquidAI/LFM3-1.7B`, released 2026-10-27; base revision `40ebe0aa…`, GGUF repo revision `b3f2ae5d…`.
  - Hybrid architecture: conv + full-attention + sliding-window attention, 24 layers, tied embeddings (D-065 override applies).
  - Template-switchable thinking (`enable_thinking`, default on). Granite-style XML tool calls (`<tool_call><function=…><parameter=…>`).
  - The pinned chat template from the base revision is `configs/chat_templates/lfm3-1.7b.jinja`.
  - Vendor files at Q4: QAD Q4_0 and PTQ Q4_K_M. **QAD Q4_0 is run**, matching the LFM2.5 choice (D-086). Q4_K_M is listed, not scheduled.
- **Runtime confound.** Architecture `lfm3` is not in llama.cpp b11146. Support was merged 2026-10-27 (PR 31252); the first release containing it is b11935.
  - LFM3 runs on **llama.cpp b11946** (prebuilt macOS arm64, newest release when added). Configs carry `llama_build`; every other config stays on b11146.
  - Any LFM3-vs-others energy/latency difference therefore mixes model and runtime version (≈800 builds apart).
  - **Anchor (PROPOSED, user's call):** re-run LFM2.5 QAD Q4_0 `subset_150` on b11946 (~2 h) to measure the runtime-version effect on an otherwise identical config.
  - The D-034 server flags must still exist in b11946; checked before the run.

**D-092 · PROPOSED details (2026-11-20), measurement-precision tradeoff authorized by the user.**
The operator requested strictly sequential tasks and said "we can lose some
precision" because time is short, after being told about small overlaps in the
probe's sampling timestamps. Tasks already run one at a time through one server
slot; sensor timestamp overlap does not indicate concurrent tasks.

- Development energy analysis may trim tiny overlapping sample intervals once,
  assigning the overlap to the earlier sample. Admit at most **5 ms per boundary**
  and **0.1% of the task window in total**; retain the adjusted duration and fraction
  in every derived record. Larger overlaps, nonpositive/missing power and inadequate
  coverage remain invalid. Do not fill gaps or edit the original trace.
- Preserve the collector's original reports. A corrected analysis of an existing
  acquisition uses a new `analysis/<tag>/` directory, recording raw-input and
  analysis-source hashes. Infrastructure-contaminated acquisitions stay excluded
  regardless of this processing change.
- This permission concerns measurement precision. Model weights, decoding, task
  payloads, scoring, context capacity and KV precision are unchanged. The final
  protocol/matrix still requires development validation and the operator must be
  asked before the 300-task evaluation starts.

**D-093 · ACCEPTED (user, 2026-11-20). 100-second whole-task deadline for future runs.**
The operator requested reducing the long failing attempt to 100 seconds. Use a
100-second deadline for each single-turn task and for each complete multi-turn
scenario, consistently across future configurations. The deadline covers model
generation, local tool calls and grading; bounded cleanup may add overhead.
Any task exhausting it is a timeout failure, including a task that might have
succeeded given longer. Do not grant 100 seconds separately to each user turn.

- The new development config is
  `configs/config-study/m4b-nemotron-q4-dev-t100.json`, ID
  `nemotron3-q4-s0-dev-v2-t100`. Preserve the prior 900-second config and run locks.
  The earlier 345.8-second failure hit its output-token cap; do not relabel that
  historical result as a 100-second timeout or recompute its measured energy.
- The revised scheduling projection is counterfactual planning only. Cap each
  observed task duration before taking the split mean, then scale to 200 and 100
  separately and add observed overhead. No inferred accuracy or energy numbers.
  The two-task pilot remains too small for a reliable mean runtime estimate.
- Keep task data, checkers, decoding, output-token cap, context and K/V precision
  unchanged. Deadline versions must remain separate in comparisons. Evaluation
  still requires its existing development freeze and operator go-ahead.

**D-094 · ACCEPTED (user, 2026-11-20) + PROPOSED selection details. Physical 200+50 task set and a 150-second multi-turn budget.**
User: "reduce the multi turn from 100 to 50 tasks and increase time from 100 to
150 seconds", then "make changes in the task set itself. Then commit all the
current work and push."

- Active dataset is now **`edge-bfcl-250-v1`**, with actual task/answer files under
  `benchmarks/edge_bfcl_250/`: 200 single-turn tasks and 50 complete multi-turn
  scenarios. Preserve the 300-task parent, earlier configs and all raw results.
  Development remains 20 single-turn + 20 multi-turn tasks.
- Select 17 base, 17 missing-function and 16 missing-parameter scenarios by
  SHA-256 ranking of fixed seed + task ID inside category/overlap strata; retain
  parent task order. Selection uses no model results or gold content. Retain
  20 historically unused scenarios and 30 variants of previously sampled ones.
  Freeze identical selected IDs for every model/configuration. Every selected
  task and gold JSONL line is byte-identical to its parent.
- Single-turn retains its **100-second** whole-task budget; multi-turn gets
  **150 seconds for the entire scenario**, consistently across configurations.
  Exhaustion is failure; bounded cleanup may add overhead. Do not change model
  decoding, context, K/V precision, task content, templates or official checkers.
- Report success/200 and success/50, with independent split metrics and the
  20-scenario historical-exposure stratum. Old protocol versions remain separate.
  The current config is `configs/config-study/m4b-nemotron-q4-dev-250.json`.
- Validation: 290/290 official gold replays and all three negative controls
  rejected; unchanged-parent payload and byte-identical rebuild checks pass.
  These are dataset/runner checks, not new model accuracy measurements. Final
  evaluation remains gated and requires asking the operator before launch.

**D-095 · ACCEPTED (user, 2026-11-20). Mac-only remaining campaign.**
User: "we are done benchmarking on nvidia ... We are only benchmarking on mac so
just focus on that."

- Remaining work targets this MacBook Air M4, 16 GiB, using Metal and the local
  Apple energy probe. Local detection reports Darwin/arm64 and Apple M4; no
  NVIDIA device is reported.
- NVIDIA benchmarking is complete per the operator. Preserve its existing
  implementation/results as historical work. No RTX allocation, remote GPU
  polling, NVIDIA measurement implementation or Linux validation is pending for
  the current campaign.
- Use the Mac/root and relevant local collector/dataset checks for admission.
  Do not rerun the imported Linux/NVIDIA suite for Mac-only changes or treat its
  Linux-specific process-test failures on macOS as a Mac blocker. Revisit that
  component only for a relevant change or explicit future NVIDIA work.
- Keep D-094's physical 200+50 tasks, separate reporting, ST 100 s / complete MT
  150 s deadlines and operator approval before final evaluation unchanged.

**D-096 · ACCEPTED (user, 2026-11-20). Audible local operator alerts.**
The operator requested local Mac notifications with sound for blockers while
brightness is zero, and confirmed the banner/three-chime live test works.
Use `harness.config_study.notifications` for blocked work/input requests; keep
the conversation explanation as well. Runner failures/pauses alert after probe
exit. No sounds/banners during measured task windows, no automatic volume/Focus
changes, and no external messaging. Preserve the live-test receipt and the
operator's confirmation in the implementation handoff.

**D-097 · ACCEPTED (user, 2026-11-20). Skip the stability gate and run the Mac queue until manual interruption.**
The operator said "leave the full stability check ... start running. It'll get
stable with time", requested as many configurations as possible, and clarified
that 10 AM is a tentative waking time, **not a stop time**. The earlier proposed
9:45 AM stop is withdrawn. Do not schedule a clock-based stop.

- No stability wait or cooldown before scored tasks. Continue recording actual
  thermal state/temperature and throughput. Explicitly label this protocol as
  having no stability admission; early task windows may include thermal settling.
  Do not claim these runs were collected in a verified thermal steady state.
- Current LFM runtime settings were verified on-device during the stopped
  warmup, including tied embeddings on Metal; the operator's waiver allows
  immediate reference evaluation from that runtime-only admission. It does not
  establish development accuracy. Original stopped/failed admissions remain
  separate; no old task score or thermal value is rewritten.
- Run serially, keeping a model's feasible recipes together. Current predeclared
  LFM recipes: S0, FA on, q8_0 K/f16 V at 16K, that K policy + FA, and f16 KV at
  8K. These are reference/cache/attention recipes, not a claim that all five basic
  interventions are implemented. LFM native thinking-off is unsupported; exact
  speculation is not yet admitted and S5 has no specified transformation recipe.
- Follow with Qwen then Nemotron: reference, native thinking off, FA on, q8_0
  K/f16 V at 16K, and that K policy + FA. Parameters/hypotheses are predeclared;
  runtime admission and frozen manifests precede each evaluation. Do not select
  recipes using evaluation outcomes or silently substitute unsupported settings.
- AC/100% battery/brightness zero, mmap disabled, fixed task data/scoring,
  ST 100 s / complete MT 150 s and 200+50 separate reporting remain in force.
  Pause only through `work/config-study/PAUSE`, finish the current task, preserve
  partial data, then report/export. Stop and send the audible alert for a blocker.
- Completed/paused run summaries and compact raw-hash receipts are saved before
  advancing. The queue has no Git transfers, installs or downloads. Repeat the
  operator's manual-stop instruction to future agents so no 10 AM cutoff returns.


**D-098 · ACCEPTED (user, 2026-11-20). Single-shot first; KV means both key and value.**
The operator requested single-shot tasks for each configuration, multi-turn later,
and corrected the key-only recipe to KV. Future locks schedule ST200 only with
100-second deadlines; preserve the 50 deferred scenarios and all old records.
Reuse the completed LFM S0/S4 single-turn controls without pooling acquisitions.
Screen q8_0/q8_0 and q4_0/q4_0 K/V at fixed 16K, FA on as explicitly required by
the pinned runtime. Compare against S4's f16/f16 FA-on control. Do not claim an
independent FA-off KV contrast or duplicate the same KV+FA recipe under another
label. Context-only screening stays separate. Finish an active task via PAUSE,
then use new configs/locks for the scope change. ST-only development admission
must not schedule multi-turn items. No clock cutoff is introduced.


**D-099 · PROPOSED (agent implementation under operator autonomy, 2026-11-20). Prompt/history lookup as the S1 speculative mechanism.**
The operator asked about speculative decoding and delegated routine implementation
choices. The available pinned runtime supports `ngram-simple` with target-model
verification and no additional checkpoint. Use lookup length 3, draft length 4,
minimum hits 1, fixed before evaluation; no neural draft model or download.
This specific mechanism remains proposed for operator methodology review; the
agent has executed feasible checks/runs under the instruction to proceed autonomously.

- Require independent per-model runtime activation and paired development decoded
  output checks before evaluation. Compare content, reasoning and structured calls,
  ignoring random call IDs. Two matching prompts are a finite check, not proof
  of universal bitwise equality. Preserve actual counters and any mismatch/failure.
- LFM and Qwen separately passed dev prompts 003/008. Evidence is archived under
  `results/config-study-20261120/m4b/admissions/`; model/runtime hashes bind it to
  the admitted recipe. Nemotron remains pending at its model boundary.
- LFM S1 completed ST200. Report its actual accuracy, latency, memory and energy,
  including overhead; do not assume speculative decoding saves energy. No
  evaluation score chose the parameters or subsequent task selection.
- Do not label this neural draft-model speculation. S5 remains deferred because
  its weight-transform/calibration recipe is unspecified. Original data/checkers,
  templates, greedy decoding and task deadlines remain unchanged.


**D-100 · PROPOSED (resume setup repair, 2026-11-20). Preserve frozen lock identity across volatile runtime startup-clock output.**
The explicit operator pause stopped Qwen S0 after task 047. A check-only resume
admission found one differing lock field: the timestamp prefix in the pinned
runtime's `--version` initialization log. Its version/build/compiler, binary hash,
model, configuration, data, grading environment and collector hashes were identical.

`scripts/resume_mac_config_run.py` compares full fresh/original locks while
normalizing only the clock prefix on that exact startup message. Any other
version, binary, source, task or configuration change remains rejected. It saves
both raw version observations in a new admission receipt, preserves the original
lock/attempts and invokes the unchanged runner with `--resume` only when explicitly
executed. No frozen measurement implementation is modified. Check-only passed;
no inference was restarted. Execution remains blocked by the operator pause until
a new go. Resumed segments stay separately identified, and the paused compact
snapshot is immutable. Three regression checks cover timestamp-only acceptance
and rejection of real identity/message changes.


**D-101 · ACCEPTED (operator, 2026-11-20). AC operation while charging.**
Operator explicitly said not to wait for full battery and to run while charging.
New configs opt into `ac_charging_allowed` with the authorization recorded;
default remains AC/full battery. Actual battery readings stay in admission
records; no synthetic 100% reading or subtraction of charging energy. PSTR now
includes charging power, so these acquisitions are distinct from full-battery
controls. LFM mixtures run first, then Qwen. Preserve the old paused Qwen47
records; do not append a changed protocol/source lock to them. Qwen charging
configs use fresh ST200 acquisitions rather than silently mixing the two regimes.
