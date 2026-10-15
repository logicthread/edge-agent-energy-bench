# Phase 0 recon: re-verification of Part B (2026-09-28)

**Status: Phase 0 gate NOT yet passed. Awaiting approval of roster and design (see `DECISIONS.md`).**

## Method

| | |
|---|---|
| Who checked | 8 research agents (one cluster each), then 2 skeptic agents that tried to refute the results |
| Sources | Primary only: HF API (metadata, file trees, GGUF headers via HTTP range reads), `gh api`, PyPI JSON, source code at pinned tags |
| Constraints | No weight downloads, no installs, no sudo |
| Skeptic pass | 75 high-priority claims re-checked: **64 upheld, 11 corrected, 0 overturned** |
| Not skeptic-checked | 37 lower-priority infra claims. I spot-checked the five most plan-relevant myself and all were confirmed: LEAP deprecation notice, FLM v1.0.6, τ³ = tau2-bench v1.0.0 (current v1.0.1), `llama-quantize --dry-run` at v0.5.0, llama.cpp latest = v0.5.0 |
| Raw evidence | `recon/2026-09-28/reverify.json` has every claim, source URL, artifact and verdict; `claims_flat.txt` is a greppable dump |

Local experiments (IOReport and SMC readers, `proc_pid_rusage` V6, a Metal `phys_footprint` test) were run only as throwaway scratch code. Phase 1 will reimplement them as tested probes.

## 1. Host (probed)

| Item | Value |
|---|---|
| Mac | MacBook Pro Mac17,2, **Apple M5** (4P + 6E CPU, 10-core GPU, Metal 4) |
| Memory | **16 GiB** unified. Metal `recommendedMaxWorkingSetSize` = **11.84 GiB**; `maxBufferLength` = 8.88 GiB; `iogpu.wired_limit_mb` = 0 (default) |
| OS | macOS **26.3** (25D125). MLX Neural Accelerators need ≥ 26.2 (OK). Charge Limit needs ≥ 26.4 (not available) |
| Toolchain | Xcode CommandLineTools only (no offline `metal`; not needed, see D-020). cmake, clang 17, uv; CPython 3.11–3.14 |
| Disk | **9.8 GiB free (98% full).** HF cache 102 GB, Ollama 6.8 GB |
| Power | Battery present. `lowpowermode 0`. powermetrics needs sudo (no NOPASSWD) |
| Android / AMD | No `adb`, no phone attached. AMD laptop not reachable from this host |

## 2. What changed vs. Part B

| Area | Part B said | Verified now | Impact |
|---|---|---|---|
| **LFM QAD** | "most LFMs have no vendor QAT/QAD" | **Vendor QAD-Q4_0 GGUFs** for LFM2.5-230M, 350M, 1.2B-Instruct and 2.6B (2026-08-19), plus FP32 QAD sources in `qad/` (2026-09-22). None for 1.2B-Thinking or 8B-A1B, and none in MLX | Deployment-track checkpoint on llama.cpp (rule 3). Free "QAD dividend" vs. PTQ Q4_0 |
| LFM2.5-2.6B / 8B-A1B | ordinary text models | **Reasoning-only** (always think); new 128,000-token vocab | More tokens and joules per task; needs `<think>` handling and caps |
| LFM2.5-8B-A1B | "supersedes" LFM2-8B-A1B | Liquid says "builds on"; LFM2-8B-A1B is still maintained | Different class (reasoning vs. not) |
| LFM chat templates | – | **Three template variants.** Base repo and QAD GGUF (5,487 B, sha256 `ba551d58…`, renders `tool_calls`); PTQ GGUFs (1,783 B, drops assistant `tool_calls`); MLX repos (1,783 B + an `mlx_lm` hint comment that **breaks llama.cpp's LFM2.5 detection**) | Pin one template on both runtimes |
| llama.cpp + LFM2.5 tools | – | Passing `tools` auto-enables a **lazy tool-call grammar** | Constrained decoding leaks into the baseline unless the harness renders prompts itself |
| DSpark sizes | 1.2B drafter 327.7M | **295.7M** (327.7M is the 2.6B and 8B-A1B drafters). An 8B-A1B drafter also exists | – |
| DSpark flags | `--draft-model --draft-block-size 8` for llama.cpp | Those are **MLX-VLM** flags. llama.cpp uses a sidecar GGUF: `-md … --spec-type draft-dspark --spec-draft-n-max N`. Block-size meaning differs per runtime | Log draft_n and acceptance per step |
| DSpark "exact" | exact | llama.cpp issue **#25618 (open)**: greedy spec-decode output diverges from plain greedy on **quantized** targets (incl. Metal, v0.5.0) | Record output equality per run |
| DSpark on MLX | MLX-VLM ≥ 0.7.2 | Text DSpark works in **mlx-vlm ≥ 0.6.16**. **mlx-lm cannot** (LFM2 conv cache isn't trimmable) | – |
| LFM2-24B community quants | ~10–10.5 GB | 9.19–12.32 GB (IQ3_XXS to Q3_K_L) | Optional curiosity only |
| Gemma 4 gating | implied license step | **Not gated, Apache-2.0** | No user action needed |
| Gemma 4 QAT GGUF | Q4_0 | Q4_0 body, but token and per-layer embeddings are **Q6_K** | Report actual bits per weight |
| Gemma 4 MLX "QAT" | re-quant; prefer gs32 | mlx-community `qat-4bit` = **mixed 4/8-bit, gs64**, BF16 vision/audio towers, old chat template (E4B 6.80 GB vs. 5.15 GB GGUF). gs32 only third-party (goodolclint, michaellin) | MLX Gemma choice is deferred (D-015) |
| Gemma wNa8o8 | LiteRT artifact | Official wNa8o8 = **safetensors** repos (`qat-mobile-transformers` / `-ct`). The litert-community `.litertlm` files are not labelled QAT | – |
| Gemma PLE memory | – | llama.cpp keeps per-layer embeddings **resident by default**; `-lzm on` reads them on demand (E4B peak RSS 7.37 → 6.16 GB, decode −8–11%). MLX always resident | New training-free memory trick (labelled config) |
| Qwen3.5 thinking | on by default | On by default **only for 4B/9B**; 0.8B/2B default off. `/think` and `/nothink` unsupported | Always set `enable_thinking` explicitly |
| Qwen MTP (B5 #4) | unverified | **Works**: llama.cpp `--spec-type draft-mtp` (needs `*-MTP-GGUF`), mlx-vlm `--draft-kind mtp`. Not in mlx-lm | Trick is feasible |
| Qwen newer | no 3.6 small | Qwen3.6-27B dense and Qwen3.8 exist; **nothing ≤ 10B is newer than 3.5** | Roster unaffected |
| Qwen official quants | community only | Confirmed for 3.5 small. But **official Qwen3-VL-4B GGUF** exists (2025-10) | Rule-3 question for the VL slot |
| LiteRT-LM | v0.15.x, `--enable-speculative-decoding` | **v0.17.1**; flag is now `--speculative-decoding`; no prebuilt Android CLI (Bazel + NDK) | – |
| **LEAP SDK** | optional backend | **Deprecated 2026-09-22**; vendor migration guide → llama.cpp | Drop `leap.py` |
| FastFlowLM | v0.9.46 | **v1.0.6**. #649 still open (truncation now reports `length`); new tool-call bugs #741, #722, #750; `tool_choice:"required"` ignored | Harness-side validation (unchanged decision) |
| Lemonade | ≥ 10.0 | Now dated versions (**v2026.39.1**). Second XDNA2 engine `ryzenai-llm` (Windows). XDNA1 has **no NPU LLM path** at all | – |
| AMD NPU power | can't isolate | Linux 7.1 amdxdna ioctl gives an NPU power estimate; Windows `xrt-smi` "Estimated Power" (STX+) | NPU rail becomes possible |
| llama.cpp versioning | build numbers | Semver releases: **v0.5.0 = b11146 = `7fe450e1`** (2026-09-23), explaining brew "0.5.0". CLI changes: `--load-mode` replaces `--no-mmap`/`--mlock`; `--spec-draft-n-max` replaces `--draft-max`; `--jinja` on by default; `-c 0` = model context; `--fit` on; `--cache-ram` 8 GiB by default | Pin flags explicitly |
| mlx-lm | – | PyPI **0.31.3 is from April**. main is 131 commits ahead (LFM2.5 tool-parser fix, LFM2-MoE routing fix, server KV quant). `mixed_*` quant recipes **fail on LFM2** (no `down_proj`) | Pin a git SHA; write a custom predicate |
| Energy probe | powermetrics (sudo) | **IOReport Energy Model counters readable without sudo**: CPU/GPU/ANE/**DRAM**/DISP… (mJ). SMC `PSTR` system total at ~1 Hz without sudo | Better than powermetrics (DRAM rail) |
| Peak memory | phys_footprint | Confirmed for MLX-style shared buffers. **mmap'd GGUF pages wrapped as Metal buffers are NOT counted** (+0.1 MiB vs. +161 MiB RSS) | llama.cpp must run `--load-mode none` |
| BFCL | pin bfcl-eval | `bfcl-eval==2026.3.23`. **No LFM handler** (Liquid's is private). LFM BFCL numbers are self-reported; none on the official leaderboard. Dropping web_search removes 20% of "overall". numpy pin → Python ≤ 3.12 | Report per-category |
| τ-bench | τ² and τ³ can't coexist | τ³ **is** tau2-bench v1.0.0; current **v1.0.1**. Retail grading uses a hardcoded **GPT-4.1 judge** (112/114 tasks). **Telecom has a no-user solo mode** (programmatic). PyPI `tau2` is an unrelated package; litellm must be capped < 1.82.7 (supply-chain) | τ slice can be deterministic |
| AndroidWorld | port to physical phone | No physical-device support. Checkers need **`adb root` + sqlite3** | Rooted phone, or rewrite checkers |
| ScreenSpot-v2 | verify | `OS-Copilot/ScreenSpot-v2`, Apache-2.0, 1,272 samples, bbox `[x,y,w,h]`. Images only as one 1.33 GB zip | Phase 2, disk permitting |

## 3. Model × runtime × device support

✓ = official/first-party artifact and runtime support verified · ◐ = works with caveats (community or third-party artifact, or partial support) · ✗ = not available · ? = unverified

| Model family | Mac llama.cpp (Metal) | Mac MLX | Android llama.cpp | Android LiteRT-LM | AMD llama.cpp (Vulkan/ROCm) | AMD NPU (XDNA2 only) |
|---|---|---|---|---|---|---|
| **LFM2.5 text** (230M, 350M, 1.2B-I/T, 2.6B, 8B-A1B) | ✓ official GGUF (PTQ Q4_0…BF16; **QAD-Q4_0** for 230M/350M/1.2B-I/2.6B); arch `lfm2`/`lfm2moe` in v0.5.0; DSpark sidecars for 1.2B-I/2.6B/8B | ✓ official MLX 4/5/6/8/bf16 (2.6B also mxfp4/mxfp8/nvfp4); no QAD; needs mlx-lm main; DSpark via mlx-vlm | ✓ same GGUFs; prebuilt `android-arm64` / `-snapdragon`; SSM_CONV on Hexagon/OpenCL/Vulkan | ◐ third-party litert-community (230M, 1.2B-I/T, 2.6B), int4 bw32 / int8; no 350M/8B | ✓ prebuilt Vulkan + ROCm (gfx1103/1150/1151) | ◐ FLM `lfm2.5-it:1.2b`, `lfm2.5-tk:1.2b` only (FLM Q4_0, no tool-calling label); ryzenai: 1.2B-Thinking ONNX only |
| **LFM2.5-VL** (450M, 1.6B, 3B) | ✓ official GGUF + mmproj; 3B DSpark sidecar (F16) | ✓ mlx-vlm 0.7.3; official MLX for 450M and 3B (3B ships tiling off); 1.6B only mlx-community | ✓ (mtmd) | ◐ third-party (450M/1.6B/3B) | ✓ | ✗ no FLM tag; ORT GenAI 0.17 adds LFM2.5-VL (NPU ?) |
| **Gemma 4** E2B / E4B / 12B | ✓ official **QAT Q4_0** GGUF + mmproj; MTP drafters only as ggml-org QAT-derived `mtp-*-Q4_0.gguf` | ◐ "QAT-derived" community only (mixed 4/8-bit); mlx-lm main for 12B; mlx-vlm 0.7.3 incl. MTP | ✓ | ✓ official `.litertlm` (MTP inside); NPU: E2B on Tensor G6 only | ✓ | ◐ FLM `gemma4-it:e2b/e4b` (FLM Q4_1 requant, **not QAT**), `:12b`; `amd/gemma-4-e4b-npu-eager` |
| **Qwen3.5** 0.8B–9B | ◐ community GGUF (unsloth imatrix / bartowski; `*-MTP-GGUF` for MTP); needs ≥ v0.4.1 (GDN fix) | ◐ mlx-community; mlx-lm text-only; mlx-vlm for vision + MTP | ◐ GDN on Hexagon/Vulkan, **CPU fallback on OpenCL** | ◐ third-party, text-only, **no tool-calling** (0.8/2/4B) | ✓ | ◐ FLM `qwen3.5:0.8b…9b` (FLM Q4_K requant) |
| **SmolVLM2-2.2B** | ✓ ggml-org GGUF | ✓ mlx-community | ✓ | ? | ✓ | ✗ |
| *Qwen3-VL-4B-Instruct* (alt. VL slot) | ✓ **official Qwen GGUF** | ◐ community | ✓ | ? | ✓ | ? |

## 4. Phase 1 provenance (LFM2.5-1.2B-Instruct on this Mac)

| Artifact | Revision | File / bytes |
|---|---|---|
| `LiquidAI/LFM2.5-1.2B-Instruct` | `0f604ada3f76` | `chat_template.jinja` 5,487 B, sha256 `ba551d58…` (**pinned template**); config: 16 layers (6 GQA attn at [2,5,8,10,12,14], 10 conv), tied embeddings, vocab 65,536 |
| `LiquidAI/LFM2.5-1.2B-Instruct-GGUF` | `8ed288026e23` | **QAD-Q4_0** 695,755,488 (sha256 `bb741ebb…`) · Q4_0 695,751,488 · Q8_0 1,246,253,888 · BF16 2,343,326,528 |
| `LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit` / `-8bit` / `-bf16` | `7ccafdb0` / `ce5150fd` / `fed5ca98` | 658,540,250 / 1,243,645,809 / 2,340,697,867 (affine gs64, no overrides) |
| llama.cpp | b11146 = v0.5.0 = `7fe450e19305` | `llama-b11146-bin-macos-arm64.tar.gz` 11,189,714 B (M5 tensor API on by default) |
| mlx / mlx-metal | 0.32.2 | macosx_26_0 wheel (NAX kernels confirmed in metallib) |
| mlx-lm | git `3051e26bc72b` | PyPI 0.31.3 is stale (D-021) |
| Python | 3.12 (uv) | BFCL requires ≤ 3.12; tau2 requires 3.12–3.13 |

Vendor sampling for 1.2B-Instruct: temperature 0.1, top_k 50, repetition_penalty 1.05. Not in `generation_config.json`, so runtimes won't apply it automatically.

**Phase 1 disk estimate:** about 5.5 GB for QAD + PTQ Q4_0 + Q8_0 + MLX 4/8-bit + envs, about 10 GB with the BF16 references. Free space is 9.8 GiB, so Phase 1 fits only without both BF16 copies. **Phase 2 needs roughly 60–100 GB more.**

## 5. Weights-only size screen (NOT a fit claim; rule 1 says measure)

Budgets are proposed in **GiB** (D-002). The 90%-headroom thresholds are 3.6 / 7.2 / 10.8 GiB (= 3.87 / 7.73 / 11.60 GB). Sizes below are file bytes in GB (10⁹), including mmproj where relevant.

| Model | Candidate files (GB) | Lowest budget where weights alone clear 90% |
|---|---|---|
| LFM2.5-230M / 350M / 1.2B-I/T | all quants ≤ 2.34 (BF16) | 4 |
| LFM2.5-2.6B | Q4_0 1.59 … Q8_0 2.87; BF16 5.40 | 4 (Q8_0); 8 (BF16) |
| LFM2.5-8B-A1B | Q4_0 4.84, Q6_K 6.96, Q8_0 9.01; MLX-4bit 4.83 | 8 (≤ Q6_K); 12 (Q8_0) |
| LFM2-24B-A2B | official Q4_0 13.47 (12.54 GiB); community IQ3_XS 9.78 | none official (excluded) |
| LFM2.5-VL-3B | Q4_0 1.59 / Q8_0 2.87 + mmproj F16 0.85; DSpark F16 0.57 | 4 (Q8_0 + mmproj = 3.47 GiB, tight); with DSpark → 8 |
| Gemma 4 E2B QAT | 3.35 + mmproj 0.99 | 4 text-only (3.12 GiB); 8 with vision |
| Gemma 4 E4B QAT | 5.15 + mmproj 0.99 | 8 |
| Gemma 4 12B QAT | 6.98 + mmproj 0.18 | 8 on paper (6.66 GiB); likely 12 once KV/runtime are measured |
| Qwen3.5-4B | Q4_K_M 2.74 + mmproj 0.68; Q8_0 4.48 | 4 (Q4_K_M + mmproj = 3.18 GiB) |
| Qwen3.5-9B | Q4_K_M 5.68 + mmproj 0.92; Q8_0 9.53 | 8 (Q4_K_M); 12 (Q8_0 text-only) |
| SmolVLM2-2.2B | Q8_0 1.93 + mmproj Q8_0 0.59 | 4 |

KV at 8K context is small for the hybrids: LFM2.5 ≈ 100 MB (2.6B ≈ 134 MB); Qwen3.5-4B/9B ≈ 256 MiB + ~48 MiB GDN state (arithmetic from configs; must be measured).

## 6. Gaps and risks

1. **Disk (blocker for Phase 2, tight for Phase 1).** You'll need to free space. Candidates in `~/.cache/huggingface` (102 GB) are listed in the questions.
2. **12 GiB budget on a 16 GiB Mac.** It fits under the Metal working set (11.84 GiB) at 10.8 GiB peak, but leaves about 5 GiB for macOS. Record memory pressure, pageouts and swap per run, and flag any run with pageouts.
3. **External-meter validation.** Depends on your meter. Holding the battery steady on AC needs Charge Limit (macOS ≥ 26.4). An inline USB-C meter only sees USB-C charging (not MagSafe); a wall meter adds adapter loss.
4. **Cross-runtime fairness.** Quant formats differ everywhere: Q4_0 block-32 vs. MLX affine gs64 vs. FLM `.q4nx` vs. LiteRT int4 bw32. Every result carries its exact format label and measured bits per weight.
5. **Unverified items.** powermetrics plist units and minimum interval (needs a sudo run); MLX allocations vs. `phys_footprint` with MLX installed (Phase 1); HWiNFO / uProf / KM003C official pages (403 or timeouts); tau2 v0.2.0 vs. Liquid's "Tau²" numbers.
6. **Android and AMD are unknown until you answer the device questions.** XDNA1 = no NPU path; an unrooted phone = rewrite AndroidWorld checkers.
