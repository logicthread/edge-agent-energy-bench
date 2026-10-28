# Literature and spec research: energy per agentic task on edge devices

Compiled 2026-10-28 for the "Programming AI Accelerators" final project (M4 Air + RTX PRO 5000 Blackwell, llama.cpp GGUF Q4_K_M / Q4_0 / Q8_0). Every claim carries a URL. **UNVERIFIED** marks anything the primary page did not confirm. Numbers quoted from a search-engine snippet rather than the primary page are marked *(snippet)*.

---

## 1. Related work and what is new here

| Work | Unit of measurement | Device / setting | Memory? | Agentic / task success? |
|---|---|---|---|---|
| ML.ENERGY Benchmark + Leaderboard (Chung et al., 2025) | GPU J per response, derived from steady-state J/token × mean output length | Datacenter GPUs (H100/B200), batched serving | No peak footprint | No. Chat, reasoning, code tasks; reasoning ("Problem Solving") uses ~25× the energy per response of text conversation (10× more tokens plus higher J/token) [arXiv 2505.06371](https://arxiv.org/abs/2505.06371), [leaderboard docs](https://huggingface.co/spaces/ml-energy/leaderboard/blob/main/docs/leaderboard.md) |
| "Where Do the Joules Go?" (Chung et al., 2026) | Time and energy across 46 models, 7 tasks, 1,858 configs | H100, B200 | Memory as a "latent metric" | No. Up to 25× energy spread by task type, 3–5× from GPU utilization [arXiv 2601.22076](https://arxiv.org/abs/2601.22076) |
| MELODI / "The Price of Prompting" (Husom et al., 2024) | Energy per prompt vs prompt length/complexity; Scaphandre (CPU) + nvidia-smi (GPU) | Workstation and laptop | No | No [arXiv 2407.16893](https://arxiv.org/abs/2407.16893) |
| "From Words to Watts" (Samsi et al., 2023) | Energy per second/response, LLaMA sizes, sharding | V100, A100 | No | No [arXiv 2310.03003](https://arxiv.org/abs/2310.03003) |
| "Energy, Accuracy, and Latency Tradeoffs of LLM Quantization" (the paper this repo reproduced on the M4) | Per-token energy and PPL/accuracy across bf16/NF4/FP8 | GPU | — | No. **UNVERIFIED: I could not find this exact title online**, so arXiv ID and authors are unconfirmed; the local reproduction is `results/2026-10-17_repro_quant_tradeoffs/notes.md` (branch `energy-accuracy-and-latency-tradeoffs-of-llm-quantization`). Closest verifiable work: "Systematic Characterization of LLM Quantization: A Performance, Energy, and Quality Perspective" (11 PTQ methods, 7B–70B, A100/H100) [arXiv 2508.16712](https://arxiv.org/abs/2508.16712); "Understanding Efficiency: Quantization, Batching, and Serving Strategies in LLM Energy Use" (H100, bitsandbytes int8/NF4) [arXiv 2601.22362](https://arxiv.org/html/2601.22362) |
| Sustainable LLM Inference for Edge AI (2025) | Energy, accuracy, latency for 28 quantized LLMs | Raspberry Pi 4 | No | No [arXiv 2504.03360](https://arxiv.org/abs/2504.03360) |
| GreenBench (2026) | mJ/token via powermetrics; reports 0.47 W CPU+GPU package power and 8–12 W system power for 3–9B models | Apple M4 Pro 48 GB, Ollama | No | No. Smaller 3–3.8B models gave up to 62% less energy per token [arXiv 2608.28667](https://arxiv.org/abs/2608.28667). Its 0.47 W package figure is implausibly low for GPU decode, which shows why the power boundary needs care (our D-054/D-058 PSTR boundary) |
| Silicon Showdown (2026) | tokens/J and throughput, 1.5B–80B | Apple Silicon vs Blackwell consumer GPUs; NVFP4 151 vs BF16 92 tok/s; Apple up to 23× tokens/J (M3 Ultra vs RTX 5090) | "VRAM wall" discussed | No [arXiv 2605.00519](https://arxiv.org/abs/2605.00519) |
| LLM Inference at the Edge, sustained load (2026) | tok/s, W, thermal over 20 warm iterations, Qwen2.5-1.5B 4-bit | Hailo-10H, Galaxy S24 Ultra, iPhone 16 Pro, RTX 4050 laptop | No | No. iPhone 16 Pro loses nearly half its throughput within two iterations; S24 Ultra hits an OS GPU frequency floor that ends inference; RTX 4050 131.7 tok/s at 34.1 W [arXiv 2603.23640](https://arxiv.org/abs/2603.23640) |
| Understanding LLMs in Your Pockets (2024) | Prefill/decode throughput, energy on COTS phones | Phones, Jetson | Partly | No [arXiv 2410.03613](https://arxiv.org/abs/2410.03613) |
| Edge-continuum measurement study (2026) | Latency and energy | Jetson AGX Orin vs near-edge server | — | No [arXiv 2609.08307](https://arxiv.org/pdf/2609.08307) |
| Energy per Successful Goal (EpG), A-LEMS (Panigrahy et al., Texas A&M, 2026-10-12) | **J per successful goal**, including failed attempts and retries | x86, NVIDIA GB10, DCGM; TinyLlama-1B; GSM8K + calculator-tool tasks | No | Yes, but toy tools. Agentic mean EpG 752.9 J vs 173.5 J linear on x86 (4.34×) [alphaXiv 2605.22883](https://www.alphaxiv.org/abs/2605.22883) |
| Towards Sustainable Web Agents (Krupp et al., 2025) | Energy/CO₂ of web agents; argues for dedicated metrics | Cloud | No | Web agents (Mind2Web) [arXiv 2502.17903](https://arxiv.org/abs/2502.17903) |
| Small-scale LLMs in agentic systems (2026) | Energy of multi-agent workflows with smaller open models | — (abstract does not say) | No | Partly [arXiv 2601.19311](https://arxiv.org/abs/2601.19311) |
| BFCL v4 (Patil et al., ICML 2025) | Accuracy only (AST + multi-turn state checks) | — | — | Tool calling, no energy [ICML 2025](https://icml.cc/virtual/2025/poster/46593), [leaderboard](https://gorilla.cs.berkeley.edu/leaderboard) |
| τ²-bench (Barres et al., 2025) | pass^k success in dual-control domains, including telecom | — | — | Multi-turn agent, no energy [arXiv 2506.07982](https://arxiv.org/abs/2506.07982) |

**How this project differs.**
- **Unit.** Prior energy work reports J/token or J/response on generic prompts. EpG [2605.22883](https://www.alphaxiv.org/abs/2605.22883) is the closest prior metric, but it uses toy tasks on server CPUs/GPUs. We report **J per successful task** on real, deterministically checked agentic suites: 200 single-turn BFCL v4 tasks and 200 multi-turn tasks (BFCL multi-turn + τ² telecom solo), with official-checker gold replay.
- **Memory.** We report **measured peak footprint** (kernel lifetime-max `phys_footprint`, including 16K KV and compute buffers), not file size. None of the energy papers above report a measured footprint.
- **Steady state.** Runs are **heat-soaked** on a fanless M4 Air. The sustained-load paper [2603.23640](https://arxiv.org/abs/2603.23640) shows thermal drift dominates on mobile, and our own campaigns found that heat-soaked runs use 11–34% less total task energy (repo `results/2026-10-16_ac_campaign_bright0/`).
- **Architecture diversity.** At 2–8B we cover a dense GQA transformer (Qwen3-8B, Granite 4.2, MiniCPM5), a conv + attention hybrid (LFM2.5, plus LFM3 as a tri-hybrid), and a Mamba-2 hybrid (Nemotron 3 Nano). We also run thinking on vs off, and vendor QAD vs PTQ at the same Q4_0 format.
- **Hardware pairing.** The same llama.cpp stack runs on a 16 GB unified-memory laptop and a 300 W Blackwell workstation card, each measured with its own probe (IOReport/SMC vs NVML). Results are never pooled.

---

## 2. Hardware precision support

| Device | Memory / bandwidth | Compute / precisions | Source |
|---|---|---|---|
| **Apple M4** (MacBook Air 2025) | 16–32 GB unified LPDDR5X; **120 GB/s** | 10-core CPU (4P+6E), 10-core GPU, 16-core Neural Engine | [Apple newsroom](https://www.apple.com/newsroom/2025/03/apple-introduces-the-new-macbook-air-with-the-m4-chip-and-a-sky-blue-color/), [Apple tech specs](https://support.apple.com/en-us/122209) |
| M4 GPU | (shared) | Apple9 GPU family (same family as M3/A17 Pro). MSL ≥3.1 exposes `bfloat`; FP16/FP32 are native ALU types; SIMD-group matrix ops. **No FP8 or FP4 tensor hardware; a dedicated INT8 matrix path is UNVERIFIED** (the GPU "neural accelerators" with matrix hardware arrive with A19 Pro / M5). GPU FP16 TFLOPS: **UNVERIFIED** (Apple does not publish it) | [Metal feature sets](https://developer.apple.com/metal/feature-sets/), [A19 Pro neural accelerators (Wikipedia)](https://en.wikipedia.org/wiki/Apple_A19) |
| M4 Neural Engine | — | **38 TOPS** (Apple quotes it as INT8-equivalent; precision basis **UNVERIFIED** from Apple). Third-party analysis: the ANE is an FP16 datapath; INT8/INT4 weights are dequantized to FP16 before the multiply, so INT8 gives no extra compute throughput (secondary source) | [cgchannel on Apple M4 launch](https://www.cgchannel.com/2024/05/apple-unveils-its-new-m4-chip), [ANE guide, numerics](https://ane-guide.readthedocs.io/en/latest/part-1-machine/03-numerics.html) |
| **NVIDIA RTX PRO 5000 Blackwell** | **48 or 72 GB GDDR7 ECC; 1,344 GB/s**; PCIe Gen5 | **300 W** max power; 5th-gen Tensor Cores with FP4; **2,064 AI TOPS** (third-party sources say this is FP4 with sparsity); MIG up to 2 instances. 14,080 CUDA cores and 65 TFLOPS FP32 are *(snippet)* from third-party spec sites, not on NVIDIA's page: **UNVERIFIED**. Which memory SKU the team has: **UNVERIFIED** | [NVIDIA product page](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-5000), [NVIDIA datasheet (PNY)](https://www.pny.com/File%20Library/Company/Support/Product%20Brochures/NVIDIA%20RTX/English/nvidia-rtx-pro-5000-blackwell.pdf) |
| Blackwell 5th-gen Tensor Cores | — | FP64, TF32, FP16/BF16, INT8/FP8, **FP6, FP4**; micro-tensor scaling with MXFP4/MXFP6; **NVFP4** = E2M1 values with one E4M3 FP8 scale per 16 elements plus an FP32 tensor scale (MXFP4 uses 32-element blocks and E8M0 scales) | [NVIDIA NVFP4 blog](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference) |
| **Snapdragon 8 Elite Gen 5** | LPDDR5X, 4×16-bit; **84.8 GB/s** *(snippet)* | Hexagon NPU, 37% faster than the previous generation; **INT2, INT4, INT8, INT16, FP8** (plus FP16) *(snippet)* | [Hackster](https://www.hackster.io/news/qualcomm-says-it-will-bring-ai-everywhere-with-its-latest-snapdragon-chips-9386201e7060), [Counterpoint](https://counterpointresearch.com/de/insights/qualcomm-snapdragon-8-elite-gen-5-redefines-mobile-performance-and-ai-efficiency) |
| **MediaTek Dimensity 9500** | LPDDR5X-10667, 4×16-bit (~85 GB/s) *(snippet)* | NPU 990, "Generative AI Engine 2.0"; BitNet 1.58-bit processing; microscaling formats. Explicit FP8: **UNVERIFIED** | [HotHardware](https://hothardware.com/news/mediatek-unveils-dimensity-9500-big-ai-gaming-uplifts), [91mobiles](https://www.91mobiles.com/processor/mediatek-dimensity-9500-pdp) |
| **Apple A19 Pro** (iPhone 17 Pro) | **12 GB LPDDR5X-9600, 76.8 GB/s** | 16-core Neural Engine; 6-core GPU with per-core "Neural Accelerators" (Apple: up to 4× A18 Pro peak GPU AI compute). A18 Pro ANE TOPS and A19 ANE precision: **UNVERIFIED** | [Wikipedia: Apple A19](https://en.wikipedia.org/wiki/Apple_A19), [MacRumors](https://www.macrumors.com/2025/09/09/iphone-17-a19-chip/) |
| Typical phone RAM | 8/12/16 GB is the flagship range (iPhone 17 Pro = 12 GB, above). A broader survey of Android RAM: **UNVERIFIED** | Phone bandwidth is ~77–85 GB/s, so a 4-bit 4B model (~2.5 GB) caps decode at roughly 30 tok/s from bandwidth alone (our arithmetic, not a cited result) | (above) |

**Why our numbers are bandwidth-bound: dequantize-in-kernel.**
- llama.cpp k-quants store weights in 256-weight super-blocks of 8×32-weight blocks. Q4_K = **4.5 bits/weight**, with 6-bit quantized block scales and mins; Q6_K = 6.5625 bpw [llama.cpp PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684).
- Kernels **dequantize the packed weights to float in registers and compute the dot products in FP16/FP32** (or integer dot products on some CPU paths). They do not run 4-bit tensor-core math [PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684).
- So 4-bit mainly saves **bytes moved per token**. At batch 1, decode is memory-bound, so J/token falls roughly with model bytes. Arithmetic precision changes little, and neither M4 nor RTX gains FP4 tensor throughput under GGUF Q4.
- The repo's own reproduction shows this: llama.cpp Q4_K_M cut decode GPU J/token by about 50% vs BF16 on all five models (repo notes above).

**Runtimes that do use native low precision.**
- **vLLM:** FP8 (`--quantization fp8`) and NVFP4 ModelOpt checkpoints (`modelopt_fp4`), with SM120 (RTX 50 / RTX PRO Blackwell) NVFP4 kernels from v0.12 [vLLM ModelOpt docs](https://docs.vllm.ai/en/latest/features/quantization/modelopt/).
- **TensorRT-LLM:** FP8/NVFP4 on Blackwell [NVIDIA NVFP4 blog](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference).
- **MLX:** `affine` (2–8 bit, group 32/64/128), `mxfp4`, `mxfp8` and `nvfp4` modes. On Apple Silicon these are still weight formats decoded in-kernel, since there are no FP4/FP8 ALUs [MLX quantize docs](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html).
- **LiteRT-LM:** CPU/GPU/NPU [GitHub](https://github.com/google-ai-edge/LiteRT-LM).
- **ExecuTorch 1.0:** QNN, Core ML (ANE) and Vulkan backends; QNN SDK 2.37 [ExecuTorch backends](https://docs.pytorch.org/executorch/1.0/backends-overview.html).
- **Qualcomm QNN/Genie:** HTP INT4/INT8 [Qualcomm GENIE](https://www.qualcomm.com/developer/software/gen-ai-inference-extensions).

---

## 3. Training-free techniques: published evidence

**Speculative decoding**
- **Medusa:** Medusa-1 >2.2× speedup, Medusa-2 2.3–3.6× [arXiv 2401.10774](https://arxiv.org/abs/2401.10774).
- **EAGLE-3:** up to 6.5×, ~1.4× over EAGLE-2 [arXiv 2503.01840](https://arxiv.org/abs/2503.01840).
- **MTP (DeepSeek-V3):** second-token acceptance 85–90%, **1.8× TPS** [arXiv 2412.19437](https://arxiv.org/abs/2412.19437).
- **Liquid AI DSpark (2026-08-20):**
  - Drafters are ~296–328M parameters, 5 layers, block size 9.
  - LFM2.5-2.6B: **2.67× on H100 (323→864 tok/s)** and **2.27× on an M4 Max (61→139 tok/s)** via llama.cpp. LFM2.5-8B-A1B gets only 1.18× on the M4 Max.
  - The M4 Max latency reduction on function calling averages 57%.
  - Measured at **BF16 (GPU) / FP16 (edge)**. Speedup on quantized targets and energy were **not reported** [Liquid AI blog](https://www.liquid.ai/blog/lfm2-5-dspark).
  - Speedup tracks acceptance: 8B-A1B ranges from 3.18× (MATH500) to 1.29× (GSM8K) [DataNorth](https://datanorth.ai/news/liquid-ai-releases-lfm2-5-dspark-draft-models).
  - Output is identical under greedy decoding.
  - MiniCPM5-2B also ships a DSpark drafter [Artificial Analysis](https://artificialanalysis.ai/articles/openbmb-releases-minicpm5-2b).
- **llama.cpp** supports draft models, EAGLE-3, DFlash, DSpark, MTP and n-gram/lookup modes (`--spec-type`, `--spec-draft-model`, `--spec-draft-n-max`). Its docs give acceptance rates but no speedups [llama.cpp speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md).
- **Energy angle (open question):** at batch 1, speculative decoding trades extra FLOPs for fewer weight reads. Its J/task effect on a bandwidth-bound 4-bit target is unmeasured in the sources above.

**KV-cache quantization**
- **KIVI:** 2-bit, per-channel K and per-token V; 2.6× less peak memory, up to 4× batch, 2.35–3.47× throughput, near-equal quality on Llama-2/Falcon/Mistral [arXiv 2402.02750](https://arxiv.org/abs/2402.02750).
- **llama.cpp** `-ctk/-ctv q8_0|q4_0` (needs flash attention for a quantized V). Community measurements: q8_0 KV costs <0.1% PPL; q4_0 V hurts more. These are blog sources, **not peer-reviewed** [techplained](https://www.techplained.com/kv-cache-quantization).
- **Relevance to us:** at 16K context, KV is a large share of the footprint for the GQA models (D-083: Qwen3-8B Q8_0 is ~2.25 GiB f16 KV). It matters much less for LFM/Nemotron hybrids, which have few attention layers.

**Grammar / constrained decoding**
- **XGrammar:** up to 3× faster JSON-schema masking and >100× for CFGs; near-zero overhead end to end [arXiv 2411.15100](https://arxiv.org/abs/2411.15100). XGrammar-2 reports Llama-3.2-3B with constraints beating an unconstrained Llama-3.1-70B on function calling [arXiv 2601.04426](https://arxiv.org/abs/2601.04426).
- **Caveats:**
  - For 0.6–4B models, constraints raise schema validity from 78.6–92.9% to 100%, but semantic failures (multi-step calling) remain [arXiv 2609.23742](https://arxiv.org/abs/2609.23742).
  - A "constraint tax": hard schemas raised sub-3B validity from ~61.5% to 100% but cut answer accuracy by 8.7 points on average. Qwen2.5-1.5B fell from 91.5% to 48.0% executable accuracy [arXiv 2605.26128](https://www.alphaxiv.org/abs/2605.26128).
  - JSONSchemaBench compares Guidance, Outlines, llama.cpp, XGrammar and others [arXiv 2501.10868](https://arxiv.org/abs/2501.10868).

**Thinking budget / overthinking**
- **s1 budget forcing:** truncate thinking or append "Wait"; s1-32B goes from 50% to 57% on AIME24 [arXiv 2501.19393](https://arxiv.org/abs/2501.19393).
- **Qwen3 thinking budget:** performance rises roughly linearly with budget up to a saturation point [arXiv 2505.09388](https://arxiv.org/abs/2505.09388).
- **Overthinking:** o1-like models spend up to 1,953% more tokens on trivial questions with minimal accuracy gain [arXiv 2412.21187](https://arxiv.org/abs/2412.21187).
- ML.ENERGY attributes ~25× per-response energy for reasoning tasks mostly to output length [2505.06371](https://arxiv.org/abs/2505.06371). This directly motivates our thinking on/off configs.

**Prefix / prompt caching.** SGLang RadixAttention keeps the KV of shared prefixes in a radix tree, giving up to 6.4× throughput on agent, few-shot and multi-turn workloads with negligible overhead on a miss [arXiv 2312.07104](https://arxiv.org/abs/2312.07104). Our llama-server runs keep the prompt cache on (D-086), so the system prompt and tool schemas are prefilled once per conversation.

**Tool-schema pruning / retrieval.** Tool retrieval and lazy schema loading cut per-turn tool tokens by ~95%. Tool Attention: 95%; SING: 693,574→1,298 tokens; ITR: 95% fewer tokens with 32% better routing *(snippet)* [arXiv 2604.21816](https://arxiv.org/abs/2604.21816), [arXiv 2606.16591](https://arxiv.org/abs/2606.16591). None of these were measured on edge energy: **UNVERIFIED** for our setting.

**Batching / continuous batching.** Decode is memory-bound, so batching amortizes each weight read over many sequences. ML.ENERGY computes steady-state J/token at saturated batch, and long outputs that limit batch size raise J/token [2505.06371](https://arxiv.org/abs/2505.06371). Going from batch 4 to 8 cut energy per prompt by ~45%, and 8 to 16 by another ~43% *(snippet; attributed in search results to recent work, primary source **UNVERIFIED**)*. A single-user edge agent runs at batch 1, which is why per-task energy on device is dominated by bytes moved per token.

**Routing / cascades.** RouteLLM learns strong/weak routers and cuts cost by more than 2× without substantial quality loss [arXiv 2406.18665](https://arxiv.org/abs/2406.18665). A small-on-device-first cascade is a natural extension of our Pareto data. No edge-energy cascade numbers were found: **UNVERIFIED**.

**MoE on edge.** LFM2-8B-A1B has 8.3B total and ~1.5B active parameters and targets phones and laptops [Liquid docs](https://docs.liquid.ai/lfm/models/lfm2-8b-a1b). Its footprint scales with total parameters but per-token bytes with active ones. Yet DSpark gave it only 1.18× on the M4 Max [Liquid blog](https://www.liquid.ai/blog/lfm2-5-dspark).

**DVFS / power capping.**
- Tuning the SM clock improves inference energy efficiency by up to 30% [arXiv 2501.08219](https://arxiv.org/abs/2501.08219).
- Kernel-level DVFS saves 14.6% energy for a 0.6% slowdown, in training [arXiv 2601.08539](https://arxiv.org/abs/2601.08539).
- A reported 42% energy saving for a 1–6% latency increase at much lower GPU clocks is a *(snippet)*, attributed to "Characterizing LLM Inference Energy-Performance Tradeoffs across Workloads and GPU Scaling" (ID **UNVERIFIED**).
- These are applicable on the RTX via `nvidia-smi -pl`. macOS exposes no user DVFS; Low Power Mode is the only lever.

---

## 4. Small-model facts (roster D-076 + LFM3 per D-089)

| Model | Params | Architecture | Context | License | Release | Thinking | Tool scores (vendor) |
|---|---|---|---|---|---|---|---|
| **LFM2.5-2.6B** [HF](https://huggingface.co/LiquidAI/LFM2.5-2.6B) | 2.69B | Hybrid: **22 double-gated short-conv blocks + 8 GQA attention** (30 layers); ~34T pre-training tokens | 128K (131,072) | LFM Open License v1.0 | Card cites LFM2 tech report (Nov 2025, [arXiv 2511.23404](https://arxiv.org/abs/2511.23404)); exact LFM2.5-2.6B release date **UNVERIFIED** | Always thinks (pure reasoning model, no switch) | BFCLv4 56.88; ToolSandbox 77.83 |
| LFM2.5-2.6B **QAD** [HF GGUF](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF) | same | `LFM2.5-2.6B-QAD-Q4_0.gguf`: quantization-aware *distilled* checkpoint, separate from the PTQ `Q4_0`; FP32 QAD source weights in `qad/`. Liquid post dated Aug 19 (year presumably 2026, **UNVERIFIED**) | | | | | |
| **LFM3-1.7B** [HF](https://huggingface.co/LiquidAI/LFM3-1.7B), [blog](https://www.liquid.ai/blog/lfm3) | 1.73B | **Tri-hybrid, 24 layers: 13 gated short-conv (kernel 7) + 5 sliding-window attention (256-token window) + 6 global attention**; head-wise sigmoid-gated attention, partial RoPE; base pre-trained on 22T tokens | 256K | LFM Open License v1.0 | **2026-10-27** (six-model LFM3 family) | On by default; `enable_thinking=False` | BFCL v4 71.39; τ³-bench (4 domains) 68.01; ~1 GB at Q4_0. Needs llama.cpp ≥ b11935 (repo config) |
| **Granite 4.2 3B** [HF](https://huggingface.co/ibm-granite/granite-4.2-3b) | ~3B | **Dense decoder-only transformer** (not the Mamba-2 hybrid of Granite 4.0-H); 40 layers, GQA 40 Q / 8 KV heads, d=2560 | 128K (extendable to 512K) | Apache-2.0 | 2026-08-25 | `<think>`: full (default), off, low-effort | BFCL v4 52.41 |
| **Nemotron 3 Nano 4B** [HF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) | 3.97B | **Hybrid Mamba-2 + Transformer with 4 attention layers** (+ MLP). Exact Mamba-2 layer count **UNVERIFIED**. Compressed from Nemotron-Nano-9B-v2 via Nemotron Elastic | up to 262K | NVIDIA Nemotron Open Model License | 2026-03-16 | `enable_thinking` (default on) | BFCL **v3** 61.1 (reasoning off) |
| **MiniCPM5-2B** [HF](https://huggingface.co/openbmb/MiniCPM5-2B) | 2.5B (1.98B non-embedding) | Dense, LlamaForCausalLM-style per card; 42 layers, GQA 16 Q / 2 KV (llama.cpp arch id `minicpm5` per repo) | 128K (131,072) | Apache-2.0 | **2026-09-07** ([Artificial Analysis](https://artificialanalysis.ai/articles/openbmb-releases-minicpm5-2b)). The card's arXiv 2506.07900 is the MiniCPM4 report | `enable_thinking` | BFCL v4 66.6; τ²-telecom 97.1 (vendor-reported, **unverified independently**); ships a DSpark drafter |
| **Qwen3-8B** [HF](https://huggingface.co/Qwen/Qwen3-8B) | 8.2B (6.95B non-embedding) | Dense, 36 layers, GQA 32 Q / 8 KV | 32K native, 131K with YaRN | Apache-2.0 | 2025 ([arXiv 2505.09388](https://arxiv.org/abs/2505.09388)) | `enable_thinking` (default on) plus `/think`, `/no_think` soft switches | — |

Notes:
- The roster spans three token-mixer families: pure attention (Qwen3, Granite 4.2, MiniCPM5), conv + attention (LFM2.5, LFM3) and SSM + attention (Nemotron).
- The 16K KV cache grows with the number of attention layers × KV heads, so footprint differences across families at equal weight bytes are expected. This is our inference from the layer counts above, not a cited result.

---

## 5. Mobile runtimes, status 2026

- **llama.cpp on Android.** CPU (ARM NEON/i8mm), **OpenCL backend for Adreno GPUs**, Vulkan, and an **experimental `ggml-hexagon` backend** for Hexagon v73/v75/v79/v81. The NPU-side library is `libggml-htp-vNN`, and it uses Snapdragon unified memory. CMake presets build CPU+OpenCL+Hexagon [llama.cpp Hexagon docs (Debian mirror)](https://sources.debian.org/src/llama.cpp/7593%2Bdfsg-3/docs/backend/hexagon/README.md). A reported Snapdragon X Elite figure of ~24 tok/s (Hexagon) vs ~9 tok/s (CPU) for Llama-3.1-8B INT4 comes from a review site *(snippet)*, **UNVERIFIED** [specpicks](https://specpicks.com/reviews/llama-cpp-snapdragon-hexagon-npu-benchmarks-2026). This is our natural path for GGUF parity with the M4/RTX results.
- **LiteRT-LM (Google).** Open-sourced in April 2026. The GitHub page now shows **v0.18.0**, with CPU/GPU/NPU backends on Android, iOS, web, desktop and IoT; models include Gemma 4/3n, Llama, Phi-4 and Qwen; it has MTP for Gemma 4 and an OpenAI-compatible CLI server [GitHub](https://github.com/google-ai-edge/LiteRT-LM), [Google blog on LiteRT + NPU](https://developers.googleblog.com/building-real-world-on-device-ai-with-litert-and-npu/). LFM/Nemotron/MiniCPM support: **UNVERIFIED**.
- **ExecuTorch (PyTorch).** 1.0 left beta and added Vulkan and QNN Android packages, QNN SDK 2.37, a Core ML delegate (ANE access) and multimodal LLM support [backends overview](https://docs.pytorch.org/executorch/1.0/backends-overview.html). Releases continue (1.4.0 on PyPI) [newreleases](https://newreleases.io/project/pypi/executorch/release/1.4.0).
- **MLC-LLM.** TVM-compiled; OpenCL on Adreno and Mali, plus iOS Metal and WebGPU. Maintenance in 2026 looks slower (TVM fixes, limited prebuilt ARM packages) *(snippet)*. Current activity: **UNVERIFIED**.
- **Qualcomm AI Hub / Genie (QAIRT).** Genie runs LLMs on the QNN HTP (NPU), QNN GPU, or the CPU GenAiTransformer backend. AI Hub compiles models into QAIRT binaries. GenieX v0.3.14 (2026-07-02) adds CLI, Python and Android interfaces [Qualcomm GENIE](https://www.qualcomm.com/developer/software/gen-ai-inference-extensions), [GenieX GitHub](https://github.com/qualcomm/geniex). This is the vendor path for INT4/INT8 NPU precision. Models must be pre-compiled per SoC, so Liquid/Nemotron hybrid coverage is **UNVERIFIED**.
- **Phone energy caveat.** A sustained-load study found iPhone 16 Pro throughput halving within two iterations and an OS-enforced GPU frequency floor on the S24 Ultra [arXiv 2603.23640](https://arxiv.org/abs/2603.23640). Phone J/task numbers would need the same heat-soak protocol as our M4 Air.
