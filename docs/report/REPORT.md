# Energy per Agentic Task on Edge Hardware: which small open-weight models do the most work per joule and per gigabyte?

*Programming AI Accelerators course, final project report (draft, 2026-10-29).*

This report is one draft; the team will merge several. Findings are numbered F1–F25 in the companion `FINDINGS_CATALOG.md`, figure files are in `figs/`, numbers are in `data/metrics.json`, and literature is in `LITERATURE.md`. The structure follows the course rubric: problem, baseline, approach, plan.

---

## 1. Problem, goal and novelty

### 1.1 Problem
- **Agents are coming to personal devices.** People want an assistant that can call tools such as calendar, files and phone settings, and that runs privately on a laptop or phone.
- **Every agent step is an LLM call.** One task can mean 3–25 calls and 20–35K prompt tokens (our data, F4/F13).
- **Battery and memory become the limits.** A phone or fanless laptop has a few GB to spare and a battery to protect.
- **The usual metrics miss what a user pays for:**
  - tokens/s and perplexity ignore whether the task succeeded;
  - J/token ignores how many tokens a model needs to finish;
  - file size ignores the KV cache and runtime buffers.

### 1.2 Goal
- **Question:** which open-weight model architectures complete agentic tool-use tasks with the least **energy per task** and **energy per successful task (J/success)**, and with how much measured **peak memory**?
- **Scope:** consumer edge hardware, open weights only, and no training by us.

**Primary metrics**

| Metric | Definition |
|---|---|
| J/task | Mean energy over all tasks, successful or not |
| J/success | Total energy ÷ tasks passed. It penalises waste and failure together |
| Peak footprint | Kernel lifetime-max physical memory of the inference process |
| Success rate | Official checker pass rate, with Wilson 95% CI |

**Secondary metrics:** decode and prefill tok/s, time per task (median and p90), output tokens per task, reasoning-token share, and energy-delay product.

### 1.3 Novelty: what this adds over prior work (LIT, details in `LITERATURE.md` §1)
- **Prior energy benchmarks** report J/token or J/response on chat prompts, mostly on datacenter GPUs: ML.ENERGY, "Where do the joules go", MELODI, GreenBench.
- **The closest metric** is "Energy per Successful Goal" (2026), which uses toy tasks (GSM8K plus a calculator) on server hardware.
- **Prior agent benchmarks** report accuracy only: BFCL v4, τ²-bench.

**What we add:**
1. **Energy per successful agentic task** on real, deterministically checked tool-use suites: BFCL v4 single- and multi-turn, and τ² telecom in solo mode. Every task is scored by the official checker.
2. **Measured peak memory**, decomposed into weights + KV + runtime (F14), instead of file size.
3. **Steady-state thermal protocol.** The fanless laptop is measured after a heat soak, because heat changes energy by 11–20% (F22).
4. **Architecture diversity at 2–8B:**
   - dense GQA transformers: Granite 4.2, MiniCPM5, Qwen3-8B;
   - conv+attention hybrid: LFM2.5;
   - Mamba-2+attention hybrid: Nemotron 3 Nano;
   - tri-hybrid: LFM3 (pending).
   - Plus thinking on vs off, and vendor QAD vs PTQ at an identical format.
5. **Two accelerators on the same GGUF files** (Apple M4 Metal, NVIDIA Blackwell CUDA), measured with independent probes. This separates model effects from hardware effects (F2).

---

## 2. Experimental setup

### 2.1 Hardware
| | MacBook Air M4 (primary, "laptop-class edge") | RTX PRO 5000 Blackwell (desktop reference) |
|---|---|---|
| Memory | 16 GB unified LPDDR5X, 120 GB/s spec (LIT), 104.9 GB/s measured read | 48/72 GB GDDR7, 1,344 GB/s (LIT) |
| Power | about 12–14 W while running agents | 300 W board cap; runs pinned at the cap |
| Cooling | fanless; heat-soaked before measuring (D-079/D-085) | 30 s warm-up only |
| Energy probe | SMC PSTR (whole SoC + DRAM), ~1 Hz, lag-corrected; IOReport rails for breakdown | NVML total-energy counter (mJ), GPU board only |
| Memory probe | `proc_pid_rusage` `ri_lifetime_max_phys_footprint` | nvidia-smi per-process GPU memory |
| Runtime | llama.cpp b11146 Metal | llama.cpp b11146 CUDA (built from the same commit) |

### 2.2 Models (roster D-076; all open weights)
| Model | Params | Architecture | Attention layers | Quant we ran | Thinking |
|---|---|---|---|---|---|
| LFM2.5-2.6B (Liquid AI) | 2.7B | short-conv + GQA hybrid | 8 of 30 | vendor **QAD** Q4_0 (+ PTQ Q4_0 twin on RTX) | always on |
| Granite 4.2 3B (IBM) | 3B | dense GQA | 40 of 40 | vendor Q4_K_M | on/off |
| MiniCPM5 2B (OpenBMB) | 2.5B | dense GQA (2 KV heads) | 42 of 42 | vendor Q4_K_M | on/off (both run) |
| Nemotron 3 Nano 4B (NVIDIA) | 4.0B | Mamba-2 + attention hybrid | 4 (LIT) | vendor Q4_K_M | on/off |
| Qwen3-8B (Alibaba) | 8.2B | dense GQA | 36 of 36 | vendor Q4_K_M | on/off |
| LFM3-1.7B (Liquid AI, released 2026-10-27) | 1.7B | conv + sliding + global attention | 11 of 24 | vendor QAD Q4_0 | on/off (**PENDING**) |

Layer facts come from GGUF metadata, with Nemotron/LFM3 from model cards (`LITERATURE.md` §4).

### 2.3 Tasks
**Full Phase 1 set (DECISIONS §P):**
- 200 BFCL v4 single-turn tasks across 10 categories. 15% of them are "irrelevance" items, where the right answer is to call no tool.
- 200 multi-turn tasks:
  - 150 BFCL v4 multi-turn (base, missing-function, missing-parameter);
  - 50 τ² telecom tasks in **solo mode**: the agent controls both the support and the device tools, with no LLM user simulator, so it is deterministic.
- Gold answers were validated by official replay: 345/345 BFCL and 60/60 telecom.

**`subset_150`, the set used for all reported runs (D-086):**
- 100 single-turn + 30 BFCL multi-turn + 20 telecom.
- Drawn by a fixed seed before any results, keeping category proportions.

**Protocol:**
- Greedy decoding (temperature 0, top-k 1, seed 0), 16K context, f16 KV.
- Prompt cache on, but reset at the start of every task.
- No output cap beyond the context. No constrained decoding.
- Upstream step limits (20 per BFCL turn, 200 steps / 10 errors for telecom) and a 60-min cap per task.
- Context overflow counts as a failure and is never truncated.

### 2.4 What was measured
For every task we record:
- success and failure type;
- LLM calls and tool calls;
- prompt, completion and reasoning tokens;
- TTFT, decode and prefill tok/s;
- wall time and the time split between model and environment;
- peak context used;
- energy (raw, above idle floor, inference-only, and the GPU and DRAM rails);
- mean power, temperature and throttle state.

There are 600 M4 task rows and 858 RTX task rows (`results/2026-10-27_phase1_m4/tasks.csv`, `results/phase1-rtx-20261027/tasks.csv`).

---

## 3. Measurement method and formulas (used in every figure)

**M4 task energy, above the idle floor** (`tools/energy_calib/campaign_report.integrate`):

    E_task = Σ_s P_s · overlap([τ_s − Δt_s, τ_s], [t0 + lag, t1 + lag])
    cE_task = E_task − P_floor · (t1 − t0)

- P_s is a PSTR sample.
- lag = argmax over shifts of 0–6 s of the cross-correlation between PSTR and the summed IOReport rails, typically 2.3–3.3 s.
- P_floor = median idle PSTR of the run's own (hot) idle phases: 1.84–3.10 W.

**RTX task energy** (teammate's `run_phase1_rtx.py`):

    E_task = (e_NVML(t1) − e_NVML(t0)) / 1000

- This is raw, with no floor.
- The headline per-config figure is (e(last end) − e(first start)) / 150, which includes gaps between tasks.

**Per-config metrics:**

    J/task      = mean_i cE_i
    J/success   = Σ_i cE_i / k                (k = tasks passed)
    success/kJ  = 1000 · k / Σ_i cE_i
    EDP         = mean J/task × mean task seconds
    J/out-token = cE_i / completion_tokens_i  (median over tasks)
    mean power  = E_raw / wall time

**Wilson 95% CI** for k successes in n tasks (z = 1.96, p = k/n):

    [p + z²/2n ± z·√(p(1−p)/n + z²/4n²)] / (1 + z²/n)

**Paired tests.** The same tasks run under two configurations are compared with the exact McNemar test on discordant pairs (b, c):

    p = min(1, 2 · Σ_{i ≤ min(b,c)} C(b+c, i) / 2^(b+c))

**Peak memory:** M4 uses `ri_lifetime_max_phys_footprint`, with `--load-mode none` so that mapped weights are counted (D-033/034). RTX uses the nvidia-smi process memory, sampled at about 4 Hz.

**Memory model (F14):**

    footprint ≈ weight bytes + 2 · L_attn · H_kv · d_head · n_ctx · 2 B + ~0.18 GiB

**Throughput:**
- decode tok/s = 1000 · completion_tokens / predicted_ms (server timings);
- prefill tok/s = 1000 · prompt_tokens / prompt_ms.

**Calibration (earlier study, F18):**

    pJ/B = (P_phase − P_idle) · t / bytes moved
    pJ/FLOP = (P_phase − P_idle) · t / FLOPs

**Bandwidth ceiling (F19):**

    tok/s_max ≈ BW_DRAM / weight bytes per token

---

## 4. Baseline and initial experiments

**Baseline:** each vendor's best official 4-bit GGUF, thinking on, unconstrained decoding, llama.cpp, on both devices. This is "what a user gets out of the box".

### 4.1 Groundwork experiments (Oct 4–26) that shaped the protocol
| Experiment | Result | What it changed |
|---|---|---|
| Energy calibration (micro-kernels) | DRAM 30.8 pJ/B vs 2.7 pJ/FLOP; repeatable to 0.4% (F18) | Decode is memory-bound, so bytes per token is the lever |
| Probe validation | Meters disagree 0.64–1.35×; 2–3 s lag; display adds about 1 W (F23) | Headline = lag-corrected PSTR above the idle floor; brightness 0; unattended |
| Thermal campaigns (2 nights) | Hot runs used 11–20% less energy for identical outputs (F22) | Heat-soak protocol (D-079/D-085) |
| Memory footprint | mmap hides weights; file size understates by 0.5–1.2 GB (F16) | `--load-mode none`, lifetime-max footprint |
| Paper reproduction (5 models × 3 runtimes) | NF4 on MPS 2–4× worse; GGUF/MLX 4-bit −47 to −61% (F21) | Runtime choice is part of the result; we use llama.cpp |
| Mixed-precision at 4 GB | Small wins at iso-memory, n=10 (F24) | Deferred to next phase with real task sets |
| Personal-files agent suite | LFM2.5 most efficient there too (F25) | Motivated the larger BFCL/τ² study |

### 4.2 Phase 1 baseline results (subset_150)
| Device | Config | Pass % (95% CI) | J/task | J/success | Peak GiB | Median s/task | Out tok/task |
|---|---|---|---|---|---|---|---|
| M4 | Granite 4.2 3B Q4_K_M | 72.0 (64–79) | 1,991 | 2,765 | 3.52 | 20.2 | 3,635 |
| M4 | LFM2.5 2.6B QAD Q4_0 | 68.7 (61–76) | **552** | **803** | **1.92** | **7.5** | 1,766 |
| M4 | MiniCPM5 2B Q4_K_M | 65.3 (57–72) | 1,370 | 2,096 | 2.29 | 26.7 | 3,979 |
| M4 | MiniCPM5 2B, thinking off | 51.3 (43–59) | 191 | 372 | 2.30 | 5.1 | 357 |
| RTX | Granite 4.2 3B | 71.3 | 4,369 | 6,125 | 3.67 | 1.9 | 3,404 |
| RTX | LFM2.5 QAD Q4_0 | 70.7 | 1,372 | 1,941 | 2.21 | 0.7 | 1,925 |
| RTX | LFM2.5 PTQ Q4_0 | 66.7 | 1,236 | 1,854 | 2.21 | 0.7 | 1,715 |
| RTX | MiniCPM5 2B | 66.7 | 3,552 | 5,328 | 2.42 | 2.7 | 3,847 |
| RTX | Nemotron 3 Nano 4B | 62.0 | 2,341 | 3,776 | 3.28 | 0.9 | 2,107 |
| RTX | Qwen3-8B (108/150, partial) | — | — | — | 7.10 | 2.0 | 694 |
| M4 | LFM3-1.7B QAD Q4_0 | PENDING | | | | | |
| M4 | Nemotron 3 Nano / Qwen3-8B (2nd M4) | PENDING | | | | | |

**Initial conclusions** (details in the catalog):
1. **The architecture with the fewest attention layers wins on both axes.** LFM2.5 (conv hybrid) is cheapest per task on both devices (3.2–3.6× below Granite) and smallest in memory, at statistically equal accuracy (F1, F2, F14, F15).
2. **Energy follows tokens, not watts.** Power is constant per device, so J/task = tokens/task × time/token. Thinking is 87–96% of the tokens (F3–F5).
3. **Thinking is the single largest energy lever.** On MiniCPM5 it adds 14 points for 7.2× the energy and overflows 16K on multi-turn tasks. Thinking off gives the best success per kJ we measured (F6).
4. **Multi-turn and telecom tasks cost 25–80× a single call**, and 10% of tasks consume half the energy (F7).
5. **Accuracy transfers across accelerators** (91–94% per-task agreement); energy does not (F2).
6. **QAD vs PTQ:** +4 points, not significant (p = 0.26), and no energy saving (F10).
7. **A bigger dense model is not better here.** Qwen3-8B uses 3.6× the energy and 3.2× the memory of LFM2.5 for equal single-turn accuracy (F12).

---

## 5. Proposed approach: energy-aware deployment with training-free levers

### 5.1 Idea
Start from the Pareto frontier of (accuracy, J/task, memory), then cut J/success further with **inference-side, training-free levers**, without losing accuracy.

### 5.2 Why it should work (from our own data)
- **J/task ≈ tokens × J/token, and power is flat** (F3, F4). Any lever that removes tokens removes energy almost proportionally.
- **Most tokens are reasoning** (F5), and much of it is wasted: 33× energy on trivial irrelevance items, and context overflow on multi-turn tasks (F6). A thinking budget targets exactly this.
- **Failures cost the most.** Failed long trajectories dominate the energy tail (F7). LFM2.5's telecom losses are format and termination errors, not reasoning errors (F8), so constrained decoding could convert wasted joules into successes.
- **Decode is bandwidth-bound** (F18, F19). Fewer bytes per token (smaller KV, lower-bit KV, better weight formats) gives faster and cheaper tokens. Speculative decoding and batching amortise each weight read over more tokens.

### 5.3 Lever catalog (expected effect, cost, device support)
| # | Lever | Mechanism | Expected effect on J/success | Risk | M4 llama.cpp | Phone | RTX |
|---|---|---|---|---|---|---|---|
| L1 | **Thinking budget / cap** (s1-style budget forcing, `--reasoning-budget`, max tokens per step) | cut reasoning tokens | large (F6: up to 7× energy at stake) | accuracy drop if too tight | yes | yes | yes |
| L2 | **Thinking off** per task type (route by difficulty) | no reasoning on easy calls | large for single-turn (5× less energy) | multi-turn accuracy | yes | yes | yes |
| L3 | **Grammar-constrained tool calls** (GBNF / JSON schema, XGrammar, llguidance) | no malformed calls, forced tool call in telecom | fewer failed long tasks; LIT: validity 78–93% → 100% | "constraint tax": −8.7 pts on sub-3B models (LIT) | yes | yes | yes |
| L4 | **Stop-on-tool-call / early exit** | stop generating after a complete call | fewer wasted tokens | none | harness | harness | harness |
| L5 | **KV-cache quantization** (q8_0 / q4_0) | halves or quarters KV bytes | less memory (Granite KV 1.25 → 0.66 GiB at q8); faster long-context decode | quality at q4 | yes (needs FA) | yes | yes |
| L6 | **Prefix / prompt caching across steps** | reuse system + tool-schema prefill | less prefill energy; prompts are 20–34K tokens per task | memory for cache | on (baseline); ablate off | yes | yes |
| L7 | **Tool-schema pruning / retrieval** | send only relevant tool schemas | less prefill; LIT: about 95% fewer tool tokens | retrieval misses | harness | harness | harness |
| L8 | **Speculative decoding** (LFM DSpark drafters, MTP, n-gram lookup) | several tokens per weight read | LIT: 2.27× decode speed for LFM2.5 on M4 Max at FP16; **energy on 4-bit targets unknown** | drafter memory (~300M params) counts toward the budget | yes (`--spec-*`) | likely | yes |
| L9 | **Model cascade / routing** (small model first, escalate on failure or uncertainty) | use the cheap model where enough | J/success ↓ if the router is cheap | double cost on escalations | harness | harness | harness |
| L10 | **Context compaction** (summarise old tool outputs) | keep context small | fewer overflows (MiniCPM5: 20), cheaper prefill | lost information | harness | harness | harness |
| L11 | **Power mode / DVFS** (macOS Low Power Mode, `nvidia-smi -pl`) | lower clock, lower V² | LIT: up to 30% energy on GPUs; F22: heat already does this on the M4 | slower | LPM only | governor | yes |
| L12 | **Quantization choice per accelerator** (QAD vs PTQ, Q4 vs Q8, MLX MXFP4/NVFP4, vLLM FP8/NVFP4) | fewer bytes; native low-precision math on Blackwell | F10: QAD ≈ PTQ on energy; FP4 tensor cores only via vLLM/TRT-LLM | accuracy at 4-bit | GGUF, MLX | QNN INT4/8 | vLLM |
| L13 | **Mixed precision / sensitivity-guided bits** | protect sensitive tensors | small accuracy gains at iso-memory (F24) | needs calibration | yes | yes | yes |
| L14 | **imatrix with agentic calibration data** | calibration on tool-call text | untested hypothesis | none (training-free) | yes | yes | yes |

---

## 6. Experimental plan (next phase)

### 6.1 Key question
> Compared with the out-of-the-box vendor 4-bit baseline, can training-free levers reduce **J/success** on edge hardware by a meaningful margin while keeping success within the baseline's confidence interval, and does the best model architecture change once those levers are applied?

### 6.2 Comparisons and ablations
| Study | Configs | Primary comparison | Success criterion |
|---|---|---|---|
| S1 Thinking budget | budgets {0, 256, 1K, 4K, ∞} × Granite, MiniCPM5, Qwen3, LFM3 | J/success vs budget curve | ≥30% lower J/success with McNemar p > 0.05 vs ∞ |
| S2 Constrained tool calls | GBNF/JSON schema on/off × all models | pass rate (paired), J/success | telecom AGENT_ERROR → 0; no significant drop elsewhere |
| S3 KV quant | f16 / q8_0 / q4_0 × all | footprint, J/task, pass rate | q8: no significant accuracy loss; record GiB saved |
| S4 Speculative decoding | DSpark drafter on/off × LFM2.5, MiniCPM5 | J/task (drafter in footprint), tok/s | lower J/task at equal output (greedy is lossless) |
| S5 Prefix cache off / tool pruning | on/off | prefill energy share | quantify the prefill share of J/task |
| S6 Quant ladder per accelerator | Q4 / Q8 / BF16 GGUF; MLX MXFP4/NVFP4 (M4); vLLM FP8/NVFP4 (RTX) | J/task vs bits vs accuracy | find the knee per device |
| S7 QAD vs PTQ | LFM2.5, LFM3 twins on M4 | paired accuracy | confirm or refute F10 at n=400 |
| S8 Multi-batch / parallel agents | `-np N`, N ∈ {1, 2, 4, 8} concurrent tasks, one model | J/task, latency, KV memory | J/task falls with N (weight reads amortised) until the KV budget binds |
| S9 Cascade | LFM2.5 → Granite on failure | J/success vs single models | beats both endpoints on J/success at ≥ Granite accuracy |
| S10 Mobile | llama.cpp Android (CPU/OpenCL/Hexagon), LiteRT-LM, ExecuTorch on 8–12 GB phones | J/task on battery, heat-soaked | does the M4 ranking hold? |
| S11 More architectures | LFM3-1.7B, LFM2.5-8B-A1B (MoE), Qwen3-30B-A3B (MoE, if it fits), Gemma 4 E2B/E4B QAT | same protocol | locate them on the Pareto plot |
| S12 Repeats and full set | ≥3 passes, full 400 tasks for the frontier models | CIs | CI width < 5 pts |

### 6.3 Trade-offs we will report
- accuracy vs J/task vs memory (the Pareto frontier per device);
- latency vs energy (EDP);
- context length vs memory, by architecture (F15);
- drafter memory vs speed;
- KV precision vs accuracy;
- batch size vs latency.

### 6.4 How we will know it works
- Paired designs: the same tasks, the same seed, greedy decoding.
- Exact McNemar for accuracy, and bootstrap CIs on J/success.
- Joules are never pooled across devices.
- The full 400-task set for the final claims.

---

## 7. Future work beyond the plan
- **Multi-batch / parallel agents.** One on-device model serving several agent tasks at once, e.g. checking mail while filling a form. Decode is memory-bound (F18), so concurrent sequences share weight reads; expect J/task to fall roughly as 1/N until the KV cache or compute saturates. This needs a scheduler and per-slot KV budgets.
- **Speculative decoding for edge models.** LFM2.5 and MiniCPM5 DSpark drafters; MTP heads; n-gram lookup for repetitive tool JSON. Vendor speedups were measured at FP16, so energy on Q4 is an open question.
- **Other agents and architectures:**
  - VLM GUI agents (LFM2.5-VL, Gemma 4) controlling the laptop or phone from screenshots, where image tokens dominate;
  - MoE (active vs total parameters: memory vs bandwidth);
  - pure SSM models.
- **Different runtimes:** MLX on the M4, vLLM/SGLang/TensorRT-LLM on Blackwell (native FP8/NVFP4), and LiteRT-LM, ExecuTorch, QNN/Genie and MLC on phones.
- **Hardware precision study (group E):** match each format to the accelerator's native support, e.g. NVFP4 on Blackwell tensor cores vs GGUF Q4 decoded in-kernel on Apple GPUs, and INT4/INT8 on phone NPUs.
- **External power meter validation** (open since D-036) and phone battery-rail measurement.

---

## 8. Limitations (say these out loud)
- **Sample size:** one pass per config, n=150. Telecom n=20 and BFCL multi-turn n=30 give wide CIs per source.
- **Different energy boundaries per device:** M4 is SoC+DRAM above an idle floor; RTX is the raw GPU board only (no CPU or host). Joules are not comparable across devices.
- **Session mix:** the MiniCPM5 thinking-on M4 run spans two sessions; its last 46 tasks ran while the battery charged from 43% (D-068 asks for 100%). MiniCPM5 thinking-off was taken from the full-400 run.
- **No output cap and no constrained decoding** in the baseline, by design. Both are ablations.
- **Runtime version:** LFM3 needs llama.cpp b11946; an LFM2.5 re-run on b11946 is proposed as an anchor.
- **RTX run differences:** no heat soak on the RTX; model downloads overlapped some RTX tasks (102 MiniCPM5, 136 LFM2.5 PTQ). Qwen3-8B is incomplete.
- **Software probes only:** no external meter validation yet.
- **Mobile:** projections only (F17).
- **Vendor-reported benchmark numbers** (e.g. MiniCPM5 τ²-telecom 97.1) use different protocols and are not comparable to ours.
