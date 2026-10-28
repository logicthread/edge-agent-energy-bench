# Findings catalog: energy per agentic task and memory footprint of small open-weight models on edge hardware

Draft, 2026-10-29. This is the menu for shortlisting slides; the team will merge several drafts. Every number traces to `docs/report/data/metrics.json`, which `analysis/presentation/make_charts.py` builds from committed result files. Charts are in `docs/report/figs/`, and each one is listed with its formula in `docs/report/data/captions.json`.

**Strength ratings**
- **STRONG**: large effect, seen on both devices or with a significance test.
- **SUGGESTIVE**: a consistent direction, but small n or one device.
- **CAVEATED**: depends on a protocol choice or has a known confound.
- **LIT**: comes from published literature (with citation), not from our measurements.
- **PENDING**: runs not done yet; slot reserved.

**Devices**
- **M4** is an Apple MacBook Air M4 (16 GB, fanless), our "laptop-class edge" device. Energy is SoC+DRAM (SMC PSTR), lag-corrected, above the idle floor. Memory is the kernel's lifetime-max `phys_footprint`.
- **RTX** is an NVIDIA RTX PRO 5000 Blackwell (300 W cap), a desktop-class reference. Energy is the GPU-board NVML counter, raw (no idle subtraction). Memory is GPU process memory.
- **Joules are never compared across the two devices**, because the measurement boundaries differ.

**Common protocol**
- llama.cpp b11146 (Metal / CUDA), same GGUF files on both devices, 16K context, f16 KV cache, greedy decoding, thinking on unless noted.
- `subset_150` task set: 100 BFCL v4 single-turn, 30 BFCL v4 multi-turn and 20 τ² telecom (solo) tasks, scored by the official checkers.

---

## A. Headline: which models and architectures cost less energy per task, and how much memory they need

### F1. LFM2.5-2.6B (conv+attention hybrid, vendor QAD Q4_0) has the lowest energy per task on both devices (STRONG)
| | M4 J/task | RTX J/task | M4 peak GiB | RTX GiB | M4 decode tok/s |
|---|---|---|---|---|---|
| LFM2.5 QAD Q4_0 | **552** | **1,372** | **1.92** | 2.21 | **49.8** |
| MiniCPM5 2B Q4_K_M | 1,370 | 3,552 | 2.29 | 2.42 | 36.8 |
| Granite 4.2 3B Q4_K_M | 1,991 | 4,369 | 3.52 | 3.67 | 29.5 |
| Nemotron 3 Nano 4B Q4_K_M | PENDING (2nd M4) | 2,341 | PENDING | 3.28 | — |
| Qwen3-8B Q4_K_M | PENDING | partial (108/150) | PENDING | 7.10 | — |

- LFM2.5 uses 3.6× less energy per task than Granite on the M4 and 3.2× less on the RTX. The ranking is the same on both devices.
- Charts: `01_m4_accuracy_vs_j_task`, `02_rtx_accuracy_vs_j_task`, `03_energy_vs_memory`.

### F2. Accuracy is a statistical tie among the thinking-on models, and it reproduces across accelerators (STRONG)
- **M4:** Granite 72.0% (95% CI 64–79), LFM2.5 68.7% (61–76), MiniCPM5 65.3% (57–72).
- **RTX:** 71.3 / 70.7 / 66.7%. Nemotron 62.0%.
- **Per-task agreement M4 vs RTX** with the same GGUF: 91% (Granite), 94% (LFM2.5), 92% (MiniCPM5). Exact McNemar p = 1.0, 0.51 and 0.77, so there is no systematic difference between devices.
- Chart: `18_cross_device_accuracy`.
- **Takeaway:** the accelerator changes the joules, not the answers. Accuracy measured on one device transfers to the other.

### F3. Power is about the same for every model, so energy is mostly time × tokens (STRONG)
- **M4:** mean raw power while working was 11.8–14.1 W for every config.
- **RTX:** 291–299 W for every config, at the 300 W cap.
- **M4 per-task:** log energy vs log wall time r = 0.995; log energy vs log output tokens r = 0.975 (600 tasks).
- So J/task ≈ P × t, with P roughly constant, which makes **tokens generated ÷ tokens per second** the lever.
- **Architecture matters through decode speed (bytes per token) and verbosity (tokens per task), not through watts.**
- Charts: `09_m4_energy_decomposition`, `10_m4_energy_vs_tokens_per_task`, `15_rtx_throughput_power`.

### F4. Energy per task = tokens per task × energy per token, and LFM2.5 wins on both (STRONG)
| M4 | Output tok/task | Median J/output token | Prompt tok/task (all calls) |
|---|---|---|---|
| LFM2.5 | 1,766 | 0.31 | 22,233 |
| Granite | 3,635 | 0.50 | 34,096 |
| MiniCPM5, thinking on | 3,979 | 0.28 | 19,700 |
| MiniCPM5, thinking off | 357 | 0.48* | 19,951 |

- MiniCPM5 has the cheapest token but writes 2.3× more tokens than LFM2.5.
- Granite has the most expensive token: 3B dense, 2.24 GB of weights read per token.
- \*With thinking off, J/token looks high because prefill energy is spread over very few output tokens.
- Chart: `09_m4_energy_decomposition`.

### F5. Reasoning ("thinking") tokens are 87–96% of everything the models generate (STRONG)
- Reasoning share of output tokens on the M4: MiniCPM5 96%, Granite 89%, LFM2.5 87%.
- Chart: `12_m4_reasoning_token_share`.

### F6. Thinking on vs off (MiniCPM5, same weights) (STRONG; other models PENDING)
- **Accuracy:** 51.3% → 65.3% (+14 points). Paired: 26 tasks pass only with thinking, 5 only without; exact McNemar p = 0.0002, so the gain is real.
- **Energy:** 191 → 1,370 J/task (**7.2×**). J/success 372 → 2,096 (5.6×).
- **By source:** single-turn 74 → 89% for 42 → 212 J. Multi-turn 10 → 17% for 239 → 5,131 J, because 19 of 30 multi-turn tasks overflow the 16K context while thinking.
- **Overthinking on easy refusals:** on `live_irrelevance` items (the correct answer is to call nothing), thinking costs 828 J vs 25 J (33×) for 6/9 vs 8/9 correct.
- **MiniCPM5 with thinking off has the best success per kJ on the M4** (2.69, vs LFM2.5 1.25).
- **PENDING:** thinking-off runs for Granite, Nemotron, Qwen3 and LFM3. LFM2.5 has no off switch.
- Charts: `11_m4_thinking_on_vs_off`, `17a/17b` category heatmaps.

### F7. Task type dominates energy, spanning a 25–80× range (STRONG)
- **M4 J/task, single-turn / BFCL multi-turn / telecom:**
  - LFM2.5: 75 / 1,892 / 925
  - Granite: 222 / 5,209 / 6,006
  - MiniCPM5: 212 / 5,131 / 1,517
- **J/success by source:**
  - Granite: 250 / 12,020 / 20,021
  - LFM2.5: 88 / 3,153 / ∞ (no telecom success)
  - MiniCPM5: 238 / 30,786 / 7,587
- **Energy is concentrated:** the most expensive 10% of tasks use 47–53% of all energy in every run.
- Charts: `05a/05b`, `07a/07b`, `21_m4_energy_concentration`, `13_latency_ecdf`.

### F8. Telecom (τ² solo) separates the models (SUGGESTIVE, n=20)
- Granite passes 6/20 on the M4 and 4/20 on the RTX. MiniCPM5 passes 4 and 3, Nemotron 1/20 on the RTX, LFM2.5 0/20 on both.
- **LFM2.5 failures are protocol failures.** LFM2.5 often puts the device in the correct goal state, then ends with a text reply. τ² solo mode scores any text reply as AGENT_ERROR. That makes these failures a direct target for constrained decoding or a stop-on-tool-call rule.
- Charts: `16_failure_breakdown`; teammate's `results/phase1-rtx-20261027/plots/telecom-strict-versus-environment.png`.

### F9. Failure modes differ by model (SUGGESTIVE)
| Model | Main failure modes |
|---|---|
| MiniCPM5, thinking on | context overflow (20 on M4, 21 on RTX) |
| Nemotron | wrong call (20), overflow (21) |
| LFM2.5 | agent_error (20, all telecom) |
| Granite | wrong final state (27) |

- Chart: `16_failure_breakdown`.

### F10. QAD vs PTQ at the same Q4_0 format (LFM2.5, RTX) (SUGGESTIVE: not significant)
- **Accuracy:** 106 vs 100 passes (+4 points). Paired: 13 tasks pass only with QAD, 7 only with PTQ; exact McNemar p = 0.26.
- **Energy:** QAD uses *more* energy, 1,372 vs 1,236 J/task, because it writes more (1,925 vs 1,715 tokens/task). J/success is about the same (1,941 vs 1,854).
- **Memory:** identical (2.21 GiB).
- **Takeaway:** the vendor's QAD checkpoint buys a small, unproven accuracy gain at zero memory cost, not an energy gain.
- **Pending:** an M4 PTQ twin run.
- Chart: `19_rtx_qad_vs_ptq`.

### F11. Pareto picture (STRONG on the M4; RTX teammate analysis agrees)
- **M4 frontier (accuracy vs J/task):** MiniCPM5 thinking off (cheapest), then LFM2.5 QAD, then Granite (most accurate). MiniCPM5 thinking on is dominated by LFM2.5.
- **RTX:** the four-objective Pareto set (accuracy, energy, memory, latency) is {Granite, LFM2.5 QAD, LFM2.5 PTQ}.
- Charts: `01`, `02`, `08_success_per_kj`, `20_m4_jsuccess_memory_edp`.

### F12. Qwen3-8B (8B dense) on single-turn (RTX, partial run) (SUGGESTIVE)
- 84% single-turn at 977 J/task and 7.10 GiB, vs LFM2.5 QAD at 88% for 273 J and 2.21 GiB.
- The 3× larger model is no more accurate on single-turn and costs 3.6× more energy and 3.2× more memory.
- Chart: `29_single_turn_accuracy_energy`.

### F13. Time per task and throughput (STRONG)
- **M4 median / p90 task time:** LFM2.5 7.5 s / 138 s; Granite 20.2 s / 630 s; MiniCPM5 26.7 s / 464 s; MiniCPM5 thinking off 5.1 s / 49 s.
- **M4 prefill tok/s:** 231–305. Decode tok/s is in F1.
- **RTX aggregate output tok/s:** LFM2.5 421, MiniCPM5 321, Nemotron 263, Granite 234, Qwen3-8B 156.
- Charts: `13_latency_ecdf`, `14_m4_throughput`, `15_rtx_throughput_power`, `20` (energy-delay product).

---

## B. Memory footprint (primary axis)

### F14. Measured footprint = weights + KV cache + ~0.18 GiB runtime, on every model (STRONG)
| Config | Measured | Weights (file) | f16 KV at 16K (computed) | Remainder |
|---|---|---|---|---|
| Granite 4.2 3B, M4 | 3.52 | 2.09 | 1.25 | 0.19 |
| LFM2.5 2.6B, M4 | 1.92 | 1.48 | 0.25 | 0.19 |
| MiniCPM5 2B, M4 | 2.29 | 1.45 | 0.66 | 0.18 |
| Qwen3-8B, RTX | 7.10 | 4.68 | 2.25 | 0.17 |

All values in GiB.
- KV = 2 × (attention layers) × (KV heads) × (head dim) × 16,384 × 2 B. Layer counts come from the GGUF metadata.
- **The model can be predicted from its config to within 0.2 GiB**, which matters for phone deployment planning.
- Chart: `30_footprint_decomposition`.

### F15. Architecture decides the KV share, so hybrids stay small as context grows (STRONG, computed)
- LFM2.5 has attention in only 8 of 30 layers, so its KV cache is 0.25 GiB at 16K. Granite, with 40 attention layers, needs 1.25 GiB.
- At 128K context the computed totals are LFM2.5 3.5 GiB vs Granite 12.1 GiB.
- Nemotron (Mamba-2 hybrid, 4 attention layers) and LFM3 (5 sliding-window + 6 global attention layers) should behave like LFM2.5. PENDING measurement.
- Chart: `31_memory_vs_context`.

### F16. File size understates memory, and mmap hides it (STRONG; earlier study)
- File size understates measured memory by 0.5–1.2 GB.
- Under default mmap loading, `phys_footprint` reads only 0.3–1.0 GB because mapped weights aren't charged to the process. We therefore measure with `--load-mode none` (D-033/D-034).
- Keeping a single copy of the tied embedding saved 0.53 GB on Qwen3.5-4B with byte-identical outputs (D-065).
- Chart: `23_file_vs_footprint`. Sources: `results/2026-10-16_memory_footprint/`, `2026-10-17_mixed_precision_4gb/`.

### F17. Would these fit on a phone? (PROJECTION, not measured)
- Assuming an app gets about 50% of RAM: LFM2.5 (1.9 GiB) and MiniCPM5 (2.3) fit an 8 GB phone, Granite (3.5) and Nemotron (3.3) are borderline, and Qwen3-8B (7.1) needs 16 GB.
- Phone bandwidth is about 77–85 GB/s, vs 120 GB/s on the M4 (LIT).
- Chart: `24_mobile_fit_projection`.

---

## C. Accelerator physics (course angle)

### F18. On the M4, moving a byte costs 10–25× a FLOP (STRONG; calibration, repeatable to 0.4%)
- **Per byte:** DRAM 30.8 pJ/B; whole memory subsystem 68.6 pJ/B; all-in at the system meter about 94 pJ/B.
- **Per FLOP:** 2.72 pJ/FLOP on the GPU rail, about 4.7 all-in.
- **Bandwidth:** measured DRAM read 104.9 GB/s (Apple spec 120 GB/s, LIT).
- **Decode energy split:** GPU 53–63%, memory subsystem 31–35%.
- Chart: `27_m4_pj_per_byte_vs_flop`. Source: `results/2026-10-15_energy_calib_*`.

### F19. Decode is bandwidth-bound: tok/s ≈ bandwidth ÷ bytes per token (STRONG)
- Heat-soaked decode reaches 55–75% of the 104.9 GB/s ÷ weight-bytes ceiling (LFM2.5 75%, Granite 63%, MiniCPM5 55%). The gap comes from throttling, KV reads and kernel overhead.
- **Smaller weights mean faster, cheaper tokens.** This is why 4-bit beats 8-bit on energy: fewer bytes, not faster maths.
- Chart: `28_m4_bandwidth_roofline`.

### F20. GGUF 4-bit is a storage format, not 4-bit compute (LIT + our repro)
- llama.cpp dequantizes Q4_K (4.5 bits/weight) to FP16/FP32 inside the kernel ([PR #1684](https://github.com/ggml-org/llama.cpp/pull/1684)).
- Neither the M4 nor the RTX uses its low-precision tensor hardware under GGUF.
- The Blackwell FP8 and NVFP4 tensor cores are used only by vLLM and TensorRT-LLM checkpoints ([NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference)). The M4 GPU has no FP8/FP4 hardware (LIT).
- **This is the hardware-precision axis for next phase:** which format each accelerator runs natively should decide the quantization (group E in the report).

### F21. Runtime and format matter as much as bit-width (STRONG; paper reproduction on the M4)
- PyTorch MPS with bitsandbytes NF4 costs **+195% to +313%** decode energy vs bf16 (the original paper reports −17% to +4% on GPUs).
- llama.cpp and MLX 8-bit save 32–38%; 4-bit saves 47–61%.
- MLX 4-bit breaks Phi-4-mini (ΔPPL +11.7).
- Chart: `26_repro_runtime_format_energy`. Source: `results/2026-10-17_repro_quant_tradeoffs/`.

### F22. Heat changes the energy: a fanless laptop is more efficient once throttled (STRONG; two campaigns)
- Heat-soaked runs did identical work (same tokens and outcomes, 120 paired tasks) for **11–20% less total energy**; Granite-4.0-H used 25–35% less.
- Throughput fell from 58 to about 40 tok/s while system power fell from 27 to 12.7 W. All of the saving is in GPU energy; DRAM energy per token is unchanged.
- **This is why Phase 1 measures in the heat-soaked steady state (D-079/D-085).**
- Charts: `25_m4_heat_soak`; `results/2026-10-16_ac_campaign_bright0/figs/thermal_paired_ratios.png`, `sustained_soak_timeline.png`.

### F23. Measuring energy correctly on a laptop is a result in itself (CAVEATED; method lessons)
- The two on-chip meters disagree by 0.64–1.35×.
- The SMC meter lags 2.3–3.3 s (we cross-correlate to correct it).
- The display adds about 1 W.
- The idle floor drifted 1.94–2.75 W between nights.
- One unexplained slow-clock window was found and excluded.
- Bytes per token ≠ file size: Gemma's per-layer embeddings would imply an impossible 194 GB/s.
- Sources: DECISIONS §L–N, D-054/055/058/061/062/063.

---

## D. Quantization recipes (earlier, 4-model set)

### F24. Mixed precision at about 4 GB (SUGGESTIVE, n=10 tasks per recipe)
- **Qwen3.5-4B:** the knapsack-filled recipe scored 8/10 at 596 J/success vs vendor 7/10 at 722.
- **LFM2.5:** uniform Q6_K scored 9/10 at 1,053 J vs vendor QAD 7/10 at 651. More bits cost energy.
- **Gemma 4 E2B:** a re-quantized per-layer embedding scored 7/10 at 1,055 J vs vendor 6/10 at 1,230.
- Source: `results/2026-10-17_mixed_precision_4gb/`.

### F25. Earlier personal-files agent suite (SUGGESTIVE)
- Scores: LFM2.5 7/10, Qwen3.5-4B 7/10, Gemma 4 E2B 6/10, Granite-4.0-H-Micro 4/10.
- J/success: LFM2.5 695, Qwen3.5 800, Granite 344, Gemma 1,307.
- 0 malformed tool calls.
- LFM2.5 was the efficient leader there too, on a different task suite and an older roster.
- Source: `results/2026-10-04_scores`, `2026-10-16_ac_campaign_bright0`.

---

## E. Hardware precision support (LIT; drives next-phase quantization choice)
| Accelerator | Bandwidth | Native low-precision math | What runs it |
|---|---|---|---|
| Apple M4 GPU | 120 GB/s unified | FP16/BF16/FP32; no FP8/FP4; INT8 matrix path unverified | llama.cpp, MLX (formats decoded in-kernel) |
| Apple M4 Neural Engine | shared | 38 TOPS; FP16 datapath (secondary source) | Core ML / ExecuTorch |
| RTX PRO 5000 Blackwell | 1,344 GB/s GDDR7, 300 W | FP16/BF16, INT8/FP8, FP6, **FP4/NVFP4** tensor cores | vLLM, TensorRT-LLM (not GGUF) |
| Snapdragon 8 Elite Gen 5 NPU | ~85 GB/s | INT2/4/8/16, FP8, FP16 (snippet) | QNN/Genie, llama.cpp Hexagon (experimental) |
| Apple A19 Pro | 76.8 GB/s, 12 GB | ANE plus GPU "neural accelerators" | Core ML |

Sources are in `docs/report/LITERATURE.md` §2.
- **Implication:** on the M4 and on phones (bandwidth-bound, no FP4 math), choose the **fewest bytes** at acceptable accuracy.
- On Blackwell, FP8/NVFP4 can also cut compute and prefill cost, but only through runtimes that use those tensor cores.

---

## F. Pending slots (fill in if the runs land before the talk)
- LFM3-1.7B QAD Q4_0 on the M4: llama.cpp b11946, thinking on and off.
- Nemotron 3 Nano 4B and Qwen3-8B on the second M4.
- Qwen3-8B on the RTX, full 150 tasks.
- Thinking-off runs for Granite, Nemotron, Qwen3 and LFM3.
- LFM2.5 PTQ Q4_0 on the M4 (the QAD vs PTQ twin).
