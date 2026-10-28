# Background and Q&A guide for presenters

*For teammates who weren't in the day-to-day work. Read part 1 (15 minutes), skim part 3, and keep part 4 open during Q&A. Draft, 2026-10-29.*

Numbers come from `data/metrics.json` and finding IDs (F#) refer to `FINDINGS_CATALOG.md`. When unsure, say "that's in the catalog under F#", or "we haven't measured that; it's in next-phase plan S#".

---

## Part 1. Primer, from the basics

### 1.1 What is an "agentic task"?
- An LLM is given a goal and a set of **tools**: functions it can call, described in a JSON schema.
- It works in a loop: think → emit a tool call → the environment runs it and returns the result → think again. The loop ends when the model gives a final answer.
- **Single-turn (BFCL)**: one user request, and the model must emit the correct call(s) or correctly refuse.
- **Multi-turn (BFCL)**: several user turns over a simulated file system, trading API and similar, checked on the final state.
- **τ² telecom (solo)**: the agent troubleshoots a phone line using both the support-side and device-side tools, checked on the final device state.
- Each task means **many LLM calls**: 3–5 on average, up to dozens on telecom. Each call re-reads a context that keeps growing.

### 1.2 Where the energy goes in an LLM call
- **Prefill** processes the prompt in parallel. It is compute-heavy and fast: 230–300 tok/s on the M4.
- **Decode** generates one token at a time. Every token reads **all the weights** from memory once, so it is **memory-bandwidth-bound**: 30–50 tok/s on the M4.
- Our calibration shows that moving a byte from DRAM costs about 31–94 pJ, vs about 3–5 pJ per arithmetic operation (F18). Fewer bytes per token means faster and cheaper tokens.
- On a device at roughly constant power, **energy ≈ power × time**, and time ≈ tokens ÷ (tokens per second). That is why token count matters so much (F3).

### 1.3 Quantization in one minute
- Weights are trained in 16-bit. **Quantization** stores them in 8 or 4 bits, so a 2.6B model drops from about 5.4 GB to about 1.5 GB.
- **PTQ** (post-training quantization) rounds the trained weights after training. Examples: Q4_K_M, Q8_0, and calibrated variants such as AWQ/GPTQ.
- **QAT/QAD** (quantization-aware training or distillation) is done **by the vendor**: they train the model so it survives 4-bit. LFM2.5 ships a QAD Q4_0 file. **We never train anything**; we only use vendor files.
- **GGUF** is llama.cpp's file format.
  - Q4_K_M ≈ 4.5–4.8 bits/weight using block scales.
  - Q4_0 is a simpler 4-bit format with one scale per 32 weights.
- **Important:** llama.cpp *decodes* 4-bit weights back to 16/32-bit inside the GPU kernel and computes there (F20). 4-bit saves **bytes moved**, not arithmetic. Native FP4/FP8 math exists on Blackwell tensor cores, but only runtimes like vLLM/TensorRT-LLM use it.

### 1.4 Memory: what takes space
- **Weights**: about the GGUF file size.
- **KV cache**: for every attention layer, the keys and values of every token in the context. It grows linearly with context: KV = 2 × attention layers × KV heads × head dim × context × 2 bytes. At 16K context that is Granite 1.25 GiB, MiniCPM5 0.66 GiB, LFM2.5 0.25 GiB.
- **Runtime buffers**: about 0.18 GiB in all our M4 runs.
- **Measured footprint ≈ weights + KV + 0.18 GiB**, accurate to within 0.02 GiB (F14).
- **Hybrid architectures** (LFM2.5: 22 convolution blocks + 8 attention layers; Nemotron: Mamba-2 + 4 attention layers) keep only a tiny fixed-size state in the non-attention layers. So their memory barely grows with context (F15).

### 1.5 "Thinking" models
- They write a hidden chain of reasoning before answering. That reasoning is real tokens: real time, real energy, real context space.
- In our runs it is 87–96% of all generated tokens (F5).
- Some models can switch it off (`enable_thinking=false`). LFM2.5 cannot.

### 1.6 Our two machines
- **MacBook Air M4.**
  - 16 GB unified memory shared by CPU, GPU and Neural Engine.
  - No fan, so it heats up and lowers its clock (throttles).
  - We measure after it reaches a steady hot state, because that is how it behaves in sustained use, and heat changes energy by 11–20% (F22).
- **RTX PRO 5000 Blackwell.**
  - A 300 W workstation GPU with separate GDDR7 memory (1.3 TB/s).
  - It is our "desktop reference", not an edge device.
  - It ran at its 300 W cap for every model.

### 1.7 How energy is measured
- **M4**: the SMC "PSTR" sensor, which reads whole-system power (SoC + DRAM) about once per second.
  - It lags real activity by 2–3 s, so we shift it by cross-correlation with Apple's faster IOReport energy counters.
  - We subtract the idle power ("floor") so that only the work done by the model is counted.
- **RTX**: NVIDIA's NVML cumulative energy counter for the GPU board, read at the start and end of each task.
- **The two cover different hardware, so never compare joules between devices.** Compare rankings, not numbers.

---

## Part 2. Glossary

| Term | Meaning |
|---|---|
| BFCL v4 | Berkeley Function-Calling Leaderboard v4, a tool-calling benchmark |
| τ² (tau2)-bench | Sierra's multi-turn agent benchmark; we use the telecom domain in solo mode |
| subset_150 | Our fixed 150-task sample (100 single / 30 multi / 20 telecom), chosen by seed before any results |
| J/task | Average energy per task, whether it succeeded or failed |
| J/success | Total energy ÷ tasks passed; the headline efficiency metric |
| Success per kJ | 1000 ÷ J/success |
| EDP | Energy-delay product, J × s; penalises configs that are both slow and power-hungry |
| Wilson CI | Confidence interval for a pass rate; honest at small n |
| McNemar test | Paired test: same tasks, two configs, looks only at tasks where they disagree |
| Footprint (`phys_footprint`) | macOS kernel's physical memory charged to a process; we take its lifetime maximum |
| KV cache | Stored keys/values for attention; grows with context |
| GQA | Grouped-query attention: fewer KV heads than query heads, which shrinks the KV cache |
| Hybrid (conv / Mamba) | Model with only some attention layers; the others use convolution or a state-space recurrence with fixed-size state |
| Q4_K_M / Q4_0 / Q8_0 | llama.cpp quantization formats, roughly 4.5 / 4.5 / 8.5 bits per weight |
| QAD / QAT / PTQ | Vendor quantization-aware distillation / training vs post-training quantization |
| NVFP4 / MXFP4 / FP8 | Hardware floating-point 4/8-bit formats (Blackwell tensor cores; MLX can store them) |
| Prefill / decode | Prompt processing / token-by-token generation |
| TTFT | Time to first token |
| Heat soak | Running a load until temperature and throughput stop changing, before measuring |
| PSTR | Apple SMC key for system power |
| IOReport | Apple's per-rail energy counters (GPU, DRAM, …) |
| NVML | NVIDIA Management Library, which exposes the GPU energy counter |
| DSpark / MTP | Liquid's small draft models / multi-token-prediction heads for speculative decoding |
| Speculative decoding | A cheap draft proposes several tokens and the big model verifies them in one pass; output is identical under greedy decoding |
| Constrained decoding | The decoder can only emit tokens matching a grammar or JSON schema |
| AGENT_ERROR | τ² failure: in solo mode, the agent replied with text instead of a tool call |
| context_overflow | Task needed more than 16K tokens; counted as a failure |

---

## Part 3. Why we made each design choice (with DECISIONS IDs)

| Choice | Why | ID |
|---|---|---|
| Energy per *successful task*, not per token | Users pay per task. A cheap token is useless if a model needs 3× more of them or fails | D-075 |
| Measured peak footprint, not file size | The KV cache and buffers add 0.4–2.4 GiB; mmap hides weights unless you disable it | D-033, D-034 |
| Same GGUF on both devices | Separates hardware effects from model effects | D-077/078 |
| llama.cpp | Runs every roster model on Mac, CUDA and Android; our repro showed PyTorch-MPS NF4 is 2–4× worse | D-076, repro |
| 4-bit vendor files | The realistic edge deployment; vendor QAD where it exists | D-076, D-086 |
| BFCL + τ² telecom solo | Official deterministic checkers; no LLM judge; no LLM user simulator (airline/retail need one, so they are excluded) | D-069–071 |
| 16K context | The telecom system prompt alone is 9.5K tokens, and BFCL multi-turn prompts reach 7.5K | D-073 |
| Greedy decoding | Deterministic; repeat runs give the same tokens | D-085 |
| No output cap, no grammar | Measures out-of-the-box behaviour; caps and grammar are ablations | D-085 |
| Heat soak, no cooldown | Sustained use is the realistic state; heat lowers energy 11–20% | D-079, D-085 |
| subset_150, thinking on, Q4 only | Time: one Granite run takes 8.2 h on the M4. The subset was frozen before any results | D-086 |
| Brightness 0, unattended, AC at 100% | The display adds about 1 W; charging adds power | D-061, D-068 |
| Idle-floor subtraction | Counts the model's work, not macOS background power | D-054, D-058 |
| Gold answers never shown to the model; tuning only on dev sets | Fair evaluation | D-072, D-074 |

---

## Part 4. Anticipated questions with answers

### About the goal and novelty
1. **Why not just use tokens/s or J/token?**
   - Models differ by up to 11× in tokens per task: MiniCPM5 thinking on writes 3,979 tokens vs 357 with thinking off.
   - MiniCPM5 has the *cheapest* token on the M4 (0.28 J), yet costs 2.5× more per task than LFM2.5 (F4).
2. **Hasn't someone measured LLM energy already?**
   - Yes, per token or per response on datacenter GPUs (ML.ENERGY, MELODI).
   - "Energy per successful goal" (2026) is the closest, but it uses toy math tasks on servers.
   - We do real tool-use benchmarks, measured memory, a heat-soaked laptop, and two accelerators (`LITERATURE.md` §1).
3. **Why these five models?** Architecture diversity at 2–8B, all open weights, all running in llama.cpp:
   - dense: Granite, MiniCPM5, Qwen3;
   - conv hybrid: LFM2.5;
   - Mamba hybrid: Nemotron.
   - LFM2.5 is the only one with both a vendor QAD file and a PTQ twin in the same format.
4. **Why no GPT-4 / Llama?** The goal is open weights on edge hardware, and the models have to fit in a few GB. Llama 3.2 is a 2024 generation and was dropped in Phase 0.
5. **Is this about Liquid AI specifically?** No. LFM2.5 won on the data. The general claim is architectural: few attention layers give a small KV cache, and a less verbose model writes fewer tokens.

### About the results
6. **Which model is "best"?**
   - Depends on the constraint (F11):
     - highest accuracy: Granite (72%), at 3.6× LFM2.5's energy;
     - best energy and memory at similar accuracy: LFM2.5;
     - cheapest: MiniCPM5 with thinking off, if 51% accuracy is acceptable.
   - We present a Pareto frontier, not a winner.
7. **Are the accuracy differences real?**
   - Not among the three thinking-on models: their CIs overlap, n=150.
   - The thinking on/off difference is real (McNemar p = 0.0002).
   - The energy differences are large (3–7×) and consistent on both devices.
8. **Why is LFM2.5 so efficient?** Three reasons that multiply:
   - it writes about half the tokens (1,766 vs 3,600–4,000 per task);
   - its tokens are cheap, since it reads 1.6 GB of weights per token vs 2.2 GB for Granite;
   - it has the fastest decode (49.8 tok/s).
   - Its memory is small because only 8 of 30 layers keep a KV cache.
9. **Why does Granite cost so much?**
   - It is the slowest decoder (29.5 tok/s, 40 attention layers, 2.24 GB of weights).
   - It writes long reasoning, and it persists on long telecom tasks (6–25 min each), which is also why it solves them.
10. **Why did LFM2.5 score 0 on telecom?**
    - τ² solo mode requires every turn to be a tool call; a plain text reply ends the task as AGENT_ERROR.
    - LFM2.5 often fixes the device and then writes a text message. It is a protocol mismatch, not inability.
    - Constrained decoding or forcing a tool call is the fix we plan to test (S2).
11. **Why do power numbers look the same for all models?**
    - At batch 1 the GPU and memory system are saturated the same way whichever model runs. The M4 settles at about 12–14 W, and the RTX hits its 300 W cap.
    - So energy differences come from time, not watts (F3).
12. **The RTX uses 2–3× more joules per task than the M4. Is the Mac better?**
    - Can't say from our data. The boundaries differ (Mac: SoC+DRAM above idle; RTX: GPU board raw, no CPU).
    - The RTX also finishes tasks 10–13× faster (mean task time). We compare rankings across devices, never joules.
13. **How reproducible is this?**
    - Greedy decoding gives identical tokens on rerun.
    - Same file on two different accelerators: 91–94% of tasks get the same outcome.
    - Calibration constants repeat to within 0.4%; decode energy per token to within ±3.4%.
    - One pass per config so far; ≥3 are planned.
14. **What does "thinking costs 7.2×" mean in practice?** On the M4 at about 12 W:
    - MiniCPM5 averages 128 s per task with thinking on vs 21 s with it off;
    - 1,370 J vs 191 J above the idle floor.
15. **Why did MiniCPM5 overflow the context?** With thinking on, its multi-turn conversations accumulate reasoning plus tool outputs past 16K tokens (19 of 30 multi-turn tasks). We count that as a failure instead of truncating.
16. **What about Qwen3-8B?**
    - The RTX run is incomplete (108/150). On the complete single-turn block it scored 84% at 977 J/task and 7.1 GiB.
    - LFM2.5 scored 88% at 273 J and 2.2 GiB.
    - The second-M4 runs are pending.
17. **Why is J/token higher for MiniCPM5 with thinking off?** Each task still prefills a 20K-token prompt, and that prefill energy is spread over only 357 output tokens.
18. **Is QAD better than PTQ?**
    - +4 points (106 vs 100), but p = 0.26, so not proven.
    - It uses 11% *more* energy per task because it writes more. Memory is identical (F10).
19. **What fraction of energy is wasted on failed tasks?**
    - Failed long trajectories dominate. The top 10% of tasks use about half of all energy (F7).
    - Per-run split of energy spent on failed tasks: derive it from `tasks.csv` if asked; we haven't headlined it.

### About method
20. **How do you know the energy numbers are right?**
    - Calibration micro-kernels give physically sensible pJ/byte and pJ/FLOP that repeat to within 0.4%.
    - Two independent meters are cross-checked (they disagree 0.64–1.35×, which is why we chose the whole-system one).
    - We correct the lag, subtract the idle floor and control brightness.
    - External wall-meter validation is still open (limitation).
21. **Why subtract idle power?** It removes macOS background activity and the display, so only the model's work is counted. Raw numbers are also logged (`e_task_raw_j`).
22. **Why heat-soak instead of cooling down between runs?**
    - Fanless laptops in real use are hot.
    - A cool start gives non-stationary measurements: early tasks run fast, then the device throttles.
    - We found hot runs 11–20% cheaper for identical outputs, so mixing states would bias the comparison.
23. **Why 16K context?** The τ² telecom system prompt alone is about 9.5K tokens, and BFCL multi-turn reaches 7.5K before tool outputs. 8K would overflow everything.
24. **Why greedy decoding?** It makes runs deterministic and comparable. Some vendors recommend sampling for thinking models, which is a possible ablation.
25. **Why a 150-task subset?**
    - Time: Granite took 8.2 h for 150 tasks on the M4.
    - The subset was drawn by fixed seed, keeping category proportions, *before* any results.
26. **Is n=150 enough?** For energy differences of 3×, yes. For accuracy differences of a few points, no; we say so, and the plan is the full 400 tasks with repeats.
27. **Do you use the Neural Engine?** No. llama.cpp uses the Metal GPU. The ANE is reachable through Core ML/ExecuTorch, which is next phase.
28. **Why llama.cpp and not MLX?** The same code and the same file run on both the M4 and the RTX (and Android). MLX is Apple-only. Our repro shows MLX and llama.cpp have similar energy at 4/8-bit.
29. **How is memory measured on the Mac?** With the kernel's lifetime-max `phys_footprint`, after disabling mmap. Otherwise weights don't show up; mmap'd LFM2.5 read 0.43 GB instead of 2.1 GB.

### About accelerators and quantization (course questions)
30. **Why doesn't 4-bit use the RTX's FP4 tensor cores?** GGUF kernels decode 4-bit weights to FP16/FP32 before computing. Native NVFP4 needs NVFP4 checkpoints and vLLM or TensorRT-LLM. That is next-phase study S6.
31. **Then why is 4-bit faster at all?** Decode is limited by memory bandwidth. Half the bytes means close to twice the tokens per second, with fewer joules spent moving data (F18, F19).
32. **What limits tok/s on the M4?**
    - The bandwidth ceiling is 104.9 GB/s ÷ weight bytes.
    - We reach 55–75% of that ceiling while heat-soaked; KV reads, kernel overhead and throttling take the rest (F19).
33. **Would Q8 be more accurate?** Probably slightly, but at about 1.8× the bytes per token, so slower and more energy per token. Q8 runs were planned and dropped for time (D-089).
34. **What about phones?**
    - Not measured. From measured footprints, LFM2.5 (1.9 GiB) and MiniCPM5 (2.3 GiB) would fit an 8 GB phone with room to spare; Qwen3-8B would not (F17, a projection).
    - Phone bandwidth is about 77–85 GB/s, so expect roughly 2/3 of M4 decode speed. That is our arithmetic, not a measurement.
35. **What's the hardware takeaway for chip designers?**
    - For edge agents, memory bandwidth and the energy per byte moved dominate.
    - Architectures that shrink the KV cache and models that write fewer tokens matter more than peak TOPS.

### About next steps
36. **What is your proposed approach?** Training-free levers on top of the Pareto models (report §5):
    - thinking budget, constrained tool calls, KV quantization;
    - speculative decoding with official drafters;
    - a small→big cascade;
    - multi-agent batching.
37. **How will you know a lever works?** Paired runs on the same tasks: a J/success reduction with McNemar p > 0.05 for accuracy (no significant loss), using the full 400 tasks and repeats.
38. **Does speculative decoding save energy or just time?**
    - Unknown on 4-bit edge models. Vendors measured speed at FP16 only (2.27× on an M4 Max for LFM2.5).
    - Drafting adds compute but cuts weight reads per accepted token. That is our S4.
39. **What about running several agents at once?** Batching amortises each weight read over N sequences, so J/task should fall with N until KV memory or compute binds. That is plan S8, and the main future-work item for a multi-tasking personal assistant.
40. **What would change your conclusions?**
    - A thinking budget that keeps Granite's accuracy at LFM-like token counts.
    - Constrained decoding that fixes LFM2.5's telecom failures.
    - Phone measurements that reorder the models.
    - LFM3 or Nemotron landing on the frontier.

---

## Part 5. What we can NOT claim
- That any model is "most accurate" among Granite, LFM2.5 and MiniCPM5 (thinking on). The CIs overlap.
- Anything about the Mac vs the RTX in joules. Different boundaries.
- Phone results. Projections only.
- That QAD beats PTQ. p = 0.26.
- That results generalise to other task domains (airline/retail τ², GUI agents), other runtimes (vLLM, MLX), or batch > 1.
- Anything about Q8, BF16 or FP8 on these tasks. Not run in Phase 1.
- Nemotron and Qwen3-8B on the M4, or LFM3 anywhere. Pending.
- That energy numbers are wall-plug accurate. Software probes, no external meter yet.
- That vendor-reported leaderboard numbers match ours. Different protocols.

## Part 6. Two-minute verbal summary (for anyone opening Q&A)
> We measured how much energy and memory small open-weight models need to finish real tool-using tasks: BFCL and τ² telecom, scored by the official checkers. We ran on a fanless MacBook Air M4 and, as a reference, an RTX Blackwell GPU. Accuracy came out statistically tied around 65–72%, but energy per task differed 3–4×. The Liquid LFM2.5 hybrid, with only 8 attention layers, used the least energy and memory on both machines. Power was flat across models, so energy is really "how many tokens × how fast". Reasoning tokens are about 90% of output, and turning thinking off cuts energy 7× for 14 points of accuracy. Next we test training-free levers to cut energy per success without losing accuracy: thinking budgets, constrained tool calls, KV quantization, speculative decoding and batching. We also extend to phones and LFM3.
