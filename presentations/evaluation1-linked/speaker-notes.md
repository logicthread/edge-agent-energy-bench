# Evaluation 1 — speaker notes

15 slides / 10 minutes; conclusion on the last page.

## 01. Energy per successful agentic task

25 seconds.

We study the energy and memory needed to complete useful tool-using tasks. The primary device is a fanless M4 laptop; RTX is a desktop reference. Our contribution combines real task checks, resource measurements and hardware-aware deployment choices. Today: completed vendor-Q4 baselines, what drives cost, and a controlled plan to improve energy per success. The emphasis follows the four linked team documents, not just the earlier RTX-only presentation.

Sources: D1 catalog; D2 report §§1–4. Nine settings = four M4 + five RTX; Qwen partial excluded. https://docs.google.com/document/d/11t9Ai2VkbXcfCjNNIYzBhWW7KlPUKTPwD33CeLVrjbE/edit?usp=sharing

## 02. Optimize the completed task—not just the next token.

45 seconds.

A simulated user asks to restore cellular internet connectivity, not to generate a thousand tokens. No real device or network is operated. A model that emits cheap tokens may need many more of them or fail. Our primary metric is total energy across all tasks divided by the number passed; failed-task energy stays in the total. Accuracy, latency and actual memory constrain the optimization. Prior energy work such as ML.ENERGY studies inference cost, while BFCL and tau2 provide tool-use evaluation. We combine these dimensions on a sustained laptop workload and a desktop reference. We do not claim to invent joules per success or a new quantization algorithm.

Sources: D2 §§1.1–1.3; https://arxiv.org/abs/2505.06371 ; https://gorilla.cs.berkeley.edu/leaderboard.html ; https://arxiv.org/abs/2506.07982

## 03. A realistic published-Q4 baseline, already measured.

45 seconds.

Baseline means a published Q4 GGUF checkpoint with the shared chat template and an unconstrained, thinking-on inference policy, under our controlled runtime settings. We do not claim it is each vendor’s proven best format. All configurations use the same 100 BFCL single-turn, 30 BFCL multi-turn and 20 tau2 telecom solo tasks. In solo mode, tools and simulators execute locally without an LLM user simulator. Four M4 settings and five RTX settings completed all 150 tasks; MiniCPM thinking-off and LFM PTQ are ablations. Qwen has only 108 attempts and is excluded from complete-config frontiers. Batch one, greedy decoding, 16K context and f16 KV are fixed. No BF16/Q8 acquisition on this current task protocol is claimed complete.

Sources: D2 §2; local raw sources results/2026-10-27_phase1_m4/tasks.csv and results/phase1-rtx-20261027/configuration-summary.csv. RTX 48 GB confirmed by campaign preflight, replacing the draft’s unknown 48/72 GB SKU.

## 04. Define the boundary before comparing the joules.

40 seconds.

PSTR is a system-power signal that can include display and SSD; it is not a pure SoC+DRAM rail. The M4 probe is lag-corrected SMC PSTR, with its own measured idle floor removed, and the laptop is heat-soaked for sustained use. Earlier calibration found sensor lag and thermal drift, so controls matter. RTX uses a cumulative GPU-board counter; the headline is the validated first-task-to-last-task sequence total divided by 150. It includes gaps and GPU idle during CPU tool work, excludes CPU and warmup energy, and has no idle subtraction. M4 memory is lifetime-max process physical footprint; RTX memory is sampled GPU-process usage after load. External power-meter validation remains open. The MiniCPM M4 session caveat and RTX transfer overlaps stay visible in the relevant notes. Memory is a configuration peak; repeated running-maximum samples are not an independent task-memory distribution.

Sources: D2 §8; raw measurement sources in the project. Software probes only; no external-meter validation yet. The process scopes are not wall-plug energy.

## 05. Five models, three architecture families.

65 seconds.

All five models here have current-phase task records. MiniCPM5-2B is a dense Llama-style decoder: 42 attention/feed-forward blocks, 16 query heads and 2 KV heads, head dimension 128. Granite 4.2 3B is a dense decoder with 40 attention/feed-forward blocks, 40 query and 8 KV heads, head dimension 64; it is not the earlier Granite 4.0-H Mamba architecture. Qwen3-8B is a dense decoder with 36 attention/feed-forward blocks, 32 query and 8 KV heads, head dimension 128. LFM2.5-2.6B interleaves 22 double-gated short-convolution blocks and 8 attention blocks, with 32 query and 8 KV heads, dimension 64. Its published PTQ and QAD variants share this topology. Nemotron 3 Nano 4B is the Mamba-2 hybrid checkpoint, with 42 mixer stages: 21 Mamba-2, 4 attention and 17 standalone MLP stages. These counts are derived from its pinned hybrid_override_pattern and the official implementation's M / * / - mapping. The attention stages have 40 query heads, 8 KV heads and head dimension 128. Its stage count is not directly comparable to a full Transformer block count, which includes attention and a feed-forward sublayer. GQA means grouped-query attention: multiple query heads share a smaller set of key/value heads. Attention KV at 16K uses 2 × attention layers × KV heads × head dimension × 16384 × 2 bytes. It excludes recurrent/convolution state, weights and runtime buffers, so the two hybrids' 0.25 GiB values are not total-state memory. This is metadata-derived architecture, not a new runtime performance result. Qwen has 108 attempts (including the cutoff record), completes the 100-task single-turn portion, and stays outside the complete 150-task comparison.

Sources: M1: MiniCPM5-2B — https://huggingface.co/openbmb/MiniCPM5-2B/blob/f97400052a43d642bbc6e9975e2397e3ae6a6b52/config.json; pinned snapshot sources/model-architecture/minicpm5-2b/config.json (SHA-256 59613157e5357d62bcb121e04cb90f2170b43d789b142380c12c3d4277d95180).

Sources: M2: LFM2.5-2.6B — https://huggingface.co/LiquidAI/LFM2.5-2.6B/blob/b212e75975bbda9676a94d3cb7b2ca25b65fed48/config.json; pinned snapshot sources/model-architecture/lfm25-26b/config.json (SHA-256 480f63fa8e1efa534ae8b92774b3b53b8d6812d62a726e9ecfc866933662f273).

Sources: M3: Granite 4.2 3B — https://huggingface.co/ibm-granite/granite-4.2-3b/blob/4e9c275e232f10211ec88644d106a1f6a1b60e06/config.json; pinned snapshot sources/model-architecture/granite42-3b/config.json (SHA-256 e4f44b9c6924a283f1d1d36057a89f1a04404bf1561fc2c0b64cf98180e72915).

Sources: M4: Nemotron 3 Nano 4B — https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f/config.json; pinned snapshot sources/model-architecture/nemotron3-nano-4b/config.json (SHA-256 fde9241f66cd414458df444a80eb535f53aef2b4b240a91f092e651fa6f27219).

Sources: Nemotron block-symbol mapping: https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f/modeling_nemotron_h.py

Sources: M5: Qwen3-8B — https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json; pinned snapshot sources/model-architecture/qwen3-8b/config.json (SHA-256 f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30).

## 06. The same useful tradeoff appears on both devices.

60 seconds.

Read these panels separately. On M4, LFM QAD achieves 68.7 percent at 552 J/task versus Granite 72 percent at 1991 J/task, a 3.6-fold cost difference. On RTX, LFM QAD achieves 70.7 percent at 1372 J/task versus Granite 71.3 percent at 4369 J/task, a 3.2-fold difference. The cheapest settings are M4 MiniCPM thinking-off and RTX LFM PTQ; hence we do not call QAD universally cheapest. These are observed frontiers from one acquisition per setting. Wilson intervals overlap, but that does not prove equivalence. No cross-device energy ratio is calculated, and energy error bars require future independent repeats.

Sources: Distributions are equal-task average/median/p90. RTX LFM QAD energy: 147 valid task windows; Granite: 150. These exclude inter-task gaps and differ from the complete-sequence mean on the x-axis. M4 n=150. Linear-interpolated p90 is workload spread, not an uncertainty interval. Cross-device agreement: Granite 137/150, LFM QAD 141/150, MiniCPM 138/150; exact paired tests do not establish equivalence.

Sources: D1 F1–F2/F11; primary RTX values use validated sequence_energy, not the report branch’s available-case means. M4 primary values recomputed from 600 in_subset rows. https://docs.google.com/document/d/10nwy946ROw9srWaLKQCwGfziU9msv7cj0ngUmqfssq8/edit?usp=sharing

Sources: Task distributions (average / median / p90; includes failures):
M4 Granite, energy: 1990.65 / 241.55 / 6270.78 (n=150).
M4 Granite, latency: 195.69 / 20.20 / 630.39 (n=150).
M4 LFM QAD, energy: 551.60 / 90.10 / 1657.59 (n=150).
M4 LFM QAD, latency: 45.63 / 7.49 / 138.20 (n=150).
M4 MiniCPM, energy: 1369.63 / 223.32 / 5054.27 (n=150).
M4 MiniCPM, latency: 127.98 / 26.72 / 464.34 (n=150).
M4 MiniCPM off, energy: 191.09 / 46.42 / 455.95 (n=150).
M4 MiniCPM off, latency: 20.77 / 5.10 / 49.38 (n=150).
RTX Granite, energy: 4367.22 / 583.01 / 15000.10 (n=150).
RTX Granite, latency: 14.59 / 1.92 / 50.09 (n=150).
RTX MiniCPM, energy: 3646.15 / 770.39 / 14637.42 (n=146).
RTX MiniCPM, latency: 12.01 / 2.71 / 48.77 (n=150).
RTX LFM QAD, energy: 1396.33 / 207.93 / 4250.04 (n=147).
RTX LFM QAD, latency: 4.58 / 0.67 / 14.09 (n=150).
RTX LFM PTQ, energy: 1258.34 / 210.38 / 3658.97 (n=147).
RTX LFM PTQ, latency: 4.13 / 0.71 / 12.13 (n=150).
RTX Nemotron, energy: 2336.41 / 262.38 / 6629.49 (n=150).
RTX Nemotron, latency: 8.03 / 0.91 / 22.63 (n=150).

## 07. KV cache makes architecture a deployment decision.

40 seconds.

The weight file alone is not the operating footprint. On M4, LFM QAD uses 1.92 GiB, MiniCPM 2.29 and Granite 3.52. For these architectures, the f16 attention KV component is computed as two times attention layers times KV heads times head dimension times context times two bytes. LFM has eight attention layers and 0.25 GiB KV at 16K; Granite has forty and 1.25 GiB. The gray remainder is observed total minus approximate weights and computed KV, not a separately measured universal 0.18 GiB constant. This supports testing KV precision and context budgets; it does not establish phone fit or validate long-context projections.

Sources: D1 F14, D2 §3, branch metrics.json footprint_decomposition. The remainder is approximately 0.18–0.19 GiB in these M4 observations.

## 08. Reasoning accounts for 87–96% of generated tokens.

45 seconds.

This chart uses actual server-reported reasoning and completion totals. LFM produces about 1766 tokens per task; Granite 3635; MiniCPM 3979. Reasoning accounts for 87 to 96 percent of those tokens. Raw task-power mean/median/p90, in W: LFM QAD 14.10/13.94/14.50; Granite 13.30/13.75/13.95; MiniCPM on 12.29/11.47/14.16. These are distributions of per-task mean power, not instantaneous power percentiles. Decode speed also differs. This motivates reducing unnecessary reasoning and repeated work. Energy equals power integrated over time, but the full task also includes prefill and tool execution. Do not multiply the mean token count by a median J/token value and call it an exact decomposition; that was a misleading shortcut in the draft.

Sources: Output-token chart includes mean, median and p90 over 150 tasks per configuration. Decode summaries are across per-task median rates, not a pooled per-token speed distribution. Reasoning share is sum(reasoning tokens)/sum(output tokens). The tail point uses the top 15 of 150 task energies and includes failures; it does not imply expensive tasks are necessarily unsuccessful.

Sources: D1 F3–F5. Correlation is descriptive; model architecture was not isolated experimentally. Raw power and above-idle energy are distinct quantities.

Sources: Task distributions (average / median / p90; includes failures):
M4 Granite, output: 3634.66 / 511.00 / 12221.40 (n=150).
M4 Granite, reasoning: 3235.56 / 450.50 / 11140.70 (n=150).
M4 Granite, decode_task_median: 27.37 / 29.48 / 31.36 (n=150).
M4 Granite, power_task_mean: 13.30 / 13.75 / 13.95 (n=150).
M4 LFM QAD, output: 1765.83 / 287.50 / 5678.20 (n=150).
M4 LFM QAD, reasoning: 1532.39 / 235.50 / 4734.70 (n=150).
M4 LFM QAD, decode_task_median: 50.04 / 49.80 / 54.15 (n=150).
M4 LFM QAD, power_task_mean: 14.10 / 13.94 / 14.50 (n=150).
M4 MiniCPM, output: 3979.13 / 911.00 / 15375.30 (n=150).
M4 MiniCPM, reasoning: 3834.77 / 846.50 / 15009.40 (n=150).
M4 MiniCPM, decode_task_median: 36.84 / 36.83 / 39.43 (n=150).
M4 MiniCPM, power_task_mean: 12.29 / 11.47 / 14.16 (n=150).
M4 MiniCPM off, output: 357.32 / 135.50 / 643.00 (n=150).
M4 MiniCPM off, reasoning: 0.00 / 0.00 / 0.00 (n=150).
M4 MiniCPM off, decode_task_median: 42.13 / 41.27 / 51.30 (n=150).
M4 MiniCPM off, power_task_mean: 11.84 / 11.80 / 12.52 (n=150).

## 09. Thinking improves success, but costs 7.2× the energy.

40 seconds.

Thinking-on improves task success from 77 to 98 out of 150, or 14 percentage points. But energy per task rises from 191 to 1370 J, and energy per success rises from 372 to 2096 J. The paired outcome difference is substantial in this sample. It is not a clean controlled energy acquisition: the thinking-on rows span sessions, including charging from 43 percent for the final 46 tasks, while thinking-off was extracted from the earlier full-400 protocol. We therefore treat the energy ratio as an observed pilot and repeat under matched conditions. This is the evidence for studying intermediate thinking budgets, not a recommendation to turn reasoning off everywhere.

Sources: D1 F6; D2 §8; D3 Q14–15. Thinking-budget study changes one inference lever while keeping weights fixed.

Sources: Task distributions (average / median / p90; includes failures):
M4 MiniCPM, energy: 1369.63 / 223.32 / 5054.27 (n=150).
M4 MiniCPM, latency: 127.98 / 26.72 / 464.34 (n=150).
M4 MiniCPM off, energy: 191.09 / 46.42 / 455.95 (n=150).
M4 MiniCPM off, latency: 20.77 / 5.10 / 49.38 (n=150).

## 10. Use the measured frontier, then reduce wasted work.

55 seconds.

The adapter detects hardware and measurement capabilities, configures a runnable checkpoint/runtime pair, evaluates each candidate and returns feasible Pareto options. Detection, shared tasks, collectors and reports already exist. Validated automatic selection for the current roster is proposed work, not a completed deliverable. We then target three causes identified in the baseline: excess reasoning, protocol failures and context-memory growth. Tune policies only on development tasks; freeze them before evaluation. Quantization remains a configuration choice and the same-model bit-width study is still needed. We are not reintroducing layer-wise mixed quantization into this campaign.

Sources: Telecom diagnostic: LFM PTQ and QAD each achieved zero official successes on 20 RTX tasks. ENV-only replay reached goals in 15/20 and 14/20, respectively, after bypassing the termination gate and omitting ACTION/COMMUNICATE checks. It is not official success. A grammar constrains structure, not semantic correctness or tool choice. All experimental comparisons are planned; see the combined roadmap for settings and extensions. Published QAD is a separate artifact comparison, not same-data training. LFM has no thinking-off switch.

Sources: D2 §§5.1–5.3; hardware_adapter.py + Phase 1 collection/reporting. Source s1 supports test-time budget control, not a guaranteed energy saving here: https://arxiv.org/abs/2501.19393

## 11. Choose feasible quality first, then minimize J/success.

35 seconds.

This combines the full baseline table with the energy-per-success decision. First apply a quality floor, latency cap and memory budget; then rank feasible settings by J/success. MiniCPM off is cheapest on M4 but only 51.3% accurate. RTX PTQ has the lowest J/success but lower observed accuracy than QAD/Granite. Budget J/task and J/success use the complete M4 task-energy sum or validated RTX sequence counter. The task-J triplet is a different per-task-window distribution on RTX: missing/invalid windows are excluded and never imputed. The RTX sequence includes inter-task gaps, explaining differences from task means. Quantiles are over tasks including failures, not acquisitions. All results are single or assembled acquisitions. Peak memory is a configuration statistic, so no fabricated task-memory mean/median/p90 is shown.

Sources: Recomputed distributions: data/task-distributions.csv; complete budgets: data/m4-summary.csv and data/rtx-summary.csv. P90 uses linear interpolation. Aggregate success rate and J/success are not per-task continuous distributions.

Sources: Task distributions (average / median / p90; includes failures):
M4 Granite, energy: 1990.65 / 241.55 / 6270.78 (n=150).
M4 Granite, latency: 195.69 / 20.20 / 630.39 (n=150).
M4 Granite, output: 3634.66 / 511.00 / 12221.40 (n=150).
M4 LFM QAD, energy: 551.60 / 90.10 / 1657.59 (n=150).
M4 LFM QAD, latency: 45.63 / 7.49 / 138.20 (n=150).
M4 LFM QAD, output: 1765.83 / 287.50 / 5678.20 (n=150).
M4 MiniCPM, energy: 1369.63 / 223.32 / 5054.27 (n=150).
M4 MiniCPM, latency: 127.98 / 26.72 / 464.34 (n=150).
M4 MiniCPM, output: 3979.13 / 911.00 / 15375.30 (n=150).
M4 MiniCPM off, energy: 191.09 / 46.42 / 455.95 (n=150).
M4 MiniCPM off, latency: 20.77 / 5.10 / 49.38 (n=150).
M4 MiniCPM off, output: 357.32 / 135.50 / 643.00 (n=150).
RTX Granite, energy: 4367.22 / 583.01 / 15000.10 (n=150).
RTX Granite, latency: 14.59 / 1.92 / 50.09 (n=150).
RTX Granite, output: 3403.87 / 510.50 / 11590.50 (n=150).
RTX MiniCPM, energy: 3646.15 / 770.39 / 14637.42 (n=146).
RTX MiniCPM, latency: 12.01 / 2.71 / 48.77 (n=150).
RTX MiniCPM, output: 3846.96 / 1030.00 / 15606.40 (n=150).
RTX LFM QAD, energy: 1396.33 / 207.93 / 4250.04 (n=147).
RTX LFM QAD, latency: 4.58 / 0.67 / 14.09 (n=150).
RTX LFM QAD, output: 1925.47 / 294.50 / 6064.30 (n=150).
RTX LFM PTQ, energy: 1258.34 / 210.38 / 3658.97 (n=147).
RTX LFM PTQ, latency: 4.13 / 0.71 / 12.13 (n=150).
RTX LFM PTQ, output: 1714.58 / 306.50 / 5089.20 (n=150).
RTX Nemotron, energy: 2336.41 / 262.38 / 6629.49 (n=150).
RTX Nemotron, latency: 8.03 / 0.91 / 22.63 (n=150).
RTX Nemotron, output: 2107.11 / 226.00 / 6028.00 (n=150).

## 12. QAD improved observed accuracy, but did not save energy.

30 seconds.

QAD scored 106 versus PTQ’s 100 successes. Energy rose from 1236 to 1372 J/task; J/success rose from 1854 to 1941. The observed quality difference is not statistically established by the exact paired test. Memory was identical at 2.21 GiB. This is not same-data PTQ-versus-QAT training and does not isolate the training recipe. The next comparison is the same-format twin on M4, together with the model-specific precision ladder.

Sources: D1 F10 and verified task-level discordance. https://docs.google.com/document/d/10nwy946ROw9srWaLKQCwGfziU9msv7cj0ngUmqfssq8/edit?usp=sharing

## 13. A smaller format can lose if the runtime executes it poorly.

25 seconds.

The earlier reproduction found PyTorch MPS NF4 more expensive in decode energy than its BF16 reference, while llama.cpp and MLX four-bit implementations reduced energy in those measured configurations. This motivates keeping runtime compatibility and implementation in the adapter. These are historical decoder microbenchmarks and are not evidence of a BF16/Q4 gain on the current agent workload. Calibration measured about 31 pJ per DRAM byte and 2.7 pJ per GPU FP32 FLOP under its specific microkernels; bytes and FLOPs are different units and not a universal ratio. A GGUF Q4 storage label does not identify the arithmetic kernel; do not claim CUDA GGUF can never use Tensor Cores.

## 14. Complete the core comparison before expanding scale.

30 seconds.

This combines the original controlled-study matrix and extension roadmap. First vary the thinking budget where supported, structured tool calls, and KV precision; then complete matched precision ladders. LFM has no thinking-off mode. Start LFM BF16/Q8/Q4, then MiniCPM F16 and Granite BF16 ladders. Verify model lineage, tokenizer, runtime and calibration before treating quantization as isolated. QAD is a published artifact comparison, not same-data QAT. After the core, examine speculative decoding, concurrency, cache/schema pruning, native device formats and mobile/new architectures. Speculation adds drafter memory and work; concurrency can multiply KV and worsen tails; a 1/N energy law is not established. Native-format comparisons can confound runtime and kernels. Phone fit/performance remain projections until measured. Report average/median/p90 task energy, latency and output tokens plus coverage, peak memory, strict accuracy and aggregate J/success.

Sources: Next runs require matched anchors, thermal controls, held-out tasks and independent acquisitions. Published speedups are not measured energy gains in this project. This slide merges original slides 11 and 20; the main approach retains only their single high-level experimental point.

## 15. More checked work per joule, within a real memory budget.

20 seconds.

The completed baseline shows that model, architecture and reasoning behavior create large observed cost differences. We measured energy and memory with strict task checks, not just token throughput. The next claim to establish is that a hardware-aware configuration and inference policy reduce energy per success relative to the fixed published-Q4 baseline, under a declared accuracy and resource budget. We will establish that with paired tasks, controlled ablations, held-out evaluation and independent acquisitions. Close the presentation here and invite questions. The preceding slides include the full distribution table, QAD/PTQ, historical runtime results and the combined experiment plan. Source links remain in notes and references.md.

Sources: D1 findings catalog; D2 report §§5–6. Claims are workload/device-specific; the final recommendation has not yet been validated.
