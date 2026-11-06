---
title: "Energy per Successful Agentic Task"
subtitle: "Presenter handbook · Evaluation 1 · Final 15-slide deck"
author: "Edge Agent Energy Bench project team"
date: "29 October 2026"
lang: en-GB
---

# How to use this handbook

This handbook follows the final presentation exactly: architecture is on **slide 5**, the complete results table on **slide 11**, and the conclusion on **slide 15**. Read the slide explanations to understand the work; rehearse only the quoted **Say** paragraphs and use the remaining material for questions. The scripts leave time to point at plots and pause. The technical detail is reference material, rather than a script to read aloud.

The project asks: **Which model and inference configuration delivers the most successful tool-using tasks per joule, within an acceptable quality, latency and memory budget?** We have completed a published-Q4 deployment baseline. The new policy and precision comparisons are the next experiments.

## The story to remember

1. An agent's useful output is a completed task. Tokens alone do not establish success.
2. We ran the same 150 tasks across nine complete device/configuration settings: four on M4 and five on RTX. Qwen has additional partial RTX data.
3. Strict success is around 65–72% for the common thinking-on M4 models, while their measured task-energy costs differ substantially. RTX shows a similar within-device trade-off.
4. Architecture changes attention-cache memory; long reasoning trajectories drive much of the task cost; protocol failures can invalidate otherwise useful actions.
5. These observations motivate a hardware-aware adapter and controlled inference experiments. Their final benefits still need to be established.

## Six facts worth memorising

1. **Workload:** 150 = 100 BFCL single-turn + 30 BFCL multi-turn + 20 telecom; nine complete settings.

2. **M4 LFM QAD:** 68.7% success, 552 J/task, 1.92 GiB peak.

3. **RTX LFM QAD:** 70.7% success, 1,372 run J/task, 2.21 GiB peak.

4. **Thinking pilot:** MiniCPM M4 on/off = 98/77 passes; +14 points; 7.2× observed mean task energy, with session caveat.

5. **Telecom:** LFM strict = 0/20 for both RTX variants; relaxed ENV-only = 15/20 PTQ, 14/20 QAD.

6. **Memory:** LFM versus Granite f16 attention KV at 16K = 0.25 versus 1.25 GiB, explained by 8 versus 40 attention layers.

## The ten-minute route

| Slide | Topic | Time | Cumulative |
| --- | --- | --- | --- |
| 1 | Energy per successful agentic task | 25 s | 0:00–0:25 |
| 2 | Optimize the completed task—not just the next token. | 45 s | 0:25–1:10 |
| 3 | A realistic published-Q4 baseline, already measured. | 45 s | 1:10–1:55 |
| 4 | Define the boundary before comparing the joules. | 40 s | 1:55–2:35 |
| 5 | Five models, three architecture families. | 65 s | 2:35–3:40 |
| 6 | The same useful tradeoff appears on both devices. | 60 s | 3:40–4:40 |
| 7 | KV cache makes architecture a deployment decision. | 40 s | 4:40–5:20 |
| 8 | Reasoning accounts for 87–96% of generated tokens. | 45 s | 5:20–6:05 |
| 9 | Thinking improves success, but costs 7.2× the energy. | 40 s | 6:05–6:45 |
| 10 | Use the measured frontier, then reduce wasted work. | 55 s | 6:45–7:40 |
| 11 | Choose feasible quality first, then minimize J/success. | 35 s | 7:40–8:15 |
| 12 | QAD improved observed accuracy, but did not save energy. | 30 s | 8:15–8:45 |
| 13 | A smaller format can lose if the runtime executes it poorly. | 25 s | 8:45–9:10 |
| 14 | Complete the core comparison before expanding scale. | 30 s | 9:10–9:40 |
| 15 | More checked work per joule, within a real memory budget. | 20 s | 9:40–10:00 |

If time becomes tight, explain one result per slide. On slide 5, describe the three architecture families without reading every head count. On slide 11, explain how to use the table rather than reading nine rows. On slide 13, state the runtime lesson and keep its historical scope clear.

\newpage

# Slide-by-slide explanation and speaking script

## Slide 01 — Energy per successful agentic task

**Purpose:** Introduce the problem, the two platforms and the unit of useful work.

**Say:**

> We study how much energy and memory small local language models need to complete tool-using tasks. Our main measure is joules per successful task, subject to quality, latency and memory limits. We have a completed baseline on an Apple M4 laptop and an RTX Blackwell workstation. Today I will explain the results and the experiments they motivate.

**Understand:** An agent is a model inside a loop that can choose a function, supply arguments, receive its result and choose the next action. A task may require several model calls. Our unit of evaluation is the complete task, rather than one call or one generated token. “Nine settings” counts device/model/mode combinations, including MiniCPM thinking on/off and LFM PTQ/QAD; it does not mean nine model architectures or nine independent repetitions.

**Likely question — Why include a desktop GPU in an edge study?** The M4 laptop supplies the edge setting. RTX supplies a second, contrasting deployment stack and a platform for further configurations. We analyse costs within each device because the energy and memory boundaries differ.

**Transition:** “First, why should the unit be a successful task?”

## Slide 02 — Optimize the completed task—not just the next token.

**Purpose:** Explain the objective and the project's contribution.

**Say:**

> Consider a simulated request to restore a phone's cellular internet. The agent may inspect settings, call tools and verify the result. Generating a plausible explanation does not necessarily solve that task. We count strict task successes and divide the energy spent across all attempts by the number of successes. This keeps the cost of failures visible. Our contribution combines that outcome check with energy, latency, memory and hardware-aware deployment choices.

**Understand:** “Restore cellular internet” refers to a local telecom simulation. It neither recovers deleted files nor operates a real phone. The tool environment represents accounts and device settings. A successful deployment must both reach the required state and satisfy the applicable benchmark rules.

For a configuration with total energy $E$ and $K$ successes, the primary efficiency measure is $E/K$. Failed tasks remain inside $E$. The measure needs an accuracy floor: an extremely cheap but unreliable system can otherwise look attractive. The glossary and formulas later in this handbook give a worked example.

**Likely question — Is the metric novel?** Energy metrics and tool-use benchmarks already exist. Our contribution is the combined measurement and configuration workflow on these devices and workloads, supported by reproducible raw records and targeted experiments. We do not claim a new quantization algorithm or the invention of joules per success. See the related-work links in the source map.

**Transition:** “Here is the completed baseline against which we will test improvements.”

## Slide 03 — A realistic published-Q4 baseline, already measured.

**Purpose:** Define exactly what was evaluated.

**Say:**

> Every complete setting uses the same frozen subset: 100 BFCL single-turn, 30 BFCL multi-turn and 20 tau-squared telecom tasks. We use llama.cpp, one inference slot, a 16K context and an f16 key/value cache, with greedy generation and thinking enabled where supported. Four M4 settings and five RTX settings finished all 150 tasks. Qwen's RTX run is partial, so it is excluded from the complete-setting frontier. These are our subset results, not upstream leaderboard scores.

**Understand:** The repository contains a larger final pool of 400 tasks and separate development sets. This presentation uses its frozen, stratified 150-task subset. The original idea of a new 200-task synthetic dataset evolved into this upstream-derived benchmark. Be explicit about the workload actually measured.

Single-turn BFCL mainly checks function names and arguments using the official structured/AST checker; abstention items require making no call. Multi-turn BFCL executes local API simulations and uses official state/response checking. Telecom uses the official solo environment and task reward. The model does not see answer files.

Greedy decoding means selecting the highest-scoring next token. It reduces sampling variation; it does not guarantee identical trajectories across hardware. The 16K limit includes the prompt, tool descriptions, history and generated tokens. Overflow is retained as a failure.

**Likely question — Do these tasks require the internet?** Execution uses local schemas, data and simulators. Network-dependent web-search tasks were excluded. BFCL categories named “live” refer to their data source and do not imply that these selected items perform live web requests.

**Transition:** “Before comparing costs, we need to define what each sensor measures.”

## Slide 04 — Define the boundary before comparing the joules.

**Purpose:** Explain energy, memory and run conditions.

**Say:**

> On the M4, we integrate the PSTR system-power signal over each task, correct its lag and subtract a measured idle baseline. It can include display and SSD power. On RTX, we use the cumulative GPU-board energy counter across the complete task sequence, including gaps but excluding host CPU energy. M4 memory is a process physical-footprint peak; RTX memory is a sampled GPU-process peak. These boundaries support separate device comparisons.

**Understand:** Power is a rate in watts; energy is accumulated work in joules. One watt sustained for one second is one joule. PSTR is a Mac SMC system-power signal. It is broader than an isolated SoC or DRAM rail. Subtracting idle estimates incremental system cost under that run's conditions; it does not convert the signal into GPU-only energy.

RTX's cumulative counter is accessed through NVML. A monotonic counter difference supplies the full-sequence energy. Individual short task windows occasionally have invalid readings, so they remain missing. The complete-sequence measurement is validated separately.

The M4 is fanless and was heat-soaked for sustained work. RTX had a 30-second warmup with telemetry, rather than demonstrated thermal steady state. Some model transfers overlapped RTX tasks. Software sensors have not been validated against an external wall meter for this study.

**Likely question — What does mmap disabled mean?** Memory mapping lets a process access model-file pages directly. In this tested Mac loading path, some mapped model pages were poorly represented in the process physical-footprint accounting. The explicit load mode improves comparability of that accounting. It does not change the model's quantization. Do not generalise this observation to every operating system or memory metric.

**Transition:** “The model architectures also determine how memory grows.”

## Slide 05 — Five models, three architecture families.

**Purpose:** Explain why parameter count alone cannot predict footprint or energy.

**Say:**

> We cover three architecture families. MiniCPM5, Granite 4.2 and Qwen3 are dense Transformers. LFM2.5 combines 22 short-convolution blocks with eight attention blocks. Nemotron 3 Nano 4B combines Mamba-2, attention and MLP stages, with only four attention stages. Attention stores key/value vectors for the context, while the hybrid components maintain other state. The table shows that attention-only cache can range from a quarter of a GiB to 2.25 GiB at our 16K setting. These are computed cache components, not total measured footprints. Qwen's current task results remain partial.

**Understand:** A dense Transformer typically pairs an attention sublayer with a feed-forward network in each block. “Dense” here means the standard fully active network, rather than a sparse mixture of experts. An attention query compares against stored keys and retrieves information through values.

GQA, grouped-query attention, lets several query heads share fewer key/value heads. Cache size depends on **KV heads**, not the number of query heads. Head dimension $d$ is the width of each head's vector. MiniCPM's two KV heads help limit its attention cache despite its 42 blocks.

Short convolutions process local token patterns. Mamba-2 is a recurrent state-space component that updates a state rather than storing attention K/V for every past token. Both hybrids still have runtime and state costs. A smaller attention cache alone does not establish lower total energy or better task quality.

| Model | Composition | Q/KV heads; d | f16 KV GiB at 16K |
| --- | --- | --- | --- |
| MiniCPM5-2B | 42 attention + feed-forward blocks | 16/2; d=128 | 0.66 |
| LFM2.5-2.6B | 22 short-conv + 8 attention blocks | 32/8; d=64 | 0.25 |
| Granite 4.2 3B | 40 attention + feed-forward blocks | 40/8; d=64 | 1.25 |
| Nemotron 3 Nano 4B | 21 Mamba-2 + 4 attention + 17 MLP stages | 40/8; d=128 | 0.25 |
| Qwen3-8B | 36 attention + feed-forward blocks | 32/8; d=128 | 2.25 |

Nemotron's 42 entries are **mixer stages**, including 17 standalone MLP stages. They are not directly comparable to 42 full attention-plus-feed-forward Transformer blocks. The 21/4/17 split comes from its pinned configuration and the official block-symbol mapping. This is the measured 4B checkpoint, not another model that shares the Nemotron family name.

**Likely question — Are PTQ and QAD different architectures?** The LFM pair has the same topology and Q4_0 storage format. Their published learned weights and production history differ.

**Transition:** “With those architectural differences in mind, look at the measured cost/quality choices.”

## Slide 06 — The same useful tradeoff appears on both devices.

**Purpose:** Read the accuracy/energy plots and identify the observed frontier.

**Say:**

> Read each panel independently. Moving left means lower mean energy; moving up means more strict successes. On M4, LFM QAD gets 68.7% at about 552 joules per task, versus Granite's 72% at about 1,991. On RTX, the corresponding numbers are 70.7% at 1,372 joules and 71.3% at 4,369. LFM therefore offers substantially lower observed cost for a modest observed score difference. The cheapest settings differ by device. The accuracy intervals do not establish equivalence, and this pilot still needs repeated energy acquisitions.

**Read the graphic:** Each point is one complete setting on the same 150 IDs. The dashed line connects the observed accuracy/mean-energy choices that are not dominated in those two dimensions; it is not an interpolation guarantee. Vertical bars are 95% Wilson intervals for binary task outcomes. There are no repeated-run energy confidence bars.

The task-cost triplets below the panels are average/median/p90 distributions. On RTX, their task-window energy average can differ from the sequence average on the x-axis. The table on slide 11 names both quantities.

**Understand:** A setting is dominated if another is no worse on all selected objectives and strictly better on at least one. Adding a new objective can change that judgement. For example, a lower p90 can matter even if a configuration looks dominated on mean energy and accuracy. The existing frontier is descriptive for its declared metrics.

**Likely question — Does 91–94% agreement show accuracy transfers?** Granite agrees on 137/150 task outcomes, LFM QAD on 141/150 and MiniCPM on 138/150 across devices. This motivates checking the same workload on both stacks. It does not establish equivalent accuracy, identical tokens or portable task trajectories.

**Transition:** “Energy is one constraint; actual operating memory is another.”

## Slide 07 — KV cache makes architecture a deployment decision.

**Purpose:** Explain the memory decomposition and the fivefold cache difference.

**Say:**

> The model file is only part of its working memory. The bars add approximate weights, analytically computed f16 attention cache at 16K, and the remainder needed to match measured footprint. LFM's attention cache is 0.25 GiB and Granite's is 1.25 GiB. Both have eight KV heads of dimension 64; Granite has 40 attention layers while LFM has eight. That is the fivefold difference. The residual is accounting, rather than a universal predictor.

**Understand the formula:**

$$M_{KV}=2\,L_{attn}\,H_{KV}\,d\,T\,b\,B.$$

The leading 2 counts keys and values. $L_{attn}$ is the number of attention layers, $H_{KV}$ the KV heads, $d$ head dimension, $T$ context positions, $b$ bytes per value, and $B$ batch/slot multiplicity. Here $T=16,384$, $b=2$ for f16 and $B=1$. LFM gives 268,435,456 bytes = 0.25 GiB; Granite gives 1,342,177,280 bytes = 1.25 GiB.

This cache estimate assumes the configured attention-cache layout. It excludes convolution/recurrent state, weights, allocator overhead and temporary buffers. Weight quantization and KV quantization are separate controls: Q4 weights do not mean Q4 KV.

The plotted M4 totals are approximately 1.92 GiB for LFM, 2.29 for MiniCPM and 3.52 for Granite. The grey remainder is about 0.18–0.19 GiB in these observations. It includes estimation error and other memory, so extrapolating it unchanged to phones, contexts or runtimes would need validation.

**Likely question — Will Q8 KV halve total model memory?** It can reduce the KV component, subject to format overhead and runtime support. We must measure the total footprint and task-quality consequences; weights and other allocations remain.

**Transition:** “The task trajectories reveal why inference cost is so uneven.”

## Slide 08 — Reasoning accounts for 87–96% of generated tokens.

**Purpose:** Explain the token-volume and tail-cost evidence.

**Say:**

> Across the three thinking-on M4 configurations, reasoning accounts for 87–96% of all generated tokens. The typical task is much shorter than the average: for LFM the median output is about 288 tokens, the mean 1,766 and p90 5,678. The decode-rate panel also varies by model. A small number of long tasks dominate cost: the most expensive 10% consume about half of the task energy. This motivates carefully tested reasoning budgets and investigation of long trajectories.

**Read the graphic:** Green, blue and orange are average, median and p90 output tokens. Each model's reasoning percentage is **total reasoning tokens divided by total output tokens**, not an average of per-task percentages. The throughput panel summarises per-task median decode rates; its mean/median/p90 is across those task summaries, rather than a pooled distribution over every token.

**Understand:** Prefill processes the input, including tool schemas and previous messages; decode generates output incrementally. Task latency additionally includes tools, checking and orchestration. Decode speed alone cannot explain the entire task. A long output, large prompt or retry loop can outweigh a good tokens/second figure.

Raw task-average M4 power is roughly 12–14 W across these settings. That observation supports inspecting duration and output volume, but does not prove constant power or isolate a causal architecture effect. Multiplying mean tokens by median joules/token would mix incompatible summaries and is not an exact energy decomposition.

**Likely question — Is all that reasoning wasted?** Some is needed. The next slide shows that turning it off loses task successes. The goal is to test whether a smaller budget can remove unnecessary work while retaining acceptable quality.

**Transition:** “We already have one useful pilot ablation of that trade-off.”

## Slide 09 — Thinking improves success, but costs 7.2× the energy.

**Purpose:** Explain the same-weight thinking on/off pilot and its limitation.

**Say:**

> For the same MiniCPM Q4 weights on M4, thinking raises successes from 77 to 98 out of 150: a 14-percentage-point gain. Mean task energy rises from 191 to 1,370 joules, about 7.2 times, and energy per success rises from 372 to 2,096 joules. Median and p90 also rise substantially. This is a useful pilot, with a session and charging-condition caveat. It motivates testing intermediate thinking budgets under matched conditions.

**Understand:** The exact paired test uses 26 tasks that pass only with thinking on and five that pass only with it off. Its p-value is about 0.00019. This supports a task-outcome difference under the paired-test assumptions. It does not remove the measurement-condition differences or prove a stable 7.2-fold causal energy effect.

The thinking-on M4 cohort was assembled across sessions, including charging from 43% for its final 46 tasks. The off cohort was extracted from an earlier full-pool acquisition. We retain that caveat even though the same 150 IDs and same weight artifact are compared.

One percentage point corresponds to 1.5 tasks at $n=150$; the 21 extra successes are 14 points, rather than a 14% relative improvement. The relative increase in successes is about 27%.

**Likely question — Why not always disable thinking?** It would give the cheapest measured M4 setting but only 51.3% strict success. A deployment with a higher quality requirement would reject it. LFM2.5 also has no supported thinking-off switch in the current protocol; reasoning controls are model-specific.

**Transition:** “We turn these observations into a configuration and experiment workflow.”

## Slide 10 — Use the measured frontier, then reduce wasted work.

**Purpose:** Explain the adapter and the three proposed levers.

**Say:**

> The adapter detects hardware and available memory, configures a compatible model/runtime pair, profiles strict success and resource cost, and exposes feasible Pareto choices. The current infrastructure already collects and reports these measurements; validated automatic policy selection is still proposed. Our evidence points to three levers: reasoning budgets, better tool-protocol compliance, and context-state storage. We will change one factor at a time, followed by matched per-model precision ladders.

**Understand the four stages:** Detect capabilities and available sensors; configure a runnable checkpoint, backend and limits; profile the actual tasks; select among candidates that satisfy the quality and resource constraints. Hardware detection alone cannot predict the best energy configuration. Selection needs measurements on the target stack and workload.

The telecom result explains the protocol lever. LFM PTQ and QAD each have **0/20 official strict successes** on RTX. A separate replay diagnostic reaches the environment goal in 15/20 PTQ and 14/20 QAD cases. Plain-text termination where the solo protocol expects completion is an observed failure mode. ENV-only replay relaxes the termination gate and omits other requirements, so its counts are diagnostic, never substituted into accuracy.

Grammar-constrained output can ensure permitted structure or syntax. It still cannot ensure the correct tool, arguments, sequence or termination timing. We must test it using the unchanged strict evaluator.

**Likely question — Have we completed the automatic optimizer?** Hardware detection/configuration, task drivers, collectors, archives and reports exist. A validated policy that automatically selects the best current-roster configuration under declared budgets is future work. We are not conducting a layer-by-layer mixed-quantization search in this campaign.

**Transition:** “The numerical table shows how an operator would make a deployment choice.”

## Slide 11 — Choose feasible quality first, then minimize J/success.

**Purpose:** Explain every table column and the constrained-selection rule.

**Say:**

> First exclude settings that fail the quality, memory or latency requirement; then compare energy per success among the feasible choices. The table keeps the full-run energy budget separate from per-task energy distributions, and reports average, median and p90 latency. MiniCPM off is cheap but much less accurate. LFM PTQ has the lowest RTX energy per success, while QAD and Granite offer higher observed accuracy. Small accuracy gaps still need uncertainty analysis.

**Read the columns:**

| Column | Meaning |
|---|---|
| Passes | Strict successful tasks out of the same 150 scheduled IDs. |
| Run J/task | Complete task-energy budget divided by 150; RTX includes sequence gaps. |
| Task J: avg / med / p90 | Distribution of measured individual task windows; valid-only on RTX. |
| Latency s: avg / med / p90 | Wall-clock task-duration distribution over all 150 tasks. |
| J/success | Complete energy budget divided by strict successes, retaining failed-task cost. |
| Peak GiB | Configuration-level process-memory peak in the named device scope. |

The small J/success bars are scaled **within each device**. Their lengths cannot establish cross-device energy ratios. M4 values are system above-idle task energy; RTX values are gross GPU energy.

**Hypothetical decision example:** On RTX, using only observed point estimates, a 70% accuracy floor and a 3 GiB GPU-process cap would leave LFM QAD among the completed settings; Granite exceeds that memory cap. These limits are illustrative, not a validated service requirement, and task uncertainty must be considered before deployment.

**Likely question — Why is RTX QAD 1,372 run J/task but 1,396 task-average J?** The run value uses the full sequence and all 150 scheduled tasks. The task-window average uses only 147 valid windows and excludes gaps. Dropping several short windows can raise the valid-case average even though its window boundary is narrower. No missing energy is imputed.

**Transition:** “The LFM pair lets us examine two published four-bit artifacts more closely.”

## Slide 12 — QAD improved observed accuracy, but did not save energy.

**Purpose:** Interpret the published PTQ/QAD comparison without overstating it.

**Say:**

> On RTX, LFM QAD gets 106 successes versus PTQ's 100. Both use Q4_0 and about 2.21 GiB of measured GPU-process memory. QAD's full-run energy per task is 11% higher and its energy per success about 4.7% higher. The paired quality test gives p equals 0.263, so the small observed gain is not established by this pilot. These are vendor artifacts; we did not control their training data or compute.

**Understand:** PTQ means post-training quantization. QAD means quantization-aware distillation: the vendor trains against a distillation objective while accounting for quantization. QAT is the broader idea of training with quantization effects represented. We did no training and should not describe this as our own same-data PTQ-versus-QAT experiment. The publisher explicitly distinguishes these two Q4_0 artifacts ([LiquidAI model card](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF)).

The paired outcomes are 13 QAD-only successes and seven PTQ-only successes. Of the remaining tasks, 93 pass under both and 37 fail under both. Same storage format and architecture control some implementation factors, but not the entire checkpoint-production history.

QAD's latency median is slightly lower than PTQ's, while its mean and p90 are higher. Longer costly trajectories can reverse the ranking. Do not select whichever summary happens to favour a configuration.

**Likely question — Does p=0.263 prove they are equally accurate?** No. It means this paired test does not establish a difference. Equivalence or acceptable loss needs a predeclared margin and an appropriate confidence-bound analysis.

**Transition:** “The runtime itself can also reverse the value of a smaller format.”

## Slide 13 — A smaller format can lose if the runtime executes it poorly.

**Purpose:** Explain why the adapter must account for actual backend execution.

**Say:**

> This is an earlier decoder microbenchmark on a different five-model roster. Each point compares a four-bit configuration with its own runtime's 16-bit baseline. PyTorch MPS NF4 used more decode energy in these measurements, whereas llama.cpp and MLX reduced it. The lesson is to benchmark the implemented execution path. This historical plot does not establish a precision benefit on our current agent tasks.

**Read the graphic:** The horizontal reference at 1 is the corresponding runtime's 16-bit decode-energy baseline. Values below 1 use less decode energy in that historical setup; values above 1 use more. The reproduced ratios span approximately 2.65–3.87 for MPS NF4, 0.40–0.65 for llama.cpp Q4_K_M and 0.40–0.46 for MLX four-bit. These are ratios across different models, rather than repeated trials on one model.

**Understand:** Lower storage precision can reduce memory traffic, but dequantization, kernels, layout, hardware support, batch size and operation shape affect runtime cost. A file label does not specify every arithmetic operation. GGUF is a container with tensor types; actual kernels are backend-dependent. Avoid blanket claims that GGUF always runs all arithmetic as FP16 or can never use Tensor Cores.

**Likely question — Does this prove Q4 is better than Q8 for our agent benchmark?** No. The current matched Q4/Q8/16-bit agent comparison remains to be completed.

**Transition:** “That is why the next study uses matched anchors and one change at a time.”

## Slide 14 — Complete the core comparison before expanding scale.

**Purpose:** Describe the next experiments and how success will be judged.

**Say:**

> First test supported thinking budgets, structured tool output and KV precision independently. Then complete each model's matched 16-bit, Q8 and Q4 ladder, starting with LFM. Keep checkpoint lineage, runtime and task IDs controlled. We will assess energy per success together with strict accuracy, tail latency and peak memory. Broader experiments such as speculation, concurrency and native low-precision kernels follow that core comparison.

**Understand the plan:** A thinking budget changes the output process. A tool grammar changes output constraints. KV precision changes context-state representation. Weight precision changes model storage and its execution path. Changing all simultaneously would make a gain difficult to interpret.

Thinking levels such as off/256/1K/4K/unlimited are proposed settings only where supported. “Unlimited” means no additional reasoning budget within the existing context, step and timeout guards. A hard output cutoff can destroy a valid tool payload; a model-aware reasoning control needs its behaviour recorded. LFM's current template does not support an off switch.

For future quality claims, choose an acceptable loss margin before evaluation and use a paired confidence bound. Tune on development tasks, freeze the policy, and protect unseen tasks. The original 150 have already informed the approach: report them separately from newly evaluated tasks. Aim for independent acquisitions with rotated order and comparable thermal conditions. Repeating the same tasks improves acquisition-variability estimates, rather than increasing the distinct-task sample size.

**Likely question — Why delay concurrency and speculation?** They add useful but separate trade-offs. A draft model consumes energy and memory; concurrency can amortise weights but multiply KV storage and worsen response tails. Their net benefits need measurement after the baseline comparisons are complete.

**Transition:** “The completed baseline now gives us a focused question to test.”

## Slide 15 — More checked work per joule, within a real memory budget.

**Purpose:** Finish with the evidence, the proposed improvement and the test of success.

**Say:**

> We have a completed baseline of nine settings with strict task outcomes and resource measurements. Next we will test whether hardware-aware configuration reduces energy per success within declared quality, latency and memory limits, using paired tasks and repeated acquisitions.

**Understand:** This is Evaluation 1: problem, completed baseline and experimental plan. We have evidence that configurations differ; the final automatically selected policy's benefit is not yet a measured outcome. When asked for the main finding, describe the observed cost/quality frontier and its mechanisms. When asked for the proposed contribution, describe the adapter and controlled policies. Keep these claims distinct.

**A good final answer to the rubric's key question:** “We aim to improve energy per successful agentic task relative to a fixed published-Q4 deployment, while satisfying quality, latency and memory requirements. We will establish whether it works with matched per-model comparisons, frozen task checks, paired quality analysis and repeated energy acquisitions.”

\newpage

# Technical reference: explain the metrics clearly

## Task accuracy and the meaning of a pass

For task $i$, let $s_i=1$ if the applicable official checker declares success and zero otherwise. With $N$ scheduled tasks:

$$\mathrm{Accuracy}=100\frac{\sum_{i=1}^{N}s_i}{N}.$$

Failures, malformed tool output, context overflow and other recorded model failures stay in the denominator. A whole multi-turn scenario is one task, rather than one sample per successful tool call. For the telecom slice, success requires the full reward criterion, not simply a plausible final message or one correct state assertion.

This is a sensible primary application metric because it checks useful behaviour. Its limits are equally relevant: the benchmark is public, the subset is small, and strict all-or-nothing scoring can hide partial progress. BFCL single-turn uses structured call checking rather than executing every call in the real world. Therefore report task-family scores and failure types alongside overall accuracy. Treat ENV-only telecom scores as a separate diagnostic. Perplexity can supplement a same-model precision study, but cannot replace application success.

The current mixture gives two-thirds of the weight to single-turn BFCL, one-fifth to multi-turn BFCL and the rest to telecom. A deployment with a different workload mix could select a different configuration. A family-balanced macro-average would answer a different question and should be named explicitly.

## Joules per task and per success

For a complete matched measurement budget $E$:

$$J/\mathrm{task}=\frac{E}{N},\qquad J/\mathrm{success}=\frac{E}{K},\qquad K=\sum_i s_i.$$

If the same energy boundary and cohort are used, $J/\mathrm{success}=(J/\mathrm{task})/(K/N)$. For RTX LFM QAD, $1,371.55/(106/150)\approx1,940.87$ J/success. This identity must not be applied using the valid-only task-window mean of 1,396.33 J: its coverage differs.

**Illustrative example:** Suppose ten attempted tasks consume 1,000 J and eight pass. The cost is 100 J/task and 125 J/success. Dividing only the energy of the eight successes by eight would discard the cost of failures. If no task passes, energy per success is undefined/infinite for selection purposes; it is never zero.

This is an aggregate accounting ratio. It does not imply that every success consumed that many joules, nor that retrying a failure would produce the same outcome distribution. A per-success median/p90 would require a different, explicitly defined quantity.

## Power, integration and the two boundaries

$$E=\int_{t_0}^{t_1}P(t)\,dt,\qquad E_{\mathrm{above\ idle}}=\int_{t_0}^{t_1}[P(t)-P_{idle}]\,dt.$$

These equations explain the physical interpretation; the harness's recorded integration and lag handling define the actual estimate. Subtracting a baseline requires its conditions and sensor source to be recorded. For a cumulative energy counter $C$ reported in millijoules, the joule difference is $(C(t_1)-C(t_0))/1000$, provided the counter is valid and monotonic.

| Property | M4 headline | RTX headline |
|---|---|---|
| Sensor | Lag-corrected system PSTR | NVML cumulative GPU-board counter |
| Window | Individual task windows, then summed | First-task to last-task sequence |
| Idle treatment | Own measured idle floor subtracted | Gross GPU energy |
| Host/system scope | System signal can include display/SSD | Host CPU excluded |
| Between-task gaps | Outside the summed task windows | Included |
| Load and warmup | Outside headline task windows | Outside headline sequence |
| Validation limit | Software probe; external meter pending | Software counter; external meter pending |

Consequently, a raw cross-device joule ratio would conflate hardware with accounting boundaries and runtime choices. It is valid to describe each device's internal cost/quality trade-off and compare matched task outcomes with appropriate qualification.

## Average, median, p90 and uncertainty

- **Average:** Sum divided by count; useful for total budget, but sensitive to long tasks.
- **Median:** The middle of the ordered sample; useful for a typical task.
- **p90:** An estimated 90th percentile; useful for a tail requirement. Here it uses linear interpolation between neighbouring ordered observations.
- **95% accuracy interval:** An uncertainty summary for the task-success proportion, using Wilson's method in the plot. It is different from a percentile of task cost.

For M4 Granite, latency is approximately **195.7 / 20.2 / 630.4 seconds** in average/median/p90 order. The large separation indicates a skewed workload. It does not mean the timing code is inconsistent. The p90 describes this 100/30/20 workload, not a universal service-level guarantee or repeated-run confidence bound.

The task-energy sample sizes are 150 for every M4 setting; RTX has 146 for MiniCPM, 147 for each LFM variant, and 150 for Granite/Nemotron. Latency retains all 150 per complete setting. Missing task energies are not replaced with zero or filled from the run average.

An average across per-task median decode speeds differs from total output tokens divided by total decode time. A distribution of task-mean power differs from instantaneous sampled power. Name the aggregation unit when answering a detailed question.

## Memory, context and quantization labels

**GB** means $10^9$ bytes; **GiB** means $2^{30}$ bytes. The slides use GiB for measured memory and computed cache. A downloaded file size in GB should not be compared as an equal-unit memory allocation.

M4 reports a lifetime-max process physical footprint under the tested explicit loading mode. RTX reports a sampled inference-process GPU-memory peak after server load; short transients or model-loading peaks can be missed. Neither is a distribution of independent per-task peaks, so memory remains a configuration-level peak in the table. Both leave questions about OS overhead, co-tenancy, context limits and other application memory for actual deployment.

**Weight quantization** compresses model parameters. **KV quantization** compresses runtime attention state. They are independent. A Q4 weight file with f16 KV can still have a large context-memory allocation. An attention-only calculation also omits a hybrid's recurrent state.

| Label | How to explain it |
|---|---|
| Q4_0 | A blockwise four-bit weight format with scaling metadata; `_0` names the variant. |
| Q4_K_M | A K-quant four-bit recipe; `M` is its medium variant. Some tensors can retain higher precision. |
| Q4_K_S | A smaller K-quant recipe with a different precision allocation. |
| Q8_0 | A blockwise eight-bit weight format. |
| F16 / BF16 | Two different 16-bit floating-point formats, commonly used as high-precision references. |
| PTQ | Quantization applied after training, sometimes with calibration or optimisation. |
| QAT | Training that accounts for quantization effects. |
| QAD | Quantization-aware distillation; a teacher/student training objective with quantization awareness. |
| GGUF | Model container and metadata/tensor representation, used here with llama.cpp. |

Block scales and metadata make average stored bits per weight exceed the nominal bit count. A published recipe such as Q4_K_M can contain different tensor types. Our campaign uses one chosen published recipe per configuration; it does not search custom layer-wise precision assignments. The exact recipe depends on the quantizer version and tensor layout ([llama.cpp quantization documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)).

## Statistical language for questions

The experiments are paired by task ID. An exact McNemar test uses discordant outcomes: tasks that pass only under A versus tasks that pass only under B. LFM QAD/PTQ has 13 versus seven, yielding $p\approx0.263$. MiniCPM thinking on/off has 26 versus five, yielding $p\approx0.00019$.

A p-value describes how unusual a discordance at least this extreme would be under the null assumptions. It is not the probability that the null hypothesis is true, a confidence score for the model, or proof of equal accuracy. Overlapping marginal Wilson intervals also do not establish a tie.

To claim acceptable quality preservation, specify a loss tolerance $\delta$ before testing and require an appropriate paired confidence bound on the loss to stay within it. An illustrative two-point margin would be a future design choice, not an achieved claim in this deck. With only 150 tasks, small differences may remain inconclusive.

Independent acquisitions help quantify energy/thermal variability. Repeating the same 150 tasks three times does not create 450 distinct accuracy tasks. Public benchmarks can also be contaminated by training exposure. Generalisation should be assessed on protected, disjoint tasks and the sampled workload described honestly.

## Acronyms you may need to expand

| Term | Meaning in this presentation |
|---|---|
| BFCL | Berkeley Function-Calling Leaderboard; we use a selected subset and its checkers. |
| API | Application programming interface: the functions an agent is allowed to call. |
| AST | Abstract syntax tree: a structured representation of a parsed call rather than its surface text. |
| MLP | Multilayer perceptron: a feed-forward neural network, distinct from attention or recurrent state. |
| SMC | System Management Controller; the Mac interface supplying the PSTR signal here. |
| NVML | NVIDIA Management Library; used to access GPU telemetry and its energy counter. |
| SoC / DRAM | System on chip / dynamic random-access memory. PSTR is broader than these components alone. |
| Metal / CUDA | Apple and NVIDIA GPU execution platforms used by the respective llama.cpp backends. |
| MPS / MLX | The PyTorch Apple GPU path / Apple's array and model framework in the historical comparison. |
| TTFT / ITL | Time to first token / inter-token latency; neither is the full multi-call task duration. |

\newpage

# Questions you are likely to receive

## Problem, contribution and baseline

**1. What exactly are you improving, compared with what?**

Energy per strictly successful tool-using task, relative to the fixed published-Q4 deployment, while satisfying declared accuracy, latency and memory limits. The baseline exists; the improved automatically selected policy is proposed work.

**2. Why use small models rather than a large cloud model?**

The project studies local resource-constrained deployment, where operating memory, sustained energy and response time matter. A large remote model answers a different deployment question. We have not measured a cloud comparison in this deck.

**3. Is there enough novelty?**

The engineering/research contribution is a common task-and-resource measurement workflow, architecture-aware analysis and a tested configuration-selection procedure. The value must be demonstrated through controlled gains and reproducibility. Merely plotting vendor checkpoints is baseline work, which is appropriate for this first evaluation but insufficient as a final contribution by itself.

**4. Why is Q4 the baseline? Shouldn't it be BF16?**

Published Q4 is a practical local deployment baseline. A same-model 16-bit reference is additionally necessary to quantify the effect of quantization itself. Current agent results establish deployment trade-offs; matched 16-bit/Q8/Q4 ladders remain planned. We do not infer a causal quantization gain from different models all running Q4.

**5. Why did the devices differ from the initial proposal?**

The current empirical study uses the available Apple M4 and RTX PRO 5000 Blackwell allocation. State those exact devices rather than calling RTX a GB10. The method should adapt to other supported hardware, but new hardware results require actual measurements.

## Benchmark validity and task success

**6. Is the reported accuracy BFCL's official leaderboard score?**

It uses official checkers on a fixed selected subset and our controlled inference protocol. It is not the full BFCL leaderboard evaluation. Overall accuracy also includes a telecom slice and therefore cannot be compared directly with a vendor's BFCL or tau-squared score.

**7. Are you evaluating 200, 400 or 150 tasks?**

The repository's final pool contains 200 single-turn and 200 multi-turn tasks, with disjoint development sets. This deck compares a frozen subset of 150: 100 single-turn, 30 BFCL multi-turn and 20 telecom. Nine complete configurations produce 1,350 primary task observations on those same 150 unique IDs.

**8. Are all passes proof of real-world task execution?**

No. BFCL single-turn mainly validates structured tool calls against its official gold rules; multi-turn uses simulated APIs and state/response checks. Telecom checks its simulated environment and applicable actions/protocol. These are useful reproducible proxies, with limits compared with deployment on real devices or services.

**9. Why keep failed or overflowing tasks?**

The configuration must handle the scheduled workload under the declared budget. Removing difficult failures would inflate accuracy and hide their energy cost. Invalid sensor readings are a separate issue and are flagged with explicit coverage, rather than changing the success denominator.

**10. Why are the original prompts longer than the early 50–150-token idea?**

The project moved to established agent benchmarks with tool schemas and dialogue histories. The shared protocol now controls a 16K context and uses frozen eligibility rules. We should describe this actual workload, rather than claim it meets the earlier synthetic prompt-length target.

**11. Does zero telecom success mean LFM cannot reason?**

It establishes failure under the current strict protocol on these 20 tasks. ENV-only replay shows substantial goal progress in many trajectories, so protocol compliance is a credible intervention target. That diagnostic neither proves reasoning competence generally nor replaces the strict score.

**12. Couldn't you just change the evaluator to count the 14 or 15 goals?**

That would change the meaning of success after seeing results. We preserve the official strict score and label the relaxed diagnostic separately. A grammar or termination-policy intervention must earn improved strict success in a new controlled run.

## Energy, latency and memory

**13. Can you conclude the M4 is more energy-efficient than RTX?**

The headline joules use different system boundaries and idle treatments. A direct hardware-efficiency ratio would be confounded. We can describe cost/quality choices within each device and report paired task outcomes across stacks.

**14. Does GPU energy include CPU tool execution?**

RTX's GPU counter continues while CPU tools run, so GPU idle during those intervals is included in the task/sequence window. The CPU's own electrical energy is excluded. It is not total server energy.

**15. Why is the RTX run average sometimes below the task-energy average?**

The full run divides by all 150 tasks. The valid-only task mean drops several invalid short windows. Different denominators can outweigh the fact that the sequence also includes gaps. Both measurements are reported with their boundaries and counts.

**16. Does a 300 W GPU power limit mean every task used 300 W?**

A power limit is a control bound, not a task measurement. We use the counter-integrated energy and the actual task durations. Instantaneous and average draw depend on utilisation and operating state.

**17. Why report median and p90 as well as mean?**

Mean predicts the aggregate budget. Median describes typical task cost. P90 exposes expensive tails. The large gaps in this workload show that one summary can hide behaviour relevant to interactive deployment.

**18. Is the peak footprint the same as the model's file size?**

No. Runtime memory includes weights, context state and buffers. The file is only an approximation to one component. M4 physical footprint and RTX device-process allocation also have different accounting scopes.

**19. Are these exact minimum VRAM requirements?**

They are observed configuration peaks under the recorded protocol, not guaranteed minima. Sampling can miss transients and load peaks. Deployment needs margin for runtime changes, context, co-resident applications and the operating system.

**20. Why not use Nsight instead of the energy counter?**

Nsight can explain kernels, memory traffic and execution bottlenecks. It complements task-level energy and outcome metrics. The current slides do not claim validated Nsight-derived findings. A separate profiled run should account for profiling overhead and metric-access permissions before its timing is compared with the unprofiled baseline.

## Architecture, quantization and interpretation

**21. Does a hybrid architecture always win?**

No. It can reduce attention-KV storage, but total energy also depends on learned behaviour, output length, kernels, weights and task success. Nemotron's current results illustrate why counting attention layers alone is insufficient to select a model.

**22. Are we doing mixed precision after all because Q4_K_M mixes tensor types?**

We use a fixed published quantization recipe as one configuration. The project is not currently searching a layer-wise precision assignment. The storage recipe's internal tensor choices are recorded rather than misdescribed as every tensor having exactly four bits.

**23. Can we say QAD is superior to PTQ?**

QAD has six more observed passes on RTX, higher mean energy and no measured memory reduction. The paired test does not establish the small quality gain. The checkpoints' production data and compute are not controlled, so a training-method claim would exceed this experiment.

**24. Why do we need BF16 or F16 if we already have QAD?**

A same-model high-precision reference quantifies the quality and cost changes from a low-bit artifact. QAD is a different learned checkpoint, not a substitute for controlling model lineage. Published training-aware formats can also be sensitive to their intended representation.

**25. Does the earlier MPS NF4 result show four-bit quantization is bad?**

It shows that those measured model/runtime combinations used more decode energy than their own high-precision references. Other backends in that historical study reduced it. The correct lesson is to measure the deployed kernel path and workload.

## Statistics, selection and next work

**26. Which model is the winner?**

Specify the device and requirements first. LFM offers attractive observed cost/memory; Granite has the highest observed strict accuracy among completed settings on both devices; MiniCPM off is cheapest on M4 at much lower success. The frontier expresses these choices. Small quality gaps and acquisition uncertainty remain.

**27. Does p greater than 0.05 mean there is no quality loss?**

No. It can reflect insufficient evidence. Predeclare an acceptable loss and require an appropriate paired bound inside that margin. Otherwise report the preservation question as inconclusive.

**28. Have you measured statistical uncertainty in energy?**

The current results are descriptive acquisitions, with an assembled M4 condition in one comparison. Task distributions are available, but repeated controlled acquisitions are needed for run-to-run energy variability. Task-cost p90 and accuracy intervals do not supply that uncertainty.

**29. How will you avoid overfitting the 150 tasks?**

Use disjoint development data to tune policies, freeze them before evaluation, and protect new task IDs from tuning. The pilot subset has already informed the research direction; report its results separately from newly evaluated tasks and preserve all failures.

**30. What is the next minimum useful experiment?**

Complete a matched LFM precision ladder, run the M4 PTQ twin, and perform targeted reasoning-budget/tool-grammar pilots where supported. Record checkpoint lineage, context, KV format and runtime. Add independent acquisitions before making a deployment recommendation based on energy differences.

**31. What is the biggest weakness today?**

The current roster has many Q4 settings but incomplete same-model precision ladders and limited independent repetition. Energy scopes differ across devices, M4 thinking-on mixes sessions, RTX had a short warmup and transfer overlaps, and telecom has only 20 tasks. These limit causal and general deployment claims while still allowing useful baseline observations.

**32. What would count as a convincing final result?**

A frozen policy or adapter-selected configuration that lowers energy per success relative to its matched baseline, satisfies a predeclared quality-loss bound and resource limits, and repeats under controlled conditions on protected tasks. Report trade-offs and inconclusive cases rather than only the best point.

\newpage

# Numerical reference for questions

The tables below are regenerated from the same presentation data. Values are rounded for reading; source CSVs retain precision. Every complete row uses 150 tasks. Energy remains scoped by device.

## Complete baseline and primary budget

| Setting | Passes | Accuracy | Run J/task | J/success | Peak GiB |
| --- | --- | --- | --- | --- | --- |
| M4 LFM QAD | 103/150 | 68.7% | 552 | 803 | 1.92 |
| M4 Granite | 108/150 | 72.0% | 1,991 | 2,765 | 3.52 |
| M4 MiniCPM | 98/150 | 65.3% | 1,370 | 2,096 | 2.29 |
| M4 MiniCPM off | 77/150 | 51.3% | 191 | 372 | 2.30 |
| RTX LFM PTQ | 100/150 | 66.7% | 1,236 | 1,854 | 2.21 |
| RTX LFM QAD | 106/150 | 70.7% | 1,372 | 1,941 | 2.21 |
| RTX Granite | 107/150 | 71.3% | 4,369 | 6,125 | 3.67 |
| RTX MiniCPM | 100/150 | 66.7% | 3,552 | 5,328 | 2.42 |
| RTX Nemotron | 93/150 | 62.0% | 2,341 | 3,776 | 3.28 |

Mean task time includes the task's model and local orchestration path. It excludes model loading and the separate warmup. It should not be read as a promised end-to-end deployment service time.

## Task-energy distributions

| Setting | Valid n | Average J | Median J | p90 J |
| --- | --- | --- | --- | --- |
| M4 LFM QAD | 150 | 551.6 | 90.1 | 1,657.6 |
| M4 Granite | 150 | 1,990.7 | 241.6 | 6,270.8 |
| M4 MiniCPM | 150 | 1,369.6 | 223.3 | 5,054.3 |
| M4 MiniCPM off | 150 | 191.1 | 46.4 | 456.0 |
| RTX LFM PTQ | 147 | 1,258.3 | 210.4 | 3,659.0 |
| RTX LFM QAD | 147 | 1,396.3 | 207.9 | 4,250.0 |
| RTX Granite | 150 | 4,367.2 | 583.0 | 15,000.1 |
| RTX MiniCPM | 146 | 3,646.2 | 770.4 | 14,637.4 |
| RTX Nemotron | 150 | 2,336.4 | 262.4 | 6,629.5 |

RTX values in this table use valid task windows only. They exclude between-task gaps and therefore have a different boundary and, for three settings, a different denominator from the primary full-sequence budget. All M4 task energies have coverage 150/150. Failure energy remains included wherever measured.

## Task-latency distributions

| Setting | Average s | Median s | p90 s |
| --- | --- | --- | --- |
| M4 LFM QAD | 45.63 | 7.49 | 138.20 |
| M4 Granite | 195.69 | 20.20 | 630.39 |
| M4 MiniCPM | 127.98 | 26.72 | 464.34 |
| M4 MiniCPM off | 20.77 | 5.10 | 49.38 |
| RTX LFM PTQ | 4.13 | 0.71 | 12.13 |
| RTX LFM QAD | 4.58 | 0.67 | 14.09 |
| RTX Granite | 14.59 | 1.92 | 50.09 |
| RTX MiniCPM | 12.01 | 2.71 | 48.77 |
| RTX Nemotron | 8.03 | 0.91 | 22.63 |

## M4 output volume and decode speed

| M4 setting | Output avg / med / p90 | Reasoning share | Decode tok/s avg / med / p90 |
| --- | --- | --- | --- |
| LFM QAD | 1,766 / 288 / 5,678 | 86.8% | 50.0 / 49.8 / 54.1 |
| Granite | 3,635 / 511 / 12,221 | 89.0% | 27.4 / 29.5 / 31.4 |
| MiniCPM | 3,979 / 911 / 15,375 | 96.4% | 36.8 / 36.8 / 39.4 |
| MiniCPM off | 357 / 136 / 643 | 0.0% | 42.1 / 41.3 / 51.3 |

Reasoning share is a ratio of summed token counts. Decode triples aggregate per-task median decode rates. Neither is a universal model constant.

## RTX task-family success counts

| RTX setting | Single-turn | Multi-turn | Telecom strict | Overall |
| --- | --- | --- | --- | --- |
| LFM PTQ | 85/100 | 15/30 | 0/20 | 100/150 |
| LFM QAD | 88/100 | 18/30 | 0/20 | 106/150 |
| Granite | 88/100 | 15/30 | 4/20 | 107/150 |
| MiniCPM | 90/100 | 7/30 | 3/20 | 100/150 |
| Nemotron | 78/100 | 14/30 | 1/20 | 93/150 |

The overall score follows the 100/30/20 mixture. These slices explain how a model with zero telecom strict passes can still have a high overall score.

## Telecom replay diagnostic

| RTX setting | Strict passes | ENV-only diagnostic |
| --- | --- | --- |
| LFM PTQ | 0/20 | 15/20 |
| LFM QAD | 0/20 | 14/20 |
| Granite | 4/20 | 4/20 |
| MiniCPM | 3/20 | 5/20 |
| Nemotron | 1/20 | 4/20 |

Strict success is the accuracy input. ENV-only replay bypasses termination gating and excludes ACTION/COMMUNICATE requirements; do not add it to strict passes or report it as the benchmark success rate.

## Partial Qwen data

Qwen3-8B has 108 recorded attempts, including the cutoff-marked attempt. Its full 150-task evaluation is incomplete. The exact 100-task single-turn slice finished: 84 successes, approximately 977.60 sequence J/task, 3.26 seconds mean task latency and 7.10 GiB observed GPU-process peak. Compare it only with the same 100-task slice. These values do not belong in the complete 150-task frontier.

## Safer wording when explaining results

| If you are about to say… | Say this instead |
|---|---|
| “LFM is best.” | “LFM is attractive under these measured cost/memory and quality requirements.” |
| “The models are equally accurate.” | “The observed scores are close; equivalence is not established.” |
| “QAD works better.” | “QAD has a small observed quality gain with higher mean cost; the paired test is inconclusive.” |
| “M4 beats RTX on energy.” | “Each device has its own labelled cost/quality frontier.” |
| “Q4 saves this much energy.” | “This configuration has this cost; matched same-model bit-width experiments are next.” |
| “The 14 telecom cases passed.” | “14 reached the relaxed environment goal; official strict passes remained zero.” |
| “We measured total system energy on RTX.” | “We measured gross GPU-board energy; host CPU energy is excluded.” |
| “The residual predicts any device.” | “It is an accounting remainder for these observations.” |
| “Three repeated passes give three times the accuracy sample.” | “They repeat the same task IDs and help assess acquisition variability.” |
| “The adapter has found the optimal policy.” | “The collection workflow exists; validated automatic policy selection is proposed.” |

\newpage

# Rehearsal and question handling

Practise the quoted scripts while opening the matching slides. Spend the most explanation time on the objective, measurement boundary, architecture overview and frontier. For each plot, name the axes or units, point to one concrete comparison, state its implication and retain the relevant qualification.

For questions, start with a direct sentence and then give one number or methodological fact. For example: “No, QAD is not established as more accurate here: the paired result is 13 versus seven discordant tasks, p=0.263.” If the question asks about a measurement we have not made, name the required experiment rather than invent an estimate.

Useful page anchors: **3** benchmark and coverage; **4** measurement boundaries; **5** architectures; **6** frontier and uncertainty; **7** cache formula; **8** output and tails; **9** thinking pilot; **10** adapter and telecom; **11** full table; **12** QAD/PTQ; **13** historical runtime result; **14** plan; **15** conclusion.

Before presenting, confirm that you can explain these without looking: 150-task composition; full-run versus task-window energy; strict versus ENV-only telecom success; why the KV ratio is five; what mean/median/p90 each answer; why p=0.263 does not prove equivalence; and which proposed capabilities remain to be validated.

# Source map and reproducibility

This handbook is tied to the final deck through its SHA-256 fingerprint in `handbook-validation.json`. It uses the slide titles/timings, frozen presentation summaries, raw task-family outcomes and pinned architecture snapshots. No model inference or additional GPU acquisition is performed to build it.

## Local evidence

- `../presentation.pdf` and `../presentation.pptx`: the exact 15-slide presentation.
- `../data/m4-summary.csv`, `rtx-summary.csv`, `task-distributions.csv`: complete configuration budgets and distributions.
- `../data/model-architectures.json` and `../sources/model-architecture/`: pinned architecture definitions and provenance.
- `../data/verified-statistics.json`: paired discordances and cross-device agreement.
- `../../../results/phase1-rtx-20261027/`: raw RTX tasks, configuration summaries, archives and telecom replay diagnostics.
- `../../../results/2026-10-27_phase1_m4/tasks.csv`: raw M4 table; the presentation uses `in_subset=True`.
- `../../../benchmarks/phase1/README.md`: task composition, source pins and eligibility rules.
- `../SOURCE_AUDIT.md`: corrections and interpretation limits retained in the presentation.

Paths above are relative to this handbook directory; the packaged copies of summaries are self-contained. Source archives remain in the repository. The summary statistics and pairings describe the frozen presentation data, rather than later team updates.

## Team documents and primary references

**Team documents:** [Findings catalog (D1)](https://docs.google.com/document/d/10nwy946ROw9srWaLKQCwGfziU9msv7cj0ngUmqfssq8/edit?usp=sharing); [Project report (D2)](https://docs.google.com/document/d/11t9Ai2VkbXcfCjNNIYzBhWW7KlPUKTPwD33CeLVrjbE/edit?usp=sharing); [Background and Q&A (D3)](https://docs.google.com/document/d/1i9SlxgVy3P4Kkug7m3wsC1PFyLOcKaz5YGOybXgH-OI/edit?usp=sharing); [Literature review (D4)](https://docs.google.com/document/d/1-uiw0CWPOKGzt6Tpow6w0wXAB_ucEDArjrNoQ8AsOFk/edit?usp=sharing).

**Related work:** [ML.ENERGY (R1)](https://arxiv.org/abs/2505.06371); [BFCL (R2)](https://gorilla.cs.berkeley.edu/leaderboard.html); [tau-squared-bench (R3)](https://arxiv.org/abs/2506.07982); [s1 budget control (R4)](https://arxiv.org/abs/2501.19393).

**Pinned model configurations:** [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B/blob/f97400052a43d642bbc6e9975e2397e3ae6a6b52/config.json); [LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B/blob/b212e75975bbda9676a94d3cb7b2ca25b65fed48/config.json); [Granite 4.2 3B](https://huggingface.co/ibm-granite/granite-4.2-3b/blob/4e9c275e232f10211ec88644d106a1f6a1b60e06/config.json); [Nemotron 3 Nano 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f/config.json); [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json).

**Formats and artifact labels:** [llama.cpp quantization documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md); [LiquidAI PTQ/QAD definitions](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF).


Model architecture links point to exact pinned checkpoint revisions. Background definitions of quantization and vendor artifact labels are supported by the quantization documentation and model cards. Published vendor performance numbers are not substituted for our measured task results.
