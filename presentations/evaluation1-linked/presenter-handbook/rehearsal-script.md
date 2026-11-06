# Ten-minute presentation script

Use with the final 15-slide deck. Read the scripts and allow time to point at the plots.

## Slide 01 — Energy per successful agentic task

25 seconds.

> We study how much energy and memory small local language models need to complete tool-using tasks. Our main measure is joules per successful task, subject to quality, latency and memory limits. We have a completed baseline on an Apple M4 laptop and an RTX Blackwell workstation. Today I will explain the results and the experiments they motivate.

## Slide 02 — Optimize the completed task—not just the next token.

45 seconds.

> Consider a simulated request to restore a phone's cellular internet. The agent may inspect settings, call tools and verify the result. Generating a plausible explanation does not necessarily solve that task. We count strict task successes and divide the energy spent across all attempts by the number of successes. This keeps the cost of failures visible. Our contribution combines that outcome check with energy, latency, memory and hardware-aware deployment choices.

## Slide 03 — A realistic published-Q4 baseline, already measured.

45 seconds.

> Every complete setting uses the same frozen subset: 100 BFCL single-turn, 30 BFCL multi-turn and 20 tau-squared telecom tasks. We use llama.cpp, one inference slot, a 16K context and an f16 key/value cache, with greedy generation and thinking enabled where supported. Four M4 settings and five RTX settings finished all 150 tasks. Qwen's RTX run is partial, so it is excluded from the complete-setting frontier. These are our subset results, not upstream leaderboard scores.

## Slide 04 — Define the boundary before comparing the joules.

40 seconds.

> On the M4, we integrate the PSTR system-power signal over each task, correct its lag and subtract a measured idle baseline. It can include display and SSD power. On RTX, we use the cumulative GPU-board energy counter across the complete task sequence, including gaps but excluding host CPU energy. M4 memory is a process physical-footprint peak; RTX memory is a sampled GPU-process peak. These boundaries support separate device comparisons.

## Slide 05 — Five models, three architecture families.

65 seconds.

> We cover three architecture families. MiniCPM5, Granite 4.2 and Qwen3 are dense Transformers. LFM2.5 combines 22 short-convolution blocks with eight attention blocks. Nemotron 3 Nano 4B combines Mamba-2, attention and MLP stages, with only four attention stages. Attention stores key/value vectors for the context, while the hybrid components maintain other state. The table shows that attention-only cache can range from a quarter of a GiB to 2.25 GiB at our 16K setting. These are computed cache components, not total measured footprints. Qwen's current task results remain partial.

## Slide 06 — The same useful tradeoff appears on both devices.

60 seconds.

> Read each panel independently. Moving left means lower mean energy; moving up means more strict successes. On M4, LFM QAD gets 68.7% at about 552 joules per task, versus Granite's 72% at about 1,991. On RTX, the corresponding numbers are 70.7% at 1,372 joules and 71.3% at 4,369. LFM therefore offers substantially lower observed cost for a modest observed score difference. The cheapest settings differ by device. The accuracy intervals do not establish equivalence, and this pilot still needs repeated energy acquisitions.

## Slide 07 — KV cache makes architecture a deployment decision.

40 seconds.

> The model file is only part of its working memory. The bars add approximate weights, analytically computed f16 attention cache at 16K, and the remainder needed to match measured footprint. LFM's attention cache is 0.25 GiB and Granite's is 1.25 GiB. Both have eight KV heads of dimension 64; Granite has 40 attention layers while LFM has eight. That is the fivefold difference. The residual is accounting, rather than a universal predictor.

## Slide 08 — Reasoning accounts for 87–96% of generated tokens.

45 seconds.

> Across the three thinking-on M4 configurations, reasoning accounts for 87–96% of all generated tokens. The typical task is much shorter than the average: for LFM the median output is about 288 tokens, the mean 1,766 and p90 5,678. The decode-rate panel also varies by model. A small number of long tasks dominate cost: the most expensive 10% consume about half of the task energy. This motivates carefully tested reasoning budgets and investigation of long trajectories.

## Slide 09 — Thinking improves success, but costs 7.2× the energy.

40 seconds.

> For the same MiniCPM Q4 weights on M4, thinking raises successes from 77 to 98 out of 150: a 14-percentage-point gain. Mean task energy rises from 191 to 1,370 joules, about 7.2 times, and energy per success rises from 372 to 2,096 joules. Median and p90 also rise substantially. This is a useful pilot, with a session and charging-condition caveat. It motivates testing intermediate thinking budgets under matched conditions.

## Slide 10 — Use the measured frontier, then reduce wasted work.

55 seconds.

> The adapter detects hardware and available memory, configures a compatible model/runtime pair, profiles strict success and resource cost, and exposes feasible Pareto choices. The current infrastructure already collects and reports these measurements; validated automatic policy selection is still proposed. Our evidence points to three levers: reasoning budgets, better tool-protocol compliance, and context-state storage. We will change one factor at a time, followed by matched per-model precision ladders.

## Slide 11 — Choose feasible quality first, then minimize J/success.

35 seconds.

> First exclude settings that fail the quality, memory or latency requirement; then compare energy per success among the feasible choices. The table keeps the full-run energy budget separate from per-task energy distributions, and reports average, median and p90 latency. MiniCPM off is cheap but much less accurate. LFM PTQ has the lowest RTX energy per success, while QAD and Granite offer higher observed accuracy. Small accuracy gaps still need uncertainty analysis.

## Slide 12 — QAD improved observed accuracy, but did not save energy.

30 seconds.

> On RTX, LFM QAD gets 106 successes versus PTQ's 100. Both use Q4_0 and about 2.21 GiB of measured GPU-process memory. QAD's full-run energy per task is 11% higher and its energy per success about 4.7% higher. The paired quality test gives p equals 0.263, so the small observed gain is not established by this pilot. These are vendor artifacts; we did not control their training data or compute.

## Slide 13 — A smaller format can lose if the runtime executes it poorly.

25 seconds.

> This is an earlier decoder microbenchmark on a different five-model roster. Each point compares a four-bit configuration with its own runtime's 16-bit baseline. PyTorch MPS NF4 used more decode energy in these measurements, whereas llama.cpp and MLX reduced it. The lesson is to benchmark the implemented execution path. This historical plot does not establish a precision benefit on our current agent tasks.

## Slide 14 — Complete the core comparison before expanding scale.

30 seconds.

> First test supported thinking budgets, structured tool output and KV precision independently. Then complete each model's matched 16-bit, Q8 and Q4 ladder, starting with LFM. Keep checkpoint lineage, runtime and task IDs controlled. We will assess energy per success together with strict accuracy, tail latency and peak memory. Broader experiments such as speculation, concurrency and native low-precision kernels follow that core comparison.

## Slide 15 — More checked work per joule, within a real memory budget.

20 seconds.

> We have a completed baseline of nine settings with strict task outcomes and resource measurements. Next we will test whether hardware-aware configuration reduces energy per success within declared quality, latency and memory limits, using paired tasks and repeated acquisitions.

