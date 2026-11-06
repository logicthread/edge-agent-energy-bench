# Evaluation 1 — speaker notes

12 main slides; 10 minutes. Four backup slides are for questions.

## 01. Which quantization should an agent use?

Time: 25 seconds.

Open with the decision: for this device and workload, which model configuration completes useful tasks within our resource budget? We built a shared measurement workflow and completed deployment baselines on M4 and RTX. Today we show evidence, limitations and the next controlled experiment. The roster and agent workload evolved from the original perplexity proposal.

## 02. Equal accuracy can hide a 2.9× energy gap.

Time: 50 seconds.

These are two measured configurations on the same GPU and task list. MiniCPM Q4 and LFM PTQ Q4 each succeed on 100 of 150 tasks, yet their average sequence energies differ by 2.87 times. This is a cross-model deployment comparison, not evidence that one quantizer is causally superior. Our goal is to choose using accuracy, energy, latency and actual memory. The contribution is the device-aware integration and auditable selection process; no new quantization algorithm is claimed.

## 03. One adapter. Two device stacks. Auditable choices.

Time: 55 seconds.

Read the pipeline left to right. Detect the device and available memory; select a compatible runtime and checkpoint; execute the frozen workload; pair checker outcomes with counter-based energy, latency and memory; then filter feasible points and compute a frontier. Detector/configuration, worker-based execution and reporting exist. The current hardware adapter has legacy roster mappings, so fully wiring this roster into automatic recommendations remains work. Device compatibility and sensor scope are explicit. No mixed layer quantization is included in this campaign.

## 04. 150 tasks, one scoring contract.

Time: 55 seconds.

The original proposal used perplexity as the quality anchor. The current agent study uses official task checkers because useful tool execution is our outcome. The frozen workload contains 100 BFCL single-turn, 30 BFCL multi-turn, and 20 tau2 telecom solo tasks. Upstream live category names denote static datasets here, not live internet use. Tools and simulators run locally. Identical IDs, greedy decoding and 16K context apply. Energy is paired with the same task configuration. Successes per total energy includes energy spent on failed tasks. Scope boundaries differ by device and must remain separate.

## 05. The deployment baseline is complete. The precision ladder is not.

Time: 45 seconds.

The table shows completed baseline measurements in the shared study. Five RTX configurations and three M4 quantized deployments have all 150 tasks; M4 MiniCPM has an extra thinking-off setting. Qwen is partial and excluded from the primary ranking, although all 100 single-turn tasks completed. No RTX BF16 or Q8 accuracy acquisition completed. So the deployment baseline is real, but the causal precision effect remains unmeasured. Local checkpoint downloads do not count as experiments.

## 06. LFM defines the low-cost end of the observed frontier.

Time: 65 seconds.

The dashed line is the observed accuracy–energy frontier across these deployments. LFM PTQ is cheapest at 1236 J/task; LFM QAD has 70.7 percent success at 1372 J; Granite reaches 71.3 percent at 4369 J. Granite succeeds on just one more task than LFM QAD while using 3.19 times its energy. We do not claim the tiny accuracy difference is significant. These task intervals do not measure energy uncertainty or acquisition-to-acquisition variation. Cross-family points help choose deployments; isolate quantization effects only within a matched model.

## 07. The efficient deployments also use less time and memory.

Time: 40 seconds.

Here we keep latency and memory separate rather than mixing units into one score. LFM uses 4.13 to 4.58 seconds per task and 2.21 GiB process memory; Granite uses 14.59 seconds and 3.67 GiB. Memory is the running configuration peak, sampled after loading. It is not a per-task allocator maximum or the checkpoint file size. The chosen deployment must satisfy the actual memory and latency limits before energy ranking.

## 08. LFM QAD buys 6 more successes for about 11% more energy.

Time: 55 seconds.

The useful matched pair we already have is published LFM PTQ versus QAD in the same Q4_0 format. QAD gains 4 percentage points, with energy up 11.0 percent and latency up 11.0 percent, memory unchanged. Pairing reveals 13 QAD-only successes and 7 PTQ-only successes. The exact two-sided McNemar probability is approximately 0.263, so treat the accuracy gain as a pilot signal rather than established superiority. QAD artifacts do not establish controlled same-data PTQ versus QAT training.

## 09. Thinking changes the frontier—even with the same weights.

Time: 55 seconds.

This is the teammate’s M4 evidence. MiniCPM thinking-off yields 51.3 percent at 191 J/task; thinking-on yields 65.3 percent at 1370 J. LFM QAD gives 68.7 percent at 552 J, Granite 72 percent at 1991 J. The on/off effect is preliminary because MiniCPM thinking-on spans sessions and the later session charged from 43 percent battery. Thinking-off was extracted from the earlier 400-task run on exactly these IDs. These scope and thermal conditions prevent a clean causal energy claim. M4 is idle-subtracted SoC plus DRAM; RTX is gross GPU board, so show separate panels and avoid cross-device joule ratios.

## 10. A valid tool call is part of task accuracy.

Time: 50 seconds.

The heatmap shows strong single-turn scores but lower multi-turn and telecom performance. A diagnostic replay found LFM PTQ reached the correct environment goal in 15 of 20 telecom tasks while strict success remained zero. Tau2 solo requires the done tool call; natural-language endings fail. ENV-only bypasses termination gating and ignores ACTION and COMMUNICATE requirements, so we do not change primary accuracy. This motivates an ablation of constrained tool-call output on development tasks, followed by frozen held-out evaluation.

## 11. Finish the ladder, then test the adapter’s decision.

Time: 65 seconds.

First prioritize LFM BF16, Q8, PTQ Q4 and QAD Q4; then MiniCPM F16/Q8/Q4 and Granite BF16/Q8/Q4. Finish each model matrix before widening. Keep checkpoint lineage, tokenizer, workload, context, cache and runtime controlled. Some published GGUF precisions may not derive from an identical source revision, so verify manifests and make conversions from the same pinned source if needed. Then test thinking/output budget and tool-call constraints as separate factors. Use only development tasks to pick rules; freeze the rule and evaluate on untouched tasks. Current subset data are exploratory and must not masquerade as held-out selector validation. Batch size remains one for sequential interactive agents; concurrency is a later extension of the original proposal.

## 12. A defensible result is a feasible choice with uncertainty.

Time: 40 seconds.

Close with the key rubric question. The proposed approach should complete more useful work per joule than a full-precision default while staying inside declared accuracy, latency and memory limits. The baseline must use the same model and held-out tasks. Predeclare the allowed accuracy loss and latency budget for the deployment; do not pick them after looking at test results. Use paired task uncertainty and independent acquisition variation. The 150-task pilot may be unable to resolve a small quality tolerance; then expand the disjoint test set or report inconclusive. Current contribution is a functioning pipeline and measured deployment baseline. Same-model precision evidence and validated automatic selection are next.

## 13. Every completed RTX point, with all four metrics.

Time: 0 seconds (backup).

Qwen Q4 is partial: 108 attempted, including the cutoff-marked final attempt; all 100 single-turn tasks completed, 84 successful. It is excluded from the 150-task ranking. MiniCPM Q8 was queued but not started.

## 14. The same task list does not make energy boundaries equal.

Time: 0 seconds (backup).

The RTX sequence total includes GPU idle during local CPU tools and the gaps between task records. It excludes model load, warmup and host CPU energy. Per-task energies have coverage 146/150 for MiniCPM, 147/150 for each LFM and 150/150 for Granite/Nemotron. Longer sequence totals are validated independently and do not impute missing short-window readings. M4 uses lag-corrected above-idle PSTR and lifetime-max process physical footprint.

## 15. Separate task uncertainty from acquisition variability.

Time: 0 seconds (backup).

Strict accuracy is successes divided by scheduled tasks for complete configurations. Wilson intervals quantify marginal binomial-style task uncertainty only for the sampled workload; they do not correct for sampling design or represent hardware repeats. Paired bootstrap or exact McNemar checks use matched task outcomes. LFM PTQ/QAD has discordance 13 versus 7, exact two-sided p about .263. Use independent loads/acquisitions for energy and thermal uncertainty. Do not inflate n by rerunning greedy inference on the same tasks.

## 16. The claims stop where the measurements stop.

Time: 0 seconds (backup).

Repository snapshot 3680648. Raw RTX archives and SHA receipts are tracked. Figures are reproducible with build.py. Full-precision checkpoints downloaded locally are not completed experiments. No inference Nsight performance claim is made in this campaign. The older proposal had batch/perplexity questions; this task-level agent study keeps batch one and task success primary, with mechanism profiling and concurrency deferred.
