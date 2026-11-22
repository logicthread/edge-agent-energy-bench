# Presenter notes — revised presentation

Numbering follows the revised top-level deck. Original slides 10–13 now appear as 11–14; their scripts and attached deep dives are shortened per build.

## 1. How Inference settings change energy cost and reliability with hardware constraints

[Opening]
This study asks how inference settings change energy cost and reliability when the model must run within a hardware budget. The target is a useful tool-calling agent, evaluated by successful tasks, latency, memory and energy.

We will first separate the mechanisms that consume energy. Then we will connect the configuration controls to hypotheses and to a controlled evaluation. Prompt history and the KV cache are cleared for each task, so cross-task accumulation is not part of this experiment.

Measured LFM M4 results are now appended before the closing slide. They cover ST200 in ten settings and MT50 in two settings; six evidence slides include their sources and limitations.

## 2. Why Edge Models?

[Parameter efficiency]
For bounded local tools, a smaller, suitably capable model can be a better fit than a much larger general model. The 10–50 times comparison is conditional on an equivalently larger active dense parameter count and matched weight precision, not a measurement of undisclosed frontier architectures. Quantization and KV/runtime headroom determine whether a particular configuration fits an 8–16 GB device.

[Energy and thermals]
At low batch sizes, weight and cache traffic can matter greatly. Smaller stored weights motivate an energy hypothesis; whole-task measurements must still establish the actual benefit.

[Local loops]
Sub-second here refers to local tool dispatch, not our measured model task latency. LFM whole-task means are several seconds, and MT timeouts are much longer. Local execution removes cloud round trips but does not freeze local tool APIs unless we pin them.

[Data and reasoning]
Keeping data and tools on-device supports locality. Extra reasoning should be justified by a task-quality gain.

Source: Pope et al., Efficiently Scaling Transformer Inference, https://arxiv.org/abs/2211.05102. The numeric weight-traffic ratio is a size-based illustration, not a result quoted from that paper.

## 3. What Can Help Make Edge Agents More Effective?

[Token-aware RL]
GRPO is a training approach; the tool-sandbox reward with correctness and token penalties is our proposed adaptation, not a measured result of this project. Keep training and inference energy accounted for separately. Source: DeepSeekMath, https://arxiv.org/abs/2402.03300.

[Adapters and weight space]
LoRA can change behavior with a compact delta while preserving the loaded base. Less than 50 MB is a recipe target, not a universal adapter size. Weight patching remains a separate changed-model intervention and switching costs must be measured. Sources: LoRA, https://arxiv.org/abs/2106.09685; S-LoRA, https://arxiv.org/abs/2311.03285.

[Grammar and schemas]
Grammar engines constrain supported output syntax. They do not guarantee the right function, semantically correct arguments, or successful completion when a token limit interrupts generation. Pruning schemas also risks hiding a required tool. Sources: https://github.com/mlc-ai/xgrammar and https://github.com/dottxt-ai/outlines.

[Escalation and history]
A local-to-larger-model cascade needs calibrated uncertainty, including missed failures and routing costs. Pruning/compression can reduce context growth but must preserve task state and account for off-device data if escalation leaves the device. Source for cascades: FrugalGPT, https://arxiv.org/abs/2305.05176. These four directions were not evaluated in the LFM campaign.

## 4. High-Level Breakdown of Energy Components for tool calling agents

[Energy components]
Each task starts with a fresh prompt and cleared conversation history and KV cache. The model weights may remain loaded; clearing the cache does not mean unloading the model.

Follow the flow from prompt processing to reasoning and tool-call generation, then to tool execution and waiting. If the task continues over several tool interactions, its history and cache can grow within that task. They do not carry into the next task.

[Next: memory footprint]
The memory footprint has three broad parts: stored weights, task-local KV cache and runtime allocations such as activations, workspaces or a draft model. Memory capacity and memory traffic influence execution; the cards are not separately measured energy percentages.

[Next: reset boundary]
The formula is a capacity estimate. Measure actual peak memory and integrate energy over the declared task window. This slide combines the original energy and memory introductions.

Source: Liu et al., KIVI, https://arxiv.org/abs/2402.02750. Task resets are specified by the project owner.

[Maximum cache capacity]
M_max_KV_size denotes the configured maximum KV-cache allocation, rather than the occupied cache at one instant. The capacity estimate is weights plus maximum KV capacity plus runtime memory; actual process peaks remain measured separately.

## 4 · optional deep dive. KV memory depends on attention structure

[Optional deep dive: task-local KV cache]
This is the memory required by the attention keys and values retained within a task. Batch size, cached tokens, attention layers, KV heads, head width and storage precision determine the basic tensor-size estimate. The factor of two accounts for keys and values.

Advance through the workload, architecture and storage groups. Add scale metadata and allocation overhead when comparing the estimate to measured resident memory. Grouped-query attention changes KV-head count; hybrid attention and sliding windows require a layer-specific sum.

The cache and prompt history are cleared between tasks in this study. A long multi-turn task can still build up substantial state before that reset.

Return to the energy-components slide.

## 5. Published evidence: redundant thinking has a cost

[Arithmetic example]
Chen and colleagues report the 1,953% comparison for one simple arithmetic prompt, not an average across an entire agent benchmark.

[Next: benchmark intervention]
Their QwQ-32B-Preview result concerns an overthinking-mitigation method on MATH500. It motivates testing shorter reasoning, but does not measure our tools, hardware or energy.

[Next: method]
SimPO is Simple Preference Optimization. The paper forms preferred responses from First-Correct Solutions plus one additional correct solution, and trains the model to prefer efficient reasoning traces. Your verification wording refers to this retained reflection; the published name is FCS+Reflection. This is post-training, not access to test answers during inference.

[Next: takeaway]
Keep the experimental scope attached to each number. We still need our own success and energy measurements.

Reference: Xingyu Chen et al. (2025), Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs. arXiv:2412.21187v2, Introduction and Figure 1(a,b). https://arxiv.org/html/2412.21187v2

Method sources: https://arxiv.org/html/2412.21187v2 (sections 3.1–3.3); https://arxiv.org/abs/2405.14734.

## 6. High Impact Energy Levers

[Thinking control]
The first control changes how much reasoning the model generates.

[Next: hesitation suppression]
The second targets behavior such as repeated reconsideration. We need to define the exact implementation before testing it.

[Next: speculation]
Speculative decoding proposes tokens cheaply and verifies them with the target model.

[Next: KV tuning]
Cache tuning changes how history is stored, or how much history is retained. Those interventions can affect quality differently.

[Next: FlashAttention]
FlashAttention targets attention memory traffic rather than the meaning of the response.

[Next: shared target]
These are different mechanisms, but they all face the same test: do they reduce energy for useful completed tasks? We can open the deep dives if the room wants the attention or speculation details.

## 6 · optional deep dive. FlashAttention reduces attention IO

[Optional deep dive]
FlashAttention is an exact attention algorithm designed around memory IO. It processes tiles of queries, keys and values and reuses fast on-chip storage, avoiding the same full attention-matrix traffic as a standard implementation.

[Next: deployment caveat]
The mechanism is well motivated, but its published results should not be relabeled as our edge inference results. Backend support, kernel selection, sequence length and precision all matter. Prefill and decode can show different gains, and reduced IO does not itself establish lower whole-task energy.

[Return to the parent slide when finished]

## 6 · optional deep dive. Draft cheaply, verify with the target

[Optional deep dive]
A draft model proposes candidate tokens. The target evaluates them, accepts an appropriate prefix and corrects rejected proposals. Exact speculative sampling is designed to preserve the target distribution under the algorithm's assumptions.

[Next: diagnostics]
That guarantee is not a free energy saving. The draft model consumes compute, memory and bandwidth, and verification has a cost. We should log acceptance, target calls, draft overhead and peak memory. Heuristic implementations may also differ from exact speculative sampling.

The experiment asks whether accepted progress repays this extra work on our particular device and task distribution.

[Return to the parent slide]

## 7. Target the Savings, Watch the Failure Mode

[Read across the table]
We want to write down our predictions before looking at the measurements. Less thinking should reduce generated work, but may also reduce task success. Suppressing hesitation could shorten traces while increasing premature decisions.

Speculation may improve decoding time, but only if accepted tokens repay the draft and verification overhead. KV quantization should reduce cache storage, but precision loss or conversion cost could offset the gain. FlashAttention reduces attention IO, but practical gains depend on the kernel and workload.

[Next: takeaway]
These are hypotheses. Each needs a measurable mechanism and a condition that could prove it wrong. An unexpected result is useful if we can explain it from the diagnostics.

## 8. Change One setting at a time, hold the rest fixed

[Pin all other knobs]
First lock the model, weights, runtime, template, workload and limits, plus every other inference knob.

[Change one knob]
Change exactly one setting and verify that the runtime actually applies it. Everything else stays fixed.

[Pair the tasks]
Compare the same task IDs and keep failure energy. Independently repeated, matched runs are the confirmation step; this campaign did not supply those repeats.

[Dependency]
Quantized V requires Flash Attention here. To study KV precision, hold FA on and use S4 as the control. Separate later combinations from the one-factor study.

## 9. Knob crossings: measured configurations and untried ideas

[Measured crossings]
We completed lookup plus FA, quantized KV plus FA, lookup plus q8 KV plus FA, and lookup plus 8K context plus FA, with its no-lookup 8K control. Read the table as measured scores, not an assertion that the combinations saved energy.

[Rejected admission]
The lookup-plus-q4 combination failed development equivalence and has no ST200 evaluation result.

[Untried combinations]
Three interesting next questions are schema pruning with q8+FA, history compaction with 8K+FA for multi-turn tasks, and thinking off with lookup on a model supporting a native off switch. All are proposals, not measurements.

[Controls]
Keep the constituent controls and the original strict checker. Charging-policy differences confound two of the measured mixture energy contrasts. New evaluation needs separate authorization; nothing is launched by this presentation update.

## 10. Count the energy of failures too

[Point to the numerator]
This metric counts the energy of all attempts, including failures. The denominator counts the tasks that succeed. It describes the aggregate energy spent for each delivered success under our declared execution policy.

[Next: supporting metrics]
We should report energy per attempt and task success rate alongside it. Otherwise the ratio can hide whether a change came from cheaper execution or from a different success rate.

[Next: paired analysis]
We can also compare energy on tasks both configurations pass. That helps isolate execution efficiency, but it selects an easier or different task subset and cannot replace the full-set result.

If no task succeeds, this ratio is undefined. Retries and timeouts also need an explicit accounting rule.

## 11. Evaluation metrics: success, energy, latency and memory

[Build 1 · Reliability]
Start with strict task success and failure types.

[Build 2 · Energy]
Count energy for all attempts, including failures.

[Build 3 · Latency]
Show mean, median and p90 end-to-end latency.

[Build 4 · Memory]
Use measured process footprint, not file size.

[Build 5 · Mechanism]
Tokens and proposal acceptance help explain cost.

[Build 6 · Feasibility]
Select within the required accuracy, latency and memory limits.

## 12. Define the energy measurement boundary

[Build 1 · Scope]
We measure raw PSTR system energy over task windows.

[Build 2 · Baseline]
No idle subtraction; AC power and brightness zero.

[Build 3 · Stability]
The stability gate was waived; temperatures were logged.

[Build 4 · Uncertainty]
Independent repeats are still needed for causal confidence.

[Build 5 · Setup]
mmap is off. These energy values are neither GPU-only nor wall-plug measurements.

## 13. Measured LFM evidence is now available

[Build 1 · Observation table]
Thinking off is unsupported on LFM. KV is compared at fixed FA. Lookup raised observed cost; FA lowered it.

[Build 2 · Transition]
The following tables give ST200 and MT50 separately, with the paired task outcomes.

## 13 · optional deep dive. Preliminary claims need their original logs

[Build 1 · Historical claims]
These draft token and accuracy claims are not the current campaign’s evidence.

[Build 2 · Audit requirement]
They need their own task logs and definitions.

[Build 3 · Literature]
The overthinking example has a cited source.

[Build 4 · Return]
Use the audited LFM tables for our measured findings.

## 14. Compare deployment costs, then prioritize the next experiments

[Build 1 · Match the model]
Compare identical weights, prompts, decoding and scoring.

[Build 2 · Deployment cost]
Check quality, latency and memory first; then compare energy per success.

[Build 3 · Next experiments]
Prioritize matched repeats and multi-turn failures before expanding the matrix.

[Build 4 · Takeaway]
Shared mathematics does not guarantee the same energy ranking.

## 14 · optional deep dive. Weight editing is a separate intervention

[Build 1 · Changed intervention]
Editing weights changes the model, so evaluate it separately.

[Build 2 · Evaluation]
Recheck task success and include adapter or checkpoint switching costs. Return to the roadmap.

## 15. What actually ran: six reference / single-change settings

S0 is the reference configuration: a 16,384-token context, f16 key and value caches, Flash Attention off, and speculation off. Individual changes are compared against this reference.

S4 keeps the S0 configuration and turns Flash Attention on. It tests whether changing the attention implementation improves latency and energy consumption.

S1 lookup keeps the S0 configuration and enables ngram-simple speculative decoding. It tests whether proposing repeated token sequences from the current context reduces generation cost.

The 8K screen keeps the S0 configuration but reduces context capacity to 8,192 tokens. It tests whether a smaller allocated context reduces memory use or execution cost.

All four retain the same LFM QAD Q4_0 weights, thinking-on behavior, task prompts, checkers, decoding settings and output-token limit. f16 KV refers to the key and value cache precision, not the model weights.

Target-verified prompt/history lookup means the runtime looks for repeated token patterns in the current task's prompt and generated history. It uses a three-token lookup key and proposes up to four continuation tokens from a matching occurrence. The full LFM target model checks those proposals and accepts the verified continuation; rejected proposals are not blindly copied into the answer.

This can reduce serial decoding work when proposals are useful, but lookup and verification also have overhead. History means the current task context, not transcripts retained from previous benchmark tasks or configurations.

The frozen configuration used in the actual run was ngram-simple, size_n=3, size_m=4, min_hits=1.

LFM doesn't have a native thinking-off switch.

## 16. Combining the knobs did not produce a free win

C1 config is particularly interesting.

## 17. Quantized KV changes the answer path—not just storage

[Matched kernel control]
In this pinned runtime quantized V requires Flash Attention. Compare q8/q8 and q4/q4 to S4, not to the FA-off S0 if attempting to interpret cache precision. Both K and V are changed; this does not isolate K from V quantization. Numerical changes can alter the generated trajectory and therefore task success.

[Pairing reveals what totals hide]
Compared with the same 200 S4 tasks, q8 gains five successful outcomes without losing a previously successful task. The unadjusted two-sided exact McNemar p-value is 0.0625, so do not claim a statistically established improvement. q4 gains twelve but loses nine, for a net three-pass gain. Its p-value is about 0.6636. A slightly better aggregate score does not mean the same tasks remain reliable. Multiple exploratory contrasts also preclude treating one near-threshold value as confirmatory.

[Cost and memory]
Raw J/success rises from 146.28 for S4 to 152.11 for q8 and 153.21 for q4. The matched post-load current-footprint snapshots in this chart avoid mixing ST+MT lifetime peaks with ST-only peaks. These are measured whole-process footprints, not isolated KV allocations. Lower cache precision can help fit, but is not automatically a better energy-per-success choice.

[Limits]
All are single acquisitions without a full thermal stability gate; task-level significance does not quantify sensor or independent-run repeatability.

[Evidence source]
Source: BENCHMARK_HANDOFF.md; canonical compact exports; analysis-lfm-m4-20261121/findings.json.

## 18. Accepted proposals did not translate into cheaper tasks

[Mechanism]
These results concern prompt/history lookup, not a separate small neural draft model and not every speculative-decoding algorithm. The runtime proposes repeated sequences using ngram-simple with N=3, M=4 and minimum hits one; the target verifies proposals. Accepted/proposed token totals are actual run.json counters. Across these settings acceptance is approximately 38%, which is not an end-to-end speedup metric or a fraction of total task energy saved.

[Observed costs]
S1/S0 has identical task outcomes but mean latency rises 26.43% and mean raw energy rises 31.94%. H1/S4 rises 27.07% in latency and 47.12% in raw energy; H2/KVq8 rises 34.40% and 29.01%; H4/C1 rises 31.07% and 33.23%. H2 loses one success relative to its no-lookup cache control; the other three pairs preserve all pass/fail outcomes.

[Interpretation]
The measurements are consistent with lookup/verification costs failing to amortize in these trajectories, but we have not isolated those overhead components to prove a unique mechanism. Acceptance alone cannot justify enabling the setting. H1 and H2 cross charging-policy groups, so their energy ratios are especially confounded; H4/C1 shares a policy, not a verified identical thermal/charging state. Finite development output equivalence is not a universal bitwise-equivalence proof.

[Practical conclusion]
Keep this specific lookup recipe off as the current reference candidate for this LFM workload, pending independent matched repeats. Do not generalize the result into a claim that all speculation is inefficient.

[Evidence source]
Source: BENCHMARK_HANDOFF.md; canonical compact exports; analysis-lfm-m4-20261121/findings.json.

## 19. What these runs support—and what they do not

[Answer the project question]
The study is about useful completed tasks under energy, latency and memory constraints, not simply faster tokens or smaller weights. S4 is a candidate reference because it has the lowest observed raw energy per successful single-turn task among these ten settings. q8+FA has the highest observed single-turn score and smaller measured post-load footprint, but a higher raw J/success than S4. Selection therefore depends on the deployment accuracy floor and budget, which have not been fixed here.

[Do not overclaim]
This is not an independently repeated, causally isolated factorial experiment. Temperatures were logged but the full steady-state gate was waived. Later mixtures and their 8K control permitted charging; PSTR can include system/charging effects and is neither GPU-only nor wall-plug energy. The sensor-lag assumption was not revalidated in this analysis. Per-task p90 is workload spread, not an error bar on the mean of repeated acquisitions.

[Incomplete intervention coverage]
No native LFM thinking-off experiment or hesitation weight-space transform was completed. The speculation evidence is for target-verified ngram lookup and must not be presented as neural draft-model results. We exclude failed acquisitions, duplicate snapshots, development runs and Qwen from these LFM conclusions.

[Next evidence]
If the operator authorizes new work, independently repeat promising candidates under matched conditions and examine failed multi-turn traces. Current PAUSE and stop instructions stay in force. The present task only reanalyzes committed compact exports, verifies their hashes and derives plots; it does not re-integrate original raw PSTR traces or restart any model process.

[Evidence source]
Source: BENCHMARK_HANDOFF.md; canonical compact exports; analysis-lfm-m4-20261121/findings.json.

## 20. Optimize the successful task

[Closing]
The central takeaway is to optimize the successful task. Fewer tokens, faster decoding or a smaller model can each be useful, but none alone establishes a better deployed agent.

We need a configuration that completes the required work reliably, fits the device and respects the latency limit. Within that feasible set, task energy becomes an actionable objective.

The study is designed to connect mechanisms, predictions and measurements so that an unexpected result can teach us something, rather than merely reorder a leaderboard.

Thank you. Which configuration would you deploy, and what evidence would change your mind?
