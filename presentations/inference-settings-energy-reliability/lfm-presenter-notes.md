# LFM M4 additions — presenter notes

Press **P** in the HTML presentation for presenter view. These 5 slides appear immediately before the original closing slide.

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
