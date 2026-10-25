# Quantization analysis — 18 October 2026

Validated configurations: **96**. Raw statuses: `{"complete": 96}`. Bad/incomplete/unsupported cases: **0**.

Quality-frontier eligible: **88**; batched quality mismatches excluded: **8**; missing matching baselines: **0**; unavailable energy: **0**.

## Reading the results

- Preferred energy: request_gpu_j_per_output_token = summed total_energy.raw_j / summed output_tokens. It includes backend generation prefill+decode but excludes outer host/H2D/service overhead. It is GPU-device energy, not end-to-end service energy, and long-window validation is separate.
- request_frontier.csv, request_quality_budget_choices.csv, request_paired_recipe_changes.csv, request_context_scaling.csv and request_batch_scaling.csv use generation-request energy. Existing decode/frontier/choice exports are retained as exploratory split-phase analyses; a positive counter delta does not prove accurate prefill/decode allocation.
- Precision and frontiers compare one family within a context, device, software, data and workload group. ΔPPL uses that context's original family float baseline; it is never a ranking across unrelated models.
- Primary and campaigns/* data are discovered separately; diagnostics/ copies are excluded. Campaign, phase, source/protocol and acquisition IDs remain explicit. Exact copied records are deduplicated; distinct measured acquisitions survive even when task/configuration IDs repeat.
- B4/B16 points whose quality was evaluated at B1 describe performance only and cannot enter quality frontiers/budget choices. A separate campaign with matching batch-specific quality remains eligible only within its own source/protocol group.
- Request repeats are nested within model loads. Counterbalanced rounds retain one outcome per load pair; independent_load_summary.csv reports load-pair counts and descriptive ranges. Fewer than five pairs receive no load-level confidence interval; ten requests never become ten independent loads.
- Energy intervals use 2,000 bootstrap resamples of matched repeat joules and token counts. They describe repeated requests within a job, not independent loads or allocations. Raw acquisition order, temperature and request latency remain in repeats.csv.
- Energy is GPU-device counter energy, not whole-server energy or an externally calibrated measurement. Unisolated or unresolved energy is retained as unavailable and excluded from frontiers.
- phase_energy_audit.csv counts measured short-prefill/decode/total windows and amplified-prefill acquisitions separately. A zero/unresolved short-prefill reading is unavailable, not zero energy. Within-job intervals omit counter cadence and phase-boundary aliasing; amplified prefill is a separate longer-window measurement.
- Matching quality batch to generation batch controls the loaded precision and batch dimension. Teacher-forced PPL/ARC forwards can still select different kernels from cached decode, so this does not establish bitwise-identical kernel numerics.
- Source changes involving explicit attention masks, position IDs and likelihood gather layout produced unresolved quality sensitivity on fixed inputs. Fresh source-specific baselines are retained; these differences are not treated as quality improvements or assumed harmless roundoff.
- Paired recipe changes match repeat IDs within each workload and retain temperature ranges. Their intervals omit systematic changes between sequential model loads; a frontier or quality-budget choice is a point estimate, not evidence of statistical dominance.
- Different contexts change the prompt and prediction endpoint under the frozen prompt_rows schedule. Context scaling describes these workloads; it does not isolate a causal length effect with identical prediction endpoints.
- ARC uses the fixed pilot item subset; ten performance repeats do not create ten independent accuracy evaluations. Paired item uncertainty is exported with each configuration.
- Quality budgets (0, 0.1, 0.5, 1, 2 PPL) are illustrative per-family constraints. Choices minimize energy or latency among eligible measured points; a partial ladder can change the choice as later jobs arrive.
- observed-memory-feasible-choices.csv applies hypothetical 4/6/8/12 GiB limits to MAX(allocator peak, NVML process peak) observed in fresh matching-batch runs admitted under 12 GiB. This is a posthoc filter, not a new execution/admission validation under each smaller cap.
- Historical comparisons use only the 16 October quiet Smol subset and show both sessions/sources separately. Measurements are never pooled; source and session differences prevent causal attribution.
- Vendor Gemma QAT weights trained for Q4_0 and deployed as NF4 remain a format-transfer pilot. Matching continuation data/compute has not been established.
- INT8 uses LLM.int8 mixed precision; BF16 inputs can be cast to FP16 internally. INT8 resident weights/effective bits omit module.state.SCB scale storage and are lower bounds with incomplete accounting. Allocator peak, energy, latency and accuracy remain separately measured.
- When diagnostics are present, nsight/ is a local writable view copied from verified raw reports and joined by exact task/configuration IDs across primary and campaign measurements. Saved replay job specs validate source/workload identities when available; ambiguous task/configuration acquisitions are excluded and listed in nsight_join_issues.csv. Systems timing and first-step app-range Compute diagnostics never replace unprofiled frontier metrics. Diagnostic byte/time rates include overhead and are not production memory bandwidth.

## Tables

- [configurations.csv](configurations.csv): 96 rows
- [repeats.csv](repeats.csv): 960 rows
- [arc_items.csv](arc_items.csv): 12288 rows
- [ppl_windows.csv](ppl_windows.csv): 12024 rows
- [bad_cases.csv](bad_cases.csv): 0 rows
- [planned_coverage.csv](planned_coverage.csv): 60 rows
- [quality_budget_choices.csv](quality_budget_choices.csv): 150 rows
- [request_quality_budget_choices.csv](request_quality_budget_choices.csv): 150 rows
- [request_frontier.csv](request_frontier.csv): 88 rows
- [observed-memory-feasible-choices.csv](observed-memory-feasible-choices.csv): 120 rows
- [context_scaling.csv](context_scaling.csv): 28 rows
- [batch_scaling_performance_only.csv](batch_scaling_performance_only.csv): 36 rows
- [paired_recipe_changes.csv](paired_recipe_changes.csv): 65 rows
- [request_paired_recipe_changes.csv](request_paired_recipe_changes.csv): 65 rows
- [request_context_scaling.csv](request_context_scaling.csv): 28 rows
- [request_batch_scaling.csv](request_batch_scaling.csv): 36 rows
- [request_independent_load_summary.csv](request_independent_load_summary.csv): 61 rows
- [independent_load_summary.csv](independent_load_summary.csv): 61 rows
- [source_strata.csv](source_strata.csv): 6 rows
- [phase_energy_audit.csv](phase_energy_audit.csv): 4 rows
- [between_sessions_smol_quiet.csv](between_sessions_smol_quiet.csv): 3 rows
- [nsight.csv](nsight.csv): 10 rows
- [nsight_join_issues.csv](nsight_join_issues.csv): 0 rows

## Figures

- [frontier_qwen3-4b_b1_c2048_08c903dd](<figures/frontier_qwen3-4b_b1_c2048_08c903dd.png>) · [SVG](<figures/frontier_qwen3-4b_b1_c2048_08c903dd.svg>)
- [frontier_smollm3-3b_b1_c2048_11a573cd](<figures/frontier_smollm3-3b_b1_c2048_11a573cd.png>) · [SVG](<figures/frontier_smollm3-3b_b1_c2048_11a573cd.svg>)
- [frontier_smollm3-3b_b1_c2048_128b8932](<figures/frontier_smollm3-3b_b1_c2048_128b8932.png>) · [SVG](<figures/frontier_smollm3-3b_b1_c2048_128b8932.svg>)
- [precision_ladder_falcon3-3b_b4_c512_14e33404](<figures/precision_ladder_falcon3-3b_b4_c512_14e33404.png>) · [SVG](<figures/precision_ladder_falcon3-3b_b4_c512_14e33404.svg>)
- [frontier_falcon3-3b_b4_c512_14e33404](<figures/frontier_falcon3-3b_b4_c512_14e33404.png>) · [SVG](<figures/frontier_falcon3-3b_b4_c512_14e33404.svg>)
- [repeat_variation_falcon3-3b_b4_c512_14e33404](<figures/repeat_variation_falcon3-3b_b4_c512_14e33404.png>) · [SVG](<figures/repeat_variation_falcon3-3b_b4_c512_14e33404.svg>)
- [precision_ladder_falcon3-3b_b1_c512_17f05fb3](<figures/precision_ladder_falcon3-3b_b1_c512_17f05fb3.png>) · [SVG](<figures/precision_ladder_falcon3-3b_b1_c512_17f05fb3.svg>)
- [frontier_falcon3-3b_b1_c512_17f05fb3](<figures/frontier_falcon3-3b_b1_c512_17f05fb3.png>) · [SVG](<figures/frontier_falcon3-3b_b1_c512_17f05fb3.svg>)
- [repeat_variation_falcon3-3b_b1_c512_17f05fb3](<figures/repeat_variation_falcon3-3b_b1_c512_17f05fb3.png>) · [SVG](<figures/repeat_variation_falcon3-3b_b1_c512_17f05fb3.svg>)
- [precision_ladder_falcon3-3b_b16_c512_1cf5605f](<figures/precision_ladder_falcon3-3b_b16_c512_1cf5605f.png>) · [SVG](<figures/precision_ladder_falcon3-3b_b16_c512_1cf5605f.svg>)
- [frontier_falcon3-3b_b16_c512_1cf5605f](<figures/frontier_falcon3-3b_b16_c512_1cf5605f.png>) · [SVG](<figures/frontier_falcon3-3b_b16_c512_1cf5605f.svg>)
- [repeat_variation_falcon3-3b_b16_c512_1cf5605f](<figures/repeat_variation_falcon3-3b_b16_c512_1cf5605f.png>) · [SVG](<figures/repeat_variation_falcon3-3b_b16_c512_1cf5605f.svg>)
- [frontier_gemma3-1b_b1_c2048_237b6b1e](<figures/frontier_gemma3-1b_b1_c2048_237b6b1e.png>) · [SVG](<figures/frontier_gemma3-1b_b1_c2048_237b6b1e.svg>)
- [frontier_smollm3-3b_b1_c2048_25c39aa1](<figures/frontier_smollm3-3b_b1_c2048_25c39aa1.png>) · [SVG](<figures/frontier_smollm3-3b_b1_c2048_25c39aa1.svg>)
- [frontier_falcon3-3b_b1_c2048_37a17ab0](<figures/frontier_falcon3-3b_b1_c2048_37a17ab0.png>) · [SVG](<figures/frontier_falcon3-3b_b1_c2048_37a17ab0.svg>)
- [precision_ladder_smollm3-3b_b4_c512_402f78a8](<figures/precision_ladder_smollm3-3b_b4_c512_402f78a8.png>) · [SVG](<figures/precision_ladder_smollm3-3b_b4_c512_402f78a8.svg>)
- [frontier_smollm3-3b_b4_c512_402f78a8](<figures/frontier_smollm3-3b_b4_c512_402f78a8.png>) · [SVG](<figures/frontier_smollm3-3b_b4_c512_402f78a8.svg>)
- [repeat_variation_smollm3-3b_b4_c512_402f78a8](<figures/repeat_variation_smollm3-3b_b4_c512_402f78a8.png>) · [SVG](<figures/repeat_variation_smollm3-3b_b4_c512_402f78a8.svg>)
- [precision_ladder_gemma3-1b_b1_c512_474c0925](<figures/precision_ladder_gemma3-1b_b1_c512_474c0925.png>) · [SVG](<figures/precision_ladder_gemma3-1b_b1_c512_474c0925.svg>)
- [frontier_gemma3-1b_b1_c512_474c0925](<figures/frontier_gemma3-1b_b1_c512_474c0925.png>) · [SVG](<figures/frontier_gemma3-1b_b1_c512_474c0925.svg>)
- [repeat_variation_gemma3-1b_b1_c512_474c0925](<figures/repeat_variation_gemma3-1b_b1_c512_474c0925.png>) · [SVG](<figures/repeat_variation_gemma3-1b_b1_c512_474c0925.svg>)
- [precision_ladder_smollm3-3b_b1_c512_60417e45](<figures/precision_ladder_smollm3-3b_b1_c512_60417e45.png>) · [SVG](<figures/precision_ladder_smollm3-3b_b1_c512_60417e45.svg>)
- [frontier_smollm3-3b_b1_c512_60417e45](<figures/frontier_smollm3-3b_b1_c512_60417e45.png>) · [SVG](<figures/frontier_smollm3-3b_b1_c512_60417e45.svg>)
- [repeat_variation_smollm3-3b_b1_c512_60417e45](<figures/repeat_variation_smollm3-3b_b1_c512_60417e45.png>) · [SVG](<figures/repeat_variation_smollm3-3b_b1_c512_60417e45.svg>)
- [frontier_granite4-micro_b1_c2048_6b5e17a0](<figures/frontier_granite4-micro_b1_c2048_6b5e17a0.png>) · [SVG](<figures/frontier_granite4-micro_b1_c2048_6b5e17a0.svg>)
- [precision_ladder_smollm3-3b_b1_c512_7397d61c](<figures/precision_ladder_smollm3-3b_b1_c512_7397d61c.png>) · [SVG](<figures/precision_ladder_smollm3-3b_b1_c512_7397d61c.svg>)
- [frontier_smollm3-3b_b1_c512_7397d61c](<figures/frontier_smollm3-3b_b1_c512_7397d61c.png>) · [SVG](<figures/frontier_smollm3-3b_b1_c512_7397d61c.svg>)
- [repeat_variation_smollm3-3b_b1_c512_7397d61c](<figures/repeat_variation_smollm3-3b_b1_c512_7397d61c.png>) · [SVG](<figures/repeat_variation_smollm3-3b_b1_c512_7397d61c.svg>)
- [frontier_phi4-mini_b1_c2048_78a55da6](<figures/frontier_phi4-mini_b1_c2048_78a55da6.png>) · [SVG](<figures/frontier_phi4-mini_b1_c2048_78a55da6.svg>)
- [precision_ladder_smollm3-3b_b16_c512_9a8d923e](<figures/precision_ladder_smollm3-3b_b16_c512_9a8d923e.png>) · [SVG](<figures/precision_ladder_smollm3-3b_b16_c512_9a8d923e.svg>)
- [frontier_smollm3-3b_b16_c512_9a8d923e](<figures/frontier_smollm3-3b_b16_c512_9a8d923e.png>) · [SVG](<figures/frontier_smollm3-3b_b16_c512_9a8d923e.svg>)
- [repeat_variation_smollm3-3b_b16_c512_9a8d923e](<figures/repeat_variation_smollm3-3b_b16_c512_9a8d923e.png>) · [SVG](<figures/repeat_variation_smollm3-3b_b16_c512_9a8d923e.svg>)
- [precision_ladder_granite4-micro_b1_c512_a905a9f3](<figures/precision_ladder_granite4-micro_b1_c512_a905a9f3.png>) · [SVG](<figures/precision_ladder_granite4-micro_b1_c512_a905a9f3.svg>)
- [frontier_granite4-micro_b1_c512_a905a9f3](<figures/frontier_granite4-micro_b1_c512_a905a9f3.png>) · [SVG](<figures/frontier_granite4-micro_b1_c512_a905a9f3.svg>)
- [repeat_variation_granite4-micro_b1_c512_a905a9f3](<figures/repeat_variation_granite4-micro_b1_c512_a905a9f3.png>) · [SVG](<figures/repeat_variation_granite4-micro_b1_c512_a905a9f3.svg>)
- [precision_ladder_qwen3-4b_b1_c512_aad9231b](<figures/precision_ladder_qwen3-4b_b1_c512_aad9231b.png>) · [SVG](<figures/precision_ladder_qwen3-4b_b1_c512_aad9231b.svg>)
- [frontier_qwen3-4b_b1_c512_aad9231b](<figures/frontier_qwen3-4b_b1_c512_aad9231b.png>) · [SVG](<figures/frontier_qwen3-4b_b1_c512_aad9231b.svg>)
- [repeat_variation_qwen3-4b_b1_c512_aad9231b](<figures/repeat_variation_qwen3-4b_b1_c512_aad9231b.png>) · [SVG](<figures/repeat_variation_qwen3-4b_b1_c512_aad9231b.svg>)
- [precision_ladder_falcon3-3b_b1_c512_b182a172](<figures/precision_ladder_falcon3-3b_b1_c512_b182a172.png>) · [SVG](<figures/precision_ladder_falcon3-3b_b1_c512_b182a172.svg>)
- [frontier_falcon3-3b_b1_c512_b182a172](<figures/frontier_falcon3-3b_b1_c512_b182a172.png>) · [SVG](<figures/frontier_falcon3-3b_b1_c512_b182a172.svg>)
- [repeat_variation_falcon3-3b_b1_c512_b182a172](<figures/repeat_variation_falcon3-3b_b1_c512_b182a172.png>) · [SVG](<figures/repeat_variation_falcon3-3b_b1_c512_b182a172.svg>)
- [frontier_falcon3-3b_b1_c2048_b6555b73](<figures/frontier_falcon3-3b_b1_c2048_b6555b73.png>) · [SVG](<figures/frontier_falcon3-3b_b1_c2048_b6555b73.svg>)
- [precision_ladder_falcon3-3b_b1_c512_bc34b679](<figures/precision_ladder_falcon3-3b_b1_c512_bc34b679.png>) · [SVG](<figures/precision_ladder_falcon3-3b_b1_c512_bc34b679.svg>)
- [frontier_falcon3-3b_b1_c512_bc34b679](<figures/frontier_falcon3-3b_b1_c512_bc34b679.png>) · [SVG](<figures/frontier_falcon3-3b_b1_c512_bc34b679.svg>)
- [repeat_variation_falcon3-3b_b1_c512_bc34b679](<figures/repeat_variation_falcon3-3b_b1_c512_bc34b679.png>) · [SVG](<figures/repeat_variation_falcon3-3b_b1_c512_bc34b679.svg>)
- [frontier_falcon3-3b_b1_c2048_bfa69923](<figures/frontier_falcon3-3b_b1_c2048_bfa69923.png>) · [SVG](<figures/frontier_falcon3-3b_b1_c2048_bfa69923.svg>)
- [precision_ladder_smollm3-3b_b1_c512_d14c718f](<figures/precision_ladder_smollm3-3b_b1_c512_d14c718f.png>) · [SVG](<figures/precision_ladder_smollm3-3b_b1_c512_d14c718f.svg>)
- [frontier_smollm3-3b_b1_c512_d14c718f](<figures/frontier_smollm3-3b_b1_c512_d14c718f.png>) · [SVG](<figures/frontier_smollm3-3b_b1_c512_d14c718f.svg>)
- [repeat_variation_smollm3-3b_b1_c512_d14c718f](<figures/repeat_variation_smollm3-3b_b1_c512_d14c718f.png>) · [SVG](<figures/repeat_variation_smollm3-3b_b1_c512_d14c718f.svg>)
- [precision_ladder_smollm3-3b_b1_c512_d4708a64](<figures/precision_ladder_smollm3-3b_b1_c512_d4708a64.png>) · [SVG](<figures/precision_ladder_smollm3-3b_b1_c512_d4708a64.svg>)
- [frontier_smollm3-3b_b1_c512_d4708a64](<figures/frontier_smollm3-3b_b1_c512_d4708a64.png>) · [SVG](<figures/frontier_smollm3-3b_b1_c512_d4708a64.svg>)
- [repeat_variation_smollm3-3b_b1_c512_d4708a64](<figures/repeat_variation_smollm3-3b_b1_c512_d4708a64.png>) · [SVG](<figures/repeat_variation_smollm3-3b_b1_c512_d4708a64.svg>)
- [precision_ladder_falcon3-3b_b1_c512_ec95af93](<figures/precision_ladder_falcon3-3b_b1_c512_ec95af93.png>) · [SVG](<figures/precision_ladder_falcon3-3b_b1_c512_ec95af93.svg>)
- [frontier_falcon3-3b_b1_c512_ec95af93](<figures/frontier_falcon3-3b_b1_c512_ec95af93.png>) · [SVG](<figures/frontier_falcon3-3b_b1_c512_ec95af93.svg>)
- [repeat_variation_falcon3-3b_b1_c512_ec95af93](<figures/repeat_variation_falcon3-3b_b1_c512_ec95af93.png>) · [SVG](<figures/repeat_variation_falcon3-3b_b1_c512_ec95af93.svg>)
- [precision_ladder_phi4-mini_b1_c512_fb1148cb](<figures/precision_ladder_phi4-mini_b1_c512_fb1148cb.png>) · [SVG](<figures/precision_ladder_phi4-mini_b1_c512_fb1148cb.svg>)
- [frontier_phi4-mini_b1_c512_fb1148cb](<figures/frontier_phi4-mini_b1_c512_fb1148cb.png>) · [SVG](<figures/frontier_phi4-mini_b1_c512_fb1148cb.svg>)
- [repeat_variation_phi4-mini_b1_c512_fb1148cb](<figures/repeat_variation_phi4-mini_b1_c512_fb1148cb.png>) · [SVG](<figures/repeat_variation_phi4-mini_b1_c512_fb1148cb.svg>)
- [context_scaling_falcon3-3b_1_09b6e6e6](<figures/context_scaling_falcon3-3b_1_09b6e6e6.png>) · [SVG](<figures/context_scaling_falcon3-3b_1_09b6e6e6.svg>)
- [context_scaling_smollm3-3b_1_09b6e6e6](<figures/context_scaling_smollm3-3b_1_09b6e6e6.png>) · [SVG](<figures/context_scaling_smollm3-3b_1_09b6e6e6.svg>)
- [context_scaling_falcon3-3b_1_4ca558a3](<figures/context_scaling_falcon3-3b_1_4ca558a3.png>) · [SVG](<figures/context_scaling_falcon3-3b_1_4ca558a3.svg>)
- [context_scaling_smollm3-3b_1_4ca558a3](<figures/context_scaling_smollm3-3b_1_4ca558a3.png>) · [SVG](<figures/context_scaling_smollm3-3b_1_4ca558a3.svg>)
- [context_scaling_falcon3-3b_1_d5dfe49a](<figures/context_scaling_falcon3-3b_1_d5dfe49a.png>) · [SVG](<figures/context_scaling_falcon3-3b_1_d5dfe49a.svg>)
- [context_scaling_smollm3-3b_1_d5dfe49a](<figures/context_scaling_smollm3-3b_1_d5dfe49a.png>) · [SVG](<figures/context_scaling_smollm3-3b_1_d5dfe49a.svg>)
- [batch_scaling_performance_only_falcon3-3b_512_3254cdfa](<figures/batch_scaling_performance_only_falcon3-3b_512_3254cdfa.png>) · [SVG](<figures/batch_scaling_performance_only_falcon3-3b_512_3254cdfa.svg>)
- [batch_scaling_performance_only_smollm3-3b_512_3254cdfa](<figures/batch_scaling_performance_only_smollm3-3b_512_3254cdfa.png>) · [SVG](<figures/batch_scaling_performance_only_smollm3-3b_512_3254cdfa.svg>)
- [batch_scaling_performance_only_falcon3-3b_512_c18af0ea](<figures/batch_scaling_performance_only_falcon3-3b_512_c18af0ea.png>) · [SVG](<figures/batch_scaling_performance_only_falcon3-3b_512_c18af0ea.svg>)
- [batch_scaling_performance_only_smollm3-3b_512_c18af0ea](<figures/batch_scaling_performance_only_smollm3-3b_512_c18af0ea.png>) · [SVG](<figures/batch_scaling_performance_only_smollm3-3b_512_c18af0ea.svg>)
- [between_sessions_smol_quiet](<figures/between_sessions_smol_quiet.png>) · [SVG](<figures/between_sessions_smol_quiet.svg>)
- [counterbalanced_falcon3-3b_nf4_b1_c512_2ecf0c67](<figures/counterbalanced_falcon3-3b_nf4_b1_c512_2ecf0c67.png>) · [SVG](<figures/counterbalanced_falcon3-3b_nf4_b1_c512_2ecf0c67.svg>)
- [counterbalanced_falcon3-3b_nf4_b1_c2048_caf45f68](<figures/counterbalanced_falcon3-3b_nf4_b1_c2048_caf45f68.png>) · [SVG](<figures/counterbalanced_falcon3-3b_nf4_b1_c2048_caf45f68.svg>)
- [counterbalanced_smollm3-3b_nf4_b1_c512_4518ab7a](<figures/counterbalanced_smollm3-3b_nf4_b1_c512_4518ab7a.png>) · [SVG](<figures/counterbalanced_smollm3-3b_nf4_b1_c512_4518ab7a.svg>)
- [counterbalanced_smollm3-3b_nf4_b1_c2048_0f814962](<figures/counterbalanced_smollm3-3b_nf4_b1_c2048_0f814962.png>) · [SVG](<figures/counterbalanced_smollm3-3b_nf4_b1_c2048_0f814962.svg>)
- [nsight_overview](<figures/nsight_overview.png>) · [SVG](<figures/nsight_overview.svg>)
- [request_frontier_qwen3-4b_b1_c2048_08c903dd](<figures/request_frontier_qwen3-4b_b1_c2048_08c903dd.png>) · [SVG](<figures/request_frontier_qwen3-4b_b1_c2048_08c903dd.svg>)
- [request_frontier_falcon3-3b_b4_c512_14e33404](<figures/request_frontier_falcon3-3b_b4_c512_14e33404.png>) · [SVG](<figures/request_frontier_falcon3-3b_b4_c512_14e33404.svg>)
- [request_frontier_falcon3-3b_b16_c512_1cf5605f](<figures/request_frontier_falcon3-3b_b16_c512_1cf5605f.png>) · [SVG](<figures/request_frontier_falcon3-3b_b16_c512_1cf5605f.svg>)
- [request_frontier_gemma3-1b_b1_c2048_237b6b1e](<figures/request_frontier_gemma3-1b_b1_c2048_237b6b1e.png>) · [SVG](<figures/request_frontier_gemma3-1b_b1_c2048_237b6b1e.svg>)
- [request_frontier_smollm3-3b_b1_c2048_25c39aa1](<figures/request_frontier_smollm3-3b_b1_c2048_25c39aa1.png>) · [SVG](<figures/request_frontier_smollm3-3b_b1_c2048_25c39aa1.svg>)
- [request_frontier_falcon3-3b_b1_c2048_37a17ab0](<figures/request_frontier_falcon3-3b_b1_c2048_37a17ab0.png>) · [SVG](<figures/request_frontier_falcon3-3b_b1_c2048_37a17ab0.svg>)
- [request_frontier_smollm3-3b_b4_c512_402f78a8](<figures/request_frontier_smollm3-3b_b4_c512_402f78a8.png>) · [SVG](<figures/request_frontier_smollm3-3b_b4_c512_402f78a8.svg>)
- [request_frontier_gemma3-1b_b1_c512_474c0925](<figures/request_frontier_gemma3-1b_b1_c512_474c0925.png>) · [SVG](<figures/request_frontier_gemma3-1b_b1_c512_474c0925.svg>)
- [request_frontier_smollm3-3b_b1_c512_60417e45](<figures/request_frontier_smollm3-3b_b1_c512_60417e45.png>) · [SVG](<figures/request_frontier_smollm3-3b_b1_c512_60417e45.svg>)
- [request_frontier_granite4-micro_b1_c2048_6b5e17a0](<figures/request_frontier_granite4-micro_b1_c2048_6b5e17a0.png>) · [SVG](<figures/request_frontier_granite4-micro_b1_c2048_6b5e17a0.svg>)
- [request_frontier_phi4-mini_b1_c2048_78a55da6](<figures/request_frontier_phi4-mini_b1_c2048_78a55da6.png>) · [SVG](<figures/request_frontier_phi4-mini_b1_c2048_78a55da6.svg>)
- [request_frontier_smollm3-3b_b16_c512_9a8d923e](<figures/request_frontier_smollm3-3b_b16_c512_9a8d923e.png>) · [SVG](<figures/request_frontier_smollm3-3b_b16_c512_9a8d923e.svg>)
- [request_frontier_granite4-micro_b1_c512_a905a9f3](<figures/request_frontier_granite4-micro_b1_c512_a905a9f3.png>) · [SVG](<figures/request_frontier_granite4-micro_b1_c512_a905a9f3.svg>)
- [request_frontier_qwen3-4b_b1_c512_aad9231b](<figures/request_frontier_qwen3-4b_b1_c512_aad9231b.png>) · [SVG](<figures/request_frontier_qwen3-4b_b1_c512_aad9231b.svg>)
- [request_frontier_falcon3-3b_b1_c512_b182a172](<figures/request_frontier_falcon3-3b_b1_c512_b182a172.png>) · [SVG](<figures/request_frontier_falcon3-3b_b1_c512_b182a172.svg>)
- [request_frontier_falcon3-3b_b1_c512_bc34b679](<figures/request_frontier_falcon3-3b_b1_c512_bc34b679.png>) · [SVG](<figures/request_frontier_falcon3-3b_b1_c512_bc34b679.svg>)
- [request_frontier_smollm3-3b_b1_c512_d14c718f](<figures/request_frontier_smollm3-3b_b1_c512_d14c718f.png>) · [SVG](<figures/request_frontier_smollm3-3b_b1_c512_d14c718f.svg>)
- [request_frontier_phi4-mini_b1_c512_fb1148cb](<figures/request_frontier_phi4-mini_b1_c512_fb1148cb.png>) · [SVG](<figures/request_frontier_phi4-mini_b1_c512_fb1148cb.svg>)
- [request_batch_energy_c00f284cd8](<figures/request_batch_energy_c00f284cd8.png>) · [SVG](<figures/request_batch_energy_c00f284cd8.svg>)
- [request_batch_energy_b2fe86d9bb](<figures/request_batch_energy_b2fe86d9bb.png>) · [SVG](<figures/request_batch_energy_b2fe86d9bb.svg>)

Input hashes and script version are recorded in input-manifest.json; summary counts are in analysis.json. Raw source files are unchanged.
