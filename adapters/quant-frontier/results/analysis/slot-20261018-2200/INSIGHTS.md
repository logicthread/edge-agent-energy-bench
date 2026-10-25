# Findings from the 18 October GPU session

## Coverage and evidence

The final verified archive contains **96 acquisitions / 960 performance requests**, covering 64 distinct `(model, recipe, batch, context)` combinations. Source and evaluation protocols distinguish additional cohorts. All 96 recorded production jobs completed; six optional longer-context candidates were not started. Eight primary exploratory batched acquisitions have B1 accuracy and are excluded from quality frontiers. The separate 24-acquisition campaign physically matches the quality batch.

Raw JSON/JSONL and native profiler reports are preserved in `../../remote/slot-20261018-2200/metrics.zip`. The archive SHA256 is `f4e032381897e489187b385575c2d6d0e2eade940ef825368f041f262b7f38b9`; all 919 payload files were verified. Final tables are CSV; PNG/SVG images are in `figures/`.

## NF4 saves energy at B1 but reverses at larger batches

Matched-source comparisons against each model's BF16 baseline at C512, 64 generated tokens:

| Model | Batch | GPU J/output token change | Median request latency change |
|---|---:|---:|---:|
| SmolLM3 3B | 1 | −7.23% | +67.83% |
| SmolLM3 3B | 4 | +76.11% | +82.76% |
| SmolLM3 3B | 16 | +45.91% | +49.46% |
| Falcon3 3B | 1 | −17.45% | +32.03% |
| Falcon3 3B | 4 | +61.60% | +52.73% |
| Falcon3 3B | 16 | +29.48% | +20.45% |

These are measured workload comparisons, not universal hardware limits. Request repeats share a model load; their confidence intervals do not capture independent allocation, thermal, or reload uncertainty. BF16 is the sole measured B4/B16 frontier point for PPL loss, request energy, and latency in this matched campaign. That statement does not establish dominance for a frontier using ARC accuracy or memory as an objective.

## Nsight reveals a batch-dependent kernel path

SmolLM3 NF4 B1 records 15,876 naive 4-bit inference kernel calls and 252 BF16 block-dequantization calls. At B4 there are no such 4-bit inference calls, and 16,128 BF16 block-dequantization calls consume 269.76 ms: **34.36% of summed GPU kernel time**. BF16 tensor-operation GEMMs are also present. NF4's summed kernel time changes from 25.26% below BF16 at B1 to 22.85% above it at B4.

This is direct evidence of a kernel-path change; its connection to the energy reversal is an inference. Systems summaries cover prefill plus 63 cached decode steps. Compute traffic counters sample the first cached decode step, and B4 counters were not requested. Profiler times never replace production timings.

## Prefer whole-generation GPU energy

The principal metric is `sum(total_energy.raw_j) / sum(output_tokens)`: GPU-device joules over backend generation, including prefill and decode. Outer host/H2D/service work and whole-system energy are outside its scope.

The observed approximately 100 ms counter cadence makes short phase allocation sensitive to boundary placement. Identical Falcon NF4 outputs across evaluator cohorts accompanied a 15.84% change in reported split-decode energy, while whole-request energy changed only 1.02%. Retain split-phase estimates as exploratory. All 24 longer validation blocks passed, supporting relative consistency without proving external calibration or validating the split.

## Accuracy and remaining limits

Compare quantization loss against the same checkpoint's source-, context-, and batch-matched BF16 baseline. WikiText uses 32,767 scored targets; ARC uses 128 fixed items with both raw and length-normalized choice scores. This small ARC subset is not a full benchmark or ten independent accuracy evaluations. Teacher-forced quality can still use different kernels from cached generation.

The Gemma vendor-QAT comparison is an uncontrolled format-transfer study: Q4_0-trained weights deployed through NF4. Its smaller within-checkpoint PPL degradation does not establish superior absolute quality or matched training data/compute. No Apple M4 or GB10 measurements were collected in this session.

See `request_paired_recipe_changes.csv`, `request_frontier.csv`, `planned_coverage.csv`, `energy-window-audit/`, `final-nsight-audit/`, and `final-data-audit/` for reproducible evidence. Observed-memory choices are posthoc filters on runs admitted under 12 GiB, not new validated runs under smaller limits.
