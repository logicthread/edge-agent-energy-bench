# DataFrame analysis and insights

## Data included

Loaded 17 canonical configurations, 51 request repeats, 3213 token latencies, 2176 ARC item results, 8704 answer-choice scores and 2159 corpus windows into pandas DataFrames. All 17 Nsight reports join by experiment, configuration ID **and** task ID. Historical attempts are exported separately and excluded from final comparisons; nested per-model result copies are not counted twice.

The main experiment overlapped later model transfers; quiet_fp8 used static artifacts and a different source version. They stay separate in every normalization and Pareto comparison. Quality and latency/energy aggregates were checked against the original raw records. Every configuration is B1/C512/64 output tokens; quality uses 32,768 corpus tokens and 128 fixed ARC-Easy items.

## Main findings

1. **NF4 saves memory but increases latency for every checkpoint tested.** Peak allocator memory changes range from -54.9% to -30.9%; median request latency increases range from 33.3% to 92.3%.
2. **Energy improvements depend on the model.** 4/7 checkpoints use less decode energy with NF4. Gemma original, Gemma vendor QAT and Granite consume more. Lower precision and smaller memory traffic do not automatically improve energy or latency.
3. **A quality budget changes the choice.** With the illustrative +0.5 ΔPPL budget, Falcon3 3B is the only original proposal checkpoint whose NF4 point qualifies. An unconstrained Pareto point need not satisfy this budget. Compare ΔPPL only against the same family's baseline; do not rank different-tokenizer families by absolute PPL.
4. **Quiet SmolLM3 FP8 preserves perplexity closely but is dominated by bf16 on the recorded three objectives (ΔNLL, decode energy and request latency).** FP8 ΔPPL is +0.0283, decode energy changes +11.8% and latency +169.1%. NF4 changes energy -16.8% and latency +69.8%, with ΔPPL +0.6427. ARC accuracy is reported separately rather than added as a fourth frontier objective.
5. **Vendor QAT is a deployment comparison, not a controlled same-data training result.** Original Gemma bf16 PPL is 32.292; vendor QAT bf16 PPL is 37.091. The supplied vendor weights were Q4_0-trained; applying NF4 studies transfer to a different quantization format. Identical continuation data/compute are unverified.

| Checkpoint | Energy change | Request latency change | Peak memory change | ΔPPL vs original bf16 |
|---|---:|---:|---:|---:|
| Gemma 3 1B original | +16.8% | +33.3% | -30.9% | +6.749 |
| Gemma 3 1B vendor QAT | +30.0% | +46.6% | -30.9% | +7.767 |
| SmolLM3 3B | -17.3% | +67.2% | -54.9% | +0.643 |
| Falcon3 3B | -9.8% | +58.0% | -50.3% | +0.374 |
| Granite 4 micro | +4.2% | +92.3% | -53.6% | +0.558 |
| Phi 4 mini | -7.3% | +45.1% | -54.9% | +1.210 |
| Qwen3 4B | -13.2% | +53.1% | -54.4% | +1.130 |

Energy, latency and memory percentages above use each checkpoint's own bf16. The ΔPPL column uses the original family bf16, including QAT. The overview figure's relative PPL panel instead uses each checkpoint's own bf16, explicitly labeled there.

## Accuracy metrics and uncertainty

WikiText PPL/ΔPPL and paired ARC accuracy are computable and complementary: one measures language-model likelihood and the other a task outcome. Retain ΔNLL and relative PPL loss alongside absolute ΔPPL because the same +0.5 PPL threshold has different meaning at different baseline PPL values. The CSV exports all of these fields.

The accuracy plot preserves the existing paired bootstrap intervals rather than treating baseline/quantized scores as independent samples. FP8's +1.5625 percentage-point ARC change represents only two extra answers out of 128, so it is not evidence of general accuracy improvement. The reported intervals are descriptive, unadjusted for multiple comparisons, and apply to this fixed pilot subset. More tasks/items and held-out evaluation data are needed for broader conclusions; three energy repeats also limit uncertainty estimates.

## Measurement controls

- Nsight coverage: 17/17 Systems and 10/17 Compute captures. Seven main counter timeouts remain unavailable rather than becoming zeros.
- DRAM charts use matched app-range captures and only the first cached decode token. The Falcon range-replay capture is retained in the DataFrame but not mixed into matched app-range comparisons.
- Profiled times and derived byte/time rates are excluded from production latency/energy comparisons. Kernel activity sums and host NVTX spans are distinct quantities.
- 34/51 short per-request prefill energy windows are unresolved. Use the separately amplified, validity-checked prefill measurements; the analysis preserves invalid raw windows without interpreting zero counters as zero energy.
- NVML measures GPU-device energy without an external-meter calibration. Allocator peak memory is not a physical whole-process memory limit; sampled NVML peaks are retained separately.

## Files and reproduction

`figures/` contains nine PNG images at 200 DPI and nine SVG vector versions. `dataframes/` contains canonical configurations, normalized comparisons, raw flattened records, individual repeats/tokens, ARC items/choices, corpus windows, prefill windows, Nsight summaries/kernel/transfer/phase rows and historical-attempt records. JSON-valued CSV cells retain arrays as JSON. `analysis-manifest.json` records input hashes, versions, output counts and figure hashes.

### Figures

- [NF4 energy, latency, memory and quality tradeoffs](figures/01_nf4_tradeoffs.png)
- [Quality budgets and paired accuracy intervals](figures/02_quality_and_accuracy.png)
- [Per-family Pareto projections](figures/03_pareto_projections.png)
- [Gemma original and vendor QAT comparison](figures/04_gemma_ptq_vendor_qat.png)
- [SmolLM3 bf16, NF4 and FP8 comparison](figures/05_smollm3_three_formats.png)
- [Prefill and decode latency](figures/06_prefill_decode_latency.png)
- [Nsight DRAM traffic](figures/07_nsight_dram_traffic.png)
- [Individual-repeat variability](figures/08_repeat_variability.png)
- [Profiler coverage](figures/09_profiler_coverage.png)

Reproduce from the repository root:

```bash
.venv/bin/python scripts/analyze_slot_results.py
```

Only local saved results are read; original measurements and archives are unchanged. Analysis dependencies are listed in `requirements/analysis.txt`.
