# LFM M4 configuration findings — 21 November 2026

Reanalysis of the stopped MacBook Air M4 / 16 GB campaign using LFM2.5-2.6B QAD Q4_0. No inference, grading changes or raw-data edits were performed. Ten completed single-turn settings each cover the same 200 task IDs; only S0/S4 cover 50 multi-turn scenarios. The physical dataset is Edge BFCL 250, not the earlier proposed 300-task workload.

## Complete single-turn measurements

Triplets are mean / median / linearly interpolated p90, including failures; every row has 200 valid-energy tasks. Energy is raw PSTR system task-window energy, without idle subtraction. J/success includes failed-task energy.

| Configuration | Pass / 200 | Energy J: mean / median / p90 | Latency s: mean / median / p90 | J/success | Acquisition peak GiB |
|---|---:|---|---|---:|---:|
| S0 | 152 (76.0%) | 117.44 / 96.86 / 200.98 | 7.87 / 6.73 / 13.65 | 154.53 | 2.091 |
| S4 | 152 (76.0%) | 111.18 / 92.68 / 190.58 | 7.64 / 6.51 / 13.40 | 146.28 | 2.090 |
| KVq8+FA | 157 (78.5%) | 119.41 / 99.17 / 210.06 | 7.46 / 6.47 / 12.66 | 152.11 | 1.971 |
| KVq4+FA | 155 (77.5%) | 118.73 / 97.39 / 199.25 | 7.68 / 6.52 / 12.54 | 153.21 | 1.909 |
| S1 lookup | 152 (76.0%) | 154.96 / 120.15 / 275.56 | 9.95 / 7.85 / 18.14 | 203.89 | 2.095 |
| 8K screen | 152 (76.0%) | 118.77 / 98.49 / 202.04 | 7.89 / 6.72 / 13.70 | 156.28 | 1.964 |
| H1 | 152 (76.0%) | 163.56 / 123.64 / 290.41 | 9.71 / 7.62 / 17.84 | 215.21 | 2.091 |
| H2 | 156 (78.0%) | 154.04 / 121.58 / 273.38 | 10.02 / 7.95 / 17.68 | 197.49 | 1.976 |
| C1 | 152 (76.0%) | 117.22 / 98.54 / 201.12 | 7.73 / 6.59 / 13.53 | 154.24 | 1.962 |
| H4 | 152 (76.0%) | 156.17 / 120.64 / 268.63 | 10.13 / 7.86 / 18.90 | 205.49 | 1.970 |

S0 = 16K / f16 KV / FA off. S4 = FA on. KV rows change both K and V, with FA enabled. S1 is target-verified ngram-simple prompt/history lookup (N3/M4/min_hits1), with no neural draft model. 8K is an extra context screen. H1 = lookup+FA; H2 = lookup+KVq8+FA; C1 = 8K+FA without lookup; H4 = lookup+8K+FA.

Memory is process phys_footprint, not GPU-only or per-task peak samples. S0/S4 acquisition peaks include ST+MT; remaining peaks cover ST only. The KV figure instead uses current footprint captured immediately after load, matching the measurement phase.

## Paired findings

| Changed vs control | Gained / lost successes | Mean energy change | Mean latency change | Exact McNemar p (unadjusted) | Same AC policy? |
|---|---:|---:|---:|---:|---|
| S4 vs S0 | 0 / 0 | -5.34% | -2.88% | 1.0000 | True |
| KVq8+FA vs S4 | 5 / 0 | +7.40% | -2.41% | 0.0625 | True |
| KVq4+FA vs S4 | 12 / 9 | +6.80% | +0.48% | 0.6636 | True |
| S1 lookup vs S0 | 0 / 0 | +31.94% | +26.43% | 1.0000 | True |
| 8K screen vs S0 | 0 / 0 | +1.13% | +0.29% | 1.0000 | True |
| H1 vs S4 | 0 / 0 | +47.12% | +27.07% | 1.0000 | False |
| H2 vs KVq8+FA | 0 / 1 | +29.01% | +34.40% | 1.0000 | False |
| H4 vs C1 | 0 / 0 | +33.23% | +31.07% | 1.0000 | True |

S4 preserves every S0 pass/fail outcome while showing 5.34% lower observed mean energy and 2.88% lower latency. It is a candidate reference, not a causally established winner. q8 has the highest observed score (157/200) but higher J/success than S4; its five gained and zero lost outcomes yield p=0.0625, not confirmatory evidence of improvement. q4 gains twelve and loses nine: its three-pass net gain conceals 21 changed outcomes. Neither numerical precision change establishes task-equivalent output.

All four lookup contrasts have higher observed mean latency and energy. Actual accepted/proposed counts produce acceptance around 38%; that does not mean 38% speed or energy savings. S1/S0 has identical outcomes yet +26.43% latency and +31.94% raw energy. H1/S4 and H2/KVq8 cross charging-policy groups, making energy attribution especially confounded. H4/C1 shares an AC policy but not a proven identical thermal/charging state. Lookup/verification overhead failing to amortize is a plausible explanation, not a measured component decomposition or a claim about every speculative method.

## Multi-turn results remain separate

- **S0**: 9/50 (18.0%); energy mean/median/p90 = 1894.05 / 2137.67 / 2149.64 J; latency = 132.93 / 150.33 / 150.37 s; J/success = 10522.52; timeouts = 33/50; MT share of valid ST+MT task-window energy = 80.13%.
- **S4**: 9/50 (18.0%); energy mean/median/p90 = 1821.15 / 2112.15 / 2147.50 J; latency = 128.68 / 150.33 / 150.34 s; J/success = 10117.50; timeouts = 29/50; MT share of valid ST+MT task-window energy = 80.37%.

Both pass exactly the same nine scenarios: base 6/17, missing-function 0/17, missing-parameter 3/16. The 95% Wilson success interval is 9.77–30.80%. MT50 constitutes 20% of scheduled ST200+MT50 scenarios but approximately 80% of valid task-window energy in each load. This mix-specific energy share excludes warmup, loading and inter-task gaps. Median latency near 150.33 s reflects the 150 s limit plus collection/termination overhead; it is not uncapped completion latency. Failure labels identify investigation targets, not a unique established root cause. No MT result is available for other LFM settings.

## Integrity and limits

Source summary hashes were checked against the campaign index; available compact files were checked against receipt hashes. Task IDs, payload hashes, model-artifact-manifest/runtime/template hashes and effective settings were checked across the comparisons. ST/MT metrics were recomputed from committed derived task rows. Original raw PSTR traces were not re-integrated. `findings.json` records every source hash; CSVs and the analysis script reproduce the tables.

- One acquisition per configuration; no independent repeats.
- Full thermal stability gate waived.
- Later hybrid/control runs permit AC charging; earlier runs required a full battery.
- PSTR can include charging/system effects; sensor lag assumption not revalidated here.
- S0/S4 memory peaks cover ST+MT; later peaks cover ST only.
- No native thinking-off or defined hesitation transformation evaluated.
- No neural draft model: speculation is target-verified ngram-simple prompt/history lookup.
- Per-task confidence intervals describe a sample of tasks, not repeated hardware/sensor acquisitions. Paired tests are exploratory and unadjusted for multiple comparisons; nonsignificance does not establish equivalence.
- Thinking off is unsupported for the pinned LFM template; hesitation suppression is undefined. The q4 speculative mixture failed development admission and has no evaluation row. Failed/duplicate acquisitions, dev trials, Qwen and historical NVIDIA campaigns are excluded.
- No global optimum, universal speculation claim or sensor-scope-equivalent hardware comparison is established. Current stop/PAUSE instructions remain in force.

## Presentation artifacts

The HTML deck under `presentations/inference-settings-energy-reliability/` contains six measured-result slides immediately before the original closing slide. Each has embedded presenter notes; the same notes are exported to `lfm-presenter-notes.md`. Figures are in this analysis directory's `figures/` subfolder.
