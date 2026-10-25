# Cross-protocol performance audit

**18 October 2026 primary archive versus the later matched-batch campaign.** This compares separate model loads; it does not pool their measurements or accuracy results. Raw archives remain unchanged.

## Identity and code evidence

All **1,954 checks passed**: both ZIP checksums/CRCs, all **306 primary +156 matched-batch bundle members**, recorded source digests, canonical/consolidated row identity, and paired performance identities.

- Primary: 42 completed configurations, source `0c88507817a78c30b0fa768a086ff926431bd78a000e3946cb903850cd8249fe`.
- Matched batch: 24 completed configurations, source `690b225115704baf78e7f360ebb84335a1157a3ec675c580290d19f06d0e0fc6`.
- There are **16 matching model/recipe/batch/context/generation configurations** and ten matching repeat IDs each. **All 160 generated-token hashes are identical.** No generated-sequence mismatch was found.
- Model revision, weight/tokenizer hashes, quantization recipe, workload, dataset hash, cache policy, runtime versions, GPU UUID/device properties, driver **595.84**, VRAM cap, warmups, repeat order, and performance protocol match. Both cohorts report isolated GPU measurements.
- AST bodies **and full function ASTs** of `HFBackend.generate`, `_forward`, `prefill`, and `prompt_rows` are identical. All other shared backend function bodies match except `estimate_memory` and `score_choice`, which changed for admission and teacher-forced quality. `corpus_tokens` is unchanged; quality evaluators changed.

The recorded corpus token-ID hashes also match. Together with the same tokenizer, deterministic prompt offsets, repeat IDs, and unchanged `prompt_rows`, this establishes the same performance inputs. Generated-output hashes establish the same greedy outputs, rather than merely equal lengths.

| Batch | Input tokens/request | Generated tokens/request | Cached decode tokens/request |
|---:|---:|---:|---:|
| 1 | 512 | 64 | 63 |
| 4 | 2,048 | 256 | 252 |
| 16 | 8,192 | 1,024 | 1,008 |

All 160 repeat pairs have these expected counts and `host_token_ready_sync` timing. Eight new INT8/FP8 B4/B16 points have no primary counterpart. Quality batch/source/protocol identities differ between cohorts, so configuration IDs differ and pooling remains inappropriate.

## Between-load changes

Energy uses the raw GPU-device cumulative NVML counter. `Δ whole` compares whole-request energy at the same token count; latency is median request wall time. Changes are later matched-batch versus primary.

| Model | B | Recipe | Decode J/token, primary → later | Δ decode | Δ whole | Δ latency |
|---|---:|---|---:|---:|---:|---:|
| Falcon3 | 1 | BF16 | 1.8671 → 1.9165 | +2.65% | +2.69% | +0.10% |
| Falcon3 | 4 | BF16 | 0.4974 → 0.4813 | −3.25% | −3.29% | −0.04% |
| Falcon3 | 16 | BF16 | 0.1621 → 0.1564 | −3.53% | −3.51% | −0.52% |
| Falcon3 | 1 | FP8 | 1.8412 → 1.9608 | +6.50% | +5.54% | +0.86% |
| Falcon3 | 1 | INT8 | 3.0454 → 3.0525 | +0.23% | +1.58% | +0.35% |
| **Falcon3** | **1** | **NF4** | **1.6361 → 1.3770** | **−15.84%** | **+1.02%** | **+0.06%** |
| Falcon3 | 4 | NF4 | 0.7926 → 0.7873 | −0.67% | −2.05% | −0.21% |
| Falcon3 | 16 | NF4 | 0.2273 → 0.2217 | −2.50% | −2.49% | −1.64% |
| SmolLM3 | 1 | BF16 | 1.9220 → 1.9170 | −0.26% | +3.66% | −0.02% |
| SmolLM3 | 4 | BF16 | 0.5372 → 0.5426 | +1.02% | +0.14% | +0.09% |
| SmolLM3 | 16 | BF16 | 0.1767 → 0.1728 | −2.21% | −4.12% | −0.47% |
| SmolLM3 | 1 | FP8 | 2.2013 → 2.3254 | +5.64% | +5.05% | +0.72% |
| SmolLM3 | 1 | INT8 | 3.0911 → 3.3589 | +8.66% | +10.49% | +0.59% |
| **SmolLM3** | **1** | **NF4** | **1.7231 → 1.8369** | **+6.60%** | **+5.55%** | **−0.64%** |
| SmolLM3 | 4 | NF4 | 0.9941 → 0.9962 | +0.21% | −0.68% | −0.12% |
| SmolLM3 | 16 | NF4 | 0.2914 → 0.2841 | −2.52% | −1.94% | −0.47% |

## Falcon NF4: the split changes while the total barely moves

| Raw recorded mean, B1 | Primary | Later matched batch | Change |
|---|---:|---:|---:|
| Prefill energy / request | **0.0000 J** | **17.3792 J** | **+17.3792 J** |
| Decode energy / request | **103.0756 J** | **86.7520 J** | **−16.3236 J** |
| Whole-request energy | **103.0756 J** | **104.1312 J** | **+1.0556 J (+1.02%)** |
| Prefill deltas marked valid | **0/10** | **10/10** | |
| Decode deltas marked valid | 10/10 | 10/10 | |
| Whole-request deltas marked valid | 10/10 | 10/10 | |
| Median request latency | 594.202 ms | 594.532 ms | +0.330 ms |

The same counter arithmetic satisfies `prefill + decode = total` in every repeat. The primary prefill deltas are **zero**, marked `unresolved_counter`; zero must not be interpreted as physically zero prefill energy. Nearly all of the later decode reduction reappears in the recorded prefill portion. Separately amplified prefill is about 7.09 versus 7.33 J/request, another reason to avoid treating the short split as precise physical phase attribution.

**Strong inference:** counter update timing relative to the prefill/decode read boundary changes the allocation between phases. This is supported by identical inputs/outputs/code, stable latency, the zero-to-positive prefill transition, and nearly conserved whole-request energy. It is **not proof** of a specific driver update interval, sensor implementation, or physical energy mechanism. Absolute counter readings and query timestamps were not retained in these production rows; the evidence is the recorded phase deltas and their arithmetic.

The existing `energy_delta` flag checks that the counter is available, nondecreasing, and its delta is positive. A positive `valid=true` delta does **not** establish accurate phase alignment or sufficient counter resolution.

## Smol NF4 and remaining uncertainty

Smol NF4 B1 has the same generated tokens but higher later whole-request energy, **112.3012 →118.5340 J (+5.55%)**, despite slightly faster latency. Its decode energy rises 6.60%; its short prefill mean changes 3.7455 →2.8101 J, with only 3/10 →2/10 valid short prefill deltas. This shift is not solely a prefill/decode reallocation because the total also changes.

The apparent Smol NF4 decode saving versus its own BF16 baseline shrinks **10.35% →4.18%** between cohorts; the whole-request saving changes more modestly, **8.89% →7.23%**. Falcon's corresponding decode saving jumps **12.37% →28.15%**, while whole-request saving remains **16.09% →17.45%**. These are separate within-cohort comparisons, not pooled estimates.

Run state and counter-window variance remain unresolved for whole-request differences. Recorded temperatures differ (Smol NF4 41–43°C versus 51–52°C; Falcon NF4 64–65°C versus 67–68°C), as do measured idle power and preceding workloads. Clocks/rail energy/counter update events are not captured at the necessary resolution. Stable outputs and latency rule out an output-length/content explanation for these matched pairs; they do not determine which hardware or counter effect caused the energy shift.

## Reporting actions

1. Preserve and label short split-decode values as **phase estimates whose alignment has not been validated**, even when positive. Do not interpret the Falcon 15.84% between-load decode change as demonstrated hardware energy improvement.
2. Report whole-request energy alongside split-phase estimates. Use the separately amplified prefill measurement for prefill analysis.
3. Validate whole-request energy over longer outer counter windows with repeated fixed prompt cycles. This tests window stability; it does not validate prefill/decode separation or replace external meter calibration.
4. Keep source/quality cohorts separate and use counterbalanced runs for between-load/order sensitivity. Additional Nsight kernels cannot resolve a cumulative-counter boundary artifact by themselves.

## Reproduction and evidence files

- [audit.json](audit.json): all checks, archive/source hashes, AST hashes, identities, configuration summaries, and within-cohort ratios.
- [configuration-comparisons.csv](configuration-comparisons.csv): all 16 configuration pairs, exact energy/latency/validity/temperature values, task IDs and identity hashes.
- [repeat-comparisons.csv](repeat-comparisons.csv): all 160 paired generated hashes, exact token counts, phase-energy deltas and timings.
- [within-cohort-nf4-bf16.csv](within-cohort-nf4-bf16.csv): separate within-source NF4 versus BF16 changes.

```sh
python results/analysis/slot-20261018-2200/cross-protocol-performance-audit/audit.py
```

This audit used local CPU parsing only. No SSH, GPU workload, source edits, or raw-result changes were performed.
