# Whole-request energy window audit

- Whole-request diagnostic only; never pool with or substitute for decode-frontier energy.
- Three consecutive blocks share one loaded model/configuration. Their range and mean are descriptive, conditional on that load; they are not independent model reloads.
- No independent-request confidence intervals or hypothesis tests are calculated.
- Outer windows include host I/O, H2D, request checkpoints and inter-request idle gaps; inner windows exclude some of those gaps.
- Long windows reduce counter-boundary sensitivity but are not external calibration and do not validate phase-separated decode energy.
- Comparisons to primary measurements span separate loads/times and may retain thermal, order, runtime or counter-cadence effects.

## Descriptive block results

| Model / recipe | Valid / observed / expected blocks | Outer J/output token, mean [min, max] | Outer vs primary | Inner vs primary |
|---|---:|---:|---:|---:|
| smollm3-3b / bf16 | 3 / 3 / 3 | 1.968078 [1.936464, 1.995056] | +2.19% | +2.19% |
| smollm3-3b / nf4 | 3 / 3 / 3 | 1.792002 [1.777936, 1.814659] | +2.13% | +2.13% |
| smollm3-3b / fp8_dynamic | 3 / 3 / 3 | 2.238069 [2.232194, 2.244308] | -3.09% | -3.51% |
| smollm3-3b / int8 | 3 / 3 / 3 | 3.123136 [3.099423, 3.149314] | +1.07% | +0.93% |
| falcon3-3b / bf16 | 3 / 3 / 3 | 1.954592 [1.908034, 1.985511] | +1.84% | +0.48% |
| falcon3-3b / nf4 | 3 / 3 / 3 | 1.639605 [1.612642, 1.661330] | +1.80% | +0.79% |
| falcon3-3b / fp8_dynamic | 3 / 3 / 3 | 1.968392 [1.955355, 1.990413] | +2.88% | +2.56% |
| falcon3-3b / int8 | 3 / 3 / 3 | 3.040507 [3.011498, 3.061081] | -0.23% | -0.57% |

## Audit exceptions

No block-level exceptions detected.

Collection exit proof: guardian cleanup=True; process exit=True; strict GPU idle=True.
