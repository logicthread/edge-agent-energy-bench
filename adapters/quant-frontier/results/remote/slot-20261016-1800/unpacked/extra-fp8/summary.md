# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 1.8692 | 0.52637 | True |
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 1.5544 | 0.89363 | True |
| smollm3-3b | fp8_dynamic | bf16 | 9.8109 | 0.028293 | 0.8125 | 2.0907 | 1.4163 | False |

## Incomplete and unsupported configurations

