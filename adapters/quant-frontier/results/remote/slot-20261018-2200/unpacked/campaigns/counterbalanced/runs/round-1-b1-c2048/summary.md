# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | nf4 | bf16 | 8.5111 | 0.48567 | 0.71875 | 2.2327 | 0.93876 | True |
| smollm3-3b | bf16 | bf16 | 8.0254 | 0 | 0.79688 | 2.3129 | 0.59493 | True |
| falcon3-3b | nf4 | bf16 | 8.079 | 0.3176 | 0.75781 | 1.861 | 0.63993 | True |
| falcon3-3b | bf16 | bf16 | 7.7614 | 0 | 0.75 | 2.1468 | 0.52435 | True |

## Incomplete and unsupported configurations

