# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 2.3365 | 0.52738 | True |
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 2.1513 | 0.88473 | True |
| falcon3-3b | bf16 | bf16 | 10.644 | 0 | 0.75 | 2.0106 | 0.45136 | True |
| falcon3-3b | nf4 | bf16 | 11.019 | 0.37446 | 0.75781 | 1.6597 | 0.60658 | True |

## Incomplete and unsupported configurations

