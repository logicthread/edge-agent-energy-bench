# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 1.9594 | 0.53864 | True |
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 1.6211 | 0.90082 | True |

## Incomplete and unsupported configurations

