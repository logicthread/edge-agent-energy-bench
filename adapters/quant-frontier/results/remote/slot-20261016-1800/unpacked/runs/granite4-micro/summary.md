# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| granite4-micro | bf16 | bf16 | 11.97 | 0 | 0.79688 | 1.971 | 0.57904 | True |
| granite4-micro | nf4 | bf16 | 12.527 | 0.55751 | 0.77344 | 2.0534 | 1.1135 | False |

## Incomplete and unsupported configurations

