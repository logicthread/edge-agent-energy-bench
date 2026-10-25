# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 0.17668 | 0.99622 | False |
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 0.29143 | 1.4888 | False |
| falcon3-3b | bf16 | bf16 | 10.644 | 0 | 0.75 | 0.16207 | 0.85356 | False |
| falcon3-3b | nf4 | bf16 | 11.019 | 0.37446 | 0.75781 | 0.22733 | 1.0398 | False |

## Incomplete and unsupported configurations

