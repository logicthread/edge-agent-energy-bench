# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 0.53717 | 0.68191 | False |
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 0.99412 | 1.2489 | False |
| falcon3-3b | bf16 | bf16 | 10.644 | 0 | 0.75 | 0.49744 | 0.54416 | False |
| falcon3-3b | nf4 | bf16 | 11.019 | 0.37446 | 0.75781 | 0.79264 | 0.83247 | False |

## Incomplete and unsupported configurations

