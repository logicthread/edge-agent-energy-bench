# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 1.9507 | 0.88892 | True |
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 2.122 | 0.52687 | True |
| falcon3-3b | nf4 | bf16 | 11.019 | 0.37446 | 0.75781 | 1.5375 | 0.59243 | True |
| falcon3-3b | bf16 | bf16 | 10.644 | 0 | 0.75 | 1.9357 | 0.45155 | True |

## Incomplete and unsupported configurations

