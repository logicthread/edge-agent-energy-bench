# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | nf4 | bf16 | 8.5111 | 0.48567 | 0.71875 | 2.2327 | 0.93876 | True |
| smollm3-3b | bf16 | bf16 | 8.0254 | 0 | 0.79688 | 2.3129 | 0.59493 | True |
| falcon3-3b | nf4 | bf16 | 8.079 | 0.3176 | 0.75781 | 1.861 | 0.63993 | True |
| falcon3-3b | bf16 | bf16 | 7.7614 | 0 | 0.75 | 2.1468 | 0.52435 | True |
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 1.9507 | 0.88892 | True |
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 2.122 | 0.52687 | True |
| falcon3-3b | nf4 | bf16 | 11.019 | 0.37446 | 0.75781 | 1.5375 | 0.59243 | True |
| falcon3-3b | bf16 | bf16 | 10.644 | 0 | 0.75 | 1.9357 | 0.45155 | True |
| smollm3-3b | bf16 | bf16 | 8.0254 | 0 | 0.79688 | 2.3015 | 0.59451 | True |
| smollm3-3b | nf4 | bf16 | 8.5111 | 0.48567 | 0.71875 | 2.2893 | 0.94469 | True |
| falcon3-3b | bf16 | bf16 | 7.7614 | 0 | 0.75 | 2.1584 | 0.5231 | True |
| falcon3-3b | nf4 | bf16 | 8.079 | 0.3176 | 0.75781 | 1.8503 | 0.63059 | True |
| smollm3-3b | bf16 | bf16 | 9.7827 | 0 | 0.79688 | 2.3365 | 0.52738 | True |
| smollm3-3b | nf4 | bf16 | 10.425 | 0.64274 | 0.71875 | 2.1513 | 0.88473 | True |
| falcon3-3b | bf16 | bf16 | 10.644 | 0 | 0.75 | 2.0106 | 0.45136 | True |
| falcon3-3b | nf4 | bf16 | 11.019 | 0.37446 | 0.75781 | 1.6597 | 0.60658 | True |

## Incomplete and unsupported configurations

