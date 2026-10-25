# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | bf16 | bf16 | 9.7818 | 0 | 0.80469 | 0.17278 | 0.9915 | True |
| smollm3-3b | nf4 | bf16 | 10.423 | 0.64108 | 0.72656 | 0.2841 | 1.4819 | False |
| smollm3-3b | fp8_dynamic | bf16 | 9.8203 | 0.038491 | 0.8125 | 0.19751 | 1.9227 | False |
| smollm3-3b | int8 | bf16 | 9.82 | 0.038164 | 0.79688 | 0.31423 | 3.1695 | False |
| falcon3-3b | bf16 | bf16 | 10.648 | 0 | 0.75781 | 0.15636 | 0.84909 | True |
| falcon3-3b | nf4 | bf16 | 11.013 | 0.36403 | 0.75781 | 0.22165 | 1.0227 | False |
| falcon3-3b | fp8_dynamic | bf16 | 10.811 | 0.16203 | 0.75781 | 0.15936 | 1.4114 | False |
| falcon3-3b | int8 | bf16 | 10.824 | 0.17526 | 0.77344 | 0.26944 | 2.4395 | False |

## Incomplete and unsupported configurations

