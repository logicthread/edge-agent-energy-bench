# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | bf16 | bf16 | 9.7797 | 0 | 0.80469 | 1.917 | 0.52625 | True |
| smollm3-3b | nf4 | bf16 | 10.419 | 0.63963 | 0.71875 | 1.8369 | 0.88321 | True |
| smollm3-3b | fp8_dynamic | bf16 | 9.8327 | 0.053 | 0.78125 | 2.3254 | 1.426 | False |
| smollm3-3b | int8 | bf16 | 9.8192 | 0.039466 | 0.78125 | 3.3589 | 2.2094 | False |
| falcon3-3b | bf16 | bf16 | 10.648 | 0 | 0.75 | 1.9165 | 0.45029 | True |
| falcon3-3b | nf4 | bf16 | 11.017 | 0.36946 | 0.76562 | 1.377 | 0.59453 | True |
| falcon3-3b | fp8_dynamic | bf16 | 10.811 | 0.16311 | 0.74219 | 1.9608 | 0.97382 | False |
| falcon3-3b | int8 | bf16 | 10.826 | 0.17761 | 0.75781 | 3.0525 | 1.8409 | False |
| smollm3-3b | bf16 | bf16 | 9.7818 | 0 | 0.80469 | 0.17278 | 0.9915 | True |
| smollm3-3b | nf4 | bf16 | 10.423 | 0.64108 | 0.72656 | 0.2841 | 1.4819 | False |
| smollm3-3b | fp8_dynamic | bf16 | 9.8203 | 0.038491 | 0.8125 | 0.19751 | 1.9227 | False |
| smollm3-3b | int8 | bf16 | 9.82 | 0.038164 | 0.79688 | 0.31423 | 3.1695 | False |
| falcon3-3b | bf16 | bf16 | 10.648 | 0 | 0.75781 | 0.15636 | 0.84909 | True |
| falcon3-3b | nf4 | bf16 | 11.013 | 0.36403 | 0.75781 | 0.22165 | 1.0227 | False |
| falcon3-3b | fp8_dynamic | bf16 | 10.811 | 0.16203 | 0.75781 | 0.15936 | 1.4114 | False |
| falcon3-3b | int8 | bf16 | 10.824 | 0.17526 | 0.77344 | 0.26944 | 2.4395 | False |
| smollm3-3b | bf16 | bf16 | 9.782 | 0 | 0.8125 | 0.54263 | 0.68252 | True |
| smollm3-3b | nf4 | bf16 | 10.423 | 0.64075 | 0.72656 | 0.99619 | 1.2474 | False |
| smollm3-3b | fp8_dynamic | bf16 | 9.8203 | 0.038304 | 0.79688 | 0.68709 | 1.516 | False |
| smollm3-3b | int8 | bf16 | 9.8413 | 0.059338 | 0.79688 | 1.0559 | 2.729 | False |
| falcon3-3b | bf16 | bf16 | 10.648 | 0 | 0.75 | 0.48127 | 0.54391 | True |
| falcon3-3b | nf4 | bf16 | 11.013 | 0.36403 | 0.75781 | 0.78732 | 0.83074 | False |
| falcon3-3b | fp8_dynamic | bf16 | 10.811 | 0.16203 | 0.75 | 0.55256 | 1.0449 | False |
| falcon3-3b | int8 | bf16 | 10.839 | 0.19006 | 0.75781 | 0.86749 | 2.0969 | False |

## Incomplete and unsupported configurations

