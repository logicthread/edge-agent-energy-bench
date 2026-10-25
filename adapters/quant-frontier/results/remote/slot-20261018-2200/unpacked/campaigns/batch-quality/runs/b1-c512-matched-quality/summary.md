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

## Incomplete and unsupported configurations

