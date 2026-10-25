# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| qwen3-4b | bf16 | bf16 | 11.368 | 0 | 0.8125 | 3.0801 | 0.81516 | True |
| qwen3-4b | nf4 | bf16 | 12.122 | 0.75458 | 0.75 | 2.8207 | 1.1471 | True |
| qwen3-4b | fp8_dynamic | bf16 | 11.417 | 0.049441 | 0.82031 | 3.4686 | 1.8007 | False |
| qwen3-4b | int8 | bf16 | 11.44 | 0.072102 | 0.8125 | 5.0858 | 3.0957 | False |
| phi4-mini | bf16 | bf16 | 8.3475 | 0 | 0.85938 | 2.8068 | 0.68607 | True |
| phi4-mini | nf4 | bf16 | 9.3311 | 0.98361 | 0.82812 | 2.4394 | 0.83311 | True |
| phi4-mini | fp8_dynamic | bf16 | 8.4238 | 0.076268 | 0.85156 | 2.8276 | 1.2455 | False |
| phi4-mini | int8 | bf16 | 8.4388 | 0.091305 | 0.84375 | 3.2347 | 1.5672 | False |
| granite4-micro | bf16 | bf16 | 9.4511 | 0 | 0.79688 | 2.39 | 0.63122 | True |
| granite4-micro | nf4 | bf16 | 10.033 | 0.58138 | 0.77344 | 2.3396 | 0.98818 | True |
| granite4-micro | fp8_dynamic | bf16 | 9.4014 | -0.049697 | 0.80469 | 2.8198 | 1.5498 | True |
| granite4-micro | int8 | bf16 | 9.4395 | -0.011591 | 0.79688 | 4.6819 | 3.0801 | False |
| gemma3-1b | bf16 | bf16 | 20.11 | 0 | 0.71875 | 1.4099 | 0.70387 | True |
| gemma3-1b | nf4 | bf16 | 24.544 | 4.4348 | 0.65625 | 1.7426 | 1.0371 | False |

## Incomplete and unsupported configurations

