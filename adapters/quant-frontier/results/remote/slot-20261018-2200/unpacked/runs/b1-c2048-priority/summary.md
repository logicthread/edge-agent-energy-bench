# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | bf16 | bf16 | 8.0254 | 0 | 0.79688 | 2.2197 | 0.59315 | True |
| smollm3-3b | nf4 | bf16 | 8.5111 | 0.48567 | 0.71875 | 2.2498 | 0.93562 | False |
| smollm3-3b | fp8_dynamic | bf16 | 8.0498 | 0.024373 | 0.8125 | 2.702 | 1.5054 | False |
| falcon3-3b | bf16 | bf16 | 7.7614 | 0 | 0.75 | 2.153 | 0.51976 | True |
| falcon3-3b | nf4 | bf16 | 8.079 | 0.3176 | 0.75781 | 1.8493 | 0.63843 | True |
| falcon3-3b | fp8_dynamic | bf16 | 7.8087 | 0.047352 | 0.75781 | 2.1109 | 1.044 | True |

## Incomplete and unsupported configurations

