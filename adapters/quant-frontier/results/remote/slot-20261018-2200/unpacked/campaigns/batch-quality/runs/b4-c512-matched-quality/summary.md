# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| smollm3-3b | bf16 | bf16 | 9.782 | 0 | 0.8125 | 0.54263 | 0.68252 | True |
| smollm3-3b | nf4 | bf16 | 10.423 | 0.64075 | 0.72656 | 0.99619 | 1.2474 | False |
| smollm3-3b | fp8_dynamic | bf16 | 9.8203 | 0.038304 | 0.79688 | 0.68709 | 1.516 | False |
| smollm3-3b | int8 | bf16 | 9.8413 | 0.059338 | 0.79688 | 1.0559 | 2.729 | False |
| falcon3-3b | bf16 | bf16 | 10.648 | 0 | 0.75 | 0.48127 | 0.54391 | True |
| falcon3-3b | nf4 | bf16 | 11.013 | 0.36403 | 0.75781 | 0.78732 | 0.83074 | False |
| falcon3-3b | fp8_dynamic | bf16 | 10.811 | 0.16203 | 0.75 | 0.55256 | 1.0449 | False |
| falcon3-3b | int8 | bf16 | 10.839 | 0.19006 | 0.75781 | 0.86749 | 2.0969 | False |

## Incomplete and unsupported configurations

