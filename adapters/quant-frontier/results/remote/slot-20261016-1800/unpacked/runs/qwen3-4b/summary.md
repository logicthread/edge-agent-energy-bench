# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| qwen3-4b | bf16 | bf16 | 14.507 | 0 | 0.8125 | 2.5956 | 0.70891 | True |
| qwen3-4b | nf4 | bf16 | 15.636 | 1.1296 | 0.75 | 2.2542 | 1.0855 | True |

## Incomplete and unsupported configurations

