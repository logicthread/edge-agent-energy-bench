# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| gemma3-1b | bf16 | bf16 | 32.292 | 0 | 0.71875 | 0.97011 | 0.6978 | True |
| gemma3-1b | nf4 | bf16 | 39.041 | 6.7492 | 0.65625 | 1.4464 | 1.2042 | False |

## Incomplete and unsupported configurations

