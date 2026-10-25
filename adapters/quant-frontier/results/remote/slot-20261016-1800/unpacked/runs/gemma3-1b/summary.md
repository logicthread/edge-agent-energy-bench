# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| gemma3-1b | bf16 | bf16 | 32.292 | 0 | 0.71875 | 1.1718 | 0.77581 | True |
| gemma3-1b | nf4 | bf16 | 39.041 | 6.7492 | 0.65625 | 1.3683 | 1.0345 | False |

## Incomplete and unsupported configurations

