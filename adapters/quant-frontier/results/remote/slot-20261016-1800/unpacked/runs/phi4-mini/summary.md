# Quantization benchmark

Measured GPU-device energy is unvalidated against an external meter. Pilot subset accuracy must not be interpreted as a full benchmark score.

| Model | Recipe | Baseline | PPL | ΔPPL | ARC acc_norm | Decode J/token | Request p50 s | Frontier |
|---|---|---|---|---|---|---|---|---|
| phi4-mini | bf16 | bf16 | 10.341 | 0 | 0.85938 | 2.1992 | 0.59723 | True |
| phi4-mini | nf4 | bf16 | 11.551 | 1.2096 | 0.82812 | 2.0382 | 0.86652 | True |

## Incomplete and unsupported configurations

